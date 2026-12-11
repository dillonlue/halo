"""How a command flow policy learns, writes and follows commands on labeled LIBERO demonstration windows: its loss terms
as training logs them, the alignment metrics a held-out evaluation logs (the label span's cross-entropy, greedy spans
matching, parsing and their arguments' error, flow matching at fixed noise), and the counterfactual check, which swaps a
window's command and asks whether the chunk the expert denoises from the same noise under the zero schedule follows."""

import functools
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, get_args

import numpy as np
import torch
from torch import nn
from transformers import TrainerCallback

from halo.robotics.datasets.libero_subgoals import SubgoalPhase, subgoal_reasoning
from halo.robotics.libero import LIBERO_ACTION_SPEC
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_IDS_INPUT,
    SPAN_LENGTHS_INPUT,
    CommandFlowConditioning,
)
from halo.robotics.policies.flow_expert.objective import flow_matching_loss
from halo.robotics.policies.libero_tool_commands import (
    ToolCommand,
    find_tool_command,
    render_tool_command_ids,
    resolve_tool_turn,
)

# The collated entries that are a row's targets, not its observation.
_TARGETS = ("actions", "target_mask")
_GRIPPER = LIBERO_ACTION_SPEC.component("gripper_close").start
_POSITION = LIBERO_ACTION_SPEC.component("end_effector_position")

# Stacks labeled rows into a policy's forward inputs, as a command family's collator does.
RowCollator = Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]


def _collated(collate: RowCollator, rows: Sequence[Mapping[str, Any]], device: torch.device):
    """The observation tensors and the targets of ``rows``, on ``device``."""
    batch = {name: tensor.to(device) for name, tensor in collate(rows).items()}
    return {name: tensor for name, tensor in batch.items() if name not in _TARGETS}, batch


def _batches(rows: Sequence[Any], size: int):
    return (rows[start : start + size] for start in range(0, len(rows), size))


def _greedy_spans(
    policy: CommandFlowExpertPolicy, rows: Sequence[Mapping[str, Any]], collate: RowCollator, *, batch_size: int
) -> list[list[int]]:
    """Each row's greedy span on its observation, its own span removed."""
    spans = []
    for batch in _batches([{**row, "span_ids": None, "span_sampled": False} for row in rows], batch_size):
        observations, _ = _collated(collate, batch, policy.device)
        drawn = policy.sample_span(observations, temperature=1.0, greedy=True).observations
        ids, lengths = drawn[SPAN_IDS_INPUT].cpu(), drawn[SPAN_LENGTHS_INPUT].tolist()
        spans += [ids[row, :length].tolist() for row, length in enumerate(lengths)]
    return spans


def _argument_errors(labels: Sequence[ToolCommand], commands: Sequence[ToolCommand | None]) -> dict[str, float]:
    """How the greedy ``commands`` (None where a span parsed to none) miss their ``labels``: over the ``move_by`` labels
    a greedy ``move_by`` answers, the mean L2 error of the position delta, its mean cosine and the mean angle between
    the two turns; over the ``set_gripper`` labels, the share answered by ``set_gripper`` and the share answered by
    the same call, whatever its reasoning."""
    moves = [
        (label, command)
        for label, command in zip(labels, commands, strict=True)
        if label.name == "move_by" and command is not None and command.name == "move_by"
    ]
    grips = [(label, command) for label, command in zip(labels, commands, strict=True) if label.name == "set_gripper"]
    errors = {}
    if moves:
        deltas = [
            (np.asarray(label.arguments["eef_position_delta"]), np.asarray(command.arguments["eef_position_delta"]))
            for label, command in moves
        ]
        errors["move_by_delta_error_m"] = float(np.mean([np.linalg.norm(c - t) for t, c in deltas]))
        errors["move_by_delta_cosine"] = float(
            np.mean([t @ c / max(np.linalg.norm(t) * np.linalg.norm(c), 1e-12) for t, c in deltas])
        )
        turns = [(resolve_tool_turn(command) * resolve_tool_turn(label).inv()).magnitude() for label, command in moves]
        errors["move_by_turn_error_deg"] = float(np.degrees(np.mean(turns)))
    if grips:
        errors["set_gripper_tool_match"] = float(
            np.mean([c is not None and c.name == "set_gripper" for _, c in grips])
        )
        errors["set_gripper_argument_match"] = float(
            np.mean([c is not None and (c.name, c.arguments) == (label.name, label.arguments) for label, c in grips])
        )
    return errors


def _phase_rates(name: str, hits: Sequence[bool], phases: Sequence[str]) -> dict[str, float]:
    """The share of ``hits`` over all rows as ``name`` and over each phase's as ``<name>_<phase>``."""
    rates = {name: sum(hits) / len(hits)}
    for phase in get_args(SubgoalPhase):
        of_phase = [hit for hit, row_phase in zip(hits, phases, strict=True) if row_phase == phase]
        if of_phase:
            rates[f"{name}_{phase}"] = sum(of_phase) / len(of_phase)
    return rates


@torch.no_grad()
def command_alignment_metrics(
    policy: CommandFlowExpertPolicy,
    rows: Sequence[Mapping[str, Any]],
    collate: RowCollator,
    *,
    batch_size: int,
    seed: int = 0,
) -> dict[str, float]:
    """How ``policy`` writes and acts on the commands of labeled demonstration ``rows``, a command family's
    ``window_rows``, stacked ``batch_size`` at a time by ``collate``:

    - ``command_ce``: the mean negative log-likelihood per token, at temperature 1, of the label spans of the rows that
      sample their command (``span_sampled``), teacher-forced;
    - ``span_exact_match`` and ``span_parse_rate``, over those rows and per phase as ``<name>_<phase>``: the share
      whose greedy span is its label, and whose greedy span reads back as a LIBERO tool command;
    - the error of the greedy commands' arguments against their labels' (:func:`_argument_errors`):
      ``move_by_delta_error_m``, ``move_by_delta_cosine``, ``move_by_turn_error_deg``, ``set_gripper_tool_match`` and
      ``set_gripper_argument_match``, each where some row asks for it;
    - ``flow_matching``: the flow-matching loss over every row under the span it samples or carries, at noise and
      times one generator draws from ``seed``, so evaluations at one batch size compare.

    At one batch shape, the greedy span is the label exactly when, teacher-forced, every slot's most likely token is
    the label's, since causal attention keeps a slot blind to the ones after it; only the other rows are decoded,
    through ``sample_span``, which runs the backbone outside the policy's call and so needs it unsharded. Raises when no
    row samples its command."""
    planning = [row for row in rows if row["span_sampled"]]
    if not planning:
        raise ValueError(
            "command_alignment_metrics: no row samples its command (span_sampled), so no span is scored; label the "
            "rows with a command family's window_rows"
        )
    generator = torch.Generator(device=policy.device).manual_seed(seed)
    nll, tokens, flow, targets, matched = 0.0, 0, 0.0, 0, []
    for batch in _batches(rows, batch_size):
        observations, collated = _collated(collate, batch, policy.device)
        conditioning = policy.encode_observation(observations)
        counted = conditioning.sampled_span_mask
        nll -= float(conditioning.span_log_probs(1.0)[counted].sum())
        tokens += int(counted.sum())
        likeliest = conditioning.require_span_logits().argmax(dim=-1)
        exact = ((likeliest == conditioning.span_ids) | ~conditioning.span_mask).all(dim=1)
        matched += exact[conditioning.span_sampled].tolist()
        actions, mask = collated["actions"], collated["target_mask"]
        velocity = functools.partial(policy.velocity, conditioning=conditioning)
        kept = int(mask.sum()) * actions.shape[-1]
        flow += float(flow_matching_loss(velocity, actions, mask, generator)) * kept
        targets += kept
    missed = [row for row, hit in zip(planning, matched, strict=True) if not hit]
    decoded = iter(_greedy_spans(policy, missed, collate, batch_size=batch_size))
    greedy = [list(row["span_ids"]) if hit else next(decoded) for row, hit in zip(planning, matched, strict=True)]
    processor, syntax = policy.adapter.processor, TOOL_CALL_SYNTAXES[policy.adapter.model_type]
    commands = [find_tool_command(processor, span, syntax) for span in greedy]
    labels = [find_tool_command(processor, row["span_ids"], syntax) for row in planning]
    phases = [row["phase"] for row in planning]
    return {
        "command_ce": nll / tokens,
        **_phase_rates("span_exact_match", matched, phases),
        **_phase_rates("span_parse_rate", [command is not None for command in commands], phases),
        **_argument_errors(labels, commands),
        "flow_matching": flow / targets,
    }


class LossTermsCallback(TrainerCallback):
    """Logs each term of ``policy``'s supervised loss through ``log``, the trainer's own, beside every training log: the
    mean of the term over this process's training forwards since the last one, which a forward hook on the policy
    reads from its output's ``loss_terms``."""

    def __init__(self, policy: nn.Module, log: Callable[[dict[str, float]], None]):
        self.log = log
        self.sums: defaultdict[str, float] = defaultdict(float)
        self.forwards = 0
        policy.register_forward_hook(self._record)

    def _record(self, _module, _args, output) -> None:
        if getattr(output, "loss_terms", None) is None:
            return
        for name, term in output.loss_terms.items():
            self.sums[name] += float(term)
        self.forwards += 1

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.forwards and logs is not None and "loss" in logs:
            terms = {name: total / self.forwards for name, total in self.sums.items()}
            self.sums.clear()
            self.forwards = 0
            self.log(terms)


class CommandAlignmentCallback(TrainerCallback):
    """After every evaluation, the last step's included, logs ``metrics()``, :func:`command_alignment_metrics` bound to
    the held-out rows, through ``log``, the trainer's own, each as ``eval_<name>``."""

    def __init__(self, metrics: Callable[[], dict[str, float]], log: Callable[[dict[str, float]], None]):
        self.metrics = metrics
        self.log = log

    def on_evaluate(self, args, state, control, **kwargs):
        self.log({f"eval_{name}": value for name, value in self.metrics().items()})


def _gripper_command(gripper: str) -> Callable[[ToolCommand, str], ToolCommand]:
    """The swap to ``set_gripper(gripper)``, reasoned as the label of the phase that commands it."""
    phase = "grasp" if gripper == "close" else "place"
    return lambda _command, instruction: ToolCommand(
        subgoal_reasoning(phase, instruction), "set_gripper", {"gripper": gripper}
    )


def _reversed_move(command: ToolCommand, _instruction: str) -> ToolCommand:
    """The ``move_by`` with its position delta's sign flipped, its turn and reasoning kept."""
    delta = [-value for value in command.arguments["eef_position_delta"]]
    return ToolCommand(command.reasoning, command.name, {**command.arguments, "eef_position_delta": delta})


def _closes(actions: torch.Tensor, _command: ToolCommand) -> bool:
    return bool(actions[0, _GRIPPER] > 0)


def _opens(actions: torch.Tensor, _command: ToolCommand) -> bool:
    return bool(actions[0, _GRIPPER] < 0)


def _moves_against(actions: torch.Tensor, command: ToolCommand) -> bool:
    """Whether the chunk's summed position deltas point against the true ``move_by``'s delta."""
    motion = actions[:, _POSITION.start : _POSITION.stop].sum(dim=0).double()
    return float(motion @ torch.tensor(command.arguments["eef_position_delta"], dtype=torch.float64)) < 0


@dataclass(frozen=True)
class CommandSwap:
    """A counterfactual of :func:`command_swap_responses`: on the windows of ``phases``, ``swap`` writes another
    command from a window's true command and instruction, and ``responds`` judges whether a decoded chunk ``[chunk,
    7]``, in LIBERO's units, does what that command asks, from the true command."""

    phases: tuple[SubgoalPhase, ...]
    swap: Callable[[ToolCommand, str], ToolCommand]
    responds: Callable[[torch.Tensor, ToolCommand], bool]


# Each swap flips the gripper the window's demonstration commands, or a move_by's direction. A chunk closes or opens
# the gripper by its first action; a reversed move_by runs against the true delta in sum.
COMMAND_SWAPS: Mapping[str, CommandSwap] = MappingProxyType(
    {
        "close_on_reach": CommandSwap(("reach",), _gripper_command("close"), _closes),
        "open_on_grasp": CommandSwap(("grasp",), _gripper_command("open"), _opens),
        "open_on_carry": CommandSwap(("carry",), _gripper_command("open"), _opens),
        "close_on_place": CommandSwap(("place",), _gripper_command("close"), _closes),
        "reverse_move_by": CommandSwap(("reach", "carry"), _reversed_move, _moves_against),
    }
)


@torch.no_grad()
def denoise_chunks(
    policy: CommandFlowExpertPolicy,
    observations: Mapping[str, torch.Tensor],
    noise: torch.Tensor,
    schedule: FlowSdeSchedule,
) -> tuple[CommandFlowConditioning, torch.Tensor]:
    """The conditioning ``observations`` encode to without span logits, and the decoded chunks ``[B, chunk, 7]``, on
    the CPU, that ``schedule`` denoises from ``noise`` under it, one batch."""
    conditioning = policy.adapter.encode(policy.backbone, observations, span_logits=False)
    velocity = functools.partial(policy.velocity, conditioning=conditioning)
    trace = sample_flow_trace(velocity, schedule, noise.to(policy.device))
    return conditioning, policy.decode_actions(trace.states[:, -1]).cpu()


@torch.no_grad()
def command_swap_responses(
    policy: CommandFlowExpertPolicy,
    rows: Sequence[Mapping[str, Any]],
    collate: RowCollator,
    *,
    batch_size: int,
    flow_steps: int,
    seed: int = 0,
) -> dict[str, dict[str, float | int]]:
    """For each swap of :data:`COMMAND_SWAPS`, over the labeled ``rows`` of its phases: ``windows``; ``response``, the
    share whose chunk under the swapped command does what it asks; and ``true_rate``, the share whose chunk under the
    row's own command already does, its false-trigger rate. Each chunk is the ``zero`` schedule's over ``flow_steps``
    Euler steps from one initial noise per row, drawn from ``seed`` and shared by the true and swapped command, which
    run in the same batches, so a difference comes from the command alone. Raises on a row whose span reads back as no
    command."""
    adapter = policy.adapter
    syntax = TOOL_CALL_SYNTAXES[adapter.model_type]
    schedule = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=flow_steps)
    shape = (policy.config.chunk_size, policy.config.action_dim)
    noise = torch.randn((len(rows), *shape), generator=torch.Generator().manual_seed(seed))
    commands = [find_tool_command(adapter.processor, row["span_ids"], syntax) for row in rows]
    if None in commands:
        raise ValueError(
            "command_swap_responses: a row's span reads back as no LIBERO tool command; label the rows with a command "
            "family's window_rows"
        )
    report = {}
    for name, swap in COMMAND_SWAPS.items():
        chosen = [index for index, row in enumerate(rows) if row["phase"] in swap.phases]
        responses, triggers = [], []
        for indices in _batches(chosen, batch_size):
            true_rows = [rows[index] for index in indices]
            swapped_rows = [
                {
                    **rows[index],
                    "span_ids": list(
                        render_tool_command_ids(
                            adapter.processor,
                            swap.swap(commands[index], rows[index]["instruction"]),
                            chat_template_kwargs=dict(adapter.family.chat_template_kwargs),
                        )
                    ),
                }
                for index in indices
            ]
            for target, batch in ((triggers, true_rows), (responses, swapped_rows)):
                observations, _ = _collated(collate, batch, policy.device)
                _, chunks = denoise_chunks(policy, observations, noise[indices], schedule)
                target += [swap.responds(chunk, commands[index]) for chunk, index in zip(chunks, indices, strict=True)]
        report[name] = {
            "windows": len(chosen),
            "response": sum(responses) / len(chosen) if chosen else None,
            "true_rate": sum(triggers) / len(chosen) if chosen else None,
        }
    return report
