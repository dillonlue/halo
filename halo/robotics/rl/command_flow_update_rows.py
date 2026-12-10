"""Recorded command flow decisions as policy-update rows: the input the policy acted on, rebuilt and checked against
its recorded digest, with the span it encoded (a planning decision's as sampled, with each token's behavior
log-probability, a motor decision's as carried from the decision that sampled it) and its denoising path read back
from the trajectory store; and the collator that marks which decisions sampled the spans they encode."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from halo.robotics.artifacts import TensorStore
from halo.robotics.policies.distributions.flow_sde import grid_tensors
from halo.robotics.policies.flow_expert.conditioning import SPAN_IDS_INPUT, SPAN_SAMPLED_INPUT
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, read_flow_trace
from halo.robotics.rl.recorded_likelihoods import prepare_recorded, require_policy_version
from halo.robotics.rollouts.policy_workers import resolve_command_flow_sampling
from halo.robotics.schema import PolicyDecision, RobotTrajectory

# What a command flow decision sampled: a span and the path under it, a span that parsed to no command, or a path
# under an earlier decision's span.
CommandDecisionKind = Literal["planning", "invalid", "motor"]


def command_decision_kind(trajectory: RobotTrajectory, decision: PolicyDecision) -> CommandDecisionKind:
    """What ``decision`` sampled, read from its record; raises on a decision sampled under the ``zero`` schedule, whose
    transitions have no density, and on any other record, such as a plain flow path."""
    output, where = decision.output, f"{trajectory.trajectory_id} decision {decision.decision_index}"
    schedule = resolve_command_flow_sampling(output.sampling).schedule
    if schedule.kind == "zero":
        raise ValueError(
            f"{where} sampled its path under the 'zero' schedule, whose transitions have no density to score: collect "
            "command flow rollouts under a FlowSdeSchedule of another kind"
        )
    kind = output.trace_kind
    if kind == "command_flow":
        return "planning"
    if kind == "categorical" and output.flow_trace is None:
        return "invalid"
    if kind == "flow_sde" and decision.command_from is not None:
        return "motor"
    raise ValueError(
        f"{where} recorded a {kind} trace{'' if decision.command_from is None else ' carrying a command'}: a command "
        "flow update scores a sampled span with the path under it, a span that parsed to no command, or a path under "
        "the span command_from names"
    )


def command_flow_update_rows(
    trajectory: RobotTrajectory,
    tensors: TensorStore,
    policy: LiberoFlowPolicyBase,
    *,
    policy_version: int,
    decisions: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """One row per decision of a command flow rollout, of those at the ``decisions`` indices when given: the decision's
    prepared payload, whose ``span_ids`` is the span it encodes and ``span_sampled`` whether it sampled it; the
    behavior log-probability of each sampled token, ``span_log_probs``; the recorded path ``flow_states [K + 1, chunk,
    width]`` with ``flow_times [K + 1]``, ``flow_diffusion [K]`` and each transition's behavior log-density,
    ``rollout_log_probs [K]``, and ``has_path``, all zeros on the schedule's grid where a span parsed to no command and
    sampled no path; the ``schedule_fingerprint``, ``span_temperature`` and ``policy_fingerprints`` it sampled under;
    its ``executed_steps`` and ``decisions_to_end``. Raises on a decision another policy version sampled, one
    :func:`command_decision_kind` refuses, and one whose rebuilt input differs from what the policy saw, renders to
    other prompt ids or carries another decision's span."""
    rows = []
    for index in range(len(trajectory.decisions)) if decisions is None else decisions:
        decision = trajectory.decisions[index]
        output = require_policy_version(trajectory, decision, policy_version)
        kind = command_decision_kind(trajectory, decision)
        sampling = resolve_command_flow_sampling(output.sampling)
        payload = prepare_recorded(policy, trajectory, decision).payload
        if kind == "invalid":
            times, diffusion = grid_tensors(sampling.schedule)
            states = torch.zeros(len(times), *policy.latent_shape)
            log_densities, fingerprint = torch.zeros(len(diffusion)), sampling.schedule.fingerprint
        else:
            trace = read_flow_trace(output.flow_trace, tensors)
            states, times, diffusion = trace.states[0], trace.times, trace.diffusion
            log_densities, fingerprint = trace.log_densities[0], trace.schedule_fingerprint
        rows.append(
            {
                **payload,
                "span_ids": payload["span_ids"] if kind == "motor" else list(output.token_ids),
                "span_sampled": kind != "motor",
                "span_log_probs": list(output.token_logprobs or ()),
                "flow_states": states,
                "flow_times": times,
                "flow_diffusion": diffusion,
                "rollout_log_probs": log_densities,
                "has_path": kind != "invalid",
                "schedule_fingerprint": fingerprint,
                "span_temperature": sampling.temperature,
                "policy_fingerprints": output.fingerprints,
                "executed_steps": decision.executed_steps,
                "decisions_to_end": len(trajectory.decisions) - 1 - decision.decision_index,
            }
        )
    return rows


@dataclass(frozen=True)
class CommandFlowUpdateCollator(FlowUpdateCollator):
    """A :class:`~halo.robotics.rl.flow_update_rows.FlowUpdateCollator` batch of
    :func:`command_flow_update_rows` rows, what
    :func:`~halo.robotics.rl.command_flow_evaluation.evaluate_command_flow_rows` reads: beside the observations, path
    tensors, fingerprints, ``decision_mask`` and targets, each span marked sampled in the observations where its
    decision sampled it, the behavior ``span_log_probs [N, M]``, 0 past each sampled span, ``sampled_tokens [N, M]``,
    the slots holding a token the decision sampled, ``has_path [N]`` and the rows' ``span_temperatures``."""

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        batch = super().__call__(rows)
        observations = batch["observations"]
        # The rows as the base collator padded them.
        rows = rows + [rows[-1]] * (len(batch["decision_mask"]) - len(rows))
        sampled = torch.tensor([row["span_sampled"] for row in rows])
        observations[SPAN_SAMPLED_INPUT] = sampled.to(observations[SPAN_IDS_INPUT].device)
        slots = torch.arange(observations[SPAN_IDS_INPUT].shape[1])
        lengths = torch.tensor([len(row["span_ids"]) for row in rows])
        behavior = torch.zeros(len(rows), len(slots))
        for index, row in enumerate(rows):
            behavior[index, : len(row["span_log_probs"])] = torch.tensor(row["span_log_probs"], dtype=torch.float32)
        return batch | {
            "span_log_probs": behavior,
            "sampled_tokens": sampled[:, None] & (slots[None] < lengths[:, None]),
            "has_path": torch.tensor([row["has_path"] for row in rows]),
            "span_temperatures": [row["span_temperature"] for row in rows],
        }
