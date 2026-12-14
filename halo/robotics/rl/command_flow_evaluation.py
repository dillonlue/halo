"""Recorded command flow decisions scored under the policy being trained, one likelihood unit per policy factor: each
span token a planning decision sampled and each denoising transition of a decision's path, labeled ``command`` and
``flow``, the units of a branch the update does not score left out. One encode of each decision's prompt and span gives
the tokens' log-probabilities at the sampling temperature, as the sampler drew them, and the conditioning its recorded
transitions are rescored under."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from halo.robotics.policies.flow_expert.conditioning import CommandFlowConditioning
from halo.robotics.rl.flow_evaluation import FlowSdeEvaluator, rescore_recorded_paths, verify_sampled_with
from halo.robotics.rl.policy_evaluation import PolicyEvaluation, PolicyEvaluatorBase
from halo.robotics.rollouts.policy_workers import CommandFlowSampling
from halo.robotics.schema import PolicyFingerprints


def _reject_other_level(level: str) -> None:
    if level != "factor":
        raise ValueError(f"a command flow decision's units are its policy factors, level 'factor', not {level!r}")


def _term_mask(batch: Mapping[str, Any], scored: Sequence[str]) -> torch.Tensor:
    """``[N, M + K, 1]``: the span tokens each real decision sampled, then the transitions of each real decision that
    sampled a path, each where its branch is ``scored``."""
    real = batch["decision_mask"][:, None]
    tokens = batch["sampled_tokens"] & real & ("command" in scored)
    transitions = batch["has_path"][:, None].expand(-1, batch["flow_diffusion"].shape[1]) & real & ("flow" in scored)
    return torch.cat([tokens, transitions], dim=1)[..., None]


def _unit_branch(batch: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    """``[N, M + K]`` int64: 0, ``command``, on every span slot, and 1, ``flow``, on every transition."""
    tokens, steps = batch["sampled_tokens"].shape[1], batch["flow_diffusion"].shape[1]
    labels = torch.cat([torch.zeros(tokens, dtype=torch.long), torch.ones(steps, dtype=torch.long)])
    return labels.to(device)[None].expand(len(batch["decision_mask"]), -1)


def evaluate_command_flow_rows(
    policy: nn.Module,
    batch: Mapping[str, Any],
    *,
    sampling: CommandFlowSampling,
    fingerprints: PolicyFingerprints,
    scored_branches: Sequence[str],
) -> PolicyEvaluation:
    """The recorded decisions of a :class:`~halo.robotics.rl.command_flow_update_rows.CommandFlowUpdateCollator`
    batch scored under ``policy``, a command flow expert policy: ``log_probs [N, M + K, 1]``, one unit of one term per
    span slot and per transition, carrying the policy's gradient. A slot's term is ``log_softmax(span_logits /
    temperature)`` at its recorded token, taken from the encode that conditions the transitions, which are rescored as
    :func:`~halo.robotics.rl.flow_evaluation.evaluate_flow_rows` rescores them. The rows' ``span_log_probs`` and
    ``rollout_log_probs`` are the behavior log-densities, and the trainer's ``old_log_probs [N, M + K]`` the old ones
    when the batch holds them. A token counts where its decision sampled it and ``command`` is scored, a transition
    where its decision sampled a path and ``flow`` is scored, and nothing of a padding decision; ``unit_branch`` labels
    each unit. Raises on a row sampled at another temperature, under another schedule or grid or with other files than
    ``fingerprints`` names, and on a policy whose encode gives no span logits."""
    verify_sampled_with(batch, sampling.schedule, fingerprints)
    temperatures = sorted(set(batch["span_temperatures"]))
    if temperatures != [sampling.temperature]:
        raise ValueError(
            f"evaluate_command_flow_rows: the rows drew their spans at temperatures {temperatures}, and the update "
            f"scores them at {sampling.temperature}; score each store at the temperature it recorded"
        )
    rescored = rescore_recorded_paths(policy, batch, sampling.schedule)
    conditioning = rescored.conditioning
    if not isinstance(conditioning, CommandFlowConditioning):
        raise ValueError(
            f"evaluate_command_flow_rows: {type(policy).__name__} encoded a {type(conditioning).__name__}, which holds "
            "no span logits; score a CommandFlowExpertPolicy"
        )
    tokens = conditioning.span_log_probs(sampling.temperature)
    old = batch.get("old_log_probs")
    return PolicyEvaluation(
        log_probs=torch.cat([tokens, rescored.transitions.log_densities], dim=1)[..., None],
        behavior_log_probs=torch.cat([batch["span_log_probs"], batch["rollout_log_probs"]], dim=1)[..., None].float(),
        term_mask=_term_mask(batch, scored_branches),
        decision_mask=batch["decision_mask"],
        old_log_probs=None if old is None else old.float()[..., None],
        unit_branch=_unit_branch(batch, tokens.device),
    )


class CommandFlowSdeEvaluator(PolicyEvaluatorBase):
    """:func:`evaluate_command_flow_rows` over
    :class:`~halo.robotics.rl.command_flow_update_rows.CommandFlowUpdateCollator` batches of decisions sampled under
    ``sampling`` by the files ``fingerprints`` names, counting the units of ``scored_branches`` alone, every one of
    ``BRANCHES`` unless given. Its one level, ``factor``, makes each span token and each transition a unit, and it
    raises on any other. It has no critic and no KL to a reference. Raises on ``scored_branches`` naming no branch, a
    branch twice or one not in ``BRANCHES``."""

    LOGPROB_LEVELS = ("factor",)
    TERM = "span token or transition"
    FROZEN_FIELDS = ("old_log_probs",)
    UNREAD_SETTINGS = FlowSdeEvaluator.UNREAD_SETTINGS
    BRANCHES = ("command", "flow")

    def __init__(
        self,
        sampling: CommandFlowSampling,
        fingerprints: PolicyFingerprints,
        scored_branches: Sequence[str] = BRANCHES,
    ):
        named = list(scored_branches)
        if not named or len(set(named)) < len(named) or not set(named) <= set(self.BRANCHES):
            raise ValueError(
                f"CommandFlowSdeEvaluator scores some of its BRANCHES {list(self.BRANCHES)}, each once, and "
                f"scored_branches names {named}"
            )
        self.sampling = sampling
        self.fingerprints = fingerprints
        self.scored_branches = tuple(named)

    def evaluate(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> PolicyEvaluation:
        """Raises under ``with_values``: a value head pooling every feature position would read the sampled span, the
        action it baselines."""
        _reject_other_level(level)
        if with_values:
            raise ValueError(
                "CommandFlowSdeEvaluator values no state: a critic over the conditioning would read the sampled span, "
                "the action its baseline must not depend on; train with advantage_estimator: group"
            )
        return evaluate_command_flow_rows(
            model, batch, sampling=self.sampling, fingerprints=self.fingerprints, scored_branches=self.scored_branches
        )

    def score_before_update(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> tuple[PolicyEvaluation, list[dict[str, Any]]]:
        """Also freezes each decision's per-unit ``old_log_probs [M + K]``."""
        evaluation = self.evaluate(model, batch, level=level, with_values=with_values)
        scored = evaluation.log_probs.detach().reshape(len(evaluation.decision_mask), -1).cpu()
        return evaluation, [{"old_log_probs": log_probs.tolist()} for log_probs in scored]

    def state_values(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        raise ValueError("CommandFlowSdeEvaluator values no state; train with advantage_estimator: group")

    def term_mask(self, batch: Mapping[str, Any], level: str) -> torch.Tensor:
        _reject_other_level(level)
        return _term_mask(batch, self.scored_branches)

    def decision_mask(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return batch["decision_mask"]

    def row_units(self, row: Mapping[str, Any], level: str) -> int:
        _reject_other_level(level)
        tokens = len(row["span_ids"]) if row["span_sampled"] and "command" in self.scored_branches else 0
        return tokens + (len(row["flow_diffusion"]) if row["has_path"] and "flow" in self.scored_branches else 0)

    def snapshot_settings(self) -> dict[str, Any]:
        return {
            "schedule": self.sampling.schedule.fingerprint,
            "temperature": self.sampling.temperature,
            "scored_branches": list(self.scored_branches),
        }
