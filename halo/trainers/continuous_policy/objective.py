"""The continuous-policy update's objective on a :class:`~halo.robotics.rl.policy_evaluation.PolicyEvaluation`,
whatever the policy's likelihood unit: PPO's clipped surrogate on each usable unit's ratio, weighted by the behavior
correction and the trajectory weights, the clipped value loss, the metrics a step logs and the counts its skip verdict
reads, after RLinf's embodied PPO and GRPO (rlinf/algorithms/losses.py)."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.robotics.rl.policy_evaluation import PolicyEvaluation

# The log-ratio percentiles a step logs, by metric name.
_LOG_RATIO_QUANTILES = {"log_ratio_p01": 0.01, "log_ratio_p50": 0.5, "log_ratio_p99": 0.99}


@dataclass(frozen=True)
class ObjectiveParts:
    """One micro-batch's objective before its division by the step's counts. ``policy_sum`` is the weighted clipped
    surrogate summed over its usable units and ``value_sum`` the value loss summed over its decisions, None without a
    critic. ``metrics`` are means over its decisions or active units; ``usable_metrics`` are means over its usable
    units, which ``usable_weight`` stores at 0 where it has none. ``counts`` holds its refused units, units carrying
    a gradient, approx KL sum and usable units, in fp64."""

    policy_sum: torch.Tensor
    value_sum: torch.Tensor | None
    metrics: dict[str, torch.Tensor]
    usable_metrics: dict[str, torch.Tensor]
    usable_weight: int
    counts: torch.Tensor


def _clipped_surrogate(
    ratio: torch.Tensor, advantages: torch.Tensor, low: float, high: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO's ``max(-A r, -A clip(r, low, high))`` per unit, and where the clip holds its gradient at 0: a ratio past
    ``high`` under a positive advantage, or under ``low`` under a negative one."""
    surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(low, high))
    flat = ((advantages > 0) & (ratio > high)) | ((advantages < 0) & (ratio < low))
    return surrogate, flat


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def trajectory_unit_weights(units: Sequence[int], trajectories: Sequence[int]) -> list[float]:
    """Each row's unit weight under ``loss_reduction: trajectory``, from the units it counts and the rollout it
    belongs to: the mean number of units per rollout over its own rollout's, so the units of every rollout weigh the
    same in total and a unit weighs 1 on average. A row counting no unit weighs 0."""
    per_trajectory: Counter = Counter()
    for trajectory, count in zip(trajectories, units, strict=True):
        per_trajectory[trajectory] += count
    mean = sum(units) / len(per_trajectory)
    return [
        mean / per_trajectory[trajectory] if count else 0.0
        for trajectory, count in zip(trajectories, units, strict=True)
    ]


def clipped_policy_objective(
    evaluation: PolicyEvaluation, targets: Mapping[str, Any], args: ContinuousPolicyConfig
) -> ObjectiveParts:
    """The objective of one micro-batch from its evaluation and the ``targets`` its rows carry: ``advantages``, under
    ``loss_reduction: trajectory`` ``unit_weight``, and under the value estimator ``returns`` and ``old_values``. A
    unit's log-ratio against ``old_log_prob_source`` is masked before any exponent; a unit whose log-ratio is
    non-finite or past ``max_log_ratio`` enters no term and counts as refused. Raises on an evaluation without the
    trainer's pre-update scores, which the rollout gap and the correction read."""
    if evaluation.old_log_probs is None:
        raise ValueError(
            "clipped_policy_objective needs the trainer's pre-update old_log_probs on every batch: the trainer "
            "freezes them on each row before its first step"
        )
    units, rows = evaluation.unit_mask, evaluation.decision_mask
    log_ratio = evaluation.log_ratios(args.old_log_prob_source)
    usable = units & torch.isfinite(log_ratio) & (log_ratio.abs() <= args.max_log_ratio)
    log_ratio = torch.where(usable, log_ratio, torch.zeros_like(log_ratio))
    ratio = log_ratio.exp()
    advantages = targets["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
    surrogate, flat = _clipped_surrogate(ratio, advantages, 1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high)
    gap = evaluation.unit_sums(evaluation.old_log_probs - evaluation.behavior_log_probs)
    if args.behavior_correction:
        # Both densities are the snapshot's, so the weight carries no gradient.
        surrogate = gap.exp() * surrogate
    if args.loss_reduction == "trajectory":
        surrogate = targets["unit_weight"].float().view_as(advantages) * surrogate
    policy_loss = _masked_mean(surrogate, usable)
    policy_sum = torch.where(usable, surrogate, torch.zeros_like(surrogate)).sum()
    approx_kl = ratio - 1 - log_ratio
    kept = ratio[usable].detach()
    carrying = usable & ~flat & (advantages != 0)
    levels = torch.tensor(list(_LOG_RATIO_QUANTILES.values()), device=ratio.device)
    quantiles = torch.quantile(log_ratio[usable].detach(), levels) if kept.numel() else torch.zeros_like(levels)
    usable_metrics = {
        "policy_loss": policy_loss.detach(),
        "ratio": _masked_mean(ratio, usable).detach(),
        "clip_fraction": _masked_mean(flat.float(), usable).detach(),
        "approx_kl": _masked_mean(approx_kl, usable).detach(),
        # A usable ratio is at least exp(-max_log_ratio), so the denominator is above 0.
        "ess_fraction": kept.sum().square() / (kept.numel() * kept.square().sum())
        if kept.numel()
        else torch.ones((), device=ratio.device),
        **dict(zip(_LOG_RATIO_QUANTILES, quantiles, strict=True)),
    }
    metrics = {}
    if evaluation.old_kl is not None:
        # Over every active unit: the means stay finite where a log-ratio is refused.
        metrics["analytic_kl"] = _masked_mean(evaluation.unit_sums(evaluation.old_kl), units).detach()
    metrics |= {
        "refused_units": (units & ~usable).sum().float(),
        "rollout_gap": _masked_mean(gap.abs(), units).detach(),
        "advantage": _masked_mean(targets["advantages"].float(), rows),
    }
    counted = [(units & ~usable).sum(), carrying.sum(), (approx_kl * usable).sum().detach(), usable.sum()]
    value_sum = None
    if args.advantage_estimator == "value":
        values, returns = evaluation.values, targets["returns"].float()
        old_values = targets["old_values"].float()
        moved = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
        per_row = torch.maximum(
            F.huber_loss(values, returns, reduction="none", delta=args.value_huber_delta),
            F.huber_loss(moved, returns, reduction="none", delta=args.value_huber_delta),
        )
        value_sum = torch.where(rows, per_row, torch.zeros_like(per_row)).sum()
        # Every real decision's value carries a gradient to the value head.
        counted[1] = counted[1] + rows.sum()
        metrics |= {"value_loss": _masked_mean(per_row, rows).detach(), "value": _masked_mean(values, rows).detach()}
    return ObjectiveParts(
        policy_sum=policy_sum,
        value_sum=value_sum,
        metrics=metrics,
        usable_metrics=usable_metrics,
        usable_weight=int(kept.numel() > 0),
        counts=torch.stack([value.double() for value in counted]),
    )
