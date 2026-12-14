"""The continuous-policy update's objective on a :class:`~halo.robotics.rl.policy_evaluation.PolicyEvaluation`,
whatever the policy's likelihood unit: PPO's clipped surrogate on each usable unit's ratio, clipped per branch where
the evaluation labels branches and weighted by the behavior correction and the trajectory weights, the clipped value
loss, the metrics a step logs, per branch too, and the counts its skip verdict reads, after RLinf's embodied PPO and
GRPO (rlinf/algorithms/losses.py)."""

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
    surrogate summed over its usable units, ``reference_sum`` the weighted KL to the frozen reference summed over its
    active units, None without a reference, and ``value_sum`` the value loss summed over its decisions, None without a
    critic. ``metrics`` are means over its decisions or active units; ``usable_metrics`` are means over its usable
    units, which ``usable_weight`` stores at 0 where it has none. ``branch_metrics`` are ``(metrics, weight)`` pairs
    keyed ``<metric>/<branch>``, each over one branch's units and stored at 0 where the micro-batch holds none of them;
    empty for an evaluation that labels no branch. ``counts`` holds its refused units, units carrying a gradient,
    approx KL sum and usable units, in fp64."""

    policy_sum: torch.Tensor
    reference_sum: torch.Tensor | None
    value_sum: torch.Tensor | None
    metrics: dict[str, torch.Tensor]
    usable_metrics: dict[str, torch.Tensor]
    usable_weight: int
    branch_metrics: tuple[tuple[dict[str, torch.Tensor], int], ...]
    counts: torch.Tensor


def _clip_bounds(
    evaluation: PolicyEvaluation, branches: Sequence[str], args: ContinuousPolicyConfig
) -> tuple[float | torch.Tensor, float | torch.Tensor]:
    """The ratio's clip range ``(1 - epsilon_low, 1 + epsilon_high)``: ``clip_epsilon_low/high`` for every unit, or
    under branch labels each unit's ``[N, U]`` from its branch's ``branch_clip_epsilons``, a branch it does not name
    taking ``clip_epsilon_low/high``. Raises unless the evaluation labels its units exactly when ``branches`` names
    any, each label an index into them."""
    labels = evaluation.unit_branch
    if (labels is None) != (not branches):
        raise ValueError(
            f"The policy evaluator declares BRANCHES {list(branches)} and its evaluation "
            f"{'labels no' if labels is None else 'labels its'} units by branch: an evaluator that declares BRANCHES "
            "sets PolicyEvaluation.unit_branch on every evaluation, and one that declares none sets it on none"
        )
    if labels is None:
        return 1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high
    if not bool(((labels >= 0) & (labels < len(branches))).all()):
        raise ValueError(
            f"PolicyEvaluation.unit_branch holds ids {sorted(set(labels.unique().tolist()))}, and the evaluator's "
            f"BRANCHES {list(branches)} take 0 to {len(branches) - 1}"
        )
    default = [args.clip_epsilon_low, args.clip_epsilon_high]
    epsilons = [args.branch_clip_epsilons.get(name, default) for name in branches]
    table = [[1 - low, 1 + high] for low, high in epsilons]
    bounds = torch.tensor(table, dtype=evaluation.log_probs.dtype, device=labels.device)[labels]
    return bounds[..., 0], bounds[..., 1]


def _clipped_surrogate(
    ratio: torch.Tensor, advantages: torch.Tensor, low: float | torch.Tensor, high: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO's ``max(-A r, -A clip(r, low, high))`` per unit, and where the clip holds its gradient at 0: a ratio past
    ``high`` under a positive advantage, or under ``low`` under a negative one."""
    surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(low, high))
    flat = ((advantages > 0) & (ratio > high)) | ((advantages < 0) & (ratio < low))
    return surrogate, flat


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _usable_unit_metrics(
    ratio: torch.Tensor, flat: torch.Tensor, approx_kl: torch.Tensor, usable: torch.Tensor
) -> dict[str, torch.Tensor]:
    """``ratio``, ``clip_fraction`` and ``approx_kl``, each a mean over the ``usable`` units."""
    return {
        "ratio": _masked_mean(ratio, usable).detach(),
        "clip_fraction": _masked_mean(flat.float(), usable).detach(),
        "approx_kl": _masked_mean(approx_kl, usable).detach(),
    }


def _active_unit_metrics(units: torch.Tensor, usable: torch.Tensor, gap: torch.Tensor) -> dict[str, torch.Tensor]:
    """``refused_units`` among the active ``units``, and ``rollout_gap``, their mean absolute pre-update gap."""
    return {
        "refused_units": (units & ~usable).sum().float(),
        "rollout_gap": _masked_mean(gap.abs(), units).detach(),
    }


def _branch_metrics(
    labels: torch.Tensor,
    branches: Sequence[str],
    ratio: torch.Tensor,
    flat: torch.Tensor,
    approx_kl: torch.Tensor,
    units: torch.Tensor,
    usable: torch.Tensor,
    gap: torch.Tensor,
) -> tuple[tuple[dict[str, torch.Tensor], int], ...]:
    """Per branch, the usable-unit and the active-unit metrics over its units alone, keyed ``<metric>/<branch>``,
    each group with the weight 1 where the micro-batch holds such a unit of the branch and 0 where it holds none."""
    groups = []
    for index, name in enumerate(branches):
        member = labels == index
        kept, active = usable & member, units & member
        for metrics, present in (
            (_usable_unit_metrics(ratio, flat, approx_kl, kept), kept),
            (_active_unit_metrics(active, usable, gap), active),
        ):
            groups.append(({f"{key}/{name}": value for key, value in metrics.items()}, int(present.any())))
    return tuple(groups)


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
    evaluation: PolicyEvaluation,
    targets: Mapping[str, Any],
    args: ContinuousPolicyConfig,
    branches: Sequence[str] = (),
) -> ObjectiveParts:
    """The objective of one micro-batch from its evaluation and the ``targets`` its rows carry: ``advantages``, under
    ``loss_reduction: trajectory`` ``unit_weight``, and under the value estimator ``returns`` and ``old_values``. A
    unit's log-ratio against ``old_log_prob_source`` is masked before any exponent; a unit whose log-ratio is
    non-finite or past ``max_log_ratio`` enters no surrogate term and counts as refused. Every active unit's KL to the
    reference, where the evaluation holds one, takes the unit's trajectory weight too, and under ``kl_coef`` every
    active unit carries a gradient. ``branches`` are the evaluator's ``BRANCHES``, which an evaluation's
    ``unit_branch`` indexes: each unit clips at its branch's range, and the branch metrics are logged beside the
    pooled ones. Raises on an evaluation without the trainer's pre-update scores, which the rollout gap and the
    correction read, and on branch labels that do not fit ``branches``."""
    if evaluation.old_log_probs is None:
        raise ValueError(
            "clipped_policy_objective needs the trainer's pre-update old_log_probs on every batch: the trainer "
            "freezes them on each row before its first step"
        )
    low, high = _clip_bounds(evaluation, branches, args)
    units, rows = evaluation.unit_mask, evaluation.decision_mask
    log_ratio = evaluation.log_ratios(args.old_log_prob_source)
    usable = units & torch.isfinite(log_ratio) & (log_ratio.abs() <= args.max_log_ratio)
    log_ratio = torch.where(usable, log_ratio, torch.zeros_like(log_ratio))
    ratio = log_ratio.exp()
    advantages = targets["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
    surrogate, flat = _clipped_surrogate(ratio, advantages, low, high)
    gap = evaluation.unit_sums(evaluation.old_log_probs - evaluation.behavior_log_probs)
    if args.behavior_correction:
        # Both densities are the snapshot's, so the weight carries no gradient.
        surrogate = gap.exp() * surrogate
    weight = targets["unit_weight"].float().view_as(advantages) if args.loss_reduction == "trajectory" else None
    if weight is not None:
        surrogate = weight * surrogate
    policy_loss = _masked_mean(surrogate, usable)
    policy_sum = torch.where(usable, surrogate, torch.zeros_like(surrogate)).sum()
    approx_kl = ratio - 1 - log_ratio
    kept = ratio[usable].detach()
    carrying = usable & ~flat & (advantages != 0)
    levels = torch.tensor(list(_LOG_RATIO_QUANTILES.values()), device=ratio.device)
    quantiles = torch.quantile(log_ratio[usable].detach(), levels) if kept.numel() else torch.zeros_like(levels)
    usable_metrics = {
        "policy_loss": policy_loss.detach(),
        **_usable_unit_metrics(ratio, flat, approx_kl, usable),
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
        **_active_unit_metrics(units, usable, gap),
        "advantage": _masked_mean(targets["advantages"].float(), rows),
    }
    labels = evaluation.unit_branch
    branch_metrics = (
        () if labels is None else _branch_metrics(labels, branches, ratio, flat, approx_kl, units, usable, gap)
    )
    reference_sum = None
    if evaluation.reference_kl is not None:
        reference_kl = evaluation.unit_sums(evaluation.reference_kl)
        metrics["reference_kl"] = _masked_mean(reference_kl, units).detach()
        weighted = reference_kl if weight is None else weight * reference_kl
        reference_sum = torch.where(units, weighted, torch.zeros_like(weighted)).sum()
    counted = [(units & ~usable).sum(), carrying.sum(), (approx_kl * usable).sum().detach(), usable.sum()]
    if reference_sum is not None and args.kl_coef > 0:
        # The KL term reaches every active unit, whatever its advantage or clip.
        counted[1] = counted[1] + units.sum()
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
        reference_sum=reference_sum,
        value_sum=value_sum,
        metrics=metrics,
        usable_metrics=usable_metrics,
        usable_weight=int(kept.numel() > 0),
        branch_metrics=branch_metrics,
        counts=torch.stack([value.double() for value in counted]),
    )
