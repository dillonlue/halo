"""The continuous-policy objective on GEM-4's Gaussian chunk density, stated directly over the policy's ``[B, T, D]``
elements without the ``PolicyEvaluation`` seam: the reference whose loss, unit log-ratios, metrics, trajectory weights
and gradients the trainer equals bit for bit."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.robotics.policies.gem4.action_distribution import gaussian_kl, gaussian_log_density
from halo.robotics.rl.gem4_evaluation import policy_forward_inputs


@dataclass(frozen=True)
class ReferenceObjective:
    """The loss, each unit's log-ratio before the usable mask, the metrics stored at weight 1, the metrics read over
    usable units with their weight, the step's verdict counts, and the batch's units and real rows."""

    loss: torch.Tensor
    log_ratio: torch.Tensor
    metrics: dict[str, torch.Tensor]
    usable_metrics: dict[str, torch.Tensor]
    usable_weight: int
    counts: torch.Tensor
    unit_count: int
    row_count: int


def _unit_mask(elements: torch.Tensor, level: str) -> torch.Tensor:
    if level == "element":
        return elements
    return elements.any(-1) if level == "action" else elements.flatten(1).any(-1)


def _unit_sums(values: torch.Tensor, elements: torch.Tensor, level: str) -> torch.Tensor:
    kept = torch.where(elements, values, torch.zeros((), dtype=values.dtype, device=values.device))
    if level == "element":
        return kept
    return kept.sum(-1) if level == "action" else kept.flatten(1).sum(-1)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def reference_trajectory_unit_weights(rows: list[dict[str, Any]], level: str) -> list[float]:
    """A row's unit is a row with an executed step at ``chunk`` level and an executed step below it."""
    units = [int(any(row["action_mask"])) if level == "chunk" else sum(row["action_mask"]) for row in rows]
    per_trajectory: Counter = Counter()
    for row, count in zip(rows, units, strict=True):
        per_trajectory[row["trajectory_index"]] += count
    mean = sum(units) / len(per_trajectory)
    return [
        mean / per_trajectory[row["trajectory_index"]] if count else 0.0
        for row, count in zip(rows, units, strict=True)
    ]


def reference_gaussian_objective(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    args: ContinuousPolicyConfig,
    *,
    num_items_in_batch: torch.Tensor | None = None,
    scale: float = 1.0,
) -> ReferenceObjective:
    """``inputs`` scored by ``model``'s forward and divided by the step's ``num_items_in_batch`` (units, rows) times
    ``scale``, or by the batch's own counts at scale 1."""
    level = args.logprob_level
    outputs = model(**policy_forward_inputs(inputs), perturb_head_input=False)
    mean, log_std = outputs.mean_actions.float(), outputs.action_log_std
    elements, rows = inputs["element_mask"], inputs["row_mask"]
    actions = torch.where(elements, inputs["policy_actions"], torch.zeros_like(inputs["policy_actions"]))
    scored = gaussian_log_density(actions, mean, log_std)
    behavior, trainer_old = inputs["rollout_log_probs"].float(), inputs["old_log_probs"].float()
    denominator = behavior if args.old_log_prob_source == "behavior" else trainer_old
    units = _unit_mask(elements, level)
    unmasked = _unit_sums(scored - denominator, elements, level)
    usable = units & torch.isfinite(unmasked) & (unmasked.abs() <= args.max_log_ratio)
    log_ratio = torch.where(usable, unmasked, torch.zeros_like(unmasked))
    ratio = log_ratio.exp()
    advantages = inputs["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
    low, high = 1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high
    surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(low, high))
    flat = ((advantages > 0) & (ratio > high)) | ((advantages < 0) & (ratio < low))
    gap = _unit_sums(trainer_old - behavior, elements, level)
    if args.behavior_correction:
        surrogate = gap.exp() * surrogate
    if args.loss_reduction == "trajectory":
        surrogate = inputs["unit_weight"].float().view_as(advantages) * surrogate
    if num_items_in_batch is None:
        unit_total, row_total, scale = float(units.sum()), float(rows.sum()), 1.0
    else:
        unit_total, row_total = num_items_in_batch.tolist()
    policy_loss = _masked_mean(surrogate, usable)
    loss = torch.where(usable, surrogate, torch.zeros_like(surrogate)).sum() * scale / max(unit_total, 1.0)
    approx_kl = ratio - 1 - log_ratio
    kl = gaussian_kl(inputs["old_means"].float(), inputs["old_log_std"].float().unsqueeze(1), mean, log_std)
    kept = ratio[usable].detach()
    carrying = usable & ~flat & (advantages != 0)
    levels = torch.tensor([0.01, 0.5, 0.99], device=ratio.device)
    quantiles = torch.quantile(log_ratio[usable].detach(), levels) if kept.numel() else torch.zeros_like(levels)
    usable_metrics = {
        "policy_loss": policy_loss.detach(),
        "ratio": _masked_mean(ratio, usable).detach(),
        "clip_fraction": _masked_mean(flat.float(), usable).detach(),
        "approx_kl": _masked_mean(approx_kl, usable).detach(),
        "ess_fraction": kept.sum().square() / (kept.numel() * kept.square().sum())
        if kept.numel()
        else torch.ones((), device=ratio.device),
        **dict(zip(("log_ratio_p01", "log_ratio_p50", "log_ratio_p99"), quantiles, strict=True)),
    }
    metrics = {
        "analytic_kl": _masked_mean(_unit_sums(kl, elements, level), units).detach(),
        "refused_units": (units & ~usable).sum().float(),
        "rollout_gap": _masked_mean(gap.abs(), units).detach(),
        "advantage": _masked_mean(inputs["advantages"].float(), rows),
    }
    counted = [(units & ~usable).sum(), carrying.sum(), (approx_kl * usable).sum().detach(), usable.sum()]
    if args.advantage_estimator == "value":
        values, returns = outputs.state_values.float(), inputs["returns"].float()
        old_values = inputs["old_values"].float()
        moved = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
        per_row = torch.maximum(
            F.huber_loss(values, returns, reduction="none", delta=args.value_huber_delta),
            F.huber_loss(moved, returns, reduction="none", delta=args.value_huber_delta),
        )
        value_loss = _masked_mean(per_row, rows)
        row_sum = torch.where(rows, per_row, torch.zeros_like(per_row)).sum()
        loss = loss + args.value_loss_coef * row_sum * scale / max(row_total, 1.0)
        counted[1] = counted[1] + rows.sum()
        metrics |= {"value_loss": value_loss.detach(), "value": _masked_mean(values, rows).detach()}
    return ReferenceObjective(
        loss=loss,
        log_ratio=unmasked,
        metrics=metrics,
        usable_metrics=usable_metrics,
        usable_weight=int(kept.numel() > 0),
        counts=torch.stack([value.double() for value in counted]),
        unit_count=int(units.sum()),
        row_count=int(rows.sum()),
    )
