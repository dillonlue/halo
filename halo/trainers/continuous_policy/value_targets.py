"""PPO's targets for a continuous policy: GAE over each rollout's decisions with the value head's estimates from before
the update, discounted per primitive step or per decision and continued from a value where the horizon cut the
rollout, then normalized over every row of the update, as RLinf's embodied PPO normalizes them."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from halo.configs.continuous_policy import DiscountUnit, Truncation

# RLinf's epsilon in the batch normalization of the advantages (rlinf/algorithms/advantages.py).
ADVANTAGE_STD_EPS = 1e-6


def generalized_advantages(
    rewards: torch.Tensor, values: torch.Tensor, discounts: torch.Tensor, *, gae_lambda: float, bootstrap_value: float
) -> torch.Tensor:
    """GAE over one rollout's decisions in order, in its semi-Markov form: decision ``t`` earns ``rewards[t]`` and
    discounts the value after it by ``discounts[t]``, so ``A_t = delta_t + discounts[t] * gae_lambda * A_{t+1}``. The
    last decision continues from ``bootstrap_value``, 0 for a rollout that terminated."""
    advantages = torch.zeros_like(values)
    running = torch.zeros((), dtype=values.dtype)
    next_value = torch.tensor(bootstrap_value, dtype=values.dtype)
    for step in reversed(range(values.numel())):
        delta = rewards[step] + discounts[step] * next_value - values[step]
        running = delta + discounts[step] * gae_lambda * running
        advantages[step] = running
        next_value = values[step]
    return advantages


def _decision_return(step_rewards: Sequence[float], discount: float, unit: DiscountUnit) -> tuple[float, float]:
    """What a decision earns over the primitive steps it executed, and the discount on the value after it."""
    if unit == "decision":
        return float(sum(step_rewards)), discount
    return sum(reward * discount**step for step, reward in enumerate(step_rewards)), discount ** len(step_rewards)


def _target_diagnostics(
    values: torch.Tensor, returns: torch.Tensor, advantages: torch.Tensor, bootstrapped: int, rollouts: int
) -> dict[str, float]:
    """The explained variance of the returns by the values from before the update (NaN when the returns do not vary),
    the spread of both, the spread of the advantages before normalization and the share of rollouts continued from a
    value."""
    returns_variance = returns.var(correction=0)
    explained = 1 - (returns - values).var(correction=0) / returns_variance if returns_variance > 0 else float("nan")
    return {
        "explained_variance": float(explained),
        "value_target_mean": float(returns.mean()),
        "value_target_std": float(returns.std(correction=0)),
        "value_target_min": float(returns.min()),
        "value_target_max": float(returns.max()),
        "old_value_mean": float(values.mean()),
        "old_value_std": float(values.std(correction=0)),
        "advantage_std_raw": float(advantages.std(correction=0)),
        "bootstrapped_rollouts": bootstrapped / rollouts,
    }


def attach_value_targets(
    rows: Sequence[dict[str, Any]],
    values: Sequence[float],
    bootstrap_values: Mapping[int, float],
    *,
    discount: float,
    gae_lambda: float,
    discount_unit: DiscountUnit,
    truncation: Truncation,
) -> dict[str, float]:
    """Set each row's ``old_values`` (``values``, in row order), ``advantages`` and ``returns`` in place, and return
    the targets' diagnostics. A row names its rollout (``trajectory_index``), its place from the end
    (``decisions_to_end``), what each primitive step it executed earned (``step_rewards``) and whether its rollout
    terminated (``terminated``). Under ``truncation: bootstrap`` a rollout that did not terminate continues from
    ``bootstrap_values[trajectory_index]``, the value of the observation it stopped on; raises when that is missing."""
    by_rollout: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_rollout[row["trajectory_index"]].append(index)
    advantages = torch.zeros(len(rows))
    bootstrapped = 0
    for rollout, indices in by_rollout.items():
        ordered = sorted(indices, key=lambda index: -rows[index]["decisions_to_end"])
        earned, discounts = zip(
            *(_decision_return(rows[index]["step_rewards"], discount, discount_unit) for index in ordered), strict=True
        )
        bootstrap_value = 0.0
        if truncation == "bootstrap" and not rows[ordered[-1]]["terminated"]:
            if rollout not in bootstrap_values:
                raise ValueError(
                    f"rollout {rollout} ran out its horizon and has no bootstrap value: pass the value-only row of the "
                    "observation it stopped on, or set truncation: terminal"
                )
            bootstrap_value, bootstrapped = float(bootstrap_values[rollout]), bootstrapped + 1
        advantages[ordered] = generalized_advantages(
            torch.tensor(earned),
            torch.tensor([float(values[index]) for index in ordered]),
            torch.tensor(discounts),
            gae_lambda=gae_lambda,
            bootstrap_value=bootstrap_value,
        )
    old_values = torch.tensor([float(value) for value in values])
    returns = advantages + old_values
    spread = advantages.std() if advantages.numel() > 1 else torch.zeros(())
    normalized = (advantages - advantages.mean()) / (spread + ADVANTAGE_STD_EPS)
    for index, row in enumerate(rows):
        row["old_values"] = float(values[index])
        row["returns"] = float(returns[index])
        row["advantages"] = float(normalized[index])
    return _target_diagnostics(old_values, returns, advantages, bootstrapped, len(by_rollout))
