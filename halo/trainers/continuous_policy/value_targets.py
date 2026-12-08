"""PPO's targets for a continuous policy: GAE over each rollout's decisions with the value head's estimates from before
the update, then normalized over every row of the update, as RLinf's embodied PPO normalizes them."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch

# RLinf's epsilon in the batch normalization of the advantages (rlinf/algorithms/advantages.py).
ADVANTAGE_STD_EPS = 1e-6


def generalized_advantages(
    rewards: torch.Tensor, values: torch.Tensor, *, discount: float, gae_lambda: float
) -> torch.Tensor:
    """GAE over one rollout's decisions in order. The rollout ends terminal, so its last decision bootstraps from 0."""
    advantages = torch.zeros_like(values)
    running = torch.zeros((), dtype=values.dtype)
    next_value = torch.zeros((), dtype=values.dtype)
    for step in reversed(range(values.numel())):
        delta = rewards[step] + discount * next_value - values[step]
        running = delta + discount * gae_lambda * running
        advantages[step] = running
        next_value = values[step]
    return advantages


def attach_value_targets(
    rows: Sequence[dict[str, Any]], values: Sequence[float], *, discount: float, gae_lambda: float
) -> None:
    """Set each row's ``old_values`` (``values``, in row order), ``advantages`` and ``returns`` in place. A row names
    its rollout (``trajectory_index``), its place from the end (``decisions_to_end``) and its reward (``rewards``)."""
    by_rollout: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_rollout[row["trajectory_index"]].append(index)
    advantages = torch.zeros(len(rows))
    for indices in by_rollout.values():
        ordered = sorted(indices, key=lambda index: -rows[index]["decisions_to_end"])
        advantages[ordered] = generalized_advantages(
            torch.tensor([float(rows[index]["rewards"]) for index in ordered]),
            torch.tensor([float(values[index]) for index in ordered]),
            discount=discount,
            gae_lambda=gae_lambda,
        )
    returns = advantages + torch.tensor([float(value) for value in values])
    spread = advantages.std() if advantages.numel() > 1 else torch.zeros(())
    normalized = (advantages - advantages.mean()) / (spread + ADVANTAGE_STD_EPS)
    for index, row in enumerate(rows):
        row["old_values"] = float(values[index])
        row["returns"] = float(returns[index])
        row["advantages"] = float(normalized[index])
