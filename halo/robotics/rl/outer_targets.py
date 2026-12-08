"""The outer, per-rollout targets of decision rows, the same for every likelihood unit of a decision: GRPO's
group-relative advantage of the rollout, or the rewards and rollout index GAE reads under PPO."""

from collections.abc import Sequence
from typing import Any

import torch


def _validate_one_per_rollout(
    rollout_rows: Sequence[list[dict[str, Any]]], per_rollout: torch.Tensor, name: str
) -> None:
    if per_rollout.shape != (len(rollout_rows),):
        raise ValueError(f"{name} holds one value per rollout: [{len(rollout_rows)}], got {list(per_rollout.shape)}")


def attach_group_advantages(
    rollout_rows: Sequence[list[dict[str, Any]]], advantages: torch.Tensor
) -> list[dict[str, Any]]:
    """GRPO: the rows of every rollout, in order, each given its rollout's ``advantages`` in place. ``advantages``
    holds one value per rollout, as ``group_relative_advantages`` gives them over the groups ``group_rollouts``
    returns, flattened in their order."""
    _validate_one_per_rollout(rollout_rows, advantages, "advantages")
    rows = []
    for rows_of_rollout, advantage in zip(rollout_rows, advantages.tolist(), strict=True):
        for row in rows_of_rollout:
            row["advantages"] = advantage
            rows.append(row)
    return rows


def attach_gae_inputs(rollout_rows: Sequence[list[dict[str, Any]]], rewards: torch.Tensor) -> list[dict[str, Any]]:
    """PPO: the rows of every rollout, in order, each naming its rollout by position (``trajectory_index``), with
    ``rewards`` the rollout's reward on its last decision and 0 on the others; GAE orders them by
    ``decisions_to_end``."""
    _validate_one_per_rollout(rollout_rows, rewards, "rewards")
    rows = []
    for index, (rows_of_rollout, reward) in enumerate(zip(rollout_rows, rewards.tolist(), strict=True)):
        for row in rows_of_rollout:
            row |= {"trajectory_index": index, "rewards": reward if row["decisions_to_end"] == 0 else 0.0}
            rows.append(row)
    return rows
