"""The outer, per-rollout targets of decision rows, the same for every likelihood unit of a decision: GRPO's
group-relative advantage of the rollout, or the per-step rewards, the rollout's end and its index that GAE reads under
PPO."""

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
    """GRPO: the rows of every rollout, in order, each given its rollout's ``advantages`` and its position
    (``trajectory_index``) in place. ``advantages`` holds one value per rollout, as ``group_relative_advantages``
    gives them over the groups ``group_rollouts`` returns, flattened in their order."""
    _validate_one_per_rollout(rollout_rows, advantages, "advantages")
    rows = []
    for index, (rows_of_rollout, advantage) in enumerate(zip(rollout_rows, advantages.tolist(), strict=True)):
        for row in rows_of_rollout:
            row |= {"trajectory_index": index, "advantages": advantage}
            rows.append(row)
    return rows


def attach_gae_inputs(
    rollout_rows: Sequence[list[dict[str, Any]]], rewards: torch.Tensor, terminated: Sequence[bool]
) -> list[dict[str, Any]]:
    """PPO: the rows of every rollout, in order, each given its rollout's position (``trajectory_index``), whether it
    ``terminated``, and the reward of each primitive step its decision executed (``step_rewards``): the rollout's
    reward on the last executed step of its last decision and 0 on every other. GAE orders a rollout's rows by
    ``decisions_to_end``. Raises when a rollout's last decision executed no step to place the reward on."""
    _validate_one_per_rollout(rollout_rows, rewards, "rewards")
    if len(terminated) != len(rollout_rows):
        raise ValueError(f"terminated holds one flag per rollout: {len(rollout_rows)}, got {len(terminated)}")
    rows = []
    for index, (rows_of_rollout, reward, ended) in enumerate(
        zip(rollout_rows, rewards.tolist(), terminated, strict=True)
    ):
        for row in rows_of_rollout:
            step_rewards = [0.0] * row["executed_steps"]
            if row["decisions_to_end"] == 0:
                if not step_rewards:
                    raise ValueError(f"rollout {index}'s last decision executed no step for its reward to land on")
                step_rewards[-1] = reward
            row |= {"trajectory_index": index, "step_rewards": step_rewards, "terminated": bool(ended)}
            rows.append(row)
    return rows
