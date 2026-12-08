"""Demonstrations as GEM-4-VLA SFT rows: each decision point's payload, prepared as the rollout worker reads it, and the
next action chunk normalized with the policy's bounds, masked past the episode's end."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from halo.robotics.policies.demonstrated_decisions import demonstrated_decisions
from halo.robotics.policies.gem4.normalization import normalize
from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.schema import RobotTrajectory


def gem4_training_rows(
    trajectory: RobotTrajectory, policy: Gem4RobotPolicy, *, chunk_len: int, stride: int
) -> Iterator[dict[str, Any]]:
    """One row every ``stride`` steps. The target is clipped to [-1, 1] as the release was trained; a chunk cut short
    by the episode's end is zero-padded, and its ``action_mask`` keeps the padding out of the loss."""
    for decision in demonstrated_decisions(trajectory, stride=stride, chunk_len=chunk_len):
        steps = len(decision.actions)
        targets = np.zeros((chunk_len, decision.actions.shape[1]), dtype=np.float32)
        targets[:steps] = normalize(torch.from_numpy(decision.actions).float(), policy.action_bounds).numpy()
        yield {
            **policy.prepare(decision.context).payload,
            "actions": targets.tolist(),
            "action_mask": [index < steps for index in range(chunk_len)],
        }


class Gem4DemonstrationChunks(torch.utils.data.Dataset):
    """Rows of :func:`gem4_training_rows` in memory: a row names its frame files, so it stays small."""

    def __init__(self, rows: list[dict[str, Any]]):
        if not rows:
            raise ValueError("Gem4DemonstrationChunks needs at least one row; the split holds no demonstration steps")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


@dataclass(frozen=True)
class Gem4ChunkCollator:
    """Stacks rows into GEM-4's forward inputs through :func:`build_gem4_batch`, the builder the inference worker uses,
    plus the ``actions`` targets and their ``action_mask``."""

    tokenizer: PreTrainedTokenizerBase
    prompt_max_len: int

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = build_gem4_batch(self.tokenizer, rows, self.prompt_max_len)
        batch["actions"] = torch.tensor([row["actions"] for row in rows], dtype=torch.float32)
        batch["action_mask"] = torch.tensor([row["action_mask"] for row in rows], dtype=torch.bool)
        return batch
