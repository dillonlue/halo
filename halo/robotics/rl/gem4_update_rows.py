"""Recorded GEM-4 decisions as policy-update rows: the input the worker acted on, rebuilt and checked against its
recorded digest, the chunk as sampled in the policy's normalized space with its recorded log-densities, and which of
its steps the environment executed, and the value-only row of the observation a rollout stopped on."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.policy_base import RobotPolicyBase
from halo.robotics.rl.recorded_likelihoods import prepare_after_last_step, prepare_recorded
from halo.robotics.schema import RobotTrajectory

# What the trainer and the advantage estimator attach to a row before training; the collator stacks what rows carry.
UPDATE_TARGETS = ("old_log_probs", "old_means", "old_log_std", "advantages", "returns", "old_values", "unit_weight")


def gem4_update_rows(trajectory: RobotTrajectory, policy: RobotPolicyBase, *, policy_version: int) -> list[dict]:
    """One row per sampled decision of a GEM-4 binding ``policy`` (RoboCasa's row or native LIBERO), its payload as
    ``policy`` prepares it. ``decisions_to_end`` counts the decisions after this one, so GAE can order a rollout's
    rows. Raises on a decision another policy version sampled, or one recorded without its sample."""
    rows = []
    for decision in trajectory.decisions:
        output = decision.output
        if output.policy_version != policy_version:
            raise ValueError(
                f"{trajectory.trajectory_id} decision {decision.decision_index} was sampled by policy version "
                f"{output.policy_version}, not {policy_version}: a synchronous round trains only on its own rollouts"
            )
        if output.policy_actions is None or output.action_log_probs is None:
            raise ValueError(
                f"{trajectory.trajectory_id} decision {decision.decision_index} recorded no sample: collect with "
                "--temperature above 0"
            )
        chunk = len(output.policy_actions)
        rows.append(
            {
                **prepare_recorded(policy, trajectory, decision).payload,
                "policy_actions": [list(step) for step in output.policy_actions],
                "rollout_log_probs": [list(step) for step in output.action_log_probs],
                "action_mask": [step < decision.executed_steps for step in range(chunk)],
                "decisions_to_end": len(trajectory.decisions) - 1 - decision.decision_index,
            }
        )
    return rows


def gem4_bootstrap_row(trajectory: RobotTrajectory, policy: RobotPolicyBase) -> dict:
    """The policy's input at the observation the rollout stopped on, after its last executed step, beside a chunk of
    zeros none of whose steps ran: a row the policy's value is read from and no ratio is taken over."""
    chunk = trajectory.decisions[-1].output.policy_actions
    unsampled = [[0.0] * len(chunk[0]) for _ in chunk]
    return {
        **prepare_after_last_step(policy, trajectory).payload,
        "policy_actions": unsampled,
        "rollout_log_probs": unsampled,
        "action_mask": [False] * len(chunk),
    }


@dataclass(frozen=True)
class Gem4UpdateCollator:
    """Stacks update rows into GEM-4's forward inputs through ``build_batch(tokenizer, rows, prompt_max_len)``, the
    builder the inference worker uses (by default :func:`build_gem4_batch`, RoboCasa's), plus the recorded sample, the
    worker's log-densities of it, the executed-step mask and whatever the trainer attached. With ``batch_size`` set, a
    short batch is padded to it with copies of its last row that execute no step, the shape the worker sampled at;
    ``row_mask`` marks the real rows. ``element_mask`` ``[B, T, D]`` marks the executed steps' elements in the
    dimensions ``scored_dims`` keeps, every dimension when it is None."""

    tokenizer: PreTrainedTokenizerBase
    prompt_max_len: int
    batch_size: int | None = None
    scored_dims: tuple[bool, ...] | None = None
    build_batch: Callable[..., dict[str, torch.Tensor]] = build_gem4_batch

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        real = len(rows)
        if self.batch_size is not None:
            if real > self.batch_size:
                raise ValueError(f"Gem4UpdateCollator pads to batch_size={self.batch_size}, got {real} rows")
            padding = {**rows[-1], "action_mask": [False] * len(rows[-1]["action_mask"])}
            rows = rows + [padding] * (self.batch_size - real)
        batch = self.build_batch(self.tokenizer, rows, self.prompt_max_len)
        batch["policy_actions"] = torch.tensor([row["policy_actions"] for row in rows], dtype=torch.float32)
        batch["rollout_log_probs"] = torch.tensor([row["rollout_log_probs"] for row in rows], dtype=torch.float32)
        batch["action_mask"] = torch.tensor([row["action_mask"] for row in rows], dtype=torch.bool)
        dims = batch["policy_actions"].shape[-1]
        scored = torch.tensor(self.scored_dims if self.scored_dims is not None else (True,) * dims)
        batch["element_mask"] = batch["action_mask"].unsqueeze(-1) & scored
        for target in UPDATE_TARGETS:
            if target in rows[0]:
                batch[target] = torch.tensor([row[target] for row in rows], dtype=torch.float32)
        batch["row_mask"] = torch.arange(len(rows)) < real
        return batch
