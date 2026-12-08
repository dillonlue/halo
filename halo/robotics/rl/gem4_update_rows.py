"""Recorded GEM-4 decisions as policy-update rows: the input the worker acted on, rebuilt and checked against its
recorded digest, the chunk as sampled in the policy's normalized space with its recorded log-densities, and which of
its steps the environment executed."""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.rl.recorded_likelihoods import prepare_recorded
from halo.robotics.schema import RobotTrajectory

# What the trainer and the advantage estimator attach to a row before training; the collator stacks what rows carry.
UPDATE_TARGETS = ("old_log_probs", "advantages", "returns", "old_values")


def gem4_update_rows(trajectory: RobotTrajectory, policy: Gem4RobotPolicy, *, policy_version: int) -> list[dict]:
    """One row per sampled decision. ``decisions_to_end`` counts the decisions after this one, so GAE can order a
    rollout's rows. Raises on a decision another policy version sampled, or one recorded without its sample."""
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


@dataclass(frozen=True)
class Gem4UpdateCollator:
    """Stacks update rows into GEM-4's forward inputs through :func:`build_gem4_batch`, the builder the inference
    worker uses, plus the recorded sample, the worker's log-densities of it, the executed-step mask and whatever the
    trainer attached."""

    tokenizer: PreTrainedTokenizerBase
    prompt_max_len: int

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = build_gem4_batch(self.tokenizer, rows, self.prompt_max_len)
        batch["policy_actions"] = torch.tensor([row["policy_actions"] for row in rows], dtype=torch.float32)
        batch["rollout_log_probs"] = torch.tensor([row["rollout_log_probs"] for row in rows], dtype=torch.float32)
        batch["action_mask"] = torch.tensor([row["action_mask"] for row in rows], dtype=torch.bool)
        for target in UPDATE_TARGETS:
            if target in rows[0]:
                batch[target] = torch.tensor([row[target] for row in rows], dtype=torch.float32)
        return batch
