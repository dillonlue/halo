"""The continuous-action policy update over recorded rollouts: PPO's clipped surrogate on the ratio of a sampled action
chunk's log-density, with GRPO's group-relative advantages or PPO's GAE and a clipped value loss, after RLinf's
embodied PPO and GRPO (rlinf/algorithms/losses.py)."""

import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback

from halo.configs.continuous_policy import ContinuousPolicyConfig, LogprobLevel
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.continuous_policy.behavior_snapshot import (
    build_behavior_snapshot,
    restore_behavior_snapshot,
    save_behavior_snapshot,
    snapshot_settings,
)
from halo.trainers.continuous_policy.value_targets import attach_value_targets
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin

# Batch fields the update reads; every other field of a batch is an input of the policy's forward.
UPDATE_FIELDS = (
    "policy_actions",
    "rollout_log_probs",
    "old_log_probs",
    "action_mask",
    "advantages",
    "returns",
    "old_values",
)


def policy_forward_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value for name, value in batch.items() if name not in UPDATE_FIELDS}


def _at_level(
    new: torch.Tensor, old: torch.Tensor, executed: torch.Tensor, level: LogprobLevel
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """New and old log-densities ``[B, T, D]`` summed to one per ``level`` unit, over executed steps only, with the
    mask of units that hold an executed step."""
    element_mask = executed.unsqueeze(-1).expand_as(new)
    if level == "element":
        return new, old, element_mask
    weights = element_mask.to(new.dtype)
    new, old = (new * weights).sum(-1), (old * weights).sum(-1)
    if level == "action":
        return new, old, executed
    return new.sum(-1), old.sum(-1), executed.any(-1)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


class ContinuousPolicyTrainer(StoredMetricsMixin, DistributedTrainerMixin, Trainer):
    """Over rows of recorded decisions: the policy's forward inputs, the sample as drawn (``policy_actions``
    ``[T, D]``), the inference worker's per-element log-densities of it (``rollout_log_probs``) and the executed steps
    (``action_mask``). Under ``advantage_estimator: group`` a row carries its ``advantages``; under ``value`` it names
    its rollout (``trajectory_index``), its place from the end (``decisions_to_end``) and its reward (``rewards``).
    The policy's forward takes ``actions`` and ``perturb_head_input`` and returns per-element ``log_probs``, and
    ``state_values`` under the value estimator."""

    POLICY_GRADIENT_LOSS = True
    LOSS_IS_OWN_MEAN = True
    PP_REFUSAL = (
        "GEM-4-VLA's action head reads hidden states from decoder layers across the whole stack, so no pipeline stage "
        "holds what its log-densities need"
    )

    def __init__(
        self,
        model: PreTrainedModel | nn.Module,
        args: ContinuousPolicyConfig,
        data_collator,
        train_dataset: Dataset,
        processing_class: PreTrainedTokenizerBase | None = None,
        callbacks: list[TrainerCallback] | None = None,
        parallelism_config: ParallelismConfig = None,
        **kwargs,
    ):
        dist_kwargs = self._init_distributed_config(
            kwargs, training_args=args, parallelism_config=parallelism_config, model=model
        )
        model = dist_kwargs.pop("model")
        needed = ("advantages",) if args.advantage_estimator == "group" else ("trajectory_index", "rewards")
        missing = [name for name in needed if any(name not in train_dataset[i] for i in range(len(train_dataset)))]
        if missing:
            raise ValueError(
                f"advantage_estimator={args.advantage_estimator!r} reads {list(needed)} on every row; missing {missing}"
            )
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            **dist_kwargs,
        )
        self._configure_distributed_modes()

    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """COLLECTIVE. Before the first step, score every row with the weights the rollouts came from and freeze the
        result as the behavior snapshot beside the checkpoints. A resume, whose ``resume_from_checkpoint`` arrives
        resolved to the checkpoint's path, restores the snapshot of that checkpoint's run instead, since the weights
        it loads are partly trained."""
        rows = [self.train_dataset[index] for index in range(len(self.train_dataset))]
        settings = snapshot_settings(self.args)
        if resume_from_checkpoint is not None:
            source = os.path.dirname(os.path.abspath(resume_from_checkpoint))
            restore_behavior_snapshot(rows, source, settings)
            if source != os.path.abspath(self.args.output_dir):
                save_behavior_snapshot(self.args.output_dir, build_behavior_snapshot(rows, settings))
        else:
            self._score_before_update(rows)
            save_behavior_snapshot(self.args.output_dir, build_behavior_snapshot(rows, settings))
        return super()._inner_training_loop(batch_size, args, resume_from_checkpoint, trial, ignore_keys_for_eval)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """The mean clipped surrogate over this batch's units, plus the weighted value loss under the value
        estimator; the forward drops the head's train-time input noise, so a sample scores as it was drawn."""
        args = self.args
        outputs = model(**policy_forward_inputs(inputs), actions=inputs["policy_actions"], perturb_head_input=False)
        executed = inputs["action_mask"]
        new, old, mask = _at_level(
            outputs.log_probs.float(), inputs["old_log_probs"].float(), executed, args.logprob_level
        )
        _, rollout, _ = _at_level(
            outputs.log_probs.float(), inputs["rollout_log_probs"].float(), executed, args.logprob_level
        )
        log_ratio = new - old
        ratio = log_ratio.exp()
        advantages = inputs["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
        clipped = ratio.clamp(1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high)
        policy_loss = _masked_mean(torch.maximum(-advantages * ratio, -advantages * clipped), mask)
        loss = policy_loss
        metrics = {
            "policy_loss": policy_loss.detach(),
            "ratio": _masked_mean(ratio, mask).detach(),
            "clip_fraction": _masked_mean((ratio != clipped).float(), mask).detach(),
            "approx_kl": _masked_mean(ratio - 1 - log_ratio, mask).detach(),
            "rollout_gap": _masked_mean((old - rollout).abs(), mask).detach(),
            "advantage": inputs["advantages"].float().mean(),
        }
        if args.advantage_estimator == "value":
            values, returns = outputs.state_values.float(), inputs["returns"].float()
            old_values = inputs["old_values"].float()
            moved = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
            value_loss = torch.maximum(
                F.huber_loss(values, returns, reduction="none", delta=args.value_huber_delta),
                F.huber_loss(moved, returns, reduction="none", delta=args.value_huber_delta),
            ).mean()
            loss = loss + args.value_loss_coef * value_loss
            metrics |= {"value_loss": value_loss.detach(), "value": values.mean().detach()}
        self.store_metrics(metrics, train_eval="train")
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def _score_before_update(self, rows: list[dict[str, Any]]) -> None:
        """COLLECTIVE. Every rank runs every row, in order, through the wrapped model in training's batch size and
        mode: the ratio's old log-densities, as verl and molt take them from the trainer rather than the rollout
        engine, and under the value estimator the values GAE reads."""
        self.model.train()
        size, values = self.args.per_device_train_batch_size, []
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                outputs = self.model(
                    **policy_forward_inputs(batch), actions=batch["policy_actions"], perturb_head_input=False
                )
            for row, log_probs in zip(chunk, outputs.log_probs.float().cpu(), strict=True):
                row["old_log_probs"] = log_probs.tolist()
            if self.args.advantage_estimator == "value":
                values.extend(outputs.state_values.float().cpu().tolist())
        if self.args.advantage_estimator == "value":
            attach_value_targets(rows, values, discount=self.args.discount, gae_lambda=self.args.gae_lambda)
