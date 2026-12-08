"""The continuous-action policy update over recorded rollouts: PPO's clipped surrogate on the ratio of a sampled action
chunk's log-density, with GRPO's group-relative advantages or PPO's GAE and a clipped value loss, after RLinf's
embodied PPO and GRPO (rlinf/algorithms/losses.py)."""

import logging
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset
from transformers import PreTrainedConfig, PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback

from halo.configs.continuous_policy import ContinuousPolicyConfig, LogprobLevel
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.policies.gem4.action_distribution import gaussian_log_density
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.continuous_policy.behavior_snapshot import (
    build_behavior_snapshot,
    restore_behavior_snapshot,
    save_behavior_snapshot,
    snapshot_settings,
)
from halo.trainers.continuous_policy.value_targets import attach_value_targets
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin

logger = logging.getLogger(__name__)

# torch's dropout modules: a training forward through any with p above 0 draws a new mask.
_DROPOUT_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)

# Batch fields the update reads; every other field of a batch is an input of the policy's forward.
UPDATE_FIELDS = (
    "policy_actions",
    "rollout_log_probs",
    "old_log_probs",
    "action_mask",
    "row_mask",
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


def _largest(values: torch.Tensor) -> float:
    """The largest value, infinite where any is not finite."""
    if not values.numel():
        return 0.0
    return float(torch.where(torch.isfinite(values), values, torch.full_like(values, float("inf"))).max())


def _reject_train_mode_noise(model: nn.Module) -> None:
    """Raises on dropout the training forward would draw: the update scores every sample in training mode, so a
    dropout would score it at another density than the worker computed, and at another one on every pass."""
    config = getattr(model, "config", None)
    configs = (
        [] if config is None else [config, *(v for v in vars(config).values() if isinstance(v, PreTrainedConfig))]
    )
    active = [
        f"{name} (p={module.p})"
        for name, module in model.named_modules()
        if isinstance(module, _DROPOUT_MODULES) and module.p
    ]
    active += [
        f"{type(owner).__name__}.{key}={value}"
        for owner in configs
        for key, value in vars(owner).items()
        if "dropout" in key and isinstance(value, float) and value > 0
    ]
    if active:
        raise ValueError(
            f"ContinuousPolicyTrainer scores each recorded sample in training mode, where dropout is active: "
            f"{active}. Set every dropout of the policy to 0"
        )


class ContinuousPolicyTrainer(StoredMetricsMixin, DistributedTrainerMixin, Trainer):
    """Over rows of recorded decisions: the policy's forward inputs, the sample as drawn (``policy_actions``
    ``[T, D]``), the inference worker's per-element log-densities of it (``rollout_log_probs``) and the executed steps
    (``action_mask``). Under ``advantage_estimator: group`` a row carries its ``advantages``; under ``value`` it names
    its rollout (``trajectory_index``), its place from the end (``decisions_to_end``) and its reward (``rewards``).
    A batch's ``row_mask`` marks the rows that are not padding. The policy's forward takes ``perturb_head_input`` and
    returns ``mean_actions`` and the Gaussian's ``action_log_std``, and ``state_values`` under the value estimator."""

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
        _reject_train_mode_noise(model)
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
            self._verify_behavior_parity(rows)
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
        estimator. The forward returns the Gaussian's mean and log standard deviation, and the recorded sample is scored
        against them in fp32 outside it, where a sharded model's cast of its inputs cannot round the sample. The
        forward drops the head's train-time input noise, so a sample scores as it was drawn."""
        args = self.args
        outputs = model(**policy_forward_inputs(inputs), perturb_head_input=False)
        scored = gaussian_log_density(inputs["policy_actions"], outputs.mean_actions, outputs.action_log_std)
        executed, rows = inputs["action_mask"], inputs["row_mask"]
        denominator = inputs["rollout_log_probs" if args.old_log_prob_source == "behavior" else "old_log_probs"]
        new, old, mask = _at_level(scored, denominator.float(), executed, args.logprob_level)
        _, trainer_old, _ = _at_level(scored, inputs["old_log_probs"].float(), executed, args.logprob_level)
        _, behavior, _ = _at_level(scored, inputs["rollout_log_probs"].float(), executed, args.logprob_level)
        log_ratio = new - old
        ratio = log_ratio.exp()
        advantages = inputs["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
        clipped = ratio.clamp(1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high)
        surrogate = torch.maximum(-advantages * ratio, -advantages * clipped)
        if args.behavior_correction:
            # Both densities are the snapshot's, so the weight carries no gradient.
            surrogate = (trainer_old - behavior).exp() * surrogate
        policy_loss = _masked_mean(surrogate, mask)
        loss = policy_loss
        metrics = {
            "policy_loss": policy_loss.detach(),
            "ratio": _masked_mean(ratio, mask).detach(),
            "clip_fraction": _masked_mean((ratio != clipped).float(), mask).detach(),
            "approx_kl": _masked_mean(ratio - 1 - log_ratio, mask).detach(),
            "rollout_gap": _masked_mean((trainer_old - behavior).abs(), mask).detach(),
            "advantage": _masked_mean(inputs["advantages"].float(), rows),
        }
        if args.advantage_estimator == "value":
            values, returns = outputs.state_values.float(), inputs["returns"].float()
            old_values = inputs["old_values"].float()
            moved = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
            value_loss = _masked_mean(
                torch.maximum(
                    F.huber_loss(values, returns, reduction="none", delta=args.value_huber_delta),
                    F.huber_loss(moved, returns, reduction="none", delta=args.value_huber_delta),
                ),
                rows,
            )
            loss = loss + args.value_loss_coef * value_loss
            metrics |= {"value_loss": value_loss.detach(), "value": _masked_mean(values, rows).detach()}
        self.store_metrics(metrics, train_eval="train")
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def _score_before_update(self, rows: list[dict[str, Any]]) -> None:
        """COLLECTIVE. Every rank runs every row, in order, through the wrapped model at training's batch shape and in
        its mode: each sample's pre-update log-densities, which the parity gate holds against the worker's and
        ``old_log_prob_source: trainer`` divides by, and under the value estimator the values GAE reads."""
        self.model.train()
        size, values = self.args.per_device_train_batch_size, []
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                outputs = self.model(**policy_forward_inputs(batch), perturb_head_input=False)
            scored = gaussian_log_density(batch["policy_actions"], outputs.mean_actions, outputs.action_log_std)
            for row, log_probs in zip(chunk, scored[: len(chunk)].cpu(), strict=True):
                row["old_log_probs"] = log_probs.tolist()
            if self.args.advantage_estimator == "value":
                values.extend(outputs.state_values[: len(chunk)].float().cpu().tolist())
        if self.args.advantage_estimator == "value":
            attach_value_targets(rows, values, discount=self.args.discount, gae_lambda=self.args.gae_lambda)

    def _verify_behavior_parity(self, rows: list[dict[str, Any]]) -> None:
        """COLLECTIVE. Log the largest gap between the trainer's pre-update log-densities and the worker's, per
        executed element and per ratio unit. Under the behavior denominator or its correction, raise on every rank when
        either exceeds ``behavior_gap_tolerance``."""
        args = self.args
        executed = torch.tensor([row["action_mask"] for row in rows], dtype=torch.bool)
        trainer, behavior = (
            torch.tensor([row[name] for row in rows], dtype=torch.float32)
            for name in ("old_log_probs", "rollout_log_probs")
        )
        element_gap = _largest((trainer - behavior).abs()[executed])
        trainer_units, behavior_units, units = _at_level(trainer, behavior, executed, args.logprob_level)
        unit_gap = _largest((trainer_units - behavior_units).abs()[units])
        gated = args.old_log_prob_source == "behavior" or args.behavior_correction
        if is_global_main_process():
            logger.info(
                f"Behavior parity over {len(rows)} decisions: the trainer's pre-update log-densities sit at most "
                f"{element_gap:.3g} nats per element and {unit_gap:.3g} per {args.logprob_level} from the worker's "
                f"(behavior_gap_tolerance {args.behavior_gap_tolerance}{'' if gated else ', not enforced'})."
            )
        reason = None
        if gated and max(element_gap, unit_gap) > args.behavior_gap_tolerance:
            reason = (
                f"The trainer scores the recorded samples up to {element_gap:.3g} nats per element and {unit_gap:.3g} "
                f"per {args.logprob_level} from the densities the worker recorded, past behavior_gap_tolerance="
                f"{args.behavior_gap_tolerance}, so the worker's densities are no denominator for this policy. Update "
                "the checkpoint that sampled, at the worker's dtype, attention kernel and batch shape; or set "
                "old_log_prob_source: trainer, with behavior_correction and a tolerance that admits the gap"
            )
        reject_across_ranks(reason, "The behavior parity gate", ValueError)
