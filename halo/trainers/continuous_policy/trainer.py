"""The continuous-action policy update over recorded rollouts: PPO's clipped surrogate on the ratio of a sampled action
chunk's log-density, with GRPO's group-relative advantages or PPO's GAE and a clipped value loss, after RLinf's
embodied PPO and GRPO (rlinf/algorithms/losses.py)."""

import logging
import math
import os
import types
import weakref
from collections import Counter
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset
from transformers import PreTrainedConfig, PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import SaveStrategy

from halo.configs.continuous_policy import ContinuousPolicyConfig, LogprobLevel
from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.param_groups import split_param_groups
from halo.robotics.policies.gem4.action_distribution import gaussian_kl, gaussian_log_density
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.dtensor import materialize_dtensor
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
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
    "old_means",
    "old_log_std",
    "action_mask",
    "element_mask",
    "row_mask",
    "unit_weight",
    "advantages",
    "returns",
    "old_values",
)


def policy_forward_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value for name, value in batch.items() if name not in UPDATE_FIELDS}


def _unit_mask(elements: torch.Tensor, level: LogprobLevel) -> torch.Tensor:
    """Which ``level`` units of the ``[B, T, D]`` scored ``elements`` hold at least one."""
    if level == "element":
        return elements
    return elements.any(-1) if level == "action" else elements.flatten(1).any(-1)


def _unit_sums(values: torch.Tensor, elements: torch.Tensor, level: LogprobLevel) -> torch.Tensor:
    """``values`` ``[B, T, D]`` summed to one per ``level`` unit over the scored ``elements``. Every other value is
    replaced by 0 before any sum, so a NaN or inf there reaches no unit."""
    kept = torch.where(elements, values, torch.zeros((), dtype=values.dtype, device=values.device))
    if level == "element":
        return kept
    return kept.sum(-1) if level == "action" else kept.flatten(1).sum(-1)


def _clipped_surrogate(
    ratio: torch.Tensor, advantages: torch.Tensor, low: float, high: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """PPO's ``max(-A r, -A clip(r, low, high))`` per unit, and where the clip holds its gradient at 0: a ratio past
    ``high`` under a positive advantage, or under ``low`` under a negative one."""
    surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(low, high))
    flat = ((advantages > 0) & (ratio > high)) | ((advantages < 0) & (ratio < low))
    return surrogate, flat


def trajectory_unit_weights(rows: list[dict[str, Any]], level: LogprobLevel) -> list[float]:
    """Each row's unit weight under ``loss_reduction: trajectory``: the mean number of units per trajectory over its
    own trajectory's, so the units of every trajectory weigh the same in total and a unit weighs 1 on average. A unit
    is a row with an executed step at ``chunk`` level, and an executed step below it, where every step holds the same
    elements."""
    units = [int(any(row["action_mask"])) if level == "chunk" else sum(row["action_mask"]) for row in rows]
    per_trajectory: Counter = Counter()
    for row, count in zip(rows, units, strict=True):
        per_trajectory[row["trajectory_index"]] += count
    mean = sum(units) / len(per_trajectory)
    return [
        mean / per_trajectory[row["trajectory_index"]] if count else 0.0
        for row, count in zip(rows, units, strict=True)
    ]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _largest(values: torch.Tensor) -> float:
    """The largest value, infinite where any is not finite."""
    if not values.numel():
        return 0.0
    return float(torch.where(torch.isfinite(values), values, torch.full_like(values, float("inf"))).max())


def _sum_across_ranks(values: torch.Tensor) -> list[float]:
    """COLLECTIVE: ``values`` summed over every rank."""
    if is_multi_rank_run():
        values = values.to(collective_device())
        dist.all_reduce(values)
    return values.tolist()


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
    its rollout (``trajectory_index``), its place from the end (``decisions_to_end``), what each primitive step it
    executed earned (``step_rewards``) and whether its rollout terminated (``terminated``), and each rollout its horizon
    cut has a value-only row in ``value_bootstrap_rows``: the inputs of the observation it stopped on, under its
    ``trajectory_index``. ``loss_reduction: trajectory`` reads ``trajectory_index`` too. A batch's ``element_mask``
    ``[B, T, D]`` marks the elements every log-density covers and ``row_mask`` the rows that are not padding. The
    policy's forward takes ``perturb_head_input`` and returns ``mean_actions`` and the Gaussian's ``action_log_std``,
    and under the value estimator ``state_values`` from its ``value_head``."""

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
        value_bootstrap_rows: Sequence[dict[str, Any]] = (),
        **kwargs,
    ):
        dist_kwargs = self._init_distributed_config(
            kwargs, training_args=args, parallelism_config=parallelism_config, model=model
        )
        model = dist_kwargs.pop("model")
        _reject_train_mode_noise(model)
        grouped = args.advantage_estimator == "group"
        needed = ("advantages",) if grouped else ("trajectory_index", "step_rewards", "terminated")
        if args.loss_reduction == "trajectory":
            needed = tuple(dict.fromkeys((*needed, "trajectory_index")))
        missing = [name for name in needed if any(name not in train_dataset[i] for i in range(len(train_dataset)))]
        if missing:
            raise ValueError(
                f"advantage_estimator={args.advantage_estimator!r} with loss_reduction={args.loss_reduction!r} reads "
                f"{list(needed)} on every row; missing {missing}"
            )
        if value_bootstrap_rows and (grouped or args.truncation == "terminal"):
            raise ValueError(
                "value_bootstrap_rows continue a rollout its horizon cut, which only advantage_estimator: value with "
                "truncation: bootstrap reads"
            )
        self.value_bootstrap_rows = list(value_bootstrap_rows)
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
        # The current optimizer step's [refused units, units carrying a gradient, approx KL sum, usable units].
        self._window_counts: torch.Tensor | None = None
        # The verdict on the step about to be taken, and how many steps in a row were skipped.
        self._skip_this_step = False
        self._skipped_streak = 0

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
            self._verify_behavior_parity(len(rows), *self._score_before_update(rows))
            save_behavior_snapshot(self.args.output_dir, build_behavior_snapshot(rows, settings))
        if self.args.loss_reduction == "trajectory":
            for row, weight in zip(rows, trajectory_unit_weights(rows, self.args.logprob_level), strict=True):
                row["unit_weight"] = weight
        return super()._inner_training_loop(batch_size, args, resume_from_checkpoint, trial, ignore_keys_for_eval)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """The clipped surrogate summed over this batch's units, plus the weighted value loss under the value estimator,
        each divided by the step's count over every rank when ``num_items_in_batch`` holds it
        (:meth:`get_batch_samples`), else by this batch's own. The forward returns the Gaussian's mean and log
        standard deviation, and the recorded sample is scored against them in fp32 outside it, where a sharded model's
        cast of its inputs cannot round the sample; the forward drops the head's train-time input noise, so a sample
        scores as it was drawn. Each unit's log-ratio is the sum of its elements' differences, masked before any sum
        or exponent; a unit whose log-ratio is non-finite or past ``max_log_ratio`` enters no term, and
        :meth:`_get_grad_norm` skips its step."""
        args = self.args
        level = args.logprob_level
        outputs = model(**policy_forward_inputs(inputs), perturb_head_input=False)
        mean, log_std = outputs.mean_actions.float(), outputs.action_log_std
        elements, rows = inputs["element_mask"], inputs["row_mask"]
        # A sample outside the scored elements enters no density, so a NaN there leaves every gradient finite.
        actions = torch.where(elements, inputs["policy_actions"], torch.zeros_like(inputs["policy_actions"]))
        scored = gaussian_log_density(actions, mean, log_std)
        behavior, trainer_old = inputs["rollout_log_probs"].float(), inputs["old_log_probs"].float()
        denominator = behavior if args.old_log_prob_source == "behavior" else trainer_old
        units = _unit_mask(elements, level)
        log_ratio = _unit_sums(scored - denominator, elements, level)
        usable = units & torch.isfinite(log_ratio) & (log_ratio.abs() <= args.max_log_ratio)
        log_ratio = torch.where(usable, log_ratio, torch.zeros_like(log_ratio))
        ratio = log_ratio.exp()
        advantages = inputs["advantages"].float().view(-1, *([1] * (ratio.dim() - 1)))
        surrogate, flat = _clipped_surrogate(ratio, advantages, 1 - args.clip_epsilon_low, 1 + args.clip_epsilon_high)
        gap = _unit_sums(trainer_old - behavior, elements, level)
        if args.behavior_correction:
            # Both densities are the snapshot's, so the weight carries no gradient.
            surrogate = gap.exp() * surrogate
        if args.loss_reduction == "trajectory":
            surrogate = inputs["unit_weight"].float().view_as(advantages) * surrogate
        if num_items_in_batch is None:
            unit_total, row_total, scale = float(units.sum()), float(rows.sum()), 1.0
        else:
            unit_total, row_total = num_items_in_batch.tolist()
            # The training step divides each micro-batch's loss by the window's micro-batches, and FSDP2 averages
            # the gradients over the ranks; the scale undoes both, leaving the step's sum over its total.
            scale = self.current_gradient_accumulation_steps * self.parallelism_config.data_parallel_size
        policy_loss = _masked_mean(surrogate, usable)
        loss = torch.where(usable, surrogate, torch.zeros_like(surrogate)).sum() * scale / max(unit_total, 1.0)
        approx_kl = ratio - 1 - log_ratio
        kl = gaussian_kl(inputs["old_means"].float(), inputs["old_log_std"].float().unsqueeze(1), mean, log_std)
        kept = ratio[usable].detach()
        carrying = usable & ~flat & (advantages != 0)
        levels = torch.tensor([0.01, 0.5, 0.99], device=ratio.device)
        quantiles = torch.quantile(log_ratio[usable].detach(), levels) if kept.numel() else torch.zeros_like(levels)
        # Read over the usable units alone: a micro-batch with none stores them with no weight, so they keep the same
        # keys on every rank and count for nothing in the step's mean.
        over_usable = {
            "policy_loss": policy_loss.detach(),
            "ratio": _masked_mean(ratio, usable).detach(),
            "clip_fraction": _masked_mean(flat.float(), usable).detach(),
            "approx_kl": _masked_mean(approx_kl, usable).detach(),
            # A usable ratio is at least exp(-max_log_ratio), so the denominator is above 0.
            "ess_fraction": kept.sum().square() / (kept.numel() * kept.square().sum())
            if kept.numel()
            else torch.ones((), device=ratio.device),
            **dict(zip(("log_ratio_p01", "log_ratio_p50", "log_ratio_p99"), quantiles, strict=True)),
        }
        metrics = {
            # Over every active unit: the means stay finite where a log-ratio is refused.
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
            # Every real row's value carries a gradient to the value head.
            counted[1] = counted[1] + rows.sum()
            metrics |= {"value_loss": value_loss.detach(), "value": _masked_mean(values, rows).detach()}
        self.store_metrics(metrics, train_eval="train")
        self.store_metrics(over_usable, train_eval="train", rows=int(kept.numel() > 0))
        # Only a training step's micro-batches decide its verdict, not a scoring pass run without gradients.
        if torch.is_grad_enabled():
            counts = torch.stack([value.double() for value in counted])
            self._window_counts = counts if self._window_counts is None else self._window_counts + counts
        return (loss, outputs) if return_outputs else loss

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """COLLECTIVE. The step's micro-batches, with ``num_items_in_batch`` the step's ratio units and real rows
        summed over every rank: what :meth:`compute_loss` divides by, so a step's loss is one mean over its units and
        rows however they split over micro-batches, gradient accumulation and ranks."""
        batch_samples, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        counts = torch.zeros(2, dtype=torch.float64)
        for batch in batch_samples:
            units = _unit_mask(batch["element_mask"], self.args.logprob_level)
            counts += torch.tensor([float(units.sum()), float(batch["row_mask"].sum())], dtype=torch.float64)
        return batch_samples, torch.tensor(_sum_across_ranks(counts), dtype=torch.float64)

    def create_optimizer(self, model=None):
        """The toolkit's optimizer, the value head moved into groups of its own at ``value_learning_rate`` when that
        is set, and its step gated on the verdict :meth:`_get_grad_norm` takes. A skipped step never reaches the
        optimizer, so no weight, no Adam moment and no AdamWBF16 step count moves, and its gradients are dropped.
        Raises when a trainable value-head parameter sits in no group the split reaches."""
        optimizer = super().create_optimizer(model)
        stepped = getattr(optimizer, "optimizer", optimizer)
        if getattr(stepped, "_step_verdict_installed", False):
            return optimizer
        if self.args.value_learning_rate is not None:
            critic = [parameter for parameter in self.model.value_head.parameters() if parameter.requires_grad]
            moved = split_param_groups(stepped, critic, lr=self.args.value_learning_rate)
            if len(moved) != len(critic):
                raise ValueError(
                    f"value_learning_rate reached {len(moved)} of the value head's {len(critic)} trainable "
                    f"parameters; {type(stepped).__name__} holds the rest outside its param groups"
                )
        if not isinstance(stepped.step, types.MethodType):
            raise TypeError(
                f"ContinuousPolicyTrainer gates {type(stepped).__name__}.step as a bound method, which the learning "
                "rate scheduler re-wraps; a scheduler built before create_optimizer replaced it. Build the scheduler "
                "after the optimizer"
            )
        gated = stepped.step.__func__
        trainer_ref = weakref.ref(self)

        def step(opt, *args, **kwargs):
            trainer = trainer_ref()
            if trainer is None or not trainer._skip_this_step:
                return gated(opt, *args, **kwargs)
            trainer._skip_this_step = False
            opt.zero_grad(set_to_none=True)
            return None

        stepped.step = types.MethodType(step, stepped)
        stepped._step_verdict_installed = True
        return optimizer

    def _load_optimizer_and_scheduler(self, checkpoint: str | None) -> None:
        """Restore ``checkpoint``'s optimizer and LR schedule; raises when the schedule tracks other param groups than
        this run built, as one saved before ``value_learning_rate`` gave the value head groups of its own does."""
        super()._load_optimizer_and_scheduler(checkpoint)
        tracked = getattr(self.lr_scheduler, "base_lrs", None)
        if checkpoint is not None and tracked is not None and len(tracked) != len(self.optimizer.param_groups):
            raise ValueError(
                f"{checkpoint} holds an LR schedule over {len(tracked)} param groups and this run built "
                f"{len(self.optimizer.param_groups)}; resume with the value_learning_rate the checkpoint was saved "
                "under"
            )

    def _get_grad_norm(self, model, grad_norm=None):
        """COLLECTIVE. Agree the finished step's verdict across ranks before the optimizer runs. A step with a unit
        whose log-ratio is non-finite or past ``max_log_ratio``, one in which no unit carries a gradient (every
        advantage 0, or every ratio clipped where its advantage pushes), or one whose approx KL is past ``target_kl``
        does not reach the optimizer (:meth:`create_optimizer`); its logged loss counts as computed. Past
        ``target_kl`` the update ends, and past ``max_consecutive_skipped_steps`` skipped steps in a row it raises on
        every rank."""
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)
        args = self.args
        window = torch.zeros(4, dtype=torch.float64) if self._window_counts is None else self._window_counts
        refused, carrying, kl_sum, units = _sum_across_ranks(window)
        self._window_counts = None
        kl = kl_sum / units if units else 0.0
        reason, ends_update = None, False
        if refused:
            reason = (
                f"{int(refused)} ratio unit(s) had a non-finite log-ratio or one past "
                f"max_log_ratio={args.max_log_ratio}"
            )
        elif not carrying:
            reason = "no ratio unit carried a gradient: every advantage was 0, or every ratio was clipped"
        elif args.target_kl is not None and kl > args.target_kl:
            reason, ends_update = (
                f"its approx KL {kl:.4g} is past target_kl={args.target_kl}, which ends the update",
                True,
            )
            self.control.should_training_stop = True
            if args.save_strategy == SaveStrategy.STEPS:
                self.control.should_save = True
        step = self.state.global_step + 1
        # A non-finite norm is the step guard's to skip, count and report; gated here as well, the guard's verdict
        # would never be handed over.
        norm = (
            materialize_dtensor(grad_norm) if reason is not None and isinstance(grad_norm, torch.Tensor) else grad_norm
        )
        self._skip_this_step = reason is not None and math.isfinite(float(norm))
        self._skipped_streak = self._skipped_streak + 1 if reason is not None and not ends_update else 0
        if self._skipped_streak > args.max_consecutive_skipped_steps:
            # Every rank holds the same summed counts, so every rank raises here.
            raise RuntimeError(
                f"Optimizer steps {step - self._skipped_streak + 1}-{step} all applied nothing, past "
                f"max_consecutive_skipped_steps={args.max_consecutive_skipped_steps}; the last: {reason}. Skipped "
                "steps do not move the policy, so the same data keeps skipping: lower the learning rate, collect the "
                "round again from the checkpoint the update started from, or raise max_log_ratio"
            )
        if reason is not None and is_global_main_process():
            logger.warning(f"Optimizer step {step} applies nothing: {reason}.")
        self.store_metrics({"skipped_step": float(reason is not None)}, train_eval="train")
        return grad_norm

    @torch.no_grad()
    def _score_before_update(self, rows: list[dict[str, Any]]) -> tuple[float, float]:
        """COLLECTIVE. Every rank runs every row, in order, through the wrapped model at training's batch shape and in
        its mode: each sample's pre-update log-densities, which the parity gate holds against the worker's and
        ``old_log_prob_source: trainer`` divides by, the means and log standard deviation the analytic KL reads, and
        under the value estimator the values GAE reads. Returns the largest gap to the worker's log-densities per
        scored element and per ratio unit."""
        args = self.args
        self.model.train()
        size, values, element_gap, unit_gap = args.per_device_train_batch_size, [], 0.0, 0.0
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                outputs = self.model(**policy_forward_inputs(batch), perturb_head_input=False)
            actions = torch.where(
                batch["element_mask"], batch["policy_actions"], torch.zeros_like(batch["policy_actions"])
            )
            scored = gaussian_log_density(actions, outputs.mean_actions, outputs.action_log_std)
            gap = scored - batch["rollout_log_probs"].float()
            elements = batch["element_mask"] & batch["row_mask"].view(-1, 1, 1)
            element_gap = max(element_gap, _largest(gap.abs()[elements]))
            unit_gap = max(
                unit_gap,
                _largest(
                    _unit_sums(gap, elements, args.logprob_level).abs()[_unit_mask(elements, args.logprob_level)]
                ),
            )
            log_std = outputs.action_log_std.float().tolist()
            means = outputs.mean_actions[: len(chunk)].float().cpu()
            for row, log_probs, mean in zip(chunk, scored[: len(chunk)].cpu(), means, strict=True):
                row |= {"old_log_probs": log_probs.tolist(), "old_means": mean.tolist(), "old_log_std": log_std}
            if args.advantage_estimator == "value":
                values.extend(outputs.state_values[: len(chunk)].float().cpu().tolist())
        if args.advantage_estimator == "value":
            targets = attach_value_targets(
                rows,
                values,
                self._bootstrap_values(),
                discount=args.discount,
                gae_lambda=args.gae_lambda,
                discount_unit=args.discount_unit,
                truncation=args.truncation,
            )
            self.store_metrics(targets, train_eval="train")
        return element_gap, unit_gap

    @torch.no_grad()
    def _bootstrap_values(self) -> dict[int, float]:
        """COLLECTIVE. Every rank runs every value-only row through the wrapped model as :meth:`_score_before_update`
        runs the rows: the value of the observation each cut rollout stopped on, by ``trajectory_index``."""
        size, values = self.args.per_device_train_batch_size, {}
        for start in range(0, len(self.value_bootstrap_rows), size):
            chunk = self.value_bootstrap_rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                outputs = self.model(**policy_forward_inputs(batch), perturb_head_input=False)
            for row, value in zip(chunk, outputs.state_values[: len(chunk)].float().cpu().tolist(), strict=True):
                values[row["trajectory_index"]] = value
        return values

    def _verify_behavior_parity(self, decisions: int, element_gap: float, unit_gap: float) -> None:
        """COLLECTIVE. Log the largest gap between the trainer's pre-update log-densities and the worker's, per scored
        element and per ratio unit. Under the behavior denominator or its correction, raise on every rank when either
        exceeds ``behavior_gap_tolerance``."""
        args = self.args
        gated = args.old_log_prob_source == "behavior" or args.behavior_correction
        if is_global_main_process():
            logger.info(
                f"Behavior parity over {decisions} decisions: the trainer's pre-update log-densities sit at most "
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
