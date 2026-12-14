"""The continuous-action policy update over recorded rollouts: each batch scored through the policy's evaluator and
trained on the clipped objective of :mod:`~halo.trainers.continuous_policy.objective`, with GRPO's group-relative
advantages or PPO's GAE, behind a behavior snapshot frozen before the first step and a step verdict every rank
agrees."""

import logging
import math
import os
import types
import weakref
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import Dataset
from transformers import PreTrainedConfig, PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import SaveStrategy

from halo.config_validation import reject_non_default_args
from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.dtype import resolve_training_dtype
from halo.optimizers.param_groups import split_param_groups
from halo.robotics.rl.policy_evaluation import PolicyEvaluation, PolicyEvaluatorBase
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.dtensor import materialize_dtensor
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.continuous_policy.behavior_snapshot import (
    TARGET_FIELDS,
    build_behavior_snapshot,
    restore_behavior_snapshot,
    save_behavior_snapshot,
    snapshot_settings,
    weights_digest,
)
from halo.trainers.continuous_policy.objective import clipped_policy_objective, trajectory_unit_weights
from halo.trainers.continuous_policy.value_targets import attach_value_targets
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin

logger = logging.getLogger(__name__)

# torch's dropout modules: a training forward through any with p above 0 draws a new mask.
_DROPOUT_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)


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


def _verify_reference_dtype(reference: nn.Module, compute_dtype: torch.dtype) -> None:
    """Raises unless every floating parameter of ``reference`` is in ``compute_dtype``, the dtype the policy computes
    in: the reference runs unwrapped, so in any other dtype its transitions would differ from the policy's by rounding
    alone, and the KL would carry that floor."""
    dtypes = sorted({str(p.dtype) for p in reference.parameters() if p.is_floating_point()})
    if dtypes != [str(compute_dtype)]:
        raise ValueError(
            f"reference_model holds {dtypes} parameters and the policy computes in {compute_dtype}: load the "
            f"reference in {compute_dtype}, so its transitions round as the policy's do"
        )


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
    """Over rows of recorded decisions, each holding what ``evaluator`` scores it from: the policy's inputs, the
    sample as drawn and the behavior policy's recorded log-densities of it. Under ``advantage_estimator: group`` a row
    carries its ``advantages``; under ``value`` it names its rollout (``trajectory_index``), its place from the end
    (``decisions_to_end``), what each primitive step it executed earned (``step_rewards``) and whether its rollout
    terminated (``terminated``), and each rollout its horizon cut has a value-only row in ``value_bootstrap_rows``:
    the inputs of the observation it stopped on, under its ``trajectory_index``. ``loss_reduction: trajectory`` reads
    ``trajectory_index`` too. Under the value estimator the evaluator reads the policy's critic. Under ``kl_coef``
    above 0, ``reference_model`` is the frozen policy whose closed-form KL the loss adds."""

    POLICY_GRADIENT_LOSS = True
    LOSS_IS_OWN_MEAN = True
    PP_REFUSAL = (
        "a decision's log-density reads the whole policy: GEM-4-VLA's action head reads hidden states from decoder "
        "layers across the stack, and a flow policy runs its velocity on the whole conditioning at every denoising "
        "step, so no pipeline stage holds what the log-densities need"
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
        *,
        evaluator: PolicyEvaluatorBase,
        reference_model: nn.Module | None = None,
        **kwargs,
    ):
        self.logprob_level = args.logprob_level or evaluator.LOGPROB_LEVELS[0]
        if self.logprob_level not in evaluator.LOGPROB_LEVELS:
            raise ValueError(
                f"logprob_level={self.logprob_level!r} is no likelihood unit {type(evaluator).__name__} scores; it "
                f"scores {list(evaluator.LOGPROB_LEVELS)}"
            )
        reject_non_default_args(
            f"ContinuousPolicyTrainer with {type(evaluator).__name__}", args, *evaluator.UNREAD_SETTINGS
        )
        undeclared = sorted(set(args.branch_clip_epsilons) - set(evaluator.BRANCHES))
        if undeclared:
            raise ValueError(
                f"branch_clip_epsilons names {undeclared}, and {type(evaluator).__name__} labels its units by "
                f"BRANCHES {list(evaluator.BRANCHES)}: name only branches the policy's evaluator declares"
            )
        if (args.kl_coef > 0) != (reference_model is not None):
            raise ValueError(
                f"kl_coef={args.kl_coef} with {'a' if reference_model is not None else 'no'} reference_model: the KL "
                "term reads a frozen reference policy exactly when kl_coef is above 0"
            )
        if reference_model is not None:
            _verify_reference_dtype(reference_model, resolve_training_dtype(args))
        dist_kwargs = self._init_distributed_config(
            kwargs, training_args=args, parallelism_config=parallelism_config, model=model
        )
        model = dist_kwargs.pop("model")
        _reject_train_mode_noise(model)
        self.evaluator = evaluator
        self._frozen_fields = (*evaluator.FROZEN_FIELDS, *TARGET_FIELDS)
        self.reference_model = reference_model
        self._reference_digest = None if reference_model is None else weights_digest(reference_model)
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
        settings = snapshot_settings(
            self.args,
            logprob_level=self.logprob_level,
            evaluator=self.evaluator.snapshot_settings(),
            reference=self._reference_digest,
        )
        if resume_from_checkpoint is not None:
            source = os.path.dirname(os.path.abspath(resume_from_checkpoint))
            restore_behavior_snapshot(rows, source, settings, self._frozen_fields)
            if source != os.path.abspath(self.args.output_dir):
                save_behavior_snapshot(
                    self.args.output_dir, build_behavior_snapshot(rows, settings, self._frozen_fields)
                )
        else:
            self._verify_behavior_parity(len(rows), *self._score_before_update(rows))
            save_behavior_snapshot(self.args.output_dir, build_behavior_snapshot(rows, settings, self._frozen_fields))
        if self.reference_model is not None:
            self._attach_reference_means(rows)
        if self.args.loss_reduction == "trajectory":
            units = [self.evaluator.row_units(row, self.logprob_level) for row in rows]
            weights = trajectory_unit_weights(units, [row["trajectory_index"] for row in rows])
            for row, weight in zip(rows, weights, strict=True):
                row["unit_weight"] = weight
        return super()._inner_training_loop(batch_size, args, resume_from_checkpoint, trial, ignore_keys_for_eval)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, PolicyEvaluation]:
        """The clipped surrogate summed over this batch's units, plus the weighted value loss under the value estimator,
        each divided by the step's count over every rank when ``num_items_in_batch`` holds it
        (:meth:`get_batch_samples`), else by this batch's own, from the batch's evaluation
        (:func:`~halo.trainers.continuous_policy.objective.clipped_policy_objective`). Under ``loss_reduction: fixed``
        the surrogate and the KL term divide instead by the decisions a full step holds,
        ``per_device_train_batch_size`` per micro-batch of the step on every rank, or of this batch alone. A unit
        whose log-ratio is non-finite or past ``max_log_ratio`` enters no term, and :meth:`_get_grad_norm` skips its
        step."""
        args = self.args
        evaluation = self.evaluator.evaluate(
            model, inputs, level=self.logprob_level, with_values=args.advantage_estimator == "value"
        )
        units, decisions = self.evaluator.unit_mask(inputs, self.logprob_level), self.evaluator.decision_mask(inputs)
        if not (torch.equal(evaluation.unit_mask, units) and torch.equal(evaluation.decision_mask, decisions)):
            raise ValueError(
                f"{type(self.evaluator).__name__} scored other units or decisions than its masks count for the "
                "step's divisor; build each evaluation from the evaluator's own term_mask and decision_mask"
            )
        if args.kl_coef > 0 and evaluation.reference_kl is None:
            raise ValueError(
                f"kl_coef={args.kl_coef} and the batch holds no reference_means, so its loss would leave out the KL: "
                "the trainer attaches them to every row before the first step and on every resume, and the collator "
                "stacks them; check that the dataset hands back the rows it holds"
            )
        parts = clipped_policy_objective(evaluation, inputs, args, self.evaluator.BRANCHES)
        if num_items_in_batch is None:
            unit_total = float(evaluation.unit_mask.sum())
            row_total, scale, micro_batches = float(evaluation.decision_mask.sum()), 1.0, 1
        else:
            unit_total, row_total = num_items_in_batch.tolist()
            # The training step divides each micro-batch's loss by the window's micro-batches, and FSDP2 averages
            # the gradients over the ranks; the scale undoes both, leaving the step's sum over its total.
            scale = self.current_gradient_accumulation_steps * self.parallelism_config.data_parallel_size
            # A full step's, so an epoch's short last step divides by it too.
            micro_batches = args.gradient_accumulation_steps * self.parallelism_config.data_parallel_size
        if args.loss_reduction == "fixed":
            policy_total = args.per_device_train_batch_size * micro_batches
        else:
            policy_total = max(unit_total, 1.0)
        loss = parts.policy_sum * scale / policy_total
        if parts.reference_sum is not None:
            loss = loss + args.kl_coef * parts.reference_sum * scale / policy_total
        if parts.value_sum is not None:
            loss = loss + args.value_loss_coef * parts.value_sum * scale / max(row_total, 1.0)
        self.store_metrics(parts.metrics, train_eval="train")
        # A micro-batch with no usable unit stores these with no weight, so they keep the same keys on every rank and
        # count for nothing in the step's mean.
        self.store_metrics(parts.usable_metrics, train_eval="train", rows=parts.usable_weight)
        for metrics, weight in parts.branch_metrics:
            self.store_metrics(metrics, train_eval="train", rows=weight)
        # Only a training step's micro-batches decide its verdict, not a scoring pass run without gradients.
        if torch.is_grad_enabled():
            counts = parts.counts
            self._window_counts = counts if self._window_counts is None else self._window_counts + counts
        return (loss, evaluation) if return_outputs else loss

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """COLLECTIVE. The step's micro-batches, with ``num_items_in_batch`` the step's ratio units and real rows
        summed over every rank: what :meth:`compute_loss` divides by, so a step's loss is one mean over its units and
        rows however they split over micro-batches, gradient accumulation and ranks."""
        batch_samples, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        return batch_samples, self._step_counts(batch_samples)

    def _step_counts(self, batches: list[dict[str, Any]]) -> torch.Tensor:
        """COLLECTIVE. The ratio units and real rows of ``batches``, as the evaluator's masks count them, summed over
        every rank: fp64 ``[units, rows]``."""
        counts = torch.zeros(2, dtype=torch.float64)
        for batch in batches:
            units = self.evaluator.unit_mask(batch, self.logprob_level)
            rows = self.evaluator.decision_mask(batch)
            counts += torch.tensor([float(units.sum()), float(rows.sum())], dtype=torch.float64)
        return torch.tensor(_sum_across_ranks(counts), dtype=torch.float64)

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
        ``target_kl`` the update ends, whatever else skips the step, and past ``max_consecutive_skipped_steps``
        skipped steps in a row it raises on every rank."""
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)
        args = self.args
        window = torch.zeros(4, dtype=torch.float64) if self._window_counts is None else self._window_counts
        refused, carrying, kl_sum, units = _sum_across_ranks(window)
        self._window_counts = None
        kl = kl_sum / units if units else 0.0
        reason = None
        if refused:
            reason = (
                f"{int(refused)} ratio unit(s) had a non-finite log-ratio or one past "
                f"max_log_ratio={args.max_log_ratio}"
            )
        elif not carrying:
            reason = "no ratio unit carried a gradient: every advantage was 0, or every ratio was clipped"
        # The approx KL reads only the usable units, so it measures the policy's move even on a step that refuses some.
        ends_update = args.target_kl is not None and kl > args.target_kl
        if ends_update:
            past = f"its approx KL {kl:.4g} is past target_kl={args.target_kl}, which ends the update"
            reason = past if reason is None else f"{reason}; {past}"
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
        """COLLECTIVE. Every rank runs every row, in order, through the evaluator on the wrapped model at training's
        batch shape and in its mode, and freezes on each row what the evaluator hands back: its pre-update
        log-densities, which the parity gate holds against the worker's and ``old_log_prob_source: trainer`` divides
        by, and what the analytic KL reads; under the value estimator, the values GAE reads. Returns the largest gap to
        the worker's log-densities per counted term and per ratio unit."""
        args = self.args
        self.model.train()
        with_values = args.advantage_estimator == "value"
        size, values, term_gap, unit_gap = args.per_device_train_batch_size, [], 0.0, 0.0
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                evaluation, frozen = self.evaluator.score_before_update(
                    self.model, batch, level=self.logprob_level, with_values=with_values
                )
            gap = evaluation.log_probs - evaluation.behavior_log_probs
            term_gap = max(term_gap, _largest(gap.abs()[evaluation.term_mask]))
            unit_gap = max(unit_gap, _largest(evaluation.unit_sums(gap).abs()[evaluation.unit_mask]))
            counted = evaluation.unit_mask[: len(chunk)].any(-1).tolist()
            for row, fields, has_unit in zip(chunk, frozen[: len(chunk)], counted, strict=True):
                unknown = sorted(fields.keys() - set(self.evaluator.FROZEN_FIELDS))
                if unknown:
                    raise ValueError(
                        f"{type(self.evaluator).__name__}.score_before_update froze {unknown}, which its FROZEN_FIELDS "
                        "do not name, so the behavior snapshot would not hold them; declare them there"
                    )
                if (self.evaluator.row_units(row, self.logprob_level) > 0) != has_unit:
                    raise ValueError(
                        f"{type(self.evaluator).__name__}.row_units disagrees with its evaluation on whether a row "
                        "counts any unit, so the trajectory weights would weigh other units than the loss counts"
                    )
                row |= fields
            if with_values:
                values.extend(evaluation.values[: len(chunk)].cpu().tolist())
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
        return term_gap, unit_gap

    @torch.no_grad()
    def _attach_reference_means(self, rows: list[dict[str, Any]]) -> None:
        """Every rank runs every row, in order, through the frozen reference at training's batch shape and gives each
        row what the evaluator's KL term reads. They are computed again on a resume and never stored: the reference is
        frozen and the states recorded, so they come out the same."""
        reference = self.reference_model.to(self.args.device).eval()
        size = self.args.per_device_train_batch_size
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                means = self.evaluator.reference_means(reference, batch)[: len(chunk)].cpu()
            for row, mean in zip(chunk, means, strict=True):
                row["reference_means"] = mean
        # Off the accelerator for the update: the means hold all the KL term reads.
        reference.to("cpu")

    @torch.no_grad()
    def _bootstrap_values(self) -> dict[int, float]:
        """COLLECTIVE. Every rank runs every value-only row through the wrapped model as :meth:`_score_before_update`
        runs the rows: the value of the observation each cut rollout stopped on, by ``trajectory_index``."""
        size, values = self.args.per_device_train_batch_size, {}
        for start in range(0, len(self.value_bootstrap_rows), size):
            chunk = self.value_bootstrap_rows[start : start + size]
            batch = self._prepare_inputs(self.data_collator(chunk))
            with self.compute_loss_context_manager():
                scored = self.evaluator.state_values(self.model, batch)
            for row, value in zip(chunk, scored[: len(chunk)].cpu().tolist(), strict=True):
                values[row["trajectory_index"]] = value
        return values

    def _verify_behavior_parity(self, decisions: int, term_gap: float, unit_gap: float) -> None:
        """COLLECTIVE. Log the largest gap between the trainer's pre-update log-densities and the worker's, per counted
        term and per ratio unit. Under the behavior denominator or its correction, raise on every rank when either
        exceeds ``behavior_gap_tolerance``."""
        args = self.args
        term = self.evaluator.TERM
        gated = args.old_log_prob_source == "behavior" or args.behavior_correction
        if is_global_main_process():
            logger.info(
                f"Behavior parity over {decisions} decisions: the trainer's pre-update log-densities sit at most "
                f"{term_gap:.3g} nats per {term} and {unit_gap:.3g} per {self.logprob_level} from the worker's "
                f"(behavior_gap_tolerance {args.behavior_gap_tolerance}{'' if gated else ', not enforced'})."
            )
        reason = None
        if gated and max(term_gap, unit_gap) > args.behavior_gap_tolerance:
            reason = (
                f"The trainer scores the recorded samples up to {term_gap:.3g} nats per {term} and {unit_gap:.3g} "
                f"per {self.logprob_level} from the densities the worker recorded, past behavior_gap_tolerance="
                f"{args.behavior_gap_tolerance}, so the worker's densities are no denominator for this policy. Update "
                "the checkpoint that sampled, at the worker's dtype, attention kernel and batch shape; or set "
                "old_log_prob_source: trainer, with behavior_correction and a tolerance that admits the gap"
            )
        reject_across_ranks(reason, "The behavior parity gate", ValueError)
