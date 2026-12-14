"""Train a LIBERO flow expert on demonstrations with optional primitive and command-teacher targets.
Save the expert and any trained backbone for rollout and evaluation."""

import functools
import logging
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTConfig

from halo.config_validation import (
    differs_from_default,
    present,
    reject_non_default_args,
    reject_unsupported_args,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import LiberoFlowSFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.liger.dispatch import finalize_liger_after_direct_load
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.libero_subgoals import read_flagged_demonstrations
from halo.robotics.datasets.libero_teacher import build_teacher_rows
from halo.robotics.datasets.splits import read_split
from halo.robotics.evaluation.command_following import (
    CommandAlignmentCallback,
    LossTermsCallback,
    command_alignment_metrics,
)
from halo.robotics.policies.flow_expert.checkpoints import FlowExpertSnapshotCallback
from halo.robotics.policies.libero_flow_families import (
    LIBERO_FLOW_FAMILIES,
    is_command_flow_family,
    require_libero_flow_family,
    supports_warm_start,
)
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase, build_libero_flow_expert_config
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase
from halo.robotics.policies.vlm_conditioning.command_libero import with_dropped_instructions
from halo.robotics.rl.trainable_scope import apply_trainable_scope, build_expert_learning_rates
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)

# The forward argument HF's evaluation reads as the label; without one it scores no eval loss.
_LABEL_NAMES = ("actions",)


def _reject_unhonored_args(
    args: LiberoFlowSFTScriptArguments, sft_config: SFTConfig, model_config: ModelArguments
) -> None:
    """Refuse the text-SFT knobs this path has no stage for: the rows come from manifests, the prompt from
    LIBERO_FLOW_PROMPT, the trained parameters from trainable_scope, and the policy recomputes no layer."""
    reject_unsupported_args(
        "LIBERO flow SFT",
        dataset_ratio=args.dataset_ratio,
        test_size=args.test_size,
        pad_token=args.pad_token,
        bos_token=args.bos_token,
        eos_token=args.eos_token,
        chat_template=args.chat_template,
        force_chat_template=args.force_chat_template,
        added_special_tokens=args.added_special_tokens,
        unfreeze_layers_patterns=args.unfreeze_layers_patterns,
        freeze_layers_patterns=args.freeze_layers_patterns,
        **template_column_kwargs(args),
        log_decoded_samples=args.log_decoded_samples,
        text_only_model=args.text_only_model,
        use_peft=model_config.use_peft,
    )
    reject_non_default_args("LIBERO flow SFT", args, "tokenizer_backend")
    if sft_config.gradient_checkpointing:
        raise ValueError("LIBERO flow SFT's FlowExpertPolicy checkpoints no layer; set gradient_checkpointing: false")
    if sft_config.label_names not in (None, list(_LABEL_NAMES)):
        raise ValueError(
            f"LIBERO flow SFT's only label is {list(_LABEL_NAMES)}, got label_names {sft_config.label_names}"
        )


def _reject_off_family_args(args: LiberoFlowSFTScriptArguments, family: LiberoFlowFamilyBase, world_size: int) -> None:
    """Refuse a warm start, which a full scope needs, of a family that starts its expert fresh, and a full scope
    without one; the subgoal-label, primitive and instruction-dropout knobs a family that writes no command has no
    commands for; and, for one that writes a command, held-out command metrics across processes: their greedy spans
    decode outside the policy's call, on a policy FSDP2 shards there."""
    context = f"LIBERO flow SFT of the {family.name!r} family"
    if (args.init_expert is not None or args.trainable_scope == "full") and not supports_warm_start(family):
        warm_starting = sorted(name for name, other in LIBERO_FLOW_FAMILIES.items() if supports_warm_start(other))
        raise ValueError(
            f"{context} starts its expert fresh, so it takes no init_expert, and trainable_scope 'full' saves its "
            f"trained backbone as an update of one: train a family that warm-starts, {warm_starting}, or unset both"
        )
    if args.trainable_scope == "full" and args.init_expert is None:
        raise ValueError(
            f"{context}: trainable_scope 'full' saves the trained backbone with the expert as an update of the expert "
            "it warm-started from; set init_expert"
        )
    if not is_command_flow_family(family):
        reject_unsupported_args(
            context,
            subgoal_report=args.subgoal_report,
            primitive_store=args.primitive_store,
            teacher_store=args.teacher_store,
        )
        reject_non_default_args(context, args, "exclude_flagged", "train_grasp_recoveries", "instruction_dropout")
        return
    if not args.exclude_flagged:
        reject_unsupported_args(context, subgoal_report=args.subgoal_report)
    elif args.subgoal_report is None:
        raise ValueError(
            f"{context} drops the demonstrations the subgoal label checker flags: set subgoal_report to the "
            "report.json check_libero_subgoals.py wrote over every manifest, or exclude_flagged: false"
        )
    if args.eval_manifests is not None and world_size > 1:
        raise ValueError(
            f"{context} scores held-out greedy spans on the whole policy, which {world_size} FSDP2 ranks shard: "
            "evaluate in one process, or unset eval_manifests"
        )


def _split_windows(
    store: TrajectoryStore,
    train: list[str],
    validation: list[str] | None,
    *,
    policy_class: type[LiberoFlowPolicyBase],
    chunk_len: int,
):
    """Every step's window of each suite's train and validation splits, each suite's pair checked for isolation."""
    windows = {"train": [], "validation": []}
    for index, manifest in enumerate(train):
        manifests = {"train": Path(manifest)}
        if validation is not None:
            manifests["validation"] = Path(validation[index])
        for split, split_windows in build_split_windows(
            store, manifests, policy_class=policy_class, chunk_len=chunk_len
        ).items():
            windows[split].extend(split_windows)
    return windows


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        LiberoFlowSFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    _reject_unhonored_args(args, sft_config, model_config)
    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix="libero-flow-sft",
        trainer_cls=DistributedSFTTrainer,
    )
    parallelism = context.parallelism_config
    axes = (parallelism.has_ep_group, parallelism.is_cp_mode, parallelism.is_tp_mode, parallelism.is_expert_tp_mode)
    if any(axes) or parallelism.is_pp_mode:
        raise ValueError(
            "LIBERO flow SFT trains a flow-expert policy under data parallelism alone, got "
            f"{parallelism.mode_string}; drop the expert, context, tensor and pipeline parallel sizes"
        )
    family = require_libero_flow_family(args.flow_family)
    _reject_off_family_args(args, family, parallelism.world_size)
    expert_config = build_libero_flow_expert_config(
        family.expert_config_class,
        args.flow_expert,
        **present(flow_loss_weight=args.flow_loss_weight, command_features=args.command_features),
    )
    device = "cpu" if sft_config.use_cpu or not torch.cuda.is_available() else f"cuda:{context.local_rank}"
    revision = model_config.model_revision if differs_from_default(model_config, "model_revision") else None
    store = TrajectoryStore(args.demonstration_store)
    train_manifests = [args.dataset] if isinstance(args.dataset, str) else list(args.dataset)
    # The backbone holds the family's dtype, frozen unless the scope trains it; the expert keeps fp32 weights, which a
    # single-process run also computes in, as the rollout worker does.
    policy = family.build_policy(
        model_config.model_name_or_path,
        expert_config,
        revision=revision,
        attn_implementation=model_config.attn_implementation,
        dtype=resolve_training_dtype(sft_config),
        device=device,
        demonstrations=(trajectory for manifest in train_manifests for trajectory in read_split(store, manifest)),
    )
    if args.init_expert is not None:
        family.load_warm_start_expert(policy, args.init_expert)
    if args.trainable_scope == "full":
        apply_trainable_scope(policy, "full")
    # The expert has no token loss for Liger to fuse, so this clears the flag the toolkit default sets.
    finalize_liger_after_direct_load(sft_config, sft_config.use_liger_kernel, policy)
    windows = _split_windows(
        store,
        train_manifests,
        args.eval_manifests,
        policy_class=family.binding_class,
        chunk_len=policy.config.chunk_size,
    )
    retries = []
    if is_command_flow_family(family) and args.exclude_flagged:
        manifests = [*train_manifests, *(args.eval_manifests or [])]
        flagged = read_flagged_demonstrations(args.subgoal_report, manifests, chunk_steps=policy.config.chunk_size)
        if args.train_grasp_recoveries:
            retries = [w for w in windows["train"] if w.trajectory_id in flagged]
        windows = {split: [w for w in kept if w.trajectory_id not in flagged] for split, kept in windows.items()}
    train_rows = family.window_rows(policy, store, windows["train"], stride=args.decision_stride)
    if args.train_grasp_recoveries:
        recovery_rows = family.window_rows(policy, store, retries, stride=args.decision_stride, recoveries_only=True)
        if not recovery_rows:
            raise ValueError(
                "No successful empty-grasp retries in the training split. Disable train_grasp_recoveries."
            )
        if is_global_main_process():
            logger.info("Adding %d rows from successful empty-grasp retries", len(recovery_rows))
        train_rows.extend(recovery_rows)
    if args.primitive_manifests is not None:
        primitive_store = TrajectoryStore(args.primitive_store)
        primitives = _split_windows(
            primitive_store,
            args.primitive_manifests,
            None,
            policy_class=family.binding_class,
            chunk_len=policy.config.chunk_size,
        )
        if not primitives["train"]:
            raise ValueError("primitive_manifests contain no training windows. Use a populated primitive train split.")
        train_rows += family.window_rows(policy, primitive_store, primitives["train"], stride=args.decision_stride)
    if args.teacher_manifest is not None:
        train_rows += build_teacher_rows(
            TrajectoryStore(args.teacher_store),
            Path(args.teacher_manifest),
            policy.adapter,
            chunk_len=policy.config.chunk_size,
            stride=args.decision_stride,
        )
    if args.instruction_dropout:
        train_rows = with_dropped_instructions(train_rows, fraction=args.instruction_dropout, seed=sft_config.seed)
    eval_rows = family.window_rows(policy, store, windows["validation"], stride=args.eval_decision_stride)
    eval_dataset = Dataset.from_list(eval_rows) if args.eval_manifests else None
    if is_global_main_process():
        logger.info(
            "LIBERO flow SFT (%s family) rows: %d train, %s eval; %s of %d parameters train",
            family.name,
            len(train_rows),
            None if eval_dataset is None else len(eval_dataset),
            sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad),
            sum(parameter.numel() for parameter in policy.parameters()),
        )
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, policy, context)
    if args.trainable_scope == "full":
        # The trained backbone saves with the expert, as an update of the expert it warm-started from.
        save_expert = functools.partial(
            family.save_updated_expert, policy, parent=Path(args.init_expert), backbone_trained=True
        )
    else:
        save_expert = functools.partial(
            family.save_expert, policy, model_name=model_config.model_name_or_path, model_revision=revision
        )
    if args.expert_save_steps is not None:
        callbacks.append(FlowExpertSnapshotCallback(save_expert, args.expert_save_steps))
    rates = build_expert_learning_rates(policy, sft_config, args.expert_learning_rate)
    if rates is not None:
        callbacks.append(rates)
    disable_trl_dataset_prep(sft_config)
    # HF's column pruning would drop the payload columns, which the collator reads and no forward argument names.
    sft_config.remove_unused_columns = False
    sft_config.label_names = list(_LABEL_NAMES)
    collator = family.collator(policy)
    trainer = DistributedSFTTrainer(
        model=policy,
        args=sft_config,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=eval_dataset,
        processing_class=family.processing_class(policy),
        data_collator=collator,
        callbacks=callbacks,
        optimizer_cls_and_kwargs=None if rates is None else rates.optimizer_cls_and_kwargs,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    if is_command_flow_family(family):
        trainer.add_callback(LossTermsCallback(policy, trainer.log))
    if is_command_flow_family(family) and eval_dataset is not None:
        metrics = functools.partial(
            command_alignment_metrics,
            policy,
            eval_rows,
            collator,
            batch_size=sft_config.per_device_eval_batch_size,
            seed=sft_config.seed,
        )
        trainer.add_callback(CommandAlignmentCallback(metrics, trainer.log))
    run_trainer(trainer, context, method_name="LIBERO flow SFT")
    directory = save_expert(sft_config.output_dir)
    if is_global_main_process():
        logger.info("Saved the flow expert and its conditioning record to %s", directory)


if __name__ == "__main__":
    with_distributed_teardown(main)()
