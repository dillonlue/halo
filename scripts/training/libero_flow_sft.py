"""Flow-matching SFT of a flow-expert policy of any LIBERO flow family on LIBERO demonstrations through Halo's SFT
trainer: windows of one or more suites' split manifests over a trajectory store, built as the family's rollout worker
builds its inputs, the expert trained over the frozen backbone, and saved at the end (and every expert_save_steps steps
into expert-<step>) with the record that names its family, which collect_rollouts.py --policy flow_expert loads."""

import functools
import logging
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTConfig

from halo.config_validation import differs_from_default, reject_non_default_args, reject_unsupported_args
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
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.flow_expert.checkpoints import FlowExpertSnapshotCallback
from halo.robotics.policies.libero_flow_families import require_libero_flow_family
from halo.robotics.policies.libero_flow_family import build_libero_flow_expert_config
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase, build_libero_window_rows
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)

# The forward argument HF's evaluation reads as the label; without one it scores no eval loss.
_LABEL_NAMES = ("actions",)


def _reject_unhonored_args(
    args: LiberoFlowSFTScriptArguments, sft_config: SFTConfig, model_config: ModelArguments
) -> None:
    """Refuse the text-SFT knobs this path has no stage for: the rows come from manifests, the prompt from
    LIBERO_FLOW_PROMPT, and the backbone stays frozen, so nothing is recomputed in a backward."""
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
        raise ValueError(
            "LIBERO flow SFT runs no backward through the frozen backbone, and FlowExpertPolicy checkpoints no "
            "layer; set gradient_checkpointing: false"
        )
    if sft_config.label_names not in (None, list(_LABEL_NAMES)):
        raise ValueError(
            f"LIBERO flow SFT's only label is {list(_LABEL_NAMES)}, got label_names {sft_config.label_names}"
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


def _rows(store: TrajectoryStore, windows, stride: int) -> Dataset:
    return Dataset.from_list(
        build_libero_window_rows(store.images, [window for window in windows if window.step_index % stride == 0])
    )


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
            "LIBERO flow SFT trains a flow expert over a frozen backbone under data parallelism alone, got "
            f"{parallelism.mode_string}; drop the expert, context, tensor and pipeline parallel sizes"
        )
    family = require_libero_flow_family(args.flow_family)
    expert_config = build_libero_flow_expert_config(family.expert_config_class, args.flow_expert)
    device = "cpu" if sft_config.use_cpu or not torch.cuda.is_available() else f"cuda:{context.local_rank}"
    revision = model_config.model_revision if differs_from_default(model_config, "model_revision") else None
    store = TrajectoryStore(args.demonstration_store)
    train_manifests = [args.dataset] if isinstance(args.dataset, str) else list(args.dataset)
    # The backbone holds the run dtype and stays frozen; the expert keeps fp32 weights, which a single-process run
    # also computes in, as the rollout worker does.
    policy = family.build_policy(
        model_config.model_name_or_path,
        expert_config,
        revision=revision,
        attn_implementation=model_config.attn_implementation,
        dtype=resolve_training_dtype(sft_config),
        device=device,
        demonstrations=(trajectory for manifest in train_manifests for trajectory in read_split(store, manifest)),
    )
    # The expert has no token loss for Liger to fuse, so this clears the flag the toolkit default sets.
    finalize_liger_after_direct_load(sft_config, sft_config.use_liger_kernel, policy)
    windows = _split_windows(
        store,
        train_manifests,
        args.eval_manifests,
        policy_class=family.binding_class,
        chunk_len=policy.config.chunk_size,
    )
    train_dataset = _rows(store, windows["train"], args.decision_stride)
    eval_dataset = _rows(store, windows["validation"], args.eval_decision_stride) if args.eval_manifests else None
    if is_global_main_process():
        logger.info(
            "LIBERO flow SFT (%s family) rows: %d train, %s eval; expert %d parameters over a frozen backbone",
            family.name,
            len(train_dataset),
            None if eval_dataset is None else len(eval_dataset),
            sum(parameter.numel() for parameter in policy.expert.parameters()),
        )
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, policy, context)
    save_expert = functools.partial(
        family.save_expert, policy, model_name=model_config.model_name_or_path, model_revision=revision
    )
    if args.expert_save_steps is not None:
        callbacks.append(FlowExpertSnapshotCallback(save_expert, args.expert_save_steps))
    disable_trl_dataset_prep(sft_config)
    # HF's column pruning would drop the payload columns, which the collator reads and no forward argument names.
    sft_config.remove_unused_columns = False
    sft_config.label_names = list(_LABEL_NAMES)
    trainer = DistributedSFTTrainer(
        model=policy,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=family.processing_class(policy),
        data_collator=family.collator(policy),
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="LIBERO flow SFT")
    directory = save_expert(sft_config.output_dir)
    if is_global_main_process():
        logger.info("Saved the flow expert and its conditioning record to %s", directory)


if __name__ == "__main__":
    with_distributed_teardown(main)()
