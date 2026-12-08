"""GEM-4-VLA SFT on RoboCasa365 demonstrations through Halo's SFT trainer: rows from split manifests of a trajectory
store, built as the rollout worker builds its inputs, the action chunk regressed with the policy's own L1 loss, and the
normalization bounds stored in the model config so every checkpoint carries them."""

import logging

import torch
from trl import SFTConfig

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import Gem4SFTScriptArguments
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
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.gem4.checkpoints import (
    gem4_bounds_blocks,
    gem4_bounds_from_blocks,
    load_gem4_tokenizer,
    load_robocasa_gem4,
    resolve_gem4_revision,
)
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.demonstration_chunks import Gem4ChunkCollator, gem4_training_rows
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.policies.gem4.robocasa import robocasa_bounds
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.rollouts.policy_loading import demonstration_arrays
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)


# The forward argument HF's evaluation reads as the label; without one it scores no eval loss.
_LABEL_NAMES = ("actions",)


def _reject_unhonored_args(args: Gem4SFTScriptArguments, sft_config: SFTConfig, model_config: ModelArguments) -> None:
    """Refuse the text-SFT knobs this path has no stage for: the rows come from a manifest, the prompt from GEM-4's
    fixed template, and every parameter the loss reaches trains."""
    if not isinstance(args.dataset, str):
        raise ValueError(f"GEM-4 SFT reads one train split manifest as `dataset`, got {args.dataset!r}")
    reject_unsupported_args(
        "GEM-4 SFT",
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
    reject_non_default_args("GEM-4 SFT", args, "tokenizer_backend")
    if sft_config.label_names not in (None, list(_LABEL_NAMES)):
        raise ValueError(f"GEM-4 SFT's only label is {list(_LABEL_NAMES)}, got label_names {sft_config.label_names}")


def _chunks(store: TrajectoryStore, manifest: str, policy: Gem4RobotPolicy, model: Gem4Policy, stride: int):
    rows = [
        row
        for trajectory in read_split(store, manifest)
        for row in gem4_training_rows(trajectory, policy, chunk_len=model.config.action_chunk_len, stride=stride)
    ]
    return Gem4Rows(rows)


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        Gem4SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    _reject_unhonored_args(args, sft_config, model_config)
    context = init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="robocasa-gem4-sft", trainer_cls=DistributedSFTTrainer
    )
    device = "cpu" if sft_config.use_cpu or not torch.cuda.is_available() else f"cuda:{context.local_rank}"
    revision = resolve_gem4_revision(model_config, from_checkpoint=context.policy_from_checkpoint)
    model = load_robocasa_gem4(
        context.model_source,
        device=device,
        dtype=resolve_training_dtype(sft_config),
        revision=revision,
        growth_seed=args.growth_seed,
        attn_implementation=model_config.attn_implementation,
    )
    # GEM-4 has no token loss for Liger to fuse, so this clears the flag the toolkit default sets.
    finalize_liger_after_direct_load(sft_config, sft_config.use_liger_kernel, model)
    store = TrajectoryStore(args.demonstration_store)
    carried = model.config.robocasa_bounds
    if context.resume_checkpoint is not None:
        # A resume can rebuild from the release; the checkpoint's own config holds the bounds its steps trained with.
        carried = Gem4Config.from_pretrained(context.resume_checkpoint).robocasa_bounds
    # Only a run from the release takes the train split's bounds; a fine-tune keeps the ones it was trained with.
    model.config.robocasa_bounds = (
        carried
        if carried is not None
        else gem4_bounds_blocks(*robocasa_bounds(*demonstration_arrays(read_split(store, args.dataset))))
    )
    action_bounds, proprio_bounds = gem4_bounds_from_blocks(model.config.robocasa_bounds)
    policy = Gem4RobotPolicy(
        f"gem4:{model_config.model_name_or_path}",
        store.images,
        action_bounds=action_bounds,
        proprio_bounds=proprio_bounds,
    )
    train_dataset = _chunks(store, args.dataset, policy, model, args.decision_stride)
    eval_dataset = (
        None if args.eval_manifest is None else _chunks(store, args.eval_manifest, policy, model, args.decision_stride)
    )
    if is_global_main_process():
        logger.info(
            "GEM-4 SFT rows: %d train, %s eval",
            len(train_dataset),
            None if eval_dataset is None else len(eval_dataset),
        )
    tokenizer = load_gem4_tokenizer(context.model_source, revision=revision)
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)
    disable_trl_dataset_prep(sft_config)
    # HF's column pruning would drop `instruction`, which the collator reads and no forward argument names.
    sft_config.remove_unused_columns = False
    sft_config.label_names = list(_LABEL_NAMES)
    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=Gem4ChunkCollator(tokenizer, model.config.prompt_max_len),
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="GEM-4 SFT")


if __name__ == "__main__":
    with_distributed_teardown(main)()
