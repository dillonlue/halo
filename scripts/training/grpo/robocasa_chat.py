#!/usr/bin/env python
"""Environmental GRPO for a chat VLM robot policy (Qwen3.5, Ministral 3) on RoboCasa: each episode one simulator
session whose decisions show the current camera frames as images, sampled by Halo's vLLM image and trained on its own
token ids beside the frames.

Every episode of ``episode_cohort`` (scripts/robocasa/build_cohort.py) is one start state that ``num_generations``
episodes play. The ``halo-robocasa`` servers and the vLLM servers run beside the trainer; each recipe's header gives
their launch lines. Runs on ``ImageEnvironmentalGRPOTrainer`` under plain FSDP2 data parallelism; launch with
``torchrun``:

    torchrun --nproc_per_node=1 scripts/training/grpo/robocasa_chat.py \\
        examples/rl/robocasa/chat-grpo-qwen3.5-4b-action-tokens.yaml

See agent-docs/robotics/rl.md.
"""

import logging
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import RoboCasaChatGRPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.entrypoints.data_setup import apply_vision_options
from halo.entrypoints.model_setup import (
    apply_tokenizer_window,
    grpo_row_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    verify_backend_on_rank0,
    with_distributed_teardown,
)
from halo.environments.registry import build_environment
from halo.model_loading.parallel.frozen_models import (
    load_reference_model_for_on_policy_grpo,
    reject_unfit_on_policy_reference,
)
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.context_window import resolve_model_context_window
from halo.robotics.evaluation.cohorts import read_cohort
from halo.robotics.rl.chat_environment import (
    ROBOCASA_CHAT_ENVIRONMENT,
    cohort_prompt_rows,
    decision_prompt_tokens,
    register_robocasa_chat_environment,
)
from halo.robotics.rollouts.policy_loading import resolve_chat_prompt_version
from halo.runtime.collectives import barrier
from halo.trainers.grpo.environmental.image_trainer import (
    ImageEnvironmentalGRPOTrainer,
    reject_image_rollout_config,
    reject_image_rollout_parallelism,
)
from halo.trainers.grpo.rollout.engine_preflight import (
    verify_context_window,
    verify_group_servers,
    verify_sampler_logprob_reference,
    verify_server_flags,
    verify_turn_deadline,
)
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config
from scripts.training.grpo.environmental import (
    rollout_start_log,
    server_requirements,
    verify_rollout_template,
    verify_served_template,
)

logger = logging.getLogger(__name__)


def main():
    args, env_config, async_config, grpo_config, model_config, dist_args = parse_script_args(
        RoboCasaChatGRPOScriptArguments,
        EnvironmentConfig,
        AsyncRolloutConfig,
        GRPOConfig,
        ModelArguments,
        ParallelismArguments,
    )
    # The rows come from episode_cohort and the environment writes every prompt; the weight sync forwards the
    # composite's parameter names, which a text-only load would not hold.
    reject_unsupported_args(
        "RoboCasa chat GRPO",
        dataset_ratio=args.dataset_ratio,
        test_size=args.test_size,
        text_only_model=args.text_only_model,
        **template_column_kwargs(args),
    )
    reject_non_default_args("RoboCasa chat GRPO", args, "dataset")
    if env_config.environment_type != ROBOCASA_CHAT_ENVIRONMENT:
        raise ValueError(
            f"environment_type={env_config.environment_type!r}: this script plays episode_cohort's start states, which "
            f"only the {ROBOCASA_CHAT_ENVIRONMENT!r} environment reads."
        )
    reject_image_rollout_config(async_config)
    register_robocasa_chat_environment()
    if grpo_config.max_completion_length not in (GRPOConfig.max_completion_length, async_config.rollout_max_tokens):
        raise ValueError(
            f"max_completion_length={grpo_config.max_completion_length} is not a knob here: each decision samples up "
            f"to rollout_max_tokens ({async_config.rollout_max_tokens}), which the script writes into it."
        )
    cohort = read_cohort(Path(args.episode_cohort))
    if "simulator_identity" in env_config.environment_kwargs:
        raise ValueError(
            "environment_kwargs.simulator_identity is episode_cohort's own: every server must run the simulator the "
            "cohort was frozen against. Remove it from environment_kwargs."
        )
    env_config.environment_kwargs["simulator_identity"] = cohort.simulator
    # The prompt the checkpoint was fine-tuned on; a prompt_version in the YAML must agree with it.
    env_config.environment_kwargs["prompt_version"] = resolve_chat_prompt_version(
        model_config.model_name_or_path, env_config.environment_kwargs.get("prompt_version")
    )
    env_settings = env_config.to_env_config()
    probe_env = build_environment(env_config.environment_type, env_settings)
    if not async_config.rollout_thinking:
        probe_env.reject_settings_without_thinking()

    context = init_training_script(
        args,
        grpo_config,
        model_config,
        dist_args,
        script_prefix="robocasa-chat-grpo",
        trainer_cls=ImageEnvironmentalGRPOTrainer,
        row_sources=(async_config,),
    )
    parallelism_config = context.parallelism_config
    reject_image_rollout_parallelism(parallelism_config)
    checkpoint_config, multimodal = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    if not multimodal:
        raise ValueError(
            f"{model_config.model_name_or_path} holds no vision tower, and every decision shows the policy images. "
            "Train a composite checkpoint (Qwen3.5, Ministral 3)."
        )
    reject_unsyncable_config(
        checkpoint_config,
        async_config.rollout_backend,
        async_config.rollout_weight_precision,
        adapter_sync=async_config.rollout_adapter_sync,
    )
    train_dataset = Dataset.from_list(cohort_prompt_rows(cohort))

    requested_attn = grpo_row_attn_implementation(
        model_config,
        grpo_config,
        packed_microbatches=False,
        sinks_reset=args.reset_sinks,
        checkpoint_config=checkpoint_config,
    )
    reject_unfit_on_policy_reference(model_config, grpo_config, parallelism_config)
    model, tokenizer = load_model_and_tokenizer(context, grpo_config, model_config, args, attn_default=requested_attn)
    grpo_config.max_completion_length = async_config.rollout_max_tokens
    context_window = resolve_model_context_window(model, tokenizer)
    tokenizer = apply_tokenizer_window(args, model, tokenizer, context_window)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)
    processor = load_export_processor(model_config, args, tokenizer)
    apply_vision_options(args, model, model_config, processor, is_vlm=True)
    if async_config.model_name is None:
        async_config.model_name = model_config.model_name_or_path

    verify_rollout_template(async_config, probe_env, tokenizer)
    # The view is Markovian, so one decision and its answer are a turn's whole context.
    widest = max(cohort.episodes, key=lambda episode: episode.image_height * episode.image_width)
    verify_context_window(
        async_config.get_server_urls(),
        single_turn_tokens=decision_prompt_tokens(probe_env, processor, widest) + async_config.rollout_max_tokens,
        backend=async_config.rollout_backend,
        connection_timeout=async_config.rollout_connection_timeout,
    )
    verify_turn_deadline(
        async_config.get_server_urls(),
        async_config.rollout_max_tokens,
        async_config.request_timeout,
        backend=async_config.rollout_backend,
        connection_timeout=async_config.rollout_connection_timeout,
    )
    verify_server_flags(
        async_config.get_server_urls(),
        server_requirements(async_config, probe_env, model),
        backend=async_config.rollout_backend,
        connection_timeout=async_config.rollout_connection_timeout,
    )
    if async_config.rollout_sync_topology == "single_group":
        verify_group_servers(
            async_config.get_server_urls(),
            backend=async_config.rollout_backend,
            connection_timeout=async_config.rollout_connection_timeout,
        )
    verify_served_template(async_config, probe_env, tokenizer)
    verify_sampler_logprob_reference(
        async_config.get_server_urls(),
        temperature=async_config.rollout_temperature,
        top_p=async_config.rollout_top_p,
        top_k=async_config.rollout_top_k,
        min_p=async_config.rollout_min_p,
        repetition_penalty=async_config.rollout_repetition_penalty,
        sequence_ratio_active=async_config.build_isr_mask_config().sums_sequence_logratio,
        backend=async_config.rollout_backend,
        connection_timeout=async_config.rollout_connection_timeout,
    )
    verify_backend_on_rank0(probe_env.verify_backend, "The halo-robocasa simulator servers")
    ref_model = load_reference_model_for_on_policy_grpo(
        args,
        model_config,
        grpo_config,
        parallelism_config,
        tokenizer,
        peft_config=peft_config,
        reset_sinks=args.reset_sinks,
        attn_default=requested_attn,
    )
    grpo_config.reward_weights = [1.0]
    barrier()

    callbacks = configure_balancing_and_build_callbacks(
        args, grpo_config, model, context, max_seq_len=context_window, multimodal_rows=True
    )
    trainer = ImageEnvironmentalGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        processor=processor,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        async_config=async_config,
        environment_config=env_config,
        save_completions=args.save_completions,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=False),
    )
    trainer.export_processing_class = processor
    run_trainer(
        trainer,
        context,
        method_name="RoboCasa chat GRPO",
        extra_start_log=rollout_start_log(env_settings, async_config),
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
