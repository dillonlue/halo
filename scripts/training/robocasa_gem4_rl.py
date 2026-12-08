"""A GEM-4-VLA policy update on recorded RoboCasa rollouts through Halo's continuous-policy trainer: each sampled decision
rebuilt from the store and checked against what the worker saw, from the policy and at the numerics it was sampled
with, scored against its recorded log-densities, with group-relative advantages or GAE over a value head."""

import logging

import torch

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import Gem4RLScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.policies.gem4.checkpoints import (
    gem4_bounds_blocks,
    gem4_bounds_from_blocks,
    load_gem4_tokenizer,
    load_robocasa_gem4,
    resolve_gem4_revision,
)
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.policies.gem4.provenance import gem4_fingerprints, gem4_numerics
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.rl.episode_rewards import episode_reward
from halo.robotics.rl.gem4_update_rows import (
    Gem4UpdateCollator,
    gem4_bootstrap_row,
    gem4_update_rows,
    verify_behavior_policy,
)
from halo.robotics.rl.recorded_likelihoods import recorded_numerics
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts.policy_loading import GEM4_BOUNDS_FILE, read_gem4_bounds
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from halo.trainers.grpo.objective.advantages import degenerate_group_mask, group_relative_advantages

logger = logging.getLogger(__name__)


def _reject_unhonored_args(args: Gem4RLScriptArguments, config: ContinuousPolicyConfig, model_config) -> None:
    """Refuse the dataset and tokenizer knobs this path has no stage for: rows come from ``rollout_store`` and the
    prompt from GEM-4's fixed template."""
    reject_unsupported_args(
        "GEM-4 RL",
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
    reject_non_default_args("GEM-4 RL", args, "dataset", "tokenizer_backend")
    if config.eval_strategy != "no":
        raise ValueError("GEM-4 RL has no evaluation split: score a checkpoint with report_evaluation.py instead")


def _terminated(trajectory) -> bool:
    """Whether the rollout ended for good: a success terminates an episode, its horizon only cuts it. Raises on any
    other end, which PPO's targets do not read."""
    if trajectory.termination.reason not in ("success", "horizon"):
        raise ValueError(
            f"{trajectory.trajectory_id} ended on {trajectory.termination.reason!r}; PPO's targets read a rollout "
            "that succeeded or ran out its horizon"
        )
    return trajectory.termination.reason == "success"


def _update_rows(
    args: Gem4RLScriptArguments, config: ContinuousPolicyConfig, store, policy
) -> tuple[list[dict], list[dict]]:
    """Every sampled decision of the store as a row, and the value-only rows of the rollouts PPO bootstraps. GRPO gives
    each row its rollout's group-relative advantage and, under ``drop_tied_groups``, skips groups whose rewards all
    tie. PPO places the rollout's reward on its last executed step and gives each row the rewards of the steps its
    decision ran; under ``truncation: bootstrap`` a rollout its horizon cut adds the row of the observation it stopped
    on."""
    grouped = config.advantage_estimator == "group"
    groups = group_rollouts(store) if grouped else [[trajectory] for trajectory in store]
    flat = [trajectory for members in groups for trajectory in members]
    rewards = torch.tensor([episode_reward(t, args.reward_weights) for t in flat], dtype=torch.float32)
    kept = torch.ones(len(flat), dtype=torch.bool)
    if grouped:
        advantages = group_relative_advantages(rewards, len(groups[0]), config.scale_rewards, already_gathered=True)
        if config.drop_tied_groups:
            kept = ~degenerate_group_mask(rewards, len(groups[0]))
            if not kept.any():
                raise ValueError(
                    f"every group of {args.rollout_store} tied on its rewards {rewards.tolist()}: no advantage to "
                    "learn from; set drop_tied_groups: false to train on them anyway, or add a shaping reward term"
                )
    rows, bootstrap_rows = [], []
    for index, trajectory in enumerate(flat):
        if not kept[index]:
            continue
        decision_rows = gem4_update_rows(trajectory, policy, policy_version=args.policy_version)
        rows += decision_rows
        for row in decision_rows:
            row["trajectory_index"] = index
        if grouped:
            for row in decision_rows:
                row["advantages"] = float(advantages[index])
            continue
        if not trajectory.transitions:
            raise ValueError(f"{trajectory.trajectory_id} executed no step for PPO to place its reward on")
        step_rewards = [0.0] * len(trajectory.transitions)
        step_rewards[-1] = float(rewards[index])
        terminated = _terminated(trajectory)
        for decision, row in zip(trajectory.decisions, decision_rows, strict=True):
            ran = step_rewards[decision.step_index : decision.step_index + decision.executed_steps]
            row |= {"step_rewards": ran, "terminated": terminated}
        if not terminated and config.truncation == "bootstrap":
            bootstrap_rows.append({**gem4_bootstrap_row(trajectory, policy), "trajectory_index": index})
    if is_global_main_process():
        logger.info(
            "GEM-4 RL: %d rollouts (%d trained on), %d decisions, mean reward %.4f",
            len(flat),
            int(kept.sum()),
            len(rows),
            float(rewards.mean()),
        )
    return rows, bootstrap_rows


def _apply_sampled_decoder_precision(store, model: Gem4Policy) -> None:
    """Run the action decoders at the precision the rollouts' worker ran them at, which the next round's checkpoint then
    carries. Every launch, a resume's included: a resume may load the base checkpoint's config."""
    numerics = recorded_numerics(store)
    if numerics is not None and numerics["fp32_action_decoder"] and not model.config.fp32_action_decoder:
        model.config.fp32_action_decoder = True
        if is_global_main_process():
            logger.info("GEM-4 RL: the rollouts ran the action decoders in fp32, and so does this update")


def _verify_sampling_policy(
    config: ContinuousPolicyConfig, store, model: Gem4Policy, tokenizer, bounds, *, resumed: bool
) -> None:
    """COLLECTIVE. Raises on every rank unless the store was sampled at this update's numerics, where the worker's
    densities divide the ratio or weigh it, and, unless ``resumed``, by these weights, tokenizer and bounds: a resume
    loads partly trained weights, and its behavior snapshot was taken from the ones that sampled."""
    reason = None
    try:
        verify_behavior_policy(
            store,
            None if resumed else gem4_fingerprints(model, tokenizer, *bounds),
            gem4_numerics(model, batch_size=config.per_device_train_batch_size),
            required=config.old_log_prob_source == "behavior" or config.behavior_correction,
        )
    except ValueError as error:
        reason = str(error)
    reject_across_ranks(reason, "Verifying the policy the rollouts were sampled with", ValueError)


def main():
    args, config, model_config, dist_args = parse_script_args(
        Gem4RLScriptArguments, ContinuousPolicyConfig, ModelArguments, ParallelismArguments
    )
    _reject_unhonored_args(args, config, model_config)
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="robocasa-gem4-rl", trainer_cls=ContinuousPolicyTrainer
    )
    device = "cpu" if config.use_cpu or not torch.cuda.is_available() else f"cuda:{context.local_rank}"
    revision = resolve_gem4_revision(model_config, from_checkpoint=context.policy_from_checkpoint)
    model = load_robocasa_gem4(
        context.model_source,
        device=device,
        dtype=resolve_training_dtype(config),
        revision=revision,
        attn_implementation=model_config.attn_implementation,
    )
    if config.advantage_estimator == "value" and model.value_head is None:
        model.attach_value_head()
    elif config.advantage_estimator == "group" and model.value_head is not None:
        # A PPO round's head has no loss under GRPO; frozen, it carries no gradient a shard group would wait on.
        model.value_head.requires_grad_(False)
    if config.action_std_bounds is not None:
        low, high = config.action_std_bounds
        sampled_std = model.action_distribution.effective_log_std().exp()
        if not bool(((sampled_std >= low) & (sampled_std <= high)).all()):
            raise ValueError(
                f"the rollouts were sampled at action std {sampled_std.tolist()}, outside action_std_bounds "
                f"{config.action_std_bounds}: bounds that clamp the sampling policy would score other densities"
            )
        model.apply_action_std_bounds((low, high))
    store = TrajectoryStore(args.rollout_store)
    sampled_with = read_gem4_bounds(store.root / GEM4_BOUNDS_FILE)
    carried = model.config.robocasa_bounds
    if carried is not None and gem4_bounds_from_blocks(carried) != sampled_with:
        raise ValueError(
            f"{args.rollout_store} was sampled with other bounds than {model_config.model_name_or_path} carries"
        )
    model.config.robocasa_bounds = gem4_bounds_blocks(*sampled_with)
    policy = Gem4RobotPolicy(
        f"gem4:{model_config.model_name_or_path}",
        store.images,
        action_bounds=sampled_with[0],
        proprio_bounds=sampled_with[1],
    )
    tokenizer = load_gem4_tokenizer(context.model_source, revision=revision)
    _apply_sampled_decoder_precision(store, model)
    _verify_sampling_policy(
        config, store, model, tokenizer, sampled_with, resumed=context.resume_checkpoint is not None
    )
    rows, bootstrap_rows = _update_rows(args, config, store, policy)
    callbacks = configure_balancing_and_build_callbacks(args, config, model, context)
    trainer = ContinuousPolicyTrainer(
        model=model,
        args=config,
        train_dataset=Gem4Rows(rows),
        processing_class=tokenizer,
        data_collator=Gem4UpdateCollator(
            tokenizer,
            model.config.prompt_max_len,
            batch_size=config.per_device_train_batch_size,
            scored_dims=sampled_with[0].varying_dims if config.mask_constant_action_dims else None,
        ),
        callbacks=callbacks,
        value_bootstrap_rows=bootstrap_rows,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    run_trainer(trainer, context, method_name="GEM-4 RL")


if __name__ == "__main__":
    with_distributed_teardown(main)()
