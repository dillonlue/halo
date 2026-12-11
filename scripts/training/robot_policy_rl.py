"""A robot policy's update on its recorded rollouts through Halo's continuous-policy trainer: GEM-4-VLA's Gaussian on
RoboCasa, or a flow policy's Flow-SDE on native LIBERO, as the RL binding of the run's ``policy``, ``action_expert``,
``environment`` and ``distribution`` names it. Each sampled decision is rebuilt from the store and checked against
what the worker saw, from the policy and at the numerics it was sampled with, and scored against its recorded
log-densities through the policy's evaluator, with group-relative advantages or GAE over a value head."""

import functools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from halo.config_validation import reject_non_default_args, reject_unsupported_args
from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import RobotPolicyRLScriptArguments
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
    load_native_libero_gem4,
    load_robocasa_gem4,
    resolve_gem4_revision,
)
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.native_libero import Gem4NativeLiberoPolicy, build_gem4_libero_batch
from halo.robotics.policies.gem4.processing import Gem4Rows, build_gem4_batch
from halo.robotics.policies.gem4.provenance import gem4_fingerprints, gem4_numerics
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.libero_flow_families import require_libero_flow_family, resolve_libero_flow_family
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase
from halo.robotics.rl.command_flow_evaluation import CommandFlowSdeEvaluator
from halo.robotics.rl.command_flow_update_rows import CommandFlowUpdateCollator, command_flow_update_rows
from halo.robotics.rl.episode_rewards import episode_reward
from halo.robotics.rl.flow_evaluation import FlowSdeEvaluator
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_bootstrap_row, flow_update_rows
from halo.robotics.rl.gem4_evaluation import Gem4GaussianEvaluator
from halo.robotics.rl.gem4_update_rows import (
    Gem4UpdateCollator,
    gem4_bootstrap_row,
    gem4_update_rows,
)
from halo.robotics.rl.outer_targets import attach_gae_inputs, attach_group_advantages
from halo.robotics.rl.policy_bindings import (
    LiberoFlowLoading,
    RLPolicyBinding,
    resolve_flow_loading,
    resolve_rl_binding,
)
from halo.robotics.rl.policy_evaluation import PolicyEvaluatorBase
from halo.robotics.rl.recorded_likelihoods import (
    recorded_numerics,
    recorded_sampling,
    sampled_action_std,
    verify_behavior_policy,
)
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rl.trainable_scope import apply_trainable_scope, build_expert_learning_rates
from halo.robotics.rollouts.policy_loading import GEM4_BOUNDS_FILE, read_gem4_bounds
from halo.robotics.rollouts.policy_workers import resolve_command_flow_sampling, resolve_flow_schedule
from halo.robotics.schema import PolicyFingerprints
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from halo.trainers.grpo.objective.advantages import degenerate_group_mask, group_relative_advantages

logger = logging.getLogger(__name__)


def _reject_unhonored_args(args: RobotPolicyRLScriptArguments, config: ContinuousPolicyConfig, model_config) -> None:
    """Refuse the dataset and tokenizer knobs this path has no stage for: rows come from ``rollout_store`` and the
    prompt from the policy's fixed template."""
    reject_unsupported_args(
        "robot-policy RL",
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
    reject_non_default_args("robot-policy RL", args, "dataset", "tokenizer_backend")
    if config.eval_strategy != "no":
        raise ValueError(
            "robot-policy RL has no evaluation split: score a checkpoint with report_evaluation.py instead"
        )


def _verify_rollout_feedback(args: RobotPolicyRLScriptArguments, trajectories) -> None:
    """Raises when a rollout was collected under another feedback mode than ``rollout_feedback``, as its provenance
    records it, or holds a correction of another mode, as an arm of a feedback comparison would whose update read the
    other arm's store."""
    recorded = {((trajectory.provenance or {}).get("feedback") or {}).get("mode") for trajectory in trajectories}
    issued = {event.mode for trajectory in trajectories for event in trajectory.feedback}
    modes = sorted((recorded | issued) - {None, args.rollout_feedback})
    if modes:
        raise ValueError(
            f"{args.rollout_store} was collected under or holds corrections of {modes}, but this run's "
            f"rollout_feedback is {args.rollout_feedback!r}: update on the rollouts collected under this recipe's "
            "rollout_feedback"
        )


def _hold_sampled_std(model: Gem4Policy, config: ContinuousPolicyConfig, trajectories, *, resumed: bool) -> None:
    """Give the policy the exploration standard deviation the rollouts were sampled at, the ``action_std`` their
    sampling settings name (a resumed update's checkpoint holds it already), and hold it there unless
    ``action_std_trainable``. Raises when ``config.action_std`` names another one, when ``action_std_bounds`` differ
    from the bounds the policy carries without ``allow_action_std_bounds_change``, and when the bounds would move the
    standard deviation: the update would score other densities than the worker drew from."""
    recorded = sampled_action_std(trajectories)
    if recorded is not None and not resumed:
        model.set_action_std(recorded)
    asked = config.action_std
    if asked is not None and (recorded != asked if recorded is not None else not model.holds_action_std(asked)):
        sampled_at = recorded if recorded is not None else model.action_distribution.effective_log_std().exp().tolist()
        raise ValueError(
            f"the rollouts were sampled at action std {sampled_at}, and action_std asks for {asked}; collect them with "
            f"collect_rollouts.py --gem4-action-std {asked}, or drop action_std to score at the std they name"
        )
    model.action_distribution.log_std.requires_grad_(config.action_std_trainable)
    if config.action_std_bounds is None:
        return
    bounds, carried = tuple(map(float, config.action_std_bounds)), model.config.action_std_bounds
    if carried is not None and bounds != tuple(carried) and not config.allow_action_std_bounds_change:
        raise ValueError(
            f"the policy carries action_std_bounds {list(carried)} and the config asks for {list(bounds)}; keep the "
            "bounds across rounds, or set allow_action_std_bounds_change: true"
        )
    sampled = model.action_distribution.effective_log_std()
    model.apply_action_std_bounds(bounds)
    scored = model.action_distribution.effective_log_std()
    if not torch.equal(sampled, scored):
        raise ValueError(
            f"action_std_bounds {list(bounds)} move the standard deviation the rollouts were sampled at from "
            f"{sampled.exp().tolist()} to {scored.exp().tolist()}, and the update would score other densities than "
            "the worker drew from; widen the bounds"
        )


def _reward_metrics(trajectories, weights) -> dict[str, float]:
    """The rollouts' native success rate apart from their mean episode reward, and the mean of what the terms other
    than ``task_success`` earn (``shaping_reward``)."""
    shaping = {name: weight for name, weight in weights.items() if name != "task_success"}
    return {
        "native_success_rate": sum(t.success for t in trajectories) / len(trajectories),
        "episode_reward": sum(episode_reward(t, weights) for t in trajectories) / len(trajectories),
        "shaping_reward": sum(episode_reward(t, shaping) for t in trajectories) / len(trajectories),
    }


def _terminated(trajectory) -> bool:
    """Whether the rollout ended for good: a success terminates an episode, its horizon only cuts it. Raises on any
    other end, which PPO's targets do not read."""
    if trajectory.termination.reason not in ("success", "horizon"):
        raise ValueError(
            f"{trajectory.trajectory_id} ended on {trajectory.termination.reason!r}; PPO's targets read a rollout "
            "that succeeded or ran out its horizon"
        )
    return trajectory.termination.reason == "success"


def _rollout_targets(
    args: RobotPolicyRLScriptArguments, config: ContinuousPolicyConfig, trajectories
) -> tuple[list, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """The rollouts in order (grouped by episode under GRPO), each one's episode reward, GRPO's group-relative
    advantages (None under PPO), and which rollouts train: under ``drop_tied_groups`` a group whose rewards all tie
    does not. Raises when every group ties."""
    grouped = config.advantage_estimator == "group"
    groups = group_rollouts(trajectories) if grouped else [[trajectory] for trajectory in trajectories]
    flat = [trajectory for members in groups for trajectory in members]
    rewards = torch.tensor([episode_reward(t, args.reward_weights) for t in flat], dtype=torch.float32)
    kept = torch.ones(len(flat), dtype=torch.bool)
    if grouped:
        advantages = group_relative_advantages(
            rewards,
            len(groups[0]),
            config.scale_rewards,
            already_gathered=True,
            std_floor=config.advantage_std_floor,
        )
        if config.drop_tied_groups:
            kept = ~degenerate_group_mask(rewards, len(groups[0]))
            if not kept.any():
                raise ValueError(
                    f"every group of {args.rollout_store} tied on its rewards {rewards.tolist()}: no advantage to "
                    "learn from; set drop_tied_groups: false to train on them anyway, or add a shaping reward term"
                )
    if is_global_main_process():
        logger.info(
            "robot-policy RL: %d rollouts (%d trained on), mean reward %.4f",
            len(flat),
            int(kept.sum()),
            float(rewards.mean()),
        )
    return flat, rewards, advantages if grouped else None, kept


def _update_rows(
    args: RobotPolicyRLScriptArguments, config: ContinuousPolicyConfig, trajectories, policy
) -> tuple[list[dict], list[dict]]:
    """GEM-4: every sampled decision of the store as a row, and the value-only rows of the rollouts PPO bootstraps.
    GRPO gives each row its rollout's group-relative advantage and, under ``drop_tied_groups``, skips groups whose
    rewards all tie. PPO places the rollout's reward on its last executed step and gives each row the rewards of the
    steps its decision ran; under ``truncation: bootstrap`` a rollout its horizon cut adds the row of the observation it
    stopped on."""
    flat, rewards, advantages, kept = _rollout_targets(args, config, trajectories)
    grouped = advantages is not None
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
    return rows, bootstrap_rows


def _apply_sampled_decoder_precision(trajectories, model: Gem4Policy) -> None:
    """Run the action decoders at the precision the rollouts' worker ran them at, which the next round's checkpoint then
    carries. Every launch, a resume's included: a resume may load the base checkpoint's config."""
    numerics = recorded_numerics(trajectories)
    if numerics is not None and numerics["fp32_action_decoder"] and not model.config.fp32_action_decoder:
        model.config.fp32_action_decoder = True
        if is_global_main_process():
            logger.info("GEM-4 RL: the rollouts ran the action decoders in fp32, and so does this update")


def _verify_sampling_policy(
    config: ContinuousPolicyConfig, trajectories, fingerprints: PolicyFingerprints | None, numerics: dict[str, Any]
) -> None:
    """COLLECTIVE. Raises on every rank unless the rollouts were sampled at this update's ``numerics``, where the
    worker's densities divide the ratio or weigh it, and by the files ``fingerprints`` names (None compares none, as a
    resume's partly trained weights)."""
    reason = None
    try:
        verify_behavior_policy(
            trajectories,
            fingerprints,
            numerics,
            required=config.old_log_prob_source == "behavior" or config.behavior_correction,
        )
    except ValueError as error:
        reason = str(error)
    reject_across_ranks(reason, "Verifying the policy the rollouts were sampled with", ValueError)


@dataclass(frozen=True)
class _PolicyUpdate:
    """What the trainer takes for one policy's update: the model, its rows and value-only rows, the collator that
    batches them, the evaluator that scores them, the processing class it saves, and a frozen reference under
    ``kl_coef``."""

    model: nn.Module
    train_dataset: Sequence[dict[str, Any]]
    bootstrap_rows: list[dict[str, Any]]
    collator: Callable[[list[dict[str, Any]]], dict[str, Any]]
    evaluator: PolicyEvaluatorBase
    processing_class: Any = None
    reference_model: nn.Module | None = None
    # COLLECTIVE. What saves the trained policy as its next round loads it, when the trainer's own save does not.
    export: Callable[[Any], None] | None = None


def _reject_flow_settings(args: RobotPolicyRLScriptArguments) -> None:
    """Raises on the settings only a flow policy's update reads."""
    reject_non_default_args("GEM-4's Gaussian update, which scores one branch,", args, "scored_branches")
    if args.reference_model_name_or_path is not None:
        raise ValueError(
            "reference_model_name_or_path names a frozen reference for kl_coef, which GEM-4 has no KL for"
        )
    if args.trainable_scope is not None:
        raise ValueError("trainable_scope picks what a flow policy's update trains; GEM-4's trains its whole policy")
    if args.expert_learning_rate is not None:
        raise ValueError("expert_learning_rate steps a flow policy's action expert at its own rate; GEM-4 has none")


def _gem4_gaussian_update(
    args, config, context, trajectories, model: Gem4Policy, tokenizer, bounds, bind, build_batch
) -> _PolicyUpdate:
    """GEM-4-VLA's Gaussian update on ``model`` as loaded, holding the standard deviation and decoder precision the
    rollouts were sampled with: ``bind(fingerprints)`` is the binding the rollouts were prepared through, ``bounds``
    its action and proprio bounds, and ``build_batch`` the worker's batch builder."""
    if config.advantage_estimator == "value" and model.value_head is None:
        model.attach_value_head()
    elif config.advantage_estimator == "group" and model.value_head is not None:
        # A PPO round's head has no loss under GRPO; frozen, it carries no gradient a shard group would wait on.
        model.value_head.requires_grad_(False)
    _hold_sampled_std(model, config, trajectories, resumed=context.policy_from_checkpoint)
    _apply_sampled_decoder_precision(trajectories, model)
    fingerprints = gem4_fingerprints(model, tokenizer, *bounds)
    policy = bind(fingerprints)
    _verify_sampling_policy(
        config,
        trajectories,
        None if context.resume_checkpoint is not None else fingerprints,
        gem4_numerics(model, batch_size=config.per_device_train_batch_size),
    )
    rows, bootstrap_rows = _update_rows(args, config, trajectories, policy)
    collator = Gem4UpdateCollator(
        tokenizer,
        model.config.prompt_max_len,
        batch_size=config.per_device_train_batch_size,
        scored_dims=bounds[0].varying_dims if config.mask_constant_action_dims else None,
        build_batch=build_batch,
    )
    return _PolicyUpdate(
        model, Gem4Rows(rows), bootstrap_rows, collator, Gem4GaussianEvaluator(), processing_class=tokenizer
    )


def _gem4_update(
    binding: RLPolicyBinding, args, config, model_config, context, device: str, store: TrajectoryStore, trajectories
) -> _PolicyUpdate:
    """GEM-4-VLA's Gaussian update on RoboCasa: the checkpoint at the training dtype, on the bounds the store was
    sampled with, which it carries from then on."""
    _reject_flow_settings(args)
    revision = resolve_gem4_revision(model_config, from_checkpoint=context.policy_from_checkpoint)
    model = load_robocasa_gem4(
        context.model_source,
        device=device,
        dtype=resolve_training_dtype(config),
        revision=revision,
        attn_implementation=model_config.attn_implementation,
    )
    sampled_with = read_gem4_bounds(store.root / GEM4_BOUNDS_FILE)
    carried = model.config.robocasa_bounds
    if carried is not None and gem4_bounds_from_blocks(carried) != sampled_with:
        raise ValueError(
            f"{args.rollout_store} was sampled with other bounds than {model_config.model_name_or_path} carries"
        )
    model.config.robocasa_bounds = gem4_bounds_blocks(*sampled_with)

    def bind(_fingerprints):
        return Gem4RobotPolicy(
            f"gem4:{model_config.model_name_or_path}",
            store.images,
            action_bounds=sampled_with[0],
            proprio_bounds=sampled_with[1],
        )

    tokenizer = load_gem4_tokenizer(context.model_source, revision=revision)
    return _gem4_gaussian_update(
        args, config, context, trajectories, model, tokenizer, sampled_with, bind, build_gem4_batch
    )


def _gem4_libero_update(
    binding: RLPolicyBinding, args, config, model_config, context, device: str, store: TrajectoryStore, trajectories
) -> _PolicyUpdate:
    """GEM-4-VLA's Gaussian update on native LIBERO: a LIBERO release, or a policy an update of one saved, at the
    training dtype, on the release's row and statistics its config carries into every save. Raises, before any weight
    loads, on a ``model_revision``: both load from a local directory as it is."""
    _reject_flow_settings(args)
    revision = resolve_gem4_revision(model_config, from_checkpoint=context.policy_from_checkpoint)
    if revision is not None:
        raise ValueError(
            f"model_revision {revision!r} pins a Hub commit, and GEM-4 on native LIBERO loads a release's directory, "
            "or a policy an update of one saved, as it is: drop model_revision"
        )
    model, release = load_native_libero_gem4(context.model_source, device=device, dtype=resolve_training_dtype(config))

    def bind(fingerprints):
        return Gem4NativeLiberoPolicy(
            f"gem4:{model_config.model_name_or_path}", store.images, release=release, fingerprints=fingerprints
        )

    tokenizer = load_gem4_tokenizer(context.model_source, revision=revision)
    bounds = (release.action_bounds, release.proprio_bounds)
    build_batch = functools.partial(build_gem4_libero_batch, release=release)
    return _gem4_gaussian_update(args, config, context, trajectories, model, tokenizer, bounds, bind, build_batch)


def _flow_rows(
    args, config: ContinuousPolicyConfig, trajectories, store: TrajectoryStore, policy, rows_of: Callable[..., list]
) -> tuple[list[dict], list[dict]]:
    """Every sampled decision of the store as a row ``rows_of`` makes (``flow_update_rows``' signature) with its
    rollout's GRPO advantage, or, under PPO, the per-step rewards and end GAE reads; and under ``truncation:
    bootstrap`` the value-only row of the observation each rollout its horizon cut stopped on."""
    flat, rewards, advantages, kept = _rollout_targets(args, config, trajectories)
    trained = [trajectory for trajectory, keep in zip(flat, kept.tolist(), strict=True) if keep]
    rollout_rows = [
        rows_of(trajectory, store.tensors, policy, policy_version=args.policy_version) for trajectory in trained
    ]
    if advantages is not None:
        return attach_group_advantages(rollout_rows, advantages[kept]), []
    terminated = [_terminated(trajectory) for trajectory in trained]
    rows = attach_gae_inputs(rollout_rows, rewards[kept], terminated)
    if config.truncation == "terminal":
        return rows, []
    # trajectory_index is the rollout's position as attach_gae_inputs numbered it.
    cut = [
        (index, trajectory)
        for index, (trajectory, ended) in enumerate(zip(trained, terminated, strict=False))
        if not ended
    ]
    return rows, [{**flow_bootstrap_row(trajectory, policy), "trajectory_index": index} for index, trajectory in cut]


def _reject_mixed_compute(policy: nn.Module, config: ContinuousPolicyConfig, world_size: int) -> None:
    """Raises unless ``policy``'s trained parameters share one dtype, the one the update computes in, and, under FSDP2,
    no frozen parameter shares it: the wrap keeps a frozen parameter out of its shard groups only by its dtype, and
    computes each group at the update's dtype."""
    trained = {str(p.dtype) for p in policy.parameters() if p.requires_grad}
    frozen = {str(p.dtype) for p in policy.parameters() if not p.requires_grad}
    compute = str(resolve_training_dtype(config))
    if trained != {compute}:
        raise ValueError(
            f"the update trains {sorted(trained)} parameters and computes in {compute}: set bf16: "
            f"{str(trained == {'torch.bfloat16'}).lower()} for the trained dtype, or train one dtype"
        )
    if world_size > 1 and trained & frozen:
        raise ValueError(
            f"across {world_size} processes FSDP2 keeps the frozen parameters out of its {compute} shard groups only by "
            f"their dtype, and frozen ones share it: freeze a trunk stored in another dtype, or train one process"
        )


@dataclass(frozen=True)
class _LoadedFlowPolicy:
    """A flow policy loaded for its update: the module that trains, the LIBERO binding its rollouts were prepared
    through, the sampling settings they recorded as the update resolves them, how it loads, and its family's export
    once training ends, None for a native policy."""

    model: nn.Module
    rollout_binding: LiberoFlowPolicyBase
    sampling: Any
    loading: LiberoFlowLoading
    export: Callable[[Any], None] | None


def _load_flow_policy(
    binding: RLPolicyBinding,
    args,
    config,
    model_config,
    context,
    device: str,
    store: TrajectoryStore,
    trajectories,
    *,
    scope: str,
    resolve_sampling: Callable[[dict[str, Any]], Any],
) -> _LoadedFlowPolicy:
    """The flow policy ``binding`` trains, loaded through its loading as its worker did, at its stored dtypes, with
    ``scope`` trained in fp32 beside a frozen remainder and, under PPO, a value head; checked against the numerics the
    rollouts were sampled at; and the one setting they sampled under, through ``resolve_sampling``. Raises, before any
    weight loads, on a ``model_revision`` (a flow policy loads the release at its pinned one or a saved directory), on
    a checkpoint another flow family saved, for an expert on another backbone than ``binding`` names, on rollouts
    ``resolve_sampling`` refuses or sampled under several settings, for a trainer checkpoint of a
    flow expert, for DataLoader workers or pinned memory, which cannot hold the observations built on the training
    device as the worker built them, for a parallelism other than data parallelism, for ``kl_coef`` and
    ``reference_model_name_or_path`` given apart, and for a scope training the backbone of a flow family that cannot
    save it; and once loaded, for a scope not stored in fp32 and trained parameters off the compute dtype."""
    reject_non_default_args("a Flow-SDE update", model_config, "model_revision")
    family = None if binding.flow_family is None else require_libero_flow_family(binding.flow_family)
    parent = None
    if family is not None:
        saved_by = resolve_libero_flow_family(context.model_source)
        if saved_by is not family:
            raise ValueError(
                f"{model_config.model_name_or_path} holds a {saved_by.name!r} flow expert, and action_expert "
                f"{binding.action_expert!r} trains the {family.name!r} family's: set action_expert to the one that "
                f"trains {saved_by.name!r} experts"
            )
        parent = family.resolve(context.model_source)
        sits_on = family.backbone_model_type(parent)
        if binding.backbone_model_type is not None and sits_on != binding.backbone_model_type:
            raise ValueError(
                f"policy {binding.policy!r} trains a flow expert over a {binding.backbone_model_type!r} backbone, and "
                f"{model_config.model_name_or_path} sits on a {sits_on!r} one: set policy to its model"
            )
    sampling = resolve_sampling(recorded_sampling(trajectories))
    if family is not None and config.save_strategy != "no":
        raise ValueError(
            f"save_strategy={config.save_strategy!r}: a flow expert's update saves the policy as its family saves it "
            "once training ends, and the trainer's checkpoint would write the whole policy beside it in a layout no "
            "family loads: set save_strategy: no"
        )
    if family is not None and scope != "action_expert" and not family.saves_trained_backbone:
        raise ValueError(
            f"trainable_scope={scope!r} trains the backbone, and the {family.name!r} flow family has no export for a "
            "trained backbone: its save names the backbone as loaded, so no round could load the update. Set "
            "trainable_scope: action_expert"
        )
    if config.dataloader_num_workers or config.dataloader_pin_memory:
        raise ValueError(
            "a flow policy's rows build their observations on the training device, where the worker built them, which "
            "a DataLoader worker process cannot and pinned memory does not hold: set dataloader_num_workers: 0 and "
            "dataloader_pin_memory: false"
        )
    parallel = context.parallelism_config
    sharded = {"tp_size": parallel.tp_size, "cp_size": parallel.cp_size, "pp_size": parallel.pp_size}
    sharded |= {"ep_size": parallel.ep_size, "expert_tp_size": parallel.expert_tp_size}
    if any(size > 1 for size in sharded.values()):
        raise ValueError(
            f"a Flow-SDE update runs data parallel only, under FSDP2, and {sharded} would shard its forward: set "
            "every size to 1"
        )
    if (config.kl_coef > 0) != (args.reference_model_name_or_path is not None):
        raise ValueError(
            f"kl_coef={config.kl_coef} with reference_model_name_or_path={args.reference_model_name_or_path}: the KL "
            "term reads a frozen reference exactly when kl_coef is above 0"
        )
    loading = resolve_flow_loading(binding)
    flow_policy, _ = loading.load(context.model_source, device=device)
    # The worker ran the policy as it loaded, before any value head this update attaches.
    numerics = loading.numerics(flow_policy, batch_size=config.per_device_train_batch_size)
    apply_trainable_scope(flow_policy, scope)
    if config.advantage_estimator == "value" and flow_policy.value_head is None:
        flow_policy.attach_value_head()
    if flow_policy.value_head is not None:
        # PPO trains the critic in fp32 beside the expert; GRPO reads none of it, and a frozen head holds no gradient
        # a shard group would wait on.
        flow_policy.value_head.requires_grad_(config.advantage_estimator == "value")
    _reject_mixed_compute(flow_policy, config, parallel.world_size)
    # The rollouts' digests and fingerprints name the checkpoint they were sampled from, a resume's included.
    sampled_from = loading.resolve(model_config.model_name_or_path)
    policy = loading.binding(model_config.model_name_or_path, flow_policy, sampled_from, store.images, store.tensors)
    # The evaluator checks each flow row's fingerprints against the files the rollouts were sampled from.
    _verify_sampling_policy(config, trajectories, None, numerics)
    export = None
    if family is not None:
        backbone_trained = flow_policy.has_trainable_backbone()

        def export(trainer) -> None:
            directory = Path(config.output_dir) / f"checkpoint-{trainer.state.global_step}"
            family.save_updated_expert(flow_policy, directory, parent=parent, backbone_trained=backbone_trained)

    return _LoadedFlowPolicy(flow_policy, policy, sampling, loading, export)


def _libero_flow_update(
    binding: RLPolicyBinding, args, config, model_config, context, device: str, store: TrajectoryStore, trajectories
) -> _PolicyUpdate:
    """A flow policy's Flow-SDE update on native LIBERO (:func:`_load_flow_policy`), training its ``trainable_scope``,
    the action expert unless set: its rollouts' recorded paths scored by :class:`FlowSdeEvaluator` under the schedule
    they sampled with, and the frozen ``reference_model_name_or_path`` under ``kl_coef``, loaded in the dtype the
    policy computes in. A flow expert's update exports through its family, with the backbone when the backbone trained.
    Raises under ``kl_coef`` on a policy stored in more than one dtype. PPO continues each rollout its horizon cut from
    a value-only row of where it stopped."""
    reject_non_default_args("a Flow-SDE update, which scores one branch,", args, "scored_branches")
    loaded = _load_flow_policy(
        binding,
        args,
        config,
        model_config,
        context,
        device,
        store,
        trajectories,
        scope=args.trainable_scope or "action_expert",
        resolve_sampling=resolve_flow_schedule,
    )
    flow_policy, loading = loaded.model, loaded.loading
    reference = None
    if config.kl_coef > 0:
        compute_dtype = resolve_training_dtype(config)
        stored = sorted({str(p.dtype) for p in flow_policy.parameters() if p.is_floating_point()})
        if stored != [str(compute_dtype)]:
            raise ValueError(
                f"kl_coef={config.kl_coef} reads a reference in {compute_dtype}, the dtype the update computes in, and "
                f"{model_config.model_name_or_path} computes at its stored {stored}, so the two transitions would "
                "differ by rounding alone: sample from and update a checkpoint saved in that one dtype, or set "
                "kl_coef: 0"
            )
        reference, _ = loading.load(args.reference_model_name_or_path, device=device, dtype=compute_dtype)
        reference.requires_grad_(False)
    collator = FlowUpdateCollator(
        loading.observations(flow_policy, device=device), decisions_per_batch=config.per_device_train_batch_size
    )
    evaluator = FlowSdeEvaluator(loaded.sampling, loaded.rollout_binding.fingerprints)
    rows, bootstrap_rows = _flow_rows(args, config, trajectories, store, loaded.rollout_binding, flow_update_rows)
    return _PolicyUpdate(
        flow_policy, rows, bootstrap_rows, collator, evaluator, reference_model=reference, export=loaded.export
    )


def _reject_joint_settings(args, config: ContinuousPolicyConfig, context) -> None:
    """Raises on what a command flow update cannot train: the ``command`` branch scored under ``trainable_scope:
    action_expert``, whose frozen backbone writes the span, so its tokens would count as units no trained parameter
    reads; PPO, whose critic pools every feature position and so would read the sampled span, a baseline depending on
    the action it scores; ``kl_coef``, the evaluator holding no KL for a span token; and a trained dtype other than
    fp32, where a step moves a weight by whole bf16 ulps."""
    if args.trainable_scope == "action_expert" and "command" in args.scored_branches:
        raise ValueError(
            "trainable_scope='action_expert' freezes the backbone, which writes the command span: its tokens would "
            "count as units no trained parameter reads. Set scored_branches: [flow] under it, or train the backbone"
        )
    if config.advantage_estimator == "value":
        raise ValueError(
            "advantage_estimator: value attaches a critic that pools every feature position, the sampled command "
            "span's included, so its baseline would depend on the action it scores: train a command flow policy with "
            "advantage_estimator: group"
        )
    if config.kl_coef > 0 or args.reference_model_name_or_path is not None:
        raise ValueError(
            f"kl_coef={config.kl_coef}: a command flow update scores the reward-only joint objective, and its "
            "evaluator holds no closed-form KL to a reference for a span token; set kl_coef: 0 and no "
            "reference_model_name_or_path"
        )
    if resolve_training_dtype(config) != torch.float32 or context.parallelism_config.bf16_optimizer:
        raise ValueError(
            "a command flow update stores and steps every weight it trains in fp32: a bf16 step moves "
            "a weight by whole ulps, which every span token's and transition's ratio magnifies. Set bf16: false and "
            "bf16_optimizer: false"
        )


def _libero_command_flow_update(
    binding: RLPolicyBinding, args, config, model_config, context, device: str, store: TrajectoryStore, trajectories
) -> _PolicyUpdate:
    """A command flow expert's joint update on native LIBERO (:func:`_load_flow_policy`), training its
    ``trainable_scope``, the whole policy unless set, in fp32: each decision's sampled span tokens and its path's
    transitions, those of ``scored_branches``, scored by :class:`CommandFlowSdeEvaluator` at the temperature and under
    the schedule the rollouts recorded, with GRPO's group advantages; a decision holding no unit of those branches
    enters no batch. It exports through its family. Raises before any weight loads on the span's tokens scored over a
    frozen backbone, under PPO, ``kl_coef`` or a trained dtype other than fp32 (:func:`_reject_joint_settings`), and
    once rows are built when no decision holds a scored unit."""
    _reject_joint_settings(args, config, context)
    loaded = _load_flow_policy(
        binding,
        args,
        config,
        model_config,
        context,
        device,
        store,
        trajectories,
        scope=args.trainable_scope or "full",
        resolve_sampling=resolve_command_flow_sampling,
    )
    collator = CommandFlowUpdateCollator(
        loaded.loading.observations(loaded.model, device=device),
        decisions_per_batch=config.per_device_train_batch_size,
    )
    evaluator = CommandFlowSdeEvaluator(loaded.sampling, loaded.rollout_binding.fingerprints, args.scored_branches)
    rows, _ = _flow_rows(args, config, trajectories, store, loaded.rollout_binding, command_flow_update_rows)
    # A rollout of no scored unit would still count among loss_reduction: trajectory's rollouts and thin every weight.
    level = config.logprob_level or CommandFlowSdeEvaluator.LOGPROB_LEVELS[0]
    scored = [row for row in rows if evaluator.row_units(row, level)]
    if not scored:
        raise ValueError(
            f"no decision of {args.rollout_store} holds a unit of scored_branches {args.scored_branches}: score a "
            "branch its rollouts sampled"
        )
    return _PolicyUpdate(loaded.model, scored, [], collator, evaluator, export=loaded.export)


# One update builder per RL binding, by its (policy, action_expert, environment); the keys are RL_POLICY_BINDINGS'.
_UPDATE_BUILDERS = {
    ("gem4", "regression_head", "robocasa"): _gem4_update,
    ("gem4", "regression_head", "libero"): _gem4_libero_update,
    ("smolvla", "native_flow", "libero"): _libero_flow_update,
    ("ministral", "flow_expert", "libero"): _libero_flow_update,
    ("neso", "flow_expert", "libero"): _libero_flow_update,
    ("gem4", "flow_expert", "libero"): _libero_flow_update,
    ("ministral", "command_flow_expert", "libero"): _libero_command_flow_update,
    ("neso", "command_flow_expert", "libero"): _libero_command_flow_update,
}


def main():
    args, config, model_config, dist_args = parse_script_args(
        RobotPolicyRLScriptArguments, ContinuousPolicyConfig, ModelArguments, ParallelismArguments
    )
    _reject_unhonored_args(args, config, model_config)
    binding = resolve_rl_binding(
        args.policy, action_expert=args.action_expert, environment=args.environment, distribution=args.distribution
    )
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="robot-policy-rl", trainer_cls=ContinuousPolicyTrainer
    )
    device = "cpu" if config.use_cpu or not torch.cuda.is_available() else f"cuda:{context.local_rank}"
    store = TrajectoryStore(args.rollout_store)
    trajectories = list(store)
    if not trajectories:
        raise ValueError(f"{args.rollout_store} holds no rollout to update the policy on")
    _verify_rollout_feedback(args, trajectories)
    update = _UPDATE_BUILDERS[binding.key](binding, args, config, model_config, context, device, store, trajectories)
    callbacks = configure_balancing_and_build_callbacks(args, config, update.model, context)
    rates = build_expert_learning_rates(update.model, config, args.expert_learning_rate)
    if rates is not None:
        callbacks.append(rates)
    trainer = ContinuousPolicyTrainer(
        model=update.model,
        args=config,
        train_dataset=update.train_dataset,
        processing_class=update.processing_class,
        data_collator=update.collator,
        callbacks=callbacks,
        value_bootstrap_rows=update.bootstrap_rows,
        evaluator=update.evaluator,
        reference_model=update.reference_model,
        optimizer_cls_and_kwargs=None if rates is None else rates.optimizer_cls_and_kwargs,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    reward_metrics = _reward_metrics(trajectories, args.reward_weights)
    if is_global_main_process():
        logger.info("robot-policy RL (%s): %d decisions, %s", binding, len(update.train_dataset), reward_metrics)
    trainer.store_metrics(reward_metrics, train_eval="train")
    run_trainer(trainer, context, method_name="robot-policy RL")
    if update.export is not None:
        update.export(trainer)


if __name__ == "__main__":
    with_distributed_teardown(main)()
