"""GEM-4 rollouts recorded from the tiny RoboCasa policy over a synthetic demonstration's observations: real samples,
log-densities and input digests, so a policy update can rescore what the worker drew."""

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.policies.gem4.robocasa import robocasa_bounds
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.rollouts.decision_draws import DecisionKey
from halo.robotics.rollouts.policy_loading import demonstration_arrays, load_gem4_policy, write_gem4_bounds
from halo.robotics.rollouts.policy_workers import Gem4ModelWorker
from halo.robotics.schema import PolicyDecision, PolicyFingerprints, RobotTrajectory, RobotTransition, Termination
from tests.common.robocasa_exports import build_export, write_export

# A simulator identity as the rollout loop records it from the server an episode ran on.
SIMULATOR_IDENTITY = {"robocasa": {"version": "1.0.1"}, "halo-robocasa": {"source_sha256": "0" * 64}}


def build_rollout_source(root: Path, *, length: int = 10) -> tuple[TrajectoryStore, RobotTrajectory]:
    """A trajectory store and one synthetic demonstration in it, whose observations the rollouts replay."""
    store = TrajectoryStore(root / "store")
    payload, frames = build_export(length=length)
    demonstration = build_demonstration(
        write_export(root / "exports", payload, frames), store.images, scene_split="target"
    )
    return store, demonstration


def build_rollout_policy(
    store: TrajectoryStore,
    demonstration: RobotTrajectory,
    policy_id: str,
    fingerprints: PolicyFingerprints | None = None,
) -> Gem4RobotPolicy:
    action_bounds, proprio_bounds = robocasa_bounds(*demonstration_arrays([demonstration]))
    return Gem4RobotPolicy(
        policy_id,
        store.images,
        action_bounds=action_bounds,
        proprio_bounds=proprio_bounds,
        fingerprints=fingerprints,
    )


def record_gem4_rollouts(
    store: TrajectoryStore,
    demonstration: RobotTrajectory,
    policy: Gem4RobotPolicy,
    worker: Gem4ModelWorker,
    *,
    groups: int,
    group_size: int,
    seed: int = 0,
    action_std: float | None = None,
) -> list[RobotTrajectory]:
    """``groups`` episodes of ``group_size`` rollouts each, written to ``store``. Every member replays the
    demonstration's observations with its own sampled chunks and stops on its last observation; even members succeed
    and odd ones run out the horizon, so every group's rewards differ. ``action_std`` names the exploration standard
    deviation the worker's policy samples at in every decision's sampling settings."""
    chunk = worker.model.config.action_chunk_len
    steps = len(demonstration.transitions)
    spec = demonstration.action_spec
    rollouts = []
    for group in range(groups):
        episode = dataclasses.replace(demonstration.episode, episode_id=f"{demonstration.episode.episode_id}-g{group}")
        start_digest = hashlib.sha256(episode.episode_id.encode()).hexdigest()
        for member in range(group_size):
            success = member % 2 == 0
            decisions: list[PolicyDecision] = []
            transitions: list[RobotTransition] = []
            for index, start in enumerate(range(0, steps, chunk)):
                observation = demonstration.transitions[start].observation
                context = DecisionContext(
                    instruction=observation.instruction,
                    observations=(observation,),
                    previous_outputs=tuple(d.output for d in decisions),
                    previous_action=transitions[-1].executed_action if transitions else None,
                )
                prepared = policy.prepare(context)
                sampling = {"temperature": 1.0, "seed": seed + 1000 * group + 100 * member + index}
                if action_std is not None:
                    sampling["action_std"] = action_std
                key = DecisionKey(episode.episode_id, member, index)
                raw = worker.act_batch([prepared.payload], sampling, [key])[0]
                output = policy.interpret(prepared, raw, policy_version=worker.policy_version, sampling=sampling)
                executed = min(chunk, steps - start)
                decisions.append(
                    PolicyDecision(
                        decision_index=index,
                        step_index=start,
                        conditioning_digest=prepared.digest,
                        output=output,
                        executed_steps=executed,
                    )
                )
                for offset in range(executed):
                    step = start + offset
                    last = step == steps - 1
                    transitions.append(
                        RobotTransition(
                            step_index=step,
                            observation=demonstration.transitions[step].observation,
                            executed_action=tuple(np.clip(output.action_chunk[offset], spec.low, spec.high).tolist()),
                            success=success and last,
                            reward_terms={"task_success": float(success and last)},
                            decision_index=index,
                            chunk_offset=offset,
                        )
                    )
            rollout = RobotTrajectory(
                trajectory_id=f"{episode.episode_id}-m{member}",
                source="policy_rollout",
                episode=episode,
                action_spec=spec,
                transitions=tuple(transitions),
                final_observation=dataclasses.replace(demonstration.transitions[-1].observation, step_index=steps),
                termination=Termination(reason="success" if success else "horizon", step_index=steps - 1),
                success=success,
                decisions=tuple(decisions),
                feedback=(),
                initial_state_digest=start_digest,
                provenance={
                    "settings": {"history": 0},
                    "simulator": SIMULATOR_IDENTITY,
                    "scene": episode.scene,
                    "inference": worker.numerics,
                },
            )
            store.write(rollout)
            rollouts.append(rollout)
    return rollouts


def write_recorded_rollouts(root: Path, model: str, *, batch_size: int) -> Path:
    """A store at ``root/store`` of grouped rollouts the checkpoint at ``model`` recorded under that path, through the
    collection's own loader on the first GPU there is, sampling ``batch_size`` rows at a time, with the bounds it
    sampled with: what a GEM-4 RL run from ``model`` at that batch size reads."""
    store, demonstration = build_rollout_source(root)
    action_bounds, proprio_bounds = robocasa_bounds(*demonstration_arrays([demonstration]))
    policy, worker = load_gem4_policy(
        model,
        store.images,
        device="cuda" if torch.cuda.is_available() else "cpu",
        action_bounds=action_bounds,
        proprio_bounds=proprio_bounds,
        max_batch=batch_size,
    )
    record_gem4_rollouts(store, demonstration, policy, worker, groups=2, group_size=2)
    write_gem4_bounds(store.root, policy.action_bounds, policy.proprio_bounds)
    return store.root
