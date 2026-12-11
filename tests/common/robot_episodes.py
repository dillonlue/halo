"""Small valid robot episodes for tests: a 4-D action spec, frames from a seeded generator, and a policy rollout or
demonstration built on them, every frame stored where the trajectory store expects it, flow-matching outputs whose
denoising paths are stored the same way, alone or beside a sampled command, and the keys of a rollout's decisions."""

import dataclasses
import hashlib

import numpy as np

from halo.robotics.artifacts import ImageStore, TensorStore
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeKind, FlowSdeSchedule
from halo.robotics.rollouts.decision_draws import DecisionKey
from halo.robotics.schema import (
    ActionComponent,
    ActionSpec,
    EpisodeSpec,
    FeedbackEvent,
    FlowSdeTraceRecord,
    PolicyDecision,
    PolicyFingerprints,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)

TEST_ACTION_SPEC = ActionSpec(
    name="test_arm_v1",
    dim=4,
    components=(
        ActionComponent(name="eef_pos", start=0, stop=3, frame="robot_base", scale=0.05, unit="m"),
        ActionComponent(name="gripper", start=3, stop=4, frame="none", scale=1.0, unit="sign"),
    ),
    low=(-1.0, -1.0, -1.0, -1.0),
    high=(1.0, 1.0, 1.0, 1.0),
    control_frequency_hz=20.0,
)
CAMERAS = ("agentview", "wrist")


def build_episode_spec(horizon: int = 10) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id="episode-0",
        task="CloseFridge",
        scene_split="pretrain",
        seed=7,
        horizon=horizon,
        cameras=CAMERAS,
        image_height=8,
        image_width=6,
        scene={"layout_id": 12, "style_id": 30, "lang": "close the fridge"},
    )


def build_stored_observation(store: ImageStore, step: int, rng: np.random.Generator) -> RobotObservation:
    images = tuple(store.put(rng.integers(0, 256, size=(8, 6, 3), dtype=np.uint8), camera) for camera in CAMERAS)
    return RobotObservation(
        step_index=step,
        images=images,
        state={"eef_pos": tuple(rng.normal(size=3).tolist()), "gripper_qpos": (0.02, -0.02)},
        instruction="close the fridge",
        sim_time=step * 0.05,
    )


def digest_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_decision_keys(count: int, *, episode_id: str = "episode", rollout_index: int = 0) -> list[DecisionKey]:
    """The keys of a rollout's first ``count`` decisions."""
    return [DecisionKey(episode_id, rollout_index, index) for index in range(count)]


def build_policy_rollout(
    store: ImageStore, *, steps: int = 4, chunk: int = 2, success: bool = True
) -> RobotTrajectory:
    """A rollout of ``steps`` steps from decisions that each predict ``chunk`` actions and execute all of them; one
    rule feedback event conditions the second decision."""
    rng = np.random.default_rng(0)
    transitions, decisions = [], []
    feedback = (
        FeedbackEvent(
            feedback_index=0,
            mode="rule",
            trigger="no_progress",
            text="move the gripper toward the fridge door",
            source="rule:no_progress",
            issued_at_step=1,
            observed_steps=(0, 1),
            privileged=False,
        ),
    )
    for decision_index, start in enumerate(range(0, steps, chunk)):
        executed = min(chunk, steps - start)
        actions = tuple(tuple(rng.uniform(-1, 1, size=4).round(6).tolist()) for _ in range(chunk))
        decisions.append(
            PolicyDecision(
                decision_index=decision_index,
                step_index=start,
                conditioning_digest=digest_of(f"prompt-{decision_index}"),
                output=PolicyOutput(
                    policy_id="test-policy@0",
                    policy_version=3,
                    action_chunk=actions,
                    sampling={"temperature": 1.0, "seed": 11},
                    text="<action>",
                    token_ids=(5, 6, 7),
                    token_logprobs=(-0.25, -1.5, -0.125),
                ),
                executed_steps=executed,
                feedback_indices=(0,) if decision_index > 0 else (),
                prompt_token_ids=(1, 2, 3, 4),
            )
        )
        for offset in range(executed):
            step = start + offset
            transitions.append(
                RobotTransition(
                    step_index=step,
                    observation=build_stored_observation(store, step, rng),
                    executed_action=actions[offset],
                    success=success and step == steps - 1,
                    reward_terms={"task_success": float(success and step == steps - 1)},
                    decision_index=decision_index,
                    chunk_offset=offset,
                )
            )
    return RobotTrajectory(
        trajectory_id="rollout-0",
        source="policy_rollout",
        episode=build_episode_spec(),
        action_spec=TEST_ACTION_SPEC,
        transitions=tuple(transitions),
        final_observation=build_stored_observation(store, steps, rng),
        termination=Termination(reason="success" if success else "horizon", step_index=steps - 1),
        success=success,
        decisions=tuple(decisions),
        feedback=feedback,
        initial_state_digest=digest_of("initial-state"),
        provenance={"worker": "sim-0", "policy_versions": [3]},
    )


def build_demonstration(store: ImageStore, *, steps: int = 3) -> RobotTrajectory:
    rng = np.random.default_rng(1)
    transitions = tuple(
        RobotTransition(
            step_index=step,
            observation=build_stored_observation(store, step, rng),
            executed_action=(0.1, -0.2, 0.3, 1.0),
            success=step == steps - 1,
            reward_terms={},
        )
        for step in range(steps)
    )
    return RobotTrajectory(
        trajectory_id="demo-0",
        source="demonstration",
        episode=build_episode_spec(),
        action_spec=TEST_ACTION_SPEC,
        transitions=transitions,
        final_observation=None,
        termination=Termination(reason="demonstration_end", step_index=steps - 1),
        success=True,
        provenance={"dataset": "robocasa/test", "episode_index": 0},
    )


def build_flow_output(
    tensors: TensorStore,
    action_chunk: tuple[tuple[float, ...], ...],
    *,
    schedule_kind: FlowSdeKind = "sqrt_tau",
    steps: int = 3,
    width: int = 6,
    seed: int = 0,
) -> PolicyOutput:
    """A flow-matching output for ``action_chunk``: a ``steps``-transition path drawn from ``seed`` over a
    ``[len(action_chunk), width]`` latent whose first ``TEST_ACTION_SPEC.dim`` columns are the action, on the grid and
    diffusion scales of the ``schedule_kind`` schedule, its tensors put in ``tensors``."""
    rng = np.random.default_rng(seed)
    stochastic = schedule_kind != "zero"
    schedule = FlowSdeSchedule(kind=schedule_kind, scale=0.4 * stochastic, num_steps=steps)
    return PolicyOutput(
        policy_id="flow-policy@0",
        policy_version=3,
        action_chunk=action_chunk,
        sampling=schedule.to_json_dict(),
        flow_trace=FlowSdeTraceRecord(
            schedule_kind=schedule_kind,
            schedule_fingerprint=schedule.fingerprint,
            states=tensors.put(rng.normal(size=(steps + 1, len(action_chunk), width)).astype(np.float32)),
            times=tensors.put(np.array((*schedule.start_times, 0.0), dtype=np.float32)),
            diffusion=tensors.put(np.array(schedule.diffusion_scales, dtype=np.float32)),
            log_densities=tensors.put(rng.normal(size=steps).astype(np.float32)) if stochastic else None,
            action_dim=TEST_ACTION_SPEC.dim,
        ),
        fingerprints=PolicyFingerprints(
            checkpoint=digest_of("checkpoint"), processor=digest_of("processor"), normalization=digest_of("bounds")
        ),
    )


def build_flow_rollout(images: ImageStore, tensors: TensorStore, *, draw: int = 0, **flow_kwargs) -> RobotTrajectory:
    """:func:`build_policy_rollout` with each decision sampled by a flow-matching policy instead of a token policy,
    its denoising paths drawn from noise seeded by ``draw``: two draws from one start differ in every path."""
    rollout = build_policy_rollout(images)
    decisions = tuple(
        dataclasses.replace(
            decision,
            output=build_flow_output(
                tensors, decision.output.action_chunk, seed=100 * draw + decision.decision_index, **flow_kwargs
            ),
            prompt_token_ids=None,
        )
        for decision in rollout.decisions
    )
    return dataclasses.replace(rollout, trajectory_id="rollout-flow", decisions=decisions)


# The tool call a command flow decision's span parsed to, as its output records it.
RECORDED_COMMAND = {
    "reasoning": "The bowl is the target; reaching it first.",
    "name": "move_by",
    "arguments": {"eef_position_delta": [0.1, 0.0, -0.05]},
}


def build_command_flow_rollout(images: ImageStore, tensors: TensorStore, **flow_kwargs) -> RobotTrajectory:
    """:func:`build_policy_rollout` of three flow-matching decisions: the first samples a command span beside its path,
    and the later two carry that command, naming the first in ``command_from``."""
    rollout = build_policy_rollout(images, steps=6)
    decisions = []
    for decision in rollout.decisions:
        output = build_flow_output(tensors, decision.output.action_chunk, seed=decision.decision_index, **flow_kwargs)
        if decision.decision_index == 0:
            span = {"text": "<span>", "token_ids": (5, 6, 7), "token_logprobs": (-0.25, -1.5, -0.125)}
            output = dataclasses.replace(output, command=RECORDED_COMMAND, **span)
        decisions.append(
            dataclasses.replace(decision, output=output, command_from=None if decision.decision_index == 0 else 0)
        )
    return dataclasses.replace(rollout, trajectory_id="rollout-command-flow", decisions=tuple(decisions))
