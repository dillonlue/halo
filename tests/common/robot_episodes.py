"""Small valid robot episodes for tests: a 4-D action spec, frames from a seeded generator, and a policy rollout or
demonstration built on them, every frame stored where the trajectory store expects it."""

import hashlib

import numpy as np

from halo.robotics.artifacts import ImageStore
from halo.robotics.schema import (
    ActionComponent,
    ActionSpec,
    EpisodeSpec,
    FeedbackEvent,
    PolicyDecision,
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
