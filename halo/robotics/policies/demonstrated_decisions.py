"""A recorded episode's decision points as SFT reads them: what a policy would have seen before each, and the chunk the
demonstrator executed from there. Only demonstrations are SFT targets: a policy rollout is refused."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from halo.robotics.policies.policy_base import DecisionContext, RobotPolicyBase
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.schema import RobotTrajectory

_GRIPPER = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start


@dataclass(frozen=True)
class DemonstratedDecision:
    """A decision point of a recorded episode: the context a policy would see before ``step_index``, the chunk the
    demonstrator executed from there, and the gripper command in force before it."""

    step_index: int
    context: DecisionContext
    actions: np.ndarray
    gripper_before: float


def demonstrated_decisions(
    trajectory: RobotTrajectory,
    *,
    policy_class: type[RobotPolicyBase],
    stride: int,
    chunk_len: int,
    history: int = 0,
) -> Iterator[DemonstratedDecision]:
    """Every ``stride`` steps from step 0. A context shows ``history`` earlier observations and, of the corrections
    recorded by then, those ``policy_class`` shows, as its rollouts do; ``actions`` holds the next ``chunk_len``
    executed actions, fewer at the episode's end."""
    if trajectory.source == "policy_rollout":
        raise ValueError(
            f"{trajectory.trajectory_id} is a policy rollout; SFT targets come from demonstrations (a successful "
            "rollout can be relabelled as a recovery_demonstration only by a person who checked it)"
        )
    transitions = trajectory.transitions
    actions = np.asarray([t.executed_action for t in transitions], dtype=np.float64)
    instruction = transitions[0].observation.instruction
    for start in range(0, len(transitions), stride):
        first_shown = max(0, start - history)
        _, corrections = policy_class.resolve_shown_feedback(
            tuple(f for f in trajectory.feedback if f.issued_at_step <= start)
        )
        yield DemonstratedDecision(
            step_index=start,
            context=DecisionContext(
                instruction=instruction,
                observations=tuple(t.observation for t in transitions[first_shown : start + 1]),
                feedback=corrections,
            ),
            actions=actions[start : start + chunk_len],
            gripper_before=float(actions[start - 1, _GRIPPER]) if start else -1.0,
        )
