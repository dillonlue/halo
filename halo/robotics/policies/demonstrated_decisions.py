"""A recorded episode's decision points as SFT reads them: what a policy would have seen before each, and the chunk the
demonstrator executed from there, as recorded or as a fixed-length window masked past the episode's end. Only
demonstrations are SFT targets: a policy rollout is refused."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from halo.robotics.policies.policy_base import DecisionContext, RobotPolicyBase
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.schema import RobotObservation, RobotTrajectory

_GRIPPER = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start


@dataclass(frozen=True)
class DemonstratedDecision:
    """A decision point of a recorded episode: the context a policy would see before ``step_index``, the chunk the
    demonstrator executed from there, and the gripper command in force before it."""

    step_index: int
    context: DecisionContext
    actions: np.ndarray
    gripper_before: float


@dataclass(frozen=True, eq=False)
class ActionWindow:
    """A decision point as a fixed-length target: the context a policy would see before ``step_index`` of
    ``trajectory_id`` and the next ``chunk_len`` actions. ``target_mask[k]`` is True where step ``step_index + k`` was
    recorded; the rows past the episode's end are zeros and False, never a repeated or invented action. The mask marks
    supervised targets only: which actions run, which denoising transitions or latent coordinates a likelihood
    counts, and batch padding are other masks."""

    trajectory_id: str
    step_index: int
    context: DecisionContext
    actions: np.ndarray
    target_mask: np.ndarray

    def __post_init__(self):
        rows = len(self.target_mask)
        valid = int(self.target_mask.sum())
        if self.actions.ndim != 2 or self.actions.shape[0] != rows or self.target_mask.dtype != np.bool_:
            raise ValueError(
                f"ActionWindow {self.trajectory_id}@{self.step_index}: actions {self.actions.shape} and a boolean "
                f"target_mask of {rows} rows ({self.target_mask.dtype}) must agree"
            )
        if not self.target_mask[:valid].all() or valid == 0 or np.any(self.actions[valid:]):
            raise ValueError(
                f"ActionWindow {self.trajectory_id}@{self.step_index}: the targets must be a non-empty prefix and "
                f"every masked row zero, got mask {self.target_mask.tolist()}"
            )

    @property
    def chunk_len(self) -> int:
        return len(self.target_mask)

    @property
    def observation(self) -> RobotObservation:
        return self.context.observations[-1]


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


def build_action_windows(
    trajectory: RobotTrajectory,
    *,
    policy_class: type[RobotPolicyBase],
    chunk_len: int,
    stride: int = 1,
    history: int = 0,
) -> Iterator[ActionWindow]:
    """:func:`demonstrated_decisions` as windows of ``chunk_len`` actions in the trajectory's action space."""
    if chunk_len < 1 or stride < 1:
        raise ValueError(f"build_action_windows needs chunk_len and stride of at least 1, got {chunk_len}, {stride}")
    decisions = demonstrated_decisions(
        trajectory, policy_class=policy_class, stride=stride, chunk_len=chunk_len, history=history
    )
    for decision in decisions:
        steps = len(decision.actions)
        actions = np.zeros((chunk_len, trajectory.action_spec.dim), dtype=np.float64)
        actions[:steps] = decision.actions
        yield ActionWindow(
            trajectory_id=trajectory.trajectory_id,
            step_index=decision.step_index,
            context=decision.context,
            actions=actions,
            target_mask=np.arange(chunk_len) < steps,
        )
