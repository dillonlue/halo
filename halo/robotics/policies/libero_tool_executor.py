"""Closed-loop execution of a LIBERO tool command on native LIBERO's Panda, each action an OSC_POSE delta from the pose
measured before its step: ``move_by`` tracks Neso's rest-to-rest quintic, at LIBERO's demonstrators' pace, to the
entry pose plus the delta and holds it; a teacher grasp can lift after the gripper settles. A command ends
when it completes or at its step cap, and ``move_to`` is refused, as LIBERO records no robot base position."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from halo.robotics.libero import (
    LIBERO_ACTION_SPEC,
    LIBERO_GRIPPER_INDEX,
    EndEffectorPose,
    read_end_effector_pose,
    read_gripper_gap,
)
from halo.robotics.policies.libero_tool_commands import ToolCommand, resolve_tool_turn
from halo.robotics.policies.policy_base import StepControllerBase
from halo.robotics.schema import RobotObservation

# After its quintic a move_by holds its target this many steps, as Neso's executor does (FINAL_HOLD_STEPS).
MOVE_BY_FINAL_HOLD_STEPS = 5
# A move_by is done within these of its target, the rotation counted when the command turns: Neso's tolerances.
POSITION_TOLERANCE_M = 0.005
ROTATION_TOLERANCE_RAD = 0.05
# A set_gripper is done once the finger gap moved less than GRIPPER_STEADY_M over its last chunk and, opening, is at
# least GRIPPER_OPEN_MIN_M; LIBERO's open fingers stand 0.078 m apart.
GRIPPER_STEADY_M = 0.001
GRIPPER_OPEN_MIN_M = 0.07
# Names the rule that picks each action in a rollout's embodiment record; bumped when an action is chosen otherwise.
LIBERO_TOOL_EXECUTOR = "halo-libero-tool-executor/2"
# The Phase-1 policy issues its carries from the raised grasp pose, about 10 cm above the close on successful rolls.
PHASE1_GRASP_LIFT_M = 0.10
_PERIOD_S = 1.0 / LIBERO_ACTION_SPEC.control_frequency_hz
_POSITION = LIBERO_ACTION_SPEC.component("end_effector_position")
_ROTATION = LIBERO_ACTION_SPEC.component("end_effector_rotation")
# s(u) = 10u^3 - 15u^4 + 6u^5 peaks at a slope of 15/8 and a curvature of 10/sqrt(3).
_QUINTIC_PEAK_SLOPE = 15 / 8
_QUINTIC_PEAK_CURVATURE = 10 / math.sqrt(3)

ToolCommandOutcome = Literal["completed", "step_cap"]


@dataclass(frozen=True)
class MoveLimits:
    """The fastest a ``move_by``'s quintic moves the end effector: peak speed and acceleration, linear and angular."""

    speed_m_s: float
    acceleration_m_s2: float
    angular_speed_rad_s: float
    angular_acceleration_rad_s2: float


# About the 90th percentile of each per-segment peak over the 1,450 reach and carry segments of the clean one-grasp
# LIBERO-Object and LIBERO-Spatial train demonstrations, one 20 Hz step a row (medians 0.25 m/s, 1.0 m/s^2,
# 0.30 rad/s, 1.7 rad/s^2). Neso's tools move at 0.1 m/s, 0.2 m/s^2, 0.5 rad/s and 1 rad/s^2, too slow for
# demonstration-length moves to fit LIBERO's horizons.
LIBERO_MOVE_LIMITS = MoveLimits(
    speed_m_s=0.29, acceleration_m_s2=2.4, angular_speed_rad_s=0.48, angular_acceleration_rad_s2=3.3
)


def reject_unexecutable_command(command: ToolCommand) -> None:
    """Raises for a command native LIBERO cannot execute: ``move_to`` names a position in the robot base frame, and
    LIBERO records no robot base position."""
    if command.name == "move_to":
        raise ValueError(
            "move_to names a position in the robot base frame, and native LIBERO records no robot base position (its "
            "states hold world-frame poses only); command the displacement with move_by"
        )


def resolve_gripper_command(command: ToolCommand) -> float:
    """LIBERO's gripper command a ``set_gripper`` names: +1 closing, -1 opening. Raises on another tool."""
    if command.name != "set_gripper":
        raise ValueError(f"resolve_gripper_command reads a set_gripper, got {command.name}")
    return 1.0 if command.arguments["gripper"] == "close" else -1.0


def resolve_move_by_target(command: ToolCommand, entry: EndEffectorPose) -> EndEffectorPose:
    """Where ``move_by`` ends from ``entry``: the position plus ``eef_position_delta`` and the orientation turned in the
    world frame by :func:`resolve_tool_turn`, as Neso's executor turns it. Raises on another tool."""
    if command.name != "move_by":
        raise ValueError(f"resolve_move_by_target reads a move_by, got {command.name}")
    return EndEffectorPose(
        entry.position + np.asarray(command.arguments["eef_position_delta"]),
        resolve_tool_turn(command) * entry.rotation,
    )


def is_pose_reached(pose: EndEffectorPose, target: EndEffectorPose, *, rotates: bool) -> bool:
    """Whether ``pose`` lies within :data:`POSITION_TOLERANCE_M` of ``target`` and, when the command ``rotates``,
    within :data:`ROTATION_TOLERANCE_RAD` of its orientation."""
    if np.linalg.norm(target.position - pose.position) > POSITION_TOLERANCE_M:
        return False
    return not rotates or (target.rotation * pose.rotation.inv()).magnitude() <= ROTATION_TOLERANCE_RAD


def is_gripper_settled(gaps: Sequence[float], *, opening: bool) -> bool:
    """Whether the finger gaps over a chunk, from its first observation to its last, moved less than
    :data:`GRIPPER_STEADY_M` and, when the command is ``opening``, end at least :data:`GRIPPER_OPEN_MIN_M` apart. A
    closing gripper may stop on an object at any gap."""
    return max(gaps) - min(gaps) < GRIPPER_STEADY_M and (not opening or gaps[-1] >= GRIPPER_OPEN_MIN_M)


def _quintic_duration(distance: float, max_speed: float, max_acceleration: float) -> float:
    """The shortest rest-to-rest quintic over ``distance`` within ``max_speed`` and ``max_acceleration``."""
    return max(
        _QUINTIC_PEAK_SLOPE * distance / max_speed, math.sqrt(_QUINTIC_PEAK_CURVATURE * distance / max_acceleration)
    )


class ToolCommandExecution(StepControllerBase):
    """One command run on native LIBERO from the decision's observation, ``entry_state``. Each action, chosen from the
    observation before its step, is the OSC_POSE delta to the step's reference pose clipped to the controller's full
    scale (0.05 m and 0.5 rad per component), with the gripper command. ``move_by`` keeps ``gripper_command``, the one
    in force, and its references follow the quintic from the entry pose to :func:`resolve_move_by_target` over the
    shortest time within :data:`LIBERO_MOVE_LIMITS`, then hold the target. ``set_gripper`` commands its gripper and
    holds the entry pose. With ``grasp_lift_m``, an open-to-close command lifts that far after the fingers settle.

    The command ends at the first observation where it completed, or once it ran ``max_steps``, as ``outcome``
    records: a ``move_by`` completes after its quintic and :data:`MOVE_BY_FINAL_HOLD_STEPS` held steps, at a pose
    :func:`is_pose_reached` accepts; a ``set_gripper`` once :func:`is_gripper_settled` over its last ``chunk_steps``
    steps. Raises for a command :func:`reject_unexecutable_command` refuses, and on a gripper command other than -1 or
    +1."""

    def __init__(
        self,
        command: ToolCommand,
        entry_state: Mapping[str, Sequence[float]],
        *,
        gripper_command: float,
        chunk_steps: int,
        max_steps: int,
        grasp_lift_m: float = 0.0,
    ):
        reject_unexecutable_command(command)
        if chunk_steps < 1 or max_steps < 1:
            raise ValueError(
                f"a command runs chunks and a step cap of at least one step, got {chunk_steps}, {max_steps}"
            )
        if gripper_command not in (-1.0, 1.0):
            raise ValueError(f"LIBERO's gripper command is -1 (open) or +1 (close), got {gripper_command}")
        if not math.isfinite(grasp_lift_m) or grasp_lift_m < 0:
            raise ValueError(f"grasp_lift_m must be finite and nonnegative, got {grasp_lift_m}")
        self.command = command
        self.chunk_steps, self.max_steps = chunk_steps, max_steps
        self.entry = read_end_effector_pose(entry_state)
        self.steps = 0
        self.outcome: ToolCommandOutcome | None = None
        self._gaps: list[float] = []
        self._motion_start: int | None = 0
        if command.name == "set_gripper":
            self.gripper_command = resolve_gripper_command(command)
            self._motion_start = None
            if grasp_lift_m == 0 or self.gripper_command <= gripper_command:
                self.target = self.entry
                self._reference_steps = 0
                return
            self.target = EndEffectorPose(self.entry.position + (0, 0, grasp_lift_m), self.entry.rotation)
        else:
            self.gripper_command = gripper_command
            self.target = resolve_move_by_target(command, self.entry)
        self._translation = self.target.position - self.entry.position
        self._turn = (self.target.rotation * self.entry.rotation.inv()).as_rotvec()
        limits = LIBERO_MOVE_LIMITS
        self._duration = max(
            _PERIOD_S,
            _quintic_duration(float(np.linalg.norm(self._translation)), limits.speed_m_s, limits.acceleration_m_s2),
            _quintic_duration(
                float(np.linalg.norm(self._turn)), limits.angular_speed_rad_s, limits.angular_acceleration_rad_s2
            ),
        )
        self._reference_steps = math.ceil(self._duration / _PERIOD_S)

    def next_action(self, observation: RobotObservation) -> tuple[float, ...] | None:
        """The action to run from ``observation``, the entry observation first, or None once the command ended."""
        if self.outcome is not None:
            return None
        pose = read_end_effector_pose(observation.state)
        if self._completed(observation.state, pose):
            self.outcome = "completed"
            return None
        if self.steps == self.max_steps:
            self.outcome = "step_cap"
            return None
        reference = self.entry if self._motion_start is None else self._reference(self.steps - self._motion_start)
        action = np.zeros(LIBERO_ACTION_SPEC.dim)
        action[_POSITION.start : _POSITION.stop] = (reference.position - pose.position) / _POSITION.scale
        rotation = (reference.rotation * pose.rotation.inv()).as_rotvec()
        action[_ROTATION.start : _ROTATION.stop] = rotation / _ROTATION.scale
        action = np.clip(action, LIBERO_ACTION_SPEC.low, LIBERO_ACTION_SPEC.high)
        action[LIBERO_GRIPPER_INDEX] = self.gripper_command
        self.steps += 1
        return tuple(float(value) for value in action)

    def _completed(self, state: Mapping[str, Sequence[float]], pose: EndEffectorPose) -> bool:
        if self._motion_start is None:
            self._gaps.append(read_gripper_gap(state))
            window = self._gaps[-(self.chunk_steps + 1) :]
            if len(window) <= self.chunk_steps or not is_gripper_settled(window, opening=self.gripper_command < 0):
                return False
            if self._reference_steps == 0:
                return True
            self._motion_start = self.steps
        rotates = "eef_rotation_delta_deg" in self.command.arguments
        held = self.steps - self._motion_start >= self._reference_steps + MOVE_BY_FINAL_HOLD_STEPS
        return held and is_pose_reached(pose, self.target, rotates=rotates)

    def _reference(self, step: int) -> EndEffectorPose:
        """The pose step ``step`` (from 0) heads for: the quintic's at the step's end, then the target."""
        if step >= self._reference_steps:
            return self.target
        u = min(1.0, (step + 1) * _PERIOD_S / self._duration)
        progress = u**3 * (10 + u * (-15 + 6 * u))
        return EndEffectorPose(
            self.entry.position + progress * self._translation,
            Rotation.from_rotvec(progress * self._turn) * self.entry.rotation,
        )
