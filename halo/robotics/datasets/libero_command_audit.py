"""The audit of LIBERO's command labels against what they make the arm do: a segment's ``move_by``, run by the executor
from the segment's start, against the demonstrator's own displacement and turn, the label's turn read as Neso's
world-frame fixed-axis XYZ Euler degrees beside the body-frame and intrinsic readings it could be mistaken for; and
each gripper label against the recorded gripper command, the fingers' response and the executor's command."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from halo.robotics.datasets.libero_subgoals import SubgoalLabelReport, SubgoalSegment
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_GRIPPER_INDEX, EndEffectorPose, read_gripper_gap
from halo.robotics.policies.libero_tool_commands import resolve_tool_turn
from halo.robotics.policies.libero_tool_executor import ToolCommandExecution
from halo.robotics.schema import RobotObservation, RobotTrajectory

# A label's executed displacement agrees with the demonstrator's when their directions' cosine reaches
# MOVE_COSINE_MIN and its length lies within MOVE_LENGTH_RATIO of the demonstrator's.
MOVE_COSINE_MIN = 0.95
MOVE_LENGTH_RATIO = (0.8, 1.25)
# An executed turn agrees with the demonstrator's within this angle; labels leave turns of 5 degrees or less out.
TURN_ERROR_MAX_DEG = 7.5
# The step a gripper label's response is read at, after the segment starts: the demonstrators' fingers move for about
# a chunk and a half before they settle.
GRIPPER_RESPONSE_STEPS = 12
# The scipy name of intrinsic X, then Y, then Z Euler angles: the reading a fixed-axis label could be mistaken for.
_INTRINSIC_EULER_AXES = "XYZ"
_CLOSE = LIBERO_ACTION_SPEC.high[LIBERO_GRIPPER_INDEX]


def read_recorded_pose(state: Mapping[str, Sequence[float]]) -> EndEffectorPose:
    """The pose a LIBERO demonstration's state records: ``robot0_eef_pos`` and the axis-angle ``robot0_eef_axis_angle``
    it holds in the live quaternion's place."""
    return EndEffectorPose(np.asarray(state["robot0_eef_pos"]), Rotation.from_rotvec(state["robot0_eef_axis_angle"]))


def _turn_angle_deg(rotation: Rotation) -> float:
    return float(np.degrees(rotation.magnitude()))


def audit_move_label(
    segment: SubgoalSegment,
    recorded: tuple[EndEffectorPose, EndEffectorPose],
    executed: tuple[EndEffectorPose, EndEffectorPose],
) -> dict[str, Any]:
    """How the ``move_by`` label of ``segment`` moved the arm against the demonstrator: ``recorded`` is the
    demonstration's pose at the segment's start and where its displacement ends, ``executed`` the executor's pose
    before and after running the label from that start. Reports the executed displacement's cosine with the recorded
    one and its length ratio, the angle between the executed and the recorded world-frame turns, and how far from the
    recorded end each reading of the label's turn would land from the recorded start: Neso's world-frame fixed-axis
    XYZ (``turn_error_extrinsic_deg``), the same turn composed in the body frame, and intrinsic XYZ Euler angles.
    ``agrees`` holds when the displacement passes :data:`MOVE_COSINE_MIN` and :data:`MOVE_LENGTH_RATIO` and the turn
    :data:`TURN_ERROR_MAX_DEG`. Raises for a label of another tool."""
    command = segment.command
    if command.name != "move_by":
        raise ValueError(f"audit_move_label reads a move_by label, got {command.name}")
    demonstrated = recorded[1].position - recorded[0].position
    moved = executed[1].position - executed[0].position
    cosine = float(moved @ demonstrated / max(np.linalg.norm(moved) * np.linalg.norm(demonstrated), 1e-12))
    ratio = float(np.linalg.norm(moved) / max(np.linalg.norm(demonstrated), 1e-12))
    demonstrated_turn = recorded[1].rotation * recorded[0].rotation.inv()
    executed_turn = executed[1].rotation * executed[0].rotation.inv()
    turn_error = _turn_angle_deg(executed_turn * demonstrated_turn.inv())
    turn = resolve_tool_turn(command)
    degrees = command.arguments.get("eef_rotation_delta_deg", (0.0, 0.0, 0.0))
    readings = {
        "extrinsic": turn * recorded[0].rotation,
        "body_frame": recorded[0].rotation * turn,
        "intrinsic": Rotation.from_euler(_INTRINSIC_EULER_AXES, degrees, degrees=True) * recorded[0].rotation,
    }
    low, high = MOVE_LENGTH_RATIO
    return {
        "phase": segment.phase,
        "start": segment.start,
        "label_delta_m": list(command.arguments["eef_position_delta"]),
        "label_turn_deg": _turn_angle_deg(turn),
        "demonstrated_delta_m": demonstrated.tolist(),
        "executed_delta_m": moved.tolist(),
        "cosine": cosine,
        "length_ratio": ratio,
        "turn_error_deg": turn_error,
        **{
            f"turn_error_{name}_deg": _turn_angle_deg(reached * recorded[1].rotation.inv())
            for name, reached in readings.items()
        },
        "agrees": bool(cosine >= MOVE_COSINE_MIN and low <= ratio <= high and turn_error <= TURN_ERROR_MAX_DEG),
    }


def audit_gripper_labels(trajectory: RobotTrajectory, report: SubgoalLabelReport) -> list[dict[str, Any]]:
    """For each grasp and place segment of ``trajectory`` labeled by ``report``: the label's sign (+1 closing, as
    LIBERO's action spec closes), the gripper command the demonstration recorded at the segment's start, the one the
    executor sends for the label, and the sign of the finger gap's change over :data:`GRIPPER_RESPONSE_STEPS` steps
    (negative closing). ``agrees`` holds when all four close, or all four open."""
    transitions = trajectory.transitions
    rows = []
    for segment in report.segments:
        if segment.command.name != "set_gripper":
            continue
        label = _CLOSE if segment.command.arguments["gripper"] == "close" else -_CLOSE
        start = transitions[segment.start]
        response = transitions[min(segment.start + GRIPPER_RESPONSE_STEPS, len(transitions) - 1)]
        # The executor reads the live quaternion where a demonstration records the axis-angle.
        state = start.observation.state
        quaternion = tuple(read_recorded_pose(state).rotation.as_quat())
        live = RobotObservation(0, (), {**state, "robot0_eef_quat": quaternion}, start.observation.instruction)
        execution = ToolCommandExecution(
            segment.command, live.state, gripper_command=-label, chunk_steps=1, max_steps=1
        )
        executed = execution.next_action(live)[LIBERO_GRIPPER_INDEX]
        gap_change = read_gripper_gap(response.observation.state) - read_gripper_gap(start.observation.state)
        recorded = start.executed_action[LIBERO_GRIPPER_INDEX]
        rows.append(
            {
                "phase": segment.phase,
                "start": segment.start,
                "label": label,
                "recorded": recorded,
                "executor": executed,
                "gap_change_m": gap_change,
                "agrees": bool(label == recorded == executed and -np.sign(gap_change) == label),
            }
        )
    return rows


def summarize_audit(rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    """The count of ``rows``, how many agree, and the 5th, 50th and 95th percentile of each of ``keys``."""
    summary: dict[str, Any] = {"count": len(rows), "agree": sum(bool(row["agrees"]) for row in rows)}
    for key in keys:
        values = [row[key] for row in rows]
        summary[key] = (
            None
            if not values
            else dict(zip(("p5", "p50", "p95"), np.percentile(values, [5, 50, 95]).tolist(), strict=False))
        )
    return summary
