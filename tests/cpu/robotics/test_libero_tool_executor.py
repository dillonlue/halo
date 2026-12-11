"""The LIBERO tool executor on a kinematic Panda: a move_by follows Neso's rest-to-rest quintic within LIBERO's measured
speed and acceleration, holds its target and converges on an arm lagging in position or in rotation, every action
within the controller's full scale; real demonstrations' labelled turns land on their recorded poses, read as Neso
reads them; set_gripper closes and opens while the arm holds; a step cap ends a command that cannot finish; move_to is
refused."""

import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from halo.robotics.libero import LIBERO_ACTION_SPEC, EndEffectorPose
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.policies.libero_tool_executor import (
    GRIPPER_OPEN_MIN_M,
    MOVE_BY_FINAL_HOLD_STEPS,
    PHASE1_GRASP_LIFT_M,
    POSITION_TOLERANCE_M,
    ROTATION_TOLERANCE_RAD,
    ToolCommandExecution,
    is_pose_reached,
)
from halo.robotics.schema import RobotObservation
from tests.common.repo import REPO_ROOT

_DEMONSTRATIONS = json.loads((REPO_ROOT / "tests/common/libero_spatial_segment_commands.json").read_text())[
    "demonstrations"
]
_TURNS = [
    segment
    for demonstration in _DEMONSTRATIONS
    for segment in demonstration["segments"]
    if "eef_rotation_delta_deg" in segment["command"]["arguments"]
]
_PERIOD_S = 1.0 / LIBERO_ACTION_SPEC.control_frequency_hz
_OPEN_GAP_M = 0.078
_DOWN = Rotation.from_rotvec((math.pi, 0.0, 0.0))


class _Panda:
    """A Panda that moves ``tracking`` of each OSC delta it is sent, 0.05 m and 0.5 rad a unit, the rotation applied in
    the world frame (1 tracks it exactly), its end effector never below ``floor``. The gripper command ramps 0.25 a step
    toward the commanded sign, robosuite 1.4's 0.01 per substep over 25 substeps; the gap follows the ramp, stopping on
    ``object_width`` while it closes and at ``open_stop`` while it opens."""

    def __init__(
        self,
        position,
        rotation,
        *,
        gap=_OPEN_GAP_M,
        command=-1.0,
        tracking=1.0,
        floor=-math.inf,
        object_width=0.0,
        open_stop=_OPEN_GAP_M,
    ):
        self.position, self.rotation, self.gap, self.command = np.asarray(position, float), rotation, gap, command
        self.tracking, self.floor, self.object_width, self.open_stop = tracking, floor, object_width, open_stop
        self.steps = 0

    def observation(self) -> RobotObservation:
        state = {
            "robot0_eef_pos": tuple(self.position),
            "robot0_eef_quat": tuple(self.rotation.as_quat()),
            "robot0_gripper_qpos": (self.gap / 2, -self.gap / 2),
        }
        return RobotObservation(step_index=self.steps, images=(), state=state, instruction="test")

    def step(self, action):
        action = np.asarray(action)
        assert np.all(np.abs(action) <= 1.0), action
        self.position = self.position + self.tracking * 0.05 * action[:3]
        self.position[2] = max(self.position[2], self.floor)
        self.rotation = Rotation.from_rotvec(self.tracking * 0.5 * action[3:6]) * self.rotation
        self.command = float(np.clip(self.command + 0.25 * np.sign(action[6]), -1.0, 1.0))
        ramp = _OPEN_GAP_M * (1 - self.command) / 2
        self.gap = max(ramp, self.object_width) if ramp < self.gap else min(ramp, self.open_stop)
        self.steps += 1


def _execute(command, panda, *, gripper_command=-1.0, chunk_steps=8, max_steps=400, grasp_lift_m=0.0):
    """Runs ``command`` on ``panda`` to its end: the execution, its actions and the positions before each step and
    after the last."""
    execution = ToolCommandExecution(
        command,
        panda.observation().state,
        gripper_command=gripper_command,
        chunk_steps=chunk_steps,
        max_steps=max_steps,
        grasp_lift_m=grasp_lift_m,
    )
    actions, positions = [], [panda.position]
    while (action := execution.next_action(panda.observation())) is not None:
        actions.append(action)
        panda.step(action)
        positions.append(panda.position)
    return execution, np.asarray(actions), np.asarray(positions)


def _move_by(delta, turn_deg=None):
    arguments = {"eef_position_delta": list(delta)}
    if turn_deg is not None:
        arguments["eef_rotation_delta_deg"] = list(turn_deg)
    return ToolCommand("Move.", "move_by", arguments)


def _quintic(u):
    return u**3 * (10 - 15 * u + 6 * u**2)


@pytest.mark.parametrize(
    ("distance", "limit"),
    [pytest.param(0.2, "speed", id="speed-limited"), pytest.param(0.04, "acceleration", id="acceleration-limited")],
)
def test_a_move_follows_the_quintic_within_the_speed_and_acceleration_limits(distance, limit):
    """On an arm that tracks each delta exactly, the steps land on the rest-to-rest quintic whose duration the tighter
    of 0.29 m/s and 2.4 m/s^2 sets, then hold the target five steps; the binding limit is reached and neither
    exceeded."""
    start = np.array([0.1, -0.2, 1.0])
    direction = np.array([2.0, -1.0, 2.0]) / 3.0
    execution, actions, positions = _execute(_move_by(direction * distance), _Panda(start, _DOWN))
    duration = max(1.875 * distance / 0.29, math.sqrt(10 / math.sqrt(3) * distance / 2.4))
    reference_steps = math.ceil(duration / _PERIOD_S)
    assert execution.outcome == "completed" and len(actions) == reference_steps + MOVE_BY_FINAL_HOLD_STEPS
    progress = _quintic(np.minimum(1.0, np.arange(len(positions)) * _PERIOD_S / duration))
    np.testing.assert_allclose(positions, start + progress[:, None] * direction * distance, atol=1e-12)
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / _PERIOD_S
    accelerations = np.abs(np.diff(speeds)) / _PERIOD_S
    assert speeds.max() <= 0.29 + 1e-9
    assert accelerations.max() <= 2.4 * 1.05
    if limit == "speed":
        assert speeds.max() > 0.99 * 0.29
    else:
        assert accelerations.max() > 0.75 * 2.4
    np.testing.assert_allclose(actions[:, 3:6], 0.0, atol=1e-12)
    np.testing.assert_array_equal(actions[:, 6], -1.0)


def test_a_lagging_arm_converges_within_tolerance_after_the_hold():
    """An arm that moves 40% of each delta trails the quintic by more than the tolerance mid-move, where the same
    increments sent open loop would leave it 60% short. Each action closes the error from the measured pose, so the
    arm ends within 5 mm, past the quintic and the five held steps."""
    start, delta = np.array([0.0, 0.0, 1.0]), np.array([0.15, 0.1, -0.12])
    execution, actions, positions = _execute(_move_by(delta), _Panda(start, _DOWN, tracking=0.4))
    duration = 1.875 * np.linalg.norm(delta) / 0.29
    progress = _quintic(np.minimum(1.0, np.arange(len(positions)) * _PERIOD_S / duration))
    lag = np.linalg.norm(positions - (start + progress[:, None] * delta), axis=1)
    assert execution.outcome == "completed"
    assert len(actions) >= math.ceil(duration / _PERIOD_S) + MOVE_BY_FINAL_HOLD_STEPS
    assert lag.max() > POSITION_TOLERANCE_M
    assert np.linalg.norm(positions[-1] - (start + delta)) <= POSITION_TOLERANCE_M


def test_a_pose_is_reached_within_5_mm_and_0_05_rad_the_rotation_counted_when_the_command_turns():
    target = EndEffectorPose(np.array([0.1, 0.2, 0.9]), _DOWN)
    yawed = Rotation.from_rotvec((0.0, 0.0, 1.0))

    def pose(offset_m, turn_rad):
        return EndEffectorPose(target.position + (offset_m, 0.0, 0.0), (yawed**turn_rad) * _DOWN)

    assert is_pose_reached(pose(0.0049, 0.049), target, rotates=True)
    assert not is_pose_reached(pose(0.0051, 0.0), target, rotates=True)
    assert not is_pose_reached(pose(0.0, 0.051), target, rotates=True)
    assert is_pose_reached(pose(0.0, 0.051), target, rotates=False)


def test_a_turn_that_lags_holds_the_command_open_until_the_rotation_arrives():
    """An arm that turns 5% of each rotation delta ends the quintic and its five held steps far from a 60-degree turn;
    its position is already there, and the command completes only once the rotation is within 0.05 rad."""
    panda = _Panda((0.0, 0.0, 1.0), _DOWN, tracking=0.05)
    command = _move_by((0.0, 0.0, 0.0), (0.0, 0.0, 60.0))
    execution = ToolCommandExecution(
        command, panda.observation().state, gripper_command=-1.0, chunk_steps=8, max_steps=400
    )
    target = Rotation.from_euler("xyz", (0.0, 0.0, 60.0), degrees=True) * _DOWN
    errors = []
    while (action := execution.next_action(panda.observation())) is not None:
        panda.step(action)
        errors.append((target * panda.rotation.inv()).magnitude())
    duration = max(1.875 * math.radians(60.0) / 0.48, math.sqrt(10 / math.sqrt(3) * math.radians(60.0) / 3.3))
    held = math.ceil(duration / _PERIOD_S) + MOVE_BY_FINAL_HOLD_STEPS
    assert execution.outcome == "completed" and len(errors) > held
    assert errors[held - 1] > ROTATION_TOLERANCE_RAD >= errors[-1]


def test_a_move_the_table_stops_saturates_at_full_scale_and_ends_at_the_step_cap():
    """A move 0.3 m down onto a table 1 cm below never arrives: the measured error outgrows a full-scale step, the
    executor sends -1 and never past it, and the command ends at its step cap."""
    start = np.array([0.0, 0.0, 1.0])
    panda = _Panda(start, _DOWN, floor=0.99)
    execution, actions, positions = _execute(_move_by((0.0, 0.0, -0.3)), panda, max_steps=60)
    assert execution.outcome == "step_cap" and len(actions) == 60 == execution.steps
    assert np.all(np.abs(actions[:, :6]) <= 1.0)
    assert np.sum(actions[:, 2] == -1.0) > 20
    assert positions[-1][2] == pytest.approx(0.99)


@pytest.mark.parametrize("segment", _TURNS, ids=lambda segment: f"{segment['phase']}-{segment['start']}")
def test_a_labelled_turn_lands_on_the_demonstration_s_recorded_pose(segment):
    """Two real LIBERO-Spatial demonstrations' turning labels, a 6-degree reach and a 33-degree carry. Run from the
    segment's recorded start pose, each label ends on the pose its demonstration recorded at the segment's end: the
    turn is fixed-axis XYZ Euler degrees composed before the start, as Neso's executor reads it. Composed in the end
    effector's own frame instead, the same turn would end more than 0.1 rad away."""
    start, end = segment["start_state"], segment["end_state"]
    command = ToolCommand(**segment["command"])
    rotation = Rotation.from_rotvec(start["robot0_eef_axis_angle"])
    panda = _Panda(start["robot0_eef_pos"], rotation)
    execution, _, _ = _execute(command, panda)
    recorded = Rotation.from_rotvec(end["robot0_eef_axis_angle"])
    assert execution.outcome == "completed"
    np.testing.assert_allclose(panda.position, end["robot0_eef_pos"], atol=2e-4)
    assert (panda.rotation * recorded.inv()).magnitude() < 1e-3
    body_frame = rotation * Rotation.from_euler("xyz", command.arguments["eef_rotation_delta_deg"], degrees=True)
    assert (body_frame * recorded.inv()).magnitude() > 0.1


def test_a_move_keeps_the_gripper_command_in_force():
    _, actions, _ = _execute(_move_by((0.05, 0.0, 0.05)), _Panda((0, 0, 1), _DOWN, command=1.0), gripper_command=1.0)
    np.testing.assert_array_equal(actions[:, 6], 1.0)


def test_set_gripper_closes_on_an_object_and_opens_again_while_the_arm_holds():
    """A close ends once the fingers stopped on the object for a chunk; an open once they stood still a chunk at least
    0.07 m apart. The arm holds its entry pose through both."""
    panda = _Panda((0.1, 0.2, 0.9), _DOWN, object_width=0.02)
    close = ToolCommand("Grip.", "set_gripper", {"gripper": "close"})
    execution, actions, positions = _execute(close, panda)
    assert execution.outcome == "completed" and panda.gap == pytest.approx(0.02)
    np.testing.assert_array_equal(actions[:, 6], 1.0)
    np.testing.assert_allclose(actions[:, :6], 0.0, atol=1e-12)
    np.testing.assert_allclose(positions - positions[0], 0.0, atol=1e-12)
    closing_steps = len(actions)
    assert closing_steps > 8
    execution, actions, _ = _execute(ToolCommand("Release.", "set_gripper", {"gripper": "open"}), panda)
    assert execution.outcome == "completed" and panda.gap >= GRIPPER_OPEN_MIN_M
    np.testing.assert_array_equal(actions[:, 6], -1.0)


def test_an_open_that_stops_short_of_open_ends_at_the_step_cap():
    """Fingers held 5 cm apart settle but are not open: the command runs to its cap."""
    panda = _Panda((0.1, 0.2, 0.9), _DOWN, gap=0.02, command=1.0, open_stop=0.05)
    open_ = ToolCommand("Release.", "set_gripper", {"gripper": "open"})
    execution, actions, _ = _execute(open_, panda, max_steps=40)
    assert execution.outcome == "step_cap" and len(actions) == 40 and panda.gap == pytest.approx(0.05)


def test_teacher_grasp_lifts_after_settling_and_only_on_the_first_close():
    panda = _Panda((0, 0, 0.92), _DOWN, object_width=0.02)
    close = ToolCommand("Grasp.", "set_gripper", {"gripper": "close"})
    execution, actions, poses = _execute(close, panda, grasp_lift_m=PHASE1_GRASP_LIFT_M)
    assert execution.outcome == "completed"
    np.testing.assert_array_equal(actions[:, 6], 1.0)
    # The fingers need six steps to reach the object and eight more to establish a steady gap.
    np.testing.assert_allclose(poses[:15], np.broadcast_to(poses[0], (15, 3)), atol=1e-12)
    assert poses[-1, 2] - poses[0, 2] == pytest.approx(PHASE1_GRASP_LIFT_M)
    repeated, actions, _ = _execute(close, panda, gripper_command=1.0, grasp_lift_m=PHASE1_GRASP_LIFT_M)
    assert repeated.outcome == "completed"
    np.testing.assert_allclose(actions[:, :6], 0.0, atol=1e-12)


def test_teacher_grasp_capped_during_the_lift_is_incomplete():
    panda = _Panda((0, 0, 0.92), _DOWN, object_width=0.02)
    close = ToolCommand("Grasp.", "set_gripper", {"gripper": "close"})
    execution, _, poses = _execute(close, panda, grasp_lift_m=PHASE1_GRASP_LIFT_M, max_steps=17)
    assert execution.outcome == "step_cap"
    assert 0 < poses[-1, 2] - poses[0, 2] < PHASE1_GRASP_LIFT_M


def test_move_to_is_refused_as_libero_records_no_base_position():
    move_to = ToolCommand("Back to the start.", "move_to", {"eef_position": [0.45, 0.0, 0.25]})
    with pytest.raises(ValueError, match="records no robot base position"):
        ToolCommandExecution(
            move_to, _Panda((0, 0, 1), _DOWN).observation().state, gripper_command=-1.0, chunk_steps=8, max_steps=48
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
