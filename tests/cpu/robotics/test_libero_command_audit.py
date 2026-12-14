"""The audit of LIBERO's command labels: a gripper label held to the recorded command, the fingers' response and the
executor's command, which catches a demonstration whose gripper channel is flipped; a move label run by the executor
on a kinematic Panda lands on the demonstrator's displacement and world-frame turn, read in Neso's fixed-axis XYZ Euler
degrees, and an executor composing the turn in the body frame is caught; and the audit script on the fake server
reports every label of the demonstration it replays."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_command_audit import TURN_ERROR_MAX_DEG, audit_gripper_labels, audit_move_label
from halo.robotics.datasets.libero_subgoals import SubgoalSegment, build_subgoal_label_report
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import EndEffectorPose
from halo.robotics.policies import libero_tool_executor
from halo.robotics.policies.libero_tool_commands import ToolCommand, resolve_tool_turn, resolve_tool_turn_degrees
from halo.robotics.policies.libero_tool_executor import ToolCommandExecution
from halo.robotics.schema import RobotObservation
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.libero_primitives import CHUNK, FAKE_PICK_PLACE, SUITE
from tests.common.libero_subgoal_demonstrations import pointing_down, ramped_gaps, subgoal_demonstration
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE

AUDIT = load_script_module("scripts/before_training/audit_libero_command_labels.py")
# One grasp: open 20 steps, closed 24, open 12, the end effector lifting through the carry.
_COMMANDS = [-1] * 20 + [1] * 24 + [-1] * 12
_HEIGHTS = [0.1] * 20 + [0.1 + 0.01 * k for k in range(24)] + [0.33] * 12


def test_the_gripper_audit_agrees_with_a_demonstration_and_catches_its_flipped_gripper_channel(tmp_path):
    """The grasp closes and the place opens as the recorded command, the executor and the fingers all do. Recorded
    with the gripper channel negated, the same fingers close under what the labels call an open and open under a
    close: every gripper label disagrees, naming the step it starts at."""
    images = TrajectoryStore(tmp_path).images
    gaps = ramped_gaps(_COMMANDS)
    good = subgoal_demonstration(images, "good", _COMMANDS, gaps=gaps, heights=_HEIGHTS)
    rows = audit_gripper_labels(good, build_subgoal_label_report(good, chunk_steps=CHUNK))
    assert [(row["phase"], row["label"], row["agrees"]) for row in rows] == [
        ("grasp", 1.0, True),
        ("place", -1.0, True),
    ]
    flipped = subgoal_demonstration(
        images, "flipped", [-command for command in _COMMANDS], gaps=gaps, heights=_HEIGHTS
    )
    rows = audit_gripper_labels(flipped, build_subgoal_label_report(flipped, chunk_steps=CHUNK))
    assert [(row["start"], row["agrees"]) for row in rows] == [(20, False), (44, False)]
    assert [np.sign(row["gap_change_m"]) for row in rows] == [-1, 1]


def _run_on_kinematic_panda(command: ToolCommand, entry: EndEffectorPose) -> EndEffectorPose:
    """Where ``command`` leaves a Panda that moves exactly the OSC deltas it is sent, 0.05 m and 0.5 rad a unit, its
    rotation applied in the world frame, from ``entry``."""
    pose = entry

    def observe(step: int) -> RobotObservation:
        state = {"robot0_eef_pos": tuple(pose.position), "robot0_eef_quat": tuple(pose.rotation.as_quat())}
        return RobotObservation(step, (), state, "test")

    execution = ToolCommandExecution(command, observe(0).state, gripper_command=-1.0, chunk_steps=CHUNK, max_steps=200)
    step = 0
    while (action := execution.next_action(observe(step))) is not None:
        action = np.asarray(action)
        pose = EndEffectorPose(
            pose.position + 0.05 * action[:3], Rotation.from_rotvec(0.5 * action[3:6]) * pose.rotation
        )
        step += 1
    assert execution.outcome == "completed"
    return pose


def _body_frame_target(command: ToolCommand, entry: EndEffectorPose) -> EndEffectorPose:
    return EndEffectorPose(
        entry.position + np.asarray(command.arguments["eef_position_delta"]),
        entry.rotation * resolve_tool_turn(command),
    )


def test_a_move_label_run_by_the_executor_lands_on_the_demonstrated_turn_and_a_body_frame_turn_is_caught(
    monkeypatch,
):
    """A demonstrator turns 10, 20 and 30 degrees about world x, y and z while moving 12 cm. Its label, run on a
    kinematic Panda, lands on the recorded displacement and turn; read as Neso writes it the label's turn lands on the
    recorded end, while the body-frame and intrinsic readings miss it. An executor that composed the turn in the body
    frame moves the same distance but turns elsewhere, and the audit flags it."""
    start = EndEffectorPose(np.array([0.1, -0.05, 0.3]), Rotation.from_rotvec(pointing_down(30.0)))
    turn = Rotation.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True)
    delta = np.array([0.08, 0.06, -0.06])
    recorded = (start, EndEffectorPose(start.position + delta, turn * start.rotation))
    arguments = {"eef_position_delta": delta.tolist(), "eef_rotation_delta_deg": resolve_tool_turn_degrees(turn)}
    segment = SubgoalSegment("reach", 0, 30, ToolCommand("Reaching.", "move_by", arguments))
    row = audit_move_label(segment, recorded, (start, _run_on_kinematic_panda(segment.command, start)))
    assert row["agrees"] and row["cosine"] > 0.999 and abs(row["length_ratio"] - 1) < 0.05
    assert row["turn_error_deg"] < 3.0 and row["turn_error_extrinsic_deg"] < 1e-6
    assert row["turn_error_body_frame_deg"] > TURN_ERROR_MAX_DEG and row["turn_error_intrinsic_deg"] > 1.0
    monkeypatch.setattr(libero_tool_executor, "resolve_move_by_target", _body_frame_target)
    body = audit_move_label(segment, recorded, (start, _run_on_kinematic_panda(segment.command, start)))
    assert not body["agrees"] and body["turn_error_deg"] > TURN_ERROR_MAX_DEG and body["cosine"] > 0.999


@pytest.mark.parametrize("phase", ["reach", "carry"])
def test_a_move_label_that_runs_the_other_way_or_a_third_of_the_distance_is_flagged(phase):
    start = EndEffectorPose(np.zeros(3), Rotation.identity())
    recorded = (start, EndEffectorPose(np.array([0.1, 0.0, 0.0]), Rotation.identity()))
    segment = SubgoalSegment(phase, 0, 10, ToolCommand("Moving.", "move_by", {"eef_position_delta": [0.1, 0, 0]}))
    for end in ([-0.1, 0.0, 0.0], [0.03, 0.0, 0.0]):
        assert not audit_move_label(segment, recorded, (start, EndEffectorPose(np.array(end), Rotation.identity())))[
            "agrees"
        ]


def test_the_audit_script_runs_every_label_of_a_replayed_demonstration_on_the_fake(tmp_path):
    """The script labels every demonstration's gripper segments, and of the one demonstration it replays on the fake it
    runs each reach and carry label and each gripper label from the state the replay reaches, naming the
    demonstration."""
    _, manifests = ingest_lerobot_libero(
        tmp_path, SUITE, frame_shape=(16, 16, 3), lengths=(60,), one_grasp=True, episodes_per_task=4
    )
    flags = ["--store", str(tmp_path / "store"), "--manifest", str(manifests["train"]), "--out", str(tmp_path / "out")]
    flags += ["--tasks", FAKE_PICK_PLACE[SUITE], "--demonstrations-per-task", "1", "--init-states", "2-7"]
    flags += ["--chunk-steps", str(CHUNK), "--max-command-steps", "12"]
    with LIBERO_FAKE.running("--success-at", "0") as url:
        assert AUDIT.main([*flags, "--sim-endpoints", url]) == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    demonstrations = list(read_split(TrajectoryStore(tmp_path / "store"), manifests["train"]))
    assert report["demonstrations"] == {"labeled": len(demonstrations), "replayed": 1}
    assert sum(group["count"] for group in report["gripper_labels"]["groups"].values()) == 2 * len(demonstrations)
    moves, grips = report["move_labels"]["groups"], report["executed_gripper_labels"]["groups"]
    assert {name: group["count"] for name, group in moves.items()} == {f"{SUITE}/carry": 1, f"{SUITE}/reach": 1}
    assert {name: group["count"] for name, group in grips.items()} == {f"{SUITE}/grasp": 1, f"{SUITE}/place": 1}
    replayed = {row["trajectory_id"] for row in report["move_labels"]["disagreements"]}
    assert replayed <= {trajectory.trajectory_id for trajectory in demonstrations}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
