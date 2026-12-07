"""Action tokens round-trip within half a bin, keep the gripper's and mode's side of 0 and refuse malformed text; robot
tool calls expand into chunks the controller can follow (no step past full scale, none past the decision's budget) whose
net motion is what the call asked for."""

import tracemalloc

import numpy as np
import pytest

from halo.robotics.policies.action_tokens import ActionTokenCodec
from halo.robotics.policies.robot_tools import RobotToolCodec, RobotToolState
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC

SPEC = PANDA_OMRON_ACTION_SPEC
STATE = RobotToolState(eef_position=(0.5, 0.0, 0.8), gripper_command=-1.0)


def _component(chunk, name):
    component = SPEC.component(name)
    return chunk[:, component.start : component.stop]


def test_action_tokens_round_trip_within_a_bin():
    codec = ActionTokenCodec(SPEC, bins=256, max_actions=8)
    actions = np.random.default_rng(0).uniform(-1, 1, size=(8, 12))
    decoded = codec.decode(codec.encode(actions))
    assert decoded.error is None and decoded.actions.shape == (8, 12)
    assert np.abs(decoded.actions - actions).max() <= 1 / 255 + 1e-12
    np.testing.assert_array_equal(codec.decode(codec.encode(decoded.actions)).actions, decoded.actions)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("no block", "expected one <actions> block, found 0"),
        ("<actions>\n1 2 3\n</actions>", "line 0 is not 12 integers"),
        ("<actions>\n" + " ".join(["300"] * 12) + "\n</actions>", "bin above 255"),
        ("<actions>\n" + "\n".join([" ".join(["1"] * 12)] * 9) + "\n</actions>", "1 to 8 action lines, found 9"),
        ("<actions></actions><actions></actions>", "found 2"),
        ("<actions>\n" + " ".join(["\u00b2"] * 12) + "\n</actions>", "line 0 is not 12 integers"),
        ("<actions>\n" + " ".join(["9" * 5000] * 12) + "\n</actions>", "bin above 255"),
    ],
    ids=["no-block", "short-line", "bin-too-high", "too-many-lines", "two-blocks", "superscript-two", "5000-digits"],
)
def test_malformed_action_tokens_are_reported(text, match):
    decoded = ActionTokenCodec(SPEC, max_actions=8).decode(text)
    assert decoded.actions.shape == (0, 12) and match in decoded.error


@pytest.mark.parametrize("bins", [256, 255, 2])
def test_sign_components_keep_their_side_of_zero(bins):
    """Mode 0 is arm mode and gripper 0 does not close; with no bin at 0 they must not round up to base mode or close."""
    values = np.array([0.0, 1e-4, -1e-4, 1.0, -1.0])
    chunk = np.zeros((len(values), 12))
    chunk[:, 6] = chunk[:, 11] = values
    codec = ActionTokenCodec(SPEC, bins=bins, max_actions=8)
    decoded = codec.decode(codec.encode(chunk)).actions
    for column in (6, 11):
        np.testing.assert_array_equal(decoded[:, column] > 0, values > 0)
    assert np.abs(decoded[:, :6]).max() <= 1 / (bins - 1) + 1e-12


def test_encoding_refuses_out_of_bounds_actions():
    with pytest.raises(ValueError, match="out of bounds"):
        ActionTokenCodec(SPEC).encode(np.full((1, 12), 1.5))


def test_move_by_splits_into_full_scale_steps_with_the_requested_net_motion():
    decoded = RobotToolCodec().decode(
        [{"name": "move_by", "arguments": {"eef_position_delta": [0.12, -0.03, 0.0]}}], STATE
    )
    assert decoded.error is None and len(decoded.actions) == 3
    position = _component(decoded.actions, "end_effector_position")
    assert np.abs(position).max() <= 1.0
    np.testing.assert_allclose(position.sum(axis=0) * 0.05, [0.12, -0.03, 0.0])
    assert (_component(decoded.actions, "control_mode") == -1).all()
    assert (_component(decoded.actions, "gripper_close") == -1).all()


def test_move_to_aims_from_the_current_position_and_gripper_persists():
    calls = [
        {"name": "set_gripper", "arguments": {"gripper": "close"}},
        {"name": "move_to", "arguments": '{"eef_position": [0.6, 0.0, 0.8]}'},
    ]
    decoded = RobotToolCodec().decode(calls, STATE)
    assert decoded.error is None and len(decoded.actions) == 10 + 2
    np.testing.assert_allclose(_component(decoded.actions, "end_effector_position").sum(axis=0) * 0.05, [0.1, 0, 0])
    assert (_component(decoded.actions, "gripper_close") == 1).all()


def test_a_gripper_change_lasts_until_the_fingers_reach_the_other_end():
    """robosuite's PandaGripper.format_action moves its command 0.2 per step toward the sign asked for, within [-1, 1]."""
    decoded = RobotToolCodec().decode([{"name": "set_gripper", "arguments": {"gripper": "close"}}], STATE)
    command = STATE.gripper_command
    for action in _component(decoded.actions, "gripper_close")[:, 0]:
        command = float(np.clip(command + 0.2 * np.sign(action), -1.0, 1.0))
    assert command == 1.0


def test_a_motion_a_hair_past_whole_steps_stays_inside_the_bounds():
    """0.15 m plus 40 picometres is within the rounding slack, so it takes three steps, each past full scale by 3e-10
    before the clip."""
    decoded = RobotToolCodec().decode(
        [{"name": "move_by", "arguments": {"eef_position_delta": [0.15 + 4e-11, 0.0, 0.0]}}], STATE
    )
    assert decoded.error is None and len(decoded.actions) == 3
    for row in decoded.actions:
        SPEC.validate_action(row)


def test_move_base_drives_in_base_mode():
    decoded = RobotToolCodec().decode([{"name": "move_base", "arguments": {"forward_m": 0.2, "yaw_deg": 9.0}}], STATE)
    assert decoded.error is None
    assert (_component(decoded.actions, "control_mode") == 1).all()
    translation = _component(decoded.actions, "base_translation")
    assert np.abs(translation).max() <= 1.0
    np.testing.assert_allclose(translation.sum(axis=0) * 1.0 / 20, [0.2, 0.0])
    np.testing.assert_allclose(_component(decoded.actions, "base_yaw").sum() * 1.5 / 20, np.radians(9.0))


@pytest.mark.parametrize(
    ("calls", "match"),
    [
        ([], "no tool call"),
        ([{"name": "fly", "arguments": {}}], "unknown tool 'fly'"),
        ([{"name": "move_by", "arguments": {"eef_position_delta": [1, 2]}}], "three finite numbers"),
        ([{"name": "set_gripper", "arguments": {"gripper": "half"}}], "'open' or 'close'"),
        ([{"name": "move_by", "arguments": "{not json"}], "move_by"),
        ([{"name": "move_by", "arguments": {"eef_position_delta": [4.0, 0, 0]}}], "needs 80 steps, above the 64 left"),
        ([{"name": "move_by", "arguments": {"eef_position_delta": [1e308, 0, 0]}}], "above the 64 left"),
        ([{"name": "move_base", "arguments": {"forward_m": 1e308}}], "above the 64 left"),
        ([{"name": "set_gripper", "arguments": {"gripper": "close"}}] * 7, "needs 10 steps, above the 4 left"),
        ([{"name": "move_base", "arguments": {"forwad_m": 0.3}}], "unknown arguments ['forwad_m']"),
        (
            [{"name": "move_by", "arguments": {"eef_position_delta": [0, 0, 0], "eef_rotation_delta": [0, 0, 9]}}],
            "unknown arguments ['eef_rotation_delta']",
        ),
        ([{"name": "move_by", "arguments": {"eef_position_delta": [True, 0, 0]}}], "finite number, got True"),
        ([{"name": "move_base", "arguments": {"forward_m": True}}], "finite number, got True"),
        ([{"name": "move_base", "arguments": {"forward_m": "0.3"}}], "finite number, got '0.3'"),
        ([{"name": "move_base", "arguments": {}}], "names none of"),
        ([{"name": "move_by", "arguments": "[0.1, 0, 0]"}], "arguments must be an object"),
        ([{"name": "move_by", "arguments": {"eef_position_delta": [10**400, 0, 0]}}], "too large"),
    ],
)
def test_bad_tool_calls_are_reported(calls, match):
    decoded = RobotToolCodec().decode(calls, STATE)
    assert decoded.actions.shape == (0, 12) and match in decoded.error


def test_a_call_past_the_budget_is_refused_before_its_chunk_is_allocated():
    """A 1e5-step request would allocate 9.6 MB of actions; refusing it must allocate none of them."""
    tracemalloc.start()
    try:
        decoded = RobotToolCodec().decode(
            [{"name": "move_by", "arguments": {"eef_position_delta": [5000.0, 0, 0]}}], STATE
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "above the 64 left" in decoded.error and peak < 1_000_000


def test_move_base_raises_the_torso_within_full_scale_steps():
    decoded = RobotToolCodec().decode([{"name": "move_base", "arguments": {"torso_m": 0.12}}], STATE)
    assert decoded.error is None and len(decoded.actions) == 3
    torso = _component(decoded.actions, "torso")
    assert np.abs(torso).max() <= 1.0
    np.testing.assert_allclose(torso.sum() * 0.05, 0.12)
    assert (_component(decoded.actions, "control_mode") == 1).all()


def test_encoded_calls_replay_every_part_of_a_chunk():
    """Every part moves on every step whatever the mode, so the calls keep each part's net motion, torso included."""
    chunk = np.random.default_rng(1).uniform(-1, 1, size=(8, 12))
    chunk[:, 11] = np.where(np.arange(8) < 4, 1.0, -1.0)
    codec = RobotToolCodec()
    replayed = codec.decode(codec.encode(chunk, gripper_before=-1.0), STATE)
    assert replayed.error is None
    scales = {
        "end_effector_position": 0.05,
        "end_effector_rotation": 0.5,
        "base_translation": 1.0 / 20,
        "base_yaw": 1.5 / 20,
        "torso": 0.05,
    }
    for name, scale in scales.items():
        np.testing.assert_allclose(
            _component(replayed.actions, name).sum(axis=0) * scale,
            _component(chunk, name).sum(axis=0) * scale,
            atol=1e-4,
            err_msg=name,
        )


def test_a_demonstrated_chunk_encodes_to_calls_with_its_net_motion():
    chunk = np.zeros((6, 12))
    chunk[:, 0] = 0.5
    chunk[:, 11] = -1
    chunk[3:, 6] = 1.0
    codec = RobotToolCodec()
    calls = codec.encode(chunk, gripper_before=-1.0)
    assert [c["name"] for c in calls] == ["move_by", "set_gripper"]
    assert calls[0]["arguments"]["eef_position_delta"] == [0.15, 0.0, 0.0]
    replayed = codec.decode(calls, STATE)
    np.testing.assert_allclose(_component(replayed.actions, "end_effector_position").sum(axis=0) * 0.05, [0.15, 0, 0])


def test_a_chunk_whose_calls_would_pass_the_budget_is_not_encoded():
    """Every part at full scale on every step: 32 such steps expand past the 64 a decision decodes, 8 fit."""
    codec = RobotToolCodec()
    with pytest.raises(ValueError, match="past the 64-step decision budget"):
        codec.encode(np.ones((32, 12)), gripper_before=-1.0)
    replayed = codec.decode(codec.encode(np.ones((8, 12)), gripper_before=-1.0), STATE)
    assert replayed.error is None and len(replayed.actions) <= codec.max_actions


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
