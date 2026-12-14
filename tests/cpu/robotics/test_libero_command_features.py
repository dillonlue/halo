"""The numbers a LIBERO tool command hands a flow expert, on hand-made states: a move_by's target, what remains of it at
its issue and at its target, the elapsed steps and the tool; a set_gripper's gripper and no target; no command; the
orientation's continuity where a rotation vector jumps; and the scales a record holds."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from halo.robotics.policies.libero_command_features import (
    LIBERO_COMMAND_FEATURE_DIM,
    LIBERO_COMMAND_FEATURE_PARTS,
    LIBERO_COMMAND_FEATURES_VERSION,
    LIBERO_TOOL_NAMES,
    LiberoCommandFeatureScales,
    build_libero_command_features,
)
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.policies.normalization import BoundsQ99

# Bounds that map x and y as they are and z less 1, so a normalized position reads off by hand.
STATE_BOUNDS = BoundsQ99(
    q01=(-1.0, -1.0, 0.0, -4, -4, -4, 0, -0.04), q99=(1.0, 1.0, 2.0, 4, 4, 4, 0.04, 0), mask=(True,) * 8
)
SCALES = LiberoCommandFeatureScales(max_steps=88, translation_m=0.1, rotation_rad=0.5)
# The gripper pointing down, as LIBERO's Panda holds it.
DOWN = Rotation.from_rotvec([math.pi, 0.0, 0.0])
ISSUED = [0.1, 0.2, 1.0, *DOWN.as_rotvec(), 0.03, -0.03]
DELTA = [0.05, -0.1, 0.02]
MOVE = ToolCommand(
    "Reaching the bowl.", "move_by", {"eef_position_delta": DELTA, "eef_rotation_delta_deg": [0, 0, 30]}
)


def _parts(vector: torch.Tensor) -> dict[str, np.ndarray]:
    return {name: vector[part].numpy() for name, part in LIBERO_COMMAND_FEATURE_PARTS.items()}


def _features(command, issued, current, steps: int) -> dict[str, np.ndarray]:
    vector = build_libero_command_features(
        command, issued, current, elapsed_steps=steps, state_bounds=STATE_BOUNDS, scales=SCALES
    )
    assert vector.dtype == torch.float32 and vector.shape == (LIBERO_COMMAND_FEATURE_DIM,)
    return _parts(vector)


def _tool(name: str) -> list[float]:
    return [float(tool == name) for tool in LIBERO_TOOL_NAMES]


def test_a_move_by_resolves_its_target_and_what_remains_at_its_issue_and_at_its_target():
    """Issued at the gripper pointing down, a 30-degree turn about the world z axis puts the target orientation's first
    two columns at (cos, sin, 0) and (sin, -cos, 0). At its issue, the remaining translation is the delta and the
    remaining rotation the turn, each over its scale; at the target pose, 44 steps later, both are 0 and half the step
    cap has run."""
    cos, sin = math.cos(math.radians(30)), math.sin(math.radians(30))
    at_issue = _features(MOVE, ISSUED, ISSUED, 0)
    np.testing.assert_array_equal(at_issue["tool"], _tool("move_by"))
    np.testing.assert_allclose(at_issue["issued_position"], [0.1, 0.2, 0.0], atol=1e-7)
    np.testing.assert_allclose(at_issue["issued_orientation"], [1, 0, 0, 0, -1, 0], atol=1e-7)
    np.testing.assert_allclose(at_issue["target_position"], [0.15, 0.1, 0.02], atol=1e-7)
    np.testing.assert_allclose(at_issue["target_orientation"], [cos, sin, 0, sin, -cos, 0], atol=1e-7)
    np.testing.assert_allclose(at_issue["remaining_translation"], [0.5, -1.0, 0.2], atol=1e-6)
    np.testing.assert_allclose(at_issue["remaining_rotation"], [0, 0, math.radians(30) / 0.5], atol=1e-6)
    np.testing.assert_array_equal(at_issue["gripper"], [0.0])
    np.testing.assert_array_equal(at_issue["elapsed_steps"], [0.0])
    target = Rotation.from_euler("z", 30, degrees=True) * DOWN
    reached = [0.15, 0.1, 1.02, *target.as_rotvec(), 0.03, -0.03]
    at_target = _features(MOVE, ISSUED, reached, 44)
    np.testing.assert_allclose(at_target["remaining_translation"], 0.0, atol=1e-6)
    np.testing.assert_allclose(at_target["remaining_rotation"], 0.0, atol=1e-6)
    np.testing.assert_array_equal(at_target["elapsed_steps"], [0.5])
    for part in ("issued_position", "issued_orientation", "target_position", "target_orientation"):
        np.testing.assert_array_equal(at_target[part], at_issue[part])


def test_a_reversed_move_by_reverses_what_remains():
    """The counterfactual the Phase-1 check swaps in: the delta's sign flipped, at the same states, flips the
    remaining translation, which the expert reads directly."""
    reversed_move = ToolCommand(MOVE.reasoning, "move_by", {"eef_position_delta": [-v for v in DELTA]})
    forward = ToolCommand(MOVE.reasoning, "move_by", {"eef_position_delta": DELTA})
    np.testing.assert_allclose(
        _features(reversed_move, ISSUED, ISSUED, 0)["remaining_translation"],
        -_features(forward, ISSUED, ISSUED, 0)["remaining_translation"],
        atol=1e-6,
    )


@pytest.mark.parametrize(("command", "gripper"), [("close", 1.0), ("open", -1.0)])
def test_a_set_gripper_carries_its_gripper_and_its_issuing_pose_and_resolves_no_target(command, gripper):
    grip = ToolCommand("Closing on the bowl.", "set_gripper", {"gripper": command})
    moved = [0.3, 0.2, 1.1, *DOWN.as_rotvec(), 0.01, -0.01]
    features = _features(grip, ISSUED, moved, 11)
    np.testing.assert_array_equal(features["tool"], _tool("set_gripper"))
    np.testing.assert_array_equal(features["gripper"], [gripper])
    np.testing.assert_allclose(features["issued_position"], [0.1, 0.2, 0.0], atol=1e-7)
    for part in ("target_position", "target_orientation", "remaining_translation", "remaining_rotation"):
        np.testing.assert_array_equal(features[part], 0.0)
    np.testing.assert_array_equal(features["elapsed_steps"], [np.float32(11 / 88)])


def test_a_move_to_names_its_tool_and_no_command_gives_every_part_zero():
    """LIBERO records no base frame to place a move_to's target in; a decision yet to draw its span has no command. A
    move_by too large for fp32 is refused, as its features would turn every density into NaN."""
    move_to = _features(ToolCommand("Moving.", "move_to", {"eef_position": [0.4, 0.0, 0.2]}), ISSUED, ISSUED, 0)
    np.testing.assert_array_equal(move_to["tool"], _tool("move_to"))
    np.testing.assert_array_equal(move_to["remaining_translation"], 0.0)
    nothing = build_libero_command_features(
        None, ISSUED, ISSUED, elapsed_steps=5, state_bounds=STATE_BOUNDS, scales=SCALES
    )
    assert torch.equal(nothing, torch.zeros(LIBERO_COMMAND_FEATURE_DIM))
    huge = ToolCommand(MOVE.reasoning, "move_by", {"eef_position_delta": [1e39, 0.0, 0.0]})
    with pytest.raises(ValueError, match="past fp32's range"):
        build_libero_command_features(huge, ISSUED, ISSUED, elapsed_steps=0, state_bounds=STATE_BOUNDS, scales=SCALES)
    with pytest.raises(ValueError, match="runs from its issue"):
        build_libero_command_features(MOVE, ISSUED, ISSUED, elapsed_steps=-1, state_bounds=STATE_BOUNDS, scales=SCALES)


def test_two_nearby_downward_orientations_stay_near_where_their_rotation_vectors_jump():
    """Turned 0.01 rad either way about the world z axis from pointing down, two poses' rotation vectors lie almost
    2 pi apart, as a recorded axis-angle can; their orientation parts stay within 0.03."""
    poses = [Rotation.from_euler("z", angle) * DOWN for angle in (0.01, -0.01)]
    vectors = [pose.as_rotvec() for pose in poses]
    flipped = vectors[1] / np.linalg.norm(vectors[1]) * (np.linalg.norm(vectors[1]) - 2 * math.pi)
    assert np.linalg.norm(vectors[0] - flipped) > 6, "premise: one axis-angle wraps past pi"
    states = [[0.1, 0.2, 1.0, *vector, 0.03, -0.03] for vector in (vectors[0], flipped)]
    near = [_features(MOVE, state, state, 0)["issued_orientation"] for state in states]
    assert np.abs(near[0] - near[1]).max() < 0.03


def test_the_scales_round_trip_through_a_record_and_refuse_another_layout_or_a_bad_value():
    """The record names the layout's version, its parts and the tool order the one-hot follows, so a record of another
    version or another tool order, whose numbers would read otherwise under the same name, is refused."""
    record = SCALES.to_json_dict()
    assert record["version"] == LIBERO_COMMAND_FEATURES_VERSION and record["tools"] == list(LIBERO_TOOL_NAMES)
    assert LiberoCommandFeatureScales.from_json_dict(record) == SCALES
    for changed in ({"version": "halo-libero-command-features/0"}, {"tools": list(reversed(LIBERO_TOOL_NAMES))}):
        with pytest.raises(ValueError, match="laid out as"):
            LiberoCommandFeatureScales.from_json_dict({**record, **changed})
    for bad in ({"max_steps": 0}, {"max_steps": 8, "translation_m": 0.0}, {"max_steps": 8, "rotation_rad": True}):
        with pytest.raises(ValueError, match="LiberoCommandFeatureScales"):
            LiberoCommandFeatureScales(**bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
