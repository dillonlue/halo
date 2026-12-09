"""The LIBERO conversion every native binding shares, on a binding that adds nothing: lerobot's 8-D state of eef
position, axis-angle and fingers, and the vectors it names when an observation lacks them, each decision's payload and
digest over the frames, state and instruction, and the embodiment record and the cameras it accepts."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.libero import (
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_CAMERAS,
    LIBERO_FRAME_ORIENTATION,
    lerobot_libero_state,
)
from halo.robotics.policies.libero_policy import LiberoPolicyBase, build_libero_embodiment, read_libero_frames
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.schema import RobotObservation

INSTRUCTION = "pick up the milk and place it in the basket"


class _Binding(LiberoPolicyBase):
    """The shared conversion alone."""

    def interpret(self, prepared, raw, *, policy_version, sampling):
        raise NotImplementedError("the shared conversion's tests decode nothing")


def _state(seed: int) -> dict[str, tuple[float, ...]]:
    rng = np.random.default_rng(seed)
    quat = rng.normal(size=4)
    quat *= np.sign(quat[3]) / np.linalg.norm(quat)
    return {
        "robot0_eef_pos": tuple(rng.normal(size=3)),
        "robot0_eef_quat": tuple(quat),
        "robot0_gripper_qpos": tuple(rng.normal(size=2)),
        "robot0_joint_pos": tuple(rng.normal(size=7)),
    }


def _observation(store, seed: int) -> tuple[RobotObservation, dict[str, np.ndarray]]:
    """An observation whose frames are stored as Halo stores LIBERO's (MuJoCo's render, rows flipped), and the raw
    renders by camera."""
    rng = np.random.default_rng(seed)
    raw = {camera: rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for camera in LIBERO_CAMERAS}
    images = tuple(store.images.put(np.ascontiguousarray(raw[c][::-1]), c) for c in reversed(LIBERO_CAMERAS))
    return RobotObservation(0, images, _state(seed), INSTRUCTION), raw


@pytest.fixture
def store(tmp_path) -> TrajectoryStore:
    return TrajectoryStore(tmp_path / "store")


def _binding(store) -> _Binding:
    return _Binding("libero:test", store.images, embodiment_adapter=build_libero_embodiment([("scene", "agentview")]))


def test_the_state_is_lerobot_s_eef_position_axis_angle_and_fingers():
    """Against float64 axis-angles written out here: identity, a quarter turn about z, and lerobot's own reading of a
    negative-w quaternion, an angle past π about the flipped axis rather than the shorter turn."""
    half = math.radians(100) / 2
    cases = {
        (0.0, 0.0, 0.0, 1.0): (0.0, 0.0, 0.0),
        (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)): (0.0, 0.0, math.pi / 2),
        (-math.sin(half), 0.0, 0.0, -math.cos(half)): (-(2 * math.pi - 2 * half), 0.0, 0.0),
    }
    for quat, axis_angle in cases.items():
        state = {
            "robot0_eef_pos": (0.1, -0.2, 1.3),
            "robot0_eef_quat": quat,
            "robot0_gripper_qpos": (0.04, -0.039),
            "robot0_joint_pos": (9.0,) * 7,
        }
        vector = lerobot_libero_state(state)
        assert vector.dtype == torch.float32 and vector.shape == (8,)
        assert torch.equal(vector[:3], torch.tensor([0.1, -0.2, 1.3], dtype=torch.float32))
        assert torch.equal(vector[6:], torch.tensor([0.04, -0.039], dtype=torch.float32))
        assert torch.allclose(vector[3:6].double(), torch.tensor(axis_angle, dtype=torch.float64), atol=2e-6, rtol=0)


def test_a_payload_names_every_libero_camera_in_order_turned_as_the_datasets_were(store):
    """Whatever order the observation holds its frames in, the payload names them in LIBERO_CAMERAS order, and each
    reads back as MuJoCo's render rotated 180 degrees."""
    observation, raw = _observation(store, seed=1)
    payload = _binding(store).prepare(DecisionContext(INSTRUCTION, (observation,))).payload
    assert payload["state"] == [float(v) for v in lerobot_libero_state(observation.state)]
    assert payload["instruction"] == INSTRUCTION
    for camera in LIBERO_CAMERAS:
        assert np.array_equal(read_libero_frames([payload], camera)[0], raw[camera][::-1, ::-1])


def test_a_decision_digest_names_its_frames_state_and_instruction(store):
    binding = _binding(store)
    observation, _ = _observation(store, seed=1)
    digest = binding.prepare(DecisionContext(INSTRUCTION, (observation,))).digest
    assert binding.prepare(DecisionContext(INSTRUCTION, (observation,))).digest == digest
    changed = (
        DecisionContext(INSTRUCTION, (dataclasses.replace(observation, state=_state(2)),)),
        DecisionContext(
            INSTRUCTION, (dataclasses.replace(observation, images=_observation(store, seed=2)[0].images),)
        ),
        DecisionContext("pick up the butter and place it in the basket", (observation,)),
    )
    for context in changed:
        assert binding.prepare(context).digest != digest
    other = _Binding("libero:other", store.images, embodiment_adapter=binding.embodiment_adapter)
    assert other.prepare(DecisionContext(INSTRUCTION, (observation,))).digest != digest
    frame = observation.image("agentview")
    store.images.path(frame).write_bytes(store.images.path(_observation(store, seed=4)[0].images[0]).read_bytes())
    with pytest.raises(ValueError, match="the store was modified"):
        binding.prepare(DecisionContext(INSTRUCTION, (observation,)))


def test_the_embodiment_records_the_shared_conversion_and_the_model_s_cameras_in_order():
    embodiment = build_libero_embodiment([("wrist", "robot0_eye_in_hand"), ("scene", "agentview")])
    assert embodiment == {
        "adapter": "native_libero",
        "cameras": [["wrist", "robot0_eye_in_hand"], ["scene", "agentview"]],
        "frame_orientation": LIBERO_FRAME_ORIENTATION,
        "state": [name for name, _ in LEROBOT_LIBERO_STATE_LAYOUT],
    }
    with pytest.raises(ValueError, match="not one of them"):
        build_libero_embodiment([("scene", "frontview")])


def test_a_state_without_the_vectors_lerobot_reads_names_them():
    with pytest.raises(ValueError, match=r"without \['robot0_eef_quat'\]"):
        lerobot_libero_state({"robot0_eef_pos": (0.0,) * 3, "robot0_gripper_qpos": (0.0,) * 2})
    with pytest.raises(ValueError, match="robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'"):
        lerobot_libero_state({"robot0_eef_axis_angle": (0.0,) * 3})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
