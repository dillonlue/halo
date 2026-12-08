"""A deterministic simulator behind the server, with no simulator package: frames and state from the seed and step, or
from a given initial state, success at a fixed step, a scene drawn from the seed, and the backend and release a test
server reports."""

from typing import Any

import numpy as np
from halo_simulator_server.protocol import EpisodeRequest, ServerBackend, observation_payload
from halo_simulator_server.simulation import SimulatorBase, SimulatorRelease, StartResult, StepOutcome

TEST_BACKEND = ServerBackend(
    name="test-simulator",
    scene_splits=("train", "test"),
    default_state_keys=("arm_pos", "gripper_qpos"),
    serves_replay=True,
)
ACTION_DIM = 4


def build_fake_release() -> SimulatorRelease:
    return SimulatorRelease(
        identity={"test-simulator": {"version": "1.0", "source_sha256": "f" * 64}},
        native_horizons={"reach": 6, "push": 750},
    )


class FakeSimulator(SimulatorBase):
    built = 0

    def __init__(self, request: EpisodeRequest, success_at: int | None = 3):
        FakeSimulator.built += 1
        self.simulator_key = request.simulator_key
        self.action_dim = ACTION_DIM
        self.action_low, self.action_high = -np.ones(ACTION_DIM), np.ones(ACTION_DIM)
        self.control_frequency_hz = 20.0
        self.action_parts = ("arm", "gripper")
        self.success_at = success_at
        self.closed = False
        self.finished = 0
        self._request: EpisodeRequest | None = None
        self._state = np.zeros(6)
        self._step = 0

    def _observation(self) -> dict[str, Any]:
        assert self._request is not None
        shape = (self._request.image_height, self._request.image_width, 3)
        frames = {
            camera: ((np.arange(np.prod(shape)) + 7 * self._step + i) % 256).astype(np.uint8).reshape(shape)
            for i, camera in enumerate(self._request.cameras)
        }
        state = {"arm_pos": self._state[:3], "gripper_qpos": self._state[3:5]}
        return observation_payload(self._step, frames, state, "reach the target", self._step * 0.05)

    def start(self, request: EpisodeRequest) -> StartResult:
        self._request, self._step = request, 0
        if request.initial_state is not None:
            self._state = request.initial_state.copy()
        else:
            self._state = np.random.default_rng(request.seed).normal(size=6)
        scene = request.scene or {"layout_id": request.seed % 50 + 11, "style_id": 30}
        return StartResult(observation=self._observation(), scene=scene, initial_state=self._state.copy())

    def step(self, action: np.ndarray) -> StepOutcome:
        self._step += 1
        self._state = self._state + 0.01 * np.resize(action, 6)
        return StepOutcome(
            observation=self._observation(),
            success=self.success_at is not None and self._step >= self.success_at,
            native_reward=0.0,
        )

    def snapshot(self) -> np.ndarray:
        return np.concatenate([[float(self._step)], self._state])

    def restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]:
        self._step, self._state = step_index, state[1:].copy()
        return self._observation()

    def privileged(self) -> dict[str, Any]:
        return {"privileged": True, "step_index": self._step, "objects": {"target_pos": [0.1, 0.2, 0.3]}}

    def finish_episode(self) -> str | None:
        self.finished += 1
        return None

    def replay(self, model_xml, scene, states, actions, tolerance) -> dict[str, Any]:
        return {"steps": len(actions), "final_state_success": True, "tolerance": tolerance}

    def close(self) -> None:
        self.closed = True
