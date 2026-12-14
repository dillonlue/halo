"""A deterministic stand-in for RoboCasa: frames and state derived from the seed and step, or started from a given
initial state, success at a fixed step, a layout drawn from the seed, and a release that names a fake RoboCasa
commit."""

from typing import Any

import numpy as np
from halo_simulator_server.protocol import EpisodeRequest, observation_payload
from halo_simulator_server.simulation import SimulatorBase, SimulatorRelease, StartResult, StepOutcome


def build_fake_release(robocasa_commit: str = "0" * 40) -> SimulatorRelease:
    return SimulatorRelease(
        identity={
            "robocasa": {"version": "1.0.1", "commit": robocasa_commit},
            "mujoco": {"version": "3.3.1"},
            "halo-robocasa": {"source_sha256": "f" * 64},
        },
        native_horizons={"CloseFridge": 6, "OpenDrawer": 750},
    )


class FakeSimulator(SimulatorBase):
    built = 0

    def __init__(self, request: EpisodeRequest, success_at: int | None = 3, layout_shift: int = 0):
        """``layout_shift`` moves every seed's layout, as a simulator whose seeds draw other kitchens would."""
        FakeSimulator.built += 1
        self.simulator_key = request.simulator_key
        self.action_dim = 12
        self.action_low, self.action_high = -np.ones(12), np.ones(12)
        self.control_frequency_hz = 20.0
        self.action_parts = ("right", "right_gripper", "base", "torso", "mode")
        self.success_at = success_at
        self.layout_shift = layout_shift
        self.closed = False
        self.finished = 0
        self._request: EpisodeRequest | None = None
        self._state = np.zeros(6)
        self._step = 0

    def _observation(self) -> dict[str, Any]:
        assert self._request is not None
        frames = {
            camera: (
                (np.arange(self._request.image_height * self._request.image_width * 3) + 7 * self._step + i) % 256
            )
            .astype(np.uint8)
            .reshape(self._request.image_height, self._request.image_width, 3)
            for i, camera in enumerate(self._request.cameras)
        }
        return observation_payload(self._step, frames, self._state_vectors(), "close the fridge", self._step * 0.05)

    def _state_vectors(self) -> dict[str, np.ndarray]:
        return {"robot0_base_pos": self._state[:3], "robot0_gripper_qpos": self._state[3:5]}

    def start(self, request: EpisodeRequest) -> StartResult:
        self._request, self._step = request, 0
        if request.initial_state is not None:
            self._state = request.initial_state.copy()
        else:
            self._state = np.random.default_rng(request.seed).normal(size=6)
        scene = request.scene or {
            "layout_id": (request.seed + self.layout_shift) % 50 + 11,
            "style_id": 30,
            "lang": "close the fridge",
        }
        return StartResult(observation=self._observation(), scene=scene, initial_state=self._state.copy())

    def step(self, action: np.ndarray) -> StepOutcome:
        self._step += 1
        self._state = self._state + 0.01 * action[:6]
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
        return {"privileged": True, "step_index": self._step, "objects": {"fridge_door_pos": [0.1, 0.2, 0.3]}}

    def finish_episode(self) -> str | None:
        self.finished += 1
        return None

    def replay(self, model_xml, scene, states, actions, tolerance) -> dict[str, Any]:
        """Success from ``success_at`` steps on, as an episode's; the state never drifts."""
        first_success = None if self.success_at is None or self.success_at > len(actions) else self.success_at - 1
        step_log = [
            {
                "step": t,
                "action": action.tolist(),
                "base_pos": [0.0, 0.0, 0.0],
                "base_to_eef_pos": [0.5, 0.0, 1.0],
                "base_to_eef_quat": [0.0, 0.0, 0.0, 1.0],
                "gripper_qpos": [0.04, -0.04],
                "reward": float(first_success is not None and t >= first_success),
                "success": first_success is not None and t >= first_success,
                "state_error": 0.0 if t + 1 < len(states) else None,
            }
            for t, action in enumerate(actions)
        ]
        return {
            "steps": len(actions),
            "compared_states": len(states) - 1,
            "final_state_success": True,
            "open_loop_success": first_success is not None,
            "first_success_step": first_success,
            "max_state_error": 0.0,
            "median_state_error": 0.0,
            "max_qpos_error": 0.0,
            "tolerance": tolerance,
            "first_step_over_tolerance": None,
            "time_step_s": 0.05,
            "irregular_intervals": 0,
            "step_log": step_log,
            "video_path": None,
        }

    def close(self) -> None:
        self.closed = True
