"""A deterministic stand-in for LIBERO: two suites of three tasks with eight init states each, proprio drawn from the
task and init state or started from a given state, 7-D OSC_POSE actions, success at a fixed step, and a release that
names a fake LIBERO revision. Seeds and scenes follow the real server's rules (halo_libero.episodes)."""

from typing import Any

import numpy as np
from halo_libero.backend import SUITE_HORIZONS
from halo_libero.episodes import episode_scene, require_snapshot_scene, resolve_init_state_id, settle_plan
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError, observation_payload
from halo_simulator_server.server import state_digest
from halo_simulator_server.simulation import SimulatorBase, SimulatorRelease, StartResult, StepOutcome

# The last task of each suite is its benchmark task 9, a pick and place whose instruction LIBERO's subgoal labels read.
FAKE_TASKS = {
    "libero_spatial": (
        "pick_up_the_black_bowl_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    ),
    "libero_object": (
        "pick_up_the_alphabet_soup",
        "pick_up_the_milk",
        "pick_up_the_orange_juice_and_place_it_in_the_basket",
    ),
}
INIT_STATES = 8
# eef position, eef quaternion, finger joints, arm joints: the state keys a request gets by default.
_LAYOUT = (("robot0_eef_pos", 3), ("robot0_eef_quat", 4), ("robot0_gripper_qpos", 2), ("robot0_joint_pos", 7))


def build_fake_release(libero_source: str = "0" * 64) -> SimulatorRelease:
    return SimulatorRelease(
        identity={
            "libero": {"version": "0.1.0", "source_sha256": libero_source},
            "robosuite": {"version": "1.4.0"},
            "mujoco": {"version": "3.3.1"},
            "halo-libero": {"source_sha256": "f" * 64},
        },
        native_horizons={task: SUITE_HORIZONS[suite] for suite, tasks in FAKE_TASKS.items() for task in tasks},
    )


class FakeLiberoSimulator(SimulatorBase):
    built = 0

    def __init__(self, request: EpisodeRequest, success_at: int | None = 3):
        FakeLiberoSimulator.built += 1
        tasks = FAKE_TASKS.get(request.scene_split, ())
        if request.task not in tasks:
            raise ProtocolError(f"session.task: {request.task!r} is not a {request.scene_split} task")
        self.simulator_key = request.simulator_key
        self.action_dim = 7
        self.action_low, self.action_high = -np.ones(7), np.ones(7)
        self.control_frequency_hz = 20.0
        self.action_parts = ("OSC_POSE", "PandaGripper")
        self.success_at = success_at
        self.closed = False
        self._suite, self._task_id = request.scene_split, tasks.index(request.task)
        self._request: EpisodeRequest | None = None
        self._state = np.zeros(16)
        self._time = 0.0
        self._step = 0

    def _observation(self) -> dict[str, Any]:
        assert self._request is not None
        shape = (self._request.image_height, self._request.image_width, 3)
        offset = int(abs(self._state[0]) * 1000)
        frames = {
            camera: ((np.arange(np.prod(shape)) + 5 * self._step + 11 * i + offset) % 256)
            .astype(np.uint8)
            .reshape(shape)
            for i, camera in enumerate(self._request.cameras)
        }
        bounds = np.cumsum([0] + [size for _, size in _LAYOUT])
        vectors = {
            key: self._state[start:stop] for (key, _), start, stop in zip(_LAYOUT, bounds, bounds[1:], strict=False)
        }
        state = {key: vectors[key] for key in self._request.state_keys}
        return observation_payload(self._step, frames, state, self._request.task.replace("_", " "), self._time)

    def start(self, request: EpisodeRequest) -> StartResult:
        init_state_id = resolve_init_state_id(request, INIT_STATES)
        self._request, self._step = request, 0
        if init_state_id is None:
            scene = require_snapshot_scene(request, self._suite, self._task_id)
            self._time, self._state = request.initial_state[0], request.initial_state[1:].copy()
            return StartResult(observation=self._observation(), scene=scene, initial_state=self.snapshot())
        # The real server digests the state before its settle steps; the fake has none, so it settles in place.
        self._time = 0.5
        self._state = np.random.default_rng([self._task_id, init_state_id]).normal(size=16)
        scene = episode_scene(request.scene_split, self._task_id, init_state_id, state_digest(self.snapshot()))
        initial_state = np.concatenate([self.snapshot(), settle_plan(init_state_id)])
        return StartResult(observation=self._observation(), scene=scene, initial_state=initial_state)

    def step(self, action: np.ndarray) -> StepOutcome:
        self._step += 1
        self._time += 0.05
        self._state = self._state + 0.01 * np.resize(action, 16)
        return StepOutcome(
            observation=self._observation(),
            success=self.success_at is not None and self._step >= self.success_at,
            native_reward=float(self.success_at is not None and self._step >= self.success_at),
        )

    def snapshot(self) -> np.ndarray:
        """Simulation time, then the proprio: like the real server's state, it holds no step index."""
        return np.concatenate([[self._time], self._state])

    def restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]:
        self._step, self._time, self._state = step_index, state[0], state[1:].copy()
        return self._observation()

    def privileged(self) -> dict[str, Any]:
        return {"privileged": True, "step_index": self._step, "objects": {"plate_1_pos": [0.1, 0.2, 0.9]}}

    def replay(self, model_xml, scene, states, actions, tolerance) -> dict[str, Any]:
        """Success from ``success_at`` steps on, as an episode's; the state never drifts."""
        first_success = None if self.success_at is None or self.success_at > len(actions) else self.success_at - 1
        step_log = [
            {
                "step": t,
                "action": action.tolist(),
                "eef_pos": [0.0, 0.0, 1.0],
                "eef_quat": [1.0, 0.0, 0.0, 0.0],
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
            "step_log": step_log,
            "video_path": None,
        }

    def finish_episode(self) -> str | None:
        return None

    def close(self) -> None:
        self.closed = True
