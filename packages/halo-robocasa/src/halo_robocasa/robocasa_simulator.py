"""RoboCasa365 behind :class:`SimulatorBase`: seeded or exact-scene resets, 12-D PandaOmron actions in env order,
the native success check, state snapshots, demonstration replay and video, and the release a server reports."""

import copy
import hashlib
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError, observation_payload
from halo_simulator_server.simulation import (
    SimulatorBase,
    SimulatorRelease,
    StartResult,
    StepOutcome,
    distribution_source,
    server_identity,
    source_digest,
)
from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
from robocasa.utils.dataset_registry_utils import get_task_horizon
from robocasa.utils.env_utils import create_env

from halo_robocasa.region_order import patch_counter_region_order

# PandaOmron's composite controller order inside RoboCasa kitchens, plus the trailing base/arm mode dimension.
_EXPECTED_PARTS = ("right", "right_gripper", "base", "torso")
# qpos/qvel alone leave the solver's warm start behind, and a restored episode then drifts by about 1e-5 within a few
# steps; the integration state carries everything the next mj_step reads.
_SNAPSHOT_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def build_robocasa_release() -> SimulatorRelease:
    """The robocasa and robosuite versions with their git commits, MuJoCo's version, the digests of this package's
    and the server's sources, and the horizon RoboCasa's registry gives every atomic and composite task
    (``get_task_horizon``)."""
    tasks = sorted({*ATOMIC_TASK_DATASETS, *COMPOSITE_TASK_DATASETS})
    return SimulatorRelease(
        identity={
            **{name: distribution_source(name) for name in ("robocasa", "robosuite", "mujoco")},
            "halo-robocasa": {"source_sha256": source_digest(Path(__file__).parent)},
            **server_identity(),
        },
        native_horizons={task: int(get_task_horizon(task)) for task in tasks},
    )


class RoboCasaSimulator(SimulatorBase):
    def __init__(self, request: EpisodeRequest, video_dir: str | Path | None):
        # A seed must place the objects on the same side of a fixture in every process.
        patch_counter_region_order()
        self.simulator_key = request.simulator_key
        self._cameras = request.cameras
        self.env = create_env(
            request.task,
            split=request.scene_split,
            camera_names=list(request.cameras),
            camera_widths=request.image_width,
            camera_heights=request.image_height,
            seed=request.seed,
        )
        self.action_parts = (*_EXPECTED_PARTS, "mode")
        self.action_dim = 0
        self.action_low = self.action_high = np.zeros(0)
        self.control_frequency_hz = float(self.env.control_freq)
        self._video_dir = Path(video_dir) if video_dir is not None else None
        self._request: EpisodeRequest | None = None
        self._step_index = 0
        self._instruction = ""
        self._raw_obs: dict[str, Any] = {}
        self._video_frames: list[np.ndarray] = []

    def _bind_action_space(self) -> None:
        """Reads the action space off the loaded robot; RoboCasa builds the robot and its controller at reset."""
        parts = tuple(self.env.robots[0].composite_controller.part_controllers)
        if parts != _EXPECTED_PARTS:
            raise RuntimeError(f"RoboCasa's PandaOmron controller parts are {parts}, expected {_EXPECTED_PARTS}")
        low, high = self.env.action_spec
        self.action_low, self.action_high = low.astype(np.float64), high.astype(np.float64)
        self.action_dim = int(self.env.action_dim)

    def _observation(self, raw: dict[str, Any]) -> dict[str, Any]:
        assert self._request is not None
        missing = [key for key in self._request.state_keys if key not in raw]
        if missing:
            raise ProtocolError(f"state_keys {missing} are not RoboCasa observations; known: {sorted(raw)}")
        # RoboCasa renders in OpenGL's bottom-up row order; flip to the top-down order every image library uses.
        frames = {camera: np.ascontiguousarray(raw[f"{camera}_image"][::-1]) for camera in self._cameras}
        if self._request.record_video:
            self._video_frames.append(frames[self._cameras[0]])
        self._raw_obs = raw
        return observation_payload(
            self._step_index,
            frames,
            {key: raw[key] for key in self._request.state_keys},
            self._instruction,
            float(self.env.sim.data.time),
        )

    def start(self, request: EpisodeRequest) -> StartResult:
        if request.simulator_key != self.simulator_key:
            raise ValueError(f"simulator built for {self.simulator_key} cannot run {request.simulator_key}")
        if request.record_video and self._video_dir is None:
            raise ProtocolError(
                "session.record_video: this server was started without --video-dir, so it has nowhere to write the "
                "episode's video; restart it with --video-dir or ask for no video"
            )
        if request.scene is not None:
            self.env.set_ep_meta(copy.deepcopy(request.scene))
        else:
            # An ep_meta survives resets; a drawn scene must not inherit the previous episode's.
            self.env.unset_ep_meta()
        self.env.rng = np.random.default_rng(request.seed)
        raw = self.env.reset()
        self._bind_action_space()
        if request.initial_state is not None:
            self._set_flat_state(request.initial_state)
            raw = self.env._get_observations(force_update=True)
        self._request, self._step_index, self._video_frames = request, 0, []
        scene = self.env.get_ep_meta()
        self._instruction = str(scene.get("lang", ""))
        return StartResult(
            observation=self._observation(raw),
            scene=scene,
            initial_state=self.env.sim.get_state().flatten().copy(),
        )

    def step(self, action: np.ndarray) -> StepOutcome:
        raw, reward, _, _ = self.env.step(action)
        self._step_index += 1
        return StepOutcome(
            observation=self._observation(raw),
            success=bool(self.env._check_success()),
            native_reward=float(reward),
        )

    def _set_flat_state(self, state: np.ndarray) -> None:
        expected = self.env.sim.get_state().flatten().shape
        if state.shape != expected:
            raise ProtocolError(
                f"initial_state has shape {state.shape}, this scene's [time, qpos, qvel] is {expected}"
            )
        self.env.sim.set_state_from_flattened(state)
        self.env.sim.forward()
        self.env.update_state()

    def snapshot(self) -> np.ndarray:
        model, data = self.env.sim.model._model, self.env.sim.data._data
        state = np.empty(mujoco.mj_stateSize(model, _SNAPSHOT_STATE))
        mujoco.mj_getState(model, data, state, _SNAPSHOT_STATE)
        return state

    def restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]:
        model, data = self.env.sim.model._model, self.env.sim.data._data
        if state.shape != (mujoco.mj_stateSize(model, _SNAPSHOT_STATE),):
            raise ProtocolError(f"restore.state has shape {state.shape}; snapshots come from GET .../state")
        mujoco.mj_setState(model, data, state, _SNAPSHOT_STATE)
        self.env.sim.forward()
        # The forward pass recomputes positions and contacts but also rewrites part of the integration state (the
        # solver's warm start); setting the state again keeps both, so a snapshot taken now equals the one restored.
        mujoco.mj_setState(model, data, state, _SNAPSHOT_STATE)
        self.env.update_state()
        self._step_index = step_index
        return self._observation(self.env._get_observations(force_update=True))

    def privileged(self) -> dict[str, Any]:
        objects = {
            key: np.asarray(value, dtype=np.float64).ravel().tolist()
            for key, value in self._raw_obs.items()
            if not key.startswith("robot0_") and not key.endswith("_image") and key != "object-state"
        }
        return {
            "privileged": True,
            "step_index": self._step_index,
            "objects": objects,
            "fixture_refs": self.env.get_ep_meta().get("fixture_refs", {}),
        }

    def finish_episode(self) -> str | None:
        request, frames = self._request, self._video_frames
        self._request, self._video_frames = None, []
        if request is None or not request.record_video or not frames or self._video_dir is None:
            return None
        self._video_dir.mkdir(parents=True, exist_ok=True)
        path = self._video_dir / f"{request.episode_id}.mp4"
        imageio.mimwrite(path, frames, fps=self.control_frequency_hz, macro_block_size=1)
        return str(path)

    def replay(
        self, model_xml: str, scene: dict[str, Any], states: np.ndarray, actions: np.ndarray, tolerance: float
    ) -> dict[str, Any]:
        # The order RoboCasa's own playback_dataset.reset_to uses: rebuild the scene, then load the recorded model.
        self.env.set_ep_meta(copy.deepcopy(scene))
        self.env.reset()
        self._bind_action_space()
        if actions.shape[1] != self.action_dim:
            raise ProtocolError(f"replay.actions: rows of {self.action_dim} values, got {actions.shape[1]}")
        self.env.reset_from_xml_string(self.env.edit_model_xml(model_xml))
        self.env.sim.reset()
        self._set_flat_state(states[-1])
        final_state_success = bool(self.env._check_success())
        self._set_flat_state(states[0])
        self.env.unset_ep_meta()
        nq = self.env.sim.model.nq
        errors, qpos_errors, first_success, step_log, frames = [], [], None, [], []
        for t, action in enumerate(actions):
            raw, reward, _, _ = self.env.step(action)
            success = bool(self.env._check_success())
            error = None
            if t + 1 < len(states):
                # Index 0 is sim time, which the recorded grid can skip ahead of (a 0.1 s first interval is common).
                difference = self.env.sim.get_state().flatten()[1:] - states[t + 1][1:]
                error = float(np.linalg.norm(difference))
                errors.append(error)
                qpos_errors.append(float(np.linalg.norm(difference[:nq])))
            if first_success is None and success:
                first_success = t
            step_log.append(
                {
                    "step": t,
                    "action": action.tolist(),
                    "base_pos": raw["robot0_base_pos"].tolist(),
                    "base_to_eef_pos": raw["robot0_base_to_eef_pos"].tolist(),
                    "base_to_eef_quat": raw["robot0_base_to_eef_quat"].tolist(),
                    "gripper_qpos": raw["robot0_gripper_qpos"].tolist(),
                    "reward": float(reward),
                    "success": success,
                    "state_error": error,
                }
            )
            if self._video_dir is not None:
                frames.append(np.ascontiguousarray(raw[f"{self._cameras[0]}_image"][::-1]))
        over = [t for t, error in enumerate(errors) if error > tolerance]
        intervals = np.diff(states[:, 0])
        video_path = None
        if frames:
            self._video_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()[:12]
            video_path = str(self._video_dir / f"replay-{scene.get('layout_id')}-{scene.get('style_id')}-{digest}.mp4")
            imageio.mimwrite(video_path, frames, fps=self.control_frequency_hz, macro_block_size=1)
        return {
            "steps": len(actions),
            "compared_states": len(errors),
            "final_state_success": final_state_success,
            "open_loop_success": bool(self.env._check_success()),
            "first_success_step": first_success,
            "max_state_error": max(errors, default=0.0),
            "median_state_error": float(np.median(errors)) if errors else 0.0,
            "max_qpos_error": max(qpos_errors, default=0.0),
            "tolerance": tolerance,
            "first_step_over_tolerance": over[0] if over else None,
            "time_step_s": 1.0 / self.control_frequency_hz,
            "irregular_intervals": int(np.sum(~np.isclose(intervals, 1.0 / self.control_frequency_hz))),
            "step_log": step_log,
            "video_path": video_path,
        }

    def close(self) -> None:
        self.env.close()
