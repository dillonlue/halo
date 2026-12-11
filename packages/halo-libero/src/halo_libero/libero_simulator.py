"""LIBERO behind :class:`SimulatorBase`: a suite's task started from one of its recorded init states and settled as
LIBERO's evaluations settle it, 7-D OSC_POSE actions, LIBERO's own success check, snapshots that carry the fixture
poses a reset draws and the observation a step returned, the open-loop replay of a recorded demonstration, and the
release a server reports."""

import gc
import hashlib
import importlib.metadata
import re
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import libero.libero
import mujoco
import numpy as np
import robosuite
import robosuite.macros
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError, observation_payload
from halo_simulator_server.server import state_digest
from halo_simulator_server.simulation import (
    SimulatorBase,
    SimulatorRelease,
    StartResult,
    StepOutcome,
    distribution_source,
    server_identity,
    source_digest,
)
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.utils.utils import postprocess_model_xml
from robosuite.utils.errors import RandomizationError

from halo_libero.backend import LIBERO_SUITES, SUITE_HORIZONS
from halo_libero.episodes import (
    SETTLE_ACTION,
    SETTLE_STEPS,
    episode_scene,
    require_snapshot_scene,
    resolve_init_state_id,
    settle_plan,
)

# robosuite 1.4's operational-space pose controller and the Panda gripper, in action order.
_EXPECTED_PARTS = ("OSC_POSE", "PandaGripper")
# What one unit of controller input moves: 0.05 m and 0.5 rad per step (robosuite's osc_pose.json).
_EXPECTED_OUTPUT_MAX = (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)
# Time, qpos, qvel, act, the solver's warm start, ctrl, applied forces, mocap and plugin state: what the next mj_step
# reads. A restore without the warm start diverges on its first step.
_INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
# The Panda gripper's command, one value per finger.
_GRIPPER_COMMAND_SIZE = 2
# robosuite's placement sampler raises after its own tries; resets that raise this many times in a row mean the task's
# objects do not fit its scene.
_RESET_ATTEMPTS = 10
# A reset draws object and fixture placements from numpy's global generator, which a seed pins only while no other
# session draws from it between the seed and the reset; building an environment draws from it too.
# A demonstration's model file names LIBERO's meshes and textures where the recording machine kept them, under a
# checkout then named chiliocosm.
_RECORDED_LIBERO_ASSETS = re.compile(r'file="[^"]*?/(?:chiliocosm|libero/libero)/assets/')
_GLOBAL_RNG_LOCK = threading.Lock()


def _free_failed_build(error: BaseException) -> None:
    """Frees, on the calling thread, what a failed environment build left to the garbage collector, and keeps the
    build's traceback only as text on ``error``. robosuite checks a camera by rendering it, so a build can fail after
    making its EGL context, and robosuite frees a context by deleting its GL objects in, and then releasing, whatever
    context the freeing thread holds: collected on another simulator's thread, the failed build's context would leave
    that simulator's frames wrong without an error."""
    detail = "".join(traceback.format_exception(error))
    chained: BaseException | None = error
    while chained is not None:
        # A traceback's frames keep their functions, and a sensor's closure holds the half-built environment.
        chained.__traceback__ = None
        chained = chained.__context__
    error.add_note(f"the failed build's traceback:\n{detail}")
    gc.collect()


def _layout_digest(observables: list[Any]) -> float:
    """The observables' names and shapes as a 52-bit integer, which a float64 holds exactly: a snapshot restores only
    into a session that observes the same cameras, image size and objects."""
    layout = repr([(observable.name, np.shape(observable._current_observed_value)) for observable in observables])
    return float(int(hashlib.sha256(layout.encode()).hexdigest()[:13], 16))


def localize_model_xml(model_xml: str) -> str:
    """A recorded demonstration's model file with its asset paths moved to this environment: robosuite's through
    LIBERO's own ``postprocess_model_xml``, LIBERO's to the assets its config names."""
    assets = Path(get_libero_path("assets"))
    return _RECORDED_LIBERO_ASSETS.sub(f'file="{assets}/', postprocess_model_xml(model_xml, {}))


def build_libero_release() -> SimulatorRelease:
    """LIBERO's source digest (an editable checkout reports no commit) and the digests of the BDDL files, init states
    and assets its config points at; robosuite's version and installed sources; MuJoCo's version; the digests of this
    package's and the server's sources; and each task's step budget by suite."""
    horizons: dict[str, int] = {}
    for suite in LIBERO_SUITES:
        for task in benchmark.get_benchmark(suite)().get_task_names():
            if task in horizons:
                raise RuntimeError(f"LIBERO task {task} sits in two suites; its horizon would be ambiguous")
            horizons[task] = SUITE_HORIZONS[suite]
    return SimulatorRelease(
        identity={
            "libero": {
                "version": importlib.metadata.version("libero"),
                "source_sha256": source_digest(Path(libero.libero.__file__).parent),
            },
            **{
                f"libero-{name}": {"sha256": source_digest(Path(get_libero_path(key)), "*")}
                for name, key in (("bddl-files", "bddl_files"), ("init-states", "init_states"), ("assets", "assets"))
            },
            "robosuite": {
                **distribution_source("robosuite"),
                "source_sha256": source_digest(Path(robosuite.__file__).parent),
            },
            "mujoco": distribution_source("mujoco"),
            "halo-libero": {"source_sha256": source_digest(Path(__file__).parent)},
            **server_identity(),
        },
        native_horizons=horizons,
    )


class LiberoSimulator(SimulatorBase):
    """One LIBERO task's environment, driven from one thread of its own: robosuite 1.4 binds the EGL context to the
    thread that built it, and a frame rendered from any other thread comes back wrong without an error.

    A seeded start seeds numpy's global generator with the seed, resets (which draws object and fixture placements),
    sets the init state the seed indexes and runs the settle steps. Its digest, and every snapshot, covers MuJoCo's
    integration state, every body's model pose (a reset moves the fixtures there, where no init state reaches), and
    what robosuite keeps outside MuJoCo: the gripper's command, the controller's goal orientation (a step whose
    rotation delta is exactly zero keeps it) and the observables' sampling phase, which decides the substep a step's
    observation shows. A snapshot also holds each observable's value, the observation the last step returned."""

    def __init__(self, request: EpisodeRequest, video_dir: Path | None):
        self.simulator_key = request.simulator_key
        self._cameras = request.cameras
        self.action_dim = 0
        self.action_low = self.action_high = np.zeros(0)
        self.action_parts: tuple[str, ...] = ()
        self._video_dir = video_dir
        self._request: EpisodeRequest | None = None
        self._step_index = 0
        self._raw_obs: dict[str, Any] = {}
        self._video_frames: list[np.ndarray] = []
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="libero-simulator")
        try:
            self._on_thread(self._build, request)
        except BaseException:
            self._thread.shutdown(wait=True)
            raise

    def _on_thread(self, call: Callable[..., Any], *args: Any) -> Any:
        return self._thread.submit(call, *args).result()

    def _build(self, request: EpisodeRequest) -> None:
        if robosuite.macros.IMAGE_CONVENTION != "opengl":
            raise RuntimeError(
                f"robosuite renders in the {robosuite.macros.IMAGE_CONVENTION!r} image convention, but the frames are "
                "flipped from OpenGL's bottom-up rows; set IMAGE_CONVENTION back to 'opengl' in robosuite's macros"
            )
        suite = benchmark.get_benchmark(request.scene_split)()
        tasks = suite.get_task_names()
        if request.task not in tasks:
            raise ProtocolError(f"session.task: {request.task!r} is not a {request.scene_split} task; it has {tasks}")
        self._suite, self._task_id = request.scene_split, tasks.index(request.task)
        task = suite.get_task(self._task_id)
        # The benchmark's language, from the BDDL file's name, is what LIBERO's policies are prompted with; the BDDL
        # file's own (:language ...) words some tasks differently.
        self._instruction = task.language
        self._init_states = np.asarray(suite.get_task_init_states(self._task_id), dtype=np.float64)
        with _GLOBAL_RNG_LOCK:
            try:
                self.env = OffScreenRenderEnv(
                    bddl_file_name=suite.get_task_bddl_file_path(self._task_id),
                    camera_names=list(request.cameras),
                    camera_heights=request.image_height,
                    camera_widths=request.image_width,
                    # The server ends an episode at its horizon; robosuite's own cap (1000 steps) would count the
                    # settle steps.
                    ignore_done=True,
                )
            except BaseException as error:
                _free_failed_build(error)
                raise
        self.control_frequency_hz = float(self.env.env.control_freq)

    def _bind_action_space(self) -> None:
        """Reads the action space off the loaded robot and raises for a controller that scales actions otherwise."""
        robot = self.env.env.robots[0]
        parts = (robot.controller.name, type(robot.gripper).__name__)
        output_max = tuple(float(v) for v in robot.controller.output_max)
        if parts != _EXPECTED_PARTS or output_max != _EXPECTED_OUTPUT_MAX or not robot.controller.use_delta:
            raise RuntimeError(
                f"LIBERO's robot runs {parts} with output_max {output_max} and use_delta {robot.controller.use_delta}, "
                f"expected {_EXPECTED_PARTS} deltas scaled to {_EXPECTED_OUTPUT_MAX}"
            )
        low, high = self.env.env.action_spec
        self.action_low, self.action_high = low.astype(np.float64), high.astype(np.float64)
        self.action_dim = int(self.env.env.action_dim)
        self.action_parts = parts

    def _observation(self, raw: dict[str, Any]) -> dict[str, Any]:
        assert self._request is not None
        missing = [key for key in self._request.state_keys if key not in raw]
        if missing:
            raise ProtocolError(f"state_keys {missing} are not LIBERO observations; known: {sorted(raw)}")
        # robosuite renders in OpenGL's bottom-up row order (_build checks the convention); flip to the top-down order
        # every image library uses. LIBERO's datasets and policies turn the raw render 180 degrees, which is this frame
        # mirrored left to right.
        frames = {camera: np.ascontiguousarray(raw[f"{camera}_image"][::-1]) for camera in self._request.cameras}
        if self._request.record_video:
            self._video_frames.append(frames[self._request.cameras[0]])
        self._raw_obs = raw
        return observation_payload(
            self._step_index,
            frames,
            {key: raw[key] for key in self._request.state_keys},
            self._instruction,
            float(self.env.sim.data.time),
        )

    def start(self, request: EpisodeRequest) -> StartResult:
        return self._on_thread(self._start, request)

    def _start(self, request: EpisodeRequest) -> StartResult:
        if request.simulator_key != self.simulator_key:
            raise ValueError(f"simulator built for {self.simulator_key} cannot run {request.simulator_key}")
        if request.record_video and self._video_dir is None:
            raise ProtocolError(
                "session.record_video: this server was started without --video-dir, so it has nowhere to write the "
                "episode's video; restart it with --video-dir or ask for no video"
            )
        init_state_id = resolve_init_state_id(request, len(self._init_states))
        scene = None if init_state_id is not None else require_snapshot_scene(request, self._suite, self._task_id)
        self._request, self._step_index, self._video_frames = request, 0, []
        with _GLOBAL_RNG_LOCK:
            self.env.seed(0 if init_state_id is None else init_state_id)
            self._reset()
        self._bind_action_space()
        if init_state_id is None:
            assert request.initial_state is not None
            raw = self._set_state(request.initial_state)
            return StartResult(observation=self._observation(raw), scene=scene, initial_state=self._state())
        self.env.set_init_state(self._init_states[init_state_id])
        # The start's digest covers what the seed and init state set, before any physics runs: the settle steps'
        # result can differ in its last bits between CPU types, so it is reported apart as the settled digest.
        initial_state = np.concatenate([self._start_state(), settle_plan(init_state_id)])
        for _ in range(SETTLE_STEPS):
            raw, _, _, _ = self.env.step(np.asarray(SETTLE_ACTION))
        scene = episode_scene(self._suite, self._task_id, init_state_id, state_digest(self._state()))
        return StartResult(observation=self._observation(raw), scene=scene, initial_state=initial_state)

    def _reset(self) -> None:
        """Resets the environment, retrying only robosuite's placement error, at most ``_RESET_ATTEMPTS`` times. LIBERO's
        own reset retries until a reset succeeds and also swallows every other error, which under the lock would stall
        every other build and reset in the server."""
        for _ in range(_RESET_ATTEMPTS):
            try:
                if self._suite == "libero_90":
                    # Each hard reset appends the BDDL property samplers again. Duplicates consume extra placement draws.
                    self.env.env.object_property_initializers.clear()
                self.env.env.reset()
                return
            except RandomizationError:
                continue
        raise RuntimeError(
            f"{self._suite} task {self._task_id}: robosuite could not place the task's objects in {_RESET_ATTEMPTS} "
            "resets in a row; the scene or its placement regions changed since this LIBERO checkout was pinned"
        )

    def step(self, action: np.ndarray) -> StepOutcome:
        return self._on_thread(self._step, action)

    def _step(self, action: np.ndarray) -> StepOutcome:
        # LIBERO's step reports its BDDL goal check as done.
        raw, reward, done, _ = self.env.step(action)
        self._step_index += 1
        return StepOutcome(observation=self._observation(raw), success=bool(done), native_reward=float(reward))

    def _observables(self) -> list[Any]:
        return [self.env.env._observables[name] for name in sorted(self.env.env._observables)]

    def _physics(self, observables: list[Any]) -> np.ndarray:
        """MuJoCo's integration state, every body's model position and quaternion, the gripper command, the
        controller's goal orientation, then each of ``observables``' time since its last sample, whether it sampled
        this period and its delay."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        integration = np.empty(mujoco.mj_stateSize(model, _INTEGRATION))
        mujoco.mj_getState(model, data, integration, _INTEGRATION)
        robot = self.env.env.robots[0]
        phase = [(o._time_since_last_sample, float(o._sampled), o._current_delay) for o in observables]
        parts = [
            integration,
            model.body_pos.ravel(),
            model.body_quat.ravel(),
            np.resize(robot.gripper.current_action, _GRIPPER_COMMAND_SIZE),
            robot.controller.goal_ori.ravel(),
            np.ravel(phase),
        ]
        return np.concatenate(parts).astype(np.float64)

    def _start_state(self) -> np.ndarray:
        """What a seeded start's digest covers before its settle plan: :meth:`_physics` over the observables other
        than camera images, so the digest does not depend on the cameras or the image size a request asks for."""
        return self._physics([o for o in self._observables() if o.modality != "image"])

    def _scene_header(self, observables: list[Any]) -> np.ndarray:
        """What a snapshot restores into: the suite's index in ``LIBERO_SUITES``, the task's index in its suite, and
        the observables' :func:`_layout_digest`. Tasks of one suite can share every body and observable, so the
        layout alone does not tell their snapshots apart."""
        return np.array(
            [LIBERO_SUITES.index(self._suite), self._task_id, _layout_digest(observables)], dtype=np.float64
        )

    def _state(self) -> np.ndarray:
        """A snapshot: :meth:`_scene_header`, :meth:`_physics` over every observable in name order, then the value each
        holds. robosuite samples a step's observation a substep before the step ends, so the end state alone does not
        give back the observation the step returned."""
        observables = self._observables()
        values = [np.asarray(o._current_observed_value, dtype=np.float64).ravel() for o in observables]
        return np.concatenate([self._scene_header(observables), self._physics(observables), *values])

    def _verify_scene_header(self, header: np.ndarray, observables: list[Any]) -> None:
        """Raises unless a snapshot's :meth:`_scene_header` is this session's: another task's state would run under
        this task's instruction and goal check."""
        expected = self._scene_header(observables)
        if np.array_equal(header, expected):
            return
        suite_index, task_id = header[0], header[1]
        if suite_index != expected[0] or task_id != expected[1]:
            captured = (
                f"{LIBERO_SUITES[int(suite_index)]} task {int(task_id)}"
                if suite_index in range(len(LIBERO_SUITES)) and float(task_id).is_integer()
                else "no LIBERO task"
            )
            raise ProtocolError(
                f"the state was captured in {captured}, not this session's {self._suite} task {self._task_id}; "
                "restore it into a session of the task it came from"
            )
        raise ProtocolError(
            "the state was captured in a session that observes other cameras, another image size or other objects; "
            "restore it into a session started with the request it came from"
        )

    def _set_state(self, state: np.ndarray) -> dict[str, Any]:
        """Sets a :meth:`_state` vector and returns the observation it holds, the one the step it was taken after
        returned."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        observables = self._observables()
        if state.dtype != np.float64 or state.ndim != 1 or state.size < 3:
            raise ProtocolError(f"the state is {state.dtype} with shape {state.shape}; snapshots are 1-D float64")
        self._verify_scene_header(state[:3], observables)
        sizes = (
            3,
            mujoco.mj_stateSize(model, _INTEGRATION),
            3 * model.nbody,
            4 * model.nbody,
            _GRIPPER_COMMAND_SIZE,
            9,
            3 * len(observables),
            *(np.size(o._current_observed_value) for o in observables),
        )
        if state.shape != (sum(sizes),):
            raise ProtocolError(
                f"the state has {state.size} values; this session's snapshots (GET .../state) hold {sum(sizes)}"
            )
        _, integration, body_pos, body_quat, gripper, goal_ori, phase, *values = np.split(state, np.cumsum(sizes)[:-1])
        model.body_pos[:] = body_pos.reshape(-1, 3)
        model.body_quat[:] = body_quat.reshape(-1, 4)
        robot = self.env.env.robots[0]
        robot.gripper.current_action = gripper.copy()
        robot.controller.goal_ori = goal_ori.reshape(3, 3).copy()
        # A controller built by the reset has read the reset's pose; the next step must read the restored one.
        robot.controller.new_update = True
        mujoco.mj_setState(model, data, integration, _INTEGRATION)
        self.env.sim.forward()
        # The forward pass rewrites part of the integration state (the solver's warm start); setting it again keeps
        # both, so a snapshot taken now equals the state restored.
        mujoco.mj_setState(model, data, integration, _INTEGRATION)
        # LIBERO's own order after setting a state: the goal check updates the objects' visual flags (a lit burner),
        # which the post-process draws.
        self.env.check_success()
        self.env._post_process()
        for observable, value, (elapsed, sampled, delay) in zip(
            observables, values, phase.reshape(-1, 3), strict=True
        ):
            held = np.asarray(observable._current_observed_value)
            observable._current_observed_value = value.astype(held.dtype).reshape(held.shape)[()]
            if observable.is_enabled():
                # A step's sampling reads values sampled before it from robosuite's cache, as the original's did.
                self.env.env._obs_cache[observable.name] = np.array(observable._current_observed_value)
            observable._time_since_last_sample = elapsed
            observable._sampled = bool(sampled)
            observable._current_delay = delay
        return self.env.env._get_observations()

    def snapshot(self) -> np.ndarray:
        return self._on_thread(self._state)

    def restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]:
        return self._on_thread(self._restore, state, step_index)

    def _restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]:
        raw = self._set_state(state)
        self._step_index = step_index
        return self._observation(raw)

    def privileged(self) -> dict[str, Any]:
        objects = {
            key: np.asarray(value, dtype=np.float64).ravel().tolist()
            for key, value in self._raw_obs.items()
            if not key.startswith("robot0_") and not key.endswith("_image") and key != "object-state"
        }
        return {"privileged": True, "step_index": self._step_index, "objects": objects}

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
        return self._on_thread(self._replay, model_xml, scene, states, actions, tolerance)

    def _replay(
        self, model_xml: str, scene: dict[str, Any], states: np.ndarray, actions: np.ndarray, tolerance: float
    ) -> dict[str, Any]:
        """LIBERO's own playback, as its dataset script create_dataset.py does: load the recorded model, set the first
        recorded state, step the recorded actions and compare each state reached with the next recorded one.
        ``scene``, when not empty, must name this simulator's suite and task. A server with a video directory writes
        the first camera's frames there."""
        if scene and (scene.get("suite"), scene.get("task_id")) != (self._suite, self._task_id):
            raise ProtocolError(
                f"replay.scene: the demonstration names {scene.get('suite')} task {scene.get('task_id')}, not this "
                f"simulator's {self._suite} task {self._task_id}"
            )
        with _GLOBAL_RNG_LOCK:
            self.env.seed(0)
            self._reset()
            self._bind_action_space()
            if actions.shape[1] != self.action_dim:
                raise ProtocolError(f"replay.actions: rows of {self.action_dim} values, got {actions.shape[1]}")
            self.env.reset_from_xml_string(localize_model_xml(model_xml))
        self.env.sim.reset()
        size = self.env.sim.get_state().flatten().shape[0]
        if states.shape[1] != size:
            raise ProtocolError(
                f"replay.states: this model's flattened states hold {size} values, got {states.shape[1]}"
            )
        self._set_flat_state(states[-1])
        final_state_success = bool(self.env.check_success())
        self._set_flat_state(states[0])
        nq = self.env.sim.model.nq
        errors, qpos_errors, first_success, step_log, frames = [], [], None, [], []
        for t, action in enumerate(actions):
            raw, reward, _, _ = self.env.step(action)
            success = bool(self.env.check_success())
            error = None
            if t + 1 < len(states):
                # Index 0 is sim time, which the recorded grid can skip ahead of.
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
                    "eef_pos": raw["robot0_eef_pos"].tolist(),
                    "eef_quat": raw["robot0_eef_quat"].tolist(),
                    "gripper_qpos": raw["robot0_gripper_qpos"].tolist(),
                    "reward": float(reward),
                    "success": success,
                    "state_error": error,
                }
            )
            if self._video_dir is not None:
                frames.append(np.ascontiguousarray(raw[f"{self._cameras[0]}_image"][::-1]))
        over = [t for t, error in enumerate(errors) if error > tolerance]
        video_path = None
        if frames:
            self._video_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()[:12]
            video_path = str(self._video_dir / f"replay-{self._suite}-task{self._task_id}-{digest}.mp4")
            imageio.mimwrite(video_path, frames, fps=self.control_frequency_hz, macro_block_size=1)
        return {
            "steps": len(actions),
            "compared_states": len(errors),
            "final_state_success": final_state_success,
            "open_loop_success": bool(self.env.check_success()),
            "first_success_step": first_success,
            "max_state_error": max(errors, default=0.0),
            "median_state_error": float(np.median(errors)) if errors else 0.0,
            "max_qpos_error": max(qpos_errors, default=0.0),
            "tolerance": tolerance,
            "first_step_over_tolerance": over[0] if over else None,
            "time_step_s": 1.0 / self.control_frequency_hz,
            "step_log": step_log,
            "video_path": video_path,
        }

    def _set_flat_state(self, state: np.ndarray) -> None:
        """Sets MuJoCo's flattened state (time, qpos, qvel) as LIBERO's datasets record it; the controller reads the
        pose it sets at the next step."""
        self.env.sim.set_state_from_flattened(state)
        self.env.sim.forward()
        self.env.env.robots[0].controller.new_update = True

    def close(self) -> None:
        try:
            self._on_thread(self.env.close)
        finally:
            self._thread.shutdown(wait=True)
