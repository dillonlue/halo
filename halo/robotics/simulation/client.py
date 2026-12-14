"""Async HTTP client for one simulator server: identity check, sessions, idempotent steps, snapshots, replay.

Observations arrive as PNG frames and float64 state; the client stores each frame in an :class:`ImageStore` and returns
:class:`RobotObservation` records. A timed-out step is retried with the same request id, which the server answers
from its cache, so an action never runs twice."""

import asyncio
import base64
import io
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import aiohttp
import numpy as np
from PIL import Image

from halo.robotics.artifacts import ImageStore
from halo.robotics.schema import EpisodeSpec, RobotObservation, Termination
from halo.robotics.simulation.backend import SimulatorActionSpace, SimulatorBackend, verify_action_space

logger = logging.getLogger(__name__)

SIMULATOR_PROTOCOL_VERSION = "1.1"


class SimulatorError(RuntimeError):
    """An error answer from the server; ``code`` is the server's error code and ``status`` the HTTP status."""

    def __init__(self, message: str, *, code: str, status: int):
        super().__init__(message)
        self.code = code
        self.status = status


class SimulatorBusy(SimulatorError):
    """Every session slot of the server is taken; retry after one closes."""


class SessionLost(SimulatorError):
    """The session no longer exists on the server, or the server gave no complete answer in time: its worker died,
    restarted or hangs."""


class InvalidAction(SimulatorError):
    """The server refused an action before running anything: wrong length, out of bounds or non-finite."""


_ERRORS_BY_STATUS: dict[int, type[SimulatorError]] = {503: SimulatorBusy, 404: SessionLost, 422: InvalidAction}


@dataclass(frozen=True)
class SimulatorSession:
    """An open episode: its id on the server, the observation before step 0, the realized scene (RoboCasa's
    ``ep_meta``, LIBERO's suite, task and init state), the digest of the state it started from, and the host the server
    runs on (hostname and CPU model), ``None`` from a server that reports none."""

    session_id: str
    episode: EpisodeSpec
    observation: RobotObservation
    scene: dict[str, Any]
    initial_state_digest: str
    action_space: SimulatorActionSpace
    simulator_host: dict[str, str] | None = None


@dataclass(frozen=True)
class SimulatorStep:
    """One executed action; ``observation`` is the one before the next step, ``None`` when the request asked for the
    last observation only and this is not the last step."""

    step_index: int
    executed_action: tuple[float, ...]
    success: bool
    native_reward: float
    observation: RobotObservation | None


@dataclass(frozen=True)
class StepBatch:
    request_id: str
    policy_version: int | None
    steps: tuple[SimulatorStep, ...]
    done: bool
    termination: Termination | None


def encode_wire_array(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {
        "dtype": array.dtype.name,
        "shape": list(array.shape),
        "data": base64.b64encode(contiguous.tobytes()).decode("ascii"),
    }


def decode_wire_array(payload: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(payload["dtype"]).newbyteorder("<")
    raw = base64.b64decode(payload["data"], validate=True)
    return np.frombuffer(raw, dtype=dtype).reshape(payload["shape"]).astype(dtype.newbyteorder("="))


def decode_wire_frame(payload: dict[str, Any]) -> np.ndarray:
    if payload.get("encoding") != "png":
        raise ValueError(f"the simulator sent a {payload.get('encoding')!r} frame; the protocol carries PNG")
    with Image.open(io.BytesIO(base64.b64decode(payload["data"], validate=True))) as image:
        frame = np.asarray(image.convert("RGB"))
    if frame.shape[:2] != (payload["height"], payload["width"]):
        raise ValueError(
            f"frame decodes to {frame.shape[:2]}, the payload says {(payload['height'], payload['width'])}"
        )
    return frame


def decode_wire_observation(payload: dict[str, Any], cameras: tuple[str, ...], images: ImageStore) -> RobotObservation:
    """A wire observation as a :class:`RobotObservation`, its frames stored in ``images`` in ``cameras`` order."""
    frames = payload["frames"]
    if set(frames) != set(cameras):
        raise ValueError(f"the simulator sent frames {sorted(frames)}, the episode asked for {list(cameras)}")
    return RobotObservation(
        step_index=payload["step_index"],
        images=tuple(images.put(decode_wire_frame(frames[camera]), camera) for camera in cameras),
        state={name: tuple(float(v) for v in vector) for name, vector in payload["state"].items()},
        instruction=payload["instruction"],
        sim_time=float(payload["sim_time"]),
    )


def episode_request_body(
    spec: EpisodeSpec,
    *,
    state_keys: tuple[str, ...] | None = None,
    record_video: bool = False,
    initial_state: np.ndarray | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "episode_id": spec.episode_id,
        "task": spec.task,
        "scene_split": spec.scene_split,
        "seed": spec.seed,
        "horizon": spec.horizon,
        "cameras": list(spec.cameras),
        "image_height": spec.image_height,
        "image_width": spec.image_width,
        "scene": spec.scene,
        "record_video": record_video,
    }
    if state_keys is not None:
        body["state_keys"] = list(state_keys)
    if initial_state is not None:
        body["initial_state"] = encode_wire_array(np.asarray(initial_state, dtype=np.float64))
    return body


class SimulatorClient:
    """One ``backend`` server at ``base_url``: it must report the backend's name, and every session it starts must
    execute the backend's action space. Every call raises a :class:`SimulatorError` subclass on an error answer, and
    :class:`SessionLost` when the server cannot be reached."""

    def __init__(
        self,
        base_url: str,
        http: aiohttp.ClientSession,
        images: ImageStore,
        *,
        backend: SimulatorBackend,
        request_timeout_s: float = 300.0,
        step_attempts: int = 3,
        busy_attempts: int = 6,
        busy_backoff_s: float = 1.0,
    ):
        """A start or replay answered 503 is sent again after ``busy_backoff_s``, doubling each time, up to
        ``busy_attempts`` sends in all (31 s of waiting by default)."""
        if step_attempts < 1 or busy_attempts < 1:
            raise ValueError("step_attempts and busy_attempts must be at least 1")
        self.base_url = base_url.rstrip("/")
        self.backend = backend
        self._http = http
        self.images = images
        self.request_timeout_s = request_timeout_s
        self.step_attempts = step_attempts
        self.busy_attempts = busy_attempts
        self.busy_backoff_s = busy_backoff_s

    async def _call(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        url = f"{self.base_url}/v1/{path}"
        try:
            async with self._http.request(
                method, url, json=body, timeout=aiohttp.ClientTimeout(total=self.request_timeout_s)
            ) as response:
                payload = await response.json(content_type=None)
                status = response.status
        # aiohttp raises a request past its total timeout as a bare TimeoutError.
        except TimeoutError as error:
            raise SessionLost(
                f"{method} {url}: no answer within {self.request_timeout_s} s", code="timeout", status=0
            ) from error
        # aiohttp raises a body cut off mid-answer as ClientPayloadError, outside ClientConnectionError.
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as error:
            raise SessionLost(f"{method} {url}: {error}", code="unreachable", status=0) from error
        if status == 200:
            return payload
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        kind = _ERRORS_BY_STATUS.get(status, SimulatorError)
        raise kind(
            f"{method} {url}: {error.get('message', payload)}", code=error.get("code", "unknown"), status=status
        )

    async def _call_for_a_slot(self, method: str, path: str, body: Any) -> dict[str, Any]:
        """:meth:`_call` for a route that takes a session slot, sent again while the server answers busy (503)."""
        for attempt in range(1, self.busy_attempts):
            try:
                return await self._call(method, path, body)
            except SimulatorBusy as error:
                delay = self.busy_backoff_s * 2 ** (attempt - 1)
                logger.warning("%s %s: %s; sending it again in %.1f s", method, path, error, delay)
                await asyncio.sleep(delay)
        return await self._call(method, path, body)

    async def server_info(self) -> dict[str, Any]:
        return await self._call("GET", "server_info")

    async def verify_identity(
        self,
        simulator_identity: Mapping[str, Any] | None = None,
        *,
        compatible_simulator: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the live server info. Raise on a protocol, backend or pinned release mismatch."""
        info = await self.server_info()
        name = self.backend.server_name
        if info.get("name") != name or info.get("protocol_version") != SIMULATOR_PROTOCOL_VERSION:
            raise RuntimeError(
                f"{self.base_url} is {info.get('name')!r} speaking protocol {info.get('protocol_version')!r}; this "
                f"client needs {name!r} protocol {SIMULATOR_PROTOCOL_VERSION}. Install the {name} package from the "
                "same Halo commit as the trainer."
            )
        if (
            simulator_identity is not None
            and info["identity"] != simulator_identity
            and (compatible_simulator is None or info["identity"] != compatible_simulator)
        ):
            raise RuntimeError(
                f"{self.base_url} runs the simulator {info['identity']}, not the {dict(simulator_identity)} this run "
                "requires; serve the simulator environment the cohort was frozen against, or freeze a new cohort "
                "against this one"
            )
        return info

    async def health(self) -> dict[str, Any]:
        return await self._call("GET", "health")

    async def start(
        self,
        spec: EpisodeSpec,
        *,
        session_id: str,
        state_keys: tuple[str, ...] | None = None,
        record_video: bool = False,
        initial_state: np.ndarray | None = None,
    ) -> SimulatorSession:
        """Starts ``spec`` as ``session_id``, a fresh id the caller picks so it can close the session even when this
        answer never arrives; a busy server is asked again with backoff before :class:`SimulatorBusy` is raised. Closes
        the session and raises when the server executes another action space than the backend's, the start resolves
        another scene than ``spec.expected_scene`` pins, or it reports another initial-state digest than
        ``spec.expected_initial_state_digest``; a close that fails then is chained to that error, not raised in its
        place."""
        body = episode_request_body(
            spec, state_keys=state_keys, record_video=record_video, initial_state=initial_state
        )
        payload = await self._call_for_a_slot("POST", "sessions", {"session_id": session_id, **body})
        if payload["session_id"] != session_id:
            raise SimulatorError(
                f"asked for session {session_id}, the server opened {payload['session_id']}",
                code="mismatch",
                status=200,
            )
        action = payload["action"]
        action_space = SimulatorActionSpace(
            dim=action["dim"],
            low=tuple(action["low"]),
            high=tuple(action["high"]),
            parts=tuple(action["parts"]),
            control_frequency_hz=float(action["control_frequency_hz"]),
        )
        try:
            self._verify_start(spec, action_space, payload["scene"], payload["initial_state_digest"])
        except RuntimeError as refusal:
            # The refusal is the error: a close that fails behind it must not turn it into a lost worker.
            try:
                await self.close(session_id)
            except SimulatorError as close_error:
                raise refusal from close_error
            raise
        # Frames are stored only for a start that passed, so a refused one leaves none for its caller to release.
        return SimulatorSession(
            session_id=session_id,
            episode=spec,
            observation=decode_wire_observation(payload["observation"], spec.cameras, self.images),
            scene=payload["scene"],
            initial_state_digest=payload["initial_state_digest"],
            action_space=action_space,
            simulator_host=payload.get("simulator_host"),
        )

    def _verify_start(
        self, spec: EpisodeSpec, action_space: SimulatorActionSpace, scene: dict[str, Any], initial_state_digest: str
    ) -> None:
        verify_action_space(self.backend, action_space)
        expected = spec.expected_scene or {}
        resolved = {key: scene.get(key) for key in expected}
        if resolved != expected:
            raise RuntimeError(
                f"episode {spec.episode_id} resolved the scene {resolved}, not the {expected} its spec expects: the "
                "seed draws another scene on this simulator than on the one the spec was frozen against"
            )
        pinned = spec.expected_initial_state_digest
        if pinned is not None and initial_state_digest != pinned:
            raise RuntimeError(
                f"episode {spec.episode_id} started from state {initial_state_digest}, not the {pinned} its "
                "spec pins: the simulator or its init-state data changed since the spec was frozen. Serve the "
                "simulator the cohort was frozen against, or freeze the cohort again against this one (build_cohort)"
            )

    async def step(
        self,
        session: SimulatorSession,
        actions: np.ndarray,
        *,
        request_id: str,
        policy_version: int | None,
        return_observations: str = "all",
    ) -> StepBatch:
        """Executes ``actions`` (rows in the simulator's action order) until success or the horizon. A request that
        times out or loses its connection (:class:`SessionLost` other than 404) is sent again with the same
        ``request_id``."""
        body = {
            "request_id": request_id,
            "actions": np.asarray(actions, dtype=np.float64).tolist(),
            "policy_version": policy_version,
            "return_observations": return_observations,
        }
        for attempt in range(1, self.step_attempts + 1):
            try:
                payload = await self._call("POST", f"sessions/{session.session_id}/step", body)
                break
            except SessionLost as error:
                if error.status == 404:
                    raise
                if attempt == self.step_attempts:
                    raise SessionLost(
                        f"step {request_id} got no answer in {self.step_attempts} attempts: {error}",
                        code="unreachable",
                        status=0,
                    ) from error
                logger.warning("step %s attempt %d failed (%s); retrying with the same id", request_id, attempt, error)
        if payload["request_id"] != request_id:
            raise SimulatorError(f"asked for {request_id}, got {payload['request_id']}", code="mismatch", status=200)
        termination = payload["termination"]
        return StepBatch(
            request_id=request_id,
            policy_version=payload["policy_version"],
            steps=tuple(
                SimulatorStep(
                    step_index=result["step_index"],
                    executed_action=tuple(result["executed_action"]),
                    success=result["success"],
                    native_reward=float(result["native_reward"]),
                    observation=None
                    if result["observation"] is None
                    else decode_wire_observation(result["observation"], session.episode.cameras, self.images),
                )
                for result in payload["results"]
            ),
            done=payload["done"],
            termination=None if termination is None else Termination(termination["reason"], termination["step_index"]),
        )

    async def snapshot(self, session: SimulatorSession) -> tuple[np.ndarray, int]:
        payload = await self._call("GET", f"sessions/{session.session_id}/state")
        return decode_wire_array(payload["state"]), payload["step_index"]

    async def restore(self, session: SimulatorSession, state: np.ndarray, step_index: int) -> RobotObservation:
        payload = await self._call(
            "POST",
            f"sessions/{session.session_id}/restore",
            {"state": encode_wire_array(state), "step_index": step_index},
        )
        return decode_wire_observation(payload["observation"], session.episode.cameras, self.images)

    async def privileged(self, session: SimulatorSession) -> dict[str, Any]:
        """Simulator state the policy cannot observe; anything built from it is privileged."""
        return await self._call("GET", f"sessions/{session.session_id}/privileged")

    async def close(self, session_id: str) -> str | None:
        """Closes ``session_id`` and returns the path of its video on the server's host, if one was recorded. A session
        the server does not hold is already closed, so it returns ``None``; raises :class:`SessionLost` only when the
        server cannot be reached or does not answer in time."""
        try:
            return (await self._call("DELETE", f"sessions/{session_id}"))["video_path"]
        except SessionLost as error:
            if error.status != 404:
                raise
            return None

    async def replay(
        self,
        spec: EpisodeSpec,
        *,
        model_xml: str,
        scene: dict[str, Any],
        states: np.ndarray,
        actions: np.ndarray,
        tolerance: float,
    ) -> dict[str, Any]:
        """Replays a recorded episode open-loop on the server and returns its divergence and success report; a busy
        server is asked again as :meth:`start` does."""
        return await self._call_for_a_slot(
            "POST",
            "replay",
            {
                "episode": episode_request_body(spec),
                "model_xml": model_xml,
                "scene": scene,
                "states": encode_wire_array(np.asarray(states, dtype=np.float64)),
                "actions": encode_wire_array(np.asarray(actions, dtype=np.float64)),
                "tolerance": tolerance,
            },
        )
