"""The JSON wire protocol between a simulator server and Halo: request validation, arrays and frames as base64.

Halo's client (``halo.robotics.simulation``) is the other side of this contract; each backend package writes wire
fixtures from it that both test suites read, so a change here that the client does not follow fails Halo's CPU tier."""

import base64
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

PROTOCOL_VERSION = "1.1"
# dtypes an array may cross the wire in: simulator states and actions are float64, frames are uint8 PNG.
_WIRE_DTYPES = frozenset({"float64", "float32", "uint8"})
# A session id is a URL path segment.
_SESSION_ID = re.compile(r"[0-9A-Za-z_-]{1,64}")


@dataclass(frozen=True)
class ServerBackend:
    """What the server takes from the backend it serves: the ``name`` ``server_info`` reports, the scene splits a
    request may name, the state vectors a request without ``state_keys`` gets, and whether its simulators replay
    recorded episodes."""

    name: str
    scene_splits: tuple[str, ...]
    default_state_keys: tuple[str, ...]
    serves_replay: bool


class ProtocolError(ValueError):
    """A request the server cannot act on; ``status`` is the HTTP status it is answered with."""

    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.status = status
        self.code = code


def encode_array(array: np.ndarray) -> dict[str, Any]:
    if array.dtype.name not in _WIRE_DTYPES:
        raise ProtocolError(f"arrays cross the wire as {sorted(_WIRE_DTYPES)}, got {array.dtype}")
    contiguous = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {
        "dtype": array.dtype.name,
        "shape": list(array.shape),
        "data": base64.b64encode(contiguous.tobytes()).decode("ascii"),
    }


def decode_array(payload: Any, *, field: str) -> np.ndarray:
    if not isinstance(payload, dict) or set(payload) != {"dtype", "shape", "data"}:
        raise ProtocolError(f"{field}: an array is an object with exactly 'dtype', 'shape' and 'data'")
    if payload["dtype"] not in _WIRE_DTYPES:
        raise ProtocolError(f"{field}: dtype {payload['dtype']!r} is not one of {sorted(_WIRE_DTYPES)}")
    shape = payload["shape"]
    if not isinstance(shape, list) or not all(isinstance(n, int) and n >= 0 for n in shape):
        raise ProtocolError(f"{field}: shape must be a list of non-negative integers, got {shape!r}")
    raw = base64.b64decode(payload["data"], validate=True)
    dtype = np.dtype(payload["dtype"]).newbyteorder("<")
    if len(raw) != math.prod(shape) * dtype.itemsize:
        raise ProtocolError(f"{field}: {len(raw)} bytes do not fill shape {shape} of {payload['dtype']}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(dtype.newbyteorder("="))


def encode_frame(frame: np.ndarray) -> dict[str, Any]:
    """A uint8 HxWx3 frame as a base64 PNG; PNG is lossless, so the client recovers the exact pixels."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ProtocolError(f"a frame is uint8 HxWx3, got {frame.dtype} {tuple(frame.shape)}", status=500)
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(buffer, format="PNG")
    return {
        "encoding": "png",
        "height": frame.shape[0],
        "width": frame.shape[1],
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def decode_frame(payload: dict[str, Any]) -> np.ndarray:
    if payload.get("encoding") != "png":
        raise ProtocolError(f"frames are PNG-encoded, got {payload.get('encoding')!r}")
    with Image.open(io.BytesIO(base64.b64decode(payload["data"], validate=True))) as image:
        frame = np.asarray(image.convert("RGB"))
    if frame.shape[:2] != (payload["height"], payload["width"]):
        raise ProtocolError(f"frame is {frame.shape[:2]}, the payload says {(payload['height'], payload['width'])}")
    return frame


def observation_payload(
    step_index: int,
    frames: dict[str, np.ndarray],
    state: dict[str, np.ndarray],
    instruction: str,
    sim_time: float,
) -> dict[str, Any]:
    """The observation before step ``step_index``. State vectors go as float64 JSON numbers, which keep every bit."""
    return {
        "step_index": step_index,
        "frames": {camera: encode_frame(frame) for camera, frame in frames.items()},
        "state": {
            name: [float(v) for v in np.asarray(vector, dtype=np.float64).ravel()] for name, vector in state.items()
        },
        "instruction": instruction,
        "sim_time": float(sim_time),
    }


def error_payload(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def _require(body: dict[str, Any], key: str, kind: type | tuple[type, ...], field: str) -> Any:
    if key not in body:
        raise ProtocolError(f"{field}: missing {key!r}")
    value = body[key]
    if isinstance(value, bool) and kind is not bool:
        raise ProtocolError(f"{field}.{key}: expected {kind}, got a boolean")
    if not isinstance(value, kind):
        raise ProtocolError(f"{field}.{key}: expected {kind}, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class EpisodeRequest:
    """``POST /v1/sessions``: what to start. Without ``scene`` the backend draws the scene from ``seed``. A backend's
    ``scene`` names what a seed alone does not fix (RoboCasa's ``ep_meta``), and ``initial_state`` the exact state a
    recorded episode starts from. A recorded episode has no seed: ``seed`` is null only beside a ``scene``."""

    episode_id: str
    task: str
    scene_split: str
    seed: int | None
    horizon: int
    cameras: tuple[str, ...]
    image_height: int
    image_width: int
    scene: dict[str, Any] | None
    state_keys: tuple[str, ...]
    record_video: bool
    initial_state: np.ndarray | None = field(default=None, compare=False)

    @property
    def simulator_key(self) -> tuple[Any, ...]:
        """What a reused simulator must match; seed, scene and horizon change per episode."""
        return (self.task, self.scene_split, self.cameras, self.image_height, self.image_width)


_EPISODE_KEYS = frozenset(
    {
        "episode_id",
        "task",
        "scene_split",
        "seed",
        "horizon",
        "cameras",
        "image_height",
        "image_width",
        "scene",
        "state_keys",
        "record_video",
        "initial_state",
    }
)


def parse_episode_request(body: Any, backend: ServerBackend) -> EpisodeRequest:
    if not isinstance(body, dict):
        raise ProtocolError("the session request body is a JSON object")
    unknown = sorted(set(body) - _EPISODE_KEYS)
    if unknown:
        raise ProtocolError(f"session request: unknown keys {unknown}")
    split = _require(body, "scene_split", str, "session")
    if split not in backend.scene_splits:
        raise ProtocolError(f"session.scene_split: {split!r} is not one of {list(backend.scene_splits)}")
    cameras = tuple(_require(body, "cameras", list, "session"))
    if not cameras or len(set(cameras)) != len(cameras) or not all(isinstance(c, str) for c in cameras):
        raise ProtocolError(f"session.cameras: a non-empty list of distinct names, got {list(cameras)}")
    horizon = _require(body, "horizon", int, "session")
    height, width = _require(body, "image_height", int, "session"), _require(body, "image_width", int, "session")
    if horizon < 1 or height < 1 or width < 1:
        raise ProtocolError("session: horizon, image_height and image_width must be positive")
    scene = body.get("scene")
    if scene is not None and not isinstance(scene, dict):
        raise ProtocolError("session.scene: an object or null")
    if "seed" in body and body["seed"] is None:
        if scene is None:
            raise ProtocolError("session.seed: null only beside the scene to rebuild; a drawn scene needs its seed")
        seed = None
    else:
        seed = _require(body, "seed", int, "session")
    episode_id = _require(body, "episode_id", str, "session")
    record_video = bool(body.get("record_video", False))
    if record_video and (not episode_id or "/" in episode_id or episode_id.startswith(".")):
        raise ProtocolError(
            f"session.episode_id: {episode_id!r} names the video file under the server's video directory, so a "
            "session that records video needs a plain file name"
        )
    state_keys = tuple(body.get("state_keys", backend.default_state_keys))
    initial_state = body.get("initial_state")
    if initial_state is not None:
        if scene is None:
            raise ProtocolError("session.initial_state: needs the scene it was recorded in")
        initial_state = decode_array(initial_state, field="session.initial_state")
        if initial_state.ndim != 1 or initial_state.dtype != np.float64:
            raise ProtocolError("session.initial_state: a 1-D float64 array")
    return EpisodeRequest(
        episode_id=episode_id,
        task=_require(body, "task", str, "session"),
        scene_split=split,
        seed=seed,
        horizon=horizon,
        cameras=cameras,
        image_height=height,
        image_width=width,
        scene=scene,
        state_keys=state_keys,
        record_video=record_video,
        initial_state=initial_state,
    )


def parse_session_request(body: Any, backend: ServerBackend) -> tuple[str, EpisodeRequest]:
    """``POST /v1/sessions``: the ``session_id`` the client names the session by, and the episode to start. The client
    picks the id so it can close a session whose creation answer never reached it."""
    if not isinstance(body, dict):
        raise ProtocolError("the session request body is a JSON object")
    session_id = _require(body, "session_id", str, "session")
    if not _SESSION_ID.fullmatch(session_id):
        raise ProtocolError(f"session.session_id: 1 to 64 letters, digits, '_' or '-', got {session_id!r}")
    return session_id, parse_episode_request(
        {key: value for key, value in body.items() if key != "session_id"}, backend
    )


@dataclass(frozen=True)
class StepRequest:
    """``POST /v1/sessions/{id}/step``: execute ``actions`` in order. A repeated ``request_id`` is answered from the
    session's cache without running anything, so a client may retry after a timeout."""

    request_id: str
    actions: np.ndarray
    policy_version: int | None
    return_observations: str


def parse_step_request(body: Any, action_dim: int, low: np.ndarray, high: np.ndarray) -> StepRequest:
    if not isinstance(body, dict):
        raise ProtocolError("the step request body is a JSON object")
    unknown = sorted(set(body) - {"request_id", "actions", "policy_version", "return_observations"})
    if unknown:
        raise ProtocolError(f"step request: unknown keys {unknown}")
    request_id = _require(body, "request_id", str, "step")
    raw = _require(body, "actions", list, "step")
    if not raw:
        raise ProtocolError("step.actions: at least one action")
    try:
        actions = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ProtocolError(
            f"step.actions: not a list of numeric rows ({error})", status=422, code="invalid_action"
        ) from error
    if actions.ndim != 2 or actions.shape[1] != action_dim:
        raise ProtocolError(
            f"step.actions: expected rows of {action_dim} values, got shape {list(actions.shape)}",
            status=422,
            code="invalid_action",
        )
    if not np.isfinite(actions).all():
        raise ProtocolError("step.actions: non-finite value", status=422, code="invalid_action")
    outside = np.argwhere((actions < low) | (actions > high))
    if outside.size:
        raise ProtocolError(
            f"step.actions: out of bounds at (row, index) {outside[:5].tolist()}; every action lies in [low, high]",
            status=422,
            code="invalid_action",
        )
    version = body.get("policy_version")
    if version is not None and (isinstance(version, bool) or not isinstance(version, int)):
        raise ProtocolError("step.policy_version: an integer or null")
    mode = body.get("return_observations", "all")
    if mode not in ("all", "last"):
        raise ProtocolError("step.return_observations: 'all' or 'last'")
    return StepRequest(request_id=request_id, actions=actions, policy_version=version, return_observations=mode)
