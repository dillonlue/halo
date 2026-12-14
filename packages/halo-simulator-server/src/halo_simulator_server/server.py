"""The HTTP server: sessions bounded by ``max_sessions``, idempotent steps, snapshots, replay, health and identity.

Each session owns one simulator for the length of an episode; finished episodes return their simulator to an idle
pool for the next request with the same task and cameras. A full server answers 503 so clients back off, and a session
left idle past ``idle_timeout_s`` is closed by a reaper thread."""

import contextlib
import hashlib
import json
import logging
import platform
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from halo_simulator_server.protocol import (
    PROTOCOL_VERSION,
    EpisodeRequest,
    ProtocolError,
    ServerBackend,
    decode_array,
    encode_array,
    error_payload,
    parse_episode_request,
    parse_session_request,
    parse_step_request,
)
from halo_simulator_server.simulation import SimulatorBase, SimulatorRelease

logger = logging.getLogger(__name__)

# A replay request carries a whole episode's states and scene XML.
_MAX_BODY_BYTES = 512 * 1024 * 1024
SimulatorFactory = Callable[[EpisodeRequest], SimulatorBase]


def state_digest(state: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(state, dtype="<f8").tobytes()).hexdigest()


@dataclass
class _Session:
    session_id: str
    request: EpisodeRequest
    simulator: SimulatorBase
    lock: threading.Lock = field(default_factory=threading.Lock)
    step_index: int = 0
    done: bool = False
    closed: bool = False
    last_active: float = field(default_factory=time.monotonic)
    last_request_id: str | None = None
    last_response: dict[str, Any] | None = None
    seen_request_ids: set[str] = field(default_factory=set)
    last_policy_version: int | None = None


class SimulatorServer:
    """Session bookkeeping behind the HTTP routes; usable without HTTP, which is how the tests drive it. ``release``
    is what ``server_info`` reports beside ``backend.name``: the simulator's identity and its tasks' native
    horizons."""

    def __init__(
        self,
        simulator_factory: SimulatorFactory,
        release: SimulatorRelease,
        *,
        backend: ServerBackend,
        max_sessions: int = 1,
        idle_timeout_s: float = 600.0,
        max_idle_simulators: int | None = None,
        host: Mapping[str, str] | None = None,
    ):
        """``max_idle_simulators`` defaults to ``max_sessions``, so each slot's simulator waits for its next episode.
        A start's answer carries ``host`` (``get_simulator_host()``) as ``simulator_host``, and none without it."""
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self._factory = simulator_factory
        self.release = release
        self.backend = backend
        self.max_sessions = max_sessions
        self.idle_timeout_s = idle_timeout_s
        self.max_idle_simulators = max_sessions if max_idle_simulators is None else max_idle_simulators
        self.host = None if host is None else dict(host)
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        # Session id -> when a close for it arrived while it was not open; forgotten after idle_timeout_s.
        self._closed_before_open: dict[str, float] = {}
        self._reserved = 0
        self._idle: list[SimulatorBase] = []
        self._started = time.monotonic()
        self._stop = threading.Event()

    def server_info(self) -> dict[str, Any]:
        return {
            "name": self.backend.name,
            "protocol_version": PROTOCOL_VERSION,
            "python": platform.python_version(),
            "identity": self.release.identity,
            "native_horizons": self.release.native_horizons,
        }

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "sessions": len(self._sessions),
                "max_sessions": self.max_sessions,
                "idle_simulators": len(self._idle),
                "uptime_s": round(time.monotonic() - self._started, 3),
            }

    def _reject_unopenable_id(self, session_id: str) -> None:
        """Raises 409 when ``session_id`` is open (``session_exists``) or was closed before it opened
        (``session_closed``); the caller holds ``self._lock``."""
        if session_id in self._sessions:
            raise ProtocolError(
                f"session {session_id!r} is already open; name each new session with a fresh id",
                status=HTTPStatus.CONFLICT,
                code="session_exists",
            )
        if session_id in self._closed_before_open:
            raise ProtocolError(
                f"session {session_id!r} was closed before it opened; name each new session with a fresh id",
                status=HTTPStatus.CONFLICT,
                code="session_closed",
            )

    def _reserve_slot(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is not None:
                self._reject_unopenable_id(session_id)
            if len(self._sessions) + self._reserved >= self.max_sessions:
                raise ProtocolError(
                    f"all {self.max_sessions} sessions are in use; retry after one closes",
                    status=HTTPStatus.SERVICE_UNAVAILABLE,
                    code="busy",
                )
            self._reserved += 1

    def _acquire_simulator(self, request: EpisodeRequest) -> SimulatorBase:
        with self._lock:
            for index, simulator in enumerate(self._idle):
                if simulator.simulator_key == request.simulator_key:
                    return self._idle.pop(index)
        return self._factory(request)

    def _release_simulator(self, simulator: SimulatorBase) -> None:
        evicted = []
        with self._lock:
            self._idle.append(simulator)
            while len(self._idle) > self.max_idle_simulators:
                evicted.append(self._idle.pop(0))
        for old in evicted:
            old.close()

    def _end_episode(self, simulator: SimulatorBase) -> str | None:
        """Ends ``simulator``'s episode and returns it to the idle pool, or closes it when ending the episode raises
        (a failed video write); returns the episode's video path."""
        try:
            video = simulator.finish_episode()
        except BaseException:
            simulator.close()
            raise
        self._release_simulator(simulator)
        return video

    def create_session(self, body: Any) -> dict[str, Any]:
        """Starts the episode under the client's ``session_id``; an id already open gets 409 ``session_exists``, and an
        id whose close arrived before it opened, even while this call was starting it, gets 409 ``session_closed``."""
        session_id, request = parse_session_request(body, self.backend)
        if request.seed is None and request.initial_state is None:
            raise ProtocolError(
                "session: without a seed an episode starts from its scene's initial_state; nothing else fixes where "
                "reset places the objects"
            )
        self._reserve_slot(session_id)
        simulator = None
        try:
            simulator = self._acquire_simulator(request)
            started = simulator.start(request)
        except BaseException:
            with self._lock:
                self._reserved -= 1
            if simulator is not None:
                simulator.close()
            raise
        session = _Session(session_id=session_id, request=request, simulator=simulator)
        try:
            with self._lock:
                self._reserved -= 1
                self._reject_unopenable_id(session_id)
                self._sessions[session_id] = session
        except ProtocolError:
            self._end_episode(simulator)
            raise
        return {
            "session_id": session.session_id,
            "episode_id": request.episode_id,
            "horizon": request.horizon,
            "observation": started.observation,
            "scene": started.scene,
            "initial_state_digest": state_digest(started.initial_state),
            "action": {
                "dim": simulator.action_dim,
                "low": simulator.action_low.tolist(),
                "high": simulator.action_high.tolist(),
                "parts": list(simulator.action_parts),
                "control_frequency_hz": simulator.control_frequency_hz,
            },
            **({} if self.host is None else {"simulator_host": self.host}),
        }

    def _session(self, session_id: str) -> _Session:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ProtocolError(f"no open session {session_id!r}", status=HTTPStatus.NOT_FOUND, code="unknown_session")
        return session

    @contextlib.contextmanager
    def _open_session(self, session_id: str) -> Iterator[_Session]:
        """``session_id`` held under its lock, marked active when the block ends; raises ``unknown_session`` when it is
        missing or closed, since a closed session's simulator may already run another episode."""
        session = self._session(session_id)
        with session.lock:
            if session.closed:
                raise ProtocolError(
                    f"session {session_id} is closed", status=HTTPStatus.NOT_FOUND, code="unknown_session"
                )
            try:
                yield session
            finally:
                session.last_active = time.monotonic()

    def step(self, session_id: str, body: Any) -> dict[str, Any]:
        with self._open_session(session_id) as session:
            simulator = session.simulator
            request = parse_step_request(body, simulator.action_dim, simulator.action_low, simulator.action_high)
            if request.request_id == session.last_request_id and session.last_response is not None:
                return session.last_response
            if request.request_id in session.seen_request_ids:
                raise ProtocolError(
                    f"request {request.request_id} was answered before a later request; it cannot run again",
                    status=HTTPStatus.CONFLICT,
                    code="stale_request",
                )
            if session.done:
                raise ProtocolError("the episode has terminated", status=HTTPStatus.CONFLICT, code="episode_done")
            if (
                request.policy_version is not None
                and session.last_policy_version is not None
                and request.policy_version < session.last_policy_version
            ):
                raise ProtocolError(
                    f"policy version {request.policy_version} is older than {session.last_policy_version}, which "
                    "already acted in this episode",
                    status=HTTPStatus.CONFLICT,
                    code="policy_version_regressed",
                )
            results, termination = [], None
            try:
                for row, action in enumerate(request.actions):
                    outcome = simulator.step(action)
                    step_index = session.step_index
                    session.step_index += 1
                    keep_observation = request.return_observations == "all" or row == len(request.actions) - 1
                    if outcome.success:
                        termination = {"reason": "success", "step_index": step_index}
                    elif session.step_index >= session.request.horizon:
                        termination = {"reason": "horizon", "step_index": step_index}
                    results.append(
                        {
                            "step_index": step_index,
                            "executed_action": action.tolist(),
                            "success": outcome.success,
                            "native_reward": outcome.native_reward,
                            "observation": outcome.observation if keep_observation or termination else None,
                        }
                    )
                    if termination:
                        session.done = True
                        break
            except BaseException:
                # The simulator stopped mid-chunk in a state no answer records, so the session ends here and a retry of
                # this request finds it closed instead of running the chunk again.
                self._finish_session(session, discard=True)
                raise
            response = {
                "request_id": request.request_id,
                "session_id": session_id,
                "policy_version": request.policy_version,
                "results": results,
                "done": session.done,
                "termination": termination,
            }
            session.seen_request_ids.add(request.request_id)
            session.last_request_id, session.last_response = request.request_id, response
            if request.policy_version is not None:
                session.last_policy_version = request.policy_version
            return response

    def snapshot(self, session_id: str) -> dict[str, Any]:
        with self._open_session(session_id) as session:
            state = session.simulator.snapshot()
            return {"step_index": session.step_index, "state": encode_array(state), "digest": state_digest(state)}

    def restore(self, session_id: str, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) != {"state", "step_index"}:
            raise ProtocolError("restore: a body with exactly 'state' and 'step_index'")
        state = decode_array(body["state"], field="restore.state")
        step_index = body["step_index"]
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            raise ProtocolError("restore.step_index: a non-negative integer")
        with self._open_session(session_id) as session:
            observation = session.simulator.restore(state, step_index)
            session.step_index, session.done = step_index, False
            session.last_request_id = session.last_response = None
            return {"observation": observation, "digest": state_digest(state)}

    def privileged(self, session_id: str) -> dict[str, Any]:
        with self._open_session(session_id) as session:
            return session.simulator.privileged()

    def _finish_session(self, session: _Session, *, discard: bool = False) -> str | None:
        """Closes ``session``, whose lock the caller holds, and returns its episode's video path. Its simulator goes back
        to the idle pool through :meth:`_end_episode`, or is closed when ``discard`` is set."""
        session.closed = True
        with self._lock:
            self._sessions.pop(session.session_id, None)
        if discard:
            session.simulator.close()
            return None
        return self._end_episode(session.simulator)

    def close_session(self, session_id: str) -> dict[str, Any]:
        """Closes ``session_id`` and returns its video path. An id not open answers 404 and is remembered for
        ``idle_timeout_s``, so a create for it that is still starting, or arrives later, frees its slot at once."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                self._closed_before_open[session_id] = time.monotonic()
        if session is None:
            raise ProtocolError(f"no open session {session_id!r}", status=HTTPStatus.NOT_FOUND, code="unknown_session")
        with session.lock:
            video = None if session.closed else self._finish_session(session)
        return {"closed": True, "video_path": video}

    def replay(self, body: Any) -> dict[str, Any]:
        """Replays a recorded episode on a simulator of the pool; a backend that serves no replay answers 501 before
        any simulator is built or slot taken."""
        if not self.backend.serves_replay:
            raise ProtocolError(
                f"replay: {self.backend.name} replays no recorded episodes",
                status=HTTPStatus.NOT_IMPLEMENTED,
                code="not_supported",
            )
        if not isinstance(body, dict):
            raise ProtocolError("replay: the body is a JSON object")
        expected = {"episode", "model_xml", "scene", "states", "actions", "tolerance"}
        if set(body) != expected:
            raise ProtocolError(f"replay: the body has exactly the keys {sorted(expected)}")
        request = parse_episode_request(body["episode"], self.backend)
        states = decode_array(body["states"], field="replay.states")
        actions = decode_array(body["actions"], field="replay.actions")
        if states.ndim != 2 or actions.ndim != 2 or len(states) == 0:
            raise ProtocolError("replay: states and actions are non-empty 2-D arrays")
        self._reserve_slot()
        simulator = None
        try:
            simulator = self._acquire_simulator(request)
            report = simulator.replay(body["model_xml"], body["scene"], states, actions, float(body["tolerance"]))
        finally:
            with self._lock:
                self._reserved -= 1
            if simulator is not None:
                self._release_simulator(simulator)
        return report

    def reap_idle_sessions(self) -> list[str]:
        """Closes every session idle past ``idle_timeout_s`` and returns their ids; a session whose close raises is
        logged and still counted, since it is gone from the server either way."""
        cutoff = time.monotonic() - self.idle_timeout_s
        with self._lock:
            idle = [session for session in self._sessions.values() if session.last_active < cutoff]
            self._closed_before_open = {
                session_id: closed_at
                for session_id, closed_at in self._closed_before_open.items()
                if closed_at >= cutoff
            }
        reaped = []
        for session in idle:
            # A held lock is a request running now, which may outlast the timeout and marks the session active when
            # it ends; idleness is read again under the lock.
            if not session.lock.acquire(blocking=False):
                continue
            try:
                if not session.closed and session.last_active < cutoff:
                    logger.warning(
                        "closing session %s, idle for more than %ss", session.session_id, self.idle_timeout_s
                    )
                    reaped.append(session.session_id)
                    self._finish_session(session)
            except Exception:
                logger.exception("closing idle session %s failed", session.session_id)
            finally:
                session.lock.release()
        return reaped

    def run_reaper(self, interval_s: float = 5.0) -> threading.Thread:
        def loop():
            while not self._stop.wait(interval_s):
                self.reap_idle_sessions()

        thread = threading.Thread(target=loop, name="session-reaper", daemon=True)
        thread.start()
        return thread

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            session_ids = list(self._sessions)
        for session_id in session_ids:
            try:
                self.close_session(session_id)
            except ProtocolError:
                continue
            except Exception:
                logger.exception("closing session %s at shutdown failed", session_id)
        with self._lock:
            idle, self._idle = self._idle, []
        for simulator in idle:
            simulator.close()


def _route(server: SimulatorServer, method: str, path: str, body: Any) -> dict[str, Any]:
    parts = [part for part in path.split("?")[0].split("/") if part]
    if parts[:1] != ["v1"]:
        raise ProtocolError(f"unknown path {path}", status=HTTPStatus.NOT_FOUND, code="not_found")
    route = parts[1:]
    if method == "GET" and route == ["health"]:
        return server.health()
    if method == "GET" and route == ["server_info"]:
        return server.server_info()
    if method == "POST" and route == ["sessions"]:
        return server.create_session(body)
    if method == "POST" and route == ["replay"]:
        return server.replay(body)
    if len(route) >= 2 and route[0] == "sessions":
        session_id, action = route[1], route[2:]
        if method == "POST" and action == ["step"]:
            return server.step(session_id, body)
        if method == "GET" and action == ["state"]:
            return server.snapshot(session_id)
        if method == "POST" and action == ["restore"]:
            return server.restore(session_id, body)
        if method == "GET" and action == ["privileged"]:
            return server.privileged(session_id)
        if method == "DELETE" and not action:
            return server.close_session(session_id)
    raise ProtocolError(f"no route for {method} {path}", status=HTTPStatus.NOT_FOUND, code="not_found")


def build_http_server(server: SimulatorServer, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _respond(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > _MAX_BODY_BYTES:
                    raise ProtocolError(
                        f"body of {length} bytes exceeds {_MAX_BODY_BYTES}", status=413, code="too_large"
                    )
                body = json.loads(self.rfile.read(length)) if length else None
                self._respond(HTTPStatus.OK, _route(server, method, self.path, body))
            except ProtocolError as error:
                headers = {"Retry-After": "1"} if error.status == HTTPStatus.SERVICE_UNAVAILABLE else None
                self._respond(error.status, error_payload(error.code, str(error)), headers)
            except json.JSONDecodeError as error:
                self._respond(HTTPStatus.BAD_REQUEST, error_payload("bad_json", str(error)))
            except Exception as error:
                logger.exception("%s %s failed", method, self.path)
                self._respond(HTTPStatus.INTERNAL_SERVER_ERROR, error_payload("simulator_error", repr(error)))

        def do_GET(self):  # noqa: N802
            self._handle("GET")

        def do_POST(self):  # noqa: N802
            self._handle("POST")

        def do_DELETE(self):  # noqa: N802
            self._handle("DELETE")

        def log_message(self, format, *args):  # noqa: A002
            logger.debug("%s - " + format, self.address_string(), *args)

    http_server = ThreadingHTTPServer((host, port), Handler)
    http_server.daemon_threads = True
    return http_server
