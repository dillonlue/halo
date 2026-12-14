"""A pool of simulator servers, launched as local processes or given as endpoints, that all run one simulator, runs
episodes within their session slots and reruns an episode from its spec when its worker dies. Only specs, actions
and observations cross a process boundary, never a live simulator."""

import asyncio
import contextlib
import json
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from halo.robotics.artifacts import ImageStore
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.backend import SimulatorBackend
from halo.robotics.simulation.client import SessionLost, SimulatorClient, SimulatorError, SimulatorSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SimulatorLaunch:
    """How to start local workers: ``command`` runs one server (``--host``, ``--port 0`` and ``--max-sessions`` are
    appended) and prints its ``{"event": "ready", ...}`` line on stdout. ``gpus``, CUDA device ids of this process, are
    spread over the workers: each worker sees only its own GPU, and its server picks the EGL device on that GPU by
    PCI bus ID. A worker whose server exits before its ready line on one GPU starts again on the next
    (:func:`resolve_worker_gpus`)."""

    command: tuple[str, ...]
    num_workers: int
    sessions_per_worker: int = 1
    host: str = "127.0.0.1"
    env: Mapping[str, str] = field(default_factory=dict)
    gpus: tuple[int, ...] = ()
    startup_timeout_s: float = 600.0

    def __post_init__(self):
        if not self.command or self.num_workers < 1 or self.sessions_per_worker < 1:
            raise ValueError("SimulatorLaunch needs a command, at least one worker and at least one session each")


@dataclass
class _Worker:
    index: int
    client: SimulatorClient
    process: asyncio.subprocess.Process | None = None
    # Reads the process's stdout after its ready line, so a server that prints never blocks on a full pipe.
    stdout_drain: asyncio.Task | None = None
    restarts: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class EpisodeFailed(RuntimeError):
    """An episode could not finish in ``max_episode_attempts`` attempts because its workers kept dying."""


class WorkerExitedBeforeReady(RuntimeError):
    """A launched worker's process exited before its ready line, as a server does whose render check refuses its
    GPU's renderer."""

    def __init__(self, status: int):
        super().__init__(f"simulator worker exited with status {status} before it was ready")
        self.status = status


def resolve_worker_gpus(launch: SimulatorLaunch, index: int) -> tuple[int, ...]:
    """The GPUs worker ``index`` tries, in order: its own share of ``launch.gpus``, handed out in turn, then the others
    in launch order; none without ``launch.gpus``. A GPU whose renderer fails the server's render check fails it for
    every worker on it, while CUDA and nvidia-smi report that GPU healthy."""
    if not launch.gpus:
        return ()
    own = index % len(launch.gpus)
    return launch.gpus[own:] + launch.gpus[:own]


def build_worker_env(launch: SimulatorLaunch, gpu: int | None, environ: Mapping[str, str]) -> dict[str, str]:
    """The environment of a worker on ``gpu``, one of ``launch.gpus``, or on none: ``environ`` and ``launch.env``,
    then, given a GPU, only that GPU in ``CUDA_VISIBLE_DEVICES`` and no ``MUJOCO_EGL_DEVICE_ID``, which is an EGL
    index, not a CUDA one; the server finds the EGL device on that GPU itself."""
    env = {**environ, **launch.env}
    if gpu is None:
        return env
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    else:
        entries = [entry for entry in visible.split(",") if entry]
        if not 0 <= gpu < len(entries):
            raise ValueError(f"GPU {gpu} is not one of the CUDA devices CUDA_VISIBLE_DEVICES={visible!r} shows")
        env["CUDA_VISIBLE_DEVICES"] = entries[gpu]
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    return env


class SimulatorWorkerPool:
    """Use as ``async with SimulatorWorkerPool(...) as pool``. Give ``endpoints`` for servers someone else runs, or
    ``launch`` for workers the pool starts, restarts and stops. Every worker, a restarted one included, must be a
    ``backend`` server and report one simulator identity, ``simulator_identity`` when given;
    :meth:`require_server_info` returns what the first reported. Every start asks for ``backend.state_keys``."""

    def __init__(
        self,
        images: ImageStore,
        *,
        backend: SimulatorBackend,
        endpoints: Sequence[str] = (),
        sessions_per_endpoint: int = 1,
        launch: SimulatorLaunch | None = None,
        request_timeout_s: float = 300.0,
        max_episode_attempts: int = 3,
        simulator_identity: Mapping[str, Any] | None = None,
        compatible_simulator: Mapping[str, Any] | None = None,
    ):
        if bool(endpoints) == (launch is not None):
            raise ValueError("give either endpoints or a launch, not both and not neither")
        if max_episode_attempts < 1:
            raise ValueError("max_episode_attempts must be at least 1")
        self.images = images
        self.backend = backend
        self._endpoints = tuple(endpoints)
        self._sessions_per_endpoint = sessions_per_endpoint
        self._launch = launch
        self._request_timeout_s = request_timeout_s
        self.max_episode_attempts = max_episode_attempts
        self._simulator_identity = simulator_identity
        self._compatible_simulator = compatible_simulator
        self._server_info: dict[str, Any] | None = None
        self._http: aiohttp.ClientSession | None = None
        self._workers: list[_Worker] = []
        self._slots: asyncio.Queue[_Worker] = asyncio.Queue()
        self.reset_sequences: dict[str, tuple[EpisodeSpec, ...]] = {}

    def require_server_info(self) -> dict[str, Any]:
        """What the started pool's workers report, its simulator ``identity`` and ``native_horizons`` among it."""
        if self._server_info is None:
            raise RuntimeError("the simulator pool has not started; use it as `async with SimulatorWorkerPool(...)`")
        return self._server_info

    @property
    def capacity(self) -> int:
        per_worker = self._launch.sessions_per_worker if self._launch else self._sessions_per_endpoint
        return len(self._workers) * per_worker

    async def __aenter__(self) -> "SimulatorWorkerPool":
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()

    async def start(self) -> None:
        # One connection per request: a restarted worker must never be reached through a pooled socket to the dead one.
        self._http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True))
        try:
            if self._launch is None:
                for index, endpoint in enumerate(self._endpoints):
                    self._workers.append(_Worker(index, self._client(endpoint)))
            else:
                await self._spawn_workers(self._launch.num_workers)
            first, *rest = self._workers
            self._server_info = await first.client.verify_identity(
                self._simulator_identity, compatible_simulator=self._compatible_simulator
            )
            identity = self._server_info["identity"]
            await asyncio.gather(*(worker.client.verify_identity(identity) for worker in rest))
        except BaseException:
            await self.close()
            raise
        per_worker = self._launch.sessions_per_worker if self._launch else self._sessions_per_endpoint
        for _ in range(per_worker):
            for worker in self._workers:
                self._slots.put_nowait(worker)

    async def _spawn_workers(self, count: int) -> None:
        """Launches ``count`` workers into :attr:`_workers`. When one fails, the launches still pending are cancelled,
        each stopping its own process, and every worker already up stays tracked so :meth:`close` stops it."""
        spawns = [asyncio.create_task(self._spawn(index)) for index in range(count)]
        try:
            await asyncio.gather(*spawns)
        finally:
            for spawn in spawns:
                spawn.cancel()
            await asyncio.gather(*spawns, return_exceptions=True)
            self._workers = [spawn.result() for spawn in spawns if not spawn.cancelled() and spawn.exception() is None]

    def _client(self, base_url: str) -> SimulatorClient:
        assert self._http is not None
        return SimulatorClient(
            base_url,
            self._http,
            self.images,
            backend=self.backend,
            request_timeout_s=self._request_timeout_s,
        )

    async def _spawn(self, index: int) -> _Worker:
        """Starts worker ``index`` on the first of :func:`resolve_worker_gpus` its server reports ready on, with a
        warning for each GPU it exited on; raises when it exited on every one. Without GPUs it starts once, in the
        launch's own environment."""
        launch = self._launch
        assert launch is not None
        gpus = resolve_worker_gpus(launch, index)
        if not gpus:
            return await self._start(index, None)
        exits = []
        for attempt, gpu in enumerate(gpus):
            try:
                return await self._start(index, gpu)
            except WorkerExitedBeforeReady as error:
                exits.append(f"GPU {gpu} (status {error.status})")
                if attempt + 1 < len(gpus):
                    logger.warning(
                        "%s on GPU %d (worker %d; its stderr says why); starting it on GPU %d",
                        error,
                        gpu,
                        index,
                        gpus[attempt + 1],
                    )
        raise RuntimeError(
            f"simulator worker {index} exited before it was ready on every GPU it may use: {', '.join(exits)}. Its "
            "server's stderr says why"
        )

    async def _start(self, index: int, gpu: int | None) -> _Worker:
        launch = self._launch
        assert launch is not None
        process = await asyncio.create_subprocess_exec(
            *launch.command,
            "--host",
            launch.host,
            "--port",
            "0",
            "--max-sessions",
            str(launch.sessions_per_worker),
            stdout=asyncio.subprocess.PIPE,
            env=build_worker_env(launch, gpu, os.environ),
        )
        try:
            ready = await asyncio.wait_for(self._read_ready(process), launch.startup_timeout_s)
        except BaseException:
            await self._stop_process(process)
            raise
        logger.info(
            "simulator worker %d ready on %s:%s (pid %s), rendering on %s",
            index,
            ready["host"],
            ready["port"],
            process.pid,
            ready.get("render_device") or "the device its MUJOCO_GL backend picks",
        )
        return _Worker(
            index,
            self._client(f"http://{ready['host']}:{ready['port']}"),
            process,
            stdout_drain=asyncio.create_task(self._log_stdout(index, process)),
        )

    @staticmethod
    async def _read_ready(process: asyncio.subprocess.Process) -> dict[str, Any]:
        assert process.stdout is not None
        while line := await process.stdout.readline():
            with contextlib.suppress(json.JSONDecodeError):
                message = json.loads(line)
                if isinstance(message, dict) and message.get("event") == "ready":
                    return message
        raise WorkerExitedBeforeReady(await process.wait())

    @staticmethod
    async def _log_stdout(index: int, process: asyncio.subprocess.Process) -> None:
        """Logs what worker ``index`` prints on stdout after its ready line, until the process closes it."""
        assert process.stdout is not None
        while chunk := await process.stdout.read(1 << 16):
            for line in chunk.decode(errors="replace").splitlines():
                logger.info("simulator worker %d: %s", index, line)

    @staticmethod
    async def _stop_process(process: asyncio.subprocess.Process, grace_s: float = 10.0) -> None:
        if process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), grace_s)
        except TimeoutError:
            process.kill()
            await process.wait()

    async def _recover(self, worker: _Worker, session_id: str) -> None:
        """Brings ``worker`` back after losing ``session_id``. A server still up must answer again as the pool's
        simulator and close the session, which a creation whose answer was lost leaves holding a slot. A launched
        worker whose process died, or that does not answer in time, is stopped and respawned, and the session dies
        with it. Raises when the server or its replacement reports another identity."""
        identity = self.require_server_info()["identity"]
        async with worker.lock:
            if worker.process is None:
                # An endpoint someone else runs may have restarted under its address on another simulator.
                await worker.client.verify_identity(identity)
                await worker.client.close(session_id)
                return
            if worker.process.returncode is None:
                try:
                    await worker.client.verify_identity(identity)
                    await worker.client.close(session_id)
                    return
                except SessionLost as error:
                    logger.warning("simulator worker %d stopped answering (%s); restarting it", worker.index, error)
                    await self._stop_process(worker.process)
            if worker.stdout_drain is not None:
                worker.stdout_drain.cancel()
            fresh = await self._spawn(worker.index)
            # Owned before the identity check awaits, so close() stops it if the episode is cancelled meanwhile.
            worker.client, worker.process, worker.stdout_drain = fresh.client, fresh.process, fresh.stdout_drain
            worker.restarts += 1
            try:
                await fresh.client.verify_identity(identity)
            except BaseException:
                await self._stop_process(fresh.process)
                raise
            logger.warning("restarted simulator worker %d (restart %d)", worker.index, worker.restarts)

    async def run_episode[T](
        self,
        spec: EpisodeSpec,
        play: Callable[[SimulatorClient, SimulatorSession], Awaitable[T]],
        **start_kwargs: Any,
    ) -> T:
        """Starts ``spec`` on a free worker, awaits ``play(client, session)`` and always closes the session, also one
        whose creation answer was lost. A lost session runs the episode again from the start on a recovered worker, at
        most ``max_episode_attempts`` times; every attempt must start from the same initial state digest."""
        first_digest = None
        for attempt in range(1, self.max_episode_attempts + 1):
            worker = await self._slots.get()
            session_id = uuid.uuid4().hex
            try:
                try:
                    # Some archived starts require a second reset of the same simulator. Keep the slot
                    # through the whole sequence, including on retry. No policy sees an unscored reset.
                    for reset in self.reset_sequences.get(spec.episode_id, ()):
                        reset_id = uuid.uuid4().hex
                        try:
                            await worker.client.start(reset, session_id=reset_id, state_keys=self.backend.state_keys)
                        finally:
                            await worker.client.close(reset_id)
                    session = await worker.client.start(
                        spec, session_id=session_id, state_keys=self.backend.state_keys, **start_kwargs
                    )
                    if first_digest is None:
                        first_digest = session.initial_state_digest
                    elif session.initial_state_digest != first_digest:
                        raise RuntimeError(
                            f"episode {spec.episode_id} restarted from state {session.initial_state_digest}, not the "
                            f"{first_digest} its first attempt started from; its seed or initial state no longer "
                            "reproduces its start"
                        )
                    return await play(worker.client, session)
                finally:
                    try:
                        await worker.client.close(session_id)
                    except SimulatorError as close_error:
                        # The attempt's own result or error stands; a worker that stopped answering is recovered when
                        # this slot's next start finds it lost.
                        logger.warning("closing session %s of %s failed: %s", session_id, spec.episode_id, close_error)
            except SessionLost as error:
                logger.warning("episode %s lost its worker on attempt %d: %s", spec.episode_id, attempt, error)
                try:
                    await self._recover(worker, session_id)
                except Exception as recovery_error:
                    logger.error("simulator worker %d did not recover: %s", worker.index, recovery_error)
                    raise EpisodeFailed(f"worker {worker.index} for {spec.episode_id} did not recover") from error
            finally:
                self._slots.put_nowait(worker)
        raise EpisodeFailed(f"episode {spec.episode_id} lost its worker {self.max_episode_attempts} times")

    async def close(self) -> None:
        await asyncio.gather(
            *(self._stop_process(w.process) for w in self._workers if w.process is not None), return_exceptions=True
        )
        drains = [w.stdout_drain for w in self._workers if w.stdout_drain is not None]
        for drain in drains:
            drain.cancel()
        await asyncio.gather(*drains, return_exceptions=True)
        if self._http is not None:
            await self._http.close()
            self._http = None


def build_simulator_pool(
    images: ImageStore,
    *,
    backend: SimulatorBackend,
    sim_python: str | None,
    endpoints: Sequence[str],
    num_workers: int = 1,
    gpus: tuple[int, ...] = (),
    simulator_identity: Mapping[str, Any] | None = None,
    compatible_simulator: Mapping[str, Any] | None = None,
) -> SimulatorWorkerPool:
    """A pool of ``backend`` servers: running ones at ``endpoints``, or ``num_workers`` launched as
    ``sim_python -m backend.serve_module``, the simulator environment's interpreter; exactly one of the two is
    given."""
    if bool(endpoints) == (sim_python is not None):
        raise ValueError(
            "give the simulator environment's interpreter to launch servers or the URLs of running ones, one of the two"
        )
    launch = None
    if sim_python is not None:
        launch = SimulatorLaunch(command=(sim_python, "-m", backend.serve_module), num_workers=num_workers, gpus=gpus)
    return SimulatorWorkerPool(
        images,
        backend=backend,
        endpoints=endpoints,
        launch=launch,
        simulator_identity=simulator_identity,
        compatible_simulator=compatible_simulator,
    )
