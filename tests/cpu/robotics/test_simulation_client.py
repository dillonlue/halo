"""The simulator client and worker pool against the real halo-robocasa HTTP server running a fake simulator in its own
process: the committed wire fixtures decode, steps are idempotent, a killed worker is restarted and its episode runs
again from the same state, sessions never exceed the pool's slots, and every worker runs one simulator."""

import asyncio
import dataclasses
import hashlib
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from halo.robotics.artifacts import ImageStore
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation import worker_pool
from halo.robotics.simulation.backend import SimulatorActionSpace
from halo.robotics.simulation.client import (
    SIMULATOR_PROTOCOL_VERSION,
    InvalidAction,
    SessionLost,
    SimulatorBusy,
    SimulatorClient,
    SimulatorError,
    decode_wire_array,
    decode_wire_observation,
)
from halo.robotics.simulation.worker_pool import (
    EpisodeFailed,
    SimulatorLaunch,
    SimulatorWorkerPool,
    _Worker,
    build_simulator_pool,
    build_worker_env,
    resolve_worker_gpus,
)
from tests.common.simulator_servers import FAKE_BACKENDS, ROBOCASA, ROBOCASA_FAKE

CAMERAS = ROBOCASA.episode_template.cameras
by_backend = pytest.mark.parametrize("fake", FAKE_BACKENDS, ids=lambda fake: fake.backend.server_name)
# What a scripted server reports at a start: RoboCasa's action space, which the pool checks every session against.
_ACTION_SPACE = SimulatorActionSpace(
    dim=12, low=(-1.0,) * 12, high=(1.0,) * 12, parts=ROBOCASA_BACKEND.action_parts, control_frequency_hz=20.0
)


def _fixture(name: str) -> dict:
    return json.loads((ROBOCASA_FAKE.wire_fixtures / f"{name}.json").read_text())


def test_client_constants_match_the_server_identity_fixture():
    identity = _fixture("server_identity")
    assert (identity["name"], identity["protocol_version"]) == (
        ROBOCASA_BACKEND.server_name,
        SIMULATOR_PROTOCOL_VERSION,
    )
    assert identity["identity"]["robocasa"] == {"version": "1.0.1", "commit": "0" * 40}
    assert identity["native_horizons"]["CloseFridge"] == 6


def test_wire_fixtures_decode_into_records(tmp_path):
    images = ImageStore(tmp_path)
    session = _fixture("session_response")
    observation = decode_wire_observation(session["observation"], CAMERAS, images)
    assert observation.step_index == 0 and [i.camera for i in observation.images] == list(CAMERAS)
    assert all(images.get(ref).shape == (2, 3, 3) for ref in observation.images)
    assert set(observation.state) == {"robot0_base_pos", "robot0_gripper_qpos"}

    step = _fixture("step_response")
    assert [r["step_index"] for r in step["results"]] == [0, 1]
    after = decode_wire_observation(step["results"][1]["observation"], CAMERAS, images)
    assert after.step_index == 2

    success = _fixture("success_response")
    assert success["termination"] == {"reason": "success", "step_index": 2}
    snapshot = _fixture("state_response")
    state = decode_wire_array(snapshot["state"])
    assert snapshot["step_index"] == 2 and state[0] == 2.0
    assert hashlib.sha256(state.astype("<f8").tobytes()).hexdigest() == snapshot["digest"]
    arrays = _fixture("replay_request_arrays")
    np.testing.assert_array_equal(decode_wire_array(arrays["states"]), np.arange(6.0).reshape(2, 3))


async def _play_to_end(client, session, actions_per_step=2, value=0.1):
    steps, request = [], 0
    while True:
        request += 1
        batch = await client.step(
            session,
            np.full((actions_per_step, session.action_space.dim), value),
            request_id=f"{session.session_id}-{request}",
            policy_version=1,
        )
        steps.extend(batch.steps)
        if batch.done:
            return steps, batch.termination


@by_backend
def test_pool_runs_an_episode_to_native_success(fake, tmp_path):
    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            return await pool.run_episode(fake.episode(), _play_to_end)

    steps, termination = asyncio.run(run())
    assert [s.step_index for s in steps] == [0, 1, 2]
    assert termination.reason == "success" and termination.step_index == 2
    assert steps[-1].success and steps[-1].observation.step_index == 3


@by_backend
def test_a_retried_request_id_does_not_run_the_action_twice(fake, tmp_path):
    async def play(client, session):
        first = await client.step(
            session, np.zeros((1, fake.backend.action_spec.dim)), request_id="same", policy_version=None
        )
        again = await client.step(
            session, np.zeros((1, fake.backend.action_spec.dim)), request_id="same", policy_version=None
        )
        after = await client.step(
            session, np.zeros((1, fake.backend.action_spec.dim)), request_id="next", policy_version=None
        )
        return first, again, after

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            return await pool.run_episode(fake.episode(), play)

    first, again, after = asyncio.run(run())
    assert first == again
    assert after.steps[0].step_index == 1


@by_backend
def test_invalid_actions_and_busy_servers_raise_typed_errors(fake, tmp_path):
    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            client = pool._workers[0].client
            client.busy_attempts, client.busy_backoff_s = 2, 0.01
            session = await client.start(fake.episode(), session_id="first")
            with pytest.raises(SimulatorBusy):
                await client.start(fake.episode(seed=6), session_id="second")
            with pytest.raises(InvalidAction):
                await client.step(
                    session, np.full((1, fake.backend.action_spec.dim), 3.0), request_id="bad", policy_version=None
                )
            await client.close(session.session_id)

    asyncio.run(run())


def test_a_start_on_a_busy_server_waits_for_a_slot_to_free(tmp_path):
    """A slot held by a session the pool does not count, such as one whose close is still on its way, frees soon."""

    async def run():
        async with ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch()) as pool:
            client = pool._workers[0].client
            client.busy_backoff_s = 0.05
            await client.start(ROBOCASA.episode(), session_id="held")

            async def close_soon():
                await asyncio.sleep(0.2)
                await client.close("held")

            closing = asyncio.create_task(close_soon())
            session = await client.start(ROBOCASA.episode(seed=6), session_id="waiting")
            await closing
            return session.session_id

    assert asyncio.run(run()) == "waiting"


@by_backend
def test_a_killed_worker_is_restarted_and_the_episode_reruns_from_the_same_state(fake, tmp_path):
    attempts = []

    async def play(client, session):
        attempts.append(session.initial_state_digest)
        if len(attempts) == 1:
            worker = next(w for w in pool._workers if w.client is client)
            os.kill(worker.process.pid, signal.SIGKILL)
            await worker.process.wait()
        return await _play_to_end(client, session)

    async def run():
        nonlocal pool
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            result = await pool.run_episode(fake.episode(), play)
            return result, pool._workers[0].restarts

    pool = None
    (steps, termination), restarts = asyncio.run(run())
    assert restarts == 1
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert termination.reason == "success" and [s.step_index for s in steps] == [0, 1, 2]


@pytest.mark.parametrize("closes_lost", [0, 1], ids=["close-arrives", "first-close-lost"])
def test_a_session_whose_creation_answer_was_lost_is_closed_before_its_slot_is_reused(
    tmp_path, monkeypatch, closes_lost
):
    """The server starts the session but its answer never arrives, and in the second case neither does the first
    close. The rerun must find the worker's one slot free, not taken by the session it never heard of."""
    real_call = SimulatorClient._call
    lost = {"creations": 1, "closes": closes_lost}
    created = []

    async def lossy_call(self, method, path, body=None):
        if method == "DELETE" and created and lost["closes"]:
            lost["closes"] -= 1
            raise SessionLost(f"{method} {path}: connection reset", code="unreachable", status=0)
        payload = await real_call(self, method, path, body)
        if (method, path) == ("POST", "sessions") and lost["creations"]:
            lost["creations"] -= 1
            created.append(payload["session_id"])
            raise SessionLost(f"{method} {path}: answer cut off", code="unreachable", status=0)
        return payload

    monkeypatch.setattr(SimulatorClient, "_call", lossy_call)

    async def run():
        async with ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch()) as pool:
            result = await pool.run_episode(ROBOCASA.episode(), _play_to_end)
            return result, await pool._workers[0].client.health()

    (steps, termination), health = asyncio.run(run())
    assert len(created) == 1 and lost == {"creations": 0, "closes": 0}
    assert termination.reason == "success" and [s.step_index for s in steps] == [0, 1, 2]
    assert health["sessions"] == 0


@by_backend
def test_a_worker_that_stops_answering_is_respawned_and_the_episode_reruns(fake, tmp_path):
    """The first server hangs inside a step. Every request to it times out, and the close the pool sends to recover it
    waits behind that step too, so the pool must stop and respawn the worker rather than wait or fail the episode."""

    async def run():
        launch = fake.launch("--hang-once", str(tmp_path / "hung"))
        async with fake.pool(tmp_path / "images", launch=launch, request_timeout_s=1.0) as pool:
            result = await pool.run_episode(fake.episode(), _play_to_end)
            return result, pool._workers[0].restarts

    (steps, termination), restarts = asyncio.run(run())
    assert restarts == 1 and (tmp_path / "hung").exists()
    assert termination.reason == "success" and [s.step_index for s in steps] == [0, 1, 2]


def test_a_worker_that_prints_a_lot_keeps_answering(tmp_path, caplog):
    """Each step prints 256 KiB, four times what an unread pipe holds."""

    async def run():
        launch = ROBOCASA.launch("--stdout-bytes-per-step", str(256 * 1024))
        async with ROBOCASA.pool(tmp_path, launch=launch, request_timeout_s=5.0) as pool:
            return await pool.run_episode(ROBOCASA.episode(), _play_to_end)

    with caplog.at_level("INFO", logger=worker_pool.__name__):
        steps, termination = asyncio.run(run())
    assert termination.reason == "success" and len(steps) == 3
    assert any(record.getMessage().startswith("simulator worker 0: ....") for record in caplog.records)


def test_a_close_that_fails_leaves_the_episode_result_standing(tmp_path, monkeypatch, caplog):
    real_close = SimulatorClient.close

    async def close_then_fail(self, session_id):
        await real_close(self, session_id)
        raise SimulatorError("writing the video failed", code="simulator_error", status=500)

    monkeypatch.setattr(SimulatorClient, "close", close_then_fail)

    async def run():
        async with ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch()) as pool:
            return await pool.run_episode(ROBOCASA.episode(), _play_to_end)

    steps, termination = asyncio.run(run())
    assert termination.reason == "success" and len(steps) == 3
    assert "writing the video failed" in caplog.text


@pytest.mark.parametrize("identity_check", ["refused", "cancelled"])
def test_a_replacement_worker_is_stopped_when_its_identity_check_does_not_pass(tmp_path, monkeypatch, identity_check):
    """The episode's worker dies, and its replacement's identity check is refused or the episode is cancelled while
    it waits. The replacement process must not keep running."""
    processes = []

    class ScriptedClient:
        def __init__(self, generation, checking):
            self.generation, self.checking = generation, checking

        async def verify_identity(self, simulator_identity=None, *, compatible_simulator=None):
            if self.generation == 0:
                return {"identity": {}}
            self.checking.set()
            if identity_check == "refused":
                raise RuntimeError("the replacement speaks protocol '0.9'")
            await asyncio.Event().wait()

        async def start(self, spec, *, session_id, **kwargs):
            return SimpleNamespace(session_id=session_id, initial_state_digest="a" * 64, action_space=_ACTION_SPACE)

        async def close(self, session_id):
            return None

    async def lose_the_worker(client, session):
        await processes[0].wait()
        raise SessionLost("the worker died", code="unreachable", status=0)

    async def run():
        checking = asyncio.Event()
        pool = ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch())

        async def spawn(index):
            script = "pass" if not processes else "import time; time.sleep(600)"
            processes.append(await asyncio.create_subprocess_exec(sys.executable, "-c", script))
            return _Worker(index, ScriptedClient(len(processes) - 1, checking), processes[-1])

        monkeypatch.setattr(pool, "_spawn", spawn)
        try:
            async with pool:
                episode = asyncio.create_task(pool.run_episode(ROBOCASA.episode(), lose_the_worker))
                await checking.wait()
                if identity_check == "cancelled":
                    episode.cancel()
                with pytest.raises((EpisodeFailed, asyncio.CancelledError)):
                    await episode
                return processes[1].returncode
        finally:
            for process in processes:
                if process.returncode is None:
                    process.kill()
                    await process.wait()

    assert asyncio.run(run()) is not None


@by_backend
def test_a_restarted_worker_of_another_simulator_is_refused_and_stopped(fake, tmp_path, caplog):
    spawned = []

    async def play(client, session):
        worker = pool._workers[0]
        # The environment changes under the run: the next process the pool starts runs another simulator.
        pool._launch = fake.launch(*fake.other_release)
        os.kill(worker.process.pid, signal.SIGKILL)
        await worker.process.wait()
        return await _play_to_end(client, session)

    async def run():
        nonlocal pool
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            spawn = pool._spawn

            async def recorded_spawn(index):
                fresh = await spawn(index)
                spawned.append(fresh.process)
                return fresh

            pool._spawn = recorded_spawn
            with pytest.raises(EpisodeFailed, match="did not recover"):
                await pool.run_episode(fake.episode(), play)
            return [process.returncode for process in spawned]

    pool = None
    assert asyncio.run(run()) != [None], "the refused restart was left running"
    assert "runs the simulator" in caplog.text


def test_a_recovered_endpoint_of_another_simulator_is_refused(tmp_path, caplog):
    """A server given as an endpoint restarts under its address on another simulator while an episode runs on it: the
    recovery must refuse it, as it refuses a launched replacement, instead of running the episode again there."""
    attempts = []

    async def play(client, session):
        attempts.append(session.session_id)
        if len(attempts) == 1:
            worker = pool._workers[0]
            # The address now answers as the other server: what a restart on another environment looks like.
            worker.client = pool._client(other)
            raise SessionLost("the server restarted", code="unreachable", status=0)
        return await _play_to_end(client, session)

    async def run():
        nonlocal pool
        async with ROBOCASA.pool(tmp_path, endpoints=[first]) as pool:
            with pytest.raises(EpisodeFailed, match="did not recover"):
                await pool.run_episode(ROBOCASA.episode(), play)

    pool = None
    with ROBOCASA_FAKE.running() as first, ROBOCASA_FAKE.running(*ROBOCASA.other_release) as other:
        asyncio.run(run())
    assert len(attempts) == 1 and "runs the simulator" in caplog.text


@by_backend
def test_concurrent_episodes_never_exceed_the_session_slots(fake, tmp_path):
    live, peak = 0, 0

    async def play(client, session):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        try:
            await asyncio.sleep(0.05)
            return await _play_to_end(client, session)
        finally:
            live -= 1

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch(num_workers=2)) as pool:
            assert pool.capacity == 2
            return await asyncio.gather(*(pool.run_episode(fake.episode(seed=s), play) for s in range(6)))

    results = asyncio.run(run())
    assert len(results) == 6 and all(termination.reason == "success" for _, termination in results)
    assert peak == 2


def test_a_recorded_episode_without_a_seed_starts_from_its_initial_state(tmp_path):
    """A demonstration's EpisodeSpec has a scene and no seed; the server starts it from the initial state given."""
    recorded = EpisodeSpec(
        episode_id="demo-0",
        task="CloseFridge",
        scene_split="pretrain",
        seed=None,
        horizon=6,
        cameras=CAMERAS,
        image_height=2,
        image_width=3,
        scene={"layout_id": 4, "style_id": 2, "lang": "close the fridge"},
    )
    initial_state = np.arange(6, dtype=np.float64)

    async def keep_the_session(client, session):
        return session

    async def run():
        async with ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch()) as pool:
            session = await pool.run_episode(recorded, keep_the_session, initial_state=initial_state)
            report = await pool._workers[0].client.replay(
                recorded,
                model_xml="<mujoco/>",
                scene=recorded.scene,
                states=np.zeros((2, 7)),
                actions=np.zeros((1, 12)),
                tolerance=1e-3,
            )
            return session, report

    session, report = asyncio.run(run())
    assert session.initial_state_digest == hashlib.sha256(initial_state.astype("<f8").tobytes()).hexdigest()
    assert session.scene == recorded.scene and report["final_state_success"]


def test_an_answer_cut_off_mid_body_is_retried_with_the_same_request_id(tmp_path):
    answer = {"request_id": "r1", "session_id": "s", "policy_version": None, "results": [], "done": False}
    received = []

    async def answer_half_the_first_time(reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        length = int(head.split("content-length:")[1].split("\r\n")[0])
        received.append(json.loads(await reader.readexactly(length)))
        body = json.dumps({**answer, "termination": None}).encode()
        sent = body[: len(body) // 2] if len(received) == 1 else body
        writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + sent)
        await writer.drain()
        writer.close()

    async def run():
        server = await asyncio.start_server(answer_half_the_first_time, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                client = SimulatorClient(
                    f"http://127.0.0.1:{port}", http, ImageStore(tmp_path), backend=ROBOCASA_BACKEND
                )
                session = SimpleNamespace(session_id="s", episode=ROBOCASA.episode())
                return await client.step(session, np.zeros((1, 12)), request_id="r1", policy_version=None)
        finally:
            server.close()
            await server.wait_closed()

    batch = asyncio.run(run())
    assert batch.request_id == "r1" and batch.steps == ()
    assert [request["request_id"] for request in received] == ["r1", "r1"]


def test_a_failed_launch_stops_the_workers_already_up_and_cancels_the_rest(tmp_path, monkeypatch):
    """Worker 0 is up, worker 1 fails, worker 2 is still starting: start() raises with nothing left running."""
    started, cancelled = [], []

    async def run():
        pool = ROBOCASA.pool(tmp_path, launch=ROBOCASA.launch(num_workers=3))
        first_up = asyncio.Event()

        async def spawn(index):
            if index == 0:
                process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(600)")
                started.append(process)
                first_up.set()
                return _Worker(index, pool._client("http://127.0.0.1:9"), process)
            if index == 1:
                await first_up.wait()
                raise RuntimeError("simulator worker exited with status 3 before it was ready")
            try:
                await asyncio.sleep(600)
            except asyncio.CancelledError:
                cancelled.append(index)
                raise

        monkeypatch.setattr(pool, "_spawn", spawn)
        try:
            with pytest.raises(RuntimeError, match="before it was ready"):
                await pool.start()
            return started[0].returncode, list(cancelled)
        finally:
            if started and started[0].returncode is None:
                started[0].kill()
                await started[0].wait()

    returncode, cancelled_by_start = asyncio.run(run())
    assert returncode is not None
    assert cancelled_by_start == [2]


def test_a_restart_that_reaches_another_state_closes_its_session(tmp_path, monkeypatch):
    class DriftingServer:
        """Its second start of the episode reaches another initial state."""

        def __init__(self, base_url, http, images, **kwargs):
            self.digests = iter(["a" * 64, "b" * 64])
            self.started, self.closed = [], []

        async def verify_identity(self, simulator_identity=None, *, compatible_simulator=None):
            return {"identity": {}}

        async def start(self, spec, *, session_id, **kwargs):
            self.started.append(session_id)
            return SimpleNamespace(
                session_id=session_id, initial_state_digest=next(self.digests), action_space=_ACTION_SPACE
            )

        async def close(self, session_id):
            self.closed.append(session_id)

    async def lose_the_session(client, session):
        raise SessionLost("the worker died", code="unreachable", status=0)

    async def run():
        async with ROBOCASA.pool(tmp_path, endpoints=["http://127.0.0.1:9"]) as pool:
            with pytest.raises(RuntimeError, match="restarted from state"):
                await pool.run_episode(ROBOCASA.episode(), lose_the_session)
            return pool._workers[0].client

    monkeypatch.setattr(worker_pool, "SimulatorClient", DriftingServer)
    server = asyncio.run(run())
    assert len(server.started) == 2 and server.closed[-1] == server.started[-1]
    assert set(server.closed) == set(server.started)


@pytest.mark.parametrize(
    ("name", "protocol", "refusal"),
    [("halo-robocasa", "0.9", "protocol '0.9'"), ("halo-libero", SIMULATOR_PROTOCOL_VERSION, "is 'halo-libero'")],
    ids=["other-protocol", "other-backend"],
)
def test_a_server_of_another_protocol_or_backend_is_refused(tmp_path, name, protocol, refusal):
    async def run():
        async def other_server_info(_request):
            return web.json_response({"name": name, "protocol_version": protocol})

        app = web.Application()
        app.router.add_get("/v1/server_info", other_server_info)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                client = SimulatorClient(
                    f"http://127.0.0.1:{port}", http, ImageStore(tmp_path), backend=ROBOCASA_BACKEND
                )
                with pytest.raises(RuntimeError, match=refusal):
                    await client.verify_identity()
        finally:
            await runner.cleanup()

    asyncio.run(run())


@by_backend
def test_a_start_from_another_state_than_its_spec_pins_is_closed_and_refused(fake, tmp_path):
    """A drifted simulator stops the run at its first start, not after playing every episode to its horizon."""

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            client = pool._workers[0].client
            started = await client.start(fake.episode(), session_id="unpinned")
            await client.close("unpinned")
            pinned = fake.episode(expected_initial_state_digest=started.initial_state_digest)
            assert (
                await client.start(pinned, session_id="pinned")
            ).initial_state_digest == started.initial_state_digest
            await client.close("pinned")
            drifted = fake.episode(expected_initial_state_digest="0" * 64)
            with pytest.raises(
                RuntimeError, match=f"started from state {started.initial_state_digest}, not the 0{{64}}"
            ):
                await client.start(drifted, session_id="drifted")
            return await client.health()

    assert asyncio.run(run())["sessions"] == 0, "the refused session was left open"


@by_backend
def test_every_start_on_a_server_that_executes_another_action_space_is_closed_and_refused(fake, tmp_path):
    """The client checks every session it starts, through a pool or not (the chat environment opens its own): an
    action recorded against the wrong vector would mean something else on replay. A refused start stores no frame,
    so no caller has frames to release."""
    reordered = dataclasses.replace(fake.backend, action_parts=fake.backend.action_parts[::-1])
    refusal = "executes actions as .* but Halo records them as"

    async def run():
        async with SimulatorWorkerPool(
            ImageStore(tmp_path / "frames"), backend=reordered, launch=fake.launch()
        ) as pool:
            with pytest.raises(RuntimeError, match=refusal):
                await pool.run_episode(fake.episode(), _play_to_end)
            client = pool._workers[0].client
            with pytest.raises(RuntimeError, match=refusal):
                await client.start(fake.episode(), session_id="direct")
            return await client.health()

    assert asyncio.run(run())["sessions"] == 0, "a refused session was left open"
    assert not [path for path in (tmp_path / "frames").rglob("*") if path.is_file()], "a refused start stored frames"


@by_backend
def test_a_refusal_stays_the_error_when_closing_the_refused_session_fails(fake, tmp_path, monkeypatch):
    """A close that cannot reach the server is chained to the refusal: raised in its place, it would read as a lost
    worker, and the pool would start the refused episode again on a restarted one."""
    reordered = dataclasses.replace(fake.backend, action_parts=fake.backend.action_parts[::-1])

    async def unreachable(self, session_id):
        raise SessionLost("the server did not answer", code="unreachable", status=0)

    monkeypatch.setattr(SimulatorClient, "close", unreachable)

    async def run():
        async with SimulatorWorkerPool(ImageStore(tmp_path), backend=reordered, launch=fake.launch()) as pool:
            with pytest.raises(RuntimeError, match="executes actions as") as refused:
                await pool.run_episode(fake.episode(), _play_to_end)
            return refused.value, pool._workers[0].restarts

    refusal, restarts = asyncio.run(run())
    assert isinstance(refusal.__cause__, SessionLost) and restarts == 0


@by_backend
def test_a_session_carries_the_host_its_server_reports(fake, tmp_path):
    async def run():
        async with fake.pool(tmp_path, launch=fake.launch("--hostname", "node-b")) as pool:
            return await pool.run_episode(fake.episode(), lambda client, session: _host_of(session))

    assert asyncio.run(run()) == {"hostname": "node-b", "cpu": "fake cpu"}


async def _host_of(session):
    return session.simulator_host


@by_backend
def test_every_start_asks_for_the_backends_state_keys(fake, tmp_path, monkeypatch):
    """No start relies on the server's default state vectors: the pool sends its backend's on every attempt."""
    real_call = SimulatorClient._call
    sent = []

    async def recording_call(self, method, path, body=None):
        if (method, path) == ("POST", "sessions"):
            sent.append(body["state_keys"])
        return await real_call(self, method, path, body)

    monkeypatch.setattr(SimulatorClient, "_call", recording_call)
    narrow = dataclasses.replace(fake.backend, state_keys=fake.backend.state_keys[:1])

    async def run(backend):
        pool = SimulatorWorkerPool(ImageStore(tmp_path), backend=backend, launch=fake.launch())
        async with pool:
            return await pool.run_episode(fake.episode(), _play_to_end)

    for backend in (fake.backend, narrow):
        asyncio.run(run(backend))
    assert sent == [list(fake.backend.state_keys), list(fake.backend.state_keys[:1])]


def test_a_launched_pool_runs_its_backends_serve_module(tmp_path):
    other = dataclasses.replace(ROBOCASA_BACKEND, server_name="halo-other", serve_module="halo_other.serve")
    for backend, module in ((ROBOCASA_BACKEND, "halo_robocasa.serve"), (other, "halo_other.serve")):
        pool = build_simulator_pool(
            ImageStore(tmp_path), backend=backend, sim_python="/envs/sim/bin/python", endpoints=(), num_workers=2
        )
        assert pool._launch.command == ("/envs/sim/bin/python", "-m", module)
        assert pool._launch.env == {} and pool.backend is backend


def test_each_launched_worker_sees_only_its_gpu_and_picks_its_own_egl_device():
    """A pool's GPUs are its process's CUDA devices. An inherited MUJOCO_EGL_DEVICE_ID is an EGL index, which names
    another GPU on a node whose EGL order differs from CUDA's, so a worker given a GPU drops it."""
    launch = SimulatorLaunch(command=("sim",), num_workers=3, gpus=(1, 0))
    # Each worker tries its own GPU, handed out in turn, then the others.
    assert [resolve_worker_gpus(launch, index) for index in range(3)] == [(1, 0), (0, 1), (1, 0)]
    job = {"CUDA_VISIBLE_DEVICES": "4,7", "MUJOCO_EGL_DEVICE_ID": "4", "HOME": "/home"}
    envs = [build_worker_env(launch, resolve_worker_gpus(launch, index)[0], job) for index in range(3)]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in envs] == ["7", "4", "7"]
    assert all("MUJOCO_EGL_DEVICE_ID" not in env and env["HOME"] == "/home" for env in envs)
    assert build_worker_env(launch, 1, {})["CUDA_VISIBLE_DEVICES"] == "1"
    shared = SimulatorLaunch(command=("sim",), num_workers=1)
    assert resolve_worker_gpus(shared, 0) == () and build_worker_env(shared, None, job) == job
    with pytest.raises(ValueError, match="GPU 1 is not one of the CUDA devices CUDA_VISIBLE_DEVICES='4' shows"):
        build_worker_env(launch, 1, {"CUDA_VISIBLE_DEVICES": "4"})


def _process_environ(pid: int) -> dict[str, str]:
    entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(entry.decode().split("=", 1) for entry in entries if b"=" in entry)


def test_a_worker_whose_gpu_refuses_it_starts_on_the_pools_next_gpu(tmp_path, monkeypatch, caplog):
    """A GPU whose renderer fails the server's render check refuses every worker on it, so those workers start on
    the pool's other GPU, with a warning naming the GPU they left; a worker every GPU refuses stops the start."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    launch = dataclasses.replace(ROBOCASA.launch("--refuse-gpu", "4", num_workers=2), gpus=(0, 1))

    async def run(launch):
        async with ROBOCASA.pool(tmp_path, launch=launch) as pool:
            visible = [_process_environ(worker.process.pid)["CUDA_VISIBLE_DEVICES"] for worker in pool._workers]
            return visible, await pool.run_episode(ROBOCASA.episode(), _play_to_end)

    visible, (_, termination) = asyncio.run(run(launch))
    assert visible == ["7", "7"] and termination.reason == "success"
    assert (
        "simulator worker exited with status 1 before it was ready on GPU 0 (worker 0; its stderr says why); "
        "starting it on GPU 1"
    ) in caplog.text
    refused_everywhere = dataclasses.replace(launch, command=(*launch.command, "--refuse-gpu", "7"))
    with pytest.raises(RuntimeError, match=r"on every GPU it may use: GPU [01] \(status 1\), GPU [01] \(status 1\)"):
        asyncio.run(run(refused_everywhere))


def test_a_pool_holds_one_simulator_across_its_workers(tmp_path):
    async def server_info(*endpoints):
        async with ROBOCASA.pool(tmp_path, endpoints=endpoints) as pool:
            return pool.require_server_info()

    with (
        ROBOCASA_FAKE.running() as first,
        ROBOCASA_FAKE.running() as same,
        ROBOCASA_FAKE.running(*ROBOCASA.other_release) as other,
    ):
        assert asyncio.run(server_info(first, same))["identity"] == _fixture("server_identity")["identity"]
        with pytest.raises(RuntimeError, match="runs the simulator .*'commit': '1111"):
            asyncio.run(server_info(first, other))


@by_backend
def test_a_failed_reset_leaves_no_session_and_the_worker_serves_the_next_episode(fake, tmp_path):
    async def run():
        launch = fake.launch("--fail-start-once", str(tmp_path / "failed"))
        async with fake.pool(tmp_path / "images", launch=launch) as pool:
            with pytest.raises(SimulatorError, match="RandomizationError") as failed:
                await pool.run_episode(fake.episode(), _play_to_end)
            assert failed.value.status == 500
            health = await pool._workers[0].client.health()
            return health, await pool.run_episode(fake.episode(), _play_to_end), pool._workers[0].restarts

    health, (steps, termination), restarts = asyncio.run(run())
    assert health["sessions"] == 0 and restarts == 0
    assert termination.reason == "success" and len(steps) == 3


@by_backend
def test_a_chunk_runs_in_one_request_and_stops_at_success(fake, tmp_path):
    async def play(client, session):
        actions = np.full((8, session.action_space.dim), 0.1)
        return await client.step(session, actions, request_id="chunk", policy_version=3)

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            return await pool.run_episode(fake.episode(), play)

    batch = asyncio.run(run())
    assert [s.step_index for s in batch.steps] == [0, 1, 2] and batch.done
    assert batch.termination.reason == "success" and batch.policy_version == 3
    assert all(len(s.executed_action) == fake.backend.action_spec.dim for s in batch.steps)


async def _transcript(client, session, values=(0.1, 0.1, 0.1)):
    """The start and each observation of one step per value, with a pause between steps for others to interleave."""
    steps = []
    for request, value in enumerate(values):
        actions = np.full((1, session.action_space.dim), value)
        batch = await client.step(session, actions, request_id=f"r{request}", policy_version=1)
        steps.extend((step.observation, step.success) for step in batch.steps)
        await asyncio.sleep(0.02)
    return session.initial_state_digest, session.observation, steps


@by_backend
def test_the_same_episode_replays_identically_on_another_server(fake, tmp_path):
    async def run(url):
        async with fake.pool(tmp_path, endpoints=[url]) as pool:
            return await pool.run_episode(fake.episode(seed=2, horizon=9), _transcript)

    with fake.server.running() as first, fake.server.running() as second:
        assert asyncio.run(run(first)) == asyncio.run(run(second))


@by_backend
def test_concurrent_sessions_on_one_server_do_not_interfere(fake, tmp_path):
    launch = dataclasses.replace(fake.launch(), sessions_per_worker=2)

    async def play(client, session):
        return await _transcript(client, session, values=[0.1 * session.episode.seed + 0.05] * 3)

    async def run(concurrent: bool):
        async with fake.pool(tmp_path, launch=launch) as pool:
            assert pool.capacity == 2
            specs = [fake.episode(seed=0, horizon=9), fake.episode(seed=2, horizon=9)]
            if concurrent:
                return list(await asyncio.gather(*(pool.run_episode(spec, play) for spec in specs)))
            return [await pool.run_episode(spec, play) for spec in specs]

    assert asyncio.run(run(concurrent=True)) == asyncio.run(run(concurrent=False))


@by_backend
def test_no_session_outlives_a_failed_rollout(fake, tmp_path):
    async def fail_after_a_step(client, session):
        await client.step(session, np.zeros((1, session.action_space.dim)), request_id="one", policy_version=1)
        raise ValueError("the policy produced garbage")

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            with pytest.raises(ValueError, match="garbage"):
                await pool.run_episode(fake.episode(), fail_after_a_step)
            return await pool._workers[0].client.health()

    assert asyncio.run(run())["sessions"] == 0


@by_backend
def test_reset_sequence_uses_one_worker_and_scores_only_the_requested_episode(fake, tmp_path, monkeypatch):
    starts = []
    original = SimulatorClient.start

    async def capture(self, spec, **kwargs):
        starts.append((self, spec.seed))
        return await original(self, spec, **kwargs)

    monkeypatch.setattr(SimulatorClient, "start", capture)
    target = fake.episode(seed=6)

    async def run():
        async with fake.pool(tmp_path, launch=fake.launch()) as pool:
            pool.reset_sequences = {target.episode_id: (fake.episode(seed=0), fake.episode(seed=2))}
            return await pool.run_episode(target, _play_to_end)

    steps, termination = asyncio.run(run())
    assert [seed for _, seed in starts] == [0, 2, 6]
    assert len({id(client) for client, _ in starts}) == 1
    assert len(steps) == 3 and termination.reason == "success"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
