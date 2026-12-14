"""The server's session rules with a fake simulator: bounded sessions, idempotent and ordered steps, termination at
success or the horizon, snapshots, idle reaping, the same answers over real HTTP, and the release it reports."""

import dataclasses
import http.client
import importlib.metadata
import json
import platform
import socket
import threading
import time
import uuid

import numpy as np
import pytest
from fake_simulator import TEST_BACKEND, FakeSimulator, build_fake_release
from halo_simulator_server.protocol import ProtocolError, decode_array, decode_frame, encode_array
from halo_simulator_server.server import SimulatorServer, build_http_server
from halo_simulator_server.simulation import distribution_source, get_simulator_host, source_digest


def episode(**overrides):
    body = {
        "session_id": uuid.uuid4().hex,
        "episode_id": "ep-0",
        "task": "reach",
        "scene_split": "train",
        "seed": 3,
        "horizon": 5,
        "cameras": ["front", "wrist"],
        "image_height": 4,
        "image_width": 5,
        "scene": None,
        "state_keys": ["arm_pos", "gripper_qpos"],
    }
    return {**body, **overrides}


def step_body(request_id, rows=1, value=0.1, **extra):
    return {"request_id": request_id, "actions": [[value] * 4 for _ in range(rows)], **extra}


@pytest.fixture
def server():
    FakeSimulator.built = 0
    return SimulatorServer(
        lambda request: FakeSimulator(request),
        build_fake_release(),
        backend=TEST_BACKEND,
        max_sessions=2,
        idle_timeout_s=60,
    )


def test_session_reports_observation_scene_and_action_space(server):
    response = server.create_session(episode())
    assert response["observation"]["step_index"] == 0
    assert set(response["observation"]["frames"]) == {"front", "wrist"}
    frame = decode_frame(response["observation"]["frames"]["wrist"])
    assert frame.shape == (4, 5, 3) and frame.dtype == np.uint8
    assert response["action"]["dim"] == 4 and response["action"]["parts"][-1] == "gripper"
    assert len(response["initial_state_digest"]) == 64


def test_a_start_reports_the_host_the_server_runs_on_and_none_without_one(server, tmp_path):
    """The host is additive: a server given none answers as before, so recorded wire fixtures stay valid."""
    assert "simulator_host" not in server.create_session(episode())
    host = {"hostname": "node-a", "cpu": "AMD EPYC 9654 96-Core Processor"}
    hosted = SimulatorServer(
        lambda request: FakeSimulator(request), build_fake_release(), backend=TEST_BACKEND, host=host
    )
    assert hosted.create_session(episode())["simulator_host"] == host
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: AMD EPYC 9654 96-Core Processor\n\nprocessor\t: 1\n")
    assert get_simulator_host(cpuinfo) == {"hostname": socket.gethostname(), "cpu": host["cpu"]}
    assert get_simulator_host(tmp_path / "absent") == {"hostname": socket.gethostname(), "cpu": platform.machine()}


def test_same_seed_gives_the_same_initial_state(server):
    first = server.create_session(episode())
    second = server.create_session(episode())
    assert first["initial_state_digest"] == second["initial_state_digest"]
    assert first["observation"] == second["observation"]


def test_capacity_is_bounded_and_freed_on_close(server):
    first = server.create_session(episode())
    server.create_session(episode())
    with pytest.raises(ProtocolError) as busy:
        server.create_session(episode())
    assert busy.value.status == 503 and busy.value.code == "busy"
    server.close_session(first["session_id"])
    server.create_session(episode())


def test_a_session_lives_under_the_id_its_client_named(server):
    """The client names each session, so it can close one whose creation answer never reached it."""
    assert server.create_session(episode(session_id="named-by-client"))["session_id"] == "named-by-client"
    with pytest.raises(ProtocolError) as taken:
        server.create_session(episode(session_id="named-by-client", seed=4))
    assert taken.value.status == 409 and taken.value.code == "session_exists"
    assert server._session("named-by-client").request.seed == 3
    server.create_session(episode())
    server.close_session("named-by-client")
    assert server.health()["sessions"] == 1


def test_closed_simulators_are_reused_for_the_same_task(server):
    session = server.create_session(episode())
    server.close_session(session["session_id"])
    server.create_session(episode(seed=9))
    assert FakeSimulator.built == 1
    server.create_session(episode(task="push"))
    assert FakeSimulator.built == 2


def test_a_repeated_request_id_is_answered_from_the_cache(server):
    session = server.create_session(episode())["session_id"]
    first = server.step(session, step_body("r1"))
    assert server.step(session, step_body("r1")) is first
    second = server.step(session, step_body("r2"))
    assert second["results"][0]["step_index"] == 1
    with pytest.raises(ProtocolError) as stale:
        server.step(session, step_body("r1"))
    assert stale.value.code == "stale_request"


def test_a_chunk_stops_at_success(server):
    session = server.create_session(episode())["session_id"]
    response = server.step(session, step_body("r1", rows=8))
    assert [r["step_index"] for r in response["results"]] == [0, 1, 2]
    assert response["done"] and response["termination"] == {"reason": "success", "step_index": 2}
    with pytest.raises(ProtocolError) as done:
        server.step(session, step_body("r2"))
    assert done.value.code == "episode_done"


def test_the_horizon_terminates_an_unsuccessful_episode():
    server = SimulatorServer(
        lambda request: FakeSimulator(request, success_at=None), build_fake_release(), backend=TEST_BACKEND
    )
    session = server.create_session(episode(horizon=3))["session_id"]
    response = server.step(session, step_body("r1", rows=5))
    assert len(response["results"]) == 3
    assert response["termination"] == {"reason": "horizon", "step_index": 2}


def test_last_mode_returns_only_the_final_observation(server):
    session = server.create_session(episode())["session_id"]
    response = server.step(session, step_body("r1", rows=2, return_observations="last"))
    assert response["results"][0]["observation"] is None
    assert response["results"][1]["observation"]["step_index"] == 2


@pytest.mark.parametrize(
    ("actions", "match"),
    [
        ([[0.0] * 3], "rows of 4"),
        ([[2.0] + [0.0] * 3], "out of bounds"),
        ([[float("nan")] + [0.0] * 3], "non-finite"),
    ],
)
def test_invalid_actions_are_refused_before_anything_runs(server, actions, match):
    session = server.create_session(episode())["session_id"]
    with pytest.raises(ProtocolError, match=match) as invalid:
        server.step(session, {"request_id": "r1", "actions": actions})
    assert invalid.value.status == 422
    assert server.step(session, step_body("r2"))["results"][0]["step_index"] == 0


def test_a_policy_version_cannot_go_backwards_within_an_episode(server):
    session = server.create_session(episode())["session_id"]
    server.step(session, step_body("r1", policy_version=4))
    with pytest.raises(ProtocolError) as regressed:
        server.step(session, step_body("r2", policy_version=3))
    assert regressed.value.code == "policy_version_regressed"
    server.step(session, step_body("r3", policy_version=4))


def test_snapshot_and_restore_rewind_the_episode(server):
    session = server.create_session(episode())["session_id"]
    server.step(session, step_body("r1"))
    snapshot = server.snapshot(session)
    after = server.step(session, step_body("r2"))["results"][0]["observation"]
    restored = server.restore(session, {"state": snapshot["state"], "step_index": snapshot["step_index"]})
    assert restored["digest"] == snapshot["digest"]
    again = server.step(session, step_body("r3"))["results"][0]["observation"]
    assert again == after
    np.testing.assert_array_equal(decode_array(snapshot["state"], field="state")[0], 1.0)


def test_unknown_and_reaped_sessions(server):
    with pytest.raises(ProtocolError) as unknown:
        server.step("missing", step_body("r1"))
    assert unknown.value.status == 404
    server.idle_timeout_s = 0.0
    session = server.create_session(episode())["session_id"]
    time.sleep(0.01)
    assert server.reap_idle_sessions() == [session]
    assert server.health()["sessions"] == 0


@pytest.mark.parametrize("route", ["snapshot", "restore", "privileged"])
def test_a_request_that_found_its_session_before_it_closed_is_refused(server, route, monkeypatch):
    """The closed session's simulator is back in the idle pool and may run another episode by now."""
    session_id = server.create_session(episode())["session_id"]
    snapshot = server.snapshot(session_id)
    found_before_close = server._session(session_id)
    server.close_session(session_id)
    monkeypatch.setattr(server, "_session", lambda _: found_before_close)
    calls = {
        "snapshot": lambda: server.snapshot(session_id),
        "restore": lambda: server.restore(session_id, {"state": snapshot["state"], "step_index": 0}),
        "privileged": lambda: server.privileged(session_id),
    }
    with pytest.raises(ProtocolError) as closed:
        calls[route]()
    assert closed.value.code == "unknown_session"


class _LongChunkSimulator(FakeSimulator):
    during_step = None

    def step(self, action):
        if self.during_step is not None:
            hook, self.during_step = self.during_step, None
            hook()
        return super().step(action)


def test_a_chunk_running_past_the_idle_timeout_keeps_its_session():
    server = SimulatorServer(
        lambda request: _LongChunkSimulator(request), build_fake_release(), backend=TEST_BACKEND, idle_timeout_s=60
    )
    session_id = server.create_session(episode())["session_id"]
    session = server._session(session_id)
    reaper_answers, reapers = [], []

    def an_hour_into_the_chunk():
        session.last_active -= 3600
        reaper = threading.Thread(target=lambda: reaper_answers.append(server.reap_idle_sessions()))
        reapers.append(reaper)
        reaper.start()
        reaper.join(timeout=5)

    session.simulator.during_step = an_hour_into_the_chunk
    server.step(session_id, step_body("r1"))
    reapers[0].join()
    assert reaper_answers == [[]]
    assert server.reap_idle_sessions() == []
    assert server.step(session_id, step_body("r2"))["results"][0]["step_index"] == 1


class _FailingSimulator(FakeSimulator):
    """Raises on step ``fail_at_step`` (1-based) and, with ``fail_video``, when its episode's video is written."""

    fail_at_step = None
    fail_video = False

    def __init__(self, request):
        super().__init__(request, success_at=None)
        self.steps_run = 0

    def step(self, action):
        self.steps_run += 1
        if self.steps_run == self.fail_at_step:
            raise RuntimeError("MuJoCo went unstable")
        return super().step(action)

    def finish_episode(self):
        super().finish_episode()
        if self.fail_video:
            raise OSError("no space left on device")
        return None


def test_a_simulator_failure_mid_chunk_closes_the_session_so_a_retry_cannot_run_it_twice(monkeypatch):
    monkeypatch.setattr(_FailingSimulator, "fail_at_step", 2)
    server = SimulatorServer(
        lambda request: _FailingSimulator(request), build_fake_release(), backend=TEST_BACKEND, max_sessions=1
    )
    session_id = server.create_session(episode())["session_id"]
    simulator = server._session(session_id).simulator
    with pytest.raises(RuntimeError, match="unstable"):
        server.step(session_id, step_body("r1", rows=3))
    with pytest.raises(ProtocolError) as retried:
        server.step(session_id, step_body("r1", rows=3))
    assert retried.value.code == "unknown_session"
    assert simulator.steps_run == 2 and simulator.closed
    assert server.health() | {"uptime_s": 0} == {
        "status": "ok",
        "sessions": 0,
        "max_sessions": 1,
        "idle_simulators": 0,
        "uptime_s": 0,
    }
    server.create_session(episode())


def test_a_failed_video_write_closes_the_simulator_and_frees_the_slot(monkeypatch):
    monkeypatch.setattr(_FailingSimulator, "fail_video", True)
    server = SimulatorServer(
        lambda request: _FailingSimulator(request), build_fake_release(), backend=TEST_BACKEND, max_sessions=1
    )
    session_id = server.create_session(episode())["session_id"]
    simulator = server._session(session_id).simulator
    with pytest.raises(OSError, match="no space"):
        server.close_session(session_id)
    assert simulator.closed and server.health()["sessions"] == 0 and server.health()["idle_simulators"] == 0
    server.create_session(episode())


def test_the_reaper_keeps_closing_sessions_after_one_close_fails(monkeypatch, caplog):
    monkeypatch.setattr(_FailingSimulator, "fail_video", True)
    server = SimulatorServer(
        lambda request: _FailingSimulator(request),
        build_fake_release(),
        backend=TEST_BACKEND,
        max_sessions=2,
        idle_timeout_s=0.0,
    )
    session_ids = {server.create_session(episode())["session_id"] for _ in range(2)}
    simulators = [server._session(session_id).simulator for session_id in session_ids]
    time.sleep(0.01)
    assert set(server.reap_idle_sessions()) == session_ids
    assert all(simulator.closed for simulator in simulators) and server.health()["sessions"] == 0
    failures = [record for record in caplog.records if record.getMessage().startswith("closing idle session")]
    assert len(failures) == 2 and all(isinstance(record.exc_info[1], OSError) for record in failures)


def _start_blocked_create(server, session_id):
    """Starts creating ``session_id`` on a thread whose simulator start waits for the returned event."""
    started, release, outcome = threading.Event(), threading.Event(), {}

    class _SlowStart(FakeSimulator):
        def start(self, request):
            started.set()
            release.wait(timeout=10)
            return super().start(request)

    server._factory = lambda request: _SlowStart(request)

    def create():
        try:
            outcome["response"] = server.create_session(episode(session_id=session_id))
        except ProtocolError as error:
            outcome["error"] = error

    thread = threading.Thread(target=create)
    thread.start()
    assert started.wait(timeout=10)
    return release, thread, outcome


def test_a_close_that_arrives_while_its_session_starts_frees_the_slot(server):
    release, thread, outcome = _start_blocked_create(server, "slow-start")
    with pytest.raises(ProtocolError) as not_open:
        server.close_session("slow-start")
    assert not_open.value.code == "unknown_session"
    release.set()
    thread.join(timeout=10)
    assert outcome["error"].status == 409 and outcome["error"].code == "session_closed"
    assert server.health()["sessions"] == 0 and server.health()["idle_simulators"] == 1


def test_a_close_that_arrives_before_its_create_refuses_the_create(server):
    with pytest.raises(ProtocolError):
        server.close_session("never-opened")
    with pytest.raises(ProtocolError) as refused:
        server.create_session(episode(session_id="never-opened"))
    assert refused.value.code == "session_closed"
    assert FakeSimulator.built == 0
    server.idle_timeout_s = 0.0
    time.sleep(0.01)
    server.reap_idle_sessions()
    assert server.create_session(episode(session_id="never-opened"))["session_id"] == "never-opened"


def test_every_session_slot_keeps_its_simulator_between_episodes(server):
    first = [server.create_session(episode())["session_id"] for _ in range(2)]
    for session_id in first:
        server.close_session(session_id)
    assert server.health()["idle_simulators"] == 2
    for _ in range(2):
        server.create_session(episode(seed=11))
    assert FakeSimulator.built == 2


def test_a_session_needs_a_seed_or_its_initial_state(server):
    with pytest.raises(ProtocolError, match="initial_state"):
        server.create_session(episode(seed=None, scene={"layout_id": 1}))
    initial_state = np.arange(6, dtype=np.float64)
    started = server.create_session(
        episode(seed=None, scene={"layout_id": 1}, initial_state=encode_array(initial_state))
    )
    np.testing.assert_array_equal(
        decode_array(server.snapshot(started["session_id"])["state"], field="state")[1:], initial_state
    )


def test_unknown_request_keys_are_refused(server):
    with pytest.raises(ProtocolError, match="unknown keys"):
        server.create_session(episode(colour="red"))
    with pytest.raises(ProtocolError, match="scene_split"):
        server.create_session(episode(scene_split="pretrain"))


def test_shutdown_closes_every_simulator(server):
    sessions = [server.create_session(episode()) for _ in range(2)]
    simulators = [server._session(s["session_id"]).simulator for s in sessions]
    server.shutdown()
    assert all(s.closed for s in simulators) and all(s.finished == 1 for s in simulators)


def _call(port, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    connection.request(method, path, body=data, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    payload = json.loads(response.read())
    retry = response.getheader("Retry-After")
    connection.close()
    return response.status, payload, retry


def test_http_routes_match_the_in_process_answers():
    server = SimulatorServer(
        lambda request: FakeSimulator(request), build_fake_release(), backend=TEST_BACKEND, max_sessions=1
    )
    http_server = build_http_server(server, "127.0.0.1", 0)
    port = http_server.server_address[1]
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    try:
        status, info, _ = _call(port, "GET", "/v1/server_info")
        assert status == 200 and info["protocol_version"] == "1.1" and info["name"] == TEST_BACKEND.name
        assert info["identity"] == build_fake_release().identity
        assert info["native_horizons"] == {"reach": 6, "push": 750}
        status, session, _ = _call(port, "POST", "/v1/sessions", episode())
        assert status == 200
        status, busy, retry = _call(port, "POST", "/v1/sessions", episode())
        assert status == 503 and busy["error"]["code"] == "busy" and retry == "1"
        sid = session["session_id"]
        status, stepped, _ = _call(port, "POST", f"/v1/sessions/{sid}/step", step_body("r1"))
        assert status == 200 and stepped["results"][0]["step_index"] == 0
        status, invalid, _ = _call(
            port, "POST", f"/v1/sessions/{sid}/step", {"request_id": "r2", "actions": [[5] * 4]}
        )
        assert status == 422 and invalid["error"]["code"] == "invalid_action"
        status, privileged, _ = _call(port, "GET", f"/v1/sessions/{sid}/privileged")
        assert status == 200 and privileged["privileged"] is True
        status, closed, _ = _call(port, "DELETE", f"/v1/sessions/{sid}")
        assert status == 200 and closed["closed"]
        status, missing, _ = _call(port, "GET", f"/v1/sessions/{sid}/state")
        assert status == 404 and missing["error"]["code"] == "unknown_session"
        status, health, _ = _call(port, "GET", "/v1/health")
        assert status == 200 and health["sessions"] == 0
    finally:
        http_server.shutdown()
        http_server.server_close()


class _GitInstall:
    version = "1.0.1"

    def read_text(self, name):
        commit = {"vcs": "git", "commit_id": "8471065f", "requested_revision": "8471065f"}
        return (
            json.dumps({"url": "https://example.invalid/robocasa", "vcs_info": commit})
            if name == "direct_url.json"
            else None
        )


class _EditableInstall:
    version = "1.0.1"

    def read_text(self, name):
        return (
            json.dumps({"url": "file:///src/robocasa", "dir_info": {"editable": True}})
            if name == "direct_url.json"
            else None
        )


def test_a_distribution_reports_its_version_and_revision(monkeypatch, tmp_path):
    assert distribution_source("pytest") == {"version": pytest.__version__}
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        distribution_source("no-such-distribution")
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: _GitInstall())
    assert distribution_source("robocasa") == {"version": "1.0.1", "commit": "8471065f"}
    # An editable checkout keeps its version as its code moves, so its revision is the digest of what it imports.
    (tmp_path / "editable_robocasa").mkdir()
    (tmp_path / "editable_robocasa" / "__init__.py").write_text("LAYOUTS = 60\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: _EditableInstall())
    first = distribution_source("editable_robocasa")
    assert first == {"version": "1.0.1", "source_sha256": source_digest(tmp_path / "editable_robocasa")}
    (tmp_path / "editable_robocasa" / "__init__.py").write_text("LAYOUTS = 61\n")
    assert distribution_source("editable_robocasa") != first


def test_the_source_digest_follows_every_python_file_and_only_those(tmp_path):
    (tmp_path / "server.py").write_text("x = 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "simulation.py").write_text("y = 2\n")
    first = source_digest(tmp_path)
    (tmp_path / "notes.txt").write_text("not code")
    assert source_digest(tmp_path) == first
    (tmp_path / "sub" / "simulation.py").write_text("y = 3\n")
    assert source_digest(tmp_path) != first
    (tmp_path / "sub" / "simulation.py").write_text("y = 2\n")
    (tmp_path / "sub" / "simulation.py").rename(tmp_path / "sub" / "renamed.py")
    assert source_digest(tmp_path) != first


def test_a_data_digest_follows_every_file(tmp_path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "open_drawer.bddl").write_text("(define (problem p))\n")
    first = source_digest(tmp_path, "*")
    (tmp_path / "tasks" / "open_drawer.bddl").write_text("(define (problem q))\n")
    assert source_digest(tmp_path, "*") != first


def test_a_digest_of_a_missing_tree_raises(tmp_path):
    """A wrong path in a simulator's config would otherwise enter its identity as the digest of an empty tree."""
    with pytest.raises(NotADirectoryError, match="names no source or data tree"):
        source_digest(tmp_path / "missing", "*")


def test_a_backend_without_replay_refuses_it_before_building_a_simulator():
    """Building a simulator takes seconds and a session slot; a replay it cannot serve takes neither."""
    FakeSimulator.built = 0
    no_replay = dataclasses.replace(TEST_BACKEND, serves_replay=False)
    server = SimulatorServer(lambda request: FakeSimulator(request), build_fake_release(), backend=no_replay)
    held = server.create_session(episode())["session_id"]
    with pytest.raises(ProtocolError) as refused:
        server.replay({"episode": {}, "model_xml": "", "scene": {}, "states": [], "actions": [], "tolerance": 0})
    assert (refused.value.status, refused.value.code) == (501, "not_supported")
    assert FakeSimulator.built == 1 and server.health()["sessions"] == 1
    server.close_session(held)
