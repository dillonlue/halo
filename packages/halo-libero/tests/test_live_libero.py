"""LIBERO itself behind the server: the release it reports, reproducible seeded starts, a digest that covers the
fixture poses a reset draws and not the cameras, a snapshot that gives back its observation and continues bit for bit
on another simulator, concurrent sessions in one server, a failed build that leaves other simulators' frames alone,
bounded resets, frame orientation, and libero_spatial task 5's bowl under the pinned MuJoCo. Needs a LIBERO checkout
at the commit the docs name, ``LIBERO_CONFIG_PATH`` and a renderer (``MUJOCO_GL=egl``); run with ``pytest -m live``."""

import gc
import http.client
import json
import os
import threading
import tomllib
from pathlib import Path

import halo_libero
import halo_simulator_server
import numpy as np
import pytest
import robosuite.macros
from halo_libero import libero_simulator
from halo_libero.backend import DEFAULT_STATE_KEYS, LIBERO_SERVER
from halo_libero.libero_simulator import LiberoSimulator, build_libero_release, localize_model_xml
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError, decode_frame
from halo_simulator_server.render_device import (
    SOFTWARE,
    MjSimRenderProbe,
    configure_render_device,
    get_cuda_bus_ids,
    verify_render_path,
)
from halo_simulator_server.server import SimulatorServer, build_http_server, state_digest
from halo_simulator_server.simulation import source_digest
from libero.libero import benchmark, get_libero_path
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim
from robosuite.utils.errors import RandomizationError

pytestmark = pytest.mark.live

CAMERAS = ("agentview", "robot0_eye_in_hand")
SPATIAL = benchmark.get_benchmark("libero_spatial")().get_task_names()


@pytest.fixture(scope="module", autouse=True)
def render_device():
    """Picks the EGL device before this module's first render context, as a server does before its ready line."""
    return configure_render_device()


def test_the_render_device_is_the_gpu_cuda_shows_and_passes_the_render_check(render_device):
    """On a GPU node, the EGL device on CUDA's first GPU whatever its EGL index; on a CPU node, the software renderer.
    Then the two-context, two-thread render check of this robosuite."""
    cuda = get_cuda_bus_ids()
    assert render_device == (cuda[0] if cuda else SOFTWARE)
    verify_render_path(lambda: MjSimRenderProbe(MjSim, MjRenderContextOffscreen), render_device)


def request(task=SPATIAL[0], seed=3, suite="libero_spatial", size=64, **overrides):
    fields = {
        "episode_id": "live",
        "task": task,
        "scene_split": suite,
        "seed": seed,
        "horizon": 300,
        "cameras": CAMERAS,
        "image_height": size,
        "image_width": size,
        "scene": None,
        "state_keys": DEFAULT_STATE_KEYS,
        "record_video": False,
    }
    return EpisodeRequest(**{**fields, **overrides})


@pytest.fixture(scope="module")
def simulator():
    simulator = LiberoSimulator(request(), None)
    yield simulator
    simulator.close()


def test_the_release_names_the_pinned_simulator_its_data_and_the_suite_horizons():
    pins = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["dependencies"]
    release = build_libero_release()
    identity = release.identity
    assert (
        f"mujoco=={identity['mujoco']['version']}" in pins and f"robosuite=={identity['robosuite']['version']}" in pins
    )
    assert identity["halo-libero"] == {"source_sha256": source_digest(Path(halo_libero.__file__).parent)}
    assert identity["halo-simulator-server"] == {
        "source_sha256": source_digest(Path(halo_simulator_server.__file__).parent)
    }
    for entry in ("libero-bddl-files", "libero-init-states", "libero-assets"):
        assert len(identity[entry]["sha256"]) == 64
    assert len(release.native_horizons) == 130
    assert release.native_horizons[SPATIAL[0]] == 220
    assert release.native_horizons[benchmark.get_benchmark("libero_10")().get_task_names()[0]] == 520
    tasks = benchmark.get_benchmark("libero_90")().get_task_names()
    assert len(tasks) == 90 and {release.native_horizons[task] for task in tasks} == {400}


def test_a_reserved_libero90_task_replays_its_start_after_another_seed():
    task = "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug"
    episode = request(task=task, suite="libero_90", horizon=400, seed=4)
    simulator = LiberoSimulator(episode, None)
    try:
        start = simulator.start(episode)
        assert (start.scene["suite"], start.scene["task_id"], start.scene["init_state_id"]) == ("libero_90", 34, 4)
        assert simulator.step(np.zeros(7)).observation["step_index"] == 1
        other = simulator.start(request(task=task, suite="libero_90", horizon=400, seed=0))
        assert state_digest(other.initial_state) != state_digest(start.initial_state)
        repeated = simulator.start(episode)
        assert state_digest(repeated.initial_state) == state_digest(start.initial_state)
        assert repeated.observation == start.observation and repeated.scene == start.scene
    finally:
        simulator.close()


def test_a_seeded_start_reproduces_in_a_reused_and_a_fresh_simulator(simulator):
    first = simulator.start(request())
    settled = state_digest(simulator.snapshot())
    again = simulator.start(request())
    fresh = LiberoSimulator(request(), None)
    try:
        other = fresh.start(request())
    finally:
        fresh.close()
    digests = {state_digest(s.initial_state) for s in (first, again, other)}
    assert len(digests) == 1 and first.observation == again.observation == other.observation
    assert state_digest(simulator.start(request(seed=4)).initial_state) not in digests
    assert first.scene == {
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state_id": 3,
        "settle_steps": 10,
        "settled_state_digest": settled,
    }
    assert state_digest(first.initial_state) != settled, "the start's digest is the state before the settle steps"
    assert first.observation["instruction"] == benchmark.get_benchmark("libero_spatial")().get_task(0).language
    assert (simulator.action_dim, simulator.action_parts, simulator.control_frequency_hz) == (
        7,
        ("OSC_POSE", "PandaGripper"),
        20.0,
    )


def test_the_start_digest_does_not_depend_on_the_cameras_or_image_size(simulator):
    pinned = state_digest(simulator.start(request()).initial_state)
    other = LiberoSimulator(request(cameras=("frontview",), size=32), None)
    try:
        assert state_digest(other.start(request(cameras=("frontview",), size=32)).initial_state) == pinned
    finally:
        other.close()


def test_the_start_digest_covers_the_fixture_poses_libero_s_own_state_leaves_out(simulator):
    """A reset moves libero_spatial's cabinet through the model, where no init state or flat state reaches: a reset
    that put it 1 cm elsewhere starts from the same init state under another digest."""
    pinned = state_digest(simulator.start(request()).initial_state)
    moved = LiberoSimulator(request(), None)
    try:
        reset = moved.env.env.reset
        cabinet = moved._on_thread(moved.env.sim.model.body_name2id, "wooden_cabinet_1_main")

        def reset_elsewhere():
            observation = reset()
            moved.env.sim.model._model.body_pos[cabinet, 0] += 0.01
            return observation

        moved.env.env.reset = reset_elsewhere
        assert state_digest(moved.start(request()).initial_state) != pinned
    finally:
        moved.close()


def _actions() -> np.ndarray:
    """Random deltas, the gripper closing then opening, and the last three with exactly zero rotation: such a step
    keeps the controller's goal orientation from before."""
    actions = np.clip(np.random.default_rng(0).normal(scale=0.5, size=(10, 7)), -1, 1)
    actions[:, -1] = np.where(np.arange(10) < 4, 1.0, -1.0)
    actions[7:, 3:6] = 0.0
    return actions


def test_a_snapshot_continues_bit_for_bit_on_another_simulator(simulator):
    """The restore gives back the observation the step before the snapshot returned, sampled a substep before that
    step ended, not one read from the state the step ended in."""
    actions = _actions()
    simulator.start(request())
    for action in actions[:3]:
        parent = simulator.step(action).observation
    snapshot = simulator.snapshot()
    original = [simulator.step(action).observation for action in actions[3:]]
    other = LiberoSimulator(request(), None)
    try:
        other.start(request(seed=7))
        assert other.restore(snapshot, 3) == parent
        assert np.array_equal(other.snapshot(), snapshot)
        continued = [other.step(action).observation for action in actions[3:]]
        assert np.array_equal(other.snapshot(), simulator.snapshot())
        with pytest.raises(ProtocolError, match="float64"):
            other.restore(snapshot.astype(np.float32), 3)
    finally:
        other.close()
    assert continued == original


def test_a_snapshot_restores_only_into_a_session_that_observes_the_same_things(simulator):
    """frontview replaces agentview at the same size, so the vectors are as long, and only the layout tells them
    apart."""
    simulator.start(request())
    snapshot = simulator.snapshot()
    cameras = ("frontview", "robot0_eye_in_hand")
    other = LiberoSimulator(request(cameras=cameras), None)
    try:
        other.start(request(cameras=cameras))
        assert other.snapshot().shape == snapshot.shape
        with pytest.raises(ProtocolError, match="observes other cameras"):
            other.restore(snapshot, 0)
    finally:
        other.close()


def test_a_session_started_from_a_snapshot_continues_as_the_original(simulator):
    """Its environment was just reset, so its controller holds the reset's pose until told the state changed."""
    actions = _actions()
    started = simulator.start(request())
    for action in actions[:3]:
        parent = simulator.step(action).observation
    snapshot = simulator.snapshot()
    original = [simulator.step(action).observation for action in actions[3:]]
    other = LiberoSimulator(request(), None)
    try:
        resumed = other.start(request(seed=None, scene=started.scene, initial_state=snapshot))
        assert state_digest(resumed.initial_state) == state_digest(snapshot)
        continued = [resumed.observation] + [other.step(action).observation for action in actions[3:]]
    finally:
        other.close()
    # The new session counts its steps from 0; everything else must match, its first observation included.
    assert [{**o, "step_index": None} for o in continued] == [{**o, "step_index": None} for o in [parent, *original]]


def test_a_snapshot_starts_and_restores_no_session_of_another_task(simulator):
    """libero_spatial's tasks 0 and 1 share every body and observable, so only the snapshot's suite and task tell
    them apart; restored, task 0's state would run under task 1's instruction and goal check."""
    started = simulator.start(request())
    for action in _actions()[:4]:
        simulator.step(action)
    snapshot, parent = simulator.snapshot(), dict(simulator._raw_obs)
    other = LiberoSimulator(request(task=SPATIAL[1]), None)
    try:
        captured = "captured in libero_spatial task 0, not this session's libero_spatial task 1"
        with pytest.raises(ProtocolError, match=captured):
            other.start(request(task=SPATIAL[1], seed=None, scene=started.scene, initial_state=snapshot))
        other.start(request(task=SPATIAL[1]))
        assert other.snapshot().shape == snapshot.shape
        with pytest.raises(ProtocolError, match=captured):
            other.restore(snapshot, 4)
    finally:
        other.close()
    same = LiberoSimulator(request(), None)
    try:
        same.start(request(seed=7))
        same.restore(snapshot, 4)
        assert sorted(same._raw_obs) == sorted(parent)
        assert all(np.array_equal(same._raw_obs[key], parent[key]) for key in parent), "a raw observation differs"
    finally:
        same.close()


def test_a_restored_lit_burner_is_drawn_lit():
    """LIBERO draws a stove's burner from the knob's position only when it checks the goal and post-processes."""
    task = benchmark.get_benchmark("libero_goal")().get_task_names().index("turn_on_the_stove")
    goal_request = request(task="turn_on_the_stove", suite="libero_goal", seed=0)
    lit, dark = LiberoSimulator(goal_request, None), LiberoSimulator(goal_request, None)
    try:
        lit.start(goal_request)

        def light_the_burner():
            model, data = lit.env.sim.model, lit.env.sim.data
            data.qpos[model.get_joint_qpos_addr("flat_stove_1_button")] = 1.0
            lit.env.sim.forward()
            lit.env.check_success()
            lit.env._post_process()

        lit._on_thread(light_the_burner)
        snapshot = lit.snapshot()
        burner = lit.env.sim.model.site_name2id("flat_stove_1_burner")
        assert lit.env.sim.model.site_rgba[burner][3] > 0, f"task {task}: the knob did not light the burner"
        original = lit.step(np.zeros(7)).observation
        dark.start(goal_request)
        dark.restore(snapshot, 0)
        assert dark.env.sim.model.site_rgba[burner][3] > 0
        assert dark.step(np.zeros(7)).observation == original
    finally:
        lit.close()
        dark.close()


def _http(port: int, method: str, path: str, body=None) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    connection.request(method, path, body=None if body is None else json.dumps(body))
    payload = json.loads(connection.getresponse().read())
    connection.close()
    return payload


def test_two_starts_of_one_task_and_init_state_settle_to_one_digest_reported_beside_the_pin():
    """On one host the settle steps are deterministic: every session of a task and init state, on a reused simulator
    or a fresh server's, reports the same settled digest in its scene, beside the pre-settle pin it reports as
    initial_state_digest."""
    body = {
        "episode_id": "live",
        "task": SPATIAL[0],
        "scene_split": "libero_spatial",
        "seed": 3,
        "horizon": 300,
        "cameras": list(CAMERAS),
        "image_height": 64,
        "image_width": 64,
        "scene": None,
        "state_keys": list(DEFAULT_STATE_KEYS),
    }
    release, sessions = build_libero_release(), []
    for _ in range(2):
        server = SimulatorServer(lambda r: LiberoSimulator(r, None), release, backend=LIBERO_SERVER, max_sessions=1)
        try:
            for session_id in ("first", "again"):
                sessions.append(server.create_session({**body, "session_id": session_id}))
                server.close_session(session_id)
        finally:
            server.shutdown()
    pins = {(session["initial_state_digest"], session["scene"]["settled_state_digest"]) for session in sessions}
    assert len(pins) == 1, pins
    ((pin, settled),) = pins
    assert pin != settled and sessions[0]["scene"]["init_state_id"] == 3


def test_concurrent_sessions_over_http_step_as_one_thread_does(simulator):
    """The HTTP server answers each request on a thread of its own, which ends with the request. robosuite 1.4 binds
    the EGL context to the thread that built the simulator and renders wrong frames, with no error, on any other; and
    building one simulator draws from the global generator another's seeded reset reads."""
    actions = [[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 3

    def reference(seed):
        started = simulator.start(request(seed=seed))
        steps = [simulator.step(np.asarray(action)).observation for action in actions]
        return state_digest(started.initial_state), started.observation, steps

    server = SimulatorServer(
        lambda r: LiberoSimulator(r, None), build_libero_release(), backend=LIBERO_SERVER, max_sessions=2
    )
    http_server = build_http_server(server, "127.0.0.1", 0)
    port = http_server.server_address[1]
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    body = {
        "episode_id": "live",
        "task": SPATIAL[0],
        "scene_split": "libero_spatial",
        "horizon": 300,
        "cameras": list(CAMERAS),
        "image_height": 64,
        "image_width": 64,
        "scene": None,
        "state_keys": list(DEFAULT_STATE_KEYS),
    }
    served = {}

    def run(seed):
        session = _http(port, "POST", "/v1/sessions", {**body, "seed": seed, "session_id": f"s{seed}"})
        steps = [
            _http(port, "POST", f"/v1/sessions/s{seed}/step", {"request_id": f"r{i}", "actions": [action]})
            for i, action in enumerate(actions)
        ]
        _http(port, "DELETE", f"/v1/sessions/s{seed}")
        observations = [step["results"][0]["observation"] for step in steps]
        served[seed] = (session["initial_state_digest"], session["observation"], observations)

    try:
        threads = [threading.Thread(target=run, args=(seed,)) for seed in (3, 4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        http_server.shutdown()
        http_server.server_close()
        server.shutdown()
    assert served == {seed: reference(seed) for seed in (3, 4)}


def test_building_and_resetting_hold_the_global_generator_lock(monkeypatch):
    """A seed pins a reset's placements only while no other simulator draws from numpy's global generator."""
    held = []
    build = libero_simulator.OffScreenRenderEnv

    def recording_build(**kwargs):
        held.append(("build", libero_simulator._GLOBAL_RNG_LOCK.locked()))
        env = build(**kwargs)
        reset = env.env.reset

        def recording_reset():
            held.append(("reset", libero_simulator._GLOBAL_RNG_LOCK.locked()))
            return reset()

        env.env.reset = recording_reset
        return env

    monkeypatch.setattr(libero_simulator, "OffScreenRenderEnv", recording_build)
    built = LiberoSimulator(request(), None)
    try:
        built.start(request())
    finally:
        built.close()
    assert held == [("build", True), ("reset", True)]


def test_a_failed_build_leaves_another_simulator_s_frames_as_they_were(simulator):
    """The bad camera fails the build after robosuite made and rendered with its EGL context. Collected on another
    simulator's thread, that context would delete GL objects in and release the context the thread renders with."""
    action = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    simulator.start(request())
    reference = [simulator.step(action).observation for _ in range(2)]
    simulator.start(request())
    gc.disable()
    try:
        with pytest.raises(ValueError, match="bogus_image"):
            LiberoSimulator(request(cameras=("bogus",)), None)
        simulator._on_thread(gc.collect)
        assert [simulator.step(action).observation for _ in range(2)] == reference
    finally:
        gc.enable()


def test_a_reset_retries_only_a_placement_error_and_a_bounded_number_of_times(monkeypatch):
    """LIBERO's own reset retries until one succeeds and swallows every other error, under the server's lock."""
    bounded = LiberoSimulator(request(), None)
    calls = []

    def failing(error):
        def reset():
            calls.append(error)
            raise error

        return reset

    try:
        monkeypatch.setattr(bounded.env.env, "reset", failing(RandomizationError("Cannot place all objects ):")))
        attempts = libero_simulator._RESET_ATTEMPTS
        with pytest.raises(RuntimeError, match=f"could not place the task's objects in {attempts} resets"):
            bounded.start(request())
        assert len(calls) == attempts
        calls.clear()
        monkeypatch.setattr(bounded.env.env, "reset", failing(OSError("the scene's mesh is unreadable")))
        with pytest.raises(OSError, match="unreadable"):
            bounded.start(request())
        assert len(calls) == 1 and not libero_simulator._GLOBAL_RNG_LOCK.locked()
    finally:
        bounded.close()


def test_frames_are_the_raw_render_flipped_top_down(simulator, monkeypatch):
    started = simulator.start(request())
    raw = simulator._raw_obs["agentview_image"]
    np.testing.assert_array_equal(decode_frame(started.observation["frames"]["agentview"]), raw[::-1])
    monkeypatch.setattr(robosuite.macros, "IMAGE_CONVENTION", "opencv")
    with pytest.raises(RuntimeError, match="'opencv' image convention"):
        LiberoSimulator(request(), None)


def test_the_spatial_bowl_on_the_ramekin_stays_on_it_under_the_pinned_mujoco():
    """MuJoCo 3.4 and later settle this bowl on the ramekin's rim, 37 mm off its center, in the ten settle steps."""
    bowl_task = LiberoSimulator(request(task=SPATIAL[5], seed=0), None)
    try:
        bowl_task.start(request(task=SPATIAL[5], seed=0))
        objects = bowl_task.privileged()["objects"]
    finally:
        bowl_task.close()
    offset = np.subtract(objects["akita_black_bowl_1_pos"], objects["glazed_rim_porcelain_ramekin_1_pos"])
    assert np.hypot(*offset[:2]) < 0.025 and offset[2] < 0.04, offset


def test_a_recorded_model_file_names_this_environment_s_assets():
    recorded = (
        '<mujoco><asset><mesh name="soup" file="/Users/someone/libero-dev/chiliocosm/assets/soup/visual.msh"/>'
        '<texture name="floor" file="/home/someone/robosuite-master/robosuite/models/assets/textures/floor.png"/>'
        "</asset><worldbody><camera name='agentview' pos='0 0 1'/></worldbody></mujoco>"
    )
    localized = localize_model_xml(recorded)
    assert f'file="{Path(get_libero_path("assets"))}/soup/visual.msh"' in localized
    assert f'file="{Path(robosuite.macros.__file__).parent}/models/assets/textures/floor.png"' in localized


def test_a_recorded_demonstration_replays_to_its_success():
    """``HALO_LIBERO_REPLAY_BUNDLE`` names a replay bundle (scripts/robocasa/replay_demonstration.py) of a LIBERO
    demonstration; its recorded actions, from its first recorded state, must reach the task's success."""
    path = os.environ.get("HALO_LIBERO_REPLAY_BUNDLE")
    if not path:
        pytest.skip("HALO_LIBERO_REPLAY_BUNDLE names no LIBERO demonstration to replay")
    with np.load(path) as bundle:
        task, suite = str(bundle["task"]), str(bundle["scene_split"])
        states, actions, model_xml = bundle["states"], bundle["actions"], str(bundle["model_xml"])
    replayer = LiberoSimulator(request(task=task, suite=suite, seed=0), None)
    try:
        report = replayer.replay(model_xml, {}, states, actions, 0.01)
    finally:
        replayer.close()
    assert report["final_state_success"] and report["first_success_step"] is not None, report["first_success_step"]
    assert [step["step"] for step in report["step_log"]] == list(range(len(actions)))
