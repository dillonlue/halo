"""The LIBERO server's protocol entries and episode rules, with the fake simulator: the committed wire fixtures are
what the server writes today, a seed names one recorded init state, and a scene only travels with its state."""

import json
from pathlib import Path

import numpy as np
import pytest
from fake_simulator import FAKE_TASKS, FakeLiberoSimulator, build_fake_release
from halo_libero.backend import LIBERO_SERVER, LIBERO_SUITES, SUITE_HORIZONS
from halo_libero.episodes import SETTLE_STEPS, resolve_init_state_id
from halo_simulator_server.protocol import ProtocolError, encode_array, parse_episode_request
from halo_simulator_server.server import SimulatorServer
from write_wire_fixtures import FIXTURE_DIR, build_fixtures


def _body(**overrides):
    body = {
        "episode_id": "e",
        "task": FAKE_TASKS["libero_spatial"][0],
        "scene_split": "libero_spatial",
        "seed": 1,
        "horizon": 9,
        "cameras": ["agentview"],
        "image_height": 4,
        "image_width": 4,
    }
    return {**body, **overrides}


def test_committed_wire_fixtures_match_the_server():
    """Fails when the protocol or the fake changes without regenerating the fixtures Halo's client tests read; run
    ``python tests/write_wire_fixtures.py`` to rewrite them."""
    expected = build_fixtures()
    on_disk = {path.stem: json.loads(path.read_text()) for path in Path(FIXTURE_DIR).glob("*.json")}
    assert sorted(on_disk) == sorted(expected)
    for name, payload in expected.items():
        assert on_disk[name] == payload, name
    assert expected["server_identity"]["name"] == "halo-libero"


def test_a_request_names_a_suite_and_defaults_to_libero_proprio():
    request = parse_episode_request(_body(), LIBERO_SERVER)
    assert request.state_keys == ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")
    with pytest.raises(ProtocolError, match="is not one of \\['libero_spatial', 'libero_object'"):
        parse_episode_request(_body(scene_split="target"), LIBERO_SERVER)
    assert set(SUITE_HORIZONS) == set(LIBERO_SUITES)


def test_a_seed_indexes_one_recorded_init_state():
    assert resolve_init_state_id(parse_episode_request(_body(seed=49), LIBERO_SERVER), 50) == 49
    for seed in (-1, 50):
        with pytest.raises(ProtocolError, match="has 50 recorded init states, so a seed is 0 to 49"):
            resolve_init_state_id(parse_episode_request(_body(seed=seed), LIBERO_SERVER), 50)


def test_a_scene_travels_only_with_the_state_it_was_captured_with():
    seeded_scene = parse_episode_request(_body(scene={"init_state_id": 1}), LIBERO_SERVER)
    with pytest.raises(ProtocolError, match="a scene travels only beside the initial_state"):
        resolve_init_state_id(seeded_scene, 50)
    captured = parse_episode_request(
        _body(seed=None, scene={"init_state_id": 1}, initial_state=encode_array(np.arange(3.0))), LIBERO_SERVER
    )
    assert resolve_init_state_id(captured, 50) is None


def test_a_seeded_start_reports_its_scene_and_a_captured_one_its_state():
    server = SimulatorServer(lambda r: FakeLiberoSimulator(r), build_fake_release(), backend=LIBERO_SERVER)
    first = server.create_session({**_body(seed=2), "session_id": "a"})
    state = server.snapshot("a")
    assert first["scene"] == {
        "suite": "libero_spatial",
        "task_id": 0,
        "init_state_id": 2,
        "settle_steps": SETTLE_STEPS,
        "settled_state_digest": state["digest"],
    }
    # The pin is taken before the settle steps, and also covers the seed and the settle plan.
    assert first["initial_state_digest"] != state["digest"]
    server.close_session("a")
    captured = server.create_session(
        {**_body(seed=None, scene=first["scene"], initial_state=state["state"]), "session_id": "b"}
    )
    assert captured["initial_state_digest"] == state["digest"]
    assert captured["observation"] == first["observation"]


def test_a_snapshot_starts_only_in_a_session_of_its_own_suite_and_task():
    server = SimulatorServer(lambda r: FakeLiberoSimulator(r), build_fake_release(), backend=LIBERO_SERVER)
    first = server.create_session({**_body(seed=2), "session_id": "a"})
    state = server.snapshot("a")["state"]
    server.close_session("a")
    elsewhere = {
        "another-task": {"task": FAKE_TASKS["libero_spatial"][1]},
        "another-suite": {"task": FAKE_TASKS["libero_object"][0], "scene_split": "libero_object"},
    }
    for name, fields in elsewhere.items():
        body = {**_body(seed=None, scene=first["scene"], initial_state=state, **fields), "session_id": name}
        with pytest.raises(ProtocolError, match="the snapshot was captured in libero_spatial task 0, not this"):
            server.create_session(body)
    assert server.health()["sessions"] == 0
