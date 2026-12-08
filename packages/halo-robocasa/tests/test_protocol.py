"""Arrays and frames cross the wire bit for bit, and the committed wire fixtures are what the server writes today."""

import json
from pathlib import Path

import numpy as np
import pytest
from halo_robocasa.backend import ROBOCASA_SERVER
from halo_simulator_server.protocol import (
    ProtocolError,
    decode_array,
    decode_frame,
    encode_array,
    encode_frame,
    parse_episode_request,
    parse_session_request,
)
from write_wire_fixtures import FIXTURE_DIR, build_fixtures


@pytest.mark.parametrize("dtype", ["float64", "float32", "uint8"])
def test_arrays_round_trip_exactly(dtype):
    array = (np.random.default_rng(0).normal(size=(3, 7)) * 100).astype(dtype)
    restored = decode_array(json.loads(json.dumps(encode_array(array))), field="x")
    assert restored.dtype == array.dtype
    np.testing.assert_array_equal(restored, array)


def test_array_payloads_are_checked():
    payload = encode_array(np.zeros((2, 3)))
    with pytest.raises(ProtocolError, match="do not fill shape"):
        decode_array({**payload, "shape": [2, 4]}, field="x")
    with pytest.raises(ProtocolError, match="dtype"):
        decode_array({**payload, "dtype": "int64"}, field="x")
    with pytest.raises(ProtocolError, match="arrays cross the wire"):
        encode_array(np.zeros(2, dtype=np.int64))


def test_frames_round_trip_losslessly():
    frame = np.random.default_rng(1).integers(0, 256, size=(9, 13, 3), dtype=np.uint8)
    np.testing.assert_array_equal(decode_frame(encode_frame(frame)), frame)


def test_episode_request_defaults_and_simulator_key():
    request = parse_episode_request(
        {
            "episode_id": "e",
            "task": "CloseFridge",
            "scene_split": "target",
            "seed": 1,
            "horizon": 9,
            "cameras": ["a"],
            "image_height": 4,
            "image_width": 4,
        },
        ROBOCASA_SERVER,
    )
    assert request.state_keys[0] == "robot0_base_pos" and request.scene is None and not request.record_video
    assert request.simulator_key == ("CloseFridge", "target", ("a",), 4, 4)


def test_initial_state_needs_its_scene_and_is_float64():
    body = {
        "episode_id": "e",
        "task": "CloseFridge",
        "scene_split": "target",
        "seed": 1,
        "horizon": 9,
        "cameras": ["a"],
        "image_height": 4,
        "image_width": 4,
        "initial_state": encode_array(np.arange(5, dtype=np.float64)),
    }
    with pytest.raises(ProtocolError, match="needs the scene"):
        parse_episode_request(body, ROBOCASA_SERVER)
    parsed = parse_episode_request({**body, "scene": {"layout_id": 1}}, ROBOCASA_SERVER)
    np.testing.assert_array_equal(parsed.initial_state, np.arange(5, dtype=np.float64))
    with pytest.raises(ProtocolError, match="1-D float64"):
        parse_episode_request({**body, "scene": {}, "initial_state": encode_array(np.zeros((2, 2)))}, ROBOCASA_SERVER)


def _episode_body(**overrides):
    body = {
        "episode_id": "e",
        "task": "CloseFridge",
        "scene_split": "target",
        "seed": 1,
        "horizon": 9,
        "cameras": ["a"],
        "image_height": 4,
        "image_width": 4,
    }
    return {**body, **overrides}


def test_a_session_request_names_its_session():
    session_id, request = parse_session_request({**_episode_body(), "session_id": "s-1"}, ROBOCASA_SERVER)
    assert session_id == "s-1" and request == parse_episode_request(_episode_body(), ROBOCASA_SERVER)
    with pytest.raises(ProtocolError, match="missing 'session_id'"):
        parse_session_request(_episode_body(), ROBOCASA_SERVER)


@pytest.mark.parametrize("session_id", ["", "a/b", "s?1", "x" * 65])
def test_a_session_id_is_a_plain_path_segment(session_id):
    with pytest.raises(ProtocolError, match="session_id"):
        parse_session_request({**_episode_body(), "session_id": session_id}, ROBOCASA_SERVER)


@pytest.mark.parametrize("episode_id", ["../escaped", "/tmp/absolute", ".hidden", ""])
def test_a_recorded_video_is_named_by_a_plain_episode_id(episode_id):
    """The video file is named after the episode id, so with record_video an id cannot leave the video directory."""
    with pytest.raises(ProtocolError, match="plain file name"):
        parse_episode_request(_episode_body(episode_id=episode_id, record_video=True), ROBOCASA_SERVER)
    assert parse_episode_request(_episode_body(episode_id=episode_id), ROBOCASA_SERVER).episode_id == episode_id


def test_a_seed_is_null_only_beside_a_scene():
    """A recorded demonstration has a scene and no seed, as Halo's EpisodeSpec allows."""
    assert parse_episode_request(_episode_body(seed=None, scene={"layout_id": 1}), ROBOCASA_SERVER).seed is None
    with pytest.raises(ProtocolError, match="a drawn scene needs its seed"):
        parse_episode_request(_episode_body(seed=None), ROBOCASA_SERVER)
    without_seed = {k: v for k, v in _episode_body().items() if k != "seed"}
    with pytest.raises(ProtocolError, match="missing 'seed'"):
        parse_episode_request(without_seed, ROBOCASA_SERVER)


def test_committed_wire_fixtures_match_the_server():
    """Fails when the protocol changes without regenerating the fixtures Halo's client tests read; run
    ``python tests/write_wire_fixtures.py`` to rewrite them."""
    expected = build_fixtures()
    on_disk = {path.stem: json.loads(path.read_text()) for path in Path(FIXTURE_DIR).glob("*.json")}
    assert sorted(on_disk) == sorted(expected)
    for name, payload in expected.items():
        assert on_disk[name] == payload, name
