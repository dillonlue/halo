"""RoboCasa's entries in the shared protocol: a request without state keys gets PandaOmron's 16-D state, a split
names RoboCasa's scenes, and the committed wire fixtures are what the server writes today."""

import json
from pathlib import Path

import pytest
from halo_robocasa.backend import ROBOCASA_SERVER
from halo_simulator_server.protocol import ProtocolError, parse_episode_request
from write_wire_fixtures import FIXTURE_DIR, build_fixtures


def test_a_request_defaults_to_the_panda_omron_state_and_names_a_robocasa_split():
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
    request = parse_episode_request(body, ROBOCASA_SERVER)
    assert request.state_keys == ROBOCASA_SERVER.default_state_keys and request.state_keys[0] == "robot0_base_pos"
    with pytest.raises(ProtocolError, match="is not one of \\['pretrain', 'target', 'all'\\]"):
        parse_episode_request({**body, "scene_split": "libero_spatial"}, ROBOCASA_SERVER)
    assert ROBOCASA_SERVER.serves_replay


def test_committed_wire_fixtures_match_the_server():
    """Fails when the protocol changes without regenerating the fixtures Halo's client tests read; run
    ``python tests/write_wire_fixtures.py`` to rewrite them."""
    expected = build_fixtures()
    on_disk = {path.stem: json.loads(path.read_text()) for path in Path(FIXTURE_DIR).glob("*.json")}
    assert sorted(on_disk) == sorted(expected)
    for name, payload in expected.items():
        assert on_disk[name] == payload, name
