"""Write the wire fixtures Halo's client tests decode: the answers of a deterministic fake simulator to each route."""

import json
from pathlib import Path

import numpy as np
from fake_simulator import FakeSimulator
from halo_robocasa.protocol import PROTOCOL_VERSION, SERVER_NAME, encode_array
from halo_robocasa.server import SimulatorServer

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "wire"


def build_fixtures() -> dict[str, dict]:
    server = SimulatorServer(lambda request: FakeSimulator(request), max_sessions=1)
    episode = {
        "session_id": "fixture-session",
        "episode_id": "fixture-episode",
        "task": "CloseFridge",
        "scene_split": "pretrain",
        "seed": 5,
        "horizon": 4,
        "cameras": ["robot0_agentview_left", "robot0_eye_in_hand"],
        "image_height": 2,
        "image_width": 3,
        "scene": None,
        "state_keys": ["robot0_base_pos", "robot0_gripper_qpos"],
    }
    session = server.create_session(episode)
    session_id = session["session_id"]
    fixtures = {"session_request": episode}
    step = {"request_id": "fixture-step-1", "actions": [[0.25] * 12, [-0.5] * 12], "policy_version": 2}
    fixtures["step_request"] = step
    fixtures["step_response"] = server.step(session_id, step)
    fixtures["state_response"] = server.snapshot(session_id)
    fixtures["success_response"] = server.step(
        session_id, {"request_id": "fixture-step-2", "actions": [[0.0] * 12] * 3, "policy_version": 2}
    )
    fixtures["session_response"] = session
    fixtures["server_identity"] = {"name": SERVER_NAME, "protocol_version": PROTOCOL_VERSION}
    fixtures["replay_request_arrays"] = {
        "states": encode_array(np.arange(6, dtype=np.float64).reshape(2, 3)),
        "actions": encode_array(np.full((1, 12), 0.5)),
    }
    return fixtures


def main() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for name, payload in build_fixtures().items():
        (FIXTURE_DIR / f"{name}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
