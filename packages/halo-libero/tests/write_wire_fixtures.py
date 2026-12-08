"""Write the LIBERO wire fixtures Halo's client tests decode: the fake LIBERO simulator's answers to each route."""

import json
from pathlib import Path

from fake_simulator import FAKE_TASKS, FakeLiberoSimulator, build_fake_release
from halo_libero.backend import LIBERO_SERVER
from halo_simulator_server.server import SimulatorServer

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "wire"


def build_fixtures() -> dict[str, dict]:
    server = SimulatorServer(lambda request: FakeLiberoSimulator(request), build_fake_release(), backend=LIBERO_SERVER)
    episode = {
        "session_id": "fixture-session",
        "episode_id": "fixture-episode",
        "task": FAKE_TASKS["libero_object"][0],
        "scene_split": "libero_object",
        "seed": 2,
        "horizon": 4,
        "cameras": ["agentview", "robot0_eye_in_hand"],
        "image_height": 2,
        "image_width": 3,
        "scene": None,
        "state_keys": list(LIBERO_SERVER.default_state_keys),
    }
    fixtures = {"session_request": episode, "session_response": server.create_session(episode)}
    step = {"request_id": "fixture-step-1", "actions": [[0.25] * 7, [-0.5] * 6 + [1.0]], "policy_version": 2}
    fixtures["step_request"] = step
    fixtures["step_response"] = server.step("fixture-session", step)
    fixtures["state_response"] = server.snapshot("fixture-session")
    # Python's version is the interpreter's own; the fixture pins the rest.
    fixtures["server_identity"] = {key: value for key, value in server.server_info().items() if key != "python"}
    return fixtures


def main() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for name, payload in build_fixtures().items():
        (FIXTURE_DIR / f"{name}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
