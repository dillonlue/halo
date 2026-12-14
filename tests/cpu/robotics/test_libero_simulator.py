"""Native LIBERO through Halo's client and worker pool, against the fake halo-libero server in processes of its own:
its wire fixtures decode, the backend descriptor matches the server package, a pool refuses the other backend's
server, a seed names one recorded init state, and a snapshot starts the same state on another worker. The session
lifecycle every backend shares runs for LIBERO in ``test_simulation_client.py``."""

import asyncio
import hashlib
import json

import numpy as np
import pytest

from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import (
    LIBERO_ACTION_PARTS,
    LIBERO_ACTION_SPEC,
    LIBERO_BACKEND,
    LIBERO_CAMERAS,
    LIBERO_GRIPPER_INDEX,
    LIBERO_SCENE_IDS,
    LIBERO_SETTLED_GRIPPER_COMMAND,
    LIBERO_STATE_KEYS,
    LIBERO_STATE_LAYOUT,
)
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.simulation.backend import SimulatorActionSpace, verify_action_space
from halo.robotics.simulation.client import (
    SIMULATOR_PROTOCOL_VERSION,
    SimulatorError,
    decode_wire_array,
    decode_wire_observation,
)
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE, ROBOCASA_FAKE


def _fixture(name: str) -> dict:
    return json.loads((LIBERO_FAKE.wire_fixtures / f"{name}.json").read_text())


async def _play_to_end(client, session):
    """Steps until the episode ends; returns every step and the termination."""
    steps, request = [], 0
    while True:
        request += 1
        actions = np.full((2, LIBERO_ACTION_SPEC.dim), 0.1)
        batch = await client.step(session, actions, request_id=f"{session.session_id}-{request}", policy_version=1)
        steps.extend(batch.steps)
        if batch.done:
            return steps, batch.termination


def test_libero_wire_fixtures_decode_into_records(tmp_path):
    identity = _fixture("server_identity")
    assert (identity["name"], identity["protocol_version"]) == (LIBERO_BACKEND.server_name, SIMULATOR_PROTOCOL_VERSION)
    images = ImageStore(tmp_path)
    session = _fixture("session_response")
    observation = decode_wire_observation(session["observation"], LIBERO_CAMERAS, images)
    assert set(observation.state) == set(LIBERO_STATE_KEYS)
    assert [(key, len(observation.state[key])) for key in LIBERO_STATE_KEYS] == list(LIBERO_STATE_LAYOUT)
    assert all(images.get(ref).shape == (2, 3, 3) for ref in observation.images)
    assert set(LIBERO_SCENE_IDS) <= set(session["scene"]) and session["scene"]["settle_steps"] == 10
    # The start's digest is taken before the settle steps; the settled state is reported apart.
    assert session["initial_state_digest"] != session["scene"]["settled_state_digest"]
    action = session["action"]
    live = SimulatorActionSpace(
        action["dim"],
        tuple(action["low"]),
        tuple(action["high"]),
        tuple(action["parts"]),
        action["control_frequency_hz"],
    )
    verify_action_space(LIBERO_BACKEND, live)
    with pytest.raises(RuntimeError, match="executes actions as"):
        verify_action_space(ROBOCASA_BACKEND, live)
    step = _fixture("step_response")
    assert [r["step_index"] for r in step["results"]] == [0, 1]
    assert decode_wire_observation(step["results"][1]["observation"], LIBERO_CAMERAS, images).step_index == 2
    snapshot = _fixture("state_response")
    state = decode_wire_array(snapshot["state"])
    assert hashlib.sha256(state.astype("<f8").tobytes()).hexdigest() == snapshot["digest"]


def test_the_backend_matches_the_server_package():
    assert LIBERO_FAKE.source_constant("halo_libero/backend.py", "DEFAULT_STATE_KEYS") == LIBERO_STATE_KEYS
    assert (
        tuple(LIBERO_FAKE.source_constant("halo_libero/backend.py", "SUITE_HORIZONS")) == LIBERO_BACKEND.scene_splits
    )
    assert LIBERO_FAKE.source_constant("halo_libero/libero_simulator.py", "_EXPECTED_PARTS") == LIBERO_ACTION_PARTS
    settle_action = LIBERO_FAKE.source_constant("halo_libero/episodes.py", "SETTLE_ACTION")
    assert settle_action[LIBERO_GRIPPER_INDEX] == LIBERO_SETTLED_GRIPPER_COMMAND
    arm = LIBERO_ACTION_SPEC.components[:2]
    scales = tuple(component.scale for component in arm for _ in range(component.stop - component.start))
    assert LIBERO_FAKE.source_constant("halo_libero/libero_simulator.py", "_EXPECTED_OUTPUT_MAX") == scales


def test_a_pool_refuses_a_server_of_the_other_backend(tmp_path):
    async def start(backend, url):
        async with SimulatorWorkerPool(ImageStore(tmp_path), backend=backend, endpoints=[url]) as pool:
            return pool.require_server_info()["name"]

    with LIBERO_FAKE.running() as libero, ROBOCASA_FAKE.running() as robocasa:
        assert asyncio.run(start(LIBERO_BACKEND, libero)) == "halo-libero"
        with pytest.raises(RuntimeError, match="is 'halo-robocasa'.*needs 'halo-libero'"):
            asyncio.run(start(LIBERO_BACKEND, robocasa))
        with pytest.raises(RuntimeError, match="is 'halo-libero'.*needs 'halo-robocasa'"):
            asyncio.run(start(ROBOCASA_BACKEND, libero))


def test_a_started_episode_names_its_scene_by_the_backends_scene_ids(tmp_path):
    async def run():
        async with LIBERO.pool(tmp_path, launch=LIBERO_FAKE.launch()) as pool:

            async def play(client, session):
                assert {key: session.scene[key] for key in LIBERO_SCENE_IDS} == {
                    "suite": "libero_object",
                    "task_id": 0,
                    "init_state_id": 1,
                }
                assert set(session.observation.state) == set(LIBERO_STATE_KEYS)
                return await _play_to_end(client, session)

            result = await pool.run_episode(LIBERO.episode(seed=1), play)
            return result, await pool._workers[0].client.health()

    (steps, termination), health = asyncio.run(run())
    assert termination.reason == "success" and [s.step_index for s in steps] == [0, 1, 2]
    assert health["sessions"] == 0


def test_a_seed_outside_the_init_states_and_a_scene_without_its_state_are_refused(tmp_path):
    async def run():
        async with LIBERO.pool(tmp_path, launch=LIBERO_FAKE.launch()) as pool:
            for spec, match in (
                (LIBERO.episode(seed=8), "has 8 recorded init states"),
                (LIBERO.episode(scene={"init_state_id": 1}), "a scene travels only beside the initial_state"),
                (LIBERO.episode(scene_split="pretrain"), "is not one of \\['libero_spatial'"),
            ):
                with pytest.raises(SimulatorError, match=match):
                    await pool.run_episode(spec, _play_to_end)
            return await pool._workers[0].client.health()

    assert asyncio.run(run())["sessions"] == 0


def test_a_snapshot_starts_the_same_state_on_another_worker(tmp_path):
    async def run():
        async with LIBERO.pool(tmp_path, launch=LIBERO_FAKE.launch(num_workers=2)) as pool:

            async def capture(client, session):
                await client.step(session, np.full((1, 7), 0.1), request_id="one", policy_version=None)
                state, _ = await client.snapshot(session)
                return state, session.scene

            state, scene = await pool.run_episode(LIBERO.episode(), capture)
            recorded = LIBERO.episode(seed=None, scene=scene)

            async def keep(client, session):
                return session.initial_state_digest, (await client.snapshot(session))[0]

            started = await asyncio.gather(*(pool.run_episode(recorded, keep, initial_state=state) for _ in range(2)))
            return state, started

    state, started = asyncio.run(run())
    digest = hashlib.sha256(state.astype("<f8").tobytes()).hexdigest()
    assert [d for d, _ in started] == [digest, digest]
    assert all(np.array_equal(snapshot, state) for _, snapshot in started)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
