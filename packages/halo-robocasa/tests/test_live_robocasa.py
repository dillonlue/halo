"""RoboCasa365 itself behind the server: the release it reports, headless rendering, reproducible seeded and
exact-scene resets, snapshot and restore, and the replay of an official demonstration. Needs the kitchen assets and a
renderer (``MUJOCO_GL=egl``); run with ``pytest -m live``. ``HALO_ROBOCASA_DEMO_DIR`` names a LeRobot dataset
directory for the replay test."""

import gzip
import json
import logging
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import halo_simulator_server
import numpy as np
import pyarrow.parquet as pq
import pytest
from halo_robocasa.robocasa_simulator import RoboCasaSimulator, build_robocasa_release
from halo_simulator_server.protocol import EpisodeRequest, decode_frame
from halo_simulator_server.render_device import (
    SOFTWARE,
    MjSimRenderProbe,
    configure_render_device,
    get_cuda_bus_ids,
    verify_render_path,
)
from halo_simulator_server.server import state_digest
from halo_simulator_server.simulation import source_digest
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

pytestmark = pytest.mark.live
logger = logging.getLogger(__name__)

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
# robocasa.utils.lerobot_utils.ACTION_KEY_ORDERING_HDF5: where each LeRobot action component sits in env order.
_ENV_SLICES = {
    "end_effector_position": (0, 3),
    "end_effector_rotation": (3, 6),
    "gripper_close": (6, 7),
    "base_motion": (7, 11),
    "control_mode": (11, 12),
}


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


def request(seed=3, scene=None, task="CloseFridge", initial_state=None):
    return EpisodeRequest(
        episode_id=f"live-{seed}",
        task=task,
        scene_split="pretrain",
        seed=seed,
        horizon=900,
        cameras=CAMERAS,
        image_height=128,
        image_width=128,
        scene=scene,
        state_keys=(
            "robot0_base_pos",
            "robot0_base_quat",
            "robot0_base_to_eef_pos",
            "robot0_base_to_eef_quat",
            "robot0_gripper_qpos",
        ),
        record_video=False,
        initial_state=initial_state,
    )


def test_the_release_names_the_locked_simulator_and_its_registry_horizons():
    """Builds no environment: reads the installed distributions and RoboCasa's dataset registry."""
    sources = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["tool"]["uv"]["sources"]
    release = build_robocasa_release()
    assert release.identity["robocasa"] == {"version": "1.0.1", "commit": sources["robocasa"]["rev"]}
    assert release.identity["robosuite"] == {"version": "1.5.2", "commit": sources["robosuite"]["rev"]}
    assert release.identity["mujoco"] == {"version": "3.3.1"}
    assert len(release.identity["halo-robocasa"]["source_sha256"]) == 64
    server_source = source_digest(Path(halo_simulator_server.__file__).parent)
    assert release.identity["halo-simulator-server"] == {"source_sha256": server_source}
    horizons = {
        "PickPlaceCounterToCabinet": 750,
        "PickPlaceCounterToSink": 600,
        "PickPlaceCounterToMicrowave": 1050,
        "OpenCabinet": 1050,
        "CloseCabinet": 750,
        "OpenDrawer": 750,
        "CloseDrawer": 450,
        "TurnOnSinkFaucet": 600,
        "TurnOnStove": 450,
        "StartCoffeeMachine": 300,
    }
    assert {task: release.native_horizons[task] for task in horizons} == horizons


@pytest.fixture(scope="module")
def simulator():
    instance = RoboCasaSimulator(request(), video_dir=None)
    yield instance
    instance.close()


def test_headless_render_and_action_space(simulator):
    started = simulator.start(request())
    frames = {camera: decode_frame(payload) for camera, payload in started.observation["frames"].items()}
    assert set(frames) == set(CAMERAS)
    for frame in frames.values():
        assert frame.shape == (128, 128, 3) and frame.std() > 5, "a blank frame means the renderer did not run"
    assert simulator.action_dim == 12 and simulator.action_parts == ("right", "right_gripper", "base", "torso", "mode")
    assert simulator.control_frequency_hz == 20.0
    assert started.observation["instruction"]
    assert len(started.observation["state"]["robot0_base_to_eef_quat"]) == 4


def test_seeded_reset_reproduces_scene_state_and_pixels(simulator):
    first = simulator.start(request(seed=11))
    simulator.start(request(seed=12))
    again = simulator.start(request(seed=11))
    assert state_digest(first.initial_state) == state_digest(again.initial_state)
    assert first.observation["frames"] == again.observation["frames"]
    assert first.scene["layout_id"] == again.scene["layout_id"]


def test_exact_scene_rebuild_from_ep_meta_and_initial_state(simulator):
    drawn = simulator.start(request(seed=21))
    same_kitchen = simulator.start(request(seed=999, scene=drawn.scene))
    assert same_kitchen.scene["layout_id"] == drawn.scene["layout_id"]
    assert same_kitchen.scene["style_id"] == drawn.scene["style_id"]
    rebuilt = simulator.start(request(seed=999, scene=drawn.scene, initial_state=drawn.initial_state))
    assert state_digest(rebuilt.initial_state) == state_digest(drawn.initial_state)
    differences = {
        camera: np.abs(
            decode_frame(rebuilt.observation["frames"][camera]).astype(int)
            - decode_frame(drawn.observation["frames"][camera]).astype(int)
        )
        for camera in CAMERAS
    }
    report = {camera: (int(d.max()), float(d.mean()), float((d > 0).mean())) for camera, d in differences.items()}
    # A rebuilt kitchen renders the same physical state; the frames are compared, not required bit-equal.
    assert all(mean < 8.0 for _, mean, _ in report.values()), report
    logger.info("rebuilt-scene frame difference (max, mean, changed fraction): %s", report)


def test_snapshot_restores_the_exact_state_and_close_continuation(simulator):
    simulator.start(request(seed=5))
    rng = np.random.default_rng(0)
    actions = np.clip(rng.normal(scale=0.3, size=(6, 12)), -1, 1)
    actions[:, 10] = 0.0
    actions[:, 11] = -1.0
    for action in actions[:3]:
        simulator.step(action)
    snapshot = simulator.snapshot()
    first = [simulator.step(action).observation for action in actions[3:]]
    restored = simulator.restore(snapshot, step_index=3)
    assert restored["step_index"] == 3
    np.testing.assert_array_equal(simulator.snapshot(), snapshot)
    second = [simulator.step(action).observation for action in actions[3:]]
    # MuJoCo's state round-trips exactly; robosuite's controllers keep goals outside it, so later steps agree closely
    # rather than bit for bit (0.0026 over three steps on CloseFridge).
    drift = max(
        float(np.max(np.abs(np.subtract(a["state"][key], b["state"][key]))))
        for a, b in zip(first, second, strict=True)
        for key in a["state"]
    )
    assert drift < 1e-2, drift
    logger.info("state drift after restore over 3 steps: %s", drift)


def _demo_dir() -> Path:
    path = os.environ.get("HALO_ROBOCASA_DEMO_DIR")
    if not path:
        pytest.skip("HALO_ROBOCASA_DEMO_DIR names no LeRobot dataset to replay")
    return Path(path)


def test_official_demonstration_ends_in_success_and_replays():
    dataset = _demo_dir()
    meta = json.loads((dataset / "extras" / "dataset_meta.json").read_text())
    modality = json.loads((dataset / "meta" / "modality.json").read_text())["action"]
    episode = dataset / "extras" / "episode_000000"
    states = np.load(episode / "states.npz")["states"]
    scene = json.loads((episode / "ep_meta.json").read_text())
    model_xml = gzip.decompress((episode / "model.xml.gz").read_bytes()).decode()
    lerobot_actions = np.stack(
        pq.read_table(dataset / "data" / "chunk-000" / "episode_000000.parquet")["action"].to_pylist()
    )
    actions = np.zeros_like(lerobot_actions, dtype=np.float64)
    for key, (start, stop) in _ENV_SLICES.items():
        actions[:, start:stop] = lerobot_actions[:, modality[key]["start"] : modality[key]["end"]]
    assert len(actions) == len(states)

    task = meta["env_args"]["env_name"]
    replayer = RoboCasaSimulator(request(task=task), video_dir=None)
    try:
        report = replayer.replay(model_xml, scene, states, actions, tolerance=1e-3)
    finally:
        replayer.close()
    assert report["compared_states"] == len(states) - 1
    assert report["final_state_success"], report
    assert report["irregular_intervals"] <= 1, report
    # Open-loop replay drifts as RoboCasa's own playback does (contact dynamics, no recorded warm start), so its
    # success is reported, not required.
    logger.info("open-loop replay of episode 0: %s", report)


# A left_right task: TurnOnSinkFaucet's distractors land on either side of the sink. Without the region-order patch,
# hash seeds 0 and 3 put them on opposite sides for this start.
_START_IN_A_FRESH_PROCESS = """
import json, sys
from halo_robocasa.robocasa_simulator import RoboCasaSimulator
from halo_simulator_server.protocol import EpisodeRequest
from halo_simulator_server.server import state_digest
request = EpisodeRequest(
    episode_id="hash-seed", task="TurnOnSinkFaucet", scene_split="target", seed=0, horizon=10,
    cameras=("robot0_eye_in_hand",), image_height=16, image_width=16, scene=None,
    state_keys=("robot0_base_pos",), record_video=False,
)
simulator = RoboCasaSimulator(request, video_dir=None)
started = simulator.start(request)
regions = [cfg.get("reset_region") for cfg in started.scene.get("object_cfgs", [])]
print(json.dumps({"digest": state_digest(started.initial_state), "regions": regions}, default=str))
"""


def test_two_processes_with_different_hash_seeds_place_a_left_right_task_alike():
    """Set order follows the hash seed and the heap; the start, objects included, must not."""

    def start(hash_seed: str) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, "-c", _START_IN_A_FRESH_PROCESS],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )

    runs = [start(seed) for seed in ("0", "3")]
    starts = []
    for run in runs:
        out, _ = run.communicate(timeout=1200)
        assert run.returncode == 0
        starts.append(json.loads(out.strip().splitlines()[-1]))
    assert starts[0]["regions"] == starts[1]["regions"]
    assert starts[0]["digest"] == starts[1]["digest"]
