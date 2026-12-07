"""The demonstration exporter: LeRobot actions reorder into env order by RoboCasa's own PandaOmron layout, state splits
into robosuite's observation names, and a small LeRobot dataset with real h264 videos exports frame for frame."""

import gzip
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from halo_robocasa.demonstrations import (
    ENV_ACTION_SLICES,
    export_episode,
    lerobot_to_env_actions,
    named_state_vectors,
    read_dataset_info,
)

MODALITY = json.loads((Path(__file__).parent / "fixtures" / "PandaOmron_modality.json").read_text())


def test_actions_reorder_by_robocasa_layout():
    """LeRobot order is base_motion[0:4], control_mode[4], eef_pos[5:8], eef_rot[8:11], gripper[11]."""
    lerobot = np.arange(12, dtype=np.float64)[None]
    env = lerobot_to_env_actions(lerobot, MODALITY["action"])
    np.testing.assert_array_equal(env[0], [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4])
    for key, (start, stop) in ENV_ACTION_SLICES.items():
        layout = MODALITY["action"][key]
        np.testing.assert_array_equal(env[0, start:stop], lerobot[0, layout["start"] : layout["end"]])


def test_a_dataset_with_other_action_components_is_refused():
    renamed = {**MODALITY["action"], "base_velocity": MODALITY["action"]["base_motion"]}
    del renamed["base_motion"]
    with pytest.raises(ValueError, match="modality.json action components"):
        lerobot_to_env_actions(np.zeros((1, 12)), renamed)


def test_state_splits_into_robosuite_observation_names():
    state = np.arange(16, dtype=np.float32)[None]
    named = named_state_vectors(state, MODALITY["state"])
    assert named["robot0_base_pos"] == [[0.0, 1.0, 2.0]]
    assert named["robot0_base_to_eef_quat"] == [[10.0, 11.0, 12.0, 13.0]]
    assert named["robot0_gripper_qpos"] == [[14.0, 15.0]]


def _write_dataset(root: Path, length: int) -> Path:
    rng = np.random.default_rng(0)
    (root / "meta").mkdir(parents=True)
    cameras = ("robot0_agentview_left", "robot0_eye_in_hand")
    features = {f"observation.images.{c}": {"dtype": "video"} for c in cameras}
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "robot_type": "PandaOmron",
                "fps": 20,
                "total_episodes": 1,
                "chunks_size": 1000,
                "features": features,
            }
        )
    )
    (root / "meta" / "modality.json").write_text(json.dumps(MODALITY))
    (root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Close the fridge doors."}) + "\n")
    extras = root / "extras" / "episode_000000"
    extras.mkdir(parents=True)
    (root / "extras" / "dataset_meta.json").write_text(
        json.dumps({"env_args": {"env_name": "CloseFridge", "env_kwargs": {}}})
    )
    np.savez(extras / "states.npz", states=rng.normal(size=(length, 7)))
    (extras / "ep_meta.json").write_text(json.dumps({"layout_id": 1, "style_id": 1}))
    (extras / "model.xml.gz").write_bytes(gzip.compress(b"<mujoco/>"))
    table = pa.table(
        {
            "action": [rng.uniform(-1, 1, 12).astype(np.float32).tolist() for _ in range(length)],
            "observation.state": [rng.normal(size=16).astype(np.float32).tolist() for _ in range(length)],
            "timestamp": [np.float32(t / 20) for t in range(length)],
            "frame_index": list(range(length)),
            "episode_index": [0] * length,
            "task_index": [0] * length,
            "next.reward": [0.0] * (length - 1) + [1.0],
            "next.done": [False] * (length - 1) + [True],
        }
    )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(table, root / "data" / "chunk-000" / "episode_000000.parquet")
    for camera in cameras:
        directory = root / "videos" / "chunk-000" / f"observation.images.{camera}"
        directory.mkdir(parents=True)
        frames = [np.full((32, 32, 3), 8 * t, dtype=np.uint8) for t in range(length)]
        imageio.mimwrite(directory / "episode_000000.mp4", frames, fps=20, codec="libx264", macro_block_size=1)
    return root


def test_the_export_records_the_dataset_directory_resolved(tmp_path, monkeypatch):
    """A relative dataset argument would name a different dataset wherever ingestion runs."""
    dataset = _write_dataset(tmp_path / "lerobot", length=2)
    monkeypatch.chdir(tmp_path)
    assert read_dataset_info(Path("lerobot"))["path"] == str(dataset.resolve())


def test_export_writes_every_frame_and_env_order_actions(tmp_path):
    dataset = _write_dataset(tmp_path / "lerobot", length=9)
    directory = export_episode(dataset, 0, tmp_path / "out", horizon=900)
    episode = json.loads((directory / "episode.json").read_text())
    assert episode["length"] == 9 and episode["horizon"] == 900 and episode["replay"] is None
    lerobot = np.asarray(episode["lerobot_actions"])
    np.testing.assert_array_equal(
        np.asarray(episode["env_actions"]), lerobot_to_env_actions(lerobot, MODALITY["action"])
    )
    for camera in ("robot0_agentview_left", "robot0_eye_in_hand"):
        frames = np.load(directory / "frames" / f"{camera}.npy")
        assert frames.shape == (9, 32, 32, 3) and episode["videos"][camera]["frames"] == 9
        # h264 is lossy; the flat test frames come back within a few levels and in order.
        assert np.all(np.abs(frames.reshape(9, -1).mean(axis=1) - 8 * np.arange(9)) < 4)
    assert len(episode["initial_state"]) == 7 and episode["scene"] == {"layout_id": 1, "style_id": 1}
