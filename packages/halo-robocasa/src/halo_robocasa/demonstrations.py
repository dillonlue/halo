"""Export RoboCasa365 LeRobot demonstrations for Halo: decoded frames, actions in env order, named state vectors,
the recorded scene and initial state, and an optional replay report, one directory per episode.

This runs in the simulator's environment because decoding the h264 videos and replaying an episode both need what
only it holds (ffmpeg and RoboCasa); Halo's ``halo.robotics.datasets`` reads the export into its episode records."""

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
from halo_simulator_server.protocol import EpisodeRequest
from robocasa.utils.dataset_registry_utils import get_task_horizon

from halo_robocasa.robocasa_simulator import RoboCasaSimulator

logger = logging.getLogger(__name__)

EXPORT_FORMAT = "halo-robocasa-demonstration"
EXPORT_VERSION = 1
# Where each LeRobot action component sits in the env-order vector RoboCasa executes
# (robocasa.utils.lerobot_utils.ACTION_KEY_ORDERING_HDF5).
ENV_ACTION_SLICES = {
    "end_effector_position": (0, 3),
    "end_effector_rotation": (3, 6),
    "gripper_close": (6, 7),
    "base_motion": (7, 11),
    "control_mode": (11, 12),
}
ENV_ACTION_DIM = 12
# The robosuite observation each LeRobot state component records (robocasa.utils.lerobot_utils).
STATE_OBSERVATION_KEYS = {
    "base_position": "robot0_base_pos",
    "base_rotation": "robot0_base_quat",
    "end_effector_position_relative": "robot0_base_to_eef_pos",
    "end_effector_rotation_relative": "robot0_base_to_eef_quat",
    "gripper_qpos": "robot0_gripper_qpos",
}
_ROW_COLUMNS = ("timestamp", "frame_index", "episode_index", "task_index", "next.reward", "next.done")


def lerobot_to_env_actions(actions: np.ndarray, action_modality: dict[str, Any]) -> np.ndarray:
    """Reorders LeRobot action rows into env order; raises when the dataset's modality names other components."""
    if set(action_modality) != set(ENV_ACTION_SLICES):
        raise ValueError(
            f"modality.json action components {sorted(action_modality)} are not {sorted(ENV_ACTION_SLICES)}"
        )
    if actions.ndim != 2 or actions.shape[1] != ENV_ACTION_DIM:
        raise ValueError(f"expected {ENV_ACTION_DIM}-D action rows, got {actions.shape}")
    reordered = np.zeros_like(actions, dtype=np.float64)
    for key, (start, stop) in ENV_ACTION_SLICES.items():
        source = action_modality[key]
        if source["end"] - source["start"] != stop - start:
            raise ValueError(
                f"modality.json gives {key} {source['end'] - source['start']} values, env order {stop - start}"
            )
        reordered[:, start:stop] = actions[:, source["start"] : source["end"]]
    return reordered


def named_state_vectors(state: np.ndarray, state_modality: dict[str, Any]) -> dict[str, list[list[float]]]:
    if set(state_modality) != set(STATE_OBSERVATION_KEYS):
        raise ValueError(
            f"modality.json state components {sorted(state_modality)} are not {sorted(STATE_OBSERVATION_KEYS)}"
        )
    return {
        STATE_OBSERVATION_KEYS[key]: state[:, layout["start"] : layout["end"]].astype(np.float64).tolist()
        for key, layout in state_modality.items()
    }


def _decode_video(path: Path) -> np.ndarray:
    with imageio.get_reader(path, format="ffmpeg") as reader:
        return np.stack([np.asarray(frame, dtype=np.uint8) for frame in reader])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_dataset_info(dataset_dir: Path) -> dict[str, Any]:
    """The dataset-level facts an export records: LeRobot info, modality, tasks, RoboCasa's env arguments, and the
    dataset directory resolved on this host, so the export names its source whatever directory the exporter ran in."""
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    return {
        "path": str(dataset_dir.resolve()),
        "codebase_version": info["codebase_version"],
        "robot_type": info["robot_type"],
        "fps": info["fps"],
        "total_episodes": info["total_episodes"],
        "video_keys": sorted(k for k, v in info["features"].items() if v.get("dtype") == "video"),
        "modality": json.loads((dataset_dir / "meta" / "modality.json").read_text()),
        "tasks": {row["task_index"]: row["task"] for row in _read_jsonl(dataset_dir / "meta" / "tasks.jsonl")},
        "env_args": json.loads((dataset_dir / "extras" / "dataset_meta.json").read_text())["env_args"],
    }


def export_episode(
    dataset_dir: Path,
    episode_index: int,
    out_dir: Path,
    *,
    horizon: int,
    replayer: RoboCasaSimulator | None = None,
    tolerance: float = 1e-3,
) -> Path:
    """Writes ``out_dir/episode_<index>/`` with ``episode.json`` and one ``frames/<camera>.npy`` (uint8 THWC) per camera.
    ``replayer`` is a simulator for the dataset's task; without one no replay report is written."""
    info = read_dataset_info(dataset_dir)
    chunk = episode_index // json.loads((dataset_dir / "meta" / "info.json").read_text())["chunks_size"]
    table = pq.read_table(dataset_dir / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet")
    actions = np.stack(table["action"].to_pylist()).astype(np.float64)
    states = np.stack(table["observation.state"].to_pylist()).astype(np.float64)
    extras = dataset_dir / "extras" / f"episode_{episode_index:06d}"
    sim_states = np.load(extras / "states.npz")["states"]
    scene = json.loads((extras / "ep_meta.json").read_text())
    model_xml = gzip.decompress((extras / "model.xml.gz").read_bytes()).decode()
    env_actions = lerobot_to_env_actions(actions, info["modality"]["action"])

    destination = out_dir / f"episode_{episode_index:06d}"
    (destination / "frames").mkdir(parents=True, exist_ok=True)
    videos = {}
    for key in info["video_keys"]:
        camera = key.removeprefix("observation.images.")
        frames = _decode_video(
            dataset_dir / "videos" / f"chunk-{chunk:03d}" / key / f"episode_{episode_index:06d}.mp4"
        )
        np.save(destination / "frames" / f"{camera}.npy", frames)
        videos[camera] = {"frames": len(frames), "height": frames.shape[1], "width": frames.shape[2]}

    report = None
    if replayer is not None:
        report = replayer.replay(model_xml, scene, sim_states, env_actions, tolerance)
    episode = {
        "format": EXPORT_FORMAT,
        "version": EXPORT_VERSION,
        "dataset": {k: v for k, v in info.items() if k != "tasks"},
        "tasks": info["tasks"],
        "episode_index": episode_index,
        "length": table.num_rows,
        "horizon": horizon,
        "rows": {column: table[column].to_pylist() for column in _ROW_COLUMNS},
        "lerobot_actions": actions.tolist(),
        "env_actions": env_actions.tolist(),
        "env_action_slices": ENV_ACTION_SLICES,
        "state": named_state_vectors(states, info["modality"]["state"]),
        "scene": scene,
        "initial_state": sim_states[0].tolist(),
        "videos": videos,
        "replay": report,
    }
    (destination / "episode.json").write_text(json.dumps(episode, allow_nan=False))
    return destination


def _episode_selection(text: str, total: int) -> list[int]:
    if text == "all":
        return list(range(total))
    selected = []
    for part in text.split(","):
        start, _, stop = part.partition("-")
        selected.extend(range(int(start), int(stop or start) + 1))
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="a RoboCasa LeRobot dataset directory (the one holding meta/)")
    parser.add_argument("out", type=Path, help="directory to write episode_<index>/ exports into")
    parser.add_argument("--episodes", default="all", help="'all', or indices and ranges such as 0-9,12 (default all)")
    parser.add_argument("--replay", action="store_true", help="replay each episode and record the report")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="state error the replay report counts as drift")
    args = parser.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")

    info = read_dataset_info(args.dataset)
    task = info["env_args"]["env_name"]
    replayer = None
    if args.replay:
        replayer = RoboCasaSimulator(
            EpisodeRequest(
                episode_id="replay",
                task=task,
                scene_split=info["env_args"]["env_kwargs"].get("obj_instance_split") or "all",
                seed=0,
                horizon=1,
                cameras=("robot0_eye_in_hand",),
                image_height=16,
                image_width=16,
                scene=None,
                state_keys=(),
                record_video=False,
            ),
            video_dir=None,
        )
    try:
        for index in _episode_selection(args.episodes, info["total_episodes"]):
            path = export_episode(
                args.dataset,
                index,
                args.out,
                horizon=get_task_horizon(task),
                replayer=replayer,
                tolerance=args.tolerance,
            )
            logger.info("exported episode %d to %s", index, path)
    finally:
        if replayer is not None:
            replayer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
