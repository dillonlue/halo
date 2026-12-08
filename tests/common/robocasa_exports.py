"""Synthetic RoboCasa demonstration exports in the format ``halo-robocasa-export-demonstrations`` writes, for the
ingestion tests: small frames, a valid grid, success at the end, and a replay report."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.datasets.splits import write_split_manifests

ENV_ACTION_SLICES = {
    "end_effector_position": [0, 3],
    "end_effector_rotation": [3, 6],
    "gripper_close": [6, 7],
    "base_motion": [7, 11],
    "control_mode": [11, 12],
}
STATE_SIZES = {
    "robot0_base_pos": 3,
    "robot0_base_quat": 4,
    "robot0_base_to_eef_pos": 3,
    "robot0_base_to_eef_quat": 4,
    "robot0_gripper_qpos": 2,
}
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")


def build_export(
    length: int = 5, episode_index: int = 0, seed: int = 0
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The ``episode.json`` payload and the per-camera frame stacks of a valid exported episode."""
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-1, 1, size=(length, 12)).round(6)
    rewards = [0.0] * (length - 2) + [1.0, 1.0]
    payload = {
        "format": "halo-robocasa-demonstration",
        "version": 1,
        "dataset": {
            "path": "/data/robocasa/v1.0/target/atomic/CloseFridge/20250816/lerobot",
            "codebase_version": "v2.1",
            "robot_type": "PandaOmron",
            "fps": 20,
            "total_episodes": 3,
            "video_keys": [f"observation.images.{c}" for c in CAMERAS],
            "modality": {},
            "env_args": {"env_name": "CloseFridge", "env_kwargs": {"obj_instance_split": "target"}},
        },
        "tasks": {"0": "Close the fridge doors."},
        "episode_index": episode_index,
        "length": length,
        "horizon": 900,
        "rows": {
            "timestamp": [t / 20 for t in range(length)],
            "frame_index": list(range(length)),
            "episode_index": [episode_index] * length,
            "task_index": [0] * length,
            "next.reward": rewards,
            "next.done": [False] * (length - 1) + [True],
        },
        "lerobot_actions": actions.tolist(),
        "env_actions": actions.tolist(),
        "env_action_slices": {name: list(bounds) for name, bounds in ENV_ACTION_SLICES.items()},
        "state": {key: rng.normal(size=(length, size)).tolist() for key, size in STATE_SIZES.items()},
        "scene": {"layout_id": 1 + episode_index % 3, "style_id": 1 + episode_index % 3, "lang": "close the fridge"},
        "initial_state": rng.normal(size=9).tolist(),
        "videos": {c: {"frames": length, "height": 6, "width": 8} for c in CAMERAS},
        "replay": {
            "steps": length,
            "compared_states": length - 1,
            "final_state_success": True,
            "open_loop_success": False,
            "first_success_step": None,
            "max_state_error": 1.2,
            "median_state_error": 0.3,
            "max_qpos_error": 0.4,
            "tolerance": 1e-3,
            "first_step_over_tolerance": 0,
            "time_step_s": 0.05,
            "irregular_intervals": 1,
        },
    }
    frames = {c: rng.integers(0, 256, size=(length, 6, 8, 3), dtype=np.uint8) for c in CAMERAS}
    return payload, frames


def write_export(root: Path, payload: dict[str, Any], frames: dict[str, np.ndarray]) -> Path:
    directory = root / f"episode_{payload['episode_index']:06d}"
    (directory / "frames").mkdir(parents=True, exist_ok=True)
    for camera, stack in frames.items():
        np.save(directory / "frames" / f"{camera}.npy", stack)
    (directory / "episode.json").write_text(json.dumps(payload))
    return directory


def write_demonstration_split(root: Path, *, episodes: int = 2, length: int = 6) -> tuple[Path, Path]:
    """A trajectory store of ``episodes`` synthetic demonstrations at ``root/store`` and a ``train`` manifest over all
    of them at ``root/manifests/train.json``: what a GEM-4 SFT run reads."""
    store = TrajectoryStore(root / "store")
    ids = []
    for index in range(episodes):
        payload, frames = build_export(length=length, episode_index=index, seed=index)
        trajectory = build_demonstration(
            write_export(root / "exports", payload, frames), store.images, scene_split="target"
        )
        store.write(trajectory)
        ids.append(trajectory.trajectory_id)
    write_split_manifests(store, {"train": ids}, root / "manifests", metadata={"source": "synthetic demonstrations"})
    return store.root, root / "manifests" / "train.json"
