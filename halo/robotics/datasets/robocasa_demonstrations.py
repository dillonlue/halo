"""RoboCasa365 demonstrations into :class:`RobotTrajectory` records, from the per-episode exports the simulator
environment writes (``halo-robocasa-export-demonstrations``). An export that fails a check raises
:class:`DemonstrationError` naming the episode; agent-docs/robotics/demonstrations.md lists the checks."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.schema import EpisodeSpec, RobotObservation, RobotTrajectory, RobotTransition, Termination

EXPORT_FORMAT = "halo-robocasa-demonstration"
EXPORT_VERSION = 1
# The export's env-order slices by component; base_motion is the base translation, base yaw and torso together.
_EXPECTED_ENV_SLICES = {
    "end_effector_position": [0, 3],
    "end_effector_rotation": [3, 6],
    "gripper_close": [6, 7],
    "base_motion": [7, 11],
    "control_mode": [11, 12],
}


class DemonstrationError(ValueError):
    """An exported episode fails a check and cannot become a demonstration."""


def _require(condition: bool, episode: str, message: str) -> None:
    if not condition:
        raise DemonstrationError(f"{episode}: {message}")


def read_export(export_dir: Path) -> dict[str, Any]:
    payload = json.loads((Path(export_dir) / "episode.json").read_text())
    if payload.get("format") != EXPORT_FORMAT or payload.get("version") != EXPORT_VERSION:
        raise DemonstrationError(
            f"{export_dir}: format {payload.get('format')!r} version {payload.get('version')!r}; this reader takes "
            f"{EXPORT_FORMAT!r} version {EXPORT_VERSION}. Re-export with the halo-robocasa package of this commit."
        )
    return payload


def demonstration_id(export: dict[str, Any], scene_split: str, cameras: tuple[str, ...]) -> str:
    """A file-safe id from the task, scene split, the dataset directory, the cameras kept (in order) and the episode
    index, so ingesting one episode with another camera set gives another id. The exporter records the directory
    resolved on its own host and the id hashes that text as written, so it does not depend on where ingestion runs; a
    relative path names no one dataset and raises."""
    dataset = export["dataset"]["path"]
    if not Path(dataset).is_absolute():
        raise DemonstrationError(
            f"{dataset}/episode {export['episode_index']}: the export records a relative dataset path; re-export with "
            "the halo-robocasa package of this commit, which records the dataset directory resolved"
        )
    source = hashlib.sha256(dataset.encode()).hexdigest()[:10]
    views = hashlib.sha256(",".join(cameras).encode()).hexdigest()[:6]
    task = export["dataset"]["env_args"]["env_name"]
    return f"{task}-{scene_split}-{source}-{views}-{export['episode_index']:06d}"


def _check_grid(export: dict[str, Any], name: str) -> int:
    rows, length = export["rows"], export["length"]
    for column, values in rows.items():
        _require(len(values) == length, name, f"column {column} has {len(values)} rows, the episode {length}")
    _require(len(export["env_actions"]) == length, name, f"{len(export['env_actions'])} actions for {length} rows")
    _require(rows["frame_index"] == list(range(length)), name, "frame_index is not 0..n-1 in order")
    _require(set(rows["episode_index"]) == {export["episode_index"]}, name, "rows from several episodes")
    fps = export["dataset"]["fps"]
    expected_times = np.arange(length) / fps
    _require(
        np.allclose(rows["timestamp"], expected_times, atol=0.5 / fps / 10),
        name,
        f"timestamps leave the {fps} fps grid of frame_index",
    )
    _require(
        len(set(rows["task_index"])) == 1, name, f"several tasks in one episode: {sorted(set(rows['task_index']))}"
    )
    done = rows["next.done"]
    _require(done[-1] and not any(done[:-1]), name, "next.done is set somewhere other than the last row")
    _require(export["horizon"] >= length, name, f"{length} steps exceed the task horizon {export['horizon']}")
    for key, vectors in export["state"].items():
        _require(len(vectors) == length, name, f"state {key} has {len(vectors)} rows for {length}")
    _require(export["env_action_slices"] == _EXPECTED_ENV_SLICES, name, "the export's env action layout changed")
    return length


def build_demonstration(
    export_dir: Path,
    images: ImageStore,
    *,
    scene_split: str,
    cameras: tuple[str, ...] | None = None,
    require_replay: bool = True,
) -> RobotTrajectory:
    """The exported episode in ``export_dir`` as a ``demonstration`` trajectory, its frames stored in ``images``.

    ``require_replay`` (the default) refuses an episode exported without a replay report, and any episode whose last
    recorded state fails RoboCasa's success check. Open-loop drift is recorded in provenance, not refused: RoboCasa's
    own playback drifts the same way."""
    export = read_export(export_dir)
    name = f"{Path(export['dataset']['path']).name}/episode {export['episode_index']}"
    length = _check_grid(export, name)
    cameras = tuple(cameras or sorted(export["videos"]))
    missing = sorted(set(cameras) - set(export["videos"]))
    _require(not missing, name, f"cameras {missing} were not exported; exported: {sorted(export['videos'])}")
    frames = {camera: np.load(Path(export_dir) / "frames" / f"{camera}.npy", mmap_mode="r") for camera in cameras}
    for camera, stack in frames.items():
        _require(stack.shape[0] == length, name, f"{camera} has {stack.shape[0]} frames for {length} actions")
    heights, widths = {s.shape[1] for s in frames.values()}, {s.shape[2] for s in frames.values()}
    _require(len(heights) == len(widths) == 1, name, "cameras disagree on frame size")

    replay = export["replay"]
    if require_replay:
        _require(replay is not None, name, "exported without --replay; re-export with it or pass require_replay=False")
        _require(replay["final_state_success"], name, "the last recorded state fails RoboCasa's success check")
    rewards = export["rows"]["next.reward"]
    _require(rewards[-1] > 0, name, "the dataset's last reward is 0, so the episode did not end in success")

    # The simulator shows ep_meta's lang (RoboCasaSimulator.start), which can differ from the dataset's tasks.jsonl
    # text; training on the same words keeps an evaluated policy on the instruction it learned.
    instruction = (export["scene"] or {}).get("lang")
    _require(
        isinstance(instruction, str) and bool(instruction),
        name,
        "the recorded scene (ep_meta) has no 'lang', the instruction RoboCasa shows the policy",
    )
    trajectory_id = demonstration_id(export, scene_split, cameras)
    initial_state = np.asarray(export["initial_state"], dtype="<f8")
    # The records check their own invariants (an action out of bounds, a non-finite state); an episode that breaks one
    # is refused like any check above instead of ending the whole ingestion.
    try:
        transitions = []
        for t in range(length):
            observation = RobotObservation(
                step_index=t,
                images=tuple(images.put(np.ascontiguousarray(frames[camera][t]), camera) for camera in cameras),
                state={key: tuple(vectors[t]) for key, vectors in export["state"].items()},
                instruction=instruction,
                sim_time=float(export["rows"]["timestamp"][t]),
            )
            transitions.append(
                RobotTransition(
                    step_index=t,
                    observation=observation,
                    executed_action=tuple(export["env_actions"][t]),
                    success=rewards[t] > 0,
                    reward_terms={"task_success": float(rewards[t])},
                )
            )
        episode = EpisodeSpec(
            episode_id=trajectory_id,
            task=export["dataset"]["env_args"]["env_name"],
            scene_split=scene_split,
            seed=None,
            horizon=export["horizon"],
            cameras=cameras,
            image_height=heights.pop(),
            image_width=widths.pop(),
            scene=export["scene"],
        )
        return RobotTrajectory(
            trajectory_id=trajectory_id,
            source="demonstration",
            episode=episode,
            action_spec=PANDA_OMRON_ACTION_SPEC,
            transitions=tuple(transitions),
            final_observation=None,
            termination=Termination(reason="demonstration_end", step_index=length - 1),
            success=transitions[-1].success,
            initial_state_digest=hashlib.sha256(initial_state.tobytes()).hexdigest(),
            provenance={
                "dataset": export["dataset"]["path"],
                "codebase_version": export["dataset"]["codebase_version"],
                "episode_index": export["episode_index"],
                "export_version": export["version"],
                "env_args": export["dataset"]["env_args"],
                "initial_state": initial_state.tolist(),
                "replay": replay,
            },
        )
    except ValueError as error:
        raise DemonstrationError(f"{name}: {error}") from error
