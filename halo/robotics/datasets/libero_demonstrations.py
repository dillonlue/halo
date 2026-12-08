"""LeRobot's LIBERO image datasets as ``demonstration`` trajectories: each episode's frames stored top-down as every
Halo frame is, its 8-D state named, its 7-D actions kept in LIBERO's units, and its task mapped by instruction to
LIBERO's benchmark task. An episode that fails a check raises :class:`DemonstrationError`; a dataset that fails one
raises ``ValueError``. agent-docs/robotics/demonstrations.md lists the checks."""

import hashlib
import io
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.datasets.normalization_statistics import normalization_statistics
from halo.robotics.datasets.robocasa_demonstrations import DemonstrationError
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_CAMERAS, LIBERO_SCENE_IDS
from halo.robotics.policies.gem4.libero import LIBERO_FRAME_ORIENTATION
from halo.robotics.policies.gem4.processing import orient_frame
from halo.robotics.schema import (
    EpisodeSpec,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)

# The two sets GEM-4 and Neso train on, pinned: (repo, dataset revision) per suite.
LEROBOT_LIBERO_DATASETS = {
    "libero_object": ("lerobot/libero_object_image", "e1e080d7df1d0a359dff5c86c222e047549f447f"),
    "libero_spatial": ("lerobot/libero_spatial_image", "d86c0b94922572b3b657e1d1a3d01f0952ddeb46"),
}
# LIBERO's benchmark tasks of each pinned suite, in benchmark order: a task's id is its index here. Copied from
# libero/libero/benchmark/libero_suite_task_map.py at LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01.
LIBERO_BENCHMARK_TASKS = {
    "libero_spatial": (
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    ),
    "libero_object": (
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket",
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket",
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket",
        "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
        "pick_up_the_orange_juice_and_place_it_in_the_basket",
    ),
}
# The LeRobot image columns and the LIBERO cameras that rendered them, in LIBERO_CAMERAS order.
LEROBOT_LIBERO_CAMERAS = dict(
    zip(("observation.images.image", "observation.images.wrist_image"), LIBERO_CAMERAS, strict=True)
)
# ``observation.state``: the world-frame eef position, robosuite's axis-angle of the eef quaternion and the two
# finger joints. info.json names it x, y, z, rx, ry, rz, rw, gripper, which it is not.
LEROBOT_LIBERO_STATE_LAYOUT = (("robot0_eef_pos", 3), ("robot0_eef_axis_angle", 3), ("robot0_gripper_qpos", 2))
# robosuite's ControlEnv horizon, past which LIBERO refuses a step: every recorded episode fits it.
LIBERO_ENV_HORIZON = 1000
LEROBOT_CODEBASE_VERSION = "v3.0"
_STATE_DIM = sum(size for _, size in LEROBOT_LIBERO_STATE_LAYOUT)


def benchmark_language(task_name: str) -> str:
    """The instruction LIBERO's benchmark derives from a task name of these suites (``grab_language_from_filename``):
    the name's words."""
    return " ".join(task_name.split("_"))


@dataclass(frozen=True)
class LiberoTask:
    """A dataset task and the benchmark task its instruction names: ``task_id`` indexes the suite's benchmark order."""

    dataset_task_index: int
    task_id: int
    task_name: str
    instruction: str


def resolve_benchmark_tasks(suite: str, dataset_tasks: Mapping[int, str]) -> dict[int, LiberoTask]:
    """Each dataset task index mapped by its instruction to the suite's benchmark task; raises when an instruction
    names no benchmark task or two name the same one. The datasets order their tasks unlike the benchmark."""
    if suite not in LIBERO_BENCHMARK_TASKS:
        raise ValueError(f"no LIBERO benchmark suite {suite!r}; the suites are {sorted(LIBERO_BENCHMARK_TASKS)}")
    by_language = {benchmark_language(name): (i, name) for i, name in enumerate(LIBERO_BENCHMARK_TASKS[suite])}
    mapped = {}
    for index, instruction in sorted(dataset_tasks.items()):
        if instruction not in by_language:
            raise ValueError(f"dataset task {index} {instruction!r} is no {suite} benchmark task")
        task_id, name = by_language[instruction]
        mapped[index] = LiberoTask(dataset_task_index=index, task_id=task_id, task_name=name, instruction=instruction)
    task_ids = [task.task_id for task in mapped.values()]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError(f"several dataset tasks name one {suite} benchmark task: {dict(dataset_tasks)}")
    return mapped


@dataclass(frozen=True)
class LeRobotLiberoSource:
    """A LeRobot LIBERO dataset checked at the dataset level: where it is, which revision, its fps label, its tasks
    mapped to the benchmark, each episode's recorded length and the data files in order."""

    root: Path
    repo: str
    revision: str
    suite: str
    fps: float
    frame_shape: tuple[int, int, int]
    tasks: dict[int, LiberoTask]
    episode_lengths: dict[int, int]
    episode_tasks: dict[int, tuple[str, ...]]
    data_files: tuple[Path, ...]


def _validate_feature(features: dict[str, Any], key: str, dtype: str, shape: list[int] | None = None) -> None:
    feature = features.get(key)
    if feature is None or feature["dtype"] != dtype or (shape is not None and list(feature["shape"]) != shape):
        raise ValueError(f"info.json feature {key!r} is {feature}, not a {dtype} of shape {shape}")


def read_lerobot_libero(root: str | Path, *, repo: str, revision: str, suite: str) -> LeRobotLiberoSource:
    """The dataset at ``root`` (a snapshot of ``repo`` at ``revision``); raises on another codebase version, another
    state, action or camera layout, a task off the suite's benchmark, or episode metadata that disagrees with
    info.json."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    if info["codebase_version"] != LEROBOT_CODEBASE_VERSION:
        raise ValueError(f"{root}: codebase {info['codebase_version']}; this reader takes {LEROBOT_CODEBASE_VERSION}")
    features = info["features"]
    _validate_feature(features, "observation.state", "float32", [_STATE_DIM])
    _validate_feature(features, "action", "float32", [LIBERO_ACTION_SPEC.dim])
    for key in LEROBOT_LIBERO_CAMERAS:
        _validate_feature(features, key, "image")
    shapes = {tuple(features[key]["shape"]) for key in LEROBOT_LIBERO_CAMERAS}
    if len(shapes) != 1:
        raise ValueError(f"{root}: the cameras declare different frame shapes {sorted(shapes)}")
    tasks = {row["task_index"]: row["task"] for row in pq.read_table(root / "meta" / "tasks.parquet").to_pylist()}
    episodes = [
        row
        for path in sorted((root / "meta" / "episodes").rglob("*.parquet"))
        for row in pq.read_table(path, columns=["episode_index", "length", "tasks"]).to_pylist()
    ]
    lengths = {row["episode_index"]: row["length"] for row in episodes}
    if len(lengths) != info["total_episodes"] or sum(lengths.values()) != info["total_frames"]:
        raise ValueError(
            f"{root}: the episode metadata holds {len(lengths)} episodes of {sum(lengths.values())} frames; info.json "
            f"declares {info['total_episodes']} of {info['total_frames']}"
        )
    return LeRobotLiberoSource(
        root=root,
        repo=repo,
        revision=revision,
        suite=suite,
        fps=float(info["fps"]),
        frame_shape=shapes.pop(),
        tasks=resolve_benchmark_tasks(suite, tasks),
        episode_lengths=lengths,
        episode_tasks={row["episode_index"]: tuple(row["tasks"]) for row in episodes},
        data_files=tuple(sorted((root / "data").rglob("*.parquet"))),
    )


def libero_demonstration_id(source: LeRobotLiberoSource, task_id: int, episode_index: int) -> str:
    """A file-safe id from the suite, the benchmark task, the dataset repo and revision, and the episode index."""
    dataset = hashlib.sha256(f"{source.repo}@{source.revision}".encode()).hexdigest()[:10]
    return f"{source.suite}-task{task_id:02d}-{dataset}-{episode_index:06d}"


@dataclass(frozen=True)
class EpisodeRows:
    """One episode's rows of a data file, in row order: PNG frames per camera column, float32 states and actions."""

    episode_index: int
    task_indices: np.ndarray
    frame_indices: np.ndarray
    timestamps: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    frames: dict[str, list[bytes]]


def read_episode_rows(data_file: Path) -> Iterator[EpisodeRows]:
    """The episodes of one data file, each with every row the file holds for it."""
    table = pq.read_table(data_file)
    episode_indices = table["episode_index"].to_numpy()
    for episode_index in dict.fromkeys(episode_indices.tolist()):
        rows = table.filter(episode_indices == episode_index)
        yield EpisodeRows(
            episode_index=episode_index,
            task_indices=rows["task_index"].to_numpy(),
            frame_indices=rows["frame_index"].to_numpy(),
            timestamps=rows["timestamp"].to_numpy(),
            states=np.asarray(rows["observation.state"].to_pylist(), dtype=np.float32),
            actions=np.asarray(rows["action"].to_pylist(), dtype=np.float32),
            frames={key: [cell["bytes"] for cell in rows[key].to_pylist()] for key in LEROBOT_LIBERO_CAMERAS},
        )


def _require_episode_task(source: LeRobotLiberoSource, rows: EpisodeRows, name: str) -> LiberoTask:
    length = len(rows.frame_indices)
    problems = []
    if source.episode_lengths.get(rows.episode_index) != length:
        problems.append(f"{length} rows, the episode metadata {source.episode_lengths.get(rows.episode_index)}")
    if rows.frame_indices.tolist() != list(range(length)):
        problems.append("frame_index is not 0..n-1 in order")
    if not np.allclose(rows.timestamps, rows.frame_indices / source.fps, atol=0.05 / source.fps):
        problems.append(f"timestamps leave the {source.fps} fps grid of frame_index")
    if rows.states.shape != (length, _STATE_DIM) or rows.actions.shape != (length, LIBERO_ACTION_SPEC.dim):
        problems.append(f"states {rows.states.shape} and actions {rows.actions.shape} for {length} rows")
    task_indices = sorted(set(rows.task_indices.tolist()))
    task = source.tasks.get(task_indices[0]) if len(task_indices) == 1 else None
    if task is None:
        problems.append(f"task indices {task_indices} name no one dataset task")
    elif source.episode_tasks.get(rows.episode_index) != (task.instruction,):
        problems.append(f"the episode metadata names {source.episode_tasks.get(rows.episode_index)}, the rows {task}")
    if problems:
        raise DemonstrationError(f"{name}: {'; '.join(problems)}")
    return task


def _decode_frame(data: bytes, shape: tuple[int, int, int], where: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            frame = np.asarray(image.convert("RGB"))
    # PIL raises OSError, or SyntaxError from a PNG chunk, on bytes it cannot decode.
    except (OSError, SyntaxError) as error:
        raise ValueError(f"the {where} frame does not decode: {error}") from error
    if frame.shape != shape:
        raise ValueError(f"the {where} frame is {frame.shape}, info.json declares {shape}")
    # The set's frames are MuJoCo's bottom-up render turned 180 degrees, Halo stores top-down rows, and turning a
    # frame to the orientation is its own inverse.
    return np.ascontiguousarray(orient_frame(frame, LIBERO_FRAME_ORIENTATION))


def build_libero_demonstration(source: LeRobotLiberoSource, rows: EpisodeRows, images: ImageStore) -> RobotTrajectory:
    """The episode in ``rows`` as a ``demonstration`` trajectory, its frames mirrored into Halo's top-down rows and
    stored in ``images``. Every step shows the benchmark instruction, which equals the dataset's text. The dataset
    kept only replays that succeeded, so the last step is the success; no initial simulator state is recorded."""
    name = f"{source.repo}@{source.revision[:8]}/episode {rows.episode_index}"
    task = _require_episode_task(source, rows, name)
    cameras = tuple(LEROBOT_LIBERO_CAMERAS.values())
    length = len(rows.frame_indices)
    trajectory_id = libero_demonstration_id(source, task.task_id, rows.episode_index)
    try:
        transitions = []
        for t in range(length):
            frames = [
                _decode_frame(rows.frames[key][t], source.frame_shape, f"{key} step {t}")
                for key in LEROBOT_LIBERO_CAMERAS
            ]
            state, cursor = {}, 0
            for key, size in LEROBOT_LIBERO_STATE_LAYOUT:
                state[key] = tuple(rows.states[t, cursor : cursor + size].tolist())
                cursor += size
            last = t == length - 1
            transitions.append(
                RobotTransition(
                    step_index=t,
                    observation=RobotObservation(
                        step_index=t,
                        images=tuple(images.put(f, c) for f, c in zip(frames, cameras, strict=True)),
                        state=state,
                        instruction=task.instruction,
                    ),
                    executed_action=tuple(rows.actions[t].tolist()),
                    success=last,
                    reward_terms={"task_success": float(last)},
                )
            )
        episode = EpisodeSpec(
            episode_id=trajectory_id,
            task=task.task_name,
            scene_split=source.suite,
            seed=None,
            horizon=LIBERO_ENV_HORIZON,
            cameras=cameras,
            image_height=source.frame_shape[0],
            image_width=source.frame_shape[1],
            scene=dict(zip(LIBERO_SCENE_IDS, (source.suite, task.task_id, None), strict=True)),
        )
        return RobotTrajectory(
            trajectory_id=trajectory_id,
            source="demonstration",
            episode=episode,
            action_spec=LIBERO_ACTION_SPEC,
            transitions=tuple(transitions),
            final_observation=None,
            termination=Termination(reason="demonstration_end", step_index=length - 1),
            success=True,
            provenance={
                "dataset": source.repo,
                "revision": source.revision,
                "episode_index": rows.episode_index,
                "dataset_task_index": task.dataset_task_index,
                "frame_orientation": LIBERO_FRAME_ORIENTATION,
            },
        )
    except ValueError as error:
        raise DemonstrationError(f"{name}: {error}") from error


def ingest_data_file(source: LeRobotLiberoSource, store_root: Path, data_file: Path) -> list[dict[str, Any]]:
    """Builds and stores every episode of ``data_file`` in the trajectory store at ``store_root``, one result per
    episode: ``ingested`` with its id, benchmark task id, states and actions, or ``refused`` with the reason, as a
    failed check or an id already holding other content refuses it."""
    store = TrajectoryStore(store_root)
    results = []
    for rows in read_episode_rows(data_file):
        try:
            trajectory = build_libero_demonstration(source, rows, store.images)
            store.write(trajectory)
        except (DemonstrationError, FileExistsError) as error:
            results.append({"event": "refused", "episode_index": rows.episode_index, "reason": str(error)})
            continue
        results.append(
            {
                "event": "ingested",
                "episode_index": rows.episode_index,
                "trajectory_id": trajectory.trajectory_id,
                "task_id": trajectory.episode.scene["task_id"],
                "states": rows.states,
                "actions": rows.actions,
            }
        )
    return results


def build_manifest_metadata(
    source: LeRobotLiberoSource,
    splits: Mapping[str, list[str]],
    task_ids: Mapping[str, int],
    train_rows: tuple[np.ndarray, np.ndarray],
    *,
    seed: int,
    fractions: Mapping[str, float],
) -> dict[str, Any]:
    """What every split manifest of ``source`` records: the dataset and revision, each benchmark task's dataset index,
    instruction and episodes per split, the frame, state and action conventions, the split's seed and fractions, and
    the normalization statistics of ``train_rows`` (the train split's states and actions)."""
    states, actions = train_rows
    return {
        "dataset": {"repo": source.repo, "revision": source.revision, "suite": source.suite, "fps_label": source.fps},
        "tasks": [
            {
                "task_id": task.task_id,
                "task_name": task.task_name,
                "dataset_task_index": task.dataset_task_index,
                "instruction": task.instruction,
                "episodes": {name: sum(task_ids[t] == task.task_id for t in ids) for name, ids in splits.items()},
            }
            for task in sorted(source.tasks.values(), key=lambda task: task.task_id)
        ],
        "frames": {
            "cameras": dict(LEROBOT_LIBERO_CAMERAS),
            "shape": list(source.frame_shape),
            "orientation": LIBERO_FRAME_ORIENTATION,
        },
        "state_layout": [[key, size] for key, size in LEROBOT_LIBERO_STATE_LAYOUT],
        "action_spec": LIBERO_ACTION_SPEC.name,
        # write_split_manifests adds the split's own name under "split".
        "assignment": {"unit": "trajectory", "stratified_by": "task_id", "seed": seed, "fractions": dict(fractions)},
        "normalization": {
            "computed_on": "train",
            "state": normalization_statistics(states),
            "action": normalization_statistics(actions),
        },
    }


def _openvla_gripper(actions: np.ndarray) -> np.ndarray:
    """OpenVLA's LIBERO gripper transform, ``1 - clip(g, 0, 1)`` (1 open, 0 closed), which its statistics follow."""
    converted = actions.copy()
    converted[:, -1] = 1.0 - np.clip(converted[:, -1], 0.0, 1.0)
    return converted


def release_statistics_deviation(
    states: np.ndarray, actions: np.ndarray, trajectories: int, norm_stats: Mapping[str, Any]
) -> dict[str, float]:
    """The largest absolute difference per statistic between ``states`` and ``actions`` (every row of a suite, in
    episode order) and a release's ``norm_stats`` block (OpenVLA's ``dataset_statistics.json`` form, as GEM-4's
    ``meta.json`` holds it), the gripper column converted as OpenVLA converts it. Raises when the row or trajectory
    counts differ."""
    counts = (len(states), trajectories)
    if counts != (norm_stats["num_transitions"], norm_stats["num_trajectories"]):
        raise ValueError(
            f"{counts[0]} rows of {counts[1]} trajectories; the release's statistics cover "
            f"{norm_stats['num_transitions']} of {norm_stats['num_trajectories']}"
        )
    ours = {"proprio": normalization_statistics(states), "action": normalization_statistics(_openvla_gripper(actions))}
    return {
        f"{block}.{stat}": float(np.max(np.abs(np.asarray(ours[block][stat]) - np.asarray(norm_stats[block][stat]))))
        for block in ("proprio", "action")
        for stat in ("mean", "std", "min", "max", "q01", "q99")
    }
