"""A synthetic LeRobot v3.0 LIBERO image dataset on disk, laid out as ``lerobot/libero_*_image`` is, for the LIBERO
ingestion tests: tasks in another order than the benchmark's, PNG frames in parquet, float32 state and action rows,
and episodes spread over several data files."""

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from halo.robotics.datasets.libero_demonstrations import (
    LEROBOT_LIBERO_CAMERAS,
    LIBERO_BENCHMARK_TASKS,
    benchmark_language,
)

FRAME_SHAPE = (6, 8, 3)
FPS = 10
# Dataset task index -> benchmark task id, three of LIBERO-Object's tasks in the dataset's own order.
DATASET_TASKS = {0: 9, 1: 4, 2: 1}


@dataclass
class LiberoFixture:
    """What the fixture wrote, per episode index: its dataset task index, frames per camera column, states, actions."""

    root: Path
    tasks: dict[int, int] = field(default_factory=dict)
    frames: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    states: dict[int, np.ndarray] = field(default_factory=dict)
    actions: dict[int, np.ndarray] = field(default_factory=dict)


def _png(frame: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return buffer.getvalue()


def write_lerobot_libero(
    root: Path, *, episodes_per_task: int = 4, lengths: tuple[int, ...] = (3, 5, 7), files: int = 2, seed: int = 0
) -> LiberoFixture:
    """``episodes_per_task`` episodes of each of :data:`DATASET_TASKS`, interleaved by task, each task's lengths
    cycling through ``lengths``, written over ``files`` data files."""
    rng = np.random.default_rng(seed)
    fixture = LiberoFixture(root=root)
    count = episodes_per_task * len(DATASET_TASKS)
    for episode_index in range(count):
        length = lengths[(episode_index // len(DATASET_TASKS)) % len(lengths)]
        fixture.tasks[episode_index] = episode_index % len(DATASET_TASKS)
        fixture.frames[episode_index] = {
            key: rng.integers(0, 256, size=(length, *FRAME_SHAPE), dtype=np.uint8) for key in LEROBOT_LIBERO_CAMERAS
        }
        fixture.states[episode_index] = rng.normal(size=(length, 8)).astype(np.float32)
        actions = rng.uniform(-0.9, 0.9, size=(length, 7)).astype(np.float32)
        actions[:, 6] = rng.choice([-1.0, 1.0], size=length)
        fixture.actions[episode_index] = actions
    instructions = {
        index: benchmark_language(LIBERO_BENCHMARK_TASKS["libero_object"][task_id])
        for index, task_id in DATASET_TASKS.items()
    }
    (root / "meta").mkdir(parents=True)
    pq.write_table(
        pa.table({"task_index": list(instructions), "task": list(instructions.values())}),
        root / "meta" / "tasks.parquet",
    )
    episodes_dir = root / "meta" / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": list(range(count)),
                "length": [len(fixture.actions[e]) for e in range(count)],
                "tasks": [[instructions[fixture.tasks[e]]] for e in range(count)],
            }
        ),
        episodes_dir / "file-000.parquet",
    )
    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    index = 0
    for file_index, chunk in enumerate(np.array_split(np.arange(count), files)):
        columns: dict[str, list] = {key: [] for key in LEROBOT_LIBERO_CAMERAS}
        columns.update({name: [] for name in ("observation.state", "action", "timestamp", "frame_index")})
        columns.update({name: [] for name in ("episode_index", "index", "task_index")})
        for episode_index in chunk.tolist():
            for t in range(len(fixture.actions[episode_index])):
                for key in LEROBOT_LIBERO_CAMERAS:
                    frame = fixture.frames[episode_index][key][t]
                    columns[key].append({"bytes": _png(frame), "path": f"frame_{index:06d}.png"})
                columns["observation.state"].append(fixture.states[episode_index][t].tolist())
                columns["action"].append(fixture.actions[episode_index][t].tolist())
                columns["timestamp"].append(t / FPS)
                columns["frame_index"].append(t)
                columns["episode_index"].append(episode_index)
                columns["index"].append(index)
                columns["task_index"].append(fixture.tasks[episode_index])
                index += 1
        image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        schema = pa.schema(
            [(key, image) for key in LEROBOT_LIBERO_CAMERAS]
            + [("observation.state", pa.list_(pa.float32())), ("action", pa.list_(pa.float32()))]
            + [("timestamp", pa.float32())]
            + [(name, pa.int64()) for name in ("frame_index", "episode_index", "index", "task_index")]
        )
        pq.write_table(pa.table(columns, schema=schema), data_dir / f"file-{file_index:03d}.parquet")
    features = {key: {"dtype": "image", "shape": list(FRAME_SHAPE)} for key in LEROBOT_LIBERO_CAMERAS}
    features["observation.state"] = {"dtype": "float32", "shape": [8]}
    features["action"] = {"dtype": "float32", "shape": [7]}
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "total_episodes": count,
        "total_frames": index,
        "total_tasks": len(DATASET_TASKS),
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    return fixture
