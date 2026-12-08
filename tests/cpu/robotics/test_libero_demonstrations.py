"""LeRobot LIBERO episodes become demonstrations only when every check holds: tasks map to the benchmark by their
instruction, frames are stored top-down so mirroring restores the dataset's pixels, actions keep their bits, and the
split manifests record the dataset, the conventions and statistics of the train split alone, the same bytes on every
run."""

import dataclasses
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from halo.robotics.artifacts import ImageStore, TrajectoryStore, read_manifest
from halo.robotics.datasets.libero_demonstrations import (
    LEROBOT_LIBERO_DATASETS,
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_BENCHMARK_TASKS,
    benchmark_language,
    build_libero_demonstration,
    read_episode_rows,
    read_lerobot_libero,
    release_statistics_deviation,
    resolve_benchmark_tasks,
)
from halo.robotics.datasets.normalization_statistics import normalization_statistics
from halo.robotics.datasets.robocasa_demonstrations import DemonstrationError
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_BACKEND
from halo.robotics.policies.gem4.processing import orient_frame
from tests.common.lerobot_libero import DATASET_TASKS, write_lerobot_libero
from tests.common.repo import load_script_module

_REPO, _REVISION = LEROBOT_LIBERO_DATASETS["libero_object"]


@pytest.fixture
def fixture(tmp_path):
    return write_lerobot_libero(tmp_path / "dataset")


def _source(fixture):
    return read_lerobot_libero(fixture.root, repo=_REPO, revision=_REVISION, suite="libero_object")


def _episodes(fixture):
    source = _source(fixture)
    return source, {rows.episode_index: rows for path in source.data_files for rows in read_episode_rows(path)}


def test_the_benchmark_tables_cover_the_pinned_suites():
    assert set(LIBERO_BENCHMARK_TASKS) == set(LEROBOT_LIBERO_DATASETS) <= set(LIBERO_BACKEND.scene_splits)
    assert all(len(set(names)) == 10 for names in LIBERO_BENCHMARK_TASKS.values())
    assert benchmark_language("pick_up_the_milk_and_place_it_in_the_basket") == (
        "pick up the milk and place it in the basket"
    )


def test_tasks_map_to_the_benchmark_by_instruction_not_by_dataset_order(fixture, tmp_path):
    source, episodes = _episodes(fixture)
    assert {index: task.task_id for index, task in source.tasks.items()} == DATASET_TASKS
    for episode_index, rows in episodes.items():
        trajectory = build_libero_demonstration(source, rows, ImageStore(tmp_path / "images"))
        task_id = DATASET_TASKS[fixture.tasks[episode_index]]
        assert trajectory.episode.task == LIBERO_BENCHMARK_TASKS["libero_object"][task_id]
        assert trajectory.episode.scene == {"suite": "libero_object", "task_id": task_id, "init_state_id": None}
        assert trajectory.trajectory_id.startswith(f"libero_object-task{task_id:02d}-")
        assert {t.observation.instruction for t in trajectory.transitions} == {
            benchmark_language(trajectory.episode.task)
        }


def test_an_instruction_off_the_benchmark_or_named_twice_is_refused():
    milk = "pick up the milk and place it in the basket"
    assert resolve_benchmark_tasks("libero_object", {0: milk})[0].task_id == 7
    with pytest.raises(ValueError, match="is no libero_object benchmark task"):
        resolve_benchmark_tasks("libero_object", {0: milk.upper()})
    with pytest.raises(ValueError, match="several dataset tasks name one"):
        resolve_benchmark_tasks("libero_object", {0: milk, 1: milk})
    with pytest.raises(ValueError, match="is no libero_spatial benchmark task"):
        resolve_benchmark_tasks("libero_spatial", {0: milk})


def test_a_demonstration_keeps_mirrored_frames_named_state_and_exact_actions(fixture, tmp_path):
    source, episodes = _episodes(fixture)
    images = ImageStore(tmp_path / "images")
    rows = episodes[4]
    trajectory = build_libero_demonstration(source, rows, images)
    assert trajectory.source == "demonstration" and trajectory.success and trajectory.episode.seed is None
    assert trajectory.action_spec == LIBERO_ACTION_SPEC and trajectory.initial_state_digest is None
    assert [t.success for t in trajectory.transitions] == [False] * (len(rows.actions) - 1) + [True]
    assert [t.executed_action for t in trajectory.transitions] == [tuple(map(float, a)) for a in fixture.actions[4]]
    sizes = [size for _, size in LEROBOT_LIBERO_STATE_LAYOUT]
    for t, transition in enumerate(trajectory.transitions):
        recorded = fixture.frames[4]
        for ref, key in zip(transition.observation.images, recorded, strict=True):
            stored = images.get(ref)
            np.testing.assert_array_equal(stored, recorded[key][t][:, ::-1])
            np.testing.assert_array_equal(orient_frame(stored, "mirror"), recorded[key][t])
        state = np.concatenate([transition.observation.state[key] for key, _ in LEROBOT_LIBERO_STATE_LAYOUT])
        np.testing.assert_array_equal(state, fixture.states[4][t])
        assert [len(transition.observation.state[key]) for key, _ in LEROBOT_LIBERO_STATE_LAYOUT] == sizes
        assert transition.observation.sim_time is None
    assert trajectory.provenance["revision"] == _REVISION and trajectory.provenance["episode_index"] == 4
    assert trajectory.provenance["frame_orientation"] == "mirror"


def _png(shape):
    buffer = io.BytesIO()
    Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _shifted_frames(rows):
    return dataclasses.replace(rows, frame_indices=rows.frame_indices + (np.arange(len(rows.frame_indices)) >= 2))


def _two_tasks(rows):
    return dataclasses.replace(rows, task_indices=np.r_[rows.task_indices[:-1], (rows.task_indices[-1] + 1) % 3])


def _short(rows):
    return dataclasses.replace(
        rows,
        **{name: getattr(rows, name)[:-1] for name in ("task_indices", "frame_indices", "timestamps", "states")},
        actions=rows.actions[:-1],
        frames={key: frames[:-1] for key, frames in rows.frames.items()},
    )


def _out_of_bounds(rows):
    actions = rows.actions.copy()
    actions[1, 0] = 1.5
    return dataclasses.replace(rows, actions=actions)


def _non_finite_state(rows):
    states = rows.states.copy()
    states[0, 0] = np.nan
    return dataclasses.replace(rows, states=states)


def _undecodable_frame(rows):
    frames = {key: list(values) for key, values in rows.frames.items()}
    frames["observation.images.image"][2] = b"\x89PNG\r\n\x1a\n truncated"
    return dataclasses.replace(rows, frames=frames)


def _resized_frame(rows):
    frames = {key: list(values) for key, values in rows.frames.items()}
    frames["observation.images.wrist_image"][1] = _png((4, 4, 3))
    return dataclasses.replace(rows, frames=frames)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (_shifted_frames, "frame_index is not 0..n-1"),
        (lambda rows: dataclasses.replace(rows, timestamps=rows.timestamps * 2), "leave the 10.0 fps grid"),
        (_short, "rows, the episode metadata"),
        (_two_tasks, "name no one dataset task"),
        (_out_of_bounds, "out of bounds"),
        (_non_finite_state, "non-finite"),
        (_resized_frame, "wrist_image step 1 frame is \\(4, 4, 3\\), info.json declares"),
        (_undecodable_frame, "observation.images.image step 2 frame does not decode"),
    ],
)
def test_a_broken_episode_is_refused_by_name(fixture, tmp_path, mutation, message):
    source, episodes = _episodes(fixture)
    with pytest.raises(DemonstrationError, match=message) as error:
        build_libero_demonstration(source, mutation(episodes[1]), ImageStore(tmp_path / "images"))
    assert "episode 1" in str(error.value)


def test_an_episode_whose_task_disagrees_with_its_metadata_is_refused(fixture, tmp_path):
    source, episodes = _episodes(fixture)
    source = dataclasses.replace(source, episode_tasks={**source.episode_tasks, 2: ("open the fridge",)})
    with pytest.raises(DemonstrationError, match="episode metadata names"):
        build_libero_demonstration(source, episodes[2], ImageStore(tmp_path / "images"))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda info: info.update(codebase_version="v2.1"), "this reader takes v3.0"),
        (lambda info: info["features"]["observation.state"].update(shape=[9]), "observation.state"),
        (lambda info: info["features"]["action"].update(dtype="float64"), "'action'"),
        (lambda info: info.update(total_frames=info["total_frames"] + 1), "info.json declares"),
    ],
)
def test_a_dataset_off_the_expected_layout_is_refused(fixture, edit, message):
    path = fixture.root / "meta" / "info.json"
    info = json.loads(path.read_text())
    edit(info)
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=message):
        _source(fixture)


def test_a_dataset_task_off_the_suite_is_refused(fixture):
    pq.write_table(pa.table({"task_index": [0], "task": ["fold the towel"]}), fixture.root / "meta" / "tasks.parquet")
    with pytest.raises(ValueError, match="'fold the towel' is no libero_object benchmark task"):
        _source(fixture)


def _ingest(monkeypatch, fixture, out, *arguments):
    ingest = load_script_module("scripts/before_training/ingest_libero_demonstrations.py")
    monkeypatch.setattr(ingest, "snapshot_download", lambda repo, **kwargs: str(fixture.root))
    store, manifests = out / "store", out / "manifests"
    # Four episodes per task: the default 0.9/0.1 would leave validation empty.
    splits = ["--splits", "train=0.75,validation=0.25"]
    argv = ["libero_object", "--store", str(store), "--manifest-dir", str(manifests), *splits, *arguments]
    assert ingest.main(argv) == 0
    return TrajectoryStore(store), {
        name: read_manifest(manifests / f"{name}.json") for name in ("train", "validation")
    }


def test_ingestion_records_the_dataset_its_conventions_and_per_task_splits(fixture, tmp_path, monkeypatch, capsys):
    _, manifests = _ingest(monkeypatch, fixture, tmp_path / "run")
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["ingested"] == 12 and summary["refused"] == 0
    metadata = manifests["validation"].metadata
    assert metadata["split"] == "validation" and metadata["trajectories"] == 3
    assert metadata["dataset"] == {"repo": _REPO, "revision": _REVISION, "suite": "libero_object", "fps_label": 10.0}
    assert [(t["task_id"], t["dataset_task_index"], t["episodes"]) for t in metadata["tasks"]] == [
        (1, 2, {"train": 3, "validation": 1}),
        (4, 1, {"train": 3, "validation": 1}),
        (9, 0, {"train": 3, "validation": 1}),
    ]
    assert metadata["frames"]["orientation"] == "mirror"
    assert metadata["frames"]["cameras"]["observation.images.wrist_image"] == "robot0_eye_in_hand"
    assert metadata["action_spec"] == LIBERO_ACTION_SPEC.name
    assert metadata["assignment"] == {
        "unit": "trajectory",
        "stratified_by": "task_id",
        "seed": 0,
        "fractions": {"train": 0.75, "validation": 0.25},
    }
    assert metadata["normalization"] == manifests["train"].metadata["normalization"]


def _split_rows(store, path):
    transitions = [t for trajectory in read_split(store, path) for t in trajectory.transitions]
    states = [
        np.concatenate([t.observation.state[key] for key, _ in LEROBOT_LIBERO_STATE_LAYOUT]) for t in transitions
    ]
    actions = [t.executed_action for t in transitions]
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def test_statistics_come_from_the_train_split_alone(fixture, tmp_path, monkeypatch):
    store, manifests = _ingest(monkeypatch, fixture, tmp_path / "run")
    recorded = manifests["train"].metadata["normalization"]
    states, actions = _split_rows(store, tmp_path / "run" / "manifests" / "train.json")
    assert recorded["state"] == normalization_statistics(states)
    assert recorded["action"] == normalization_statistics(actions)
    _, held_out = _split_rows(store, tmp_path / "run" / "manifests" / "validation.json")
    assert recorded["action"] != normalization_statistics(np.concatenate([actions, held_out]))


def test_manifests_are_the_same_bytes_on_every_run(fixture, tmp_path, monkeypatch):
    _, first = _ingest(monkeypatch, fixture, tmp_path / "first")
    _, again = _ingest(monkeypatch, fixture, tmp_path / "again", "--workers", "2")
    _, reseeded = _ingest(monkeypatch, fixture, tmp_path / "reseeded", "--seed", "1")
    assert {n: m.digest for n, m in first.items()} == {n: m.digest for n, m in again.items()}
    assert first["validation"].entries != reseeded["validation"].entries


def _release_block(states, actions, trajectories):
    """A ``norm_stats`` block computed as GEM-4's release was: float32 sums, percentiles interpolated in float64, over
    OpenVLA's converted gripper."""
    openvla_actions = np.concatenate([actions[:, :6], 1 - np.clip(actions[:, 6:], 0, 1)], axis=1)
    block = {"num_transitions": len(states), "num_trajectories": trajectories}
    for name, values in (("proprio", states), ("action", openvla_actions)):
        block[name] = {
            "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(),
            "min": values.min(0).tolist(),
            "max": values.max(0).tolist(),
            "q01": np.quantile(values.astype(np.float64), 0.01, axis=0).tolist(),
            "q99": np.quantile(values.astype(np.float64), 0.99, axis=0).tolist(),
        }
    return block


def test_release_statistics_deviation_reads_openvla_s_gripper_and_counts():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(500, 8)).astype(np.float32)
    actions = rng.uniform(-0.9, 0.9, size=(500, 7)).astype(np.float32)
    actions[:, 6] = rng.choice([-1.0, 1.0], size=500)
    block = _release_block(states, actions, 4)
    assert set(release_statistics_deviation(states, actions, 4, block).values()) == {0.0}
    block["action"]["q99"][6] += 0.25
    assert release_statistics_deviation(states, actions, 4, block)["action.q99"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="cover 500 of 4"):
        release_statistics_deviation(states, actions, 3, block)


def test_release_meta_is_compared_over_the_whole_suite(fixture, tmp_path, monkeypatch, capsys):
    # Episode order, the order the release summed in; the ingestion sorts its ids by task instead.
    states = np.concatenate([fixture.states[e] for e in sorted(fixture.states)])
    actions = np.concatenate([fixture.actions[e] for e in sorted(fixture.actions)])
    key = "libero_object_no_noops"
    meta = {"cfg": {"data": {"unnorm_key": key}}, "norm_stats": {key: _release_block(states, actions, 12)}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    _ingest(monkeypatch, fixture, tmp_path / "run", "--release-meta", str(tmp_path / "meta.json"))
    deviation = json.loads(capsys.readouterr().out.splitlines()[-1])["release_deviation"]
    assert len(deviation) == 12 and set(deviation.values()) == {0.0}


def _set_cell(path, column, episode_index, frame_index, value):
    table = pq.read_table(path)
    cells = table[column].to_pylist()
    keys = list(zip(table["episode_index"].to_pylist(), table["frame_index"].to_pylist(), strict=True))
    cells[keys.index((episode_index, frame_index))] = value
    field = table.schema.get_field_index(column)
    pq.write_table(table.set_column(field, column, pa.array(cells, type=table.schema.field(column).type)), path)


def test_a_refused_episode_is_printed_and_left_out_of_every_split(fixture, tmp_path, monkeypatch, capsys):
    action = fixture.actions[1][1].tolist()
    _set_cell(fixture.root / "data" / "chunk-000" / "file-000.parquet", "action", 1, 1, [1.5, *action[1:]])
    _, manifests = _ingest(monkeypatch, fixture, tmp_path / "run")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["episode_index"] for e in events if e["event"] == "refused"] == [1]
    assert (events[-1]["ingested"], events[-1]["refused"]) == (11, 1)
    stored = [entry.path for manifest in manifests.values() for entry in manifest.entries]
    assert len(stored) == 11 and not any(path.endswith("-000001.json") for path in stored)


def test_an_episode_the_data_files_lack_stops_the_run(fixture, tmp_path, monkeypatch):
    episodes = fixture.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(episodes)
    extra = {"episode_index": 12, "length": 3, "tasks": table["tasks"][0].as_py()}
    pq.write_table(pa.Table.from_pylist([*table.to_pylist(), extra], schema=table.schema), episodes)
    info_path = fixture.root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=info["total_episodes"] + 1, total_frames=info["total_frames"] + 3)
    info_path.write_text(json.dumps(info))
    with pytest.raises(SystemExit, match=r"hold no rows of episodes \[12\]"):
        _ingest(monkeypatch, fixture, tmp_path / "run")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
