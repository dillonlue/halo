"""Split assignment is a stable function of the id and the seed, a stratified one cuts every stratum in the same
proportions, splits never share a trajectory or an isolated scene, and a split read back raises when a manifest file
changed."""

import json

import pytest

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.datasets.splits import (
    assign_splits,
    assign_stratified_splits,
    parse_split_fractions,
    read_split,
    scene_key,
    verify_split_isolation,
    write_split_manifests,
)
from tests.common.repo import load_script_module
from tests.common.robocasa_exports import build_export, write_export


def test_assignment_is_deterministic_and_stable_under_additions():
    ids = [f"ep-{i:04d}" for i in range(400)]
    first = assign_splits(ids, {"train": 0.8, "validation": 0.2}, seed=3)
    assert first == assign_splits(list(reversed(ids)), {"train": 0.8, "validation": 0.2}, seed=3)
    grown = assign_splits([*ids, *(f"new-{i}" for i in range(50))], {"train": 0.8, "validation": 0.2}, seed=3)
    assert set(first["validation"]) <= set(grown["validation"])
    assert 60 <= len(first["validation"]) <= 100
    assert first != assign_splits(ids, {"train": 0.8, "validation": 0.2}, seed=4)


def test_grouped_ids_share_their_group_s_split():
    ids = [f"ep-{i:04d}" for i in range(60)]
    groups = {trajectory_id: f"scene-{i % 6}" for i, trajectory_id in enumerate(ids)}
    splits = assign_splits(ids, {"train": 0.5, "heldout": 0.5}, seed=1, groups=groups)
    split_of = {trajectory_id: name for name, members in splits.items() for trajectory_id in members}
    assert all(len({split_of[t] for t in ids if groups[t] == scene}) == 1 for scene in set(groups.values()))
    assert all(splits.values())
    with pytest.raises(ValueError, match="have no group"):
        assign_splits(ids, {"train": 1.0}, seed=1, groups={})


@pytest.mark.parametrize("fractions", [{"train": 0.7, "validation": 0.2}, {"train": 1.2, "validation": -0.2}, {}])
def test_fractions_must_be_a_distribution(fractions):
    with pytest.raises(ValueError, match="sum to 1"):
        assign_splits(["a"], fractions, seed=0)


def test_a_stratified_split_cuts_every_stratum_in_proportion():
    sizes = {"task-a": 45, "task-b": 10, "task-c": 3}
    ids = [f"{task}-{i:03d}" for task, size in sizes.items() for i in range(size)]
    strata = {trajectory_id: trajectory_id.rsplit("-", 1)[0] for trajectory_id in ids}
    fractions = {"train": 0.8, "validation": 0.1, "test": 0.1}
    splits = assign_stratified_splits(ids, strata, fractions, seed=0)
    counts = {task: tuple(sum(strata[t] == task for t in splits[name]) for name in fractions) for task in sizes}
    # Largest remainder: 45 -> 36, 4.5, 4.5; 10 -> 8, 1, 1; 3 -> 2.4, 0.3, 0.3.
    assert counts == {"task-a": (36, 5, 4), "task-b": (8, 1, 1), "task-c": (3, 0, 0)}
    assert sorted(t for members in splits.values() for t in members) == sorted(ids)
    assert splits == assign_stratified_splits(list(reversed(ids)), strata, fractions, seed=0)
    reseeded = assign_stratified_splits(ids, strata, fractions, seed=1)
    assert reseeded["validation"] != splits["validation"]
    with pytest.raises(ValueError, match="have no stratum"):
        assign_stratified_splits(ids, {}, fractions, seed=0)
    with pytest.raises(ValueError, match="sum to 1"):
        assign_stratified_splits(ids, strata, {"train": 0.8}, seed=0)


def test_split_fractions_parse_in_order():
    assert list(parse_split_fractions("train=0.8, heldout=0.2").items()) == [("train", 0.8), ("heldout", 0.2)]


@pytest.fixture
def store(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    for index in range(6):
        payload, frames = build_export(episode_index=index, seed=index)
        trajectory = build_demonstration(
            write_export(tmp_path / "exports", payload, frames), store.images, scene_split="target"
        )
        store.write(trajectory)
    return store


def test_a_trajectory_in_two_splits_is_refused(store):
    ids = store.trajectory_ids()
    with pytest.raises(ValueError, match="is in both 'train' and 'heldout'"):
        verify_split_isolation(store, {"train": ids[:4], "heldout": ids[3:]})


def test_isolated_splits_share_no_scene(store):
    ids = store.trajectory_ids()
    by_layout = {}
    for trajectory_id in ids:
        by_layout.setdefault(store.read(trajectory_id).episode.scene["layout_id"], []).append(trajectory_id)
    assert len(by_layout) == 3
    layouts = sorted(by_layout)
    held_out = by_layout[layouts[0]]
    rest = [t for t in ids if t not in held_out]
    verify_split_isolation(store, {"train": rest, "heldout": held_out}, isolate_scenes=["heldout"])
    mixed = [*held_out[:1], *rest]
    with pytest.raises(ValueError, match="shares scenes"):
        verify_split_isolation(store, {"train": mixed, "heldout": held_out[1:]}, isolate_scenes=["heldout"])


def test_an_isolated_split_is_drawn_by_scene_so_ingestion_passes_its_own_check(tmp_path, monkeypatch, capsys):
    """Twelve episodes over three scenes: hashing their ids scatters every scene over both splits."""
    ingest = load_script_module("scripts/before_training/ingest_robocasa_demonstrations.py")
    for index in range(12):
        write_export(tmp_path / "exports", *build_export(episode_index=index, seed=index))
    monkeypatch.chdir(tmp_path)
    arguments = ["exports", "--store", "store", "--manifest-dir", "manifests", "--scene-split", "target"]
    # Seed 1 draws one of the three scenes into heldout.
    split_arguments = ["--splits", "train=0.5,heldout=0.5", "--seed", "1", "--isolate-scenes", "heldout"]
    assert ingest.main([*arguments, *split_arguments]) == 0
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    store = TrajectoryStore(tmp_path / "store")
    scenes = {
        name: {scene_key(t) for t in read_split(store, tmp_path / "manifests" / f"{name}.json")}
        for name in ("train", "heldout")
    }
    assert scenes["train"] and scenes["heldout"] and not scenes["train"] & scenes["heldout"]
    assert sum(split["trajectories"] for split in summary["splits"].values()) == 12


def test_isolating_a_split_that_does_not_exist_is_refused(store):
    with pytest.raises(ValueError, match="names \\['heldout'\\], which are not splits"):
        verify_split_isolation(store, {"train": store.trajectory_ids()}, isolate_scenes=["heldout"])


def test_manifests_pin_the_split_files(store, tmp_path):
    ids = store.trajectory_ids()
    manifests = write_split_manifests(
        store, {"train": ids[:4], "validation": ids[4:]}, tmp_path / "manifests", metadata={"source": "test"}
    )
    assert [len(m.entries) for m in manifests.values()] == [4, 2]
    restored = list(read_split(store, tmp_path / "manifests" / "validation.json"))
    assert [t.trajectory_id for t in restored] == ids[4:]

    path = store.path(ids[4])
    data = json.loads(path.read_text())
    data["data"]["provenance"]["episode_index"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no longer matches"):
        list(read_split(store, tmp_path / "manifests" / "validation.json"))


def test_manifests_over_a_store_at_a_relative_path(tmp_path, monkeypatch):
    """A store opened as ``--store data/store`` names its files relative to the working directory."""
    monkeypatch.chdir(tmp_path)
    store = TrajectoryStore("data/store")
    payload, frames = build_export()
    store.write(
        build_demonstration(write_export(tmp_path / "exports", payload, frames), store.images, scene_split="target")
    )
    ids = store.trajectory_ids()
    manifests = write_split_manifests(store, {"train": ids}, tmp_path / "manifests", metadata={})
    assert [entry.path for entry in manifests["train"].entries] == [f"trajectories/{ids[0]}.json"]
    assert [t.trajectory_id for t in read_split(store, tmp_path / "manifests" / "train.json")] == ids


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
