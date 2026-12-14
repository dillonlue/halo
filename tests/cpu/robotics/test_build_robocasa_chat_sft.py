"""The chat SFT builder writes each decision's frames into the dataset only after their digest check: a frame changed
in the store stops the build, and a built dataset keeps the verified pixels whatever later happens to the store."""

import datasets
import numpy as np
import pytest
from datasets.exceptions import DatasetGenerationError
from PIL import Image

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.datasets.splits import write_split_manifests
from scripts.before_training import build_robocasa_chat_sft
from scripts.before_training.build_robocasa_chat_sft import main
from tests.common.robocasa_exports import CAMERAS, build_export, write_export


@pytest.fixture
def split(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    payload, frames = build_export(length=11)
    exported = write_export(tmp_path / "exports", payload, frames)
    trajectory = build_demonstration(exported, store.images, scene_split="target")
    store.write(trajectory)
    write_split_manifests(store, {"train": [trajectory.trajectory_id]}, tmp_path / "manifests", metadata={})
    return store, trajectory, tmp_path / "manifests" / "train.json"


def _build(tmp_path, store, manifest):
    out = tmp_path / "data" / "train"
    argv = ["--store", str(store.root), "--manifest", str(manifest), "--out", str(out)]
    assert main([*argv, "--cameras", ",".join(CAMERAS), "--actions-per-decision", "4"]) == 0
    return out


def _decision_frames(store, trajectory, step):
    return [store.images.get(trajectory.transitions[step].observation.image(camera)) for camera in CAMERAS]


def test_the_dataset_keeps_the_verified_frames_after_the_store_changes(tmp_path, split):
    store, trajectory, manifest = split
    out = _build(tmp_path, store, manifest)
    expected = {step: _decision_frames(store, trajectory, step) for step in (0, 4, 8)}
    for path in store.images.root.rglob("*.png"):
        with Image.open(path) as stored:
            Image.fromarray(255 - np.asarray(stored)).save(path)
    rows = datasets.load_from_disk(str(out))
    assert rows["step_index"] == [0, 4, 8]
    for row in rows:
        assert len(row["images"]) == len(CAMERAS)
        for image, pixels in zip(row["images"], expected[row["step_index"]], strict=True):
            np.testing.assert_array_equal(np.asarray(image), pixels)


def test_the_dataset_and_its_record_appear_together(tmp_path, split, monkeypatch):
    store, _, manifest = split
    out = _build(tmp_path, store, manifest)
    assert (out / "robocasa_prompt.json").is_file()
    assert sorted(p.name for p in out.parent.iterdir()) == ["train"]

    def lose_the_manifest(path):
        raise OSError(f"{path} went away")

    monkeypatch.setattr(build_robocasa_chat_sft, "read_manifest", lose_the_manifest)
    with pytest.raises(OSError, match="went away"):
        _build(tmp_path / "second", store, manifest)
    assert not (tmp_path / "second" / "data" / "train").exists()


def test_a_frame_changed_in_the_store_stops_the_build(tmp_path, split):
    store, trajectory, manifest = split
    ref = trajectory.transitions[4].observation.image(CAMERAS[0])
    Image.fromarray(255 - store.images.get(ref)).save(store.images.path(ref))
    with pytest.raises(DatasetGenerationError) as error:
        _build(tmp_path, store, manifest)
    assert "does not hold the frame" in str(error.value.__cause__)
    assert not (tmp_path / "data" / "train").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
