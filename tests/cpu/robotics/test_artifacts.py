"""Frames, tensors, trajectories and manifests are stored by content: the same bytes give the same name, stored records
never change in place, and a file changed behind the store's back raises on read."""

import dataclasses
import io
import json

import numpy as np
import pytest
import safetensors.numpy
from PIL import Image

from halo.checkpoint.atomic import create_staged_file
from halo.robotics import artifacts
from halo.robotics.artifacts import (
    ImageStore,
    TensorStore,
    TrajectoryStore,
    build_manifest,
    canonical_json,
    pixel_digest,
    read_manifest,
    tensor_digest,
    trajectory_identity,
    verify_manifest,
    write_manifest,
)
from halo.robotics.schema import to_json_dict
from tests.common.robot_episodes import (
    TEST_ACTION_SPEC,
    build_demonstration,
    build_flow_rollout,
    build_policy_rollout,
)


def _frame(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(16, 12, 3), dtype=np.uint8)


def test_frames_are_named_by_their_pixels(tmp_path):
    store = ImageStore(tmp_path)
    first = store.put(_frame(), "agentview")
    assert store.put(_frame(), "wrist").digest == first.digest
    assert store.put(_frame(1), "agentview").digest != first.digest
    np.testing.assert_array_equal(store.get(first), _frame())


def test_digest_covers_the_shape_not_only_the_bytes():
    frame = _frame()
    assert pixel_digest(frame) != pixel_digest(np.ascontiguousarray(frame.reshape(12, 16, 3)))


def test_non_uint8_frames_are_refused(tmp_path):
    with pytest.raises(ValueError, match="uint8 HxWx3"):
        ImageStore(tmp_path).put(_frame().astype(np.float32), "agentview")


def test_a_swapped_frame_file_raises_on_read(tmp_path):
    store = ImageStore(tmp_path)
    ref, other = store.put(_frame(0), "agentview"), store.put(_frame(1), "agentview")
    store.path(ref).write_bytes(store.path(other).read_bytes())
    with pytest.raises(ValueError, match="store was modified"):
        store.get(ref)


def test_trajectory_store_round_trips_and_lists(tmp_path):
    store = TrajectoryStore(tmp_path)
    rollout, demo = build_policy_rollout(store.images), build_demonstration(store.images)
    store.write(rollout)
    store.write(demo)
    assert store.trajectory_ids() == ["demo-0", "rollout-0"]
    assert store.read("rollout-0") == rollout
    assert list(store) == [demo, rollout]
    for ref in store.read("rollout-0").image_refs():
        store.images.get(ref)


def test_rewriting_the_same_trajectory_is_a_no_op_and_changing_it_raises(tmp_path):
    store = TrajectoryStore(tmp_path)
    rollout = build_policy_rollout(store.images)
    first = store.write(rollout)
    assert store.write(rollout) == first
    changed = build_policy_rollout(store.images, success=False)
    with pytest.raises(FileExistsError, match="immutable"):
        store.write(changed)


def test_a_record_the_reader_would_refuse_is_never_stored(tmp_path):
    """The store is immutable, so a file written from a float step index would block the id for good."""
    store = TrajectoryStore(tmp_path)
    demo = build_demonstration(store.images)
    bad = dataclasses.replace(demo, termination=dataclasses.replace(demo.termination, step_index=2.0))
    with pytest.raises(TypeError, match="termination.step_index: expected an integer"):
        store.write(bad)
    assert not store.path(demo.trajectory_id).exists()
    store.write(demo)
    assert store.read(demo.trajectory_id) == demo


@pytest.mark.parametrize("same_content", [True, False])
def test_a_writer_that_loses_a_race_for_a_new_id_keeps_the_winner(tmp_path, monkeypatch, same_content):
    """Both writers find the id free; the one that publishes second compares against the first instead of replacing
    it."""
    store = TrajectoryStore(tmp_path)
    rollout = build_policy_rollout(store.images)
    destination = store.path(rollout.trajectory_id)
    winner = canonical_json(
        to_json_dict(rollout if same_content else build_policy_rollout(store.images, success=False))
    )

    def stage_after_the_winner_publishes(directory, filename):
        # The winner publishes the trajectory file once this writer has claimed the rollout's identity.
        if filename == destination.name:
            destination.write_bytes(winner)
        return create_staged_file(directory, filename)

    monkeypatch.setattr(artifacts, "create_staged_file", stage_after_the_winner_publishes)
    if same_content:
        assert store.write(rollout) == destination
    else:
        with pytest.raises(FileExistsError, match="immutable"):
            store.write(rollout)
    assert destination.read_bytes() == winner
    assert [p.name for p in destination.parent.iterdir()] == [destination.name]
    claims = [path for path in (tmp_path / "identities").rglob("*") if path.is_file()]
    assert len(claims) == same_content, "a write refused as immutable keeps no identity claim"


def test_a_frame_another_writer_stored_first_is_kept_whatever_its_png_bytes(tmp_path, monkeypatch):
    """A frame is named by its pixels, so a concurrent writer's PNG of the same pixels, compressed differently, is
    as good as this one's."""
    store = ImageStore(tmp_path)
    frame = _frame()
    destination = store.path(store.put(frame, "agentview"))
    other_encoding = io.BytesIO()
    Image.fromarray(frame).save(other_encoding, format="PNG", compress_level=0)
    destination.unlink()

    def stage_after_the_winner_publishes(directory, filename):
        destination.write_bytes(other_encoding.getvalue())
        return create_staged_file(directory, filename)

    monkeypatch.setattr(artifacts, "create_staged_file", stage_after_the_winner_publishes)
    ref = store.put(frame, "agentview")
    assert destination.read_bytes() == other_encoding.getvalue()
    np.testing.assert_array_equal(store.get(ref), frame)


def test_an_integer_in_a_float_field_is_stored_as_a_float(tmp_path):
    """A record's bytes do not depend on whether its producer passed 20 or 20.0, so a trajectory read back from the
    store rewrites to the same file."""
    as_integers = dataclasses.replace(TEST_ACTION_SPEC, control_frequency_hz=20, low=(-1, -1, -1, -1))
    assert canonical_json(to_json_dict(as_integers)) == canonical_json(to_json_dict(TEST_ACTION_SPEC))
    store = TrajectoryStore(tmp_path)
    demo = build_demonstration(store.images)
    first = dataclasses.replace(demo.transitions[0], executed_action=(0, 0, 0, 1), reward_terms={"progress": 0})
    demo = dataclasses.replace(demo, action_spec=as_integers, transitions=(first, *demo.transitions[1:]))
    path = store.write(demo)
    assert store.write(store.read(demo.trajectory_id)) == path


def test_a_trajectory_with_unstored_frames_is_refused(tmp_path):
    rollout = build_policy_rollout(ImageStore(tmp_path / "elsewhere"))
    with pytest.raises(FileNotFoundError, match="frames not in"):
        TrajectoryStore(tmp_path / "store").write(rollout)


def _trace(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(4, 2, 6)).astype(np.float32)


def test_tensors_are_named_by_their_values_and_read_back(tmp_path):
    store = TensorStore(tmp_path)
    ref = store.put(_trace())
    assert (ref.dtype, ref.shape, ref.digest) == ("float32", (4, 2, 6), tensor_digest(_trace()))
    read = store.get(ref)
    assert read.dtype == np.float32 and read.shape == (4, 2, 6)
    np.testing.assert_array_equal(read, _trace())
    swapped_bytes = _trace().astype(">f4")
    strided = np.asfortranarray(_trace())
    assert store.put(swapped_bytes) == ref and store.put(strided) == ref
    assert len({ref.digest, store.put(_trace(1)).digest, tensor_digest(_trace().reshape(4, 12))}) == 3
    assert tensor_digest(_trace().astype(np.float64)) != ref.digest


def test_a_scalar_tensor_keeps_its_empty_shape(tmp_path):
    store = TensorStore(tmp_path)
    ref = store.put(np.float32(1.5))
    assert ref.shape == () and store.put(np.array(1.5, dtype=">f4")) == ref
    assert ref.digest != store.put(np.array([1.5], dtype=np.float32)).digest
    scalar = store.get(ref)
    assert scalar.shape == () and scalar == np.float32(1.5)


def test_equal_tensors_give_equal_file_bytes(tmp_path):
    first, second = TensorStore(tmp_path / "a"), TensorStore(tmp_path / "b")
    ref = first.put(_trace())
    assert second.put(_trace().astype(">f4")) == ref
    assert first.path(ref).read_bytes() == second.path(ref).read_bytes()
    assert first.path(ref) == tmp_path / "a" / ref.digest[:2] / f"{ref.digest}.safetensors"


@pytest.mark.parametrize(
    "stored",
    [
        lambda tensor: _trace(1),
        lambda tensor: tensor.astype(np.float64),
        lambda tensor: tensor.reshape(4, 12),
        lambda tensor: np.where(np.arange(tensor.size).reshape(tensor.shape) == 5, tensor + 1, tensor),
    ],
    ids=["swapped", "other-dtype", "other-shape", "one-value"],
)
def test_a_tensor_file_that_no_longer_holds_its_tensor_raises(tmp_path, stored):
    store = TensorStore(tmp_path)
    ref = store.put(_trace())
    store.path(ref).write_bytes(safetensors.numpy.save({"tensor": stored(_trace())}))
    with pytest.raises(ValueError, match="does not hold the float32 tensor .* the store was modified"):
        store.get(ref)


@pytest.mark.parametrize(
    "claimed", [{"dtype": "float64"}, {"shape": (4, 12)}, {"shape": (4, 2, 3)}], ids=["dtype", "shape", "size"]
)
def test_a_ref_that_misstates_its_tensor_raises(tmp_path, claimed):
    """The file holds the tensor the digest names, so only the dtype and shape checks catch a ref that misstates
    them."""
    store = TensorStore(tmp_path)
    ref = store.put(_trace())
    misstated = dataclasses.replace(ref, **claimed)
    assert store.path(misstated) == store.path(ref)
    with pytest.raises(ValueError, match="the store was modified"):
        store.get(misstated)


def test_a_tensor_no_ref_can_name_is_refused(tmp_path):
    store = TensorStore(tmp_path)
    with pytest.raises(ValueError, match="one of \\['float32', 'float64'\\], got int64"):
        store.put(np.arange(3))
    with pytest.raises(ValueError, match="finite values only"):
        store.put(np.array([0.0, np.nan], dtype=np.float32))
    assert not any(tmp_path.iterdir())


def test_a_trajectory_names_only_stored_tensors(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    elsewhere = build_flow_rollout(store.images, TensorStore(tmp_path / "elsewhere"))
    with pytest.raises(FileNotFoundError, match="names 8 tensors not in .*TensorStore.put"):
        store.write(elsewhere)
    rollout = build_flow_rollout(store.images, store.tensors)
    store.write(rollout)
    assert store.read(rollout.trajectory_id) == rollout
    for ref in store.read(rollout.trajectory_id).tensor_refs():
        assert store.tensors.path(ref).is_relative_to(tmp_path / "store" / "tensors")
        store.tensors.get(ref)


def test_a_rollout_the_store_holds_under_another_id_is_refused(tmp_path):
    store = TrajectoryStore(tmp_path)
    first = build_flow_rollout(store.images, store.tensors)
    path = store.write(first)
    assert store.write(store.read(first.trajectory_id)) == path
    copy = dataclasses.replace(first, trajectory_id="rollout-flow-copy")
    assert trajectory_identity(copy) == trajectory_identity(first)
    with pytest.raises(FileExistsError, match="'rollout-flow-copy' records the same rollout as 'rollout-flow'"):
        store.write(copy)
    assert store.trajectory_ids() == ["rollout-flow"]


def test_two_draws_from_one_start_are_two_rollouts(tmp_path):
    """Two flow draws differ in their noise, and two token draws that match token for token are still two draws."""
    store = TrajectoryStore(tmp_path)
    draws = [
        dataclasses.replace(build_flow_rollout(store.images, store.tensors, draw=draw), trajectory_id=f"flow-{draw}")
        for draw in (0, 1)
    ]
    tokens = build_policy_rollout(store.images)
    matching = [tokens, dataclasses.replace(tokens, trajectory_id="rollout-1")]
    assert draws[0].episode == draws[1].episode and draws[0].initial_state_digest == draws[1].initial_state_digest
    assert len({trajectory_identity(t) for t in draws + matching}) == 4
    for trajectory in draws + matching:
        store.write(trajectory)
    assert store.trajectory_ids() == ["flow-0", "flow-1", "rollout-0", "rollout-1"]


def test_a_failed_write_releases_the_identity_it_claimed(tmp_path):
    """Content refused under an id already holding other content stays writable under a fresh id."""
    store = TrajectoryStore(tmp_path)
    store.write(build_flow_rollout(store.images, store.tensors))
    second = build_flow_rollout(store.images, store.tensors, draw=1)
    with pytest.raises(FileExistsError, match="immutable"):
        store.write(second)
    store.write(dataclasses.replace(second, trajectory_id="rollout-flow-1"))
    assert store.trajectory_ids() == ["rollout-flow", "rollout-flow-1"]


def test_trajectory_ids_must_be_plain_file_names(tmp_path):
    with pytest.raises(ValueError, match="plain file name"):
        TrajectoryStore(tmp_path).path("../escape")


def test_manifest_pins_files_and_detects_changes(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "b.json").write_text("{}")
    (tmp_path / "a.txt").write_text("alpha")
    manifest = build_manifest(tmp_path, ["data/b.json", tmp_path / "a.txt"], "train", {"task": "CloseFridge"})
    assert [entry.path for entry in manifest.entries] == ["a.txt", "data/b.json"]
    verify_manifest(manifest, tmp_path)

    path = write_manifest(manifest, tmp_path / "manifest.json")
    restored = read_manifest(path)
    assert restored == manifest and restored.digest == manifest.digest

    (tmp_path / "a.txt").write_text("alphA")
    with pytest.raises(ValueError, match="a.txt: changed"):
        verify_manifest(manifest, tmp_path)
    (tmp_path / "data" / "b.json").unlink()
    with pytest.raises(ValueError, match="data/b.json: missing"):
        verify_manifest(manifest, tmp_path)


def test_manifest_digest_changes_with_any_entry(tmp_path):
    (tmp_path / "a.txt").write_text("alpha")
    first = build_manifest(tmp_path, ["a.txt"], "train", {})
    (tmp_path / "a.txt").write_text("beta")
    assert build_manifest(tmp_path, ["a.txt"], "train", {}).digest != first.digest
    assert (
        build_manifest(tmp_path, ["a.txt"], "eval", {}).digest
        != build_manifest(tmp_path, ["a.txt"], "train", {}).digest
    )


def test_manifest_refuses_paths_outside_its_root(tmp_path):
    (tmp_path / "outside.txt").write_text("x")
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "link.txt").symlink_to(tmp_path / "outside.txt")
    for path in ("../outside.txt", "link.txt"):
        with pytest.raises(ValueError, match="is not a file inside"):
            build_manifest(tmp_path / "root", [path], "train", {})


def test_a_manifest_keeps_the_linked_path_and_pins_what_it_names(tmp_path):
    (tmp_path / "a.json").write_text("alpha")
    (tmp_path / "b.json").write_text("beta")
    (tmp_path / "train.json").symlink_to("a.json")
    manifest = build_manifest(tmp_path, ["train.json"], "train", {})
    assert [entry.path for entry in manifest.entries] == ["train.json"]
    verify_manifest(manifest, tmp_path)
    (tmp_path / "train.json").unlink()
    (tmp_path / "train.json").symlink_to("b.json")
    with pytest.raises(ValueError, match="train.json: changed"):
        verify_manifest(manifest, tmp_path)


def test_canonical_json_is_order_independent_and_refuses_nan():
    assert canonical_json({"b": 1, "a": [1.5, "x"]}) == canonical_json({"a": [1.5, "x"], "b": 1})
    assert json.loads(canonical_json({"a": 1})) == {"a": 1}
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
