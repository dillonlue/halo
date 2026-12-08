"""An action window holds the observation before step t and the H actions recorded from there, masked past the
episode's end and never filled with an invented action; windows are built per split, and one that reads another
split's trajectory, or steps past its own episode, is refused."""

import numpy as np
import pytest

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.action_windows import build_split_windows, verify_window_isolation
from halo.robotics.datasets.libero_demonstrations import (
    LEROBOT_LIBERO_DATASETS,
    build_libero_demonstration,
    read_episode_rows,
    read_lerobot_libero,
)
from halo.robotics.datasets.splits import assign_stratified_splits, write_split_manifests
from halo.robotics.policies.demonstrated_decisions import ActionWindow, build_action_windows
from halo.robotics.policies.policy_base import DecisionContext, RobotPolicyBase
from tests.common.lerobot_libero import write_lerobot_libero


@pytest.fixture
def split_store(tmp_path):
    repo, revision = LEROBOT_LIBERO_DATASETS["libero_object"]
    fixture = write_lerobot_libero(tmp_path / "dataset")
    source = read_lerobot_libero(fixture.root, repo=repo, revision=revision, suite="libero_object")
    store = TrajectoryStore(tmp_path / "store")
    strata = {}
    for path in source.data_files:
        for rows in read_episode_rows(path):
            trajectory = build_libero_demonstration(source, rows, store.images)
            store.write(trajectory)
            strata[trajectory.trajectory_id] = trajectory.episode.task
    splits = assign_stratified_splits(sorted(strata), strata, {"train": 0.75, "validation": 0.25}, seed=0)
    write_split_manifests(store, splits, tmp_path / "manifests", metadata={})
    return store, splits, {name: tmp_path / "manifests" / f"{name}.json" for name in splits}


def _shown(observation):
    return DecisionContext(instruction=observation.instruction, observations=(observation,), feedback=())


def _trajectory_of_length(store, length):
    return next(t for t in store if len(t.transitions) == length)


def test_windows_mask_the_steps_past_the_episode_end(split_store):
    store, _, _ = split_store
    trajectory = _trajectory_of_length(store, 5)
    recorded = np.asarray([t.executed_action for t in trajectory.transitions])
    windows = list(build_action_windows(trajectory, policy_class=RobotPolicyBase, chunk_len=4))
    assert [w.step_index for w in windows] == [0, 1, 2, 3, 4]
    assert [w.target_mask.tolist() for w in windows] == [
        [True] * 4,
        [True] * 4,
        [True, True, True, False],
        [True, True, False, False],
        [True, False, False, False],
    ]
    for window in windows:
        steps = int(window.target_mask.sum())
        np.testing.assert_array_equal(window.actions[:steps], recorded[window.step_index : window.step_index + steps])
        assert not window.actions[steps:].any()
        assert window.context.observations == (trajectory.transitions[window.step_index].observation,)
    longer = list(build_action_windows(trajectory, policy_class=RobotPolicyBase, chunk_len=8, stride=2))
    assert [(w.step_index, int(w.target_mask.sum())) for w in longer] == [(0, 5), (2, 3), (4, 1)]


def test_a_masked_row_must_hold_no_action():
    """Padding by repeating the last action, as a flat frame index clamped at the episode's end does, is refused."""
    actions = np.tile(np.linspace(-0.5, 0.5, 7), (3, 1))
    with pytest.raises(ValueError, match="every masked row zero"):
        ActionWindow("t", 0, None, actions, np.array([True, False, False]))
    with pytest.raises(ValueError, match="non-empty prefix"):
        ActionWindow("t", 0, None, np.zeros((3, 7)), np.array([False, True, False]))


def test_windows_are_built_per_split_from_verified_manifests(split_store):
    store, splits, manifests = split_store
    windows = build_split_windows(store, manifests, policy_class=RobotPolicyBase, chunk_len=6)
    for name, ids in splits.items():
        assert {w.trajectory_id for w in windows[name]} == set(ids)
        assert len(windows[name]) == sum(len(store.read(t).transitions) for t in ids)
    with_history = build_split_windows(store, manifests, policy_class=RobotPolicyBase, chunk_len=6, history=2)
    longest = next(t for t in splits["train"] if len(store.read(t).transitions) == 7)
    shown = [len(w.context.observations) for w in with_history["train"] if w.trajectory_id == longest]
    assert shown == [1, 2, 3, 3, 3, 3, 3]
    with pytest.raises(ValueError, match="is the manifest of split 'validation', not 'train'"):
        build_split_windows(store, {"train": manifests["validation"]}, policy_class=RobotPolicyBase, chunk_len=6)


def test_a_window_reading_another_split_is_refused(split_store):
    store, splits, manifests = split_store
    windows = build_split_windows(store, manifests, policy_class=RobotPolicyBase, chunk_len=6)
    leaked = {"train": [*windows["train"], windows["validation"][0]], "validation": windows["validation"]}
    with pytest.raises(ValueError, match="reads a trajectory of split 'validation'"):
        verify_window_isolation(store, splits, leaked)
    with pytest.raises(ValueError, match="is in both 'train' and 'validation'"):
        verify_window_isolation(store, {**splits, "train": [*splits["train"], splits["validation"][0]]}, windows)


def test_a_window_running_into_the_next_episode_is_refused(split_store):
    """Windows cut from the dataset's flat frame index cross episodes; the next one may be another split's."""
    store, splits, _ = split_store
    trajectories = [store.read(t) for t in splits["train"]]
    flat = np.asarray([t.executed_action for trajectory in trajectories for t in trajectory.transitions])
    first = trajectories[0]
    last_step = len(first.transitions) - 1
    crossing = ActionWindow(
        first.trajectory_id,
        last_step,
        _shown(first.transitions[last_step].observation),
        flat[last_step : last_step + 4],
        np.ones(4, dtype=bool),
    )
    honest = list(build_action_windows(first, policy_class=RobotPolicyBase, chunk_len=4))
    verify_window_isolation(store, splits, {"train": honest})
    with pytest.raises(ValueError, match="not the trajectory's recorded steps"):
        verify_window_isolation(store, splits, {"train": [*honest[:-1], crossing]})


def test_a_window_over_another_step_s_observation_is_refused(split_store):
    store, splits, _ = split_store
    trajectory = store.read(splits["train"][0])
    window = next(build_action_windows(trajectory, policy_class=RobotPolicyBase, chunk_len=3))
    moved = ActionWindow(
        window.trajectory_id, 0, _shown(trajectory.transitions[1].observation), window.actions, window.target_mask
    )
    with pytest.raises(ValueError, match="not the trajectory's recorded steps"):
        verify_window_isolation(store, splits, {"train": [moved]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
