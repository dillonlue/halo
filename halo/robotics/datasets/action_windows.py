"""Each split's demonstrations as supervised action windows (:class:`ActionWindow`), cut after the split, and the
check that no window reads a trajectory or a step outside its own split's trajectories."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from halo.robotics.artifacts import TrajectoryStore, read_manifest
from halo.robotics.datasets.splits import read_split, verify_split_isolation
from halo.robotics.policies.demonstrated_decisions import ActionWindow, build_action_windows
from halo.robotics.policies.policy_base import RobotPolicyBase
from halo.robotics.schema import RobotTrajectory


def verify_window_isolation(
    store: TrajectoryStore, splits: Mapping[str, Sequence[str]], windows: Mapping[str, Sequence[ActionWindow]]
) -> None:
    """Raises when a trajectory is in two splits, a window of one split reads a trajectory outside it, or a window's
    observations or targets are not its own trajectory's steps: targets running past an episode's end would read the
    next episode, which can sit in another split."""
    verify_split_isolation(store, splits)
    split_of = {trajectory_id: name for name, ids in splits.items() for trajectory_id in ids}
    trajectories: dict[str, RobotTrajectory] = {}
    for name, split_windows in windows.items():
        for window in split_windows:
            where = f"window {window.trajectory_id}@{window.step_index} of split {name!r}"
            if split_of.get(window.trajectory_id) != name:
                raise ValueError(f"{where} reads a trajectory of split {split_of.get(window.trajectory_id)!r}")
            if window.trajectory_id not in trajectories:
                trajectories[window.trajectory_id] = store.read(window.trajectory_id)
            transitions = trajectories[window.trajectory_id].transitions
            first_shown = window.step_index - len(window.context.observations) + 1
            steps = min(window.chunk_len, len(transitions) - window.step_index)
            shown = tuple(t.observation for t in transitions[max(first_shown, 0) : window.step_index + 1])
            recorded = [t.executed_action for t in transitions[window.step_index : window.step_index + max(steps, 0)]]
            if (
                first_shown < 0
                or steps < 1
                or window.context.observations != shown
                or int(window.target_mask.sum()) != steps
                or not np.array_equal(window.actions[:steps], np.asarray(recorded, dtype=np.float64))
            ):
                raise ValueError(f"{where}: its observations or targets are not the trajectory's recorded steps")


def build_split_windows(
    store: TrajectoryStore,
    manifests: Mapping[str, Path],
    *,
    policy_class: type[RobotPolicyBase],
    chunk_len: int,
    stride: int = 1,
    history: int = 0,
) -> dict[str, list[ActionWindow]]:
    """The windows of each split, by split name, from its manifest (verified before any trajectory is read), checked
    by :func:`verify_window_isolation`. Windows are a function of the manifests' digests and the arguments, which a
    run records to rebuild them."""
    splits, windows = {}, {}
    for name, path in manifests.items():
        recorded = read_manifest(path).metadata.get("split")
        if recorded != name:
            raise ValueError(f"{path} is the manifest of split {recorded!r}, not {name!r}")
        trajectories = list(read_split(store, path))
        splits[name] = [trajectory.trajectory_id for trajectory in trajectories]
        windows[name] = [
            window
            for trajectory in trajectories
            for window in build_action_windows(
                trajectory, policy_class=policy_class, chunk_len=chunk_len, stride=stride, history=history
            )
        ]
    verify_window_isolation(store, splits, windows)
    return windows
