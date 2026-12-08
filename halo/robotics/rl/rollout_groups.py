"""Rollouts grouped by the episode they replay: a group-relative advantage compares members that started alike."""

from collections import defaultdict
from collections.abc import Iterable

from halo.robotics.schema import RobotTrajectory


def group_rollouts(trajectories: Iterable[RobotTrajectory]) -> list[list[RobotTrajectory]]:
    """Equal groups of at least two rollouts, one per episode id, in episode order and each sorted by trajectory id.
    Raises when the group sizes differ or a group's members recorded different initial states."""
    by_episode: dict[str, list[RobotTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        by_episode[trajectory.episode.episode_id].append(trajectory)
    sizes = {len(members) for members in by_episode.values()}
    if len(sizes) != 1 or min(sizes) < 2:
        raise ValueError(
            f"group-relative advantages need equal groups of at least 2 rollouts per episode, got sizes "
            f"{sorted(sizes)}; collect with collect_rollouts.py --group-size"
        )
    for episode_id, members in by_episode.items():
        if len({member.initial_state_digest for member in members}) != 1:
            raise ValueError(
                f"the rollouts of {episode_id} started from different states; a group must share its start"
            )
    return [sorted(members, key=lambda t: t.trajectory_id) for _, members in sorted(by_episode.items())]
