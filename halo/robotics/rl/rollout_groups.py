"""Rollouts grouped by the episode they replay: a group-relative advantage compares members that started alike."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from halo.robotics.schema import RobotTrajectory


def _start_identity(trajectory: RobotTrajectory) -> dict[str, Any]:
    """What every member of a group shares besides its start digest, by name. The digest covers the simulator state,
    not how it renders, so the realized scene (RoboCasa's style among it) is compared apart."""
    start = trajectory.transitions[0].observation if trajectory.transitions else trajectory.final_observation
    provenance = trajectory.provenance or {}
    return {
        "episode spec": trajectory.episode,
        "instruction": None if start is None else start.instruction,
        "action spec": trajectory.action_spec,
        "simulator": provenance.get("simulator"),
        "scene": provenance.get("scene"),
    }


def _verify_shared_start(episode_id: str, members: list[RobotTrajectory]) -> None:
    """Raises unless every member recorded one start digest and its simulator's identity, and the same episode,
    instruction, action spec, simulator identity, realized scene and reward terms."""
    undigested = [member.trajectory_id for member in members if member.initial_state_digest is None]
    if undigested:
        raise ValueError(
            f"the rollouts {undigested[:5]} of {episode_id} recorded no initial-state digest, so nothing shows they "
            "started alike; collect them from a simulator server, which reports one"
        )
    unidentified = [member.trajectory_id for member in members if not (member.provenance or {}).get("simulator")]
    if unidentified:
        raise ValueError(
            f"the rollouts {unidentified[:5]} of {episode_id} recorded no simulator identity in their provenance, so "
            "nothing shows they ran on one simulator; collect them through the rollout loop, which records it"
        )
    if len({member.initial_state_digest for member in members}) != 1:
        raise ValueError(f"the rollouts of {episode_id} started from different states; a group must share its start")
    first = _start_identity(members[0])
    for member in members[1:]:
        differing = [name for name, value in _start_identity(member).items() if value != first[name]]
        if differing:
            raise ValueError(
                f"the rollouts {members[0].trajectory_id} and {member.trajectory_id} of {episode_id} differ in "
                f"{differing}; a group compares rollouts of one episode on one simulator"
            )
    # A member that ended before its first step records no terms, which shows no other configuration.
    reward_terms = {tuple(sorted(t.reward_terms)) for member in members for t in member.transitions}
    if len(reward_terms) > 1:
        raise ValueError(
            f"the rollouts of {episode_id} record different reward terms {sorted(reward_terms)}; a group compares "
            "rewards of one configuration"
        )


def group_rollouts(trajectories: Iterable[RobotTrajectory]) -> list[list[RobotTrajectory]]:
    """Equal groups of at least two rollouts, one per episode id, in episode order and each sorted by trajectory id.
    Raises when the group sizes differ, or when a group's members did not start alike: a member records no start
    digest or simulator identity, or members differ in start digest, episode spec, instruction, action spec,
    simulator identity, realized scene or the reward terms their steps record."""
    by_episode: dict[str, list[RobotTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        by_episode[trajectory.episode.episode_id].append(trajectory)
    sizes = {len(members) for members in by_episode.values()}
    if len(sizes) != 1 or min(sizes) < 2:
        raise ValueError(
            f"group-relative advantages need equal groups of at least 2 rollouts per episode, got sizes "
            f"{sorted(sizes)}; collect with collect_rollouts.py --group-size"
        )
    groups = [sorted(members, key=lambda t: t.trajectory_id) for _, members in sorted(by_episode.items())]
    for members in groups:
        _verify_shared_start(members[0].episode.episode_id, members)
    return groups
