"""Rollouts grouped by the episode they replay: a group-relative advantage compares distinct members that started
alike."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from halo.robotics.artifacts import canonical_json, trajectory_identity
from halo.robotics.schema import RobotTrajectory

# The scene entry naming the state a start's settle steps reached (LIBERO's), which only one host reproduces.
_SETTLED_DIGEST = "settled_state_digest"


def _verify_distinct_members(episode_id: str, members: list[RobotTrajectory]) -> None:
    """Raises when two members share a :func:`trajectory_identity`: one rollout held twice would count twice."""
    holders: dict[str, str] = {}
    for member in members:
        identity = trajectory_identity(member)
        if identity in holders:
            raise ValueError(
                f"the rollouts {holders[identity]} and {member.trajectory_id} of {episode_id} record the same rollout "
                f"(identity {identity}); a group holds each draw once"
            )
        holders[identity] = member.trajectory_id


def _start_identity(trajectory: RobotTrajectory) -> dict[str, Any]:
    """What every member of a group shares besides its start digest, by name. The digest covers the simulator state,
    not how it renders, so the realized scene (RoboCasa's style among it) is compared apart, all but its settled
    digest."""
    start = trajectory.transitions[0].observation if trajectory.transitions else trajectory.final_observation
    provenance = trajectory.provenance or {}
    scene = provenance.get("scene")
    return {
        "episode spec": trajectory.episode,
        "instruction": None if start is None else start.instruction,
        "action spec": trajectory.action_spec,
        "simulator": provenance.get("simulator"),
        "scene": None if scene is None else {key: value for key, value in scene.items() if key != _SETTLED_DIGEST},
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


def _verify_settled_states(episode_id: str, members: list[RobotTrajectory]) -> None:
    """Raises when two members that record one ``simulator_host`` settled into different states. Settle steps reach
    the same bits on one host only, so members of different hosts, or of none recorded, share the start digest
    alone."""
    settled_on: dict[bytes, dict[str, str]] = defaultdict(dict)
    for member in members:
        provenance = member.provenance or {}
        host, settled = provenance.get("simulator_host"), (provenance.get("scene") or {}).get(_SETTLED_DIGEST)
        if host is None or settled is None:
            continue
        seen = settled_on[canonical_json(host)]
        seen.setdefault(settled, member.trajectory_id)
        if len(seen) > 1:
            (first_settled, first_id), _ = seen.items()
            raise ValueError(
                f"the rollouts {first_id} and {member.trajectory_id} of {episode_id} ran on the simulator host {host} "
                f"and settled into different states, {first_settled} and {settled}; one host settles a start the same "
                "way every time, so they did not start alike"
            )


def group_rollouts(trajectories: Iterable[RobotTrajectory]) -> list[list[RobotTrajectory]]:
    """Equal groups of at least two rollouts, one per episode id, in episode order and each sorted by trajectory id.
    Raises when the group sizes differ, when a group holds one rollout twice (:func:`trajectory_identity`), or when
    its members did not start alike: a member records no start digest or simulator identity, members differ in start
    digest, episode spec, instruction, action spec, simulator identity, realized scene or the reward terms their steps
    record, or members that ran on one simulator host settled into different states."""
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
        episode_id = members[0].episode.episode_id
        _verify_distinct_members(episode_id, members)
        _verify_shared_start(episode_id, members)
        _verify_settled_states(episode_id, members)
    return groups
