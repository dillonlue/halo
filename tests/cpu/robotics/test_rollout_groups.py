"""Rollouts group by episode into equal groups whose members started alike: a group whose members recorded no start
digest or simulator identity, different digests, or another episode spec, instruction, action spec, simulator, realized
scene or reward terms is refused."""

import dataclasses

import pytest

from halo.robotics.artifacts import ImageStore
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.schema import PolicyDecision, RobotTrajectory, Termination
from tests.common.robot_episodes import TEST_ACTION_SPEC, build_policy_rollout, digest_of

SIMULATOR = {"robocasa": {"version": "1.0.1", "commit": "8" * 40}}
SCENE = {"layout_id": 12, "style_id": 30, "lang": "close the fridge"}


@pytest.fixture
def store(tmp_path):
    return ImageStore(tmp_path / "images")


def _member(store: ImageStore, episode: str, index: int, **changes) -> RobotTrajectory:
    rollout = build_policy_rollout(store, success=index % 2 == 0)
    recorded = {
        "trajectory_id": f"{episode}-m{index}",
        "episode": dataclasses.replace(rollout.episode, episode_id=episode),
        "provenance": {"simulator": SIMULATOR, "scene": SCENE},
    }
    return dataclasses.replace(rollout, **(recorded | changes))


def _ended_before_its_first_step(member: RobotTrajectory) -> RobotTrajectory:
    """``member`` as an episode whose first output decoded into no action, so it ran no step."""
    output = dataclasses.replace(member.decisions[0].output, valid=False, error="no action call", action_chunk=())
    return dataclasses.replace(
        member,
        transitions=(),
        decisions=(PolicyDecision(0, 0, member.decisions[0].conditioning_digest, output, executed_steps=0),),
        feedback=(),
        final_observation=member.transitions[0].observation,
        termination=Termination("invalid_action", 0, "no action call"),
        success=False,
    )


def _with_instruction(member: RobotTrajectory, instruction: str) -> dict:
    first = member.transitions[0]
    observation = dataclasses.replace(first.observation, instruction=instruction)
    return {"transitions": (dataclasses.replace(first, observation=observation), *member.transitions[1:])}


def _with_reward_terms(member: RobotTrajectory) -> dict:
    return {
        "transitions": tuple(
            dataclasses.replace(t, reward_terms={**t.reward_terms, "progress": 0.5}) for t in member.transitions
        )
    }


def test_equal_groups_of_members_that_started_alike_are_kept_in_order(store):
    members = [_member(store, episode, index) for episode in ("ep-b", "ep-a") for index in (1, 0)]
    members.append(_ended_before_its_first_step(_member(store, "ep-c", 0)))
    members.append(_member(store, "ep-c", 1))
    groups = group_rollouts(members)
    assert [[t.trajectory_id for t in group] for group in groups] == [
        ["ep-a-m0", "ep-a-m1"],
        ["ep-b-m0", "ep-b-m1"],
        ["ep-c-m0", "ep-c-m1"],
    ]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda m: {"initial_state_digest": None}, "recorded no initial-state digest"),
        (lambda m: {"initial_state_digest": digest_of("elsewhere")}, "started from different states"),
        (lambda m: {"episode": dataclasses.replace(m.episode, task="OpenDrawer")}, "differ in \\['episode spec'\\]"),
        (lambda m: {"episode": dataclasses.replace(m.episode, horizon=11)}, "differ in \\['episode spec'\\]"),
        (lambda m: _with_instruction(m, "open the fridge"), "differ in \\['instruction'\\]"),
        (
            lambda m: {"action_spec": dataclasses.replace(TEST_ACTION_SPEC, control_frequency_hz=10.0)},
            "differ in \\['action spec'\\]",
        ),
        (
            lambda m: {"provenance": {**m.provenance, "simulator": {"robocasa": {"version": "1.0.0"}}}},
            "differ in \\['simulator'\\]",
        ),
        (lambda m: {"provenance": None}, "\\['ep-a-m1'\\] of ep-a recorded no simulator identity"),
        (lambda m: {"provenance": {**m.provenance, "scene": {**SCENE, "style_id": 31}}}, "differ in \\['scene'\\]"),
        (_with_reward_terms, "record different reward terms"),
    ],
    ids=[
        "no-start-digest",
        "other-start",
        "task",
        "horizon",
        "instruction",
        "action-spec",
        "simulator",
        "no-simulator",
        "scene",
        "reward-terms",
    ],
)
def test_a_group_whose_members_did_not_start_alike_is_refused(store, change, error):
    first = _member(store, "ep-a", 0)
    second = _member(store, "ep-a", 1)
    second = dataclasses.replace(second, **change(second))
    kept = [_member(store, "ep-b", index) for index in (0, 1)]
    with pytest.raises(ValueError, match=error):
        group_rollouts([first, second, *kept])


def test_a_group_with_no_start_digest_at_all_is_refused(store):
    """Members agreeing on having no digest show nothing about their start."""
    members = [_member(store, "ep-a", index, initial_state_digest=None) for index in (0, 1)]
    with pytest.raises(ValueError, match="\\['ep-a-m0', 'ep-a-m1'\\] of ep-a recorded no initial-state digest"):
        group_rollouts(members)


def test_a_group_with_no_simulator_identity_at_all_is_refused(store):
    members = [_member(store, "ep-a", index, provenance={"scene": SCENE}) for index in (0, 1)]
    with pytest.raises(ValueError, match="\\['ep-a-m0', 'ep-a-m1'\\] of ep-a recorded no simulator identity"):
        group_rollouts(members)


def test_groups_of_unequal_size_or_one_member_are_refused(store):
    with pytest.raises(ValueError, match="got sizes \\[1, 2\\]"):
        group_rollouts([_member(store, "ep-a", 0), _member(store, "ep-a", 1), _member(store, "ep-b", 0)])
    with pytest.raises(ValueError, match="got sizes \\[1\\]"):
        group_rollouts([_member(store, "ep-a", 0)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
