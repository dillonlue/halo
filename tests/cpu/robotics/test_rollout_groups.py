"""Rollouts group by episode into equal groups of distinct members that started alike: a group holding one rollout
twice, or whose members recorded no start digest or simulator identity, different digests, another episode spec,
instruction, action spec, simulator, realized scene or reward terms, or settled differently on one host, is
refused."""

import dataclasses

import pytest

from halo.robotics.artifacts import ImageStore, TensorStore
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.schema import PolicyDecision, RobotTrajectory, Termination
from tests.common.robot_episodes import TEST_ACTION_SPEC, build_flow_rollout, build_policy_rollout, digest_of

SIMULATOR = {"robocasa": {"version": "1.0.1", "commit": "8" * 40}}
SCENE = {"layout_id": 12, "style_id": 30, "lang": "close the fridge"}
LIBERO_SIMULATOR = {"libero": {"version": "0.1.0", "commit": "c" * 40}, "robosuite": {"version": "1.4.1"}}


@pytest.fixture
def store(tmp_path):
    return ImageStore(tmp_path / "images")


@pytest.fixture
def tensors(tmp_path):
    return TensorStore(tmp_path / "tensors")


def _member(
    store: ImageStore, episode: str, index: int, rollout: RobotTrajectory | None = None, **changes
) -> RobotTrajectory:
    """Member ``index`` of ``episode``: ``rollout`` (a token rollout, succeeding on even indices, when None) under
    the member's id, spec and provenance, with ``changes`` applied."""
    rollout = rollout or build_policy_rollout(store, success=index % 2 == 0)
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


def test_a_group_holding_one_rollout_twice_is_refused(store, tensors):
    first = _member(store, "ep-a", 0, build_flow_rollout(store, tensors))
    other = [_member(store, "ep-b", index, build_flow_rollout(store, tensors, draw=index)) for index in (0, 1)]
    copy = dataclasses.replace(first, trajectory_id="ep-a-copy")
    with pytest.raises(ValueError, match="'?ep-a-copy'? and '?ep-a-m0'? of ep-a record the same rollout"):
        group_rollouts([first, copy, *other])
    with pytest.raises(ValueError, match="ep-a-m0 and ep-a-m0 of ep-a record the same rollout"):
        group_rollouts([first, first, *other])


def test_two_draws_from_one_start_are_kept(store, tensors):
    """Two flow draws differ in their noise; two token draws can match token for token and are still two draws."""
    flows = [_member(store, "ep-a", index, build_flow_rollout(store, tensors, draw=index)) for index in (0, 1)]
    tokens = [_member(store, "ep-b", index) for index in (0, 2)]
    assert tokens[0] == dataclasses.replace(tokens[1], trajectory_id=tokens[0].trajectory_id)
    assert [[t.trajectory_id for t in group] for group in group_rollouts(flows + tokens)] == [
        ["ep-a-m0", "ep-a-m1"],
        ["ep-b-m0", "ep-b-m2"],
    ]


def _libero_member(store: ImageStore, index: int, *, settled: str, host=None, **changes) -> RobotTrajectory:
    """A LIBERO-shaped member: a seeded start pinned before its settle steps, its scene naming the settled state."""
    scene = {"suite": "libero_object", "task_id": 3, "init_state_id": 7, "settle_steps": 10}
    provenance = {"simulator": LIBERO_SIMULATOR, "scene": {**scene, "settled_state_digest": digest_of(settled)}}
    if host is not None:
        provenance["simulator_host"] = {"hostname": host, "cpu": f"{host} cpu"}
    return _member(store, "libero-object-3-init7", index, provenance=provenance, **changes)


@pytest.mark.parametrize(
    ("hosts", "settled", "error"),
    [
        (("node-a", "node-a"), ("s", "s"), None),
        (("node-a", "node-a"), ("s", "t"), "ran on the simulator host .* settled into different states"),
        (("node-a", "node-b"), ("s", "t"), None),
        ((None, None), ("s", "t"), None),
        (("node-a", None), ("s", "t"), None),
    ],
    ids=["one-host-alike", "one-host-apart", "two-hosts", "no-host", "one-host-unknown"],
)
def test_members_on_one_host_settle_alike_and_others_share_the_pin(store, hosts, settled, error):
    """Settle physics can differ in its last bits between CPU types, so only members that record one host are held to
    one settled digest; every member is held to the pre-settle start digest."""
    members = [
        _libero_member(store, index, settled=draw, host=host)
        for index, (host, draw) in enumerate(zip(hosts, settled, strict=True))
    ]
    if error is None:
        assert len(group_rollouts(members)) == 1
    else:
        with pytest.raises(ValueError, match=error):
            group_rollouts(members)


def test_libero_members_of_two_hosts_still_share_their_pin_and_init_state(store):
    first = _libero_member(store, 0, settled="s", host="node-a")
    elsewhere = _libero_member(store, 1, settled="t", host="node-b", initial_state_digest=digest_of("other start"))
    with pytest.raises(ValueError, match="started from different states"):
        group_rollouts([first, elsewhere])
    other_init = dataclasses.replace(
        elsewhere,
        initial_state_digest=first.initial_state_digest,
        provenance={**elsewhere.provenance, "scene": {**elsewhere.provenance["scene"], "init_state_id": 8}},
    )
    with pytest.raises(ValueError, match="differ in \\['scene'\\]"):
        group_rollouts([first, other_init])


def test_groups_of_unequal_size_or_one_member_are_refused(store):
    with pytest.raises(ValueError, match="got sizes \\[1, 2\\]"):
        group_rollouts([_member(store, "ep-a", 0), _member(store, "ep-a", 1), _member(store, "ep-b", 0)])
    with pytest.raises(ValueError, match="got sizes \\[1\\]"):
        group_rollouts([_member(store, "ep-a", 0)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
