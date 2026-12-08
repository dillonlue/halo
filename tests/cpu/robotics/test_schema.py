"""The robotics records round-trip through their JSON envelope unchanged, refuse versions and fields a reader does not
know, and raise on construction when an episode contradicts itself."""

import dataclasses
import json

import numpy as np
import pytest

from halo.robotics.artifacts import ImageStore
from halo.robotics.schema import (
    SCHEMA_VERSION,
    ActionSpec,
    EpisodeSpec,
    FeedbackEvent,
    PolicyDecision,
    PolicyOutput,
    RobotTrajectory,
    RobotTransition,
    Termination,
    from_json_dict,
    to_json_dict,
)
from tests.common.robot_episodes import (
    TEST_ACTION_SPEC,
    build_demonstration,
    build_episode_spec,
    build_policy_rollout,
    digest_of,
)


@pytest.fixture
def store(tmp_path):
    return ImageStore(tmp_path / "images")


def _through_text(record):
    """Serialize to JSON text and back, as a file on disk would."""
    return from_json_dict(type(record), json.loads(json.dumps(to_json_dict(record))))


def test_every_record_round_trips_unchanged(store, subtests):
    rollout = build_policy_rollout(store)
    records = [
        rollout,
        build_demonstration(store),
        rollout.episode,
        dataclasses.replace(rollout.episode, expected_scene={"layout_id": 12, "style_id": 30}),
        rollout.action_spec,
        rollout.decisions[1],
        rollout.decisions[1].output,
        rollout.feedback[0],
        rollout.transitions[2],
        rollout.transitions[2].observation,
        rollout.termination,
    ]
    assert {type(r).__name__ for r in records} >= {
        "RobotTrajectory",
        "EpisodeSpec",
        "ActionSpec",
        "PolicyDecision",
        "PolicyOutput",
        "FeedbackEvent",
        "RobotTransition",
        "RobotObservation",
    }
    for record in records:
        with subtests.test(type(record).__name__):
            assert _through_text(record) == record


def test_round_trip_keeps_float_bits(store):
    """Observations and log-probabilities are kept bit for bit, including float32 values widened to float64."""
    rollout = build_policy_rollout(store)
    float32_value = float(np.float32(0.1))
    observation = dataclasses.replace(
        rollout.transitions[0].observation, state={"eef_pos": (float32_value, 1e-300, -2.5e-8)}
    )
    restored = _through_text(observation)
    assert restored.state["eef_pos"] == (float32_value, 1e-300, -2.5e-8)
    assert _through_text(rollout).decisions[0].output.token_logprobs == (-0.25, -1.5, -0.125)


def test_envelope_names_the_type_and_version():
    payload = to_json_dict(build_episode_spec())
    assert payload["type"] == "EpisodeSpec"
    assert payload["schema_version"] == f"{SCHEMA_VERSION[0]}.{SCHEMA_VERSION[1]}"


@pytest.mark.parametrize(
    ("version", "readable"),
    [
        (f"{SCHEMA_VERSION[0]}.{SCHEMA_VERSION[1]}", True),
        (f"{SCHEMA_VERSION[0]}.{SCHEMA_VERSION[1] + 1}", False),
        (f"{SCHEMA_VERSION[0] + 1}.0", False),
        ("one", False),
    ],
)
def test_reader_accepts_only_its_own_major_at_an_older_or_equal_minor(version, readable):
    payload = to_json_dict(build_episode_spec())
    payload["schema_version"] = version
    if readable:
        assert from_json_dict(EpisodeSpec, payload) == build_episode_spec()
    else:
        with pytest.raises(ValueError, match="schema_version"):
            from_json_dict(EpisodeSpec, payload)


def test_reader_refuses_an_unknown_field_a_missing_field_and_a_wrong_type():
    payload = to_json_dict(build_episode_spec())
    with pytest.raises(ValueError, match="has no fields"):
        from_json_dict(EpisodeSpec, {**payload, "data": {**payload["data"], "extra": 1}})
    without_seed = {k: v for k, v in payload["data"].items() if k != "seed"}
    with pytest.raises(ValueError, match="missing the required field 'seed'"):
        from_json_dict(EpisodeSpec, {**payload, "data": without_seed})
    with pytest.raises(TypeError, match="expected an integer"):
        from_json_dict(EpisodeSpec, {**payload, "data": {**payload["data"], "seed": True}})
    with pytest.raises(ValueError, match="not a 'ActionSpec'"):
        from_json_dict(ActionSpec, payload)


def test_non_finite_numbers_are_refused_on_write(store):
    output = build_policy_rollout(store).decisions[0].output
    with pytest.raises(ValueError, match="finite"):
        to_json_dict(dataclasses.replace(output, sampling={"temperature": float("nan")}))


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (Termination(reason="horizon", step_index=3.0), "Termination.step_index: expected an integer, got 3.0"),
        (Termination(reason="horizon", step_index=True), "Termination.step_index: expected an integer, got True"),
        (Termination(reason="timeout", step_index=3), "Termination.reason: 'timeout' is not one of"),
        (Termination(reason="horizon", step_index=3, detail=7), "Termination.detail: expected a string, got 7"),
        (dataclasses.replace(build_episode_spec(), task=None), "EpisodeSpec.task: expected a string, got None"),
        (dataclasses.replace(build_episode_spec(), cameras=("agentview", 2)), "cameras\\[1\\]: expected a string"),
    ],
)
def test_the_writer_refuses_every_value_the_reader_refuses(record, error):
    """Each of these constructs, so only the codec stands between it and a stored file no reader can load."""
    with pytest.raises((TypeError, ValueError), match=error):
        to_json_dict(record)


def test_an_integer_in_a_bool_field_is_refused_on_write(store):
    rollout = build_policy_rollout(store)
    feedback = dataclasses.replace(rollout.feedback[0], privileged=0)
    with pytest.raises(TypeError, match="feedback\\[0\\].privileged: expected a boolean, got 0"):
        to_json_dict(dataclasses.replace(rollout, feedback=(feedback,)))


def test_action_spec_validates_length_bounds_and_finiteness():
    assert TEST_ACTION_SPEC.validate_action([0.5, -1, 1, 0]) == (0.5, -1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="expects 4 values"):
        TEST_ACTION_SPEC.validate_action([0.0] * 5)
    with pytest.raises(ValueError, match="out of bounds at indices \\[1\\]"):
        TEST_ACTION_SPEC.validate_action([0.0, 1.5, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        TEST_ACTION_SPEC.validate_action([0.0, float("inf"), 0.0, 0.0])


def test_action_components_must_tile_the_vector():
    gap = dataclasses.replace(TEST_ACTION_SPEC.components[1], start=TEST_ACTION_SPEC.components[1].start + 1, stop=5)
    with pytest.raises(ValueError, match="tile the vector"):
        dataclasses.replace(TEST_ACTION_SPEC, components=(TEST_ACTION_SPEC.components[0], gap))


def test_a_failed_demonstration_is_refused(store):
    demo = build_demonstration(store)
    failed = tuple(dataclasses.replace(t, success=False) for t in demo.transitions)
    with pytest.raises(ValueError, match="must succeed; record a failed episode as a policy_rollout"):
        dataclasses.replace(demo, transitions=failed, success=False)


def test_success_must_match_the_last_step(store):
    rollout = build_policy_rollout(store, success=False)
    with pytest.raises(ValueError, match="last step reported success=False"):
        dataclasses.replace(rollout, success=True)


def test_every_policy_step_names_its_decision_and_chunk_offset(store):
    rollout = build_policy_rollout(store)
    shuffled = list(rollout.transitions)
    shuffled[1] = dataclasses.replace(shuffled[1], chunk_offset=0)
    with pytest.raises(ValueError, match="step 1 runs offset 0 of decision 0, which was made before step 0"):
        dataclasses.replace(rollout, transitions=tuple(shuffled))
    short = dataclasses.replace(rollout.decisions[0], executed_steps=1)
    with pytest.raises(ValueError, match="executed chunk offsets \\[0, 1\\], expected 0..0"):
        dataclasses.replace(rollout, decisions=(short, *rollout.decisions[1:]))
    orphan = list(rollout.transitions)
    orphan[0] = dataclasses.replace(orphan[0], decision_index=9)
    with pytest.raises(ValueError, match="names no recorded decision"):
        dataclasses.replace(rollout, transitions=tuple(orphan))


def test_a_demonstration_carries_no_decisions(store):
    demo = build_demonstration(store)
    steps = list(demo.transitions)
    steps[0] = dataclasses.replace(steps[0], decision_index=0, chunk_offset=0)
    with pytest.raises(ValueError, match="records no policy decisions"):
        dataclasses.replace(demo, transitions=tuple(steps))


def test_a_decision_starts_on_the_step_of_its_first_action(store):
    """Dated a step later than the action it produced, decision 0 could condition on feedback issued at step 1."""
    rollout = build_policy_rollout(store)
    late = dataclasses.replace(rollout.decisions[0], step_index=1, feedback_indices=(0,))
    with pytest.raises(ValueError, match="step 0 runs offset 0 of decision 0, which was made before step 1"):
        dataclasses.replace(rollout, decisions=(late, *rollout.decisions[1:]))


def test_a_decision_cannot_condition_on_later_feedback(store):
    rollout = build_policy_rollout(store)
    early = dataclasses.replace(rollout.decisions[0], feedback_indices=(0,))
    with pytest.raises(ValueError, match="was not issued before it"):
        dataclasses.replace(rollout, decisions=(early, *rollout.decisions[1:]))


def test_oracle_feedback_must_be_marked_privileged():
    with pytest.raises(ValueError, match="must be marked privileged"):
        FeedbackEvent(
            feedback_index=0,
            mode="oracle",
            trigger="failure",
            text="the handle is to the left",
            source="oracle:object_pose",
            issued_at_step=3,
            observed_steps=(3,),
            privileged=False,
        )


def test_policy_output_pairs_tokens_with_their_logprobs():
    with pytest.raises(ValueError, match="recorded together and match in length"):
        PolicyOutput(
            policy_id="p",
            policy_version=0,
            action_chunk=((0.0,),),
            sampling={},
            token_ids=(1, 2),
            token_logprobs=(0.0,),
        )
    with pytest.raises(ValueError, match="names its error"):
        PolicyOutput(policy_id="p", policy_version=0, action_chunk=(), sampling={}, valid=False)


@pytest.mark.parametrize("field", ["action_log_probs", "policy_actions"])
def test_a_continuous_policys_record_has_the_shape_of_its_chunk(field):
    with pytest.raises(ValueError, match=f"{field} must have the shape of action_chunk"):
        PolicyOutput(policy_id="p", policy_version=0, action_chunk=((0.0, 1.0),), sampling={}, **{field: ((0.0,),)})


def test_decision_cannot_execute_more_than_it_predicted(store):
    decision = build_policy_rollout(store).decisions[0]
    with pytest.raises(ValueError, match="executed 3 steps of a 2-action chunk"):
        dataclasses.replace(decision, executed_steps=3)


def test_steps_beyond_the_horizon_are_refused(store):
    rollout = build_policy_rollout(store)
    with pytest.raises(ValueError, match="exceed the horizon 3"):
        dataclasses.replace(rollout, episode=build_episode_spec(horizon=3))


def test_transition_carries_its_own_observation(store):
    transition = build_policy_rollout(store).transitions[1]
    other = build_policy_rollout(store).transitions[2].observation
    with pytest.raises(ValueError, match="carries the observation of step 2"):
        RobotTransition(
            step_index=1,
            observation=other,
            executed_action=transition.executed_action,
            success=False,
            reward_terms={},
        )


def test_trajectory_ids_are_validated_through_digests(store):
    with pytest.raises(ValueError, match="sha256"):
        dataclasses.replace(build_policy_rollout(store), initial_state_digest="abc")
    with pytest.raises(ValueError, match="sha256"):
        PolicyDecision(
            decision_index=0,
            step_index=0,
            conditioning_digest=digest_of("x").upper(),
            output=build_policy_rollout(store).decisions[0].output,
            executed_steps=1,
        )


def test_an_episode_needs_a_seed_or_a_scene():
    assert dataclasses.replace(build_episode_spec(), seed=None).seed is None
    with pytest.raises(ValueError, match="needs a seed to draw a scene, or the scene itself"):
        dataclasses.replace(build_episode_spec(), seed=None, scene=None)


def test_trajectory_lists_every_frame_it_references(store):
    rollout = build_policy_rollout(store, steps=4)
    assert len(rollout.image_refs()) == 2 * 5
    assert isinstance(rollout, RobotTrajectory)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
