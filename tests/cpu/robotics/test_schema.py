"""The robotics records round-trip through their JSON envelope unchanged, refuse versions and fields a reader does not
know, and raise on construction when an episode contradicts itself. Records 1.0 to 1.2 wrote read back and write
the bytes 1.2 wrote, 1.3's read back unchanged, and an output records the trace of one sampling distribution at most,
but for a command span beside the path sampled under it, which later decisions carry by name."""

import dataclasses
import json

import numpy as np
import pytest

from halo.robotics import schema
from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json
from halo.robotics.schema import (
    SCHEMA_VERSION,
    ActionSpec,
    EpisodeSpec,
    FeedbackEvent,
    PolicyDecision,
    PolicyOutput,
    RobotTrajectory,
    RobotTransition,
    TensorRef,
    Termination,
    from_json_dict,
    to_json_dict,
)
from tests.common.repo import REPO_ROOT
from tests.common.robot_episodes import (
    RECORDED_COMMAND,
    TEST_ACTION_SPEC,
    build_command_flow_rollout,
    build_demonstration,
    build_episode_spec,
    build_flow_output,
    build_flow_rollout,
    build_policy_rollout,
    digest_of,
)

# Written by the schema modules of 7a2532cf (1.0), 2b4428e5 (1.1) and 998aab92 (1.2), each record the same in every
# version that has its fields. Never regenerate it with a newer schema: it pins what older writers wrote.
OLD_RECORDS = json.loads((REPO_ROOT / "tests" / "common" / "robot_records_before_1_3.json").read_text())
CHUNK = ((0.0,) * 4,) * 2


@pytest.fixture
def store(tmp_path):
    return ImageStore(tmp_path / "images")


@pytest.fixture
def tensors(tmp_path):
    return TensorStore(tmp_path / "tensors")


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


def test_envelope_names_the_type_and_the_oldest_version_holding_its_fields():
    payload = to_json_dict(build_episode_spec())
    assert payload["type"] == "EpisodeSpec"
    assert payload["schema_version"] == "1.2" and "expected_initial_state_digest" not in payload["data"]
    pinned = dataclasses.replace(build_episode_spec(), expected_initial_state_digest=digest_of("start"))
    payload = to_json_dict(pinned)
    assert payload["schema_version"] == "1.3"
    assert payload["data"]["expected_initial_state_digest"] == digest_of("start")
    assert _through_text(pinned) == pinned
    ref = TensorRef(digest=digest_of("tensor"), dtype="float32", shape=(2,))
    assert to_json_dict(ref)["schema_version"] == "1.3", "a record type 1.3 added is written at 1.3"


def _old_record(name, envelope):
    return from_json_dict(EpisodeSpec if name == "pinned_episode_spec" else RobotTrajectory, envelope)


@pytest.mark.parametrize("version", sorted(OLD_RECORDS))
def test_a_record_an_older_schema_wrote_reads_back_and_writes_as_1_2_wrote_it(version, subtests):
    """1.2 writes every field up to 1.2, null ones included, so a record read under a newer schema and written again
    must give 1.2's bytes: a cohort's digest and a stored trajectory's file depend on them."""
    for name, envelope in OLD_RECORDS[version].items():
        with subtests.test(name):
            record = _old_record(name, envelope)
            assert record == _old_record(name, OLD_RECORDS["1.2"][name])
            assert canonical_json(to_json_dict(record)) == canonical_json(OLD_RECORDS["1.2"][name])


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (
            lambda store, tensors: dataclasses.replace(
                build_episode_spec(), expected_initial_state_digest=digest_of("s")
            ),
            "EpisodeSpec: this EpisodeSpec needs schema 1.3, but its record says schema_version 1.2",
        ),
        (
            lambda store, tensors: build_flow_rollout(store, tensors),
            "decisions\\[0\\].output: this PolicyOutput needs schema 1.3",
        ),
        (
            lambda store, tensors: TensorRef(digest=digest_of("tensor"), dtype="float32", shape=(2,)),
            "this TensorRef needs schema 1.3",
        ),
    ],
    ids=["field", "nested-field", "record-type"],
)
def test_a_record_holding_fields_newer_than_its_envelope_is_refused(store, tensors, build, error):
    """No 1.2 writer gives a record a 1.3 field, so an envelope that says 1.2 over one was edited; read as is, it
    would rewrite as 1.3 and a 1.2 reader would name an unknown field instead of asking for a newer Halo."""
    payload = to_json_dict(build(store, tensors))
    assert payload["schema_version"] == "1.3"
    with pytest.raises(ValueError, match=error):
        from_json_dict(type(build(store, tensors)), {**payload, "schema_version": "1.2"})


def test_a_command_flow_rollout_round_trips_at_1_4_and_an_older_envelope_over_it_is_refused(store, tensors):
    """A span beside its path records the command it parsed to, and a carrying decision the decision it carries
    from: both added in 1.4, so the record is written at 1.4, and a 1.3 envelope over it was edited."""
    rollout = build_command_flow_rollout(store, tensors)
    payload = to_json_dict(rollout)
    assert payload["schema_version"] == "1.4"
    assert _through_text(rollout) == rollout
    planning, *motor = rollout.decisions
    assert planning.output.trace_kind == "command_flow" and planning.output.command == RECORDED_COMMAND
    assert [decision.output.trace_kind for decision in motor] == ["flow_sde", "flow_sde"]
    assert [decision.command_from for decision in rollout.decisions] == [None, 0, 0]
    with pytest.raises(ValueError, match="this PolicyOutput needs schema 1.4"):
        from_json_dict(RobotTrajectory, {**payload, "schema_version": "1.3"})
    motor_only = to_json_dict(rollout.decisions[1])
    assert motor_only["schema_version"] == "1.4"
    with pytest.raises(ValueError, match="this PolicyDecision needs schema 1.4"):
        from_json_dict(PolicyDecision, {**motor_only, "schema_version": "1.3"})


def test_a_1_3_record_reads_under_1_4_and_a_1_3_reader_refuses_a_command(store, tensors, monkeypatch):
    """A flow rollout sets no 1.4 field: it keeps 1.3's envelope and bytes, and a 1.3 reader still reads it, while a
    command flow rollout asks that reader for a newer Halo."""
    flow, command = build_flow_rollout(store, tensors), build_command_flow_rollout(store, tensors)
    payload = to_json_dict(flow)
    assert payload["schema_version"] == "1.3"
    assert canonical_json(to_json_dict(from_json_dict(RobotTrajectory, payload))) == canonical_json(payload)
    monkeypatch.setattr(schema, "SCHEMA_VERSION", (1, 3))
    assert from_json_dict(RobotTrajectory, payload) == flow
    with pytest.raises(ValueError, match="schema_version 1.4 cannot be read by schema 1.3"):
        from_json_dict(RobotTrajectory, to_json_dict(command))


def _replanned(decisions, reason="completed"):
    """Decision 1 sampling a new span, the command it ends named by ``reason``."""
    return {"output": decisions[0].output, "command_from": None, "replan_reason": reason}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda decisions: {2: {"command_from": 3}}, "re-encodes the command of decision 3; a decision carries"),
        (lambda decisions: {1: {"command_from": 1}}, "re-encodes the command of decision 1; a decision carries"),
        (lambda decisions: {2: {"command_from": 1}}, "of decision 1, where decision 0's command is in force"),
        (lambda decisions: {1: {"command_from": None}}, "decision 1 samples a path but no span and names no command"),
        (
            lambda decisions: {1: _replanned(decisions), 2: {"command_from": 0}},
            "where decision 1's command is in force",
        ),
        (
            lambda decisions: {1: _replanned(decisions, None)},
            "replan_reason None where decision 0's command is in force",
        ),
        (
            lambda decisions: {0: {"replan_reason": "completed"}},
            "replan_reason 'completed' where no command is in force",
        ),
        (lambda decisions: {1: {"replan_reason": "stalled"}}, "this one sampled none"),
        (
            lambda decisions: {0: {"output": dataclasses.replace(decisions[0].output, command=None)}},
            "holds fields of more than one sampling trace",
        ),
    ],
    ids=[
        "forward",
        "itself",
        "at-a-motor-decision",
        "unnamed",
        "stale",
        "replanned-without-a-reason",
        "first-span-with-a-reason",
        "carrying-decision-with-a-reason",
        "span-and-path-without-a-command",
    ],
)
def test_a_carried_command_names_the_latest_span_before_it(store, tensors, change, error):
    """A decision that carries a command names the latest earlier decision that sampled one; a reference forward, to
    itself, to a carrying decision or to a span another one replaced is refused, as is a carrying decision that names
    none. A span sampled while a command is in force names why it ended it, and no other decision names a reason; a
    span beside a path that parsed to no command is refused."""
    rollout = build_command_flow_rollout(store, tensors)
    decisions = list(rollout.decisions)
    with pytest.raises(ValueError, match=error):
        for index, fields in change(decisions).items():
            decisions[index] = dataclasses.replace(decisions[index], **fields)
        dataclasses.replace(rollout, decisions=tuple(decisions))


def test_a_re_plan_records_its_reason_at_1_4(store, tensors):
    rollout = build_command_flow_rollout(store, tensors)
    decisions = list(rollout.decisions)
    decisions[1] = dataclasses.replace(decisions[1], **_replanned(decisions, "step_cap"))
    decisions[2] = dataclasses.replace(decisions[2], command_from=1)
    replanned = dataclasses.replace(rollout, decisions=tuple(decisions))
    assert _through_text(replanned) == replanned
    assert [decision.replan_reason for decision in replanned.decisions] == [None, "step_cap", None]
    payload = to_json_dict(replanned.decisions[1])
    assert payload["schema_version"] == "1.4" and payload["data"]["replan_reason"] == "step_cap"
    with pytest.raises(ValueError, match="'later' is not one of"):
        from_json_dict(PolicyDecision, {**payload, "data": {**payload["data"], "replan_reason": "later"}})


def test_a_command_is_recorded_only_beside_its_span_and_path(store, tensors):
    """The command is what a span parsed to before its path was drawn: alone with the path, alone with the span or
    beside a Gaussian sample it is refused, and a span beside a zero-schedule path carries only its tokens'
    likelihood."""
    planning = build_command_flow_rollout(store, tensors).decisions[0].output
    for fields in ({"token_ids": None, "token_logprobs": None}, {"flow_trace": None}):
        with pytest.raises(ValueError, match="a command is the tool call a sampled span parsed to"):
            dataclasses.replace(planning, **fields)
    gaussian = _gaussian_output()
    with pytest.raises(ValueError, match="holds fields of more than one sampling trace"):
        dataclasses.replace(
            planning, **{name: getattr(gaussian, name) for name in ("policy_actions", "action_log_probs")}
        )
    zero = build_command_flow_rollout(store, tensors, schedule_kind="zero").decisions[0].output
    assert zero.command == RECORDED_COMMAND and zero.trace_kind == "categorical"


def test_a_reader_of_an_older_minor_reads_what_sets_no_newer_field(tensors, store, monkeypatch):
    rollout = build_policy_rollout(store)
    flow = build_flow_rollout(store, tensors)
    payloads = to_json_dict(rollout), to_json_dict(flow)
    assert [payload["schema_version"] for payload in payloads] == ["1.2", "1.3"]
    monkeypatch.setattr(schema, "SCHEMA_VERSION", (1, 2))
    assert from_json_dict(RobotTrajectory, payloads[0]) == rollout
    with pytest.raises(ValueError, match="schema_version 1.3 cannot be read by schema 1.2"):
        from_json_dict(RobotTrajectory, payloads[1])


def test_a_primitive_needs_no_task_success_and_is_written_at_1_5_which_a_1_4_reader_refuses(store, monkeypatch):
    """A primitive records a scripted command's steps and no decision, and need not succeed at the task; the source
    was added in 1.5, so its record names 1.5, a 1.4 envelope over it was edited, and a 1.4 reader asks for a newer
    Halo, while a demonstration keeps the bytes 1.2 wrote."""
    demonstration = build_demonstration(store)
    last = dataclasses.replace(demonstration.transitions[-1], success=False)
    primitive = dataclasses.replace(
        demonstration, source="primitive", success=False, transitions=(*demonstration.transitions[:-1], last)
    )
    payload = to_json_dict(primitive)
    assert payload["schema_version"] == f"{SCHEMA_VERSION[0]}.{SCHEMA_VERSION[1]}" == "1.5"
    assert to_json_dict(demonstration)["schema_version"] == "1.2" and _through_text(primitive) == primitive
    with pytest.raises(ValueError, match="this RobotTrajectory needs schema 1.5"):
        from_json_dict(RobotTrajectory, {**payload, "schema_version": "1.4"})
    with pytest.raises(ValueError, match="a demonstration must succeed"):
        dataclasses.replace(primitive, source="demonstration")
    monkeypatch.setattr(schema, "SCHEMA_VERSION", (1, 4))
    with pytest.raises(ValueError, match="schema_version 1.5 cannot be read by schema 1.4"):
        from_json_dict(RobotTrajectory, payload)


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


def test_a_trajectory_starts_from_the_state_its_spec_pins(store):
    rollout = build_policy_rollout(store)
    pinned = dataclasses.replace(rollout.episode, expected_initial_state_digest=rollout.initial_state_digest)
    started_there = dataclasses.replace(rollout, episode=pinned)
    assert _through_text(started_there) == started_there
    elsewhere = dataclasses.replace(pinned, expected_initial_state_digest=digest_of("elsewhere"))
    with pytest.raises(ValueError, match="not the [0-9a-f]{64} its episode spec pins"):
        dataclasses.replace(rollout, episode=elsewhere)
    with pytest.raises(ValueError, match="started from the state None"):
        dataclasses.replace(rollout, episode=pinned, initial_state_digest=None)
    with pytest.raises(ValueError, match="expected_initial_state_digest needs a lowercase sha256"):
        dataclasses.replace(pinned, expected_initial_state_digest="start")


def test_a_flow_path_round_trips_with_its_tensor_refs(store, tensors):
    rollout = build_flow_rollout(store, tensors)
    restored = _through_text(rollout)
    assert restored == rollout
    trace = restored.decisions[0].output.flow_trace
    assert (trace.num_steps, trace.latent_shape, trace.action_dim) == (3, (2, 6), 4)
    assert (trace.states.dtype, trace.states.shape, trace.log_densities.shape) == ("float32", (4, 2, 6), (3,))
    assert len(restored.tensor_refs()) == 4 * len(restored.decisions)
    for ref in restored.tensor_refs():
        assert tensors.get(ref).shape == ref.shape
    zero = build_flow_rollout(store, tensors, schedule_kind="zero")
    assert len(zero.tensor_refs()) == 3 * len(zero.decisions) and _through_text(zero) == zero


def _token_output():
    return PolicyOutput("p", 0, CHUNK, {"temperature": 1.0}, token_ids=(5, 6), token_logprobs=(-1.0, -2.0))


def _gaussian_output(log_probs=True):
    densities = ((-0.5,) * 4,) * 2 if log_probs else None
    return PolicyOutput("p", 0, CHUNK, {"temperature": 1.0}, policy_actions=CHUNK, action_log_probs=densities)


@pytest.mark.parametrize(
    ("build", "kind"),
    [
        (lambda tensors: _token_output(), "categorical"),
        (lambda tensors: _gaussian_output(), "gaussian"),
        (lambda tensors: _gaussian_output(log_probs=False), "deterministic"),
        (
            lambda tensors: dataclasses.replace(
                _gaussian_output(), fingerprints=build_flow_output(tensors, CHUNK).fingerprints
            ),
            "gaussian",
        ),
        (lambda tensors: build_flow_output(tensors, CHUNK), "flow_sde"),
        (lambda tensors: build_flow_output(tensors, CHUNK, schedule_kind="zero"), "deterministic"),
        (lambda tensors: PolicyOutput("p", 0, CHUNK, {}), "deterministic"),
    ],
    ids=[
        "tokens",
        "gaussian-sample",
        "gaussian-mean",
        "gaussian-with-fingerprints",
        "flow-sde",
        "flow-zero-schedule",
        "nothing",
    ],
)
def test_trace_kind_names_the_likelihood_an_output_carries(tensors, build, kind):
    assert build(tensors).trace_kind == kind


def test_records_an_older_schema_wrote_keep_their_trace_kinds():
    kinds = {
        name: {decision.output.trace_kind for decision in _old_record(name, envelope).decisions}
        for name, envelope in OLD_RECORDS["1.1"].items()
    }
    assert kinds == {
        "demonstration": set(),
        "gaussian_mean_rollout": {"deterministic"},
        "gaussian_rollout": {"gaussian"},
        "gaussian_sample_rollout": {"gaussian"},
        "token_rollout": {"categorical"},
    }


def test_a_zero_schedule_path_carries_no_likelihood_to_train_on(tensors):
    """The zero schedule draws no noise, so it has no transition density: its trace records none and its output is no
    sampled decision, while every other schedule records one density per transition."""
    zero = build_flow_output(tensors, CHUNK, schedule_kind="zero")
    sampled = build_flow_output(tensors, CHUNK)
    assert zero.trace_kind == "deterministic" and zero.flow_trace.log_densities is None
    with pytest.raises(ValueError, match="the zero schedule draws no noise and records no log_densities"):
        dataclasses.replace(zero.flow_trace, log_densities=sampled.flow_trace.log_densities)
    with pytest.raises(ValueError, match="every other schedule records one per transition"):
        dataclasses.replace(sampled.flow_trace, log_densities=None)


def _as_float64(ref):
    return dataclasses.replace(ref, dtype="float64")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda t: {"times": t.diffusion}, "transitions take times \\[4\\]"),
        (lambda t: {"diffusion": t.times}, "got \\{'diffusion': \\[4\\]\\}"),
        (lambda t: {"log_densities": t.times}, "got \\{'log_densities': \\[4\\]\\}"),
        (lambda t: {"log_densities": _as_float64(t.log_densities)}, "every tensor of a trace is float32"),
        (lambda t: {"states": _as_float64(t.states)}, "states are float32 \\[K \\+ 1, chunk, width\\]"),
        (lambda t: {"states": dataclasses.replace(t.states, shape=(4, 12))}, "states are float32"),
        (lambda t: {"states": dataclasses.replace(t.states, shape=(1, 2, 6))}, "with K >= 1"),
        (lambda t: {"action_dim": 0}, "action_dim 0 lies outside the latent width 6"),
        (lambda t: {"action_dim": 7}, "action_dim 7 lies outside the latent width 6"),
        (lambda t: {"schedule_fingerprint": "sqrt_tau-3"}, "schedule_fingerprint needs a lowercase sha256"),
        (lambda t: {"times": _as_float64(t.times)}, "every tensor of a trace is float32, got \\['float64'\\]"),
    ],
    ids=[
        "times",
        "diffusion",
        "log-densities-shape",
        "log-densities-dtype",
        "states-dtype",
        "states-rank",
        "no-transition",
        "no-action",
        "action-wider-than-latent",
        "fingerprint-not-a-digest",
        "times-dtype",
    ],
)
def test_a_flow_trace_agrees_with_its_shapes_and_dtypes(tensors, change, error):
    trace = build_flow_output(tensors, CHUNK).flow_trace
    with pytest.raises(ValueError, match=error):
        dataclasses.replace(trace, **change(trace))


def test_a_flow_output_names_what_it_sampled_with_and_fits_its_latent(tensors):
    output = build_flow_output(tensors, CHUNK)
    with pytest.raises(ValueError, match="names the checkpoint, processor and normalization it sampled with"):
        dataclasses.replace(output, fingerprints=None)
    with pytest.raises(ValueError, match="3 actions cannot decode from a flow latent of 2 positions"):
        dataclasses.replace(output, action_chunk=CHUNK + CHUNK[:1])
    with pytest.raises(ValueError, match="PolicyFingerprints.processor needs a lowercase sha256"):
        dataclasses.replace(output.fingerprints, processor="tokenizer.json")
    with pytest.raises(ValueError, match="TensorRef .* has a negative dimension"):
        TensorRef(digest=digest_of("x"), dtype="float32", shape=(2, -1))


@pytest.mark.parametrize(
    ("base", "taken"),
    [
        (_token_output, ("action_log_probs",)),
        (_token_output, ("flow_trace", "fingerprints")),
        (_gaussian_output, ("flow_trace", "fingerprints")),
        (lambda: _gaussian_output(log_probs=False), ("flow_trace", "fingerprints")),
    ],
    ids=["tokens-and-gaussian", "tokens-and-flow", "gaussian-sample-and-flow", "gaussian-mean-and-flow"],
)
def test_an_output_holding_two_traces_is_refused_on_construction_and_on_read(tensors, base, taken):
    """Each field is valid alone, so only the trace check stands between the pair and a decision a trainer would
    score under the wrong distribution."""
    output = base()
    other = build_flow_output(tensors, CHUNK) if "flow_trace" in taken else _gaussian_output()
    with pytest.raises(ValueError, match="holds fields of more than one sampling trace"):
        dataclasses.replace(output, **{name: getattr(other, name) for name in taken})
    payload = {**to_json_dict(output), "schema_version": to_json_dict(other)["schema_version"]}
    payload["data"].update({name: to_json_dict(other)["data"][name] for name in taken})
    with pytest.raises(ValueError, match="holds fields of more than one sampling trace"):
        from_json_dict(PolicyOutput, payload)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
