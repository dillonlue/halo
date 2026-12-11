"""A command flow expert on native LIBERO, on tiny Ministral 3 and Neso-4B towers under each release's own processor
and chat template: collected planning and motor decisions re-encode to their recorded token log-probabilities and
transition densities bit for bit at the worker's batch shape, the worker fills each forward with one kind, a command
persists until the re-plan rule fires, a span that parses to no command ends its episode, the sampling settings are
recorded and refused otherwise, feedback reaches the digest, and the family saves, loads, warm-starts and binds an
expert with its backbone."""

import asyncio
import dataclasses
import functools
import json
import struct

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

from halo.checkpoint.format import SAFETENSORS_WEIGHTS_FILE
from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore, file_sha256
from halo.robotics.libero import LIBERO_CAMERAS, LIBERO_GRIPPER_INDEX, lerobot_libero_state
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.distributions.flow_sde import FlowSdeTrace, rescore_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.checkpoints import (
    FLOW_EXPERT_RECORD_FILE,
    FLOW_HEADS_FILE,
    read_flow_expert_record,
)
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig, CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import COMMAND_FEATURES_INPUT
from halo.robotics.policies.libero_command_features import (
    LIBERO_COMMAND_FEATURES_VERSION,
    LIBERO_TOOL_NAMES,
    LiberoCommandFeatureScales,
)
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES, resolve_libero_flow_family
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_ROBOT_TOOLS,
    LIBERO_TOOL_COMMAND_MAX_TOKENS,
    ToolCommand,
    resolve_tool_turn_degrees,
)
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.vlm_conditioning.checkpoints import BACKBONE_FILE_SHA256, SAVED_BACKBONE_DIR
from halo.robotics.policies.vlm_conditioning.command_libero import CommandReplanRule, VlmCommandFlowLiberoPolicy
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import vlm_flow_libero_fingerprints
from halo.robotics.rl.flow_update_rows import read_flow_trace
from halo.robotics.rl.recorded_likelihoods import prepare_recorded, sampled_decisions
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_libero_command_flow_expert, load_libero_flow_expert
from halo.robotics.rollouts.policy_workers import (
    COMMAND_SAMPLING,
    FLOW_SCHEDULE_SAMPLING,
    CommandFlowModelWorker,
    build_command_flow_sampling,
    resolve_command_flow_sampling,
)
from halo.robotics.schema import FeedbackEvent, PolicyFingerprints, RobotObservation
from tests.common.flow_expert_backbone import tiny_flow_expert_config
from tests.common.repo import load_script_module
from tests.common.robot_episodes import build_decision_keys, digest_of
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE
from tests.common.tiny_vlm_backbones import (
    MOVE_TO,
    build_forced_span_loader,
    command_span_ids,
    force_command_span,
    libero_rows,
    save_tiny_command_flow_expert,
    save_tiny_vlm_flow_expert,
    span_tensors,
    tiny_vlm_backbone,
)

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
FAMILY = LIBERO_FLOW_FAMILIES["vlm_command"]
FAMILIES = sorted(VLM_CONDITIONING_FAMILIES)
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
TEMPERATURE = 0.7
SIZE = 32
# Commands persist for at most three steps, one per decision, and one correction arrives before the decision at step 4.
MAX_STEPS = 3
FEEDBACK_STEP = 4
FEEDBACK_TEXT = "Move the gripper left of the bowl."
# What each decision of a seven-step episode does under them: plan, or carry the command of the decision named; and
# why each planning decision ended the command before it.
DECISION_KINDS = ["plan", 0, 0, "plan", "plan", 4, 4]
REPLAN_REASONS = [None, None, None, "step_cap", "feedback", None, None]
START_ROTATION = Rotation.from_rotvec((2.9, 0.3, -0.4))
MOVE_BY = {"reasoning": "Reaching the bowl.", "name": "move_by", "arguments": {"eef_position_delta": [0.0, 0.05, 0.0]}}


@pytest.fixture(params=FAMILIES)
def model_type(request) -> str:
    return request.param


async def _correct_at_step(client, session, observations, decisions, next_index) -> FeedbackEvent | None:
    step = observations[-1].step_index
    if step != FEEDBACK_STEP:
        return None
    return FeedbackEvent(next_index, "rule", "fixed", FEEDBACK_TEXT, "test:fixed", step, (step,), False)


def _collect(
    expert,
    store: TrajectoryStore,
    *,
    episodes: int,
    horizon: int,
    max_tokens: int | None = None,
    hook=None,
    read: set | None = None,
):
    """``episodes`` members of one LIBERO episode on the fake server, which never succeeds, through the expert's
    binding and a worker of two rows whose spans are forced to :data:`MOVE_TO`; the trajectories, written to
    ``store``, the binding and the worker's policy. ``read``, when given, receives the bytes of each row of command
    features the worker's expert reads, copied out, as a reference held to the worker's tensor would move where its
    later tensors are allocated and so how some CPU kernels round."""
    binding, worker = load_libero_command_flow_expert(
        expert, store.images, store.tensors, device="cpu", max_batch=2, seed=3
    )
    force_command_span(worker.model, command_span_ids(worker.model, MOVE_TO), TEMPERATURE)
    if read is not None:
        worker.model.expert.register_forward_pre_hook(
            lambda _expert, args: read.update(row.numpy().tobytes() for row in args[2].command_features)
        )
    bound = worker.model.adapter.max_span_tokens if max_tokens is None else max_tokens
    sampling = build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=bound)
    episode = LIBERO.episode(seed=2, horizon=horizon, image_height=SIZE, image_width=SIZE)

    async def run():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2, success_at=0)) as pool:
            settings = RolloutSettings(sampling=sampling, executed_steps=1)
            try:
                return await collect_rollouts(
                    pool, [episode] * episodes, binding, worker, settings, feedback_hook=hook
                )
            finally:
                await worker.close()

    trajectories = asyncio.run(run())
    for trajectory in trajectories:
        store.write(trajectory)
    return trajectories, binding, worker.model


@pytest.fixture(scope="module", params=FAMILIES)
def collected(request, tmp_path_factory):
    """Two members of a seven-step episode, collected with commands of at most three chunks and one correction."""
    root = tmp_path_factory.mktemp(request.param)
    expert = save_tiny_command_flow_expert(root, request.param, max_command_steps=MAX_STEPS)
    store = TrajectoryStore(root / "store")
    trajectories, binding, policy = _collect(expert, store, episodes=2, horizon=7, hook=_correct_at_step)
    return trajectories, binding, policy, store


def _re_encoded(policy, binding, store, pairs):
    """The span log-probabilities and transition log-densities of the recorded ``(trajectory, decision)`` pairs,
    re-encoded together at the worker's two rows, as an update builds its rows: each input rebuilt from its
    trajectory, a planning decision's span as recorded and a motor decision's as its payload carries it."""
    rows = []
    for trajectory, decision in pairs:
        payload = prepare_recorded(binding, trajectory, decision).payload
        plans = decision.output.token_ids is not None
        span = list(decision.output.token_ids) if plans else payload["span_ids"]
        rows.append({**payload, "span_ids": span, "span_sampled": plans})
    observations = FAMILY.observations(policy, device="cpu")(rows)
    traces = [read_flow_trace(decision.output.flow_trace, store.tensors) for _, decision in pairs]
    trace = FlowSdeTrace(
        states=torch.cat([trace.states for trace in traces]),
        times=traces[0].times,
        diffusion=traces[0].diffusion,
        log_densities=torch.cat([trace.log_densities for trace in traces]),
        schedule_fingerprint=traces[0].schedule_fingerprint,
    )
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        densities = rescore_flow_trace(lambda x, tau: policy.velocity(x, tau, conditioning), trace, SDE).log_densities
    return conditioning.span_log_probs(TEMPERATURE), densities, observations


def test_planning_and_motor_decisions_re_encode_bit_for_bit_at_the_worker_s_batch(collected):
    """Every decision, re-encoded from its rebuilt input beside another decision than it was sampled with, gives its
    recorded transition log-densities bit for bit, and a planning decision its span's recorded token log-probabilities
    too; the record keeps each decision's unpadded prompt ids, the span's text and the command it parsed to."""
    trajectories, binding, policy, store = collected
    decisions = [(trajectory, decision) for trajectory in trajectories for decision in trajectory.decisions]
    assert {decision.output.trace_kind for _, decision in decisions} == {"command_flow", "flow_sde"}
    for index, pair in enumerate(decisions):
        rows = [pair, decisions[(index + 3) % len(decisions)]]
        log_probs, densities, observations = _re_encoded(policy, binding, store, rows)
        decision = pair[1]
        recorded = torch.tensor(store.tensors.get(decision.output.flow_trace.log_densities))
        assert torch.equal(densities[0], recorded), decision.decision_index
        prompt = observations["input_ids"][0][observations["attention_mask"][0].bool()]
        assert decision.prompt_token_ids == tuple(prompt.tolist())
        if decision.output.token_ids is None:
            continue
        span = decision.output.token_ids
        assert torch.equal(log_probs[0, : len(span)], torch.tensor(decision.output.token_logprobs))
        assert list(span) == command_span_ids(policy, MOVE_TO)
        assert decision.output.text == policy.adapter.processor.tokenizer.decode(span, skip_special_tokens=False)
        assert ToolCommand(**decision.output.command) == MOVE_TO


def test_the_worker_fills_each_forward_with_one_kind_and_a_packed_span_scores_as_alone(collected):
    """Planning and motor decisions queued in turn share no forward: each forward of the worker's two rows holds two
    decisions of one kind, and a planning decision packed beside another draws the span and the log-probabilities it
    draws in a forward of its own, whose padding row draws no span."""
    trajectories, binding, policy, _ = collected
    decisions = [(trajectory, decision) for trajectory in trajectories for decision in trajectory.decisions]
    payloads = {
        kind: [
            prepare_recorded(binding, trajectory, decision).payload
            for trajectory, decision in decisions
            if (decision.output.token_ids is not None) == kind
        ][:2]
        for kind in (True, False)
    }
    worker = CommandFlowModelWorker(
        policy,
        FAMILY.observations(policy, device="cpu"),
        tool_call_syntax=TOOL_CALL_SYNTAXES[policy.adapter.model_type],
        latent_shape=binding.latent_shape,
        describe_numerics=functools.partial(FAMILY.numerics, policy),
        policy_version=0,
        max_batch=2,
        batch_window_s=1.0,
    )
    kinds = []
    act_batch = worker.act_batch
    worker.act_batch = lambda rows, sampling, keys: kinds.append(
        [row["span_ids"] is None for row in rows]
    ) or act_batch(rows, sampling, keys)
    sampling = build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=policy.adapter.max_span_tokens)
    queued = [payloads[True][0], payloads[False][0], payloads[True][1], payloads[False][1]]

    keys = build_decision_keys(len(queued))

    async def run():
        try:
            return await asyncio.gather(
                *(worker.act(payload, sampling, key) for payload, key in zip(queued, keys, strict=True))
            )
        finally:
            await worker.close()

    answers = [answer for answer, _ in asyncio.run(run())]
    assert sorted(kinds) == [[False, False], [True, True]]
    drawn = []
    sample_span = policy.sample_span
    policy.sample_span = lambda *args, **kwargs: drawn.append(sample_span(*args, **kwargs)) or drawn[-1]
    try:
        for payload, packed, key in zip(payloads[True], answers[::2], keys[::2], strict=True):
            [alone] = act_batch([payload], sampling, [key])
            assert packed["span_ids"] == alone["span_ids"] == command_span_ids(policy, MOVE_TO)
            assert packed["span_log_probs"] == alone["span_log_probs"]
            assert drawn[-1].observations["span_lengths"].tolist() == [len(alone["span_ids"]), 0]
    finally:
        del policy.sample_span


@pytest.fixture(scope="module", params=FAMILIES)
def collected_reading(request, tmp_path_factory):
    """:func:`collected`'s episodes from an expert that reads the command features, its projection drawn, with every
    row of them its worker's expert read."""
    root = tmp_path_factory.mktemp(f"{request.param}-features")
    expert = save_tiny_command_flow_expert(root, request.param, max_command_steps=MAX_STEPS, command_features=True)
    store, read = TrajectoryStore(root / "store"), set()
    trajectories, binding, policy = _collect(expert, store, episodes=2, horizon=7, hook=_correct_at_step, read=read)
    return trajectories, binding, policy, store, read


def test_a_reader_of_command_features_acts_on_the_features_its_update_rebuilds_bit_for_bit(collected_reading):
    """Each decision's rebuilt payload names where its command was issued: the 8-D state of the decision that sampled
    it, its own when it plans, and the steps since. Re-encoded as an update builds its rows, every decision gives its
    recorded transition log-densities bit for bit, a planning decision its span's token log-probabilities too, and its
    command features are, bit for bit, a row the worker's expert read: a planning decision's those of the command it
    had just drawn, a move_to issued at its own state, and a motor decision's a third or two thirds of the step cap
    later."""
    trajectories, binding, policy, store, read = collected_reading
    kinds = ["plan" if d.output.token_ids is not None else d.command_from for d in trajectories[0].decisions]
    assert kinds == DECISION_KINDS
    decisions = [(trajectory, decision) for trajectory in trajectories for decision in trajectory.decisions]
    tool = torch.tensor([float(name == "move_to") for name in LIBERO_TOOL_NAMES])
    for index, (trajectory, decision) in enumerate(decisions):
        payload = prepare_recorded(binding, trajectory, decision).payload
        issued = decision if decision.command_from is None else trajectory.decisions[decision.command_from]
        state = trajectory.transitions[issued.step_index].observation.state
        assert payload["command_state"] == [float(value) for value in lerobot_libero_state(state)]
        assert payload["command_steps"] == decision.step_index - issued.step_index
        log_probs, densities, observations = _re_encoded(
            policy, binding, store, [(trajectory, decision), decisions[(index + 3) % len(decisions)]]
        )
        recorded = torch.tensor(store.tensors.get(decision.output.flow_trace.log_densities))
        assert torch.equal(densities[0], recorded), decision.decision_index
        if decision.output.token_ids is not None:
            span = decision.output.token_ids
            assert torch.equal(log_probs[0, : len(span)], torch.tensor(decision.output.token_logprobs))
        features = observations[COMMAND_FEATURES_INPUT][0]
        assert torch.equal(features[: len(LIBERO_TOOL_NAMES)], tool)
        assert float(features[-1]) == pytest.approx(payload["command_steps"] / MAX_STEPS)
        assert features.numpy().tobytes() in read, decision.decision_index


def test_a_command_persists_until_the_step_cap_and_a_correction_have_it_plan_again(collected):
    """A move_to never completes on LIBERO, so each command is carried until its third step or a correction: the
    record names the planning decision each motor decision carries, which holds no token of its own, and why each
    planning decision ended the command before it; the update's rebuild of every decision carries the same span."""
    trajectories, binding, _, _ = collected
    for trajectory in trajectories:
        kinds = [
            "plan" if decision.output.token_ids is not None else decision.command_from
            for decision in trajectory.decisions
        ]
        assert kinds == DECISION_KINDS
        assert [decision.replan_reason for decision in trajectory.decisions] == REPLAN_REASONS
        assert trajectory.termination.reason == "horizon"
        for decision in trajectory.decisions:
            prepared = prepare_recorded(binding, trajectory, decision)
            carried = None if decision.command_from is None else list(trajectory.decisions[0].output.token_ids)
            assert prepared.command_from == decision.command_from and prepared.payload["span_ids"] == carried


def test_a_correction_reaches_the_payload_and_the_digest_and_rebuilds(collected, tmp_path):
    """The decisions from the correction's step on show its text, which the digest covers: the update rebuilds each
    decision's input from the trajectory, and a trajectory whose correction reads otherwise no longer rebuilds."""
    trajectories, binding, _, _ = collected
    trajectory = trajectories[0]
    shown = [prepare_recorded(binding, trajectory, decision).payload["feedback"] for decision in trajectory.decisions]
    assert shown == [None] * FEEDBACK_STEP + [FEEDBACK_TEXT] * (len(DECISION_KINDS) - FEEDBACK_STEP)
    edited = dataclasses.replace(
        trajectory, feedback=(dataclasses.replace(trajectory.feedback[0], text="Move the gripper right."),)
    )
    with pytest.raises(ValueError, match="the rebuilt input hashes to"):
        prepare_recorded(binding, edited, edited.decisions[FEEDBACK_STEP])


def test_the_sampling_settings_are_recorded_and_every_sampled_unit_is_read_back(collected):
    trajectories, _, policy, store = collected
    expected = build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=policy.adapter.max_span_tokens)
    assert expected == {
        FLOW_SCHEDULE_SAMPLING: SDE.to_json_dict(),
        COMMAND_SAMPLING: {"temperature": TEMPERATURE, "max_tokens": LIBERO_TOOL_COMMAND_MAX_TOKENS},
    }
    for trajectory in trajectories:
        assert {json.dumps(decision.output.sampling) for decision in trajectory.decisions} == {json.dumps(expected)}
        units = [likelihood.numel() for _, likelihood in sampled_decisions(trajectory, store.tensors)]
        spans = [len(decision.output.token_ids or ()) for decision in trajectory.decisions]
        assert units == [span + SDE.num_steps for span in spans]


def test_a_span_that_parses_to_no_command_ends_the_episode_with_its_tokens_and_no_path(model_type, tmp_path):
    """A bound of two tokens cuts every span before its turn ends: the episode ends invalid_action at its first
    decision, which records the two tokens and their log-probabilities, re-encoded bit for bit, and no path."""
    expert = save_tiny_command_flow_expert(tmp_path, model_type)
    store = TrajectoryStore(tmp_path / "store")
    trajectories, binding, policy = _collect(expert, store, episodes=1, horizon=4, max_tokens=2)
    (trajectory,) = trajectories
    (decision,) = trajectory.decisions
    output = decision.output
    assert trajectory.termination.reason == "invalid_action" and not trajectory.transitions
    assert not output.valid and "holds no LIBERO tool command" in output.error
    assert list(output.token_ids) == command_span_ids(policy, MOVE_TO)[:2] and len(output.token_logprobs) == 2
    assert output.flow_trace is None and output.command is None and output.trace_kind == "categorical"
    payload = prepare_recorded(binding, trajectory, decision).payload
    observations = FAMILY.observations(policy, device="cpu")([payload, payload])
    ids, lengths = span_tensors([list(output.token_ids)] * 2, policy.adapter.max_span_tokens)
    observations = policy.adapter.with_spans(observations, ids, lengths, sampled=torch.ones(2, dtype=torch.bool))
    with torch.no_grad():
        log_probs = policy.encode_observation(observations).span_log_probs(TEMPERATURE)
    assert torch.equal(log_probs[0, :2], torch.tensor(output.token_logprobs))


_VALID = build_command_flow_sampling(SDE, temperature=1.0, max_tokens=8)


@pytest.mark.parametrize(
    ("sampling", "error"),
    [
        ({FLOW_SCHEDULE_SAMPLING: SDE.to_json_dict()}, r"these sampling settings hold \['flow_schedule'\]"),
        ({**_VALID, "temperature": 1.0}, r"hold \['command', 'flow_schedule', 'temperature'\]"),
        ({**_VALID, COMMAND_SAMPLING: {**_VALID[COMMAND_SAMPLING], "top_k": 50}}, "top-k or top-p would draw"),
        ({**_VALID, COMMAND_SAMPLING: {**_VALID[COMMAND_SAMPLING], "top_p": 0.9}}, "top-k or top-p would draw"),
        ({**_VALID, COMMAND_SAMPLING: {"temperature": 1.0}}, "top-k or top-p would draw"),
        ({**_VALID, COMMAND_SAMPLING: {"temperature": 0.0, "max_tokens": 8}}, "positive, finite temperature"),
        ({**_VALID, COMMAND_SAMPLING: {"temperature": True, "max_tokens": 8}}, "positive, finite temperature"),
        ({**_VALID, COMMAND_SAMPLING: {"temperature": 1.0, "max_tokens": 0}}, "an int from 1, got 0"),
        ({**_VALID, COMMAND_SAMPLING: {"temperature": 1.0, "max_tokens": 8.0}}, "an int from 1, got 8.0"),
        ({**_VALID, FLOW_SCHEDULE_SAMPLING: {"kind": "sqrt_tau"}}, "a Flow-SDE schedule is given by"),
    ],
    ids=[
        "no-command",
        "stray-temperature",
        "top-k",
        "top-p",
        "no-bound",
        "zero-temperature",
        "bool-temperature",
        "zero-bound",
        "float-bound",
        "bad-schedule",
    ],
)
def test_sampling_settings_other_than_a_schedule_and_a_span_draw_are_refused(sampling, error):
    with pytest.raises(ValueError, match=error):
        resolve_command_flow_sampling(sampling)
    assert resolve_command_flow_sampling(_VALID).max_tokens == 8


def test_the_worker_refuses_a_span_bound_past_the_adapter_s(tmp_path):
    _, worker = load_libero_command_flow_expert(
        save_tiny_command_flow_expert(tmp_path, "qwen3_5"),
        ImageStore(tmp_path / "images"),
        TensorStore(tmp_path / "tensors"),
        device="cpu",
        max_batch=1,
    )
    payload = {
        **libero_rows(ImageStore(tmp_path / "rows"), ["pick up the bowl"])[0],
        "feedback": None,
        "span_ids": None,
    }
    bound = LIBERO_TOOL_COMMAND_MAX_TOKENS + 1
    with pytest.raises(ValueError, match=f"draws at most the adapter's max_span_tokens 112 .* got max_tokens {bound}"):
        worker.act_batch(
            [payload], build_command_flow_sampling(SDE, temperature=1.0, max_tokens=bound), build_decision_keys(1)
        )


def _state(y: float = 0.0, *, gap: float = 0.04, rotation: Rotation = START_ROTATION) -> dict:
    """A native LIBERO state: the end effector ``y`` metres along +y of a fixed start, at ``rotation``, the fingers
    ``gap`` apart."""
    return {
        "robot0_eef_pos": (0.1, 0.2 + y, 1.0),
        "robot0_eef_quat": tuple(rotation.as_quat()),
        "robot0_gripper_qpos": (gap / 2, -gap / 2),
        "robot0_joint_pos": (0.0,) * 7,
    }


RULE = CommandReplanRule(max_steps=3)
MOVE = ToolCommand("Reaching the bowl.", "move_by", {"eef_position_delta": [0.0, 0.05, 0.0]})
CLOSE = ToolCommand("Closing on the bowl.", "set_gripper", {"gripper": "close"})
OPEN = ToolCommand("Releasing the bowl.", "set_gripper", {"gripper": "open"})
# The gripper commands a chunk of two steps executed: LIBERO's +1 closes, -1 opens.
CLOSING, OPENING = (1.0, 1.0), (-1.0, -1.0)


@pytest.mark.parametrize(
    ("command", "previous", "current", "steps", "gripper", "new_feedback", "reason"),
    [
        (MOVE, _state(), _state(0.0451), 1, CLOSING, False, "completed"),
        (MOVE, _state(0.03), _state(0.0451), 2, CLOSING, False, "completed"),
        (MOVE, _state(), _state(0.0449), 1, CLOSING, False, None),
        (MOVE, _state(0.02), _state(0.0206), 2, CLOSING, False, None),
        (MOVE, _state(0.02), _state(0.0204), 2, CLOSING, False, "stalled"),
        (MOVE, _state(0.02), _state(0.01), 2, CLOSING, False, "stalled"),
        (MOVE, _state(0.01), _state(0.02), 3, CLOSING, False, "step_cap"),
        (MOVE, _state(), _state(0.05), 1, CLOSING, True, "feedback"),
        (CLOSE, _state(), _state(gap=0.0391), 1, CLOSING, False, "completed"),
        (CLOSE, _state(), _state(), 1, CLOSING, False, "completed"),
        (CLOSE, _state(), _state(), 1, OPENING, False, "stalled"),
        (CLOSE, _state(), _state(), 1, (1.0, -1.0), False, "stalled"),
        (CLOSE, _state(), _state(gap=0.038), 1, CLOSING, False, None),
        (CLOSE, _state(), _state(gap=0.042), 1, CLOSING, False, "stalled"),
        (OPEN, _state(gap=0.0745), _state(gap=0.075), 2, OPENING, False, "completed"),
        (OPEN, _state(gap=0.0745), _state(gap=0.075), 2, CLOSING, False, None),
        (OPEN, _state(gap=0.05), _state(gap=0.0503), 2, OPENING, False, "stalled"),
        (OPEN, _state(gap=0.05), _state(gap=0.0508), 2, OPENING, False, None),
        (OPEN, _state(gap=0.05), _state(gap=0.06), 2, OPENING, False, None),
        (MOVE_TO, _state(), _state(0.01), 1, CLOSING, False, None),
        (MOVE_TO, _state(), _state(0.0003), 1, CLOSING, False, "stalled"),
    ],
    ids=[
        "move-within-5mm",
        "move-within-5mm-of-its-start-in-a-later-chunk",
        "move-just-past-5mm",
        "move-0.6mm-closer",
        "move-0.4mm-closer",
        "move-away",
        "third-step",
        "correction-before-completion",
        "close-settled",
        "close-closed-on-its-way",
        "close-unmoved-and-never-closed",
        "close-closed-only-in-part",
        "close-closing",
        "close-opening",
        "open-settled-wide",
        "open-settled-wide-but-commanded-closed",
        "open-settled-narrow",
        "open-0.8mm-wider",
        "open-opening",
        "move-to-moving",
        "move-to-still",
    ],
)
def test_the_replan_rule_fires_on_each_condition_at_its_threshold(
    command, previous, current, steps, gripper, new_feedback, reason
):
    """A correction comes first, then the step cap, completion and a stall below a tenth of the executor's
    tolerances. A set_gripper completes only after a chunk that commanded the gripper its way, so a gap already
    steady before it does not complete a close the policy never ran; a move_to, whose base-frame target LIBERO cannot
    place, only stalls."""
    resolved = RULE.resolve_replan(
        command, _state(), previous, current, steps=steps, gripper_commands=gripper, new_feedback=new_feedback
    )
    assert resolved == reason


@pytest.mark.parametrize(
    ("extra_rad", "still", "reason"),
    [(0.04, False, "completed"), (0.06, False, None), (0.06, True, "stalled")],
    ids=["turned-within-0.05rad", "turned-0.06rad-short", "turning-stopped"],
)
def test_a_turning_move_completes_on_its_rotation_too(extra_rad, still, reason):
    """The arm reached its position and turned from a non-trivial start, the turn applied on the left as LIBERO's OSC
    applies it; a command asking ``extra_rad`` more about the same axis completes within 0.05 rad, and short of it
    carries on while it turns in place over the last chunk and stalls once it stops."""
    now = Rotation.from_rotvec((2.6, 0.9, -0.1))
    turned = (now * START_ROTATION.inv()).as_rotvec()
    asked = Rotation.from_rotvec(turned * (1 + extra_rad / np.linalg.norm(turned)))
    arguments = {"eef_position_delta": [0.0, 0.05, 0.0], "eef_rotation_delta_deg": resolve_tool_turn_degrees(asked)}
    command = ToolCommand("Turning.", "move_by", arguments)
    current = _state(0.05, rotation=now)
    previous = current if still else _state(0.05)
    resolved = RULE.resolve_replan(
        command, _state(), previous, current, steps=2, gripper_commands=(), new_feedback=False
    )
    assert resolved == reason
    with pytest.raises(ValueError, match="max_steps is a command's executed steps, an int from 1, got 0"):
        CommandReplanRule(max_steps=0)


def _binding(collected, tmp_path, max_steps: int = MAX_STEPS) -> VlmCommandFlowLiberoPolicy:
    """A binding of the collected expert's adapter under a cap of ``max_steps``, recording into fresh stores."""
    policy = collected[2]
    fingerprints = PolicyFingerprints(digest_of("checkpoint"), digest_of("processor"), digest_of("bounds"))
    return VlmCommandFlowLiberoPolicy(
        "vlm_command:test",
        ImageStore(tmp_path / "images"),
        TensorStore(tmp_path / "tensors"),
        config=policy.config,
        adapter=policy.adapter,
        replan_rule=CommandReplanRule(max_steps=max_steps),
        fingerprints=fingerprints,
    )


def _planned_context(
    binding,
    collected,
    positions,
    *,
    steps=None,
    command=MOVE_BY,
    gripper=1.0,
    feedback_step=None,
    observations=True,
) -> DecisionContext:
    """A context after ``command`` (a move_by of +5 cm in y) planned at step 0 and carried by every later decision:
    the end effector ``positions[k]`` metres along +y before decision ``k``, at step ``steps[k]`` (``k`` unless given),
    the last of them the current decision, each decision's chunk commanding the gripper ``gripper``, with a correction
    issued at ``feedback_step`` when given."""
    chunk = tuple((0.0,) * LIBERO_GRIPPER_INDEX + (gripper,) for _ in range(4))
    planning = dataclasses.replace(collected[0][0].decisions[0].output, command=command, action_chunk=chunk)
    motor = dataclasses.replace(collected[0][0].decisions[1].output, action_chunk=chunk)
    generator = np.random.default_rng(0)
    seen = [
        RobotObservation(
            step,
            tuple(
                binding.images.put(generator.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8), camera)
                for camera in LIBERO_CAMERAS
            ),
            _state(y),
            "pick up the bowl",
        )
        for step, y in zip(steps or range(len(positions)), positions, strict=True)
    ]
    events = ()
    if feedback_step is not None:
        events = (FeedbackEvent(0, "rule", "fixed", FEEDBACK_TEXT, "test:fixed", feedback_step, (), False),)
    return DecisionContext(
        instruction="pick up the bowl",
        observations=(seen[-1],),
        previous_outputs=(planning, *[motor] * (len(seen) - 2)),
        feedback=events,
        decision_observations=tuple(seen[:-1]) if observations else (),
    )


@pytest.mark.parametrize(
    ("positions", "steps", "command", "gripper", "feedback_step", "reason"),
    [
        ([0.0, 0.02], None, MOVE_BY, 1.0, None, None),
        ([0.0, 0.046], None, MOVE_BY, 1.0, None, "completed"),
        ([0.0, 0.02, 0.0203], None, MOVE_BY, 1.0, None, "stalled"),
        ([0.0, 0.01, 0.02, 0.03], None, MOVE_BY, 1.0, None, "step_cap"),
        ([0.0, 0.02], [0, 3], MOVE_BY, 1.0, None, "step_cap"),
        ([0.0, 0.0], None, dataclasses.asdict(CLOSE), 1.0, None, "completed"),
        ([0.0, 0.0], None, dataclasses.asdict(CLOSE), -1.0, None, "stalled"),
        ([0.0, 0.02], None, MOVE_BY, 1.0, 1, "feedback"),
        ([0.0, 0.02], None, MOVE_BY, 1.0, 0, None),
    ],
    ids=[
        "progressing",
        "completed",
        "stalled",
        "step-cap",
        "step-cap-in-one-long-chunk",
        "close-commanded",
        "close-never-commanded",
        "new-correction",
        "correction-it-planned-with",
    ],
)
def test_the_binding_plans_again_when_the_rule_reads_so_from_the_states_it_was_shown(
    collected, tmp_path, positions, steps, command, gripper, feedback_step, reason
):
    """The binding reads the state the command started at from the planning decision's observation and the one a
    chunk ago from the last decision's, counts the steps executed since the span, whatever the chunks, and reads the
    gripper commands the last chunk executed: a carried command names its planning decision and its span, a re-plan
    names its reason, and the digest covers both."""
    binding = _binding(collected, tmp_path)
    context = _planned_context(
        binding, collected, positions, steps=steps, command=command, gripper=gripper, feedback_step=feedback_step
    )
    prepared = binding.prepare(context)
    span = list(context.previous_outputs[0].token_ids)
    carried = (0, span, None) if reason is None else (None, None, reason)
    assert (prepared.command_from, prepared.payload["span_ids"], prepared.replan_reason) == carried
    assert prepared.payload["feedback"] == (None if feedback_step is None else FEEDBACK_TEXT)
    observations = FAMILY.observations(collected[2], device="cpu")([prepared.payload])
    prompt = observations["input_ids"][0][observations["attention_mask"][0].bool()]
    assert prepared.prompt_token_ids == tuple(prompt.tolist())


def test_the_correction_s_text_reaches_the_payload_and_the_digest(collected, tmp_path):
    """Two decisions that carry one command and differ only in the correction's text differ in payload and digest."""
    binding = _binding(collected, tmp_path)
    context = _planned_context(binding, collected, [0.0, 0.02], feedback_step=0)
    reworded = dataclasses.replace(
        context, feedback=(dataclasses.replace(context.feedback[0], text="Move the gripper right."),)
    )
    prepared, other = binding.prepare(context), binding.prepare(reworded)
    assert prepared.command_from == other.command_from == 0
    assert (prepared.payload["feedback"], other.payload["feedback"]) == (FEEDBACK_TEXT, "Move the gripper right.")
    assert prepared.digest != other.digest


def test_the_binding_refuses_a_context_without_the_observations_of_its_decisions(collected, tmp_path):
    binding = _binding(collected, tmp_path)
    context = _planned_context(binding, collected, [0.0, 0.02], observations=False)
    with pytest.raises(ValueError, match="reads the observation each earlier decision was made on"):
        binding.prepare(context)


def _assert_same_weights(loaded, policy) -> None:
    expected, held = policy.state_dict(), loaded.state_dict()
    assert held.keys() == expected.keys()
    assert not [name for name, tensor in expected.items() if not torch.equal(held[name], tensor)]


def test_the_family_saves_loads_and_binds_an_expert_with_its_trained_backbone(model_type, tmp_path):
    """A saved command expert resolves to the family and records its command interface; once its backbone moved, the
    update saves the backbone with the expert, the reload holds every weight bit for bit and acts alike, and the
    checkpoint fingerprint moves while the input and bounds fingerprints stay."""
    parent = save_tiny_command_flow_expert(tmp_path / "start", model_type, max_command_steps=MAX_STEPS)
    assert resolve_libero_flow_family(parent) is FAMILY and FAMILY.resolve(parent) == parent
    record = read_flow_expert_record(parent, FAMILY.record_format)
    assert json.loads(record["tools"]) == list(LIBERO_ROBOT_TOOLS) and record["show_feedback"]
    assert record["max_span_tokens"] == LIBERO_TOOL_COMMAND_MAX_TOKENS
    policy, directory = FAMILY.load(parent, device="cpu")
    assert (
        isinstance(policy, CommandFlowExpertPolicy)
        and record["span_terminator"] == policy.adapter.processor.tokenizer.eos_token
    )
    images, tensors = ImageStore(tmp_path / "images"), TensorStore(tmp_path / "tensors")
    first = FAMILY.binding(str(parent), policy, directory, images, tensors)
    assert isinstance(first, VlmCommandFlowLiberoPolicy) and first.replan_rule.max_steps == MAX_STEPS
    with torch.no_grad():
        policy.backbone.get_input_embeddings().weight.add_(0.5)
    child = FAMILY.save_updated_expert(policy, tmp_path / "child", parent=parent, backbone_trained=True)
    saved = read_flow_expert_record(child, FAMILY.record_format)
    assert saved["derived_from"]["expert_checkpoint"] == first.fingerprints.checkpoint
    assert saved[BACKBONE_FILE_SHA256] == file_sha256(child / SAVED_BACKBONE_DIR / SAFETENSORS_WEIGHTS_FILE)
    reloaded, _ = FAMILY.load(child, device="cpu")
    _assert_same_weights(reloaded, policy)
    second = FAMILY.binding(str(child), reloaded, child, images, tensors)
    assert second.fingerprints.checkpoint != first.fingerprints.checkpoint
    assert (second.fingerprints.processor, second.fingerprints.normalization) == (
        first.fingerprints.processor,
        first.fingerprints.normalization,
    )
    rows = [
        {**row, "feedback": FEEDBACK_TEXT, "span_ids": command_span_ids(policy, MOVE_TO)}
        for row in libero_rows(images, ["a", "b"])
    ]
    noise = torch.randn(
        2, policy.config.chunk_size, policy.config.action_dim, generator=torch.Generator().manual_seed(1)
    )
    with torch.no_grad():
        velocities = [
            model.velocity(
                noise,
                torch.tensor([0.3, 0.8]),
                model.encode_observation(FAMILY.observations(model, device="cpu")(rows)),
            )
            for model in (policy.eval(), reloaded)
        ]
    assert torch.equal(*velocities)
    with pytest.raises(ValueError, match="load it with load_libero_command_flow_expert"):
        load_libero_flow_expert(child, images, tensors, device="cpu")


def _flip_lowest_mantissa_bit(path) -> None:
    """Flips the lowest mantissa bit of the first value of the first fp32 tensor in the safetensors file at
    ``path``: a change below a bf16 rounding step."""
    with open(path, "r+b") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
        start = next(entry for name, entry in header.items() if name != "__metadata__" and entry["dtype"] == "F32")
        handle.seek(8 + size + start["data_offsets"][0])
        first = handle.read(1)[0]
        handle.seek(-1, 1)
        handle.write(bytes([first ^ 1]))


def test_a_saved_backbone_changed_below_a_bf16_step_is_refused_and_moves_the_fingerprint(tmp_path):
    """The bf16 weights fingerprint cannot see a flipped lowest mantissa bit of the saved backbone: the record's
    sha256 of the weights file refuses the load, naming the file, and enters the checkpoint fingerprint."""
    parent = save_tiny_command_flow_expert(tmp_path / "start", "qwen3_5")
    policy, _ = FAMILY.load(parent, device="cpu")
    child = FAMILY.save_updated_expert(policy, tmp_path / "child", parent=parent, backbone_trained=True)
    record = read_flow_expert_record(child, FAMILY.record_format)
    moved = {**record, BACKBONE_FILE_SHA256: digest_of("another file")}
    assert (
        vlm_flow_libero_fingerprints(child, moved).checkpoint != vlm_flow_libero_fingerprints(child, record).checkpoint
    )
    weights = child / SAVED_BACKBONE_DIR / SAFETENSORS_WEIGHTS_FILE
    _flip_lowest_mantissa_bit(weights)
    with pytest.raises(ValueError, match=f"{weights} hashes to .* by less than its bf16 weights fingerprint shows"):
        FAMILY.load(child, device="cpu")


def test_the_family_builds_over_fp32_and_warm_starts_from_a_vlm_expert_of_its_backbone(tmp_path):
    """The expert of a ``vlm`` flow expert over the same backbone, read layer, width and bounds loads into a command
    policy bit for bit; an expert of other sizes, over other weights or under other bounds is refused, naming what
    differs, and so is a backbone the family would not store in fp32."""
    model_type = "qwen3_5"
    plain = save_tiny_vlm_flow_expert(tmp_path / "plain", model_type)
    policy, _ = FAMILY.load(save_tiny_command_flow_expert(tmp_path / "command", model_type), device="cpu")
    FAMILY.load_warm_start_expert(policy, plain)
    heads = load_file(plain / FLOW_HEADS_FILE)
    assert heads.keys() == {f"expert.{name}" for name in policy.expert.state_dict()}
    assert all(torch.equal(policy.state_dict()[name], tensor) for name, tensor in heads.items())
    wider = CommandFlowExpertPolicy(
        tiny_flow_expert_config(CommandFlowExpertConfig, chunk_size=4, action_dim=7, hidden_size=64),
        policy.backbone,
        policy.adapter,
    )
    with pytest.raises(ValueError, match=r"differs from this command policy in \['expert.hidden_size'\]"):
        FAMILY.load_warm_start_expert(wider, plain)
    other = CommandFlowExpertPolicy(policy.config, tiny_vlm_backbone(model_type, seed=1), policy.adapter)
    with pytest.raises(ValueError, match=r"in \['backbone.weights_sha256'\]"):
        FAMILY.load_warm_start_expert(other, plain)
    bounds = policy.adapter.proprio_bounds
    policy.adapter.proprio_bounds = dataclasses.replace(
        bounds, q01=tuple(v + 5 for v in bounds.q01), q99=tuple(v + 5 for v in bounds.q99)
    )
    with pytest.raises(ValueError, match=r"in \['proprio_bounds'\]"):
        FAMILY.load_warm_start_expert(policy, plain)
    with pytest.raises(ValueError, match="stores its backbone in fp32"):
        FAMILY.build_policy(
            "unused",
            policy.config,
            revision=None,
            attn_implementation=None,
            dtype=torch.bfloat16,
            device="cpu",
            demonstrations=(),
        )


def test_a_reader_of_command_features_records_them_and_warm_starts_its_projection_at_zero(tmp_path):
    """An expert that reads command features records their layout and scales and reloads with them and its projection
    bit for bit; one that reads none records no entry, as every record before them, and reloads reading none. A reader
    warm-starts from a vlm expert, every weight of it loaded and the projection kept at zero output. A warm start
    refuses an expert that read them into a policy that reads none, and one that scaled them otherwise; a load refuses
    a record of another layout version."""
    model_type = "qwen3_5"
    plain = save_tiny_vlm_flow_expert(tmp_path / "plain", model_type)
    reader_dir = save_tiny_command_flow_expert(tmp_path / "reader", model_type, command_features=True)
    record = read_flow_expert_record(reader_dir, FAMILY.record_format)
    scales = LiberoCommandFeatureScales(max_steps=CommandFlowExpertConfig().max_command_steps)
    assert record["command_features"] == scales.to_json_dict()
    assert record["command_features"]["version"] == LIBERO_COMMAND_FEATURES_VERSION
    reader, _ = FAMILY.load(reader_dir, device="cpu")
    assert reader.config.command_features and reader.adapter.command_feature_scales == scales
    heads = load_file(reader_dir / FLOW_HEADS_FILE)
    assert heads["expert.command_proj.2.weight"].abs().sum() > 0
    assert all(torch.equal(reader.state_dict()[name], tensor) for name, tensor in heads.items())
    off_dir = save_tiny_command_flow_expert(tmp_path / "off", model_type)
    assert "command_features" not in read_flow_expert_record(off_dir, FAMILY.record_format)
    off, _ = FAMILY.load(off_dir, device="cpu")
    assert off.adapter.command_feature_scales is None and off.expert.command_proj is None

    fresh = CommandFlowExpertPolicy(reader.config, reader.backbone, reader.adapter)
    FAMILY.load_warm_start_expert(fresh, plain)
    assert all(
        torch.equal(fresh.state_dict()[name], tensor) for name, tensor in load_file(plain / FLOW_HEADS_FILE).items()
    )
    output = fresh.expert.command_proj[-1]
    assert not output.weight.any() and not output.bias.any()
    with pytest.raises(ValueError, match=r"differs from this command policy in \['command_features'\]"):
        FAMILY.load_warm_start_expert(off, reader_dir)
    reader.adapter.command_feature_scales = dataclasses.replace(scales, translation_m=0.2)
    with pytest.raises(ValueError, match=r"differs from this command policy in \['command_features'\]"):
        FAMILY.load_warm_start_expert(reader, reader_dir)
    path = reader_dir / FLOW_EXPERT_RECORD_FILE
    path.write_text(path.read_text().replace(LIBERO_COMMAND_FEATURES_VERSION, "halo-libero-command-features/0"))
    with pytest.raises(ValueError, match="laid out as .*'halo-libero-command-features/0'"):
        FAMILY.load(reader_dir, device="cpu")


def test_collect_rollouts_runs_a_command_expert_and_reports_its_commands(tmp_path, capsys, monkeypatch):
    """collect_rollouts.py --policy command_flow_expert loads the expert through its family and records its spans at
    the record's bound: forced spans parse and each runs its two steps before its cap re-plans it, and a two-token
    bound parses none. A bound past the record's, the flags of another policy, and an expert of the other kind stop it
    before any model loads."""
    expert = save_tiny_command_flow_expert(tmp_path, "qwen3_5", max_command_steps=2)
    monkeypatch.setattr(
        COLLECT, "load_libero_command_flow_expert", build_forced_span_loader(COLLECT.load_libero_command_flow_expert)
    )
    flags = ["--policy", "command_flow_expert", "--model", str(expert), "--task", "pick_up_the_alphabet_soup"]
    flags += ["--scene-split", "libero_object", "--horizon", "4", "--executed-steps", "1", "--image-size", str(SIZE)]
    flags += ["--flow-schedule", "sqrt_tau", "--flow-steps", "4", "--seed", "5", "--device", "cpu"]
    summaries = {}
    with LIBERO_FAKE.running("--success-at", "0") as url:
        for name, extra in (("forced", []), ("cut", ["--command-max-tokens", "2"])):
            store = tmp_path / name
            assert COLLECT.main([*flags, *extra, "--sim-endpoints", url, "--store", str(store)]) == 0
            summaries[name] = json.loads(capsys.readouterr().out.splitlines()[-1])
            (trajectory,) = list(TrajectoryStore(store))
            command = trajectory.decisions[0].output.sampling[COMMAND_SAMPLING]
            assert command == {"temperature": 1.0, "max_tokens": 2 if extra else LIBERO_TOOL_COMMAND_MAX_TOKENS}
    forced, cut = summaries["forced"], summaries["cut"]
    assert (forced["command_valid_rate"], forced["commands_per_episode"], forced["chunks_per_command"]) == (1.0, 2, 2)
    assert forced["replan_reasons"] == {"step_cap": 1}
    assert (cut["command_valid_rate"], cut["commands_per_episode"], cut["chunks_per_command"]) == (0.0, 0, None)
    assert cut["replan_reasons"] == {}
    plain = save_tiny_vlm_flow_expert(tmp_path / "plain", "qwen3_5")
    refused = {
        "--temperature 1.0": [*flags, "--temperature", "1.0"],
        "--command-temperature": ["--policy", "flow_expert", *flags[2:], "--command-temperature", "1.0"],
        "a vlm expert": [flags[0], flags[1], "--model", str(plain), *flags[4:]],
        "a command expert": ["--policy", "flow_expert", *flags[2:]],
        "a span bound past the record's": [*flags, "--command-max-tokens", str(LIBERO_TOOL_COMMAND_MAX_TOKENS + 1)],
    }
    for name, argv in refused.items():
        with pytest.raises(SystemExit):
            COLLECT.main([*argv, "--sim-endpoints", "http://127.0.0.1:1", "--store", str(tmp_path / "refused")])
        assert not (tmp_path / "refused").exists(), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
