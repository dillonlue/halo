"""Rule feedback on native LIBERO: the rule worker reads the embodiment's position key and gripper index, and its
stalled-holding detector fires on a hold and not on a carry or a grasp still closing; collect_rollouts.py runs a tiny
Ministral 3 command flow expert with rule corrections on the fake LIBERO server, where a correction shows only from its
step on and has the policy plan again, every earlier input rebuilds with ``Feedback: none.``, a record listing it
earlier is refused, its text is never a scored unit, and identical actions earn the same with and without it; and the
script stops on feedback flags a LIBERO run cannot honour before any model loads."""

import asyncio
import contextlib
import dataclasses
import io
import json
import math
from types import SimpleNamespace

import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.feedback.feedback_workers import FeedbackTrigger, RuleFeedbackWorker, build_feedback_hook
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_BACKEND
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.policy_base import PreparedDecision, RobotPolicyBase
from halo.robotics.rl.episode_rewards import EPISODE_REWARD_TERMS, episode_reward
from halo.robotics.rl.recorded_likelihoods import prepare_recorded, sampled_decisions
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_libero_command_flow_expert
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import ActionComponent, ActionSpec, PolicyDecision, PolicyOutput, RobotObservation
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE
from tests.common.tiny_vlm_backbones import build_forced_span_loader, save_tiny_command_flow_expert, span_tensors

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
FAMILY = LIBERO_FLOW_FAMILIES["vlm_command"]
SIZE, HORIZON, MAX_STEPS, FLOW_STEPS = 32, 7, 3, 4
# A two-step window that no motion clears: the one correction --feedback-max allows is issued at step 2.
WINDOW, FEEDBACK_STEP = 2, 2
# Plan, or carry the command of the decision named, one executed step a decision: the correction has the decision at
# its step plan again, and a command's third step ends it; and why each planning decision ended the command before it.
DECISION_KINDS = ["plan", 0, "plan", 2, 2, "plan", 5]
REPLAN_REASONS = [None, None, "feedback", None, None, "step_cap", None]
HOLDING_GAP, EMPTY_GAP, OPEN_GAP = 0.03, 0.001, 0.08
# Ten steps of the end effector: lifted 3 cm after the gripper starts closing at step 1, then still over the last
# window; still at the height of the grasp throughout; and carried 1 cm a step.
LIFTED = [(0.1, 0.2, 1.0), (0.1, 0.2, 1.0), (0.1, 0.2, 1.01), (0.1, 0.2, 1.02)] + [(0.1, 0.2, 1.03)] * 6
GROUNDED = [(0.1, 0.2, 1.0)] * 10
CARRY = [(0.1, 0.2 + 0.01 * step, 1.0) for step in range(10)]
# The gripper command each of the first nine steps ran: open, then closing from step 1 on; or open throughout.
CLOSE_AT_1 = [-1.0] + [1.0] * 8
KEPT_OPEN = [-1.0] * 9
# Finger gaps over the ten steps: closing 2 mm a step onto the held gap within the last window, and opening.
CLOSING = [HOLDING_GAP + 0.01] * 5 + [HOLDING_GAP + 0.002 * (4 - step) for step in range(5)]
OPENING = [HOLDING_GAP] * 5 + [HOLDING_GAP + 0.002 * step for step in range(5)]
# A gap that dips 5 mm within the last window and comes back: its window's ends agree.
RETURNING = [HOLDING_GAP] * 6 + [HOLDING_GAP - 0.005] * 3 + [HOLDING_GAP]
# A spec whose gripper is not PandaOmron's and LIBERO's index 6.
GRIPPER_FIRST = ActionSpec(
    name="gripper_first_v1",
    dim=4,
    components=(
        ActionComponent(name="gripper_close", start=0, stop=1, frame="none", scale=1.0, unit="sign"),
        ActionComponent(name="end_effector_position", start=1, stop=4, frame="world", scale=0.05, unit="m"),
    ),
    low=(-1.0,) * 4,
    high=(1.0,) * 4,
    control_frequency_hz=20.0,
)


def _observations(path, gap, key: str = LIBERO_BACKEND.end_effector_position_key) -> list[RobotObservation]:
    """Native LIBERO observations with the end effector at each position of ``path`` and the fingers ``gap`` apart,
    one gap for every step or one per step."""
    gaps = gap if isinstance(gap, list) else [gap] * len(path)
    return [
        RobotObservation(
            step_index=step,
            images=(),
            state={key: tuple(position), "robot0_gripper_qpos": (gaps[step] / 2, -gaps[step] / 2)},
            instruction="pick up the bowl",
        )
        for step, position in enumerate(path)
    ]


def _ran(commands, spec: ActionSpec = LIBERO_ACTION_SPEC) -> list[PolicyDecision]:
    """One decision a step, each running one action with its ``commands`` entry on ``spec``'s gripper component and 0
    elsewhere."""
    decisions = []
    for step, gripper in enumerate(commands):
        action = [0.0] * spec.dim
        action[spec.component("gripper_close").start] = gripper
        output = PolicyOutput("p", 0, (tuple(action),), {})
        decisions.append(PolicyDecision(step, step, "0" * 64, output, executed_steps=1))
    return decisions


def _diagnose(worker, observations, decisions):
    return asyncio.run(worker.diagnose(None, None, observations, decisions))


def _libero_worker(**detectors) -> RuleFeedbackWorker:
    """The rule worker collect_rollouts.py builds on native LIBERO, over a four-step window."""
    return RuleFeedbackWorker(
        window=4, position_key=LIBERO_BACKEND.end_effector_position_key, action_spec=LIBERO_ACTION_SPEC, **detectors
    )


@pytest.mark.parametrize(
    ("path", "gap", "commands", "detectors", "trigger"),
    [
        (LIFTED, HOLDING_GAP, CLOSE_AT_1, {"stalled_holding": True}, "stalled_holding"),
        (GROUNDED, HOLDING_GAP, CLOSE_AT_1, {"stalled_holding": True}, "no_progress"),
        (CARRY, HOLDING_GAP, CLOSE_AT_1, {"stalled_holding": True}, None),
        (LIFTED, CLOSING, CLOSE_AT_1, {"stalled_holding": True}, None),
        (GROUNDED, OPENING, KEPT_OPEN, {}, None),
        (GROUNDED, RETURNING, CLOSE_AT_1, {}, None),
        (GROUNDED, OPEN_GAP, KEPT_OPEN, {}, "no_progress"),
        (GROUNDED, EMPTY_GAP, CLOSE_AT_1, {"stalled_holding": True}, "empty_grasp"),
        (LIFTED, HOLDING_GAP, CLOSE_AT_1, {}, "no_progress"),
        (GROUNDED, CLOSING, CLOSE_AT_1, {"wait_for_gripper": False}, "no_progress"),
    ],
    ids=[
        "lifted-hold",
        "grasp-not-lifted",
        "carry",
        "still-closing",
        "still-opening",
        "gap-moved-and-returned",
        "still-open",
        "closed-on-nothing",
        "hold-without-the-detector",
        "closing-without-the-wait",
    ],
)
def test_the_rule_worker_tells_a_stalled_hold_from_a_grasp_a_carry_and_a_moving_gripper(
    path, gap, commands, detectors, trigger
):
    """On LIBERO's eef position key and its spec's gripper, waiting for the gripper as collect_rollouts.py has it on
    LIBERO: fingers settled on something the arm lifted and then stopped with are told to release; a grasp not yet
    lifted, stopped, gets no_progress; a carry gets nothing, and neither does a still arm whose fingers are closing or
    opening over the window, unless the worker does not wait for them. The detector is off unless asked for."""
    worker = _libero_worker(**{"wait_for_gripper": True, **detectors})
    diagnosis = _diagnose(worker, _observations(path, gap), _ran(commands))
    assert (diagnosis and diagnosis.trigger) == trigger
    if trigger == "stalled_holding":
        assert diagnosis.text == "Open the gripper to release the object."
        assert diagnosis.observed_steps == tuple(range(len(path) - 5, len(path)))
        assert worker.source == "rule:no_progress(4,0.01)+empty_grasp(0.002)+wait_for_gripper+stalled_holding"


def test_the_rule_worker_reads_the_gripper_where_its_action_spec_puts_it_and_the_position_it_names():
    """A spec with its gripper first: a close there is read as a close, one at PandaOmron's index is not; RoboCasa's
    defaults do not find LIBERO's position, a window without finger joints is refused, and a NaN distance reads as
    moving."""
    worker = RuleFeedbackWorker(
        window=4, position_key="robot0_eef_pos", action_spec=GRIPPER_FIRST, stalled_holding=True
    )
    lifted = _observations(LIFTED, HOLDING_GAP)
    assert _diagnose(worker, lifted, _ran(CLOSE_AT_1, GRIPPER_FIRST)).trigger == "stalled_holding"
    assert _diagnose(worker, lifted, _ran(CLOSE_AT_1)).trigger == "no_progress"
    with pytest.raises(KeyError, match="RuleFeedbackWorker tracks 'robot0_base_to_eef_pos'"):
        _diagnose(RuleFeedbackWorker(window=4), lifted, _ran(KEPT_OPEN))
    fingerless = [dataclasses.replace(o, state={"robot0_eef_pos": o.state["robot0_eef_pos"]}) for o in lifted]
    with pytest.raises(KeyError, match="reads the finger gap 'robot0_gripper_qpos' over its window"):
        _diagnose(worker, fingerless, _ran(CLOSE_AT_1, GRIPPER_FIRST))
    # RobotObservation refuses a non-finite state, so the NaN reaches the worker through the two fields it reads.
    nan = SimpleNamespace(
        step_index=lifted[-1].step_index, state={**lifted[-1].state, "robot0_eef_pos": (math.nan,) * 3}
    )
    lost = [*lifted[:-1], nan]
    for waits in (False, True):
        assert _diagnose(_libero_worker(wait_for_gripper=waits), lost, _ran(KEPT_OPEN)) is None


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    """Two rollouts of one seven-step episode by a tiny Ministral 3 command expert, collected by collect_rollouts.py
    with --feedback rule on the fake LIBERO server, which never succeeds; the rule worker it builds keeps the script's
    keys and detectors over a two-step window no motion clears."""
    root = tmp_path_factory.mktemp("libero-rule-feedback")
    expert = save_tiny_command_flow_expert(root, "mistral3", max_command_steps=MAX_STEPS)
    store = root / "store"
    built = []

    def eager(**kwargs):
        built.append(kwargs)
        # The fake server moves the fingers with every action, which waiting for the gripper would read as a grasp.
        return RuleFeedbackWorker(window=WINDOW, progress_m=10.0, **{**kwargs, "wait_for_gripper": False})

    flags = ["--policy", "command_flow_expert", "--model", str(expert), "--task", "pick_up_the_alphabet_soup"]
    flags += ["--scene-split", "libero_object", "--horizon", str(HORIZON), "--executed-steps", "1"]
    flags += ["--image-size", str(SIZE), "--flow-schedule", "sqrt_tau", "--flow-steps", str(FLOW_STEPS)]
    flags += ["--seed", "5", "--device", "cpu", "--group-size", "2", "--store", str(store)]
    flags += ["--feedback", "rule", "--feedback-max", "1", "--feedback-stalled-holding"]
    output = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, LIBERO_FAKE.running("--success-at", "0") as url:
        patch.setattr(
            COLLECT,
            "load_libero_command_flow_expert",
            build_forced_span_loader(COLLECT.load_libero_command_flow_expert),
        )
        patch.setattr(COLLECT, "RuleFeedbackWorker", eager)
        with contextlib.redirect_stdout(output):
            assert COLLECT.main([*flags, "--sim-endpoints", url]) == 0
    recorded = TrajectoryStore(store)
    trajectories = sorted(recorded, key=lambda trajectory: trajectory.trajectory_id)
    binding, worker = load_libero_command_flow_expert(expert, recorded.images, recorded.tensors, device="cpu")
    summary = json.loads(output.getvalue().splitlines()[-1])
    return SimpleNamespace(
        trajectories=trajectories,
        summary=summary,
        built=built,
        binding=binding,
        policy=worker.model,
        store=recorded,
        flags=flags,
        root=root,
    )


def test_collect_rollouts_runs_rule_feedback_on_libero_s_keys_and_reports_it(collected):
    """The script builds the rule worker on LIBERO's eef position and the binding's spec, waiting for the gripper,
    with the detector asked for; each rollout's provenance names the mode and worker it was collected under, and the
    summary counts the corrections and the decisions that showed one."""
    assert collected.built == [
        {
            "position_key": "robot0_eef_pos",
            "action_spec": LIBERO_ACTION_SPEC,
            "stalled_holding": True,
            "wait_for_gripper": True,
        }
    ]
    source = "rule:no_progress(2,10.0)+empty_grasp(0.002)+stalled_holding"
    for trajectory in collected.trajectories:
        assert trajectory.provenance["feedback"] == {"mode": "rule", "source": source}
    shown = len(DECISION_KINDS) - FEEDBACK_STEP
    summary = collected.summary
    assert (summary["feedback"], summary["feedback_events"], summary["feedback_decisions"]) == ("rule", 2, 2 * shown)
    assert sum(summary["feedback_triggers"].values()) == 2
    assert summary["fingerprints"] == [dataclasses.asdict(collected.binding.fingerprints)]


@pytest.mark.parametrize(
    ("feedback", "error"),
    [
        (["--feedback-stalled-holding"], "--feedback-stalled-holding adds a detector to the rule worker"),
        (["--feedback", "oracle"], "--feedback oracle reads RoboCasa's privileged offsets or cameras"),
        (["--feedback", "self"], "--feedback self reads RoboCasa's privileged offsets or cameras"),
    ],
    ids=["stalled-holding-without-rule", "oracle", "self"],
)
def test_collect_rollouts_stops_on_feedback_a_libero_run_cannot_honour_before_loading(
    collected, monkeypatch, feedback, error
):
    """A detector without the rule worker, and a mode reading RoboCasa's privileged state or cameras, stop the script
    on LIBERO before any model loads or store opens."""
    loaded = []
    monkeypatch.setattr(COLLECT, "load_libero_command_flow_expert", lambda *args, **kwargs: loaded.append(args))
    store = collected.root / "refused"
    flags = collected.flags[: collected.flags.index("--store")]
    with pytest.raises(SystemExit, match=error):
        COLLECT.main([*flags, *feedback, "--store", str(store), "--sim-endpoints", "http://127.0.0.1:1"])
    assert loaded == [] and not store.exists()


def test_a_correction_shows_only_from_its_step_and_has_the_policy_plan_again(collected):
    """The correction issued at step 2 is listed by the decisions at step 2 and later alone; the decision at its step
    samples a span with it shown, and the motor decisions after carry that span and show it too."""
    for trajectory in collected.trajectories:
        (event,) = trajectory.feedback
        assert event.issued_at_step == FEEDBACK_STEP and event.mode == "rule" and not event.privileged
        assert event.source.endswith("+stalled_holding")
        assert [d.feedback_indices for d in trajectory.decisions] == [()] * FEEDBACK_STEP + [(0,)] * (
            len(DECISION_KINDS) - FEEDBACK_STEP
        )
        kinds = ["plan" if d.output.token_ids is not None else d.command_from for d in trajectory.decisions]
        assert kinds == DECISION_KINDS
        assert [decision.replan_reason for decision in trajectory.decisions] == REPLAN_REASONS


def _rebuilt_prompt(collected, trajectory, decision) -> str:
    """The decision's input rebuilt from the record, as the update rebuilds it, rendered back to its prompt text; the
    rebuild's digest and prompt ids are checked against the record on the way."""
    payload = prepare_recorded(collected.binding, trajectory, decision).payload
    observations = FAMILY.observations(collected.policy, device="cpu")([payload])
    prompt = observations["input_ids"][0][observations["attention_mask"][0].bool()]
    assert tuple(prompt.tolist()) == decision.prompt_token_ids
    return collected.policy.adapter.processor.tokenizer.decode(prompt)


def test_every_decision_rebuilds_with_the_feedback_line_it_was_shown(collected):
    """Each decision's input rebuilds to its recorded digest and prompt ids: those before the correction with
    ``Feedback: none.``, those from it on with the correction's text."""
    for trajectory in collected.trajectories:
        text = trajectory.feedback[0].text
        for decision in trajectory.decisions:
            prompt = _rebuilt_prompt(collected, trajectory, decision)
            shown = "Feedback: none." if decision.step_index < FEEDBACK_STEP else f"Feedback: {text}"
            assert shown in prompt and prompt.count("Feedback: ") == 1, decision.decision_index


def test_a_record_listing_the_correction_before_its_step_is_refused(collected):
    """The schema refuses a decision listing the correction before it was issued; moved to an earlier step, the
    correction is no longer what the earlier decision's recorded input showed, and its rebuild is refused."""
    trajectory = collected.trajectories[0]
    early = trajectory.decisions[FEEDBACK_STEP - 1]
    listed = dataclasses.replace(early, feedback_indices=(0,))
    decisions = (
        *trajectory.decisions[: early.decision_index],
        listed,
        *trajectory.decisions[early.decision_index + 1 :],
    )
    with pytest.raises(ValueError, match=f"decision {early.decision_index} conditions on feedback 0, which was not"):
        dataclasses.replace(trajectory, decisions=decisions)
    moved = dataclasses.replace(trajectory.feedback[0], issued_at_step=early.step_index, observed_steps=(0,))
    edited = dataclasses.replace(trajectory, feedback=(moved,), decisions=decisions)
    with pytest.raises(ValueError, match="the rebuilt input hashes to"):
        prepare_recorded(collected.binding, edited, edited.decisions[early.decision_index])


def _span_masks(collected, trajectory, decision, feedback: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The scored span slots and the span ids of the decision re-encoded with ``feedback`` in its feedback line."""
    payload = {**prepare_recorded(collected.binding, trajectory, decision).payload, "feedback": feedback}
    policy = collected.policy
    observations = FAMILY.observations(policy, device="cpu")([payload])
    planning = decision.output.token_ids is not None
    span = list(decision.output.token_ids) if planning else payload["span_ids"]
    ids, lengths = span_tensors([span], policy.adapter.max_span_tokens)
    observations = policy.adapter.with_spans(observations, ids, lengths, sampled=torch.tensor([planning]))
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
    return conditioning.sampled_span_mask, conditioning.span_ids


def test_feedback_text_is_never_a_scored_unit(collected):
    """Every decision's units are its own span's tokens and its transitions, and re-encoded with no correction, the
    recorded one or a longer one, its scored span slots and their ids stay those of the span it sampled."""
    trajectory = collected.trajectories[0]
    units = [likelihood.numel() for _, likelihood in sampled_decisions(trajectory, collected.store.tensors)]
    assert units == [len(d.output.token_ids or ()) + FLOW_STEPS for d in trajectory.decisions]
    longer = "Move the gripper above the plate, lower it slowly and open it once the bowl touches the plate."
    for decision in trajectory.decisions[FEEDBACK_STEP : FEEDBACK_STEP + 2]:
        masks = [
            _span_masks(collected, trajectory, decision, text) for text in (None, trajectory.feedback[0].text, longer)
        ]
        own = len(decision.output.token_ids or ())
        for mask, ids in masks:
            assert mask.sum().item() == own and torch.equal(mask, masks[0][0]) and torch.equal(ids, masks[0][1])
            assert ids[mask].tolist() == list(decision.output.token_ids or ())


class ReplayPolicy(RobotPolicyBase):
    """Runs the recorded ``actions``, one per decision, and shows the latest correction, which it ignores."""

    policy_id = "replay"
    action_spec = LIBERO_ACTION_SPEC
    feedback_shown = 1

    def __init__(self, actions):
        self.actions = actions

    def prepare(self, context):
        return PreparedDecision(digest="0" * 64, payload={"step": context.observations[-1].step_index})

    def interpret(self, prepared, raw, *, policy_version, sampling):
        return PolicyOutput(self.policy_id, policy_version, (self.actions[prepared.payload["step"]],), sampling)


class NullWorker(PolicyWorkerBase):
    def act_batch(self, payloads, sampling, keys=None):
        return [{} for _ in payloads]


def test_identical_actions_earn_the_same_with_and_without_rule_feedback(collected, tmp_path):
    """The actions a rollout ran, replayed on the same episode with the rule worker's corrections and without, earn
    every reward term alike and step by step as the rollout did."""
    rollout = collected.trajectories[0]
    actions = [transition.executed_action for transition in rollout.transitions]
    worker = RuleFeedbackWorker(window=WINDOW, progress_m=10.0, position_key="robot0_eef_pos")
    hook = build_feedback_hook(worker, FeedbackTrigger(min_gap_steps=1))

    async def replay(feedback_hook):
        worker = NullWorker(policy_version=0)
        async with LIBERO.pool(tmp_path / "images", launch=LIBERO.launch(success_at=0)) as pool:
            try:
                replayed = await collect_rollouts(
                    pool,
                    [rollout.episode],
                    ReplayPolicy(actions),
                    worker,
                    RolloutSettings(executed_steps=1),
                    feedback_hook=feedback_hook,
                )
            finally:
                await worker.close()
        return replayed[0]

    corrected, plain = asyncio.run(replay(hook)), asyncio.run(replay(None))
    assert corrected.feedback and not plain.feedback
    assert [t.executed_action for t in corrected.transitions] == [t.executed_action for t in plain.transitions]
    for name in EPISODE_REWARD_TERMS:
        assert episode_reward(corrected, {name: 1.0}) == episode_reward(plain, {name: 1.0}), name
    terms = [
        [(t.reward_terms, t.success) for t in trajectory.transitions] for trajectory in (rollout, corrected, plain)
    ]
    assert terms[0] == terms[1] == terms[2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
