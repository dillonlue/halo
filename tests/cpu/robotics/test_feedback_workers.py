"""Feedback workers fire on the failures they detect and stay quiet otherwise, read the gripper command that ran and
oracle offsets in the base frame, take only an exact OK as on track, the trigger bounds how often, oracle feedback is
marked privileged, a chat policy is shown exactly the corrections its decisions list while its rewards stay the same,
each decision, an undecodable one included, is shown and lists the latest corrections its class declares, SFT
decisions and rescoring show the same ones, a policy declares how many of them its input shows as a count of 0 or more,
and an episode or a collection refuses a feedback hook for a policy that does not read it before asking the hook or
opening a session."""

import asyncio
import dataclasses
import re
from types import SimpleNamespace

import numpy as np
import pytest

from halo.robotics.artifacts import ImageStore
from halo.robotics.feedback.feedback_workers import (
    FeedbackTrigger,
    ModelFeedbackWorker,
    OracleFeedbackWorker,
    RuleFeedbackWorker,
    build_feedback_hook,
)
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_FRAME_ORIENTATION
from halo.robotics.policies.action_tokens import ActionTokenCodec
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat
from halo.robotics.policies.demonstrated_decisions import demonstrated_decisions
from halo.robotics.policies.gem4.libero import Gem4LiberoPolicy
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.rl.recorded_likelihoods import prepare_recorded
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_BACKEND
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts, run_policy_episode
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import EpisodeSpec, FeedbackEvent, PolicyDecision, PolicyOutput, RobotObservation
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from tests.common.gem4_rollouts import build_rollout_policy, build_rollout_source
from tests.common.simulator_servers import ROBOCASA_FAKE

CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")
# One action that leaves the arm and base where they are, with the gripper open.
STILL_CHUNK = ((0.0,) * 11 + (-1.0,),)
# A state vector both the fake simulator's and a RoboCasa demonstration's observations carry.
CHAT_PROMPT = ChatPromptFormat("action_tokens", CAMERAS, ("robot0_base_pos",))
NON_READERS = ("StillPolicy", "Gem4RobotPolicy", "Gem4LiberoPolicy")


def _observations(store, eef_path, fingers=(0.02, -0.02), eef_quat=(0.0, 0.0, 0.0, 1.0)):
    frame = store.put(np.zeros((4, 4, 3), dtype=np.uint8), CAMERAS[0])
    wrist = store.put(np.ones((4, 4, 3), dtype=np.uint8), CAMERAS[1])
    return [
        RobotObservation(
            step_index=i,
            images=(frame, wrist),
            state={
                "robot0_base_to_eef_pos": tuple(position),
                "robot0_base_to_eef_quat": eef_quat,
                "robot0_gripper_qpos": fingers,
            },
            instruction="Close the fridge doors.",
        )
        for i, position in enumerate(eef_path)
    ]


def _decision(gripper=-1.0, step=0):
    chunk = ((0.0,) * 6 + (gripper,) + (0.0,) * 5,)
    output = PolicyOutput("p", 0, chunk, {})
    return PolicyDecision(0, step, "0" * 64, output, executed_steps=1)


def _diagnose(worker, observations, decisions, client=None):
    return asyncio.run(worker.diagnose(client, None, observations, decisions))


def test_rule_worker_flags_no_progress_and_stays_quiet_while_moving(tmp_path):
    store = ImageStore(tmp_path)
    worker = RuleFeedbackWorker(window=4, progress_m=0.01)
    still = _observations(store, [(0.5, 0.0, 0.8)] * 5)
    diagnosis = _diagnose(worker, still, [_decision()])
    assert diagnosis.trigger == "no_progress" and diagnosis.observed_steps == (0, 1, 2, 3, 4)
    moving = _observations(store, [(0.5 + 0.01 * i, 0.0, 0.8) for i in range(5)])
    assert _diagnose(worker, moving, [_decision()]) is None
    assert _diagnose(worker, still[:3], [_decision()]) is None


def test_rule_worker_flags_a_grasp_that_closed_on_nothing(tmp_path):
    store = ImageStore(tmp_path)
    worker = RuleFeedbackWorker(window=2)
    closed = _observations(store, [(0.5 + 0.02 * i, 0, 0.8) for i in range(3)], fingers=(0.0004, -0.0004))
    assert _diagnose(worker, closed, [_decision(gripper=1.0)]).trigger == "empty_grasp"
    assert _diagnose(worker, closed, [_decision(gripper=-1.0)]) is None


def test_rule_worker_reads_the_gripper_command_that_ran(tmp_path):
    """A chunk that closes and then opens, cut after the close, left the gripper closing."""
    store = ImageStore(tmp_path)
    worker = RuleFeedbackWorker(window=2)
    closed = _observations(store, [(0.5 + 0.02 * i, 0, 0.8) for i in range(3)], fingers=(0.0004, -0.0004))
    chunk = tuple((0.0,) * 6 + (gripper,) + (0.0,) * 5 for gripper in (1.0, -1.0))

    def ran(steps):
        return [PolicyDecision(0, 0, "0" * 64, PolicyOutput("p", 0, chunk, {}), executed_steps=steps)]

    assert _diagnose(worker, closed, ran(1)).trigger == "empty_grasp"
    assert _diagnose(worker, closed, ran(2)) is None


def test_oracle_points_toward_the_nearest_object_and_is_privileged(tmp_path):
    store = ImageStore(tmp_path)
    client = SimpleNamespace(
        privileged=lambda session: asyncio.sleep(
            0,
            {
                "objects": {
                    "fridge_handle_to_robot0_eef_pos": [0.0, 0.20, 0.01],
                    "far_obj_to_robot0_eef_pos": [1, 1, 1],
                }
            },
        )
    )
    observations = _observations(store, [(0.5, 0, 0.8)])
    diagnosis = _diagnose(OracleFeedbackWorker(), observations, [_decision()], client=client)
    assert "fridge handle is 20 cm away; move left" in diagnosis.text
    hook = build_feedback_hook(OracleFeedbackWorker(), FeedbackTrigger(every_decisions=1))
    event = asyncio.run(hook(client, SimpleNamespace(session_id="s"), observations, [_decision()], 0))
    assert event.mode == "oracle" and event.privileged and event.issued_at_step == 0


def test_oracle_turns_the_gripper_frame_offset_into_the_base_frame(tmp_path):
    """RoboCasa reports offsets in the gripper frame. With the gripper pointing down (half a turn about x), an object
    along the gripper's +z sits below the end effector, and +y is to the robot's right."""
    store = ImageStore(tmp_path)
    offsets = {"below": [0.0, 0.0, 0.2], "right": [0.0, 0.2, 0.0]}
    pointing_down = _observations(store, [(0.5, 0, 0.8)], eef_quat=(1.0, 0.0, 0.0, 0.0))
    for name, offset in offsets.items():
        client = SimpleNamespace(
            privileged=lambda session, offset=offset: asyncio.sleep(0, {"objects": {"cup_to_robot0_eef_pos": offset}})
        )
        diagnosis = _diagnose(OracleFeedbackWorker(), pointing_down, [_decision()], client=client)
        assert diagnosis.text == f"The cup is 20 cm away; move {'down' if name == 'below' else 'right'} first."


def test_the_trigger_bounds_how_often_feedback_is_given(tmp_path):
    store = ImageStore(tmp_path)
    worker = RuleFeedbackWorker(window=1, progress_m=1.0)
    hook = build_feedback_hook(worker, FeedbackTrigger(every_decisions=1, max_events=2, min_gap_steps=3))
    session = SimpleNamespace(session_id="s")
    events = []
    for step in range(1, 10):
        observations = _observations(store, [(0.5, 0, 0.8)] * (step + 1))
        event = asyncio.run(hook(None, session, observations, [_decision()], len(events)))
        if event is not None:
            events.append(event)
    assert [e.issued_at_step for e in events] == [1, 4]
    assert [e.feedback_index for e in events] == [0, 1] and not any(e.privileged for e in events)
    assert asyncio.run(hook(None, session, _observations(store, [(0, 0, 0)] * 2), [], 2)) is None


class CannedWorker(PolicyWorkerBase):
    def __init__(self, text):
        super().__init__(policy_version=0)
        self.text, self.requests = text, []

    def act_batch(self, payloads, sampling, keys=None):
        self.requests += payloads
        return [{"text": self.text} for _ in payloads]


def test_model_feedback_returns_the_critique_or_nothing(tmp_path):
    store = ImageStore(tmp_path)
    observations = _observations(store, [(0.5, 0, 0.8)])

    async def ask(text):
        worker = CannedWorker(text)
        feedback = ModelFeedbackWorker(worker, "critic", store, mode="vlm", cameras=CAMERAS)
        try:
            return await feedback.diagnose(None, None, observations, [_decision()]), worker.requests
        finally:
            await worker.close()

    diagnosis, requests = asyncio.run(ask("Pull the left door handle toward you.<|im_end|>"))
    assert diagnosis.text == "Pull the left door handle toward you." and diagnosis.trigger == "model_critique"
    content = requests[0]["messages"][0]["content"]
    images = [p for p in content if p["type"] == "image_url"]
    assert len(images) == 2 and images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    # Each text on a line of its own and no two text parts adjacent, so no chat template glues the task to a label.
    assert [p["type"] for p in content] == ["text", "image_url", "text", "image_url", "text"]
    assert [p["text"] for p in content if p["type"] == "text"] == [
        "Task: Close the fridge doors.\nrobot0_agentview_left:",
        "\nrobot0_eye_in_hand:",
        "\nIf the robot is failing the task, give one short corrective instruction. If it is on track, answer "
        "exactly: OK",
    ]
    for on_track in ("OK", "ok.", " OK!<|im_end|>"):
        assert asyncio.run(ask(on_track))[0] is None, on_track
    for correction in ("Okay, open the gripper and approach again.", "OK, but move left before closing."):
        assert asyncio.run(ask(correction))[0].text == correction


class StillPolicy(RobotPolicyBase):
    """Never moves, so the rule worker fires; reads no feedback, as the base declares by default."""

    policy_id = "still"

    action_spec = PANDA_OMRON_ACTION_SPEC

    def prepare(self, context):
        return PreparedDecision(digest="0" * 64, payload={})

    def interpret(self, prepared, raw, *, policy_version, sampling):
        return PolicyOutput("still", policy_version, STILL_CHUNK, sampling)


class TwoCorrectionsPolicy(RobotPolicyBase):
    """Never moves; writes the step and every correction its context holds into its input, declares the latest two,
    and from ``undecodable_from_step`` on answers with nothing it can decode."""

    policy_id = "two-corrections"
    action_spec = PANDA_OMRON_ACTION_SPEC
    feedback_shown = 2

    def __init__(self, undecodable_from_step: int | None = None):
        self.undecodable_from_step = undecodable_from_step

    def prepare(self, context):
        payload = {"step": context.observations[-1].step_index, "feedback": [f.text for f in context.feedback]}
        return PreparedDecision(digest="0" * 64, payload=payload)

    def interpret(self, prepared, raw, *, policy_version, sampling):
        if self.undecodable_from_step is not None and prepared.payload["step"] >= self.undecodable_from_step:
            return PolicyOutput("two-corrections", policy_version, (), sampling, valid=False, error="no actions")
        return PolicyOutput("two-corrections", policy_version, STILL_CHUNK, sampling)


class NullWorker(PolicyWorkerBase):
    def act_batch(self, payloads, sampling, keys=None):
        return [{} for _ in payloads]


def _correction(index: int, step: int, text: str | None = None) -> FeedbackEvent:
    return FeedbackEvent(
        index, "rule", "no_progress", text or f"Correction {index}.", "rule:test", step, (step,), privileged=False
    )


async def _correct_every_decision_but_the_first(client, session, observations, decisions, index):
    return _correction(index, observations[-1].step_index) if decisions else None


def _recording_hook(calls: list):
    """A feedback hook that records each call it gets and issues nothing."""

    async def hook(*args):
        calls.append(args)

    return hook


def _prepared(policy, observation, feedback):
    return policy.prepare(DecisionContext(observation.instruction, (observation,), feedback=feedback))


def _unit_bounds(dim: int) -> BoundsQ99:
    return BoundsQ99(q01=(-1.0,) * dim, q99=(1.0,) * dim, mask=(True,) * dim)


def _policies(store, demonstration) -> dict[str, RobotPolicyBase]:
    """One policy of each class, by class name, each able to prepare ``demonstration``'s observations."""
    release = LiberoRelease(
        suite="libero_object",
        domain_id=11,
        action_bounds=_unit_bounds(LIBERO_ACTION_SPEC.dim),
        proprio_bounds=_unit_bounds(8),
    )
    policies = (
        StillPolicy(),
        ChatPolicy("chat", CHAT_PROMPT, store.images),
        build_rollout_policy(store, demonstration, "gem4:test"),
        Gem4LiberoPolicy("gem4:libero", store.images, release=release, scene_orientation=LIBERO_FRAME_ORIENTATION),
    )
    return {type(policy).__name__: policy for policy in policies}


def _run_episode(images, policy, worker, hook):
    """One 12-step episode on the fake simulator, which never reports success, with ``hook`` asked before each
    decision."""
    launch = ROBOCASA_FAKE.launch("--success-at", "0")
    spec = EpisodeSpec("ep", "CloseFridge", "pretrain", 0, 12, CAMERAS, 2, 3)

    async def run():
        async with SimulatorWorkerPool(images, backend=ROBOCASA_BACKEND, launch=launch) as pool:
            try:
                kwargs = {"feedback_hook": hook} if hook else {}
                return (await collect_rollouts(pool, [spec], policy, worker, RolloutSettings(), **kwargs))[0]
            finally:
                await worker.close()

    return asyncio.run(run())


def _rule_hook():
    return build_feedback_hook(
        RuleFeedbackWorker(window=4, progress_m=10.0, position_key="robot0_base_pos"), FeedbackTrigger(min_gap_steps=4)
    )


def test_a_chat_policy_is_shown_the_feedback_its_decisions_list_and_earns_the_same(tmp_path):
    images = ImageStore(tmp_path / "images")
    still = ActionTokenCodec(PANDA_OMRON_ACTION_SPEC).encode(np.asarray(STILL_CHUNK))
    worker = CannedWorker(still)
    with_feedback = _run_episode(images, ChatPolicy("chat", CHAT_PROMPT, images), worker, _rule_hook())
    without = _run_episode(images, ChatPolicy("chat", CHAT_PROMPT, images), CannedWorker(still), None)
    # A 4-step window first fills at step 4; with a 4-step gap the 12-step episode gets corrections at 4 and 8.
    assert [f.issued_at_step for f in with_feedback.feedback] == [4, 8] and without.feedback == ()
    assert [t.reward_terms for t in with_feedback.transitions] == [t.reward_terms for t in without.transitions]
    # The prompt shows the latest correction alone, so the last decision lists the second and not the first.
    assert with_feedback.decisions[-1].feedback_indices == (1,)
    shown = [
        [
            line
            for part in request["messages"][1]["content"]
            for line in part.get("text", "").split("\n")
            if line.startswith("Feedback: ")
        ]
        for request in worker.requests
    ]
    listed = [
        [f"Feedback: {with_feedback.feedback[i].text}" for i in d.feedback_indices] for d in with_feedback.decisions
    ]
    assert shown == listed and any(shown)


def test_each_decision_is_shown_and_lists_the_latest_corrections_its_class_declares(tmp_path):
    images = ImageStore(tmp_path / "images")
    worker = CannedWorker("")
    episode = _run_episode(images, TwoCorrectionsPolicy(), worker, _correct_every_decision_but_the_first)
    # One action a decision: 12 decisions, a correction before each but the first.
    assert len(episode.feedback) == 11
    assert [d.feedback_indices for d in episode.decisions] == [(), (0,)] + [(i - 1, i) for i in range(1, 11)]
    listed = [[episode.feedback[i].text for i in d.feedback_indices] for d in episode.decisions]
    assert [request["feedback"] for request in worker.requests] == listed
    # Rescoring rebuilds each input from this record, and from one whose decisions list every correction issued so far.
    every_issued = dataclasses.replace(
        episode,
        decisions=tuple(
            dataclasses.replace(
                d,
                feedback_indices=tuple(f.feedback_index for f in episode.feedback if f.issued_at_step <= d.step_index),
            )
            for d in episode.decisions
        ),
    )
    assert every_issued.decisions[-1].feedback_indices == tuple(range(11))
    for record in (episode, every_issued):
        assert [
            prepare_recorded(TwoCorrectionsPolicy(), record, d).payload for d in record.decisions
        ] == worker.requests


def test_an_undecodable_answer_lists_only_the_corrections_its_input_held(tmp_path):
    worker = CannedWorker("")
    policy = TwoCorrectionsPolicy(undecodable_from_step=5)
    episode = _run_episode(ImageStore(tmp_path / "images"), policy, worker, _correct_every_decision_but_the_first)
    # Steps 0 to 4 run one action each; the decision at step 5, after five corrections, decodes to nothing.
    undecodable = episode.decisions[-1]
    assert episode.termination.reason == "invalid_action" and not undecodable.output.valid
    assert len(episode.feedback) == 5 and undecodable.feedback_indices == (3, 4)
    assert worker.requests[-1]["feedback"] == ["Correction 3.", "Correction 4."]


def test_sft_decisions_show_the_corrections_their_policy_class_shows(tmp_path):
    _, demonstration = build_rollout_source(tmp_path)
    corrected = dataclasses.replace(demonstration, feedback=tuple(_correction(i, 2 * (i + 1)) for i in range(3)))
    shown = {
        policy_class.__name__: [
            [f.feedback_index for f in d.context.feedback]
            for d in demonstrated_decisions(corrected, policy_class=policy_class, stride=2, chunk_len=2)
        ]
        for policy_class in (TwoCorrectionsPolicy, ChatPolicy, Gem4RobotPolicy)
    }
    # Decisions at steps 0, 2, 4, 6 and 8; corrections issued at steps 2, 4 and 6.
    assert shown == {
        "TwoCorrectionsPolicy": [[], [0], [0, 1], [1, 2], [1, 2]],
        "ChatPolicy": [[], [0], [1], [2], [2]],
        "Gem4RobotPolicy": [[], [], [], [], []],
    }


@pytest.mark.parametrize("declared", [-1, True, 1.5, None])
def test_a_class_declaring_feedback_shown_as_anything_but_a_count_is_refused(declared):
    with pytest.raises(TypeError, match=re.escape(f"Declared.feedback_shown is {declared!r}")):
        type("Declared", (StillPolicy,), {"feedback_shown": declared})


def test_a_policy_declares_how_many_of_the_latest_corrections_its_input_shows(tmp_path):
    """Given three corrections, ChatPolicy's input changes with the last alone; GEM-4, on RoboCasa's row or through
    the LIBERO adapter, and a policy keeping the base's default build the same input whatever the corrections say."""
    store, demonstration = build_rollout_source(tmp_path)
    observation = demonstration.transitions[0].observation
    corrections = tuple(_correction(i, 0) for i in range(3))
    reworded = [
        corrections[:i] + (_correction(i, 0, "Open the gripper first."),) + corrections[i + 1 :] for i in range(3)
    ]
    shown = {}
    for name, policy in _policies(store, demonstration).items():
        base = _prepared(policy, observation, corrections)
        changed = [_prepared(policy, observation, feedback) for feedback in reworded]
        shown[name] = [i for i, prepared in enumerate(changed) if prepared.digest != base.digest]
        assert shown[name] == [i for i, prepared in enumerate(changed) if prepared.payload != base.payload], name
        assert shown[name] == list(range(3 - type(policy).feedback_shown, 3)), name
    assert shown == {"StillPolicy": [], "ChatPolicy": [2], "Gem4RobotPolicy": [], "Gem4LiberoPolicy": []}


@pytest.mark.parametrize("name", NON_READERS)
def test_an_episode_refuses_a_feedback_hook_its_policy_does_not_read_before_asking_it(tmp_path, name):
    store, demonstration = build_rollout_source(tmp_path)
    session = SimpleNamespace(observation=demonstration.transitions[0].observation)
    worker, calls = NullWorker(policy_version=0), []
    episode = run_policy_episode(
        None,
        session,
        _policies(store, demonstration)[name],
        worker,
        RolloutSettings(),
        simulator_identity={},
        feedback_hook=_recording_hook(calls),
    )
    with pytest.raises(ValueError, match=f"{name} does not read feedback"):
        asyncio.run(episode)
    assert calls == [] and worker.decisions_answered == 0


@pytest.mark.parametrize("name", NON_READERS)
def test_a_collection_refuses_a_feedback_hook_its_policy_does_not_read_before_opening_a_session(tmp_path, name):
    store, demonstration = build_rollout_source(tmp_path)
    opened, calls = [], []

    async def run_episode(spec, play):
        opened.append(spec)

    pool = SimpleNamespace(capacity=1, require_server_info=lambda: {"identity": {}}, run_episode=run_episode)
    spec = EpisodeSpec("ep", "CloseFridge", "pretrain", 0, 12, CAMERAS, 2, 3)
    policy, worker = _policies(store, demonstration)[name], NullWorker(policy_version=0)
    collection = collect_rollouts(
        pool, [spec], policy, worker, RolloutSettings(), feedback_hook=_recording_hook(calls)
    )
    with pytest.raises(ValueError, match=f"{name} does not read feedback"):
        asyncio.run(collection)
    assert opened == [] and calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
