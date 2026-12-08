"""Feedback workers fire on the failures they detect and stay quiet otherwise, read the gripper command that ran and
oracle offsets in the base frame, take only an exact OK as on track, the trigger bounds how often, oracle feedback is
marked privileged, and an episode's rewards are the same with feedback on and off."""

import asyncio
import sys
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
from halo.robotics.policies.policy_base import PreparedDecision
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import EpisodeSpec, PolicyDecision, PolicyOutput, RobotObservation
from halo.robotics.simulation.worker_pool import SimulatorLaunch, SimulatorWorkerPool
from tests.common.repo import REPO_ROOT

PACKAGE = REPO_ROOT / "packages" / "halo-robocasa"
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")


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

    def act_batch(self, payloads, sampling):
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
    images = [p for p in requests[0]["messages"][0]["content"] if p["type"] == "image_url"]
    assert len(images) == 2 and images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    for on_track in ("OK", "ok.", " OK!<|im_end|>"):
        assert asyncio.run(ask(on_track))[0] is None, on_track
    for correction in ("Okay, open the gripper and approach again.", "OK, but move left before closing."):
        assert asyncio.run(ask(correction))[0].text == correction


class StillPolicy:
    """Never moves, so the rule worker fires; ignores the feedback it is shown."""

    policy_id = "still"

    action_spec = PANDA_OMRON_ACTION_SPEC

    def prepare(self, context):
        return PreparedDecision(digest="0" * 64, payload={})

    def interpret(self, prepared, raw, *, policy_version, sampling):
        return PolicyOutput("still", policy_version, (((0.0,) * 11 + (-1.0,)),), sampling)


class NullWorker(PolicyWorkerBase):
    def act_batch(self, payloads, sampling):
        return [{} for _ in payloads]


def test_feedback_is_recorded_and_leaves_rewards_unchanged(tmp_path):
    launch = SimulatorLaunch(
        command=(sys.executable, str(PACKAGE / "tests" / "serve_fake.py"), "--success-at", "0"),
        num_workers=1,
        env={"PYTHONPATH": f"{PACKAGE / 'src'}:{PACKAGE / 'tests'}"},
        startup_timeout_s=60,
    )
    spec = EpisodeSpec("ep", "CloseFridge", "pretrain", 0, 12, CAMERAS, 2, 3)

    async def run(hook):
        worker = NullWorker(policy_version=0)
        async with SimulatorWorkerPool(ImageStore(tmp_path / "images"), launch=launch) as pool:
            try:
                kwargs = {"feedback_hook": hook} if hook else {}
                return (await collect_rollouts(pool, [spec], StillPolicy(), worker, RolloutSettings(), **kwargs))[0]
            finally:
                await worker.close()

    hook = build_feedback_hook(
        RuleFeedbackWorker(window=4, progress_m=10.0, position_key="robot0_base_pos"), FeedbackTrigger(min_gap_steps=4)
    )
    with_feedback, without = asyncio.run(run(hook)), asyncio.run(run(None))
    # A 4-step window first fills at step 4; with a 4-step gap the 12-step episode gets corrections at 4 and 8.
    assert [f.issued_at_step for f in with_feedback.feedback] == [4, 8] and without.feedback == ()
    assert [t.reward_terms for t in with_feedback.transitions] == [t.reward_terms for t in without.transitions]
    assert with_feedback.decisions[-1].feedback_indices == (0, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
