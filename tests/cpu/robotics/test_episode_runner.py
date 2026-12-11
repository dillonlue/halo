"""The closed-loop episode runner against the real simulator server (fake simulator, own process): episodes end at
native success, the horizon or an undecodable output, executed actions are clipped while sampled ones are kept, the
next decision sees the action that ran last, decisions record their version and input digest, a rollout records the
simulator and the host it ran on and the policy's embodiment adapter, a stale worker is refused, concurrent episodes share
batches, and a cancelled episode leaves the worker serving the rest."""

import asyncio
import hashlib
import json
import threading

import numpy as np
import pytest

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_BACKEND
from halo.robotics.rollouts.episode_runner import RolloutSettings, StalePolicyError, collect_rollouts
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import EpisodeSpec, PolicyOutput
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from tests.common.simulator_servers import FAKE_BACKENDS, ROBOCASA_FAKE

CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")


class ScriptedPolicy(RobotPolicyBase):
    """Answers every decision with ``chunk`` rows of 0.5 on the first dimension (1.5 when ``overshoot``)."""

    def __init__(self, chunk=4, overshoot=False):
        self.policy_id = "scripted"
        self.action_spec = PANDA_OMRON_ACTION_SPEC
        self.chunk, self.overshoot = chunk, overshoot

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        digest = f"{context.observations[-1].images[0].digest}"
        return PreparedDecision(digest=digest, payload={"step": context.observations[-1].step_index})

    def interpret(self, prepared, raw, *, policy_version, sampling) -> PolicyOutput:
        if raw.get("garbage"):
            return PolicyOutput("scripted", policy_version, (), sampling, valid=False, error="no <actions> block")
        rows = np.zeros((self.chunk, 12))
        rows[:, 0] = 1.5 if self.overshoot else 0.5
        rows[:, 11] = -1.0
        return PolicyOutput("scripted", policy_version, tuple(map(tuple, rows)), sampling)


class ScriptedWorker(PolicyWorkerBase):
    def __init__(self, garbage_at=None, **kwargs):
        super().__init__(**kwargs)
        self.garbage_at = garbage_at
        self.batch_sizes = []

    def act_batch(self, payloads, sampling, keys=None):
        self.batch_sizes.append(len(payloads))
        return [{"garbage": p["step"] == self.garbage_at} for p in payloads]


def _spec(seed=0, horizon=20):
    return EpisodeSpec(f"ep-{seed}", "CloseFridge", "pretrain", seed, horizon, CAMERAS, 2, 3)


def _run(tmp_path, specs, policy, worker, settings, success_at=3, **kwargs):
    launch = ROBOCASA_FAKE.launch("--success-at", str(success_at), num_workers=2)

    async def main():
        async with SimulatorWorkerPool(
            ImageStore(tmp_path / "images"), backend=ROBOCASA_BACKEND, launch=launch
        ) as pool:
            try:
                return await collect_rollouts(pool, specs, policy, worker, settings, **kwargs)
            finally:
                await worker.close()

    return asyncio.run(main())


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class DigestPolicy(ScriptedPolicy):
    def prepare(self, context):
        prepared = super().prepare(context)
        return PreparedDecision(digest=_digest(prepared.digest), payload=prepared.payload)


class HoldPolicy(RobotPolicyBase):
    """Holds still: one row of zeros per decision, in ``action_spec``'s size."""

    def __init__(self, action_spec):
        self.policy_id, self.action_spec = "hold", action_spec

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        return PreparedDecision(
            digest=context.observations[-1].images[0].digest, payload={"step": context.observations[-1].step_index}
        )

    def interpret(self, prepared, raw, *, policy_version, sampling) -> PolicyOutput:
        return PolicyOutput("hold", policy_version, (tuple([0.0] * self.action_spec.dim),), sampling)


@pytest.mark.parametrize("fake", FAKE_BACKENDS, ids=lambda fake: fake.backend.server_name)
def test_a_rollout_records_the_host_its_server_runs_on(fake, tmp_path):
    """The host a start reports lands beside the simulator identity, where group checks read it: a settled state is
    comparable only between rollouts on one host."""

    async def main():
        worker = ScriptedWorker(policy_version=0)
        async with fake.pool(tmp_path, launch=fake.launch("--hostname", "node-a")) as pool:
            try:
                return await collect_rollouts(
                    pool, [fake.episode(horizon=2)], HoldPolicy(fake.backend.action_spec), worker, RolloutSettings()
                )
            finally:
                await worker.close()

    [trajectory] = asyncio.run(main())
    assert trajectory.provenance["simulator_host"] == {"hostname": "node-a", "cpu": "fake cpu"}


def test_an_episode_runs_to_native_success_and_records_every_step(tmp_path):
    policy = DigestPolicy(chunk=2)
    policy.embodiment_adapter = {"adapter": "scripted", "scene_orientation": "raw"}
    [trajectory] = _run(tmp_path, [_spec()], policy, ScriptedWorker(policy_version=5), RolloutSettings())
    assert trajectory.source == "policy_rollout" and trajectory.success
    assert trajectory.termination.reason == "success" and trajectory.termination.step_index == 2
    assert [t.step_index for t in trajectory.transitions] == [0, 1, 2]
    assert [d.executed_steps for d in trajectory.decisions] == [2, 1]
    assert all(d.output.policy_version == 5 for d in trajectory.decisions)
    assert trajectory.final_observation.step_index == 3
    simulator = json.loads((ROBOCASA_FAKE.wire_fixtures / "server_identity.json").read_text())["identity"]
    assert trajectory.provenance["simulator"] == simulator
    assert trajectory.provenance["simulator_host"] == {"hostname": "fake-host", "cpu": "fake cpu"}
    assert trajectory.provenance["embodiment_adapter"] == {"adapter": "scripted", "scene_orientation": "raw"}
    store = TrajectoryStore(tmp_path)
    store.write(trajectory)
    assert store.read(trajectory.trajectory_id) == trajectory


def test_the_executed_horizon_cuts_each_chunk(tmp_path):
    settings = RolloutSettings(executed_steps=1)
    [trajectory] = _run(
        tmp_path, [_spec(horizon=5)], DigestPolicy(chunk=4), ScriptedWorker(policy_version=0), settings, success_at=0
    )
    assert trajectory.termination.reason == "horizon" and not trajectory.success
    assert len(trajectory.decisions) == 5 and all(d.executed_steps == 1 for d in trajectory.decisions)
    assert all(len(d.output.action_chunk) == 4 for d in trajectory.decisions)


def test_sampled_actions_are_kept_while_executed_ones_are_clipped(tmp_path):
    [trajectory] = _run(
        tmp_path, [_spec()], DigestPolicy(chunk=2, overshoot=True), ScriptedWorker(policy_version=0), RolloutSettings()
    )
    assert trajectory.decisions[0].output.action_chunk[0][0] == 1.5
    assert trajectory.transitions[0].executed_action[0] == 1.0


def test_an_undecodable_output_ends_the_episode_with_its_reason(tmp_path):
    [trajectory] = _run(
        tmp_path,
        [_spec()],
        DigestPolicy(chunk=1),
        ScriptedWorker(garbage_at=1, policy_version=0),
        RolloutSettings(),
        success_at=0,
    )
    assert trajectory.termination.reason == "invalid_action" and trajectory.termination.detail == "no <actions> block"
    assert len(trajectory.transitions) == 1 and not trajectory.decisions[-1].output.valid
    assert trajectory.decisions[-1].executed_steps == 0


def test_a_stale_worker_is_refused(tmp_path):
    settings = RolloutSettings(max_policy_lag=1)
    with pytest.raises(StalePolicyError, match="came from version 3, newest is 5"):
        _run(
            tmp_path,
            [_spec()],
            DigestPolicy(),
            ScriptedWorker(policy_version=3),
            settings,
            newest_policy_version=lambda: 5,
        )


class GripperClosingPolicy(ScriptedPolicy):
    """Closes the gripper on a chunk's last row only, and keeps the previous action each decision was given."""

    def __init__(self):
        super().__init__(chunk=4)
        self.previous_actions = []

    def prepare(self, context):
        self.previous_actions.append(context.previous_action)
        return super().prepare(context)

    def interpret(self, prepared, raw, *, policy_version, sampling):
        rows = np.zeros((self.chunk, 12))
        rows[:, 6], rows[:, 11] = -1.0, -1.0
        rows[-1, 6] = 1.0
        return PolicyOutput("scripted", policy_version, tuple(map(tuple, rows)), sampling)


def test_the_next_decision_sees_the_action_that_ran_not_the_chunk_end(tmp_path):
    policy = GripperClosingPolicy()
    settings = RolloutSettings(executed_steps=1)
    [trajectory] = _run(tmp_path, [_spec(horizon=3)], policy, ScriptedWorker(policy_version=0), settings, success_at=0)
    assert all(d.output.action_chunk[-1][6] == 1.0 and d.executed_steps == 1 for d in trajectory.decisions)
    assert policy.previous_actions[0] is None
    assert policy.previous_actions[1:] == [t.executed_action for t in trajectory.transitions[:-1]]
    assert all(action[6] == -1.0 for action in policy.previous_actions[1:])


def test_concurrent_episodes_share_policy_batches(tmp_path):
    worker = ScriptedWorker(policy_version=0, max_batch=8, batch_window_s=0.05)
    trajectories = _run(tmp_path, [_spec(seed=s) for s in range(4)], DigestPolicy(chunk=1), worker, RolloutSettings())
    assert [t.episode.seed for t in trajectories] == [0, 1, 2, 3] and all(t.success for t in trajectories)
    assert max(worker.batch_sizes) == 2
    assert worker.decisions_answered == sum(len(t.decisions) for t in trajectories) == 12


def test_a_forward_holds_one_key_and_a_held_back_decision_heads_the_next():
    """Decisions of two keys queued in turn fill forwards of one key each, up to max_batch. A decision held back for
    another key heads the next forward, ahead of later decisions of its key, and a decision whose key raises fails its
    own caller while the worker serves the rest."""
    forwards = []

    class KeyedWorker(PolicyWorkerBase):
        def batch_key(self, payload, sampling):
            return payload["kind"]

        def act_batch(self, payloads, sampling, keys=None):
            forwards.append([payload["n"] for payload in payloads])
            return [{"echo": payload["n"]} for payload in payloads]

    async def main():
        worker = KeyedWorker(policy_version=0, max_batch=2, batch_window_s=0.05)
        try:
            answers = await asyncio.wait_for(
                asyncio.gather(*(worker.act({"n": n, "kind": kind}, {}) for n, kind in enumerate("ababbba"))), 5
            )
            with pytest.raises(KeyError, match="kind"):
                await asyncio.wait_for(worker.act({"n": 7}, {}), 5)
            later = await asyncio.wait_for(worker.act({"n": 8, "kind": "a"}, {}), 5)
        finally:
            await worker.close()
        return answers, later

    answers, later = asyncio.run(main())
    assert forwards == [[0, 2], [1, 3], [4, 5], [6], [8]]
    assert [answer for answer, _ in answers] == [{"echo": n} for n in range(7)] and later == ({"echo": 8}, 0)


@pytest.mark.parametrize("forward_fails", [False, True])
def test_a_cancelled_decision_leaves_the_worker_serving_the_others(forward_fails):
    """The cancelled decision's future is done before its batch returns; delivering into it must not stop the loop."""
    release = threading.Event()

    class BlockingWorker(PolicyWorkerBase):
        def act_batch(self, payloads, sampling, keys=None):
            release.wait(5)
            if forward_fails and any(p["n"] == 1 for p in payloads):
                raise RuntimeError("forward failed")
            return [{"echo": p["n"]} for p in payloads]

    async def main():
        worker = BlockingWorker(policy_version=0, max_batch=2, batch_window_s=0.05)
        cancelled = asyncio.create_task(worker.act({"n": 0}, {}))
        kept = asyncio.create_task(worker.act({"n": 1}, {}))
        await asyncio.sleep(0.2)
        cancelled.cancel()
        release.set()
        try:
            [first] = await asyncio.wait_for(asyncio.gather(kept, return_exceptions=True), 5)
            later = await asyncio.wait_for(worker.act({"n": 2}, {}), 5)
        finally:
            await worker.close()
        return first, later, worker.batches_run

    first, later, batches = asyncio.run(main())
    if forward_fails:
        assert isinstance(first, RuntimeError) and batches == 1
    else:
        assert first == ({"echo": 1}, 0) and batches == 2
    assert later == ({"echo": 2}, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
