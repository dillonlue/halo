"""The RoboCasa chat environment against the real simulator server (fake simulator, own process): each turn shows the
current frames as ``image_url`` parts in a Markovian view, an answer decodes through the chat policy's codecs and runs
its first actions, the next turn decides under the action that ran last, the episode is scored by
``episode_reward``'s terms, its session and the frames no other live episode holds are released, every server must run
the cohort's simulator, which the entry script hands the environment, and an episode must start from the state its
cohort pins; one decision's prompt is measured for the context-window preflight."""

import asyncio
import base64
import dataclasses
import io
import json
import re
from unittest import mock

import aiohttp
import numpy as np
import pytest
from PIL import Image
from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import RoboCasaChatGRPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.environments import registry
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.robotics.evaluation.cohorts import write_cohort
from halo.robotics.policies.action_tokens import ActionTokenCodec
from halo.robotics.policies.chat_policy import ChatPolicy
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision
from halo.robotics.rl.chat_environment import (
    EPISODE_CONTEXT_KEY,
    ROBOCASA_CHAT_ENVIRONMENT,
    ROBOCASA_OUTCOME_KEY,
    RoboCasaChatEnvironment,
    cohort_prompt_rows,
    decision_prompt_tokens,
    engine_answer,
    register_robocasa_chat_environment,
)
from halo.robotics.rl.recorded_likelihoods import prepare_recorded
from halo.robotics.robocasa import (
    PANDA_OMRON_ACTION_SPEC,
    ROBOCASA_ACTION_PARTS,
    ROBOCASA_BACKEND,
    ROBOCASA_STATE_KEYS,
)
from halo.robotics.schema import EpisodeSpec, RobotObservation, from_json_dict, to_json_dict
from halo.robotics.simulation.backend import SimulatorActionSpace
from halo.robotics.simulation.client import (
    SessionLost,
    SimulatorClient,
    SimulatorSession,
    SimulatorStep,
    StepBatch,
)
from tests.common.repo import load_script_module
from tests.common.simulator_servers import ROBOCASA_FAKE, ROBOCASA_FAKE_IDENTITY, build_fake_cohort
from tests.common.tiny_processors import tiny_processor

CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")
STATE_KEYS = ("robot0_base_pos", "robot0_gripper_qpos")
SIDE = 4
SUCCESS_AT = 3


@pytest.fixture(scope="module")
def simulator_url():
    """One fake ``halo-robocasa`` server holding a single session, succeeding at step :data:`SUCCESS_AT`."""
    with ROBOCASA_FAKE.running("--success-at", str(SUCCESS_AT)) as url:
        yield url


def _environment(url: str, tmp_path, **kwargs) -> RoboCasaChatEnvironment:
    return RoboCasaChatEnvironment(
        simulator_endpoints=[url],
        image_store=str(tmp_path / "images"),
        simulator_identity=ROBOCASA_FAKE_IDENTITY,
        cameras=CAMERAS,
        state_keys=STATE_KEYS,
        actions_per_decision=2,
        executed_steps=2,
        max_turns=10,
        **kwargs,
    )


def _context(seed: int = 5) -> dict:
    """The context the trainer hands an episode: its cohort row, less the prompt."""
    (row,) = cohort_prompt_rows(build_fake_cohort((seed,), cameras=CAMERAS, side=SIDE))
    return {key: value for key, value in row.items() if key != "prompt"}


def _fake_frame(step: int, camera_index: int) -> np.ndarray:
    """The fake simulator's frame for ``camera_index`` before step ``step``."""
    return ((np.arange(SIDE * SIDE * 3) + 7 * step + camera_index) % 256).astype(np.uint8).reshape(SIDE, SIDE, 3)


def _shown_frames(observation: list[dict]) -> list[np.ndarray]:
    parts = [part for part in observation[-1]["content"] if part["type"] == "image_url"]
    return [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))))
        for part in parts
    ]


def _actions(rows: int = 2) -> str:
    chunk = np.zeros((rows, PANDA_OMRON_ACTION_SPEC.dim))
    chunk[:, -1] = -1.0
    return ActionTokenCodec(PANDA_OMRON_ACTION_SPEC, max_actions=8).encode(chunk)


async def _play(env: RoboCasaChatEnvironment, answers: list[str], context: dict | None = None):
    """The episode's observations, one per turn the engine would answer, and its trajectory once released."""
    (episode_id,), (step,) = await env.reset_async(["CloseFridge"], [context or _context()])
    observations = [step.observation]
    for answer in answers:
        (step,) = await env.step_async([episode_id], [answer], [{}])
        if step.done:
            break
        observations.append(step.observation)
    env.cleanup([episode_id])
    await asyncio.sleep(0.2)  # the session close runs as a task on this loop
    return observations, step.trajectory


async def _played(env: RoboCasaChatEnvironment, answers: list[str], context: dict | None = None):
    try:
        return await _play(env, answers, context)
    finally:
        env.close()
        await asyncio.sleep(0.1)


def test_each_turn_shows_the_current_frames_alone_and_success_pays_the_objective(simulator_url, tmp_path):
    env = _environment(simulator_url, tmp_path, shaping_weights={"valid_outputs": 0.5})
    observations, trajectory = asyncio.run(_played(env, [_actions()] * 4))
    # Two actions per decision: the second decision runs step 2, after which the simulator reports success.
    assert len(observations) == 2
    for observation, step in zip(observations, (0, 2), strict=True):
        assert [m["role"] for m in observation] == ["system", "user"]
        for camera, frame in enumerate(_shown_frames(observation)):
            np.testing.assert_array_equal(frame, _fake_frame(step, camera))
    assert trajectory.info[ROBOCASA_OUTCOME_KEY] == {"success": True, "steps": SUCCESS_AT, "termination": "success"}
    assert trajectory.total_reward == pytest.approx(1.0 + 0.5)
    assert env.rollout_metrics(trajectory)[SOLVE_RATE_KEY] == 1.0
    # The trainer re-renders each turn from the same view the engine read.
    turns = [i for i, m in enumerate(trajectory.messages) if m.role == "assistant"]
    for index, observation in zip(turns, observations, strict=True):
        view = env.observation_view(trajectory.messages[:index])
        assert [m.to_dict(include_thinking=True) for m in view] == observation


def test_an_episode_off_the_start_its_cohort_pins_is_refused_at_its_reset(simulator_url, tmp_path):
    """A cohort that pins each episode's start digest holds the environment's episodes to it at the reset, before any
    decision: the client refuses the start. The session is closed, so the single-session server opens the next
    episode."""
    spec = from_json_dict(EpisodeSpec, json.loads(_context()[EPISODE_CONTEXT_KEY]))
    elsewhere = dataclasses.replace(spec, expected_initial_state_digest="0" * 64)
    context = {EPISODE_CONTEXT_KEY: json.dumps(to_json_dict(elsewhere))}
    env = _environment(simulator_url, tmp_path, session_wait_s=2.0)
    with pytest.raises(RuntimeError, match=f"not the {'0' * 64} its spec pins"):
        asyncio.run(_played(env, [], context))
    _, trajectory = asyncio.run(_played(_environment(simulator_url, tmp_path, session_wait_s=2.0), [_actions()] * 4))
    assert trajectory.info[ROBOCASA_OUTCOME_KEY]["success"]


def _stored_frames(tmp_path) -> set[str]:
    return {path.name for path in (tmp_path / "images").rglob("*.png")}


def test_a_released_episode_deletes_the_frames_no_other_live_episode_holds(tmp_path):
    """Two episodes of one start share its frames: releasing the first deletes the frames it alone held, the second
    still decides and steps from the shared ones, and closing the environment leaves no frame."""

    async def two_episodes():
        env = _environment(url, tmp_path)
        try:
            (first, second), _ = await env.reset_async(["CloseFridge"] * 2, [_context(), _context()])
            await env.step_async([first], [_actions()], [{}])
            both = _stored_frames(tmp_path)
            env.cleanup([first])
            after_first = _stored_frames(tmp_path)
            (step,) = await env.step_async([second], [_actions()], [{}])
            env.cleanup([second])
            return both, after_first, step, _stored_frames(tmp_path)
        finally:
            env.close()
            await asyncio.sleep(0.1)

    with ROBOCASA_FAKE.running("--success-at", "0", "--max-sessions", "2") as url:
        both, after_first, step, after_second = asyncio.run(two_episodes())
    # The fake's frames depend on the step alone: steps 0, 1 and 2 for the first episode, step 0 shared.
    assert len(both) == 3 * len(CAMERAS)
    assert len(after_first) == len(CAMERAS) and after_first < both
    assert len(_shown_frames(step.observation)) == len(CAMERAS)
    assert after_second == set() and not any((tmp_path / "images").iterdir())


def test_one_decision_s_prompt_is_measured_as_the_processor_renders_it(simulator_url, tmp_path):
    """The preflight's measure of a decision's prompt is within the state's and the instruction's few tokens of a real
    first decision rendered by the same processor, and counts every camera's frame."""
    processor = tiny_processor("qwen3_5_moe")
    spec = from_json_dict(EpisodeSpec, json.loads(_context()[EPISODE_CONTEXT_KEY]))

    async def first_decision():
        env = _environment(simulator_url, tmp_path, session_wait_s=2.0)
        try:
            (episode_id,), _ = await env.reset_async(["CloseFridge"], [_context()])
            observation = env._live[episode_id].observations[0]
            rendered = ChatPolicy("chat", env.prompt_format, env.policy.images, processor=processor).prepare(
                DecisionContext(observation.instruction, (observation,))
            )
            env.cleanup([episode_id])
            await asyncio.sleep(0.2)
            return env, len(rendered.prompt_token_ids)
        finally:
            env.close()
            await asyncio.sleep(0.1)

    env, real = asyncio.run(first_decision())
    measured = decision_prompt_tokens(env, processor, spec)
    assert abs(measured - real) <= 16, (measured, real)
    one_camera = RoboCasaChatEnvironment(
        simulator_endpoints=[simulator_url],
        image_store=str(tmp_path / "images"),
        simulator_identity=ROBOCASA_FAKE_IDENTITY,
        cameras=CAMERAS[:1],
        state_keys=STATE_KEYS,
    )
    assert decision_prompt_tokens(one_camera, processor, spec) < measured


def test_an_undecodable_answer_ends_the_episode_unpaid(simulator_url, tmp_path):
    env = _environment(simulator_url, tmp_path, shaping_weights={"valid_outputs": 0.5})
    observations, trajectory = asyncio.run(_played(env, [_actions(), "no actions here"]))
    assert len(observations) == 2
    assert trajectory.info[ROBOCASA_OUTCOME_KEY] == {"success": False, "steps": 2, "termination": "invalid_action"}
    assert trajectory.total_reward == pytest.approx(0.5 * 0.5)


def test_a_released_episode_frees_its_session_for_the_next(simulator_url, tmp_path):
    """The server holds one session: a second episode can only open once the first was released."""

    async def two_episodes():
        env = _environment(simulator_url, tmp_path, session_wait_s=2.0)
        await _play(env, [_actions()])
        await _played(env, [_actions()])

    asyncio.run(two_episodes())


def test_a_reset_passes_a_busy_server_for_a_free_one_without_waiting(tmp_path, monkeypatch):
    """The first server's one slot is held, so the reset opens on the second at once instead of waiting out the
    client's busy backoff on the first."""
    waits = []
    real_sleep = asyncio.sleep

    async def recorded_sleep(delay, *args, **kwargs):
        waits.append(delay)
        return await real_sleep(delay, *args, **kwargs)

    async def reset_beside_a_held_session(env, busy):
        async with aiohttp.ClientSession() as http:
            await SimulatorClient(busy, http, env.policy.images, server_name=ROBOCASA_BACKEND.server_name).start(
                build_fake_cohort((5,), cameras=CAMERAS, side=SIDE).episodes[0],
                session_id="held",
                state_keys=STATE_KEYS,
            )
        monkeypatch.setattr(asyncio, "sleep", recorded_sleep)
        (episode_id,), _ = await env.reset_async(["CloseFridge"], [_context()])
        monkeypatch.setattr(asyncio, "sleep", real_sleep)
        opened_on = env._live[episode_id].client.base_url
        env.cleanup([episode_id])
        await real_sleep(0.2)  # the session close runs as a task on this loop
        return opened_on

    with ROBOCASA_FAKE.running() as busy, ROBOCASA_FAKE.running() as free:
        env = RoboCasaChatEnvironment(
            simulator_endpoints=[busy, free],
            image_store=str(tmp_path / "images"),
            simulator_identity=ROBOCASA_FAKE_IDENTITY,
            cameras=CAMERAS,
            state_keys=STATE_KEYS,
        )
        try:
            assert asyncio.run(reset_beside_a_held_session(env, busy)) == free
        finally:
            env.close()
    assert not [delay for delay in waits if delay > 0]


def test_the_registry_builds_it_and_the_backend_check_reads_the_server(simulator_url, tmp_path, monkeypatch):
    """Registered by the entry script alone, so this test registers it in a copy of the registry."""
    monkeypatch.setattr(registry, "_environment_registry", dict(registry._environment_registry))
    register_robocasa_chat_environment()
    env = build_environment(
        ROBOCASA_CHAT_ENVIRONMENT,
        {
            "simulator_endpoints": [simulator_url],
            "image_store": str(tmp_path),
            "simulator_identity": ROBOCASA_FAKE_IDENTITY,
            "cameras": CAMERAS,
        },
    )
    assert isinstance(env, RoboCasaChatEnvironment) and env.rewrites_history_in_view
    env.verify_backend()
    unreachable = _environment("http://127.0.0.1:9", tmp_path)
    with pytest.raises(Exception, match="127.0.0.1:9"):
        unreachable.verify_backend()


def test_the_backend_check_holds_every_server_to_the_cohorts_simulator(simulator_url, tmp_path):
    """A server of another RoboCasa revision speaks the same protocol, and round-robin would play some of a group's
    episodes on it, under other dynamics."""
    with ROBOCASA_FAKE.running("--robocasa-commit", "1" * 40) as other:
        env = RoboCasaChatEnvironment(
            simulator_endpoints=[simulator_url, other],
            image_store=str(tmp_path),
            simulator_identity=ROBOCASA_FAKE_IDENTITY,
            cameras=CAMERAS,
        )
        with pytest.raises(RuntimeError, match=f"{re.escape(other)} runs the simulator"):
            env.verify_backend()


def test_the_entry_script_hands_the_environment_its_cohorts_simulator(tmp_path, monkeypatch):
    """The cohort's identity reaches environment_kwargs before the environment is first built; a YAML that names one
    itself is refused."""
    script = load_script_module("scripts/training/grpo/robocasa_chat.py", "halo_test_robocasa_chat")
    builtin = dict(registry._environment_registry)
    cohort = write_cohort(build_fake_cohort((5,), cameras=CAMERAS, side=SIDE), tmp_path / "cohort.json")
    endpoints = {"simulator_endpoints": ["http://unused"], "image_store": str(tmp_path / "images")}

    def main_with(environment_kwargs):
        parsed = (
            RoboCasaChatGRPOScriptArguments(episode_cohort=str(cohort)),
            EnvironmentConfig(environment_type=ROBOCASA_CHAT_ENVIRONMENT, environment_kwargs=environment_kwargs),
            AsyncRolloutConfig(),
            GRPOConfig(output_dir=str(tmp_path / "run"), use_cpu=True, bf16=False, report_to="none"),
            ModelArguments(model_name_or_path="unread"),
            ParallelismArguments(),
        )
        monkeypatch.setattr(script, "parse_script_args", lambda *_types: parsed)
        # The script registers the environment in a copy of the registry, once per run.
        monkeypatch.setattr(registry, "_environment_registry", dict(builtin))
        script.main()

    with mock.patch.object(script, "build_environment", side_effect=RuntimeError("built")) as build:
        with pytest.raises(RuntimeError, match="built"):
            main_with(dict(endpoints))
        assert build.call_args.args[1]["simulator_identity"] == ROBOCASA_FAKE_IDENTITY
        # A Hub release records no prompt version and takes the default.
        assert build.call_args.args[1]["prompt_version"] == 2
        with pytest.raises(ValueError, match="episode_cohort's own"):
            main_with({**endpoints, "simulator_identity": ROBOCASA_FAKE_IDENTITY})


def test_a_start_whose_answer_was_lost_closes_its_session(tmp_path, monkeypatch):
    """The server opens the session but its answer never arrives: the reset fails, and the session it never heard of
    must not keep the server's one slot."""
    real_call = SimulatorClient._call

    async def cut_off_creation(self, method, path, body=None):
        payload = await real_call(self, method, path, body)
        if (method, path) == ("POST", "sessions"):
            raise SessionLost(f"{method} {path}: answer cut off", code="unreachable", status=0)
        return payload

    async def reset_and_count(env, url):
        with pytest.raises(SessionLost, match="answer cut off"):
            await env.reset_async(["CloseFridge"], [_context()])
        async with aiohttp.ClientSession() as http:
            client = SimulatorClient(url, http, env.policy.images, server_name=ROBOCASA_BACKEND.server_name)
            return (await client.health())["sessions"]

    monkeypatch.setattr(SimulatorClient, "_call", cut_off_creation)
    with ROBOCASA_FAKE.running() as url:
        env = _environment(url, tmp_path)
        try:
            assert asyncio.run(reset_and_count(env, url)) == 0
        finally:
            env.close()


def test_robot_tools_read_the_end_effector_position_the_prompt_does_not_show(tmp_path):
    """A RoboCasa server reports only the state vectors a session asks for, as the fake does under
    ``--robocasa-state``. The prompt here shows two, and the session must still ask for the end effector's position,
    from which a call the server's parser returned expands before its first actions run."""
    call = {"type": "function", "function": {"name": "set_gripper", "arguments": '{"gripper": "close"}'}}

    async def one_turn(env):
        try:
            (episode_id,), _ = await env.reset_async(["CloseFridge"], [_context()])
            await env.step_async([episode_id], [""], [{"tool_calls": [call]}])
            return env._robot_trajectory(env._live[episode_id])
        finally:
            env.close()
            await asyncio.sleep(0.1)  # the session close runs as a task on this loop

    with ROBOCASA_FAKE.running("--robocasa-state") as url:
        env = RoboCasaChatEnvironment(
            simulator_endpoints=[url],
            image_store=str(tmp_path / "images"),
            simulator_identity=ROBOCASA_FAKE_IDENTITY,
            action_format="robot_tools",
            cameras=CAMERAS,
            state_keys=STATE_KEYS,
            executed_steps=2,
        )
        record = asyncio.run(one_turn(env))
    gripper = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start
    assert [d.output.valid for d in record.decisions] == [True]
    assert [t.executed_action[gripper] for t in record.transitions] == [1.0, 1.0]


def test_server_parsed_tool_calls_decode_through_the_robot_tools_codec(tmp_path):
    """A server's tool parser strips the calls from the text, so the answer reads them from the turn's context."""
    env = _environment("http://unused", tmp_path, action_format="robot_tools")
    prepared = PreparedDecision(
        digest="0" * 64, payload={"tool_state": {"eef_position": [0.0, 0.0, 0.0], "gripper_command": -1.0}}
    )
    call = {"id": "c0", "type": "function", "function": {"name": "set_gripper", "arguments": '{"gripper": "close"}'}}
    context = {"tool_calls": [call], "token_ids": [7, 8], "token_logprobs": [-0.5, -0.25]}
    output = env.policy.interpret(prepared, engine_answer("", context), policy_version=0, sampling={})
    gripper = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start
    assert output.valid and all(row[gripper] == 1.0 for row in output.action_chunk)
    assert output.token_ids == (7, 8) and output.token_logprobs == (-0.5, -0.25)
    unparsed = env.policy.interpret(prepared, engine_answer("", {"token_ids": [7]}), policy_version=0, sampling={})
    assert unparsed.error == "no tool call" and unparsed.token_ids is None


class _EchoSimulator:
    """A session that runs every chunk as sent and never ends, each step showing new frames and every state vector a
    chat prompt writes."""

    def __init__(self, images):
        self.images = images

    def observation(self, step: int) -> RobotObservation:
        rng = np.random.default_rng(step)
        sizes = dict(zip(ROBOCASA_STATE_KEYS, (3, 4, 3, 4, 2), strict=True))
        return RobotObservation(
            step_index=step,
            images=tuple(self.images.put(rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8), c) for c in CAMERAS),
            state={key: tuple(rng.normal(size=n).tolist()) for key, n in sizes.items()},
            instruction="close the fridge",
        )

    async def open_session(self, spec):
        space = PANDA_OMRON_ACTION_SPEC
        action_space = SimulatorActionSpace(
            space.dim, space.low, space.high, ROBOCASA_ACTION_PARTS, space.control_frequency_hz
        )
        return self, SimulatorSession("s", spec, self.observation(0), {}, "0" * 64, action_space)

    async def step(self, session, actions, *, request_id, policy_version):
        start = self.steps = getattr(self, "steps", 0)
        self.steps += len(actions)
        steps = tuple(
            SimulatorStep(start + i, tuple(map(float, row)), False, 0.0, self.observation(start + i + 1))
            for i, row in enumerate(actions)
        )
        return StepBatch(request_id, policy_version, steps, False, None)

    async def close(self, session_id):
        pass


@pytest.mark.parametrize("action_format", ["action_tokens", "robot_tools"])
def test_a_turn_decides_under_the_action_that_ran_last(tmp_path, monkeypatch, action_format):
    """The first turn closes the gripper and runs two of its actions. The next turn's context carries the last of them,
    as the closed-loop runner's does, so robot tools expand under the close that ran, and each recorded decision
    rebuilds from the trajectory to the input it was shown."""
    env = RoboCasaChatEnvironment(
        simulator_endpoints=["http://unused"],
        image_store=str(tmp_path / "images"),
        simulator_identity=ROBOCASA_FAKE_IDENTITY,
        action_format=action_format,
        cameras=CAMERAS,
        state_keys=ROBOCASA_STATE_KEYS,
        executed_steps=2,
        max_turns=10,
    )
    simulator = _EchoSimulator(env.policy.images)
    monkeypatch.setattr(env, "_open_session", simulator.open_session)
    gripper = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start
    if action_format == "robot_tools":
        call = {"type": "function", "function": {"name": "set_gripper", "arguments": '{"gripper": "close"}'}}
        answer, context = "", {"tool_calls": [call]}
    else:
        chunk = np.zeros((2, PANDA_OMRON_ACTION_SPEC.dim))
        chunk[:, gripper], chunk[:, -1] = 1.0, -1.0
        answer, context = ActionTokenCodec(PANDA_OMRON_ACTION_SPEC, max_actions=8).encode(chunk), {}

    async def two_turns():
        (episode_id,), _ = await env.reset_async(["CloseFridge"], [_context()])
        for _ in range(2):
            await env.step_async([episode_id], [answer], [context])
        return env._robot_trajectory(env._live[episode_id])

    # The rebuilds read the live episode's frames, which closing the environment deletes.
    try:
        record = asyncio.run(two_turns())
        rebuilt = [prepare_recorded(env.policy, record, decision) for decision in record.decisions]
    finally:
        env.close()
    assert [d.step_index for d in record.decisions] == [0, 2]
    assert record.transitions[1].executed_action[gripper] == 1.0
    if action_format == "robot_tools":
        assert rebuilt[1].payload["tool_state"]["gripper_command"] == 1.0
    assert [prepared.digest for prepared in rebuilt] == [d.conditioning_digest for d in record.decisions]


def test_misconfigurations_are_refused(tmp_path):
    with pytest.raises(ValueError, match="simulator_endpoints"):
        RoboCasaChatEnvironment(image_store=str(tmp_path), simulator_identity=ROBOCASA_FAKE_IDENTITY)
    with pytest.raises(ValueError, match="simulator_identity"):
        RoboCasaChatEnvironment(simulator_endpoints=["http://unused"], image_store=str(tmp_path))
    with pytest.raises(ValueError, match="task_success"):
        _environment("http://unused", tmp_path, shaping_weights={"task_success": 1.0})

    async def reset_without_episode():
        await _environment("http://unused", tmp_path).reset_async(["CloseFridge"], [{}])

    with pytest.raises(ValueError, match=EPISODE_CONTEXT_KEY):
        asyncio.run(reset_without_episode())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
