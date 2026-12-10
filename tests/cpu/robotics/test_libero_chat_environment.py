"""The LIBERO chat environment against the fake halo-libero server: a turn shows Neso's transcript (the task, the last
robot tool call and its result with the main and wrist frames), its answer's span is read with Ministral 3's
processor and run closed loop, and the next turn shows that call and its result; the view is the prompt the policy
wrote and expands through the processor to the policy's prompt ids, as the trainer's check expands it; a reply that
writes no command LIBERO runs ends the episode; an episode runs to its suite's horizon, which the cohort read from the
server; and the entry script picks the environment from the cohort's simulator."""

import asyncio
import base64
import dataclasses
import io
import json
from unittest import mock

import numpy as np
import pytest
from PIL import Image
from transformers import AutoProcessor
from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.robotics import RoboCasaChatGRPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.vlm_render import run_vlm_processor
from halo.environments import registry
from halo.environments.episodes.messages import Message
from halo.robotics.artifacts import ImageStore, pixel_digest
from halo.robotics.evaluation.cohorts import (
    EvaluationCohort,
    EvaluationSettings,
    TaskHorizon,
    build_cohort,
    write_cohort,
)
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_BACKEND, LIBERO_CAMERAS, LIBERO_GRIPPER_INDEX
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.policies.libero_tool_executor import ToolCommandExecution
from halo.robotics.rl.chat_environment import (
    EPISODE_CONTEXT_KEY,
    ROBOCASA_CHAT_ENVIRONMENT,
    cohort_prompt_rows,
    decision_prompt_tokens,
)
from halo.robotics.rl.libero_chat_environment import (
    LIBERO_CHAT_ENVIRONMENT,
    LIBERO_OUTCOME_KEY,
    LiberoChatEnvironment,
)
from halo.robotics.schema import to_json_dict
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from halo.trainers.grpo.environmental.image_trainer import processor_conversation
from tests.common.models import MINISTRAL_3_3B, PINNED_REVISIONS
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE, LIBERO_FAKE_IDENTITY
from tests.common.tokenizers import load_cached_config, load_cached_processor

REVISION = PINNED_REVISIONS[MINISTRAL_3_3B]
SIDE = 28
CHUNK_STEPS, MAX_COMMAND_STEPS = 2, 6
# The fake's --success-at that never succeeds.
NEVER = "0"
# Ministral 3's tool result, and the one a checkpoint fine-tuned on Neso-18K ships, which renders its images.
_TOOL_RESULT_AS_TEXT = "{{- '[TOOL_RESULTS]' ~ message['content']|string ~ '[/TOOL_RESULTS]' }}"
_TOOL_RESULT_WITH_IMAGES = (
    "{{- '[TOOL_RESULTS]' }}{{- render_content(message['content'], 'tool result', 'text and image', true) }}"
    "{{- '[/TOOL_RESULTS]' }}"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Ministral 3's config and processor, its template rendering tool-result images as Neso-18K's fine-tunes do."""
    processor = load_cached_processor(MINISTRAL_3_3B, revision=REVISION)
    assert processor.chat_template.count(_TOOL_RESULT_AS_TEXT) == 1
    processor.chat_template = processor.chat_template.replace(_TOOL_RESULT_AS_TEXT, _TOOL_RESULT_WITH_IMAGES)
    root = tmp_path_factory.mktemp("neso-ministral")
    processor.save_pretrained(root)
    load_cached_config(MINISTRAL_3_3B, revision=REVISION).save_pretrained(root)
    return root


@pytest.fixture(scope="module")
def processor(checkpoint):
    return AutoProcessor.from_pretrained(checkpoint)


def _environment(url: str, tmp_path, checkpoint, **kwargs) -> LiberoChatEnvironment:
    return LiberoChatEnvironment(
        simulator_endpoints=[url],
        image_store=str(tmp_path / "images"),
        simulator_identity=LIBERO_FAKE_IDENTITY,
        processor_name_or_path=str(checkpoint),
        chunk_steps=CHUNK_STEPS,
        max_command_steps=MAX_COMMAND_STEPS,
        **{"max_turns": 10, **kwargs},
    )


def _context(**overrides) -> dict:
    spec = LIBERO.episode(seed=1, horizon=40, image_height=SIDE, image_width=SIDE, **overrides)
    return {EPISODE_CONTEXT_KEY: json.dumps(to_json_dict(spec))}


def _span(processor, text: str) -> dict:
    """The engine's capture of a turn that wrote ``text``, special tokens and the turn's end included."""
    ids = processor.tokenizer.encode(text, add_special_tokens=False)
    return {"token_ids": ids, "token_logprobs": [-0.5] * len(ids), "prompt_token_ids": [1, 2, 3]}


def _call(reasoning: str, name: str, arguments: dict) -> str:
    """A Neso-style answer: the reasoning, then one ``mcp__robot.``-named call, then the turn's end."""
    return f"{reasoning}[TOOL_CALLS]mcp__robot.{name}[ARGS]{json.dumps(arguments)}</s>"


def _frames(messages: list[dict]) -> list[np.ndarray]:
    parts = [part for message in messages if isinstance(message["content"], list) for part in message["content"]]
    return [
        np.asarray(Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))))
        for part in parts
        if part["type"] == "image_url"
    ]


def _result(messages: list[dict]) -> tuple[float, dict]:
    """The wall time and JSON output a turn's tool result states."""
    head = messages[-1]["content"][0]["text"]
    wall, output = head.split("\nOutput:\n")
    return float(wall.removeprefix("Wall time: ").removesuffix(" seconds")), json.loads(output)


def _normalized(messages: list[dict]) -> list[dict]:
    return [Message.from_dict(message).to_dict(include_thinking=True) for message in messages]


async def _play(env, processor, answers: list[str], context: dict | None = None):
    """Each turn's request and the prompt the policy prepared for it, the live record, and the trajectory."""
    (episode_id,), (step,) = await env.reset_async(["task"], [context or _context()])
    turns = [(step.observation, env._live[episode_id].prepared)]
    try:
        for answer in answers:
            (step,) = await env.step_async([episode_id], [answer], [_span(processor, answer)])
            if step.done:
                break
            turns.append((step.observation, env._live[episode_id].prepared))
        record = env._robot_trajectory(env._live[episode_id])
    finally:
        env.cleanup([episode_id])
        await asyncio.sleep(0.2)  # the session close runs as a task on this loop
    return turns, record, step.trajectory


def _played(env, processor, answers, context=None):
    async def main():
        try:
            return await _play(env, processor, answers, context)
        finally:
            env.close()
            await asyncio.sleep(0.1)

    return asyncio.run(main())


def test_a_turn_shows_the_last_call_and_its_result_and_each_call_runs_closed_loop(checkpoint, processor, tmp_path):
    """The first turn shows Neso's init and its result; each answer's command runs closed loop from the decision's
    observation, its actions the executor's, and the next turn shows the call as Neso's transcripts hold it and its
    result: the steps it ran as wall time, the state it left and that step's frames. The set_gripper's actions close
    the gripper, and a reply with no call ends the episode."""
    reach = _call(
        "<think>\nThe bowl is ahead.\n</think>\nReaching.", "move_by", {"eef_position_delta": [0.02, 0, -0.01]}
    )
    grasp = _call("Closing on the bowl.", "set_gripper", {"gripper": "close"})
    with LIBERO_FAKE.running("--success-at", NEVER) as url:
        turns, record, trajectory = _played(
            _environment(url, tmp_path, checkpoint), processor, [reach, grasp, "I am done."]
        )
    assert len(turns) == 3 and len(record.decisions) == 3
    (opening, _), (after_reach, _), (after_grasp, _) = turns
    assert [m["role"] for m in opening] == ["system", "user", "assistant", "tool"]
    assert opening[1]["content"].startswith("You are assigned this robot task:\n")
    assert opening[2]["tool_calls"][0]["function"] == {"name": "mcp__robot.init", "arguments": "{}"}
    assert "environment_info" in _result(opening)[1] and _result(opening)[0] == 0.0
    commands = [
        ToolCommand(
            "<think>\nThe bowl is ahead.\n</think>\nReaching.", "move_by", {"eef_position_delta": [0.02, 0, -0.01]}
        ),
        ToolCommand("Closing on the bowl.", "set_gripper", {"gripper": "close"}),
    ]
    in_force = -1.0
    observations = [*(t.observation for t in record.transitions), record.final_observation]
    for decision, command, shown in zip(record.decisions, commands, (after_reach, after_grasp), strict=False):
        steps = record.transitions[decision.step_index : decision.step_index + decision.executed_steps]
        assert decision.output.valid and 1 <= len(steps) <= MAX_COMMAND_STEPS
        execution = ToolCommandExecution(
            command,
            steps[0].observation.state,
            gripper_command=in_force,
            chunk_steps=CHUNK_STEPS,
            max_steps=MAX_COMMAND_STEPS,
        )
        assert tuple(execution.next_action(t.observation) for t in steps) == decision.output.action_chunk
        in_force = steps[-1].executed_action[LIBERO_GRIPPER_INDEX]
        # The next turn: this call as sent, its result at the observation the command left.
        call = shown[2]["tool_calls"][0]
        assert shown[2]["content"] == command.reasoning
        assert call["function"]["name"] == f"mcp__robot.{command.name}"
        assert json.loads(call["function"]["arguments"]) == dict(command.arguments)
        assert shown[3]["tool_call_id"] == call["id"]
        wall, output = _result(shown)
        left = observations[decision.step_index + len(steps)]
        assert wall == pytest.approx(len(steps) / LIBERO_ACTION_SPEC.control_frequency_hz)
        assert output["task_success"] is False
        assert output["observation"]["state"]["eef_position"] == [round(v, 5) for v in left.state["robot0_eef_pos"]]
        assert [pixel_digest(frame) for frame in _frames(shown)] == [left.image(c).digest for c in LIBERO_CAMERAS]
    assert {action[LIBERO_GRIPPER_INDEX] for action in record.decisions[1].output.action_chunk} == {1.0}
    outcome = trajectory.info[LIBERO_OUTCOME_KEY]
    assert outcome["termination"] == "invalid_action"
    assert (outcome["decisions"], outcome["parsed"], outcome["ran"]) == (3, 2, 2)
    assert record.provenance["step_controller_outcomes"][0]["decision_index"] == 0


def test_the_view_is_the_prompt_the_policy_wrote_and_expands_to_its_prompt_ids(checkpoint, processor, tmp_path):
    """Each turn's request is the prompt the policy prepared for that decision, and the trainer's re-render of the view
    of each sampled turn, through the processor, expands to the ids the policy rendered for it: the check the trainer
    runs against the engine's prompt ids."""
    reach = _call("Reaching.", "move_by", {"eef_position_delta": [0.01, 0.01, 0]})
    with LIBERO_FAKE.running("--success-at", NEVER) as url:
        env = _environment(url, tmp_path, checkpoint)

        async def main():
            try:
                turns, _, trajectory = await _play(env, processor, [reach, reach, "Done."])
                assistants = [i for i, m in enumerate(trajectory.messages) if m.role == "assistant"]
                views = [env.observation_view(trajectory.messages[:index]) for index in assistants]
                expanded = []
                for view in views:
                    conversation, frames = processor_conversation(view)
                    text = render_chat_template(processor, conversation, add_generation_prompt=True)
                    expanded.append(run_vlm_processor(processor, [text], [frames])["input_ids"][0].tolist())
                return turns, views, expanded
            finally:
                env.close()
                await asyncio.sleep(0.1)

        turns, views, expanded = asyncio.run(main())
    assert len(turns) == len(views) == 3
    for (request, prepared), view, ids in zip(turns, views, expanded, strict=True):
        assert _normalized(request) == _normalized(prepared.payload["messages"])
        assert [m.to_dict(include_thinking=True) for m in view] == request
        assert ids == list(prepared.prompt_token_ids)


@pytest.mark.parametrize(
    ("answer", "error", "parsed"),
    [
        pytest.param("I will reach for the bowl.", "writes no reasoning sentence", 0, id="no-call"),
        pytest.param(_call("Starting.", "init", {}), "writes no reasoning sentence", 0, id="not-a-libero-tool"),
        pytest.param(
            _call("Back to the start.", "move_to", {"eef_position": [0.45, 0.0, 0.25]}),
            "move_to names a position in the robot base frame",
            1,
            id="move-to",
        ),
        pytest.param(
            _call("Reaching.", "move_by", {"eef_position_delta": [0.01, 0, 0]}).removesuffix("</s>"),
            "writes no reasoning sentence",
            0,
            id="cut-before-its-turn-end",
        ),
    ],
)
def test_a_reply_writing_no_command_libero_runs_ends_the_episode_unpaid(
    checkpoint, processor, tmp_path, answer, error, parsed
):
    """A reply with no call, a call to a tool LIBERO's Panda has not, a move_to (whose base-frame target LIBERO cannot
    place) and one cut before its turn's end run nothing; the move_to alone counts as a parsed call."""
    with LIBERO_FAKE.running("--success-at", NEVER) as url:
        env = _environment(url, tmp_path, checkpoint, shaping_weights={"valid_outputs": 0.5})
        _, record, trajectory = _played(env, processor, [answer])
    (decision,) = record.decisions
    assert not decision.output.valid and error in decision.output.error
    assert record.transitions == () and record.termination.reason == "invalid_action"
    assert trajectory.done and trajectory.total_reward == 0.0
    assert (trajectory.info[LIBERO_OUTCOME_KEY]["parsed"], trajectory.info[LIBERO_OUTCOME_KEY]["ran"]) == (parsed, 0)


@pytest.mark.parametrize("suite", ["libero_spatial", "libero_object"])
def test_an_episode_runs_to_its_suites_horizon_read_from_the_server(checkpoint, processor, tmp_path, suite):
    """The cohort reads each task's horizon from the server's release, the suite's step budget; an episode that never
    succeeds runs to it and no further."""
    horizons = LIBERO_FAKE.source_constant("halo_libero/backend.py", "SUITE_HORIZONS")
    task = LIBERO_FAKE.source_constant("../tests/fake_simulator.py", "FAKE_TASKS")[suite][0]

    async def freeze() -> EvaluationCohort:
        launch = LIBERO.launch(success_at=0)
        async with SimulatorWorkerPool(ImageStore(tmp_path / "freeze"), backend=LIBERO_BACKEND, launch=launch) as pool:
            return await build_cohort(
                pool,
                "chat",
                [task],
                scene_split=suite,
                episodes_per_task=1,
                first_seed=0,
                cameras=LIBERO_CAMERAS,
                image_size=SIDE,
                settings=EvaluationSettings(executed_steps=None, sampling={"temperature": 1.0}),
                scene_ids=LIBERO_BACKEND.scene_ids,
            )

    cohort = asyncio.run(freeze())
    (spec,) = cohort.episodes
    assert spec.horizon == horizons[suite]
    there, back = ({"eef_position_delta": [sign * 0.05, 0, 0]} for sign in (1, -1))
    answers = [_call("Over.", "move_by", there), _call("Back.", "move_by", back)] * spec.horizon
    with LIBERO_FAKE.running("--success-at", NEVER) as url:
        env = _environment(url, tmp_path, checkpoint, max_turns=spec.horizon)
        (row,) = cohort_prompt_rows(cohort)
        _, record, trajectory = _played(env, processor, answers, {EPISODE_CONTEXT_KEY: row[EPISODE_CONTEXT_KEY]})
    assert record.termination.reason == "horizon" and len(record.transitions) == spec.horizon
    outcome = trajectory.info[LIBERO_OUTCOME_KEY]
    assert (outcome["success"], outcome["steps"], outcome["termination"]) == (False, spec.horizon, "horizon")
    assert outcome["ran"] == outcome["decisions"] == len(record.decisions)


def test_one_decision_s_prompt_is_measured_as_the_processor_renders_it(checkpoint, processor, tmp_path):
    """The preflight's measure of a first decision's prompt is a real one's but for the state's digits: seven values,
    each at most five digit tokens wider than the measure's ``-1.0``, and the frames at the episode's size count."""
    with LIBERO_FAKE.running("--success-at", NEVER) as url:
        env = _environment(url, tmp_path, checkpoint)
        turns, _, _ = _played(env, processor, [])
    ((_, first),) = turns
    spec = LIBERO.episode(seed=1, horizon=40, image_height=SIDE, image_width=SIDE)
    measured = decision_prompt_tokens(env, processor, spec)
    assert 0 <= len(first.prompt_token_ids) - measured <= 7 * 5
    larger = dataclasses.replace(spec, image_height=4 * SIDE, image_width=4 * SIDE)
    assert decision_prompt_tokens(env, processor, larger) > measured


def test_the_entry_script_picks_the_environment_its_cohorts_simulator_runs(tmp_path, monkeypatch):
    """A cohort frozen against halo-libero runs the libero_chat environment, which the script builds with the
    cohort's simulator and the trained checkpoint's processor; a YAML naming the processor, or another environment, is
    refused."""
    script = load_script_module("scripts/training/grpo/robocasa_chat.py", "halo_test_libero_chat")
    builtin = dict(registry._environment_registry)
    spec = LIBERO.episode(
        seed=1, horizon=280, expected_scene={"suite": "libero_object", "task_id": 0, "init_state_id": 1}
    )
    horizons = {spec.task: TaskHorizon(280, "native", 280)}
    settings = EvaluationSettings(executed_steps=None, sampling={"temperature": 1.0})
    cohort = write_cohort(
        EvaluationCohort("chat", LIBERO_FAKE_IDENTITY, horizons, settings, (spec,)), tmp_path / "cohort.json"
    )
    endpoints = {"simulator_endpoints": ["http://unused"], "image_store": str(tmp_path / "images")}

    def main_with(environment_type, environment_kwargs):
        parsed = (
            RoboCasaChatGRPOScriptArguments(episode_cohort=str(cohort)),
            EnvironmentConfig(environment_type=environment_type, environment_kwargs=environment_kwargs),
            AsyncRolloutConfig(),
            GRPOConfig(output_dir=str(tmp_path / "run"), use_cpu=True, bf16=False, report_to="none"),
            ModelArguments(model_name_or_path="org/checkpoint", model_revision="abc123"),
            ParallelismArguments(),
        )
        monkeypatch.setattr(script, "parse_script_args", lambda *_types: parsed)
        monkeypatch.setattr(registry, "_environment_registry", dict(builtin))
        script.main()

    with mock.patch.object(script, "build_environment", side_effect=RuntimeError("built")) as build:
        with pytest.raises(RuntimeError, match="built"):
            main_with(LIBERO_CHAT_ENVIRONMENT, dict(endpoints))
        kwargs = build.call_args.args[1]
        assert build.call_args.args[0] == LIBERO_CHAT_ENVIRONMENT
        assert kwargs["simulator_identity"] == LIBERO_FAKE_IDENTITY
        assert (kwargs["processor_name_or_path"], kwargs["processor_revision"]) == ("org/checkpoint", "abc123")
        assert "prompt_version" not in kwargs
        assert registry._environment_registry[LIBERO_CHAT_ENVIRONMENT]
        with pytest.raises(ValueError, match="processor_name_or_path is the trained checkpoint's own"):
            main_with(LIBERO_CHAT_ENVIRONMENT, {**endpoints, "processor_name_or_path": "other"})
        with pytest.raises(ValueError, match="frozen against halo-libero, which only the 'libero_chat'"):
            main_with(ROBOCASA_CHAT_ENVIRONMENT, dict(endpoints))


def test_misconfigurations_are_refused(checkpoint, tmp_path):
    """Among them a checkpoint whose template writes a tool result as text, as base Ministral 3's does: the engine would
    show no frame."""
    as_text = tmp_path / "ministral-3"
    load_cached_processor(MINISTRAL_3_3B, revision=REVISION).save_pretrained(as_text)
    load_cached_config(MINISTRAL_3_3B, revision=REVISION).save_pretrained(as_text)
    with pytest.raises(ValueError, match=r"writes no \[IMG\] for an image in a tool result"):
        _environment("http://unused", tmp_path, as_text)
    with pytest.raises(ValueError, match="processor_name_or_path"):
        LiberoChatEnvironment(
            simulator_endpoints=["http://unused"], image_store=str(tmp_path), simulator_identity=LIBERO_FAKE_IDENTITY
        )
    with pytest.raises(ValueError, match="executed_steps=8: a LIBERO chat turn runs its command closed loop"):
        _environment("http://unused", tmp_path, checkpoint, executed_steps=8)
    with pytest.raises(ValueError, match="without its sampled ids"):
        _environment("http://unused", tmp_path, checkpoint)._engine_answer("Reaching.", {})

    async def reset_without_episode():
        await _environment("http://unused", tmp_path, checkpoint).reset_async(["task"], [{}])

    with pytest.raises(ValueError, match=EPISODE_CONTEXT_KEY):
        asyncio.run(reset_without_episode())
    without_wrist = dataclasses.replace(LIBERO.episode(), cameras=LIBERO_CAMERAS[:1])
    with pytest.raises(ValueError, match="robot0_eye_in_hand"):
        _environment("http://unused", tmp_path, checkpoint)._episode_spec(
            {EPISODE_CONTEXT_KEY: json.dumps(to_json_dict(without_wrist))}
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
