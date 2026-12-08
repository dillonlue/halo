"""A chat policy's prompt is the exact prefix of the SFT row for the same decision under each model's own processor
and template, its outputs decode into actions or a named error, and the engine request carries the same pixels."""

import base64
import io
from typing import get_args

import numpy as np
import pytest
from PIL import Image

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import (
    _SYSTEM_PROMPTS,
    ActionFormat,
    ChatPolicy,
    ChatPromptFormat,
    assistant_message,
    decision_messages,
    parse_tool_calls,
    with_images,
)
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.robot_tools import RobotToolCodec, RobotToolState
from halo.robotics.robocasa import ROBOCASA_STATE_KEYS
from halo.robotics.schema import PolicyOutput, RobotObservation
from tests.common.models import MINISTRAL_3_3B, QWEN3_5_VLM_4B
from tests.common.tokenizers import load_cached_processor

# The revisions the robotics recipes pin.
REVISIONS = {
    QWEN3_5_VLM_4B: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    MINISTRAL_3_3B: "ef287ce8b4b5f858eaf679e9d6402265beb8624f",
}
TOOL_SYNTAX = {QWEN3_5_VLM_4B: "qwen_xml", MINISTRAL_3_3B: "mistral"}
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")


def _observation(store: ImageStore, step: int = 0) -> RobotObservation:
    rng = np.random.default_rng(step)
    sizes = {
        "robot0_base_pos": 3,
        "robot0_base_quat": 4,
        "robot0_base_to_eef_pos": 3,
        "robot0_base_to_eef_quat": 4,
        "robot0_gripper_qpos": 2,
    }
    return RobotObservation(
        step_index=step,
        images=tuple(store.put(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), c) for c in CAMERAS),
        state={key: tuple(rng.normal(size=n).tolist()) for key, n in sizes.items()},
        instruction="Close the fridge doors.",
    )


def _prompt(action_format: str) -> ChatPromptFormat:
    return ChatPromptFormat(action_format=action_format, cameras=CAMERAS, state_keys=ROBOCASA_STATE_KEYS)


def test_messages_place_one_placeholder_per_frame_and_fixed_state_text(tmp_path):
    store = ImageStore(tmp_path)
    context = DecisionContext("Close the fridge doors.", (_observation(store, 0), _observation(store, 1)))
    messages, frames = decision_messages(
        context, ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, history=1)
    )
    placeholders = [p for p in messages[1]["content"] if p["type"] == "image"]
    assert len(placeholders) == len(frames) == 4
    assert [f.camera for f in frames] == list(CAMERAS) * 2
    assert (
        messages
        == decision_messages(context, ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, history=1))[0]
    )
    state_text = messages[1]["content"][-1]["text"]
    assert state_text.startswith("State at step 1: robot0_base_pos=[") and "robot0_gripper_qpos" in state_text


@pytest.fixture(params=[QWEN3_5_VLM_4B, MINISTRAL_3_3B])
def processor(request):
    return request.param, load_cached_processor(request.param, revision=REVISIONS[request.param])


def _training_ids(processor, messages, tools=None):
    rendered = processor.apply_chat_template(
        messages, tools=tools, add_generation_prompt=False, tokenize=True, return_dict=True, enable_thinking=False
    )
    return [int(i) for i in np.asarray(rendered["input_ids"]).reshape(-1)]


@pytest.mark.parametrize("action_format", ["action_tokens", "robot_tools"])
def test_the_prompt_is_the_exact_prefix_of_the_training_row(tmp_path, processor, action_format):
    model, processor = processor
    store = ImageStore(tmp_path)
    prompt = _prompt(action_format)
    policy = ChatPolicy(model, prompt, store, tool_call_syntax=TOOL_SYNTAX[model], processor=processor)
    context = DecisionContext("Close the fridge doors.", (_observation(store),))
    prepared = policy.prepare(context)
    messages, frames = decision_messages(context, prompt)
    chunk = np.zeros((4, 12))
    chunk[:, 0], chunk[:, 11] = 0.5, -1.0
    target = assistant_message(chunk, prompt, gripper_before=-1.0)
    row = _training_ids(
        processor, with_images([*messages, target], frames, store), list(policy.tools) if policy.tools else None
    )

    prompt_ids = list(prepared.prompt_token_ids)
    assert row[: len(prompt_ids)] == prompt_ids
    completion = processor.tokenizer.decode(row[len(prompt_ids) :])
    decoded = policy.decode(prepared, completion)
    assert decoded.error is None, (completion, decoded.error)
    expected = (
        policy._tokens.decode(target["content"]).actions
        if action_format == "action_tokens"
        else RobotToolCodec()
        .decode(
            [c["function"] for c in target["tool_calls"]],
            RobotToolState(tuple(prepared.payload["tool_state"]["eef_position"]), -1.0),
        )
        .actions
    )
    np.testing.assert_allclose(decoded.actions, expected)


def test_robot_tools_expand_under_the_gripper_command_that_ran(tmp_path):
    """A rollout may run only the first actions of a chunk that closes at its end; the open command that ran holds."""
    store = ImageStore(tmp_path)
    policy = ChatPolicy("test", _prompt("robot_tools"), store)
    chunk = np.zeros((4, 12))
    chunk[:, 6], chunk[:, 11] = -1.0, -1.0
    chunk[-1, 6] = 1.0
    earlier = PolicyOutput("test", 0, tuple(map(tuple, chunk)), {})
    context = DecisionContext(
        "Close the fridge doors.", (_observation(store),), previous_outputs=(earlier,), previous_action=tuple(chunk[0])
    )
    assert policy.prepare(context).payload["tool_state"]["gripper_command"] == -1.0
    with pytest.raises(ValueError, match="previous_action"):
        policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store),), previous_outputs=(earlier,)))


def test_interpret_records_tokens_and_reports_malformed_output(tmp_path):
    store = ImageStore(tmp_path)
    policy = ChatPolicy("test", _prompt("action_tokens"), store)
    prepared = policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store),)))
    good = policy.interpret(
        prepared,
        {
            "text": "<actions>\n" + " ".join(["127"] * 12) + "\n</actions>",
            "token_ids": [1, 2],
            "token_logprobs": [-0.5, -1.0],
        },
        policy_version=3,
        sampling={"temperature": 1.0},
    )
    assert good.valid and len(good.action_chunk) == 1 and good.token_logprobs == (-0.5, -1.0)
    bad = policy.interpret(prepared, {"text": "I will close it."}, policy_version=3, sampling={})
    assert not bad.valid and "expected one <actions> block" in bad.error and bad.action_chunk == ()


def test_the_digest_follows_the_frames_and_the_engine_request_carries_their_pixels(tmp_path):
    store = ImageStore(tmp_path)
    policy = ChatPolicy("test", _prompt("action_tokens"), store)
    first = policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store, 0),)))
    again = policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store, 0),)))
    other = policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store, 1),)))
    assert first.digest == again.digest != other.digest
    urls = [p["image_url"]["url"] for p in first.payload["messages"][1]["content"] if p["type"] == "image_url"]
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(urls[0].split(",", 1)[1]))))
    np.testing.assert_array_equal(pixels, store.get(_observation(store, 0).images[0]))


def test_every_action_format_has_a_system_prompt():
    assert set(_SYSTEM_PROMPTS) == set(get_args(ActionFormat))


def test_an_unknown_action_format_or_tool_call_syntax_is_refused(tmp_path):
    """Either would otherwise fall through to the other branch: robot tools, or Ministral's call syntax."""
    with pytest.raises(ValueError, match="action_format 'tokens' is not one of"):
        ChatPromptFormat("tokens", CAMERAS, ROBOCASA_STATE_KEYS)
    with pytest.raises(ValueError, match="tool_call_syntax 'hermes' is not one of"):
        ChatPolicy("test", _prompt("robot_tools"), ImageStore(tmp_path), tool_call_syntax="hermes")


def test_an_output_no_codec_can_read_is_invalid_rather_than_raised(tmp_path):
    store = ImageStore(tmp_path)
    tokens = ChatPolicy("test", _prompt("action_tokens"), store)
    prepared = tokens.prepare(DecisionContext("Close the fridge doors.", (_observation(store),)))
    superscript = tokens.interpret(
        prepared, {"text": "<actions>\n" + " ".join(["\u00b2"] * 12) + "\n</actions>"}, policy_version=1, sampling={}
    )
    assert not superscript.valid and "is not 12 integers" in superscript.error
    tools = ChatPolicy("test", _prompt("robot_tools"), store)
    prepared = tools.prepare(DecisionContext("Close the fridge doors.", (_observation(store),)))
    huge = (
        "<tool_call>\n<function=move_by>\n<parameter=eef_position_delta>\n[1" + "0" * 400 + ", 0, 0]\n</parameter>\n"
    )
    overflow = tools.interpret(prepared, {"text": huge + "</function>\n</tool_call>"}, policy_version=1, sampling={})
    assert not overflow.valid and "too large" in overflow.error


def test_an_unterminated_qwen_parameter_makes_the_call_invalid():
    """The rotation would otherwise be dropped and the call would move without it."""
    text = (
        "<tool_call>\n<function=move_by>\n<parameter=eef_position_delta>\n[0.1, 0.0, 0.0]\n</parameter>\n"
        "<parameter=eef_rotation_delta_deg>\n[0, 0, 30]\n</function>\n</tool_call>"
    )
    with pytest.raises(ValueError, match="outside a complete <parameter>"):
        parse_tool_calls(text, "qwen_xml")
    twice = text.replace(
        "[0, 0, 30]\n", "[0, 0, 30]\n</parameter>\n<parameter=eef_rotation_delta_deg>[0, 0, 1]</parameter>\n"
    )
    with pytest.raises(ValueError, match="given twice"):
        parse_tool_calls(twice, "qwen_xml")


def test_tool_call_parsers_read_both_syntaxes():
    qwen = (
        "<tool_call>\n<function=move_by>\n<parameter=eef_position_delta>\n[0.1, 0.0, 0.0]\n</parameter>\n</function>\n"
        "</tool_call>\n<tool_call>\n<function=set_gripper>\n<parameter=gripper>\nclose\n</parameter>\n</function>\n</tool_call>"
    )
    assert parse_tool_calls(qwen, "qwen_xml") == [
        {"name": "move_by", "arguments": {"eef_position_delta": [0.1, 0.0, 0.0]}},
        {"name": "set_gripper", "arguments": {"gripper": "close"}},
    ]
    mistral = '[TOOL_CALLS]move_by[ARGS]{"eef_position_delta": [0.1, 0, 0]}[TOOL_CALLS]set_gripper[ARGS]{"gripper": "open"}</s>'
    assert [c["name"] for c in parse_tool_calls(mistral, "mistral")] == ["move_by", "set_gripper"]


@pytest.mark.parametrize(
    ("syntax", "complete", "cut_off"),
    [
        (
            "qwen_xml",
            "<tool_call>\n<function=move_by>\n<parameter=eef_position_delta>\n[0.1, 0.0, 0.0]\n</parameter>\n"
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=set_gripper>\n",
        ),
        (
            "mistral",
            '[TOOL_CALLS]move_by[ARGS]{"eef_position_delta": [0.1, 0, 0]}',
            '[TOOL_CALLS]set_gripper[ARGS]{"gripper": "clo',
        ),
    ],
    ids=["qwen_xml", "mistral"],
)
def test_an_answer_cut_off_mid_call_runs_none_of_its_calls(tmp_path, syntax, complete, cut_off):
    store = ImageStore(tmp_path)
    policy = ChatPolicy("test", _prompt("robot_tools"), store, tool_call_syntax=syntax)
    prepared = policy.prepare(DecisionContext("Close the fridge doors.", (_observation(store),)))
    assert policy.interpret(prepared, {"text": complete}, policy_version=1, sampling={}).valid
    truncated = policy.interpret(prepared, {"text": complete + cut_off}, policy_version=1, sampling={})
    assert not truncated.valid and truncated.action_chunk == () and "cut off" in truncated.error


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
