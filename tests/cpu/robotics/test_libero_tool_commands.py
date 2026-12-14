"""A LIBERO command is one reasoning sentence and one call to Neso's fixed-base robot tools, its arguments exactly as the
tool declares them; it renders through each family's own chat template as the span after the generation prompt, the
same after any prompt, and reads back unchanged, while a span holding no call, two calls, a bad call or anything after
the call reads as no command."""

import math

import numpy as np
import pytest

from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_ROBOT_TOOLS,
    NESO_TOOL_PREFIX,
    ToolCommand,
    find_tool_command,
    render_tool_command_ids,
)
from halo.robotics.policies.robot_tools import ROBOT_TOOLS, RobotToolCodec, RobotToolState
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from tests.common.models import MINISTRAL_3_3B, NESO_4B, PINNED_REVISIONS
from tests.common.tokenizers import load_cached_processor

_MODEL_TYPES = {MINISTRAL_3_3B: "mistral3", NESO_4B: "qwen3_5"}
_REACH = ToolCommand(
    "The milk is the target; reaching it first.", "move_by", {"eef_position_delta": [0.1234, -0.0567, -0.2]}
)
_COMMANDS = [
    _REACH,
    ToolCommand(
        "The milk is held; carrying it to the basket.",
        "move_by",
        {"eef_position_delta": [0.0, 0.4912, 0.1325], "eef_rotation_delta_deg": [-0.52, 13.97, 27.39]},
    ),
    ToolCommand("The gripper is at the milk; closing it.", "set_gripper", {"gripper": "close"}),
    ToolCommand("The milk is over the basket; opening the gripper.", "set_gripper", {"gripper": "open"}),
    ToolCommand("Back to the start.", "move_to", {"eef_position": [0.45, 0.0, 0.25]}),
]


def test_the_libero_tools_are_neso_s_three_taken_from_robot_tools():
    assert [tool["function"]["name"] for tool in LIBERO_ROBOT_TOOLS] == ["move_by", "move_to", "set_gripper"]
    assert all(any(tool is robot_tool for robot_tool in ROBOT_TOOLS) for tool in LIBERO_ROBOT_TOOLS)


@pytest.mark.parametrize(
    ("name", "arguments", "reasoning", "match"),
    [
        ("move_base", {"forward_m": 0.1}, "Drive.", "unknown tool 'move_base'"),
        ("move_by", {}, "Move.", "missing eef_position_delta"),
        ("move_by", {"eef_position_delta": [0.1, 0.0, 0.0], "speed": 1}, "Move.", r"unknown arguments \['speed'\]"),
        ("move_by", {"eef_position_delta": [0.1, 0.0]}, "Move.", "three finite numbers"),
        ("move_by", {"eef_position_delta": [True, 0.0, 0.0]}, "Move.", "finite number, got True"),
        ("move_by", {"eef_position_delta": [math.nan, 0.0, 0.0]}, "Move.", "finite number, got nan"),
        ("move_by", {"eef_position_delta": [10**400, 0.0, 0.0]}, "Move.", "too large"),
        ("move_to", {"eef_position": ["0.1", 0.0, 0.0]}, "Move.", "finite number, got '0.1'"),
        ("set_gripper", {"gripper": "half"}, "Grip.", "'open' or 'close'"),
        ("set_gripper", {"gripper": "open"}, " Grip.", "whitespace"),
        ("set_gripper", {"gripper": "open"}, "", "is empty"),
    ],
)
def test_a_command_holds_only_what_its_tool_declares(name, arguments, reasoning, match):
    with pytest.raises(ValueError, match=match):
        ToolCommand(reasoning, name, arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"eef_position_delta": [1, 2]},
        {"eef_position_delta": [0.1, 0.0, 0.0], "speed": 1},
        {"eef_rotation_delta_deg": []},
    ],
)
def test_a_command_and_the_robocasa_codec_refuse_a_call_alike(arguments):
    """Both read validate_tool_call, so a malformed call reads the same to each."""
    decoded = RobotToolCodec().decode([{"name": "move_by", "arguments": arguments}], RobotToolState((0, 0, 0), -1.0))
    with pytest.raises(ValueError) as refused:
        ToolCommand("Move.", "move_by", arguments)
    assert decoded.error.startswith("move_by: ") and str(refused.value).endswith(
        decoded.error.removeprefix("move_by: ")
    )


@pytest.fixture(params=[MINISTRAL_3_3B, NESO_4B])
def family(request):
    """A cached processor, its family's chat template keywords and its tool-call syntax."""
    model_type = _MODEL_TYPES[request.param]
    processor = load_cached_processor(request.param, revision=PINNED_REVISIONS[request.param])
    kwargs = dict(VLM_CONDITIONING_FAMILIES[model_type].chat_template_kwargs)
    return processor, kwargs, TOOL_CALL_SYNTAXES[model_type]


@pytest.mark.parametrize("command", _COMMANDS, ids=lambda command: command.name)
def test_a_rendered_command_reads_back_unchanged(family, command):
    processor, kwargs, syntax = family
    ids = render_tool_command_ids(processor, command, chat_template_kwargs=kwargs)
    assert ids[-1] == processor.tokenizer.eos_token_id and ids.count(ids[-1]) == 1
    assert find_tool_command(processor, ids, syntax) == command


def test_the_span_follows_any_prompt_s_generation_prompt_unchanged(family):
    """The adapter appends a recorded span after its own prompt, tools block or none."""
    processor, kwargs, _ = family
    span = list(render_tool_command_ids(processor, _REACH, chat_template_kwargs=kwargs))
    conversation = [
        {"role": "system", "content": "You control a robot arm."},
        {"role": "user", "content": [{"type": "text", "text": "Task: pick up the milk and place it in the basket"}]},
    ]

    def ids(messages, generation_prompt):
        rendered = processor.apply_chat_template(
            messages, add_generation_prompt=generation_prompt, tokenize=True, return_dict=True, **kwargs
        )
        return [int(i) for i in np.asarray(rendered["input_ids"]).reshape(-1)]

    prompt = ids(conversation, True)
    full = ids([*conversation, _REACH.assistant_message()], False)
    assert full[: len(prompt)] == prompt
    assert full[len(prompt) : len(prompt) + len(span)] == span


def _respan(processor, text, *, split_special_tokens=False):
    """``text`` tokenized as a sampled span ending at the turn's end; ``split_special_tokens`` keeps a special token's
    spelling as plain text, as a model may write it."""
    ids = processor.tokenizer(text, add_special_tokens=False, split_special_tokens=split_special_tokens)["input_ids"]
    return [*ids, processor.tokenizer.eos_token_id]


def test_a_neso_prefixed_tool_name_calls_the_same_tool(family):
    processor, kwargs, syntax = family
    ids = render_tool_command_ids(processor, _REACH, chat_template_kwargs=kwargs)
    text = processor.tokenizer.decode(ids[:-1], skip_special_tokens=False)
    assert find_tool_command(processor, _respan(processor, text), syntax) == _REACH
    prefixed = text.replace("move_by", f"{NESO_TOOL_PREFIX}move_by")
    assert find_tool_command(processor, _respan(processor, prefixed), syntax) == _REACH


@pytest.mark.parametrize(
    ("edit", "split_special_tokens"),
    [
        pytest.param(lambda text: "I will reach the milk first.", False, id="no-call"),
        pytest.param(lambda text: text[len(_REACH.reasoning) :], False, id="no-reasoning"),
        pytest.param(lambda text: text + text[len(_REACH.reasoning) :], False, id="two-calls"),
        pytest.param(lambda text: text.replace("move_by", "move_base"), False, id="a-tool-libero-lacks"),
        pytest.param(lambda text: text.replace("eef_position_delta", "eef_delta"), False, id="an-undeclared-argument"),
        pytest.param(lambda text: text.replace(", -0.2]", "]"), False, id="two-numbers-of-three"),
        pytest.param(lambda text: text.replace("0.1234", "1" + "0" * 400), False, id="an-integer-too-large"),
        pytest.param(lambda text: text + " Then wait.", False, id="text-after-the-call"),
        pytest.param(lambda text: text + " Then wait. </tool_call>", False, id="text-then-a-call-closer"),
        pytest.param(
            lambda text: text + " Then wait. </function></tool_call>", False, id="text-a-full-match-would-swallow"
        ),
        pytest.param(lambda text: text + '</s> Then wait {"a": 1}', True, id="text-after-a-spelled-out-turn-end"),
    ],
)
def test_a_span_with_no_single_valid_call_is_no_command(family, edit, split_special_tokens):
    processor, kwargs, syntax = family
    ids = render_tool_command_ids(processor, _REACH, chat_template_kwargs=kwargs)
    text = processor.tokenizer.decode(ids[:-1], skip_special_tokens=False)
    respan = _respan(processor, edit(text), split_special_tokens=split_special_tokens)
    assert find_tool_command(processor, respan, syntax) is None


def test_a_span_must_end_at_its_turn_end(family):
    processor, kwargs, syntax = family
    ids = list(render_tool_command_ids(processor, _REACH, chat_template_kwargs=kwargs))
    assert find_tool_command(processor, ids[:-1], syntax) is None
    assert find_tool_command(processor, [*ids, ids[0]], syntax) is None
    assert find_tool_command(processor, [], syntax) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
