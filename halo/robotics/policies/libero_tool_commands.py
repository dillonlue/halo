"""Commands a policy writes on native LIBERO: one reasoning sentence and one call to the robot tools a fixed-base arm
can run (:data:`LIBERO_ROBOT_TOOLS`), rendered through a family's own chat template as the assistant span the policy
samples, and read back from a sampled span. A call may name its tool with Neso's ``mcp__robot.`` prefix, and names a
turn in fixed-axis XYZ Euler degrees, as Neso's tools read it."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from halo.robotics.policies.chat_policy import TOOL_CALL_OPENERS, TOOL_CALL_PATTERNS, ToolCallSyntax, parse_tool_calls
from halo.robotics.policies.robot_tools import ROBOT_TOOLS, validate_tool_call

# Neso's robot tools, without the mobile base LIBERO's Panda does not have.
LIBERO_ROBOT_TOOLS = tuple(
    tool for tool in ROBOT_TOOLS if tool["function"]["name"] in {"move_by", "move_to", "set_gripper"}
)
# The prefix Neso-18K's transcripts name every robot tool with, which a model fine-tuned on them writes.
NESO_TOOL_PREFIX = "mcp__robot."
# The most tokens a command's span holds, its turn end included. The longest label a LIBERO-Object or LIBERO-Spatial
# demonstration can get, the top-drawer bowl's reach turning on all three axes, renders to 110 tokens under Neso-4B,
# whose tokenizer writes each digit as its own token, and 87 under Ministral 3.
LIBERO_TOOL_COMMAND_MAX_TOKENS = 112
# scipy's name for fixed-axis (extrinsic) X, then Y, then Z Euler angles, the form of eef_rotation_delta_deg.
_TURN_EULER_AXES = "xyz"


@dataclass(frozen=True)
class ToolCommand:
    """A reasoning sentence, not empty and without surrounding whitespace, then one call to a :data:`LIBERO_ROBOT_TOOLS`
    tool whose ``arguments`` are exactly what the tool declares (``validate_tool_call``). Raises on any other."""

    reasoning: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self):
        if not self.reasoning or self.reasoning != self.reasoning.strip():
            raise ValueError(
                f"ToolCommand reasoning {self.reasoning!r} is empty or starts or ends with whitespace; a command "
                "states its reasoning"
            )
        try:
            validate_tool_call(self.name, self.arguments, LIBERO_ROBOT_TOOLS)
        except ValueError as error:
            raise ValueError(f"ToolCommand {self.name!r} under LIBERO_ROBOT_TOOLS: {error}") from error

    def assistant_message(self) -> dict[str, Any]:
        """The command as the assistant turn a chat template renders: the reasoning as content, the call as its one
        ``tool_calls`` entry."""
        call = {"name": self.name, "arguments": dict(self.arguments)}
        return {"role": "assistant", "content": self.reasoning, "tool_calls": [{"type": "function", "function": call}]}


def resolve_tool_turn(command: ToolCommand) -> Rotation:
    """The world-frame turn ``command``'s ``eef_rotation_delta_deg`` names, as Neso's robot tools read it: fixed-axis
    XYZ Euler angles in degrees, composed before the entry orientation; no turn when the call names none."""
    return Rotation.from_euler(
        _TURN_EULER_AXES, command.arguments.get("eef_rotation_delta_deg", (0.0, 0.0, 0.0)), degrees=True
    )


def resolve_tool_turn_degrees(turn: Rotation) -> list[float]:
    """The ``eef_rotation_delta_deg`` naming the world-frame ``turn``: its fixed-axis XYZ Euler angles in degrees,
    which :func:`resolve_tool_turn` reads back."""
    return [float(value) for value in turn.as_euler(_TURN_EULER_AXES, degrees=True)]


def _chat_ids(
    processor: Any, messages: list[dict[str, Any]], *, generation_prompt: bool, chat_template_kwargs: Mapping[str, Any]
) -> list[int]:
    rendered = processor.apply_chat_template(
        messages,
        tools=list(LIBERO_ROBOT_TOOLS),
        add_generation_prompt=generation_prompt,
        tokenize=True,
        return_dict=True,
        **chat_template_kwargs,
    )
    return [int(i) for i in np.asarray(rendered["input_ids"]).reshape(-1)]


def render_tool_command_ids(
    processor: Any, command: ToolCommand, *, chat_template_kwargs: Mapping[str, Any]
) -> tuple[int, ...]:
    """The ids ``processor``'s chat template writes for ``command`` after its generation prompt, through the turn's end,
    the tokenizer's ``eos_token``: the span a policy samples. ``chat_template_kwargs`` are the family's
    (``VlmConditioningFamily.chat_template_kwargs``). Raises when the template does not extend its generation prompt
    or writes more than whitespace after the turn's end."""
    conversation = [{"role": "user", "content": [{"type": "text", "text": "Act."}]}]
    prompt = _chat_ids(processor, conversation, generation_prompt=True, chat_template_kwargs=chat_template_kwargs)
    full = _chat_ids(
        processor,
        [*conversation, command.assistant_message()],
        generation_prompt=False,
        chat_template_kwargs=chat_template_kwargs,
    )
    span = full[len(prompt) :]
    eos = processor.tokenizer.eos_token_id
    if full[: len(prompt)] != prompt or eos not in span:
        raise ValueError(
            f"the chat template does not write {command.name}'s turn after its generation prompt, ending at "
            f"{processor.tokenizer.eos_token!r}; render_tool_command_ids reads the span from that prefix"
        )
    end = span.index(eos) + 1
    if processor.tokenizer.decode(span[end:]).strip():
        raise ValueError(
            f"the chat template writes {processor.tokenizer.decode(span[end:])!r} after the turn's end "
            f"{processor.tokenizer.eos_token!r}"
        )
    return tuple(span[:end])


def find_tool_command(processor: Any, span_ids: Sequence[int], syntax: ToolCallSyntax) -> ToolCommand | None:
    """The command a sampled span writes in its family's tool-call ``syntax``, or None unless the span ends at its
    first turn end (the tokenizer's ``eos_token``) and holds reasoning, then one call to a :data:`LIBERO_ROBOT_TOOLS`
    tool with the arguments it declares, and nothing after the call. A name prefixed :data:`NESO_TOOL_PREFIX` calls
    the same tool."""
    ids = list(span_ids)
    eos = processor.tokenizer.eos_token_id
    if eos not in ids or ids.index(eos) != len(ids) - 1:
        return None
    text = processor.tokenizer.decode(ids[:-1], skip_special_tokens=False)
    start = text.find(TOOL_CALL_OPENERS[syntax])
    if start == -1:
        return None
    call = text[start:].rstrip()
    # The first call must end where the text does; a full match would let its lazy body run over a second call.
    match = TOOL_CALL_PATTERNS[syntax].match(call)
    if match is None or match.end() != len(call):
        return None
    try:
        (parsed,) = parse_tool_calls(call, syntax)
        arguments = parsed["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        name = parsed["name"].removeprefix(NESO_TOOL_PREFIX)
        return ToolCommand(reasoning=text[:start].strip(), name=name, arguments=arguments)
    except ValueError:
        return None
