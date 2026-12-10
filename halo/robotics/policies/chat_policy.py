"""Qwen3.5 and Ministral 3 as robot policies: one decision is one chat turn, rendered by the model's own processor and
chat template, answered with action tokens or robot tool calls. SFT rows and rollout prompts come from the same
:func:`decision_messages`, so a policy trains on exactly the conditioning it acts on."""

import base64
import hashlib
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, get_args

import numpy as np
from PIL import Image

from halo.robotics.artifacts import ImageStore, canonical_json
from halo.robotics.policies.action_tokens import ActionTokenCodec, DecodedActions
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.policies.robot_tools import ROBOT_TOOLS, RobotToolCodec, RobotToolState
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.schema import ImageRef, PolicyOutput, RobotTrajectory

ActionFormat = Literal["action_tokens", "robot_tools"]
ToolCallSyntax = Literal["qwen_xml", "mistral"]
# The model types that act as chat policies, as their composite config names them.
ChatFamily = Literal["qwen3_5", "mistral3"]
# How a decision's text parts are written: 1, each its own content part, which Qwen3.5's template joins with no
# separator ("...the fridge doors.robot0_agentview_left at step 40:"); 2, each on a line of its own.
ChatPromptVersion = Literal[1, 2]

_SYSTEM_PROMPTS: dict[ActionFormat, str] = {
    "action_tokens": (
        "You control a mobile manipulator in a kitchen at 20 Hz. Answer with the next actions only: "
        "<actions>, then one line per action with 12 integers from 0 to {top} (end-effector position x y z, "
        "rotation x y z, gripper, base forward left yaw, torso, mode), then </actions>. Gripper above the middle "
        "closes; mode above the middle drives the base."
    ),
    "robot_tools": (
        "You control a mobile manipulator in a kitchen. Use the robot tools to complete the task. Distances are metres "
        "and degrees in the robot base frame: +x forward, +y left, +z up."
    ),
}
TOOL_CALL_SYNTAXES: Mapping[ChatFamily, ToolCallSyntax] = MappingProxyType(
    {"qwen3_5": "qwen_xml", "mistral3": "mistral"}
)
# The text each syntax opens a call with.
TOOL_CALL_OPENERS: Mapping[ToolCallSyntax, str] = MappingProxyType(
    {"qwen_xml": "<tool_call>", "mistral": "[TOOL_CALLS]"}
)
# One call of each syntax, its name and its arguments as groups: Qwen3.5's XML,
# <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>, and Ministral 3's
# [TOOL_CALLS]NAME[ARGS]{json}, followed by another call or the end.
TOOL_CALL_PATTERNS: Mapping[ToolCallSyntax, re.Pattern[str]] = MappingProxyType(
    {
        "qwen_xml": re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S),
        "mistral": re.compile(
            r"\[TOOL_CALLS\]\s*([A-Za-z_][\w.]*)\s*\[ARGS\]\s*(\{.*?\})(?=\s*\[TOOL_CALLS\]|\s*$|</s>)", re.S
        ),
    }
)
_QWEN_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)
# The state vector robot tool calls expand from, whether or not the prompt shows it.
_EEF_POSITION_KEY = "robot0_base_to_eef_pos"


@dataclass(frozen=True)
class ChatPromptFormat:
    """How a decision is written as a chat turn. ``history`` earlier observations are shown before the current one;
    state vectors are written with ``state_decimals`` decimals, so the text is a fixed function of the record.
    ``prompt_version`` (:data:`ChatPromptVersion`) is how its text parts are separated; a policy records it with every
    rollout, and a run rescoring a rollout renders the version it recorded."""

    action_format: ActionFormat
    cameras: tuple[str, ...]
    state_keys: tuple[str, ...]
    actions_per_decision: int = 8
    history: int = 0
    state_decimals: int = 4
    bins: int = 256
    system_prompt: str | None = None
    prompt_version: ChatPromptVersion = 2

    def __post_init__(self):
        if self.action_format not in get_args(ActionFormat):
            raise ValueError(f"action_format {self.action_format!r} is not one of {list(get_args(ActionFormat))}")
        if self.prompt_version not in get_args(ChatPromptVersion):
            raise ValueError(
                f"prompt_version {self.prompt_version!r} is not one of {list(get_args(ChatPromptVersion))}"
            )

    def system_text(self) -> str:
        if self.system_prompt is not None:
            return self.system_prompt
        return _SYSTEM_PROMPTS[self.action_format].format(top=self.bins - 1)


def chat_content_parts(items: list[str | ImageRef], prompt_version: ChatPromptVersion) -> list[dict[str, Any]]:
    """``items`` as a user turn's content parts, each frame an ``{"type": "image"}`` placeholder. Version 1 makes each
    text its own part. Version 2 starts each text on a line of its own and merges adjacent texts into one part, so no
    chat template's way of joining text parts changes the prompt."""
    parts: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, ImageRef):
            parts.append({"type": "image"})
        elif prompt_version == 1:
            parts.append({"type": "text", "text": item})
        elif parts and parts[-1]["type"] == "text":
            parts[-1]["text"] += f"\n{item}"
        else:
            parts.append({"type": "text", "text": f"\n{item}" if parts else item})
    return parts


def decision_messages(
    context: DecisionContext, prompt: ChatPromptFormat
) -> tuple[list[dict[str, Any]], list[ImageRef]]:
    """The system and user turns of one decision, images as ``{"type": "image"}`` placeholders, and the frames that
    fill them in order: the task, each camera's label and frame, the state and the latest feedback, written as
    ``prompt.prompt_version`` separates them."""
    items: list[str | ImageRef] = [f"Task: {context.instruction}"]
    for observation in context.observations[-(prompt.history + 1) :]:
        for camera in prompt.cameras:
            items += [f"{camera} at step {observation.step_index}:", observation.image(camera)]
        state = "; ".join(
            f"{key}=[{', '.join(f'{v:.{prompt.state_decimals}f}' for v in observation.state[key])}]"
            for key in prompt.state_keys
        )
        items.append(f"State at step {observation.step_index}: {state}")
    if context.feedback:
        items.append(f"Feedback: {context.feedback[-1].text}")
    content = chat_content_parts(items, prompt.prompt_version)
    frames = [item for item in items if isinstance(item, ImageRef)]
    return [{"role": "system", "content": prompt.system_text()}, {"role": "user", "content": content}], frames


def with_images(messages: list[dict[str, Any]], frames: list[ImageRef], images: ImageStore) -> list[dict[str, Any]]:
    """``messages`` with each placeholder holding its decoded frame, the form a processor's chat template renders."""
    pending = iter(frames)
    filled = []
    for message in messages:
        if isinstance(message["content"], list):
            parts = [
                {"type": "image", "image": Image.fromarray(images.get(next(pending)))}
                if part["type"] == "image"
                else part
                for part in message["content"]
            ]
            message = {**message, "content": parts}
        filled.append(message)
    if next(pending, None) is not None:
        raise ValueError("more frames than image placeholders")
    return filled


def engine_messages(
    messages: list[dict[str, Any]], frames: list[ImageRef], images: ImageStore
) -> list[dict[str, Any]]:
    """``messages`` with each placeholder as an OpenAI ``image_url`` data URI, the form a vLLM chat request takes."""
    pending = iter(frames)
    converted = []
    for message in messages:
        if isinstance(message["content"], list):
            parts = []
            for part in message["content"]:
                if part["type"] == "image":
                    buffer = io.BytesIO()
                    Image.fromarray(images.get(next(pending))).save(buffer, format="PNG")
                    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    parts.append(part)
            message = {**message, "content": parts}
        converted.append(message)
    return converted


def _qwen_arguments(body: str) -> dict[str, Any]:
    """The parameters of one Qwen call; raises on text outside a complete ``<parameter=KEY>VALUE</parameter>``, such as
    an unterminated parameter, and on a key given twice."""
    arguments: dict[str, Any] = {}
    end = 0
    for match in _QWEN_PARAMETER.finditer(body):
        if body[end : match.start()].strip():
            raise ValueError(f"text outside a complete <parameter>: {body[end : match.start()][:80]!r}")
        key, value = match.groups()
        if key in arguments:
            raise ValueError(f"parameter {key} is given twice")
        try:
            arguments[key] = json.loads(value)
        except json.JSONDecodeError:
            arguments[key] = value
        end = match.end()
    if body[end:].strip():
        raise ValueError(f"text outside a complete <parameter>: {body[end:][:80]!r}")
    return arguments


def parse_tool_calls(text: str, syntax: ToolCallSyntax) -> list[dict[str, Any]]:
    """The tool calls a completion wrote in its model's own syntax, as ``[{"name", "arguments"}]``; arguments that
    are not JSON stay strings, and the codec refuses them. Raises when a call opener does not begin a complete call,
    as an answer cut off mid-call leaves it, so a truncated answer runs none of its calls."""
    opener, pattern = TOOL_CALL_OPENERS[syntax], TOOL_CALL_PATTERNS[syntax]
    calls = []
    start = text.find(opener)
    while start != -1:
        match = pattern.match(text, start)
        if match is None:
            raise ValueError(f"the tool call at character {start} is cut off or malformed: {text[start:][:80]!r}")
        name, arguments = match.groups()
        calls.append({"name": name, "arguments": _qwen_arguments(arguments) if syntax == "qwen_xml" else arguments})
        start = text.find(opener, match.end())
    return calls


def assistant_message(actions: np.ndarray, prompt: ChatPromptFormat, *, gripper_before: float) -> dict[str, Any]:
    """The assistant turn that answers a decision with ``actions``: the SFT target for a demonstrated chunk."""
    if prompt.action_format == "action_tokens":
        codec = ActionTokenCodec(PANDA_OMRON_ACTION_SPEC, bins=prompt.bins, max_actions=prompt.actions_per_decision)
        return {"role": "assistant", "content": codec.encode(actions)}
    calls = RobotToolCodec().encode(actions, gripper_before)
    if not calls:
        # A chunk with no net motion and no gripper change still answers: hold the gripper as it is.
        calls = [{"name": "set_gripper", "arguments": {"gripper": "close" if gripper_before > 0 else "open"}}]
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": call} for call in calls],
    }


class ChatPolicy(RobotPolicyBase):
    """A chat VLM acting through :class:`ChatPromptFormat`. ``processor`` (the model's own, at the pinned revision)
    renders the prompt ids; without one the digest still pins the messages and frames, and the ids come from the
    engine. Its ``embodiment_adapter`` records ``prompt_version`` from version 2 on; version 1 records none, as every
    rollout recorded before versions were does."""

    # decision_messages writes the latest feedback event into the user turn.
    feedback_shown = 1
    action_spec = PANDA_OMRON_ACTION_SPEC

    def __init__(
        self,
        policy_id: str,
        prompt: ChatPromptFormat,
        images: ImageStore,
        *,
        tool_call_syntax: ToolCallSyntax = "qwen_xml",
        processor: Any = None,
    ):
        if tool_call_syntax not in get_args(ToolCallSyntax):
            raise ValueError(f"tool_call_syntax {tool_call_syntax!r} is not one of {list(get_args(ToolCallSyntax))}")
        self.policy_id = policy_id
        self.prompt = prompt
        self.images = images
        self.tool_call_syntax = tool_call_syntax
        self.processor = processor
        self.embodiment_adapter = None if prompt.prompt_version == 1 else {"prompt_version": prompt.prompt_version}
        self._tokens = ActionTokenCodec(self.action_spec, bins=prompt.bins, max_actions=prompt.actions_per_decision)
        self._tools = RobotToolCodec()

    @property
    def tools(self) -> tuple[dict[str, Any], ...] | None:
        return ROBOT_TOOLS if self.prompt.action_format == "robot_tools" else None

    @property
    def observed_state_keys(self) -> tuple[str, ...]:
        """The state vectors :meth:`prepare` reads off an observation: the prompt's, and under robot tools the end
        effector's position the calls expand from."""
        tools = self.prompt.action_format == "robot_tools"
        keys = self.prompt.state_keys + ((_EEF_POSITION_KEY,) if tools else ())
        return tuple(dict.fromkeys(keys))

    def render_prompt_ids(self, messages: list[dict[str, Any]], frames: list[ImageRef]) -> list[int]:
        rendered = self.processor.apply_chat_template(
            with_images(messages, frames, self.images),
            tools=list(self.tools) if self.tools else None,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            enable_thinking=False,
        )
        return [int(i) for i in np.asarray(rendered["input_ids"]).reshape(-1)]

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        messages, frames = decision_messages(context, self.prompt)
        current = context.observations[-1]
        tool_state = None
        if self.prompt.action_format == "robot_tools":
            if context.previous_outputs and context.previous_action is None:
                raise ValueError(
                    "ChatPolicy expands robot tool calls under the gripper command in force: give the context the "
                    "action executed before this decision as previous_action"
                )
            previous = context.previous_action
            gripper = previous[self.action_spec.component("gripper_close").start] if previous is not None else -1.0
            tool_state = {"eef_position": list(current.state[_EEF_POSITION_KEY]), "gripper_command": gripper}
        digest = hashlib.sha256(
            canonical_json(
                {
                    "policy": self.policy_id,
                    "messages": messages,
                    "frames": [ref.digest for ref in frames],
                    "tools": self.tools,
                }
            )
        ).hexdigest()
        prompt_ids = tuple(self.render_prompt_ids(messages, frames)) if self.processor is not None else None
        payload = {
            "messages": engine_messages(messages, frames, self.images),
            "tools": list(self.tools) if self.tools else None,
            "tool_state": tool_state,
        }
        return PreparedDecision(digest=digest, payload=payload, prompt_token_ids=prompt_ids)

    def verify_recording(self, trajectory: RobotTrajectory) -> None:
        """Raises when ``trajectory`` was recorded under another prompt version than this policy renders; a rollout
        whose embodiment adapter records none was rendered by version 1."""
        recorded = (trajectory.provenance or {}).get("embodiment_adapter")
        version = 1 if recorded is None else recorded.get("prompt_version")
        if version != self.prompt.prompt_version:
            raise ValueError(
                f"{trajectory.trajectory_id} was recorded under chat prompt version {version}, and this policy renders "
                f"version {self.prompt.prompt_version}, so its decisions would rebuild to other prompts than the policy "
                f"was shown. Score it with ChatPromptFormat(prompt_version={version}), the scripts' --prompt-version"
            )

    def decode(
        self, prepared: PreparedDecision, text: str, tool_calls: list[dict[str, Any]] | None = None
    ) -> DecodedActions:
        """``tool_calls`` are the calls a server's tool parser returned, as ``[{"name", "arguments"}]``, read in place
        of the calls written in ``text``."""
        if self.prompt.action_format == "action_tokens":
            return self._tokens.decode(text)
        state = prepared.payload["tool_state"]
        try:
            calls = tool_calls or parse_tool_calls(text, self.tool_call_syntax)
        except ValueError as error:
            return DecodedActions(np.zeros((0, self.action_spec.dim)), str(error))
        return self._tools.decode(calls, RobotToolState(tuple(state["eef_position"]), state["gripper_command"]))

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw`` holds the completion ``text`` and, when captured, its ``token_ids`` and ``token_logprobs`` and the
        ``tool_calls`` a server's parser returned."""
        decoded = self.decode(prepared, raw["text"], raw.get("tool_calls"))
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in decoded.actions),
            sampling=sampling,
            valid=decoded.error is None,
            error=decoded.error,
            text=raw["text"],
            token_ids=tuple(raw["token_ids"]) if raw.get("token_ids") is not None else None,
            token_logprobs=tuple(raw["token_logprobs"]) if raw.get("token_logprobs") is not None else None,
        )
