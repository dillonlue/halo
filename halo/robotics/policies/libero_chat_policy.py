"""A chat VLM acting on native LIBERO in the transcript form of Neso-18K: the task as a user turn, then the robot tool
call last made (``mcp__robot.``-named, its reasoning before it) and the tool's result, the end-effector state as JSON
followed by the main and wrist frames. The first decision is shown Neso's opening ``mcp__robot.init`` call and its
result. The answer is one reasoning-and-call span, which :class:`ToolCommandExecution` runs closed loop."""

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore, canonical_json
from halo.robotics.libero import (
    LIBERO_ACTION_SPEC,
    LIBERO_SCENE_CAMERA,
    LIBERO_WRIST_CAMERA,
    read_end_effector_pose,
    read_gripper_gap,
)
from halo.robotics.policies.chat_policy import ToolCallSyntax, engine_messages, with_images
from halo.robotics.policies.libero_tool_commands import (
    NESO_TOOL_PREFIX,
    ToolCommand,
    find_tool_command,
    resolve_tool_turn_degrees,
)
from halo.robotics.policies.libero_tool_policy import LiberoToolCommandPolicy
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision
from halo.robotics.schema import ImageRef, RobotObservation

# Names this transcript form in every rollout's embodiment record; bumped when a decision is written otherwise.
LIBERO_CHAT_TRANSCRIPT = "neso-tool-transcript/1"
# Neso's camera names, each with the LIBERO camera it shows, in the order a result shows them.
LIBERO_CHAT_CAMERAS = (("main", LIBERO_SCENE_CAMERA), ("wrist", LIBERO_WRIST_CAMERA))
LIBERO_CHAT_SYSTEM_PROMPT = (
    "You control a Franka Panda arm on a tabletop in a robot simulator through the MCP server `robot`: "
    "mcp__robot.move_by moves the end effector by a position delta in metres (and optionally turns it by "
    "eef_rotation_delta_deg), and mcp__robot.set_gripper opens or closes the gripper. Think about what the cameras "
    "show, then call one tool. Each result reports the state and shows the main and wrist cameras."
)
# The first of Neso-18K's task wordings.
_TASK_TEMPLATE = (
    "You are assigned this robot task:\n{instruction}\n\nUse the tools provided by the configured MCP server `robot` "
    "to access and control the robot and complete this task."
)
# What Neso's init result states about the robot, as JSON text. LIBERO records no robot base position, so positions
# here are the world frame's, whose axes are an unrotated base's, and move_to, which names a base-frame position, is
# refused.
_ENVIRONMENT_INFO = json.dumps(
    {
        "robot_type": "single_franka",
        "images": {
            "main": "Fixed external agentview camera looking across the tabletop workspace toward the robot.",
            "wrist": "Eye-in-hand camera mounted on the robot wrist, moving with the gripper and viewing its workspace.",
        },
        "position_unit": "m",
        "rotation_unit": "deg",
        "gripper_max_opening_m": 0.08,
        "coordinate_system": {
            "handedness": "right",
            "positive_rotation": "right_hand_rule",
            "definition": (
                "EEF positions are in the simulator's world frame, whose axes are the robot base's: +X points directly in "
                "front of the robot arm, toward the workspace; +Y points left when facing +X, and +Z points upward. "
                "Positions are in metres; the origin is not the robot base, so move_to is unavailable: command "
                "displacements with move_by."
            ),
            "rotation_definition": (
                "[rx,ry,rz] are Euler degrees about fixed reference-frame axes, applied X then Y then Z "
                "(R=Rz(rz)*Ry(ry)*Rx(rx)). move_by.eef_rotation_delta_deg supplies a relative rotation: "
                "R_target=R_delta*R_current."
            ),
            "action": {"position_order": ["x", "y", "z"], "rotation_order": ["rx", "ry", "rz"]},
        },
    }
)
# Decimals of every state value a result writes, as Neso's do.
_STATE_DECIMALS = 5
_INIT_CALL_ID = "init00000"
_PERIOD_S = 1.0 / LIBERO_ACTION_SPEC.control_frequency_hz


def _call_id(decision_index: int) -> str:
    """Nine alphanumeric characters, the form every Mistral template accepts."""
    return f"call{decision_index:05d}"


def tool_call_message(command: ToolCommand, decision_index: int) -> dict[str, Any]:
    """The assistant turn of decision ``decision_index``'s command as Neso's transcripts hold it: the reasoning as
    content and one ``mcp__robot.``-named call whose arguments are JSON text, the form a chat request carries."""
    call = {"name": NESO_TOOL_PREFIX + command.name, "arguments": json.dumps(dict(command.arguments))}
    return {
        "role": "assistant",
        "content": command.reasoning,
        "tool_calls": [{"id": _call_id(decision_index), "type": "function", "function": call}],
    }


def init_call_message() -> dict[str, Any]:
    """Neso's opening ``mcp__robot.init`` call, which every first decision is shown as already made."""
    call = {"name": f"{NESO_TOOL_PREFIX}init", "arguments": "{}"}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": _INIT_CALL_ID, "type": "function", "function": call}],
    }


def _state_json(observation: RobotObservation) -> dict[str, Any]:
    pose = read_end_effector_pose(observation.state)
    return {
        "eef_position": [round(float(v), _STATE_DECIMALS) for v in pose.position],
        "eef_rotation_deg": [round(v, _STATE_DECIMALS) for v in resolve_tool_turn_degrees(pose.rotation)],
        "gripper": round(read_gripper_gap(observation.state), _STATE_DECIMALS),
    }


def tool_result_message(
    observation: RobotObservation, *, call_id: str, name: str, steps: int, opening: bool
) -> tuple[dict[str, Any], list[ImageRef]]:
    """The tool's result for a call that ran ``steps`` steps and left the robot at ``observation``, frames as image
    placeholders, and the frames in order: Neso's ``Wall time`` line (the steps at LIBERO's 20 Hz), the JSON output and
    the main and wrist frames. ``opening`` makes it the init's result, which states the environment first. An episode
    is only decided on while it has not succeeded, so ``task_success`` is false."""
    frames = [observation.image(camera) for _, camera in LIBERO_CHAT_CAMERAS]
    shape = {
        role: {"mimeType": "image/png", "width": ref.width, "height": ref.height}
        for (role, _), ref in zip(LIBERO_CHAT_CAMERAS, frames, strict=True)
    }
    output = {"environment_info": json.loads(_ENVIRONMENT_INFO)} if opening else {"task_success": False}
    output["observation"] = {"state": _state_json(observation), "images": shape}
    text = f"Wall time: {steps * _PERIOD_S:.4f} seconds\nOutput:\n{json.dumps(output)}\n"
    content = [{"type": "text", "text": text}, {"type": "image"}, {"type": "text", "text": "\n"}, {"type": "image"}]
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}, frames


def verify_tool_result_images(processor: Any) -> None:
    """Raises unless ``processor``'s chat template writes its image placeholder for an image in a tool result, where
    every turn shows the frames: a template that writes the result as text would show the engine no frame."""
    probe = [
        {"role": "user", "content": "Act."},
        init_call_message(),
        {"role": "tool", "tool_call_id": _INIT_CALL_ID, "content": [{"type": "image"}]},
    ]
    if processor.image_token not in processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=True):
        raise ValueError(
            f"{type(processor).__name__}'s chat template writes no {processor.image_token} for an image in a tool "
            "result, where a LIBERO chat turn shows its frames as Neso-18K's transcripts do. Train a checkpoint "
            "whose template renders tool-result images (a Ministral 3 fine-tuned on Neso-18K ships one)"
        )


class LiberoChatPolicy(LiberoToolCommandPolicy):
    """A chat VLM on native LIBERO whose decisions are Neso transcript turns: the system turn, the task, the last call
    (the init before the first decision) and its result. ``processor`` renders each decision's prompt ids and reads
    each sampled span back; the span's command runs as :class:`LiberoToolCommandPolicy` runs it. A decision after the
    first needs its context's ``decision_observations``, from which the last call's steps are counted. Raises for a
    processor whose template shows no image in a tool result (:func:`verify_tool_result_images`)."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        processor: Any,
        syntax: ToolCallSyntax,
        *,
        chunk_steps: int,
        max_command_steps: int,
    ):
        adapter = {
            "adapter": "native_libero_chat",
            "transcript": LIBERO_CHAT_TRANSCRIPT,
            "cameras": [list(pair) for pair in LIBERO_CHAT_CAMERAS],
            "frame_orientation": "none",
        }
        verify_tool_result_images(processor)
        super().__init__(
            policy_id,
            images,
            processor,
            syntax,
            embodiment_adapter=adapter,
            chunk_steps=chunk_steps,
            max_command_steps=max_command_steps,
        )

    def call_message(self, span_ids: Sequence[int], decision_index: int) -> dict[str, Any]:
        """The assistant turn :func:`tool_call_message` writes for the command decision ``decision_index``'s span
        wrote. Raises for a span that wrote none, which no result follows."""
        command = find_tool_command(self.processor, span_ids, self.syntax)
        if command is None:
            raise ValueError(
                f"decision {decision_index}'s span writes no LIBERO tool command, so no result follows it to show"
            )
        return tool_call_message(command, decision_index)

    def last_call_message(self, spans: Sequence[Sequence[int]]) -> dict[str, Any]:
        """The call a decision shows after the earlier decisions' ``spans``: the last span's (:meth:`call_message`), or
        Neso's opening init before any."""
        return self.call_message(spans[-1], len(spans) - 1) if spans else init_call_message()

    def decision_messages(self, context: DecisionContext) -> tuple[list[dict[str, Any]], list[ImageRef]]:
        """The decision's system, task, call and result turns, frames as image placeholders, and the frames in order."""
        current = context.observations[-1]
        call = self.last_call_message([output.token_ids or () for output in context.previous_outputs])
        steps = current.step_index - context.decision_observations[-1].step_index if context.previous_outputs else 0
        (identity,) = call["tool_calls"]
        result, frames = tool_result_message(
            current,
            call_id=identity["id"],
            name=identity["function"]["name"],
            steps=steps,
            opening=not context.previous_outputs,
        )
        task = {"role": "user", "content": _TASK_TEMPLATE.format(instruction=context.instruction)}
        return [{"role": "system", "content": LIBERO_CHAT_SYSTEM_PROMPT}, task, call, result], frames

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        messages, frames = self.decision_messages(context)
        digest = hashlib.sha256(
            canonical_json({"policy": self.policy_id, "messages": messages, "frames": [ref.digest for ref in frames]})
        ).hexdigest()
        rendered = self.processor.apply_chat_template(
            with_images(messages, frames, self.images), add_generation_prompt=True, tokenize=True, return_dict=True
        )
        return PreparedDecision(
            digest=digest,
            payload={"messages": engine_messages(messages, frames, self.images)},
            prompt_token_ids=tuple(int(i) for i in np.asarray(rendered["input_ids"]).reshape(-1)),
        )
