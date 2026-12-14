"""Actions as robot tool calls a chat model makes, named after Neso's MCP robot tools (``move_by``, ``move_to``,
``set_gripper``) plus ``move_base`` for PandaOmron's mobile base and torso. Each call expands into 20 Hz actions in
RoboCasa's env order, no step past the controller's full-scale delta and a decision's calls within ``max_actions``.

Distances are metres and degrees in the robot base frame (+x forward, +y left, +z up), as Neso's tools define them."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from halo.robotics.policies.action_tokens import DecodedActions
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC

_SPEC = PANDA_OMRON_ACTION_SPEC
_POSITION = _SPEC.component("end_effector_position")
_ROTATION = _SPEC.component("end_effector_rotation")
_GRIPPER = _SPEC.component("gripper_close")
_BASE_TRANSLATION = _SPEC.component("base_translation")
_BASE_YAW = _SPEC.component("base_yaw")
_TORSO = _SPEC.component("torso")
_MODE = _SPEC.component("control_mode")
# robosuite's PandaGripper.format_action moves the finger command 0.2 per step, clipped to [-1, 1], so ten steps take
# it from open to closed.
_GRIPPER_STEPS = 10
_ARM_MODE, _BASE_MODE = -1.0, 1.0

ROBOT_TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "move_by",
            "description": "Move the end effector by a displacement in the robot base frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "eef_position_delta": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "eef_rotation_delta_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                },
                "required": ["eef_position_delta"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to",
            "description": "Move the end effector to a position in the robot base frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "eef_position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
                },
                "required": ["eef_position"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": "Open or close the gripper.",
            "parameters": {
                "type": "object",
                "properties": {"gripper": {"type": "string", "enum": ["open", "close"]}},
                "required": ["gripper"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_base",
            "description": (
                "Drive the mobile base: forward and left in metres, yaw in degrees counter-clockwise; raise the torso "
                "by torso_m metres (negative lowers it)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "forward_m": {"type": "number"},
                    "left_m": {"type": "number"},
                    "yaw_deg": {"type": "number"},
                    "torso_m": {"type": "number"},
                },
            },
        },
    },
)


@dataclass(frozen=True)
class RobotToolState:
    """What expanding a call needs from the episode: the end effector's position in the base frame (for
    ``move_to``) and the gripper command in force (every step repeats it)."""

    eef_position: tuple[float, float, float]
    gripper_command: float


def _blank(steps: int, gripper: float, mode: float) -> np.ndarray:
    chunk = np.zeros((steps, _SPEC.dim))
    chunk[:, _GRIPPER.start] = gripper
    chunk[:, _MODE.start] = mode
    return chunk


def _validate_number(value: Any, key: str) -> None:
    # JSON true would otherwise count as 1.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        raise ValueError(f"{key} must be a finite number, got an integer too large for a float") from None
    if not finite:
        raise ValueError(f"{key} must be a finite number, got {value!r}")


def validate_tool_call(name: Any, arguments: Any, tools: Sequence[Mapping[str, Any]] = ROBOT_TOOLS) -> dict[str, Any]:
    """``arguments`` of a call to tool ``name`` among ``tools``, unchanged. Raises on an unknown tool, arguments that
    are not an object, a key the tool does not declare (a misspelling would otherwise move nothing), a missing required
    key, a call naming no argument (a ``move_base`` with no motion) and a value off its declared type: an array is an
    end-effector vector of three finite numbers, a number is finite and no bool, a string is one of its enum."""
    parameters = next((tool["function"]["parameters"] for tool in tools if tool["function"]["name"] == name), None)
    if parameters is None:
        raise ValueError(f"unknown tool {name!r}")
    if not isinstance(arguments, dict):
        raise ValueError(f"arguments must be an object, got {arguments!r}")
    unknown = sorted(set(arguments) - set(parameters["properties"]))
    if unknown:
        raise ValueError(f"unknown arguments {unknown}; {name} takes {sorted(parameters['properties'])}")
    missing = sorted(set(parameters.get("required", ())) - set(arguments))
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    if not arguments:
        raise ValueError(f"names none of {sorted(parameters['properties'])}")
    for key, value in arguments.items():
        schema = parameters["properties"][key]
        if schema["type"] == "array":
            if not isinstance(value, list) or len(value) != 3:
                raise ValueError(f"{key} must be three finite numbers, got {value!r}")
            for item in value:
                _validate_number(item, key)
        elif schema["type"] == "number":
            _validate_number(value, key)
        elif value not in schema["enum"]:
            raise ValueError(f"{key} must be {' or '.join(repr(v) for v in schema['enum'])}, got {value!r}")
    return arguments


def _steps(full_scale_steps: float, budget: int) -> int:
    """The steps a motion of ``full_scale_steps`` full-scale deltas takes, at least one. Raises when they exceed
    ``budget``, compared before rounding so an enormous or overflowing request allocates nothing."""
    needed = full_scale_steps - 1e-9
    if budget < 1 or not needed <= budget:
        raise ValueError(f"needs {max(needed, 1.0):.4g} steps, above the {budget} left in this decision")
    return max(1, math.ceil(needed))


def _per_step(total: Any, steps: int, scale: float) -> Any:
    """``total`` spread over ``steps`` in units of ``scale``. The slack :func:`_steps` allows can put a step a billionth
    past full scale, which the simulator's bounds check refuses, so each step is clipped to [-1, 1]."""
    return np.clip(total / steps / scale, -1.0, 1.0)


def _arm_chunk(translation: np.ndarray, rotation_rad: np.ndarray, gripper: float, budget: int) -> np.ndarray:
    steps = _steps(
        max(
            float(np.abs(translation).max()) / _POSITION.scale,
            float(np.linalg.norm(rotation_rad)) / _ROTATION.scale,
        ),
        budget,
    )
    chunk = _blank(steps, gripper, _ARM_MODE)
    chunk[:, _POSITION.start : _POSITION.stop] = _per_step(translation, steps, _POSITION.scale)
    chunk[:, _ROTATION.start : _ROTATION.stop] = _per_step(rotation_rad, steps, _ROTATION.scale)
    return chunk


def _base_chunk(arguments: dict[str, Any], gripper: float, budget: int) -> np.ndarray:
    step_s = 1.0 / _SPEC.control_frequency_hz
    forward, left, torso = (float(arguments.get(key, 0.0)) for key in ("forward_m", "left_m", "torso_m"))
    yaw = math.radians(float(arguments.get("yaw_deg", 0.0)))
    per_step_translation, per_step_yaw = _BASE_TRANSLATION.scale * step_s, _BASE_YAW.scale * step_s
    steps = _steps(
        max(
            max(abs(forward), abs(left)) / per_step_translation,
            abs(yaw) / per_step_yaw,
            abs(torso) / _TORSO.scale,
        ),
        budget,
    )
    chunk = _blank(steps, gripper, _BASE_MODE)
    chunk[:, _BASE_TRANSLATION.start] = _per_step(forward, steps, per_step_translation)
    chunk[:, _BASE_TRANSLATION.start + 1] = _per_step(left, steps, per_step_translation)
    chunk[:, _BASE_YAW.start] = _per_step(yaw, steps, per_step_yaw)
    chunk[:, _TORSO.start] = _per_step(torso, steps, _TORSO.scale)
    return chunk


class RobotToolCodec:
    """Tool calls in, an action chunk out; :meth:`encode` turns a demonstrated chunk back into calls for SFT."""

    def __init__(self, *, max_actions: int = 64):
        self.max_actions = max_actions
        self.action_spec = _SPEC

    def decode(self, tool_calls: list[dict[str, Any]], state: RobotToolState) -> DecodedActions:
        """``tool_calls`` as ``[{"name": ..., "arguments": {...} or JSON text}]``, expanded in order. Any call the
        tools do not declare exactly (unknown tool or key, a value of the wrong type) makes the whole output invalid."""
        empty = np.zeros((0, _SPEC.dim))
        if not tool_calls:
            return DecodedActions(empty, "no tool call")
        gripper, position, chunks = state.gripper_command, np.asarray(state.eef_position, dtype=np.float64), []
        budget = self.max_actions
        for call in tool_calls:
            name, arguments = call.get("name"), call.get("arguments", {})
            try:
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                arguments = validate_tool_call(name, arguments)
                if name == "move_by":
                    translation = np.asarray(arguments["eef_position_delta"], dtype=np.float64)
                    rotation = np.asarray(arguments.get("eef_rotation_delta_deg", (0.0, 0.0, 0.0)), dtype=np.float64)
                    chunk = _arm_chunk(translation, np.radians(rotation), gripper, budget)
                    position = position + translation
                elif name == "move_to":
                    target = np.asarray(arguments["eef_position"], dtype=np.float64)
                    chunk = _arm_chunk(target - position, np.zeros(3), gripper, budget)
                    position = target
                elif name == "set_gripper":
                    gripper = 1.0 if arguments["gripper"] == "close" else -1.0
                    chunk = _blank(_steps(_GRIPPER_STEPS, budget), gripper, _ARM_MODE)
                else:
                    chunk = _base_chunk(arguments, gripper, budget)
            except ValueError as error:
                return DecodedActions(empty, f"{name}: {error}")
            chunks.append(chunk)
            budget -= len(chunk)
        return DecodedActions(np.concatenate(chunks), None)

    def encode(self, actions: np.ndarray, gripper_before: float) -> list[dict[str, Any]]:
        """The calls that reproduce a demonstrated chunk's net motion: base and torso motion, then arm motion, then a
        gripper change if the chunk ends with another command than ``gripper_before``. Each part's motion sums over
        every step, as robosuite's composite controller drives every part on every step (the mode only sets how the
        arm goal updates). Per-step timing is not kept. Raises when the calls would expand past ``max_actions``, so
        every target this writes is one :meth:`decode` accepts."""
        chunk = np.atleast_2d(np.asarray(actions, dtype=np.float64))
        step_s = 1.0 / _SPEC.control_frequency_hz
        total = chunk.sum(axis=0)
        calls: list[dict[str, Any]] = []
        base = {
            "forward_m": round(float(total[_BASE_TRANSLATION.start] * _BASE_TRANSLATION.scale * step_s), 4),
            "left_m": round(float(total[_BASE_TRANSLATION.start + 1] * _BASE_TRANSLATION.scale * step_s), 4),
            "yaw_deg": round(math.degrees(total[_BASE_YAW.start] * _BASE_YAW.scale * step_s), 2),
        }
        torso = round(float(total[_TORSO.start] * _TORSO.scale), 4)
        if torso:
            base["torso_m"] = torso
        if (chunk[:, _MODE.start] > 0).any() or any(base.values()):
            calls.append({"name": "move_base", "arguments": base})
        translation = total[_POSITION.start : _POSITION.stop] * _POSITION.scale
        rotation = np.degrees(total[_ROTATION.start : _ROTATION.stop] * _ROTATION.scale)
        if np.abs(translation).max() > 1e-4 or np.abs(rotation).max() > 0.05:
            arguments: dict[str, Any] = {"eef_position_delta": [round(float(v), 4) for v in translation]}
            if np.abs(rotation).max() > 0.05:
                arguments["eef_rotation_delta_deg"] = [round(float(v), 2) for v in rotation]
            calls.append({"name": "move_by", "arguments": arguments})
        final_gripper = 1.0 if chunk[-1, _GRIPPER.start] > 0 else -1.0
        if final_gripper != (1.0 if gripper_before > 0 else -1.0):
            calls.append({"name": "set_gripper", "arguments": {"gripper": "close" if final_gripper > 0 else "open"}})
        if calls:
            # encode writes no move_to, so the expansion never reads the end effector's position.
            expanded = self.decode(calls, RobotToolState((0.0, 0.0, 0.0), gripper_before))
            if expanded.error is not None:
                raise ValueError(
                    f"{len(chunk)} demonstrated steps encode as calls past the {self.max_actions}-step decision "
                    f"budget ({expanded.error}); encode fewer steps at a time"
                )
        return calls
