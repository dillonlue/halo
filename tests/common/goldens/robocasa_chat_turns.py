"""RoboCasa chat turns golden: what ``RoboCasaChatEnvironment`` shows the engine and runs, for action tokens and for
robot tool calls (written in the text and returned by a server's parser), against a deterministic in-process
simulator. Each turn's request (frames by pixel digest), the actions each answer ran, the decisions' digests, the
termination, the grade and the rollout record's provenance."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from halo.robotics.policies.action_tokens import ActionTokenCodec
from halo.robotics.rl.chat_environment import RoboCasaChatEnvironment, cohort_prompt_rows
from halo.robotics.robocasa import (
    PANDA_OMRON_ACTION_SPEC,
    ROBOCASA_ACTION_PARTS,
    ROBOCASA_STATE_KEYS,
    ROBOCASA_STATE_LAYOUT,
)
from halo.robotics.schema import RobotObservation
from halo.robotics.simulation.backend import SimulatorActionSpace
from halo.robotics.simulation.client import SimulatorSession, SimulatorStep, StepBatch
from tests.common.goldens import regen_main
from tests.common.simulator_servers import ROBOCASA_FAKE_IDENTITY, build_fake_cohort

GOLDEN_PATH = Path(__file__).with_suffix(".json")
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")
SIDE = 4


class _EchoSimulator:
    """Runs every chunk as sent and never ends, each step showing frames and state drawn from its index."""

    def __init__(self, images):
        self.images = images
        self.steps = 0

    def observation(self, step: int) -> RobotObservation:
        rng = np.random.default_rng(step)
        return RobotObservation(
            step_index=step,
            images=tuple(self.images.put(rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8), c) for c in CAMERAS),
            state={key: tuple(rng.normal(size=size).tolist()) for key, size in ROBOCASA_STATE_LAYOUT},
            instruction="close the fridge",
        )

    async def open_session(self, spec):
        space = PANDA_OMRON_ACTION_SPEC
        action_space = SimulatorActionSpace(
            space.dim, space.low, space.high, ROBOCASA_ACTION_PARTS, space.control_frequency_hz
        )
        return self, SimulatorSession("s", spec, self.observation(0), {"layout_id": 11}, "0" * 64, action_space)

    async def step(self, session, actions, *, request_id, policy_version):
        start = self.steps
        self.steps += len(actions)
        steps = tuple(
            SimulatorStep(start + i, tuple(map(float, row)), False, 0.0, self.observation(start + i + 1))
            for i, row in enumerate(actions)
        )
        return StepBatch(request_id, policy_version, steps, False, None)

    async def close(self, session_id):
        pass


def _readable(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with each ``image_url`` data URI as the sha256 of its decoded pixels."""
    shown = []
    for message in messages:
        if isinstance(message["content"], list):
            parts = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    png = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    pixels = np.asarray(Image.open(io.BytesIO(png)))
                    part = {"type": "image_url", "pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
                parts.append(part)
            message = {**message, "content": parts}
        shown.append(message)
    return shown


def _answers(action_format: str) -> list[tuple[str, dict[str, Any]]]:
    """Two answers that run, then one that decodes to nothing."""
    if action_format == "action_tokens":
        chunk = np.zeros((2, PANDA_OMRON_ACTION_SPEC.dim))
        chunk[:, 0], chunk[:, 6], chunk[:, -1] = 0.4, 1.0, -1.0
        tokens = ActionTokenCodec(PANDA_OMRON_ACTION_SPEC, max_actions=8).encode(chunk)
        return [(tokens, {}), (tokens, {}), ("no actions here", {})]
    written = (
        "<tool_call>\n<function=move_by>\n<parameter=eef_position_delta>\n[0.02, -0.01, 0.0]\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = {"type": "function", "function": {"name": "set_gripper", "arguments": '{"gripper": "close"}'}}
    return [(written, {}), ("", {"tool_calls": [parsed]}), ("nothing to call", {})]


def _episode(action_format: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as root:
        env = RoboCasaChatEnvironment(
            simulator_endpoints=["http://unused"],
            image_store=str(Path(root) / "images"),
            simulator_identity=ROBOCASA_FAKE_IDENTITY,
            action_format=action_format,
            cameras=CAMERAS,
            state_keys=ROBOCASA_STATE_KEYS,
            actions_per_decision=2,
            executed_steps=2,
            max_turns=10,
            shaping_weights={"valid_outputs": 0.5},
        )
        env._open_session = _EchoSimulator(env.policy.images).open_session
        (row,) = cohort_prompt_rows(build_fake_cohort((5,), cameras=CAMERAS, side=SIDE))
        context = {key: value for key, value in row.items() if key != "prompt"}

        async def play():
            (episode_id,), (step,) = await env.reset_async(["CloseFridge"], [context])
            turns = [_readable(step.observation)]
            for answer, turn_context in _answers(action_format):
                (step,) = await env.step_async([episode_id], [answer], [turn_context])
                if step.done:
                    break
                turns.append(_readable(step.observation))
            record = env._robot_trajectory(env._live[episode_id])
            return turns, record, step.trajectory

        try:
            turns, record, trajectory = asyncio.run(play())
        finally:
            env.close()
    return {
        "turns": turns,
        "decisions": [
            {
                "step_index": decision.step_index,
                "executed_steps": decision.executed_steps,
                "conditioning_digest": decision.conditioning_digest,
                "valid": decision.output.valid,
                "error": decision.output.error,
                "action_chunk": [list(row) for row in decision.output.action_chunk],
            }
            for decision in record.decisions
        ],
        "executed_actions": [list(transition.executed_action) for transition in record.transitions],
        "termination": record.termination.reason,
        "success": record.success,
        "total_reward": trajectory.total_reward,
        "provenance": {key: value for key, value in record.provenance.items() if key != "simulator"},
    }


def render() -> str:
    golden = {action_format: _episode(action_format) for action_format in ("action_tokens", "robot_tools")}
    return json.dumps(golden, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    regen_main(GOLDEN_PATH, render)
