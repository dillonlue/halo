"""A demonstration becomes one SFT row per decision whose prompt is what the policy sees at that step, whose frames are
the stored pixels after their digest check and whose target decodes back to the demonstrated chunk; rollouts are not
SFT targets."""

import dataclasses
import json
import math

import numpy as np
import pytest
from PIL import Image

from halo.robotics.artifacts import ImageStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.policies.action_tokens import ActionTokenCodec
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat, decision_messages
from halo.robotics.policies.chat_training_rows import chat_training_rows
from halo.robotics.policies.demonstrated_decisions import demonstrated_decisions
from halo.robotics.policies.robot_tools import RobotToolCodec, RobotToolState
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_STATE_KEYS
from tests.common.robocasa_exports import CAMERAS, build_export, write_export


@pytest.fixture
def demonstration(tmp_path):
    images = ImageStore(tmp_path / "images")
    payload, frames = build_export(length=11)
    return build_demonstration(write_export(tmp_path, payload, frames), images, scene_split="target"), images


@pytest.mark.parametrize("action_format", ["action_tokens", "robot_tools"])
def test_one_row_per_decision_with_the_policy_prompt(demonstration, action_format):
    trajectory, images = demonstration
    prompt = ChatPromptFormat(action_format, CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=4)
    rows = list(chat_training_rows(trajectory, prompt, images))
    assert [r["step_index"] for r in rows] == [0, 4, 8] and len(rows) == math.ceil(11 / 4)
    for row, decision in zip(
        rows,
        demonstrated_decisions(trajectory, policy_class=ChatPolicy, stride=4, chunk_len=4, history=prompt.history),
        strict=True,
    ):
        messages = json.loads(row["messages"])
        assert messages[:-1] == decision_messages(decision.context, prompt)[0]
        assert messages[-1]["role"] == "assistant"
        placeholders = sum(
            p["type"] == "image" for m in messages if isinstance(m["content"], list) for p in m["content"]
        )
        assert placeholders == len(row["images"]) == len(CAMERAS)
        for image, ref in zip(row["images"], decision_messages(decision.context, prompt)[1], strict=True):
            np.testing.assert_array_equal(np.asarray(image), images.get(ref))
        assert (row["tools"] is not None) == (action_format == "robot_tools")


def test_a_frame_changed_in_the_store_is_refused(demonstration):
    trajectory, images = demonstration
    ref = trajectory.transitions[4].observation.image(CAMERAS[0])
    Image.fromarray(255 - images.get(ref)).save(images.path(ref))
    prompt = ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=4)
    with pytest.raises(ValueError, match="does not hold the frame"):
        list(chat_training_rows(trajectory, prompt, images))


def test_action_token_targets_decode_to_the_demonstrated_chunk(demonstration):
    trajectory, images = demonstration
    prompt = ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=4)
    codec = ActionTokenCodec(PANDA_OMRON_ACTION_SPEC, max_actions=4)
    demonstrated = np.asarray([t.executed_action for t in trajectory.transitions])
    for row in chat_training_rows(trajectory, prompt, images):
        target = json.loads(row["messages"])[-1]["content"]
        start = row["step_index"]
        chunk = demonstrated[start : start + 4]
        assert np.abs(codec.decode(target).actions - chunk).max() <= 1 / 255 + 1e-12


def test_history_shows_earlier_observations(demonstration):
    trajectory, _ = demonstration
    prompt = ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=4, history=2)
    steps = [
        [o.step_index for o in d.context.observations]
        for d in demonstrated_decisions(
            trajectory, policy_class=ChatPolicy, stride=4, chunk_len=4, history=prompt.history
        )
    ]
    assert steps == [[0], [2, 3, 4], [6, 7, 8]]


def test_policy_rollouts_are_not_sft_targets(demonstration):
    trajectory, images = demonstration
    prompt = ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS)
    rollout_like = dataclasses.replace(trajectory, trajectory_id="r")
    object.__setattr__(rollout_like, "source", "policy_rollout")
    with pytest.raises(ValueError, match="is a policy rollout"):
        list(chat_training_rows(rollout_like, prompt, images))


def test_tool_targets_stay_within_the_budget_the_policy_decodes(tmp_path):
    """Every part at full scale on every step: a 32-step decision's calls would expand past the 64 steps the policy
    decodes, so no row is written for it; 8-step decisions write targets the policy's codec accepts."""
    images = ImageStore(tmp_path / "images")
    payload, frames = build_export(length=32)
    payload["lerobot_actions"] = payload["env_actions"] = np.ones((32, 12)).tolist()
    trajectory = build_demonstration(write_export(tmp_path, payload, frames), images, scene_split="target")
    too_long = ChatPromptFormat("robot_tools", CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=32)
    with pytest.raises(ValueError, match=f"{trajectory.trajectory_id}: the decision at step 0 has no target"):
        list(chat_training_rows(trajectory, too_long, images))
    prompt = ChatPromptFormat("robot_tools", CAMERAS, ROBOCASA_STATE_KEYS, actions_per_decision=8)
    state = RobotToolState((0.0, 0.0, 0.0), -1.0)
    for row in chat_training_rows(trajectory, prompt, images):
        calls = [call["function"] for call in json.loads(row["messages"])[-1]["tool_calls"]]
        assert RobotToolCodec().decode(calls, state).error is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
