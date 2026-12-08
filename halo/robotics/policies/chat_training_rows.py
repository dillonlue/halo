"""A trajectory as chat SFT rows: one row per decision, the decision's prompt from :func:`decision_messages` and the
demonstrated action chunk as the assistant turn, in the format Halo's VLM SFT path reads (``messages`` with
``{"type": "image"}`` placeholders, ``images`` as the frames in placeholder order, ``tools`` as JSON). Each frame is
read back through the image store's digest check, so a row carries exactly the pixels its trajectory pins."""

import json
from collections.abc import Iterator
from typing import Any

from PIL import Image

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat, assistant_message, decision_messages
from halo.robotics.policies.demonstrated_decisions import demonstrated_decisions
from halo.robotics.policies.robot_tools import ROBOT_TOOLS
from halo.robotics.schema import RobotTrajectory


def chat_training_rows(
    trajectory: RobotTrajectory, prompt: ChatPromptFormat, images: ImageStore
) -> Iterator[dict[str, Any]]:
    """One SFT row per demonstrated decision, every ``prompt.actions_per_decision`` steps; a policy rollout is
    refused. Raises, naming the decision, when a chunk has no target the policy would accept: robot tool calls past
    its decision budget. Raises when a stored frame no longer holds the pixels its digest names."""
    for decision in demonstrated_decisions(
        trajectory,
        policy_class=ChatPolicy,
        stride=prompt.actions_per_decision,
        chunk_len=prompt.actions_per_decision,
        history=prompt.history,
    ):
        messages, frames = decision_messages(decision.context, prompt)
        try:
            target = assistant_message(decision.actions, prompt, gripper_before=decision.gripper_before)
        except ValueError as error:
            raise ValueError(
                f"{trajectory.trajectory_id}: the decision at step {decision.step_index} has no target the policy "
                f"accepts; {error}. Lower actions_per_decision ({prompt.actions_per_decision})"
            ) from error
        yield {
            "trajectory_id": trajectory.trajectory_id,
            "step_index": decision.step_index,
            "messages": json.dumps([*messages, target]),
            "images": [Image.fromarray(images.get(ref)) for ref in frames],
            "tools": json.dumps(list(ROBOT_TOOLS)) if prompt.action_format == "robot_tools" else None,
        }
