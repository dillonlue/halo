"""A trajectory as chat SFT rows: one row per decision, the decision's prompt from :func:`decision_messages` and the
demonstrated action chunk as the assistant turn, in the format Halo's VLM SFT path reads (``messages`` with
``{"type": "image"}`` placeholders, ``images`` as the frames in placeholder order, ``tools`` as JSON). Each frame is
read back through the image store's digest check, so a row carries exactly the pixels its trajectory pins."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import ChatPromptFormat, assistant_message, decision_messages
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.robot_tools import ROBOT_TOOLS
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.schema import RobotTrajectory

_GRIPPER = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start


@dataclass(frozen=True)
class DemonstratedDecision:
    """A decision point of a recorded episode: the context a policy would see before ``step_index``, the chunk the
    demonstrator executed from there, and the gripper command in force before it."""

    step_index: int
    context: DecisionContext
    actions: np.ndarray
    gripper_before: float


def demonstrated_decisions(trajectory: RobotTrajectory, prompt: ChatPromptFormat) -> Iterator[DemonstratedDecision]:
    """Every ``actions_per_decision`` steps, from step 0. Feedback events recorded in the trajectory are shown to the
    decisions issued after them, as they were during the episode."""
    transitions = trajectory.transitions
    actions = np.asarray([t.executed_action for t in transitions], dtype=np.float64)
    instruction = transitions[0].observation.instruction
    for start in range(0, len(transitions), prompt.actions_per_decision):
        first_shown = max(0, start - prompt.history)
        feedback = tuple(f for f in trajectory.feedback if f.issued_at_step <= start)
        yield DemonstratedDecision(
            step_index=start,
            context=DecisionContext(
                instruction=instruction,
                observations=tuple(t.observation for t in transitions[first_shown : start + 1]),
                feedback=feedback,
            ),
            actions=actions[start : start + prompt.actions_per_decision],
            gripper_before=float(actions[start - 1, _GRIPPER]) if start else -1.0,
        )


def chat_training_rows(
    trajectory: RobotTrajectory, prompt: ChatPromptFormat, images: ImageStore
) -> Iterator[dict[str, Any]]:
    """One SFT row per demonstrated decision. Only demonstrations and successful recovery demonstrations are
    targets; a policy rollout is refused, since its actions are not known to be correct. Raises, naming the decision,
    when a chunk has no target the policy would accept: robot tool calls past its decision budget. Raises when a
    stored frame no longer holds the pixels its digest names."""
    if trajectory.source == "policy_rollout":
        raise ValueError(
            f"{trajectory.trajectory_id} is a policy rollout; SFT targets come from demonstrations (a successful "
            "rollout can be relabelled as a recovery_demonstration only by a person who checked it)"
        )
    for decision in demonstrated_decisions(trajectory, prompt):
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
