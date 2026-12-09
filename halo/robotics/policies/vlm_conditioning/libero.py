"""A LIBERO decision as the VLM conditioning adapter writes it: both cameras and the 8-D state LeRobot's
demonstrations record."""

from halo.robotics.libero import LEROBOT_LIBERO_STATE_LAYOUT, LIBERO_CAMERAS
from halo.robotics.policies.chat_policy import ChatPromptFormat

LIBERO_FLOW_PROMPT = ChatPromptFormat(
    # decision_messages reads the action format only to pick a system prompt, which system_prompt replaces: the
    # expert, not the text, gives a flow policy's actions.
    action_format="action_tokens",
    cameras=LIBERO_CAMERAS,
    state_keys=tuple(key for key, _ in LEROBOT_LIBERO_STATE_LAYOUT),
    system_prompt="You control a robot arm. Read the task, the camera images and the arm's state.",
)
