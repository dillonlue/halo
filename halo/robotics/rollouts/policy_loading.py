"""Policy plus inference worker for each supported model, from a Hub id or a checkpoint directory: Qwen3.5 and
Ministral 3 as chat policies, GEM-4-VLA from its release (grown by RoboCasa's domain) or a fine-tuned checkpoint."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat, ToolCallSyntax
from halo.robotics.policies.gem4.checkpoints import (
    gem4_bounds_blocks,
    gem4_bounds_from_blocks,
    load_gem4_tokenizer,
    load_robocasa_gem4,
)
from halo.robotics.policies.gem4.normalization import BoundsQ99
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.robocasa import ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_workers import ChatModelWorker, Gem4ModelWorker

ChatFamily = Literal["qwen3_5", "mistral3"]
_TOOL_SYNTAX: dict[ChatFamily, ToolCallSyntax] = {"qwen3_5": "qwen_xml", "mistral3": "mistral"}
# Written into a rollout store: the bounds its GEM-4 decisions were normalized with.
GEM4_BOUNDS_FILE = "robocasa_bounds.json"


def load_chat_policy(
    model_name: str,
    revision: str | None,
    prompt: ChatPromptFormat,
    images: ImageStore,
    *,
    device: str,
    policy_version: int = 0,
) -> tuple[ChatPolicy, ChatModelWorker]:
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    cast_parameters_to_run_dtype(model, torch.bfloat16)
    finalize_loaded_model(model)
    processor = AutoProcessor.from_pretrained(model_name, revision=revision)
    family = model.config.model_type
    if family not in _TOOL_SYNTAX:
        raise ValueError(f"{model_name} is a {family!r} model; chat policies cover {sorted(_TOOL_SYNTAX)}")
    policy = ChatPolicy(
        f"{model_name}@{revision}", prompt, images, tool_call_syntax=_TOOL_SYNTAX[family], processor=processor
    )
    return policy, ChatModelWorker(model, processor, policy_version=policy_version)


def write_gem4_bounds(directory: Path, action_bounds: BoundsQ99, proprio_bounds: BoundsQ99) -> Path:
    path = Path(directory) / GEM4_BOUNDS_FILE
    path.write_text(json.dumps(gem4_bounds_blocks(action_bounds, proprio_bounds), indent=1))
    return path


def read_gem4_bounds(path: Path) -> tuple[BoundsQ99, BoundsQ99]:
    return gem4_bounds_from_blocks(json.loads(Path(path).read_text()))


def load_gem4_policy(
    checkpoint: str,
    images: ImageStore,
    *,
    device: str,
    revision: str | None = None,
    action_bounds: BoundsQ99 | None = None,
    proprio_bounds: BoundsQ99 | None = None,
    policy_version: int = 0,
    max_batch: int = 8,
    growth_seed: int = 0,
) -> tuple[Gem4RobotPolicy, Gem4ModelWorker]:
    """A fine-tuned checkpoint, a Hub one at ``revision``, normalizes with the bounds its config carries; the release
    carries none, so it takes ``action_bounds`` and ``proprio_bounds``. Bounds passed beside carried ones must equal
    them."""
    if (action_bounds is None) != (proprio_bounds is None):
        raise ValueError("load_gem4_policy takes action_bounds and proprio_bounds together, or neither")
    model = load_robocasa_gem4(
        checkpoint, device=device, dtype=torch.bfloat16, revision=revision, growth_seed=growth_seed
    )
    given = None if action_bounds is None else (action_bounds, proprio_bounds)
    carried = model.config.robocasa_bounds
    if carried is not None:
        carried = gem4_bounds_from_blocks(carried)
        if given is not None and given != carried:
            raise ValueError(
                f"{checkpoint} was trained with other bounds than the ones passed; drop the explicit bounds to use "
                "the checkpoint's own"
            )
    bounds = carried or given
    if bounds is None:
        raise ValueError(f"{checkpoint} carries no RoboCasa bounds; pass action_bounds and proprio_bounds")
    tokenizer = load_gem4_tokenizer(checkpoint, revision=revision)
    policy = Gem4RobotPolicy(f"gem4:{checkpoint}", images, action_bounds=bounds[0], proprio_bounds=bounds[1])
    return policy, Gem4ModelWorker(model, tokenizer, policy_version=policy_version, max_batch=max_batch)


def demonstration_arrays(trajectories) -> tuple[np.ndarray, np.ndarray]:
    """Every executed action ``[N, 12]`` and the 16-D state before it ``[N, 16]``, across ``trajectories``."""
    actions, states = [], []
    for trajectory in trajectories:
        for transition in trajectory.transitions:
            actions.append(transition.executed_action)
            state = transition.observation.state
            states.append([v for key in ROBOCASA_STATE_KEYS for v in state[key]])
    return np.asarray(actions, dtype=np.float64), np.asarray(states, dtype=np.float64)
