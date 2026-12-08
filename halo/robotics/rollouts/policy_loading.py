"""Policy plus inference worker for each supported model, from a Hub id or a checkpoint directory: Qwen3.5 and
Ministral 3 as chat policies, GEM-4-VLA from its release (grown by RoboCasa's domain) or a fine-tuned checkpoint."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat, ToolCallSyntax
from halo.robotics.policies.gem4.normalization import BoundsQ99
from halo.robotics.policies.gem4.release import GEMMA_REPO, GEMMA_REVISION, load_release, load_saved_policy
from halo.robotics.policies.gem4.robocasa import PANDA_OMRON_EXTRA_ACTION_DIM, ROBOCASA_NUM_DOMAINS
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.robocasa import ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_workers import ChatModelWorker, Gem4ModelWorker

ChatFamily = Literal["qwen3_5", "mistral3"]
_TOOL_SYNTAX: dict[ChatFamily, ToolCallSyntax] = {"qwen3_5": "qwen_xml", "mistral3": "mistral"}
# Written beside a fine-tuned GEM-4 checkpoint: the bounds its actions and proprio were normalized with.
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
    path.write_text(json.dumps({"action": asdict(action_bounds), "proprio": asdict(proprio_bounds)}, indent=1))
    return path


def read_gem4_bounds(path: Path) -> tuple[BoundsQ99, BoundsQ99]:
    blocks = json.loads(Path(path).read_text())
    return tuple(BoundsQ99(**{k: tuple(v) for k, v in blocks[name].items()}) for name in ("action", "proprio"))


def load_gem4_policy(
    checkpoint: str,
    images: ImageStore,
    *,
    action_bounds: BoundsQ99,
    proprio_bounds: BoundsQ99,
    device: str,
    policy_version: int = 0,
    max_batch: int = 8,
    growth_seed: int = 0,
) -> tuple[Gem4RobotPolicy, Gem4ModelWorker]:
    """``checkpoint`` is the release directory (``meta.json`` and ``model.pt``), grown to RoboCasa's domain here, or a
    fine-tuned ``save_pretrained`` directory that already holds it. The grown parts (the RoboCasa row, the extra
    decoder, the log standard deviations) start from ``growth_seed``, so every process builds the same policy."""
    path = Path(checkpoint)
    if (path / "model.pt").is_file():
        devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(growth_seed)
            model, _ = load_release(path, extra_action_dim=PANDA_OMRON_EXTRA_ACTION_DIM, device=device)
            model.resize_domains(ROBOCASA_NUM_DOMAINS)
    else:
        model = load_saved_policy(path, device=device)
    if model.config.num_domains != ROBOCASA_NUM_DOMAINS:
        raise ValueError(
            f"{checkpoint} has {model.config.num_domains} domains; RoboCasa's row needs {ROBOCASA_NUM_DOMAINS}"
        )
    tokenizer = AutoTokenizer.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)
    policy = Gem4RobotPolicy(f"gem4:{checkpoint}", images, action_bounds=action_bounds, proprio_bounds=proprio_bounds)
    return policy, Gem4ModelWorker(model.to(device), tokenizer, policy_version=policy_version, max_batch=max_batch)


def demonstration_arrays(trajectories) -> tuple[np.ndarray, np.ndarray]:
    """Every executed action ``[N, 12]`` and the 16-D state before it ``[N, 16]``, across ``trajectories``."""
    actions, states = [], []
    for trajectory in trajectories:
        for transition in trajectory.transitions:
            actions.append(transition.executed_action)
            state = transition.observation.state
            states.append([v for key in ROBOCASA_STATE_KEYS for v in state[key]])
    return np.asarray(actions, dtype=np.float64), np.asarray(states, dtype=np.float64)
