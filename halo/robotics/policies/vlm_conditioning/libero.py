"""A VLM flow expert on native LIBERO through the shared LIBERO conversion: the decision its prompt writes from a
LIBERO payload (both cameras turned as LIBERO's datasets turned MuJoCo's render, lerobot's 8-D state, the instruction),
the observation tensors built from payloads alike for training rows and rollouts, and the binding that records each
decision's denoising path with the fingerprints and numerics it was sampled at."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json, file_sha256, sha256_hex
from halo.robotics.libero import (
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_ACTION_SPEC,
    LIBERO_SCENE_CAMERA,
    LIBERO_WRIST_CAMERA,
)
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.inference_numerics import forward_numerics
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase, build_libero_embodiment, read_libero_frames
from halo.robotics.policies.vlm_conditioning.adapter import FlowChatPrompt, VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.checkpoints import FLOW_HEADS_FILE
from halo.robotics.schema import PolicyFingerprints

LIBERO_FLOW_PROMPT = FlowChatPrompt(
    system_prompt="You control a robot arm. Read the task, the camera images and the arm's state.",
    cameras=((LIBERO_SCENE_CAMERA, "Scene camera"), (LIBERO_WRIST_CAMERA, "Wrist camera")),
    state_layout=LEROBOT_LIBERO_STATE_LAYOUT,
)
# The tokens every LIBERO decision is padded to, by family: the longest LIBERO-Object or LIBERO-Spatial instruction at
# a state of -12.3456 in every value renders to 370 for Ministral 3 and 293 for Qwen3.5.
LIBERO_FLOW_TOKEN_BUDGETS: Mapping[str, int] = MappingProxyType({"mistral3": 384, "qwen3_5": 320})
# Hashed into the processor fingerprint; bumped when the binding builds its inputs another way.
_INPUTS_CONVENTION = "halo-vlm-flow-libero-inputs/1"


def build_libero_flow_observations(
    adapter: VlmConditioningAdapter, rows: Sequence[Mapping[str, Any]], *, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """The adapter's observation tensors on ``device`` for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: each camera of the adapter's prompt read
    from the payload's frames, the 8-D state and the instruction. Training rows and the inference worker build them
    alike."""
    frames = {camera: read_libero_frames(rows, camera) for camera, _ in adapter.prompt.cameras}
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    observations = adapter.build_observations([row["instruction"] for row in rows], states, frames)
    return {name: tensor.to(device) for name, tensor in observations.items()}


def libero_flow_embodiment(prompt: FlowChatPrompt) -> dict[str, Any]:
    """How the binding shows LIBERO to an expert written by ``prompt``, as every rollout's provenance records it: the
    shared conversion and the LIBERO camera behind each of the prompt's labels."""
    return build_libero_embodiment([(label, camera) for camera, label in prompt.cameras])


def vlm_flow_libero_fingerprints(directory: str | Path, record: Mapping[str, Any]) -> PolicyFingerprints:
    """The files a decision samples with, from the expert ``directory`` and its conditioning ``record``: the sha256 of
    the expert's weights and config beside the backbone's identity and weights fingerprint; of how the binding builds
    the inputs (the processor, the prompt and its rendering, the family, the read layer and the embodiment); and of
    both bounds. A trainer loading the same expert computes the same three."""
    directory = Path(directory)
    files = {name: file_sha256(directory / name) for name in (FLOW_HEADS_FILE, "config.json")}
    processing = {
        "convention": _INPUTS_CONVENTION,
        **{
            key: record[key]
            for key in ("processor_sha256", "rendered_prompt_sha256", "prompt", "family", "feature_layer")
        },
        "embodiment": libero_flow_embodiment(FlowChatPrompt.from_json_dict(record["prompt"])),
    }
    statistics = {name: record[name] for name in ("proprio_bounds", "action_bounds")}
    return PolicyFingerprints(
        checkpoint=sha256_hex(canonical_json({"files": files, "backbone": record["backbone"]})),
        processor=sha256_hex(canonical_json(processing)),
        normalization=sha256_hex(canonical_json(statistics)),
    )


def vlm_flow_numerics(policy: FlowExpertPolicy, *, batch_size: int) -> dict[str, Any]:
    """How a forward on ``batch_size`` rows computes a decision's path and densities: the backbone's dtype, each
    tower's attention kernel and the batch shape; the expert's dtype; and the fp32 matmul precision and cuDNN TF32
    setting the expert's fp32 path rounds under."""
    config = policy.backbone.config
    attention = {
        "text": config.get_text_config()._attn_implementation,
        "vision": config.vision_config._attn_implementation,
    }
    return {
        **forward_numerics(policy.backbone, batch_size=batch_size, attention=attention),
        "expert_dtype": str(policy.expert.velocity_proj.weight.dtype).removeprefix("torch."),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


class VlmFlowLiberoPolicy(LiberoFlowPolicyBase):
    """A VLM flow expert on native LIBERO: the shared LIBERO payload, which the worker writes as ``prompt`` writes a
    decision, and an answer of the denoised chunk and its path over latents of the chunk by LIBERO's 7-D action."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        tensors: TensorStore,
        *,
        config: FlowExpertConfig,
        prompt: FlowChatPrompt,
        fingerprints: PolicyFingerprints,
    ):
        if config.action_dim != LIBERO_ACTION_SPEC.dim:
            raise ValueError(
                f"VlmFlowLiberoPolicy decodes LIBERO's {LIBERO_ACTION_SPEC.dim}-D actions; this expert denoises "
                f"{config.action_dim}-D ones"
            )
        super().__init__(
            policy_id,
            images,
            tensors,
            embodiment_adapter=libero_flow_embodiment(prompt),
            fingerprints=fingerprints,
            latent_shape=(config.chunk_size, config.action_dim),
        )
