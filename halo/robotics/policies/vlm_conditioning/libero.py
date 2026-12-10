"""A VLM flow expert on native LIBERO through the shared LIBERO conversion: the decision its prompt writes from a
LIBERO payload (both cameras turned as LIBERO's datasets turned MuJoCo's render, lerobot's 8-D state, the instruction),
the observation tensors built from payloads alike for training rows and rollouts, the binding that records each
decision's denoising path with the fingerprints and numerics it was sampled at, and the family that trains and loads
these experts on LIBERO."""

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import torch

from halo.checkpoint.format import SAFETENSORS_WEIGHTS_FILE
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json, file_sha256, sha256_hex
from halo.robotics.libero import (
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_ACTION_SPEC,
    LIBERO_SCENE_CAMERA,
    LIBERO_WRIST_CAMERA,
)
from halo.robotics.policies.flow_expert.checkpoints import FLOW_HEADS_FILE, read_flow_expert_record
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.inference_numerics import flow_expert_numerics
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase
from halo.robotics.policies.libero_policy import (
    LiberoFlowPolicyBase,
    build_libero_embodiment,
    libero_demonstration_bounds,
    read_libero_frames,
)
from halo.robotics.policies.vlm_conditioning.adapter import FlowChatPrompt, VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.checkpoints import (
    BACKBONE_FILE_SHA256,
    CONDITIONING_FORMAT,
    SAVED_BACKBONE_DIR,
    build_derived_from,
    has_saved_backbone,
    load_vlm_backbone,
    load_vlm_flow_expert,
    resolve_backbone_source,
    resolve_processor_source,
    save_vlm_flow_expert,
    verify_saved_backbone_file,
)
from halo.robotics.schema import PolicyFingerprints, RobotTrajectory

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


def read_libero_decisions(
    adapter: VlmConditioningAdapter, rows: Sequence[Mapping[str, Any]]
) -> tuple[list[str], torch.Tensor, dict[str, np.ndarray]]:
    """What ``adapter.build_observations`` takes for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: the instructions, the fp32 8-D states
    ``[B, 8]`` and the frames of each camera of the adapter's prompt."""
    frames = {camera: read_libero_frames(rows, camera) for camera, _ in adapter.prompt.cameras}
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    return [row["instruction"] for row in rows], states, frames


def build_libero_flow_observations(
    adapter: VlmConditioningAdapter, rows: Sequence[Mapping[str, Any]], *, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """The adapter's observation tensors on ``device`` for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: each camera of the adapter's prompt read
    from the payload's frames, the 8-D state and the instruction. Training rows and the inference worker build them
    alike."""
    observations = adapter.build_observations(*read_libero_decisions(adapter, rows))
    return {name: tensor.to(device) for name, tensor in observations.items()}


def libero_flow_embodiment(prompt: FlowChatPrompt) -> dict[str, Any]:
    """How the binding shows LIBERO to an expert written by ``prompt``, as every rollout's provenance records it: the
    shared conversion and the LIBERO camera behind each of the prompt's labels."""
    return build_libero_embodiment([(label, camera) for camera, label in prompt.cameras])


def vlm_flow_libero_fingerprints(directory: str | Path, record: Mapping[str, Any]) -> PolicyFingerprints:
    """The files a decision samples with, from the expert ``directory`` and its conditioning ``record``: the sha256 of
    the expert's weights and config, and of a saved backbone's weights file where the record holds it, beside the
    backbone's identity and weights fingerprint; of how the binding builds
    the inputs (the processor, the prompt and its rendering, the family, the read layer and the embodiment); and of
    both bounds. A trainer loading the same expert computes the same three."""
    directory = Path(directory)
    files = {name: file_sha256(directory / name) for name in (FLOW_HEADS_FILE, "config.json")}
    if BACKBONE_FILE_SHA256 in record:
        files[f"{SAVED_BACKBONE_DIR}/{SAFETENSORS_WEIGHTS_FILE}"] = record[BACKBONE_FILE_SHA256]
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


def save_derived_vlm_flow_expert(
    policy: FlowExpertPolicy, directory: str | Path, *, parent: Path, record: Mapping[str, Any]
) -> Path:
    """COLLECTIVE under an FSDP2 wrap. Saves ``policy`` into ``directory`` with its backbone, as an update of the expert
    saved in ``parent`` under ``record``: deriving from that expert and its backbone, with the processor of the release
    the backbone derives from."""
    processor_name, processor_revision = resolve_processor_source(record)
    return save_vlm_flow_expert(
        policy,
        directory,
        backbone_name=processor_name,
        backbone_revision=processor_revision,
        derived_from=build_derived_from(record, vlm_flow_libero_fingerprints(parent, record).checkpoint),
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
    return flow_expert_numerics(policy, batch_size=batch_size, attention=attention)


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


class VlmLiberoFlowFamily(LiberoFlowFamilyBase):
    """The VLM flow experts, Ministral 3 and Neso-4B among them, on native LIBERO: a backbone loaded by name, revision,
    dtype and attention, :data:`LIBERO_FLOW_PROMPT` padded to the family's token budget, and normalization with the
    BOUNDS_Q99 of the training demonstrations. A saved expert is named by its directory, which also holds the backbone
    once an update trained it."""

    name = "vlm"
    record_format = CONDITIONING_FORMAT
    binding_class = VlmFlowLiberoPolicy
    expert_config_class = FlowExpertConfig
    saves_trained_backbone = True
    # The adapter and policy a saved expert of the family rebuilds as.
    adapter_class: ClassVar[type[VlmConditioningAdapter]] = VlmConditioningAdapter
    policy_class: ClassVar[type[FlowExpertPolicy]] = FlowExpertPolicy

    def build_policy(
        self,
        model_name: str,
        expert_config: FlowExpertConfig,
        *,
        revision: str | None,
        attn_implementation: str | None,
        dtype: torch.dtype,
        device: str | torch.device,
        demonstrations: Iterable[RobotTrajectory],
    ) -> FlowExpertPolicy:
        backbone, processor = load_vlm_backbone(
            model_name, revision=revision, dtype=dtype, attn_implementation=attn_implementation, device=device
        )
        state_bounds, action_bounds = libero_demonstration_bounds(demonstrations)
        adapter = VlmConditioningAdapter(
            backbone.config,
            processor,
            LIBERO_FLOW_PROMPT,
            proprio_bounds=state_bounds,
            action_bounds=action_bounds,
            max_length=LIBERO_FLOW_TOKEN_BUDGETS[backbone.config.model_type],
        )
        policy = FlowExpertPolicy(expert_config, backbone, adapter).to(device)
        policy.backbone.requires_grad_(False)
        return policy

    def observations(
        self, policy: FlowExpertPolicy, *, device: str | torch.device
    ) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]:
        return functools.partial(build_libero_flow_observations, policy.adapter, device=device)

    def action_normalizer(self, policy: FlowExpertPolicy) -> Callable[[torch.Tensor], torch.Tensor]:
        return policy.adapter.normalize_actions

    def processing_class(self, policy: FlowExpertPolicy) -> Any:
        return policy.adapter.processor.tokenizer

    def save_expert(
        self, policy: FlowExpertPolicy, directory: str | Path, *, model_name: str, model_revision: str | None
    ) -> Path:
        return save_vlm_flow_expert(policy, directory, backbone_name=model_name, backbone_revision=model_revision)

    def backbone_source(self, checkpoint_dir: str | Path) -> tuple[str, str | None]:
        return resolve_backbone_source(checkpoint_dir, read_flow_expert_record(checkpoint_dir, self.record_format))

    def backbone_model_type(self, checkpoint_dir: str | Path) -> str:
        return read_flow_expert_record(checkpoint_dir, self.record_format)["model_type"]

    def save_updated_expert(
        self, policy: FlowExpertPolicy, directory: str | Path, *, parent: Path, backbone_trained: bool
    ) -> Path:
        """As the base saves it, unless the backbone trained or ``parent`` holds its own: then the backbone is saved
        with the expert, deriving from ``parent``, with the processor of the release it derives from."""
        record = read_flow_expert_record(parent, self.record_format)
        # A backbone saved in the parent goes into every update too, since the parent's directory may be deleted.
        if not (backbone_trained or has_saved_backbone(record)):
            return super().save_updated_expert(policy, directory, parent=parent, backbone_trained=False)
        return save_derived_vlm_flow_expert(policy, directory, parent=parent, record=record)

    def load(
        self, model: str | Path, *, device: str | torch.device, dtype: torch.dtype | None = None
    ) -> tuple[FlowExpertPolicy, Path]:
        directory = self.resolve(model)
        record = read_flow_expert_record(directory, self.record_format)
        saved = record["backbone"]
        name, revision = resolve_backbone_source(directory, record)
        if has_saved_backbone(record):
            verify_saved_backbone_file(directory, record)
        backbone, processor = load_vlm_backbone(
            name,
            revision=revision,
            dtype=getattr(torch, saved["dtype"]),
            attn_implementation={f"{tower}_config": kernel for tower, kernel in saved["attn_implementation"].items()},
            device=device,
            processor_source=resolve_processor_source(record),
        )
        policy = load_vlm_flow_expert(
            directory, backbone, processor, adapter_class=self.adapter_class, policy_class=self.policy_class
        ).eval()
        if dtype is not None:
            cast_parameters_to_run_dtype(policy, dtype)
        return policy, directory

    def binding(
        self,
        model: str | Path,
        policy: FlowExpertPolicy,
        checkpoint_dir: Path,
        images: ImageStore,
        tensors: TensorStore,
    ) -> VlmFlowLiberoPolicy:
        return VlmFlowLiberoPolicy(
            f"vlm_flow:{model}",
            images,
            tensors,
            config=policy.config,
            prompt=policy.adapter.prompt,
            fingerprints=vlm_flow_libero_fingerprints(
                checkpoint_dir, read_flow_expert_record(checkpoint_dir, self.record_format)
            ),
        )

    def numerics(self, policy: FlowExpertPolicy, *, batch_size: int) -> dict[str, Any]:
        return vlm_flow_numerics(policy, batch_size=batch_size)
