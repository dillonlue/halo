"""SmolVLA on native LIBERO through the shared LIBERO conversion, as lerobot's LIBERO environment feeds it: its camera
names mapped to LIBERO's cameras, its inputs built with the instruction padded to a fixed length, and its 7-D chunk
decoded with the denoising path a decision records in a tensor store, with the fingerprints and numerics it was
sampled at."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json, file_sha256, sha256_hex
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA
from halo.robotics.policies.inference_numerics import forward_numerics
from halo.robotics.policies.libero_policy import (
    LIBERO_POLICY_STATE_DIM,
    LiberoPolicyBase,
    build_libero_embodiment,
    read_libero_frames,
)
from halo.robotics.policies.policy_base import PreparedDecision
from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.policies.smolvla.processing import build_smolvla_inputs, frames_to_unit_range
from halo.robotics.policies.smolvla.release import VLM_REPO, VLM_REVISION
from halo.robotics.schema import FlowSdeTraceRecord, PolicyFingerprints, PolicyOutput

# lerobot's LIBERO camera mapping: the policy's camera name for each LIBERO camera it reads.
LIBERO_CAMERA_FOR = {"image": LIBERO_SCENE_CAMERA, "image2": LIBERO_WRIST_CAMERA}
# Hashed into the processor fingerprint; bumped when the binding builds its inputs another way.
_INPUTS_CONVENTION = "halo-smolvla-libero-inputs/1"


def build_libero_observations(
    tokenizer, config: SmolVLAConfig, rows: Sequence[Mapping[str, Any]], *, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """SmolVLA's observation tensors on ``device`` for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: the frames of the LIBERO camera each of
    ``config.camera_names`` reads, in that order, the 8-D state and the instruction, padded to ``config.tokenizer_max_length`` (lerobot's ``pad_language_to: max_length``) so the prefix's
    length does not depend on the batch's other rows. The inference worker and a rescoring collator build them alike;
    resizing on another device than the worker's rounds the pixels differently."""
    frames = [
        frames_to_unit_range(torch.from_numpy(read_libero_frames(rows, LIBERO_CAMERA_FOR[camera])))
        for camera in config.camera_names
    ]
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    return build_smolvla_inputs(
        tokenizer,
        config,
        [batch.to(device) for batch in frames],
        states,
        [row["instruction"] for row in rows],
        pad_to_max_length=True,
    )


def libero_embodiment(config: SmolVLAConfig) -> dict[str, Any]:
    """How the binding shows LIBERO to a policy of ``config``, as every rollout's provenance records it: LIBERO's shared
    conversion and the LIBERO camera each of the policy's cameras reads. Raises when the policy reads a camera
    lerobot's mapping lacks, or its state or action is not LIBERO's."""
    unmapped = [camera for camera in config.camera_names if camera not in LIBERO_CAMERA_FOR]
    if unmapped or config.state_dim != LIBERO_POLICY_STATE_DIM or config.action_dim != LIBERO_ACTION_SPEC.dim:
        raise ValueError(
            f"the LIBERO binding maps the cameras {sorted(LIBERO_CAMERA_FOR)}, an 8-D state and a "
            f"{LIBERO_ACTION_SPEC.dim}-D action; this SmolVLA reads cameras {list(config.camera_names)}, a "
            f"{config.state_dim}-D state and a {config.action_dim}-D action"
        )
    return build_libero_embodiment([(camera, LIBERO_CAMERA_FOR[camera]) for camera in config.camera_names])


def build_libero_fingerprints(config: SmolVLAConfig, checkpoint: str | Path) -> PolicyFingerprints:
    """The files a SmolVLA decision on LIBERO samples with: the sha256 of the ``checkpoint`` directory's weights and
    config, of how the binding builds the inputs (the pinned tokenizer, the processing fields of ``config`` and the
    embodiment, its cameras in order), and of the MEAN_STD statistics. A trainer loading the same checkpoint computes
    the same three."""
    checkpoint = Path(checkpoint)
    files = {name: file_sha256(checkpoint / name) for name in ("model.safetensors", "config.json")}
    processing = {
        "convention": _INPUTS_CONVENTION,
        "tokenizer": f"{VLM_REPO}@{VLM_REVISION}",
        "tokenizer_max_length": config.tokenizer_max_length,
        "image_size": config.vision_config.image_size,
        "max_state_dim": config.max_state_dim,
        "embodiment": libero_embodiment(config),
    }
    statistics = {"state": config.state_stats, "action": config.action_stats, "eps": config.normalization_eps}
    return PolicyFingerprints(
        checkpoint=sha256_hex(canonical_json(files)),
        processor=sha256_hex(canonical_json(processing)),
        normalization=sha256_hex(canonical_json(statistics)),
    )


def smolvla_numerics(model: SmolVLAPolicy, *, batch_size: int) -> dict[str, Any]:
    """How a SmolVLA forward on ``batch_size`` rows of :func:`build_libero_observations` computes a decision's path and
    densities: the shared dtype, vision attention kernel and batch shape; the instruction length every prefix holds; the
    parameter count of each dtype, which tells the release's bf16 trunk and fp32 projections from a policy cast whole;
    and the fp32 matmul precision and cuDNN TF32 setting the fp32 projections and the patch embedding round under."""
    parameter_dtypes: dict[str, int] = {}
    for parameter in model.parameters():
        name = str(parameter.dtype).removeprefix("torch.")
        parameter_dtypes[name] = parameter_dtypes.get(name, 0) + parameter.numel()
    attention = {"vision": model.config.vision_config._attn_implementation}
    return {
        **forward_numerics(model, batch_size=batch_size, attention=attention),
        "instruction_length": model.config.tokenizer_max_length,
        "parameter_dtypes": dict(sorted(parameter_dtypes.items())),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


class SmolVLALiberoPolicy(LiberoPolicyBase):
    """SmolVLA on native LIBERO: the shared LIBERO payload, and an answer of the denoised chunk of LIBERO actions and
    the path a :class:`~halo.robotics.rollouts.policy_workers.FlowModelWorker` sampled, whose tensors go into
    ``tensors``; ``fingerprints`` names the files the policy samples with."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        tensors: TensorStore,
        *,
        config: SmolVLAConfig,
        fingerprints: PolicyFingerprints,
    ):
        super().__init__(policy_id, images, embodiment_adapter=libero_embodiment(config))
        self.tensors = tensors
        self.fingerprints = fingerprints
        self.latent_shape = (config.chunk_size, config.max_action_dim)

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw`` holds the decoded chunk ``actions [chunk, 7]`` and the sampled path: ``flow_states [K + 1, chunk,
        width]``, ``flow_times``, ``flow_diffusion``, ``flow_log_densities`` (None under the ``zero`` schedule) and
        the schedule's kind and fingerprint. The chunk is recorded unclipped, as sampled; the rollout clips what it
        executes."""
        states = raw["flow_states"]
        if states.shape[1:] != self.latent_shape or raw["actions"].shape != (states.shape[1], self.action_spec.dim):
            raise ValueError(
                f"SmolVLALiberoPolicy: the worker answered a path of states {list(states.shape)} and actions "
                f"{list(raw['actions'].shape)}; the policy denoises {list(self.latent_shape)} latents into "
                f"{self.action_spec.dim}-D actions"
            )
        log_densities = raw["flow_log_densities"]
        record = FlowSdeTraceRecord(
            schedule_kind=raw["schedule_kind"],
            schedule_fingerprint=raw["schedule_fingerprint"],
            states=self.tensors.put(states),
            times=self.tensors.put(raw["flow_times"]),
            diffusion=self.tensors.put(raw["flow_diffusion"]),
            log_densities=None if log_densities is None else self.tensors.put(log_densities),
            action_dim=self.action_spec.dim,
        )
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in raw["actions"]),
            sampling=sampling,
            flow_trace=record,
            fingerprints=self.fingerprints,
        )
