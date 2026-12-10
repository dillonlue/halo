"""GEM-4's flow expert on native LIBERO through the shared LIBERO decision: the binding that records each decision's
denoising path over the release, the fingerprints of what a decision samples with, the numerics every rollout
records, and the LIBERO flow family that trains, saves and loads the expert over a LIBERO release."""

import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json, file_sha256, sha256_hex
from halo.robotics.policies.flow_expert.checkpoints import FLOW_HEADS_FILE, read_flow_expert_record
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.gem4.checkpoints import (
    load_gem4_tokenizer,
    load_native_libero_gem4,
    resolve_gem4_release_dir,
)
from halo.robotics.policies.gem4.flow_expert import (
    CONDITIONING_FORMAT,
    Gem4ConditioningAdapter,
    build_gem4_flow_observations,
    build_gem4_flow_policy,
    gem4_release_identity,
    load_gem4_flow_expert,
    save_gem4_flow_expert,
)
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.native_libero import GEM4_LIBERO_CAMERA_FOR
from halo.robotics.policies.gem4.processing import LIBERO_FRAME_SIZE
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.inference_numerics import flow_expert_numerics
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase
from halo.robotics.policies.libero_policy import (
    LiberoFlowPolicyBase,
    build_libero_embodiment,
    libero_demonstration_bounds,
)
from halo.robotics.schema import PolicyFingerprints, RobotTrajectory

# Hashed into the processor fingerprint; bumped when the binding builds its inputs another way.
_INPUTS_CONVENTION = "halo-gem4-flow-libero-inputs/1"
# Whether a freshly built expert reads the release's action head output beside its Gemma states.
GEM4_FLOW_ACTION_HEAD_FEATURES = True


def gem4_flow_embodiment(record: Mapping[str, Any]) -> dict[str, Any]:
    """How the binding shows LIBERO to the expert a conditioning ``record`` describes, as every rollout's provenance
    records it: the shared conversion, GEM-4's frame inputs and frame size, the action path, and the release's suite
    and domain row, so a run on another suite's scenes reads as a transfer."""
    return {
        **build_libero_embodiment(list(GEM4_LIBERO_CAMERA_FOR.items())),
        "action_path": "flow_expert",
        "release_suite": record["release_suite"],
        "domain_id": record["domain_id"],
        "frame_size": LIBERO_FRAME_SIZE,
    }


def gem4_flow_libero_fingerprints(directory: str | Path, record: Mapping[str, Any]) -> PolicyFingerprints:
    """The files a decision samples with, from the expert ``directory`` and its conditioning ``record``: the sha256 of
    the expert's weights and config beside the release's identity; of how the binding builds the inputs (the
    tokenizer, the read layer, the head's output, the domain row and the embodiment); and of the release's statistics
    and the expert's bounds. A trainer loading the same expert computes the same three."""
    directory = Path(directory)
    files = {name: file_sha256(directory / name) for name in (FLOW_HEADS_FILE, "config.json")}
    processing = {
        "convention": _INPUTS_CONVENTION,
        **{key: record[key] for key in ("tokenizer_sha256", "feature_layer", "action_head_features", "domain_id")},
        "embodiment": gem4_flow_embodiment(record),
    }
    statistics = {
        name: record[name]
        for name in ("release_proprio_bounds", "release_action_bounds", "proprio_bounds", "action_bounds")
    }
    return PolicyFingerprints(
        checkpoint=sha256_hex(canonical_json({"files": files, "release": record["release"]})),
        processor=sha256_hex(canonical_json(processing)),
        normalization=sha256_hex(canonical_json(statistics)),
    )


def gem4_flow_numerics(policy: FlowExpertPolicy, *, batch_size: int) -> dict[str, Any]:
    """How a forward on ``batch_size`` rows computes a decision's path and densities: the
    :func:`~halo.robotics.policies.inference_numerics.flow_expert_numerics` of the release's two towers."""
    config = policy.backbone.config
    attention = {"text": config.text_config._attn_implementation, "vision": config.vision_config._attn_implementation}
    return flow_expert_numerics(policy, batch_size=batch_size, attention=attention)


class Gem4FlowLiberoPolicy(LiberoFlowPolicyBase):
    """GEM-4's flow expert on native LIBERO: the shared LIBERO payload, which the worker builds into GEM-4's inputs,
    and an answer of the denoised chunk and its path over latents of the chunk by LIBERO's 7-D action."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        tensors: TensorStore,
        *,
        config: FlowExpertConfig,
        record: Mapping[str, Any],
        fingerprints: PolicyFingerprints,
    ):
        if config.action_dim != self.action_spec.dim:
            raise ValueError(
                f"Gem4FlowLiberoPolicy decodes LIBERO's {self.action_spec.dim}-D actions; this expert denoises "
                f"{config.action_dim}-D ones"
            )
        super().__init__(
            policy_id,
            images,
            tensors,
            embodiment_adapter=gem4_flow_embodiment(record),
            fingerprints=fingerprints,
            latent_shape=(config.chunk_size, config.action_dim),
        )


def _load_libero_release(name: str, revision: str | None, **load) -> tuple[str, LiberoRelease, Gem4Policy]:
    """The directory of the release ``name`` names at ``revision``, the release it is, and its policy loaded with
    ``load`` through :func:`load_native_libero_gem4`."""
    release_dir = resolve_gem4_release_dir(name, revision)
    backbone, release = load_native_libero_gem4(release_dir, **load)
    return release_dir, release, backbone


class Gem4LiberoFlowFamily(LiberoFlowFamilyBase):
    """GEM-4's flow expert over a LIBERO release, frozen and loaded as released: the backbone reads the state under the
    release's statistics on its own domain row, and the expert reads Gemma's states after the last layer that computes
    its own keys and values, joined by the action head's output, beside the state and actions under the bounds of the
    training demonstrations. A saved expert is named by its directory, and loads over the release its record names;
    no save writes a trained release."""

    name = "gem4"
    record_format = CONDITIONING_FORMAT
    binding_class = Gem4FlowLiberoPolicy
    expert_config_class = FlowExpertConfig
    saves_trained_backbone = False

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
        release_dir, release, backbone = _load_libero_release(
            model_name, revision, dtype=dtype, device=device, attn_implementation=attn_implementation
        )
        state_bounds, action_bounds = libero_demonstration_bounds(demonstrations)
        text_config = backbone.config.text_config
        adapter = Gem4ConditioningAdapter(
            backbone.config,
            load_gem4_tokenizer(release_dir),
            release,
            # After the last layer that computes its own keys and values; later layers reuse earlier ones'.
            feature_layer=text_config.num_hidden_layers - text_config.num_kv_shared_layers,
            action_head_features=GEM4_FLOW_ACTION_HEAD_FEATURES,
            proprio_bounds=state_bounds,
            action_bounds=action_bounds,
        )
        policy = build_gem4_flow_policy(backbone, adapter, expert_config)
        policy.backbone.requires_grad_(False)
        return policy

    def observations(
        self, policy: FlowExpertPolicy, *, device: str | torch.device
    ) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]:
        return functools.partial(build_gem4_flow_observations, policy.adapter, device=device)

    def action_normalizer(self, policy: FlowExpertPolicy) -> Callable[[torch.Tensor], torch.Tensor]:
        return policy.adapter.normalize_actions

    def processing_class(self, policy: FlowExpertPolicy) -> Any:
        return policy.adapter.tokenizer

    def save_expert(
        self, policy: FlowExpertPolicy, directory: str | Path, *, model_name: str, model_revision: str | None
    ) -> Path:
        release_dir = resolve_gem4_release_dir(model_name, model_revision)
        identity = gem4_release_identity(release_dir, name=model_name, revision=model_revision)
        return save_gem4_flow_expert(policy, directory, release=identity)

    def backbone_source(self, checkpoint_dir: str | Path) -> tuple[str, str | None]:
        release = read_flow_expert_record(checkpoint_dir, CONDITIONING_FORMAT)["release"]
        return release["name"], release["revision"]

    def backbone_model_type(self, checkpoint_dir: str | Path) -> str:
        """Every expert of this family sits on a GEM-4-VLA release."""
        return Gem4Policy.config_class.model_type

    def load(
        self, model: str | Path, *, device: str | torch.device, dtype: torch.dtype | None = None
    ) -> tuple[FlowExpertPolicy, Path]:
        directory = self.resolve(model)
        record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
        saved, attention = record["release"], record["backbone_attn_implementation"]
        release_dir, release, backbone = _load_libero_release(
            saved["name"],
            saved["revision"],
            dtype=getattr(torch, record["backbone_dtype"]),
            device=device,
            attn_implementation={"text_config": attention["text"], "vision_config": attention["vision"]},
        )
        identity = gem4_release_identity(release_dir, name=saved["name"], revision=saved["revision"])
        policy = load_gem4_flow_expert(directory, backbone, load_gem4_tokenizer(release_dir), release, identity).eval()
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
    ) -> Gem4FlowLiberoPolicy:
        record = read_flow_expert_record(checkpoint_dir, CONDITIONING_FORMAT)
        return Gem4FlowLiberoPolicy(
            f"gem4_flow:{model}",
            images,
            tensors,
            config=policy.config,
            record=record,
            fingerprints=gem4_flow_libero_fingerprints(checkpoint_dir, record),
        )

    def numerics(self, policy: FlowExpertPolicy, *, batch_size: int) -> dict[str, Any]:
        return gem4_flow_numerics(policy, batch_size=batch_size)
