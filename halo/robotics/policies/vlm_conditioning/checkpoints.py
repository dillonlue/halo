"""A VLM flow expert's backbone as a run loads it, and the trained expert, with its value head when it has one, saved
beside everything it trained under: the adapter's record, the backbone's identity and numerics, and its own dtype. It
loads back over a backbone and processor only when they would condition it the same way."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel, ProcessorMixin

from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.policies.fingerprints import weights_fingerprint
from halo.robotics.policies.flow_expert.checkpoints import (
    differing_record_keys,
    flow_heads_dtype,
    load_flow_heads,
    read_flow_expert_record,
    save_flow_expert,
)
from halo.robotics.policies.flow_expert.conditioning import CommandConditioningAdapterBase
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.vlm_conditioning.adapter import FlowChatPrompt, VlmConditioningAdapter

# Bumped when the conditioning record changes meaning, so an older record is refused instead of misread.
CONDITIONING_FORMAT = "halo-vlm-flow-expert/3"


def _backbone_record(backbone: PreTrainedModel, name: str, revision: str | None) -> dict[str, Any]:
    """COLLECTIVE under an FSDP2 wrap. The backbone's name and revision as given, the fingerprint of its weights, the
    dtype they hold and each tower's attention kernel."""
    config = backbone.config
    return {
        "name": name,
        "revision": revision,
        "weights_sha256": weights_fingerprint(backbone),
        "dtype": str(backbone.dtype).removeprefix("torch."),
        "attn_implementation": {
            "text": config.get_text_config()._attn_implementation,
            "vision": config.vision_config._attn_implementation,
        },
    }


def save_vlm_flow_expert(
    policy: FlowExpertPolicy, directory: str | Path, *, backbone_name: str, backbone_revision: str | None
) -> Path:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Writes every weight outside the backbone (the expert's
    and any value head's) at their dtype, the ``FlowExpertConfig`` and ``conditioning.json`` into ``directory`` and
    returns it. The record holds the adapter's :meth:`~VlmConditioningAdapter.to_json_dict`, the backbone's
    ``backbone_name`` and ``backbone_revision``, a fingerprint of its weights as they are now and its numerics. A
    backbone that trained is fingerprinted as trained, so it is saved and loaded back on its own. Raises for another
    adapter, a command adapter's among them."""
    if not isinstance(policy.adapter, VlmConditioningAdapter):
        raise ValueError(f"save_vlm_flow_expert saves a VlmConditioningAdapter's expert, got {type(policy.adapter)}")
    if isinstance(policy.adapter, CommandConditioningAdapterBase):
        raise ValueError(
            f"save_vlm_flow_expert writes the {CONDITIONING_FORMAT} record, which holds no tool schema, feedback line "
            "or span bound, so it would load a command expert as a plain one; a command expert has no save path "
            "until #114 adds its record"
        )
    return save_flow_expert(
        policy,
        directory,
        lambda: {
            "format": CONDITIONING_FORMAT,
            **policy.adapter.to_json_dict(),
            "backbone": _backbone_record(policy.backbone, backbone_name, backbone_revision),
            "flow_heads_dtype": flow_heads_dtype(policy),
        },
    )


def load_vlm_backbone(
    name: str,
    *,
    revision: str | None,
    dtype: torch.dtype,
    attn_implementation: str | Mapping[str, str] | None,
    device: str | torch.device,
) -> tuple[PreTrainedModel, ProcessorMixin]:
    """A VLM flow expert's backbone and processor: ``name`` at ``revision``, every parameter at ``dtype``, with
    ``attn_implementation`` (one kernel, or one per sub-config as ``{"text_config": ..., "vision_config": ...}``), on
    ``device`` and finalized."""
    backbone = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, dtype=dtype, attn_implementation=attn_implementation
    ).to(device)
    cast_parameters_to_run_dtype(backbone, dtype)
    finalize_loaded_model(backbone)
    return backbone, AutoProcessor.from_pretrained(name, revision=revision)


def load_vlm_flow_expert(
    directory: str | Path, backbone: PreTrainedModel, processor: ProcessorMixin
) -> FlowExpertPolicy:
    """The policy :func:`save_vlm_flow_expert` wrote, over ``backbone`` and ``processor``: the adapter takes the saved
    bounds and prompt, and the expert and value head their saved dtype, on the backbone's device. Raises, naming the
    keys, when the record is of another format, when the saved weights are not exactly the rebuilt policy's outside
    the backbone, or when this backbone and processor would condition the expert otherwise than in training: other
    weights, dtype or attention, another model type, family setting, read layer or width, another processor or
    another rendering of a decision."""
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    saved = record["backbone"]
    adapter = VlmConditioningAdapter(
        backbone.config,
        processor,
        FlowChatPrompt.from_json_dict(record["prompt"]),
        proprio_bounds=BoundsQ99.from_stats_block(record["proprio_bounds"]),
        action_bounds=BoundsQ99.from_stats_block(record["action_bounds"]),
        max_length=record["max_length"],
    )
    rebuilt = {
        "format": CONDITIONING_FORMAT,
        **adapter.to_json_dict(),
        "backbone": _backbone_record(backbone, saved["name"], saved["revision"]),
        "flow_heads_dtype": record["flow_heads_dtype"],
    }
    differing = differing_record_keys(record, rebuilt, nested=("backbone",))
    if differing:
        raise ValueError(
            f"load_vlm_flow_expert: this backbone and processor would condition the expert in {directory} otherwise "
            f"than it trained, in {differing}: load {saved['name']}@{saved['revision']} with the weights it was saved "
            f"over, at {saved['dtype']} under {saved['attn_implementation']}, and its processor"
        )
    policy = FlowExpertPolicy(FlowExpertConfig.from_pretrained(directory), backbone, adapter)
    return load_flow_heads(policy, directory, getattr(torch, record["flow_heads_dtype"]))
