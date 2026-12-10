"""A VLM flow expert's backbone as a run loads it, and the trained expert, with its value head when it has one, saved
beside everything it trained under: the adapter's record, the backbone's identity and numerics, and its own dtype. A
backbone that trained is saved inside the expert's directory, with what it derives from. The expert loads back over a
backbone and processor only when they would condition it the same way."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel, ProcessorMixin

from halo.checkpoint.config_export import save_model_config
from halo.checkpoint.format import SAFETENSORS_METADATA, SAFETENSORS_WEIGHTS_FILE
from halo.checkpoint.hub_layout import revert_to_load_layout
from halo.distributed.fsdp import reshard_fsdp2_modules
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
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.dtensor import gather_full_tensors
from halo.runtime.filesystem import is_fs_save_rank

# Bumped when the conditioning record changes meaning, so an older record is refused instead of misread.
CONDITIONING_FORMAT = "halo-vlm-flow-expert/3"
# The directory inside a saved expert that holds the backbone saved with it; its record names it by this relative path.
SAVED_BACKBONE_DIR = "backbone"
# The record entries of an expert saved with its backbone, which no loaded backbone or processor can rebuild.
_SAVED_BACKBONE_KEYS = ("processor", "derived_from")


def has_saved_backbone(record: Mapping[str, Any]) -> bool:
    """Whether ``record`` names a backbone saved inside its expert's directory, which only such a record's
    ``derived_from`` marks: a name recorded without it, a Hub name included, loads as given."""
    return "derived_from" in record


def resolve_backbone_source(directory: str | Path, record: Mapping[str, Any]) -> tuple[str, str | None]:
    """The name and revision the backbone of the expert saved in ``directory`` under ``record`` loads from: for a
    backbone saved with the expert, the path its record names, joined to ``directory``; else the name and revision as
    recorded."""
    backbone = record["backbone"]
    name = str(Path(directory) / backbone["name"]) if has_saved_backbone(record) else backbone["name"]
    return name, backbone["revision"]


def resolve_processor_source(record: Mapping[str, Any]) -> tuple[str, str | None]:
    """The name and revision the processor of the expert ``record`` describes loads from: for a backbone saved with the
    expert, the release it derives from, since a processor never trains; else the backbone's own."""
    source = record["processor"] if has_saved_backbone(record) else record["backbone"]
    return source["name"], source["revision"]


def build_derived_from(record: Mapping[str, Any], expert_checkpoint: str) -> dict[str, Any]:
    """What an expert saved with its backbone derives from: the backbone's name, revision and weights fingerprint as
    ``record``, its parent expert's, names them, and ``expert_checkpoint``, that parent's checkpoint fingerprint as the
    rollouts sampled from it record it."""
    backbone = record["backbone"]
    return {
        "backbone": {key: backbone[key] for key in ("name", "revision", "weights_sha256")},
        "expert_checkpoint": expert_checkpoint,
    }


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


def _save_backbone(policy: FlowExpertPolicy, directory: Path) -> None:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Writes the backbone's weights, gathered whole at the dtype
    they hold, and its config into ``directory`` as ``save_pretrained`` lays them out: one safetensors file under the
    release's key names, the load's renames reverted, holding a tied parameter once. The filesystem's save rank writes,
    as for the expert, so each node holds a copy where the filesystem is not shared, which ``save_pretrained`` would
    write on global rank 0 alone."""
    reshard_fsdp2_modules(policy)
    backbone = policy.backbone
    kept = {name for name, _ in backbone.named_parameters()} | {name for name, _ in backbone.named_buffers()}
    save_rank = is_fs_save_rank()
    weights = gather_full_tensors(
        ((name, tensor) for name, tensor in backbone.state_dict().items() if name in kept), retain=save_rank
    )
    with barrier_on_exit(f"Writing the trained backbone to {directory}"):
        if save_rank:
            directory.mkdir(parents=True, exist_ok=True)
            save_file(
                {name: tensor.contiguous() for name, tensor in revert_to_load_layout(backbone, weights).items()},
                directory / SAFETENSORS_WEIGHTS_FILE,
                metadata=SAFETENSORS_METADATA,
            )
            save_model_config(backbone, str(directory))


def save_vlm_flow_expert(
    policy: FlowExpertPolicy,
    directory: str | Path,
    *,
    backbone_name: str,
    backbone_revision: str | None,
    derived_from: Mapping[str, Any] | None = None,
) -> Path:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Writes every weight outside the backbone (the expert's
    and any value head's) at their dtype, the ``FlowExpertConfig`` and ``conditioning.json`` into ``directory`` and
    returns it. The record holds the adapter's :meth:`~VlmConditioningAdapter.to_json_dict`, the backbone's name and
    revision, a fingerprint of its weights as they are now, its numerics and the heads' dtype.

    ``backbone_name`` at ``backbone_revision`` is the release the backbone was loaded from or, once trained, derives
    from. Without ``derived_from`` the backbone is the one that release loads, and the record names it there. With it,
    from :func:`build_derived_from`, the backbone is saved with the expert: its weights are first written into
    :data:`SAVED_BACKBONE_DIR`, which the record names, and the record adds ``derived_from`` and, as the processor's
    source, the release. Raises for another adapter, a command adapter's among them."""
    if not isinstance(policy.adapter, VlmConditioningAdapter):
        raise ValueError(f"save_vlm_flow_expert saves a VlmConditioningAdapter's expert, got {type(policy.adapter)}")
    if isinstance(policy.adapter, CommandConditioningAdapterBase):
        raise ValueError(
            f"save_vlm_flow_expert writes the {CONDITIONING_FORMAT} record, which holds no tool schema, feedback line "
            "or span bound, so it would load a command expert as a plain one; a command expert has no save path "
            "until #114 adds its record"
        )
    directory = Path(directory)
    source, lineage = (backbone_name, backbone_revision), {}
    if derived_from is not None:
        _save_backbone(policy, directory / SAVED_BACKBONE_DIR)
        source = (SAVED_BACKBONE_DIR, None)
        lineage = {
            "processor": {"name": backbone_name, "revision": backbone_revision},
            "derived_from": dict(derived_from),
        }
    return save_flow_expert(
        policy,
        directory,
        lambda: {
            "format": CONDITIONING_FORMAT,
            **policy.adapter.to_json_dict(),
            "backbone": _backbone_record(policy.backbone, *source),
            "flow_heads_dtype": flow_heads_dtype(policy),
            **lineage,
        },
    )


def load_vlm_backbone(
    name: str,
    *,
    revision: str | None,
    dtype: torch.dtype,
    attn_implementation: str | Mapping[str, str] | None,
    device: str | torch.device,
    processor_source: tuple[str, str | None] | None = None,
) -> tuple[PreTrainedModel, ProcessorMixin]:
    """A VLM flow expert's backbone and processor: ``name`` at ``revision``, every parameter at ``dtype``, with
    ``attn_implementation`` (one kernel, or one per sub-config as ``{"text_config": ..., "vision_config": ...}``), on
    ``device`` and finalized; the processor is ``name``'s, or the name and revision ``processor_source`` gives."""
    backbone = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, dtype=dtype, attn_implementation=attn_implementation
    ).to(device)
    cast_parameters_to_run_dtype(backbone, dtype)
    finalize_loaded_model(backbone)
    processor_name, processor_revision = processor_source or (name, revision)
    return backbone, AutoProcessor.from_pretrained(processor_name, revision=processor_revision)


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
        **({key: record[key] for key in _SAVED_BACKBONE_KEYS} if has_saved_backbone(record) else {}),
    }
    differing = differing_record_keys(record, rebuilt, nested=("backbone",))
    if differing:
        name, revision = resolve_backbone_source(directory, record)
        raise ValueError(
            f"load_vlm_flow_expert: this backbone and processor would condition the expert in {directory} otherwise "
            f"than it trained, in {differing}: load {name}@{revision} with the weights it was saved over, at "
            f"{saved['dtype']} under {saved['attn_implementation']}, and its processor"
        )
    policy = FlowExpertPolicy(FlowExpertConfig.from_pretrained(directory), backbone, adapter)
    return load_flow_heads(policy, directory, getattr(torch, record["flow_heads_dtype"]))
