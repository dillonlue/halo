"""A VLM flow expert's backbone as a run loads it, and the trained expert, with its value head when it has one, saved
beside everything it trained under: the adapter's record, the backbone's identity and numerics, and its own dtype. It
loads back over a backbone and processor only when they would condition it the same way."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel, ProcessorMixin

from halo.checkpoint.config_export import save_model_config
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.policies.fingerprints import weights_fingerprint
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.libero_flow_family import FLOW_EXPERT_RECORD_FILE
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.vlm_conditioning.adapter import FlowChatPrompt, VlmConditioningAdapter
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.dtensor import gather_full_tensors
from halo.runtime.filesystem import is_fs_save_rank

# Every weight outside the backbone: the expert's, and the value head's when the policy has one.
FLOW_HEADS_FILE = "flow_heads.safetensors"
# Bumped when the conditioning record changes meaning, so an older record is refused instead of misread.
CONDITIONING_FORMAT = "halo-vlm-flow-expert/3"


def _is_flow_head(name: str) -> bool:
    return not name.startswith("backbone.")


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


def _heads_dtype(policy: FlowExpertPolicy) -> str:
    """The one dtype every parameter outside the backbone holds; raises on a mix, which no load could rebuild."""
    dtypes = {parameter.dtype for name, parameter in policy.named_parameters() if _is_flow_head(name)}
    if len(dtypes) != 1:
        raise ValueError(
            f"save_vlm_flow_expert: the expert and value head hold several dtypes, {sorted(map(str, dtypes))}"
        )
    return str(dtypes.pop()).removeprefix("torch.")


def save_vlm_flow_expert(
    policy: FlowExpertPolicy, directory: str | Path, *, backbone_name: str, backbone_revision: str | None
) -> Path:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Writes every weight outside the backbone (the expert's
    and any value head's) at their dtype, the ``FlowExpertConfig`` and ``conditioning.json`` into ``directory`` and
    returns it. The record holds the adapter's :meth:`~VlmConditioningAdapter.to_json_dict`, the backbone's
    ``backbone_name`` and ``backbone_revision``, a fingerprint of its weights as they are now and its numerics. A
    backbone that trained is fingerprinted as trained, so it is saved and loaded back on its own. Raises for another
    adapter."""
    if not isinstance(policy.adapter, VlmConditioningAdapter):
        raise ValueError(f"save_vlm_flow_expert saves a VlmConditioningAdapter's expert, got {type(policy.adapter)}")
    reshard_fsdp2_modules(policy)
    save_rank = is_fs_save_rank()
    heads = gather_full_tensors(
        ((name, tensor) for name, tensor in policy.state_dict().items() if _is_flow_head(name)), retain=save_rank
    )
    record = {
        "format": CONDITIONING_FORMAT,
        **policy.adapter.to_json_dict(),
        "backbone": _backbone_record(policy.backbone, backbone_name, backbone_revision),
        "flow_heads_dtype": _heads_dtype(policy),
    }
    directory = Path(directory)
    with barrier_on_exit(f"Writing the flow expert to {directory}"):
        if save_rank:
            directory.mkdir(parents=True, exist_ok=True)
            save_file({name: tensor.contiguous() for name, tensor in heads.items()}, directory / FLOW_HEADS_FILE)
            save_model_config(policy, str(directory))
            (directory / FLOW_EXPERT_RECORD_FILE).write_text(json.dumps(record, indent=1, sort_keys=True))
    return directory


def read_vlm_flow_record(directory: str | Path) -> dict[str, Any]:
    """The conditioning record :func:`save_vlm_flow_expert` wrote into ``directory``; raises for another format."""
    path = Path(directory) / FLOW_EXPERT_RECORD_FILE
    record = json.loads(path.read_text())
    if record.get("format") != CONDITIONING_FORMAT:
        raise ValueError(f"{path} is not a {CONDITIONING_FORMAT} record")
    return record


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
    directory = Path(directory)
    record = read_vlm_flow_record(directory)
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
    # Round-tripped through JSON, so tuples compare as the lists the record holds.
    rebuilt = json.loads(json.dumps(rebuilt))
    differing = [
        key
        for key in sorted(record.keys() | rebuilt.keys())
        if key != "backbone" and record.get(key) != rebuilt.get(key)
    ]
    differing += [
        f"backbone.{key}"
        for key in sorted(saved.keys() | rebuilt["backbone"].keys())
        if saved.get(key) != rebuilt["backbone"].get(key)
    ]
    if differing:
        raise ValueError(
            f"load_vlm_flow_expert: this backbone and processor would condition the expert in {directory} otherwise "
            f"than it trained, in {differing}: load {saved['name']}@{saved['revision']} with the weights it was saved "
            f"over, at {saved['dtype']} under {saved['attn_implementation']}, and its processor"
        )
    policy = FlowExpertPolicy(FlowExpertConfig.from_pretrained(directory), backbone, adapter)
    weights = load_file(directory / FLOW_HEADS_FILE)
    expected = {name for name in policy.state_dict() if _is_flow_head(name)}
    if weights.keys() != expected:
        raise ValueError(
            f"load_vlm_flow_expert: {directory / FLOW_HEADS_FILE} holds {sorted(weights.keys() - expected)} beyond "
            f"and lacks {sorted(expected - weights.keys())} of the policy its config rebuilds"
        )
    dtype = getattr(torch, record["flow_heads_dtype"])
    device = next(backbone.parameters()).device
    for name, module in policy.named_children():
        if name != "backbone":
            module.to(device=device, dtype=dtype)
    policy.load_state_dict(weights, strict=False)
    return policy
