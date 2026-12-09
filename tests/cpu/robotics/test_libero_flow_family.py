"""The LIBERO flow families: each roster entry is a whole family with its own record format, a saved expert resolves
to the family its record names, and an expert config takes only its int sizes at LIBERO's action width."""

import json

import pytest
import torch
from transformers import AutoModelForImageTextToText

from halo.robotics.artifacts import ImageStore, TensorStore
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, read_flow_expert_record
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.libero_flow_families import (
    LIBERO_FLOW_FAMILIES,
    require_libero_flow_family,
    resolve_libero_flow_family,
)
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase, build_libero_flow_expert_config
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT, save_vlm_flow_expert
from halo.robotics.policies.vlm_conditioning.libero import vlm_flow_libero_fingerprints
from tests.common.tiny_vlm_backbones import save_tiny_vlm_backbone, tiny_vlm_flow_policy


def test_each_family_is_whole_and_writes_its_own_record_format():
    assert LIBERO_FLOW_FAMILIES, "no LIBERO flow family is registered"
    for name, family in LIBERO_FLOW_FAMILIES.items():
        assert isinstance(family, LiberoFlowFamilyBase) and family.name == name
        assert issubclass(family.binding_class, LiberoFlowPolicyBase)
        assert issubclass(family.expert_config_class, FlowExpertConfig)
    formats = [family.record_format for family in LIBERO_FLOW_FAMILIES.values()]
    assert len(set(formats)) == len(formats)
    with pytest.raises(ValueError, match=r"no LIBERO flow family is named 'nope'; .* holds \['vlm'"):
        require_libero_flow_family("nope")


def test_a_saved_expert_resolves_to_the_family_its_record_names(tmp_path):
    directory = save_vlm_flow_expert(
        tiny_vlm_flow_policy("qwen3_5"), tmp_path / "expert", backbone_name="tiny", backbone_revision=None
    )
    assert resolve_libero_flow_family(directory) is LIBERO_FLOW_FAMILIES["vlm"]
    record = directory / FLOW_EXPERT_RECORD_FILE
    record.write_text(json.dumps({**json.loads(record.read_text()), "format": "halo-other-flow-expert/1"}))
    with pytest.raises(ValueError, match="holds a 'halo-other-flow-expert/1' flow expert; .* write"):
        resolve_libero_flow_family(directory)
    record.unlink()
    with pytest.raises(ValueError, match=f"holds no {FLOW_EXPERT_RECORD_FILE}"):
        resolve_libero_flow_family(directory)


def test_a_saved_expert_loads_at_its_saved_dtypes_or_one_cast_and_binds_as_rollouts_record(tmp_path):
    family = LIBERO_FLOW_FAMILIES["vlm"]
    backbone_dir = save_tiny_vlm_backbone(tmp_path / "backbone")
    policy = tiny_vlm_flow_policy("qwen3_5")
    policy.backbone = AutoModelForImageTextToText.from_pretrained(backbone_dir, attn_implementation="eager")
    directory = save_vlm_flow_expert(
        policy, tmp_path / "expert", backbone_name=str(backbone_dir), backbone_revision=None
    )
    assert family.resolve(str(directory)) == directory
    loaded, checkpoint_dir = family.load(str(directory), device="cpu")
    assert checkpoint_dir == directory and not loaded.training
    assert {p.dtype for p in loaded.parameters()} == {torch.float32}
    for name, tensor in policy.expert.state_dict().items():
        assert torch.equal(loaded.expert.state_dict()[name], tensor), name
    cast, _ = family.load(str(directory), device="cpu", dtype=torch.bfloat16)
    assert {p.dtype for p in cast.parameters()} == {torch.bfloat16}
    binding = family.binding(
        str(directory), loaded, checkpoint_dir, ImageStore(tmp_path / "i"), TensorStore(tmp_path / "t")
    )
    assert isinstance(binding, family.binding_class)
    assert binding.fingerprints == vlm_flow_libero_fingerprints(
        directory, read_flow_expert_record(directory, CONDITIONING_FORMAT)
    )
    assert family.numerics(loaded, batch_size=4)["batch_size"] == 4
    with pytest.raises(ValueError, match="holds no conditioning.json"):
        family.resolve(str(tmp_path / "nowhere"))


class _WiderConfig(FlowExpertConfig):
    model_type = "wider_flow_expert"

    feature_layer: int = 3


def test_an_expert_config_takes_its_int_sizes_at_libero_s_action_width():
    config = build_libero_flow_expert_config(_WiderConfig, {"chunk_size": 4, "feature_layer": 7})
    assert (config.chunk_size, config.feature_layer, config.action_dim) == (4, 7, 7)
    for key in ("chunk_sise", "action_dim", "min_period", "value_head"):
        with pytest.raises(ValueError, match=rf"sets _WiderConfig's sizes .* got \['{key}'\]"):
            build_libero_flow_expert_config(_WiderConfig, {key: 8})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
