"""The LIBERO flow families: each roster entry is a whole family with its own record format, a saved expert resolves
to the family its record names, and an expert config takes only its int sizes at LIBERO's action width."""

import json

import pytest
import torch
from transformers import AutoModelForImageTextToText

from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, read_flow_expert_record
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.libero_flow_families import (
    LIBERO_FLOW_FAMILIES,
    require_libero_flow_family,
    resolve_libero_flow_family,
)
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase, build_libero_flow_expert_config
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase, build_libero_window_rows
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT, save_vlm_flow_expert
from halo.robotics.policies.vlm_conditioning.libero import vlm_flow_libero_fingerprints
from tests.common.gem4_policy import TINY_LIBERO_RELEASE_META, patch_tiny_flow_release_loads, write_release_dir
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.tiny_vlm_backbones import save_tiny_vlm_backbone, tiny_vlm_flow_policy


def test_each_family_is_whole_and_writes_its_own_record_format():
    assert LIBERO_FLOW_FAMILIES, "no LIBERO flow family is registered"
    for name, family in LIBERO_FLOW_FAMILIES.items():
        assert isinstance(family, LiberoFlowFamilyBase) and family.name == name
        assert issubclass(family.binding_class, LiberoFlowPolicyBase)
        assert issubclass(family.expert_config_class, FlowExpertConfig)
    formats = [family.record_format for family in LIBERO_FLOW_FAMILIES.values()]
    assert len(set(formats)) == len(formats)
    with pytest.raises(
        ValueError, match=r"no LIBERO flow family is named 'nope'; .* holds \['gem4', 'vlm', 'vlm_command'\]"
    ):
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


@pytest.mark.parametrize("name", sorted(LIBERO_FLOW_FAMILIES))
def test_a_family_resolves_its_own_record_and_refuses_another_family_s(name, tmp_path):
    family = LIBERO_FLOW_FAMILIES[name]
    for other in LIBERO_FLOW_FAMILIES.values():
        directory = tmp_path / other.name
        directory.mkdir()
        (directory / FLOW_EXPERT_RECORD_FILE).write_text(json.dumps({"format": other.record_format}))
        if other is family:
            assert family.resolve(directory) == directory
            continue
        with pytest.raises(
            ValueError, match=f"holds a '{other.record_format}' flow expert, not a {family.record_format}"
        ):
            family.resolve(directory)


def _tiny_vlm_backbone(tmp_path, monkeypatch) -> str:
    return str(save_tiny_vlm_backbone(tmp_path / "backbone"))


def _tiny_gem4_release(tmp_path, monkeypatch) -> str:
    patch_tiny_flow_release_loads(monkeypatch)
    return str(write_release_dir(tmp_path / "release", TINY_LIBERO_RELEASE_META))


# A tiny backbone of each family, by name, saved where its build_policy loads it from.
_TINY_BACKBONES = {"vlm": _tiny_vlm_backbone, "vlm_command": _tiny_vlm_backbone, "gem4": _tiny_gem4_release}


def _built(name: str, tmp_path, monkeypatch):
    """The family ``name``, a fresh policy of it over its tiny backbone built as libero_flow_sft.py builds one from a
    LIBERO-Object train split, that backbone's name, and payload rows of two of the split's decisions."""
    family = LIBERO_FLOW_FAMILIES[name]
    model_name = _TINY_BACKBONES[name](tmp_path, monkeypatch)
    # Square frames, which the VLM family's processor takes whole.
    _, manifests = ingest_lerobot_libero(tmp_path, "libero_object", frame_shape=(16, 16, 3))
    store = TrajectoryStore(tmp_path / "store")
    sizes = {"hidden_size": 32, "num_layers": 1, "num_heads": 2}
    policy = family.build_policy(
        model_name,
        build_libero_flow_expert_config(family.expert_config_class, sizes),
        revision=None,
        attn_implementation="eager",
        dtype=torch.float32,
        device="cpu",
        demonstrations=read_split(store, manifests["train"]),
    )
    windows = build_split_windows(
        store, {"train": manifests["train"]}, policy_class=family.binding_class, chunk_len=policy.config.chunk_size
    )["train"][:2]
    return family, policy, model_name, build_libero_window_rows(store.images, windows)


@pytest.mark.parametrize("name", sorted(LIBERO_FLOW_FAMILIES))
def test_the_action_expert_scope_holds_what_sft_trains_and_leaves_the_value_head_apart(name, tmp_path, monkeypatch):
    """An RL update's action-expert scope trains exactly the parameters a family's SFT policy trains over its frozen
    backbone, and none of a value head's."""
    _, policy, _, _ = _built(name, tmp_path, monkeypatch)
    scoped = {
        f"{module}.{parameter}"
        for module in type(policy).ACTION_EXPERT_MODULES
        for parameter, _ in getattr(policy, module).named_parameters()
    }
    trained = {parameter for parameter, tensor in policy.named_parameters() if tensor.requires_grad}
    assert trained and trained == scoped
    policy.attach_value_head()
    value_head = {parameter for parameter, _ in policy.named_parameters() if parameter.startswith("value_head.")}
    assert value_head and not value_head & scoped


@pytest.mark.parametrize("name", sorted(LIBERO_FLOW_FAMILIES))
def test_an_updated_expert_saved_over_its_backbone_source_reloads_and_acts_identically(name, tmp_path, monkeypatch):
    """A round saves its updated expert through save_expert over the backbone its record names: the record is the
    first one's, and the reload computes the updated expert's conditioning and velocities bit for bit."""
    family, policy, model_name, rows = _built(name, tmp_path, monkeypatch)
    first = family.save_expert(policy, tmp_path / "round-0", model_name=model_name, model_revision=None)
    source = family.backbone_source(first)
    assert source == (model_name, None)
    with torch.no_grad():
        for parameter in policy.expert.parameters():
            parameter.add_(0.01 * torch.randn(parameter.shape, generator=torch.Generator().manual_seed(1)))
    second = family.save_expert(policy, tmp_path / "round-1", model_name=source[0], model_revision=source[1])
    assert read_flow_expert_record(second, family.record_format) == read_flow_expert_record(
        first, family.record_format
    )
    reloaded, directory = family.load(second, device="cpu")
    assert directory == second
    policy.eval()
    noise = torch.randn(
        2, policy.config.chunk_size, policy.config.action_dim, generator=torch.Generator().manual_seed(2)
    )
    timesteps = torch.tensor([0.3, 0.8])
    with torch.no_grad():
        updated = policy.velocity(
            noise, timesteps, policy.encode_observation(family.observations(policy, device="cpu")(rows))
        )
        loaded = reloaded.velocity(
            noise, timesteps, reloaded.encode_observation(family.observations(reloaded, device="cpu")(rows))
        )
    assert torch.equal(updated, loaded)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
