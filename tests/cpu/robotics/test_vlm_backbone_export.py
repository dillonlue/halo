"""An update of a VLM flow expert that trained its backbone, saved with the backbone inside the expert's directory, on
tiny towers under each release's own config and processor: the reload is the trained policy bit for bit, a changed
byte of the saved backbone is refused, two FSDP2 ranks save it whole, the record names what it derives from, nothing
dangles once the parent is deleted, and an update over a frozen backbone saves as it always has."""

import json
import shutil
import struct
from pathlib import Path

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from halo.checkpoint.format import SAFETENSORS_WEIGHTS_FILE
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.robotics.artifacts import ImageStore, file_sha256
from halo.robotics.policies.distributions.flow_sde import rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.fingerprints import weights_fingerprint
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, read_flow_expert_record
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase
from halo.robotics.policies.normalization import denormalize
from halo.robotics.policies.vlm_conditioning import libero as vlm_libero
from halo.robotics.policies.vlm_conditioning.checkpoints import (
    BACKBONE_FILE_SHA256,
    CONDITIONING_FORMAT,
    SAVED_BACKBONE_DIR,
)
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import vlm_flow_libero_fingerprints
from halo.robotics.rl.trainable_scope import apply_trainable_scope
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_vlm_backbones import (
    LIBERO_ACTION_BOUNDS,
    LIBERO_ACTION_DIM,
    libero_rows,
    save_tiny_vlm_flow_expert,
)

FAMILY = LIBERO_FLOW_FAMILIES["vlm"]
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
INSTRUCTIONS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the alphabet soup and place it in the basket",
]


@pytest.fixture(params=sorted(VLM_CONDITIONING_FAMILIES))
def model_type(request) -> str:
    return request.param


@pytest.fixture
def images(tmp_path) -> ImageStore:
    return ImageStore(tmp_path / "images")


def _rows(images: ImageStore, chunk: int) -> list[dict]:
    """Two LIBERO decisions, each with a demonstrated chunk inside the action bounds."""
    generator = torch.Generator().manual_seed(3)
    rows = []
    for payload in libero_rows(images, INSTRUCTIONS):
        normalized = (0.6 * torch.randn(chunk, LIBERO_ACTION_DIM, generator=generator)).clamp(-1, 1)
        actions = denormalize(normalized, LIBERO_ACTION_BOUNDS).tolist()
        rows.append({**payload, "actions": actions, "target_mask": [True] * chunk})
    return rows


def _train_one_step(policy, rows: list[dict]) -> None:
    """One AdamW step of the flow-matching loss on ``rows`` over the whole policy, the backbone included, leaving it in
    eval mode."""
    apply_trainable_scope(policy, "full")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        policy(**FAMILY.collator(policy)(rows)).loss.backward()
    optimizer.step()
    policy.eval()


def _log_densities(policy, observations, trace) -> torch.Tensor:
    """The transition log-densities ``policy`` gives the recorded ``trace`` of ``observations``' decisions."""
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        return rescore_flow_trace(lambda x, tau: policy.velocity(x, tau, conditioning), trace, SDE).log_densities


def _assert_same_weights(loaded, policy) -> None:
    expected = policy.state_dict()
    held = loaded.state_dict()
    assert held.keys() == expected.keys()
    differing = [name for name, tensor in expected.items() if not torch.equal(held[name], tensor)]
    assert not differing, differing


def _saved_keys(directory: Path) -> set[str]:
    """The tensor names of the safetensors file in ``directory``."""
    with open(directory / SAFETENSORS_WEIGHTS_FILE, "rb") as handle:
        header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
    return set(header) - {"__metadata__"}


def _derived_from(parent: Path) -> dict:
    """What an expert saved with its backbone as an update of ``parent`` derives from, read off the parent."""
    record = read_flow_expert_record(parent, CONDITIONING_FORMAT)
    return {
        "backbone": {key: record["backbone"][key] for key in ("name", "revision", "weights_sha256")},
        "expert_checkpoint": vlm_flow_libero_fingerprints(parent, record).checkpoint,
    }


def test_an_update_that_trained_the_backbone_reloads_bit_for_bit_and_scores_a_decision_alike(
    model_type, images, tmp_path
):
    """One step over the whole policy moves the backbone. Its export holds the backbone in ``backbone/`` beside the
    expert under the tensor names ``save_pretrained`` writes, and the family's load gives every weight bit for bit and the transition log-densities of a decision the
    trained policy sampled, where the parent scores it otherwise. The record names the saved backbone by its relative
    path, the processor by the release it derives from, and what it derives from: the parent's backbone and checkpoint
    fingerprint."""
    parent = save_tiny_vlm_flow_expert(tmp_path / "start", model_type)
    base = str(tmp_path / "start" / "backbone")
    policy, _ = FAMILY.load(parent, device="cpu")
    rows = _rows(images, policy.config.chunk_size)
    _train_one_step(policy, rows)
    started, _ = FAMILY.load(parent, device="cpu")
    assert weights_fingerprint(policy.backbone) != weights_fingerprint(started.backbone), "premise: the backbone moved"

    child = FAMILY.save_updated_expert(policy, tmp_path / "child", parent=parent, backbone_trained=True)
    record = read_flow_expert_record(child, CONDITIONING_FORMAT)
    assert {key: record["backbone"][key] for key in ("name", "revision", "dtype")} == {
        "name": SAVED_BACKBONE_DIR,
        "revision": None,
        "dtype": "float32",
    }
    assert record["processor"] == {"name": base, "revision": None}
    assert record["derived_from"] == _derived_from(parent)
    started.backbone.save_pretrained(tmp_path / "save_pretrained")
    assert _saved_keys(child / SAVED_BACKBONE_DIR) == _saved_keys(tmp_path / "save_pretrained"), "save_pretrained's"

    reloaded, _ = FAMILY.load(child, device="cpu")
    _assert_same_weights(reloaded, policy)
    observations = FAMILY.observations(policy, device="cpu")(rows)
    noise = torch.randn(
        len(rows), policy.config.chunk_size, policy.config.action_dim, generator=torch.Generator().manual_seed(4)
    )
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        trace = sample_flow_trace(
            lambda x, tau: policy.velocity(x, tau, conditioning), SDE, noise, torch.Generator().manual_seed(5)
        )
    assert torch.equal(_log_densities(reloaded, observations, trace), trace.log_densities)
    assert not torch.equal(_log_densities(started, observations, trace), trace.log_densities)


def test_an_update_of_a_saved_backbone_saves_it_again_and_outlives_its_parent(tmp_path, images):
    """A frozen-backbone update of an expert saved with its backbone saves the backbone too, deriving from that expert
    and keeping the release's processor, so it still loads, bit for bit, once rl_rounds.py deletes the parent."""
    start = save_tiny_vlm_flow_expert(tmp_path / "start")
    policy, _ = FAMILY.load(start, device="cpu")
    _train_one_step(policy, _rows(images, policy.config.chunk_size))
    child = FAMILY.save_updated_expert(policy, tmp_path / "child", parent=start, backbone_trained=True)
    updated, _ = FAMILY.load(child, device="cpu")
    apply_trainable_scope(updated, "action_expert")
    with torch.no_grad():
        for parameter in updated.expert.parameters():
            parameter.add_(0.01)
    grandchild = FAMILY.save_updated_expert(updated, tmp_path / "grandchild", parent=child, backbone_trained=False)
    record = read_flow_expert_record(grandchild, CONDITIONING_FORMAT)
    assert (grandchild / SAVED_BACKBONE_DIR / SAFETENSORS_WEIGHTS_FILE).is_file()
    assert record["processor"] == read_flow_expert_record(child, CONDITIONING_FORMAT)["processor"]
    assert record["derived_from"] == _derived_from(child)
    assert record["derived_from"]["backbone"]["name"] == SAVED_BACKBONE_DIR
    shutil.rmtree(child)
    reloaded, _ = FAMILY.load(grandchild, device="cpu")
    _assert_same_weights(reloaded, updated)


def _flip_sign_bit(path: Path, tensor_name: str) -> None:
    """Flips the sign bit of the first fp32 element of ``tensor_name`` in the safetensors file at ``path``: one byte,
    which moves the element's bf16 rounding too."""
    with open(path, "r+b") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        entry = json.loads(handle.read(length))[tensor_name]
        assert entry["dtype"] == "F32"
        offset = 8 + length + entry["data_offsets"][0] + 3
        handle.seek(offset)
        byte = handle.read(1)[0]
        handle.seek(offset)
        handle.write(bytes([byte ^ 0x80]))


def _trained_child(tmp_path, images) -> Path:
    """An update of a tiny expert whose backbone trained one step, saved with its backbone."""
    start = save_tiny_vlm_flow_expert(tmp_path / "start")
    policy, _ = FAMILY.load(start, device="cpu")
    _train_one_step(policy, _rows(images, policy.config.chunk_size))
    return FAMILY.save_updated_expert(policy, tmp_path / "child", parent=start, backbone_trained=True)


def test_a_changed_byte_of_the_saved_backbone_is_refused_by_the_fingerprint_check(tmp_path, images):
    """A flipped sign bit moves the backbone's bf16 weights fingerprint, which refuses the load even where the record's
    sha256 of the file was rewritten to match it."""
    child = _trained_child(tmp_path, images)
    FAMILY.load(child, device="cpu")
    weights = child / SAVED_BACKBONE_DIR / SAFETENSORS_WEIGHTS_FILE
    _flip_sign_bit(weights, "model.language_model.embed_tokens.weight")
    record = json.loads((child / FLOW_EXPERT_RECORD_FILE).read_text())
    (child / FLOW_EXPERT_RECORD_FILE).write_text(json.dumps({**record, BACKBONE_FILE_SHA256: file_sha256(weights)}))
    with pytest.raises(
        ValueError, match=r"otherwise than it trained, in \['backbone\.weights_sha256'\]: load .*/child/backbone@None"
    ):
        FAMILY.load(child, device="cpu")


def test_a_change_below_a_bf16_step_is_refused_by_the_file_hash_before_the_backbone_loads(
    tmp_path, images, monkeypatch
):
    """The record holds the sha256 of the saved backbone's file, which a flipped lowest mantissa bit moves while the
    bf16 weights fingerprint cannot see it: the load refuses, naming the file, before it reads the backbone."""
    child = _trained_child(tmp_path, images)
    weights = child / SAVED_BACKBONE_DIR / SAFETENSORS_WEIGHTS_FILE
    assert read_flow_expert_record(child, CONDITIONING_FORMAT)[BACKBONE_FILE_SHA256] == file_sha256(weights)
    with open(weights, "r+b") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        entry = json.loads(handle.read(length))["model.language_model.embed_tokens.weight"]
        handle.seek(8 + length + entry["data_offsets"][0])
        byte = handle.read(1)[0]
        handle.seek(-1, 1)
        handle.write(bytes([byte ^ 1]))
    loads = []
    monkeypatch.setattr(vlm_libero, "load_vlm_backbone", lambda *args, **kwargs: loads.append(args))
    with pytest.raises(ValueError, match=f"{weights} hashes to .* by less than its bf16 weights fingerprint shows"):
        FAMILY.load(child, device="cpu")
    assert not loads, "the backbone loaded before its file was checked"


def test_an_update_over_a_frozen_backbone_writes_no_backbone_and_the_record_it_always_wrote(tmp_path):
    """An expert-only update saves the expert alone, its record naming the backbone as the parent's does, in exactly
    the bytes a record over a named backbone has always held."""
    start = save_tiny_vlm_flow_expert(tmp_path / "start")
    policy, _ = FAMILY.load(start, device="cpu")
    apply_trainable_scope(policy, "action_expert")
    with torch.no_grad():
        for parameter in policy.expert.parameters():
            parameter.add_(0.01)
    child = FAMILY.save_updated_expert(policy, tmp_path / "child", parent=start, backbone_trained=False)
    assert not (child / SAVED_BACKBONE_DIR).exists()
    expected = {
        "format": CONDITIONING_FORMAT,
        **policy.adapter.to_json_dict(),
        "backbone": {
            "name": str(tmp_path / "start" / "backbone"),
            "revision": None,
            "weights_sha256": weights_fingerprint(policy.backbone),
            "dtype": "float32",
            "attn_implementation": {"text": "eager", "vision": "eager"},
        },
        "flow_heads_dtype": "float32",
    }
    held = json.dumps(expected, indent=1, sort_keys=True)
    for directory in (start, child):
        assert (directory / FLOW_EXPERT_RECORD_FILE).read_text() == held


def test_a_family_that_cannot_save_a_trained_backbone_refuses_before_writing(tmp_path):
    with pytest.raises(ValueError, match="'gem4' flow family saves its expert over the backbone as loaded"):
        LIBERO_FLOW_FAMILIES["gem4"].save_updated_expert(
            None, tmp_path / "out", parent=tmp_path, backbone_trained=True
        )
    assert not (tmp_path / "out").exists()
    # Only an override of the base's save can save a trained backbone, so the flag the update checks before loading
    # says whether the family has one.
    assert {name: family.saves_trained_backbone for name, family in LIBERO_FLOW_FAMILIES.items()} == {
        name: type(family).save_updated_expert is not LiberoFlowFamilyBase.save_updated_expert
        for name, family in LIBERO_FLOW_FAMILIES.items()
    }
    assert not LIBERO_FLOW_FAMILIES["gem4"].saves_trained_backbone


def _fsdp2_save_rank(rank: int, start: str, out: str) -> None:
    """One of two gloo ranks: the expert in ``start``, set to train as a whole with its backbone moved alike on both
    ranks, sharded under a bf16 FSDP2 wrap and left unsharded by a forward, then saved as an update into ``out``.
    Each rank reloads it unwrapped and holds it to the policy as it was before the wrap."""
    policy, _ = FAMILY.load(start, device="cpu")
    apply_trainable_scope(policy, "full")
    generator = torch.Generator().manual_seed(6)
    with torch.no_grad():
        for parameter in policy.backbone.parameters():
            parameter.add_(0.01 * torch.randn(parameter.shape, generator=generator))
    unwrapped = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
    images = ImageStore(Path(out).parent / f"images-{rank}")
    observations = FAMILY.observations(policy, device="cpu")(libero_rows(images, INSTRUCTIONS))
    wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(policy, init_device_mesh("cpu", (2,)), wrap, False, IdentityParamSet())
    shards = [tensor for tensor in policy.backbone.state_dict().values() if isinstance(tensor, DTensor)]
    assert any(shard.to_local().numel() < shard.numel() for shard in shards), "premise: the backbone is sharded"
    with torch.no_grad():
        policy.encode_observation(observations)
    FAMILY.save_updated_expert(policy, Path(out), parent=Path(start), backbone_trained=True)
    held = FAMILY.load(out, device="cpu")[0].state_dict()
    assert held.keys() == unwrapped.keys()
    differing = [name for name, tensor in unwrapped.items() if not torch.equal(held[name], tensor)]
    assert not differing, differing


def test_two_fsdp2_ranks_save_the_trained_backbone_whole_and_it_reloads_unsharded(model_type, tmp_path):
    """Every rank gathers its shards of the backbone, resharded after a forward left them whole, and the save rank
    writes the whole fp32 backbone, which loads over no wrap as the policy never sharded."""
    start = save_tiny_vlm_flow_expert(tmp_path / "start", model_type)
    run_gloo_ranks(_fsdp2_save_rank, 2, str(start), str(tmp_path / "out"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
