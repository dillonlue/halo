"""An update receipt needs the expected step, a finite logged loss and positive gradient norm, saved optimizer state and
a weight that moved, compared against the base promoted when saved wider; any one missing raises."""

import json

import pytest
import torch
from safetensors.torch import save_file

from halo.robotics.update_receipts import verify_update
from scripts.after_training import verify_robocasa_update


def _checkpoint(tmp_path, *, step=1, loss=1.5, grad_norm=0.25, optimizer=True, change=1e-3):
    base, checkpoint = tmp_path / "base", tmp_path / f"checkpoint-{step}"
    base.mkdir(), checkpoint.mkdir()
    weights = {"model.embed.weight": torch.zeros(4, 3), "model.norm.weight": torch.ones(3)}
    save_file(weights, base / "model.safetensors")
    trained = {**weights, "model.norm.weight": weights["model.norm.weight"] + change}
    save_file(trained, checkpoint / "model.safetensors")
    log = [{"step": step, "loss": loss, "grad_norm": grad_norm}]
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step, "log_history": log}))
    if optimizer:
        (checkpoint / "optimizer.pt").write_bytes(b"state")
    return checkpoint, base


def test_a_tensor_saved_narrower_is_not_counted_as_an_update(tmp_path):
    checkpoint, base = _checkpoint(tmp_path, change=0.0)
    weights = {"model.embed.weight": torch.zeros(4, 3), "model.norm.weight": (torch.ones(3) + 1e-3).to(torch.bfloat16)}
    save_file(weights, checkpoint / "model.safetensors")
    with pytest.raises(ValueError, match="1 saved narrower were not compared"):
        verify_update(checkpoint, base, expected_step=1)


@pytest.mark.parametrize(("change", "changed"), [(1e-3, 1), (0.0, 0)])
def test_fp32_master_weights_over_a_bf16_base_are_compared_exactly(tmp_path, change, changed):
    """``fp32_non_ep_params`` saves every dense weight of a bf16 base in fp32: the promotion is exact, so only an update
    moves one."""
    checkpoint, base = _checkpoint(tmp_path)
    weights = {"model.embed.weight": torch.randn(4, 3).bfloat16(), "model.norm.weight": torch.ones(3).bfloat16()}
    save_file(weights, base / "model.safetensors")
    trained = {name: tensor.float() for name, tensor in weights.items()}
    trained["model.norm.weight"] += change
    save_file(trained, checkpoint / "model.safetensors")
    if not changed:
        with pytest.raises(ValueError, match="did not reach the weights"):
            verify_update(checkpoint, base, expected_step=1)
        return
    receipt = verify_update(checkpoint, base, expected_step=1)
    assert (receipt.tensors_compared, receipt.tensors_recast, receipt.tensors_changed) == (2, 0, 1)


def test_a_real_update_yields_a_receipt(tmp_path):
    checkpoint, base = _checkpoint(tmp_path)
    receipt = verify_update(checkpoint, base, expected_step=1)
    assert receipt.tensors_compared == 2 and receipt.tensors_changed == 1 and receipt.tensors_recast == 0
    assert receipt.largest_change_tensor == "model.norm.weight" and receipt.largest_change == pytest.approx(
        1e-3, rel=1e-3
    )
    assert json.loads(receipt.to_json())["optimizer_state"] == "optimizer.pt"


def test_a_weight_the_update_turned_to_nan_fails_the_receipt(tmp_path):
    """The other tensor moved, so without its own check the NaN would pass as an unchanged weight."""
    checkpoint, base = _checkpoint(tmp_path)
    trained = {"model.embed.weight": torch.zeros(4, 3), "model.norm.weight": torch.ones(3) + 1e-3}
    trained["model.embed.weight"][1, 2] = float("nan")
    save_file(trained, checkpoint / "model.safetensors")
    with pytest.raises(ValueError, match="1 tensors .* hold NaN or infinity where .* is finite, first model.embed"):
        verify_update(checkpoint, base, expected_step=1)


def test_a_sharded_checkpoint_is_read_through_its_index(tmp_path):
    checkpoint, base = _checkpoint(tmp_path)
    (checkpoint / "model.safetensors").unlink()
    save_file({"model.embed.weight": torch.zeros(4, 3)}, checkpoint / "model-00001-of-00002.safetensors")
    save_file({"model.norm.weight": torch.ones(3) + 1e-3}, checkpoint / "model-00002-of-00002.safetensors")
    weight_map = {"model.embed.weight": "model-00001-of-00002.safetensors"}
    weight_map["model.norm.weight"] = "model-00002-of-00002.safetensors"
    index = {"metadata": {}, "weight_map": weight_map}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))
    receipt = verify_update(checkpoint, base, expected_step=1)
    assert (receipt.tensors_compared, receipt.tensors_changed) == (2, 1)


def test_a_hub_base_needs_the_revision_the_run_started_from(monkeypatch):
    monkeypatch.setattr(
        verify_robocasa_update, "snapshot_download", lambda *args, **kwargs: pytest.fail("downloaded an unpinned base")
    )
    with pytest.raises(SystemExit, match="give --base-revision"):
        verify_robocasa_update.main(["checkpoint-1", "--base", "Qwen/Qwen3.5-4B", "--step", "1"])


@pytest.mark.parametrize(
    ("kwargs", "expected_step", "match"),
    [
        ({}, 2, "is at step 1, expected 2"),
        ({"loss": float("nan")}, 1, "must be finite"),
        ({"grad_norm": 0.0}, 1, "the norm positive"),
        ({"optimizer": False}, 1, "saved no optimizer state"),
        ({"change": 0.0}, 1, "did not reach the weights"),
    ],
)
def test_a_missing_part_of_the_update_raises(tmp_path, kwargs, expected_step, match):
    checkpoint, base = _checkpoint(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=match):
        verify_update(checkpoint, base, expected_step=expected_step)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
