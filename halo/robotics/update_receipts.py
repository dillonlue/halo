"""The receipt that an SFT or RL run applied an optimizer update: the step the checkpoint records, a finite loss and
gradient norm in its log, the optimizer state saved beside it, and the weights that differ from the model it started
from. A bf16 weight can round a small update away, so the receipt counts changed tensors rather than requiring all. A
tensor saved wider than the base is compared against the base promoted, which is exact; one saved narrower is left
out, since rounding alone moves it. A NaN or infinity the update wrote where the base was finite fails the receipt."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from halo.checkpoint.format import OPTIMIZER_META_FILE, OPTIMIZER_STATE_FILES, TRAINER_STATE_FILE
from halo.checkpoint.reading import resolve_checkpoint_weights


@dataclass(frozen=True)
class UpdateReceipt:
    checkpoint: str
    global_step: int
    loss: float
    grad_norm: float
    optimizer_state: str
    tensors_compared: int
    tensors_recast: int
    tensors_changed: int
    largest_change: float
    largest_change_tensor: str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def verify_update(checkpoint: Path, base: Path, *, expected_step: int) -> UpdateReceipt:
    """Raises unless ``checkpoint`` is at ``expected_step`` with a finite, positive loss and gradient norm in its log,
    saved optimizer state, at least one tensor whose values differ from ``base`` (a model directory with the same
    tensor names), and no tensor holding NaN or infinity where ``base`` is finite."""
    state = json.loads((checkpoint / TRAINER_STATE_FILE).read_text())
    if state["global_step"] != expected_step:
        raise ValueError(f"{checkpoint} is at step {state['global_step']}, expected {expected_step}")
    logged = [entry for entry in state["log_history"] if "loss" in entry and entry.get("step") == expected_step]
    if not logged:
        raise ValueError(f"{checkpoint} logs no training loss at step {expected_step}")
    loss, grad_norm = float(logged[-1]["loss"]), float(logged[-1].get("grad_norm", math.nan))
    if not (math.isfinite(loss) and math.isfinite(grad_norm) and grad_norm > 0):
        raise ValueError(
            f"step {expected_step} logged loss {loss} and grad norm {grad_norm}; both must be finite, the norm positive"
        )
    optimizer = next(
        (name for name in (*OPTIMIZER_STATE_FILES, OPTIMIZER_META_FILE) if (checkpoint / name).is_file()), None
    )
    if optimizer is None:
        raise ValueError(f"{checkpoint} saved no optimizer state, so a resume would start Adam from zero")

    trained, original = (
        resolve_checkpoint_weights(str(directory)).require_safetensors("model weights")
        for directory in (checkpoint, base)
    )
    shared = sorted(set(trained.weight_map) & set(original.weight_map))
    if not shared:
        raise ValueError(f"{checkpoint} and {base} share no tensor names")
    changed, recast, largest, largest_name, diverged = 0, 0, 0.0, "", []
    for name in shared:
        with (
            safe_open(trained.path(trained.weight_map[name]), "pt") as after,
            safe_open(original.path(original.weight_map[name]), "pt") as before,
        ):
            updated, initial = after.get_tensor(name), before.get_tensor(name)
        # Compared as a difference, a NaN would read as no change at all.
        if (torch.isfinite(initial) & ~torch.isfinite(updated)).any():
            diverged.append(name)
            continue
        # fp32 master weights over a bf16 base hold it exactly; a narrower save differs by rounding alone.
        if torch.promote_types(initial.dtype, updated.dtype) != updated.dtype:
            recast += 1
            continue
        difference = (updated.float() - initial.to(updated.dtype).float()).abs()
        if difference.numel() and (peak := float(difference.max())) > 0:
            changed += 1
            if peak > largest:
                largest, largest_name = peak, name
    if diverged:
        raise ValueError(
            f"{len(diverged)} tensors of {checkpoint} hold NaN or infinity where {base} is finite, first "
            f"{diverged[0]}: the update diverged"
        )
    if not changed:
        raise ValueError(
            f"no tensor of {checkpoint} saved in its base dtype or wider differs from {base} ({recast} saved "
            "narrower were not compared): the update did not reach the weights"
        )
    return UpdateReceipt(
        checkpoint=str(checkpoint),
        global_step=expected_step,
        loss=loss,
        grad_norm=grad_norm,
        optimizer_state=optimizer,
        tensors_compared=len(shared) - recast,
        tensors_recast=recast,
        tensors_changed=changed,
        largest_change=largest,
        largest_change_tensor=largest_name,
    )
