"""Restore a one-GPU Neso AdamW checkpoint into Halo's two-GPU FSDP2 optimizer."""

import argparse
import json
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from transformers.trainer import safe_globals

from halo.checkpoint.parallel.sidecars import restore_lr_scheduler
from halo.trainers.sft import DistributedSFTTrainer


def shard_moment(moment, parameter):
    if not isinstance(parameter, DTensor):
        return moment.to(parameter.device)
    shape, offsets = compute_local_shape_and_global_offset(
        parameter.shape, parameter.device_mesh, parameter.placements
    )
    index = tuple(slice(start, start + length) for start, length in zip(offsets, shape, strict=True))
    local = moment[index].to(parameter.to_local().device)
    return DTensor.from_local(
        local, parameter.device_mesh, parameter.placements, shape=parameter.shape, stride=parameter.stride()
    )


class MigratingSFTTrainer(DistributedSFTTrainer):
    def __init__(self, *args, migration_checkpoint, **kwargs):
        self.migration_checkpoint = migration_checkpoint.resolve()
        super().__init__(*args, **kwargs)

    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is None or Path(checkpoint).resolve() != self.migration_checkpoint:
            return super()._load_optimizer_and_scheduler(checkpoint)

        source = torch.load(Path(checkpoint) / "optimizer.pt", map_location="cpu", mmap=True, weights_only=True)
        step = json.loads((Path(checkpoint) / "trainer_state.json").read_text())["global_step"]
        optimizer = self.optimizer
        if not self._fsdp_wrapped or type(optimizer).__name__ != "AdamWBF16":
            raise RuntimeError("Expected Halo AdamWBF16 on a two-GPU FSDP2 model")

        names = {id(p): name for name, p in self.model.named_parameters()}
        for old_group, live_group in zip(source["param_groups"], optimizer.param_groups, strict=True):
            saved_ids = dict(zip(old_group["param_names"], old_group["params"], strict=True))
            if set(saved_ids) != set(live_group["param_names"]) or len(saved_ids) != len(live_group["params"]):
                raise RuntimeError("Parameter names changed between the original and FSDP2 optimizers")
            for key in ("betas", "eps", "weight_decay", "initial_lr"):
                if old_group[key] != live_group[key]:
                    raise RuntimeError(f"AdamW group setting {key} changed during migration")
            for param, name in zip(live_group["params"], live_group["param_names"], strict=True):
                saved = source["state"][saved_ids[name]]
                if names[id(param)] != name or param.dtype != torch.float32 or saved["step"] != step:
                    raise RuntimeError(f"Unexpected parameter layout or AdamW step counter for {name}")
                restored = {"step": saved["step"]}
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = saved[key]
                    if moment.shape != param.shape or moment.dtype != param.dtype:
                        raise RuntimeError(f"Unexpected full AdamW moment {key} for {name}")
                    restored[key] = shard_moment(moment, param)
                optimizer.state[param] = restored

        if len(optimizer.state) != len(source["state"]):
            raise RuntimeError("The two-GPU optimizer did not restore every saved state")

        if not restore_lr_scheduler(self.lr_scheduler, optimizer, checkpoint) or self.lr_scheduler.last_epoch != step:
            raise RuntimeError(f"Could not restore the learning-rate scheduler at update {step}")
        print(  # noqa: T201
            f"Restored all {len(optimizer.state)} AdamW states at update {step} on rank {self.args.process_index}",
            flush=True,
        )


def prepare_rank_rng(checkpoint):
    """Give both FSDP ranks the single-GPU random state, with one CUDA RNG state per device."""
    with safe_globals():
        state = torch.load(checkpoint / "rng_state.pth", weights_only=True, map_location="cpu")
    if len(state["cuda"]) != 1:
        raise ValueError("Migration requires the RNG state from a single visible GPU")
    state["cuda"] = [state["cuda"][0].clone() for _ in range(2)]
    for rank in range(2):
        with (checkpoint / f"rng_state_{rank}.pth").open("xb") as output:
            torch.save(state, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    prepare_rank_rng(parser.parse_args().checkpoint)
