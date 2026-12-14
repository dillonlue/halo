"""Run Neso's assistant-token SFT objective through White Halo."""

import argparse
import json
import math
import os
import time
from functools import partial
from pathlib import Path
from types import MethodType

import torch
import yaml
from datasets import load_from_disk
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from neso_sft_data import GLOBAL_BATCH, MAX_CONTEXT, MODEL, MODEL_REVISION, NesoCollator, load_processor
from neso_sft_migration import MigratingSFTTrainer
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from transformers import AutoModelForImageTextToText, TrainerCallback, set_seed
from transformers.modeling_outputs import CausalLMOutput
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.sft import DistributedSFTTrainer

RECIPE = Path(__file__).with_name("neso_sft_recipe.yaml")
MLP_CHUNK_TOKENS = 8_192


def chunked_mlp(forward, hidden_states):
    if hidden_states.shape[-2] <= MLP_CHUNK_TOKENS or not torch.is_grad_enabled():
        return forward(hidden_states)
    # A decoder layer's recomputation would otherwise retain full-length SwiGLU intermediates.
    return torch.cat(
        [
            activation_checkpoint(forward, chunk, use_reentrant=False, preserve_rng_state=False)
            for chunk in hidden_states.split(MLP_CHUNK_TOKENS, dim=-2)
        ],
        dim=-2,
    )


def cast_text_embeddings(_module, args, kwargs):
    embeddings = kwargs["inputs_embeds"]
    device_type = embeddings.device.type
    if torch.is_autocast_enabled(device_type):
        # The FP32 embedding master otherwise promotes every saved decoder residual to FP32.
        kwargs["inputs_embeds"] = embeddings.to(dtype=torch.get_autocast_dtype(device_type))
    return args, kwargs


def install_fused_nll(model):
    """Compute the same shifted token NLL without allocating all vocabulary logits."""
    native_forward = model.forward
    token_sum = LigerFusedLinearCrossEntropyLoss(reduction="sum", accum_dtype=torch.float32)

    def forward(self, input_ids=None, labels=None, num_items_in_batch=None, **inputs):
        if labels is None:
            return native_forward(input_ids=input_ids, **inputs)
        # FSDP casts the masters for compute on the distributed run. A single
        # H100 needs explicit BF16 autocast for the same FlashAttention path.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            hidden = self.model(input_ids=input_ids, **inputs).last_hidden_state
        head = self.get_output_embeddings().weight.to(dtype=torch.bfloat16)
        targets = labels[:, 1:].reshape(-1)
        positions = (targets != -100).nonzero().flatten()
        selected = hidden[:, :-1].reshape(-1, hidden.shape[-1]).index_select(0, positions)
        total = token_sum(head, selected.to(head.dtype), targets.index_select(0, positions))
        denominator = positions.numel() if num_items_in_batch is None else num_items_in_batch
        return CausalLMOutput(loss=total.float() / denominator)

    model.forward = MethodType(forward, model)
    model.accepts_loss_kwargs = True


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def latest_complete_checkpoint(output, world):
    # Halo writes trainer_state.json after the model, optimizer, scheduler and RNG state.
    # An interrupted Volume write can still leave a checkpoint directory without those files.
    for checkpoint in sorted(
        (path for path in output.glob("checkpoint-*") if path.name.removeprefix("checkpoint-").isdigit()),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
        reverse=True,
    ):
        state_file = checkpoint / "trainer_state.json"
        try:
            state = json.loads(state_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        expected = ["scheduler.pt"]
        if world == 1:
            expected += ["optimizer.pt", "rng_state.pth"]
        else:
            expected += ["optimizer_meta.pt", *(f"optimizer_shard_{rank:05}.pt" for rank in range(world))]
            expected += [f"rng_state_{rank}.pth" for rank in range(world)]
        index = checkpoint / "model.safetensors.index.json"
        if index.is_file():
            expected.extend(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            expected.append("model.safetensors")
        if state["global_step"] == int(checkpoint.name.removeprefix("checkpoint-")) and all(
            (checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in expected
        ):
            return str(checkpoint)
    return None


class StopAtUpdate(TrainerCallback):
    """Save a selected checkpoint without shortening the scheduler or the training dataset."""

    def __init__(self, step):
        self.step = step

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.global_step < self.step <= state.max_steps:
            raise ValueError(f"Stop update must be after {state.global_step} and at most {state.max_steps}")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_save = True
            control.should_training_stop = True


class UpdateReceipt(TrainerCallback):
    def __init__(self, output, model, deadline=None):
        self.output = output
        self.model = model
        self.deadline = deadline
        self.stopped_at_deadline = False
        self.initial = None
        self.changed = False

    def sample(self):
        weight = self.model.get_input_embeddings().weight
        if hasattr(weight, "to_local"):
            weight = weight.to_local()
        return weight.detach().flatten()[:8192].cpu().clone()

    def on_train_begin(self, args, state, control, **kwargs):
        # Transformers restores the previous interval with TrainerState.
        state.save_steps = args.save_steps
        if state.global_step == 0:
            self.initial = self.sample()

    def on_step_end(self, args, state, control, **kwargs):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stopped_at_deadline = True
            control.should_save = True
            control.should_training_stop = True
        if state.global_step == 1 and self.initial is not None:
            changed = torch.tensor(int(not torch.equal(self.sample(), self.initial)), device=args.device)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(changed, op=torch.distributed.ReduceOp.MAX)
            # BF16 can round away a 2e-6 update on individual weights, so also require optimizer state below.
            self.changed = bool(changed.item())
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        checkpoint = self.output / f"checkpoint-{state.global_step}"
        if state.global_step == 1:
            optimizer = kwargs["optimizer"]
            steps = [value["step"] for value in optimizer.state.values() if "step" in value]
            if not steps or max(float(step) for step in steps) != 1.0:
                raise RuntimeError("Adam did not record the first optimizer update")
            metrics = next(item for item in reversed(state.log_history) if "loss" in item)
            loss, grad_norm = metrics["loss"], metrics["grad_norm"]
            if not math.isfinite(loss) or not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("First optimizer update had invalid training loss or gradients")
            write_json(
                self.output / "first-update.json",
                {
                    "step": 1,
                    "checkpoint": checkpoint.name,
                    "adam_state_entries": len(steps),
                    "embedding_sample_changed": self.changed,
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "trainer": "Halo DistributedSFTTrainer",
                },
            )
        print(  # noqa: T201
            json.dumps({"event": "checkpoint", "step": state.global_step, "path": str(checkpoint)}),
            flush=True,
        )


def train(dataset_path, output, smoke, runtime_max_wall_seconds=None, migrate_checkpoint=None, stop_at=None):
    deadline = None if runtime_max_wall_seconds is None else time.monotonic() + runtime_max_wall_seconds
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if GLOBAL_BATCH % world:
        raise ValueError("World size must divide the paper's effective batch size of 64")
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    set_seed(42)
    processor = load_processor()
    collator = NesoCollator(processor)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.config.use_cache = False
    trainer_class = DistributedSFTTrainer
    migration_kwargs = {}
    if migrate_checkpoint is not None:
        if smoke or world != 2:
            raise ValueError("A single-GPU checkpoint can only be migrated into the full two-GPU run")
        trainer_class = MigratingSFTTrainer
        migration_kwargs = {"migration_checkpoint": migrate_checkpoint}
    language_model = model.model.language_model
    language_model.register_forward_pre_hook(cast_text_embeddings, with_kwargs=True)
    for layer in language_model.layers:
        layer.mlp.forward = partial(chunked_mlp, layer.mlp.forward)
    install_fused_nll(model)
    dataset = load_from_disk(str(dataset_path))
    recipe = yaml.safe_load(RECIPE.read_text())
    args = SFTConfig(
        output_dir=str(output),
        gradient_accumulation_steps=GLOBAL_BATCH // world,
        max_steps=1 if smoke else -1,
        max_length=MAX_CONTEXT,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        **recipe["sft"],
    )
    updates = UpdateReceipt(output, model, deadline)
    callbacks = [updates]
    if stop_at is not None:
        callbacks.append(StopAtUpdate(stop_at))
    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=processor,
        parallelism_config=ParallelismConfig(**recipe["parallelism"]),
        callbacks=callbacks,
        **migration_kwargs,
    )
    if not trainer.model_accepts_loss_kwargs:
        raise RuntimeError("Halo did not preserve token-count normalization for the assistant-only loss")
    resume = latest_complete_checkpoint(output, world)
    if resume is None and migrate_checkpoint is not None:
        if not (migrate_checkpoint / "optimizer.pt").is_file():
            raise FileNotFoundError(f"Missing single-GPU optimizer state in {migrate_checkpoint}")
        resume = str(migrate_checkpoint)
    result = trainer.train(resume_from_checkpoint=resume)
    complete = result.global_step == (stop_at if stop_at is not None else trainer.state.max_steps)
    if not complete and not updates.stopped_at_deadline:
        raise RuntimeError("Training exited before its configured final step")
    if trainer.is_world_process_zero():
        checkpoint = output / f"checkpoint-{result.global_step}"
        if not checkpoint.is_dir() or not (output / "first-update.json").is_file():
            raise RuntimeError("Training is missing the latest checkpoint or the first-update receipt")
        write_json(
            output / ("result.json" if complete else "allocation-progress.json"),
            {
                "training_complete": complete,
                "smoke": smoke,
                "steps": result.global_step,
                "epoch": trainer.state.epoch,
                "global_batch": GLOBAL_BATCH,
                "examples": len(dataset),
                "checkpoint": str(checkpoint),
                "trainer": "Halo DistributedSFTTrainer",
                "metrics": result.metrics,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--smoke", action="store_true")
    stop.add_argument("--stop-at", type=int, help="Save and stop at this absolute optimizer update")
    parser.add_argument("--runtime-max-wall-seconds", type=int)
    parser.add_argument("--migrate-checkpoint", type=Path)
    args = parser.parse_args()
    train(args.dataset, args.output, args.smoke, args.runtime_max_wall_seconds, args.migrate_checkpoint, args.stop_at)
