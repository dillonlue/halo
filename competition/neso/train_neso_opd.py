"""Train a Ministral student on fresh general rollouts and Neso demonstrations."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
import yaml
from datasets import Dataset, load_from_disk
from neso_opd_inference import GeneralRollouts
from neso_sft_data import MAX_CONTEXT, NesoCollator, load_processor
from torch.utils.data import SequentialSampler
from train_neso_sft import (
    StopAtUpdate,
    cast_text_embeddings,
    chunked_mlp,
    install_fused_nll,
    latest_complete_checkpoint,
    write_json,
)
from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback, set_seed
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.finalization import finalize_loaded_model
from halo.trainers.distillation.divergences import reverse_kl_loss, token_divergence
from halo.trainers.sft import DistributedSFTTrainer

ENTRY = Path(__file__).resolve().parent
CAPABILITIES = ("instruction", "knowledge", "math", "tool_use")


class PublishCheckpoint(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        output = Path(args.output_dir)
        checkpoint = output / f"checkpoint-{state.global_step}"
        if latest_complete_checkpoint(output, world=1) != str(checkpoint):
            raise RuntimeError(f"Incomplete model or optimizer state at {checkpoint}")
        write_json(checkpoint / "checkpoint-complete.json", {"step": state.global_step, "max_steps": state.max_steps})


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def batch_plan(prompts, robot_rows, general_per_capability, robots_per_update, updates):
    pools = defaultdict(list)
    for index, prompt in enumerate(prompts):
        capability = prompt["capability"]
        if capability not in CAPABILITIES:
            raise ValueError(f"Unknown OPD capability {capability!r}")
        pools[capability].append(index)
    if len({prompt["id"] for prompt in prompts}) != len(prompts):
        raise ValueError("General OPD prompt IDs must be unique")
    if len({row["index"] for row in robot_rows}) != len(robot_rows):
        raise ValueError("Robotics row indices must be unique")
    if any(len(pools[key]) < general_per_capability * updates for key in CAPABILITIES):
        raise ValueError("Insufficient distinct general prompts in at least one capability")
    if len(robot_rows) < robots_per_update * updates:
        raise ValueError("Insufficient previously unused robotics trajectories")
    if robots_per_update != len(CAPABILITIES):
        raise ValueError("Use one robotics microbatch after each general capability")

    plan = []
    for step in range(updates):
        first = step * general_per_capability
        for offset, capability in enumerate(CAPABILITIES):
            plan.extend(
                {"stream": "general", "index": index}
                for index in pools[capability][first : first + general_per_capability]
            )
            plan.append({"stream": "robotics", "index": step * robots_per_update + offset})
    return plan


class MixedCollator:
    def __init__(self, processor, prompts, robot_rows, robotics):
        self.processor = processor
        self.prompts = prompts
        self.robot_rows = robot_rows
        self.robotics = robotics
        self.robot_collator = NesoCollator(processor)

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("Each mixed microbatch holds exactly one row")
        row = rows[0]
        if row["stream"] == "robotics":
            selected = self.robot_rows[row["index"]]
            trace = self.robotics[selected["index"]]
            if trace["id"] != selected["id"]:
                raise ValueError(f"Robotics row {selected['index']} no longer matches its selected ID")
            return {"stream": "robotics", **self.robot_collator([trace])}
        spec = self.prompts[row["index"]]
        encoded = self.processor.apply_chat_template(
            spec["messages"],
            tools=spec.get("tools"),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        tokens = encoded["input_ids"][0]
        if not 0 < tokens.numel() <= 4_096:
            raise ValueError(f"General prompt {spec['id']} is outside the general prompt context budget")
        return {"stream": "general", "prompt_tokens": tokens}


class MixedOPDTrainer(DistributedSFTTrainer):
    """Collect one on-policy rollout batch per optimizer window."""

    LOSS_READS_LOGITS = True
    RECORDS_LOSS_METRICS = False

    def __init__(self, *args, rollouts, opd_weight, **kwargs):
        self.rollouts = rollouts
        self.opd_weight = opd_weight
        self.stream_losses = {}
        self.target_counts = {}
        self.example_counts = {}
        super().__init__(*args, **kwargs)
        self.loss_is_scaled_for_ga = True

    def _get_train_sampler(self, train_dataset=None):
        return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, _ = super().get_batch_samples(epoch_iterator, num_batches, device)
        if not batches:
            return batches, None
        if len(batches) != self.args.gradient_accumulation_steps:
            raise RuntimeError("An optimizer update must include a complete mixed batch")
        general = [batch for batch in batches if batch["stream"] == "general"]
        robotics = [batch for batch in batches if batch["stream"] == "robotics"]
        if not general or not robotics:
            raise RuntimeError("Each optimizer update must see both training streams")

        inference_device = self.rollouts.device
        with torch.random.fork_rng(devices=[inference_device]), torch.cuda.device(inference_device):
            torch.cuda.manual_seed(self.args.seed + self.state.global_step)
            responses = self.rollouts.collect(self.model, [batch.pop("prompt_tokens") for batch in general])
        for batch, (tokens, teacher_logits, prompt_length) in zip(general, responses, strict=True):
            count = tokens.numel() - prompt_length
            if not 0 < prompt_length < tokens.numel() or teacher_logits.shape[0] != count:
                raise RuntimeError("Teacher logits do not cover the sampled completion")
            # Halo counts model inputs before Trainer._prepare_inputs moves them.
            batch["input_ids"] = tokens.to(robotics[0]["input_ids"].device).unsqueeze(0)
            batch["attention_mask"] = torch.ones_like(batch["input_ids"])
            labels = batch["input_ids"].clone()
            labels[:, :prompt_length] = -100
            batch["labels"] = labels
            batch["prompt_length"] = prompt_length
            batch["teacher_logits"] = teacher_logits

        self.target_counts = {
            "general": sum(batch["teacher_logits"].shape[0] for batch in general),
            "robotics": sum(int((batch["labels"][:, 1:] != -100).sum()) for batch in robotics),
        }
        if min(self.target_counts.values()) <= 0:
            raise RuntimeError("Both streams must contain supervised tokens")
        self.example_counts = {"general": len(general), "robotics": len(robotics)}
        return batches, None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        stream = inputs.pop("stream")
        if stream == "robotics":
            target_count = (inputs["labels"][:, 1:] != -100).sum()
            outputs = model(**inputs, num_items_in_batch=target_count, use_cache=False)
            loss = outputs.loss
            weight = 1.0 - self.opd_weight
        else:
            start = inputs.pop("prompt_length") - 1
            teacher_logits = inputs.pop("teacher_logits")
            inputs.pop("labels")
            positions = torch.arange(start, start + teacher_logits.shape[0], device=inputs["input_ids"].device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                outputs = model(**inputs, use_cache=False, logits_to_keep=positions)
            logits = outputs.logits[0]
            if logits.shape != teacher_logits.shape:
                raise RuntimeError("Student and teacher vocabularies or completion positions differ")
            loss = token_divergence(reverse_kl_loss, logits, teacher_logits, temperature=1.0).mean()
            weight = self.opd_weight

        loss = loss / self.example_counts[stream]
        recorded = loss.detach()
        previous = self.stream_losses.get(stream)
        self.stream_losses[stream] = recorded if previous is None else previous + recorded
        scaled = loss * weight
        return (scaled, outputs) if return_outputs else scaled

    def log(self, logs, start_time=None):
        if "loss" in logs and self.stream_losses:
            if set(self.stream_losses) != {"general", "robotics"}:
                raise RuntimeError("Expected logged losses for both training streams")
            logs.update(
                opd_loss=float(self.stream_losses["general"]),
                robotics_sft_loss=float(self.stream_losses["robotics"]),
                opd_tokens=self.target_counts["general"],
                robotics_sft_tokens=self.target_counts["robotics"],
            )
            self.stream_losses.clear()
        super().log(logs, start_time)


def train(args):
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Reserve two visible CUDA devices for the student and inference")
    torch.cuda.set_device(0)
    set_seed(42)
    recipe = yaml.safe_load((ENTRY / "neso_opd_recipe.yaml").read_text())
    base_recipe = yaml.safe_load((ENTRY / "neso_sft_recipe.yaml").read_text())
    updates = 2 if args.smoke else args.updates
    stop_at = updates if args.stop_at is None else args.stop_at
    opd_weight = recipe["opd_weight"] if args.opd_weight is None else args.opd_weight
    if not 1 <= stop_at <= updates:
        raise ValueError("The stop update must be positive and within the training plan")
    if not 0 < opd_weight < 1:
        raise ValueError("The OPD objective weight must be between zero and one")
    prompts = read_jsonl(args.general_prompts)
    robot_rows = read_jsonl(args.robotics_rows)
    general_per_capability = recipe["general_prompts_per_capability"]
    robots_per_update = recipe["robotics_traces_per_update"]
    plan = batch_plan(prompts, robot_rows, general_per_capability, robots_per_update, updates)
    args.output.mkdir(parents=True, exist_ok=True)
    resume = latest_complete_checkpoint(args.output, world=1)
    if args.smoke and resume is not None:
        raise ValueError("Use a fresh output directory for the smoke run")
    configuration = {
        "student": str(args.student.resolve()),
        "robotics_data": str(args.robotics_data.resolve()),
        "robotics_selection_sha256": hashlib.sha256(args.robotics_rows.read_bytes()).hexdigest(),
        "general_prompts_sha256": hashlib.sha256(args.general_prompts.read_bytes()).hexdigest(),
        "updates": updates,
        "opd_weight": opd_weight,
        "opd_recipe": recipe,
        "sft_recipe": base_recipe,
    }
    configuration_path = args.output / "run-config.json"
    if configuration_path.is_file():
        if json.loads(configuration_path.read_text()) != configuration:
            raise ValueError("The training inputs or recipe changed. Use a new output directory.")
    else:
        write_json(configuration_path, configuration)
    processor = load_processor()
    tokenizer = AutoTokenizer.from_pretrained(args.student, local_files_only=True)
    if tokenizer.get_vocab() != processor.tokenizer.get_vocab():
        raise ValueError("Checkpoint 250 and the frozen original must share the exact token-to-ID map")
    robotics = load_from_disk(str(args.robotics_data))
    collator = MixedCollator(processor, prompts, robot_rows, robotics)

    model = AutoModelForImageTextToText.from_pretrained(
        args.student, dtype=torch.float32, attn_implementation="flash_attention_2", local_files_only=True
    )
    finalize_loaded_model(model)
    model.config.use_cache = False
    language_model = model.model.language_model
    language_model.register_forward_pre_hook(cast_text_embeddings, with_kwargs=True)
    for layer in language_model.layers:
        layer.mlp.forward = partial(chunked_mlp, layer.mlp.forward)
    install_fused_nll(model)
    rollouts = GeneralRollouts(args.student, torch.device("cuda:1"), recipe["max_new_tokens"])

    sft = {**base_recipe["sft"], **recipe["sft"]}
    sft["save_steps"] = updates if args.smoke else sft["save_steps"]
    training_args = SFTConfig(
        output_dir=str(args.output),
        gradient_accumulation_steps=general_per_capability * len(CAPABILITIES) + robots_per_update,
        max_steps=updates,
        max_length=MAX_CONTEXT,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        **sft,
    )
    if training_args.device != torch.device("cuda:0"):
        raise RuntimeError(f"The trainable student must use cuda:0, got {training_args.device}")
    # The second CUDA device belongs to the frozen teacher and inference replica.
    training_args._n_gpu = 1
    callbacks = [PublishCheckpoint()]
    if args.stop_at is not None:
        callbacks.append(StopAtUpdate(stop_at))
    trainer = MixedOPDTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(plan),
        data_collator=collator,
        processing_class=processor,
        callbacks=callbacks,
        parallelism_config=ParallelismConfig(**base_recipe["parallelism"]),
        rollouts=rollouts,
        opd_weight=opd_weight,
    )
    if trainer.accelerator.num_processes != 1 or trainer.args.n_gpu != 1:
        raise RuntimeError("The Halo trainer must have one training rank")
    result = trainer.train(resume_from_checkpoint=resume)
    last = next(item for item in reversed(trainer.state.log_history) if "opd_loss" in item)
    if (
        result.global_step != stop_at
        or not math.isfinite(last["opd_loss"])
        or not math.isfinite(last["robotics_sft_loss"])
        or not math.isfinite(last["grad_norm"])
        or last["grad_norm"] <= 0
    ):
        raise RuntimeError("The run exited before completing finite updates on both streams")
    expected = args.output / f"checkpoint-{stop_at}"
    if latest_complete_checkpoint(args.output, world=1) != str(expected):
        raise RuntimeError(f"Missing full checkpoint at optimizer update {stop_at}")
    write_json(
        args.output / "result.json",
        {
            "starting_checkpoint": str(args.student),
            "steps": result.global_step,
            "smoke": args.smoke,
            "checkpoint": str(expected),
            "opd_weight": opd_weight,
            "robotics_weight": 1.0 - opd_weight,
            "loss_reduction": "mean per example, then mean per stream",
            "general_per_update": general_per_capability * len(CAPABILITIES),
            "robotics_per_update": robots_per_update,
            "metrics": result.metrics,
            "last_losses": last,
            "peak_allocated_bytes": [torch.cuda.max_memory_allocated(device) for device in (0, 1)],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--general-prompts", type=Path, required=True)
    parser.add_argument("--robotics-data", type=Path, required=True)
    parser.add_argument("--robotics-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=25)
    parser.add_argument("--opd-weight", type=float)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--smoke", action="store_true")
    stop.add_argument("--stop-at", type=int, help="Save a prefix of the full --updates plan")
    train(parser.parse_args())
