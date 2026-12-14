"""Select the Neso demonstrations absent from the checkpoint-250 training prefix."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import load_from_disk
from neso_sft_data import DATA_REVISION, GLOBAL_BATCH, MODEL_REVISION, NesoCollator, load_processor

DATASET_ROWS = 18_249
SEED = 42
MIGRATION_STEP = 50
CHECKPOINT_STEP = 250
VERIFY_STEPS = (1, MIGRATION_STEP, MIGRATION_STEP + 1, 125, CHECKPOINT_STEP)
TOKEN_COUNTERS = ("num_attended_tokens_seen", "num_unmasked_output_tokens_seen")


def load_training_counters(checkpoint):
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != CHECKPOINT_STEP or state["train_batch_size"] != 1 or not 0 < state["epoch"] < 1:
        raise ValueError(f"Expected the original Neso checkpoint-{CHECKPOINT_STEP} inside its first epoch")
    records = {
        row["step"]: row
        for row in state["log_history"]
        if "step" in row and all(name in row for name in TOKEN_COUNTERS)
    }
    previous = (0, 0)
    counts = {}
    for step in range(1, CHECKPOINT_STEP + 1):
        record = records[step]
        world = 1 if step <= MIGRATION_STEP else 2
        if record["parallelism/dp_size"] != world:
            raise ValueError(f"Unexpected data-parallel size at optimizer step {step}")
        if step == MIGRATION_STEP + 1:
            # The archived history carries the old single-rank values, but the new trainer reset its counters.
            previous = (0, 0)
        current = tuple(int(record[name]) for name in TOKEN_COUNTERS)
        delta = tuple(after - before for after, before in zip(current, previous, strict=True))
        if not 0 < delta[1] <= delta[0]:
            raise ValueError(f"Unexpected token-counter transition at optimizer step {step}")
        counts[step] = delta
        previous = current
    return counts


def check_step(dataset_path, step, indices, expected):
    torch.set_num_threads(1)
    dataset = load_from_disk(str(dataset_path))
    collator = NesoCollator(load_processor())
    attended = supervised = 0
    for index in indices:
        encoded = collator([dataset[index]])
        attended += int(encoded["attention_mask"].sum())
        supervised += int(encoded["labels"][..., 1:].ne(-100).sum())
    observed = (attended, supervised)
    if observed != expected:
        raise ValueError(f"Sampler verification failed at step {step}: observed {observed}, expected {expected}")
    return {"step": step, "attended_tokens": attended, "assistant_tokens": supervised}


def select(dataset_path, checkpoint, output, workers):
    if output.exists():
        raise FileExistsError(f"Choose a new destination: {output} already exists")
    counts = load_training_counters(checkpoint)
    dataset = load_from_disk(str(dataset_path)).select_columns("id")
    ids = list(dataset["id"])
    if len(ids) != DATASET_ROWS or len(set(ids)) != DATASET_ROWS:
        raise ValueError(f"Expected {DATASET_ROWS} distinct IDs in the prepared Neso dataset")

    # Halo seeds the CPU RandomSampler from TrainingArguments.seed. Accelerate 1.11.0's
    # SeedableRandomSampler uses initial_seed + epoch; checkpoint 250 precedes epoch 1.
    # Per-device batch size 1 plus split_batches=False gives alternate positions to the
    # two ranks. Skipping 1,600 local batches after step 50 skips 3,200 global positions.
    permutation = torch.randperm(DATASET_ROWS, generator=torch.Generator(device="cpu").manual_seed(SEED)).tolist()
    seen_count = CHECKPOINT_STEP * GLOBAL_BATCH
    seen_ids = {ids[index] for index in permutation[:seen_count]}
    remaining = permutation[seen_count:]
    if len(remaining) != DATASET_ROWS - seen_count or seen_ids.intersection(ids[index] for index in remaining):
        raise ValueError("The selected demonstrations overlap checkpoint-250 training rows")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = [
            pool.submit(
                check_step,
                dataset_path,
                step,
                permutation[(step - 1) * GLOBAL_BATCH : step * GLOBAL_BATCH],
                counts[step],
            )
            for step in VERIFY_STEPS
        ]
        verified = [check.result() for check in checks]

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="neso-robot-selection-", dir=output.parent) as temporary:
        staging = Path(temporary) / "robotics"
        staging.mkdir(mode=0o700)
        rows = staging / "unseen.jsonl"
        with rows.open("x") as stream:
            for index in remaining:
                stream.write(json.dumps({"index": index, "id": ids[index]}, ensure_ascii=False) + "\n")
        history = hashlib.sha256((checkpoint / "trainer_state.json").read_bytes()).hexdigest()
        receipt = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_trainer_state_sha256": history,
            "source_dataset": str(dataset_path.resolve()),
            "source_dataset_revision": DATA_REVISION,
            "source_model_revision": MODEL_REVISION,
            "source_row_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "dataset_rows": DATASET_ROWS,
            "checkpoint_step": CHECKPOINT_STEP,
            "seed": SEED,
            "global_batch": GLOBAL_BATCH,
            "migration_step": MIGRATION_STEP,
            "seen_rows": seen_count,
            "remaining_rows": len(remaining),
            "selection_sha256": hashlib.sha256(rows.read_bytes()).hexdigest(),
            "token_counter_checks": verified,
        }
        (staging / "selection.json").write_text(json.dumps(receipt, indent=2) + "\n")
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, help="CPU workers for the token-counter checks")
    args = parser.parse_args()
    if not 1 <= args.workers <= len(VERIFY_STEPS):
        parser.error(f"workers must be between 1 and {len(VERIFY_STEPS)}")
    select(args.dataset, args.checkpoint, args.output, args.workers)


if __name__ == "__main__":
    main()
