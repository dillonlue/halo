#!/usr/bin/env python
"""Write the chat SFT dataset of a RoboCasa split: one row per demonstrated decision, ready for scripts/training/sft.py.

Reads the split manifest (verified first) and saves a Hugging Face dataset of ``messages``, ``images`` and ``tools``:
the chat policy's prompt at each decision and its frames, digest-checked, so training never reads the store. The
dataset's ``robocasa_prompt.json`` records the prompt format and the manifest digest it was built from; both are
built beside ``--out`` and renamed into place together."""

import argparse
import json
import tempfile
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Image, List, Value

from halo.checkpoint.atomic import clear_staging_path
from halo.robotics.artifacts import TrajectoryStore, read_manifest
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.chat_policy import ChatPromptFormat
from halo.robotics.policies.chat_training_rows import chat_training_rows
from halo.robotics.robocasa import ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_loading import CHAT_PROMPT_RECORD_FILE

_FEATURES = Features(
    {
        "trajectory_id": Value("string"),
        "step_index": Value("int64"),
        "messages": Value("string"),
        "images": List(Image()),
        "tools": Value("string"),
    }
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True, help="trajectory store root")
    parser.add_argument("--manifest", type=Path, required=True, help="split manifest (<split>.json) to build from")
    parser.add_argument("--out", type=Path, required=True, help="directory to save the dataset to (must not exist)")
    parser.add_argument(
        "--action-format", choices=["action_tokens", "robot_tools"], default="action_tokens", help="answer format"
    )
    parser.add_argument(
        "--cameras", default=",".join(ROBOCASA_CAMERAS), help="comma-separated cameras shown at each decision"
    )
    parser.add_argument("--actions-per-decision", type=int, default=8, help="actions each decision predicts (8)")
    parser.add_argument("--history", type=int, default=0, help="earlier observations shown per decision (0)")
    return parser.parse_args(argv)


def _split_rows(store: TrajectoryStore, manifest: Path, prompt: ChatPromptFormat) -> Iterator[dict[str, Any]]:
    for trajectory in read_split(store, manifest):
        yield from chat_training_rows(trajectory, prompt, store.images)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; built datasets are not overwritten")
    store = TrajectoryStore(args.store)
    prompt = ChatPromptFormat(
        action_format=args.action_format,
        cameras=tuple(args.cameras.split(",")),
        state_keys=ROBOCASA_STATE_KEYS,
        actions_per_decision=args.actions_per_decision,
        history=args.history,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A build that dies part way leaves only this staging directory, never an --out without its record.
    staged = Path(clear_staging_path(args.out))
    # Streamed through a cache of its own beside the output, so the frames never sit in memory together and no
    # earlier build's cache can stand in for this one.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as cache:
        dataset = Dataset.from_generator(
            _split_rows,
            features=_FEATURES,
            gen_kwargs={"store": store, "manifest": args.manifest, "prompt": prompt},
            cache_dir=cache,
        )
        if not len(dataset):
            raise SystemExit(f"{args.manifest} yields no rows")
        dataset.save_to_disk(str(staged))
        trajectories = len(set(dataset["trajectory_id"]))
    record = {
        "prompt": asdict(prompt),
        "manifest": str(args.manifest),
        "manifest_digest": read_manifest(args.manifest).digest,
        "rows": len(dataset),
        "trajectories": trajectories,
    }
    (staged / CHAT_PROMPT_RECORD_FILE).write_text(json.dumps(record, indent=2))
    staged.rename(args.out)
    print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
