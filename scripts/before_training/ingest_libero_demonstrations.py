#!/usr/bin/env python
"""Ingest a LeRobot LIBERO image dataset into a trajectory store and write hashed split manifests.

Reads the suite's pinned dataset revision from the Hub cache (downloading it if absent), checks and stores every
episode under ``--store``, splits each task's episodes by trajectory, and writes one manifest per split under
``--manifest-dir`` recording the train split's normalization statistics. Prints one JSON line per refused episode
and a final summary; ``--release-meta`` adds the deviation of the whole suite's statistics from a release's own."""

import argparse
import json
import logging
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_demonstrations import (
    LEROBOT_LIBERO_DATASETS,
    build_manifest_metadata,
    ingest_data_file,
    read_lerobot_libero,
    release_statistics_deviation,
)
from halo.robotics.datasets.splits import assign_stratified_splits, parse_split_fractions, write_split_manifests
from halo.robotics.policies.gem4.release import release_norm_stats

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", choices=sorted(LEROBOT_LIBERO_DATASETS), help="LIBERO suite whose dataset to ingest")
    parser.add_argument("--store", type=Path, required=True, help="trajectory store root to write into")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="directory for <split>.json manifests")
    parser.add_argument(
        "--splits",
        default="train=0.9,validation=0.1",
        help="name=fraction pairs, in order, one named train (default train=0.9,validation=0.1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the hash that orders each task (default 0)")
    parser.add_argument("--workers", type=int, default=1, help="processes decoding and storing data files")
    parser.add_argument(
        "--release-meta", type=Path, default=None, help="a release's meta.json to compare the suite's statistics with"
    )
    return parser.parse_args(argv)


def _rows(ingested: dict[str, dict[str, Any]], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate([ingested[t]["states"] for t in ids]),
        np.concatenate([ingested[t]["actions"] for t in ids]),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    fractions = parse_split_fractions(args.splits)
    if "train" not in fractions:
        raise SystemExit(f"--splits {args.splits!r} names no train split, whose rows the statistics are taken from")
    repo, revision = LEROBOT_LIBERO_DATASETS[args.suite]
    root = snapshot_download(repo, repo_type="dataset", revision=revision)
    source = read_lerobot_libero(root, repo=repo, revision=revision, suite=args.suite)
    ingest = partial(ingest_data_file, source, args.store)
    if args.workers > 1:
        # Spawned, not forked: the parent's reader threads would be copied mid-state.
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = [result for file_results in pool.map(ingest, source.data_files) for result in file_results]
    else:
        results = [result for data_file in source.data_files for result in ingest(data_file)]
    for refusal in (r for r in results if r["event"] == "refused"):
        print(json.dumps(refusal), flush=True)
    seen = Counter(r["episode_index"] for r in results)
    missing = sorted(set(source.episode_lengths) - set(seen))
    repeated = sorted(index for index, count in seen.items() if count > 1)
    if missing or repeated:
        raise SystemExit(
            f"the data files of {repo}@{revision} hold no rows of episodes {missing[:10]} and rows of episodes "
            f"{repeated[:10]} in several files; every episode must sit whole in one file"
        )
    ingested = {r["trajectory_id"]: r for r in results if r["event"] == "ingested"}
    if not ingested:
        raise SystemExit(f"no episode of {repo}@{revision} was ingested; {len(results)} refused")
    task_ids = {trajectory_id: result["task_id"] for trajectory_id, result in ingested.items()}
    strata = {trajectory_id: str(task_id) for trajectory_id, task_id in task_ids.items()}
    splits = assign_stratified_splits(sorted(ingested), strata, fractions, args.seed)
    if not splits["train"]:
        raise SystemExit(f"--splits {args.splits!r} leaves the train split empty; its statistics need rows")
    metadata = build_manifest_metadata(
        source, splits, task_ids, _rows(ingested, splits["train"]), seed=args.seed, fractions=fractions
    )
    manifests = write_split_manifests(TrajectoryStore(args.store), splits, args.manifest_dir, metadata=metadata)
    summary = {
        "event": "summary",
        "dataset": f"{repo}@{revision}",
        "ingested": len(ingested),
        "frames": sum(len(r["actions"]) for r in ingested.values()),
        "refused": len(results) - len(ingested),
        "splits": {name: {"trajectories": len(splits[name]), "digest": m.digest} for name, m in manifests.items()},
        "tasks": {task["task_id"]: task["episodes"] for task in metadata["tasks"]},
    }
    if args.release_meta is not None:
        meta = json.loads(args.release_meta.read_text())
        # In episode order: the release summed its float32 rows in that order.
        in_dataset_order = sorted(ingested, key=lambda trajectory_id: ingested[trajectory_id]["episode_index"])
        summary["release_deviation"] = release_statistics_deviation(
            *_rows(ingested, in_dataset_order), len(ingested), release_norm_stats(meta)
        )
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
