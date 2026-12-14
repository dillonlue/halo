"""Materialize the pinned public Neso release as a local Arrow dataset."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, load_from_disk
from huggingface_hub import snapshot_download
from neso_sft_data import DATA_REVISION, DATASET


def prepare(destination, download=False):
    expected = 18_249
    if destination.exists():
        actual = len(load_from_disk(str(destination)))
        if actual != expected:
            raise ValueError(f"Expected {expected} trajectories in {destination}, found {actual}")
        return
    pattern = "data/train-*.parquet"
    snapshot = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=DATA_REVISION,
            local_files_only=not download,
            allow_patterns=[pattern],
            token=False,
        )
    )
    sources = sorted(snapshot.glob(pattern))
    if len(sources) != 191:
        raise ValueError(f"Expected 191 parquet shards, found {len(sources)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix="neso-arrow-") as cache,
        TemporaryDirectory(prefix="data-writing-", dir=destination.parent) as work,
    ):
        data = Dataset.from_parquet([str(path) for path in sources], cache_dir=cache)
        if len(data) != expected:
            raise ValueError(f"Expected {expected} trajectories, found {len(data)}")
        staging = Path(work) / "dataset"
        data.save_to_disk(str(staging), max_shard_size="1GB", num_proc=2)
        staging.rename(destination)
    print(json.dumps({"event": "dataset_ready", "rows": expected, "path": str(destination)}), flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--download", action="store_true", help="Allow downloads from the public Hub")
    args = parser.parse_args()
    prepare(args.dataset, download=args.download)
