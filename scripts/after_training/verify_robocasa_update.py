#!/usr/bin/env python
"""Check that a checkpoint holds a real optimizer update over its base model and print the receipt as JSON.

Fails when the step, the logged loss and gradient norm, the saved optimizer state, or a changed weight is missing."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from halo.robotics.update_receipts import verify_update


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="a checkpoint-<step> directory")
    parser.add_argument("--base", required=True, help="the model the run started from: a directory or a Hub id")
    parser.add_argument("--base-revision", default=None, help="Hub revision of --base; required for a Hub id")
    parser.add_argument("--step", type=int, required=True, help="the global step the checkpoint must be at")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base = Path(args.base)
    if not base.is_dir():
        if args.base_revision is None:
            raise SystemExit(
                f"--base {args.base} is a Hub id, so give --base-revision: the receipt must compare against the "
                "revision the run started from, not whatever main points at now"
            )
        base = Path(
            snapshot_download(args.base, revision=args.base_revision, allow_patterns=["*.json", "*.safetensors"])
        )
    print(verify_update(args.checkpoint, base, expected_step=args.step).to_json(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
