#!/usr/bin/env python
"""Write a RoboCasa evaluation cohort: seeded episodes of each task at RoboCasa's own horizons, named by a digest.

The same cohort file goes to every policy and feedback setting a report compares. RoboCasa's benchmark scripts run
50 episodes per task from seed 7."""

import argparse
import json
from pathlib import Path

from halo.robotics.evaluation.cohorts import build_cohort, write_cohort
from halo.robotics.robocasa import ROBOCASA_CAMERAS


def _horizons(text: str) -> dict[str, int]:
    """An inline JSON object, or the path of a file holding one."""
    return json.loads(text if text.lstrip().startswith("{") else Path(text).read_text())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="cohort name, part of every episode id")
    parser.add_argument("--tasks", required=True, help="comma-separated RoboCasa tasks")
    parser.add_argument("--horizons", required=True, help="JSON object of task -> horizon, inline or a file path")
    parser.add_argument("--scene-split", default="target", choices=["pretrain", "target", "all"], help="scene split")
    parser.add_argument("--episodes-per-task", type=int, default=50, help="episodes per task (default 50)")
    parser.add_argument("--first-seed", type=int, default=7, help="seed of each task's first episode (default 7)")
    parser.add_argument("--image-size", type=int, default=256, help="square frame size (default 256)")
    parser.add_argument("--out", type=Path, required=True, help="cohort JSON to write")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cohort = build_cohort(
        args.name,
        args.tasks.split(","),
        scene_split=args.scene_split,
        episodes_per_task=args.episodes_per_task,
        first_seed=args.first_seed,
        horizons=_horizons(args.horizons),
        cameras=ROBOCASA_CAMERAS,
        image_size=args.image_size,
    )
    write_cohort(cohort, args.out)
    print(json.dumps({"cohort": cohort.name, "episodes": len(cohort.episodes), "digest": cohort.digest}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
