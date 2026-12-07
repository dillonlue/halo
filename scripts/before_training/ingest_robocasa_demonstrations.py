#!/usr/bin/env python
"""Ingest RoboCasa365 demonstration exports into a trajectory store and write hashed split manifests.

Reads the ``episode_<index>/`` directories ``halo-robocasa-export-demonstrations`` wrote, checks each one, stores its
frames and trajectory under ``--store``, and writes one manifest per split under ``--manifest-dir``. Prints one JSON
line per episode and a final summary."""

import argparse
import json
import logging
from pathlib import Path

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import DemonstrationError, build_demonstration
from halo.robotics.datasets.splits import assign_splits, scene_key, write_split_manifests

logger = logging.getLogger(__name__)


def _fractions(text: str) -> dict[str, float]:
    pairs = [part.split("=", 1) for part in text.split(",")]
    return {name.strip(): float(value) for name, value in pairs}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exports", type=Path, nargs="+", help="export directories holding episode_<index>/ folders")
    parser.add_argument("--store", type=Path, required=True, help="trajectory store root to write into")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="directory for <split>.json manifests")
    parser.add_argument(
        "--scene-split", required=True, choices=["pretrain", "target"], help="RoboCasa scene split the data came from"
    )
    parser.add_argument(
        "--cameras", default=None, help="comma-separated cameras to keep (default: every exported one)"
    )
    parser.add_argument(
        "--splits",
        default="train=0.9,validation=0.1",
        help="name=fraction pairs, in order (default train=0.9,validation=0.1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the hash that assigns splits (default 0)")
    parser.add_argument(
        "--isolate-scenes",
        default="",
        help="comma-separated splits that may share no (task, layout, style) scene; splits are then drawn per scene",
    )
    parser.add_argument(
        "--allow-unreplayed", action="store_true", help="accept exports written without --replay (no success check)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    store = TrajectoryStore(args.store)
    cameras = tuple(args.cameras.split(",")) if args.cameras else None
    ingested, refused, scenes = [], [], {}
    for export_root in args.exports:
        for episode_dir in sorted(export_root.glob("episode_*")):
            try:
                trajectory = build_demonstration(
                    episode_dir,
                    store.images,
                    scene_split=args.scene_split,
                    cameras=cameras,
                    require_replay=not args.allow_unreplayed,
                )
                # A stored trajectory never changes, so an id already holding other content refuses this episode.
                store.write(trajectory)
            except (DemonstrationError, FileExistsError) as error:
                refused.append({"export": str(episode_dir), "reason": str(error)})
                print(json.dumps({"event": "refused", **refused[-1]}), flush=True)
                continue
            ingested.append(trajectory.trajectory_id)
            scenes[trajectory.trajectory_id] = scene_key(trajectory)
            replay = trajectory.provenance["replay"] or {}
            print(
                json.dumps(
                    {
                        "event": "ingested",
                        "trajectory_id": trajectory.trajectory_id,
                        "steps": len(trajectory.transitions),
                        "open_loop_success": replay.get("open_loop_success"),
                        "median_state_error": replay.get("median_state_error"),
                    }
                ),
                flush=True,
            )
    if not ingested:
        raise SystemExit(f"no episode was ingested; {len(refused)} refused")
    isolate_scenes = [s for s in args.isolate_scenes.split(",") if s]
    # Hashing ids would scatter one scene's episodes over every split; an isolated split needs whole scenes.
    splits = assign_splits(ingested, _fractions(args.splits), args.seed, groups=scenes if isolate_scenes else None)
    manifests = write_split_manifests(
        store,
        splits,
        args.manifest_dir,
        metadata={"scene_split": args.scene_split, "seed": args.seed, "sources": [str(p) for p in args.exports]},
        isolate_scenes=isolate_scenes,
    )
    summary = {
        "event": "summary",
        "ingested": len(ingested),
        "refused": len(refused),
        "splits": {name: {"trajectories": len(splits[name]), "digest": m.digest} for name, m in manifests.items()},
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
