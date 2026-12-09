#!/usr/bin/env python
"""Freeze a RoboCasa or LIBERO evaluation cohort against a running simulator, named by the digest of all it freezes.

Starts each seeded episode once on ``--backend`` servers it launches (``--sim-python``) or reaches
(``--sim-endpoints``) and records the simulator's identity, each task's horizon from the simulator's registry (an
override from ``--horizons`` is marked as one), the scene and start digest every seed resolves to, and the settings
every run decides with: a temperature, or the Flow-SDE schedule a flow-matching policy samples under."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from halo.robotics.artifacts import ImageStore
from halo.robotics.evaluation.cohorts import EvaluationCohort, EvaluationSettings, build_cohort, write_cohort
from halo.robotics.libero import LIBERO_BACKEND
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.rollouts.policy_workers import build_flow_sampling
from halo.robotics.simulation.worker_pool import build_simulator_pool
from scripts.cli_arguments import add_flow_schedule_args, resolve_flow_schedule_args

_BACKENDS = {"robocasa": ROBOCASA_BACKEND, "libero": LIBERO_BACKEND}


def _horizons(text: str) -> dict[str, int]:
    """An inline JSON object, or the path of a file holding one."""
    return json.loads(text if text.lstrip().startswith("{") else Path(text).read_text())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="cohort name, part of every episode id and the report's title")
    parser.add_argument(
        "--backend", default="robocasa", choices=sorted(_BACKENDS), help="simulator the cohort runs on (robocasa)"
    )
    parser.add_argument("--tasks", required=True, help="comma-separated tasks: RoboCasa's, or a LIBERO suite's")
    parser.add_argument(
        "--horizons", default=None, help="JSON object of task -> horizon overriding the native ones, inline or a path"
    )
    parser.add_argument(
        "--scene-split",
        default="target",
        choices=[split for backend in _BACKENDS.values() for split in backend.scene_splits],
        help="scene split: RoboCasa's (default target), or a LIBERO suite",
    )
    parser.add_argument("--episodes-per-task", type=int, default=50, help="episodes per task (default 50)")
    parser.add_argument(
        "--first-seed",
        type=int,
        default=7,
        help="seed of each task's first episode (default 7, RoboCasa's); a LIBERO seed is an init state's index",
    )
    parser.add_argument("--image-size", type=int, default=256, help="square frame size (default 256)")
    parser.add_argument("--executed-steps", type=int, default=None, help="actions run per decision (default: all)")
    parser.add_argument(
        "--temperature", type=float, default=None, help="sampling temperature; 0 decodes the mode (not flow policies)"
    )
    add_flow_schedule_args(parser)
    simulators = parser.add_mutually_exclusive_group(required=True)
    simulators.add_argument(
        "--sim-python", default=None, help="interpreter of the backend's simulator environment to launch"
    )
    simulators.add_argument(
        "--sim-endpoints", default="", help="comma-separated URLs of running servers, instead of launching"
    )
    parser.add_argument("--sim-workers", type=int, default=1, help="simulator servers to launch (default 1)")
    parser.add_argument(
        "--sim-gpus",
        default="",
        help="comma-separated CUDA device ids the launched simulator servers render on, one per worker in turn",
    )
    parser.add_argument("--out", type=Path, required=True, help="cohort JSON to write")
    return parser.parse_args(argv)


def _settings(args: argparse.Namespace) -> EvaluationSettings:
    """The executed steps and the one sampling setting the flags name. Exits, as collect_rollouts.py would before it
    runs the cohort, unless a RoboCasa cohort samples at a temperature and a LIBERO one under a Flow-SDE schedule of
    explicit steps that runs a chunk's first --executed-steps actions."""
    schedule = resolve_flow_schedule_args(args, native_num_steps=None)
    if args.backend == "libero":
        if schedule is None or args.temperature is not None:
            raise SystemExit(
                "--backend libero freezes a flow-matching policy's sampler: give --flow-schedule, and no --temperature"
            )
        if args.executed_steps is None:
            raise SystemExit("--flow-schedule: give --executed-steps, the actions of a chunk each decision runs")
        sampling = build_flow_sampling(schedule)
    else:
        if args.temperature is None or schedule is not None:
            raise SystemExit("--backend robocasa freezes a temperature: give --temperature, and no --flow-schedule")
        sampling = {"temperature": args.temperature}
    return EvaluationSettings(executed_steps=args.executed_steps, sampling=sampling)


async def _freeze(args: argparse.Namespace, images: ImageStore) -> EvaluationCohort:
    backend = _BACKENDS[args.backend]
    if args.scene_split not in backend.scene_splits:
        raise SystemExit(
            f"--backend {args.backend} serves the scene splits {list(backend.scene_splits)}, not {args.scene_split}"
        )
    settings = _settings(args)
    pool = build_simulator_pool(
        images,
        backend=backend,
        sim_python=args.sim_python,
        endpoints=[url for url in args.sim_endpoints.split(",") if url],
        num_workers=args.sim_workers,
        gpus=tuple(int(d) for d in args.sim_gpus.split(",") if d),
    )
    async with pool:
        return await build_cohort(
            pool,
            args.name,
            args.tasks.split(","),
            scene_split=args.scene_split,
            episodes_per_task=args.episodes_per_task,
            first_seed=args.first_seed,
            cameras=backend.default_cameras,
            image_size=args.image_size,
            settings=settings,
            scene_ids=backend.scene_ids,
            horizon_overrides=None if args.horizons is None else _horizons(args.horizons),
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # The first frame of every reset is decoded on arrival; the cohort keeps none of them.
    with tempfile.TemporaryDirectory() as frames:
        cohort = asyncio.run(_freeze(args, ImageStore(frames)))
    write_cohort(cohort, args.out)
    summary = {
        "cohort": cohort.name,
        "episodes": len(cohort.episodes),
        "digest": cohort.digest,
        "simulator": cohort.simulator,
        "horizons": {task: horizon.horizon for task, horizon in cohort.horizons.items()},
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
