#!/usr/bin/env python
"""Replay a recorded demonstration's actions open-loop through a simulator server, from its first recorded state.

The check of the action path: with no model, the recorded actions must drive the simulator to the task's success, so
action units, gripper sign, controller and success detection hold. The demonstration is a bundle, an ``.npz`` with
``actions`` (rows in the server's action order), ``states`` (MuJoCo's flattened states; the replay starts from the
first), ``model_xml`` (the model file it was recorded in), ``scene`` (JSON: RoboCasa's ep_meta, ``{}`` for LIBERO),
``task`` and ``scene_split``. Writes the report without its step log to OUT/report.json and the step log, one JSON
object per step, to OUT/steps.jsonl; a server started with ``--video-dir`` writes the first camera's video. Prints
the summary and exits non-zero when success never fires."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import aiohttp
import numpy as np

from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LIBERO_BACKEND
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.client import SimulatorClient

BACKENDS = {backend.server_name: backend for backend in (ROBOCASA_BACKEND, LIBERO_BACKEND)}
# The report's fields the summary prints.
_SUMMARY = (
    "steps",
    "first_success_step",
    "open_loop_success",
    "final_state_success",
    "max_state_error",
    "median_state_error",
    "first_step_over_tolerance",
    "video_path",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True, type=Path, help="the demonstration bundle (.npz)")
    parser.add_argument("--sim-endpoint", required=True, help="URL of a running simulator server")
    parser.add_argument("--backend", required=True, choices=sorted(BACKENDS), help="the server's backend")
    parser.add_argument("--cameras", default=None, help="comma-separated cameras (default: the backend's)")
    parser.add_argument("--image-size", type=int, default=128, help="frame side in pixels (default 128)")
    parser.add_argument("--tolerance", type=float, default=0.01, help="state error that counts as drift")
    parser.add_argument("--out", required=True, type=Path, help="directory for report.json and steps.jsonl")
    return parser.parse_args(argv)


async def _replay(args: argparse.Namespace, bundle: dict, images: ImageStore) -> dict:
    backend = BACKENDS[args.backend]
    cameras = tuple(args.cameras.split(",")) if args.cameras else backend.default_cameras
    task, scene_split = str(bundle["task"]), str(bundle["scene_split"])
    actions = np.asarray(bundle["actions"], dtype=np.float64)
    spec = EpisodeSpec(
        f"replay-{args.bundle.stem}", task, scene_split, 0, len(actions), cameras, args.image_size, args.image_size
    )
    async with aiohttp.ClientSession() as http:
        client = SimulatorClient(args.sim_endpoint, http, images, backend=backend)
        await client.verify_identity()
        return await client.replay(
            spec,
            model_xml=str(bundle["model_xml"]),
            scene=json.loads(str(bundle["scene"])),
            states=np.asarray(bundle["states"], dtype=np.float64),
            actions=actions,
            tolerance=args.tolerance,
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with np.load(args.bundle) as archive:
        bundle = {key: archive[key] for key in archive.files}
    with tempfile.TemporaryDirectory() as directory:
        report = asyncio.run(_replay(args, bundle, ImageStore(directory)))
    args.out.mkdir(parents=True, exist_ok=True)
    step_log = report.pop("step_log")
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.out / "steps.jsonl").write_text("".join(json.dumps(step) + "\n" for step in step_log))
    summary = {"task": str(bundle["task"]), **{key: report.get(key) for key in _SUMMARY}}
    print(json.dumps(summary), flush=True)
    return 0 if report["first_success_step"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
