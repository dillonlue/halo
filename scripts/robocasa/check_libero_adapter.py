#!/usr/bin/env python
"""Check on a live RoboCasa simulator that the LIBERO adapter's actions move PandaOmron as LIBERO's fixed arm moves.

Runs the scripted LIBERO actions of ``PHASES`` through ``libero_to_panda_omron`` in one ``--task`` episode, prints the
measurements as JSON, and exits non-zero unless each delta moved the end effector along its base-frame axis whatever
the base's yaw, the base and torso stayed put, and the gripper closed and opened."""

import argparse
import asyncio
import json
import math
import tempfile

import numpy as np
import torch

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.gem4.libero import libero_to_panda_omron
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.worker_pool import build_simulator_pool

# Each phase: its name, the denormalized LIBERO action it repeats (OSC deltas in units of 0.05 m and 0.5 rad, then the
# release's gripper output, 1 open and 0 closed) and how many steps.
PHASES = (
    ("forward", (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), 10),
    ("left", (0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0), 10),
    ("up", (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0), 10),
    ("yaw", (0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0), 10),
    ("close", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 20),
    ("open", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), 20),
)
# What a phase must reach: a translation phase moves at least MIN_MOTION_M along its axis, and every other axis moves
# less than OFF_AXIS_RATIO of that; the yaw phase turns at least MIN_TURN_RAD about the base's z.
MIN_MOTION_M = 0.02
OFF_AXIS_RATIO = 0.5
MIN_TURN_RAD = 0.1
# The base centre (which rides the torso) may drift at most this far, and yaw this much, over the whole episode.
MAX_BASE_DRIFT_M = 0.005
MAX_BASE_TURN_RAD = math.radians(0.5)
# Closing must shut each finger by at least this much of its ~0.04 rad travel, and opening must reopen it.
MIN_FINGER_TRAVEL = 0.01


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    simulators = parser.add_mutually_exclusive_group(required=True)
    simulators.add_argument("--sim-python", default=None, help="interpreter of the halo-robocasa environment")
    simulators.add_argument("--sim-endpoints", default="", help="comma-separated URLs of running servers")
    parser.add_argument(
        "--sim-gpus",
        default="",
        help="comma-separated CUDA device ids the launched simulator servers render on, one per worker in turn",
    )
    parser.add_argument("--task", default="CloseCabinet", help="RoboCasa task whose kitchen the arm moves in")
    parser.add_argument("--scene-split", default="target", choices=ROBOCASA_BACKEND.scene_splits, help="scene split")
    parser.add_argument("--seed", type=int, default=0, help="episode seed (default 0)")
    return parser.parse_args(argv)


def _rotation(quat_xyzw) -> np.ndarray:
    x, y, z, w = quat_xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
    )
    return axis / (2 * math.sin(angle)) * angle


def _wrapped(angle: float) -> float:
    """``angle`` in [-pi, pi), so a heading that crosses +-180 degrees reads as the small turn it is."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _yaw(quat_xyzw) -> float:
    x, y, z, w = quat_xyzw
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _phase_checks(name: str, before: dict, after: dict) -> dict:
    """The measurements of one phase from the states before and after it, with whether they pass."""
    moved = np.subtract(after["robot0_base_to_eef_pos"], before["robot0_base_to_eef_pos"])
    record = {"eef_motion_base_frame_m": moved.round(4).tolist()}
    axis = {"forward": 0, "left": 1, "up": 2}.get(name)
    if axis is not None:
        off_axis = np.delete(np.abs(moved), axis)
        record["passed"] = bool(moved[axis] > MIN_MOTION_M and np.all(off_axis < OFF_AXIS_RATIO * moved[axis]))
        base_rotation = _rotation(after["robot0_base_quat"])
        record["eef_motion_world_frame_m"] = (base_rotation @ moved).round(4).tolist()
    elif name == "yaw":
        turn = _rotation_vector(
            _rotation(after["robot0_base_to_eef_quat"]) @ _rotation(before["robot0_base_to_eef_quat"]).T
        )
        record["eef_turn_base_frame_rad"] = turn.round(4).tolist()
        record["passed"] = bool(turn[2] > MIN_TURN_RAD and np.all(np.abs(turn[:2]) < OFF_AXIS_RATIO * turn[2]))
    else:
        fingers = np.subtract(np.abs(after["robot0_gripper_qpos"]), np.abs(before["robot0_gripper_qpos"]))
        record["finger_travel"] = fingers.round(4).tolist()
        sign = -1.0 if name == "close" else 1.0
        record["passed"] = bool(np.all(sign * fingers > MIN_FINGER_TRAVEL))
    return record


async def _check(args: argparse.Namespace, images: ImageStore) -> dict:
    horizon = sum(steps for _, _, steps in PHASES) + 1
    spec = EpisodeSpec(
        f"libero-adapter-check-{args.task}-seed{args.seed}",
        args.task,
        args.scene_split,
        args.seed,
        horizon,
        ("robot0_eye_in_hand",),
        64,
        64,
    )

    async def play(client, session) -> dict:
        start = session.observation.state
        before, phases, states = start, {}, [start]
        for name, action, steps in PHASES:
            rows = libero_to_panda_omron(torch.tensor([action] * steps, dtype=torch.float64)).numpy()
            batch = await client.step(session, rows, request_id=f"{session.session_id}-{name}", policy_version=None)
            if len(batch.steps) != steps:
                raise RuntimeError(
                    f"phase {name} ended after {len(batch.steps)} of {steps} steps: {batch.termination}"
                )
            states += [step.observation.state for step in batch.steps]
            after = batch.steps[-1].observation.state
            phases[name] = _phase_checks(name, before, after)
            before = after
        drift = max(float(np.linalg.norm(np.subtract(s["robot0_base_pos"], start["robot0_base_pos"]))) for s in states)
        turn = max(abs(_wrapped(_yaw(s["robot0_base_quat"]) - _yaw(start["robot0_base_quat"]))) for s in states)
        base = {
            "start_yaw_deg": round(math.degrees(_yaw(start["robot0_base_quat"])), 2),
            "max_drift_m": round(drift, 5),
            "max_turn_deg": round(math.degrees(turn), 4),
            "passed": drift < MAX_BASE_DRIFT_M and turn < MAX_BASE_TURN_RAD,
        }
        return {"task": args.task, "seed": args.seed, "scene": session.scene.get("layout_id"), "base": base, **phases}

    pool = build_simulator_pool(
        images,
        backend=ROBOCASA_BACKEND,
        sim_python=args.sim_python,
        endpoints=[url for url in args.sim_endpoints.split(",") if url],
        gpus=tuple(int(d) for d in args.sim_gpus.split(",") if d),
    )
    async with pool:
        return await pool.run_episode(spec, play)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with tempfile.TemporaryDirectory() as directory:
        report = asyncio.run(_check(args, ImageStore(directory)))
    report["passed"] = all(part["passed"] for part in report.values() if isinstance(part, dict))
    print(json.dumps(report, indent=1), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
