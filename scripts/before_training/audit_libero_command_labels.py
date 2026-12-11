#!/usr/bin/env python
"""Audit LIBERO's command labels against what they make the arm do on native LIBERO.

Labels every demonstration of the train manifests (``--manifest``, over ``--store``) at ``--chunk-steps`` and checks
each gripper label against the recorded gripper command, the fingers' response and the executor's command
(``audit_gripper_labels``). For ``--demonstrations-per-task`` clean demonstrations of each task, replays the recorded
actions open loop on halo-libero servers (``--sim-python`` with ``--sim-workers``, or ``--sim-endpoints``) from the init
state ``match_init_states`` finds closest to the demonstration's start, among ``--init-states``, for every task or
those ``--tasks`` names. At each segment's
start it snapshots the state, runs the segment's label through the LIBERO tool executor from it, restores the state and
replays on. Each move label is held to the demonstrator's displacement and turn (``audit_move_label``), beside how the
open-loop replay reproduced them, and each gripper label run from its start reports the fingers' response. Writes
``report.json`` into ``--out``, with each check's distribution per suite and phase and every disagreement with its
demonstration id, and prints its summary."""

import argparse
import asyncio
import json
import random
import tempfile
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.datasets.libero_command_audit import (
    audit_gripper_labels,
    audit_move_label,
    read_recorded_pose,
    summarize_audit,
)
from halo.robotics.datasets.libero_primitives import (
    build_libero_start_spec,
    execute_tool_command,
    match_init_states,
    parse_init_states,
)
from halo.robotics.datasets.libero_subgoals import SubgoalLabelReport, build_subgoal_label_report
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import (
    LIBERO_BACKEND,
    LIBERO_GRIPPER_INDEX,
    LIBERO_SETTLED_GRIPPER_COMMAND,
    EndEffectorPose,
    read_end_effector_pose,
    read_gripper_gap,
)
from halo.robotics.schema import RobotTrajectory
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool, build_simulator_pool

# The disagreements report.json lists, at most, per check.
_LISTED = 200
_MOVE_KEYS = ("cosine", "length_ratio", "start_drift_m", "replayed_cosine", "replayed_length_ratio")
_TURN_KEYS = (
    "turn_error_deg",
    "replayed_turn_error_deg",
    "turn_error_extrinsic_deg",
    "turn_error_body_frame_deg",
    "turn_error_intrinsic_deg",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True, help="trajectory store of the demonstrations")
    parser.add_argument("--manifest", type=Path, action="append", required=True, help="a suite's train manifest")
    parser.add_argument("--out", type=Path, required=True, help="directory for report.json")
    parser.add_argument("--sim-python", help="interpreter of the halo-libero environment to launch servers with")
    parser.add_argument("--sim-workers", type=int, default=1, help="servers to launch (1)")
    parser.add_argument("--sim-endpoints", default="", help="comma-separated URLs of running halo-libero servers")
    parser.add_argument("--tasks", help="comma-separated tasks to replay (default: every task of the manifests)")
    parser.add_argument("--demonstrations-per-task", type=int, default=5, help="replayed demonstrations per task (5)")
    parser.add_argument("--init-states", default="10-49", help="init states to replay from, as FIRST-LAST (10-49)")
    parser.add_argument("--chunk-steps", type=int, default=8, help="the expert's chunk, over which labels settle (8)")
    parser.add_argument("--max-command-steps", type=int, default=88, help="a label's step cap (88)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the replayed demonstrations' choice (0)")
    return parser.parse_args(argv)


def _replayed_motion(start: EndEffectorPose, end: EndEffectorPose, recorded: tuple[EndEffectorPose, ...]):
    """How the open-loop replay's motion from ``start`` to ``end`` matches the ``recorded`` pair's."""
    moved, demonstrated = end.position - start.position, recorded[1].position - recorded[0].position
    norms = max(np.linalg.norm(moved) * np.linalg.norm(demonstrated), 1e-12)
    turn = (end.rotation * start.rotation.inv()) * (recorded[1].rotation * recorded[0].rotation.inv()).inv()
    return {
        "replayed_cosine": float(moved @ demonstrated / norms),
        "replayed_length_ratio": float(np.linalg.norm(moved) / max(np.linalg.norm(demonstrated), 1e-12)),
        "replayed_turn_error_deg": float(np.degrees(turn.magnitude())),
    }


async def _audit_replayed(
    pool: SimulatorWorkerPool, trajectory: RobotTrajectory, report: SubgoalLabelReport, init_state_id: int, args
) -> list[dict[str, Any]]:
    """Every segment label of ``trajectory`` run by the executor from the state the open-loop replay reaches at the
    segment's start."""
    actions = [transition.executed_action for transition in trajectory.transitions]
    states = [transition.observation.state for transition in trajectory.transitions]

    async def play(client, session):
        rows, step, current = [], 0, session.observation
        for segment in report.segments:
            if segment.start > step:
                batch = await client.step(
                    session,
                    np.asarray(actions[step : segment.start]),
                    request_id=uuid.uuid4().hex,
                    policy_version=None,
                    return_observations="last",
                )
                if batch.done:
                    break
                step, current = segment.start, batch.steps[-1].observation
            gripper = actions[step - 1][LIBERO_GRIPPER_INDEX] if step else LIBERO_SETTLED_GRIPPER_COMMAND
            state, _ = await client.snapshot(session)
            start = await client.restore(session, state, step)
            executed = await execute_tool_command(
                client,
                session,
                segment.command,
                start,
                gripper_command=gripper,
                chunk_steps=args.chunk_steps,
                max_steps=args.max_command_steps,
            )
            await client.restore(session, state, step)
            finish = executed.observations[-1]
            if segment.command.name == "set_gripper":
                change = read_gripper_gap(finish.state) - read_gripper_gap(start.state)
                closing = segment.command.arguments["gripper"] == "close"
                rows.append(
                    {
                        "phase": segment.phase,
                        "start": segment.start,
                        "executed_gap_change_m": change,
                        "outcome": executed.outcome,
                        "agrees": bool(np.sign(change) == (-1 if closing else 1)),
                    }
                )
                continue
            end = min(segment.stop, len(actions) - 1)
            if end == segment.start:
                continue
            recorded = (read_recorded_pose(states[segment.start]), read_recorded_pose(states[end]))
            entry = read_end_effector_pose(start.state)
            row = audit_move_label(segment, recorded, (entry, read_end_effector_pose(finish.state)))
            row.update(
                outcome=executed.outcome, start_drift_m=float(np.linalg.norm(entry.position - recorded[0].position))
            )
            batch = await client.step(
                session,
                np.asarray(actions[step:end]),
                request_id=uuid.uuid4().hex,
                policy_version=None,
                return_observations="last",
            )
            step, current = end, batch.steps[-1].observation
            rows.append({**row, **_replayed_motion(entry, read_end_effector_pose(current.state), recorded)})
            if batch.done:
                break
        return [{**row, "trajectory_id": trajectory.trajectory_id} for row in rows]

    spec = build_libero_start_spec(
        f"audit-{trajectory.trajectory_id}",
        trajectory.episode.scene_split,
        trajectory.episode.task,
        init_state_id,
        side=trajectory.episode.image_height,
    )
    return await pool.run_episode(spec, play)


def _summaries(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    """:func:`summarize_audit` of ``rows`` by suite and phase, and every disagreement, at most :data:`_LISTED`."""
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['suite']}/{row['phase']}"].append(row)
    return {
        "groups": {name: summarize_audit(group, keys) for name, group in sorted(groups.items())},
        "disagreements": [row for row in rows if not row["agrees"]][:_LISTED],
    }


async def _audit(args, images: ImageStore) -> dict[str, Any]:
    store = TrajectoryStore(args.store)
    rng = random.Random(args.seed)
    gripper_rows, chosen = [], defaultdict(list)
    for manifest in args.manifest:
        for trajectory in read_split(store, manifest):
            report = build_subgoal_label_report(trajectory, chunk_steps=args.chunk_steps)
            suite = trajectory.episode.scene_split
            gripper_rows += [
                {**row, "suite": suite, "trajectory_id": trajectory.trajectory_id}
                for row in audit_gripper_labels(trajectory, report)
            ]
            if not report.problems and (args.tasks is None or trajectory.episode.task in args.tasks.split(",")):
                chosen[suite, trajectory.episode.task].append((trajectory, report))
    endpoints = [url for url in args.sim_endpoints.split(",") if url]
    pool = build_simulator_pool(
        images, backend=LIBERO_BACKEND, sim_python=args.sim_python, endpoints=endpoints, num_workers=args.sim_workers
    )
    replayed = []
    async with pool:
        work = []
        for (suite, _), clean in sorted(chosen.items()):
            picked = rng.sample(clean, min(args.demonstrations_per_task, len(clean)))
            matches = await match_init_states(
                pool, [t for t, _ in picked], store.images, parse_init_states(args.init_states)
            )
            for trajectory, report in picked:
                init_state_id, distance = matches[trajectory.trajectory_id]
                work.append((suite, distance, _audit_replayed(pool, trajectory, report, init_state_id, args)))
        for (suite, distance, _), rows in zip(work, await asyncio.gather(*(job for *_, job in work)), strict=True):
            replayed += [{**row, "suite": suite, "frame_distance": distance} for row in rows]
    moves = [row for row in replayed if "cosine" in row]
    return {
        "demonstrations": {"labeled": len({row["trajectory_id"] for row in gripper_rows}), "replayed": len(work)},
        "gripper_labels": _summaries(gripper_rows, ("gap_change_m",)),
        "executed_gripper_labels": _summaries(
            [row for row in replayed if "cosine" not in row], ("executed_gap_change_m",)
        ),
        "move_labels": _summaries(moves, (*_MOVE_KEYS, "frame_distance")),
        "turning_move_labels": _summaries([row for row in moves if row["label_turn_deg"] > 0], _TURN_KEYS),
        "settings": json.loads(json.dumps(vars(args), default=str)),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with tempfile.TemporaryDirectory() as directory:
        report = asyncio.run(_audit(args, ImageStore(directory)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    summary = {
        name: {
            group: {key: value for key, value in result.items() if key in ("count", "agree")}
            for group, result in report[name]["groups"].items()
        }
        for name in ("gripper_labels", "executed_gripper_labels", "move_labels", "turning_move_labels")
    }
    print(json.dumps({"demonstrations": report["demonstrations"], **summary}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
