#!/usr/bin/env python
"""Build LIBERO's primitive command dataset: each restored state under several feasible commands and their actions.

For each task of the demonstration train manifests (``--manifest``, one per suite, over ``--store``), restores
``--starts-per-task`` seeded starts and, for clean one-grasp demonstrations, ``--reach-states-per-task`` and
``--carry-states-per-task`` states their recorded actions reach, replayed open loop to the middle of that segment from
the init state whose settled scene frame is closest to the demonstration's first. Init states come from
``--init-states``, which by default leave out 0 to 9, the evaluation cohorts' starts among them. From each state
``build_primitive_commands`` runs through the LIBERO tool executor on halo-libero servers (``--sim-python`` with
``--sim-workers``, or ``--sim-endpoints``); ``resolve_infeasibility`` drops runs and ``select_balanced_primitives``
keeps a move or turn only beside its opposite. Writes the kept primitives with their frames and each state's snapshot
into ``--out/store``, one manifest per suite and split under ``--out/manifests/<suite>/`` (a state's primitives in one
split), balanced training subsets under ``--out/balanced-manifests/<suite>/``, and counts in ``--out/report.json``."""

import argparse
import asyncio
import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore, read_manifest
from halo.robotics.datasets.libero_primitives import (
    JOINT_LIMIT_MARGIN_RAD,
    PRIMITIVE_MOVE_SIZES_M,
    PRIMITIVE_TURN_SIZES_DEG,
    PrimitiveStart,
    PrimitiveStartKind,
    build_libero_start_spec,
    build_primitive_commands,
    build_primitive_trajectory,
    execute_tool_command,
    match_init_states,
    parse_init_states,
    read_demonstrated_workspace,
    resolve_infeasibility,
    select_balanced_primitives,
    select_training_primitives,
)
from halo.robotics.datasets.libero_subgoals import build_subgoal_label_report
from halo.robotics.datasets.splits import assign_splits, parse_split_fractions, read_split, write_split_manifests
from halo.robotics.libero import LIBERO_BACKEND, LIBERO_GRIPPER_INDEX, LIBERO_SETTLED_GRIPPER_COMMAND
from halo.robotics.policies.libero_tool_executor import LIBERO_TOOL_EXECUTOR
from halo.robotics.schema import RobotTrajectory
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool, build_simulator_pool


@dataclass(frozen=True)
class _StatePlan:
    """A state to restore at frames of ``side`` pixels: init state ``init_state_id`` of ``task``, then
    ``replayed_steps`` of ``demonstration``'s recorded actions; ``index`` cycles the move and turn sizes."""

    kind: PrimitiveStartKind
    suite: str
    task: str
    side: int
    init_state_id: int
    index: int
    demonstration: RobotTrajectory | None = None
    replayed_steps: int = 0
    frame_distance: float | None = None

    @property
    def key(self) -> str:
        source = "-" if self.demonstration is None else self.demonstration.trajectory_id
        return f"{self.suite}/{self.task}/{self.kind}/init{self.init_state_id}/{source}/{self.replayed_steps}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True, help="trajectory store of the demonstrations")
    parser.add_argument("--manifest", type=Path, action="append", required=True, help="a suite's train manifest")
    parser.add_argument("--out", type=Path, required=True, help="directory for the store, manifests and report")
    parser.add_argument("--sim-python", help="interpreter of the halo-libero environment to launch servers with")
    parser.add_argument("--sim-workers", type=int, default=1, help="servers to launch (1)")
    parser.add_argument("--sim-endpoints", default="", help="comma-separated URLs of running halo-libero servers")
    parser.add_argument("--tasks", help="comma-separated tasks to build (default: every task of the manifests)")
    parser.add_argument("--init-states", default="10-49", help="init states to start from, as FIRST-LAST (10-49)")
    parser.add_argument("--starts-per-task", type=int, default=3, help="seeded starts per task (3)")
    parser.add_argument("--reach-states-per-task", type=int, default=3, help="replayed reach states per task (3)")
    parser.add_argument("--carry-states-per-task", type=int, default=6, help="replayed carry states per task (6)")
    parser.add_argument("--chunk-steps", type=int, default=8, help="the expert's chunk, over which labels settle (8)")
    parser.add_argument("--max-command-steps", type=int, default=48, help="a command's step cap (48)")
    parser.add_argument("--splits", default="train=0.9,validation=0.1", help="split fractions over states")
    parser.add_argument("--seed", type=int, default=0, help="seed of the plan and the split (0)")
    return parser.parse_args(argv)


async def _plan_task(
    pool: SimulatorWorkerPool,
    store: TrajectoryStore,
    suite: str,
    task: str,
    side: int,
    demonstrations,
    args,
    rng,
    first,
) -> list[_StatePlan]:
    """The task's states: seeded starts, then states replayed into the reach or the carry of distinct clean
    demonstrations, each from the init state :func:`match_init_states` finds closest to it."""
    candidates = parse_init_states(args.init_states)
    plans = [
        _StatePlan("start", suite, task, side, init_state_id, first + offset)
        for offset, init_state_id in enumerate(rng.sample(candidates, args.starts_per_task))
    ]
    wanted = ["reach"] * args.reach_states_per_task + ["carry"] * args.carry_states_per_task
    chosen = rng.sample(demonstrations, min(len(demonstrations), len(wanted)))
    if not chosen:
        return plans
    matches = await match_init_states(pool, [trajectory for trajectory, _ in chosen], store.images, candidates)
    for kind, (trajectory, segments) in zip(wanted, chosen, strict=False):
        segment = next(s for s in segments if s.phase == kind)
        init_state_id, distance = matches[trajectory.trajectory_id]
        middle = (segment.start + segment.stop) // 2
        index = first + len(plans)
        plans.append(_StatePlan(kind, suite, task, side, init_state_id, index, trajectory, middle, distance))
    return plans


async def _run_state(pool: SimulatorWorkerPool, plan: _StatePlan, staged: TensorStore, args):
    """The state ``plan`` names, its snapshot staged, and every primitive command run from it; None when the replay
    ends the episode first."""

    async def play(client, session):
        gripper = LIBERO_SETTLED_GRIPPER_COMMAND
        if plan.replayed_steps:
            actions = [t.executed_action for t in plan.demonstration.transitions[: plan.replayed_steps]]
            batch = await client.step(
                session,
                np.asarray(actions),
                request_id=f"replay-{plan.key}",
                policy_version=None,
                return_observations="last",
            )
            if batch.done:
                return None
            gripper = actions[-1][LIBERO_GRIPPER_INDEX]
        state, _ = await client.snapshot(session)
        start = PrimitiveStart(
            key=plan.key,
            kind=plan.kind,
            suite=plan.suite,
            task=plan.task,
            scene=session.scene,
            init_state_id=plan.init_state_id,
            snapshot=staged.put(state),
            gripper_command=gripper,
            demonstration=None if plan.demonstration is None else plan.demonstration.trajectory_id,
            replayed_steps=plan.replayed_steps,
        )
        commands = build_primitive_commands(session.observation.instruction, gripper_command=gripper, index=plan.index)
        runs = []
        for kind, command in commands.items():
            observation = await client.restore(session, state, 0)
            executed = await execute_tool_command(
                client,
                session,
                command,
                observation,
                gripper_command=gripper,
                chunk_steps=args.chunk_steps,
                max_steps=args.max_command_steps,
            )
            runs.append((kind, command, executed))
        return start, runs

    episode_id = f"primitives-{hashlib.sha256(plan.key.encode()).hexdigest()[:16]}"
    spec = build_libero_start_spec(episode_id, plan.suite, plan.task, plan.init_state_id, side=plan.side)
    result = await pool.run_episode(spec, play)
    print(json.dumps({"event": "state", "key": plan.key, "restored": result is not None}), flush=True)
    return result


def _quantiles(values: list[float]) -> dict[str, float] | None:
    """The least, median and largest of ``values``, None for none."""
    if not values:
        return None
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def _copy_file(source: Path, destination: Path) -> None:
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def _primitive_id(key: str, kind: str) -> str:
    return f"primitive-{hashlib.sha256(f'{key}:{kind}'.encode()).hexdigest()[:24]}"


async def _build(args, staging: Path) -> dict[str, Any]:
    demonstration_store = TrajectoryStore(args.store)
    staged_images, staged_tensors = ImageStore(staging / "images"), TensorStore(staging / "tensors")
    wanted_tasks = None if args.tasks is None else set(args.tasks.split(","))
    rng = random.Random(args.seed)
    suites, workspaces, sides = {}, {}, {}
    for manifest in args.manifest:
        recorded = read_manifest(manifest).metadata
        suite = recorded["dataset"]["suite"]
        workspaces[suite], sides[suite] = read_demonstrated_workspace(manifest), recorded["frames"]["shape"][0]
        by_task = suites.setdefault(suite, {})
        for trajectory in read_split(demonstration_store, manifest):
            report = build_subgoal_label_report(trajectory, chunk_steps=args.chunk_steps)
            if wanted_tasks is None or trajectory.episode.task in wanted_tasks:
                clean = [] if report.problems else [(trajectory, report.segments)]
                by_task.setdefault(trajectory.episode.task, []).extend(clean)
    endpoints = [url for url in args.sim_endpoints.split(",") if url]
    pool = build_simulator_pool(
        staged_images,
        backend=LIBERO_BACKEND,
        sim_python=args.sim_python,
        endpoints=endpoints,
        num_workers=args.sim_workers,
    )
    async with pool:
        plans = []
        for suite, tasks in sorted(suites.items()):
            for task, demonstrations in sorted(tasks.items()):
                plans += await _plan_task(
                    pool, demonstration_store, suite, task, sides[suite], demonstrations, args, rng, len(plans)
                )
        results = await asyncio.gather(*(_run_state(pool, plan, staged_tensors, args) for plan in plans))
    starts, runs = {}, {}
    for result in results:
        if result is not None:
            start, executed_runs = result
            starts[start.key] = start
            runs.update({(start.key, kind): (command, executed) for kind, command, executed in executed_runs})
    reasons = {
        pair: resolve_infeasibility(executed, workspaces[starts[pair[0]].suite])
        for pair, (_, executed) in runs.items()
    }
    kept = select_balanced_primitives(pair for pair, reason in reasons.items() if reason is None)
    out_store = TrajectoryStore(args.out / "store")
    pairs_by_suite: dict[str, dict[str, tuple[str, str]]] = {}
    for key, kind in kept:
        start = starts[key]
        command, executed = runs[key, kind]
        trajectory = build_primitive_trajectory(
            _primitive_id(key, kind),
            start,
            kind,
            command,
            executed,
            chunk_steps=args.chunk_steps,
            max_steps=args.max_command_steps,
        )
        for ref in trajectory.image_refs():
            _copy_file(staged_images.path(ref), out_store.images.path(ref))
        _copy_file(staged_tensors.path(start.snapshot), out_store.tensors.path(start.snapshot))
        out_store.write(trajectory)
        pairs_by_suite.setdefault(start.suite, {})[trajectory.trajectory_id] = (key, kind)
    fractions = parse_split_fractions(args.splits)
    metadata = {
        "dataset": "libero_primitives",
        "demonstrations": [{"path": str(path), "digest": read_manifest(path).digest} for path in args.manifest],
        "commands": {"move_sizes_m": PRIMITIVE_MOVE_SIZES_M, "turn_sizes_deg": PRIMITIVE_TURN_SIZES_DEG},
        "executor": {
            "rule": LIBERO_TOOL_EXECUTOR,
            "chunk_steps": args.chunk_steps,
            "max_command_steps": args.max_command_steps,
        },
        "init_states": args.init_states,
        "assignment": {"unit": "state", "seed": args.seed, "fractions": fractions},
    }
    splits = {}
    for suite, pairs in sorted(pairs_by_suite.items()):
        groups = {trajectory_id: pair[0] for trajectory_id, pair in pairs.items()}
        assigned = assign_splits(sorted(groups), fractions, args.seed, groups=groups)
        workspace = workspaces[suite]
        suite_metadata = {
            **metadata,
            "suite": suite,
            "feasibility": {
                "workspace": {"low": workspace.low, "high": workspace.high},
                "joint_limit_margin_rad": JOINT_LIMIT_MARGIN_RAD,
            },
        }
        write_split_manifests(out_store, assigned, args.out / "manifests" / suite, metadata=suite_metadata)
        balanced = {
            split: select_training_primitives((pairs[i] for i in ids), seed=args.seed)
            for split, ids in assigned.items()
        }
        write_split_manifests(
            out_store,
            {split: [_primitive_id(*p) for p in selected] for split, selected in balanced.items()},
            args.out / "balanced-manifests" / suite,
            metadata={**suite_metadata, "selection": "equal_move_turn_gripper"},
        )
        splits[suite] = {
            name: {
                "primitives": len(ids),
                "states": len({groups[i] for i in ids}),
                "balanced_by_kind": dict(Counter(kind for _, kind in balanced[name])),
            }
            for name, ids in assigned.items()
        }
    kept_set = set(kept)

    def count(pairs) -> dict[str, Any]:
        pairs = list(pairs)
        return {
            "primitives": len(pairs),
            "by_suite": dict(Counter(starts[key].suite for key, _ in pairs)),
            "by_start": dict(Counter(starts[key].kind for key, _ in pairs)),
            "by_kind": dict(Counter(kind for _, kind in pairs)),
        }

    return {
        "states": {"planned": len(plans), "restored": len(starts)},
        "frame_distance": _quantiles([plan.frame_distance for plan in plans if plan.frame_distance is not None]),
        "run": count(runs),
        "infeasible": {
            **count(pair for pair, reason in reasons.items() if reason is not None),
            "by_reason": dict(Counter(reason for reason in reasons.values() if reason is not None)),
        },
        "unbalanced": count(pair for pair, reason in reasons.items() if reason is None and pair not in kept_set),
        "kept": {**count(kept), "steps": sum(len(runs[pair][1].actions) for pair in kept)},
        "splits": splits,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (args.out / "store").exists():
        raise SystemExit(f"{args.out / 'store'} exists; build the primitives into a new directory")
    with tempfile.TemporaryDirectory() as staging:
        report = asyncio.run(_build(args, Path(staging)))
    report["settings"] = json.loads(json.dumps(vars(args), default=str))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({key: report[key] for key in ("states", "kept", "splits")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
