#!/usr/bin/env python
"""Run closed-loop RoboCasa365 episodes with one policy and store them as policy_rollout trajectories.

Launches ``--sim-workers`` halo-robocasa servers with ``--sim-python`` (the simulator environment's interpreter),
loads the policy on ``--device``, runs seeded ``--task`` episodes or a frozen ``--cohort`` on its own simulator and
settings, and writes each to ``--store``. Prints one JSON line per episode and a summary with success and throughput."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.datasets.splits import read_split
from halo.robotics.evaluation.cohorts import EvaluationCohort, read_cohort
from halo.robotics.feedback.feedback_workers import (
    FeedbackTrigger,
    ModelFeedbackWorker,
    OracleFeedbackWorker,
    RuleFeedbackWorker,
    build_feedback_hook,
)
from halo.robotics.policies.chat_policy import ChatPromptFormat
from halo.robotics.policies.gem4.checkpoints import is_gem4_release
from halo.robotics.policies.gem4.robocasa import robocasa_bounds
from halo.robotics.robocasa import ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS, verify_simulator_action_space
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import (
    GEM4_BOUNDS_FILE,
    demonstration_arrays,
    load_chat_policy,
    load_gem4_policy,
    read_gem4_bounds,
    write_gem4_bounds,
)
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool, build_simulator_pool


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True, choices=["chat", "gem4"], help="policy kind")
    parser.add_argument(
        "--model", required=True, help="Hub id or checkpoint directory (GEM-4: release dir or checkpoint)"
    )
    parser.add_argument("--revision", default=None, help="Hub revision of --model")
    parser.add_argument(
        "--action-format",
        default="action_tokens",
        choices=["action_tokens", "robot_tools"],
        help="chat policies: answer format",
    )
    parser.add_argument(
        "--gem4-bounds", type=Path, default=None, help="GEM-4 release: robocasa_bounds.json to normalize with"
    )
    parser.add_argument("--bounds-store", type=Path, default=None, help="GEM-4 release: store to compute bounds from")
    parser.add_argument(
        "--bounds-manifest", type=Path, default=None, help="GEM-4 release: split manifest to compute bounds from"
    )
    simulators = parser.add_mutually_exclusive_group(required=True)
    simulators.add_argument(
        "--sim-python", default=None, help="interpreter of the halo-robocasa environment to launch"
    )
    simulators.add_argument(
        "--sim-endpoints", default="", help="comma-separated URLs of running servers, instead of launching"
    )
    parser.add_argument("--sim-workers", type=int, default=1, help="simulator servers to launch (default 1)")
    parser.add_argument("--egl-devices", default="", help="comma-separated GPU ids for MuJoCo's EGL rendering")
    parser.add_argument(
        "--cohort", type=Path, default=None, help="frozen evaluation cohort to run instead of --task episodes"
    )
    parser.add_argument("--task", default=None, help="RoboCasa task, e.g. CloseFridge")
    parser.add_argument("--scene-split", default="target", choices=["pretrain", "target", "all"], help="scene split")
    parser.add_argument("--episodes", type=int, default=1, help="episodes to run (default 1)")
    parser.add_argument(
        "--group-size",
        type=int,
        default=1,
        help="rollouts per episode spec: a GRPO group sharing its start (default 1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode; later ones add 1 (default 0)")
    parser.add_argument("--horizon", type=int, default=None, help="steps before an episode stops (with --task)")
    parser.add_argument("--image-size", type=int, default=256, help="square frame size (default 256, the datasets')")
    parser.add_argument(
        "--executed-steps", type=int, default=None, help="actions run per decision (default: all, or the cohort's)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature; 0 decodes the mode (default: the cohort's, else RolloutSettings')",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="chat policies: completion budget (8 actions of 12 bins take ~290)",
    )
    parser.add_argument("--device", default="cuda", help="device of the policy (default cuda)")
    parser.add_argument(
        "--policy-version",
        type=int,
        default=0,
        help="version recorded with every output, the policy update a round's weights came from (default 0)",
    )
    parser.add_argument("--store", type=Path, required=True, help="trajectory store to write the rollouts into")
    parser.add_argument(
        "--feedback",
        default="none",
        choices=["none", "rule", "oracle", "self"],
        help="corrective feedback mode (none)",
    )
    parser.add_argument("--feedback-every", type=int, default=1, help="ask the feedback worker every N decisions (1)")
    parser.add_argument("--feedback-max", type=int, default=3, help="corrections per episode at most (3)")
    return parser.parse_args(argv)


def _policy(args: argparse.Namespace, store: TrajectoryStore):
    if args.policy == "chat":
        prompt = ChatPromptFormat(args.action_format, ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS)
        return load_chat_policy(
            args.model, args.revision, prompt, store.images, device=args.device, policy_version=args.policy_version
        )
    if (args.bounds_store is None) != (args.bounds_manifest is None):
        raise SystemExit("--bounds-store and --bounds-manifest go together")
    action_bounds = proprio_bounds = None
    if args.gem4_bounds is not None:
        action_bounds, proprio_bounds = read_gem4_bounds(args.gem4_bounds)
    elif args.bounds_store is not None:
        action_bounds, proprio_bounds = robocasa_bounds(
            *demonstration_arrays(read_split(TrajectoryStore(args.bounds_store), args.bounds_manifest))
        )
    elif is_gem4_release(args.model):
        raise SystemExit(
            "the GEM-4 release carries no bounds: give --gem4-bounds, or --bounds-store with --bounds-manifest"
        )
    policy, worker = load_gem4_policy(
        args.model,
        store.images,
        revision=args.revision,
        action_bounds=action_bounds,
        proprio_bounds=proprio_bounds,
        device=args.device,
        policy_version=args.policy_version,
    )
    bounds = (policy.action_bounds, policy.proprio_bounds)
    recorded = args.store / GEM4_BOUNDS_FILE
    if recorded.is_file() and read_gem4_bounds(recorded) != bounds:
        raise SystemExit(f"{args.store} holds rollouts normalized with other bounds; collect into another --store")
    write_gem4_bounds(args.store, *bounds)
    return policy, worker


def _rollout_settings(args: argparse.Namespace, cohort: EvaluationCohort | None) -> RolloutSettings:
    """The cohort's settings, refusing a flag that asks for others; without a cohort, the flags'."""
    if cohort is None:
        sampling = dict(RolloutSettings().sampling) if args.temperature is None else {"temperature": args.temperature}
        executed_steps = args.executed_steps
    else:
        frozen = cohort.settings
        asked = {
            "--executed-steps": (args.executed_steps, frozen.executed_steps),
            "--temperature": (args.temperature, frozen.sampling.get("temperature")),
        }
        conflicts = [f"{flag} {given}" for flag, (given, kept) in asked.items() if given is not None and given != kept]
        if conflicts:
            raise SystemExit(
                f"cohort {cohort.name!r} freezes {frozen}; {', '.join(conflicts)} would run it otherwise. Drop the "
                "flag, or freeze another cohort with those settings."
            )
        sampling, executed_steps = dict(frozen.sampling), frozen.executed_steps
    if args.policy == "chat":
        sampling["max_new_tokens"] = args.max_new_tokens
    return RolloutSettings(sampling=sampling, executed_steps=executed_steps)


def _simulator_pool(
    args: argparse.Namespace, images: ImageStore, cohort: EvaluationCohort | None
) -> SimulatorWorkerPool:
    """The servers the flags name, held to the simulator a cohort was frozen against."""
    return build_simulator_pool(
        images,
        sim_python=args.sim_python,
        endpoints=[url for url in args.sim_endpoints.split(",") if url],
        num_workers=args.sim_workers,
        egl_devices=tuple(int(d) for d in args.egl_devices.split(",") if d),
        simulator_identity=None if cohort is None else cohort.simulator,
    )


async def _collect(args: argparse.Namespace, store: TrajectoryStore, policy, worker) -> tuple[list, float]:
    cohort = None if args.cohort is None else read_cohort(args.cohort)
    if cohort is not None:
        specs = list(cohort.episodes)
    elif args.task is None or args.horizon is None:
        raise SystemExit("give --cohort, or --task with --horizon")
    else:
        specs = [
            EpisodeSpec(
                episode_id=f"{args.task}-{args.scene_split}-seed{args.seed + i}",
                task=args.task,
                scene_split=args.scene_split,
                seed=args.seed + i,
                horizon=args.horizon,
                cameras=ROBOCASA_CAMERAS,
                image_height=args.image_size,
                image_width=args.image_size,
            )
            for i in range(args.episodes)
        ]
    specs = [spec for spec in specs for _ in range(args.group_size)]
    settings = _rollout_settings(args, cohort)

    async def checked(client, session):
        verify_simulator_action_space(session.action_space)

    trigger = FeedbackTrigger(every_decisions=args.feedback_every, max_events=args.feedback_max)
    if args.feedback == "self" and args.policy != "chat":
        raise SystemExit("--feedback self needs a chat policy, which can write a critique")
    feedback_worker = None
    if args.feedback == "rule":
        feedback_worker = RuleFeedbackWorker()
    elif args.feedback == "oracle":
        feedback_worker = OracleFeedbackWorker()
    elif args.feedback == "self":
        # The policy's own weights critique its frames, through the same inference worker.
        feedback_worker = ModelFeedbackWorker(
            worker, policy.policy_id, store.images, mode="self", cameras=ROBOCASA_CAMERAS
        )
    hook = None if feedback_worker is None else build_feedback_hook(feedback_worker, trigger)
    async with _simulator_pool(args, store.images, cohort) as pool:
        await pool.run_episode(specs[0], checked)
        started = time.monotonic()
        try:
            rollouts = await collect_rollouts(pool, specs, policy, worker, settings, feedback_hook=hook)
            return rollouts, time.monotonic() - started
        finally:
            await worker.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = TrajectoryStore(args.store)
    args.store.mkdir(parents=True, exist_ok=True)
    policy, worker = _policy(args, store)
    trajectories, elapsed = asyncio.run(_collect(args, store, policy, worker))
    steps = decisions = invalid = 0
    for trajectory in trajectories:
        store.write(trajectory)
        steps += len(trajectory.transitions)
        decisions += len(trajectory.decisions)
        invalid += sum(not d.output.valid for d in trajectory.decisions)
        print(
            json.dumps(
                {
                    "event": "episode",
                    "trajectory_id": trajectory.trajectory_id,
                    "success": trajectory.success,
                    "termination": trajectory.termination.reason,
                    "steps": len(trajectory.transitions),
                    "decisions": len(trajectory.decisions),
                }
            ),
            flush=True,
        )
    summary = {
        "event": "summary",
        "policy": policy.policy_id,
        "episodes": len(trajectories),
        "success_rate": sum(t.success for t in trajectories) / len(trajectories),
        "steps": steps,
        "decisions": decisions,
        "invalid_outputs": invalid,
        "seconds": round(elapsed, 1),
        "steps_per_second": round(steps / elapsed, 3),
        "decisions_per_second": round(decisions / elapsed, 3),
        "worker_batches": worker.batches_run,
        "feedback": args.feedback,
        "feedback_events": sum(len(t.feedback) for t in trajectories),
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
