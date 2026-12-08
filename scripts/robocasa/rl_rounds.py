#!/usr/bin/env python
"""Run synchronous RL rounds on RoboCasa: collect grouped rollouts from the newest GEM-4 checkpoint, update the policy on
them, and reload the updated weights for the next round.

Round ``r`` samples GEM-4's Gaussian (temperature 1) with ``--policy-version r``, so its update trains only on its own
rollouts, and starts its episodes at ``--seed + r * --episodes``, so every round sees new initial states. Round 0
samples at ``--action-std``, else the recipe's ``action_std``, and later rounds at the standard deviation the updates
saved. ``--collect-args`` goes to ``collect_rollouts.py`` unchanged (simulator endpoints, executed steps, a release's bounds flags). The update is
``scripts/training/robocasa_gem4_rl.py`` under torchrun with ``--config``; the round's newest checkpoint under
``<out>/round-<r>/policy`` is the next round's policy, only the last ``--keep-policies`` rounds keep their weights, and
``<out>/rounds.jsonl`` holds one line per round."""

import argparse
import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from transformers.trainer_utils import get_last_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
COLLECT = REPO_ROOT / "scripts" / "robocasa" / "collect_rollouts.py"
UPDATE = REPO_ROOT / "scripts" / "training" / "robocasa_gem4_rl.py"


def _round_0_std(parser: argparse.ArgumentParser, args: argparse.Namespace) -> float | None:
    """The exploration standard deviation round 0 samples at: ``--action-std``, else the recipe's ``action_std``.
    Exits when the two differ, on a run resumed past round 0, and when the recipe's ``action_std_bounds`` would clamp
    it, since the update would refuse the rollouts after they were collected."""
    recipe = yaml.safe_load(args.config.read_text()) or {}
    named = recipe.get("action_std")
    if args.action_std is not None and named is not None and not math.isclose(args.action_std, named):
        parser.error(
            f"--action-std {args.action_std} differs from the action_std {named} that {args.config} trains at"
        )
    if args.first_round:
        if args.action_std is not None:
            parser.error("--action-std sets round 0's standard deviation, which a run resumed at --first-round passed")
        return None
    std = args.action_std if args.action_std is not None else named
    if std is None:
        return None
    bounds = recipe.get("action_std_bounds")
    if bounds is not None and not bounds[0] <= std <= bounds[1]:
        parser.error(f"action std {std} lies outside {args.config}'s action_std_bounds {bounds}, which would clamp it")
    return std


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="recipe of robocasa_gem4_rl.py")
    parser.add_argument("--model", required=True, help="checkpoint the first round samples from")
    parser.add_argument("--out", type=Path, required=True, help="directory of the rounds")
    parser.add_argument("--rounds", type=int, required=True, help="rounds to run")
    parser.add_argument("--first-round", type=int, default=0, help="round to start at, resuming --out (default 0)")
    parser.add_argument("--task", required=True, help="RoboCasa task, e.g. CloseFridge")
    parser.add_argument("--episodes", type=int, required=True, help="episodes per round")
    parser.add_argument("--group-size", type=int, required=True, help="rollouts per episode, sharing its start")
    parser.add_argument("--horizon", type=int, required=True, help="steps before an episode stops")
    parser.add_argument("--seed", type=int, default=0, help="seed of round 0's first episode (default 0)")
    parser.add_argument(
        "--action-std",
        type=float,
        default=None,
        help="exploration standard deviation round 0 samples every action dimension at (default: the recipe's "
        "action_std, else the checkpoint's own)",
    )
    parser.add_argument("--nproc", type=int, default=1, help="update processes, one per GPU (default 1)")
    parser.add_argument(
        "--keep-policies", type=int, default=2, help="rounds whose checkpoints are kept, newest first (default 2)"
    )
    parser.add_argument(
        "--collect-args", default="", help="further collect_rollouts.py arguments, one shell-quoted string"
    )
    args = parser.parse_args(argv)
    args.round_0_std = _round_0_std(parser, args)
    return args


def _run(script: Path, command: list[str]) -> str:
    """Runs ``command`` to completion, echoing its output, and returns that output; a failure stops the rounds."""
    process = subprocess.run(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(process.stdout)
    if process.returncode != 0:
        raise SystemExit(f"{script.name} exited with {process.returncode}")
    return process.stdout


def _summary(output: str) -> dict:
    lines = [line for line in output.splitlines() if line.startswith("{") and '"event": "summary"' in line]
    if not lines:
        raise SystemExit("collect_rollouts.py printed no summary")
    return json.loads(lines[-1])


def _newest(round_dir: Path) -> str:
    """The last checkpoint the round's update saved; raises when it saved none."""
    policy = round_dir / "policy"
    newest = get_last_checkpoint(str(policy)) if policy.is_dir() else None
    if newest is None:
        raise SystemExit(f"{policy} holds no checkpoint: the recipe must save at its last step")
    return newest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    checkpoint = args.model if not args.first_round else _newest(args.out / f"round-{args.first_round - 1}")
    for round_index in range(args.first_round, args.rounds):
        round_dir = args.out / f"round-{round_index}"
        store, policy = round_dir / "rollouts", round_dir / "policy"
        collected = _summary(
            _run(
                COLLECT,
                [
                    sys.executable,
                    str(COLLECT),
                    "--policy=gem4",
                    f"--model={checkpoint}",
                    f"--task={args.task}",
                    f"--episodes={args.episodes}",
                    f"--group-size={args.group_size}",
                    f"--horizon={args.horizon}",
                    f"--seed={args.seed + round_index * args.episodes}",
                    "--temperature=1",
                    *([f"--gem4-action-std={args.round_0_std}"] if round_index == 0 and args.round_0_std else []),
                    f"--policy-version={round_index}",
                    f"--store={store}",
                    *shlex.split(args.collect_args),
                ],
            )
        )
        _run(
            UPDATE,
            [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={args.nproc}",
                str(UPDATE),
                str(args.config),
                f"--model_name_or_path={checkpoint}",
                f"--rollout_store={store}",
                f"--policy_version={round_index}",
                f"--output_dir={policy}",
            ],
        )
        updated = _newest(round_dir)
        record = {"round": round_index, "sampled_from": checkpoint, "policy": updated, "rollouts": collected}
        with open(args.out / "rounds.jsonl", "a") as log:
            log.write(json.dumps(record) + "\n")
        checkpoint = updated
        stale = args.out / f"round-{round_index - args.keep_policies}" / "policy"
        if stale.is_dir():
            shutil.rmtree(stale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
