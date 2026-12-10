#!/usr/bin/env python
"""Check offline that a command flow expert follows its commands on labeled LIBERO validation windows.

Loads the expert ``--model`` a command family saved, and labels the windows of each ``--manifest``'s demonstrations as
libero_flow_sft.py does at ``--decision-stride``, dropping the demonstrations ``--subgoal-report`` flags unless
``--no-exclude-flagged``. Reports ``command_alignment_metrics`` and, for every swap of ``COMMAND_SWAPS``, the share of
chunks that follow the swapped command beside the share the true command already gives, each chunk denoised under the
zero schedule from noise fixed per window. A swap passes when its response reaches the ``--bars`` file's
``min_response`` and its true-command rate stays at or below its ``max_true_rate``; the bars are fixed before the run,
and ``--expect-bars-sha256`` refuses any other file. A swap with no window is left out. Writes ``report.json`` into
``--out``, prints it, and exits 1 when a swap misses its bars or none has a window."""

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from halo.robotics.artifacts import TensorStore, TrajectoryStore, file_sha256, read_manifest
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.libero_subgoals import read_flagged_demonstrations
from halo.robotics.evaluation.command_following import (
    COMMAND_SWAPS,
    command_alignment_metrics,
    command_swap_responses,
)
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.libero_flow_families import is_command_flow_family, resolve_libero_flow_family

# The two bars each swap is held to.
_BARS = ("min_response", "max_true_rate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="the saved command flow expert's directory")
    parser.add_argument("--store", type=Path, required=True, help="trajectory store the manifests pin")
    parser.add_argument("--manifest", type=Path, action="append", required=True, help="a LIBERO validation manifest")
    parser.add_argument(
        "--subgoal-report", type=Path, help="check_libero_subgoals.py's report.json over the manifests"
    )
    parser.add_argument(
        "--exclude-flagged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop the demonstrations --subgoal-report flags (default: drop them)",
    )
    parser.add_argument(
        "--bars", type=Path, required=True, help=f"JSON of {list(_BARS)} for each of {list(COMMAND_SWAPS)}"
    )
    parser.add_argument("--expect-bars-sha256", help="the sha256 --bars must hash to, as recorded before the run")
    parser.add_argument("--out", type=Path, required=True, help="directory for report.json")
    parser.add_argument("--decision-stride", type=int, default=1, help="demonstration steps between windows (1)")
    parser.add_argument("--batch-size", type=int, default=8, help="windows per forward (8)")
    parser.add_argument(
        "--flow-steps",
        type=int,
        default=FlowSdeSchedule.num_steps,
        help="Euler steps of the zero schedule (default %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the fixed noise (0)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="device")
    return parser.parse_args(argv)


def _read_bars(path: Path, expected_sha256: str | None) -> dict[str, dict[str, float]]:
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise SystemExit(f"{path} hashes to {file_sha256(path)}, not --expect-bars-sha256 {expected_sha256}")
    bars = json.loads(path.read_text())
    if sorted(bars) != sorted(COMMAND_SWAPS) or any(sorted(bar) != sorted(_BARS) for bar in bars.values()):
        raise SystemExit(f"{path} must give {list(_BARS)} for each of {list(COMMAND_SWAPS)}, and nothing else")
    return bars


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.exclude_flagged and args.subgoal_report is None:
        raise SystemExit("--exclude-flagged reads the flags from --subgoal-report; give it, or --no-exclude-flagged")
    bars = _read_bars(args.bars, args.expect_bars_sha256)
    family = resolve_libero_flow_family(args.model)
    if not is_command_flow_family(family):
        raise SystemExit(f"{args.model} holds a {family.name!r} expert, which writes no command to swap")
    policy, directory = family.load(args.model, device=args.device)
    store = TrajectoryStore(args.store)
    chunk = policy.config.chunk_size
    windows = []
    for path in args.manifest:
        split = read_manifest(path).metadata["split"]
        windows += build_split_windows(store, {split: path}, policy_class=family.binding_class, chunk_len=chunk)[split]
    flagged = frozenset()
    if args.exclude_flagged:
        flagged = read_flagged_demonstrations(args.subgoal_report, args.manifest, chunk_steps=chunk)
    kept = [window for window in windows if window.trajectory_id not in flagged]
    rows = family.window_rows(policy, store, kept, stride=args.decision_stride)
    collate = family.collator(policy)
    alignment = command_alignment_metrics(policy, rows, collate, batch_size=args.batch_size, seed=args.seed)
    swaps = command_swap_responses(
        policy, rows, collate, batch_size=args.batch_size, flow_steps=args.flow_steps, seed=args.seed
    )
    for name, result in swaps.items():
        bar = bars[name]
        result.update(bar)
        judged = result["windows"] > 0
        result["passed"] = (
            (result["response"] >= bar["min_response"] and result["true_rate"] <= bar["max_true_rate"])
            if judged
            else None
        )
    judged = [result["passed"] for result in swaps.values() if result["passed"] is not None]
    binding = family.binding(str(args.model), policy, directory, store.images, TensorStore(args.out / "tensors"))
    report = {
        "model": str(args.model),
        "fingerprints": dataclasses.asdict(binding.fingerprints),
        "manifests": [{"path": str(path), "digest": read_manifest(path).digest} for path in args.manifest],
        "subgoal_report": None if args.subgoal_report is None else str(args.subgoal_report),
        "excluded_demonstrations": len({w.trajectory_id for w in windows if w.trajectory_id in flagged}),
        "windows": len(rows),
        "settings": {"decision_stride": args.decision_stride, "flow_steps": args.flow_steps, "seed": args.seed},
        "bars_sha256": file_sha256(args.bars),
        "alignment": alignment,
        "swaps": swaps,
        "passed": bool(judged) and all(judged),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
