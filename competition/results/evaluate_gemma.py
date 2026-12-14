"""Replay the original 40-start Spatial evaluation of the supervised or GRPO action expert."""

import argparse
import sys
import tempfile
from pathlib import Path

from competition.results.gemma_sim import ensure_original_simulator
from competition.results.prepare_gemma_stock import PARENT, SELECTED, prepare
from scripts.robocasa import evaluate_libero

COHORT = Path(__file__).resolve().parent / "evidence/gem4/cohort-libero_spatial-02.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(PARENT, SELECTED), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sim-env", type=Path, required=True)
    parser.add_argument("--sim-workers", type=int, default=6)
    parser.add_argument("--sim-gpus", default="0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-flow-noise", action="store_true", help="Use the historical flow-decision/1 seeds")
    args = parser.parse_args()
    sim = ensure_original_simulator(args.sim_env)
    arm = "sft" if args.model == PARENT else "grpo"
    with tempfile.TemporaryDirectory(prefix="gem4-eval-") as tmp:
        copies = Path(tmp) / "experts"
        prepare(copies, original=True)
        flags = [
            "--policy",
            "flow_expert",
            "--cohort",
            COHORT,
            "--reset-sequences",
            COHORT.with_name("reset-sequences.json"),
            "--model",
            copies / arm,
            "--seed",
            args.seed,
            "--sim-env",
            sim,
            "--sim-workers",
            args.sim_workers,
            "--sim-gpus",
            args.sim_gpus,
            "--out",
            args.out,
        ]
        if args.original_flow_noise:
            flags.append("--original-flow-noise")
        return evaluate_libero.main(list(map(str, flags)))


if __name__ == "__main__":
    sys.exit(main())
