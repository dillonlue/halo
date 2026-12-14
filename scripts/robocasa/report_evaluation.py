#!/usr/bin/env python
"""Score one or more rollout stores over the same evaluation cohort and write report.json and report.md.

Each ``--run name=store`` names a store collect_rollouts.py filled from the cohort: one policy, feedback setting and
embodiment adapter per store, and exactly one rollout per cohort episode on the cohort's simulator and settings. The
report is titled with the cohort's name and carries its simulator and each run's adapter."""

import argparse
from pathlib import Path

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import read_cohort
from halo.robotics.evaluation.metrics import cohort_metrics
from halo.robotics.evaluation.report import write_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cohort", type=Path, required=True, help="frozen cohort JSON written by build_cohort.py")
    parser.add_argument("--run", action="append", required=True, help="name=store, once per compared run")
    parser.add_argument("--out", type=Path, required=True, help="directory for report.json and report.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cohort = read_cohort(args.cohort)
    runs = {}
    for item in args.run:
        name, _, store_path = item.partition("=")
        store = TrajectoryStore(Path(store_path))
        trajectories = list(store)
        metrics = cohort_metrics(cohort, trajectories)
        policies = sorted({t.provenance["policy_id"] for t in trajectories if t.provenance})
        # cohort_metrics refused rollouts that disagree on settings or adapter, so the first one's are the run's.
        record = {
            "store": store_path,
            "policies": policies,
            "settings": trajectories[0].provenance.get("settings"),
            "embodiment_adapter": trajectories[0].provenance.get("embodiment_adapter"),
        }
        runs[name] = (metrics, record)
    json_path, markdown_path = write_report(cohort, runs, args.out)
    print(markdown_path.read_text(), flush=True)
    print(f"wrote {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
