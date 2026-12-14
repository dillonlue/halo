"""Recount Gemma's two paired evaluations from episode records without loading a policy."""

import csv
import json
import sys
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "evidence" / "gem4"


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def read_rows(name: str) -> list[dict]:
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_pairs(label: str, pairs: list[tuple[int, int]], expected: tuple[int, int]) -> None:
    """Reject incomplete, non-binary, or misreported pairs before printing the two success counts."""
    if not pairs or any(x not in (0, 1) or y not in (0, 1) for x, y in pairs):
        raise ValueError(f"{label} has missing or non-binary outcomes")
    before = sum(x for x, _ in pairs)
    after = sum(y for _, y in pairs)
    if (before, after) != expected:
        raise ValueError(f"{label} got {(before, after)}, expected {expected}")
    sys.stdout.write(
        f"{label}  {before}/{len(pairs)} -> {after}/{len(pairs)}  "
        f"gains {pairs.count((0, 1))}  losses {pairs.count((1, 0))}\n"
    )


def check_original() -> None:
    """Match each result to the saved task, start, simulator state and policy seed."""
    spec = read_json("spatial-evaluation.json")
    cohort = read_json("cohort-libero_spatial-02.json")
    snapshots = read_json("spatial-snapshot-digests.json")
    starts = {(x["task"], x["seed"]) for x in cohort["cohort"]["data"]["episodes"]}
    digests = {(x["task"], x["initial_state"]): x["settled_state_sha256"] for x in snapshots["snapshots"]}
    if starts != set(digests) or len(starts) != 40 or cohort["digest"] != snapshots["cohort_digest"]:
        raise ValueError("Inconsistent Spatial cohort or state digests")
    results = {}
    for row in read_rows("spatial-rollouts.csv"):
        start = row["task"], int(row["initial_state"])
        key = start, int(row["policy_seed"]), row["checkpoint"]
        if key in results or row["initial_state_sha256"] != digests[start]:
            raise ValueError(f"Duplicate or unmatched start {key}")
        results[key] = int(row["success"])
    seeds = spec["policy_seeds"]
    if set(seeds) != set(range(96510, 96520)) or len(seeds) != 10 or len(results) != 800:
        raise ValueError("Incomplete original evaluation")
    pairs = []
    for start, seed in product(starts, seeds):
        pairs.append((results[start, seed, "sft"], results[start, seed, "selected"]))
    check_pairs("64 tokens / Spatial", pairs, (67, 73))


def check_argo() -> None:
    """Check that the two Argo evaluations match at the initial observation of each episode."""
    episodes = read_json("cohort-libero_spatial-02.json")["cohort"]["data"]["episodes"]
    digests = {(e["task"], e["seed"]): e["expected_initial_state_digest"] for e in episodes}
    saved = {
        (r["task"], int(r["initial_state"]), r["checkpoint"]): r
        for r in read_rows("spatial-rollouts.csv")
        if r["policy_seed"] == "96510"
    }
    runs = {}
    for row in read_rows("replay-96510.csv"):
        start = row["task"], int(row["initial_state"])
        key = (*start, row["checkpoint"])
        if key in runs or row["policy_seed"] != "96510" or digests[start] != row["expected_initial_state_digest"]:
            raise ValueError(f"Duplicate or unmatched Argo start {key}")
        if row["original_success"] != saved[key]["success"]:
            raise ValueError(f"Incorrect historical reference for {key}")
        same = row["settled_state_digest"] == saved[key]["initial_state_sha256"]
        if int(row["same_settled"]) != int(same) or not row["first_frame"]:
            raise ValueError(f"Invalid comparison for {key}")
        runs[key] = row
    if set(runs) != set(saved) or len(runs) != 80:
        raise ValueError("Incomplete Argo check")
    pairs = []
    for start in digests:
        a, b = (runs[(*start, stage)] for stage in ("sft", "selected"))
        if a["first_frame"] != b["first_frame"] or a["settled_state_digest"] != b["settled_state_digest"]:
            raise ValueError(f"Different Argo starts at {start}")
        pairs.append((int(a["success"]), int(b["success"])))
    check_pairs("Argo / seed 96510 / current decision seeds", pairs, (6, 7))


def check_shared() -> None:
    """Compare the step-8000 expert and selected expert on the common ten-seed protocol."""
    rows = {}
    for row in read_rows("stock-20-episodes.csv"):
        key = row["suite"], int(row["task_id"]), int(row["start"]), int(row["seed"]), row["stage"]
        if key in rows:
            raise ValueError(f"Duplicate row {key}")
        rows[key] = row
    if len(rows) != 800:
        raise ValueError("Expected 800 episodes in the common evaluation")
    seeds = (11, 23, 31, 41, 53, 61, 71, 83, 97, 109)
    for suite, expected in (("spatial", (53, 46)), ("object", (166, 160))):
        pairs = []
        for task, start, seed in product(range(10), range(2), seeds):
            a, b = (rows[suite, task, start, seed, stage] for stage in ("baseline", "grpo"))
            for field in ("task", "digest", "settled_digest", "first_frame", "processor", "normalization"):
                if a[field] != b[field]:
                    raise ValueError(f"Unmatched {field} for {(suite, task, start, seed)}")
            if a["checkpoint"] == b["checkpoint"]:
                raise ValueError("The two checkpoints must differ")
            pairs.append((int(a["success"]), int(b["success"])))
        check_pairs(f"20 tokens / {suite.capitalize()}", pairs, expected)


if __name__ == "__main__":
    check_original()
    check_shared()
    check_argo()
