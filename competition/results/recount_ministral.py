"""Check the original tool pilot and pair every native base episode with its supervised counterpart."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
BASE = EVIDENCE / "ministral-base"
SEEDS = (11, 23, 31, 41, 53, 61, 71, 83, 97, 109)


def key(row):
    return row["suite"], int(row["seed"]), int(row["task_id"]), int(row["start"])


def index(path, policy=None):
    with path.open(newline="") as stream:
        rows = [
            r for r in csv.DictReader(stream) if policy is None or (r["policy"] == policy and r["stage"] == "baseline")
        ]
    by_key = {key(r): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError(f"Duplicate episode in {path}")
    return by_key


def compare(ours, trained, suite, seeds):
    expected = {(suite, seed, task, start) for seed in seeds for task in range(10) for start in (0, 1)}
    if {k for k in ours if k[0] == suite} != expected or not expected <= trained.keys():
        raise ValueError(f"Incomplete or unexpected {suite} starts")
    horizon = {"spatial": 220, "object": 280}[suite]
    base_success = supervised = same_frames = same_state = no_move = 0
    ends = Counter()
    for episode in sorted(expected):
        row, reference = ours[episode], trained[episode]
        if any(row[k] != reference[k] for k in ("task", "digest")):
            raise ValueError(f"Different task or initial state for {episode}")
        if row["success"] not in {"0", "1"} or (row["success"] == "1") != (row["termination"] == "success"):
            raise ValueError(f"Inconsistent success in {episode}")
        if not 0 <= int(row["steps"]) <= horizon or not 0 <= int(row["invalid"]) <= int(row["decisions"]):
            raise ValueError(f"Invalid step or decision count for {episode}")
        same_frames += row["first_frame"] == reference["first_frame"]
        same_state += row["settled_digest"] == reference["settled_digest"]
        no_move += int(row["steps"]) == 0
        base_success += int(row["success"])
        supervised += int(reference["success"])
        ends[row["termination"]] += 1
    return {
        "episodes": len(expected),
        "base_successes": base_success,
        "sft_successes": supervised,
        "matching_settled_states": same_state,
        "matching_camera_pairs": same_frames,
        "no_action_executed": no_move,
        "terminations": dict(ends),
    }


def main():
    trained = index(EVIDENCE / "ten-seed-matrix/episodes.csv", "ministral")
    ours = index(BASE / "episodes.csv")
    pilot = json.loads((BASE / "tool-pilot.json").read_text())
    registry = {e["id"]: e for e in json.loads((HERE / "experiments.json").read_text())["experiments"]}
    if {k[0] for k in ours} != {"spatial", "object"}:
        raise ValueError("Expected the Spatial and Object suites")
    for suite in ("spatial", "object"):
        p = pilot[suite]
        record = registry[f"ministral-early-toolcall/base/{suite}"]
        if sorted((t["task_id"], t["init_state"]) for t in p["tasks"]) != [(i, 0) for i in range(10)]:
            raise ValueError(f"Unexpected pilot episodes in {suite}")
        if sum(t["success"] for t in p["tasks"]) != p["successes"] or p["successes"] != record["successes"]:
            raise ValueError(f"Incorrect pilot total in {suite}")
        entry = registry[f"ministral-native-tools/base/{suite}"]
        result = compare(ours, trained, suite, SEEDS)
        if result != entry["paired_check"] or entry["successes"] != result["base_successes"]:
            raise ValueError(f"Registry and base episode records differ for {suite}")
        if entry["attempts"] != result["episodes"] or entry["sampling_seeds"] != list(SEEDS):
            raise ValueError(f"Registry and base protocol differ for {suite}")
        sys.stdout.write(f"{suite} {json.dumps(result, sort_keys=True)}\n")


if __name__ == "__main__":
    main()
