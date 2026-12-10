#!/usr/bin/env python
"""Compare the two arms of a matched feedback comparison from the ``rounds.jsonl`` each arm's rl_rounds.py run wrote:
RL rounds whose rollouts were collected without corrections (``rollout_feedback: none``) against rounds collected with
them. Exits, naming what differs and both values, unless both arms ran the same rounds from one checkpoint, by its
fingerprints, each round starting from its arm's last update, the feedback arm under the same feedback fields every
round, and both under the same settings each round, the recipe's ``rollout_feedback`` fields aside: code commit,
cohort, evaluation cohort, group size, update processes, seed, every other recipe field, and the episodes, sampling and
executed steps each collection and evaluation ran with. Their environment budgets then match. Prints one JSON line per
round with each arm's success, environment steps and corrections, and a summary."""

import argparse
import json
from pathlib import Path

from halo.configs.robotics import ROLLOUT_FEEDBACK_FIELDS, RobotPolicyRLScriptArguments


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="rounds.jsonl of the arm without corrections")
    parser.add_argument("--feedback", type=Path, required=True, help="rounds.jsonl of the arm collected with them")
    return parser.parse_args(argv)


def _read_rounds(path: Path) -> list[dict]:
    """The rounds ``path`` records; exits when it records none, or rounds without the settings they ran under."""
    rounds = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rounds:
        raise SystemExit(f"{path} records no round")
    unsettled = [record["round"] for record in rounds if "settings" not in record]
    if unsettled:
        raise SystemExit(f"{path} records rounds {unsettled} without their settings; run them with rl_rounds.py")
    return rounds


def _feedback_mode(record: dict) -> str:
    return record["settings"]["recipe"].get("rollout_feedback", RobotPolicyRLScriptArguments.rollout_feedback)


def _matched_settings(record: dict) -> dict:
    """What a round ran under that both arms must share, flat: its settings, the recipe's fields but its feedback ones
    as ``recipe.<name>``, and the episodes its collection and its evaluation ran with the sampling and executed steps
    each resolved, as ``rollouts.<name>`` and ``evaluation.<name>``."""
    settings = record["settings"]
    recipe = {
        f"recipe.{name}": value for name, value in settings["recipe"].items() if name not in ROLLOUT_FEEDBACK_FIELDS
    }
    shared = {name: value for name, value in settings.items() if name != "recipe"}
    resolved = {
        f"{summary}.{name}": record[summary][name]
        for summary in ("rollouts", "evaluation")
        if summary in record
        for name in ("episodes", "sampling", "executed_steps")
    }
    return {**shared, **recipe, **resolved}


def _verify_arm(flag: str, records: list[dict]) -> None:
    """Exits unless each round of the arm sampled from the last round's update and every round ran under the same
    feedback fields."""
    for previous, record in zip(records, records[1:], strict=False):
        if record["sampled_from"] != previous["policy"]:
            raise SystemExit(
                f"{flag} round {record['round']} sampled from {record['sampled_from']!r}, not round "
                f"{previous['round']}'s update {previous['policy']!r}: compare runs whose rounds each start from their "
                "last update"
            )
    fields = {
        json.dumps({name: record["settings"]["recipe"].get(name) for name in ROLLOUT_FEEDBACK_FIELDS}, sort_keys=True)
        for record in records
    }
    if len(fields) > 1:
        raise SystemExit(f"{flag} changed its rollout_feedback fields between rounds: {sorted(fields)}")


def verify_matched_arms(baseline: list[dict], feedback: list[dict]) -> None:
    """Exits unless the arms ran the same rounds, the baseline without corrections and the other arm with them, each
    round from its arm's last update and under its arm's feedback fields, the first from one checkpoint by its
    fingerprints, each under the same settings and episodes."""
    rounds = [record["round"] for record in baseline]
    if rounds != [record["round"] for record in feedback]:
        raise SystemExit(
            f"the arms ran rounds {rounds} and {[record['round'] for record in feedback]}: compare the same rounds"
        )
    modes = (
        sorted({_feedback_mode(record) for record in baseline}),
        sorted({_feedback_mode(record) for record in feedback}),
    )
    if modes[0] != ["none"] or "none" in modes[1]:
        raise SystemExit(
            f"--baseline collected with rollout_feedback {modes[0]} and --feedback with {modes[1]}: the baseline "
            "collects with none, the other arm with corrections every round"
        )
    _verify_arm("--baseline", baseline)
    _verify_arm("--feedback", feedback)
    starts = baseline[0]["rollouts"]["fingerprints"], feedback[0]["rollouts"]["fingerprints"]
    if not starts[0] or starts[0] != starts[1]:
        raise SystemExit(
            f"round {rounds[0]} sampled from checkpoints fingerprinted {starts[0]} and {starts[1]}: start both arms "
            "from one checkpoint, of a policy whose decisions record its fingerprints"
        )
    for round_index, ours, theirs in zip(rounds, baseline, feedback, strict=True):
        ours, theirs = _matched_settings(ours), _matched_settings(theirs)
        differing = [
            f"{name} {ours.get(name)!r} against {theirs.get(name)!r}"
            for name in sorted(ours.keys() | theirs.keys())
            if ours.get(name) != theirs.get(name)
        ]
        if differing:
            raise SystemExit(
                f"round {round_index} ran under other settings in each arm: {'; '.join(differing)}. Run both arms "
                "from one commit with recipes differing only in their rollout_feedback fields, on one cohort, group "
                "size and seed"
            )


def _arm_round(record: dict) -> dict:
    """One arm's round: its rollouts' success, environment steps and corrections, and its evaluations' success."""
    rollouts = record["rollouts"]
    summary = {
        name: rollouts[name]
        for name in ("success_rate", "episodes", "steps", "feedback_events", "feedback_decisions", "feedback_triggers")
    }
    for evaluation in ("evaluation", "evaluation_with_feedback"):
        if evaluation in record:
            summary[f"{evaluation}_success_rate"] = record[evaluation]["success_rate"]
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arms = {"baseline": _read_rounds(args.baseline), "feedback": _read_rounds(args.feedback)}
    verify_matched_arms(arms["baseline"], arms["feedback"])
    for records in zip(*arms.values(), strict=True):
        rows = {arm: _arm_round(record) for arm, record in zip(arms, records, strict=True)}
        print(json.dumps({"event": "round", "round": records[0]["round"], **rows}), flush=True)
    summary = {
        arm: {
            "steps": sum(record["rollouts"]["steps"] for record in records),
            "feedback_events": sum(record["rollouts"]["feedback_events"] for record in records),
            **{
                f"last_{key}": value for key, value in _arm_round(records[-1]).items() if key.endswith("_success_rate")
            },
        }
        for arm, records in arms.items()
    }
    print(json.dumps({"event": "summary", "rounds": len(arms["baseline"]), **summary}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
