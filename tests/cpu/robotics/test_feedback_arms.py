"""The matched feedback comparison: rl_rounds.py collects each round with the corrections its recipe's
``rollout_feedback`` fields name, evaluates without them and, under rule feedback, with them too, and records each
round's settings; the update refuses rollouts holding corrections of another mode; and compare_feedback_arms.py reports
two arms run that way, refusing arms that differ in their start, rounds or settings."""

import contextlib
import dataclasses
import io
import json
import re
import sys
from pathlib import Path
from unittest import mock

import pytest
import yaml

from halo.configs.robotics import ROLLOUT_FEEDBACK_FIELDS
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import write_cohort
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.robot_episodes import build_policy_rollout, digest_of
from tests.common.simulator_servers import build_fake_cohort

ROUNDS = load_script_module("scripts/robocasa/rl_rounds.py")
COMPARE = load_script_module("scripts/robocasa/compare_feedback_arms.py")
UPDATE = load_script_module("scripts/training/robot_policy_rl.py")
RECIPE = """\
policy: ministral
action_expert: flow_expert
model_name_or_path: set-by-the-rounds
rollout_store: set-by-the-rounds
learning_rate: 5.0e-07
use_cpu: true
report_to: none
bf16: false
dataloader_pin_memory: false
"""
RULE_FEEDBACK = """\
rollout_feedback: rule
rollout_feedback_every: 2
rollout_feedback_stalled_holding: true
"""
RULE_FLAGS = ["--feedback=rule", "--feedback-every=2", "--feedback-stalled-holding"]
FINGERPRINTS = {
    "checkpoint": digest_of("start"),
    "processor": digest_of("inputs"),
    "normalization": digest_of("bounds"),
}
GROUP, SEED = 2, 3
SAMPLING = {"flow_schedule": {"kind": "sqrt_tau", "scale": 0.4, "num_steps": 10}}


def _flag(command: list[str], name: str) -> str:
    return next(argument.split("=", 1)[1] for argument in command if argument.startswith(f"{name}="))


def _fake_stages(calls: list):
    """rl_rounds.py's ``_run`` with each stage faked: an update saves an empty checkpoint, and a collection answers a
    summary whose corrections follow its ``--feedback`` flag."""

    def run(script, command):
        calls.append(command)
        if script == ROUNDS.UPDATE:
            (Path(_flag(command, "--output_dir")) / "checkpoint-1").mkdir(parents=True)
            return ""
        corrected = "--feedback=rule" in command
        summary = {
            "event": "summary",
            "episodes": 2 * GROUP,
            "steps": 30 - 4 * corrected,
            "success_rate": 0.25 + 0.25 * corrected,
            "feedback": "rule" if corrected else "none",
            "feedback_events": 3 * corrected,
            "feedback_triggers": {"stalled_holding": 3} if corrected else {},
            "feedback_decisions": 5 * corrected,
            "sampling": SAMPLING,
            "executed_steps": 8,
            "fingerprints": [FINGERPRINTS],
        }
        return json.dumps(summary) + "\n"

    return run


@pytest.fixture
def cohort(tmp_path) -> Path:
    return write_cohort(build_fake_cohort([0, 1], cameras=("agentview",), side=8), tmp_path / "cohort.json")


def _rounds(tmp_path, cohort, name: str, recipe: str, *flags: str, calls: list | None = None) -> Path:
    """Two rounds of the arm ``name`` under ``recipe`` with every stage faked; its rounds.jsonl."""
    config, out = tmp_path / f"{name}.yaml", tmp_path / name
    config.write_text(recipe)
    argv = ["--config", str(config), "--model", "start", "--out", str(out), "--rounds", "2", "--seed", str(SEED)]
    argv += ["--cohort", str(cohort), "--eval-cohort", str(cohort), "--group-size", str(GROUP), *flags]
    with mock.patch.object(ROUNDS, "_run", _fake_stages([] if calls is None else calls)):
        assert ROUNDS.main(argv) == 0
    return out / "rounds.jsonl"


@pytest.fixture
def arms(tmp_path, cohort) -> dict:
    """The two arms, their recipes differing in their feedback fields and output_dir alone; each arm's rounds.jsonl
    and the stage commands it ran."""
    calls = {"baseline": [], "feedback": []}
    recipes = {
        "baseline": RECIPE + "output_dir: checkpoints/baseline\n",
        "feedback": RECIPE + "output_dir: checkpoints/feedback\n" + RULE_FEEDBACK,
    }
    paths = {arm: _rounds(tmp_path, cohort, arm, recipe, calls=calls[arm]) for arm, recipe in recipes.items()}
    return {"paths": paths, "calls": calls, "cohort": cohort}


def _collections(calls: list[list[str]]) -> dict[str, list[list[str]]]:
    """The collection commands by the store's last directory: ``rollouts``, ``eval`` or ``eval-feedback``."""
    stores: dict[str, list[list[str]]] = {}
    for command in calls:
        if any(argument.startswith("--store=") for argument in command):
            stores.setdefault(Path(_flag(command, "--store")).name, []).append(command)
    return stores


def test_the_rounds_collect_with_the_recipe_s_feedback_and_evaluate_with_and_without_it(arms):
    """The rule arm collects every round with its recipe's flags and evaluates each update without them, then with
    them; the baseline neither collects nor evaluates with any. Each record keeps the round's settings."""
    baseline, feedback = _collections(arms["calls"]["baseline"]), _collections(arms["calls"]["feedback"])
    assert baseline.keys() == {"rollouts", "eval"} and feedback.keys() == {"rollouts", "eval", "eval-feedback"}
    feedback_flags = [[a for a in command if a.startswith("--feedback")] for command in feedback["rollouts"]]
    assert feedback_flags == [RULE_FLAGS] * 2
    assert [[a for a in command if a.startswith("--feedback")] for command in feedback["eval-feedback"]] == [
        RULE_FLAGS
    ] * 2
    unflagged = baseline["rollouts"] + baseline["eval"] + feedback["eval"]
    assert not [a for command in unflagged for a in command if a.startswith("--feedback")]
    records = [json.loads(line) for line in arms["paths"]["feedback"].read_text().splitlines()]
    cohort = json.loads(arms["cohort"].read_text())["digest"]
    assert [record["settings"]["seed"] for record in records] == [SEED, SEED + 1]
    settings = records[0]["settings"]
    assert (settings["cohort"], settings["eval_cohort"], settings["group_size"]) == (cohort, cohort, GROUP)
    assert settings["recipe"]["rollout_feedback"] == "rule" and settings["recipe"]["learning_rate"] == 5.0e-07
    assert settings["code_commit"] == ROUNDS._code_commit()
    # The fields each round sets on the update's command line are no part of the recorded recipe.
    assert not {"model_name_or_path", "rollout_store", "output_dir"} & settings["recipe"].keys()
    assert settings["nproc"] == 1
    assert (
        records[0]["evaluation_with_feedback"]["feedback"] == "rule" and records[0]["evaluation"]["feedback"] == "none"
    )


@pytest.mark.parametrize(
    ("recipe", "flags", "error"),
    [
        (RECIPE, ["--collect-args", "--sim-endpoints http://x --feedback rule"], "set the recipe's rollout_feedback"),
        (RECIPE + "rollout_feedback_every: 2\n", [], r"rollout_feedback none .*rollout_feedback_every"),
        (RECIPE + "rollout_feedback: oracle\n", [], r"rollout_feedback 'oracle' is not one of \('none', 'rule'\)"),
        (RECIPE + "rollout_feedback: rule\nrollout_feedback_max: 0\n", [], "rollout_feedback_max"),
    ],
    ids=["feedback-in-collect-args", "trigger-without-feedback", "oracle", "no-corrections"],
)
def test_the_rounds_refuse_feedback_they_cannot_honour_before_collecting(
    tmp_path, cohort, capsys, recipe, flags, error
):
    calls = []
    with pytest.raises(SystemExit):
        _rounds(tmp_path, cohort, "refused", recipe, *flags, calls=calls)
    assert calls == [] and re.search(error, capsys.readouterr().err)


def _compare(baseline: Path, feedback: Path) -> list[dict]:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert COMPARE.main(["--baseline", str(baseline), "--feedback", str(feedback)]) == 0
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_compare_feedback_arms_reports_each_round_of_matched_arms(arms):
    rows = _compare(arms["paths"]["baseline"], arms["paths"]["feedback"])
    assert [row["event"] for row in rows] == ["round", "round", "summary"]
    first = rows[0]
    assert (first["baseline"]["success_rate"], first["feedback"]["success_rate"]) == (0.25, 0.5)
    assert (first["baseline"]["steps"], first["feedback"]["steps"]) == (30, 26)
    assert (first["baseline"]["feedback_decisions"], first["feedback"]["feedback_events"]) == (0, 3)
    assert "evaluation_with_feedback_success_rate" in first["feedback"]
    assert "evaluation_with_feedback_success_rate" not in first["baseline"]
    summary = rows[-1]
    assert (
        summary["rounds"] == 2 and summary["baseline"]["steps"] == 60 and summary["feedback"]["feedback_events"] == 6
    )


def _edit(path: Path, round_index: int, edit) -> None:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    edit(records[round_index])
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _drop_last_round(path: Path) -> None:
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))


def _set_feedback_every(record: dict) -> None:
    record["settings"]["recipe"]["rollout_feedback_every"] = 3


@pytest.mark.parametrize(
    ("unmatch", "error"),
    [
        (
            lambda p: _edit(p, 0, lambda r: r["rollouts"].update(fingerprints=[])),
            "start both arms from one checkpoint",
        ),
        (
            lambda p: _edit(p, 0, lambda r: r["rollouts"]["fingerprints"][0].update(checkpoint=digest_of("other"))),
            "start both arms from one checkpoint",
        ),
        (
            lambda p: _edit(p, 1, lambda r: r["rollouts"].update(episodes=3)),
            r"round 1 .*rollouts.episodes 4 against 3",
        ),
        (
            lambda p: _edit(p, 0, lambda r: r["rollouts"].update(sampling={"flow_schedule": {"kind": "zero"}})),
            r"round 0 .*rollouts.sampling \{.*\} against \{'flow_schedule': \{'kind': 'zero'\}\}",
        ),
        (
            lambda p: _edit(p, 1, lambda r: r["rollouts"].update(executed_steps=1)),
            r"round 1 .*rollouts.executed_steps 8 against 1",
        ),
        (
            lambda p: _edit(p, 0, lambda r: r["evaluation"].update(episodes=2)),
            r"round 0 .*evaluation.episodes 4 against 2",
        ),
        (lambda p: _edit(p, 1, lambda r: r["settings"].update(nproc=2)), r"round 1 .*nproc 1 against 2"),
        (
            lambda p: _edit(p, 0, lambda r: r["settings"].update(code_commit="0" * 40)),
            r"round 0 .*code_commit .* against '0{40}'",
        ),
        (lambda p: _edit(p, 0, lambda r: r["settings"].update(cohort=digest_of("x"))), r"round 0 .*cohort "),
        (lambda p: _edit(p, 1, lambda r: r["settings"].update(seed=9)), r"round 1 .*seed 4 against 9"),
        (lambda p: _edit(p, 0, lambda r: r["settings"].update(group_size=4)), r"group_size 2 against 4"),
        (
            lambda p: _edit(p, 1, lambda r: r["settings"]["recipe"].update(learning_rate=1e-6)),
            r"round 1 .*recipe.learning_rate 5e-07 against 1e-06",
        ),
        (
            lambda p: _edit(p, 1, lambda r: r.update(sampled_from="elsewhere")),
            "--feedback round 1 sampled from 'elsewhere', not round 0's update",
        ),
        (lambda p: _edit(p, 1, _set_feedback_every), "--feedback changed its rollout_feedback fields between rounds"),
        (_drop_last_round, "compare the same rounds"),
    ],
    ids=[
        "no-fingerprints",
        "other-start",
        "episodes",
        "sampling",
        "executed-steps",
        "evaluation-episodes",
        "update-processes",
        "code-commit",
        "cohort",
        "seed",
        "group-size",
        "learning-rate",
        "broken-chain",
        "feedback-fields-move",
        "rounds",
    ],
)
def test_compare_feedback_arms_refuses_arms_that_differ_in_start_budget_or_settings(arms, unmatch, error):
    unmatch(arms["paths"]["feedback"])
    with pytest.raises(SystemExit, match=error):
        _compare(arms["paths"]["baseline"], arms["paths"]["feedback"])


def test_compare_feedback_arms_refuses_a_baseline_against_another_baseline(arms):
    with pytest.raises(SystemExit, match="the baseline collects with none, the other arm with corrections"):
        _compare(arms["paths"]["baseline"], arms["paths"]["baseline"])


def test_compare_feedback_arms_refuses_a_baseline_collected_with_feedback(arms):
    with pytest.raises(SystemExit, match="the baseline collects with none"):
        _compare(arms["paths"]["feedback"], arms["paths"]["baseline"])


def test_the_joint_recipes_differ_in_their_feedback_fields_alone():
    """The shipped arms of the joint GRPO comparison: the feedback arm collects with rule corrections and saves
    elsewhere, and every other field matches."""
    joint, feedback = (
        yaml.safe_load((REPO_ROOT / "examples" / "rl" / "libero" / name).read_text())
        for name in ("ministral3-3b-joint-grpo.yaml", "ministral3-3b-joint-grpo-feedback.yaml")
    )
    differing = sorted(name for name in joint.keys() | feedback.keys() if joint.get(name) != feedback.get(name))
    assert differing == ["output_dir", "rollout_feedback", "rollout_feedback_stalled_holding"]
    assert set(differing) - {"output_dir"} <= set(ROLLOUT_FEEDBACK_FIELDS) and feedback["rollout_feedback"] == "rule"


def _update(argv: list[str]) -> None:
    """robot_policy_rl.py's main in this process on ``argv``, with every update builder refusing to load a policy."""
    refuse = mock.Mock(side_effect=AssertionError("the policy was loaded"))
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "argv", [str(ROUNDS.UPDATE), *argv]))
        stack.enter_context(mock.patch("halo.entrypoints.script.install_log_tee"))
        stack.enter_context(mock.patch.dict(UPDATE._UPDATE_BUILDERS, dict.fromkeys(UPDATE._UPDATE_BUILDERS, refuse)))
        UPDATE.main()


def test_the_update_refuses_rollouts_of_another_feedback_mode_before_loading_the_policy(tmp_path):
    """A store holding a rule correction is refused by a recipe collecting with none, and one its provenance records as
    collected without feedback by a recipe collecting with rule feedback, before any policy loads; each passes that
    check under its own mode."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(RECIPE)
    corrected = TrajectoryStore(tmp_path / "corrected")
    corrected.write(build_policy_rollout(corrected.images))
    plain = TrajectoryStore(tmp_path / "plain")
    rollout = build_policy_rollout(plain.images)
    plain.write(
        dataclasses.replace(
            rollout,
            feedback=(),
            decisions=tuple(dataclasses.replace(d, feedback_indices=()) for d in rollout.decisions),
            provenance={**rollout.provenance, "feedback": {"mode": "none", "source": None}},
        )
    )
    for store, mode, other in ((corrected, "rule", "none"), (plain, "none", "rule")):
        argv = [str(recipe), f"--rollout_store={store.root}", f"--output_dir={tmp_path / 'out'}"]
        with pytest.raises(ValueError, match=rf"of \['{mode}'\], but this run's rollout_feedback is '{other}'"):
            _update([*argv, f"--rollout_feedback={other}"])
        with pytest.raises(AssertionError, match="the policy was loaded"):
            _update([*argv, f"--rollout_feedback={mode}"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
