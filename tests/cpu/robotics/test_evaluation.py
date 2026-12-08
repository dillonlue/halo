"""Cohorts are fixed and hashed, metrics need exactly the cohort's episodes and count success with and without
correction, validity, steps and feedback correctly, and the report carries the cohort digest."""

import dataclasses
import json

import pytest

from halo.robotics.artifacts import ImageStore
from halo.robotics.evaluation.cohorts import build_cohort, read_cohort, write_cohort
from halo.robotics.evaluation.metrics import cohort_metrics
from halo.robotics.evaluation.report import write_report
from halo.robotics.schema import FeedbackEvent, Termination
from tests.common.robot_episodes import CAMERAS, build_policy_rollout


def _cohort(episodes_per_task=2):
    return build_cohort(
        "eval",
        ["CloseFridge"],
        scene_split="target",
        episodes_per_task=episodes_per_task,
        first_seed=7,
        horizons={"CloseFridge": 10},
        cameras=CAMERAS,
        image_size=8,
    )


def _without_feedback(trajectory):
    decisions = tuple(dataclasses.replace(d, feedback_indices=()) for d in trajectory.decisions)
    return dataclasses.replace(trajectory, decisions=decisions, feedback=())


def _rollouts(tmp_path, cohort):
    store = ImageStore(tmp_path / "images")
    success = build_policy_rollout(store, steps=4, chunk=2, success=True)
    failure = build_policy_rollout(store, steps=4, chunk=2, success=False)
    corrected = dataclasses.replace(failure, feedback=success.feedback)
    return [
        dataclasses.replace(_without_feedback(success), episode=cohort.episodes[0]),
        dataclasses.replace(corrected, episode=cohort.episodes[1]),
    ]


def test_cohorts_are_seeded_named_and_tamper_evident(tmp_path):
    cohort = _cohort()
    assert [s.seed for s in cohort.episodes] == [7, 8] and cohort.episodes[
        0
    ].episode_id == "eval-CloseFridge-target-seed7"
    path = write_cohort(cohort, tmp_path / "cohort.json")
    assert read_cohort(path) == cohort
    payload = json.loads(path.read_text())
    payload["episodes"][0]["data"]["seed"] = 99
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="was edited"):
        read_cohort(path)
    with pytest.raises(ValueError, match="no horizon given"):
        build_cohort(
            "x",
            ["OpenDrawer"],
            scene_split="target",
            episodes_per_task=1,
            first_seed=0,
            horizons={},
            cameras=CAMERAS,
            image_size=8,
        )


def test_metrics_count_each_outcome(tmp_path):
    cohort = _cohort()
    metrics = cohort_metrics(cohort, _rollouts(tmp_path, cohort))
    assert metrics.episodes == 2 and metrics.successes == 1 and metrics.success_rate == 0.5
    assert metrics.corrected_episodes == 1
    assert metrics.success_rate_after_correction == 0.0 and metrics.success_rate_without_correction == 1.0
    assert metrics.valid_output_rate == 1.0 and metrics.mean_steps_to_success == 4.0
    assert metrics.feedback_events_per_episode == 0.5 and metrics.privileged_feedback_events == 0
    assert metrics.terminations == {"horizon": 1, "success": 1}
    assert metrics.env_steps == 8 and metrics.decisions == 4


def test_metrics_refuse_a_partial_or_mismatched_run(tmp_path):
    cohort = _cohort()
    rollouts = _rollouts(tmp_path, cohort)
    with pytest.raises(ValueError, match="missing"):
        cohort_metrics(cohort, rollouts[:1])
    other = dataclasses.replace(rollouts[1], episode=dataclasses.replace(cohort.episodes[1], horizon=9))
    with pytest.raises(ValueError, match="ran other specs"):
        cohort_metrics(cohort, [rollouts[0], other])


def test_privileged_feedback_is_counted(tmp_path):
    cohort = _cohort()
    rollouts = _rollouts(tmp_path, cohort)
    oracle = FeedbackEvent(0, "oracle", "offset", "move left", "oracle:x", 1, (1,), privileged=True)
    rollouts[1] = dataclasses.replace(rollouts[1], feedback=(oracle,))
    assert cohort_metrics(cohort, rollouts).privileged_feedback_events == 1


def test_report_compares_runs_over_one_cohort(tmp_path):
    cohort = _cohort()
    rollouts = _rollouts(tmp_path, cohort)
    plain = [_without_feedback(t) for t in rollouts]
    plain[1] = dataclasses.replace(plain[1], termination=Termination("horizon", 3))
    runs = {
        "feedback-off": (cohort_metrics(cohort, plain), {"feedback": "none"}),
        "feedback-on": (cohort_metrics(cohort, rollouts), {"feedback": "rule"}),
    }
    json_path, markdown_path = write_report(cohort, runs, tmp_path / "report")
    report = json.loads(json_path.read_text())
    assert report["cohort"]["digest"] == cohort.digest
    assert report["runs"]["feedback-on"]["metrics"]["corrected_episodes"] == 1
    table = markdown_path.read_text()
    assert "| success rate | 0.500 | 0.500 |" in table and "| success after a correction | n/a | 0.000 |" in table


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
