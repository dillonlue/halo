"""Evaluation metrics read from rollouts of one cohort: native task success, success with and without a correction,
subtask completion where a task records subtasks, action validity, steps to success, feedback use and throughput."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from halo.robotics.evaluation.cohorts import EvaluationCohort, EvaluationSettings
from halo.robotics.schema import RobotTrajectory


@dataclass(frozen=True)
class CohortMetrics:
    simulator: dict[str, dict[str, str]]
    episodes: int
    success_rate: float
    successes: int
    corrected_episodes: int
    success_rate_after_correction: float | None
    success_rate_without_correction: float | None
    subtask_completion: float | None
    valid_output_rate: float
    mean_steps_to_success: float | None
    feedback_events_per_episode: float
    privileged_feedback_events: int
    terminations: dict[str, int]
    env_steps: int
    decisions: int

    def to_dict(self) -> dict:
        """The metric values. The report records the simulator alongside the run settings."""
        values = asdict(self)
        del values["simulator"]
        return values


def _rate(values: Sequence[bool]) -> float | None:
    return float(np.mean(values)) if values else None


def _uses_settings(trajectory: RobotTrajectory, settings: EvaluationSettings) -> bool:
    """Whether the rollout recorded the settings' executed steps and every one of their sampling settings."""
    recorded = (trajectory.provenance or {}).get("settings") or {}
    sampling = recorded.get("sampling") or {}
    return (
        "executed_steps" in recorded
        and recorded["executed_steps"] == settings.executed_steps
        and all(key in sampling and sampling[key] == value for key, value in settings.sampling.items())
    )


def cohort_metrics(cohort: EvaluationCohort, trajectories: Sequence[RobotTrajectory]) -> CohortMetrics:
    """Raises unless ``trajectories`` holds exactly one rollout per cohort episode, each run on the cohort's simulator
    with its settings and all through one embodiment adapter: a missing or extra episode, another simulator, other
    settings or a mix of adapters would make two policies' numbers incomparable."""
    by_episode = {t.episode.episode_id: t for t in trajectories}
    expected = {spec.episode_id: spec for spec in cohort.episodes}
    if len(by_episode) != len(trajectories) or set(by_episode) != set(expected):
        raise ValueError(
            f"cohort {cohort.name!r} has {len(expected)} episodes; the rollouts cover {len(by_episode)} distinct ones "
            f"({len(trajectories)} given), missing {sorted(set(expected) - set(by_episode))[:5]}"
        )
    mismatched = [eid for eid, t in by_episode.items() if t.episode != expected[eid]]
    if mismatched:
        raise ValueError(f"rollouts of {mismatched[:5]} ran other specs than the cohort's")
    simulator = (trajectories[0].provenance or {}).get("simulator")
    if simulator is None or simulator not in (cohort.simulator, cohort.compatible_simulator):
        raise ValueError(f"rollouts record another simulator than the one cohort {cohort.name!r} accepts")
    off_simulator = [eid for eid, t in by_episode.items() if (t.provenance or {}).get("simulator") != simulator]
    if off_simulator:
        raise ValueError(
            f"rollouts of {off_simulator[:5]} record another simulator than the first episode's {simulator}; "
            "score each simulator revision as a separate run"
        )
    off_settings = [eid for eid, t in by_episode.items() if not _uses_settings(t, cohort.settings)]
    if off_settings:
        raise ValueError(f"rollouts of {off_settings[:5]} record other settings than the cohort's {cohort.settings}")
    ordered = [by_episode[spec.episode_id] for spec in cohort.episodes]
    adapter = (ordered[0].provenance or {}).get("embodiment_adapter")
    off_adapter = [eid for eid, t in by_episode.items() if (t.provenance or {}).get("embodiment_adapter") != adapter]
    if off_adapter:
        raise ValueError(
            f"rollouts of {off_adapter[:5]} record another embodiment adapter than {ordered[0].episode.episode_id}'s "
            f"{adapter}; a run reads the robot one way, so collect each adapter into its own store"
        )
    corrected = [bool(t.feedback) for t in ordered]
    successes = [t.success for t in ordered]
    outputs = [d.output.valid for t in ordered for d in t.decisions]
    subtasks = [
        float(np.mean(t.provenance["subtasks_completed"]))
        for t in ordered
        if t.provenance and t.provenance.get("subtasks_completed")
    ]
    terminations: dict[str, int] = {}
    for t in ordered:
        terminations[t.termination.reason] = terminations.get(t.termination.reason, 0) + 1
    steps_to_success = [len(t.transitions) for t in ordered if t.success]
    return CohortMetrics(
        simulator=simulator,
        episodes=len(ordered),
        success_rate=float(np.mean(successes)),
        successes=int(sum(successes)),
        corrected_episodes=int(sum(corrected)),
        success_rate_after_correction=_rate([s for s, c in zip(successes, corrected, strict=True) if c]),
        success_rate_without_correction=_rate([s for s, c in zip(successes, corrected, strict=True) if not c]),
        subtask_completion=float(np.mean(subtasks)) if subtasks else None,
        valid_output_rate=float(np.mean(outputs)) if outputs else 0.0,
        mean_steps_to_success=float(np.mean(steps_to_success)) if steps_to_success else None,
        feedback_events_per_episode=float(np.mean([len(t.feedback) for t in ordered])),
        privileged_feedback_events=sum(f.privileged for t in ordered for f in t.feedback),
        terminations=dict(sorted(terminations.items())),
        env_steps=sum(len(t.transitions) for t in ordered),
        decisions=sum(len(t.decisions) for t in ordered),
    )
