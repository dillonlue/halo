"""An evaluation report: the cohort digest, the run's policy and settings, and the metrics of each run compared, as
JSON for machines and a Markdown table for people."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from halo.robotics.evaluation.cohorts import EvaluationCohort
from halo.robotics.evaluation.metrics import CohortMetrics

_TABLE_ROWS = (
    ("success rate", "success_rate"),
    ("success after a correction", "success_rate_after_correction"),
    ("success without a correction", "success_rate_without_correction"),
    ("subtask completion", "subtask_completion"),
    ("valid outputs", "valid_output_rate"),
    ("mean steps to success", "mean_steps_to_success"),
    ("feedback events per episode", "feedback_events_per_episode"),
    ("privileged feedback events", "privileged_feedback_events"),
    ("env steps", "env_steps"),
    ("decisions", "decisions"),
)


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def write_report(
    cohort: EvaluationCohort, runs: Mapping[str, tuple[CohortMetrics, dict[str, Any]]], directory: Path
) -> tuple[Path, Path]:
    """``runs`` maps a run name (``feedback-off``, ``feedback-on``, a policy name) to its metrics and run record.
    Writes ``report.json`` and ``report.md`` into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "cohort": {"name": cohort.name, "digest": cohort.digest, "episodes": len(cohort.episodes)},
        "runs": {name: {"run": record, "metrics": metrics.to_dict()} for name, (metrics, record) in runs.items()},
    }
    json_path = directory / "report.json"
    json_path.write_text(json.dumps(payload, indent=1, sort_keys=True))
    names = list(runs)
    lines = [
        f"Cohort `{cohort.name}`: {len(cohort.episodes)} episodes, digest `{cohort.digest[:16]}`.",
        "",
        "| metric | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for label, key in _TABLE_ROWS:
        lines.append(f"| {label} | " + " | ".join(_cell(getattr(runs[n][0], key)) for n in names) + " |")
    markdown_path = directory / "report.md"
    markdown_path.write_text("\n".join(lines) + "\n")
    return json_path, markdown_path
