"""An evaluation report under the cohort's name: its digest, the simulator it was frozen against, its settings and scene
splits, each run's policy, settings and embodiment adapter, a run whose release was fine-tuned on other scenes labeled
as a transfer, and the metrics of each run compared, as JSON for machines and a Markdown table for people."""

import dataclasses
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


def _identity_text(identity: Mapping[str, Mapping[str, str]]) -> str:
    """``mujoco 3.3.1, robocasa 1.0.1 commit 8471065f52d0``: each package, its version and its revisions cut to 12
    characters."""
    packages = []
    for name, entry in sorted(identity.items()):
        version = [entry["version"]] if "version" in entry else []
        revisions = [f"{key} {value[:12]}" for key, value in sorted(entry.items()) if key != "version"]
        packages.append(" ".join([name, *version, *revisions]))
    return ", ".join(packages)


def _adapter_text(adapter: Mapping[str, Any] | None) -> str:
    """``libero (domain_id 11, scene_camera robot0_agentview_left, ...)``: the adapter's name, then its other entries
    sorted; ``none`` for a run that records none."""
    if adapter is None:
        return "none"
    entries = ", ".join(f"{key} {value}" for key, value in sorted(adapter.items()) if key != "adapter")
    return f"{adapter.get('adapter')} ({entries})"


def _scenes_text(scene_splits: list[str], adapter: Mapping[str, Any] | None) -> str:
    """``libero_spatial, release fine-tuned on libero_object (transfer)``: the cohort's scene splits, then the suite a
    run's release was fine-tuned on where its adapter names one, labeled a transfer unless the cohort holds that suite
    alone."""
    suite = None if adapter is None else adapter.get("release_suite")
    if suite is None:
        return ", ".join(scene_splits)
    relation = "its own suite" if scene_splits == [suite] else "transfer"
    return f"{', '.join(scene_splits)}, release fine-tuned on {suite} ({relation})"


def write_report(
    cohort: EvaluationCohort, runs: Mapping[str, tuple[CohortMetrics, dict[str, Any]]], directory: Path
) -> tuple[Path, Path]:
    """``runs`` maps a run name (``feedback-off``, ``feedback-on``, a policy name) to its metrics and run record, whose
    ``embodiment_adapter`` the table's first row shows. Writes ``report.json`` and ``report.md`` into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    scene_splits = sorted({spec.scene_split for spec in cohort.episodes})
    payload = {
        "cohort": {
            "name": cohort.name,
            "scene_splits": scene_splits,
            "digest": cohort.digest,
            "episodes": len(cohort.episodes),
            "simulator": cohort.simulator,
            "horizons": {task: dataclasses.asdict(horizon) for task, horizon in cohort.horizons.items()},
            "settings": dataclasses.asdict(cohort.settings),
        },
        "runs": {
            name: {"run": {**record, "simulator": metrics.simulator}, "metrics": metrics.to_dict()}
            for name, (metrics, record) in runs.items()
        },
    }
    json_path = directory / "report.json"
    json_path.write_text(json.dumps(payload, indent=1, sort_keys=True))
    names = list(runs)
    overrides = [
        f"{task} {h.horizon} (native {h.native_horizon})"
        for task, h in cohort.horizons.items()
        if h.source == "override"
    ]
    executed = cohort.settings.executed_steps
    lines = [
        f"# Cohort `{cohort.name}`",
        "",
        f"{len(cohort.episodes)} episodes of {len(cohort.horizons)} tasks, digest `{cohort.digest[:16]}`, frozen "
        f"against {_identity_text(cohort.simulator)}.",
        f"Each decision executes {'its whole chunk' if executed is None else f'{executed} actions'}, sampling "
        f"`{json.dumps(cohort.settings.sampling, sort_keys=True)}`; horizons are the simulator's own"
        + (f" except {', '.join(overrides)}." if overrides else "."),
        "",
        "| metric | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
        "| embodiment adapter | "
        + " | ".join(_adapter_text(runs[n][1].get("embodiment_adapter")) for n in names)
        + " |",
        "| scenes | "
        + " | ".join(_scenes_text(scene_splits, runs[n][1].get("embodiment_adapter")) for n in names)
        + " |",
    ]
    if any(metrics.simulator != cohort.simulator for metrics, _ in runs.values()):
        revisions = []
        for metrics, _ in runs.values():
            changed = {key: entry for key, entry in metrics.simulator.items() if entry != cohort.simulator.get(key)}
            revisions.append(_identity_text(changed) if changed else "cohort pin")
        lines.append("| simulator revision | " + " | ".join(revisions) + " |")
    for label, key in _TABLE_ROWS:
        lines.append(f"| {label} | " + " | ".join(_cell(getattr(runs[n][0], key)) for n in names) + " |")
    markdown_path = directory / "report.md"
    markdown_path.write_text("\n".join(lines) + "\n")
    return json_path, markdown_path
