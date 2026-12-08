"""Evaluation cohorts: a fixed list of episode specs, the same for every policy and feedback setting, named by the
digest of the specs so a report can say exactly which episodes it scored."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from halo.robotics.artifacts import canonical_json
from halo.robotics.schema import EpisodeSpec, from_json_dict, to_json_dict


@dataclass(frozen=True)
class EvaluationCohort:
    name: str
    episodes: tuple[EpisodeSpec, ...]

    def __post_init__(self):
        ids = [spec.episode_id for spec in self.episodes]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"cohort {self.name!r} needs distinct episode ids, got {len(ids)} ids")

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical_json([to_json_dict(spec)["data"] for spec in self.episodes])).hexdigest()


def build_cohort(
    name: str,
    tasks: Sequence[str],
    *,
    scene_split: str,
    episodes_per_task: int,
    first_seed: int,
    horizons: dict[str, int],
    cameras: tuple[str, ...],
    image_size: int,
) -> EvaluationCohort:
    """``episodes_per_task`` seeded episodes of every task, seeds ``first_seed`` onward. RoboCasa's own benchmark
    scripts run 50 per task from seed 7 and score native success."""
    missing = sorted(set(tasks) - set(horizons))
    if missing:
        raise ValueError(f"no horizon given for tasks {missing}")
    return EvaluationCohort(
        name=name,
        episodes=tuple(
            EpisodeSpec(
                episode_id=f"{name}-{task}-{scene_split}-seed{seed}",
                task=task,
                scene_split=scene_split,
                seed=seed,
                horizon=horizons[task],
                cameras=cameras,
                image_height=image_size,
                image_width=image_size,
            )
            for task in tasks
            for seed in range(first_seed, first_seed + episodes_per_task)
        ),
    )


def write_cohort(cohort: EvaluationCohort, path: Path) -> Path:
    payload = {"name": cohort.name, "digest": cohort.digest, "episodes": [to_json_dict(s) for s in cohort.episodes]}
    Path(path).write_text(json.dumps(payload, indent=1))
    return Path(path)


def read_cohort(path: Path) -> EvaluationCohort:
    """The cohort at ``path``; raises when its episodes no longer hash to the digest recorded with them."""
    payload = json.loads(Path(path).read_text())
    cohort = EvaluationCohort(payload["name"], tuple(from_json_dict(EpisodeSpec, e) for e in payload["episodes"]))
    if cohort.digest != payload["digest"]:
        raise ValueError(f"cohort {path} was edited: its episodes hash to {cohort.digest}, not {payload['digest']}")
    return cohort
