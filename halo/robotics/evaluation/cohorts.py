"""Evaluation cohorts: the episodes every compared run takes, frozen against one simulator before any of them runs:
its identity, each task's horizon, the scene and start state every seed resolves to, and the decision settings. A
cohort is named by the digest of all of it, so a report says which episodes it scored and on which simulator."""

import asyncio
import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from halo.robotics.artifacts import canonical_json
from halo.robotics.libero import LIBERO_FOUR_SUITES
from halo.robotics.schema import EpisodeSpec, from_json_dict, to_json_dict
from halo.robotics.simulation.client import SimulatorClient, SimulatorSession
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool

HorizonSource = Literal["native", "override"]

# The five-suite release adds a registry entry and clears accumulated property samplers only for LIBERO-90.
_FOUR_SUITE_SOURCE = "eef8bfb3f0a69ec41ba65cee60f88f5c4c0bd785621f6b5a40dccfda0cb2ce6b"
_FIVE_SUITE_SOURCE = "7c53e56a4b74e8014fe4815ba49b5d8c5ee81755a792d8384924eabf2c1afe93"


@dataclass(frozen=True)
class TaskHorizon:
    """A task's step budget: a ``native`` one is the simulator registry's, and an ``override`` keeps beside it the
    native horizon it replaced (None when the registry has none)."""

    horizon: int
    source: HorizonSource
    native_horizon: int | None

    def __post_init__(self):
        if self.horizon < 1:
            raise ValueError(f"TaskHorizon: a horizon is at least 1 step, got {self.horizon}")
        if self.source == "native" and self.native_horizon != self.horizon:
            raise ValueError(f"TaskHorizon: native horizon {self.horizon} is not the registry's {self.native_horizon}")


@dataclass(frozen=True)
class EvaluationSettings:
    """How every run of a cohort decides: the first ``executed_steps`` actions of each predicted chunk run (all of them
    when None), and every policy samples with ``sampling``, to which a chat policy adds its ``max_new_tokens``."""

    executed_steps: int | None
    sampling: dict[str, Any]

    def __post_init__(self):
        if self.executed_steps is not None and self.executed_steps < 1:
            raise ValueError(f"EvaluationSettings: executed_steps is at least 1, got {self.executed_steps}")


@dataclass(frozen=True)
class EvaluationCohort:
    """``simulator`` is the identity the server reported when the cohort was frozen. Every episode runs at its task's
    horizon in ``horizons`` and pins in ``expected_scene`` the scene its seed resolved to; a cohort frozen by schema
    1.3 or later also pins in ``expected_initial_state_digest`` the state it started from."""

    name: str
    simulator: dict[str, dict[str, str]]
    horizons: dict[str, TaskHorizon]
    settings: EvaluationSettings
    episodes: tuple[EpisodeSpec, ...]

    def __post_init__(self):
        ids = [spec.episode_id for spec in self.episodes]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"cohort {self.name!r} needs distinct episode ids, got {len(ids)} ids")
        if not self.simulator:
            raise ValueError(f"cohort {self.name!r} names no simulator identity; freeze it against a simulator server")
        tasks = {spec.task for spec in self.episodes}
        if set(self.horizons) != tasks:
            raise ValueError(
                f"cohort {self.name!r} has horizons for {sorted(self.horizons)}, episodes of {sorted(tasks)}"
            )
        off_horizon = [spec.episode_id for spec in self.episodes if spec.horizon != self.horizons[spec.task].horizon]
        if off_horizon:
            raise ValueError(f"cohort {self.name!r}: episodes {off_horizon[:5]} run another horizon than their task's")
        unpinned = [spec.episode_id for spec in self.episodes if not spec.expected_scene]
        if unpinned:
            raise ValueError(f"cohort {self.name!r}: episodes {unpinned[:5]} pin no resolved scene")

    @property
    def compatible_simulator(self) -> dict[str, dict[str, str]] | None:
        """The LIBERO-90 release identity that can replay this four-suite cohort, if one exists."""
        if self.simulator.get("halo-libero") != {"source_sha256": _FOUR_SUITE_SOURCE}:
            return None
        if any(spec.scene_split not in LIBERO_FOUR_SUITES for spec in self.episodes):
            return None
        return {**self.simulator, "halo-libero": {"source_sha256": _FIVE_SUITE_SOURCE}}

    @property
    def digest(self) -> str:
        """sha256 of everything the cohort freezes: name, simulator, horizons, settings and episodes."""
        return hashlib.sha256(canonical_json(to_json_dict(self)["data"])).hexdigest()


async def build_cohort(
    pool: SimulatorWorkerPool,
    name: str,
    tasks: Sequence[str],
    *,
    scene_split: str,
    episodes_per_task: int,
    first_seed: int,
    cameras: tuple[str, ...],
    image_size: int,
    settings: EvaluationSettings,
    scene_ids: tuple[str, ...],
    horizon_overrides: Mapping[str, int] | None = None,
) -> EvaluationCohort:
    """``episodes_per_task`` seeded episodes of every task, seeds ``first_seed`` onward, frozen against the simulator
    the started ``pool`` runs: its identity, each task's native horizon unless ``horizon_overrides`` replaces it, and
    the ``scene_ids`` entries and start digest each seed resolves to, read by starting every episode once. RoboCasa's
    benchmark scripts run 50 episodes per task from seed 7."""
    server_info = pool.require_server_info()
    overrides = dict(horizon_overrides or {})
    strays = sorted(set(overrides) - set(tasks))
    if strays:
        raise ValueError(f"horizon overrides name tasks {strays} that the cohort does not run")
    native = server_info["native_horizons"]
    unknown = sorted(task for task in tasks if task not in overrides and task not in native)
    if unknown:
        raise ValueError(
            f"the simulator's registry gives no native horizon for {unknown}; give each one as an override "
            "(build_cohort.py --horizons)"
        )
    horizons = {
        task: TaskHorizon(overrides[task], "override", native.get(task))
        if task in overrides
        else TaskHorizon(native[task], "native", native[task])
        for task in tasks
    }
    drawn = [
        EpisodeSpec(
            episode_id=f"{name}-{task}-{scene_split}-seed{seed}",
            task=task,
            scene_split=scene_split,
            seed=seed,
            horizon=horizons[task].horizon,
            cameras=cameras,
            image_height=image_size,
            image_width=image_size,
        )
        for task in tasks
        for seed in range(first_seed, first_seed + episodes_per_task)
    ]

    async def resolved_start(_client: SimulatorClient, session: SimulatorSession) -> tuple[dict[str, Any], str]:
        absent = [key for key in scene_ids if key not in session.scene]
        if absent:
            raise ValueError(f"episode {session.episode.episode_id} resolved a scene without {absent}")
        return {key: session.scene[key] for key in scene_ids}, session.initial_state_digest

    starts = await asyncio.gather(*(pool.run_episode(spec, resolved_start) for spec in drawn))
    return EvaluationCohort(
        name=name,
        simulator=server_info["identity"],
        horizons=horizons,
        settings=settings,
        episodes=tuple(
            dataclasses.replace(spec, expected_scene=scene, expected_initial_state_digest=digest)
            for spec, (scene, digest) in zip(drawn, starts, strict=True)
        ),
    )


def write_cohort(cohort: EvaluationCohort, path: Path) -> Path:
    payload = {"digest": cohort.digest, "cohort": to_json_dict(cohort)}
    Path(path).write_text(json.dumps(payload, indent=1))
    return Path(path)


def read_cohort(path: Path) -> EvaluationCohort:
    """The cohort at ``path``; raises when the file holds no frozen cohort, or when its content no longer hashes to
    the digest recorded with it."""
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or set(payload) != {"digest", "cohort"}:
        raise ValueError(
            f"{path} holds no frozen cohort, which is an object with exactly 'digest' and 'cohort'; freeze one "
            "against a simulator server with scripts/robocasa/build_cohort.py"
        )
    cohort = from_json_dict(EvaluationCohort, payload["cohort"])
    if cohort.digest != payload["digest"]:
        raise ValueError(f"cohort {path} was edited: its content hashes to {cohort.digest}, not {payload['digest']}")
    return cohort
