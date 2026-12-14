"""Train, validation and held-out manifests over a :class:`TrajectoryStore`: a hash of each trajectory id, or of its
scene, assigns its split, so adding episodes never moves an existing one; or, stratified, the same hash orders each
task's episodes and the splits take exact shares of them. No trajectory or (optionally) scene may sit in two splits. A
manifest pins each trajectory file by sha256 and the trajectories pin their frames by pixel digest, which the image
store checks on read, so a manifest's digest names every byte a run trains on."""

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.robotics.artifacts import (
    ArtifactManifest,
    TrajectoryStore,
    build_manifest,
    read_manifest,
    verify_manifest,
    write_manifest,
)
from halo.robotics.schema import RobotTrajectory

_HASH_RESOLUTION = 2**64


def scene_key(trajectory: RobotTrajectory) -> str:
    """The (task, layout, style) scene ``trajectory`` ran in, as one string."""
    scene = trajectory.episode.scene or {}
    return f"{trajectory.episode.task}/layout={scene.get('layout_id')}/style={scene.get('style_id')}"


def parse_split_fractions(text: str) -> dict[str, float]:
    """``"train=0.9,validation=0.1"`` as ``{"train": 0.9, "validation": 0.1}``, in the given order."""
    pairs = [part.split("=", 1) for part in text.split(",")]
    return {name.strip(): float(value) for name, value in pairs}


def _validate_split_request(
    trajectory_ids: Sequence[str], fractions: Mapping[str, float], keys: Mapping[str, str] | None, kind: str
) -> None:
    if not fractions or any(f < 0 for f in fractions.values()) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must be non-negative and sum to 1, got {dict(fractions)}")
    if len(set(trajectory_ids)) != len(trajectory_ids):
        raise ValueError("trajectory ids repeat")
    missing = sorted(set(trajectory_ids) - set(keys)) if keys is not None else []
    if missing:
        raise ValueError(f"{len(missing)} trajectory ids have no {kind}, first {missing[0]}")


def _draw(seed: int, key: str) -> float:
    """``sha256(seed:key)`` as a number in [0, 1)."""
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) / _HASH_RESOLUTION


def assign_splits(
    trajectory_ids: Sequence[str],
    fractions: Mapping[str, float],
    seed: int,
    *,
    groups: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    """Each id goes to the split its ``sha256(seed:key)`` falls in, cutting [0, 1) at the cumulative ``fractions`` in
    the given order; fractions must sum to 1. The key is the id, or its entry in ``groups`` (such as its
    :func:`scene_key`), which keeps a group's ids in one split. An id's split depends only on its key, the seed and
    the fractions."""
    _validate_split_request(trajectory_ids, fractions, groups, "group")
    bounds, total = [], 0.0
    for name, fraction in fractions.items():
        total += fraction
        bounds.append((name, total))
    assigned: dict[str, list[str]] = {name: [] for name in fractions}
    for trajectory_id in sorted(trajectory_ids):
        draw = _draw(seed, trajectory_id if groups is None else groups[trajectory_id])
        name = next((n for n, bound in bounds if draw < bound), bounds[-1][0])
        assigned[name].append(trajectory_id)
    return assigned


def assign_stratified_splits(
    trajectory_ids: Sequence[str], strata: Mapping[str, str], fractions: Mapping[str, float], seed: int
) -> dict[str, list[str]]:
    """Each stratum's ids (``strata`` maps an id to its stratum, such as its task), ordered by ``sha256(seed:id)``,
    fill the splits in the given order, each split taking its fraction of the stratum rounded by largest remainder,
    so every stratum is split in the same proportions. An id's split depends on its stratum's ids, the seed and the
    fractions; adding an episode can move another of its stratum."""
    _validate_split_request(trajectory_ids, fractions, strata, "stratum")
    members: dict[str, list[str]] = {}
    for trajectory_id in trajectory_ids:
        members.setdefault(strata[trajectory_id], []).append(trajectory_id)
    assigned: dict[str, list[str]] = {name: [] for name in fractions}
    for ids in members.values():
        shares = {name: fraction * len(ids) for name, fraction in fractions.items()}
        counts = {name: int(share) for name, share in shares.items()}
        by_remainder = sorted(fractions, key=lambda name: counts[name] - shares[name])
        for name in by_remainder[: len(ids) - sum(counts.values())]:
            counts[name] += 1
        ordered = iter(sorted(ids, key=lambda trajectory_id: (_draw(seed, trajectory_id), trajectory_id)))
        for name, count in counts.items():
            assigned[name].extend(next(ordered) for _ in range(count))
    return {name: sorted(ids) for name, ids in assigned.items()}


def verify_split_isolation(
    store: TrajectoryStore, splits: Mapping[str, Sequence[str]], *, isolate_scenes: Sequence[str] = ()
) -> None:
    """Raises when a trajectory id is in two splits, or when a split named in ``isolate_scenes`` shares a (task,
    layout, style) scene with any other split or is not one of ``splits``."""
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for trajectory_id in ids:
            if trajectory_id in seen:
                raise ValueError(f"trajectory {trajectory_id} is in both {seen[trajectory_id]!r} and {name!r}")
            seen[trajectory_id] = name
    unknown = sorted(set(isolate_scenes) - set(splits))
    if unknown:
        raise ValueError(f"isolate_scenes names {unknown}, which are not splits; the splits are {sorted(splits)}")
    for isolated in isolate_scenes:
        held_out = {scene_key(store.read(t)) for t in splits[isolated]}
        for name, ids in splits.items():
            if name == isolated:
                continue
            shared = held_out & {scene_key(store.read(t)) for t in ids}
            if shared:
                raise ValueError(f"split {isolated!r} shares scenes {sorted(shared)[:5]} with {name!r}")


def write_split_manifests(
    store: TrajectoryStore,
    splits: Mapping[str, Sequence[str]],
    out_dir: Path,
    *,
    metadata: Mapping[str, Any],
    isolate_scenes: Sequence[str] = (),
) -> dict[str, ArtifactManifest]:
    """One manifest per split at ``out_dir/<split>.json`` over the store's trajectory files, after the isolation
    check; returns the manifests by split name."""
    verify_split_isolation(store, splits, isolate_scenes=isolate_scenes)
    manifests = {}
    for name, ids in splits.items():
        manifest = build_manifest(
            store.root,
            [store.path(t).relative_to(store.root) for t in ids],
            name,
            {**metadata, "split": name, "trajectories": len(ids)},
        )
        write_manifest(manifest, Path(out_dir) / f"{name}.json")
        manifests[name] = manifest
    return manifests


def read_split(store: TrajectoryStore, manifest_path: Path) -> Iterator[RobotTrajectory]:
    """The trajectories of a split, after checking every file still matches its manifest."""
    manifest = read_manifest(manifest_path)
    verify_manifest(manifest, store.root)
    for entry in manifest.entries:
        yield store.read(Path(entry.path).stem)
