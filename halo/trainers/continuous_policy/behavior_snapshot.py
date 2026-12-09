"""The behavior snapshot of a continuous-policy update: what the trainer computes once from the weights the rollouts
came from (each row's old log-densities, values, advantages and returns), the settings that computed it, and a digest
of every row it belongs to. It is written beside the run's checkpoints before the first step, and a resume restores it
rather than rescoring the rows with partly trained weights."""

import dataclasses
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.parallel.reading import consensus_read
from halo.robotics.artifacts import canonical_json, sha256_hex
from halo.runtime.consensus import barrier_on_exit, reject_across_ranks
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_save_rank
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

SNAPSHOT_FILE = "behavior_snapshot.json"
# Format 3 records the likelihood unit, kl_coef, the evaluator's settings and the reference, and digests tensor and
# dataclass row fields; format 2 records none of them.
SNAPSHOT_FORMAT = 3
# The targets a snapshot holds beside the fields the policy's evaluator freezes: what the trainer attaches before its
# first step under the value estimator, and the advantages a script attaches before it. A row's digest covers every
# field neither names.
TARGET_FIELDS = ("old_values", "advantages", "returns")
# The ContinuousPolicyConfig fields the frozen values depend on, or that decided how they were checked, which elements
# count and what divides and weighs the ratio; a resume under other values raises.
SNAPSHOT_SETTINGS = (
    "advantage_estimator",
    "discount",
    "discount_unit",
    "gae_lambda",
    "truncation",
    "action_std",
    "action_std_bounds",
    "old_log_prob_source",
    "behavior_correction",
    "behavior_gap_tolerance",
    "mask_constant_action_dims",
    "loss_reduction",
    "kl_coef",
)
# Logged on global rank 0 when a resume restores a snapshot.
RESTORED_LOG = "Restored the behavior snapshot"


def _digested(value: Any) -> Any:
    """A row value as its digest reads it: a string naming a file counts by its file name, the image store's content
    digest, so the same frames read through another path still match; a tensor by the sha256 of its dtype, shape and
    bytes; a dataclass by its fields."""
    if isinstance(value, str) and os.path.isfile(value):
        return os.path.basename(value)
    if isinstance(value, torch.Tensor):
        data = value.detach().cpu().contiguous()
        content = hashlib.sha256(f"{data.dtype}:{list(data.shape)}:".encode())
        content.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
        return {"tensor": content.hexdigest()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


def row_digest(row: dict[str, Any], frozen: Sequence[str]) -> str:
    """The sha256 of the row's canonical JSON without its ``frozen`` fields, each value as :func:`_digested` reads
    it."""
    return sha256_hex(canonical_json({key: _digested(value) for key, value in row.items() if key not in frozen}))


def weights_digest(model: torch.nn.Module) -> str:
    """The sha256 of every state-dict entry's name and :func:`_digested` tensor digest, in state-dict order: what the
    snapshot names a frozen reference policy by."""
    return sha256_hex(canonical_json([[name, _digested(tensor)] for name, tensor in model.state_dict().items()]))


def snapshot_settings(
    args, *, logprob_level: str, evaluator: Mapping[str, Any], reference: str | None
) -> dict[str, Any]:
    """The config fields of :data:`SNAPSHOT_SETTINGS`, the likelihood unit ``logprob_level`` resolves to, the
    evaluator's own ``evaluator`` settings, and the digest of the frozen ``reference`` policy's weights, None without
    one."""
    return {name: getattr(args, name) for name in SNAPSHOT_SETTINGS} | {
        "logprob_level": logprob_level,
        "evaluator": dict(evaluator),
        "reference": reference,
    }


def build_behavior_snapshot(
    rows: list[dict[str, Any]], settings: dict[str, Any], frozen: Sequence[str]
) -> dict[str, Any]:
    return {
        "format": SNAPSHOT_FORMAT,
        "settings": settings,
        "rows": [
            {"digest": row_digest(row, frozen), **{name: row[name] for name in frozen if name in row}} for row in rows
        ],
    }


def save_behavior_snapshot(output_dir: str, snapshot: dict[str, Any]) -> str:
    """COLLECTIVE. Publish ``snapshot`` atomically in ``output_dir`` on each filesystem's save rank; a failed write
    raises on every rank. Returns the file's path."""
    fs_aware_makedirs(output_dir)
    with barrier_on_exit(f"Writing the behavior snapshot into {output_dir}"):
        if is_fs_save_rank():
            with staged_file(output_dir, SNAPSHOT_FILE) as staged:
                staged.write_text(json.dumps(snapshot, allow_nan=False))
    return os.path.join(output_dir, SNAPSHOT_FILE)


def _read_snapshot(path: str) -> dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)


def _mismatch(
    snapshot: dict[str, Any], rows: list[dict[str, Any]], settings: dict[str, Any], frozen: Sequence[str]
) -> str | None:
    """Why ``snapshot`` does not belong to ``rows`` under ``settings``, or None."""
    if snapshot.get("format") != SNAPSHOT_FORMAT:
        return (
            f"it has format {snapshot.get('format')!r}, and this trainer reads only format {SNAPSHOT_FORMAT}, which "
            "also records the likelihood unit, kl_coef, the evaluator's settings and the reference policy"
        )
    # JSON reads a tuple back as a list.
    if canonical_json(snapshot["settings"]) != canonical_json(settings):
        return f"it was computed under {snapshot['settings']}, this run sets {settings}"
    records = snapshot["rows"]
    if len(records) != len(rows):
        return f"it holds {len(records)} rows, this run built {len(rows)}"
    for index, (row, record) in enumerate(zip(rows, records, strict=True)):
        if row_digest(row, frozen) != record["digest"]:
            return f"row {index} differs from the row the snapshot was computed for"
        changed = [name for name in frozen if name in row and row[name] != record.get(name)]
        if changed:
            return f"row {index} arrives with other {changed} than the snapshot froze"
    return None


def restore_behavior_snapshot(
    rows: list[dict[str, Any]], directory: str, settings: dict[str, Any], frozen: Sequence[str]
) -> str:
    """COLLECTIVE. Set every row's frozen fields from the snapshot in ``directory``, the run directory of the
    checkpoint a resume reads. Raises on every rank when the snapshot is absent, unreadable, or was computed for other
    rows or settings. Returns the file's path."""
    path = os.path.join(directory, SNAPSHOT_FILE)
    remedy = (
        " The update cannot resume without the old policy it started from: rerun the round's update from the "
        "checkpoint its rollouts were sampled from."
    )
    snapshot, _ = consensus_read(path, _read_snapshot, what=SNAPSHOT_FILE, checkpoint=directory, remedy=remedy)
    if snapshot is None:
        reason = f"{path} is missing, so nothing holds the old log-densities this update started from.{remedy}"
    else:
        mismatch = _mismatch(snapshot, rows, settings, frozen)
        reason = (
            None if mismatch is None else f"The behavior snapshot {path} does not fit this run: {mismatch}.{remedy}"
        )
    reject_across_ranks(reason, "Restoring the behavior snapshot", ValueError)
    for row, record in zip(rows, snapshot["rows"], strict=True):
        row.update({name: record[name] for name in frozen if name in record})
    if is_global_main_process():
        logger.info(f"{RESTORED_LOG} of {len(rows)} rows from {path}; nothing is rescored on resume.")
    return path
