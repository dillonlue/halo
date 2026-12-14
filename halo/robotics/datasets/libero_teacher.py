"""Flow-matching rows from successful LIBERO tool-executor episodes, bounded by the command that produced each action."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from halo.robotics.artifacts import TrajectoryStore, read_manifest
from halo.robotics.datasets.libero_primitives import resolve_primitive_phase
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_GRIPPER_INDEX, LIBERO_SETTLED_GRIPPER_COMMAND
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.demonstrated_decisions import ActionWindow
from halo.robotics.policies.libero_policy import build_libero_window_rows
from halo.robotics.policies.libero_tool_commands import find_tool_command
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.vlm_conditioning.commands import CommandConditioningAdapter
from halo.robotics.schema import PolicyDecision, RobotTrajectory


def _uncapped_decisions(trajectory: RobotTrajectory) -> Iterator[PolicyDecision]:
    """Yield completed decisions and the command that achieved task success before its cap."""
    provenance = trajectory.provenance or {}
    executor = (provenance.get("embodiment_adapter") or {}).get("tool_executor") or {}
    cap = executor.get("max_command_steps")
    if (
        trajectory.source != "policy_rollout"
        or not trajectory.success
        or trajectory.action_spec != LIBERO_ACTION_SPEC
        or type(cap) is not int
        or cap <= 0
    ):
        raise ValueError(f"{trajectory.trajectory_id}: expected a successful LIBERO tool-executor rollout")
    decisions = trajectory.decisions
    outcomes = provenance.get("step_controller_outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != len(decisions):
        raise ValueError(f"{trajectory.trajectory_id}: expected one executor outcome per teacher decision")
    for decision, record in zip(decisions, outcomes, strict=True):
        where = f"{trajectory.trajectory_id} decision {decision.decision_index}"
        if (
            not isinstance(record, dict)
            or record.get("decision_index") != decision.decision_index
            or "outcome" not in record
        ):
            raise ValueError(f"{where}: missing or out-of-order executor outcome")
        outcome = record["outcome"]
        start, steps = decision.step_index, decision.executed_steps
        if (
            not 0 < steps <= cap
            or outcome not in ("completed", "step_cap", None)
            or (outcome == "step_cap" and steps != cap)
            or (outcome is None and start + steps != len(trajectory.transitions))
        ):
            raise ValueError(f"{where}: unexpected executor outcome {outcome!r} for a successful teacher episode")
        if outcome == "completed" or (outcome is None and steps < cap):
            yield decision


def _episode_rows(
    trajectory: RobotTrajectory,
    store: TrajectoryStore,
    adapter: CommandConditioningAdapter,
    chunk_len: int,
    stride: int,
) -> list[dict[str, Any]]:
    rows = []
    transitions = trajectory.transitions
    for decision in _uncapped_decisions(trajectory):
        start, steps = decision.step_index, decision.executed_steps
        span = decision.output.token_ids
        command = find_tool_command(adapter.processor, span or (), TOOL_CALL_SYNTAXES[adapter.model_type])
        if (
            command is None
            or adapter.processor.tokenizer.decode(list(span), skip_special_tokens=False) != decision.output.text
            or len(span) > adapter.max_span_tokens
        ):
            raise ValueError(
                f"{trajectory.trajectory_id} decision {decision.decision_index}: "
                "the training processor cannot read the recorded command span; "
                "use the teacher's processor and span bound"
            )
        previous_gripper = (
            transitions[start - 1].executed_action[LIBERO_GRIPPER_INDEX] if start else LIBERO_SETTLED_GRIPPER_COMMAND
        )
        phase = resolve_primitive_phase(command, previous_gripper)
        segment = transitions[start : start + steps]
        actions = np.asarray([t.executed_action for t in segment], dtype=np.float64)
        windows = []
        for offset in range(0, steps, stride):
            observation = segment[offset].observation
            windows.append(
                ActionWindow.from_actions(
                    trajectory.trajectory_id,
                    start + offset,
                    DecisionContext(observation.instruction, (observation,)),
                    actions[offset : offset + chunk_len],
                    chunk_len,
                )
            )
        labeled = build_libero_window_rows(store.images, windows)
        for row, window in zip(labeled, windows, strict=True):
            row.update(
                span_ids=list(span),
                span_sampled=False,
                phase=phase,
                command_state=labeled[0]["state"],
                command_steps=window.step_index - start,
            )
        rows.extend(labeled)
    return rows


def build_teacher_rows(
    store: TrajectoryStore, manifest: Path, adapter: CommandConditioningAdapter, *, chunk_len: int, stride: int
) -> list[dict[str, Any]]:
    """Build FM-only rows from successful teacher decisions. Mask chunk targets at each decision boundary."""
    if read_manifest(manifest).metadata.get("split") != "train":
        raise ValueError(f"{manifest}: teacher_manifest must name the teacher's train split")
    rows = [
        row
        for trajectory in read_split(store, manifest)
        for row in _episode_rows(trajectory, store, adapter, chunk_len, stride)
    ]
    if not rows:
        raise ValueError(f"{manifest}: no uncapped teacher actions from successful episodes are available for FM-SFT")
    return rows
