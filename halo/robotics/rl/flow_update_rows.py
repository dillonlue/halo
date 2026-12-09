"""Recorded Flow-SDE decisions as policy-update rows: the input the policy acted on, rebuilt and checked against its
recorded digest, the denoising path it sampled with the behavior log-density of each transition, read back from the
trajectory store, and the fingerprints of the schedule and files it sampled with; and the value-only row of the
observation a rollout stopped on."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from halo.robotics.artifacts import TensorStore
from halo.robotics.policies.distributions.flow_sde import FlowSdeTrace
from halo.robotics.policies.policy_base import RobotPolicyBase
from halo.robotics.rl.gem4_update_rows import UPDATE_TARGETS
from halo.robotics.rl.recorded_likelihoods import prepare_after_last_step, prepare_recorded
from halo.robotics.schema import FlowSdeTraceRecord, RobotTrajectory


def read_flow_trace(record: FlowSdeTraceRecord, tensors: TensorStore) -> FlowSdeTrace:
    """The one-row trace ``record`` stores, each tensor read from ``tensors`` and re-hashed against its reference;
    raises when a file changed or the tensors do not form a trace."""

    def read(ref):
        return torch.tensor(tensors.get(ref))

    return FlowSdeTrace(
        states=read(record.states)[None],
        times=read(record.times),
        diffusion=read(record.diffusion),
        log_densities=None if record.log_densities is None else read(record.log_densities)[None],
        schedule_fingerprint=record.schedule_fingerprint,
    )


def flow_update_rows(
    trajectory: RobotTrajectory, tensors: TensorStore, policy: RobotPolicyBase, *, policy_version: int
) -> list[dict[str, Any]]:
    """One row per decision of a Flow-SDE rollout: the decision's prepared payload; its recorded path
    ``flow_states [K + 1, chunk, width]`` with ``flow_times [K + 1]`` and ``flow_diffusion [K]``; the behavior
    log-density of each transition, ``rollout_log_probs [K]``; ``schedule_fingerprint`` and ``policy_fingerprints``;
    and, for GAE, the ``executed_steps`` of its chunk and ``decisions_to_end``, the decisions after it. A chunk cut
    short still counts every transition: its executed actions came out of the whole path. Raises on a decision another
    policy version sampled, one that recorded no stochastic flow path, and one whose rebuilt input differs from what the
    policy saw."""
    rows = []
    for decision in trajectory.decisions:
        output = decision.output
        where = f"{trajectory.trajectory_id} decision {decision.decision_index}"
        if output.policy_version != policy_version:
            raise ValueError(
                f"{where} was sampled by policy version {output.policy_version}, not {policy_version}: a synchronous "
                "round trains only on its own rollouts"
            )
        if output.trace_kind != "flow_sde":
            raise ValueError(
                f"{where} recorded a {output.trace_kind} trace, not a flow_sde one: collect flow rollouts under a "
                "FlowSdeSchedule of a kind other than 'zero'"
            )
        trace = read_flow_trace(output.flow_trace, tensors)
        rows.append(
            {
                **prepare_recorded(policy, trajectory, decision).payload,
                "flow_states": trace.states[0],
                "flow_times": trace.times,
                "flow_diffusion": trace.diffusion,
                "rollout_log_probs": trace.log_densities[0],
                "schedule_fingerprint": trace.schedule_fingerprint,
                "policy_fingerprints": output.fingerprints,
                "executed_steps": decision.executed_steps,
                "decisions_to_end": len(trajectory.decisions) - 1 - decision.decision_index,
            }
        )
    return rows


def flow_bootstrap_row(trajectory: RobotTrajectory, policy: RobotPolicyBase) -> dict[str, Any]:
    """The policy's input at the observation the rollout stopped on, after its last executed step: a value-only row the
    critic values that state from, holding no path and taking no ratio."""
    return dict(prepare_after_last_step(policy, trajectory).payload)


@dataclass(frozen=True)
class FlowUpdateCollator:
    """Stacks flow update rows into what :func:`~halo.robotics.rl.flow_evaluation.evaluate_flow_rows` reads: the
    policy's ``observations``, which ``build_observations`` makes from the rows' payloads; the recorded
    ``flow_states``, ``flow_times``, ``flow_diffusion`` and ``rollout_log_probs``; the rows' ``schedule_fingerprints``
    and ``policy_fingerprints``; ``decision_mask``; the targets the trainer attached; and the frozen reference's
    ``reference_means`` when the rows carry them. ``decisions_per_batch`` pads
    a shorter batch with copies of its last row that ``decision_mask`` marks False, so every batch has one shape and
    padding counts for nothing. A batch of :func:`flow_bootstrap_row` rows collates to its ``observations`` and
    ``decision_mask`` alone; a batch mixing them with decision rows raises."""

    build_observations: Callable[[list[dict[str, Any]]], Mapping[str, torch.Tensor]]
    decisions_per_batch: int | None = None

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        real = len(rows)
        if self.decisions_per_batch is not None:
            if real > self.decisions_per_batch:
                raise ValueError(
                    f"FlowUpdateCollator got {real} rows, over its decisions_per_batch of {self.decisions_per_batch}"
                )
            rows = rows + [rows[-1]] * (self.decisions_per_batch - real)
        sampled = {"flow_states" in row for row in rows}
        if len(sampled) > 1:
            raise ValueError(
                "FlowUpdateCollator got decision rows and value-only rows in one batch; collate each apart"
            )
        if sampled == {False}:
            return {
                "observations": dict(self.build_observations(rows)),
                "decision_mask": torch.arange(len(rows)) < real,
            }
        batch = {
            "observations": dict(self.build_observations(rows)),
            **{
                name: torch.stack([row[name] for row in rows])
                for name in ("flow_states", "flow_times", "flow_diffusion", "rollout_log_probs")
            },
            "schedule_fingerprints": [row["schedule_fingerprint"] for row in rows],
            "policy_fingerprints": [row["policy_fingerprints"] for row in rows],
            "decision_mask": torch.arange(len(rows)) < real,
        }
        for target in UPDATE_TARGETS:
            if target in rows[0]:
                batch[target] = torch.tensor([row[target] for row in rows], dtype=torch.float32)
        if "reference_means" in rows[0]:
            batch["reference_means"] = torch.stack([row["reference_means"] for row in rows])
        return batch
