"""Recorded Flow-SDE decisions scored under the policy being trained, one likelihood unit per denoising transition or
one per path: each decision's observation encoded once, the velocity run once per step on the recorded states, and each
recorded transition's density taken in fp32 outside the policy's forward, with its closed-form KL to a frozen
reference's transition at the same state. A path is never sampled anew, and a decision sampled under another schedule
or with other files than the policy loaded is refused."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import nn

from halo.robotics.policies.distributions.flow_sde import (
    FlowSdeTrace,
    RescoredTrace,
    rescore_flow_trace,
    transition_kl,
)
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.rl.policy_evaluation import PolicyEvaluation, PolicyEvaluatorBase
from halo.robotics.schema import PolicyFingerprints

# The keywords a flow policy's forward receives the noisy chunk and its times by; both must reach it in fp32.
VELOCITY_INPUTS = ("noisy_actions", "timesteps")


@dataclass(frozen=True, eq=False)
class RescoredPaths:
    """A batch's recorded paths under the policy being trained: the ``conditioning`` its one encode gave, which every
    velocity call read, its ``transitions`` rescored, and the critic's fp32 ``values [N]``, or None."""

    conditioning: Any
    transitions: RescoredTrace
    values: torch.Tensor | None


def verify_sampled_with(batch: Mapping[str, Any], schedule: FlowSdeSchedule, fingerprints: PolicyFingerprints) -> None:
    """Raises unless every row of a batch holding ``schedule_fingerprints``, ``policy_fingerprints``, ``flow_times``
    and ``flow_diffusion`` was sampled under ``schedule``, by the files ``fingerprints`` names, on one time grid."""
    recorded = zip(batch["schedule_fingerprints"], batch["policy_fingerprints"], strict=True)
    for row, (schedule_fingerprint, files) in enumerate(recorded):
        if schedule_fingerprint != schedule.fingerprint:
            raise ValueError(
                f"row {row} was sampled under schedule {schedule_fingerprint[:12]}, not "
                f"{schedule.fingerprint[:12]} ({schedule.to_json_dict()}); score it under the schedule it recorded"
            )
        differing = [
            spec.name
            for spec in fields(PolicyFingerprints)
            if getattr(files, spec.name) != getattr(fingerprints, spec.name)
        ]
        if differing:
            raise ValueError(
                f"row {row} was sampled with another {' and '.join(differing)} than the policy "
                "being trained loaded; load the checkpoint, processor and normalization statistics its rollouts were "
                "collected with"
            )
    for name in ("flow_times", "flow_diffusion"):
        grid = batch[name]
        if not bool((grid == grid[:1]).all()):
            raise ValueError(f"the rows record different {name}; one schedule samples one grid")


@contextmanager
def _watched_forwards(policy: nn.Module) -> Iterator[list[dict[str, torch.dtype | None]]]:
    """Yields a list that gains an entry per call of ``policy`` while open: the dtype its forward receives each of
    :data:`VELOCITY_INPUTS` in, None when not passed by keyword. The hook reads them after FSDP2's input cast, whose
    hook FSDP2 prepends, and raises before the forward runs when either arrives in another dtype than fp32."""
    calls = []

    def record(module, _args, kwargs):
        received = {
            name: value.dtype if isinstance(value := kwargs.get(name), torch.Tensor) else None
            for name in VELOCITY_INPUTS
        }
        if any(dtype not in (None, torch.float32) for dtype in received.values()):
            raise ValueError(
                f"rescore_recorded_paths: {type(module).__name__}'s forward received the velocity inputs as {received}; "
                "Flow-SDE densities need both in fp32 (bf16 rounds τ=0.7 to 0.6992). Turn off the wrap's "
                "forward-input cast, MixedPrecisionPolicy.cast_forward_inputs, which Halo's FSDP2 wrap sets unless "
                "a layer class declares FP32_INTERLAYER_RESIDUAL_ATTR"
            )
        calls.append(received)

    handle = policy.register_forward_pre_hook(record, with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()


def _require_one_forward(
    calls: list[dict[str, torch.dtype | None]], before: int, policy: nn.Module, method: str
) -> dict[str, torch.dtype | None]:
    """The one forward ``method`` ran since ``calls`` held ``before`` entries; raises when it ran none or several."""
    if len(calls) != before + 1:
        raise ValueError(
            f"rescore_recorded_paths: {type(policy).__name__}.{method} ran {len(calls) - before} forwards of the module, "
            "not one: run it as a single call of the module itself, self(...), so FSDP2's hooks unshard the "
            "parameters it reads"
        )
    return calls[-1]


def _critic_values(policy: nn.Module, observations: Mapping[str, Any]) -> torch.Tensor:
    """The critic's fp32 ``[N]`` value of each observation's state, encoded and valued as one watched call each."""
    with _watched_forwards(policy) as calls:
        conditioning = policy.encode_observation(observations)
        _require_one_forward(calls, 0, policy, "encode_observation")
        values = policy.state_values(conditioning)
        _require_one_forward(calls, 1, policy, "state_values")
    return values


def rescore_recorded_paths(
    policy: nn.Module, batch: Mapping[str, Any], schedule: FlowSdeSchedule, *, with_values: bool = False
) -> RescoredPaths:
    """The recorded paths of a batch holding the policy's ``observations``, ``flow_states [N, K + 1, *latent]``, their
    ``flow_times`` and ``flow_diffusion`` and the ``rollout_log_probs [N, K]``, under ``policy``: each observation
    encoded once, the critic valuing it under ``with_values``, and the velocity run once per step on the recorded
    states, each method a single watched call of the module. Raises when a method runs other than one forward, and when
    the velocity's forward receives either input in another dtype than fp32 or not by keyword."""
    trace = FlowSdeTrace(
        states=batch["flow_states"],
        times=batch["flow_times"][0],
        diffusion=batch["flow_diffusion"][0],
        log_densities=batch["rollout_log_probs"],
        schedule_fingerprint=schedule.fingerprint,
    )
    with _watched_forwards(policy) as calls:
        conditioning = policy.encode_observation(batch["observations"])
        _require_one_forward(calls, 0, policy, "encode_observation")
        values = None
        if with_values:
            values = policy.state_values(conditioning)
            _require_one_forward(calls, 1, policy, "state_values")

        def velocity(noisy_actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
            before = len(calls)
            predicted = policy.velocity(noisy_actions, timesteps, conditioning)
            received = _require_one_forward(calls, before, policy, "velocity")
            if None in received.values():
                raise ValueError(
                    f"rescore_recorded_paths: {type(policy).__name__}.velocity passed the module {received}: pass "
                    f"{' and '.join(VELOCITY_INPUTS)} to its call by keyword, so their dtype at the forward is checked"
                )
            return predicted

        return RescoredPaths(conditioning, rescore_flow_trace(velocity, trace, schedule), values)


def _path_units(terms: torch.Tensor | None) -> torch.Tensor | None:
    """``[N, K, 1]`` transition terms as one ``[N, 1, K]`` unit per path."""
    return None if terms is None else terms.reshape(terms.shape[0], 1, -1)


def _grouped(terms: torch.Tensor | None, level: str) -> torch.Tensor | None:
    """``[N, K, 1]`` transition terms grouped into ``level`` units; raises on a level no flow policy scores."""
    if level == "transition":
        return terms
    if level == "path":
        return _path_units(terms)
    raise ValueError(f"a Flow-SDE decision groups its transitions per transition or per path, not per {level!r}")


def _flow_term_mask(batch: Mapping[str, Any], level: str) -> torch.Tensor:
    """The terms a :class:`FlowUpdateCollator` batch's evaluation counts at ``level``: every transition of a real
    decision, none of a padding one, ``[N, K, 1]`` or ``[N, 1, K]``."""
    steps = batch["flow_diffusion"].shape[1]
    return _grouped(batch["decision_mask"][:, None, None].expand(-1, steps, 1), level)


def evaluate_flow_rows(
    policy: nn.Module,
    batch: Mapping[str, Any],
    *,
    schedule: FlowSdeSchedule,
    fingerprints: PolicyFingerprints,
    with_values: bool = False,
    level: str = "transition",
) -> PolicyEvaluation:
    """The recorded transitions of a :class:`FlowUpdateCollator` batch scored under ``policy``: at ``transition``
    level one unit of one term per transition, ``log_probs [N, K, 1]``, and at ``path`` level one unit of K terms per
    decision, ``[N, 1, K]``, carrying the policy's gradient. The rows' ``rollout_log_probs`` are the behavior
    log-densities, every transition of a real decision counts and every padding decision is masked, and under
    ``with_values`` the critic values each pre-action state. A batch holding the trainer's ``old_log_probs [N, K]``
    gives them as the trainer's scores, and one holding a frozen reference's ``reference_means [N, K, *latent]`` gives
    each transition's closed-form KL to it, ``|m - m_ref|^2 / (2 g_k^2 Δ)``. ``fingerprints`` names the files the policy
    being trained was loaded from.

    ``policy`` is the module a wrap such as FSDP2 shards in place: a
    :class:`~halo.robotics.policies.flow_policy.FlowPolicy`, with ``state_values`` beside it under ``with_values``,
    that runs each of these methods as exactly one call of itself, so the wrap's hooks unshard what it reads:
    ``encode_observation(observations)``, once per batch, returns the conditioning; ``state_values(conditioning)``
    returns fp32 ``[N]``; ``velocity(noisy_actions, timesteps, conditioning)``, once per step, passes the fp32
    ``noisy_actions [N, *latent]`` and ``timesteps [N]`` to that call by keyword and leaves the conditioning
    unchanged. The values are taken before any velocity call, so they never see a sampled action. Raises when a method
    runs other than one forward, when the velocity's forward receives either input in another dtype than fp32 or not by
    keyword, and on a row sampled under another schedule, on another grid or with another checkpoint, processor or
    normalization than ``fingerprints`` names."""
    verify_sampled_with(batch, schedule, fingerprints)
    rescored = rescore_recorded_paths(policy, batch, schedule, with_values=with_values)
    transitions = rescored.transitions
    log_probs = transitions.log_densities[..., None]
    old = batch.get("old_log_probs")
    reference_kl = None
    if "reference_means" in batch:
        reference = batch["reference_means"].float()
        reference_kl = torch.stack(
            [transition_kl(transitions.means[:, k], reference[:, k], std) for k, std in enumerate(transitions.stds)],
            dim=1,
        )[..., None]
    return PolicyEvaluation(
        log_probs=_grouped(log_probs, level),
        behavior_log_probs=_grouped(batch["rollout_log_probs"][..., None], level),
        term_mask=_flow_term_mask(batch, level),
        decision_mask=batch["decision_mask"],
        old_log_probs=_grouped(None if old is None else old.float()[..., None], level),
        values=rescored.values,
        reference_kl=_grouped(reference_kl, level),
    )


class FlowSdeEvaluator(PolicyEvaluatorBase):
    """:func:`evaluate_flow_rows` over :class:`~halo.robotics.rl.flow_update_rows.FlowUpdateCollator` batches of
    decisions sampled under ``schedule`` by the files ``fingerprints`` names. A ``transition`` unit is one denoising
    transition and a ``path`` unit a decision's whole path, the sum of its transitions' terms."""

    LOGPROB_LEVELS = ("transition", "path")
    TERM = "transition"
    FROZEN_FIELDS = ("old_log_probs",)
    # GEM-4's Gaussian exploration and action-dimension settings.
    UNREAD_SETTINGS = ("action_std", "action_std_trainable", "action_std_bounds", "mask_constant_action_dims")

    def __init__(self, schedule: FlowSdeSchedule, fingerprints: PolicyFingerprints):
        self.schedule = schedule
        self.fingerprints = fingerprints

    def evaluate(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> PolicyEvaluation:
        return evaluate_flow_rows(
            model,
            batch,
            schedule=self.schedule,
            fingerprints=self.fingerprints,
            with_values=with_values,
            level=level,
        )

    def score_before_update(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> tuple[PolicyEvaluation, list[dict[str, Any]]]:
        """Also freezes each decision's per-transition ``old_log_probs [K]``."""
        evaluation = self.evaluate(model, batch, level=level, with_values=with_values)
        scored = evaluation.log_probs.detach().reshape(len(evaluation.decision_mask), -1).cpu()
        return evaluation, [{"old_log_probs": log_probs.tolist()} for log_probs in scored]

    def state_values(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        """From the conditioning alone, as :func:`evaluate_flow_rows` values a decision's pre-action state: a batch of
        :func:`~halo.robotics.rl.flow_update_rows.flow_bootstrap_row` rows values the observation each rollout stopped
        on."""
        return _critic_values(model, batch["observations"])

    def term_mask(self, batch: Mapping[str, Any], level: str) -> torch.Tensor:
        return _flow_term_mask(batch, level)

    def decision_mask(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return batch["decision_mask"]

    def row_units(self, row: Mapping[str, Any], level: str) -> int:
        return _grouped(torch.ones(1, len(row["flow_diffusion"]), 1), level).shape[1]

    def reference_means(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        """The fp32 ``[N, K, *latent]`` mean of each recorded transition under the frozen reference ``model`` at the
        recorded states, its methods called and checked as the policy's are; its files are not the rows'. The
        reference computes in its own dtype, unwrapped: the trainer holds it to the policy's compute dtype."""
        with torch.no_grad():
            return rescore_recorded_paths(model, batch, self.schedule).transitions.means

    def snapshot_settings(self) -> dict[str, Any]:
        return {"schedule": self.schedule.fingerprint}
