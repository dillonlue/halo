"""Recorded Flow-SDE decisions scored under the policy being trained, one likelihood unit per denoising transition:
each decision's observation encoded once, the velocity run once per step on the recorded states, and each recorded
transition's density taken in fp32 outside the policy's forward. A path is never sampled anew, and a decision sampled
under another schedule or with other files than the policy loaded is refused."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import fields
from typing import Any

import torch
from torch import nn

from halo.robotics.policies.distributions.flow_sde import FlowSdeTrace, rescore_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.rl.policy_evaluation import PolicyEvaluation
from halo.robotics.schema import PolicyFingerprints

# The keywords a flow policy's forward receives the noisy chunk and its times by; both must reach it in fp32.
VELOCITY_INPUTS = ("noisy_actions", "timesteps")


def _verify_sampled_with(
    batch: Mapping[str, Any], schedule: FlowSdeSchedule, fingerprints: PolicyFingerprints
) -> None:
    """Raises unless every row was sampled under ``schedule``, by the files ``fingerprints`` names, on one time grid."""
    recorded = zip(batch["schedule_fingerprints"], batch["policy_fingerprints"], strict=True)
    for row, (schedule_fingerprint, files) in enumerate(recorded):
        if schedule_fingerprint != schedule.fingerprint:
            raise ValueError(
                f"evaluate_flow_rows: row {row} was sampled under schedule {schedule_fingerprint[:12]}, not "
                f"{schedule.fingerprint[:12]} ({schedule.to_json_dict()}); score it under the schedule it recorded"
            )
        differing = [
            spec.name
            for spec in fields(PolicyFingerprints)
            if getattr(files, spec.name) != getattr(fingerprints, spec.name)
        ]
        if differing:
            raise ValueError(
                f"evaluate_flow_rows: row {row} was sampled with another {' and '.join(differing)} than the policy "
                "being trained loaded; load the checkpoint, processor and normalization statistics its rollouts were "
                "collected with"
            )
    for name in ("flow_times", "flow_diffusion"):
        grid = batch[name]
        if not bool((grid == grid[:1]).all()):
            raise ValueError(f"evaluate_flow_rows: the rows record different {name}; one schedule samples one grid")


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
                f"evaluate_flow_rows: {type(module).__name__}'s forward received the velocity inputs as {received}; "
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
            f"evaluate_flow_rows: {type(policy).__name__}.{method} ran {len(calls) - before} forwards of the module, "
            "not one: run it as a single call of the module itself, self(...), so FSDP2's hooks unshard the "
            "parameters it reads"
        )
    return calls[-1]


def evaluate_flow_rows(
    policy: nn.Module,
    batch: Mapping[str, Any],
    *,
    schedule: FlowSdeSchedule,
    fingerprints: PolicyFingerprints,
    with_values: bool = False,
) -> PolicyEvaluation:
    """The recorded transitions of a :class:`FlowUpdateCollator` batch scored under ``policy``, one unit of one term
    per transition: ``log_probs [N, K, 1]`` carrying the policy's gradient, the rows' ``rollout_log_probs`` as the
    behavior log-densities, every transition of a real decision counted and every padding decision masked, and under
    ``with_values`` the critic's value of each pre-action state. ``fingerprints`` names the files the policy being
    trained was loaded from.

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
    _verify_sampled_with(batch, schedule, fingerprints)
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
                    f"evaluate_flow_rows: {type(policy).__name__}.velocity passed the module {received}: pass "
                    f"{' and '.join(VELOCITY_INPUTS)} to its call by keyword, so their dtype at the forward is checked"
                )
            return predicted

        log_probs = rescore_flow_trace(velocity, trace, schedule)[..., None]
    return PolicyEvaluation(
        log_probs=log_probs,
        behavior_log_probs=batch["rollout_log_probs"][..., None],
        term_mask=batch["decision_mask"][:, None, None].expand_as(log_probs),
        decision_mask=batch["decision_mask"],
        values=values,
    )
