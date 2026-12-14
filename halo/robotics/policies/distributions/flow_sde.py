"""The Flow-SDE action distribution: the reverse-time Gaussian transition a flow policy's velocity defines, its
log-densities and KL, sampling a recorded denoising trace, and rescoring that trace under an updated velocity."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.distributions.row_draws import RowGenerators, draw_normal

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def flow_interpolation(
    actions: torch.Tensor, noise: torch.Tensor, tau: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The point ``x_τ = (1-τ)·actions + τ·noise`` of each row's path and its velocity target ``noise - actions``;
    ``tau`` holds one time per row."""
    if noise.shape != actions.shape or tau.shape != actions.shape[:1]:
        raise ValueError(
            f"flow_interpolation needs noise shaped like actions {tuple(actions.shape)} and one tau per row, got "
            f"noise {tuple(noise.shape)} and tau {tuple(tau.shape)}"
        )
    tau = tau.reshape(-1, *(1,) * (actions.dim() - 1))
    return (1.0 - tau) * actions + tau * noise, noise - actions


def score_from_velocity(x: torch.Tensor, velocity: torch.Tensor, tau: float) -> torch.Tensor:
    """``-(x + (1-τ)·v)/τ``, the score of ``x_τ`` that the velocity implies; raises at τ <= 0, where it is undefined."""
    if not tau > 0:
        raise ValueError(f"score_from_velocity needs tau > 0, got {tau}: the score diverges at the action end")
    return -(x + (1.0 - tau) * velocity) / tau


def transition_moments(
    x: torch.Tensor, velocity: torch.Tensor, tau: float, step_size: float, diffusion: float
) -> tuple[torch.Tensor, float]:
    """The fp32 mean ``x - Δ[v - (g²/2)·s]`` and std ``g·√Δ`` of the step from τ to τ - Δ. At g = 0 the mean is the Euler
    step ``x - Δ·v`` and the std 0.0, which has no density. Raises on τ <= 0, Δ <= 0 or a negative or non-finite g."""
    if not tau > 0 or not step_size > 0 or not (math.isfinite(diffusion) and diffusion >= 0):
        raise ValueError(
            f"transition_moments needs tau > 0, step_size > 0 and a finite diffusion >= 0, got tau={tau}, "
            f"step_size={step_size}, diffusion={diffusion}"
        )
    if velocity.shape != x.shape:
        raise ValueError(f"velocity {tuple(velocity.shape)} must be shaped like the state {tuple(x.shape)}")
    x, velocity = x.float(), velocity.float()
    if diffusion == 0:
        return x - step_size * velocity, 0.0
    score = score_from_velocity(x, velocity, tau)
    return x - step_size * (velocity - 0.5 * diffusion**2 * score), diffusion * math.sqrt(step_size)


def _validate_std(std: float) -> None:
    """Raises unless ``std`` is finite and positive; a zero-variance transition has no Gaussian density."""
    if not (math.isfinite(std) and std > 0):
        raise ValueError(
            f"a transition density needs a finite std > 0, got {std}: a deterministic (g = 0) step has no density"
        )


def _row_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """fp32 ``a - b``; raises unless both share one shape with a leading batch dim, so nothing broadcasts."""
    if a.shape != b.shape or a.dim() < 1:
        raise ValueError(
            f"expected two equal shapes with a leading batch dim, got {tuple(a.shape)} and {tuple(b.shape)}"
        )
    return a.float() - b.float()


def _row_sum(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(values.shape[0], -1).sum(dim=-1)


def transition_log_density(next_x: torch.Tensor, mean: torch.Tensor, std: float) -> torch.Tensor:
    """``log N(next_x; mean, std²I)`` per row in fp32, summed over every coordinate. Raises on std <= 0, and on a std
    under fp32's resolution at ``mean``, ``eps·max(1, max|mean|)``, where a sampled state rounds to its mean."""
    _validate_std(std)
    difference = _row_difference(next_x, mean)
    resolution = torch.finfo(torch.float32).eps * max(1.0, mean.detach().abs().max().item())
    if std < resolution:
        raise ValueError(
            f"transition std {std:.3g} is under the fp32 resolution {resolution:.3g} of the states it perturbs, so a "
            "sampled state would equal its mean and record the peak density: raise the schedule's scale"
        )
    z = difference / std
    return _row_sum(-0.5 * z.square() - (math.log(std) + 0.5 * math.log(2.0 * math.pi)))


def transition_kl(mean: torch.Tensor, reference_mean: torch.Tensor, std: float) -> torch.Tensor:
    """``KL(N(mean, std²I) || N(reference_mean, std²I)) = |mean - reference_mean|²/(2·std²)`` per row in fp32. Both
    kernels share their std, so the KL is symmetric. Raises on std <= 0."""
    _validate_std(std)
    return _row_sum(0.5 * (_row_difference(mean, reference_mean) / std).square())


def _validate_step_log_densities(*step_log_densities: torch.Tensor) -> None:
    """Raises unless every argument is ``[B, K]`` and all share one shape, so no subtraction broadcasts."""
    shapes = {tuple(values.shape) for values in step_log_densities}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"per-step log-densities must all be [B, K] of one shape, got {sorted(shapes)}")


def path_log_density(step_log_densities: torch.Tensor) -> torch.Tensor:
    """``Σ_k ℓ_k`` per row, the log-density of the recorded denoising path given its initial noise: ``[B, K] -> [B]``.
    The initial N(0, I) term is left out; it cancels from any ratio of two policies that share it."""
    _validate_step_log_densities(step_log_densities)
    return step_log_densities.sum(dim=1)


def transition_log_ratios(log_densities: torch.Tensor, old_log_densities: torch.Tensor) -> torch.Tensor:
    """``ℓ_θ,k - ℓ_old,k`` per row and step, ``[B, K]``: the log of each transition's importance ratio."""
    _validate_step_log_densities(log_densities, old_log_densities)
    return log_densities - old_log_densities


def path_log_ratio(log_densities: torch.Tensor, old_log_densities: torch.Tensor) -> torch.Tensor:
    """``Σ_k (ℓ_θ,k - ℓ_old,k)`` per row, ``[B]``: the log of the recorded path's importance ratio."""
    return transition_log_ratios(log_densities, old_log_densities).sum(dim=1)


@dataclass(frozen=True, eq=False)
class FlowSdeTrace:
    """One sampled denoising path per row, detached: ``states [B, K+1, *latent]`` fp32 from the initial noise
    (``states[:, 0]``) to the action (``states[:, K]``), ``times [K+1]`` and ``diffusion [K]`` (g_k) fp32,
    ``log_densities [B, K]`` fp32 of each transition as sampled (None under the ``zero`` schedule), and the schedule's
    fingerprint."""

    states: torch.Tensor
    times: torch.Tensor
    diffusion: torch.Tensor
    log_densities: torch.Tensor | None
    schedule_fingerprint: str

    def __post_init__(self):
        tensors = {"states": self.states, "times": self.times, "diffusion": self.diffusion}
        if self.log_densities is not None:
            tensors["log_densities"] = self.log_densities
        for name, tensor in tensors.items():
            if tensor.dtype != torch.float32 or tensor.requires_grad:
                raise ValueError(
                    f"FlowSdeTrace {name} must be detached fp32, got {tensor.dtype} with "
                    f"requires_grad={tensor.requires_grad}"
                )
        steps = self.diffusion.shape[0] if self.diffusion.dim() == 1 else 0
        if steps < 1 or self.times.shape != (steps + 1,) or self.states.dim() < 2 or self.states.shape[1] != steps + 1:
            raise ValueError(
                f"FlowSdeTrace needs diffusion [K], times [K+1] and states [B, K+1, ...] with K >= 1, got "
                f"{tuple(self.diffusion.shape)}, {tuple(self.times.shape)} and {tuple(self.states.shape)}"
            )
        stochastic = bool(self.diffusion.any())
        if stochastic != (self.log_densities is not None):
            raise ValueError("FlowSdeTrace holds log_densities exactly when its diffusion is nonzero")
        if stochastic and self.log_densities.shape != (self.states.shape[0], steps):
            raise ValueError(
                f"FlowSdeTrace log_densities must be [B, K] = {(self.states.shape[0], steps)}, got "
                f"{tuple(self.log_densities.shape)}"
            )
        if not self.schedule_fingerprint:
            raise ValueError("FlowSdeTrace needs the fingerprint of the schedule that sampled it")


def grid_tensors(schedule: FlowSdeSchedule) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``times [K+1]`` (each step's start, then the action end, 0) and ``diffusion [K]``, as a trace records them."""
    return (
        torch.tensor((*schedule.start_times, 0.0), dtype=torch.float32),
        torch.tensor(schedule.diffusion_scales, dtype=torch.float32),
    )


def _step_velocity(velocity_fn: VelocityFn, x: torch.Tensor, tau: float) -> torch.Tensor:
    """``velocity_fn`` at a copy of state ``x``, so a velocity that writes into its input changes no recorded state,
    and at time τ, given as fp32 ``[B]`` as SmolVLA's sampler passes it."""
    return velocity_fn(
        x.clone(memory_format=torch.contiguous_format),
        torch.full((x.shape[0],), tau, dtype=torch.float32, device=x.device),
    )


def sample_flow_trace(
    velocity_fn: VelocityFn,
    schedule: FlowSdeSchedule,
    initial_noise: torch.Tensor,
    generator: RowGenerators = None,
) -> FlowSdeTrace:
    """Denoises ``initial_noise [B, *latent]`` through every step of ``schedule`` without gradient and returns the
    trace. ``velocity_fn(x [B, *latent], tau [B])`` is the only model coupling; ``generator`` draws the transition
    noise, one generator across the batch or one per row (:func:`draw_normal`). Every step of a nonzero schedule is
    stochastic and records its log-density."""
    stochastic = schedule.kind != "zero"
    x = initial_noise.detach().float()
    states, log_densities = [x], []
    with torch.no_grad():
        for tau, diffusion in zip(schedule.start_times, schedule.diffusion_scales, strict=True):
            mean, std = transition_moments(x, _step_velocity(velocity_fn, x, tau), tau, schedule.step_size, diffusion)
            if stochastic:
                x = mean + std * draw_normal(mean.shape, generator, device=mean.device)
                log_densities.append(transition_log_density(x, mean, std))
            else:
                x = mean
            states.append(x)
    grid_times, grid_diffusion = grid_tensors(schedule)
    return FlowSdeTrace(
        states=torch.stack(states, dim=1),
        times=grid_times,
        diffusion=grid_diffusion,
        log_densities=torch.stack(log_densities, dim=1) if stochastic else None,
        schedule_fingerprint=schedule.fingerprint,
    )


def _verify_trace_schedule(trace: FlowSdeTrace, schedule: FlowSdeSchedule) -> None:
    """Raises when ``trace`` was not sampled under ``schedule``."""
    grid_times, grid_diffusion = grid_tensors(schedule)
    if (
        trace.schedule_fingerprint != schedule.fingerprint
        or not torch.equal(trace.times.cpu(), grid_times)
        or not torch.equal(trace.diffusion.cpu(), grid_diffusion)
    ):
        raise ValueError(
            f"the trace was sampled under schedule {trace.schedule_fingerprint[:12]}, not {schedule.fingerprint[:12]} "
            f"({schedule.to_json_dict()}): rescore it under the schedule it recorded"
        )


@dataclass(frozen=True, eq=False)
class RescoredTrace:
    """A recorded trace under a velocity: each transition's fp32 ``log_densities [B, K]`` of the recorded next state,
    and the fp32 ``means [B, K, *latent]`` and ``stds`` (one per step, ``g_k·√Δ``) of the Gaussian it was taken
    under; the tensors carry the velocity's gradient."""

    log_densities: torch.Tensor
    means: torch.Tensor
    stds: tuple[float, ...]


def rescore_flow_trace(velocity_fn: VelocityFn, trace: FlowSdeTrace, schedule: FlowSdeSchedule) -> RescoredTrace:
    """The recorded transitions ``states[:, k] -> states[:, k+1]`` under ``velocity_fn``, never resampled; the gradient
    reaches the velocity and nothing else. Raises for a ``zero`` schedule, which has no density, and for a trace
    another schedule sampled."""
    if schedule.kind == "zero":
        raise ValueError("rescore_flow_trace: the 'zero' schedule is deterministic and has no transition density")
    _verify_trace_schedule(trace, schedule)
    log_densities, means, stds = [], [], []
    for step, (tau, diffusion) in enumerate(zip(schedule.start_times, schedule.diffusion_scales, strict=True)):
        x = trace.states[:, step]
        mean, std = transition_moments(x, _step_velocity(velocity_fn, x, tau), tau, schedule.step_size, diffusion)
        log_densities.append(transition_log_density(trace.states[:, step + 1], mean, std))
        means.append(mean)
        stds.append(std)
    return RescoredTrace(
        log_densities=torch.stack(log_densities, dim=1), means=torch.stack(means, dim=1), stds=tuple(stds)
    )
