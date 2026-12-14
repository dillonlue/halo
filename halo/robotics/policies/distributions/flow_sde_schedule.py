"""The Flow-SDE noise schedule: its uniform time grid from noise (τ=1) to action (τ=0), the diffusion scale g of each
denoising step, and the fingerprint a sampling trace records it by."""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal, get_args

# Hashed with the fields, so a change to the grid, the evaluation point of g or an endpoint rule renames every schedule.
_CONVENTION = "halo-flow-sde/1"

FlowSdeKind = Literal["zero", "sqrt_tau", "sqrt_odds"]


@dataclass(frozen=True)
class FlowSdeSchedule:
    """How a flow policy denoises: ``num_steps`` uniform steps from τ=1 to τ=0, each with diffusion scale ``g_k`` taken
    at its start time τ_k. ``zero`` is the deterministic Euler sampler (``scale`` 0.0); ``sqrt_tau`` takes
    ``g = scale·√τ`` (FlowVLA-RL); ``sqrt_odds`` takes ``g = scale·√(τ/(1-τ))`` (Flow-GRPO, RLinf ``flow_sde``)."""

    kind: FlowSdeKind = "sqrt_tau"
    scale: float = 0.4
    num_steps: int = 10

    def __post_init__(self):
        if self.kind not in get_args(FlowSdeKind):
            raise ValueError(f"FlowSdeSchedule kind {self.kind!r} is not one of {get_args(FlowSdeKind)}")
        if not isinstance(self.num_steps, int) or isinstance(self.num_steps, bool) or self.num_steps < 1:
            raise ValueError(f"FlowSdeSchedule num_steps must be a positive int, got {self.num_steps!r}")
        if not isinstance(self.scale, int | float) or isinstance(self.scale, bool) or not math.isfinite(self.scale):
            raise ValueError(f"FlowSdeSchedule scale must be a finite number, got {self.scale!r}")
        if self.kind == "zero" and self.scale != 0:
            raise ValueError(
                f"FlowSdeSchedule kind 'zero' takes scale 0.0, got {self.scale}: the Euler sampler has no exploration"
            )
        if self.kind != "zero" and self.scale <= 0:
            raise ValueError(
                f"FlowSdeSchedule kind {self.kind!r} needs scale > 0, got {self.scale}; use kind 'zero' for the "
                "deterministic sampler, which has no transition density"
            )
        if self.kind == "sqrt_odds" and self.num_steps < 2:
            raise ValueError(
                "FlowSdeSchedule kind 'sqrt_odds' needs num_steps >= 2: its first step replaces 1 - τ_0 by "
                "1 - τ_1, the second step's start, which a one-step grid lacks"
            )

    @property
    def step_size(self) -> float:
        """Δ, the time every step moves toward the action."""
        return 1.0 / self.num_steps

    @property
    def start_times(self) -> tuple[float, ...]:
        """τ_k for k < ``num_steps``, in SmolVLA's float arithmetic ``1.0 + k·(-1/N)``, so the ``zero`` schedule replays
        its Euler sampler bit for bit."""
        dt = -1.0 / self.num_steps
        return tuple(1.0 + step * dt for step in range(self.num_steps))

    @property
    def diffusion_scales(self) -> tuple[float, ...]:
        """g_k, evaluated at each step's start time τ_k."""
        times = self.start_times
        if self.kind == "zero":
            return (0.0,) * self.num_steps
        if self.kind == "sqrt_tau":
            return tuple(self.scale * math.sqrt(tau) for tau in times)
        # The odds diverge at τ_0 = 1; Flow-GRPO and RLinf divide by 1 - τ_1 there, so the first step's std is ``scale``.
        return tuple(self.scale * math.sqrt(tau / (1.0 - times[max(step, 1)])) for step, tau in enumerate(times))

    def to_json_dict(self) -> dict[str, str | float | int]:
        """The fields as JSON values; ``FlowSdeSchedule(**d)`` rebuilds the schedule."""
        return {"kind": self.kind, "scale": float(self.scale), "num_steps": self.num_steps}

    @property
    def fingerprint(self) -> str:
        """sha256 of the convention tag and the canonical JSON of ``to_json_dict``: equal schedules share it."""
        canonical = json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(f"{_CONVENTION}\n{canonical}".encode()).hexdigest()
