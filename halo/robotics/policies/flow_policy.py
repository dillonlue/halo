"""The velocity interface every flow policy exposes: a decision's observation encoded once, the velocity of a noisy
action chunk under that encoding, and a denoised chunk decoded to the robot's actions."""

from collections.abc import Mapping
from typing import Any, Protocol

import torch


class FlowPolicy(Protocol):
    """Time runs from noise at τ=1 to the action at τ=0: ``x_τ = (1-τ)a + τε`` with velocity ``ε - a``. A policy runs
    each of the first two calls as one call of its module, so a wrap such as FSDP2 unshards what it reads. The
    conditioning is the policy's own type, which the caller hands back unchanged to every velocity call of the
    decision that encoded it."""

    def encode_observation(self, observations: Mapping[str, torch.Tensor]) -> Any:
        """One decision per row, encoded once from the policy's observation tensors."""

    def velocity(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, conditioning: Any) -> torch.Tensor:
        """The fp32 velocity of the fp32 ``noisy_actions [B, chunk, width]`` at the fp32 ``timesteps [B]``, shaped like
        ``noisy_actions``; raises on inputs in any other dtype."""

    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        """A denoised chunk ``[B, T, width]`` as the robot's fp32 actions."""
