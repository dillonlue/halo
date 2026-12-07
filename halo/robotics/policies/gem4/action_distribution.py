"""The stochastic action head RL needs: a diagonal Gaussian around the regressed action mean, with one learned log
standard deviation per action dimension shared by every state."""

import math

import torch
from torch import nn

_HALF_LOG_TWO_PI = 0.5 * math.log(2 * math.pi)


class StateIndependentGaussian(nn.Module):
    """``N(mean, exp(log_std)^2)`` per element. Densities are computed in fp32 whatever the mean's dtype, so a bf16
    policy's log-probabilities carry no bf16 rounding of their own."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.log_std = nn.Parameter(torch.empty(action_dim))

    def sample(
        self, mean: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions drawn around ``mean`` (fp32, detached: a draw is data) and their per-element log-densities, which
        carry the gradient to ``mean`` and ``log_std`` that a policy-gradient update needs."""
        mean = mean.float()
        noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=torch.float32)
        # Left in the graph, the draw would cancel the mean out of its own log-density, whose gradient then vanishes.
        actions = (mean + noise * self.log_std.float().exp()).detach()
        return actions, self.log_prob(mean, actions)

    def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Per-element log-densities of ``actions`` under the Gaussian around ``mean``, shaped like ``actions``."""
        log_std = self.log_std.float()
        z = (actions.float() - mean.float()) * torch.exp(-log_std)
        return -0.5 * z.square() - log_std - _HALF_LOG_TWO_PI
