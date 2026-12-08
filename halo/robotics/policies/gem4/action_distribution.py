"""The stochastic action head RL needs: a diagonal Gaussian around the regressed action mean, with one learned log
standard deviation per action dimension shared by every state, optionally held inside fixed bounds."""

import math

import torch
from torch import nn

_HALF_LOG_TWO_PI = 0.5 * math.log(2 * math.pi)


def gaussian_log_density(actions: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Per-element log-densities of ``actions`` under ``N(mean, exp(log_std)^2)``, in fp32 whatever the inputs'
    dtypes; ``log_std`` broadcasts against ``mean``."""
    log_std = log_std.float()
    z = (actions.float() - mean.float()) * torch.exp(-log_std)
    return -0.5 * z.square() - log_std - _HALF_LOG_TWO_PI


class StateIndependentGaussian(nn.Module):
    """``N(mean, std^2)`` per element, ``std = exp(log_std)`` clamped into ``std_bounds`` when set, which sampling and
    scoring both read. Densities are computed in fp32 whatever the mean's dtype, so a bf16 policy's log-probabilities
    carry no bf16 rounding of their own."""

    def __init__(self, action_dim: int, std_bounds: tuple[float, float] | None = None):
        super().__init__()
        self.log_std = nn.Parameter(torch.empty(action_dim))
        self.std_bounds = std_bounds

    def effective_log_std(self) -> torch.Tensor:
        """The fp32 log standard deviation sampling and scoring use, a computed tensor even where the parameter is
        fp32: a sharded model's forward may return it, and the parameter's own storage is freed after the forward."""
        log_std = self.log_std.to(torch.float32, copy=True)
        if self.std_bounds is None:
            return log_std
        return log_std.clamp(math.log(self.std_bounds[0]), math.log(self.std_bounds[1]))

    def sample(
        self, mean: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions drawn around ``mean`` (fp32, detached: a draw is data) and their per-element log-densities, which
        carry the gradient to ``mean`` and ``log_std`` that a policy-gradient update needs."""
        mean = mean.float()
        noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=torch.float32)
        # Left in the graph, the draw would cancel the mean out of its own log-density, whose gradient then vanishes.
        actions = (mean + noise * self.effective_log_std().exp()).detach()
        return actions, self.log_prob(mean, actions)

    def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Per-element log-densities of ``actions`` under the Gaussian around ``mean``, shaped like ``actions``."""
        return gaussian_log_density(actions, mean, self.effective_log_std())
