"""The stochastic action head RL needs: a diagonal Gaussian around the regressed action mean, with one learned log
standard deviation per action dimension shared by every state, optionally held inside fixed bounds."""

import math

import torch
from torch import nn

from halo.robotics.policies.distributions.row_draws import RowGenerators, draw_normal

_HALF_LOG_TWO_PI = 0.5 * math.log(2 * math.pi)


def gaussian_log_density(actions: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Per-element log-densities of ``actions`` under ``N(mean, exp(log_std)^2)``, in fp32 whatever the inputs'
    dtypes; ``log_std`` broadcasts against ``mean``."""
    log_std = log_std.float()
    z = (actions.float() - mean.float()) * torch.exp(-log_std)
    return -0.5 * z.square() - log_std - _HALF_LOG_TWO_PI


def gaussian_kl(
    mean_p: torch.Tensor, log_std_p: torch.Tensor, mean_q: torch.Tensor, log_std_q: torch.Tensor
) -> torch.Tensor:
    """Per-element ``KL(N(mean_p, std_p^2) || N(mean_q, std_q^2))`` in fp32; the log standard deviations broadcast
    against the means."""
    log_std_p, log_std_q = log_std_p.float(), log_std_q.float()
    variance_ratio = torch.exp(2 * (log_std_p - log_std_q))
    shift = (mean_p.float() - mean_q.float()) * torch.exp(-log_std_q)
    return log_std_q - log_std_p + 0.5 * (variance_ratio + shift.square()) - 0.5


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

    def sample(self, mean: torch.Tensor, generator: RowGenerators = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions drawn around ``mean`` (fp32, detached: a draw is data) and their per-element log-densities, which
        carry the gradient to ``mean`` and ``log_std`` that a policy-gradient update needs. ``generator`` draws the
        noise, one generator across the batch or one per row (:func:`draw_normal`)."""
        mean = mean.float()
        noise = draw_normal(mean.shape, generator, device=mean.device)
        # Left in the graph, the draw would cancel the mean out of its own log-density, whose gradient then vanishes.
        actions = (mean + noise * self.effective_log_std().exp()).detach()
        return actions, self.log_prob(mean, actions)

    def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Per-element log-densities of ``actions`` under the Gaussian around ``mean``, shaped like ``actions``."""
        return gaussian_log_density(actions, mean, self.effective_log_std())
