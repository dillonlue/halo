"""The joint token-and-flow policy gradient through Halo's objective, held to an exact derivative. In the toy
``z ~ Bernoulli(sigmoid(θ))``, ``a | z ~ N(φ + θz, σ²)``, ``R = -(a - b)²``, the command token and the flow transition
share θ, so ``∂J/∂θ`` is the sum of a token part and a flow part. Each decision is one token unit and one flow unit of
a ``PolicyEvaluation``, and at ratio 1 the gradient of ``clipped_policy_objective``'s policy sum under leave-one-out
advantages must match the closed form within 4 standard errors."""

import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.robotics.policies.distributions.flow_sde import transition_log_density
from halo.robotics.rl.policy_evaluation import PolicyEvaluation
from halo.trainers.continuous_policy.objective import clipped_policy_objective

THETA, PHI, TARGET, SIGMA = 1.4, 0.1, 1.0, 0.4
# The spec's derivatives at the point above, rounded to 8 decimals.
SPEC_GRADIENTS = {"token": 0.08886354, "flow": -0.80218389, "total": -0.71332035, "phi": -0.44611489}
# 32,768 groups of 8 put 4 standard errors of the θ gradient near 0.015, a sixth of the token part.
GROUPS, GROUP_SIZE = 32768, 8


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _expected_reward(theta_token: float, theta_flow: float, phi: float) -> float:
    """The closed-form J, with the θ the token reads apart from the θ the flow mean reads; J(θ, θ, φ) is the toy's."""
    p = _sigmoid(theta_token)
    return -(SIGMA**2) - (1 - p) * (phi - TARGET) ** 2 - p * (phi + theta_flow - TARGET) ** 2


def _exact_gradients() -> dict[str, float]:
    """The analytic derivatives of J at the toy's point: θ's token part, its flow part and their sum, and φ's."""
    p = _sigmoid(THETA)
    token = p * (1 - p) * ((PHI - TARGET) ** 2 - (PHI + THETA - TARGET) ** 2)
    flow = -2 * p * (PHI + THETA - TARGET)
    phi = -2 * ((1 - p) * (PHI - TARGET) + p * (PHI + THETA - TARGET))
    return {"token": token, "flow": flow, "total": token + flow, "phi": phi}


@dataclass(frozen=True)
class _Draws:
    """``GROUPS × GROUP_SIZE`` rollouts of one decision each, group by group: each rollout's command ``z``, action ``a``
    and leave-one-out advantage."""

    commands: torch.Tensor
    actions: torch.Tensor
    advantages: torch.Tensor


@pytest.fixture(scope="module")
def draws() -> _Draws:
    generator = torch.Generator().manual_seed(0)
    size = GROUPS * GROUP_SIZE
    commands = torch.rand(size, generator=generator) < _sigmoid(THETA)
    actions = PHI + THETA * commands.float() + SIGMA * torch.randn(size, generator=generator)
    rewards = -(actions - TARGET).square().view(GROUPS, GROUP_SIZE)
    # Each rollout's baseline is the mean of the rest of its group, with no std scaling, so the estimator is unbiased.
    baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (GROUP_SIZE - 1)
    return _Draws(commands, actions, (rewards - baseline).flatten())


@pytest.fixture
def config(tmp_path) -> ContinuousPolicyConfig:
    return ContinuousPolicyConfig(output_dir=str(tmp_path), use_cpu=True, report_to="none")


def _group_estimates(
    draws: _Draws, config: ContinuousPolicyConfig, *, token_reads_theta: bool = True, flow_reads_theta: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each group's estimate of ``∂J/∂θ`` and ``∂J/∂φ``, ``[GROUPS]`` each, from the gradient of
    ``clipped_policy_objective``'s policy sum at ratio 1. Every group reads its own copy of θ and φ, so one backward
    hands back each group's gradient apart; a branch that does not read θ sees it detached."""
    theta = torch.full((GROUPS,), THETA, requires_grad=True)
    phi = torch.full((GROUPS,), PHI, requires_grad=True)
    theta_rows, phi_rows = theta.repeat_interleave(GROUP_SIZE), phi.repeat_interleave(GROUP_SIZE)
    token_theta = theta_rows if token_reads_theta else theta_rows.detach()
    flow_theta = theta_rows if flow_reads_theta else theta_rows.detach()
    token = torch.where(draws.commands, F.logsigmoid(token_theta), F.logsigmoid(-token_theta))
    mean = phi_rows + flow_theta * draws.commands.float()
    flow = transition_log_density(draws.actions[:, None], mean[:, None], SIGMA)
    log_probs = torch.stack([token, flow], dim=1)[..., None]
    recorded = log_probs.detach()
    evaluation = PolicyEvaluation(
        log_probs,
        behavior_log_probs=recorded,
        term_mask=torch.ones_like(recorded, dtype=torch.bool),
        decision_mask=torch.ones(len(recorded), dtype=torch.bool),
        old_log_probs=recorded,
    )
    parts = clipped_policy_objective(evaluation, {"advantages": draws.advantages}, config)
    theta_grad, phi_grad = torch.autograd.grad(parts.policy_sum, (theta, phi))
    # The update minimizes the surrogate, so J's gradient per rollout is minus the sum's.
    return -theta_grad / GROUP_SIZE, -phi_grad / GROUP_SIZE


def _mean_and_error(estimates: torch.Tensor) -> tuple[float, float]:
    """The mean of independent group estimates and its standard error, in fp64."""
    estimates = estimates.double()
    return estimates.mean().item(), estimates.std().item() / math.sqrt(len(estimates))


def test_the_closed_form_gives_the_specs_derivatives():
    exact = _exact_gradients()
    for name, value in SPEC_GRADIENTS.items():
        assert abs(exact[name] - value) <= 5e-9, (name, exact[name], value)


def test_central_differences_of_the_closed_form_match_the_analytic_gradients():
    step = 1e-6

    def difference(reward, x: float) -> float:
        return (reward(x + step) - reward(x - step)) / (2 * step)

    differences = {
        "token": difference(lambda theta: _expected_reward(theta, THETA, PHI), THETA),
        "flow": difference(lambda theta: _expected_reward(THETA, theta, PHI), THETA),
        "total": difference(lambda theta: _expected_reward(theta, theta, PHI), THETA),
        "phi": difference(lambda phi: _expected_reward(THETA, THETA, phi), PHI),
    }
    exact = _exact_gradients()
    for name, value in differences.items():
        assert abs(value - exact[name]) <= 1e-8, (name, value, exact[name])


def test_the_objectives_gradient_on_the_shared_parameter_is_the_exact_derivative(draws, config):
    theta, phi = _group_estimates(draws, config)
    exact = _exact_gradients()
    for name, estimates in {"total": theta, "phi": phi}.items():
        mean, error = _mean_and_error(estimates)
        assert abs(mean - exact[name]) <= 4 * error, f"{name}: {mean:+.5f} ± {error:.5f}, exact {exact[name]:+.8f}"
    # Dropping either branch moves the θ estimate by at least the token part, which the bound must resolve.
    assert 4 * _mean_and_error(theta)[1] < abs(exact["token"]) / 2


def test_each_branch_carries_its_part_and_the_shared_gradient_is_their_sum(draws, config):
    joint, _ = _group_estimates(draws, config)
    token, _ = _group_estimates(draws, config, flow_reads_theta=False)
    flow, _ = _group_estimates(draws, config, token_reads_theta=False)
    exact = _exact_gradients()
    for name, estimates in {"token": token, "flow": flow}.items():
        mean, error = _mean_and_error(estimates)
        assert abs(mean - exact[name]) <= 4 * error, f"{name}: {mean:+.5f} ± {error:.5f}, exact {exact[name]:+.8f}"
    torch.testing.assert_close(joint, token + flow)


def test_without_the_flow_units_theta_gradient_the_theta_gradient_flips_sign(draws, config):
    joint_mean, joint_error = _mean_and_error(_group_estimates(draws, config)[0])
    token_mean, token_error = _mean_and_error(_group_estimates(draws, config, flow_reads_theta=False)[0])
    assert joint_mean + 4 * joint_error < 0 < token_mean - 4 * token_error, (joint_mean, token_mean)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
