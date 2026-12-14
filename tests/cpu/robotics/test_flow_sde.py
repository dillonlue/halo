"""The Flow-SDE transition, densities, traces and rescoring, each held to a reference that does not reuse the formula:
analytic Gaussian scores and marginals, Monte Carlo moments, ``torch.distributions.Normal``, finite differences, a
hand-written Euler loop, the score-function identity, and terminal errors on a 2-D Gaussian target from an
independent float64 propagation."""

import math

import pytest
import torch

from halo.robotics.policies.distributions.flow_sde import (
    FlowSdeTrace,
    flow_interpolation,
    path_log_density,
    path_log_ratio,
    rescore_flow_trace,
    sample_flow_trace,
    score_from_velocity,
    transition_kl,
    transition_log_density,
    transition_log_ratios,
    transition_moments,
)
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule

# A 2-D Gaussian action distribution, whose flow velocity and score have closed forms.
TARGET_MEAN = torch.tensor([1.5, -0.7], dtype=torch.float64)
TARGET_COV = torch.tensor([[0.30, 0.12], [0.12, 0.20]], dtype=torch.float64)
IDENTITY = torch.eye(2, dtype=torch.float64)


class _Velocity(torch.nn.Module):
    """A small nonlinear velocity over the last latent dim, conditioned on τ."""

    def __init__(self, width: int, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.inner = torch.nn.Parameter(torch.randn(width, 16, generator=generator) / math.sqrt(width))
        self.time = torch.nn.Parameter(torch.randn(16, generator=generator))
        self.outer = torch.nn.Parameter(torch.randn(16, width, generator=generator) / 4.0)

    def forward(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        tau = tau.reshape(-1, *(1,) * (x.dim() - 1))
        return torch.tanh(x @ self.inner + tau * self.time) @ self.outer


def _gaussian_target_velocity(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """E[noise - action | x_τ] for the 2-D Gaussian target: ``J (x - (1-τ)μ) - μ`` with
    ``J = Cov(v, x) Cov(x)^-1 = (τI - (1-τ)Σ)((1-τ)²Σ + τ²I)^-1``."""
    t = float(tau[0])
    jacobian = (t * IDENTITY - (1 - t) * TARGET_COV) @ torch.linalg.inv((1 - t) ** 2 * TARGET_COV + t**2 * IDENTITY)
    return ((x.double() - (1 - t) * TARGET_MEAN) @ jacobian.T - TARGET_MEAN).to(x.dtype)


def _mean_from_predictions(x, velocity, tau, step_size, diffusion):
    """The transition mean in RLinf's clean/noise-prediction form, ``(1-τ+Δ)â + (τ-Δ-g²Δ/(2τ))ε̂``."""
    clean, noise = x - tau * velocity, x + (1 - tau) * velocity
    return (1 - tau + step_size) * clean + (tau - step_size - diffusion**2 * step_size / (2 * tau)) * noise


def _sqrtm(matrix: torch.Tensor) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    return vectors @ torch.diag(values.clamp_min(0).sqrt()) @ vectors.T


def _gaussian_w2(mean_a, cov_a, mean_b, cov_b) -> float:
    root = _sqrtm(cov_b)
    trace = torch.trace(cov_a + cov_b - 2 * _sqrtm(root @ cov_a @ root)).item()
    return math.sqrt(((mean_a - mean_b) ** 2).sum().item() + trace)


def _terminal_moments(schedule: FlowSdeSchedule) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact terminal mean and covariance of the chain from N(0, I): with the Gaussian target's affine velocity each
    transition is ``A x + b`` plus isotropic noise, and ``A``, ``b`` are read off its mean at 0, e1 and e2."""
    mean, cov = torch.zeros(2, dtype=torch.float64), IDENTITY.clone()
    basis = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for tau, diffusion in zip(schedule.start_times, schedule.diffusion_scales, strict=True):
        velocity = _gaussian_target_velocity(basis, torch.full((3,), tau))
        means, std = transition_moments(basis, velocity, tau, schedule.step_size, diffusion)
        offset = means[0].double()
        linear = (means[1:].double() - offset).T
        mean, cov = linear @ mean + offset, linear @ cov @ linear.T + std**2 * IDENTITY
    return mean, cov


def test_interpolation_runs_from_action_to_noise_and_targets_its_time_derivative():
    generator = torch.Generator().manual_seed(0)
    actions = torch.randn(3, 4, 2, generator=generator, dtype=torch.float64)
    noise = torch.randn(3, 4, 2, generator=generator, dtype=torch.float64)
    x, target = flow_interpolation(actions, noise, torch.tensor([0.0, 1.0, 0.3], dtype=torch.float64))
    torch.testing.assert_close(x[0], actions[0], rtol=0, atol=0)
    torch.testing.assert_close(x[1], noise[1], rtol=0, atol=0)
    step = 1e-4
    tau = torch.full((3,), 0.3, dtype=torch.float64)
    ahead, _ = flow_interpolation(actions, noise, tau + step)
    behind, _ = flow_interpolation(actions, noise, tau - step)
    torch.testing.assert_close((ahead - behind) / (2 * step), target, rtol=0, atol=1e-9)


def test_score_from_the_exact_velocity_is_the_gaussian_score():
    x = torch.tensor([[0.4, -0.2], [-1.3, 2.1]], dtype=torch.float64)
    for tau in (0.9, 0.5, 0.1):
        velocity = _gaussian_target_velocity(x, torch.full((2,), tau, dtype=torch.float64))
        cov = (1 - tau) ** 2 * TARGET_COV + tau**2 * IDENTITY
        analytic = -(x - (1 - tau) * TARGET_MEAN) @ torch.linalg.inv(cov)
        torch.testing.assert_close(score_from_velocity(x, velocity, tau), analytic, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="tau > 0"):
        score_from_velocity(x, x, 0.0)


def test_drift_pulls_toward_the_data_and_preserves_the_marginal():
    # Every action is 0, so x_τ = τε, the exact velocity is x/τ and the marginal is N(0, τ²).
    tau, step_size, diffusion = 0.6, 1e-3, 0.8
    x = torch.tensor([[1.0], [-1.0]])
    mean, std = transition_moments(x, x / tau, tau, step_size, diffusion)
    euler = x - step_size * x / tau
    assert mean[0, 0] < euler[0, 0] and mean[1, 0] > euler[1, 0]
    # The mean is c·x; one step from N(0, τ²) must land on N(0, (τ-Δ)²) up to O(Δ²). The opposite drift sign misses by
    # about 2g²Δ.
    variance = mean[0, 0].double().item() ** 2 * tau**2 + std**2
    assert abs(variance - (tau - step_size) ** 2) < 0.01 * diffusion**2 * step_size


def test_transition_mean_matches_the_clean_and_noise_prediction_form():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(4, 5, 3, generator=generator)
    velocity = torch.randn(4, 5, 3, generator=generator)
    for tau, step_size, diffusion in ((1.0, 0.1, 0.4), (0.6, 0.1, 0.9), (0.15, 0.05, 1.3), (0.35, 0.2, 0.0)):
        mean, std = transition_moments(x, velocity, tau, step_size, diffusion)
        reference = _mean_from_predictions(x.double(), velocity.double(), tau, step_size, diffusion)
        torch.testing.assert_close(mean.double(), reference, rtol=0, atol=2e-6)
        assert std == pytest.approx(diffusion * math.sqrt(step_size))


@pytest.mark.parametrize(
    "schedule, first_diffusion",
    [
        (FlowSdeSchedule(kind="sqrt_tau", scale=0.9, num_steps=4), 0.9),
        # τ = 1 divides by 1 - τ_1 = 0.25: g_0 = 0.7·√4.
        (FlowSdeSchedule(kind="sqrt_odds", scale=0.7, num_steps=4), 1.4),
    ],
)
def test_sampled_transitions_have_the_analytic_mean_and_covariance(schedule, first_diffusion):
    count, generator = 400_000, torch.Generator().manual_seed(2)
    start = torch.tensor([0.8, -0.3, 1.7])
    velocity = _Velocity(3, seed=3)
    with torch.no_grad():
        trace = sample_flow_trace(velocity, schedule, start.expand(count, 3), generator)
        start_velocity = velocity(start[None], torch.ones(1))[0].double()
    expected = _mean_from_predictions(start.double(), start_velocity, 1.0, schedule.step_size, first_diffusion)
    first_std = first_diffusion * math.sqrt(schedule.step_size)
    draws = trace.states[:, 1].double()
    tolerance = 5 * first_std / math.sqrt(count)
    torch.testing.assert_close(draws.mean(0), expected, rtol=0, atol=tolerance)
    covariance = torch.cov(draws.T)
    torch.testing.assert_close(
        covariance,
        first_std**2 * torch.eye(3, dtype=torch.float64),
        rtol=0,
        atol=5 * first_std**2 * math.sqrt(2 / count),
    )
    # Later steps start from varied states: each residual about its own mean is N(0, g_k²Δ) with g_k at the step start.
    for step in range(1, schedule.num_steps):
        tau = schedule.start_times[step]
        with torch.no_grad():
            mean, _ = transition_moments(
                trace.states[:, step],
                velocity(trace.states[:, step], torch.full((count,), tau)),
                tau,
                schedule.step_size,
                schedule.diffusion_scales[step],
            )
        hand_g = 0.9 * math.sqrt(tau) if schedule.kind == "sqrt_tau" else 0.7 * math.sqrt(tau / (1 - tau))
        residual_std = (trace.states[:, step + 1] - mean).double().std().item()
        assert residual_std == pytest.approx(hand_g * math.sqrt(schedule.step_size), rel=0.01)


def test_log_density_is_the_summed_normal_log_prob():
    generator = torch.Generator().manual_seed(4)
    mean = torch.randn(6, 5, 7, generator=generator)
    std = 0.37
    next_x = mean + std * torch.randn(6, 5, 7, generator=generator)
    reference = torch.distributions.Normal(mean.double(), std).log_prob(next_x.double()).sum(dim=(1, 2))
    torch.testing.assert_close(transition_log_density(next_x, mean, std).double(), reference, rtol=1e-6, atol=1e-4)
    assert transition_log_density(next_x.bfloat16(), mean, std).dtype == torch.float32
    for bad_std in (0.0, -0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="std > 0"):
            transition_log_density(next_x, mean, bad_std)


def test_a_std_under_fp32_resolution_is_refused_in_sampling_and_scoring():
    tiny = FlowSdeSchedule(kind="sqrt_tau", scale=1e-20, num_steps=4)
    with pytest.raises(ValueError, match="fp32 resolution"):
        sample_flow_trace(_Velocity(3, seed=30), tiny, torch.randn(2, 3), torch.Generator().manual_seed(31))
    # fp32 spaces values near 1e4 about 1e-3 apart, so a std of 1e-4 cannot move a state there.
    far = torch.full((2, 3), 1e4)
    with pytest.raises(ValueError, match="fp32 resolution"):
        transition_log_density(far, far, 1e-4)
    assert torch.isfinite(transition_log_density(far, far, 1e-2)).all()
    assert torch.isfinite(transition_log_density(torch.zeros(2, 3), torch.zeros(2, 3), 2e-7)).all()


def test_kl_closed_form_matches_monte_carlo():
    generator = torch.Generator().manual_seed(6)
    mean = torch.randn(1, 4, 3, generator=generator)
    reference_mean = mean + 0.2 * torch.randn(1, 4, 3, generator=generator)
    std, count = 0.3, 200_000
    draws = (mean + std * torch.randn(count, 4, 3, generator=generator)).double()
    log_ratio = (
        torch.distributions.Normal(mean.double(), std).log_prob(draws)
        - torch.distributions.Normal(reference_mean.double(), std).log_prob(draws)
    ).sum(dim=(1, 2))
    kl = transition_kl(mean, reference_mean, std)
    assert kl.shape == (1,)
    assert kl.item() == pytest.approx(log_ratio.mean().item(), abs=5 * log_ratio.std().item() / math.sqrt(count))
    assert transition_kl(mean, mean, std).item() == 0.0


def test_path_density_and_ratios_follow_the_recorded_transitions():
    schedule = FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4)
    old, new = _Velocity(3, seed=7), _Velocity(3, seed=8)
    generator = torch.Generator().manual_seed(9)
    trace = sample_flow_trace(old, schedule, torch.randn(5, 2, 3, generator=generator), generator)
    with torch.no_grad():
        rescored = rescore_flow_trace(new, trace, schedule).log_densities
    references = {}
    for name, velocity in (("old", old), ("new", new)):
        steps = []
        for step, (tau, diffusion) in enumerate(zip(schedule.start_times, schedule.diffusion_scales, strict=True)):
            x = trace.states[:, step]
            with torch.no_grad():
                v = velocity(x, torch.full((5,), tau))
            mean = _mean_from_predictions(x.double(), v.double(), tau, schedule.step_size, diffusion)
            normal = torch.distributions.Normal(mean, diffusion * math.sqrt(schedule.step_size))
            steps.append(normal.log_prob(trace.states[:, step + 1].double()).sum(dim=(1, 2)))
        references[name] = torch.stack(steps, dim=1)
    torch.testing.assert_close(trace.log_densities.double(), references["old"], rtol=0, atol=1e-3)
    torch.testing.assert_close(rescored.double(), references["new"], rtol=0, atol=1e-3)
    torch.testing.assert_close(path_log_density(rescored).double(), references["new"].sum(1), rtol=0, atol=1e-3)
    step_ratios = references["new"] - references["old"]
    torch.testing.assert_close(
        transition_log_ratios(rescored, trace.log_densities).double(), step_ratios, atol=1e-3, rtol=0
    )
    path_ratio = path_log_ratio(rescored, trace.log_densities).double().exp()
    torch.testing.assert_close(path_ratio, step_ratios.exp().prod(dim=1), rtol=1e-3, atol=0)
    with pytest.raises(ValueError, match=r"\[B, K\] of one shape"):
        transition_log_ratios(rescored, trace.log_densities[:, 0])
    with pytest.raises(ValueError, match=r"\[B, K\] of one shape"):
        path_log_density(rescored[:, 0])


@pytest.mark.parametrize("kind, scale", [("sqrt_tau", 0.4), ("sqrt_odds", 0.5)])
def test_rescoring_a_fresh_trace_under_its_own_velocity_reproduces_its_densities(kind, scale):
    schedule = FlowSdeSchedule(kind=kind, scale=scale, num_steps=6)
    velocity = _Velocity(3, seed=10)
    generator = torch.Generator().manual_seed(11)
    trace = sample_flow_trace(velocity, schedule, torch.randn(5, 4, 3, generator=generator), generator)
    recorded = trace.states.clone()
    rescored = rescore_flow_trace(velocity, trace, schedule).log_densities
    assert torch.equal(rescored.detach(), trace.log_densities)
    assert torch.equal(path_log_ratio(rescored, trace.log_densities), torch.zeros(5))
    assert torch.equal(trace.states, recorded)


def test_rescored_gradient_reaches_the_velocity_only_and_matches_finite_differences():
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.6, num_steps=4)
    velocity = _Velocity(3, seed=12)
    generator = torch.Generator().manual_seed(13)
    trace = sample_flow_trace(velocity, schedule, torch.randn(8, 6, 3, generator=generator), generator)
    gain = torch.tensor(1.0, requires_grad=True)

    def objective(value: torch.Tensor) -> torch.Tensor:
        rescored = rescore_flow_trace(lambda x, tau: value * velocity(x, tau), trace, schedule)
        return path_log_density(rescored.log_densities).sum()

    objective(gain).backward()
    with torch.no_grad():
        step = 0.05
        central = (objective(torch.tensor(1.0 + step)).double() - objective(torch.tensor(1.0 - step)).double()) / (
            2 * step
        )
    assert gain.grad.item() == pytest.approx(central.item(), rel=1e-3)
    frozen = rescore_flow_trace(lambda x, tau: velocity(x, tau).detach(), trace, schedule).log_densities
    assert not frozen.requires_grad


def test_rescoring_feeds_the_velocity_the_recorded_states_detached():
    schedule = FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4)
    velocity = _Velocity(3, seed=26)
    generator = torch.Generator().manual_seed(27)
    trace = sample_flow_trace(velocity, schedule, torch.randn(5, 2, 3, generator=generator), generator)
    inputs = []

    def recording(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        inputs.append(x)
        return velocity(x, tau)

    # The velocity's parameters carry gradient, so a state rebuilt from a rescored mean would carry it too.
    path_log_density(rescore_flow_trace(recording, trace, schedule).log_densities).sum().backward()
    assert len(inputs) == schedule.num_steps
    for step, x in enumerate(inputs):
        assert not x.requires_grad and torch.equal(x, trace.states[:, step])


def test_a_velocity_writing_into_its_input_changes_neither_the_noise_nor_the_trace():
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=5)
    noise = torch.randn(4, 3, generator=torch.Generator().manual_seed(28))
    original = noise.clone()

    def in_place(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return x.mul_(-0.5)

    trace = sample_flow_trace(in_place, schedule, noise, torch.Generator().manual_seed(29))
    reference = sample_flow_trace(lambda x, tau: -0.5 * x, schedule, original, torch.Generator().manual_seed(29))
    assert torch.equal(noise, original)
    assert torch.equal(trace.states, reference.states) and torch.equal(trace.log_densities, reference.log_densities)
    recorded = trace.states.clone()
    assert torch.equal(rescore_flow_trace(in_place, trace, schedule).log_densities, trace.log_densities)
    assert torch.equal(trace.states, recorded)


def test_score_function_gradient_matches_the_pathwise_derivative():
    # 1-D toy: v = θ + x. The pathwise derivative of E[x_K] (common noise, θ ± h) is the reference for the
    # score-function estimate E[(x_K - mean) ∂θ log p_θ(path)] built from the rescored path log-density.
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.8, num_steps=3)
    count, theta = 100_000, 0.3
    noise = torch.randn(count, 1, generator=torch.Generator().manual_seed(14))

    def final_states(value: float, seed: int) -> torch.Tensor:
        trace = sample_flow_trace(lambda x, tau: value + x, schedule, noise, torch.Generator().manual_seed(seed))
        return trace.states[:, -1, 0].double()

    pathwise = ((final_states(theta + 0.1, 15) - final_states(theta - 0.1, 15)) / 0.2).mean().item()
    trace = sample_flow_trace(lambda x, tau: theta + x, schedule, noise, torch.Generator().manual_seed(16))
    per_row = torch.full((count, 1), theta, requires_grad=True)
    path_log_density(rescore_flow_trace(lambda x, tau: per_row + x, trace, schedule).log_densities).sum().backward()
    final = trace.states[:, -1, 0].double()
    terms = (final - final.mean()) * per_row.grad[:, 0].double()
    standard_error = terms.std().item() / math.sqrt(count)
    assert standard_error < 0.02 * abs(pathwise)
    assert terms.mean().item() == pytest.approx(pathwise, abs=5 * standard_error)


@pytest.mark.parametrize("num_steps", [10, 7])
def test_zero_schedule_replays_the_euler_sampler_bit_for_bit_and_has_no_density(num_steps):
    schedule = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=num_steps)
    velocity = _Velocity(3, seed=17)
    noise = torch.randn(4, 5, 3, generator=torch.Generator().manual_seed(18))
    trace = sample_flow_trace(velocity, schedule, noise)
    x, dt = noise.clone(), -1.0 / num_steps
    with torch.no_grad():
        for step in range(num_steps):
            time = 1.0 + step * dt
            x = x + dt * velocity(x, torch.tensor(time, dtype=torch.float32).expand(4))
            assert torch.equal(trace.states[:, step + 1], x)
    assert trace.log_densities is None
    assert trace.times[-1].item() == 0.0 and not trace.diffusion.any()
    with pytest.raises(ValueError, match="no transition density"):
        rescore_flow_trace(velocity, trace, schedule)
    mean, std = transition_moments(noise, noise, 1.0, 0.1, 0.0)
    with pytest.raises(ValueError, match="std > 0"):
        transition_log_density(mean, mean, std)


@pytest.mark.parametrize("kind, scale", [("sqrt_tau", 0.4), ("sqrt_odds", 0.5)])
@pytest.mark.parametrize("num_steps", [2, 3, 10])
def test_endpoint_steps_draw_at_the_std_their_densities_state(kind, scale, num_steps):
    schedule = FlowSdeSchedule(kind=kind, scale=scale, num_steps=num_steps)
    count, coordinates = 4096, 12
    generator = torch.Generator().manual_seed(20)
    trace = sample_flow_trace(
        _Velocity(3, seed=19), schedule, torch.randn(count, 4, 3, generator=generator), generator
    )
    if kind == "sqrt_tau":
        stds = {0: scale / math.sqrt(num_steps), num_steps - 1: scale / num_steps}
    else:
        stds = {0: scale, num_steps - 1: scale / math.sqrt(num_steps * (num_steps - 1))}
    for step, std in stds.items():
        # A draw at std σ has E[log N] = -d(1/2 + log σ + log(2π)/2), and the ½Σz² it subtracts has variance d/2.
        expected = -coordinates * (0.5 + math.log(std) + 0.5 * math.log(2 * math.pi))
        recorded = trace.log_densities[:, step].double().mean().item()
        assert recorded == pytest.approx(expected, abs=5 * math.sqrt(coordinates / 2 / count))


def test_rescoring_refuses_a_trace_from_another_schedule():
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
    velocity = _Velocity(3, seed=21)
    trace = sample_flow_trace(velocity, schedule, torch.randn(2, 3), torch.Generator().manual_seed(22))
    for other in (
        FlowSdeSchedule(kind="sqrt_tau", scale=0.5, num_steps=4),
        FlowSdeSchedule(kind="sqrt_odds", scale=0.4, num_steps=4),
    ):
        with pytest.raises(ValueError, match="sampled under schedule"):
            rescore_flow_trace(velocity, trace, other)
    shifted = FlowSdeTrace(
        states=trace.states,
        times=trace.times + 0.01,
        diffusion=trace.diffusion,
        log_densities=trace.log_densities,
        schedule_fingerprint=trace.schedule_fingerprint,
    )
    with pytest.raises(ValueError, match="sampled under schedule"):
        rescore_flow_trace(velocity, shifted, schedule)


def test_trace_refuses_malformed_fields():
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=3)
    trace = sample_flow_trace(_Velocity(2, seed=23), schedule, torch.randn(4, 2), torch.Generator().manual_seed(24))
    fields = {
        "states": trace.states,
        "times": trace.times,
        "diffusion": trace.diffusion,
        "log_densities": trace.log_densities,
        "schedule_fingerprint": trace.schedule_fingerprint,
    }
    for override, match in (
        ({"states": trace.states.double()}, "detached fp32"),
        ({"states": trace.states.clone().requires_grad_(True)}, "detached fp32"),
        ({"states": trace.states[:, :3]}, r"states \[B, K\+1"),
        ({"times": trace.times[:3]}, r"times \[K\+1\]"),
        ({"log_densities": None}, "exactly when its diffusion is nonzero"),
        ({"diffusion": torch.zeros(3)}, "exactly when its diffusion is nonzero"),
        ({"log_densities": trace.log_densities[:2]}, r"must be \[B, K\]"),
        ({"schedule_fingerprint": ""}, "fingerprint"),
    ):
        with pytest.raises(ValueError, match=match):
            FlowSdeTrace(**(fields | override))


def test_velocity_shaped_unlike_the_state_is_refused():
    with pytest.raises(ValueError, match="shaped like the state"):
        sample_flow_trace(lambda x, tau: x[:, :1], FlowSdeSchedule(), torch.randn(2, 3))


def test_gaussian_target_terminal_error_matches_the_reference_harness():
    # W2 to the target at N = 4 and 10, from an independent float64 propagation of the same chains.
    harness = {
        FlowSdeSchedule(kind="zero", scale=0.0, num_steps=4): 0.2258,
        FlowSdeSchedule(kind="zero", scale=0.0, num_steps=10): 0.09782,
        FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4): 0.1242,
        FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=10): 0.05311,
        FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4): 0.1945,
        FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=10): 0.08717,
    }
    errors = {}
    for schedule, reference in harness.items():
        mean, cov = _terminal_moments(schedule)
        # An affine drift carries the mean exactly; every sampler's error sits in the covariance.
        torch.testing.assert_close(mean, TARGET_MEAN, rtol=0, atol=1e-6)
        errors[schedule.kind, schedule.num_steps] = _gaussian_w2(mean, cov, TARGET_MEAN, TARGET_COV)
        assert errors[schedule.kind, schedule.num_steps] == pytest.approx(reference, rel=1e-3)
    for num_steps in (4, 10):
        assert errors["sqrt_odds", num_steps] < errors["sqrt_tau", num_steps] < errors["zero", num_steps]
    for kind in ("zero", "sqrt_odds", "sqrt_tau"):
        assert errors[kind, 10] < errors[kind, 4]


def test_sampled_terminal_states_match_the_propagated_gaussian():
    schedule = FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4)
    count, generator = 200_000, torch.Generator().manual_seed(25)
    trace = sample_flow_trace(
        _gaussian_target_velocity, schedule, torch.randn(count, 2, generator=generator), generator
    )
    mean, cov = _terminal_moments(schedule)
    final = trace.states[:, -1].double()
    torch.testing.assert_close(final.mean(0), mean, rtol=0, atol=5 * math.sqrt(cov.diag().max().item() / count))
    torch.testing.assert_close(torch.cov(final.T), cov, rtol=0, atol=5 * cov.abs().max().item() * math.sqrt(2 / count))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
