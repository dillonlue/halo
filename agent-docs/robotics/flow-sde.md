# Flow-SDE action distributions

A flow policy turns Gaussian noise into an action chunk by integrating a learned velocity. Run as an ODE, the
sampler is deterministic and has no likelihood to train on. Flow-SDE adds Gaussian noise at every denoising step
along a reverse-time SDE that keeps the flow's marginals, so each step becomes a Gaussian transition with a density.
`halo/robotics/policies/distributions/` holds that math as pure torch functions: `flow_sde_schedule.py` owns the
time grid and noise scale, and `flow_sde.py` owns the transition, its densities, and sampling and rescoring a trace.
[SmolVLA](smolvla.md) is the first policy whose velocity they sample; no trainer calls them yet.

The math follows Flow-GRPO (arXiv 2505.05470), πRL and its RLinf code (arXiv 2510.25889) and FlowVLA-RL.

## Convention

Time runs from noise at τ=1 to the action at τ=0, as SmolVLA's sampler runs:

- Path and velocity target: `x_τ = (1-τ)a + τε`, `v = ε - a` (`flow_interpolation`).
- Score the velocity implies: `s = -(x + (1-τ)v)/τ` (`score_from_velocity`, which raises at τ <= 0).
- Step `k` moves from `τ_k` to `τ_k - Δ`. Its mean is `m = x - Δ[v - (g_k²/2)s]` and its law `N(m, g_k²Δ I)`
  (`transition_moments`). `g_k` is evaluated at the step's start time.

The grid is uniform: `τ_k = 1.0 + k·(-1/N)` in Python floats, as SmolVLA computes it, and the velocity receives each
time as fp32 `[B]`. At `g = 0` the step is SmolVLA's Euler step `x - Δv`, so the `zero` schedule reproduces its
sampler bit for bit.

## Schedules

`FlowSdeSchedule(kind, scale, num_steps)` is frozen and checked on construction. Its default is `sqrt_tau` at
scale 0.4 over 10 steps.

| Kind | `g_k` | Reference setting | Refuses |
|---|---|---|---|
| `zero` | 0: the deterministic Euler sampler | lerobot SmolVLA, RLinf `flow_ode` | any scale but 0.0 |
| `sqrt_tau` | `scale·√τ_k` | FlowVLA-RL: 0.4 over 10 steps | scale <= 0 |
| `sqrt_odds` | `scale·√(τ_k/(1-τ_k))`; the first step divides by `1-τ_1` | Flow-GRPO; RLinf `flow_sde` on π0 LIBERO: 0.5 over 4 steps | scale <= 0, `num_steps` < 2 |

Every step of a nonzero schedule is stochastic. On the uniform grid, `sqrt_odds` gives its first step a std of
exactly `scale` and its last `scale/√(N(N-1))`. Its first-step rule adds a variance gain of `1 + scale⁴/4` that
does not vanish as N grows. With the exact velocity of a 2-D Gaussian target, terminal W2 at scale 0.5 stalls near
2e-3 from 100 steps on, while `sqrt_tau` keeps falling as 1/N. At the step counts in use the discretization error
dominates: at scale 0.5, `sqrt_odds` reaches W2 0.152 at 3 steps, 0.124 at 4 and 0.053 at 10, 26 to 76 times that
floor.

`fingerprint` is the sha256 of the tag `halo-flow-sde/1` and the canonical JSON of `to_json_dict()`. Equal
schedules share it, so a scale of `1` and one of `1.0` share it too. A change to the grid, to where `g` is
evaluated or to an endpoint rule bumps the tag, and every recorded trace then fails its schedule check.

## Densities and ratios

All of them compute in fp32 whatever the input dtype:

- `transition_log_density(next_x, mean, std)` gives `log N(next_x; mean, std²I)` per row, summed over every latent
  coordinate. A std of 0 or less raises, so a `zero` step never gets a density. So does a std under fp32's spacing
  at the mean, `eps·max(1, max|mean|)`: a draw that small rounds back to the mean and would record the peak density,
  which any updated policy then scores as a huge ratio. The check reads `max|mean|` to the host once per call.
- `transition_kl(mean, reference_mean, std)` gives the closed form `|m - m_ref|²/(2g²Δ)` per row. The two kernels
  share their variance, so this KL is symmetric.
- `path_log_density` sums the per-step log-densities `[B, K]` over the steps. The initial `N(0, I)` term is left
  out, since it cancels from a ratio of two policies that share the initial noise. `transition_log_ratios` and
  `path_log_ratio` give the per-step and the summed log ratios. A shape mismatch raises instead of broadcasting.

These quantities answer different questions:

- The path ratio, `exp(Σ_k [ℓ_θ,k - ℓ_old,k])`, is the exact likelihood ratio of the recorded denoising path.
- A transition-level ratio, `exp(ℓ_θ,k - ℓ_old,k)`, treats each denoising step as an action of an inner MDP.
  Clipped per step, it gives a policy-gradient surrogate, not a ratio of path probabilities.
- Neither is the likelihood of the final action, which marginalizes over every path and is intractable.
- Dividing the summed log-densities by the number of coordinates turns the ratio into a geometric mean. Flow-GRPO
  does this. The result is a surrogate, not a joint probability ratio, so Halo sums.

fp32 is precise enough for these ratios. At SmolVLA's shape, `[64, 50, 32]` over 10 `sqrt_tau` steps, the fp32 path
log-ratio between two nearby toy velocities sits up to 8.5e-4 from an fp64 evaluation of the same states on CPU, far
inside a clip range of 0.2.

## Traces

`sample_flow_trace(velocity_fn, schedule, initial_noise, generator=None)` runs every step without gradient and
returns a frozen `FlowSdeTrace`:

| Field | Shape and dtype |
|---|---|
| `states` | `[B, K+1, *latent]` fp32, detached; `states[:, 0]` is the initial noise, `states[:, K]` the action chunk |
| `times` | `[K+1]` fp32; the last entry is 0 |
| `diffusion` | `[K]` fp32, `g_k` |
| `log_densities` | `[B, K]` fp32 of each transition as sampled; None under `zero` |
| `schedule_fingerprint` | the sampling schedule's `fingerprint` |

`velocity_fn(x [B, *latent], tau [B]) -> v` is the only model coupling. The caller owns the conditioning and calls the
model through its wrapped forward. It receives a copy of each state, so writing into its input changes neither the
trace nor the caller's noise. `generator` draws the transition noise, and the caller draws `initial_noise`. One
generator draws across the batch; a list of generators, one per row, draws each row from its own
(`halo/robotics/policies/distributions/row_draws.py`), as the rollout workers do
([Decision draws](rollouts.md#decision-draws)).
The trace refuses a non-fp32 or attached tensor, mismatched shapes, and densities under zero diffusion or none under
nonzero diffusion.

`rescore_flow_trace(velocity_fn, trace, schedule)` returns a `RescoredTrace`: the fp32 `[B, K]` log-densities of the
recorded transitions `states[:, k] -> states[:, k+1]` under the given velocity, and the `[B, K, *latent]` means they
were taken under, which the KL to a reference reads. It never draws a new state. The gradient
reaches the velocity and nothing else. It raises for a `zero` schedule and for a trace whose fingerprint, times or
diffusion differ from the schedule's. Rescoring a fresh trace under the velocity that sampled it reproduces
`log_densities` bit for bit, and the first ratio is exactly 1, only if that velocity is deterministic and runs on the
same batch, device and autocast.

`tests/cpu/robotics/test_flow_sde.py` holds each formula to a reference that does not reuse it: analytic Gaussian
scores and marginals, Monte Carlo moments, `torch.distributions.Normal`, finite differences, a hand-written Euler
loop, the score-function identity, and terminal errors on the Gaussian target from an independent float64
propagation.

## Limits

- Only the summed reduction over every coordinate exists. Coordinate-mean and step-mean reductions, coordinate
  masks, and RLinf's single random stochastic step are not implemented. A coordinate could leave the sum exactly only
  at the final transition, and only if it never reaches the environment, such as a padded action dimension. The
  velocity reads every coordinate of an intermediate state, so dropping one there changes the later steps of the
  coordinates that run.
- RLinf's `flow_noise` (a learned std around the Euler mean) and the CPS kernels of RLinf and Flow-GRPO are different
  distributions from this SDE and have no schedule here.
- The grid is uniform only.
