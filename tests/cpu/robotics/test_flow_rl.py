"""Flow-SDE decisions on the RL path: the likelihood-unit contract, update rows read back from a trajectory store,
their outer targets, and the evaluator that rescores recorded transitions, each held to an independent reference (a
float64 Gaussian transition written out here, hand-computed advantages, the unwrapped module under FSDP2). The
target-reaching toy closes with a reference GRPO loop, not the trainer, whose expected reward must rise."""

import dataclasses

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from halo.robotics.artifacts import TensorStore
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_update_rows
from halo.robotics.rl.outer_targets import attach_gae_inputs, attach_group_advantages
from halo.robotics.rl.policy_evaluation import PolicyEvaluation
from halo.robotics.rl.recorded_likelihoods import sampled_decisions
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from tests.common.target_reaching import (
    HORIZON,
    ReachingFlowPolicy,
    ReachingRobotPolicy,
    collect_reaching_rollouts,
    expected_reaching_reward,
    optimal_reaching_actions,
    reaching_fingerprints,
    reaching_observations,
    reaching_reward,
    reaching_targets,
    recorded_reaching_reward,
    run_reaching,
)

SCHEDULE = FlowSdeSchedule("sqrt_tau", 0.4, 4)
GROUP = 3
CLIP = 0.2


@pytest.fixture
def recorded(tmp_path):
    """Two groups of rollouts the toy policy sampled and the trajectory store holds, with their update rows."""
    policy, tensors = ReachingFlowPolicy(seed=0), TensorStore(tmp_path / "tensors")
    rollouts = collect_reaching_rollouts(
        policy, [0, 1], GROUP, SCHEDULE, tensors, policy_version=0, generator=torch.Generator().manual_seed(1)
    )
    rows = [flow_update_rows(t, tensors, ReachingRobotPolicy(), policy_version=0) for t in rollouts]
    return policy, tensors, rollouts, rows


def _batch(rows, **collator_kwargs):
    return FlowUpdateCollator(reaching_observations, **collator_kwargs)([row for rows_of in rows for row in rows_of])


def _perturbed(policy: ReachingFlowPolicy, seed: int = 5) -> ReachingFlowPolicy:
    """The behavior policy with every weight moved, so ratios leave 1."""
    moved = ReachingFlowPolicy(seed=0)
    moved.load_state_dict(policy.state_dict())
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in moved.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    return moved


def _reference_log_densities(policy: ReachingFlowPolicy, batch) -> torch.Tensor:
    """float64 ``[N, K]``: each recorded transition ``x_k -> x_(k+1)`` under the sqrt_tau SDE written out here, time
    running ``1 - k/K`` from noise to action, mean ``x - Δ(v + (g²/2)(x + (1-τ)v)/τ)`` and std ``g√Δ``, scored by
    ``torch.distributions.Normal``."""
    states, steps = batch["flow_states"], SCHEDULE.num_steps
    conditioning = policy.encode_observation(batch["observations"])
    columns = []
    for k in range(steps):
        tau, delta = 1.0 - k / steps, 1.0 / steps
        x, following = states[:, k].double(), states[:, k + 1].double()
        times = torch.full((len(states),), tau, dtype=torch.float32)
        v = policy.velocity(states[:, k], times, conditioning).double()
        g = SCHEDULE.scale * tau**0.5
        mean = x - delta * (v + 0.5 * g**2 * (x + (1 - tau) * v) / tau)
        normal = torch.distributions.Normal(mean, g * delta**0.5)
        columns.append(normal.log_prob(following).flatten(1).sum(dim=1))
    return torch.stack(columns, dim=1)


def _clipped_surrogate_loss(evaluation: PolicyEvaluation, advantages: torch.Tensor) -> torch.Tensor:
    """PPO's clipped surrogate per transition, each taking its decision's advantage, averaged over counted units."""
    ratio = evaluation.log_ratios("behavior").exp()
    advantage = advantages[:, None]
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage)
    mask = evaluation.unit_mask.float()
    return -(surrogate * mask).sum() / mask.sum()


def test_the_contract_refuses_malformed_tensors(subtests):
    good = {
        "log_probs": torch.zeros(3, 4, 1),
        "behavior_log_probs": torch.zeros(3, 4, 1),
        "term_mask": torch.ones(3, 4, 1, dtype=torch.bool),
        "decision_mask": torch.ones(3, dtype=torch.bool),
        "old_log_probs": torch.zeros(3, 4, 1),
        "values": torch.zeros(3),
        "old_kl": torch.zeros(3, 4, 1),
    }
    padded = torch.tensor([True, True, False])
    cases = {
        "bf16 log_probs": ("log_probs", torch.zeros(3, 4, 1, dtype=torch.bfloat16), "log_probs must be fp32"),
        "units without terms": ("log_probs", torch.zeros(3, 4), r"must be \[N, U, E\]"),
        "behavior shape": ("behavior_log_probs", torch.zeros(3, 5, 1), "behavior_log_probs must be fp32"),
        "attached behavior": ("behavior_log_probs", torch.zeros(3, 4, 1, requires_grad=True), "carry no gradient"),
        "attached old": ("old_log_probs", torch.zeros(3, 4, 1, requires_grad=True), "carry no gradient"),
        "old shape": ("old_log_probs", torch.zeros(3, 4, 2), "old_log_probs must be fp32"),
        "kl dtype": ("old_kl", torch.zeros(3, 4, 1, dtype=torch.float64), "old_kl must be fp32"),
        "float mask": ("term_mask", torch.ones(3, 4, 1), "term_mask must be bool"),
        "decision mask per unit": (
            "decision_mask",
            torch.ones(3, 4, dtype=torch.bool),
            r"decision_mask must be bool \[3\]",
        ),
        "counted padding": ("decision_mask", padded, "counts a term of a padding decision"),
        "values per unit": ("values", torch.zeros(3, 4), r"values must be fp32 \[3\]"),
    }
    PolicyEvaluation(**good)
    for name, (field, value, message) in cases.items():
        with subtests.test(name), pytest.raises(ValueError, match=message):
            PolicyEvaluation(**(good | {field: value}))


def test_log_ratios_mask_before_the_exp():
    """A masked term holding NaN or inf adds nothing to its unit and takes a zero gradient at its log-prob, so it
    cannot poison the loss; a unit with no counted term has ratio 1."""
    log_probs = torch.tensor([[[-1.0, float("nan")]], [[float("inf"), float("nan")]]], requires_grad=True)
    behavior = torch.tensor([[[-1.5, 0.0]], [[0.0, -2.0]]])
    mask = torch.tensor([[[True, False]], [[False, False]]])
    evaluation = PolicyEvaluation(log_probs, behavior, mask, torch.ones(2, dtype=torch.bool))
    ratio = evaluation.log_ratios("behavior").exp()
    torch.testing.assert_close(ratio, torch.tensor([[0.5], [0.0]]).exp(), rtol=0, atol=0)
    ratio.sum().backward()
    assert torch.isfinite(log_probs.grad).all()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[[0.5, 0.0]], [[0.0, 0.0]]]).exp() * mask)


def test_log_ratios_sum_each_terms_difference_against_either_denominator():
    """A unit's log-ratio is the sum of its terms' differences, taken before the sum; the trainer's own scores divide
    only once they exist."""
    log_probs = torch.tensor([[[300.0, 200.000015], [1.0, 2.0]]])
    behavior = torch.tensor([[[300.0, 200.0], [0.5, 2.5]]])
    old = torch.tensor([[[299.0, 200.0], [1.0, 2.0]]])
    mask = torch.ones(1, 2, 2, dtype=torch.bool)
    evaluation = PolicyEvaluation(log_probs, behavior, mask, torch.ones(1, dtype=torch.bool), old_log_probs=old)
    assert torch.equal(evaluation.log_ratios("behavior"), (log_probs - behavior).sum(-1))
    assert float(evaluation.log_ratios("behavior")[0, 0]) != float(log_probs[0, 0].sum() - behavior[0, 0].sum())
    assert torch.equal(evaluation.log_ratios("trainer"), (log_probs - old).sum(-1))
    with pytest.raises(ValueError, match="'trainer' once old_log_probs are set"):
        PolicyEvaluation(log_probs, behavior, mask, torch.ones(1, dtype=torch.bool)).log_ratios("trainer")


def test_rows_carry_the_recorded_path_densities_and_input(recorded):
    _policy, tensors, rollouts, rows = recorded
    trajectory, its_rows = rollouts[1], rows[1]
    assert [row["decisions_to_end"] for row in its_rows] == [1, 0]
    for decision, row in zip(trajectory.decisions, its_rows, strict=True):
        record = decision.output.flow_trace
        assert torch.equal(row["flow_states"], torch.tensor(tensors.get(record.states)))
        assert torch.equal(row["rollout_log_probs"], torch.tensor(tensors.get(record.log_densities)))
        assert row["flow_states"].shape == (SCHEDULE.num_steps + 1, 2, 2)
        assert row["state"] == [
            *trajectory.transitions[decision.step_index].observation.state["position"],
            *trajectory.transitions[decision.step_index].observation.state["target"],
        ]
        assert row["schedule_fingerprint"] == SCHEDULE.fingerprint
        assert row["policy_fingerprints"] == decision.output.fingerprints and row["executed_steps"] == 2
    scored = sampled_decisions(trajectory, tensors)
    assert [d.decision_index for d, _ in scored] == [0, 1]
    for (_, densities), row in zip(scored, its_rows, strict=True):
        assert torch.equal(densities, row["rollout_log_probs"])


def test_rows_refuse_another_version_a_noise_free_path_and_a_changed_input(recorded):
    _policy, tensors, rollouts, _rows = recorded
    trajectory, adapter = rollouts[0], ReachingRobotPolicy()
    with pytest.raises(ValueError, match="sampled by policy version 0, not 1"):
        flow_update_rows(trajectory, tensors, adapter, policy_version=1)
    first = trajectory.decisions[0]
    noise_free = dataclasses.replace(
        first.output, flow_trace=dataclasses.replace(first.output.flow_trace, schedule_kind="zero", log_densities=None)
    )
    for decision, message in (
        (dataclasses.replace(first, output=noise_free), "recorded a deterministic trace, not a flow_sde one"),
        (dataclasses.replace(first, conditioning_digest="0" * 64), "hashes to"),
    ):
        changed = dataclasses.replace(trajectory, decisions=(decision, *trajectory.decisions[1:]))
        with pytest.raises(ValueError, match=message):
            flow_update_rows(changed, tensors, adapter, policy_version=0)
    with pytest.raises(ValueError, match="pass its TensorStore as tensors"):
        sampled_decisions(trajectory)


def test_outer_targets_follow_hand_computed_group_advantages(recorded):
    """Rewards (-1, 0, 2) and (3, 3, 0): group means 1/3 and 2, sample stds sqrt(7/3) and sqrt(3)."""
    _policy, _tensors, _rollouts, rows = recorded
    rewards = torch.tensor([-1.0, 0.0, 2.0, 3.0, 3.0, 0.0])
    by_hand = torch.tensor(
        [-4 / 3 / (7 / 3) ** 0.5, -1 / 3 / (7 / 3) ** 0.5, 5 / 3 / (7 / 3) ** 0.5, 3**-0.5, 3**-0.5, -2 * 3**-0.5]
    )
    advantages = group_relative_advantages(rewards, GROUP, "group", already_gathered=True)
    torch.testing.assert_close(advantages, by_hand, rtol=1e-4, atol=0)
    grpo = attach_group_advantages([[dict(row) for row in rows_of] for rows_of in rows], advantages)
    assert [row["advantages"] for row in grpo] == [a for a in advantages.tolist() for _ in range(2)]
    assert [row["trajectory_index"] for row in grpo] == [index for index in range(6) for _ in range(2)]
    ended = [index % 2 == 0 for index in range(6)]
    ppo = attach_gae_inputs([[dict(row) for row in rows_of] for rows_of in rows], rewards, ended)
    assert [(row["trajectory_index"], row["step_rewards"], row["terminated"]) for row in ppo] == [
        (index, [0.0, reward * last], ended[index]) for index, reward in enumerate(rewards.tolist()) for last in (0, 1)
    ]
    with pytest.raises(ValueError, match="one flag per rollout"):
        attach_gae_inputs(rows, rewards, ended[:5])
    with pytest.raises(ValueError, match=r"one value per rollout: \[6\]"):
        attach_group_advantages(rows, advantages[:4])


def test_rescoring_fresh_rollouts_gives_ratio_one(recorded):
    policy, _tensors, rollouts, rows = recorded
    batch = _batch(rows)
    evaluation = evaluate_flow_rows(policy, batch, schedule=SCHEDULE, fingerprints=reaching_fingerprints(policy))
    assert evaluation.log_probs.shape == (len(rollouts) * 2, SCHEDULE.num_steps, 1) and evaluation.unit_mask.all()
    torch.testing.assert_close(
        evaluation.log_ratios("behavior"), torch.zeros_like(evaluation.log_probs[..., 0]), rtol=0, atol=1e-5
    )


def test_scores_follow_an_independent_float64_transition(recorded):
    """On a policy the rollouts did not come from, where every ratio leaves 1."""
    policy, _tensors, _rollouts, rows = recorded
    moved, batch = _perturbed(policy), _batch(rows)
    evaluation = evaluate_flow_rows(moved, batch, schedule=SCHEDULE, fingerprints=reaching_fingerprints(policy))
    with torch.no_grad():
        reference = _reference_log_densities(moved, batch)
    assert (evaluation.log_ratios("behavior").abs() > 0.05).float().mean() > 0.5
    torch.testing.assert_close(evaluation.log_probs[..., 0].double(), reference, rtol=0, atol=2e-4)
    evaluation.log_probs.sum().backward()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in [*moved.encoder.parameters(), *moved.velocity_net.parameters()]
    )


class _CountingPolicy(ReachingFlowPolicy):
    """Counts the module's forward calls."""

    def __init__(self):
        super().__init__(seed=0)
        self.forwards = 0
        self.register_forward_pre_hook(lambda *_: setattr(self, "forwards", self.forwards + 1))


class _VelocityBypassesCall(ReachingFlowPolicy):
    def velocity(self, noisy_actions, timesteps, conditioning):
        return self.forward(noisy_actions=noisy_actions, timesteps=timesteps, conditioning=conditioning)


class _EncodesTwice(ReachingFlowPolicy):
    def encode_observation(self, observations):
        self(state=observations["state"])
        return self(state=observations["state"])


class _ValuesBypassCall(ReachingFlowPolicy):
    def state_values(self, conditioning):
        return self.value_head(conditioning).squeeze(-1)


class _PositionalVelocity(ReachingFlowPolicy):
    def velocity(self, noisy_actions, timesteps, conditioning):
        return self(None, noisy_actions, timesteps, conditioning)


def _cast_like_fsdp2(module: nn.Module) -> nn.Module:
    """Prepends the bf16 cast of floating forward inputs that FSDP2's ``cast_forward_inputs`` applies."""

    def cast(_module, args, kwargs):
        def to_bf16(value):
            return value.to(torch.bfloat16) if isinstance(value, torch.Tensor) and value.is_floating_point() else value

        return tuple(map(to_bf16, args)), {name: to_bf16(value) for name, value in kwargs.items()}

    module.register_forward_pre_hook(cast, prepend=True, with_kwargs=True)
    return module


def test_each_method_runs_as_one_call_of_the_module(recorded):
    policy, _tensors, _rollouts, rows = recorded
    batch, fingerprints = _batch(rows), reaching_fingerprints(policy)
    counting = _CountingPolicy()
    evaluate_flow_rows(counting, batch, schedule=SCHEDULE, fingerprints=fingerprints, with_values=True)
    assert counting.forwards == 1 + SCHEDULE.num_steps + 1
    for broken, message in (
        (_VelocityBypassesCall(seed=0), "velocity ran 0 forwards of the module"),
        (_EncodesTwice(seed=0), "encode_observation ran 2 forwards"),
        (_ValuesBypassCall(seed=0), "state_values ran 0 forwards"),
        (_PositionalVelocity(seed=0), r"velocity passed the module \{'noisy_actions': None, 'timesteps': None\}"),
        (_cast_like_fsdp2(ReachingFlowPolicy(seed=0)), "'timesteps': torch.bfloat16"),
    ):
        with pytest.raises(ValueError, match=message):
            evaluate_flow_rows(broken, batch, schedule=SCHEDULE, fingerprints=fingerprints, with_values=True)


def test_rows_sampled_otherwise_are_refused(recorded, subtests):
    policy, _tensors, _rollouts, rows = recorded
    batch, fingerprints = _batch(rows), reaching_fingerprints(policy)
    other_files = {
        name: dataclasses.replace(fingerprints, **{name: "f" * 64})
        for name in ("checkpoint", "processor", "normalization")
    }
    times = batch["flow_times"].clone()
    times[2, 1] += 1e-3
    diffusion = batch["flow_diffusion"].clone()
    diffusion[3, 0] *= 1.01
    cases = {
        "schedule": ({"schedule": FlowSdeSchedule("sqrt_tau", 0.5, 4)}, batch, "was sampled under schedule"),
        "grid": ({}, batch | {"flow_times": times}, "record different flow_times"),
        "diffusion": ({}, batch | {"flow_diffusion": diffusion}, "record different flow_diffusion"),
        "shared grid": ({}, batch | {"flow_times": batch["flow_times"] * 0.9}, "the trace was sampled under schedule"),
        **{name: ({"fingerprints": files}, batch, f"another {name} than") for name, files in other_files.items()},
    }
    for name, (override, scored, message) in cases.items():
        with subtests.test(name), pytest.raises(ValueError, match=message):
            evaluate_flow_rows(policy, scored, **({"schedule": SCHEDULE, "fingerprints": fingerprints} | override))


def test_padding_decisions_are_masked_and_change_neither_loss_nor_gradient(recorded):
    policy, _tensors, _rollouts, rows = recorded
    moved, fingerprints = _perturbed(policy), reaching_fingerprints(policy)
    advantages = torch.linspace(-1.0, 1.0, 6)
    with_targets = attach_group_advantages(rows, advantages)
    results = []
    for padded in (None, len(with_targets) + 3):
        moved.zero_grad()
        batch = FlowUpdateCollator(reaching_observations, decisions_per_batch=padded)(with_targets)
        evaluation = evaluate_flow_rows(moved, batch, schedule=SCHEDULE, fingerprints=fingerprints)
        loss = _clipped_surrogate_loss(evaluation, batch["advantages"])
        loss.backward()
        results.append((evaluation, loss.detach(), [p.grad.clone() for p in moved.parameters() if p.grad is not None]))
    (plain, plain_loss, plain_grads), (padded, padded_loss, padded_grads) = results
    assert padded.unit_mask.shape == (len(with_targets) + 3, SCHEDULE.num_steps)
    assert padded.unit_mask[: len(with_targets)].all() and not padded.unit_mask[len(with_targets) :].any()
    torch.testing.assert_close(padded_loss, plain_loss)
    assert len(plain_grads) == len(list(moved.encoder.parameters())) + len(list(moved.velocity_net.parameters()))
    for padded_grad, plain_grad in zip(padded_grads, plain_grads, strict=True):
        torch.testing.assert_close(padded_grad, plain_grad)
    with pytest.raises(ValueError, match="over its decisions_per_batch of 2"):
        FlowUpdateCollator(reaching_observations, decisions_per_batch=2)(with_targets)


def test_values_read_the_pre_action_state_alone(recorded):
    policy, _tensors, _rollouts, rows = recorded
    batch, fingerprints = _batch(rows), reaching_fingerprints(policy)
    values = evaluate_flow_rows(policy, batch, schedule=SCHEDULE, fingerprints=fingerprints, with_values=True).values
    assert values.dtype == torch.float32 and values.shape == (len(batch["decision_mask"]),)
    other_path = batch | {"flow_states": batch["flow_states"] + 0.5}
    evaluation = evaluate_flow_rows(policy, other_path, schedule=SCHEDULE, fingerprints=fingerprints, with_values=True)
    assert torch.equal(evaluation.values, values)
    other_state = batch | {"observations": {"state": batch["observations"]["state"] + 0.5}}
    moved = evaluate_flow_rows(policy, other_state, schedule=SCHEDULE, fingerprints=fingerprints, with_values=True)
    assert not torch.allclose(moved.values, values)


@pytest.fixture
def single_rank_gloo(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_fsdp2_casting_forward_inputs_is_refused_and_an_uncast_wrap_scores_like_the_module(recorded, single_rank_gloo):
    policy, _tensors, _rollouts, rows = recorded
    batch, fingerprints = _batch(rows), reaching_fingerprints(policy)
    plain = _perturbed(policy)
    reference = evaluate_flow_rows(plain, batch, schedule=SCHEDULE, fingerprints=fingerprints).log_probs
    reference.sum().backward()

    def wrapped(mp_policy):
        module = _perturbed(policy)
        fully_shard(module, mesh=single_rank_gloo, mp_policy=mp_policy)
        return module

    casting = wrapped(MixedPrecisionPolicy(param_dtype=torch.bfloat16, cast_forward_inputs=True))
    with pytest.raises(ValueError, match="'noisy_actions': torch.bfloat16, 'timesteps': torch.bfloat16"):
        evaluate_flow_rows(casting, batch, schedule=SCHEDULE, fingerprints=fingerprints)
    uncast = wrapped(MixedPrecisionPolicy(param_dtype=torch.bfloat16, cast_forward_inputs=False))
    received = []
    uncast.register_forward_pre_hook(
        lambda _m, _a, kwargs: received.append(kwargs["timesteps"].clone()) if "timesteps" in kwargs else None,
        with_kwargs=True,
    )
    assert torch.isfinite(
        evaluate_flow_rows(uncast, batch, schedule=SCHEDULE, fingerprints=fingerprints).log_probs
    ).all()
    assert torch.equal(
        torch.stack(received), torch.tensor(SCHEDULE.start_times)[:, None].expand(-1, len(batch["decision_mask"]))
    )
    full = wrapped(MixedPrecisionPolicy())
    log_probs = evaluate_flow_rows(full, batch, schedule=SCHEDULE, fingerprints=fingerprints).log_probs
    torch.testing.assert_close(log_probs, reference)
    log_probs.sum().backward()
    for (name, sharded), unsharded in zip(full.named_parameters(), plain.parameters(), strict=True):
        if name.startswith("value_head"):
            assert sharded.grad is None and unsharded.grad is None
        else:
            torch.testing.assert_close(sharded.grad.full_tensor(), unsharded.grad)


def test_the_known_optimum_earns_the_most_reward():
    targets = reaching_targets(list(range(64)))
    optimal = run_reaching(targets, optimal_reaching_actions(targets))
    assert optimal.shape == (64, HORIZON + 1, 2)
    torch.testing.assert_close(
        reaching_reward(optimal[:, -1], targets), torch.zeros(64, dtype=torch.float64), rtol=0, atol=1e-12
    )
    untrained = expected_reaching_reward(ReachingFlowPolicy(seed=0), list(range(64)), 8, SCHEDULE, seed=0)
    assert untrained < -0.4


def _grpo_reference_rounds(policy: ReachingFlowPolicy, rounds: int, sign: float, root) -> None:
    """A reference check, not the trainer: each round collects 8 groups of 8 rollouts into the store, builds their rows
    with Halo's group-relative advantages (times ``sign``), and takes two epochs of Adam steps on the clipped
    per-transition surrogate the evaluator's ratios give."""
    tensors, adapter = TensorStore(root), ReachingRobotPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(0)
    collator = FlowUpdateCollator(reaching_observations)
    for version in range(rounds):
        fingerprints = reaching_fingerprints(policy)
        seeds = list(range(8 * version, 8 * version + 8))
        rollouts = collect_reaching_rollouts(
            policy, seeds, 8, SCHEDULE, tensors, policy_version=version, generator=generator
        )
        flat = [trajectory for members in group_rollouts(rollouts) for trajectory in members]
        rewards = torch.tensor([recorded_reaching_reward(trajectory) for trajectory in flat])
        advantages = sign * group_relative_advantages(rewards, 8, "group", already_gathered=True)
        rows = attach_group_advantages(
            [flow_update_rows(t, tensors, adapter, policy_version=version) for t in flat], advantages
        )
        for _ in range(2):
            order = torch.randperm(len(rows), generator=generator).tolist()
            for start in range(0, len(rows), 32):
                batch = collator([rows[index] for index in order[start : start + 32]])
                evaluation = evaluate_flow_rows(policy, batch, schedule=SCHEDULE, fingerprints=fingerprints)
                optimizer.zero_grad()
                _clipped_surrogate_loss(evaluation, batch["advantages"]).backward()
                optimizer.step()


@pytest.mark.parametrize(("sign", "rounds"), [(1.0, 25), (-1.0, 10)], ids=["advantages", "negated"])
def test_flow_sde_grpo_reference_loop_raises_expected_reward(sign, rounds, tmp_path):
    """On held-out targets the untrained policy earns about -0.63 of the optimum's 0. Following the advantages must
    close at least 40% of that gap; negating them must lose reward, so the gain comes from the advantages."""
    policy, held_out = ReachingFlowPolicy(seed=0), list(range(10_000, 10_016))
    before = expected_reaching_reward(policy, held_out, 64, SCHEDULE, seed=123)
    _grpo_reference_rounds(policy, rounds, sign, tmp_path / "tensors")
    after = expected_reaching_reward(policy, held_out, 64, SCHEDULE, seed=123)
    if sign > 0:
        assert after > 0.6 * before, (before, after)
    else:
        assert after < before - 0.1, (before, after)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
