"""Flow-SDE GRPO and PPO through ContinuousPolicyTrainer on the target-reaching toy: a just-sampled trace scores at
ratio 1 and a resampled path or a flipped drift fails the parity gate, padding counts nothing, the recorded and frozen
likelihoods never change and a resume replays the update, a path unit sums its transitions, the reference KL is the
closed form, the snapshot holds the flow settings, two gloo ranks under FSDP2 keep the velocity's inputs fp32 and log
one rank's loss, and the toy's expected reward rises under GRPO and under PPO."""

import copy
import datetime
import json
import os
import pickle
from functools import partial
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from halo.configs.continuous_policy import ContinuousPolicyConfig, LogprobLevel
from halo.distributed import fsdp, mesh
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.artifacts import TensorStore
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.rl.command_flow_evaluation import CommandFlowSdeEvaluator
from halo.robotics.rl.flow_evaluation import FlowSdeEvaluator, evaluate_flow_rows
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_bootstrap_row, flow_update_rows
from halo.robotics.rl.gem4_evaluation import Gem4GaussianEvaluator
from halo.robotics.rl.outer_targets import attach_gae_inputs, attach_group_advantages
from halo.robotics.rl.recorded_likelihoods import verify_behavior_policy
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.trainers.continuous_policy.behavior_snapshot import SNAPSHOT_FILE
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from halo.trainers.continuous_policy.value_targets import attach_value_targets
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config
from tests.common.target_reaching import (
    ReachingFlowPolicy,
    ReachingRobotPolicy,
    collect_reaching_rollouts,
    expected_reaching_reward,
    reaching_fingerprints,
    reaching_observations,
    recorded_reaching_reward,
)

SCHEDULE = FlowSdeSchedule("sqrt_tau", 0.4, 4)
GROUP = 4
BATCH = 4
NUMERICS = {"dtype": "float32", "batch_size": 8}
PG_TIMEOUT = datetime.timedelta(seconds=180)


def _rollouts(policy, root: Path, *, seeds=(0, 1), group=GROUP, version=0, seed=1, numerics=None):
    tensors = TensorStore(root / "tensors")
    rollouts = collect_reaching_rollouts(
        policy,
        list(seeds),
        group,
        SCHEDULE,
        tensors,
        policy_version=version,
        generator=torch.Generator().manual_seed(seed),
        numerics=numerics,
    )
    return tensors, [trajectory for members in group_rollouts(rollouts) for trajectory in members]


def _grpo_rows(tensors, trajectories, *, version=0, sign=1.0) -> list[dict]:
    rewards = torch.tensor([recorded_reaching_reward(trajectory) for trajectory in trajectories])
    size = len(trajectories) // len({trajectory.episode.episode_id for trajectory in trajectories})
    advantages = sign * group_relative_advantages(rewards, size, "group", already_gathered=True)
    rows = [flow_update_rows(t, tensors, ReachingRobotPolicy(), policy_version=version) for t in trajectories]
    return attach_group_advantages(rows, advantages)


def _ppo_rows(tensors, trajectories, *, version=0, terminated=None) -> list[dict]:
    """The rows of every rollout, each ended for good unless ``terminated`` says otherwise."""
    rewards = torch.tensor([recorded_reaching_reward(trajectory) for trajectory in trajectories])
    rows = [flow_update_rows(t, tensors, ReachingRobotPolicy(), policy_version=version) for t in trajectories]
    return attach_gae_inputs(rows, rewards, terminated or [True] * len(trajectories))


def _config(root: Path, **overrides) -> ContinuousPolicyConfig:
    settings = {
        "output_dir": str(root / "run"),
        "use_cpu": True,
        "bf16": False,
        "per_device_train_batch_size": BATCH,
        "max_steps": 2,
        "logging_steps": 1,
        "learning_rate": 3e-3,
        "lr_scheduler_type": "constant",
        "save_strategy": "no",
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 0,
    }
    return ContinuousPolicyConfig(**(settings | overrides))


def _trainer(
    policy, rows, config, *, fingerprints=None, reference=None, parallelism=None, bootstrap_rows=()
) -> ContinuousPolicyTrainer:
    return ContinuousPolicyTrainer(
        model=policy,
        args=config,
        train_dataset=rows,
        data_collator=FlowUpdateCollator(
            reaching_observations, decisions_per_batch=config.per_device_train_batch_size
        ),
        parallelism_config=parallelism or ParallelismConfig(),
        evaluator=FlowSdeEvaluator(SCHEDULE, fingerprints or reaching_fingerprints(policy)),
        reference_model=reference,
        value_bootstrap_rows=bootstrap_rows,
    )


def _moved(policy: ReachingFlowPolicy, scale: float = 0.05, seed: int = 5) -> ReachingFlowPolicy:
    moved = copy.deepcopy(policy)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in moved.parameters():
            parameter.add_(scale * torch.randn(parameter.shape, generator=generator))
    return moved


def _path_log_densities(policy, rows) -> torch.Tensor:
    batch = FlowUpdateCollator(reaching_observations)(rows)
    with torch.no_grad():
        evaluation = evaluate_flow_rows(
            policy, batch, schedule=SCHEDULE, fingerprints=rows[0]["policy_fingerprints"], level="path"
        )
    return evaluation.unit_sums(evaluation.log_probs)[:, 0]


def _losses(history: list[dict]) -> list[dict]:
    return [entry for entry in history if "loss" in entry]


def test_every_likelihood_unit_belongs_to_one_evaluator_and_a_level_it_lacks_is_refused(tmp_path):
    levels = (
        *Gem4GaussianEvaluator.LOGPROB_LEVELS,
        *FlowSdeEvaluator.LOGPROB_LEVELS,
        *CommandFlowSdeEvaluator.LOGPROB_LEVELS,
    )
    assert sorted(levels) == sorted(get_args(LogprobLevel))
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    assert _trainer(policy, rows, _config(tmp_path)).logprob_level == "transition"
    with pytest.raises(ValueError, match="logprob_level='chunk' is no likelihood unit FlowSdeEvaluator scores"):
        _trainer(policy, rows, _config(tmp_path, logprob_level="chunk"))
    with pytest.raises(ValueError, match="per transition or per path, not per 'chunk'"):
        FlowSdeEvaluator(SCHEDULE, reaching_fingerprints(policy)).row_units(rows[0], "chunk")
    for gaussian_only in ({"action_std": 0.2}, {"mask_constant_action_dims": False}):
        with pytest.raises(ValueError, match=next(iter(gaussian_only))):
            _trainer(policy, rows, _config(tmp_path, **gaussian_only))


@pytest.mark.parametrize("level", ["transition", "path"])
def test_a_just_sampled_trace_scores_at_ratio_one_and_the_update_follows_the_advantages(tmp_path, level):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    before = _path_log_densities(policy, rows)
    trainer = _trainer(policy, rows, _config(tmp_path, logprob_level=level, max_steps=4))
    trainer.train()
    first = _losses(trainer.state.log_history)[0]
    assert (first["ratio"], first["approx_kl"], first["rollout_gap"], first["refused_units"]) == (1.0, 0.0, 0.0, 0.0)
    after = _path_log_densities(policy, rows)
    advantages = torch.tensor([row["advantages"] for row in rows])
    assert float((advantages * (after - before)).sum()) > 0


def test_a_path_unit_sums_its_transitions_log_ratios(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    batch = FlowUpdateCollator(reaching_observations, decisions_per_batch=20)(_grpo_rows(tensors, trajectories))
    moved, fingerprints = _moved(policy), reaching_fingerprints(policy)
    transitions = evaluate_flow_rows(moved, batch, schedule=SCHEDULE, fingerprints=fingerprints)
    path = evaluate_flow_rows(moved, batch, schedule=SCHEDULE, fingerprints=fingerprints, level="path")
    assert transitions.unit_mask.shape == (20, SCHEDULE.num_steps) and path.unit_mask.shape == (20, 1)
    assert torch.equal(path.log_ratios("behavior")[:, 0], transitions.log_ratios("behavior").sum(-1))
    evaluator = FlowSdeEvaluator(SCHEDULE, fingerprints)
    assert torch.equal(evaluator.unit_mask(batch, "transition"), transitions.unit_mask)
    assert torch.equal(evaluator.unit_mask(batch, "path"), path.unit_mask)
    rows = _grpo_rows(tensors, trajectories)
    assert {evaluator.row_units(row, "transition") for row in rows} == {SCHEDULE.num_steps}
    assert {evaluator.row_units(row, "path") for row in rows} == {1}
    assert (path.log_ratios("behavior").abs() > 0.05).any() and not path.unit_mask[16:].any()


class _FlippedDrift(ReachingFlowPolicy):
    """The same weights with the velocity's sign flipped, so every transition's mean moves the other way."""

    def forward(self, state=None, noisy_actions=None, timesteps=None, conditioning=None, value=False):
        output = super().forward(state, noisy_actions, timesteps, conditioning, value)
        return -output if noisy_actions is not None else output


def test_a_resampled_path_or_a_flipped_drift_fails_the_parity_gate(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    other_tensors, other = _rollouts(policy, tmp_path / "other", seed=2)
    resampled = [dict(row) for row in rows]
    for row, fresh in zip(resampled, _grpo_rows(other_tensors, other), strict=True):
        row["flow_states"] = fresh["flow_states"]
    with pytest.raises(ValueError, match="nats per transition"):
        _trainer(policy, resampled, _config(tmp_path)).train()
    flipped = _FlippedDrift(seed=0)
    flipped.load_state_dict(policy.state_dict())
    with pytest.raises(ValueError, match="nats per transition"):
        _trainer(flipped, [dict(row) for row in rows], _config(tmp_path)).train()


def test_padding_decisions_change_neither_the_loss_nor_its_gradient(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    trainer = _trainer(policy, rows, _config(tmp_path))
    trainer._score_before_update(rows)
    moved = _moved(policy, scale=0.01)
    results = []
    for padded in (None, BATCH + 3):
        moved.zero_grad()
        batch = FlowUpdateCollator(reaching_observations, decisions_per_batch=padded)(rows[:BATCH])
        loss = trainer.compute_loss(moved, batch)
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in moved.parameters() if p.grad is not None]))
    (loss, grads), (padded_loss, padded_grads) = results
    assert float(loss) != 0.0
    torch.testing.assert_close(padded_loss, loss, rtol=1e-6, atol=0)
    for padded_grad, grad in zip(padded_grads, grads, strict=True):
        torch.testing.assert_close(padded_grad, grad, rtol=1e-5, atol=1e-9)


def test_recorded_and_frozen_likelihoods_never_change_and_a_resume_replays_the_update(tmp_path):
    """Under the trainer's own denominator: the snapshot freezes the first policy's scores, a resume reads them back
    though its partly trained weights score otherwise, and the resumed steps log what the uninterrupted ones did."""
    start = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(start, tmp_path)
    recorded = [row["rollout_log_probs"].clone() for row in _grpo_rows(tensors, trajectories)]
    settings = {"old_log_prob_source": "trainer", "max_steps": 3, "save_strategy": "steps", "save_steps": 1}
    whole = copy.deepcopy(start)
    rows = _grpo_rows(tensors, trajectories)
    first = _trainer(whole, rows, _config(tmp_path, **settings), fingerprints=reaching_fingerprints(start))
    first.train()
    frozen = [row["old_log_probs"] for row in json.loads((tmp_path / "run" / SNAPSHOT_FILE).read_text())["rows"]]
    initial = _path_log_densities(start, rows)
    assert torch.allclose(torch.tensor(frozen).sum(-1), initial, rtol=0, atol=1e-5)
    assert all(torch.equal(row["rollout_log_probs"], kept) for row, kept in zip(rows, recorded, strict=True))
    reread = _grpo_rows(tensors, trajectories)
    assert all(torch.equal(row["rollout_log_probs"], kept) for row, kept in zip(reread, recorded, strict=True))

    resumed_rows = _grpo_rows(tensors, trajectories)
    resumed = _trainer(
        copy.deepcopy(start),
        resumed_rows,
        _config(tmp_path, **settings, output_dir=str(tmp_path / "resumed")),
        fingerprints=reaching_fingerprints(start),
    )
    resumed.train(resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1"))
    assert [row["old_log_probs"] for row in resumed_rows] == frozen
    partly_trained = ReachingFlowPolicy(seed=0)
    checkpoint = tmp_path / "run" / "checkpoint-1"
    partly_trained.load_state_dict(load_file(checkpoint / "model.safetensors"))
    assert not torch.allclose(_path_log_densities(partly_trained, rows), initial, atol=1e-4)
    assert len(_losses(first.state.log_history)) == 3
    assert _losses(resumed.state.log_history) == _losses(first.state.log_history)


def _float64_transition_means(policy: ReachingFlowPolicy, batch) -> torch.Tensor:
    """float64 ``[N, K, *latent]``: each recorded state's sqrt_tau transition mean ``x - Δ(v + (g²/2)(x + (1-τ)v)/τ)``
    written out here."""
    states, steps = batch["flow_states"].double(), SCHEDULE.num_steps
    with torch.no_grad():
        conditioning = policy.encode_observation(batch["observations"])
        means = []
        for k in range(steps):
            tau, delta = 1.0 - k / steps, 1.0 / steps
            x = states[:, k]
            times = torch.full((len(x),), tau, dtype=torch.float32)
            v = policy.velocity(x.float(), times, conditioning).double()
            g = SCHEDULE.scale * tau**0.5
            means.append(x - delta * (v + 0.5 * g**2 * (x + (1 - tau) * v) / tau))
    return torch.stack(means, dim=1)


def test_the_reference_kl_is_the_closed_form_transition_kl_and_pulls_toward_the_reference(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)[:BATCH]
    reference, fingerprints = _moved(policy), reaching_fingerprints(policy)
    batch = FlowUpdateCollator(reaching_observations)(rows)
    evaluator = FlowSdeEvaluator(SCHEDULE, fingerprints)
    itself = evaluator.reference_means(policy, batch)
    assert torch.equal(
        evaluate_flow_rows(
            policy, batch | {"reference_means": itself}, schedule=SCHEDULE, fingerprints=fingerprints
        ).reference_kl,
        torch.zeros(BATCH, 4, 1),
    )
    means = evaluator.reference_means(reference, batch)
    torch.testing.assert_close(means.double(), _float64_transition_means(reference, batch), rtol=0, atol=1e-5)
    evaluation = evaluate_flow_rows(
        policy, batch | {"reference_means": means}, schedule=SCHEDULE, fingerprints=fingerprints
    )
    stds = torch.tensor([g * SCHEDULE.step_size**0.5 for g in SCHEDULE.diffusion_scales], dtype=torch.float64)
    own = _float64_transition_means(policy, batch)
    by_hand = ((own - means.double()).flatten(2).square().sum(-1) / (2 * stds.square()))[..., None]
    torch.testing.assert_close(evaluation.reference_kl.double(), by_hand, rtol=1e-4, atol=0)

    config = _config(tmp_path, kl_coef=0.5)
    trainer = _trainer(policy, rows, config, reference=reference)
    trainer._score_before_update(rows)
    trainer._attach_reference_means(rows)
    assert torch.equal(torch.stack([row["reference_means"] for row in rows]), means)
    for row in rows:
        row["advantages"] = 0.0
    scored = FlowUpdateCollator(reaching_observations)(rows)
    loss = trainer.compute_loss(policy, scored)
    kl = evaluation.unit_sums(evaluation.reference_kl)
    torch.testing.assert_close(loss, 0.5 * kl.sum() / kl.numel(), rtol=1e-6, atol=0)
    loss.backward()
    with torch.no_grad():
        for parameter in policy.parameters():
            if parameter.grad is not None:
                parameter.sub_(1e-4 * parameter.grad)
    closer = evaluate_flow_rows(policy, scored, schedule=SCHEDULE, fingerprints=fingerprints)
    assert float(closer.unit_sums(closer.reference_kl).sum()) < float(kl.sum())


def test_the_reference_is_read_exactly_when_kl_coef_is_set(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    with pytest.raises(ValueError, match="kl_coef=0.5 with no reference_model"):
        _trainer(policy, rows, _config(tmp_path, kl_coef=0.5))
    with pytest.raises(ValueError, match="kl_coef=0.0 with a reference_model"):
        _trainer(policy, rows, _config(tmp_path), reference=_moved(policy))
    with pytest.raises(ValueError, match="Gem4GaussianEvaluator has no closed-form KL to a reference policy"):
        Gem4GaussianEvaluator().reference_means(policy, {})
    with pytest.raises(
        ValueError, match="reference_model holds .*float32.* and the policy computes in torch.bfloat16"
    ):
        _trainer(policy, rows, _config(tmp_path, kl_coef=0.5, bf16=True), reference=_moved(policy))
    trainer = _trainer(policy, rows, _config(tmp_path, kl_coef=0.5), reference=_moved(policy))
    trainer._score_before_update(rows)
    with pytest.raises(ValueError, match="holds no reference_means, so its loss would leave out the KL"):
        trainer.compute_loss(policy, FlowUpdateCollator(reaching_observations)(rows[:BATCH]))


def test_the_kl_alone_takes_a_step_weighs_each_rollout_alike_under_trajectory_and_is_0_at_the_reference(tmp_path):
    """Every advantage 0: the KL is the step's only gradient, so the step applies; under trajectory weights its loss is
    the weighted KL; against a reference equal to the starting weights the first step logs a KL of exactly 0."""
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    for row in rows:
        row["advantages"] = 0.0
    itself = _trainer(
        copy.deepcopy(policy), rows, _config(tmp_path, kl_coef=0.5, max_steps=1), reference=copy.deepcopy(policy)
    )
    itself.train()
    assert _losses(itself.state.log_history)[0]["reference_kl"] == 0.0
    pulled = _trainer(
        copy.deepcopy(policy),
        [dict(row) for row in rows],
        _config(
            tmp_path,
            kl_coef=0.5,
            max_steps=2,
            learning_rate=1e-4,
            per_device_train_batch_size=len(rows),
            output_dir=str(tmp_path / "pulled"),
        ),
        fingerprints=reaching_fingerprints(policy),
        reference=_moved(policy, scale=0.02),
    )
    pulled.train()
    first, second = _losses(pulled.state.log_history)
    assert first["skipped_step"] == second["skipped_step"] == 0.0
    assert second["reference_kl"] < first["reference_kl"]
    reference = _moved(policy)
    rows = _grpo_rows(tensors, trajectories)[:BATCH]
    del rows[-1]
    config = _config(tmp_path, kl_coef=0.5, loss_reduction="trajectory")
    trainer = _trainer(policy, rows, config, reference=reference)
    trainer._score_before_update(rows)
    trainer._attach_reference_means(rows)
    weights = torch.tensor([0.5, 1.5, 2.0])
    for row, weight in zip(rows, weights.tolist(), strict=True):
        row |= {"advantages": 0.0, "unit_weight": weight}
    batch = FlowUpdateCollator(reaching_observations)(rows)
    evaluation = evaluate_flow_rows(policy, batch, schedule=SCHEDULE, fingerprints=reaching_fingerprints(policy))
    kl = evaluation.unit_sums(evaluation.reference_kl)
    expected = 0.5 * (weights[:, None] * kl).sum() / kl.numel()
    torch.testing.assert_close(trainer.compute_loss(policy, batch), expected, rtol=1e-6, atol=0)


def test_a_resumed_kl_update_logs_the_uninterrupted_one(tmp_path):
    """The reference means are computed again on a resume, never stored, and come out the same."""
    start = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(start, tmp_path)
    reference, fingerprints = _moved(start, scale=0.02), reaching_fingerprints(start)
    settings = {"kl_coef": 0.5, "max_steps": 3, "save_strategy": "steps", "save_steps": 1}
    whole = _trainer(
        copy.deepcopy(start),
        _grpo_rows(tensors, trajectories),
        _config(tmp_path, **settings),
        fingerprints=fingerprints,
        reference=reference,
    )
    whole.train()
    resumed = _trainer(
        copy.deepcopy(start),
        _grpo_rows(tensors, trajectories),
        _config(tmp_path, **settings, output_dir=str(tmp_path / "resumed")),
        fingerprints=fingerprints,
        reference=reference,
    )
    resumed.train(resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1"))
    logged = _losses(whole.state.log_history)
    assert len(logged) == 3 and all(entry["reference_kl"] > 0 for entry in logged)
    assert _losses(resumed.state.log_history) == logged


def test_ppo_continues_a_horizon_cut_rollout_from_the_critics_value_at_its_last_observation(tmp_path):
    """Under truncation: bootstrap a rollout its horizon cut continues from the critic's value at the observation it
    stopped on, read from a value-only row through the trainer's own forward; the returns are frozen with it, and a cut
    rollout with no such row raises."""
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    terminated = [trajectory.termination.reason == "success" for trajectory in trajectories]
    assert not all(terminated)
    rows = _ppo_rows(tensors, trajectories, terminated=terminated)
    bootstrap = [
        {**flow_bootstrap_row(trajectory, ReachingRobotPolicy()), "trajectory_index": index}
        for index, trajectory in enumerate(trajectories)
        if not terminated[index]
    ]
    final = [
        trajectory.final_observation.state for trajectory in trajectories if trajectory.termination.reason != "success"
    ]
    assert [row["state"] for row in bootstrap] == [[*state["position"], *state["target"]] for state in final]
    collated = FlowUpdateCollator(reaching_observations, decisions_per_batch=BATCH)(bootstrap[:2])
    assert set(collated) == {"observations", "decision_mask"} and collated["decision_mask"].tolist() == [
        True,
        True,
    ] + [False] * (BATCH - 2)
    with pytest.raises(ValueError, match="decision rows and value-only rows in one batch"):
        FlowUpdateCollator(reaching_observations)([rows[0], bootstrap[0]])
    config = _config(tmp_path, advantage_estimator="value", max_steps=2)
    with pytest.raises(ValueError, match="ran out its horizon and has no bootstrap value"):
        _trainer(policy, _ppo_rows(tensors, trajectories, terminated=terminated), config).train()
    trainer = _trainer(policy, rows, config, bootstrap_rows=bootstrap)
    by_trainer = trainer._bootstrap_values()
    with torch.no_grad():
        direct = policy.state_values(policy.encode_observation(reaching_observations(bootstrap)))
    torch.testing.assert_close(
        torch.tensor([by_trainer[row["trajectory_index"]] for row in bootstrap]), direct, rtol=0, atol=1e-6
    )
    trainer.train()
    frozen = json.loads((tmp_path / "run" / SNAPSHOT_FILE).read_text())["rows"]
    expected = [dict(row) for row in _ppo_rows(tensors, trajectories, terminated=terminated)]
    attach_value_targets(
        expected,
        [record["old_values"] for record in frozen],
        by_trainer,
        discount=config.discount,
        gae_lambda=config.gae_lambda,
        discount_unit=config.discount_unit,
        truncation="bootstrap",
    )
    assert [record["returns"] for record in frozen] == [row["returns"] for row in expected]


def _float64_returns(rows, values, bootstrap, *, discount, gae_lambda) -> list[float]:
    """PPO's returns written out here: per rollout, from its last decision back, a decision of ``m`` executed steps
    earns its steps' rewards discounted within it and discounts the next value by ``discount**m``; a terminated
    rollout ends at 0 and a cut one at its bootstrap value."""
    returns = [0.0] * len(rows)
    for rollout in {row["trajectory_index"] for row in rows}:
        order = sorted(
            (index for index, row in enumerate(rows) if row["trajectory_index"] == rollout),
            key=lambda index: rows[index]["decisions_to_end"],
        )
        terminated = rows[order[0]]["terminated"]
        next_value, running = (0.0 if terminated else bootstrap[rollout]), 0.0
        for index in order:
            steps = rows[index]["step_rewards"]
            earned = sum(reward * discount**step for step, reward in enumerate(steps))
            delta = earned + discount ** len(steps) * next_value - values[index]
            running = delta + discount ** len(steps) * gae_lambda * running
            returns[index] = running + values[index]
            next_value = values[index]
    return returns


def test_ppo_targets_follow_each_decisions_executed_steps_and_how_its_rollout_ended(tmp_path):
    """One rollout ends for good on a short last chunk, one runs out its horizon and continues from the critic's value
    where it stopped, the rest end for good at the horizon: the snapshot's returns are GAE's over each decision's
    executed steps, in float64 here."""
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = [flow_update_rows(t, tensors, ReachingRobotPolicy(), policy_version=0) for t in trajectories]
    rows[0][-1]["executed_steps"] = 1
    terminated = [True, False, *([True] * (len(trajectories) - 2))]
    rewards = torch.tensor([recorded_reaching_reward(trajectory) for trajectory in trajectories])
    rows = attach_gae_inputs(rows, rewards, terminated)
    assert [len(row["step_rewards"]) for row in rows[:2]] == [2, 1]
    bootstrap = [{**flow_bootstrap_row(trajectories[1], ReachingRobotPolicy()), "trajectory_index": 1}]
    config = _config(tmp_path, advantage_estimator="value", max_steps=1, discount=0.9, gae_lambda=0.8)
    trainer = _trainer(policy, rows, config, bootstrap_rows=bootstrap)
    values_at_end = trainer._bootstrap_values()
    trainer.train()
    frozen = json.loads((tmp_path / "run" / SNAPSHOT_FILE).read_text())["rows"]
    values = [record["old_values"] for record in frozen]
    expected = _float64_returns(rows, values, values_at_end, discount=0.9, gae_lambda=0.8)
    torch.testing.assert_close(
        torch.tensor([record["returns"] for record in frozen], dtype=torch.float64),
        torch.tensor(expected, dtype=torch.float64),
        rtol=1e-6,
        atol=1e-6,
    )


def _resume_refusal(tmp_path, rows, policy, reference=None, **overrides) -> None:
    config = _config(tmp_path, output_dir=str(tmp_path / "again"), **overrides)
    with pytest.raises(ValueError, match="does not fit this run"):
        _trainer(policy, [dict(row) for row in rows], config, reference=reference).train(
            resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1")
        )


def test_the_snapshot_refuses_a_resume_under_another_unit_kl_reference_schedule_or_path(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    tensors, trajectories = _rollouts(policy, tmp_path)
    rows = _grpo_rows(tensors, trajectories)
    reference, fingerprints = _moved(policy), reaching_fingerprints(policy)
    settings = {"max_steps": 1, "save_strategy": "steps", "save_steps": 1, "kl_coef": 0.5}
    _trainer(
        copy.deepcopy(policy), [dict(row) for row in rows], _config(tmp_path, **settings), reference=reference
    ).train()
    _resume_refusal(tmp_path, rows, policy, reference, **settings, logprob_level="path")
    _resume_refusal(tmp_path, rows, policy, reference, **(settings | {"kl_coef": 0.25}))
    _resume_refusal(tmp_path, rows, policy, _moved(policy, seed=6), **settings)
    other_schedule = ContinuousPolicyTrainer(
        model=policy,
        args=_config(tmp_path, output_dir=str(tmp_path / "again"), **settings),
        train_dataset=[dict(row) for row in rows],
        data_collator=FlowUpdateCollator(reaching_observations, decisions_per_batch=BATCH),
        parallelism_config=ParallelismConfig(),
        evaluator=FlowSdeEvaluator(FlowSdeSchedule("sqrt_tau", 0.5, 4), fingerprints),
        reference_model=reference,
    )
    with pytest.raises(ValueError, match="does not fit this run"):
        other_schedule.train(resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1"))
    moved_path = [dict(row) for row in rows]
    moved_path[0]["flow_states"] = moved_path[0]["flow_states"] + 1e-3
    with pytest.raises(ValueError, match="row 0 differs"):
        _trainer(
            policy, moved_path, _config(tmp_path, output_dir=str(tmp_path / "again"), **settings), reference=reference
        ).train(resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1"))


def test_a_flow_store_sampled_at_other_numerics_or_none_is_refused_under_the_behavior_denominator(tmp_path):
    policy = ReachingFlowPolicy(seed=0)
    _, recorded = _rollouts(policy, tmp_path, numerics=NUMERICS)
    verify_behavior_policy(recorded, None, NUMERICS, required=True)
    with pytest.raises(ValueError, match=r"\['batch_size'\] differ"):
        verify_behavior_policy(recorded, None, NUMERICS | {"batch_size": 4}, required=True)
    _, unrecorded = _rollouts(policy, tmp_path / "unrecorded")
    with pytest.raises(ValueError, match="records no inference numerics"):
        verify_behavior_policy(unrecorded, None, NUMERICS, required=True)
    verify_behavior_policy(unrecorded, None, NUMERICS, required=False)


def _dp_worker(
    rank: int, root: str, world: int, bf16: bool, fp32_inputs: bool, sample_bf16: bool, kl_coef: float
) -> None:
    """One rank of a ``world``-rank update of 2 steps, each a full batch of every row, the rows sampled by the policy
    in fp32 or, under ``sample_bf16``, by its weights rounded to bf16, the numerics a bf16 FSDP2 update computes at.
    With ``kl_coef`` the sampler is the frozen reference too. Writes the logged steps and the dtypes the root forward
    received the velocity's inputs in after the wrap's hooks, or the error the update raised."""
    policy = ReachingFlowPolicy(seed=0, fp32_inputs=fp32_inputs)
    sampler = copy.deepcopy(policy).to(torch.bfloat16) if sample_bf16 else policy
    tensors, trajectories = _rollouts(sampler, Path(root) / f"rank{rank}")
    rows = _grpo_rows(tensors, trajectories)
    config = _config(Path(root), bf16=bf16, per_device_train_batch_size=len(rows) // world, kl_coef=kl_coef)
    reference = copy.deepcopy(sampler) if kl_coef > 0 else None
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        parallelism = make_parallelism_config(world_size=world, gpus_per_node=world, rank=rank)
        trainer = _trainer(
            policy,
            rows,
            config,
            fingerprints=reaching_fingerprints(sampler),
            reference=reference,
            parallelism=parallelism,
        )
    received = set()

    def record(_module, _args, kwargs):
        received.update(str(kwargs[name].dtype) for name in ("noisy_actions", "timesteps") if name in kwargs)

    trainer.model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        trainer.train()
        result = {"history": _losses(trainer.state.log_history), "received": sorted(received)}
    except ValueError as error:
        result = {"error": str(error)}
    with open(os.path.join(root, f"rank{rank}.pkl"), "wb") as handle:
        pickle.dump(result, handle)


def _dp_run(
    root: Path,
    world: int,
    *,
    bf16: bool = False,
    fp32_inputs: bool = False,
    sample_bf16: bool = False,
    kl_coef: float = 0.0,
) -> list[dict]:
    root.mkdir()
    run_gloo_ranks(_dp_worker, world, str(root), world, bf16, fp32_inputs, sample_bf16, kl_coef, pg_timeout=PG_TIMEOUT)
    return [pickle.loads((root / f"rank{rank}.pkl").read_bytes()) for rank in range(world)]


def test_two_fsdp2_ranks_log_one_ranks_loss(tmp_path):
    (single,) = _dp_run(tmp_path / "dp1", 1)
    pair = _dp_run(tmp_path / "dp2", 2)
    assert pair[0]["history"] == pair[1]["history"]
    for one, two in zip(single["history"], pair[0]["history"], strict=True):
        assert two["loss"] == pytest.approx(one["loss"], rel=1e-5, abs=1e-7)
        assert two["grad_norm"] == pytest.approx(one["grad_norm"], rel=1e-5)
    assert single["history"][0]["ratio"] == pair[0]["history"][0]["ratio"] == 1.0


def test_a_bf16_fsdp2_update_keeps_the_velocity_inputs_fp32_and_gates_rollouts_sampled_at_other_numerics(tmp_path):
    """Rollouts sampled at the update's bf16 numerics pass the parity gate and train with fp32 velocity inputs, and a
    bf16 reference equal to the starting weights takes the policy's transitions exactly; fp32 rollouts fail the gate
    by the bf16 rounding of the velocity; a policy that declares no fp32 input has the wrap cast both inputs to bf16,
    which the evaluator refuses."""
    declared = _dp_run(tmp_path / "bf16", 2, bf16=True, fp32_inputs=True, sample_bf16=True, kl_coef=0.5)
    for rank in declared:
        assert rank["received"] == ["torch.float32"], rank
        first = rank["history"][0]
        assert (first["ratio"], first["rollout_gap"], first["skipped_step"]) == (1.0, 0.0, 0.0)
        assert first["reference_kl"] == 0.0
    mixed = _dp_run(tmp_path / "bf16-fp32-sampled", 2, bf16=True, fp32_inputs=True)
    assert all("nats per transition" in rank["error"] for rank in mixed)
    undeclared = _dp_run(tmp_path / "bf16-cast", 2, bf16=True, sample_bf16=True)
    assert all("received the velocity inputs as" in rank["error"] for rank in undeclared)


@pytest.mark.parametrize(("estimator", "sign"), [("group", 1.0), ("value", 1.0), ("group", -1.0)])
def test_flow_sde_grpo_and_ppo_raise_the_toys_expected_reward_through_the_trainer(tmp_path, estimator, sign):
    """Each round samples 8 groups of 8 rollouts and trains two epochs on them. Following the advantages must close
    at least 40% of the untrained policy's gap to the optimum on held-out targets; negating them must lose reward."""
    policy, held_out = ReachingFlowPolicy(seed=0), list(range(10_000, 10_016))
    before = expected_reaching_reward(policy, held_out, 64, SCHEDULE, seed=123)
    rounds = 25 if sign > 0 else 10
    for version in range(rounds):
        fingerprints = reaching_fingerprints(policy)
        seeds = range(8 * version, 8 * version + 8)
        tensors, trajectories = _rollouts(
            policy, tmp_path / f"round{version}", seeds=seeds, group=8, version=version, seed=version
        )
        if estimator == "group":
            rows = _grpo_rows(tensors, trajectories, version=version, sign=sign)
        else:
            rows = _ppo_rows(tensors, trajectories, version=version)
        config = _config(
            tmp_path / f"round{version}",
            advantage_estimator=estimator,
            per_device_train_batch_size=32,
            max_steps=-1,
            num_train_epochs=2,
            logging_steps=100,
            **({"truncation": "terminal"} if estimator == "value" else {}),
        )
        _trainer(policy, rows, config, fingerprints=fingerprints).train()
    after = expected_reaching_reward(policy, held_out, 64, SCHEDULE, seed=123)
    if sign > 0:
        assert after > 0.6 * before, (before, after)
    else:
        assert after < before - 0.1, (before, after)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
