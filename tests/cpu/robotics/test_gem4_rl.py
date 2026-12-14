"""The GEM-4 policy update on recorded rollouts: the first step scores every sample at ratio 1 and moves the policy toward
its advantages, PPO's targets come from the value head before the update, discounted per executed step and continued
from a value where the horizon cut a rollout, the value head learns at its own rate, a resume trains against the
snapshot the update started from, the worker's densities divide the ratio once a parity gate and the recorded
fingerprints and numerics admit them, and the configuration refuses what an estimator does not read."""

import copy
import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

from halo.configs.continuous_policy import ContinuousPolicyConfig, LogprobLevel
from halo.configs.robotics import RobotPolicyRLScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.muon import build_muon_optimizer
from halo.optimizers.param_groups import split_param_groups
from halo.robotics.policies.gem4.action_distribution import gaussian_kl, gaussian_log_density
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import Gem4Rows, build_gem4_batch
from halo.robotics.policies.gem4.provenance import gem4_fingerprints, gem4_numerics
from halo.robotics.policies.gem4.robot_policy import GEM4_SCENE_CAMERA
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.rl.episode_rewards import episode_reward
from halo.robotics.rl.gem4_evaluation import Gem4GaussianEvaluator, _terms, policy_forward_inputs
from halo.robotics.rl.gem4_update_rows import Gem4UpdateCollator
from halo.robotics.rl.policy_evaluation import PolicyEvaluation
from halo.robotics.rl.recorded_likelihoods import (
    gem4_action_logprobs,
    prepare_recorded,
    recorded_numerics,
    sampled_action_std,
    verify_behavior_policy,
)
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts.decision_draws import DecisionKey
from halo.robotics.rollouts.policy_loading import load_gem4_policy
from halo.robotics.rollouts.policy_workers import Gem4ModelWorker
from halo.trainers.continuous_policy.behavior_snapshot import (
    SNAPSHOT_FILE,
    TARGET_FIELDS,
    restore_behavior_snapshot,
    snapshot_settings,
)
from halo.trainers.continuous_policy.objective import _clipped_surrogate, trajectory_unit_weights
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from halo.trainers.continuous_policy.value_targets import attach_value_targets, generalized_advantages
from tests.common.gaussian_chunk_objective_reference import (
    reference_gaussian_objective,
    reference_trajectory_unit_weights,
)
from tests.common.gem4_policy import PROMPT_WORDS, build_tiny_robocasa_gem4, robocasa_tiny_gem4_config
from tests.common.gem4_rollouts import build_rollout_policy, build_rollout_source, record_gem4_rollouts
from tests.common.repo import load_script_module
from tests.common.tiny_models import word_level_tokenizer

VERSION = 3
# The worker's sampling batch and the update's per-device batch, which must match.
BATCH = 4
# What GEM-4's update freezes in its behavior snapshot.
_FROZEN = (*Gem4GaussianEvaluator.FROZEN_FIELDS, *TARGET_FIELDS)
SCRIPT = load_script_module("scripts/training/robot_policy_rl.py")
COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
ROUNDS = load_script_module("scripts/robocasa/rl_rounds.py")


@pytest.fixture
def recorded(tmp_path):
    store, demonstration = build_rollout_source(tmp_path)
    policy = build_rollout_policy(store, demonstration, "gem4:tiny")
    torch.manual_seed(0)
    model = Gem4Policy(robocasa_tiny_gem4_config())
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    policy.fingerprints = gem4_fingerprints(model, tokenizer, policy.action_bounds, policy.proprio_bounds)
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION, max_batch=BATCH)
    record_gem4_rollouts(store, demonstration, policy, worker, groups=2, group_size=2)
    return store, policy, model, tokenizer


def _config(tmp_path, **overrides) -> ContinuousPolicyConfig:
    settings = {
        "output_dir": str(tmp_path / "run"),
        "use_cpu": True,
        "bf16": False,
        "per_device_train_batch_size": BATCH,
        "max_steps": 1,
        "logging_steps": 1,
        # The tiny policy's chunk densities move tens of nats a step at 1e-4.
        "learning_rate": 1e-6,
        "lr_scheduler_type": "constant",
        "save_strategy": "no",
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 0,
    }
    return ContinuousPolicyConfig(**(settings | overrides))


def _update(store, policy, config, **reward_weights) -> tuple[list[dict], list[dict]]:
    """The update rows and the value-only rows of the rollouts PPO continues."""
    args = RobotPolicyRLScriptArguments(
        rollout_store=str(store.root), policy_version=VERSION, reward_weights=reward_weights or {"task_success": 1.0}
    )
    return SCRIPT._update_rows(args, config, store, policy)


def _rows(store, policy, config, **reward_weights) -> list[dict]:
    return _update(store, policy, config, **reward_weights)[0]


def _settings(config) -> dict:
    """The snapshot settings GEM-4's trainer records under ``config``."""
    return snapshot_settings(config, logprob_level=config.logprob_level or "chunk", evaluator={}, reference=None)


def _trainer(model, tokenizer, rows, config, bootstrap_rows=()) -> ContinuousPolicyTrainer:
    return ContinuousPolicyTrainer(
        model=model,
        args=config,
        train_dataset=Gem4Rows(rows),
        processing_class=tokenizer,
        data_collator=Gem4UpdateCollator(tokenizer, model.config.prompt_max_len),
        parallelism_config=ParallelismConfig(),
        value_bootstrap_rows=bootstrap_rows,
        evaluator=Gem4GaussianEvaluator(),
    )


def _element_log_densities(model, batch) -> torch.Tensor:
    output = model(**policy_forward_inputs(batch), perturb_head_input=False)
    return gaussian_log_density(batch["policy_actions"], output.mean_actions, output.action_log_std)


def _chunk_log_densities(model, tokenizer, rows) -> torch.Tensor:
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows)
    with torch.no_grad():
        scored = _element_log_densities(model, batch)
    return torch.where(batch["element_mask"], scored, 0.0).flatten(1).sum(-1)


def _perturbed_copy(model: Gem4Policy) -> Gem4Policy:
    """Another checkpoint of the same architecture: the action decoder moved by noise."""
    swapped = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in swapped.action_decoder.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    return swapped


def test_the_first_step_scores_every_sample_as_drawn_and_moves_toward_the_advantages(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path)
    rows = _rows(store, policy, config)
    assert {row["advantages"] > 0 for row in rows} == {True, False}
    before = _chunk_log_densities(model, tokenizer, rows)
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    logged = trainer.state.log_history[0]
    assert logged["ratio"] == pytest.approx(1.0, abs=1e-6)
    assert logged["clip_fraction"] == 0.0
    assert logged["rollout_gap"] == pytest.approx(0.0, abs=1e-4)
    assert logged["analytic_kl"] == 0.0 and logged["ess_fraction"] == pytest.approx(1.0)
    assert (logged["skipped_step"], logged["refused_units"]) == (0.0, 0.0)
    assert math.isfinite(logged["loss"])
    model.eval()
    after = _chunk_log_densities(model, tokenizer, rows)
    advantages = torch.tensor([row["advantages"] for row in rows])
    assert float((advantages * (after - before)).sum()) > 0


def _steps_left(rows: list[dict], row: dict) -> int:
    """The primitive steps the row's rollout executed from its decision's first step on."""
    rollout = [other for other in rows if other["trajectory_index"] == row["trajectory_index"]]
    return sum(len(other["step_rewards"]) for other in rollout if other["decisions_to_end"] <= row["decisions_to_end"])


def test_ppo_discounts_each_executed_step_and_continues_a_cut_rollout_from_its_last_value(recorded, tmp_path):
    """At lambda 1 a return is what follows the decision discounted by the primitive steps to it: the reward on a
    successful rollout's last step, or on a rollout the horizon cut, the value of the observation it stopped on. A
    value head whose output is a constant makes every value that constant, which explains none of the returns."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    constant = 0.3
    with torch.no_grad():
        model.value_head[-1].bias.fill_(constant)
    config = _config(tmp_path, advantage_estimator="value", discount=0.9, gae_lambda=1.0)
    rows, bootstrap_rows = _update(store, policy, config)
    head = {name: parameter.detach().clone() for name, parameter in model.value_head.named_parameters()}
    trainer = _trainer(model, tokenizer, rows, config, bootstrap_rows)
    trainer.train()
    succeeded = {row["trajectory_index"] for row in rows if row["terminated"]}
    assert succeeded == {0, 2}
    assert {row["trajectory_index"] for row in bootstrap_rows} == {1, 3}
    assert {len(row["step_rewards"]) for row in rows} == {4, 2}
    for row in rows:
        assert row["old_values"] == pytest.approx(constant)
        left = _steps_left(rows, row)
        expected = 0.9 ** (left - 1) if row["trajectory_index"] in succeeded else constant * 0.9**left
        assert row["returns"] == pytest.approx(expected, rel=1e-5)
    logged = trainer.state.log_history[0]
    assert logged["explained_variance"] == pytest.approx(0.0, abs=1e-5)
    assert logged["bootstrapped_rollouts"] == 0.5
    assert math.isfinite(logged["value_loss"])
    assert any(not torch.equal(parameter, head[name]) for name, parameter in model.value_head.named_parameters())
    # The rollouts stop on an observation no decision read.
    stopped_on = next(iter(store)).final_observation.image(GEM4_SCENE_CAMERA)
    assert bootstrap_rows[0]["scene_image"] == str(store.images.path(stopped_on))
    assert bootstrap_rows[0]["scene_image"] not in {row["scene_image"] for row in rows}


def test_a_cut_rollout_continues_from_the_value_a_plain_forward_gives_where_it_stopped(recorded, tmp_path):
    """A value head that reads its input: at lambda 1 a cut rollout's returns are gamma^(steps left) times the value
    the pre-update policy, without its head's input noise, gives the input a next decision would have been shown at
    the observation the rollout stopped on, a value that differs from its last decision's."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    torch.manual_seed(1)
    with torch.no_grad():
        model.value_head[-1].weight.normal_(std=10.0)
    reference = copy.deepcopy(model).eval()
    stopped = {}
    for index, trajectory in enumerate(store):
        if trajectory.termination.reason == "horizon":
            final = trajectory.final_observation
            context = DecisionContext(
                instruction=final.instruction,
                observations=(final,),
                previous_outputs=tuple(decision.output for decision in trajectory.decisions),
                previous_action=trajectory.transitions[-1].executed_action,
            )
            batch = build_gem4_batch(tokenizer, [policy.prepare(context).payload], model.config.prompt_max_len)
            with torch.no_grad():
                stopped[index] = float(reference(**batch, perturb_head_input=False).state_values[0])
    config = _config(tmp_path, advantage_estimator="value", discount=0.9, gae_lambda=1.0)
    rows, bootstrap_rows = _update(store, policy, config)
    _trainer(model, tokenizer, rows, config, bootstrap_rows).train()
    assert set(stopped) == {1, 3}
    for row in rows:
        if row["trajectory_index"] in stopped:
            expected = stopped[row["trajectory_index"]] * 0.9 ** _steps_left(rows, row)
            assert row["returns"] == pytest.approx(expected, rel=1e-4)
            if row["decisions_to_end"] == 0:
                assert abs(row["old_values"] - stopped[row["trajectory_index"]]) > 1e-3


def test_value_learning_rate_refuses_an_optimizer_that_steps_groups_it_does_not_own(recorded, tmp_path):
    """Muon's param_groups is a view over its matrix groups and a nested AdamW's, so a group split off it would never
    step: the split refuses it, and so does a PPO run under optim muon with a value_learning_rate."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    model.to(torch.bfloat16)
    muon = build_muon_optimizer(model, lr=1e-3, weight_decay=0.0)
    with pytest.raises(ValueError, match="never step"):
        split_param_groups(muon, model.value_head.parameters(), lr=3e-3)
    config = _config(tmp_path, advantage_estimator="value", value_learning_rate=3e-3, optim="muon")
    rows, bootstrap_rows = _update(store, policy, config)
    with pytest.raises(ValueError, match="never step"):
        _trainer(model, tokenizer, rows, config, bootstrap_rows).create_optimizer()


@pytest.mark.parametrize("save_only_model", [False, True], ids=["with-optimizer", "model-only"])
def test_resuming_a_checkpoint_saved_before_the_value_head_split_raises(recorded, tmp_path, save_only_model):
    """A checkpoint saved with the value head in the policy's groups holds fewer param groups than a run with
    value_learning_rate builds: torch refuses its optimizer state, and the trainer its LR schedule, which would
    otherwise be restored over two groups with a warning and step the other two off it."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    saved = {"save_strategy": "steps", "save_steps": 1, "save_only_model": save_only_model}
    config = _config(tmp_path, advantage_estimator="value", **saved)
    rows, bootstrap_rows = _update(store, policy, config)
    _trainer(model, tokenizer, rows, config, bootstrap_rows).train()
    split = _config(tmp_path, advantage_estimator="value", value_learning_rate=3e-3, max_steps=2)
    rows, bootstrap_rows = _update(store, policy, split)
    with pytest.raises(
        ValueError, match="number of parameter groups" if not save_only_model else "LR schedule over 2"
    ):
        _trainer(model, tokenizer, rows, split, bootstrap_rows).train(
            resume_from_checkpoint=str(tmp_path / "run" / "checkpoint-1")
        )


def test_the_trainer_refuses_a_value_head_the_split_did_not_wholly_reach(recorded, tmp_path, monkeypatch):
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    trainer_module = SCRIPT.ContinuousPolicyTrainer.__module__
    monkeypatch.setattr(f"{trainer_module}.split_param_groups", lambda optimizer, params, **_: {id(params[0])})
    config = _config(tmp_path, advantage_estimator="value", value_learning_rate=3e-3)
    rows, bootstrap_rows = _update(store, policy, config)
    with pytest.raises(ValueError, match="reached 1 of the value head's 8"):
        _trainer(model, tokenizer, rows, config, bootstrap_rows).create_optimizer()


def test_ppo_rows_carry_the_reward_on_the_last_executed_step_and_how_each_rollout_ended(recorded, tmp_path):
    store, policy, _, _ = recorded
    rows, bootstrap_rows = _update(store, policy, _config(tmp_path, advantage_estimator="value"))
    for row in rows:
        assert len(row["step_rewards"]) == sum(row["action_mask"])
        reward = 1.0 if row["terminated"] and row["decisions_to_end"] == 0 else 0.0
        assert row["step_rewards"] == [0.0] * (len(row["step_rewards"]) - 1) + [reward]
    assert [row["trajectory_index"] for row in bootstrap_rows] == [1, 3]
    assert {tuple(map(tuple, row["policy_actions"])) for row in bootstrap_rows} == {((0.0,) * 12,) * 4}
    assert not any(any(row["action_mask"]) for row in bootstrap_rows)
    _, none = _update(store, policy, _config(tmp_path, advantage_estimator="value", truncation="terminal"))
    assert none == []


def test_the_value_head_learns_at_its_own_rate(recorded, tmp_path):
    """Adam's first step moves each parameter by about its group's learning rate, whatever its gradient's size."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    config = _config(tmp_path, advantage_estimator="value", learning_rate=1e-4, value_learning_rate=3e-3)
    rows, bootstrap_rows = _update(store, policy, config)
    value_bias = model.value_head[-1].bias.detach().clone()
    log_std = model.action_distribution.log_std.detach().clone()
    trainer = _trainer(model, tokenizer, rows, config, bootstrap_rows)
    trainer.train()
    rates = {group["lr"] for group in trainer.optimizer.param_groups if group["params"]}
    assert rates == {1e-4, 3e-3}
    assert float((model.value_head[-1].bias - value_bias).abs().max()) == pytest.approx(3e-3, rel=1e-2)
    assert float((model.action_distribution.log_std - log_std).abs().max()) == pytest.approx(1e-4, rel=1e-2)


def _rollout(index: int, executed: list[list[float]], *, terminated: bool) -> list[dict]:
    """Rows of one rollout whose decisions earned ``executed``, one list of step rewards per decision."""
    return [
        {
            "trajectory_index": index,
            "decisions_to_end": len(executed) - 1 - position,
            "step_rewards": rewards,
            "terminated": terminated,
        }
        for position, rewards in enumerate(executed)
    ]


# Decisions of 3, 1 and 2 primitive steps: a reward of 0.5 on the second step and 1.0 on the sixth, the last.
_STEP_REWARDS = [[0.0, 0.5, 0.0], [0.0], [0.0, 1.0]]
_VALUES = [0.2, 0.4, 0.1]


def _returns(rows: list[dict], values: list[float], bootstrap: dict[int, float], **settings) -> list[float]:
    attach_value_targets(rows, values, bootstrap, **({"discount": 0.9, "gae_lambda": 0.5} | settings))
    return [row["returns"] for row in rows]


def test_primitive_step_gae_discounts_a_macro_action_by_gamma_to_its_length():
    """Hand GAE at gamma 0.9 and lambda 0.5 on decisions of 3, 1 and 2 steps, cut by the horizon at a value of 0.5:
    each decision's reward is its steps' rewards discounted within it, and the value after it is discounted by
    gamma to its length. At lambda 1 the first return is the discounted sum over all six steps."""
    rows = _rollout(0, _STEP_REWARDS, terminated=False)
    settings = {"discount_unit": "primitive_step", "truncation": "bootstrap"}
    deltas = [0.9 * 0.5 + 0.9**3 * 0.4 - 0.2, 0.0 + 0.9 * 0.1 - 0.4, 0.9 * 1.0 + 0.9**2 * 0.5 - 0.1]
    advantages = [
        deltas[0] + 0.9**3 * 0.5 * deltas[1] + 0.9**3 * 0.5 * 0.9 * 0.5 * deltas[2],
        deltas[1] + 0.9 * 0.5 * deltas[2],
        deltas[2],
    ]
    expected = [advantage + value for advantage, value in zip(advantages, _VALUES, strict=True)]
    assert _returns(rows, _VALUES, {0: 0.5}, **settings) == pytest.approx(expected, rel=1e-6)
    first = _returns(rows, _VALUES, {0: 0.5}, gae_lambda=1.0, **settings)[0]
    assert first == pytest.approx(0.5 * 0.9 + 1.0 * 0.9**5 + 0.5 * 0.9**6, rel=1e-6)


def test_a_horizon_cut_continues_from_its_value_and_a_termination_from_zero():
    """The same rewards cut by the horizon and ended by a success differ by the bootstrap value carried back: gamma^2
    times it at the last decision, which ran two steps, times gamma * lambda once more per decision before it."""
    settings = {"discount_unit": "primitive_step", "truncation": "bootstrap"}
    cut = _returns(_rollout(0, _STEP_REWARDS, terminated=False), _VALUES, {0: 0.5}, **settings)
    ended = _returns(_rollout(0, _STEP_REWARDS, terminated=True), _VALUES, {}, **settings)
    carried = 0.9**2 * 0.5
    assert [a - b for a, b in zip(cut, ended, strict=True)] == pytest.approx(
        [0.9**3 * 0.5 * 0.9 * 0.5 * carried, 0.9 * 0.5 * carried, carried], rel=1e-5
    )
    as_terminal = _returns(
        _rollout(0, _STEP_REWARDS, terminated=False),
        _VALUES,
        {},
        discount_unit="primitive_step",
        truncation="terminal",
    )
    assert as_terminal == pytest.approx(ended)
    with pytest.raises(ValueError, match="no bootstrap value"):
        _returns(_rollout(0, _STEP_REWARDS, terminated=False), _VALUES, {}, **settings)


def test_the_decision_unit_discounts_each_decision_once_whatever_its_length():
    rows = _rollout(0, _STEP_REWARDS, terminated=True)
    deltas = [0.5 + 0.9 * 0.4 - 0.2, 0.0 + 0.9 * 0.1 - 0.4, 1.0 - 0.1]
    advantages = [deltas[0] + 0.45 * deltas[1] + 0.45**2 * deltas[2], deltas[1] + 0.45 * deltas[2], deltas[2]]
    expected = [advantage + value for advantage, value in zip(advantages, _VALUES, strict=True)]
    returns = _returns(rows, _VALUES, {}, discount_unit="decision", truncation="bootstrap")
    assert returns == pytest.approx(expected, rel=1e-6)


def test_the_targets_report_how_much_of_the_returns_the_values_explain():
    """One-decision rollouts that terminate return their reward: returns (1, 0) against values (0.6, 0.2) leave
    residuals (0.4, -0.2), whose variance 0.09 is 0.36 of the returns' 0.25."""
    rows = _rollout(0, [[1.0]], terminated=True) + _rollout(1, [[0.0]], terminated=True)
    targets = attach_value_targets(
        rows, [0.6, 0.2], {}, discount=0.9, gae_lambda=0.5, discount_unit="primitive_step", truncation="bootstrap"
    )
    assert targets["explained_variance"] == pytest.approx(0.64, rel=1e-5)
    assert targets["value_target_mean"] == pytest.approx(0.5)
    assert targets["bootstrapped_rollouts"] == 0.0


def test_value_only_rows_are_refused_where_nothing_reads_them(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, advantage_estimator="value", truncation="terminal")
    rows = _rows(store, policy, config)
    _, bootstrap_rows = _update(store, policy, _config(tmp_path, advantage_estimator="value"))
    with pytest.raises(ValueError, match="value_bootstrap_rows"):
        _trainer(model, tokenizer, rows, config, bootstrap_rows)


def test_the_behavior_denominator_holds_the_worker_s_densities_and_the_gate_refuses_a_gap(recorded, tmp_path):
    """Recorded densities moved by 0.5 nats per element: the gate refuses them as a denominator, while
    ``old_log_prob_source: trainer`` divides by the trainer's own scores and logs the gap."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))
    for row in rows:
        row["rollout_log_probs"] = [[value + 0.5 for value in step] for step in row["rollout_log_probs"]]
    with pytest.raises(ValueError, match="past behavior_gap_tolerance=0.001"):
        _trainer(model, tokenizer, copy.deepcopy(rows), _config(tmp_path)).train()
    assert not (tmp_path / "run" / SNAPSHOT_FILE).exists()
    # Gaps that cancel within each chunk leave its ratio alone, and the element gate still refuses them.
    cancelling = copy.deepcopy(rows)
    for row in cancelling:
        row["rollout_log_probs"] = [
            [value - 1.0 + (index % 2) for index, value in enumerate(step)] for step in row["rollout_log_probs"]
        ]
    with pytest.raises(ValueError, match="up to 0.5 nats per element"):
        _trainer(model, tokenizer, cancelling, _config(tmp_path)).train()
    # A gap that is not a number is no gap within the tolerance.
    unreadable = copy.deepcopy(cancelling)
    for row in unreadable:
        row["rollout_log_probs"] = [[float("nan")] * len(step) for step in row["rollout_log_probs"]]
    with pytest.raises(ValueError, match="up to inf nats per element"):
        _trainer(model, tokenizer, unreadable, _config(tmp_path)).train()

    config = _config(tmp_path, per_device_train_batch_size=len(rows), old_log_prob_source="trainer")
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    logged = trainer.state.log_history[0]
    assert logged["ratio"] == pytest.approx(1.0, abs=1e-6)
    executed_elements = [sum(row["action_mask"]) * len(row["policy_actions"][0]) for row in rows]
    assert logged["rollout_gap"] == pytest.approx(0.5 * sum(executed_elements) / len(rows), rel=1e-4)


def test_a_step_under_the_behavior_denominator_divides_by_the_recorded_densities(recorded, tmp_path):
    """A shift of the recorded densities inside the tolerance moves the first step's ratio by exactly that shift."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))
    shift = 1e-5
    for row in rows:
        row["rollout_log_probs"] = [[value - shift for value in step] for step in row["rollout_log_probs"]]
    config = _config(tmp_path, per_device_train_batch_size=len(rows), learning_rate=0.0)
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    executed_elements = torch.tensor([sum(row["action_mask"]) * len(row["policy_actions"][0]) for row in rows])
    expected = torch.exp(shift * executed_elements.double()).mean()
    assert trainer.state.log_history[0]["ratio"] == pytest.approx(float(expected), rel=1e-6)


def test_the_density_is_taken_outside_the_forward_where_a_bf16_input_cast_cannot_round_the_sample(recorded, tmp_path):
    """FSDP2 casts every floating input of the wrapped forward to its compute dtype. Scored outside the forward, the
    recorded fp32 sample keeps its value; scored inside, it would be rounded to bf16 first."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    bf16 = copy.deepcopy(model).to(torch.bfloat16)

    def cast_floats(_module, args, kwargs):
        cast = {
            key: value.to(torch.bfloat16) if isinstance(value, torch.Tensor) and value.is_floating_point() else value
            for key, value in kwargs.items()
        }
        return args, cast

    bf16.register_forward_pre_hook(cast_floats, with_kwargs=True)
    batch = Gem4UpdateCollator(tokenizer, bf16.config.prompt_max_len)(rows)
    assert not torch.equal(batch["policy_actions"].to(torch.bfloat16).float(), batch["policy_actions"])
    with torch.no_grad():
        output = bf16(**policy_forward_inputs(batch), perturb_head_input=False)
    expected = gaussian_log_density(batch["policy_actions"], output.mean_actions, output.action_log_std)
    trainer = _trainer(bf16, tokenizer, rows, _config(tmp_path))
    trainer._score_before_update(rows)
    scored = batch["element_mask"]
    assert torch.equal(torch.tensor([row["old_log_probs"] for row in rows])[scored], expected[scored])


def test_a_checkpoint_swap_and_a_dtype_change_are_refused_before_any_step(recorded, tmp_path):
    """Rows sampled by one checkpoint, updated from another or at bf16: the store's fingerprints and numerics refuse
    them, and the parity gate refuses them where nothing was recorded to compare."""
    store, policy, model, tokenizer = recorded
    bounds = (policy.action_bounds, policy.proprio_bounds)
    numerics = gem4_numerics(model, batch_size=BATCH)
    verify_behavior_policy(store, gem4_fingerprints(model, tokenizer, *bounds), numerics, required=True)
    # A value head returns no action, so a first PPO round's freshly attached one leaves the checkpoint as it sampled.
    with_head = copy.deepcopy(model)
    with_head.attach_value_head()
    assert gem4_fingerprints(with_head, tokenizer, *bounds) == gem4_fingerprints(model, tokenizer, *bounds)
    swapped = _perturbed_copy(model)
    with pytest.raises(ValueError, match=r"another \['checkpoint'\]"):
        verify_behavior_policy(store, gem4_fingerprints(swapped, tokenizer, *bounds), numerics, required=False)
    bf16 = copy.deepcopy(model).to(torch.bfloat16)
    # The dtype is a numerics setting: the weights rounded to bf16 name one checkpoint whatever they load in.
    assert gem4_fingerprints(bf16, tokenizer, *bounds) == gem4_fingerprints(model, tokenizer, *bounds)
    # bf16 also rounds the log std, so the exploration std the numerics carry differs too.
    with pytest.raises(ValueError, match=r"\['action_std', 'dtype'\] differ"):
        verify_behavior_policy(
            store, gem4_fingerprints(model, tokenizer, *bounds), gem4_numerics(bf16, batch_size=BATCH), required=True
        )
    with pytest.raises(ValueError, match=r"\['batch_size'\] differ"):
        verify_behavior_policy(
            store, gem4_fingerprints(model, tokenizer, *bounds), gem4_numerics(model, batch_size=8), required=True
        )
    # A resume compares no fingerprints, its weights being partly trained, and still the numerics.
    verify_behavior_policy(store, None, numerics, required=True)
    with pytest.raises(ValueError, match=r"\['batch_size'\] differ"):
        verify_behavior_policy(store, None, gem4_numerics(model, batch_size=8), required=True)
    for candidate in (swapped, bf16):
        rows = _rows(store, policy, _config(tmp_path))
        with pytest.raises(ValueError, match="past behavior_gap_tolerance"):
            _trainer(candidate, tokenizer, rows, _config(tmp_path)).train()


def test_a_store_recorded_without_fingerprints_or_numerics_trains_only_against_the_trainer_s_scores(recorded):
    store, policy, model, tokenizer = recorded
    legacy = []
    for trajectory in store:
        decisions = tuple(
            dataclasses.replace(d, output=dataclasses.replace(d.output, fingerprints=None))
            for d in trajectory.decisions
        )
        provenance = {key: value for key, value in trajectory.provenance.items() if key != "inference"}
        legacy.append(dataclasses.replace(trajectory, decisions=decisions, provenance=provenance))
    fingerprints = gem4_fingerprints(model, tokenizer, policy.action_bounds, policy.proprio_bounds)
    numerics = gem4_numerics(model, batch_size=BATCH)
    with pytest.raises(ValueError, match="records no inference numerics"):
        verify_behavior_policy(legacy, fingerprints, numerics, required=True)
    verify_behavior_policy(legacy, fingerprints, numerics, required=False)
    assert recorded_numerics(legacy) is None and recorded_numerics(store) == numerics
    mixed = [legacy[0], dataclasses.replace(legacy[1], provenance={"inference": {**numerics, "batch_size": 8}})]
    with pytest.raises(ValueError, match="2 different inference numerics"):
        recorded_numerics([*store, *mixed])


def test_the_correction_weighs_each_unit_s_surrogate_by_the_detached_trainer_to_behavior_ratio(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:1]
    _trainer(model, tokenizer, rows, _config(tmp_path))._score_before_update(rows)
    rows[0]["old_log_probs"] = rows[0]["rollout_log_probs"]
    rows[0]["rollout_log_probs"] = [[value + 0.01 for value in step] for step in rows[0]["rollout_log_probs"]]
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows)

    def head_gradient(correction: bool) -> torch.Tensor:
        config = _config(tmp_path, old_log_prob_source="trainer", behavior_correction=correction)
        trainer = _trainer(model, tokenizer, copy.deepcopy(rows), config)
        model.zero_grad()
        trainer.compute_loss(model, batch).backward()
        return model.action_decoder.fc2.fc.weight.grad.clone()

    elements = sum(rows[0]["action_mask"]) * len(rows[0]["policy_actions"][0])
    weight = math.exp(-0.01 * elements)
    assert torch.allclose(head_gradient(True), weight * head_gradient(False), rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("estimator", ["group", "value"])
def test_padding_a_short_batch_to_the_worker_s_shape_changes_neither_loss_nor_gradients(recorded, tmp_path, estimator):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, advantage_estimator=estimator)
    rows = _rows(store, policy, config)[: BATCH - 1]
    if estimator == "value":
        model.attach_value_head()
    trainer = _trainer(model, tokenizer, rows, config)
    trainer._score_before_update(rows)
    for index, row in enumerate(rows):
        row |= {"old_log_probs": row["rollout_log_probs"], "advantages": 0.5 - index, "returns": float(index)}
        row["old_values"] = 0.0
    padded = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, batch_size=BATCH)(rows)
    assert padded["row_mask"].tolist() == [True] * (BATCH - 1) + [False]
    assert not padded["action_mask"][-1].any()
    results = []
    for batch in (Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows), padded):
        model.zero_grad()
        loss = trainer.compute_loss(model, batch)
        loss.backward()
        results.append((loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
    (loss, grads), (padded_loss, padded_grads) = results
    assert torch.allclose(loss, padded_loss, rtol=1e-5)
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-7) for a, b in zip(grads, padded_grads, strict=True))


def test_a_sampling_worker_forward_holds_max_batch_rows_and_records_its_numerics(recorded):
    """A recorded density holds at the batch shape it was computed at, so every sampling forward is padded to it."""
    store, policy, model, tokenizer = recorded
    trajectory = next(iter(store))
    observation = trajectory.transitions[0].observation
    prepared = policy.prepare(DecisionContext(instruction=observation.instruction, observations=(observation,)))
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION, max_batch=BATCH)
    rows_seen = []
    handle = model.register_forward_pre_hook(
        lambda _module, _args, kwargs: rows_seen.append(len(kwargs["domain_id"])), with_kwargs=True
    )
    try:
        sampled = worker.act_batch([prepared.payload], {"temperature": 1.0, "seed": 0}, [DecisionKey("episode", 0, 0)])
        mean = worker.act_batch([prepared.payload], {"temperature": 0.0})
    finally:
        handle.remove()
    assert rows_seen == [BATCH, 1] and len(sampled) == len(mean) == 1
    assert worker.numerics == {
        "dtype": "float32",
        "attn_implementation": {"text": "sdpa", "vision": "sdpa"},
        "batch_size": BATCH,
        "fp32_action_decoder": False,
        "action_std": pytest.approx([0.1] * 12),
    }
    assert trajectory.provenance["inference"] == worker.numerics


def test_dropout_in_the_training_forward_is_refused(tmp_path):
    config = robocasa_tiny_gem4_config()
    config.text_config.attention_dropout = 0.1
    with pytest.raises(ValueError, match=r"Gemma4TextConfig.attention_dropout=0.1"):
        _trainer(Gem4Policy(config), word_level_tokenizer(PROMPT_WORDS), [{"advantages": 0.0}], _config(tmp_path))
    channels = Gem4Policy(robocasa_tiny_gem4_config())
    channels.add_module("frames_dropout", torch.nn.Dropout2d(0.1))
    with pytest.raises(ValueError, match=r"frames_dropout \(p=0.1\)"):
        _trainer(channels, word_level_tokenizer(PROMPT_WORDS), [{"advantages": 0.0}], _config(tmp_path))


def test_a_resumed_update_trains_against_the_old_policy_the_update_started_from(recorded, tmp_path):
    """The resume loads partly trained weights. Under the trainer's own denominator and the value estimator, rescoring
    the rows with them would put the next step's ratio back at 1 and take the values from a trained head. Restored
    from the snapshot, the resumed step logs what the uninterrupted run's step 2 logged."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    base = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    settings = {"old_log_prob_source": "trainer", "advantage_estimator": "value"}
    rows, bootstrap_rows = _update(store, policy, _config(tmp_path, **settings))

    def run(name: str, max_steps: int, resume: bool = False):
        policy_model = Gem4Policy(robocasa_tiny_gem4_config())
        policy_model.attach_value_head()
        policy_model.load_state_dict(base)
        run_rows = copy.deepcopy(rows)
        saves = {"save_strategy": "steps", "save_steps": 1} if name == "resumed" else {}
        config = _config(tmp_path, output_dir=str(tmp_path / name), max_steps=max_steps, **settings, **saves)
        trainer = _trainer(policy_model, tokenizer, run_rows, config, bootstrap_rows)
        trainer.train(resume_from_checkpoint=resume or None)
        return {entry["step"]: entry for entry in trainer.state.log_history if "loss" in entry}, run_rows

    whole, whole_rows = run("whole", 2)
    run("resumed", 1)
    resumed, resumed_rows = run("resumed", 2, resume=True)
    whole, resumed = whole[2], resumed[2]
    assert [row["old_log_probs"] for row in resumed_rows] == [row["old_log_probs"] for row in whole_rows]
    assert whole["ratio"] != pytest.approx(1.0, abs=1e-6)
    for key in ("loss", "ratio", "approx_kl", "analytic_kl", "rollout_gap", "clip_fraction", "value_loss"):
        assert resumed[key] == pytest.approx(whole[key], rel=1e-6, abs=1e-9), key

    (tmp_path / "resumed" / SNAPSHOT_FILE).unlink()
    with pytest.raises(ValueError, match="rerun the round's update"):
        run("resumed", 3, resume=True)


def test_a_snapshot_refuses_rows_or_settings_it_was_not_computed_for(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path)
    rows = _rows(store, policy, config)
    _trainer(model, tokenizer, rows, config).train()
    run_dir = config.output_dir
    # The same frames read through another path, as a store copied to another mount gives them.
    shutil.copytree(store.images.root, tmp_path / "moved")
    moved_frames = copy.deepcopy(rows)
    for row in moved_frames:
        for key in ("scene_image", "wrist_image"):
            row[key] = str(tmp_path / "moved" / Path(row[key]).relative_to(store.images.root))
    restore_behavior_snapshot(moved_frames, run_dir, _settings(config), _FROZEN)
    with pytest.raises(ValueError, match="computed under"):
        changed = {**_settings(config), "discount": 0.5}
        restore_behavior_snapshot(copy.deepcopy(rows), run_dir, changed, _FROZEN)
    for changed in ({"old_log_prob_source": "trainer"}, {"behavior_gap_tolerance": 1.0}):
        with pytest.raises(ValueError, match="computed under"):
            settings = _settings(_config(tmp_path, **changed))
            restore_behavior_snapshot(copy.deepcopy(rows), run_dir, settings, _FROZEN)
    moved = copy.deepcopy(rows)
    moved[3]["rollout_log_probs"][0][0] += 1.0
    with pytest.raises(ValueError, match="row 3 differs"):
        restore_behavior_snapshot(moved, run_dir, _settings(config), _FROZEN)
    reweighted = [{key: value for key, value in row.items() if key != "old_log_probs"} for row in rows]
    reweighted[0]["advantages"] += 1.0
    with pytest.raises(ValueError, match=r"row 0 arrives with other \['advantages'\]"):
        restore_behavior_snapshot(reweighted, run_dir, _settings(config), _FROZEN)
    # A format-2 snapshot records neither the likelihood unit nor the evaluator's settings.
    path = Path(run_dir) / SNAPSHOT_FILE
    older = json.loads(path.read_text()) | {"format": 2}
    path.write_text(json.dumps(older))
    with pytest.raises(ValueError, match="it has format 2, and this trainer reads only format 3"):
        restore_behavior_snapshot(copy.deepcopy(rows), run_dir, _settings(config), _FROZEN)


@pytest.mark.parametrize("changed", [{"truncation": "terminal"}, {"discount_unit": "decision"}, {"action_std": 0.2}])
def test_a_snapshot_refuses_a_resume_under_other_ppo_targets(recorded, tmp_path, changed):
    """The frozen returns and advantages depend on how GAE ends a cut rollout and on what gamma counts, and the
    frozen densities on the exploration std."""
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    config = _config(tmp_path, advantage_estimator="value")
    rows, bootstrap_rows = _update(store, policy, config)
    _trainer(model, tokenizer, rows, config, bootstrap_rows).train()
    restore_behavior_snapshot(copy.deepcopy(rows), config.output_dir, _settings(config), _FROZEN)
    other = _config(tmp_path, advantage_estimator="value", **changed)
    with pytest.raises(ValueError, match="computed under"):
        restore_behavior_snapshot(copy.deepcopy(rows), config.output_dir, _settings(other), _FROZEN)


def test_units_sum_only_the_scored_elements_and_never_read_a_masked_nan():
    values = torch.randn(2, 3, 4)
    executed = torch.tensor([[True, True, False], [True, False, False]])
    elements = executed.unsqueeze(-1) & torch.tensor([True, True, True, False])
    values[0, 2] = float("nan")
    values[1, 0, 3] = float("inf")
    evaluator, batch = Gem4GaussianEvaluator(), {"element_mask": elements}

    def unit_sums(level):
        terms = _terms(values, level)
        evaluation = PolicyEvaluation(terms, terms, _terms(elements, level), torch.ones(2, dtype=torch.bool))
        return evaluation.unit_sums(terms)

    chunk = unit_sums("chunk")
    assert torch.allclose(chunk[:, 0], torch.stack([values[0, :2, :3].sum(), values[1, :1, :3].sum()]))
    assert evaluator.unit_mask(batch, "chunk").tolist() == [[True], [True]]
    action = unit_sums("action")
    assert torch.isfinite(action).all() and float(action[0, 2]) == 0.0
    assert torch.allclose(action[0, 1], values[0, 1, :3].sum())
    assert torch.equal(evaluator.unit_mask(batch, "action"), executed)
    assert torch.equal(evaluator.unit_mask(batch, "element"), elements.flatten(1))
    assert float(unit_sums("element")[1, 3]) == 0.0


def _scored_batch(trainer, tokenizer, model, rows, **collator):
    """``rows`` scored by ``trainer`` before any step, then stacked as one batch."""
    trainer._score_before_update(rows)
    return Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, **collator)(rows)


def test_a_nan_or_inf_at_an_unexecuted_step_leaves_the_loss_and_its_gradients_finite(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    trainer = _trainer(model, tokenizer, rows, _config(tmp_path))
    batch = _scored_batch(trainer, tokenizer, model, rows)
    batch["action_mask"][0, 1] = False
    batch["element_mask"][0, 1] = False
    batch["rollout_log_probs"][0, 1, 0] = float("nan")
    batch["rollout_log_probs"][0, 1, 1] = float("inf")
    model.zero_grad()
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert trainer._window_counts[0] == 0
    batch["element_mask"][0, 1] = True
    model.zero_grad()
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    # The refused unit's log-ratio is zeroed before the exponent, or its exp(NaN) would reach every gradient.
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert trainer._window_counts[0] == 1


def test_a_nan_sample_at_an_unexecuted_step_leaves_the_gradients_finite(recorded, tmp_path):
    """The sample there enters no density: scored as it is, 0 * NaN would reach the mean's gradient."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    trainer = _trainer(model, tokenizer, rows, _config(tmp_path))
    batch = _scored_batch(trainer, tokenizer, model, rows)
    batch["rollout_log_probs"] -= 0.01
    batch["action_mask"][0, 1] = False
    batch["element_mask"][0, 1] = False
    batch["policy_actions"][0, 1] = float("nan")
    model.zero_grad()
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("log_ratio", [120.0, -120.0])
def test_a_step_holding_an_overflowing_or_vanishing_ratio_applies_nothing(recorded, tmp_path, log_ratio):
    """exp(120) overflows fp32 and exp(-120) is 0: neither unit can carry a gradient, so the step is skipped."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))
    first = rows[0]
    elements = sum(first["action_mask"]) * len(first["policy_actions"][0])
    first["rollout_log_probs"] = [
        [value - log_ratio / elements for value in step] for step in first["rollout_log_probs"]
    ]
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    config = _config(tmp_path, per_device_train_batch_size=len(rows), behavior_gap_tolerance=1e9, weight_decay=0.1)
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    logged = trainer.state.log_history[0]
    assert logged["skipped_step"] == 1.0 and logged["refused_units"] == 1.0
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())


@pytest.mark.parametrize("bf16_optimizer", [False, True])
def test_a_step_whose_units_carry_no_gradient_applies_no_weight_decay(recorded, tmp_path, bf16_optimizer):
    """Every group ties, so every advantage is 0: a step would only decay the weights. The optimizer does not run, so
    AdamWBF16 counts no step either, which would shrink the bias correction of every later one."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, drop_tied_groups=False, weight_decay=0.1)
    rows = _rows(store, policy, config, valid_outputs=1.0)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    trainer = ContinuousPolicyTrainer(
        model=model,
        args=config,
        train_dataset=Gem4Rows(rows),
        processing_class=tokenizer,
        data_collator=Gem4UpdateCollator(tokenizer, model.config.prompt_max_len),
        parallelism_config=ParallelismConfig(),
        bf16_optimizer=bf16_optimizer,
        evaluator=Gem4GaussianEvaluator(),
    )
    trainer.train()
    assert trainer.state.log_history[0]["skipped_step"] == 1.0
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    assert type(optimizer).__name__ == ("AdamWBF16" if bf16_optimizer else "AdamW")
    assert not any(optimizer.state.values())


def test_skipped_steps_log_their_loss_and_too_many_in_a_row_raise(recorded, tmp_path):
    """A skipped step leaves the policy where it was, so tied rows keep skipping: the run logs each step's loss as
    computed and stops loudly past max_consecutive_skipped_steps."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, drop_tied_groups=False, max_steps=3, max_consecutive_skipped_steps=3)
    rows = _rows(store, policy, config, valid_outputs=1.0)
    trainer = _trainer(model, tokenizer, copy.deepcopy(rows), config)
    trainer.train()
    steps = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert [entry["skipped_step"] for entry in steps] == [1.0, 1.0, 1.0]
    assert all(math.isfinite(entry["loss"]) for entry in steps)
    stopping = _config(tmp_path, drop_tied_groups=False, max_steps=3, max_consecutive_skipped_steps=1)
    with pytest.raises(RuntimeError, match=r"Optimizer steps 1-2 all applied nothing"):
        _trainer(model, tokenizer, copy.deepcopy(rows), stopping).train()


def test_a_micro_batch_with_no_usable_unit_is_left_out_of_the_ratio_averages(recorded, tmp_path):
    """Counted as 0, a micro-batch whose every unit was refused would halve the step's logged ratio."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    trainer = _trainer(model, tokenizer, rows, _config(tmp_path))
    usable = _scored_batch(trainer, tokenizer, model, rows)
    refused = {**usable, "rollout_log_probs": usable["rollout_log_probs"] - 100.0}
    with torch.no_grad():
        trainer.compute_loss(model, refused)
        trainer.compute_loss(model, usable)
    logged = trainer._stored_metrics["train"].flush()
    assert logged["refused_units"] == BATCH / 2
    assert logged["ratio"] == pytest.approx(1.0, abs=1e-6) and logged["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert logged["ess_fraction"] == pytest.approx(1.0) and logged["log_ratio_p50"] == pytest.approx(0.0, abs=1e-6)


def test_a_unit_clipped_where_its_advantage_pushes_carries_no_gradient(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    trainer = _trainer(model, tokenizer, rows, _config(tmp_path))
    batch = _scored_batch(trainer, tokenizer, model, rows)
    elements = batch["element_mask"].sum((1, 2), keepdim=True)
    batch["rollout_log_probs"] -= 0.5 / elements
    for sign, carrying in ((1.0, 0), (-1.0, BATCH)):
        batch["advantages"] = torch.full((BATCH,), sign)
        trainer._window_counts = None
        trainer.compute_loss(model, batch)
        assert trainer._window_counts[1] == carrying


def test_the_clip_holds_the_gradient_only_where_the_advantage_pushes_past_it():
    ratio = torch.tensor([1.5, 1.5, 0.5, 0.5, 1.0], requires_grad=True)
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0])
    surrogate, flat = _clipped_surrogate(ratio, advantages, 0.8, 1.2)
    assert flat.tolist() == [True, False, False, True, False]
    assert torch.allclose(surrogate, torch.tensor([-1.2, 1.5, -0.5, 0.8, -1.0]))
    surrogate.sum().backward()
    assert (ratio.grad == 0).tolist() == flat.tolist()


def test_the_analytic_gaussian_kl_matches_torch_and_a_monte_carlo_estimate():
    mean_p, mean_q = torch.tensor([0.3, -1.0]), torch.tensor([0.1, -0.7])
    log_std_p, log_std_q = torch.tensor([0.1, 0.2]).log(), torch.tensor([0.15, 0.1]).log()
    kl = gaussian_kl(mean_p, log_std_p, mean_q, log_std_q)
    expected = kl_divergence(Normal(mean_p, log_std_p.exp()), Normal(mean_q, log_std_q.exp()))
    assert torch.allclose(kl, expected, rtol=1e-5)
    draws = mean_p + log_std_p.exp() * torch.randn(400_000, 2, generator=torch.Generator().manual_seed(0))
    log_ratio = gaussian_log_density(draws, mean_p, log_std_p) - gaussian_log_density(draws, mean_q, log_std_q)
    assert torch.allclose(log_ratio.mean(0), kl, rtol=0.02)


def test_the_update_ends_at_the_first_step_whose_approx_kl_passes_target_kl(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, max_steps=4, target_kl=1e-6)
    trainer = _trainer(model, tokenizer, _rows(store, policy, config), config)
    trainer.train()
    steps = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert [(entry["step"], entry["skipped_step"]) for entry in steps] == [(1, 0.0), (2, 1.0)]
    assert steps[1]["approx_kl"] > 1e-6 and trainer.state.global_step == 2
    # The analytic KL reads the means the snapshot froze, so the step the first one moved reads it above 0.
    assert steps[0]["analytic_kl"] == 0.0 < steps[1]["analytic_kl"]


def test_an_update_ends_at_target_kl_on_a_step_that_also_holds_a_unit_past_max_log_ratio(recorded, tmp_path):
    """One row's unit sits 120 nats past its recorded density and the others 0.5 nats: the step is skipped for the
    first, and the others' approx KL passes target_kl, which ends the update there instead of skipping every step."""
    store, policy, model, tokenizer = recorded
    rows = _rows(store, policy, _config(tmp_path))
    for index, row in enumerate(rows):
        log_ratio = 120.0 if index == 0 else 0.5
        elements = sum(row["action_mask"]) * len(row["policy_actions"][0])
        row["rollout_log_probs"] = [
            [value - log_ratio / elements for value in step] for step in row["rollout_log_probs"]
        ]
    config = _config(
        tmp_path, per_device_train_batch_size=len(rows), max_steps=3, target_kl=1e-6, behavior_gap_tolerance=1e9
    )
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    steps = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert [(entry["step"], entry["skipped_step"], entry["refused_units"]) for entry in steps] == [(1, 1.0, 1.0)]
    assert steps[0]["approx_kl"] > 1e-6 and trainer.state.global_step == 1


def test_constant_action_dims_leave_every_log_density(recorded, tmp_path):
    """Dimensions 9 and 10 have q01 == q99, as PandaOmron's base yaw and torso do in CloseFridge: whatever a sample
    holds there executes as one action, so neither the gate nor the loss reads them."""
    store, policy, model, tokenizer = recorded
    bounds = policy.action_bounds
    q01, q99 = list(bounds.q01), list(bounds.q99)
    for dim in (9, 10):
        q01[dim] = q99[dim] = 0.0
    dims = BoundsQ99(q01=tuple(q01), q99=tuple(q99), mask=bounds.mask).varying_dims
    assert [dim for dim, kept in enumerate(dims) if not kept] == [9, 10]
    rows = _rows(store, policy, _config(tmp_path))[:BATCH]
    trainer = _trainer(model, tokenizer, rows, _config(tmp_path))
    trainer._score_before_update(rows)
    for row in rows:
        row["rollout_log_probs"] = [
            step[:9] + [step[9] + 3.0, step[10] - 3.0] + step[11:] for step in row["rollout_log_probs"]
        ]
    trainer.data_collator = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, scored_dims=dims)
    assert max(trainer._score_before_update(copy.deepcopy(rows))) < 1e-4
    trainer.data_collator = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)
    assert trainer._score_before_update(copy.deepcopy(rows))[0] == pytest.approx(3.0, abs=1e-4)
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, scored_dims=dims)(rows)
    moved = {**batch, "policy_actions": batch["policy_actions"] + 100.0 * ~torch.tensor(dims)}
    assert torch.equal(trainer.compute_loss(model, batch), trainer.compute_loss(model, moved))


@pytest.mark.parametrize("reduction", ["decision", "trajectory"])
def test_a_step_reduces_to_one_mean_however_its_rows_split_over_micro_batches(recorded, tmp_path, reduction):
    """Rows that execute 1 or 4 steps put unequal unit counts in each micro-batch at action level, and rollout 0 fewer
    units than the others. One micro-batch of 4 and four accumulated micro-batches of 1 must log the same loss and
    gradient norm: each divides by the step's count, not its own; the gradients are averaged over ranks as over
    accumulated micro-batches."""
    store, policy, model, tokenizer = recorded
    base = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    rows = _rows(store, policy, _config(tmp_path))
    for index, row in enumerate(rows):
        if row["trajectory_index"] == 0 or index % 3 == 0:
            row["action_mask"] = [True] + [False] * (len(row["action_mask"]) - 1)
    logged = []
    for batch_size, accumulation in ((4, 1), (1, 4)):
        model.load_state_dict(base)
        config = _config(
            tmp_path,
            output_dir=str(tmp_path / f"run-{batch_size}"),
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            logprob_level="action",
            loss_reduction=reduction,
        )
        trainer = _trainer(model, tokenizer, copy.deepcopy(rows), config)
        trainer.train()
        logged.append(trainer.state.log_history[0])
    whole, split = logged
    # Batch shapes 4 and 1 round the forward apart by about 1e-5.
    assert split["loss"] == pytest.approx(whole["loss"], rel=1e-4, abs=1e-5)
    assert split["grad_norm"] == pytest.approx(whole["grad_norm"], rel=1e-4)


_SEAM_SETTINGS = {
    "behavior": {},
    "trainer": {"old_log_prob_source": "trainer"},
    "corrected": {"old_log_prob_source": "trainer", "behavior_correction": True},
    "trajectory": {"loss_reduction": "trajectory"},
    "corrected-trajectory": {
        "old_log_prob_source": "trainer",
        "behavior_correction": True,
        "loss_reduction": "trajectory",
    },
    "value": {"advantage_estimator": "value"},
}


@pytest.mark.parametrize("level", ["chunk", "action", "element"])
@pytest.mark.parametrize("settings", list(_SEAM_SETTINGS))
def test_the_evaluation_seam_reproduces_the_gaussian_objective_bit_for_bit(recorded, tmp_path, level, settings):
    """Against the objective stated straight over GEM-4's elements: the trainer scores the rows with a policy moved off
    the worker's, which then moves again, so both denominators differ from it and from each other; on a padded batch
    one unit is refused and some clip, at the batch's own normalizer and at a step's."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, logprob_level=level, **_SEAM_SETTINGS[settings])
    if config.advantage_estimator == "value":
        model.attach_value_head()
    rows, bootstrap_rows = _update(store, policy, config)
    if config.loss_reduction == "trajectory":
        # A rollout one decision short, so no unit weighs 1 and the weight's place among the factors shows.
        first = rows[0]["trajectory_index"]
        del rows[max(index for index, row in enumerate(rows) if row["trajectory_index"] == first)]
    trainer = _trainer(model, tokenizer, rows, config, bootstrap_rows)
    generator = torch.Generator().manual_seed(1)

    def move(scale: float) -> None:
        with torch.no_grad():
            for parameter in model.action_decoder.parameters():
                parameter.add_(scale * torch.randn(parameter.shape, generator=generator))

    move(0.002)
    trainer._score_before_update(rows)
    collated = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows[:BATCH])
    with torch.no_grad():
        scored = gaussian_log_density(
            torch.where(collated["element_mask"], collated["policy_actions"], 0.0),
            *(lambda out: (out.mean_actions, out.action_log_std))(
                model(**policy_forward_inputs(collated), perturb_head_input=False)
            ),
        )
    frozen = torch.tensor([row["old_log_probs"] for row in rows[:BATCH]])
    assert torch.equal(frozen, scored)
    assert not torch.equal(frozen[collated["element_mask"]], collated["rollout_log_probs"][collated["element_mask"]])
    if config.loss_reduction == "trajectory":
        units = [trainer.evaluator.row_units(row, level) for row in rows]
        weights = trajectory_unit_weights(units, [row["trajectory_index"] for row in rows])
        assert weights == reference_trajectory_unit_weights(rows, level)
        for row, weight in zip(rows, weights, strict=True):
            row["unit_weight"] = weight
        assert 1.0 not in {row["unit_weight"] for row in rows[:BATCH]}
    move(0.004)
    with torch.no_grad():
        # A wider Gaussian than the frozen one, so the analytic KL is not symmetric in its two policies.
        model.action_distribution.log_std.add_(0.1)
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, batch_size=BATCH + 2)(rows[:BATCH])
    batch["rollout_log_probs"][1, 0, 0] += 60.0
    batch["old_log_probs"][2, 0, 0] += 60.0
    stored = []
    trainer.store_metrics = lambda metrics, train_eval, rows=1: stored.append((metrics, rows))
    step_counts = trainer._step_counts([batch])
    plain = reference_gaussian_objective(model, batch, config, level=trainer.logprob_level)
    assert step_counts.tolist() == [float(plain.unit_count), float(plain.row_count)]
    for num_items_in_batch, accumulation in ((None, 1), (torch.tensor([11.0, 7.0], dtype=torch.float64), 3)):
        trainer.current_gradient_accumulation_steps = accumulation
        trainer._window_counts = None
        model.zero_grad(set_to_none=True)
        loss, evaluation = trainer.compute_loss(
            model, batch, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        reference = reference_gaussian_objective(
            model,
            batch,
            config,
            level=trainer.logprob_level,
            num_items_in_batch=num_items_in_batch,
            scale=float(accumulation),
        )
        reference.loss.backward()
        assert torch.equal(loss, reference.loss)
        log_ratio = evaluation.log_ratios(config.old_log_prob_source)
        assert torch.equal(log_ratio, reference.log_ratio.reshape(log_ratio.shape))
        assert gradients.keys() == {name for name, p in model.named_parameters() if p.grad is not None}
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                assert torch.equal(gradients[name], parameter.grad), name
        (metrics, weight), (usable_metrics, usable_weight) = stored[-2:]
        assert weight == 1 and usable_weight == reference.usable_weight == 1
        for got, want in ((metrics, reference.metrics), (usable_metrics, reference.usable_metrics)):
            assert got.keys() == want.keys()
            assert all(torch.equal(got[key], want[key]) for key in want), [
                key for key in want if not torch.equal(got[key], want[key])
            ]
        assert torch.equal(trainer._window_counts, reference.counts)
        assert float(reference.metrics["refused_units"]) == 1 and float(reference.usable_metrics["approx_kl"]) > 0
    assert float(reference.usable_metrics["clip_fraction"]) > 0


class _DivisorDropsAUnit(Gem4GaussianEvaluator):
    """Counts one unit fewer for the step's divisor than its evaluations score."""

    def unit_mask(self, batch, level):
        units = super().unit_mask(batch, level).clone()
        units[0, 0] = False
        return units


def test_an_evaluation_counting_other_units_than_the_divisor_is_refused(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path)
    rows = _rows(store, policy, config)[:BATCH]
    trainer = _trainer(model, tokenizer, rows, config)
    batch = _scored_batch(trainer, tokenizer, model, rows)
    trainer.evaluator = _DivisorDropsAUnit()
    with pytest.raises(ValueError, match="_DivisorDropsAUnit scored other units or decisions"):
        trainer.compute_loss(model, batch)


def test_old_log_probs_without_the_moments_the_kl_reads_are_refused(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path)
    rows = _rows(store, policy, config)[:BATCH]
    trainer = _trainer(model, tokenizer, rows, config)
    batch = _scored_batch(trainer, tokenizer, model, rows)
    del batch["old_means"], batch["old_log_std"]
    with pytest.raises(ValueError, match="old_log_probs without the old_means"):
        trainer.compute_loss(model, batch)


def test_row_units_agree_with_the_evaluation_on_a_row_that_counts_nothing(recorded, tmp_path):
    """A row whose steps all went unexecuted counts no unit and weighs nothing in its rollout."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, loss_reduction="trajectory")
    rows = _rows(store, policy, config)[:BATCH]
    rows[1]["action_mask"] = [False] * len(rows[1]["action_mask"])
    trainer = _trainer(model, tokenizer, rows, config)
    trainer._score_before_update(rows)
    assert trainer.evaluator.row_units(rows[1], "chunk") == 0

    class _Undeclared(Gem4GaussianEvaluator):
        FROZEN_FIELDS = ("old_log_probs", "old_means")

    trainer.evaluator = _Undeclared()
    with pytest.raises(ValueError, match=r"froze \['old_log_std'\], which its FROZEN_FIELDS do not name"):
        trainer._score_before_update(rows)


def test_gem4_refuses_a_kl_coef_it_has_no_reference_kl_for(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, kl_coef=0.1)
    with pytest.raises(ValueError, match="kl_coef"):
        ContinuousPolicyTrainer(
            model=model,
            args=config,
            train_dataset=Gem4Rows(_rows(store, policy, config)),
            data_collator=Gem4UpdateCollator(tokenizer, model.config.prompt_max_len),
            parallelism_config=ParallelismConfig(),
            evaluator=Gem4GaussianEvaluator(),
            reference_model=copy.deepcopy(model),
        )


def test_a_logprob_level_the_evaluator_does_not_score_is_refused(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    assert set(Gem4GaussianEvaluator.LOGPROB_LEVELS) < set(get_args(LogprobLevel))

    class ChunkOnly(Gem4GaussianEvaluator):
        LOGPROB_LEVELS = ("chunk",)

    config = _config(tmp_path, logprob_level="action")
    with pytest.raises(ValueError, match="logprob_level='action' is no likelihood unit ChunkOnly scores"):
        ContinuousPolicyTrainer(
            model=model,
            args=config,
            train_dataset=Gem4Rows(_rows(store, policy, config)),
            data_collator=Gem4UpdateCollator(tokenizer, model.config.prompt_max_len),
            parallelism_config=ParallelismConfig(),
            evaluator=ChunkOnly(),
        )


def test_trajectory_reduction_weighs_a_short_and_a_long_rollout_alike(recorded, tmp_path):
    rows = [{"trajectory_index": 0, "action_mask": [True, True]}] * 2 + [
        {"trajectory_index": 1, "action_mask": [True, False]}
    ] * 6
    for level, totals in (("chunk", 4.0), ("action", 5.0)):
        units = [Gem4GaussianEvaluator().row_units(row, level) for row in rows]
        weights = trajectory_unit_weights(units, [row["trajectory_index"] for row in rows])
        assert units == [1 if level == "chunk" else sum(row["action_mask"]) for row in rows]
        assert sum(w * u for w, u in zip(weights[:2], units[:2], strict=True)) == pytest.approx(totals)
        assert sum(w * u for w, u in zip(weights[2:], units[2:], strict=True)) == pytest.approx(totals)
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, loss_reduction="trajectory")
    sampled = _rows(store, policy, config)[:BATCH]
    trainer = _trainer(model, tokenizer, sampled, config)
    batch = _scored_batch(trainer, tokenizer, model, sampled)
    batch["unit_weight"] = torch.ones(BATCH)
    plain = trainer.compute_loss(model, batch)
    batch["unit_weight"] = torch.full((BATCH,), 2.0)
    assert torch.allclose(trainer.compute_loss(model, batch), 2.0 * plain)


def test_gae_matches_the_recursion_by_hand():
    rewards, values = torch.tensor([0.0, 0.5, 1.0]), torch.tensor([0.2, 0.4, 0.3])
    gamma, lam = 0.9, 0.8
    deltas = [0.0 + gamma * 0.4 - 0.2, 0.5 + gamma * 0.3 - 0.4, 1.0 - 0.3]
    expected = [
        deltas[0] + gamma * lam * (deltas[1] + gamma * lam * deltas[2]),
        deltas[1] + gamma * lam * deltas[2],
        deltas[2],
    ]
    discounts = torch.full((3,), gamma)
    assert torch.allclose(
        generalized_advantages(rewards, values, discounts, gae_lambda=lam, bootstrap_value=0.0), torch.tensor(expected)
    )


def test_groups_whose_rewards_all_tie_are_refused_or_kept_with_no_advantage(recorded, tmp_path):
    store, policy, _, _ = recorded
    with pytest.raises(ValueError, match="tied on its rewards"):
        _rows(store, policy, _config(tmp_path), valid_outputs=1.0)
    rows = _rows(store, policy, _config(tmp_path, drop_tied_groups=False), valid_outputs=1.0)
    assert rows and {row["advantages"] for row in rows} == {0.0}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"gae_lambda": 0.9}, "gae_lambda"),
        ({"truncation": "terminal"}, "truncation"),
        ({"discount_unit": "decision"}, "discount_unit"),
        ({"value_learning_rate": 1e-5}, "value_learning_rate"),
        ({"advantage_estimator": "value", "value_learning_rate": 0.0}, "value_learning_rate"),
        ({"advantage_estimator": "value", "scale_rewards": "batch"}, "scale_rewards"),
        ({"action_std_bounds": [0.2, 0.1]}, "action_std_bounds"),
        ({"clip_epsilon_low": 1.0}, "clip_epsilon_low"),
        ({"behavior_correction": True}, "behavior_correction"),
        ({"max_log_ratio": 41.0}, "max_log_ratio"),
    ],
)
def test_the_config_refuses_what_its_estimator_does_not_read(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(tmp_path, **overrides)


def test_the_value_head_and_std_bounds_survive_a_save_and_clamp_sampling(tmp_path):
    model = Gem4Policy(robocasa_tiny_gem4_config())
    model.attach_value_head()
    model.apply_action_std_bounds((0.2, 0.3))
    assert torch.allclose(model.action_distribution.effective_log_std().exp(), torch.full((12,), 0.2))
    model.save_pretrained(tmp_path / "policy")
    loaded = Gem4Policy.from_pretrained(tmp_path / "policy")
    assert loaded.config.action_std_bounds == (0.2, 0.3)
    assert loaded.action_distribution.std_bounds == (0.2, 0.3)
    for (name, saved), restored in zip(
        model.value_head.state_dict().items(), loaded.value_head.state_dict().values(), strict=True
    ):
        assert torch.equal(saved, restored), name


@pytest.mark.parametrize("trainable", [False, True])
def test_the_update_holds_the_exploration_std_unless_it_is_trainable(recorded, tmp_path, trainable):
    """The Gaussian baseline learns the mean at a fixed exploration std; action_std_trainable trains the log std with
    the policy again, as Adam's first step at the learning rate shows."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, learning_rate=1e-4, max_grad_norm=0.0, action_std_trainable=trainable)
    SCRIPT._hold_sampled_std(model, config, list(store), resumed=False)
    before = model.action_distribution.log_std.detach().clone()
    _trainer(model, tokenizer, _rows(store, policy, config), config).train()
    moved = (model.action_distribution.log_std - before).abs()
    if trainable:
        torch.testing.assert_close(moved, torch.full_like(moved, 1e-4), rtol=1e-2, atol=0)
    else:
        assert not model.action_distribution.log_std.requires_grad and not moved.any()


def test_a_std_floor_keeps_shaping_noise_from_becoming_full_size_advantages(recorded, tmp_path):
    """Groups of two differing only by a small shaping term: z-scoring divides each spread by itself and hands out
    advantages near 1/sqrt(2), where a floor of 0.1 under the std leaves |r0 - r1| / 2 / 0.1001."""
    store, policy, _, _ = recorded
    weights = {"action_smoothness": 1e-2}
    spreads = [
        abs(episode_reward(first, weights) - episode_reward(second, weights))
        for first, second in group_rollouts(store)
    ]
    floored = _rows(store, policy, _config(tmp_path), **weights)
    unfloored = _rows(store, policy, _config(tmp_path, advantage_std_floor=0.0), **weights)
    # Rows run rollout by rollout, three decisions each, a group's two members in turn.
    by_member = [[abs(row["advantages"]) for row in rows[::3]] for rows in (floored, unfloored)]
    expected_floored = [spread / 2 / (0.1 + 1e-4) for spread in spreads for _ in range(2)]
    expected_unfloored = [spread / 2 / (spread / math.sqrt(2) + 1e-4) for spread in spreads for _ in range(2)]
    assert by_member[0] == pytest.approx(expected_floored, rel=1e-4)
    assert max(by_member[0]) < 0.02
    assert by_member[1] == pytest.approx(expected_unfloored, rel=1e-4)


def test_native_success_is_reported_apart_from_the_shaping_reward(recorded):
    trajectories = list(recorded[0])
    metrics = SCRIPT._reward_metrics(trajectories, {"task_success": 1.0, "action_smoothness": 2.0})
    smoothness = [
        -np.abs(np.diff(np.asarray([t.executed_action for t in trajectory.transitions]), axis=0)).mean()
        for trajectory in trajectories
    ]
    assert metrics["native_success_rate"] == 0.5
    assert metrics["shaping_reward"] == pytest.approx(2 * np.mean(smoothness))
    assert metrics["episode_reward"] == pytest.approx(0.5 + 2 * np.mean(smoothness))


@pytest.mark.parametrize(
    ("carried", "sampled_std", "asked", "allow", "refusal"),
    [
        (None, 0.1, [0.08, 0.16], False, None),
        (None, 0.079, [0.08, 0.16], False, "move the standard deviation"),
        ((0.08, 0.16), 0.1, [0.05, 0.2], False, "allow_action_std_bounds_change"),
        ((0.08, 0.16), 0.1, [0.05, 0.2], True, None),
        ((0.08, 0.16), 0.2, [0.08, 0.3], True, "move the standard deviation"),
    ],
    ids=["first-bounds", "outside", "changed", "changed-allowed", "changed-moves-std"],
)
def test_std_bounds_hold_across_rounds_and_never_move_the_sampled_std(
    tmp_path, carried, sampled_std, asked, allow, refusal
):
    """A raw std of 0.2 under [0.08, 0.16] sampled at 0.16; wider bounds [0.08, 0.3] would score it at 0.2."""
    model = Gem4Policy(robocasa_tiny_gem4_config())
    if carried is not None:
        model.apply_action_std_bounds(carried)
    model.set_action_std(sampled_std)
    sampled = model.action_distribution.effective_log_std()
    config = _config(tmp_path, action_std_bounds=asked, allow_action_std_bounds_change=allow)
    if refusal is not None:
        with pytest.raises(ValueError, match=refusal):
            SCRIPT._hold_sampled_std(model, config, [], resumed=False)
        return
    SCRIPT._hold_sampled_std(model, config, [], resumed=False)
    assert model.config.action_std_bounds == tuple(asked)
    assert torch.equal(model.action_distribution.effective_log_std(), sampled)


def test_rollouts_sampled_at_a_set_std_name_it_and_rescore_at_it(tmp_path):
    """The worker samples at the std its sampling settings name and refuses one its policy does not hold. The same
    weights rescore the recorded densities once the update sets that std, which a resumed update leaves to its
    checkpoint, and an action_std naming another std is refused. The recorded numerics carry the std, so a policy
    left at another one fails the behavior check."""
    store, demonstration = build_rollout_source(tmp_path)
    policy = build_rollout_policy(store, demonstration, "gem4:tiny")
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    torch.manual_seed(0)
    model = Gem4Policy(robocasa_tiny_gem4_config())
    fresh = Gem4Policy(robocasa_tiny_gem4_config())
    fresh.load_state_dict(model.state_dict())
    model.set_action_std(0.2)
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION, max_batch=BATCH)
    record_gem4_rollouts(store, demonstration, policy, worker, groups=1, group_size=2, action_std=0.2)
    assert sampled_action_std(store) == 0.2
    assert recorded_numerics(store)["action_std"] == pytest.approx([0.2] * 12)
    trajectory = next(iter(store))
    decision = trajectory.decisions[0]
    recorded_densities = torch.tensor(decision.output.action_log_probs)
    prepared = prepare_recorded(policy, trajectory, decision)
    fresh.eval()

    def gap() -> float:
        with torch.no_grad():
            scored = gem4_action_logprobs(fresh, tokenizer, prepared, decision.output.policy_actions, BATCH)
        return float((scored - recorded_densities).abs().max())

    assert gap() > 0.1
    with pytest.raises(ValueError, match="action_std 0.2"):
        Gem4ModelWorker(fresh, tokenizer, policy_version=VERSION).act_batch(
            [prepared.payload], {"temperature": 1.0, "action_std": 0.2}
        )
    with pytest.raises(ValueError, match=r"differ"):
        verify_behavior_policy(store, None, gem4_numerics(fresh, batch_size=BATCH), required=True)
    SCRIPT._hold_sampled_std(fresh, _config(tmp_path), list(store), resumed=True)
    assert gap() > 0.1
    with pytest.raises(ValueError, match="action_std asks for 0.3"):
        SCRIPT._hold_sampled_std(fresh, _config(tmp_path, action_std=0.3), list(store), resumed=False)
    SCRIPT._hold_sampled_std(fresh, _config(tmp_path, action_std=0.2), list(store), resumed=False)
    assert gap() < 1e-4
    verify_behavior_policy(store, None, gem4_numerics(fresh, batch_size=BATCH), required=True)


def test_an_action_std_the_unnamed_rollouts_were_not_sampled_at_is_refused(recorded, tmp_path):
    """Rollouts that name no std were sampled at the checkpoint's own, which action_std must then name."""
    store, _, model, _ = recorded
    with pytest.raises(ValueError, match="action_std asks for 0.2"):
        SCRIPT._hold_sampled_std(model, _config(tmp_path, action_std=0.2), list(store), resumed=False)
    model.set_action_std(0.2)
    SCRIPT._hold_sampled_std(model, _config(tmp_path, action_std=0.2), list(store), resumed=False)


def test_the_loader_samples_at_the_std_it_is_given_in_bf16(recorded, tmp_path):
    store, policy, _, _ = recorded
    checkpoint = str(build_tiny_robocasa_gem4(tmp_path / "checkpoint"))
    bounds = {"action_bounds": policy.action_bounds, "proprio_bounds": policy.proprio_bounds}
    _, worker = load_gem4_policy(checkpoint, store.images, device="cpu", action_std=0.2, **bounds)
    log_std = worker.model.action_distribution.log_std
    assert log_std.dtype == torch.bfloat16
    assert torch.equal(log_std, torch.full_like(log_std, math.log(0.2)))
    _, kept = load_gem4_policy(checkpoint, store.images, device="cpu", **bounds)
    assert torch.equal(kept.model.action_distribution.log_std, torch.full_like(log_std, math.log(0.1)))


def test_the_gem4_worker_reads_temperature_as_its_mode_alone(recorded):
    store, policy, model, tokenizer = recorded
    trajectory = next(iter(store))
    prepared = prepare_recorded(policy, trajectory, trajectory.decisions[0])
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION)
    assert worker.act_batch([prepared.payload], {"temperature": 0.0})[0]["log_probs"] is None
    sampled = worker.act_batch([prepared.payload], {"temperature": 1.0, "seed": 1}, [DecisionKey("episode", 0, 0)])
    assert sampled[0]["log_probs"] is not None
    with pytest.raises(ValueError, match="scale neither"):
        worker.act_batch([prepared.payload], {"temperature": 0.5})


def test_a_seeded_gem4_decision_draws_alike_at_any_row(recorded):
    """Under a sampling seed, a decision draws the same action noise alone, its padding repeating it, as at row 2
    beside two others. Another seed draws other noise, and a seeded batch that names no decisions is refused."""
    store, policy, model, tokenizer = recorded
    payloads = [
        prepare_recorded(policy, trajectory, trajectory.decisions[0]).payload for trajectory in list(store)[:3]
    ]
    keys = [DecisionKey(f"episode-{index}", 0, 0) for index in range(3)]
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION, max_batch=BATCH)
    sampling = {"temperature": 1.0, "seed": 5}
    alone = worker.act_batch(payloads[2:], sampling, keys[2:])[0]
    assert worker.act_batch(payloads, sampling, keys)[2] == alone
    assert worker.act_batch(payloads[2:], {**sampling, "seed": 6}, keys[2:])[0]["actions"] != alone["actions"]
    with pytest.raises(ValueError, match="names none"):
        worker.act_batch(payloads, sampling)


def _collect_argv(tmp_path, *extra) -> list[str]:
    return [
        "--policy",
        "gem4",
        "--model",
        str(tmp_path / "checkpoint"),
        "--task",
        "CloseFridge",
        "--horizon",
        "10",
        "--sim-endpoints",
        "http://127.0.0.1:9",
        "--store",
        str(tmp_path / "store"),
        *extra,
    ]


class _Loaded(Exception):
    """Raised by a stand-in loader once it has seen what the script asks it for."""


@pytest.mark.parametrize(
    ("extra", "refusal"),
    [
        (("--temperature", "0.5"), "scale neither"),
        (("--temperature", "0", "--gem4-action-std", "0.2"), "needs --temperature 1"),
        (("--temperature", "1", "--gem4-action-std", "-0.2"), "above 0"),
        (("--temperature", "1", "--gem4-action-std", "0.2", "--policy", "chat"), "give --policy gem4"),
        (("--temperature", "1", "--gem4-action-std", "0.2"), None),
    ],
    ids=["temperature", "std-off-sampling", "std-negative", "std-on-chat", "std-reaches-the-loader"],
)
def test_collect_rollouts_samples_gem4_at_temperature_1_and_the_std_it_is_given(monkeypatch, tmp_path, extra, refusal):
    asked = {}

    def load(*_args, **kwargs):
        asked.update(kwargs)
        raise _Loaded

    monkeypatch.setattr(COLLECT, "load_gem4_policy", load)
    monkeypatch.setattr(COLLECT, "load_chat_policy", load)
    if refusal is not None:
        with pytest.raises(SystemExit, match=refusal):
            COLLECT.main(_collect_argv(tmp_path, *extra))
        assert not asked
        return
    with pytest.raises(_Loaded):
        COLLECT.main(_collect_argv(tmp_path, *extra))
    assert asked["action_std"] == 0.2


def _rounds_flags(tmp_path, recipe: str, *extra) -> list[str]:
    path = tmp_path / "recipe.yaml"
    path.write_text(f"environment: robocasa\n{recipe}")
    flags = ["--config", str(path), "--model", "m", "--out", str(tmp_path), "--task", "CloseFridge"]
    return [*flags, "--episodes", "1", "--group-size", "2", "--horizon", "10", *extra]


@pytest.mark.parametrize(
    ("recipe", "flag", "std"),
    [("advantage_estimator: group\n", "0.2", 0.2), ("action_std: 0.15\n", None, 0.15)],
    ids=["flag", "recipe"],
)
def test_rl_rounds_sample_at_temperature_1_and_round_0_alone_at_its_std(monkeypatch, tmp_path, recipe, flag, std):
    commands = []

    def run(script, command):
        commands.append(command)
        return json.dumps({"event": "summary"})

    monkeypatch.setattr(ROUNDS, "_run", run)
    monkeypatch.setattr(ROUNDS, "_newest", lambda round_dir: str(round_dir / "policy" / "checkpoint-1"))
    ROUNDS.main(_rounds_flags(tmp_path, recipe, "--rounds", "2", *(["--action-std", flag] if flag else [])))
    collects = [command for command in commands if str(ROUNDS.COLLECT) in command]
    marked = [("--temperature=1" in c, f"--gem4-action-std={std}" in c) for c in collects]
    assert marked == [(True, True), (True, False)]


@pytest.mark.parametrize(
    ("recipe", "extra"),
    [
        ("advantage_estimator: group\n", ("--first-round", "1", "--action-std", "0.2")),
        ("action_std: 0.15\n", ("--action-std", "0.2")),
        ("action_std_bounds: [0.08, 0.16]\n", ("--action-std", "0.2")),
    ],
    ids=["resumed", "recipe-differs", "clamped"],
)
def test_rl_rounds_refuse_a_round_0_std_the_update_would_refuse(tmp_path, recipe, extra):
    with pytest.raises(SystemExit):
        ROUNDS.parse_args(_rounds_flags(tmp_path, recipe, "--rounds", "2", *extra))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
