"""The GEM-4 policy update on recorded rollouts: the first step scores every sample at ratio 1 and moves the policy toward
its advantages, PPO's targets come from the value head before the update, a resume trains against the snapshot the
update started from, and the configuration refuses what an estimator does not read."""

import copy
import math
import shutil
from pathlib import Path

import pytest
import torch

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.configs.robotics import Gem4RLScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.rl.gem4_update_rows import Gem4UpdateCollator
from halo.robotics.rollouts.policy_workers import Gem4ModelWorker
from halo.trainers.continuous_policy.behavior_snapshot import (
    SNAPSHOT_FILE,
    restore_behavior_snapshot,
    snapshot_settings,
)
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer, _at_level, policy_forward_inputs
from halo.trainers.continuous_policy.value_targets import generalized_advantages
from tests.common.gem4_policy import PROMPT_WORDS, robocasa_tiny_gem4_config
from tests.common.gem4_rollouts import build_rollout_policy, build_rollout_source, record_gem4_rollouts
from tests.common.repo import load_script_module
from tests.common.tiny_models import word_level_tokenizer

VERSION = 3
SCRIPT = load_script_module("scripts/training/robocasa_gem4_rl.py")


@pytest.fixture
def recorded(tmp_path):
    store, demonstration = build_rollout_source(tmp_path)
    policy = build_rollout_policy(store, demonstration, "gem4:tiny")
    torch.manual_seed(0)
    model = Gem4Policy(robocasa_tiny_gem4_config())
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    worker = Gem4ModelWorker(model, tokenizer, policy_version=VERSION)
    record_gem4_rollouts(store, demonstration, policy, worker, groups=2, group_size=2)
    return store, policy, model, tokenizer


def _config(tmp_path, **overrides) -> ContinuousPolicyConfig:
    settings = {
        "output_dir": str(tmp_path / "run"),
        "use_cpu": True,
        "bf16": False,
        "per_device_train_batch_size": 4,
        "max_steps": 1,
        "logging_steps": 1,
        "learning_rate": 1e-4,
        "lr_scheduler_type": "constant",
        "save_strategy": "no",
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 0,
    }
    return ContinuousPolicyConfig(**(settings | overrides))


def _rows(store, policy, config, **reward_weights) -> list[dict]:
    args = Gem4RLScriptArguments(
        rollout_store=str(store.root), policy_version=VERSION, reward_weights=reward_weights or {"task_success": 1.0}
    )
    return SCRIPT._update_rows(args, config, store, policy)


def _trainer(model, tokenizer, rows, config) -> ContinuousPolicyTrainer:
    return ContinuousPolicyTrainer(
        model=model,
        args=config,
        train_dataset=Gem4Rows(rows),
        processing_class=tokenizer,
        data_collator=Gem4UpdateCollator(tokenizer, model.config.prompt_max_len),
        parallelism_config=ParallelismConfig(),
    )


def _chunk_log_densities(model, tokenizer, rows) -> torch.Tensor:
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows)
    with torch.no_grad():
        output = model(**policy_forward_inputs(batch), actions=batch["policy_actions"], perturb_head_input=False)
    new, _, _ = _at_level(output.log_probs, batch["rollout_log_probs"], batch["action_mask"], "chunk")
    return new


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
    assert math.isfinite(logged["loss"])
    model.eval()
    after = _chunk_log_densities(model, tokenizer, rows)
    advantages = torch.tensor([row["advantages"] for row in rows])
    assert float((advantages * (after - before)).sum()) > 0


def test_the_value_estimator_runs_gae_on_the_value_head_before_the_update_and_trains_it(recorded, tmp_path):
    store, policy, model, tokenizer = recorded
    model.attach_value_head()
    config = _config(tmp_path, advantage_estimator="value", discount=0.9, gae_lambda=0.5)
    rows = _rows(store, policy, config)
    head = {name: parameter.detach().clone() for name, parameter in model.value_head.named_parameters()}
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    assert {row["old_values"] for row in rows} == {0.0}
    for row in rows:
        reward = 1.0 if row["trajectory_index"] % 2 == 0 else 0.0
        assert row["returns"] == pytest.approx(reward * (0.9 * 0.5) ** row["decisions_to_end"])
    advantages = torch.tensor([row["advantages"] for row in rows])
    assert float(advantages.mean()) == pytest.approx(0.0, abs=1e-6)
    assert math.isfinite(trainer.state.log_history[0]["value_loss"])
    assert any(not torch.equal(parameter, head[name]) for name, parameter in model.value_head.named_parameters())


def test_the_ratio_reads_the_trainers_own_scores_and_logs_the_gap_to_the_rollouts(recorded, tmp_path):
    """The old policy is the trainer's forward before the update; the worker's numbers only measure the mismatch."""
    store, policy, model, tokenizer = recorded
    config = _config(tmp_path, per_device_train_batch_size=len(_rows(store, policy, _config(tmp_path))))
    rows = _rows(store, policy, config)
    for row in rows:
        row["rollout_log_probs"] = [[value + 0.5 for value in step] for step in row["rollout_log_probs"]]
    trainer = _trainer(model, tokenizer, rows, config)
    trainer.train()
    logged = trainer.state.log_history[0]
    assert logged["ratio"] == pytest.approx(1.0, abs=1e-6)
    executed_elements = [sum(row["action_mask"]) * len(row["policy_actions"][0]) for row in rows]
    assert logged["rollout_gap"] == pytest.approx(0.5 * sum(executed_elements) / len(rows), rel=1e-4)


def test_a_resumed_update_trains_against_the_old_policy_the_update_started_from(recorded, tmp_path):
    """The resume loads partly trained weights; rescoring the rows with them would put the next step's ratio back at
    1. Restored from the snapshot, the resumed step logs what the uninterrupted run's step 2 logged."""
    store, policy, model, tokenizer = recorded
    base = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    rows = _rows(store, policy, _config(tmp_path))

    def run(name: str, max_steps: int, resume: bool = False):
        policy_model = Gem4Policy(robocasa_tiny_gem4_config())
        policy_model.load_state_dict(base)
        run_rows = copy.deepcopy(rows)
        saves = {"save_strategy": "steps", "save_steps": 1} if name == "resumed" else {}
        config = _config(tmp_path, output_dir=str(tmp_path / name), max_steps=max_steps, **saves)
        trainer = _trainer(policy_model, tokenizer, run_rows, config)
        trainer.train(resume_from_checkpoint=resume or None)
        return {entry["step"]: entry for entry in trainer.state.log_history if "loss" in entry}, run_rows

    whole, whole_rows = run("whole", 2)
    run("resumed", 1)
    resumed, resumed_rows = run("resumed", 2, resume=True)
    whole, resumed = whole[2], resumed[2]
    assert [row["old_log_probs"] for row in resumed_rows] == [row["old_log_probs"] for row in whole_rows]
    assert whole["ratio"] != pytest.approx(1.0, abs=1e-6)
    for key in ("loss", "ratio", "approx_kl", "clip_fraction"):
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
    restore_behavior_snapshot(moved_frames, run_dir, snapshot_settings(config))
    with pytest.raises(ValueError, match="computed under"):
        restore_behavior_snapshot(copy.deepcopy(rows), run_dir, {**snapshot_settings(config), "discount": 0.5})
    moved = copy.deepcopy(rows)
    moved[3]["rollout_log_probs"][0][0] += 1.0
    with pytest.raises(ValueError, match="row 3 differs"):
        restore_behavior_snapshot(moved, run_dir, snapshot_settings(config))
    reweighted = [{key: value for key, value in row.items() if key != "old_log_probs"} for row in rows]
    reweighted[0]["advantages"] += 1.0
    with pytest.raises(ValueError, match=r"row 0 arrives with other \['advantages'\]"):
        restore_behavior_snapshot(reweighted, run_dir, snapshot_settings(config))


def test_a_level_sums_only_the_executed_steps():
    new, old = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    executed = torch.tensor([[True, True, False], [True, False, False]])
    chunk_new, chunk_old, chunk_mask = _at_level(new, old, executed, "chunk")
    assert torch.allclose(chunk_new, torch.stack([new[0, :2].sum(), new[1, :1].sum()]))
    assert torch.allclose(chunk_old, torch.stack([old[0, :2].sum(), old[1, :1].sum()]))
    assert chunk_mask.tolist() == [True, True]
    action_new, _, action_mask = _at_level(new, old, executed, "action")
    assert torch.allclose(action_new[0, 1], new[0, 1].sum()) and float(action_new[0, 2]) == 0.0
    assert torch.equal(action_mask, executed)
    _, _, element_mask = _at_level(new, old, executed, "element")
    assert element_mask.shape == new.shape and not element_mask[0, 2].any()


def test_gae_matches_the_recursion_by_hand():
    rewards, values = torch.tensor([0.0, 0.5, 1.0]), torch.tensor([0.2, 0.4, 0.3])
    gamma, lam = 0.9, 0.8
    deltas = [0.0 + gamma * 0.4 - 0.2, 0.5 + gamma * 0.3 - 0.4, 1.0 - 0.3]
    expected = [
        deltas[0] + gamma * lam * (deltas[1] + gamma * lam * deltas[2]),
        deltas[1] + gamma * lam * deltas[2],
        deltas[2],
    ]
    assert torch.allclose(
        generalized_advantages(rewards, values, discount=gamma, gae_lambda=lam), torch.tensor(expected)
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
        ({"advantage_estimator": "value", "scale_rewards": "batch"}, "scale_rewards"),
        ({"action_std_bounds": [0.2, 0.1]}, "action_std_bounds"),
        ({"clip_epsilon_low": 1.0}, "clip_epsilon_low"),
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
