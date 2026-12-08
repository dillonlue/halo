"""The GEM-4 policy update on recorded rollouts: the first step scores every sample at ratio 1 and moves the policy toward
its advantages, PPO's targets come from the value head before the update, a resume trains against the snapshot the
update started from, the worker's densities divide the ratio once a parity gate and the recorded fingerprints and
numerics admit them, and the configuration refuses what an estimator does not read."""

import copy
import dataclasses
import math
import shutil
from pathlib import Path

import pytest
import torch

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.configs.robotics import Gem4RLScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.policies.gem4.action_distribution import gaussian_log_density
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.policies.gem4.provenance import gem4_fingerprints, gem4_numerics
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.rl.gem4_update_rows import Gem4UpdateCollator, verify_behavior_policy
from halo.robotics.rl.recorded_likelihoods import recorded_numerics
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
# The worker's sampling batch and the update's per-device batch, which must match.
BATCH = 4
SCRIPT = load_script_module("scripts/training/robocasa_gem4_rl.py")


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


def _element_log_densities(model, batch) -> torch.Tensor:
    output = model(**policy_forward_inputs(batch), perturb_head_input=False)
    return gaussian_log_density(batch["policy_actions"], output.mean_actions, output.action_log_std)


def _chunk_log_densities(model, tokenizer, rows) -> torch.Tensor:
    batch = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len)(rows)
    with torch.no_grad():
        scored = _element_log_densities(model, batch)
    new, _, _ = _at_level(scored, batch["rollout_log_probs"], batch["action_mask"], "chunk")
    return new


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
    assert torch.equal(torch.tensor([row["old_log_probs"] for row in rows]), expected)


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
    with pytest.raises(ValueError, match=r"\['dtype'\] differ"):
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
    for index, row in enumerate(rows):
        row |= {"old_log_probs": row["rollout_log_probs"], "advantages": 0.5 - index, "returns": float(index)}
        row["old_values"] = 0.0
    padded = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, batch_size=BATCH)(rows)
    assert padded["row_mask"].tolist() == [True] * (BATCH - 1) + [False]
    assert not padded["action_mask"][-1].any()
    trainer = _trainer(model, tokenizer, rows, config)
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
        sampled = worker.act_batch([prepared.payload], {"temperature": 1.0, "seed": 0})
        mean = worker.act_batch([prepared.payload], {"temperature": 0.0})
    finally:
        handle.remove()
    assert rows_seen == [BATCH, 1] and len(sampled) == len(mean) == 1
    assert worker.numerics == {
        "dtype": "float32",
        "attn_implementation": {"text": "sdpa", "vision": "sdpa"},
        "batch_size": BATCH,
        "fp32_action_decoder": False,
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
    rows = _rows(store, policy, _config(tmp_path, **settings))

    def run(name: str, max_steps: int, resume: bool = False):
        policy_model = Gem4Policy(robocasa_tiny_gem4_config())
        policy_model.attach_value_head()
        policy_model.load_state_dict(base)
        run_rows = copy.deepcopy(rows)
        saves = {"save_strategy": "steps", "save_steps": 1} if name == "resumed" else {}
        config = _config(tmp_path, output_dir=str(tmp_path / name), max_steps=max_steps, **settings, **saves)
        trainer = _trainer(policy_model, tokenizer, run_rows, config)
        trainer.train(resume_from_checkpoint=resume or None)
        return {entry["step"]: entry for entry in trainer.state.log_history if "loss" in entry}, run_rows

    whole, whole_rows = run("whole", 2)
    run("resumed", 1)
    resumed, resumed_rows = run("resumed", 2, resume=True)
    whole, resumed = whole[2], resumed[2]
    assert [row["old_log_probs"] for row in resumed_rows] == [row["old_log_probs"] for row in whole_rows]
    assert whole["ratio"] != pytest.approx(1.0, abs=1e-6)
    for key in ("loss", "ratio", "approx_kl", "clip_fraction", "value_loss"):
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
    for changed in ({"old_log_prob_source": "trainer"}, {"behavior_gap_tolerance": 1.0}):
        with pytest.raises(ValueError, match="computed under"):
            restore_behavior_snapshot(copy.deepcopy(rows), run_dir, snapshot_settings(_config(tmp_path, **changed)))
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
        ({"behavior_correction": True}, "behavior_correction"),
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
