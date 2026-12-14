"""Synchronous RL rounds on the fake LIBERO server, each stage in this process: rl_rounds.py collects grouped rollouts
from a tiny checkpoint on a frozen cohort, robot_policy_rl.py updates it and saves it, and the next round collects from
the saved policy: SmolVLA's Flow-SDE, with a deterministic cohort evaluating each update, GEM-4's Gaussian, and a
command flow expert's joint token-and-flow update under rule feedback, its backbone exported and reloaded."""

import contextlib
import dataclasses
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest import mock

import pytest
import torch
import yaml
from transformers.trainer_utils import get_last_checkpoint

from halo.configs.robotics import RobotPolicyRLScriptArguments, RobotRolloutFeedback
from halo.entrypoints.script import init_training_script
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.robotics.artifacts import TrajectoryStore, file_sha256
from halo.robotics.datasets.splits import read_split
from halo.robotics.evaluation.cohorts import read_cohort, write_cohort
from halo.robotics.feedback.feedback_workers import RuleFeedbackWorker
from halo.robotics.policies.flow_expert.checkpoints import read_flow_expert_record
from halo.robotics.policies.libero_flow_families import (
    LIBERO_FLOW_FAMILIES,
    require_libero_flow_family,
    resolve_libero_flow_family,
)
from halo.robotics.policies.libero_flow_family import build_libero_flow_expert_config
from halo.robotics.policies.smolvla import release as smolvla_release
from halo.robotics.policies.smolvla.libero import build_libero_fingerprints, smolvla_numerics
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.policies.smolvla.release import load_smolvla_checkpoint
from halo.robotics.policies.vlm_conditioning.checkpoints import (
    BACKBONE_FILE_SHA256,
    CONDITIONING_FORMAT,
    SAVED_BACKBONE_DIR,
)
from halo.robotics.policies.vlm_conditioning.command_libero import CommandReplanRule, vlm_command_libero_fingerprints
from halo.robotics.rl.command_flow_evaluation import CommandFlowSdeEvaluator
from halo.robotics.rl.flow_update_rows import flow_bootstrap_row, read_flow_trace
from halo.robotics.rl.policy_bindings import RL_POLICY_BINDINGS
from halo.robotics.rl.recorded_likelihoods import recorded_sampling, verify_behavior_policy
from halo.robotics.rollouts import policy_loading
from halo.robotics.rollouts.policy_workers import build_flow_sampling, resolve_flow_schedule
from tests.common.gem4_policy import (
    PROMPT_WORDS,
    TINY_LIBERO_RELEASE_META,
    build_tiny_robocasa_gem4,
    patch_tiny_flow_release_loads,
    patch_tiny_release_loads,
    write_release_dir,
)
from tests.common.gem4_rollouts import write_recorded_rollouts
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.simulator_servers import LIBERO_FAKE, build_fake_cohort
from tests.common.smolvla_policy import CharacterTokenizer, release_dtype, save_tiny_libero_smolvla
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tiny_vlm_backbones import (
    MOVE_TO,
    build_forced_span_loader,
    command_span_ids,
    force_command_span,
    save_tiny_command_flow_expert,
    save_tiny_vlm_flow_expert,
)
from tests.cpu.robotics.test_gem4_native_libero import FAKE_TASK, SPATIAL_META

ROUNDS = load_script_module("scripts/robocasa/rl_rounds.py")
COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
UPDATE = load_script_module("scripts/training/robot_policy_rl.py")
PREPARE = load_script_module("scripts/robocasa/prepare_flow_rl.py")
BUILD = load_script_module("scripts/robocasa/build_cohort.py")
CHECK = load_script_module("scripts/robocasa/check_joint_gradients.py")
GROUP = 4
LEROBOT_FROZEN_TRUNK = {"vision_model", "connector", "embed_tokens", "text_layers"}
# The fake's episodes succeed at their third step, so a rollout's actions vary and its smoothness reward with them.
RECIPE = """\
policy: smolvla
model_name_or_path: set-by-the-rounds
rollout_store: set-by-the-rounds
reward_weights:
  action_smoothness: 1.0
advantage_estimator: group
per_device_train_batch_size: 8
num_train_epochs: 1
learning_rate: 1.0e-3
lr_scheduler_type: constant
save_strategy: epoch
save_only_model: true
logging_steps: 1
use_cpu: true
bf16: false
dataloader_pin_memory: false
report_to: none
"""


def _freeze(url, out, schedule: str, *extra: str) -> None:
    flags = ["--name", f"libero-{schedule}", "--backend", "libero", "--scene-split", "libero_object"]
    flags += ["--tasks", "pick_up_the_alphabet_soup,pick_up_the_milk", "--episodes-per-task", "1"]
    flags += ["--first-seed", "0", "--image-size", "32", "--executed-steps", "1", "--sim-endpoints", url, *extra]
    assert BUILD.main([*flags, "--flow-schedule", schedule, "--flow-steps", "4", "--out", str(out)]) == 0


def _update(argv: list[str], *patches) -> None:
    """robot_policy_rl.py's main in this process on ``argv`` under ``patches``, the tiny policy reading the character
    tokenizer."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "argv", [str(ROUNDS.UPDATE), *argv]))
        stack.enter_context(mock.patch("halo.entrypoints.script.install_log_tee"))
        stack.enter_context(mock.patch.object(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer))
        for patch in patches:
            stack.enter_context(patch)
        UPDATE.main()


def _in_process(script, command: list[str]) -> str:
    """rl_rounds.py's ``_run`` in this process, so the tiny policy reads the character tokenizer: the stage's stdout."""
    argv = command[command.index(str(script)) + 1 :]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        if script == ROUNDS.COLLECT:
            assert COLLECT.main(argv) == 0
        else:
            _update(argv)
    return output.getvalue()


def _first_step(checkpoint: Path) -> dict:
    return json.loads((checkpoint / "trainer_state.json").read_text())["log_history"][0]


@dataclass(frozen=True)
class _Rounds:
    release: Path
    start: Path
    recipe: Path
    out: Path
    records: list[dict]


@pytest.fixture(scope="module")
def rounds(tmp_path_factory) -> _Rounds:
    """Two rounds of GROUP rollouts on each of the cohort's two episodes from the tiny policy at the release's mixed
    dtypes, its action expert stored in fp32 by prepare_flow_rl.py, reading the character tokenizer, each round's
    update run on the deterministic cohort."""
    root = tmp_path_factory.mktemp("smolvla-rounds")
    release = save_tiny_libero_smolvla(root / "release", release_dtypes=True)
    start = root / "smolvla"
    assert PREPARE.main(["--policy", "smolvla", "--model", str(release), "--out", str(start)]) == 0
    recipe, out = root / "smolvla-grpo.yaml", root / "rounds"
    recipe.write_text(RECIPE)
    with pytest.MonkeyPatch.context() as patch, LIBERO_FAKE.running() as url:
        patch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
        patch.setattr(ROUNDS, "_run", _in_process)
        _freeze(url, root / "sde.json", "sqrt_tau")
        _freeze(url, root / "ode.json", "zero")
        flags = ["--config", str(recipe), "--model", str(start), "--out", str(out), "--rounds", "2", "--seed", "3"]
        flags += ["--cohort", str(root / "sde.json"), "--eval-cohort", str(root / "ode.json")]
        flags += ["--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    records = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    return _Rounds(release, start, recipe, out, records)


def test_smolvla_rounds_update_at_ratio_1_and_collect_the_next_round_from_the_saved_policy(rounds):
    """Each update's first step scores its rollouts at exactly their recorded densities, at the numerics the worker
    recorded, and moves the action expert alone, keeping every dtype; round 1 samples from round 0's saved update,
    reloaded at its stored dtypes, so its own update passes the same gate; each round's update runs the deterministic
    cohort."""
    records = rounds.records
    sampled_from = [str(rounds.start), records[0]["policy"]]
    assert [record["sampled_from"] for record in records] == sampled_from
    starts = []
    for round_index, (record, checkpoint) in enumerate(zip(records, sampled_from, strict=True)):
        store = TrajectoryStore(rounds.out / f"round-{round_index}" / "rollouts")
        policy, directory = load_smolvla_checkpoint(checkpoint)
        fingerprints = build_libero_fingerprints(policy.config, directory)
        trajectories = list(store)
        assert len(trajectories) == 2 * GROUP
        for trajectory in trajectories:
            assert trajectory.provenance["inference"] == smolvla_numerics(policy, batch_size=8)
            assert {d.output.fingerprints for d in trajectory.decisions} == {fingerprints}
            assert {d.output.policy_version for d in trajectory.decisions} == {round_index}
        first = _first_step(Path(record["policy"]))
        assert first["ratio"] == 1.0 and first["rollout_gap"] == 0.0
        assert first["log_ratio_p01"] == first["log_ratio_p99"] == 0.0
        assert record["evaluation"]["episodes"] == 2
        starts.append(
            {
                read_flow_trace(t.decisions[0].output.flow_trace, store.tensors).states[0, 0].numpy().tobytes()
                for t in trajectories
            }
        )
    # A seed per round: round 1 starts its paths from other noise than round 0's.
    assert not starts[0] & starts[1]
    before, _ = load_smolvla_checkpoint(str(rounds.start))
    dtypes = {name: p.dtype for name, p in before.named_parameters()}
    for round_index, record in enumerate(records):
        after, _ = load_smolvla_checkpoint(record["policy"])
        moved = {
            name.split(".")[0]
            for name, p in after.named_parameters()
            if not torch.equal(p, before.get_parameter(name))
        }
        # lerobot's split: the vision tower, connector, token embedding and text layers stay frozen.
        assert moved == {name.split(".")[0] for name, _ in after.named_parameters()} - LEROBOT_FROZEN_TRUNK, moved
        assert {name: p.dtype for name, p in after.named_parameters()} == dtypes
        before = after


def test_prepare_flow_rl_stores_the_trained_scope_in_fp32_and_the_trunk_as_it_was(rounds, tmp_path):
    release, _ = load_smolvla_checkpoint(str(rounds.release))
    prepared, _ = load_smolvla_checkpoint(str(rounds.start))
    expert = SmolVLAPolicy.ACTION_EXPERT_MODULES
    for name, parameter in prepared.named_parameters():
        expected = torch.float32 if name.split(".")[0] in expert else release_dtype(name)
        assert parameter.dtype == expected, name
        assert torch.equal(parameter, release.get_parameter(name).to(expected)), name
    assert PREPARE.main(["--policy", "smolvla", "--model", str(rounds.start), "--out", str(tmp_path / "again")]) == 0
    with pytest.raises(ValueError, match="no RL binding trains policy=gem4, action_expert=native_flow"):
        PREPARE.main(["--policy", "gem4", "--model", str(rounds.start), "--out", str(tmp_path / "gem4")])


@pytest.mark.parametrize(
    ("checkpoint", "scope"),
    [("release", "action_expert"), ("start", "full"), ("start", "backbone")],
    ids=["bf16-expert", "bf16-trunk", "bf16-trunk-alone"],
)
def test_the_update_refuses_to_train_parameters_stored_in_bf16(rounds, tmp_path, checkpoint, scope):
    """A bf16 step moves a weight by whole ulps, so the update trains only what the checkpoint stores in fp32: the
    release's bf16 expert, or the prepared checkpoint's bf16 trunk under a full fine-tune, is refused."""
    model = getattr(rounds, checkpoint)
    with pytest.raises(ValueError, match=rf"trainable_scope '{scope}' holds \['torch.bfloat16'\] parameters"):
        _update_round_0(rounds, tmp_path, f"--trainable_scope={scope}", model=model)


def test_an_update_ending_at_target_kl_saves_the_policy_the_next_round_collects_from(rounds, tmp_path, monkeypatch):
    """A target_kl below every step's approx KL past the first ends the update after one applied step; the round still
    saves its policy, and the next round samples from it and passes the same ratio-1 gate."""
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
    monkeypatch.setattr(ROUNDS, "_run", _in_process)
    recipe, out = tmp_path / "smolvla-grpo-kl.yaml", tmp_path / "rounds"
    recipe.write_text(f"{RECIPE}target_kl: 1.0e-12\n")
    with LIBERO_FAKE.running() as url:
        _freeze(url, tmp_path / "sde.json", "sqrt_tau")
        flags = ["--config", str(recipe), "--model", str(rounds.start), "--out", str(out), "--rounds", "2"]
        flags += ["--cohort", str(tmp_path / "sde.json"), "--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    records = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    assert records[1]["sampled_from"] == records[0]["policy"]
    for record in records:
        history = json.loads((Path(record["policy"]) / "trainer_state.json").read_text())["log_history"]
        steps = [entry for entry in history if "skipped_step" in entry]
        assert [entry["skipped_step"] for entry in steps] == [0.0, 1.0], steps
        assert steps[0]["ratio"] == 1.0 and steps[1]["approx_kl"] > 1.0e-12


def test_a_ppo_round_continues_each_horizon_cut_rollout_from_where_it_stopped(rounds, tmp_path, monkeypatch):
    """PPO under truncation: bootstrap on a fake server where no episode succeeds: every rollout runs out a 3-step
    horizon, so the trainer gets one value-only row per rollout, numbered as attach_gae_inputs numbers its rollout and
    holding the payload after its last executed step, and the update trains the critic it attaches beside the expert."""
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
    monkeypatch.setattr(ROUNDS, "_run", _in_process)
    handed = {}
    trainer_init = UPDATE.ContinuousPolicyTrainer.__init__

    def recording_init(self, *args, **kwargs):
        handed["bootstrap"] = list(kwargs["value_bootstrap_rows"])
        handed["rows"] = list(kwargs["train_dataset"])
        trainer_init(self, *args, **kwargs)

    monkeypatch.setattr(UPDATE.ContinuousPolicyTrainer, "__init__", recording_init)
    recipe, out = tmp_path / "smolvla-ppo.yaml", tmp_path / "rounds"
    recipe.write_text(RECIPE.replace("advantage_estimator: group", "advantage_estimator: value"))
    with LIBERO_FAKE.running("--success-at", "0") as url:
        horizons = json.dumps({"pick_up_the_alphabet_soup": 3, "pick_up_the_milk": 3})
        _freeze(url, tmp_path / "sde.json", "sqrt_tau", "--horizons", horizons)
        flags = ["--config", str(recipe), "--model", str(rounds.start), "--out", str(out), "--rounds", "1"]
        flags += ["--cohort", str(tmp_path / "sde.json"), "--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    # Under PPO each rollout is its own group, numbered in the order the update reads the store.
    trajectories = list(TrajectoryStore(out / "round-0" / "rollouts"))
    store = TrajectoryStore(out / "round-0" / "rollouts")
    assert all(not row["terminated"] for row in handed["rows"])
    assert {row["trajectory_index"] for row in handed["rows"]} == set(range(2 * GROUP))
    loading = UPDATE.resolve_flow_loading(UPDATE.resolve_rl_binding("smolvla"))
    binding = loading.binding(str(rounds.start), *loading.load(str(rounds.start)), store.images, store.tensors)
    assert sorted(row["trajectory_index"] for row in handed["bootstrap"]) == list(range(2 * GROUP))
    for row in handed["bootstrap"]:
        rollout = trajectories[row["trajectory_index"]]
        assert len(rollout.transitions) == 3
        assert {k: v for k, v in row.items() if k != "trajectory_index"} == flow_bootstrap_row(rollout, binding)
    updated, _ = load_smolvla_checkpoint(json.loads((out / "rounds.jsonl").read_text())["policy"])
    assert updated.value_head is not None and {p.dtype for p in updated.value_head.parameters()} == {torch.float32}
    first = _first_step(Path(json.loads((out / "rounds.jsonl").read_text())["policy"]))
    assert first["ratio"] == 1.0 and first["rollout_gap"] == 0.0


@pytest.fixture(scope="module")
def gem4_store(tmp_path_factory) -> tuple[Path, Path]:
    """A tiny GEM-4 checkpoint and the grouped RoboCasa rollouts it recorded at the recipes' batch of 8 rows."""
    root = tmp_path_factory.mktemp("gem4-recipes")
    checkpoint = build_tiny_robocasa_gem4(root / "checkpoint")
    return checkpoint, write_recorded_rollouts(root, str(checkpoint), batch_size=8)


# Every shipped recipe of robot_policy_rl.py: the RL examples that name a rollout store.
_RL_RECIPES = sorted(
    path
    for path in (REPO_ROOT / "examples" / "rl").rglob("*.yaml")
    if "rollout_store" in yaml.safe_load(path.read_text())
)


@pytest.mark.parametrize("recipe", _RL_RECIPES, ids=[path.stem for path in _RL_RECIPES])
def test_every_shipped_rl_recipe_passes_every_check_up_to_training(
    rounds,
    gem4_store,
    gem4_libero_rounds,
    vlm_flow_rounds,
    ministral_flow_store,
    ministral_command_flow_store,
    gem4_flow_store,
    monkeypatch,
    tmp_path,
    recipe,
):
    """Each recipe, on a tiny policy of its binding and rollouts that policy recorded, through the entry's parsing,
    the update's construction-time refusals and the trainer's, stopping where training would start. Ties are kept,
    since the tiny rollouts all earn one reward."""
    fields = yaml.safe_load(recipe.read_text())
    policy = fields.get("policy", RobotPolicyRLScriptArguments.policy)
    if policy == "smolvla":
        model, store = rounds.start, rounds.out / "round-0" / "rollouts"
    elif policy == "neso":
        model, store = vlm_flow_rounds[0], vlm_flow_rounds[1] / "round-0" / "rollouts"
    elif fields.get("action_expert") == "command_flow_expert":
        model, stores = ministral_command_flow_store
        store = stores[fields.get("rollout_feedback", RobotPolicyRLScriptArguments.rollout_feedback)]
    elif policy == "ministral":
        model, store = ministral_flow_store
    elif fields.get("action_expert") == "flow_expert":
        patch_tiny_flow_release_loads(monkeypatch)
        model, store = gem4_flow_store
    elif fields.get("environment") == "libero":
        _patch_tiny_gem4_release(monkeypatch)
        model, store = gem4_libero_rounds[0], gem4_libero_rounds[1] / "round-0" / "rollouts"
    else:
        model, store = gem4_store
    argv = [str(recipe), f"--model_name_or_path={model}", f"--rollout_store={store}", f"--output_dir={tmp_path}"]
    argv += ["--use_cpu=true", "--report_to=none", "--dataloader_num_workers=0"]
    if fields["advantage_estimator"] == "group":
        argv.append("--drop_tied_groups=false")
    with mock.patch.object(UPDATE, "run_trainer") as run_trainer:
        _update(argv)
    assert run_trainer.called


GEM4_LIBERO_RECIPE = """\
action_expert: regression_head
environment: libero
model_name_or_path: set-by-the-rounds
rollout_store: set-by-the-rounds
reward_weights:
  action_smoothness: 1.0
advantage_estimator: group
per_device_train_batch_size: 8
num_train_epochs: 1
learning_rate: 1.0e-3
lr_scheduler_type: constant
save_strategy: epoch
save_only_model: true
logging_steps: 1
use_cpu: true
dataloader_pin_memory: false
report_to: none
"""


def _patch_tiny_gem4_release(patch) -> None:
    """Every load of the GEM-4 LIBERO release, the update's included, a tiny one with a word-level tokenizer."""
    patch_tiny_release_loads(patch, SPATIAL_META)
    patch.setattr(UPDATE, "load_gem4_tokenizer", lambda *_args, **_kwargs: word_level_tokenizer(PROMPT_WORDS))


@pytest.fixture(scope="module")
def gem4_libero_rounds(tmp_path_factory) -> tuple[Path, Path, list[dict]]:
    """Two GRPO rounds of a tiny GEM-4 LIBERO release at temperature 1 on a frozen cohort: the release, the rounds'
    directory and their records."""
    root = tmp_path_factory.mktemp("gem4-libero-rounds")
    release = write_release_dir(root / "release", SPATIAL_META)
    recipe, out = root / "gem4-libero-grpo.yaml", root / "rounds"
    recipe.write_text(GEM4_LIBERO_RECIPE)
    with pytest.MonkeyPatch.context() as patch, LIBERO_FAKE.running() as url:
        _patch_tiny_gem4_release(patch)
        patch.setattr(ROUNDS, "_run", _in_process)
        flags = ["--name", "gem4", "--backend", "libero", "--tasks", FAKE_TASK, "--scene-split", "libero_spatial"]
        flags += ["--episodes-per-task", "2", "--first-seed", "0", "--image-size", "32", "--temperature", "1"]
        flags += ["--executed-steps", "1", "--sim-endpoints", url, "--out", str(root / "cohort.json")]
        assert BUILD.main(flags) == 0
        flags = ["--config", str(recipe), "--model", str(release), "--out", str(out), "--rounds", "2"]
        flags += ["--cohort", str(root / "cohort.json"), "--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    return release, out, [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]


def test_gem4_s_gaussian_rounds_on_native_libero_reload_each_update_through_the_native_loader(gem4_libero_rounds):
    """Each update's first step scores the draws at ratio 1, and round 1 samples from round 0's save, which the native
    loader reloads on the release's row and statistics."""
    release, out, records = gem4_libero_rounds
    assert [record["sampled_from"] for record in records] == [str(release), records[0]["policy"]]
    fingerprints = []
    for round_index, record in enumerate(records):
        trajectories = list(TrajectoryStore(out / f"round-{round_index}" / "rollouts"))
        assert {d.output.trace_kind for t in trajectories for d in t.decisions} == {"gaussian"}
        fingerprints.append({d.output.fingerprints for t in trajectories for d in t.decisions})
        first = _first_step(Path(record["policy"]))
        assert first["ratio"] == 1.0 and first["rollout_gap"] == 0.0
    assert len(fingerprints[0]) == len(fingerprints[1]) == 1 and fingerprints[0] != fingerprints[1]


def test_gem4_s_native_libero_update_refuses_a_revision_before_loading_weights(
    gem4_libero_rounds, monkeypatch, tmp_path
):
    release, out, _ = gem4_libero_rounds
    loads = patch_tiny_release_loads(monkeypatch, SPATIAL_META)
    recipe = tmp_path / "gem4-libero-grpo.yaml"
    recipe.write_text(GEM4_LIBERO_RECIPE)
    argv = [str(recipe), f"--model_name_or_path={release}", f"--rollout_store={out / 'round-0' / 'rollouts'}"]
    with pytest.raises(ValueError, match="model_revision 'abc123' pins a Hub commit"):
        _update([*argv, f"--output_dir={tmp_path / 'update'}", "--model_revision=abc123"])
    assert loads == [], "the release loaded before the refusal"


VLM_FLOW_RECIPE = """\
policy: neso
action_expert: flow_expert
model_name_or_path: set-by-the-rounds
rollout_store: set-by-the-rounds
reward_weights:
  action_smoothness: 1.0
advantage_estimator: group
per_device_train_batch_size: 8
num_train_epochs: 1
learning_rate: 1.0e-3
lr_scheduler_type: constant
save_strategy: "no"
logging_steps: 1
use_cpu: true
bf16: false
dataloader_pin_memory: false
report_to: none
"""


@pytest.fixture(scope="module")
def vlm_flow_rounds(tmp_path_factory) -> tuple[Path, Path, list[dict]]:
    """Two GRPO rounds of a tiny VLM flow expert on a frozen Flow-SDE cohort: the expert, the rounds' directory and
    their records."""
    root = tmp_path_factory.mktemp("vlm-flow-rounds")
    expert = save_tiny_vlm_flow_expert(root)
    recipe, out = root / "vlm-flow-grpo.yaml", root / "rounds"
    recipe.write_text(VLM_FLOW_RECIPE)
    with pytest.MonkeyPatch.context() as patch, LIBERO_FAKE.running() as url:
        patch.setattr(ROUNDS, "_run", _in_process)
        _freeze(url, root / "sde.json", "sqrt_tau")
        flags = ["--config", str(recipe), "--model", str(expert), "--out", str(out), "--rounds", "2", "--seed", "3"]
        flags += ["--cohort", str(root / "sde.json"), "--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    return expert, out, [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def ministral_flow_store(tmp_path_factory) -> tuple[Path, Path]:
    """A tiny Ministral 3 flow expert and the grouped Flow-SDE rollouts it recorded on a frozen cohort."""
    root = tmp_path_factory.mktemp("ministral-flow")
    expert, store = save_tiny_vlm_flow_expert(root, "mistral3"), root / "rollouts"
    with LIBERO_FAKE.running() as url:
        _freeze(url, root / "sde.json", "sqrt_tau")
        flags = ["--policy", "flow_expert", "--model", str(expert), "--cohort", str(root / "sde.json"), "--seed", "1"]
        flags += ["--group-size", "2", "--sim-endpoints", url, "--device", "cpu", "--store", str(store)]
        with contextlib.redirect_stdout(io.StringIO()):
            assert COLLECT.main(flags) == 0
    return expert, store


@pytest.fixture(scope="module")
def ministral_command_flow_store(tmp_path_factory) -> tuple[Path, dict[str, Path]]:
    """A tiny Ministral 3 command flow expert and the grouped rollouts it recorded on a frozen cohort, its spans forced
    to a valid command so every decision holds both a command and a flow unit, by the rollout_feedback mode each store
    was collected under."""
    root = tmp_path_factory.mktemp("ministral-command-flow")
    expert = save_tiny_command_flow_expert(root, "mistral3")
    stores = {mode: root / f"rollouts-{mode}" for mode in get_args(RobotRolloutFeedback)}
    with pytest.MonkeyPatch.context() as patch, LIBERO_FAKE.running() as url:
        patch.setattr(
            COLLECT,
            "load_libero_command_flow_expert",
            build_forced_span_loader(COLLECT.load_libero_command_flow_expert),
        )
        _freeze(url, root / "sde.json", "sqrt_tau")
        flags = ["--policy", "command_flow_expert", "--model", str(expert), "--cohort", str(root / "sde.json")]
        flags += ["--seed", "1", "--group-size", "2", "--sim-endpoints", url]
        for mode, store in stores.items():
            with contextlib.redirect_stdout(io.StringIO()):
                assert COLLECT.main([*flags, "--device", "cpu", "--feedback", mode, "--store", str(store)]) == 0
    return expert, stores


@pytest.fixture(scope="module")
def gem4_flow_store(tmp_path_factory) -> tuple[Path, Path]:
    """A tiny GEM-4 flow expert, built over the tiny LIBERO release as libero_flow_sft.py builds one and saved by its
    family, and the grouped Flow-SDE rollouts it recorded on a frozen cohort."""
    root = tmp_path_factory.mktemp("gem4-flow")
    with pytest.MonkeyPatch.context() as patch:
        patch_tiny_flow_release_loads(patch)
        release = write_release_dir(root / "release", TINY_LIBERO_RELEASE_META)
        _, manifests = ingest_lerobot_libero(root, "libero_object", frame_shape=(16, 16, 3))
        family = require_libero_flow_family("gem4")
        policy = family.build_policy(
            str(release),
            build_libero_flow_expert_config(
                family.expert_config_class, {"hidden_size": 32, "num_layers": 1, "num_heads": 2}
            ),
            revision=None,
            attn_implementation="eager",
            dtype=torch.float32,
            device="cpu",
            demonstrations=read_split(TrajectoryStore(root / "store"), manifests["train"]),
        )
        expert = family.save_expert(policy, root / "expert", model_name=str(release), model_revision=None)
        store = root / "rollouts"
        with LIBERO_FAKE.running() as url:
            _freeze(url, root / "sde.json", "sqrt_tau")
            flags = ["--policy", "flow_expert", "--model", str(expert), "--cohort", str(root / "sde.json")]
            flags += [
                "--seed",
                "1",
                "--group-size",
                "2",
                "--sim-endpoints",
                url,
                "--device",
                "cpu",
                "--store",
                str(store),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                assert COLLECT.main(flags) == 0
    return expert, store


def test_a_flow_expert_round_exports_its_expert_and_the_next_round_loads_it_through_its_family(vlm_flow_rounds):
    """Each round's update saves the expert alone, as its family saves it, into the checkpoint directory rl_rounds
    reads; round 1 loads round 0's export through the family, samples from it at ratio 1, and the backbone stays as
    it was."""
    expert, out, records = vlm_flow_rounds
    assert [record["sampled_from"] for record in records] == [str(expert), records[0]["policy"]]
    family = require_libero_flow_family("vlm")
    start, _ = family.load(str(expert), device="cpu")
    for round_index, record in enumerate(records):
        export = Path(record["policy"])
        assert resolve_libero_flow_family(export) is family
        assert sorted(path.name for path in export.iterdir()) == sorted(path.name for path in expert.iterdir())
        first = _first_step(export) if (export / "trainer_state.json").is_file() else None
        assert first is None, "the trainer's own checkpoint was written beside the export"
        trajectories = list(TrajectoryStore(out / f"round-{round_index}" / "rollouts"))
        assert {d.output.trace_kind for t in trajectories for d in t.decisions} == {"flow_sde"}
        updated, _ = family.load(str(export), device="cpu")
        moved = {
            name.split(".")[0]
            for name, p in updated.named_parameters()
            if not torch.equal(p, start.get_parameter(name))
        }
        assert moved == {"expert"}, moved
        start = updated


def test_a_process_loading_a_saved_flow_expert_records_the_numerics_its_update_scores_at(vlm_flow_rounds, monkeypatch):
    """A collection process starts at torch's own TF32 settings and the update's process at Halo's pinned ones; loading
    the expert pins them, so the worker's numerics are the update's and verify_behavior_policy passes."""
    expert, out, _ = vlm_flow_rounds
    family = require_libero_flow_family("vlm")
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    torch.set_float32_matmul_precision("high")
    try:
        policy, _ = family.load(str(expert), device="cpu")
        sampled = family.numerics(policy, batch_size=8)
    finally:
        # The update's process, which pins them before it loads anything.
        configure_float32_matmul_precision()
    trajectories = list(TrajectoryStore(out / "round-0" / "rollouts"))
    recorded = [dataclasses.replace(t, provenance={**t.provenance, "inference": sampled}) for t in trajectories]
    verify_behavior_policy(recorded, None, family.numerics(policy, batch_size=8), required=True)
    assert sampled["cudnn_allow_tf32"] is False and sampled["float32_matmul_precision"] == "highest"


def test_a_flow_expert_update_refuses_trainer_checkpoints_and_an_expert_on_another_backbone(vlm_flow_rounds, tmp_path):
    expert, out, _ = vlm_flow_rounds
    recipe = tmp_path / "vlm-flow-grpo.yaml"
    recipe.write_text(VLM_FLOW_RECIPE)
    argv = [str(recipe), f"--model_name_or_path={expert}", f"--rollout_store={out / 'round-0' / 'rollouts'}"]
    with pytest.raises(ValueError, match="set save_strategy: no"):
        _update([*argv, f"--output_dir={tmp_path / 'update'}", "--save_strategy=epoch"])
    with pytest.raises(ValueError, match="over a 'mistral3' backbone, and .* sits on a 'qwen3_5' one"):
        _update([*argv, f"--output_dir={tmp_path / 'ministral'}", "--policy=ministral"])


def test_a_full_scope_update_exports_the_trained_backbone_and_the_next_round_loads_it(vlm_flow_rounds, tmp_path):
    """Under trainable_scope: full the update trains a tiny VLM expert saved over its fp32 backbone, backbone included,
    and exports both: the family's load, which the next round's worker and update run, accepts the export, both parts
    moved, and its record derives from the checkpoint the rollouts were sampled from."""
    expert, out, _ = vlm_flow_rounds
    recipe = tmp_path / "vlm-flow-grpo.yaml"
    recipe.write_text(VLM_FLOW_RECIPE)
    store = out / "round-0" / "rollouts"
    argv = [str(recipe), f"--model_name_or_path={expert}", f"--rollout_store={store}"]
    _update([*argv, f"--output_dir={tmp_path / 'update'}", "--trainable_scope=full"])
    export = Path(get_last_checkpoint(str(tmp_path / "update")))
    family = require_libero_flow_family("vlm")
    start, _ = family.load(str(expert), device="cpu")
    updated, _ = family.load(str(export), device="cpu")
    moved = {
        name.split(".")[0] for name, p in updated.named_parameters() if not torch.equal(p, start.get_parameter(name))
    }
    assert moved == {"backbone", "expert"}, moved
    sampled = {d.output.fingerprints.checkpoint for t in TrajectoryStore(store) for d in t.decisions}
    derived = read_flow_expert_record(export, CONDITIONING_FORMAT)["derived_from"]
    assert [derived["expert_checkpoint"]] == sorted(sampled)


@pytest.mark.parametrize("scope", ["full", "backbone"])
def test_a_scope_training_the_backbone_of_a_family_that_cannot_save_it_is_refused_before_loading(
    gem4_flow_store, tmp_path, scope
):
    expert, store = gem4_flow_store
    recipe = REPO_ROOT / "examples" / "rl" / "libero" / "gem4-flow-grpo.yaml"
    argv = [str(recipe), f"--model_name_or_path={expert}", f"--rollout_store={store}", f"--output_dir={tmp_path}"]
    argv += ["--use_cpu=true", "--report_to=none", f"--trainable_scope={scope}"]
    unloaded = mock.patch.object(
        require_libero_flow_family("gem4"), "load", side_effect=AssertionError("the policy was loaded")
    )
    with pytest.raises(ValueError, match="the 'gem4' flow family has no export for a trained backbone"):
        _update(argv, unloaded)


def _update_round_0(rounds: _Rounds, output_dir: Path, *overrides: str, model=None, patches=()) -> None:
    argv = [
        str(rounds.recipe),
        f"--model_name_or_path={model or rounds.start}",
        f"--output_dir={output_dir}",
        *overrides,
    ]
    _update([*argv, f"--rollout_store={rounds.out / 'round-0' / 'rollouts'}"], *patches)


def _no_weights():
    return mock.patch.object(smolvla_release, "load_saved_policy", side_effect=AssertionError("the policy was loaded"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (("--dataloader_num_workers=2",), "dataloader_num_workers: 0"),
        (("--use_cpu=false", "--dataloader_pin_memory=true"), "dataloader_pin_memory: false"),
        (("--kl_coef=0.1",), "the KL term reads a frozen reference exactly when kl_coef is above 0"),
        (("--reference_model_name_or_path=reference",), "the KL term reads a frozen reference exactly when"),
        (("--model_revision=abc123",), r"a Flow-SDE update does not support .*model_revision"),
        (("--action_expert=flow_expert",), "no RL binding trains policy=smolvla, action_expert=flow_expert"),
        (("--distribution=gaussian",), "no RL binding trains policy=smolvla, distribution=gaussian"),
    ],
    ids=[
        "workers",
        "pinned",
        "kl-without-reference",
        "reference-without-kl",
        "revision",
        "other-expert",
        "other-distribution",
    ],
)
def test_the_smolvla_update_refuses_what_it_cannot_honour_before_loading_weights(rounds, tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        _update_round_0(rounds, tmp_path, *overrides, patches=(_no_weights(),))


def test_the_smolvla_update_refuses_a_sharded_forward_before_loading_weights(rounds, tmp_path):
    sizes = {"tp_size": 2, "cp_size": 1, "pp_size": 1, "ep_size": 1, "expert_tp_size": 1}

    def across_two(*args, **kwargs):
        return init_training_script(*args, **kwargs)._replace(parallelism_config=SimpleNamespace(**sizes))

    with pytest.raises(ValueError, match="runs data parallel only"):
        _update_round_0(
            rounds, tmp_path, patches=(_no_weights(), mock.patch.object(UPDATE, "init_training_script", across_two))
        )


def test_the_smolvla_update_hands_gem4_s_exploration_settings_to_the_trainer_s_refusal(rounds, tmp_path):
    with pytest.raises(ValueError, match=r"FlowSdeEvaluator does not support .*action_std"):
        _update_round_0(rounds, tmp_path, "--action_std=0.2")


def test_a_kl_update_refuses_a_policy_stored_in_more_than_its_compute_dtype(rounds, tmp_path):
    """The tiny policy holds the release's bf16 trunk and fp32 projections; a reference in fp32 would differ from it by
    rounding alone."""
    with pytest.raises(ValueError, match=r"computes at its stored \['torch.bfloat16', 'torch.float32'\]"):
        _update_round_0(rounds, tmp_path, "--kl_coef=0.1", f"--reference_model_name_or_path={rounds.start}")


def test_a_policy_stored_in_its_compute_dtype_starts_at_kl_0_to_itself(monkeypatch, tmp_path):
    """One round of a tiny policy saved in fp32, the dtype the update computes in, with its starting weights as the
    reference: the first step's KL to it is exactly 0 and its ratio exactly 1, and the update moves the weights. A
    reference stored at the release's dtypes loads cast to fp32, where the trainer takes it."""
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
    monkeypatch.setattr(ROUNDS, "_run", _in_process)
    start = save_tiny_libero_smolvla(tmp_path / "smolvla")
    recipe, out = tmp_path / "smolvla-grpo-kl.yaml", tmp_path / "rounds"
    recipe.write_text(f"{RECIPE}kl_coef: 0.1\nreference_model_name_or_path: {start}\n")
    with LIBERO_FAKE.running() as url:
        _freeze(url, tmp_path / "sde.json", "sqrt_tau")
        flags = ["--config", str(recipe), "--model", str(start), "--out", str(out), "--rounds", "1"]
        flags += ["--cohort", str(tmp_path / "sde.json"), "--group-size", str(GROUP)]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {url} --device cpu"]) == 0
    updated = json.loads((out / "rounds.jsonl").read_text())["policy"]
    first = _first_step(Path(updated))
    assert first["reference_kl"] == 0.0 and first["ratio"] == 1.0 and first["rollout_gap"] == 0.0
    before, after = load_smolvla_checkpoint(str(start))[0], load_smolvla_checkpoint(updated)[0]
    assert any(not torch.equal(p, before.get_parameter(name)) for name, p in after.named_parameters())
    mixed = save_tiny_libero_smolvla(tmp_path / "mixed", release_dtypes=True)
    argv = [str(recipe), f"--model_name_or_path={start}", f"--reference_model_name_or_path={mixed}"]
    _update([*argv, f"--rollout_store={out / 'round-0' / 'rollouts'}", f"--output_dir={tmp_path / 'mixed-update'}"])
    assert _first_step(Path(get_last_checkpoint(str(tmp_path / "mixed-update"))))["reference_kl"] > 0


def test_the_update_computes_in_the_trained_dtype_and_shards_no_frozen_parameter_of_it(rounds, tmp_path):
    """The fp32 expert trains at bf16: false alone; across processes FSDP2 keeps the frozen trunk out of its shard
    groups by dtype, so a trunk stored in the trained fp32 is refused there."""
    with pytest.raises(ValueError, match=r"computes in torch.bfloat16: set bf16: false"):
        _update_round_0(rounds, tmp_path / "bf16", "--bf16=true")
    sizes = {"world_size": 2, "tp_size": 1, "cp_size": 1, "pp_size": 1, "ep_size": 1, "expert_tp_size": 1}

    def across_two(*args, **kwargs):
        return init_training_script(*args, **kwargs)._replace(parallelism_config=SimpleNamespace(**sizes))

    fp32 = save_tiny_libero_smolvla(tmp_path / "fp32")
    with pytest.raises(ValueError, match="across 2 processes FSDP2 keeps the frozen parameters"):
        _update_round_0(
            rounds,
            tmp_path / "dp2",
            model=fp32,
            patches=(mock.patch.object(UPDATE, "init_training_script", across_two),),
        )


def test_the_smolvla_update_refuses_rollouts_sampled_at_other_numerics(rounds, tmp_path):
    """The worker ran batches of 8 rows; an update batching 4 would round every density another way."""
    with pytest.raises(ValueError, match=r"\['batch_size'\] differ"):
        _update_round_0(rounds, tmp_path, "--per_device_train_batch_size=4")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("reference_model_name_or_path", "reference", "which GEM-4 has no KL for"),
        ("trainable_scope", "full", "GEM-4's trains its whole"),
        ("scored_branches", ["flow"], r"GEM-4's Gaussian update, which scores one branch, does not support"),
    ],
)
def test_gem4_s_update_refuses_a_flow_policy_s_settings(field, value, match):
    args = RobotPolicyRLScriptArguments(**{field: value})
    with pytest.raises(ValueError, match=match):
        UPDATE._gem4_update(None, args, None, None, None, "cpu", None, [])


def test_a_flow_sde_update_refuses_branches_to_score_before_loading():
    args = RobotPolicyRLScriptArguments(policy="smolvla", scored_branches=["flow"])
    with pytest.raises(ValueError, match=r"a Flow-SDE update, which scores one branch, does not support"):
        UPDATE._libero_flow_update(None, args, None, None, None, "cpu", None, [])


def test_every_rl_binding_has_one_update_builder():
    assert set(UPDATE._UPDATE_BUILDERS) == {binding.key for binding in RL_POLICY_BINDINGS}


def test_the_smolvla_update_scores_one_recorded_schedule(rounds):
    store = TrajectoryStore(rounds.out / "round-0" / "rollouts")
    trajectories = list(store)
    frozen = read_cohort(rounds.out.parent / "sde.json").settings.sampling
    assert build_flow_sampling(resolve_flow_schedule(recorded_sampling(trajectories))) == frozen
    evaluated = list(TrajectoryStore(rounds.out / "round-0" / "eval"))
    with pytest.raises(ValueError, match="sampled under 2 settings") as raised:
        recorded_sampling([*trajectories, *evaluated])
    assert "temperature" not in str(raised.value)


JOINT_RECIPE = """\
policy: ministral
action_expert: command_flow_expert
model_name_or_path: set-by-the-rounds
rollout_store: set-by-the-rounds
reward_weights:
  action_smoothness: 1.0
rollout_feedback: rule
rollout_feedback_max: 1
advantage_estimator: group
loss_reduction: fixed
per_device_train_batch_size: 4
num_train_epochs: 1
learning_rate: 1.0e-3
lr_scheduler_type: constant
save_strategy: "no"
logging_steps: 1
use_cpu: true
bf16: false
dataloader_pin_memory: false
report_to: none
"""


def _weights(policy) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in policy.state_dict().items()}


@dataclass(frozen=True)
class _JointRounds:
    """Two joint rounds: the expert they start from, their directory and records, each update's log history, the
    weights each load read by the checkpoint it loaded, and the weights each export wrote by its directory."""

    expert: Path
    out: Path
    records: list[dict]
    logs: list[list[dict]]
    loaded: dict[Path, list[dict[str, torch.Tensor]]]
    exported: dict[Path, dict[str, torch.Tensor]]


@pytest.fixture(scope="module")
def joint_rounds(tmp_path_factory) -> _JointRounds:
    """Two rounds of a tiny Ministral 3 command flow expert, a command lasting at most two executed steps, through
    rl_rounds.py on the fake LIBERO server with rule feedback over a two-step window no motion clears; every load, the
    collections' and the updates', forces the spans to a move_to. A server per rollout lets each of the worker's
    forwards decide for every rollout of the round at once."""
    root = tmp_path_factory.mktemp("joint-rounds")
    expert = save_tiny_command_flow_expert(root, "mistral3", max_command_steps=2)
    recipe, out = root / "joint-grpo.yaml", root / "rounds"
    recipe.write_text(JOINT_RECIPE)
    family = LIBERO_FLOW_FAMILIES["vlm_command"]
    load, save, run_trainer = family.load, family.save_updated_expert, UPDATE.run_trainer
    logs, loaded, exported = [], {}, {}

    def forced_load(model, **kwargs):
        policy, directory = load(model, **kwargs)
        loaded.setdefault(Path(model).resolve(), []).append(_weights(policy))
        force_command_span(policy, command_span_ids(policy, MOVE_TO), 1.0)
        return policy, directory

    def recorded_save(policy, directory, **kwargs):
        exported[Path(directory).resolve()] = _weights(policy)
        return save(policy, directory, **kwargs)

    def recorded_run(trainer, *args, **kwargs):
        run_trainer(trainer, *args, **kwargs)
        logs.append(trainer.state.log_history)

    def eager(**kwargs):
        # The fake server moves the fingers with every action, which waiting for the gripper would read as a grasp.
        return RuleFeedbackWorker(window=2, progress_m=10.0, **{**kwargs, "wait_for_gripper": False})

    with pytest.MonkeyPatch.context() as patch, contextlib.ExitStack() as servers:
        urls = [servers.enter_context(LIBERO_FAKE.running()) for _ in range(4)]
        patch.setattr(ROUNDS, "_run", _in_process)
        patch.setattr(family, "load", forced_load)
        patch.setattr(family, "save_updated_expert", recorded_save)
        patch.setattr(UPDATE, "run_trainer", recorded_run)
        patch.setattr(COLLECT, "RuleFeedbackWorker", eager)
        _freeze(urls[0], root / "sde.json", "sqrt_tau")
        flags = ["--config", str(recipe), "--model", str(expert), "--out", str(out), "--rounds", "2", "--seed", "3"]
        flags += ["--cohort", str(root / "sde.json"), "--group-size", "2"]
        assert ROUNDS.main([*flags, "--collect-args", f"--sim-endpoints {','.join(urls)} --device cpu"]) == 0
    records = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    return _JointRounds(expert, out, records, logs, loaded, exported)


def test_joint_rounds_update_both_branches_at_ratio_1_and_round_1_samples_round_0_s_export(joint_rounds):
    """Each update's first step scores every span token and transition at exactly its recorded log-density, per
    branch, and its export moves the vision tower, the layers below and at or above the read layer, the embeddings and
    the expert. Round 1 samples from round 0's export: its collection and its update each load the backbone and expert
    that export wrote, bit for bit, and its decisions name the export's fingerprints, which hold its backbone file's
    sha256."""
    rounds, family = joint_rounds, LIBERO_FLOW_FAMILIES["vlm_command"]
    records = rounds.records
    assert [record["sampled_from"] for record in records] == [str(rounds.expert), records[0]["policy"]]
    policy, _ = family.load(rounds.expert, device="cpu")
    names = {id(p): name for name, p in policy.named_parameters()}
    groups = {group: [names[id(p)] for p in members] for group, members in CHECK.parameter_groups(policy).items()}
    for record, log in zip(records, rounds.logs, strict=True):
        first = log[0]
        for branch in CommandFlowSdeEvaluator.BRANCHES:
            assert first[f"ratio/{branch}"] == 1.0 and first[f"rollout_gap/{branch}"] == 0.0, (branch, first)
        start = rounds.loaded[Path(record["sampled_from"]).resolve()][0]
        export = rounds.exported[Path(record["policy"]).resolve()]
        moved = {
            group for group, members in groups.items() if any(not torch.equal(start[n], export[n]) for n in members)
        }
        assert moved == set(CHECK.GROUPS), moved
    export = Path(records[0]["policy"]).resolve()
    reloads, written = rounds.loaded[export], rounds.exported[export]
    assert len(reloads) == 2
    for weights in reloads:
        assert weights.keys() == written.keys()
        assert all(torch.equal(weights[name], written[name]) for name in written)
    store = TrajectoryStore(rounds.out / "round-1" / "rollouts")
    reloaded, directory = family.load(export, device="cpu")
    named = family.binding(export, reloaded, directory, store.images, store.tensors).fingerprints
    assert {d.output.fingerprints for t in store for d in t.decisions} == {named}
    record = read_flow_expert_record(directory, family.record_format)
    assert record[BACKBONE_FILE_SHA256] == file_sha256(directory / SAVED_BACKBONE_DIR / "model.safetensors")
    rule = CommandReplanRule(max_steps=reloaded.config.max_command_steps)
    other_file = vlm_command_libero_fingerprints(directory, {**record, BACKBONE_FILE_SHA256: "0" * 64}, rule)
    assert other_file.checkpoint != named.checkpoint


def test_joint_rounds_carry_a_command_across_chunks_and_plan_again_on_a_correction(joint_rounds):
    """In both rounds a rollout carries its first command into the next chunk and plans again at a later one; every
    rule correction is listed from its step on, and the first decision to list it plans again for it."""
    for round_index in range(2):
        trajectories = list(TrajectoryStore(joint_rounds.out / f"round-{round_index}" / "rollouts"))
        assert any(trajectory.feedback for trajectory in trajectories)
        for trajectory in trajectories:
            decisions = trajectory.decisions
            assert decisions[0].replan_reason is None and decisions[1].command_from == 0
            assert any(decision.replan_reason is not None for decision in decisions[2:])
            for event in trajectory.feedback:
                assert event.mode == "rule"
                listing = [d for d in decisions if event.feedback_index in d.feedback_indices]
                assert [d.step_index >= event.issued_at_step for d in decisions] == [d in listing for d in decisions]
                assert listing[0].replan_reason == "feedback"


def _driven(monkeypatch, tmp_path, *extra: str, recipe_text: str = RECIPE) -> list[list[str]]:
    commands = []

    def run(script, command):
        commands.append(command)
        return json.dumps({"event": "summary"})

    monkeypatch.setattr(ROUNDS, "_run", run)
    monkeypatch.setattr(ROUNDS, "_newest", lambda round_dir: str(round_dir / "policy" / "checkpoint-1"))
    # The rounds record each cohort the flags name by its digest, so the relative paths hold one.
    monkeypatch.chdir(tmp_path)
    for name in ("sde.json", "ode.json"):
        write_cohort(build_fake_cohort([0], cameras=("agentview",), side=8), tmp_path / name)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(recipe_text)
    flags = ["--config", str(recipe), "--model", "start", "--out", str(tmp_path), "--rounds", "2", "--group-size", "8"]
    assert ROUNDS.main([*flags, *extra]) == 0
    return commands


def test_smolvla_rounds_seed_each_collection_anew_and_every_evaluation_alike(monkeypatch, tmp_path):
    commands = _driven(monkeypatch, tmp_path, "--cohort", "sde.json", "--seed", "5", "--eval-cohort", "ode.json")
    collects = [c for c in commands if str(ROUNDS.COLLECT) in c]
    seeds = [
        (next(f for f in c if f.startswith("--cohort=")), next(f for f in c if f.startswith("--seed=")))
        for c in collects
    ]
    assert seeds == [
        ("--cohort=sde.json", "--seed=5"),
        ("--cohort=ode.json", "--seed=5"),
        ("--cohort=sde.json", "--seed=6"),
        ("--cohort=ode.json", "--seed=5"),
    ]
    assert all("--policy=smolvla" in c and not any(f.startswith("--temperature") for f in c) for c in collects)
    updates = [c for c in commands if str(ROUNDS.UPDATE) in c]
    assert [next(f for f in c if f.startswith("--model_name_or_path=")) for c in updates] == [
        "--model_name_or_path=start",
        f"--model_name_or_path={tmp_path / 'round-0' / 'policy' / 'checkpoint-1'}",
    ]


def test_command_flow_rounds_seed_each_collection_s_spans_and_noise_anew(monkeypatch, tmp_path):
    """A command flow expert draws its span tokens and its noise from --seed, so each round collects from a seed of its
    own and each evaluation from the same one."""
    recipe = "policy: ministral\naction_expert: command_flow_expert\n"
    commands = _driven(
        monkeypatch, tmp_path, "--cohort", "sde.json", "--seed", "5", "--eval-cohort", "ode.json", recipe_text=recipe
    )
    collects = [c for c in commands if str(ROUNDS.COLLECT) in c]
    assert [next(f for f in c if f.startswith("--seed=")) for c in collects] == [
        "--seed=5",
        "--seed=5",
        "--seed=6",
        "--seed=5",
    ]
    assert all("--policy=command_flow_expert" in c for c in collects)


@pytest.mark.parametrize(
    ("extra", "recipe", "match"),
    [
        (("--task", "pick_up_the_milk", "--episodes", "1", "--horizon", "10"), RECIPE, "run a frozen --cohort"),
        (("--cohort", "sde.json", "--action-std", "0.2"), RECIPE, "a LIBERO cohort freezes its sampler"),
        (("--cohort", "sde.json", "--episodes", "2"), RECIPE, "drop --episodes and --horizon"),
        (
            ("--cohort", "sde.json"),
            "policy: ministral\naction_expert: native_flow\n",
            "no RL binding trains policy=ministral",
        ),
        (("--cohort", "sde.json"), "environment: robocasa\n", "--cohort runs LIBERO's"),
        (("--cohort", "sde.json"), "policy: gem4\n", "policy=gem4 matches 3 RL bindings"),
        (
            ("--cohort", "sde.json"),
            "policy: smolvla\naction_expert: flow_expert\n",
            "no RL binding trains policy=smolvla, action_expert=flow_expert",
        ),
    ],
    ids=[
        "no-cohort",
        "action-std",
        "cohort-with-episodes",
        "unbound-policy",
        "robocasa-cohort",
        "gem4-of-two",
        "unbound-expert",
    ],
)
def test_smolvla_rounds_refuse_what_their_collection_cannot_run(tmp_path, capsys, extra, recipe, match):
    path = tmp_path / "recipe.yaml"
    path.write_text(recipe)
    flags = ["--config", str(path), "--model", "m", "--out", str(tmp_path), "--rounds", "1", "--group-size", "8"]
    with pytest.raises(SystemExit):
        ROUNDS.parse_args([*flags, *extra])
    assert match in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
