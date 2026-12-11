"""GEM-4's flow expert bound to native LIBERO on the tiny release: every forward of the worker holds its batch, a
deterministic decision replays the Euler sampler and decodes through the expert's bounds, stochastic decisions on the
fake LIBERO server rescore to ratio 1 through the tensor store and the update rows, the fingerprints move with the
expert, the release, the inputs and the bounds, the embodiment records the release's suite apart from the regression
binding's, the loader rebuilds the binding from a saved expert over the release its record names, and
libero_flow_sft.py trains the gem4 family's expert on two suites, saves it (also every expert_save_steps), resumes
and reloads it for rollouts."""

import asyncio
import functools
import math

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.robotics import LiberoFlowSFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import LIBERO_CAMERAS
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.checkpoints import FLOW_HEADS_FILE, read_flow_expert_record
from halo.robotics.policies.gem4 import checkpoints as gem4_checkpoints
from halo.robotics.policies.gem4 import flow_libero
from halo.robotics.policies.gem4.flow_expert import (
    CONDITIONING_FORMAT,
    build_gem4_flow_observations,
    gem4_release_identity,
    save_gem4_flow_expert,
)
from halo.robotics.policies.gem4.flow_libero import (
    Gem4FlowLiberoPolicy,
    Gem4LiberoFlowFamily,
    gem4_flow_embodiment,
    gem4_flow_libero_fingerprints,
    gem4_flow_numerics,
)
from halo.robotics.policies.gem4.native_libero import Gem4NativeLiberoPolicy
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES, resolve_libero_flow_family
from halo.robotics.policies.libero_policy import (
    build_libero_payload,
    build_libero_window_rows,
    libero_demonstration_bounds,
)
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_update_rows
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts.decision_draws import build_decision_generators
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_libero_flow_expert
from halo.robotics.rollouts.policy_workers import FlowModelWorker, build_flow_sampling
from halo.robotics.schema import RobotObservation
from tests.common.flow_expert_snapshots import assert_expert_snapshots, record_expert_weights
from tests.common.gem4_policy import (
    PROMPT_WORDS,
    TINY_FLOW_PROPRIO_BOUNDS,
    TINY_LIBERO_RELEASE,
    TINY_LIBERO_RELEASE_META,
    patch_tiny_flow_release_loads,
    tiny_gem4_flow_policy,
    write_release_dir,
)
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.repo import load_script_module
from tests.common.robot_episodes import build_decision_keys
from tests.common.simulator_servers import LIBERO
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tiny_vlm_backbones import libero_payloads

SFT = load_script_module("scripts/training/libero_flow_sft.py")
SUITES = ("libero_object", "libero_spatial")
ZERO = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=4)
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
SIZE = 32
INSTRUCTION = "pick up the alphabet soup and place it in the basket"


@pytest.fixture
def store(tmp_path) -> TrajectoryStore:
    return TrajectoryStore(tmp_path / "store")


def _frozen_policy():
    policy = tiny_gem4_flow_policy(action_head_features=True)
    policy.backbone.requires_grad_(False)
    return policy


def _identity(tmp_path) -> dict:
    release = write_release_dir(tmp_path / "release", TINY_LIBERO_RELEASE_META)
    return gem4_release_identity(release, name=str(release), revision=None)


def _binding(policy, store, tmp_path, directory="expert") -> Gem4FlowLiberoPolicy:
    """The binding over an expert saved into ``tmp_path / directory``, its fingerprints read from there."""
    saved = save_gem4_flow_expert(policy, tmp_path / directory, release=_identity(tmp_path))
    record = read_flow_expert_record(saved, CONDITIONING_FORMAT)
    return Gem4FlowLiberoPolicy(
        "gem4_flow:tiny",
        store.images,
        store.tensors,
        config=policy.config,
        record=record,
        fingerprints=gem4_flow_libero_fingerprints(saved, record),
    )


def _worker(policy, seed: int = 0, **batching) -> FlowModelWorker:
    return FlowModelWorker(
        policy,
        functools.partial(build_gem4_flow_observations, policy.adapter, device="cpu"),
        latent_shape=(policy.config.chunk_size, policy.config.action_dim),
        describe_numerics=functools.partial(gem4_flow_numerics, policy),
        policy_version=0,
        seed=seed,
        **batching,
    )


def _state(seed: int) -> dict:
    low, high = np.array(TINY_FLOW_PROPRIO_BOUNDS.q01), np.array(TINY_FLOW_PROPRIO_BOUNDS.q99)
    state = low + (high - low) * np.random.default_rng(seed).random(8)
    return {
        "robot0_eef_pos": tuple(state[:3]),
        "robot0_eef_axis_angle": tuple(state[3:6]),
        "robot0_gripper_qpos": tuple(state[6:]),
    }


def _context(store, seed: int = 1, instruction: str = INSTRUCTION) -> DecisionContext:
    rng = np.random.default_rng(seed)
    frames = tuple(store.images.put(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8), c) for c in LIBERO_CAMERAS)
    return DecisionContext(instruction, (RobotObservation(0, frames, _state(seed), instruction),))


def test_every_forward_holds_the_worker_s_batch(store):
    """Three decisions answered by a worker of five rows: the encode and each velocity call hold five rows."""
    policy = _frozen_policy()
    contexts = [_context(store, seed, text) for seed, text in enumerate(("pick up the bowl", INSTRUCTION, "open it"))]
    seen = []
    policy.register_forward_pre_hook(
        lambda _m, _a, kwargs: seen.append(
            {name: tuple(kwargs[name].shape) for name in ("input_ids", "noisy_actions") if name in kwargs}
        ),
        with_kwargs=True,
    )
    answers = _worker(policy, max_batch=5).act_batch(
        libero_payloads(store.images, contexts), build_flow_sampling(ZERO), build_decision_keys(3)
    )
    assert len(answers) == 3
    assert seen[0] == {"input_ids": (5, policy.backbone.config.prompt_max_len)}
    assert seen[1:] == [{"noisy_actions": (5, 8, 7)}] * ZERO.num_steps


def test_a_deterministic_decision_replays_the_euler_sampler_and_decodes_through_the_bounds(store, tmp_path):
    """The worker's ``zero`` chunk equals a hand-written Euler loop from the noise its seed and key draw first, decoded
    through the expert's action bounds; the binding records that path and the chunk unclipped, with its
    fingerprints."""
    policy = _frozen_policy()
    binding = _binding(policy, store, tmp_path)
    payloads = libero_payloads(store.images, [_context(store)])
    sampling = build_flow_sampling(ZERO)
    answer = _worker(policy, seed=7, max_batch=1).act_batch(payloads, sampling, build_decision_keys(1))[0]
    x = torch.randn((1, 8, 7), generator=build_decision_generators(7, build_decision_keys(1), "flow_noise", "cpu")[0])
    with torch.no_grad():
        conditioning = policy.encode_observation(build_gem4_flow_observations(policy.adapter, payloads, device="cpu"))
        for step in range(ZERO.num_steps):
            tau = torch.full((1,), 1.0 - step / ZERO.num_steps)
            x = x - policy.velocity(x, tau, conditioning) / ZERO.num_steps
    assert torch.equal(torch.from_numpy(answer["flow_states"][-1]), x[0])
    assert np.array_equal(answer["actions"], policy.decode_actions(x)[0].numpy())
    output = binding.interpret(binding.prepare(_context(store)), answer, policy_version=0, sampling=sampling)
    assert output.trace_kind == "deterministic" and output.fingerprints == binding.fingerprints
    assert np.allclose(np.asarray(output.action_chunk), answer["actions"])


def test_the_embodiment_records_the_release_s_suite_apart_from_the_regression_binding(store, tmp_path):
    """A rollout of the expert and one of the release's regression head through the native binding are told apart, so
    one store never mixes them; the record's suite and row mark a run on other scenes as a transfer."""
    binding = _binding(_frozen_policy(), store, tmp_path)
    assert binding.embodiment_adapter == gem4_flow_embodiment(
        read_flow_expert_record(tmp_path / "expert", CONDITIONING_FORMAT)
    )
    assert binding.embodiment_adapter["action_path"] == "flow_expert"
    assert (binding.embodiment_adapter["release_suite"], binding.embodiment_adapter["domain_id"]) == (
        "libero_object",
        11,
    )
    regression = Gem4NativeLiberoPolicy("gem4:tiny", store.images, release=TINY_LIBERO_RELEASE)
    assert regression.embodiment_adapter != binding.embodiment_adapter


def test_a_stochastic_decision_rescores_to_ratio_one_through_the_store_and_update_rows(store, tmp_path):
    """Two members of one LIBERO episode on the fake server, two rows per forward: the recorded paths, read back
    through the tensor store and the update rows and collated at that batch size beside other decisions than they were
    sampled with, rescore to log-ratio 0 bit for bit, and every rollout records the worker's numerics."""
    policy = _frozen_policy()
    binding = _binding(policy, store, tmp_path)
    worker = _worker(policy, seed=3, max_batch=2)
    episode = LIBERO.episode(seed=2, horizon=4, image_height=SIZE, image_width=SIZE)

    async def collect():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2)) as pool:
            settings = RolloutSettings(sampling=build_flow_sampling(SDE), executed_steps=1)
            try:
                return await collect_rollouts(pool, [episode, episode], binding, worker, settings)
            finally:
                await worker.close()

    numerics = gem4_flow_numerics(policy, batch_size=2)
    for trajectory in asyncio.run(collect()):
        assert trajectory.provenance["inference"] == numerics
        store.write(trajectory)
    members = group_rollouts(store)[0]
    rows = [row for member in members for row in flow_update_rows(member, store.tensors, binding, policy_version=0)]
    assert rows
    collator = FlowUpdateCollator(
        functools.partial(build_gem4_flow_observations, policy.adapter, device="cpu"), decisions_per_batch=2
    )
    for start in range(0, len(rows), 2):
        with torch.no_grad():
            evaluation = evaluate_flow_rows(
                policy, collator(rows[start : start + 2]), schedule=SDE, fingerprints=binding.fingerprints
            )
        assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros_like(evaluation.log_ratios("behavior")))


def test_the_fingerprints_name_the_expert_the_release_the_inputs_and_the_bounds(tmp_path):
    policy = _frozen_policy()
    directory = save_gem4_flow_expert(policy, tmp_path / "expert", release=_identity(tmp_path))
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    base = gem4_flow_libero_fingerprints(directory, record)
    assert gem4_flow_libero_fingerprints(directory, read_flow_expert_record(directory, CONDITIONING_FORMAT)) == base
    moved = {**record, "release": {**record["release"], "model_sha256": "0" * 64}}
    assert gem4_flow_libero_fingerprints(directory, moved).checkpoint != base.checkpoint
    layer = {**record, "feature_layer": 1}
    assert gem4_flow_libero_fingerprints(directory, layer).processor != base.processor
    bounds = {**record, "action_bounds": {**record["action_bounds"], "q99": [1.0] * 7}}
    changed = gem4_flow_libero_fingerprints(directory, bounds)
    assert changed.normalization != base.normalization
    assert (changed.checkpoint, changed.processor) == (base.checkpoint, base.processor)
    with torch.no_grad():
        policy.expert.velocity_proj.bias.add_(1.0)
    again = save_gem4_flow_expert(policy, tmp_path / "again", release=record["release"])
    assert (
        gem4_flow_libero_fingerprints(again, read_flow_expert_record(again, CONDITIONING_FORMAT)).checkpoint
        != base.checkpoint
    )


def test_the_family_loads_a_saved_expert_over_the_release_its_record_names(monkeypatch, store, tmp_path):
    """collect_rollouts.py's loader finds the gem4 family by the record's format and loads the release it names at the
    recorded dtype and attention, behind the saved expert: the same chunk for the same seed, and the worker's
    numerics."""
    policy = _frozen_policy()
    identity = _identity(tmp_path)
    saved = save_gem4_flow_expert(policy, tmp_path / "expert", release=identity)
    loads = []

    def load_release(path, **kwargs):
        loads.append((path, kwargs))
        return tiny_gem4_flow_policy(action_head_features=True).backbone, TINY_LIBERO_RELEASE_META

    monkeypatch.setattr(gem4_checkpoints, "load_release", load_release)
    monkeypatch.setattr(flow_libero, "load_gem4_tokenizer", lambda *_a, **_k: word_level_tokenizer(PROMPT_WORDS))
    assert type(resolve_libero_flow_family(saved)) is Gem4LiberoFlowFamily
    binding, worker = load_libero_flow_expert(saved, store.images, store.tensors, device="cpu", seed=5, max_batch=1)
    attention = {"text_config": "sdpa", "vision_config": "sdpa"}
    assert loads == [(identity["name"], {"dtype": torch.float32, "device": "cpu", "attn_implementation": attention})]
    record = read_flow_expert_record(saved, CONDITIONING_FORMAT)
    assert type(binding) is Gem4FlowLiberoPolicy
    assert binding.fingerprints == gem4_flow_libero_fingerprints(saved, record)
    payloads = libero_payloads(store.images, [_context(store)])
    sampling = build_flow_sampling(ZERO)
    loaded = worker.act_batch(payloads, sampling, build_decision_keys(1))[0]
    reference = _worker(policy, seed=5, max_batch=1).act_batch(payloads, sampling, build_decision_keys(1))[0]
    assert np.array_equal(loaded["actions"], reference["actions"])
    assert worker.numerics == gem4_flow_numerics(worker.model, batch_size=1)


@pytest.fixture
def ingested(tmp_path):
    return {suite: ingest_lerobot_libero(tmp_path, suite, seed=seed) for seed, suite in enumerate(SUITES)}


def _recipe(tmp_path, ingested, **changes) -> tuple:
    release = tmp_path / "release"
    if not release.exists():
        write_release_dir(release, TINY_LIBERO_RELEASE_META)
    values = {
        "model_name_or_path": str(release),
        "flow_family": "gem4",
        "attn_implementation": "eager",
        "demonstration_store": str(tmp_path / "store"),
        "dataset": [str(ingested[suite][1]["train"]) for suite in SUITES],
        "eval_manifests": [str(ingested[suite][1]["validation"]) for suite in SUITES],
        "eval_decision_stride": 2,
        "flow_expert": {"chunk_size": 8, "hidden_size": 32, "num_layers": 1, "num_heads": 2},
        "output_dir": str(tmp_path / "run"),
        "use_cpu": True,
        "gradient_checkpointing": False,
        "max_steps": 4,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 8,
        "learning_rate": 1e-3,
        "eval_strategy": "steps",
        "eval_steps": 2,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "dataloader_num_workers": 0,
        "disable_tqdm": True,
        **changes,
    }
    parser = HaloArgumentParser((LiberoFlowSFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    return parser.parse_dict(values)


def _train(monkeypatch, parsed):
    """Runs libero_flow_sft.py on ``parsed`` and returns its trainer."""
    trainers = []
    run = SFT.run_trainer
    monkeypatch.setattr(SFT, "parse_script_args", lambda *_types: parsed)
    monkeypatch.setattr(SFT, "run_trainer", lambda trainer, *a, **k: trainers.append(trainer) or run(trainer, *a, **k))
    SFT.main()
    return trainers[0]


def test_the_sft_script_trains_the_gem4_expert_on_two_suites_and_its_rollout_reloads_it(
    ingested, tmp_path, monkeypatch
):
    """Both suites' windows train the expert in fp32 over the release in bf16, frozen, with a finite held-out loss
    every second step. The record names the release and splits the normalization: the release's statistics for the
    backbone on its own row, both train splits' bounds for the expert. The rollout loader reloads the release at the
    recorded dtype and attention behind the saved expert, and builds a demonstration's training observation and the
    rollout payload of the same decision into the same tensors."""
    loads = patch_tiny_flow_release_loads(monkeypatch)
    trainer = _train(monkeypatch, _recipe(tmp_path, ingested))
    store = TrajectoryStore(tmp_path / "store")
    train = [trajectory for suite in SUITES for trajectory in read_split(store, ingested[suite][1]["train"])]
    held_out = [t for suite in SUITES for t in read_split(store, ingested[suite][1]["validation"])]
    assert len(trainer.train_dataset) == sum(len(trajectory.transitions) for trajectory in train)
    assert len(trainer.eval_dataset) == sum(math.ceil(len(t.transitions) / 2) for t in held_out)
    history = trainer.state.log_history
    assert [entry["step"] for entry in history if "eval_loss" in entry] == [2, 4]
    assert all(math.isfinite(entry[key]) for entry in history for key in ("loss", "eval_loss") if key in entry)
    policy = trainer.model
    assert {p.dtype for p in policy.backbone.parameters()} == {torch.bfloat16}
    assert not any(p.requires_grad for p in policy.backbone.parameters())
    assert {p.dtype for p in policy.expert.parameters()} == {torch.float32}
    directory = tmp_path / "run"
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    assert record["release"]["name"] == str(tmp_path / "release") and record["release"]["revision"] is None
    assert (record["domain_id"], record["feature_layer"], record["action_head_features"]) == (11, 2, True)
    assert record["backbone_dtype"] == "bfloat16"
    assert record["backbone_attn_implementation"] == {"text": "eager", "vision": "eager"}
    assert record["release_proprio_bounds"]["q01"] == list(TINY_LIBERO_RELEASE.proprio_bounds.q01)
    state_bounds, action_bounds = libero_demonstration_bounds(train)
    assert (record["proprio_bounds"]["q01"], record["action_bounds"]["q99"]) == (
        list(state_bounds.q01),
        list(action_bounds.q99),
    )
    saved = load_file(directory / FLOW_HEADS_FILE)
    for name, tensor in policy.expert.state_dict().items():
        assert torch.equal(saved[f"expert.{name}"], tensor), name
    assert not list(directory.glob("expert-*"))
    binding, worker = load_libero_flow_expert(directory, store.images, store.tensors, device="cpu")
    attention = {"text_config": "eager", "vision_config": "eager"}
    assert loads[-1] == {"dtype": torch.bfloat16, "device": "cpu", "attn_implementation": attention}
    assert type(binding) is Gem4FlowLiberoPolicy and binding.latent_shape == (8, 7)
    for name, tensor in worker.model.expert.state_dict().items():
        assert torch.equal(tensor, policy.expert.state_dict()[name]), name
    manifests = ingested["libero_spatial"][1]
    windows = build_split_windows(store, manifests, policy_class=Gem4FlowLiberoPolicy, chunk_len=8)["train"][:3]
    batch = LIBERO_FLOW_FAMILIES["gem4"].collator(policy)(build_libero_window_rows(store.images, windows))
    payloads = [build_libero_payload(store.images, window.context) for window in windows]
    for name, tensor in worker.build_observations(payloads).items():
        assert torch.equal(batch[name], tensor), name


def test_a_gem4_sft_run_saves_the_expert_alone_every_expert_save_steps(ingested, tmp_path, monkeypatch):
    """Five steps saving the expert every second one: expert-2 and expert-4 alone, each the family's files and the
    expert the policy held at that step, reloaded over the release its record names."""
    patch_tiny_flow_release_loads(monkeypatch)
    recorder = record_expert_weights(SFT, monkeypatch)
    _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=5, expert_save_steps=2))
    assert sorted(recorder.by_step) == [1, 2, 3, 4, 5]
    assert_expert_snapshots(LIBERO_FLOW_FAMILIES["gem4"], tmp_path / "run", recorder.by_step, steps=(2, 4))


def test_a_gem4_sft_run_resumes_from_its_trainer_checkpoint(ingested, tmp_path, monkeypatch):
    """Two steps saving each, then a resume to step three: the resumed run picks up with the expert and the log as
    saved, the release reloaded under it."""
    patch_tiny_flow_release_loads(monkeypatch)
    saving = {"save_strategy": "steps", "save_steps": 1}
    first = _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=2, **saving))
    trained = {name: tensor.clone() for name, tensor in first.model.expert.state_dict().items()}
    resumed = {}
    restore = SFT.DistributedSFTTrainer._load_from_checkpoint

    def load_and_record(trainer, checkpoint, *args, **kwargs):
        restore(trainer, checkpoint, *args, **kwargs)
        resumed.update({name: tensor.clone() for name, tensor in trainer.model.expert.state_dict().items()})

    monkeypatch.setattr(SFT.DistributedSFTTrainer, "_load_from_checkpoint", load_and_record)
    second = _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=3, resume_from_checkpoint=True, **saving))
    assert resumed.keys() == trained.keys() and all(torch.equal(resumed[name], trained[name]) for name in trained)
    assert second.state.global_step == 3
    losses = [(entry["step"], entry["loss"]) for entry in second.state.log_history if "loss" in entry]
    assert losses[:2] == [(entry["step"], entry["loss"]) for entry in first.state.log_history if "loss" in entry]
    assert [step for step, _ in losses[2:]] == [3]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
