"""Flow-matching SFT of a VLM flow expert on LIBERO demonstrations ingested from LeRobot sets: a demonstration's
training row shows the expert the set's own frames and state, as a rollout's payload of the same observation does; the
bounds of a train split are the ones its manifest records; and libero_flow_sft.py trains an expert on two suites
together over a frozen backbone, logs its held-out loss and saves it for collect_rollouts.py, also every
expert_save_steps, on one rank and on two FSDP2 ranks."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.robotics import LiberoFlowSFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.distributed import fsdp, mesh
from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore, read_manifest
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import LIBERO_CAMERAS
from halo.robotics.policies.flow_expert.checkpoints import FLOW_HEADS_FILE, read_flow_expert_record
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_policy import (
    build_libero_payload,
    build_libero_window_rows,
    libero_demonstration_bounds,
    read_libero_frames,
)
from halo.robotics.policies.normalization import normalize
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT
from halo.robotics.rollouts.policy_loading import load_libero_flow_expert
from tests.common.entry_scripts import vlm_flow_export_checks
from tests.common.flow_expert_snapshots import assert_expert_snapshots, record_expert_weights
from tests.common.gloo import run_gloo_ranks
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.repo import load_script_module
from tests.common.tiny_vlm_backbones import save_tiny_vlm_backbone, tiny_vlm_flow_policy

SCRIPT = load_script_module("scripts/training/libero_flow_sft.py")
SUITES = ("libero_object", "libero_spatial")
SIDE = 16
CHUNK = 4


@pytest.fixture
def ingested(tmp_path):
    return {
        suite: ingest_lerobot_libero(tmp_path, suite, seed=seed, frame_shape=(SIDE, SIDE, 3))
        for seed, suite in enumerate(SUITES)
    }


def test_a_demonstration_row_shows_the_set_s_frames_state_and_task_as_a_rollout_payload_would(ingested, tmp_path):
    """Step 0 of every episode: the row's frames read back as the LeRobot set holds them, its state is the set's
    observation.state, its targets the set's next actions; a rollout's payload of the same observation is the row
    without its targets, so the collator hands the expert the tensors the worker builds."""
    store = TrajectoryStore(tmp_path / "store")
    fixture, manifests = ingested["libero_object"]
    windows = build_split_windows(
        store, manifests, policy_class=LIBERO_FLOW_FAMILIES["vlm"].binding_class, chunk_len=CHUNK
    )
    first = [window for split in windows.values() for window in split if window.step_index == 0]
    rows = build_libero_window_rows(store.images, first)
    assert len(rows) == len(fixture.tasks)
    columns = read_manifest(manifests["train"]).metadata["frames"]["cameras"]
    assert sorted(columns.values()) == sorted(LIBERO_CAMERAS)
    for window, row in zip(first, rows, strict=True):
        episode = store.read(window.trajectory_id).provenance["episode_index"]
        for column, camera in columns.items():
            assert np.array_equal(read_libero_frames([row], camera)[0], fixture.frames[episode][column][0])
        assert row["state"] == fixture.states[episode][0].tolist()
        steps = min(CHUNK, len(fixture.actions[episode]))
        assert row["target_mask"] == [True] * steps + [False] * (CHUNK - steps)
        assert np.array_equal(np.float32(row["actions"][:steps]), fixture.actions[episode][:steps])
        payload = build_libero_payload(store.images, window.context)
        assert {name: row[name] for name in payload} == payload and set(row) - set(payload) == {
            "actions",
            "target_mask",
        }
    family, policy = LIBERO_FLOW_FAMILIES["vlm"], tiny_vlm_flow_policy("qwen3_5")
    batch = family.collator(policy)(rows)
    payloads = [build_libero_payload(store.images, window.context) for window in first]
    # The builder load_libero_flow_expert hands the rollout worker.
    for name, tensor in family.observations(policy, device="cpu")(payloads).items():
        assert torch.equal(batch[name], tensor), name
    actions = torch.tensor([row["actions"] for row in rows])
    assert torch.equal(batch["actions"], normalize(actions, policy.adapter.action_bounds))


def test_a_train_split_s_bounds_are_the_ones_its_manifest_records(ingested, tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    for _, manifests in ingested.values():
        recorded = read_manifest(manifests["train"]).metadata["normalization"]
        bounds = libero_demonstration_bounds(read_split(store, manifests["train"]))
        for name, computed in zip(("state", "action"), bounds, strict=True):
            assert computed.q01 == tuple(np.float32(recorded[name]["q01"]).tolist())
            assert computed.q99 == tuple(np.float32(recorded[name]["q99"]).tolist())
            assert all(computed.mask)


def _recipe(tmp_path, ingested, **changes) -> tuple:
    values = {
        "model_name_or_path": str(save_tiny_vlm_backbone(tmp_path / "backbone")),
        "attn_implementation": "eager",
        "demonstration_store": str(tmp_path / "store"),
        "dataset": [str(ingested[suite][1]["train"]) for suite in SUITES],
        "eval_manifests": [str(ingested[suite][1]["validation"]) for suite in SUITES],
        "eval_decision_stride": 2,
        "flow_expert": {"chunk_size": CHUNK, "hidden_size": 32, "num_layers": 1, "num_heads": 2},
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
    """Runs the script on ``parsed`` and returns its trainer."""
    trainers = []
    run = SCRIPT.run_trainer
    monkeypatch.setattr(SCRIPT, "parse_script_args", lambda *_types: parsed)
    monkeypatch.setattr(
        SCRIPT, "run_trainer", lambda trainer, *a, **k: trainers.append(trainer) or run(trainer, *a, **k)
    )
    SCRIPT.main()
    return trainers[0]


def test_the_script_trains_an_expert_on_two_suites_over_a_frozen_backbone_and_saves_it(
    ingested, tmp_path, monkeypatch
):
    """Both suites' train windows feed the run and their validation windows, every second step, its held-out loss.
    The expert trains in fp32 over the backbone in bf16, saved under the bounds of both train splits; its record names
    the backbone, which loads back unchanged under the fingerprint check, and the binding runs it."""
    parsed = _recipe(tmp_path, ingested)
    trainer = _train(monkeypatch, parsed)
    store = TrajectoryStore(tmp_path / "store")
    train = [trajectory for suite in SUITES for trajectory in read_split(store, ingested[suite][1]["train"])]
    held_out = [t for suite in SUITES for t in read_split(store, ingested[suite][1]["validation"])]
    assert len(trainer.train_dataset) == sum(len(trajectory.transitions) for trajectory in train)
    assert len(trainer.eval_dataset) == sum(math.ceil(len(t.transitions) / 2) for t in held_out)
    assert {t.episode.scene_split for t in train} == set(SUITES)
    history = trainer.state.log_history
    assert [entry["step"] for entry in history if "eval_loss" in entry] == [2, 4]
    assert all(math.isfinite(entry["eval_loss"]) for entry in history if "eval_loss" in entry)
    policy = trainer.model
    assert {p.dtype for p in policy.backbone.parameters()} == {torch.bfloat16}
    assert not any(p.requires_grad for p in policy.backbone.parameters())
    assert {p.dtype for p in policy.expert.parameters()} == {torch.float32}
    directory = tmp_path / "run"
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    assert record["backbone"]["name"] == str(tmp_path / "backbone") and record["backbone"]["dtype"] == "bfloat16"
    state_bounds, action_bounds = libero_demonstration_bounds(train)
    assert (record["proprio_bounds"]["q01"], record["action_bounds"]["q99"]) == (
        list(state_bounds.q01),
        list(action_bounds.q99),
    )
    saved = load_file(directory / FLOW_HEADS_FILE)
    for name, tensor in policy.expert.state_dict().items():
        assert torch.equal(saved[f"expert.{name}"], tensor), name
    assert not list(directory.glob("expert-*"))
    loaded, _worker = load_libero_flow_expert(
        directory, ImageStore(tmp_path / "images"), TensorStore(tmp_path / "tensors"), device="cpu"
    )
    assert loaded.latent_shape == (CHUNK, 7)


def test_expert_save_steps_saves_the_expert_alone_every_that_many_steps_beside_the_trainer_checkpoints(
    ingested, tmp_path, monkeypatch
):
    """Five steps saving the expert every second one: expert-2 and expert-4 alone, each the family's files and the
    expert the policy held at that step, beside the trainer checkpoint of every third step."""
    recorder = record_expert_weights(SCRIPT, monkeypatch)
    changes = {"max_steps": 5, "expert_save_steps": 2, "save_strategy": "steps", "save_steps": 3}
    _train(monkeypatch, _recipe(tmp_path, ingested, **changes))
    assert sorted(recorder.by_step) == [1, 2, 3, 4, 5]
    assert_expert_snapshots(LIBERO_FLOW_FAMILIES["vlm"], tmp_path / "run", recorder.by_step, steps=(2, 4))
    assert (tmp_path / "run" / "checkpoint-3" / "trainer_state.json").is_file()


def test_a_run_resumes_from_its_trainer_checkpoint_and_passes_the_entry_script_export_check(
    ingested, tmp_path, monkeypatch
):
    """The entry-script run's shape: two steps saving each, then a resume to step three. The resumed run picks up with
    the expert and the log as saved, and its last checkpoint and final expert pass the GPU tier's export check."""
    saving = {"save_strategy": "steps", "save_steps": 1}
    first = _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=2, **saving))
    trained = {name: tensor.clone() for name, tensor in first.model.expert.state_dict().items()}
    resumed = {}
    restore = SCRIPT.DistributedSFTTrainer._load_from_checkpoint

    def load_and_record(trainer, checkpoint, *args, **kwargs):
        restore(trainer, checkpoint, *args, **kwargs)
        resumed.update({name: tensor.clone() for name, tensor in trainer.model.expert.state_dict().items()})

    monkeypatch.setattr(SCRIPT.DistributedSFTTrainer, "_load_from_checkpoint", load_and_record)
    second = _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=3, resume_from_checkpoint=True, **saving))
    assert resumed.keys() == trained.keys() and all(torch.equal(resumed[name], trained[name]) for name in trained)
    assert second.state.global_step == 3
    losses = [(entry["step"], entry["loss"]) for entry in second.state.log_history if "loss" in entry]
    assert losses[:2] == [(entry["step"], entry["loss"]) for entry in first.state.log_history if "loss" in entry]
    assert [step for step, _ in losses[2:]] == [3]
    checks = vlm_flow_export_checks(tmp_path / "run" / "checkpoint-3", str(tmp_path / "backbone"), learned=True)
    assert checks == dict.fromkeys(checks, True) and len(checks) == 4, checks


def _fsdp2_snapshot_rank(rank: int, parsed: tuple) -> None:
    """One rank of the script on two gloo ranks under FSDP2, saving the expert every second step. Rank 0 holds each
    snapshot to the whole expert every rank gathered at its step."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu"))
        recorder = record_expert_weights(SCRIPT, monkeypatch)
        trainer = _train(monkeypatch, parsed)
    shards = [parameter for parameter in trainer.model.expert.parameters() if isinstance(parameter, DTensor)]
    assert any(shard.to_local().numel() < shard.numel() for shard in shards), "premise: the expert is sharded"
    assert sorted(recorder.by_step) == [1, 2, 3, 4, 5]
    if rank == 0:
        output_dir = Path(parsed[1].output_dir)
        assert_expert_snapshots(LIBERO_FLOW_FAMILIES["vlm"], output_dir, recorder.by_step, steps=(2, 4))


def test_two_fsdp2_ranks_save_each_expert_snapshot_whole_at_its_step(ingested, tmp_path):
    """Every rank runs the collective save at the same step, so neither hangs, and the save rank writes the expert
    gathered from both ranks' shards, not its own shard."""
    changes = {"max_steps": 5, "expert_save_steps": 2, "per_device_train_batch_size": 2, "eval_strategy": "no"}
    run_gloo_ranks(_fsdp2_snapshot_rank, 2, _recipe(tmp_path, ingested, **changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"flow_expert": {"chunk_sise": 8}}, r"sets FlowExpertConfig's sizes .* got \['chunk_sise'\]"),
        ({"flow_expert": {"action_dim": 8}}, r"got \['action_dim'\]"),
        ({"freeze_layers_patterns": ["backbone.*"]}, "freeze_layers_patterns"),
        ({"eval_manifests": ["one.json"]}, "names 1 validation manifests for 2 train manifests"),
        ({"gradient_checkpointing": True}, "set gradient_checkpointing: false"),
        ({"expert_save_steps": 0}, r"expert_save_steps must be an integer >= 1, got 0"),
    ],
)
def test_the_script_refuses_what_it_cannot_honour(ingested, tmp_path, monkeypatch, changes, match):
    with pytest.raises(ValueError, match=match):
        _train(monkeypatch, _recipe(tmp_path, ingested, **changes))


def test_the_parse_refuses_a_scope_no_sft_save_writes():
    """An RL update's backbone scope trains the backbone beside a frozen expert, a policy no SFT save writes."""
    parser = HaloArgumentParser((LiberoFlowSFTScriptArguments,))
    with pytest.raises(ValueError, match=r"allowed values are \['action_expert', 'full'\]"):
        parser.parse_dict({"trainable_scope": "backbone"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
