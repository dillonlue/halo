"""Command-conditioned flow-matching SFT of the vlm_command family on synthetic LeRobot LIBERO sets over a tiny
Ministral 3: the labeled rows, whose span adds cross-entropy only on a segment's first window and whose command
features come from the states the demonstration recorded; a full-weight run
warm-started from a vlm expert, whose backbone and expert save as an update vlm_command reloads; the warm start's
refusals; the checker's flagged demonstrations left out; greedy spans after an overfit; the counterfactual command
check; and trainable_scope action_expert saving as the family's plain save."""

import functools
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForImageTextToText
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.robotics import LiberoFlowSFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore, file_sha256
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.libero_primitives import primitive_segment
from halo.robotics.datasets.libero_subgoals import build_subgoal_label_report, subgoal_reasoning
from halo.robotics.datasets.splits import read_split, write_split_manifests
from halo.robotics.evaluation.command_following import command_alignment_metrics, command_swap_responses
from halo.robotics.libero import lerobot_libero_state
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, read_flow_expert_record
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig
from halo.robotics.policies.flow_expert.conditioning import COMMAND_FEATURES_INPUT, FlowConditioning
from halo.robotics.policies.flow_expert.objective import flow_matching_loss
from halo.robotics.policies.libero_command_features import LIBERO_COMMAND_FEATURE_PARTS, build_libero_command_features
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_flow_family import build_libero_flow_expert_config
from halo.robotics.policies.libero_tool_commands import ToolCommand, find_tool_command, render_tool_command_ids
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT, SAVED_BACKBONE_DIR
from halo.robotics.policies.vlm_conditioning.command_libero import NEUTRAL_INSTRUCTION
from halo.robotics.policies.vlm_conditioning.commands import CommandConditioningAdapter
from halo.robotics.policies.vlm_conditioning.libero import vlm_flow_libero_fingerprints
from halo.robotics.rollouts.policy_loading import load_libero_command_flow_expert
from halo.robotics.schema import PolicyDecision, PolicyOutput, Termination
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.libero_primitives import build_fake_primitives
from tests.common.libero_subgoal_demonstrations import ramped_gaps, subgoal_demonstration
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE
from tests.common.tiny_vlm_backbones import blind_to_spans, save_tiny_vlm_backbone

SCRIPT = load_script_module("scripts/training/libero_flow_sft.py")
CHECKER = load_script_module("scripts/before_training/check_libero_subgoals.py")
FOLLOWING = load_script_module("scripts/robocasa/check_command_following.py")
FAMILY = LIBERO_FLOW_FAMILIES["vlm_command"]
SUITES = ("libero_object", "libero_spatial")
MODEL_TYPE = "mistral3"
SIDE = 16
CHUNK = 4
EXPERT = {"chunk_size": CHUNK, "hidden_size": 32, "num_layers": 1, "num_heads": 2}
# The gripper command each phase's label asks for: closed through grasp and carry, open otherwise.
PHASE_GRIPPER = {"reach": -1.0, "grasp": 1.0, "carry": 1.0, "place": -1.0}


@pytest.fixture
def ingested(tmp_path):
    return {
        suite: ingest_lerobot_libero(tmp_path, suite, seed=seed, frame_shape=(SIDE, SIDE, 3))
        for seed, suite in enumerate(SUITES)
    }


@pytest.fixture
def backbone(tmp_path):
    return save_tiny_vlm_backbone(tmp_path / "backbone", MODEL_TYPE)


@pytest.fixture
def one_grasp(tmp_path):
    """Both suites' sets of 30-step demonstrations that close the gripper over their middle third: every phase."""
    return {
        suite: ingest_lerobot_libero(
            tmp_path, suite, seed=seed, frame_shape=(SIDE, SIDE, 3), lengths=(30,), one_grasp=True
        )
        for seed, suite in enumerate(SUITES)
    }


def _manifests(ingested, split: str) -> list[str]:
    return [str(ingested[suite][1][split]) for suite in SUITES]


def _recipe(tmp_path, ingested, **changes) -> tuple:
    values = {
        "model_name_or_path": str(tmp_path / "backbone"),
        "attn_implementation": "eager",
        "demonstration_store": str(tmp_path / "store"),
        "dataset": _manifests(ingested, "train"),
        "flow_expert": EXPERT,
        "output_dir": str(tmp_path / "run"),
        "use_cpu": True,
        "gradient_checkpointing": False,
        "max_steps": 2,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 8,
        "learning_rate": 1e-3,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "dataloader_num_workers": 0,
        "disable_tqdm": True,
        **changes,
    }
    parser = HaloArgumentParser((LiberoFlowSFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    return parser.parse_dict(values)


def _command_recipe(tmp_path, ingested, **changes) -> tuple:
    """A vlm_command run in fp32, keeping the flagged demonstrations, which every synthetic one is."""
    return _recipe(
        tmp_path, ingested, **{"flow_family": "vlm_command", "bf16": False, "exclude_flagged": False, **changes}
    )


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


def _init_expert(tmp_path, ingested, monkeypatch):
    """A vlm expert over the tiny backbone, frozen in bf16, trained one step on the same demonstrations, as the r75
    expert a Phase-1 run warm-starts from."""
    _train(monkeypatch, _recipe(tmp_path, ingested, max_steps=1, output_dir=str(tmp_path / "init")))
    return tmp_path / "init"


def _family_policy(tmp_path, ingested, **settings):
    """The vlm_command family's policy over the saved tiny backbone at the bounds of both train splits."""
    store = TrajectoryStore(tmp_path / "store")
    config = build_libero_flow_expert_config(CommandFlowExpertConfig, EXPERT, **settings)
    return FAMILY.build_policy(
        str(tmp_path / "backbone"),
        config,
        revision=None,
        attn_implementation="eager",
        dtype=torch.float32,
        device="cpu",
        demonstrations=(t for manifest in _manifests(ingested, "train") for t in read_split(store, manifest)),
    )


def _labeled_rows(tmp_path, ingested, policy, split: str, stride: int = 1, suites=SUITES):
    """The rows the family labels from every window of ``split`` at ``stride``, beside the window, report and segment
    of each, which the test reads from the labeler itself: the ``stride``-th steps and every segment's first step."""
    store = TrajectoryStore(tmp_path / "store")
    windows = []
    for suite in suites:
        manifests = {split: ingested[suite][1][split]}
        windows += build_split_windows(store, manifests, policy_class=FAMILY.binding_class, chunk_len=CHUNK)[split]
    reports = {
        tid: build_subgoal_label_report(store.read(tid), chunk_steps=CHUNK)
        for tid in {w.trajectory_id for w in windows}
    }
    labeled = []
    for window in windows:
        segment = next(s for s in reports[window.trajectory_id].segments if s.start <= window.step_index < s.stop)
        if window.step_index % stride == 0 or window.step_index == segment.start:
            labeled.append((window, reports[window.trajectory_id], segment))
    return labeled, FAMILY.window_rows(policy, store, windows, stride=stride)


def test_each_window_carries_its_segment_s_command_and_only_the_first_samples_it(ingested, backbone, tmp_path):
    """At stride 2 the rows are the even steps and every segment's first step. Every row's span reads back as its
    segment's command and phase, and the segment's first step alone samples it; a later window carries it: alone it
    adds no cross-entropy and no gradient to the final norm, which only the cross-entropy reaches, and beside a first
    window it leaves that window's cross-entropy as it was."""
    policy = _family_policy(tmp_path, ingested)
    processor, syntax = policy.adapter.processor, TOOL_CALL_SYNTAXES[MODEL_TYPE]
    labeled, rows = _labeled_rows(tmp_path, ingested, policy, "train", stride=2)
    assert len(rows) == len(labeled)
    for (window, _, segment), row in zip(labeled, rows, strict=True):
        assert find_tool_command(processor, row["span_ids"], syntax) == segment.command
        assert row["phase"] == segment.phase
        assert row["span_sampled"] == (window.step_index == segment.start)
    first = next(
        index
        for index, row in enumerate(rows)
        if row["span_sampled"] and index + 1 < len(rows) and not rows[index + 1]["span_sampled"]
    )
    first_row, later_row = rows[first], rows[first + 1]
    assert later_row["span_ids"] == first_row["span_ids"]
    collate = FAMILY.collator(policy)

    def span_cross_entropy(batch) -> float:
        observations = {name: t for name, t in collate(batch).items() if name not in ("actions", "target_mask")}
        with torch.no_grad():
            return float(policy.span_cross_entropy(policy.encode_observation(observations)))

    assert span_cross_entropy([later_row]) == 0.0
    alone = span_cross_entropy([first_row])
    assert alone > 0
    assert math.isclose(span_cross_entropy([first_row, later_row]), alone, rel_tol=1e-5)
    policy.requires_grad_(True)
    policy(**collate([later_row])).loss.backward()
    norm = policy.backbone.model.language_model.norm.weight
    assert norm.grad is None or not norm.grad.any()
    assert policy.expert.velocity_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("stride", [4, 16])
def test_each_segment_plans_once_at_its_first_step_where_its_move_by_starts(one_grasp, backbone, tmp_path, stride):
    """On one-grasp demonstrations, at a stride that misses most segment starts: every segment has exactly one planning
    row, and a planning move_by's delta runs from the arm's position at that row's step to the segment's end, the
    next segment's first step or the last recorded one."""
    policy = _family_policy(tmp_path, one_grasp)
    processor, syntax = policy.adapter.processor, TOOL_CALL_SYNTAXES[MODEL_TYPE]
    store = TrajectoryStore(tmp_path / "store")
    labeled, rows = _labeled_rows(tmp_path, one_grasp, policy, "validation", stride=stride)
    planning = [
        (window, report, segment)
        for (window, report, segment), row in zip(labeled, rows, strict=True)
        if row["span_sampled"]
    ]
    segments = {(report.trajectory_id, segment.start) for _, report, segment in labeled}
    assert sorted((report.trajectory_id, segment.start) for _, report, segment in planning) == sorted(segments)
    assert any(segment.start % stride for _, _, segment in planning), "premise: some segment starts off the stride"
    moves = 0
    for (window, report, segment), row in zip(labeled, rows, strict=True):
        command = find_tool_command(processor, row["span_ids"], syntax)
        if not row["span_sampled"] or command.name != "move_by":
            continue
        transitions = store.read(window.trajectory_id).transitions
        end = min(segment.stop, len(transitions) - 1)
        position = [
            np.asarray(transitions[step].observation.state["robot0_eef_pos"]) for step in (window.step_index, end)
        ]
        assert np.allclose(command.arguments["eef_position_delta"], position[1] - position[0], atol=5e-5)
        moves += 1
    assert moves > 0


def test_flow_targets_stop_at_the_next_command_or_episode_end(one_grasp, backbone, tmp_path):
    """A reach window ends before the first close. The grasp planning row keeps that close as its first target."""
    policy = _family_policy(tmp_path, one_grasp)
    labeled, rows = _labeled_rows(tmp_path, one_grasp, policy, "train", stride=3)
    shortened = set()
    for (window, _, segment), row in zip(labeled, rows, strict=True):
        kept = min(CHUNK, segment.stop - window.step_index)
        if kept < CHUNK:
            shortened.add(segment.phase)
        assert row["target_mask"] == [True] * kept + [False] * (CHUNK - kept)
        np.testing.assert_array_equal(row["actions"][:kept], window.actions[:kept])
        assert not np.any(row["actions"][kept:])
        assert all(action[-1] == PHASE_GRIPPER[segment.phase] for action in row["actions"][:kept])
    assert shortened == set(PHASE_GRIPPER)


def test_each_window_carries_where_its_command_was_issued_and_reads_its_features_from_the_recorded_states(
    one_grasp, backbone, tmp_path
):
    """At stride 4 on one-grasp demonstrations, every row carries its segment's first step's 8-D state and the steps
    since it, as a rollout's payload carries the decision that sampled its command, and the collator's command features
    are bit for bit the feature function's of the segment's label at the states the store records. A move_by row's
    remaining translation is what the arm still travels to the segment's end, to the label's 0.1 mm rounding."""
    policy = _family_policy(tmp_path, one_grasp, command_features=True)
    adapter, store = policy.adapter, TrajectoryStore(tmp_path / "store")
    labeled, rows = _labeled_rows(tmp_path, one_grasp, policy, "validation", stride=4)
    features = FAMILY.collator(policy)(rows)[COMMAND_FEATURES_INPUT]
    moves = 0
    for (window, _, segment), row, vector in zip(labeled, rows, features, strict=True):
        transitions = store.read(window.trajectory_id).transitions

        def state(step: int) -> list[float]:
            return [float(value) for value in lerobot_libero_state(transitions[step].observation.state)]

        steps = window.step_index - segment.start
        assert row["command_state"] == state(segment.start) and row["command_steps"] == steps
        expected = build_libero_command_features(
            segment.command,
            state(segment.start),
            state(window.step_index),
            elapsed_steps=steps,
            state_bounds=adapter.proprio_bounds,
            scales=adapter.command_feature_scales,
        )
        assert torch.equal(vector, expected), (window.trajectory_id, window.step_index)
        if segment.command.name == "move_by":
            end = min(segment.stop, len(transitions) - 1)
            travel = [
                np.asarray(transitions[step].observation.state["robot0_eef_pos"]) for step in (window.step_index, end)
            ]
            left = vector[LIBERO_COMMAND_FEATURE_PARTS["remaining_translation"]].numpy()
            left = left * adapter.command_feature_scales.translation_m
            np.testing.assert_allclose(left, travel[1] - travel[0], atol=1e-4)
            moves += 1
    assert moves > 0 and any(row["command_steps"] for row in rows)


def _held_out_metrics(trainer) -> list[dict]:
    return [entry for entry in trainer.state.log_history if "eval_command_ce" in entry]


def test_a_full_weight_run_lowers_ce_and_fm_moves_the_backbone_and_saves_both_for_vlm_command(
    ingested, backbone, tmp_path, monkeypatch
):
    """Warm-started from a vlm expert and trained whole in fp32, the run logs each step's span cross-entropy and
    flow-matching loss, which sum to its loss at flow_loss_weight 1, and the held-out command metrics before training
    and at its last step, past every scheduled evaluation: the span's cross-entropy and the flow-matching loss at fixed
    noise both fall. The backbone moved, and the save holds it, with the processor, beside the expert as an update of
    the vlm expert, which vlm_command reloads bit for bit and collect_rollouts.py's loader binds. A second run loads
    that saved backbone as its model and warm-starts from that command expert."""
    init = _init_expert(tmp_path, ingested, monkeypatch)
    parsed = _command_recipe(
        tmp_path,
        ingested,
        trainable_scope="full",
        init_expert=str(init),
        eval_manifests=_manifests(ingested, "validation"),
        eval_decision_stride=7,
        eval_strategy="steps",
        eval_steps=100,
        eval_on_start=True,
        max_steps=8,
    )
    trainer = _train(monkeypatch, parsed)
    before, after = _held_out_metrics(trainer)
    assert (before["step"], after["step"]) == (0, 8)
    for metric in ("command_ce", "flow_matching"):
        assert after[f"eval_{metric}"] < before[f"eval_{metric}"], metric
    assert {"eval_span_exact_match", "eval_span_parse_rate"} <= after.keys()
    history = trainer.state.log_history
    losses = {entry["step"]: entry["loss"] for entry in history if "loss" in entry}
    terms = {entry["step"]: entry for entry in history if "span_cross_entropy" in entry}
    assert sorted(terms) == sorted(losses) == list(range(1, 9))
    for step, loss in losses.items():
        assert math.isclose(loss, terms[step]["span_cross_entropy"] + terms[step]["flow_matching"], abs_tol=1e-3)
    policy = trainer.model
    assert {p.dtype for p in policy.parameters()} == {torch.float32} and all(
        p.requires_grad for p in policy.parameters()
    )
    released = AutoModelForImageTextToText.from_pretrained(backbone, dtype=torch.float32).state_dict()
    moved = [name for name, tensor in policy.backbone.state_dict().items() if not torch.equal(tensor, released[name])]
    assert "model.language_model.norm.weight" in moved and any(".vision_tower." in name for name in moved)
    directory = tmp_path / "run"
    record = read_flow_expert_record(directory, FAMILY.record_format)
    parent = read_flow_expert_record(init, CONDITIONING_FORMAT)
    assert record["derived_from"] == {
        "backbone": {key: parent["backbone"][key] for key in ("name", "revision", "weights_sha256")},
        "expert_checkpoint": vlm_flow_libero_fingerprints(init, parent).checkpoint,
    }
    assert record["processor"] == {"name": str(backbone), "revision": None}
    reloaded, _ = FAMILY.load(directory, device="cpu")
    held = reloaded.state_dict()
    assert held.keys() == policy.state_dict().keys()
    assert not [name for name, tensor in policy.state_dict().items() if not torch.equal(held[name], tensor)]
    binding, _worker = load_libero_command_flow_expert(
        directory, ImageStore(tmp_path / "images"), TensorStore(tmp_path / "tensors"), device="cpu"
    )
    assert binding.latent_shape == (CHUNK, 7)
    following = _command_recipe(
        tmp_path,
        ingested,
        model_name_or_path=str(directory / SAVED_BACKBONE_DIR),
        trainable_scope="full",
        init_expert=str(directory),
        output_dir=str(tmp_path / "next"),
        max_steps=1,
    )
    _train(monkeypatch, following)
    child = read_flow_expert_record(tmp_path / "next", FAMILY.record_format)
    assert child["derived_from"]["expert_checkpoint"] == vlm_flow_libero_fingerprints(directory, record).checkpoint
    assert child["processor"] == record["processor"]
    FAMILY.load(tmp_path / "next", device="cpu")


def _edited_expert(source, target, edit) -> str:
    """A copy of the expert saved in ``source`` at ``target`` whose record ``edit`` changed in place."""
    shutil.copytree(source, target)
    path = target / FLOW_EXPERT_RECORD_FILE
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))
    return str(target)


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        (lambda record: record["backbone"].update(weights_sha256="0" * 64), "backbone.weights_sha256"),
        (lambda record: record.update(feature_layer=record["feature_layer"] - 1), "feature_layer"),
        (lambda record: record.update(feature_dim=2 * record["feature_dim"]), "feature_dim"),
        (lambda record: record["action_bounds"]["q99"].__setitem__(0, 0.5), "action_bounds"),
    ],
    ids=["another backbone", "another read layer", "another width", "other bounds"],
)
def test_the_warm_start_refuses_an_expert_of_another_backbone_read_layer_width_or_bounds(
    ingested, backbone, tmp_path, monkeypatch, edit, named
):
    init = _init_expert(tmp_path, ingested, monkeypatch)
    other = _edited_expert(init, tmp_path / "other", edit)
    parsed = _command_recipe(tmp_path, ingested, trainable_scope="full", init_expert=other)
    with pytest.raises(ValueError, match=rf"differs from this command policy in \['{named}'\]"):
        _train(monkeypatch, parsed)


@pytest.mark.parametrize("flow_family", ["vlm", "vlm_command"])
def test_action_expert_scope_trains_the_expert_alone_and_saves_as_the_family_s_plain_save(
    ingested, backbone, tmp_path, monkeypatch, flow_family
):
    """The default scope leaves the backbone frozen as loaded and saves no backbone: every file the run writes is the
    one the family's plain save of the trained policy writes over the release, byte for byte, as before the scope
    existed."""
    changes = {"flow_family": flow_family, "trainable_scope": "action_expert"}
    if flow_family == "vlm_command":
        changes |= {"bf16": False, "exclude_flagged": False}
    trainer = _train(monkeypatch, _recipe(tmp_path, ingested, **changes))
    policy = trainer.model
    assert not any(p.requires_grad for p in policy.backbone.parameters())
    released = AutoModelForImageTextToText.from_pretrained(backbone, dtype=policy.backbone.dtype).state_dict()
    assert all(torch.equal(tensor, released[name]) for name, tensor in policy.backbone.state_dict().items())
    family = LIBERO_FLOW_FAMILIES[flow_family]
    plain = family.save_expert(policy, tmp_path / "plain", model_name=str(backbone), model_revision=None)
    written = sorted(path.name for path in (tmp_path / "run").iterdir())
    assert written == sorted(path.name for path in plain.iterdir()) and SAVED_BACKBONE_DIR not in written
    for name in written:
        assert (tmp_path / "run" / name).read_bytes() == (plain / name).read_bytes(), name


def _subgoal_report(tmp_path, ingested, backbone, *manifests) -> Path:
    """check_libero_subgoals.py's report over ``manifests``, every train and validation one unless given, rendered by
    the tiny backbone's processor."""
    manifests = manifests or (*_manifests(ingested, "train"), *_manifests(ingested, "validation"))
    out = tmp_path / "checker"
    flags = ["--store", str(tmp_path / "store"), "--out", str(out), "--processor", f"{backbone}@local"]
    assert CHECKER.main([*manifests, *flags, "--chunk-steps", str(CHUNK), "--sample", "0"]) == 0
    return out / "report.json"


def test_recovery_training_starts_on_empty_fingers_and_keeps_only_a_verified_training_retry(
    one_grasp, backbone, tmp_path, monkeypatch
):
    store = TrajectoryStore(tmp_path / "store")
    successful = [-1] * 16 + [1] * 26 + [-1] * 10
    lift = [0.1] * 16 + [0.1 + 0.005 * i for i in range(26)] + [0.23] * 10
    failed = [-1] * 16 + [1] * 16
    retry = failed + [-1] * 9 + successful[16:]
    demo = functools.partial(subgoal_demonstration, store.images, frame_shape=(SIDE, SIDE, 3))
    for split in ("train", "validation"):
        store.write(demo(split, successful, heights=lift))
        ids = [split]
        for case in ("retry", "occupied", "no_lift", "no_hold"):
            name = f"{split}-{case}"
            gaps = ramped_gaps(retry)
            gaps[len(failed)] = 0.01 if case == "occupied" else 0.001
            if case == "no_hold":
                gaps[len(failed) + 9 + 15] = 0.001
            heights = None if case == "no_lift" else [0.1] * (len(failed) + 9) + lift[16:]
            store.write(demo(name, retry, gaps=gaps, heights=heights))
            ids.append(name)
        manifest = tmp_path / "retries" / f"{split}.json"
        write_split_manifests(store, {split: ids}, manifest.parent, metadata={"dataset": {"suite": SUITES[0]}})
        one_grasp[SUITES[0]][1][split] = manifest
    report = _subgoal_report(tmp_path, one_grasp, backbone)
    parsed = _command_recipe(
        tmp_path,
        one_grasp,
        train_grasp_recoveries=True,
        exclude_flagged=True,
        subgoal_report=str(report),
        eval_manifests=_manifests(one_grasp, "validation"),
        max_steps=1,
    )
    trainer = _train(monkeypatch, parsed)
    assert len(trainer.eval_dataset) == len(successful)
    assert not any(trainer.eval_dataset["feedback"])
    assert len(trainer.train_dataset) == len(successful) + len(retry) - len(failed)
    assert not any(trainer.train_dataset["feedback"][: len(successful)])
    rows = [row for row in trainer.train_dataset if row["feedback"]]
    assert len(rows) == len(retry) - len(failed)
    assert {row["feedback"] for row in rows} == {
        "The gripper closed on nothing. Open it and approach the object again."
    }
    assert [row["actions"][0][-1] for row in rows] == retry[len(failed) :]
    assert [row["phase"] for row in rows if row["span_sampled"]] == ["place", "grasp", "carry", "place"]
    command = find_tool_command(trainer.model.adapter.processor, rows[0]["span_ids"], TOOL_CALL_SYNTAXES[MODEL_TYPE])
    assert command.arguments == {"gripper": "open"} and "empty" in command.reasoning
    assert torch.isfinite(trainer.model(**trainer.data_collator([rows[0]])).loss)


def test_the_run_leaves_out_exactly_the_demonstrations_the_checker_flags(ingested, backbone, tmp_path, monkeypatch):
    """The checker's report read back flags what it lists per manifest; with one train demonstration of each suite and
    one validation one flagged, the run trains and scores every window of the others and none of theirs."""
    report_path = _subgoal_report(tmp_path, ingested, backbone)
    report = json.loads(report_path.read_text())
    store = TrajectoryStore(tmp_path / "store")
    kept_flags = {}
    for name, checked in report["manifests"].items():
        ids = sorted(t.trajectory_id for t in read_split(store, checked["manifest"]))
        assert sorted(checked["flagged"]) == sorted(set(checked["flagged"]) & set(ids))
        checked["flagged"] = ids[:1] if name.endswith("/train") or name == "libero_object/validation" else []
        kept_flags[name] = checked["flagged"]
    report_path.write_text(json.dumps(report))
    flagged = {trajectory for ids in kept_flags.values() for trajectory in ids}
    parsed = _command_recipe(
        tmp_path,
        ingested,
        exclude_flagged=True,
        subgoal_report=str(report_path),
        eval_manifests=_manifests(ingested, "validation"),
        max_steps=1,
    )
    trainer = _train(monkeypatch, parsed)
    for split, dataset in (("train", trainer.train_dataset), ("validation", trainer.eval_dataset)):
        kept = [t for m in _manifests(ingested, split) for t in read_split(store, m) if t.trajectory_id not in flagged]
        assert len(dataset) == sum(len(trajectory.transitions) for trajectory in kept), split


def test_primitives_train_beside_the_demonstrations_and_instruction_dropout_spares_every_planning_row(
    ingested, backbone, tmp_path, monkeypatch
):
    """Given primitives built on the fake, a run trains on every step of each beside the demonstrations' rows, each
    carrying its primitive's command and none sampling it, under the demonstrations' bounds alone. Under instruction
    dropout about half the carried rows show the neutral task, their frames, state and span kept, and every planning
    row keeps its instruction."""
    with LIBERO_FAKE.running("--success-at", "0") as url:
        built = build_fake_primitives(
            tmp_path / "primitives",
            url,
            monkeypatch,
            "--starts-per-task",
            "1",
            "--reach-states-per-task",
            "0",
            "--carry-states-per-task",
            "1",
            "--max-command-steps",
            "28",
        )
    primitive_store = TrajectoryStore(tmp_path / "primitives" / "primitives" / "store")
    primitives = list(read_split(primitive_store, built["primitives"]))
    plain = _train(monkeypatch, _command_recipe(tmp_path, ingested, max_steps=1))
    given = {
        "primitive_store": str(primitive_store.root),
        "primitive_manifests": [str(built["primitives"])],
        "command_features": True,
    }
    mixed = _train(
        monkeypatch, _command_recipe(tmp_path, ingested, max_steps=1, output_dir=str(tmp_path / "m"), **given)
    )
    added = mixed.train_dataset.select(range(len(plain.train_dataset), len(mixed.train_dataset)))
    assert len(added) == sum(len(trajectory.transitions) for trajectory in primitives) > 0
    assert not any(added["span_sampled"])
    assert added["target_mask"] == [
        [step + offset < len(t.transitions) for offset in range(CHUNK)]
        for t in primitives
        for step in range(len(t.transitions))
    ]
    origins = [
        (lerobot_libero_state(t.transitions[0].observation.state).tolist(), step)
        for t in primitives
        for step in range(len(t.transitions))
    ]
    assert list(zip(added["command_state"], added["command_steps"], strict=True)) == origins
    commands = {
        tuple(
            render_tool_command_ids(
                mixed.model.adapter.processor, primitive_segment(t).command, chat_template_kwargs={}
            )
        )
        for t in primitives
    }
    assert {tuple(span) for span in added["span_ids"]} == commands
    assert mixed.model.adapter.to_json_dict()["action_bounds"] == plain.model.adapter.to_json_dict()["action_bounds"]
    dropped = _train(
        monkeypatch,
        _command_recipe(
            tmp_path, ingested, max_steps=1, output_dir=str(tmp_path / "d"), instruction_dropout=0.5, **given
        ),
    )
    for kept, row in zip(mixed.train_dataset, dropped.train_dataset, strict=True):
        assert {**row, "instruction": kept["instruction"]} == kept
        assert row["instruction"] == kept["instruction"] or not row["span_sampled"]
    carried = [row["instruction"] for row in dropped.train_dataset if not row["span_sampled"]]
    assert 0.35 < carried.count(NEUTRAL_INSTRUCTION) / len(carried) < 0.65
    # Every turn times out on this fake, so the balanced manifest has no three-way comparison.
    full = built["primitives"]
    balanced = primitive_store.root.parent / "balanced-manifests" / full.parent.name / full.name
    empty = _command_recipe(
        tmp_path, ingested, output_dir=str(tmp_path / "empty"), **{**given, "primitive_manifests": [str(balanced)]}
    )
    with pytest.raises(ValueError, match="no training windows"):
        _train(monkeypatch, empty)


@pytest.mark.parametrize("cap", [2, 48])
def test_sft_adds_the_teacher_manifest_as_flow_targets(ingested, backbone, tmp_path, monkeypatch, cap):
    store = TrajectoryStore(tmp_path / "store")
    demonstration = next(read_split(store, _manifests(ingested, "train")[0]))
    steps = demonstration.transitions[:2]
    processor = _family_policy(tmp_path, ingested).adapter.processor
    command = ToolCommand("Close the gripper.", "set_gripper", {"gripper": "close"})
    span = render_tool_command_ids(processor, command, chat_template_kwargs={})
    output = PolicyOutput(
        policy_id="teacher",
        policy_version=0,
        action_chunk=tuple(t.executed_action for t in steps),
        sampling={},
        text=processor.tokenizer.decode(list(span), skip_special_tokens=False),
        token_ids=span,
        token_logprobs=(0.0,) * len(span),
    )
    teacher = replace(
        demonstration,
        source="policy_rollout",
        trajectory_id="teacher-success",
        transitions=tuple(
            replace(step, decision_index=0, chunk_offset=i, success=i == len(steps) - 1)
            for i, step in enumerate(steps)
        ),
        decisions=(PolicyDecision(0, 0, "a" * 64, output, len(steps)),),
        final_observation=demonstration.transitions[len(steps)].observation,
        termination=Termination("success", len(steps) - 1),
        provenance={
            "embodiment_adapter": {"tool_executor": {"max_command_steps": cap}},
            "step_controller_outcomes": [{"decision_index": 0, "outcome": None}],
        },
    )
    store.write(teacher)
    write_split_manifests(store, {"train": [teacher.trajectory_id]}, tmp_path / "teacher", metadata={})
    parsed = _command_recipe(
        tmp_path,
        ingested,
        teacher_store=str(store.root),
        teacher_manifest=str(tmp_path / "teacher" / "train.json"),
        max_steps=1,
    )
    if cap == len(steps):
        with pytest.raises(ValueError, match="no uncapped teacher actions"):
            _train(monkeypatch, parsed)
        return
    trainer = _train(monkeypatch, parsed)
    added = trainer.train_dataset[-2:]
    assert added["span_ids"] == [list(span)] * 2 and added["span_sampled"] == [False] * 2
    assert added["command_steps"] == [0, 1]
    assert added["target_mask"] == [[True, True, False, False], [True, False, False, False]]
    np.testing.assert_array_equal(added["actions"][0][:2], output.action_chunk)


def test_a_report_that_labeled_otherwise_or_missed_a_manifest_is_refused(ingested, backbone, tmp_path, monkeypatch):
    """A report missing a validation manifest, one labeled over another chunk, and one whose entries lack their flags
    are each refused before any row is cut."""
    report_path = _subgoal_report(tmp_path, ingested, backbone, *_manifests(ingested, "train"))
    with_eval = _command_recipe(
        tmp_path,
        ingested,
        exclude_flagged=True,
        subgoal_report=str(report_path),
        eval_manifests=_manifests(ingested, "validation"),
    )
    with pytest.raises(ValueError, match="holds no check of .*validation.json"):
        _train(monkeypatch, with_eval)
    report = json.loads(report_path.read_text())
    report_path.write_text(json.dumps({**report, "chunk_steps": CHUNK + 1}))
    other = _command_recipe(tmp_path, ingested, exclude_flagged=True, subgoal_report=str(report_path))
    with pytest.raises(ValueError, match=f"run check_libero_subgoals.py --chunk-steps {CHUNK}"):
        _train(monkeypatch, other)
    manifests = {name: {"digest": entry["digest"]} for name, entry in report["manifests"].items()}
    report_path.write_text(json.dumps({**report, "manifests": manifests}))
    with pytest.raises(ValueError, match="is no report.json of check_libero_subgoals.py"):
        _train(monkeypatch, other)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"trainable_scope": "full"}, r"train a family that warm-starts, \['vlm_command'\], or unset both"),
        ({"init_expert": "/expert"}, r"train a family that warm-starts, \['vlm_command'\], or unset both"),
        (
            {"flow_family": "vlm_command", "bf16": False, "exclude_flagged": False, "trainable_scope": "full"},
            "trainable_scope 'full' saves .*; set init_expert",
        ),
        ({"flow_loss_weight": -1.0}, "flow_loss_weight must be >= 0"),
        ({"flow_loss_weight": 0.5}, r"FlowExpertConfig has no field \['flow_loss_weight'\]"),
        ({"subgoal_report": "/report.json"}, r"does not support .*\['subgoal_report'\]"),
        ({"exclude_flagged": False}, r"does not support .*\['exclude_flagged'\]"),
        ({"flow_family": "vlm_command", "bf16": False}, "set subgoal_report to the report.json"),
        (
            {"flow_family": "vlm_command", "bf16": False, "exclude_flagged": False, "subgoal_report": "/r.json"},
            r"does not support .*\['subgoal_report'\]",
        ),
        ({"primitive_store": "/p", "primitive_manifests": ["/m.json"]}, r"does not support .*\['primitive_store'\]"),
        ({"teacher_store": "/t", "teacher_manifest": "/m.json"}, r"does not support .*\['teacher_store'\]"),
        ({"teacher_manifest": "/m.json"}, "teacher_manifest and teacher_store must be set together"),
        ({"instruction_dropout": 0.5}, r"does not support .*\['instruction_dropout'\]"),
        ({"train_grasp_recoveries": True}, r"does not support .*\['train_grasp_recoveries'\]"),
        ({"train_grasp_recoveries": True, "exclude_flagged": False}, "needs exclude_flagged"),
        ({"instruction_dropout": 1.0}, r"instruction_dropout must be in \[0, 1\)"),
        ({"primitive_store": "/p"}, "primitive_manifests are read from primitive_store; set both, or neither"),
    ],
)
def test_the_script_refuses_what_its_family_or_scope_cannot_honour(
    ingested, backbone, tmp_path, monkeypatch, changes, match
):
    with pytest.raises(ValueError, match=match):
        _train(monkeypatch, _recipe(tmp_path, ingested, **changes))


def test_the_held_out_command_metrics_are_refused_across_processes(ingested, tmp_path):
    """Greedy spans decode outside the policy's call, which FSDP2 shards across ranks: a command family's run refuses
    them on two processes and takes them on one."""
    args = _command_recipe(tmp_path, ingested, eval_manifests=_manifests(ingested, "validation"))[0]
    SCRIPT._reject_off_family_args(args, FAMILY, 1)
    with pytest.raises(ValueError, match="which 2 FSDP2 ranks shard: evaluate in one process"):
        SCRIPT._reject_off_family_args(args, FAMILY, 2)


def _without_targets(batch: dict) -> dict:
    return {name: tensor for name, tensor in batch.items() if name not in ("actions", "target_mask")}


def test_after_an_overfit_the_greedy_spans_of_the_training_rows_are_their_labels_and_parse(
    one_grasp, backbone, tmp_path
):
    """A one-grasp demonstration's reach, grasp and place planning rows: before training no greedy span is its label or
    parses; trained whole on their cross-entropy until each slot's likeliest token is the label's, the spans
    sample_span decodes greedily are the labels and parse, and the metrics read the same, the move's arguments without
    error and the gripper calls matched. Beside the carry row it never saw, the carry phase alone matches none."""
    policy = _family_policy(tmp_path, one_grasp, flow_loss_weight=0.0)
    labeled, rows = _labeled_rows(tmp_path, one_grasp, policy, "train", suites=SUITES[:1])
    first = labeled[0][0].trajectory_id
    by_phase = {
        row["phase"]: row
        for (window, _, _), row in zip(labeled, rows, strict=True)
        if row["span_sampled"] and window.trajectory_id == first
    }
    planning = [by_phase[phase] for phase in ("reach", "grasp", "place")]
    collate = FAMILY.collator(policy)
    before = command_alignment_metrics(policy, planning, collate, batch_size=4)
    assert (before["span_exact_match"], before["span_parse_rate"], before["set_gripper_tool_match"]) == (0.0, 0.0, 0.0)
    batch = collate(planning)
    policy.requires_grad_(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.zero_grad()
        policy(**batch).loss.backward()
        optimizer.step()
        if step % 10 == 9:
            with torch.no_grad():
                conditioning = policy.encode_observation(_without_targets(batch))
            likeliest = conditioning.span_logits.argmax(dim=-1)
            if bool(((likeliest == conditioning.span_ids) | ~conditioning.span_mask).all()):
                break
    blank = collate([{**row, "span_ids": None, "span_sampled": False} for row in planning])
    drawn = policy.sample_span(_without_targets(blank), temperature=1.0, greedy=True).observations
    lengths = drawn["span_lengths"].tolist()
    spans = [drawn["span_ids"][row, :length].tolist() for row, length in enumerate(lengths)]
    assert spans == [row["span_ids"] for row in planning]
    syntax = TOOL_CALL_SYNTAXES[MODEL_TYPE]
    assert all(find_tool_command(policy.adapter.processor, span, syntax) is not None for span in spans)
    after = command_alignment_metrics(policy, planning, collate, batch_size=4)
    assert (after["span_exact_match"], after["span_parse_rate"]) == (1.0, 1.0)
    assert (after["move_by_delta_error_m"], after["set_gripper_tool_match"], after["set_gripper_argument_match"]) == (
        0.0,
        1.0,
        1.0,
    )
    assert math.isclose(after["move_by_delta_cosine"], 1.0) and after["move_by_turn_error_deg"] < 1e-4
    unseen = command_alignment_metrics(policy, [*planning, by_phase["carry"]], collate, batch_size=4)
    assert unseen["span_exact_match"] == 0.75
    assert [unseen[f"span_exact_match_{phase}"] for phase in ("reach", "grasp", "carry", "place")] == [1, 1, 0, 1]


def _gripper_follower(tmp_path, ingested, rows):
    """The family's policy whose expert, over the frozen backbone, learned on ``rows`` to command the gripper as each
    row's phase does, and on a copy of every row under a set_gripper close and under an open to close and open it: on
    one observation, only the command tells the gripper."""
    policy = _family_policy(tmp_path, ingested)
    policy.requires_grad_(False)
    adapter = policy.adapter
    taught = [(row, PHASE_GRIPPER[row["phase"]]) for row in rows]
    for gripper, phase, sign in (("close", "grasp", 1.0), ("open", "place", -1.0)):
        for row in rows:
            command = ToolCommand(subgoal_reasoning(phase, row["instruction"]), "set_gripper", {"gripper": gripper})
            span = render_tool_command_ids(adapter.processor, command, chat_template_kwargs={})
            taught.append(({**row, "span_ids": list(span)}, sign))
    collate = FAMILY.collator(policy)
    taught_rows = [row for row, _ in taught]
    batch = collate(taught_rows)
    batch["actions"][..., -1] = torch.tensor([sign for _, sign in taught])[:, None]
    with torch.no_grad():
        parts = [
            adapter.encode(
                policy.backbone, _without_targets(collate(taught_rows[start : start + 8])), span_logits=False
            )
            for start in range(0, len(taught_rows), 8)
        ]
    conditioning = FlowConditioning(
        **{
            name: torch.cat([getattr(part, name) for part in parts])
            for name in ("features", "feature_mask", "proprio")
        }
    )
    policy.expert.requires_grad_(True)
    optimizer = torch.optim.Adam(policy.expert.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(0)
    velocity = functools.partial(policy.expert, conditioning=conditioning)
    for _ in range(600):
        optimizer.zero_grad()
        flow_matching_loss(velocity, batch["actions"], batch["target_mask"], generator).backward()
        optimizer.step()
    return policy.eval()


def test_the_counterfactual_check_responds_for_a_policy_whose_command_sets_the_gripper_and_not_without_the_span(
    one_grasp, backbone, tmp_path, monkeypatch
):
    """A policy trained where only the command tells the gripper: check_command_following.py, holding the bars to the
    sha256 recorded before it ran, finds each gripper swap followed on every window of its phase where the true command
    never does it, and passes. With the span positions out of the expert's features, every swap's response is its
    true-command rate: nothing follows the command."""
    _, rows = _labeled_rows(
        tmp_path, one_grasp, _family_policy(tmp_path, one_grasp), "validation", stride=3, suites=SUITES[:1]
    )
    policy = _gripper_follower(tmp_path, one_grasp, rows)
    expert = FAMILY.save_expert(policy, tmp_path / "follower", model_name=str(backbone), model_revision=None)
    gripper_swaps = ("close_on_reach", "open_on_grasp", "open_on_carry", "close_on_place")
    bars = {name: {"min_response": 0.9, "max_true_rate": 0.1} for name in gripper_swaps}
    bars["reverse_move_by"] = {"min_response": 0.0, "max_true_rate": 1.0}
    (tmp_path / "bars.json").write_text(json.dumps(bars))
    validation = one_grasp[SUITES[0]][1]["validation"]
    flags = ["--model", str(expert), "--store", str(tmp_path / "store"), "--no-exclude-flagged"]
    flags += ["--manifest", str(validation), "--bars", str(tmp_path / "bars.json"), "--decision-stride", "15"]
    flags += ["--device", "cpu", "--out", str(tmp_path / "check")]
    with pytest.raises(SystemExit, match="not --expect-bars-sha256"):
        FOLLOWING.main([*flags, "--expect-bars-sha256", "0" * 64])
    assert FOLLOWING.main([*flags, "--expect-bars-sha256", file_sha256(tmp_path / "bars.json")]) == 0
    report = json.loads((tmp_path / "check" / "report.json").read_text())
    swaps = report["swaps"]
    for name in gripper_swaps:
        assert swaps[name]["windows"] > 0 and swaps[name]["passed"], swaps[name]
        assert (swaps[name]["response"], swaps[name]["true_rate"]) == (1.0, 0.0), swaps[name]
    store = TrajectoryStore(tmp_path / "store")
    windows = build_split_windows(
        store, {"validation": validation}, policy_class=FAMILY.binding_class, chunk_len=CHUNK
    )
    checked = FAMILY.window_rows(policy, store, windows["validation"], stride=15)
    assert report["windows"] == len(checked) and set(report["alignment"]) >= {"command_ce", "flow_matching"}
    monkeypatch.setattr(CommandConditioningAdapter, "encode", blind_to_spans(CommandConditioningAdapter.encode))
    blind = command_swap_responses(policy, checked, FAMILY.collator(policy), batch_size=8, flow_steps=10)
    assert {name: result["windows"] for name, result in blind.items()} == {
        name: result["windows"] for name, result in swaps.items()
    }
    for name, result in blind.items():
        assert result["response"] == result["true_rate"], (name, result)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
