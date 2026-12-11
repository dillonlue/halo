"""GEM-4's LIBERO releases on native LIBERO: the release read from its meta.json, of any suite and refused on another
data layout; agentview and the wrist frame each turned as LIBERO's datasets turned the render and resized as upstream's
evaluation does; LeRobot's 8-D state in the world frame, its axis-angle from the served quaternion, normalized with the
release's statistics; the 7-D chunk denormalized with the gripper as upstream commands it; each chunk run whole;
collect_rollouts.py picking the binding from the simulator a cohort or split names and refusing what it cannot run."""

import asyncio
import dataclasses
import functools
import json
import math

import numpy as np
import pytest
import torch

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import read_cohort
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_CAMERAS, LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA
from halo.robotics.policies.gem4 import checkpoints as gem4_checkpoints
from halo.robotics.policies.gem4.checkpoints import libero_release_block
from halo.robotics.policies.gem4.libero import Gem4LiberoPolicy
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.native_libero import Gem4NativeLiberoPolicy, build_gem4_libero_batch
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.policies.gem4.provenance import gem4_fingerprints, gem4_numerics
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.normalization import BoundsQ99, normalize
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.smolvla.libero import SmolVLALiberoPolicy
from halo.robotics.rl.gem4_evaluation import Gem4GaussianEvaluator
from halo.robotics.rl.gem4_update_rows import Gem4UpdateCollator, gem4_update_rows
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_gem4_native_libero_policy
from halo.robotics.rollouts.policy_workers import Gem4ModelWorker
from halo.robotics.schema import RobotObservation
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from tests.common.gem4_libero_evaluation import (
    pooled_pixels,
    synthetic_libero_render,
    upstream_eval_pixels,
    upstream_gripper_command,
)
from tests.common.gem4_policy import PROMPT_WORDS, libero_tiny_gem4_config, patch_tiny_release_loads, write_release_dir
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE
from tests.common.tiny_models import word_level_tokenizer

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
BUILD = load_script_module("scripts/robocasa/build_cohort.py")
# takaki99/GEM-4-FT-libero-spatial@f98b2d62 meta.json, the entries a binding reads.
SPATIAL_META = {
    "cfg": {
        "data": {
            "type": "libero_rlds",
            "dataset_name": "libero_spatial_no_noops",
            "unnorm_key": "libero_spatial_no_noops",
            "domain_id": 12,
            "action_chunk_len": 8,
        }
    },
    "norm_stats": {
        "libero_spatial_no_noops": {
            "action": {
                "q01": [-0.7454732114076613, -0.6616071462631226, -0.9375, -0.1071428582072258, -0.20678570866584778]
                + [-0.1842857152223587, 0.0],
                "q99": [0.9375, 0.8758928775787354, 0.9321428537368774, 0.1039285734295845, 0.17678570747375488]
                + [0.14571428298950195, 1.0],
                "mask": [True, True, True, True, True, True, False],
            },
            "proprio": {
                "q01": [-0.2727657300233841, -0.23721413239836692, 0.9160063165426254, 2.77949666261673]
                + [-1.3187511622905732, -0.41989982962608335, 0.001503719249740243, -0.03989770736545324],
                "q99": [0.13529365032911292, 0.3629165390133857, 1.2862326657772063, 3.2829698753356933]
                + [0.9332760351896285, 0.6325724506378171, 0.039933966137468815, -0.001671919699292631],
            },
        }
    },
}
SIZE = 32
# The worker's sampling batch, the update's per-device batch.
BATCH = 4
# Upstream's LIBEROSimRobot and XVLAAdapterPolicy on LIBERO-Object's release, run in upstream's environment by
# tests/gpu/models/gem4_libero_upstream_reference.py --synthetic: states native LIBERO served at five starts (four
# LIBERO-Spatial, one LIBERO-Object), stand-in renders, and a fixed normalized chunk decoded.
UPSTREAM = json.loads((REPO_ROOT / "tests" / "common" / "gem4_libero_upstream_reference.json").read_text())
INSTRUCTION = "pick up the black bowl on the stove and place it on the plate"
# The fake's spatial task and a horizon of two whole chunks and half of a third.
FAKE_TASK = "pick_up_the_black_bowl_on_the_stove"
HORIZON = 20


def _meta(suite: str = "libero_spatial", **data) -> dict:
    meta = json.loads(json.dumps(SPATIAL_META))
    meta["cfg"]["data"].update(dataset_name=f"{suite}_no_noops", unnorm_key=f"{suite}_no_noops")
    meta["cfg"]["data"].update(data)
    meta["norm_stats"] = {f"{suite}_no_noops": meta["norm_stats"]["libero_spatial_no_noops"]}
    return meta


def _quaternion(axis_angle) -> tuple[float, ...]:
    """The xyzw quaternion of an axis-angle vector, the sign whose ``w`` is that of cos(angle / 2)."""
    angle = math.sqrt(sum(v * v for v in axis_angle))
    return (*(v / angle * math.sin(angle / 2) for v in axis_angle), math.cos(angle / 2))


# LIBERO-Object's alphabet soup at init state 0, native step 0, as the wiring check read it: the world-frame eef
# position, the axis-angle of the served quaternion (a turn of about pi about x) and the two fingers.
SERVED_PROPRIO = (-0.15255, -0.00628, 0.24845, 3.14057, -0.00155, -0.0914, 0.03872, -0.03872)


def _state(proprio=SERVED_PROPRIO) -> dict[str, tuple[float, ...]]:
    return {
        "robot0_eef_pos": tuple(proprio[:3]),
        "robot0_eef_quat": _quaternion(proprio[3:6]),
        "robot0_gripper_qpos": tuple(proprio[6:]),
        "robot0_joint_pos": (0.0,) * 7,
    }


@pytest.fixture
def store(tmp_path) -> TrajectoryStore:
    return TrajectoryStore(tmp_path / "store")


@pytest.fixture
def binding(store) -> Gem4NativeLiberoPolicy:
    return Gem4NativeLiberoPolicy("gem4:spatial", store.images, release=LiberoRelease.from_meta(SPATIAL_META))


def _observation(store, state=None, seed: int = 0) -> tuple[RobotObservation, dict[str, np.ndarray]]:
    """An observation whose frames are stored as the LIBERO server stores them (MuJoCo's render, rows flipped), and the
    raw renders, by camera; each camera's frame differs."""
    rng = np.random.default_rng(seed)
    raw = {camera: rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8) for camera in LIBERO_CAMERAS}
    images = tuple(store.images.put(np.ascontiguousarray(raw[camera][::-1]), camera) for camera in LIBERO_CAMERAS)
    return RobotObservation(0, images, _state() if state is None else state, INSTRUCTION), raw


def _prepare(binding, observation):
    return binding.prepare(DecisionContext(observation.instruction, (observation,)))


def test_a_release_of_any_libero_suite_reads_its_row_and_statistics_and_another_layout_is_refused():
    release = LiberoRelease.from_meta(SPATIAL_META)
    stats = SPATIAL_META["norm_stats"]["libero_spatial_no_noops"]
    assert (release.suite, release.domain_id) == ("libero_spatial", 12)
    assert release.action_bounds == BoundsQ99.from_stats_block(stats["action"])
    assert release.proprio_bounds == BoundsQ99.from_stats_block(stats["proprio"])
    for suite in ("libero_object", "libero_goal", "libero_10", "libero_90"):
        assert LiberoRelease.from_meta(_meta(suite)).suite == suite
    refused = [
        _meta(type="libero_rlds_multidomain"),
        _meta(type="oxe_rlds_multidomain"),
        _meta("libero_unknown"),
        _meta(dataset_name="libero_spatial"),
    ]
    for meta in refused:
        with pytest.raises(ValueError, match="one suite's libero_rlds set"):
            LiberoRelease.from_meta(meta)
    for block, width in (("action", 20), ("proprio", 9)):
        meta = _meta()
        stats = meta["norm_stats"]["libero_spatial_no_noops"][block]
        stats.update(q01=[0.0] * width, q99=[1.0] * width, mask=[True] * width)
        with pytest.raises(ValueError, match="7-D action and an 8-D state"):
            LiberoRelease.from_meta(meta)


def _batch(binding, store, observation, release=None):
    payload = _prepare(binding, observation).payload
    release = release or LiberoRelease.from_meta(SPATIAL_META)
    return payload, build_gem4_libero_batch(word_level_tokenizer(PROMPT_WORDS), [payload], 20, release=release)


def test_each_frame_input_reads_its_libero_camera_turned_once_and_resized_as_upstream_evaluates(binding, store):
    """GEM-4's scene input reads agentview and its wrist input the wrist camera, each mirrored from the stored frame
    (MuJoCo's render turned 180 degrees, as LIBERO's datasets hold it) and resized to 224 before SigLIP's transform:
    upstream's evaluation pixels of each camera's own render, and of no other turn."""
    observation, raw = _observation(store)
    payload, batch = _batch(binding, store, observation)
    assert payload["frame_paths"] == [str(store.images.path(observation.image(camera))) for camera in LIBERO_CAMERAS]
    for key, camera, other in (
        ("scene_image", LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA),
        ("wrist_image", LIBERO_WRIST_CAMERA, LIBERO_SCENE_CAMERA),
    ):
        render = raw[camera]
        torch.testing.assert_close(batch[key][0], upstream_eval_pixels(render), rtol=0, atol=1e-6)
        for turned in (render[::-1, ::-1], render[::-1], render[:, ::-1], raw[other]):
            assert (batch[key][0] - upstream_eval_pixels(np.ascontiguousarray(turned))).abs().max() > 0.1


def test_the_state_is_lerobot_s_in_the_world_frame_normalized_with_the_release_statistics(binding, store):
    """The served eef position unshifted (LIBERO's world frame, no RoboCasa base offset), the axis-angle of the served
    quaternion, here a turn of about pi about x and one past pi, and the fingers; the model reads it normalized with
    the release's q01/q99 and clipped."""
    bounds = LiberoRelease.from_meta(SPATIAL_META).proprio_bounds
    for proprio in (SERVED_PROPRIO, (0.1, 0.2, 1.0, 3.3, 0.0, 0.0, 0.03, -0.03)):
        state = _state(proprio)
        payload, batch = _batch(binding, store, _observation(store, state)[0])
        torch.testing.assert_close(torch.tensor(payload["state"]), torch.tensor(proprio), rtol=0, atol=2e-5)
        assert torch.equal(batch["proprio"][0], normalize(torch.tensor(payload["state"]), bounds))
    assert state["robot0_eef_quat"][3] < 0, "the second pose is a turn past pi, a quaternion of negative w"
    _, batch = _batch(binding, store, _observation(store)[0])
    # The floor-level Object pose sits below LIBERO-Spatial's table, so z clips; x reads the served position, which a
    # RoboCasa base offset of -0.6 m would clip to -1.
    x = 2 * (SERVED_PROPRIO[0] - bounds.q01[0]) / (bounds.q99[0] - bounds.q01[0]) - 1
    assert batch["proprio"][0, 2] == -1.0 and float(batch["proprio"][0, 0]) == pytest.approx(x, abs=1e-5) and x > -0.5
    assert batch["domain_id"].tolist() == [12]


def test_an_observation_without_libero_s_state_is_refused_by_name(binding, store):
    observation, _ = _observation(store)
    robocasa_state = {"robot0_base_to_eef_pos": (0.2, 0.0, 0.6), "robot0_base_to_eef_quat": (1.0, 0.0, 0.0, 0.0)}
    for state, named in ((robocasa_state, "robot0_eef_quat"), ({**_state(), "robot0_eef_quat": (1.0, 0.0, 0.0)}, "3")):
        with pytest.raises(ValueError, match=named):
            _prepare(binding, RobotObservation(0, observation.images, state, INSTRUCTION))


def test_the_mean_chunk_denormalizes_with_the_release_statistics_and_commands_the_gripper_as_upstream(binding):
    stats = SPATIAL_META["norm_stats"]["libero_spatial_no_noops"]["action"]
    grippers = [1.3, 1.0, 0.9, 0.51, 0.5, 0.49, 0.0, -0.2]
    raw = {"actions": [[1.0 if i % 2 == 0 else -1.0] * 6 + [g] for i, g in enumerate(grippers)], "log_probs": None}
    output = binding.interpret(None, raw, policy_version=0, sampling={"temperature": 0.0})
    chunk = np.asarray(output.action_chunk)
    assert chunk.shape == (8, LIBERO_ACTION_SPEC.dim) and binding.action_spec is LIBERO_ACTION_SPEC
    q99 = np.asarray(stats["q99"][:6], dtype=np.float32).astype(np.float64)
    q01 = np.asarray(stats["q01"][:6], dtype=np.float32).astype(np.float64)
    np.testing.assert_allclose(chunk[0::2, :6], np.broadcast_to(q99, (4, 6)), rtol=0, atol=1e-7)
    np.testing.assert_allclose(chunk[1::2, :6], np.broadcast_to(q01, (4, 6)), rtol=0, atol=1e-7)
    np.testing.assert_array_equal(chunk[:, 6], upstream_gripper_command(np.asarray(grippers, dtype=np.float32)))
    np.testing.assert_array_equal(chunk[:, 6], [-1, -1, -1, -1, 1, 1, 1, 1])
    assert output.policy_actions is None and output.action_log_probs is None
    sampled = binding.interpret(
        None, {**raw, "log_probs": raw["actions"]}, policy_version=0, sampling={"temperature": 1.0}
    )
    assert sampled.action_chunk == output.action_chunk and sampled.trace_kind == "gaussian"
    assert sampled.policy_actions == tuple(tuple(row) for row in raw["actions"])


def test_the_binding_records_its_release_suite_and_reads_libero_s_cameras(store):
    """An Object release on native LIBERO runs on its own row and statistics, and records the suite it was fine-tuned
    on beside LIBERO's shared conversion, so a run on another suite's scenes reads as the transfer it is."""
    release = LiberoRelease.from_meta(_meta("libero_object", domain_id=11))
    policy = Gem4NativeLiberoPolicy("gem4:object", store.images, release=release)
    assert policy.embodiment_adapter == {
        "adapter": "native_libero",
        "cameras": [["scene_image", LIBERO_SCENE_CAMERA], ["wrist_image", LIBERO_WRIST_CAMERA]],
        "frame_orientation": "mirror",
        "state": ["robot0_eef_pos", "robot0_eef_axis_angle", "robot0_gripper_qpos"],
        "release_suite": "libero_object",
        "domain_id": 11,
        "frame_size": 224,
    }
    assert _batch(policy, store, _observation(store)[0], release)[1]["domain_id"].tolist() == [11]


@pytest.mark.parametrize(
    "case", UPSTREAM["cases"], ids=[f"{c['suite']}-{c['task_id']}-{c['init_state_id']}" for c in UPSTREAM["cases"]]
)
def test_the_binding_feeds_and_decodes_the_release_as_upstream_s_libero_evaluation(store, case):
    """The release's inputs and actions against upstream's evaluation of the same observation: the state to an fp32
    ulp (lerobot's axis-angle rounds in another order than robosuite's), its normalization, the instruction, the domain
    row, each frame input's pixels, and the decoded chunk bit for bit."""
    release = LiberoRelease.from_meta(UPSTREAM["release"])
    binding = Gem4NativeLiberoPolicy("gem4:object", store.images, release=release)
    images = tuple(
        store.images.put(np.ascontiguousarray(synthetic_libero_render(index)[::-1]), camera)
        for index, camera in enumerate(LIBERO_CAMERAS)
    )
    state = {key: tuple(value) for key, value in case["state"].items()}
    payload, batch = _batch(binding, store, RobotObservation(0, images, state, case["instruction"]), release)
    assert payload["instruction"] == case["language"] and batch["domain_id"].tolist() == [case["domain_id"]]
    np.testing.assert_allclose(payload["state"], case["proprio_raw"], rtol=0, atol=3e-7)
    np.testing.assert_allclose(batch["proprio"][0].numpy(), case["proprio"], rtol=0, atol=1e-6)
    for key in ("scene_image", "wrist_image"):
        np.testing.assert_allclose(pooled_pixels(batch[key][0]), case[key], rtol=0, atol=1e-6, err_msg=key)
    output = binding.interpret(
        None, {"actions": UPSTREAM["stub_chunk"]}, policy_version=0, sampling={"temperature": 0}
    )
    assert np.array_equal(np.asarray(output.action_chunk, dtype=np.float32), np.asarray(case["actions"], np.float32))


def test_a_sampled_native_decision_rescores_at_ratio_one_through_the_update_rows(store, tmp_path):
    """At temperature 1 and a fixed exploration std, every sampling forward holds the worker's batch, a decision keeps
    its draw, log-densities and fingerprints, and every rollout the worker's numerics. The decisions' update rows,
    rebuilt from the binding's LIBERO payloads and collated through the worker's builder at its batch, score as drawn:
    log-ratio 0 under the behavior denominator, and a first trainer step at ratio 1."""
    torch.manual_seed(0)
    model, tokenizer = Gem4Policy(libero_tiny_gem4_config()).eval(), word_level_tokenizer(PROMPT_WORDS)
    model.set_action_std(0.2)
    release = LiberoRelease.from_meta(SPATIAL_META)
    build_batch = functools.partial(build_gem4_libero_batch, release=release)
    binding = Gem4NativeLiberoPolicy(
        "gem4:tiny",
        store.images,
        release=release,
        fingerprints=gem4_fingerprints(model, tokenizer, release.action_bounds, release.proprio_bounds),
    )
    worker = Gem4ModelWorker(model, tokenizer, policy_version=0, max_batch=BATCH, build_batch=build_batch)
    rows_seen = []
    model.register_forward_pre_hook(
        lambda _m, _a, kwargs: rows_seen.append(len(kwargs["domain_id"])), with_kwargs=True
    )
    sampling = {"temperature": 1.0, "action_std": 0.2}
    episode = LIBERO.episode(seed=2, horizon=10, image_height=SIZE, image_width=SIZE)

    async def collect():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2)) as pool:
            try:
                settings = RolloutSettings(sampling=sampling, executed_steps=4)
                return await collect_rollouts(pool, [episode, episode], binding, worker, settings)
            finally:
                await worker.close()

    trajectories = asyncio.run(collect())
    assert set(rows_seen) == {BATCH}
    rows = []
    for index, trajectory in enumerate(trajectories):
        assert trajectory.provenance["inference"] == gem4_numerics(model, batch_size=BATCH)
        for decision in trajectory.decisions:
            assert decision.output.trace_kind == "gaussian" and decision.output.fingerprints == binding.fingerprints
        decision_rows = gem4_update_rows(trajectory, binding, policy_version=0)
        for row in decision_rows:
            row["advantages"] = 1.0 if index == 0 else -1.0
        rows += decision_rows
    collator = Gem4UpdateCollator(tokenizer, model.config.prompt_max_len, batch_size=BATCH, build_batch=build_batch)
    for start in range(0, len(rows), BATCH):
        with torch.no_grad():
            evaluation = Gem4GaussianEvaluator().evaluate(
                model, collator(rows[start : start + BATCH]), level="element", with_values=False
            )
        assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros_like(evaluation.log_ratios("behavior")))
    config = ContinuousPolicyConfig(
        output_dir=str(tmp_path / "run"),
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=BATCH,
        max_steps=1,
        logging_steps=1,
        learning_rate=1e-6,
        lr_scheduler_type="constant",
        save_strategy="no",
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    trainer = ContinuousPolicyTrainer(
        model=model,
        args=config,
        train_dataset=Gem4Rows(rows),
        processing_class=tokenizer,
        data_collator=collator,
        parallelism_config=ParallelismConfig(),
        evaluator=Gem4GaussianEvaluator(),
    )
    trainer.train()
    logged = trainer.state.log_history[0]
    assert logged["ratio"] == pytest.approx(1.0, abs=1e-6) and logged["rollout_gap"] == pytest.approx(0.0, abs=1e-6)


def test_a_policy_saved_after_an_update_reloads_on_its_release_s_row_and_statistics(monkeypatch, store, tmp_path):
    """Loading a release gives its config the release's suite, row and statistics, so a policy saved after an update,
    as the trainer's save_pretrained writes it beside its tokenizer, reloads through the native loader: the binding
    and the forward's inputs are the release's, and the updated weights act bit for bit. A saved policy whose config
    carries no release is refused by name before its weights load."""
    patch_tiny_release_loads(monkeypatch, SPATIAL_META)
    policy, worker = load_gem4_native_libero_policy(
        str(write_release_dir(tmp_path / "spatial", SPATIAL_META)), store.images, device="cpu"
    )
    release = LiberoRelease.from_meta(SPATIAL_META)
    assert worker.model.config.libero_release == libero_release_block(release)
    model = worker.model.to(torch.bfloat16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01 * torch.randn(parameter.shape, generator=torch.Generator().manual_seed(3)).bfloat16())
    saved = tmp_path / "round-1"
    model.save_pretrained(saved)
    worker.tokenizer.save_pretrained(saved)
    reloaded, reloaded_worker = load_gem4_native_libero_policy(str(saved), store.images, device="cpu")
    assert (reloaded.action_bounds, reloaded.proprio_bounds) == (release.action_bounds, release.proprio_bounds)
    assert reloaded.embodiment_adapter == policy.embodiment_adapter
    observation, _ = _observation(store)
    payload = _prepare(reloaded, observation).payload
    assert payload == _prepare(policy, observation).payload
    inputs = [
        each.build_batch(each.tokenizer, [payload], each.model.config.prompt_max_len)
        for each in (worker, reloaded_worker)
    ]
    assert inputs[0].keys() == inputs[1].keys()
    assert all(torch.equal(inputs[0][name], inputs[1][name]) for name in inputs[0])
    sampling = {"temperature": 0.0}
    assert reloaded_worker.act_batch([payload], sampling) == worker.act_batch([payload], sampling)
    loads = []
    monkeypatch.setattr(gem4_checkpoints, "load_saved_policy", lambda *a, **k: loads.append(a))
    config = json.loads((saved / "config.json").read_text())
    (saved / "config.json").write_text(json.dumps({**config, "libero_release": None}))
    with pytest.raises(ValueError, match="carries no libero_release"):
        load_gem4_native_libero_policy(str(saved), store.images, device="cpu")
    assert loads == [], "a refused policy loaded its weights"


def _cohort_flags(url, out, *extra):
    flags = ["--name", "gem4-spatial", "--backend", "libero", "--tasks", FAKE_TASK, "--scene-split", "libero_spatial"]
    flags += ["--episodes-per-task", "2", "--first-seed", "0", "--image-size", str(SIZE), "--temperature", "0"]
    flags += ["--horizons", json.dumps({FAKE_TASK: HORIZON}), "--sim-endpoints", url, "--out", str(out)]
    return [*flags, *extra]


@pytest.mark.parametrize("executed_steps", [None, 8])
def test_collect_rollouts_runs_a_release_on_a_libero_cohort_a_whole_chunk_per_decision(
    monkeypatch, tmp_path, capsys, executed_steps
):
    """A LIBERO cohort frozen at temperature 0 routes --policy gem4 to the native binding, which runs each 8-action
    mean chunk whole, as upstream's evaluation pops its buffer, until the horizon cuts the last; every action is LIBERO's
    7-D one, the gripper a command."""
    loads = patch_tiny_release_loads(monkeypatch, SPATIAL_META)
    release = write_release_dir(tmp_path / "release", SPATIAL_META)
    cohort_path, store = tmp_path / "cohort.json", TrajectoryStore(tmp_path / "rollouts")
    extra = () if executed_steps is None else ("--executed-steps", str(executed_steps))
    with LIBERO_FAKE.running("--success-at", "0") as url:
        assert BUILD.main(_cohort_flags(url, cohort_path, *extra)) == 0
        flags = ["--policy", "gem4", "--model", str(release), "--cohort", str(cohort_path), "--device", "cpu"]
        assert COLLECT.main([*flags, "--sim-endpoints", url, "--store", str(store.root)]) == 0
    cohort = read_cohort(cohort_path)
    assert cohort.settings.sampling == {"temperature": 0.0} and cohort.settings.executed_steps == executed_steps
    assert loads and all(load.get("extra_action_dim", 0) == 0 for load in loads)
    trajectories = list(store)
    assert len(trajectories) == 2
    for trajectory in trajectories:
        assert trajectory.action_spec == LIBERO_ACTION_SPEC and trajectory.termination.reason == "horizon"
        assert [decision.executed_steps for decision in trajectory.decisions] == [8, 8, 4]
        assert [decision.step_index for decision in trajectory.decisions] == [0, 8, 16]
        assert trajectory.provenance["embodiment_adapter"]["release_suite"] == "libero_spatial"
        for transition in trajectory.transitions:
            assert len(transition.executed_action) == 7 and transition.executed_action[6] in (-1.0, 1.0)
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["embodiment_adapter"]["adapter"] == "native_libero"


def test_load_refuses_a_directory_that_is_not_a_release_before_weights_load(monkeypatch, store, tmp_path):
    loads = patch_tiny_release_loads(monkeypatch, SPATIAL_META)
    weights_only = tmp_path / "weights-only"
    weights_only.mkdir()
    (weights_only / "model.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="neither a LIBERO release directory"):
        load_gem4_native_libero_policy(str(weights_only), store.images, device="cpu")
    multidomain = write_release_dir(tmp_path / "multidomain", _meta(type="libero_rlds_multidomain"))
    with pytest.raises(ValueError, match="one suite's libero_rlds set"):
        load_gem4_native_libero_policy(str(multidomain), store.images, device="cpu")
    assert loads == [], "a refused release loaded its weights"
    policy, worker = load_gem4_native_libero_policy(
        str(write_release_dir(tmp_path / "spatial", SPATIAL_META)),
        store.images,
        device="cpu",
        action_std=0.2,
        max_batch=3,
    )
    assert type(policy) is Gem4NativeLiberoPolicy and worker.model.config.num_domains == 13
    assert worker.model.holds_action_std(0.2) and worker.max_batch == 3
    release = LiberoRelease.from_meta(SPATIAL_META)
    expected = gem4_fingerprints(worker.model, worker.tokenizer, release.action_bounds, release.proprio_bounds)
    assert policy.fingerprints == expected


def _args(*flags):
    base = ["--model", "unloaded", "--sim-endpoints", "http://127.0.0.1:1", "--store", "s", "--horizon", "4"]
    return COLLECT.parse_args([*base, "--task", FAKE_TASK, *flags])


@pytest.mark.parametrize(
    ("flags", "bound"),
    [
        (("--policy", "gem4", "--scene-split", "libero_spatial"), Gem4NativeLiberoPolicy),
        (("--policy", "gem4", "--scene-split", "libero_object"), Gem4NativeLiberoPolicy),
        (("--policy", "smolvla", "--scene-split", "libero_spatial"), SmolVLALiberoPolicy),
        (("--policy", "gem4", "--scene-split", "target"), Gem4RobotPolicy),
        (("--policy", "gem4", "--scene-split", "target", "--gem4-adapter", "libero"), Gem4LiberoPolicy),
    ],
)
def test_collect_rollouts_binds_the_policy_to_the_simulator_its_split_names(flags, bound):
    args = _args(*flags)
    backend = COLLECT._resolve_backend(args, None)
    assert COLLECT._resolve_policy_class(args, backend) is bound


_NATIVE = ("--policy", "gem4", "--scene-split", "libero_spatial", "--temperature", "0")


@pytest.mark.parametrize(
    ("flags", "match"),
    [
        ((*_NATIVE, "--gem4-adapter", "libero"), "runs natively"),
        ((*_NATIVE, "--gem4-adapter", "robocasa"), "runs natively"),
        (("--policy", "chat", "--scene-split", "libero_spatial"), "no binding to halo-libero"),
        (("--policy", "gem4", "--scene-split", "libero_spatial", "--temperature", "0.5"), "would scale neither"),
        ((*_NATIVE, "--gem4-action-std", "0.2"), "needs --temperature 1"),
        ((*_NATIVE, "--gem4-scene-camera", "robot0_eye_in_hand"), "on LIBERO it reads agentview"),
        ((*_NATIVE, "--gem4-scene-orientation", "none"), "give --gem4-adapter libero"),
        ((*_NATIVE, "--gem4-bounds", "bounds.json"), "drop --gem4-bounds"),
        (
            ("--policy", "gem4", "--scene-split", "target", "--gem4-adapter", "libero", "--gem4-action-std", "0.2"),
            "without --gem4-adapter libero",
        ),
        ((*_NATIVE, "--revision", "f98b2d62"), "drop --revision"),
        ((*_NATIVE, "--model", "unloaded"), "neither a LIBERO release directory"),
    ],
)
def test_collect_rollouts_refuses_what_the_native_binding_cannot_run_before_loading(
    monkeypatch, tmp_path, flags, match
):
    monkeypatch.setattr(COLLECT, "load_gem4_native_libero_policy", pytest.fail)
    monkeypatch.setattr(COLLECT, "load_gem4_policy", pytest.fail)
    release = write_release_dir(tmp_path / "release", SPATIAL_META)
    base = ["--model", str(release), "--sim-endpoints", "http://127.0.0.1:1", "--store", str(tmp_path / "s")]
    with pytest.raises(SystemExit, match=match):
        COLLECT.main([*base, "--task", FAKE_TASK, "--horizon", "4", *flags])


def test_collect_rollouts_refuses_a_libero_cohort_that_does_not_render_the_wrist_camera(tmp_path):
    release = write_release_dir(tmp_path / "release", SPATIAL_META)
    cohort_path = tmp_path / "cohort.json"
    with LIBERO_FAKE.running() as url:
        BUILD.main(_cohort_flags(url, cohort_path))
    cohort = read_cohort(cohort_path)
    args = COLLECT.parse_args(
        ["--policy", "gem4", "--model", str(release), "--cohort", str(cohort_path), "--sim-endpoints", "x"]
        + ["--store", str(tmp_path / "s")]
    )
    policy_class = COLLECT._resolve_policy_class(args, COLLECT._resolve_backend(args, cohort))
    assert policy_class is Gem4NativeLiberoPolicy
    scene_only = [dataclasses.replace(spec, cameras=(LIBERO_SCENE_CAMERA,)) for spec in cohort.episodes]
    with pytest.raises(SystemExit, match=f"do not render {LIBERO_WRIST_CAMERA}"):
        COLLECT._reject_gem4_flags(args, policy_class, scene_only, COLLECT._rollout_settings(args, cohort))
    COLLECT._reject_gem4_flags(args, policy_class, list(cohort.episodes), COLLECT._rollout_settings(args, cohort))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
