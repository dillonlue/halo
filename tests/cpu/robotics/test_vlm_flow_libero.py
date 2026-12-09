"""The VLM flow experts bound to native LIBERO, on tiny towers under each release's own config, processor and chat
template: a live observation and a demonstration of one pose condition the expert alike, every forward holds the
worker's batch at the family's token budget, a deterministic decision replays the Euler sampler and decodes through
the bounds, a stochastic decision rescores to ratio 1 through the tensor store and the update rows on the fake LIBERO
server, the fingerprints name the expert, its inputs and its bounds, and collect_rollouts.py runs a saved expert over
the backbone its record names."""

import asyncio
import functools
import json
import math

import numpy as np
import pytest
import torch
from transformers import AutoProcessor

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.libero import LIBERO_CAMERAS
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.checkpoints import read_flow_expert_record
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.vlm_conditioning.adapter import VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT, save_vlm_flow_expert
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import (
    LIBERO_FLOW_PROMPT,
    LIBERO_FLOW_TOKEN_BUDGETS,
    VlmFlowLiberoPolicy,
    build_libero_flow_observations,
    libero_flow_embodiment,
    vlm_flow_libero_fingerprints,
    vlm_flow_numerics,
)
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_update_rows, read_flow_trace
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_workers import FlowModelWorker, build_flow_sampling
from halo.robotics.schema import RobotObservation
from tests.common.flow_expert_backbone import tiny_flow_expert_config
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE
from tests.common.tiny_vlm_backbones import (
    LIBERO_ACTION_BOUNDS,
    LIBERO_STATE_BOUNDS,
    libero_payloads,
    release_processor,
    tiny_vlm_backbone,
    tiny_vlm_flow_policy,
)

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
BUILD = load_script_module("scripts/robocasa/build_cohort.py")
FAMILIES = sorted(VLM_CONDITIONING_FAMILIES)
ZERO = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=4)
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
SIZE = 32
INSTRUCTION = "pick up the alphabet soup and place it in the basket"
# How far a rescored log-density may sit from the recorded one. Pixtral encodes a batch's frames as one sequence, so a
# frame's offset in it, which the other decisions of its batch set, rounds its features; Qwen3.5's tower encodes each
# frame alone.
RESCORE_TOLERANCE = {"mistral3": 1e-5, "qwen3_5": 0.0}


@pytest.fixture(params=FAMILIES)
def model_type(request) -> str:
    return request.param


@pytest.fixture
def store(tmp_path) -> TrajectoryStore:
    return TrajectoryStore(tmp_path / "store")


def _frozen_policy(model_type: str):
    policy = tiny_vlm_flow_policy(model_type).eval()
    policy.backbone.requires_grad_(False)
    return policy


def _binding(policy, store, directory) -> VlmFlowLiberoPolicy:
    """The binding over an expert saved into ``directory``, its fingerprints read from there."""
    save_vlm_flow_expert(policy, directory, backbone_name="tiny", backbone_revision=None)
    fingerprints = vlm_flow_libero_fingerprints(directory, read_flow_expert_record(directory, CONDITIONING_FORMAT))
    return VlmFlowLiberoPolicy(
        "vlm_flow:tiny",
        store.images,
        store.tensors,
        config=policy.config,
        prompt=policy.adapter.prompt,
        fingerprints=fingerprints,
    )


def _worker(policy, seed: int = 0, **batching) -> FlowModelWorker:
    return FlowModelWorker(
        policy,
        functools.partial(build_libero_flow_observations, policy.adapter, device="cpu"),
        latent_shape=(policy.config.chunk_size, policy.config.action_dim),
        describe_numerics=functools.partial(vlm_flow_numerics, policy),
        policy_version=0,
        seed=seed,
        **batching,
    )


def _observation(store, state: dict, seed: int = 0) -> RobotObservation:
    rng = np.random.default_rng(seed)
    frames = tuple(store.images.put(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8), c) for c in LIBERO_CAMERAS)
    return RobotObservation(0, frames, state, INSTRUCTION)


def test_a_live_observation_and_a_demonstration_of_one_pose_condition_the_expert_alike(model_type, store):
    """The LIBERO server sends the eef quaternion and the joints, a LeRobot demonstration the axis-angle lerobot's
    environment computes from that quaternion: a quarter turn about z is ``(0, 0, π/2)``. Through the shared payload
    both give the same 8-D state, prompt and features."""
    policy = _frozen_policy(model_type)
    position, fingers = (-0.21, 0.004, 1.17), (0.039, -0.039)
    live = {
        "robot0_eef_pos": position,
        "robot0_eef_quat": (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
        "robot0_gripper_qpos": fingers,
        "robot0_joint_pos": (0.1,) * 7,
    }
    demonstration = {
        "robot0_eef_pos": position,
        "robot0_eef_axis_angle": (0.0, 0.0, math.pi / 2),
        "robot0_gripper_qpos": fingers,
    }
    rows = libero_payloads(
        store.images,
        [DecisionContext(INSTRUCTION, (_observation(store, state),)) for state in (live, demonstration)],
    )
    torch.testing.assert_close(torch.tensor(rows[0]["state"]), torch.tensor(rows[1]["state"]), atol=1e-6, rtol=0)
    assert rows[1]["state"][5] == pytest.approx(math.pi / 2)
    observations = build_libero_flow_observations(policy.adapter, rows, device="cpu")
    assert torch.equal(observations["input_ids"][0], observations["input_ids"][1])
    with torch.no_grad():
        features = policy.encode_observation(observations).features
    torch.testing.assert_close(features[0], features[1], atol=1e-5, rtol=1e-5)


def test_every_forward_holds_the_worker_s_batch_at_the_token_budget(model_type, store, tmp_path):
    """Three decisions answered by a worker of five rows: every forward of the policy, the encode and each velocity
    call, holds five rows, and every encode the family's token budget, whatever the instructions' lengths."""
    policy = _frozen_policy(model_type)
    contexts = [
        DecisionContext(instruction, (_observation(store, _demonstration_state(seed), seed),))
        for seed, instruction in enumerate(("pick up the bowl", INSTRUCTION, "open the top drawer of the cabinet"))
    ]
    seen = []
    policy.register_forward_pre_hook(
        lambda _m, _a, kwargs: seen.append(
            {name: tuple(kwargs[name].shape) for name in ("input_ids", "noisy_actions") if name in kwargs}
        ),
        with_kwargs=True,
    )
    answers = _worker(policy, max_batch=5).act_batch(
        libero_payloads(store.images, contexts), build_flow_sampling(ZERO)
    )
    assert len(answers) == 3
    budget = LIBERO_FLOW_TOKEN_BUDGETS[model_type]
    assert seen[0] == {"input_ids": (5, budget)}
    assert seen[1:] == [{"noisy_actions": (5, policy.config.chunk_size, policy.config.action_dim)}] * ZERO.num_steps


def _demonstration_state(seed: int) -> dict:
    low, high = np.array(LIBERO_STATE_BOUNDS.q01), np.array(LIBERO_STATE_BOUNDS.q99)
    state = low + (high - low) * np.random.default_rng(seed).random(8)
    return {
        "robot0_eef_pos": tuple(state[:3]),
        "robot0_eef_axis_angle": tuple(state[3:6]),
        "robot0_gripper_qpos": tuple(state[6:]),
    }


def test_a_deterministic_decision_replays_the_euler_sampler_and_decodes_through_the_bounds(
    model_type, store, tmp_path
):
    """The worker's ``zero`` chunk equals a hand-written Euler loop from the noise its seed draws first, decoded through
    the action bounds; the binding records that path and the chunk unclipped, with the expert's fingerprints."""
    policy = _frozen_policy(model_type)
    binding = _binding(policy, store, tmp_path / "expert")
    payloads = libero_payloads(
        store.images, [DecisionContext(INSTRUCTION, (_observation(store, _demonstration_state(1)),))]
    )
    sampling = build_flow_sampling(ZERO)
    answer = _worker(policy, seed=7, max_batch=1).act_batch(payloads, sampling)[0]
    latent = (1, policy.config.chunk_size, policy.config.action_dim)
    x = torch.randn(latent, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        conditioning = policy.encode_observation(
            build_libero_flow_observations(policy.adapter, payloads, device="cpu")
        )
        for step in range(ZERO.num_steps):
            tau = torch.full((1,), 1.0 - step / ZERO.num_steps)
            x = x - policy.velocity(x, tau, conditioning) / ZERO.num_steps
    assert torch.equal(torch.from_numpy(answer["flow_states"][-1]), x[0])
    assert np.array_equal(answer["actions"], policy.decode_actions(x)[0].numpy())
    output = binding.interpret(binding.prepare(_context(store)), answer, policy_version=0, sampling=sampling)
    assert output.trace_kind == "deterministic" and output.fingerprints == binding.fingerprints
    assert np.allclose(np.asarray(output.action_chunk), answer["actions"])
    assert binding.embodiment_adapter == libero_flow_embodiment(LIBERO_FLOW_PROMPT)


def _context(store) -> DecisionContext:
    return DecisionContext(INSTRUCTION, (_observation(store, _demonstration_state(1)),))


def test_a_stochastic_decision_rescores_to_ratio_one_through_the_store_and_update_rows(model_type, store, tmp_path):
    """Two members of one LIBERO episode on the fake server, two rows per forward: the recorded paths, read back through
    the tensor store and the update rows and collated at that batch size beside other decisions than they were sampled
    with, rescore to log-ratio 0 (to the family's tolerance), and every rollout records the worker's numerics."""
    policy = _frozen_policy(model_type)
    binding = _binding(policy, store, tmp_path / "expert")
    worker = _worker(policy, seed=3, max_batch=2)
    episode = LIBERO.episode(seed=2, horizon=4, image_height=SIZE, image_width=SIZE)

    async def collect():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2)) as pool:
            settings = RolloutSettings(sampling=build_flow_sampling(SDE), executed_steps=1)
            try:
                return await collect_rollouts(pool, [episode, episode], binding, worker, settings)
            finally:
                await worker.close()

    numerics = vlm_flow_numerics(policy, batch_size=2)
    for trajectory in asyncio.run(collect()):
        assert trajectory.provenance["inference"] == numerics
        store.write(trajectory)
    members = group_rollouts(store)[0]
    rows = [row for member in members for row in flow_update_rows(member, store.tensors, binding, policy_version=0)]
    assert rows
    collator = FlowUpdateCollator(
        functools.partial(build_libero_flow_observations, policy.adapter, device="cpu"), decisions_per_batch=2
    )
    for start in range(0, len(rows), 2):
        with torch.no_grad():
            evaluation = evaluate_flow_rows(
                policy, collator(rows[start : start + 2]), schedule=SDE, fingerprints=binding.fingerprints
            )
        assert evaluation.log_ratios("behavior").abs().max() <= RESCORE_TOLERANCE[model_type]


def test_the_fingerprints_name_the_expert_the_inputs_and_the_bounds(model_type, tmp_path):
    policy = _frozen_policy(model_type)
    directory = save_vlm_flow_expert(policy, tmp_path / "expert", backbone_name="tiny", backbone_revision=None)
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    base = vlm_flow_libero_fingerprints(directory, record)
    assert vlm_flow_libero_fingerprints(directory, read_flow_expert_record(directory, CONDITIONING_FORMAT)) == base
    moved = {**record, "backbone": {**record["backbone"], "weights_sha256": "0" * 64}}
    assert vlm_flow_libero_fingerprints(directory, moved).checkpoint != base.checkpoint
    rendered = {**record, "rendered_prompt_sha256": "0" * 64}
    assert vlm_flow_libero_fingerprints(directory, rendered).processor != base.processor
    bounds = {**record, "action_bounds": {**record["action_bounds"], "q99": [1.0] * 7}}
    changed = vlm_flow_libero_fingerprints(directory, bounds)
    assert changed.normalization != base.normalization
    assert (changed.checkpoint, changed.processor) == (base.checkpoint, base.processor)
    with torch.no_grad():
        policy.expert.velocity_proj.bias.add_(1.0)
    again = save_vlm_flow_expert(policy, tmp_path / "again", backbone_name="tiny", backbone_revision=None)
    assert (
        vlm_flow_libero_fingerprints(again, read_flow_expert_record(again, CONDITIONING_FORMAT)).checkpoint
        != base.checkpoint
    )


def test_collect_rollouts_runs_a_saved_expert_over_the_backbone_its_record_names(tmp_path, capsys):
    """collect_rollouts.py --policy flow_expert on a frozen LIBERO cohort: the expert loads over the backbone and processor
    its record names, here a local directory, and every decision records a Flow-SDE path with the expert's
    fingerprints through the shared LIBERO embodiment."""
    model_type = "qwen3_5"
    backbone_dir, expert_dir = tmp_path / "backbone", tmp_path / "expert"
    backbone = tiny_vlm_backbone(model_type)
    backbone.save_pretrained(backbone_dir)
    release_processor(model_type).save_pretrained(backbone_dir)
    adapter = VlmConditioningAdapter(
        backbone.config,
        AutoProcessor.from_pretrained(backbone_dir),
        LIBERO_FLOW_PROMPT,
        proprio_bounds=LIBERO_STATE_BOUNDS,
        action_bounds=LIBERO_ACTION_BOUNDS,
        max_length=LIBERO_FLOW_TOKEN_BUDGETS[model_type],
    )
    policy = FlowExpertPolicy(tiny_flow_expert_config(chunk_size=4, action_dim=7), backbone, adapter)
    policy.backbone.requires_grad_(False)
    save_vlm_flow_expert(policy, expert_dir, backbone_name=str(backbone_dir), backbone_revision=None)
    cohort_path, store = tmp_path / "cohort.json", TrajectoryStore(tmp_path / "rollouts")
    with LIBERO_FAKE.running() as url:
        cohort_flags = ["--name", "libero", "--backend", "libero", "--tasks", "pick_up_the_alphabet_soup"]
        cohort_flags += ["--scene-split", "libero_object", "--episodes-per-task", "2", "--first-seed", "0"]
        cohort_flags += ["--image-size", str(SIZE), "--executed-steps", "1", "--sim-endpoints", url]
        BUILD.main([*cohort_flags, "--out", str(cohort_path), "--flow-schedule", "sqrt_tau", "--flow-steps", "4"])
        flags = ["--policy", "flow_expert", "--model", str(expert_dir), "--cohort", str(cohort_path), "--seed", "11"]
        assert COLLECT.main([*flags, "--sim-endpoints", url, "--device", "cpu", "--store", str(store.root)]) == 0
    fingerprints = vlm_flow_libero_fingerprints(expert_dir, read_flow_expert_record(expert_dir, CONDITIONING_FORMAT))
    trajectories = list(store)
    assert len(trajectories) == 2
    for trajectory in trajectories:
        assert trajectory.provenance["embodiment_adapter"] == libero_flow_embodiment(LIBERO_FLOW_PROMPT)
        assert trajectory.provenance["inference"]["batch_size"] == 8
        assert trajectory.decisions
        for decision in trajectory.decisions:
            assert decision.output.trace_kind == "flow_sde" and decision.output.fingerprints == fingerprints
            states = read_flow_trace(decision.output.flow_trace, store.tensors).states
            assert states.shape == (1, SDE.num_steps + 1, 4, 7)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["episodes"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
