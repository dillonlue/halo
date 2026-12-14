"""SmolVLA bound to native LIBERO on a tiny random policy: the turned frames lerobot's LIBERO environment feeds each of
its cameras, the flow worker's fixed shape and its deterministic decisions against lerobot's Euler loop, independent
exploration noise per group member and a seed that reproduces it, a stochastic decision's path through the tensor store
and the update rows back to ratio 1 on the fake LIBERO server at the recorded numerics, and the fingerprints a
rescoring is held to."""

import asyncio
import dataclasses
import functools

import numpy as np
import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.libero import LIBERO_CAMERAS, lerobot_libero_state
from halo.robotics.policies.distributions.flow_sde import transition_moments
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.smolvla.libero import (
    SmolVLALiberoPolicy,
    build_libero_fingerprints,
    build_libero_observations,
    libero_embodiment,
    smolvla_numerics,
)
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.policies.smolvla.processing import pixel_values_from_frames
from halo.robotics.policies.smolvla.release import RELEASE_REPO, load_smolvla_checkpoint
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator, flow_update_rows, read_flow_trace
from halo.robotics.rl.recorded_likelihoods import recorded_numerics
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts.decision_draws import DecisionKey
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_workers import FlowModelWorker, build_flow_sampling, resolve_flow_schedule
from halo.robotics.schema import RobotObservation
from tests.common.robot_episodes import build_decision_keys
from tests.common.simulator_servers import LIBERO
from tests.common.smolvla_policy import CharacterTokenizer, save_tiny_libero_smolvla, tiny_libero_smolvla_config

SIZE = 32
ZERO = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=10)
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
INSTRUCTION = "pick up the milk and place it in the basket"


@pytest.fixture
def smolvla() -> SmolVLAPolicy:
    torch.manual_seed(0)
    return SmolVLAPolicy(tiny_libero_smolvla_config()).eval()


@pytest.fixture
def store(tmp_path) -> TrajectoryStore:
    return TrajectoryStore(tmp_path / "store")


def _checkpoint(tmp_path, weights: bytes = b"tiny weights", config: bytes = b"{}"):
    """A directory holding the two files a fingerprint hashes, ``model.safetensors`` and ``config.json``."""
    directory = tmp_path / f"checkpoint-{weights.hex()[:8]}-{config.hex()[:8]}"
    directory.mkdir(exist_ok=True)
    (directory / "model.safetensors").write_bytes(weights)
    (directory / "config.json").write_bytes(config)
    return directory


def _binding(smolvla, store, tmp_path) -> SmolVLALiberoPolicy:
    config = smolvla.config
    fingerprints = build_libero_fingerprints(config, _checkpoint(tmp_path))
    return SmolVLALiberoPolicy("smolvla:tiny", store.images, store.tensors, config=config, fingerprints=fingerprints)


def _observations(smolvla):
    return functools.partial(build_libero_observations, CharacterTokenizer(), smolvla.config, device="cpu")


def _worker(smolvla, seed: int = 0, **batching) -> FlowModelWorker:
    config = smolvla.config
    return FlowModelWorker(
        smolvla,
        _observations(smolvla),
        latent_shape=(config.chunk_size, config.max_action_dim),
        describe_numerics=functools.partial(smolvla_numerics, smolvla),
        policy_version=0,
        seed=seed,
        **batching,
    )


def _state(seed: int) -> dict[str, tuple[float, ...]]:
    rng = np.random.default_rng(seed)
    quat = rng.normal(size=4)
    quat *= np.sign(quat[3]) / np.linalg.norm(quat)
    return {
        "robot0_eef_pos": tuple(rng.normal(size=3)),
        "robot0_eef_quat": tuple(quat),
        "robot0_gripper_qpos": tuple(rng.normal(size=2)),
        "robot0_joint_pos": tuple(rng.normal(size=7)),
    }


def _observation(store, seed: int) -> tuple[RobotObservation, dict[str, np.ndarray]]:
    """An observation whose frames are stored as Halo stores LIBERO's (MuJoCo's render with its rows flipped), and the
    raw bottom-up renders they came from, by camera."""
    rng = np.random.default_rng(seed)
    raw = {camera: rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8) for camera in LIBERO_CAMERAS}
    images = tuple(store.images.put(np.ascontiguousarray(raw[camera][::-1]), camera) for camera in LIBERO_CAMERAS)
    return RobotObservation(0, images, _state(seed), INSTRUCTION), raw


def _payloads(binding, store, seeds) -> list[dict]:
    return [binding.prepare(DecisionContext(INSTRUCTION, (_observation(store, seed)[0],))).payload for seed in seeds]


def _stacked(answers, key: str) -> torch.Tensor:
    return torch.from_numpy(np.stack([answer[key] for answer in answers]))


def test_frames_reach_the_policy_turned_as_lerobot_turns_libero_s_render(smolvla, store, tmp_path):
    """lerobot's LIBERO environment flips MuJoCo's render in height and width; Halo stores it with its rows flipped.
    Each policy camera reads its own LIBERO camera so turned, and the state its 8-D vector normalized."""
    binding = _binding(smolvla, store, tmp_path)
    observation, raw = _observation(store, seed=3)
    prepared = binding.prepare(DecisionContext(INSTRUCTION, (observation,)))
    built = _observations(smolvla)([prepared.payload])
    for index, camera in enumerate(("agentview", "robot0_eye_in_hand")):
        render = torch.from_numpy(raw[camera]).permute(2, 0, 1)[None].float() / 255
        lerobot = pixel_values_from_frames(torch.flip(render, dims=[2, 3]), SIZE)
        assert torch.equal(built["pixel_values"][:, index], lerobot), camera
        assert not torch.equal(built["pixel_values"][:, index], pixel_values_from_frames(render, SIZE))
    stats = smolvla.config.state_stats
    normalized = (lerobot_libero_state(observation.state) - torch.tensor(stats["mean"])) / (
        torch.tensor(stats["std"]) + 1e-8
    )
    assert torch.equal(built["state"][0], normalized)
    assert binding.embodiment_adapter == libero_embodiment(smolvla.config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"camera_names": ("image", "top")},
        {"state_dim": 3, "state_stats": {"mean": [0.0] * 3, "std": [1.0] * 3}},
        {"action_dim": 4, "action_stats": {"mean": [0.0] * 4, "std": [1.0] * 4}},
    ],
    ids=["camera", "state", "action"],
)
def test_a_policy_that_does_not_read_libero_s_cameras_state_or_action_is_refused(overrides):
    with pytest.raises(ValueError, match="the LIBERO binding maps"):
        libero_embodiment(tiny_libero_smolvla_config(**overrides))


def test_deterministic_decisions_replay_lerobot_s_euler_sampler(smolvla, store, tmp_path):
    """The worker's ``zero`` decisions, from the initial noise each records, are lerobot's ``sample_actions`` loop at
    the same batch, bit for bit, and decode as ``x·std + mean`` over the first 7 dimensions; they carry no density."""
    binding = _binding(smolvla, store, tmp_path)
    payloads = _payloads(binding, store, (0, 1, 2))
    sampling = build_flow_sampling(ZERO)
    answers = _worker(smolvla, max_batch=len(payloads)).act_batch(payloads, sampling, build_decision_keys(3))
    states = _stacked(answers, "flow_states")
    with torch.no_grad():
        conditioning = smolvla.encode_observation(_observations(smolvla)(payloads))
        x, dt = states[:, 0].clone(), -1.0 / ZERO.num_steps
        for step in range(ZERO.num_steps):
            time = torch.tensor(1.0 + step * dt, dtype=torch.float32).expand(len(payloads))
            x = x + dt * smolvla.velocity(x, time, conditioning)
    assert torch.equal(states[:, -1], x)
    stats = smolvla.config.action_stats
    expected = x[..., :7] * torch.tensor(stats["std"]) + torch.tensor(stats["mean"])
    assert torch.equal(_stacked(answers, "actions"), expected)
    prepared = binding.prepare(DecisionContext(INSTRUCTION, (_observation(store, 0)[0],)))
    output = binding.interpret(prepared, answers[0], policy_version=0, sampling=sampling)
    assert output.trace_kind == "deterministic" and output.flow_trace.log_densities is None
    assert output.fingerprints == binding.fingerprints and output.sampling == sampling
    assert torch.equal(read_flow_trace(output.flow_trace, store.tensors).states[0], states[0])
    assert np.array_equal(np.asarray(output.action_chunk), expected[0].double().numpy())


def _transition_noise(smolvla, payloads, states: torch.Tensor) -> torch.Tensor:
    """``[B, K, chunk, width]``: each recorded transition's standardized draw ``(x_(k+1) - mean_k) / std_k``."""
    with torch.no_grad():
        conditioning = smolvla.encode_observation(_observations(smolvla)(payloads))
        draws = []
        for step, (tau, diffusion) in enumerate(zip(SDE.start_times, SDE.diffusion_scales, strict=True)):
            x = states[:, step]
            velocity = smolvla.velocity(x.clone(), torch.full((len(x),), tau), conditioning)
            mean, std = transition_moments(x, velocity, tau, SDE.step_size, diffusion)
            draws.append((states[:, step + 1] - mean) / std)
    return torch.stack(draws, dim=1)


def test_group_members_draw_independent_noise_and_a_seed_reproduces_it(smolvla, store, tmp_path):
    """Four members of one group at their shared start, in one batch: each records its own initial noise and its own
    draw at every transition. The same decisions drawn again, by this worker or a fresh one seeded alike, reproduce
    every path, log-density and action bit for bit, while a later decision, another episode or another seed draws
    other noise."""
    binding = _binding(smolvla, store, tmp_path)
    payloads = _payloads(binding, store, (5,)) * 4
    sampling = build_flow_sampling(SDE)
    members = [DecisionKey("episode-5", member, 0) for member in range(4)]
    worker = _worker(smolvla, seed=7)
    first = worker.act_batch(payloads, sampling, members)
    later = worker.act_batch(payloads, sampling, [DecisionKey("episode-5", member, 1) for member in range(4)])
    again = worker.act_batch(payloads, sampling, members)
    fresh = _worker(smolvla, seed=7).act_batch(payloads, sampling, members)
    for replayed in (again, fresh):
        for key in ("flow_states", "flow_log_densities", "actions"):
            assert torch.equal(_stacked(first, key), _stacked(replayed, key)), key
    states = _stacked(first, "flow_states")
    draws = _transition_noise(smolvla, payloads, states)
    # Every member's initial noise and standardized transition draws, flattened: independent standard normals of 240
    # coordinates sit at a cosine of 0 with an spread of 0.065.
    every = torch.cat([states[:, :1], draws], dim=1).flatten(1)
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(torch.nn.functional.cosine_similarity(every[i], every[j], dim=0)) < 0.3, (i, j)
    other_episode = worker.act_batch(payloads, sampling, [DecisionKey("episode-6", m, 0) for m in range(4)])
    other_seed = _worker(smolvla, seed=8).act_batch(payloads, sampling, members)
    for other in (later, other_episode, other_seed):
        noise = _stacked(other, "flow_states")[:, 0]
        assert not any(torch.equal(noise[row], states[row, 0]) for row in range(4))
    prepared = binding.prepare(DecisionContext(INSTRUCTION, (_observation(store, 5)[0],)))
    records = [binding.interpret(prepared, answer, policy_version=0, sampling=sampling).flow_trace for answer in first]
    assert len({record.states.digest for record in records}) == 4
    assert len({record.log_densities.digest for record in records}) == 4
    for record, answer in zip(records, first, strict=True):
        trace = read_flow_trace(record, store.tensors)
        assert torch.equal(trace.states[0], torch.from_numpy(answer["flow_states"]))
        assert torch.equal(trace.log_densities[0], torch.from_numpy(answer["flow_log_densities"]))


async def _collect_group(smolvla, store, binding, specs, worker):
    async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2)) as pool:
        settings = RolloutSettings(sampling=build_flow_sampling(SDE), executed_steps=1)
        try:
            return await collect_rollouts(pool, specs, binding, worker, settings)
        finally:
            await worker.close()


def test_a_stochastic_decision_rescores_to_ratio_one_through_the_store_and_update_rows(smolvla, store, tmp_path):
    """Two members of one LIBERO episode on the fake server, sampled one decision per forward: each decision's path,
    read back through the tensor store and the update rows, rescores at that shape to the recorded log-densities bit
    for bit. Moved weights move the ratio, and a rescoring with other statistics is refused."""
    binding = _binding(smolvla, store, tmp_path)
    episode = LIBERO.episode(seed=2, horizon=6, image_height=SIZE, image_width=SIZE)
    worker = _worker(smolvla, seed=3, max_batch=1)
    trajectories = asyncio.run(_collect_group(smolvla, store, binding, [episode, episode], worker))
    for trajectory in trajectories:
        store.write(trajectory)
    members = group_rollouts(store)[0]
    assert len(members) == 2 and len({member.initial_state_digest for member in members}) == 1
    collator = FlowUpdateCollator(_observations(smolvla))
    rows = [row for member in members for row in flow_update_rows(member, store.tensors, binding, policy_version=0)]
    assert len(rows) == sum(len(member.decisions) for member in members) == 6
    moved = SmolVLAPolicy(smolvla.config).eval()
    moved.load_state_dict(smolvla.state_dict())
    with torch.no_grad():
        moved.action_out_proj.weight.add_(0.05)
    for row in rows:
        batch = collator([row])
        with torch.no_grad():
            evaluation = evaluate_flow_rows(smolvla, batch, schedule=SDE, fingerprints=binding.fingerprints)
            assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros(1, SDE.num_steps))
            assert torch.equal(evaluation.behavior_log_probs[0, :, 0], row["rollout_log_probs"])
            shifted = evaluate_flow_rows(moved, batch, schedule=SDE, fingerprints=binding.fingerprints)
            assert shifted.log_ratios("behavior").abs().min() > 0
    other_stats = dict(smolvla.config.state_stats, mean=[0.0] * 8)
    other = build_libero_fingerprints(tiny_libero_smolvla_config(state_stats=other_stats), _checkpoint(tmp_path))
    with pytest.raises(ValueError, match="another normalization"):
        evaluate_flow_rows(smolvla, collator(rows[:1]), schedule=SDE, fingerprints=other)


def _forward_inputs(smolvla) -> tuple[list[dict], object]:
    """A list that gains, per forward of ``smolvla``, the batch size and instruction length it received, and the hook
    handle that fills it."""
    seen = []

    def record(_module, _args, kwargs):
        seen.append(
            {
                name: tuple(kwargs[name].shape)
                for name in ("pixel_values", "input_ids", "noisy_actions")
                if kwargs.get(name) is not None
            }
        )

    return seen, smolvla.register_forward_pre_hook(record, with_kwargs=True)


def test_every_forward_holds_max_batch_rows_and_the_instruction_s_fixed_length(smolvla, store, tmp_path):
    """One to four decisions of instructions of different lengths: every encode and velocity call runs on max_batch
    rows, the padding repeating the last decision, and every prefix holds tokenizer_max_length instruction tokens; only
    the real decisions are answered."""
    binding = _binding(smolvla, store, tmp_path)
    worker = _worker(smolvla, max_batch=4)
    seen, handle = _forward_inputs(smolvla)
    length = smolvla.config.tokenizer_max_length
    try:
        for count in (1, 3, 4):
            payloads = [
                {**payload, "instruction": text}
                for payload, text in zip(
                    _payloads(binding, store, range(count)), ("pick", "pick up the milk", "go", "a"), strict=False
                )
            ]
            seen.clear()
            answers = worker.act_batch(payloads, build_flow_sampling(SDE), build_decision_keys(count))
            assert len(answers) == count
            assert seen[0] == {"pixel_values": (4, 2, 3, SIZE, SIZE), "input_ids": (4, length)}
            assert [call["noisy_actions"][0] for call in seen[1:]] == [4] * SDE.num_steps
        built = _observations(smolvla)(payloads[:2])
        assert built["input_ids"].shape == (2, length) and built["attention_mask"].sum(dim=1).tolist() == [5, 17]
        with pytest.raises(ValueError, match="at most max_batch=4"):
            worker.act_batch(payloads + payloads[:1], build_flow_sampling(SDE), build_decision_keys(count + 1))
    finally:
        handle.remove()


def test_a_prefix_padded_to_the_fixed_length_conditions_as_the_shortest_padding(smolvla, store, tmp_path):
    """Padding the instruction to tokenizer_max_length masks the padding out of every attention, so a velocity under
    either prefix agrees to float rounding."""
    binding = _binding(smolvla, store, tmp_path)
    payloads = [
        {**payload, "instruction": text}
        for payload, text in zip(_payloads(binding, store, (0, 1)), ("pick it up", "go"), strict=False)
    ]
    fixed = _observations(smolvla)(payloads)
    # Right padding: the longest-padded prefix is the fixed one cut after its longest instruction, 10 characters and the
    # newline.
    longest = {**fixed, "input_ids": fixed["input_ids"][:, :11], "attention_mask": fixed["attention_mask"][:, :11]}
    assert fixed["input_ids"].shape[1] == smolvla.config.tokenizer_max_length
    assert not fixed["attention_mask"][:, 11:].any()
    noisy = torch.randn(
        2, smolvla.config.chunk_size, smolvla.config.max_action_dim, generator=torch.Generator().manual_seed(3)
    )
    with torch.no_grad():
        velocities = [
            smolvla.velocity(noisy, torch.full((2,), 0.6), smolvla.encode_observation(inputs))
            for inputs in (longest, fixed)
        ]
    assert torch.allclose(velocities[0], velocities[1], atol=1e-5, rtol=0)


def test_rollouts_record_the_worker_s_numerics_and_rescore_at_them_to_ratio_one_in_any_order(smolvla, store, tmp_path):
    """Three members of one episode sampled four rows per forward on the fake server: every rollout records the worker's
    numerics as its inference provenance, and the recorded transitions, collated at that batch size in three orders,
    rescore to log-ratio exactly 0."""
    binding = _binding(smolvla, store, tmp_path)
    episode = LIBERO.episode(seed=1, horizon=6, image_height=SIZE, image_width=SIZE)
    worker = _worker(smolvla, seed=4, max_batch=4)
    trajectories = asyncio.run(_collect_group(smolvla, store, binding, [episode] * 3, worker))
    numerics = smolvla_numerics(smolvla, batch_size=4)
    assert set(numerics) == {
        "dtype",
        "attn_implementation",
        "batch_size",
        "instruction_length",
        "parameter_dtypes",
        "float32_matmul_precision",
        "cudnn_allow_tf32",
    }
    assert (numerics["batch_size"], numerics["dtype"], numerics["attn_implementation"]) == (
        4,
        "float32",
        {"vision": "sdpa"},
    )
    assert numerics["instruction_length"] == smolvla.config.tokenizer_max_length
    assert numerics["parameter_dtypes"] == {"float32": sum(p.numel() for p in smolvla.parameters())}
    for trajectory in trajectories:
        assert trajectory.provenance["inference"] == numerics
        store.write(trajectory)
    assert recorded_numerics(store) == numerics
    rows = [row for t in store for row in flow_update_rows(t, store.tensors, binding, policy_version=0)]
    collator = FlowUpdateCollator(_observations(smolvla), decisions_per_batch=numerics["batch_size"])
    for order in range(3):
        shuffled = [rows[i] for i in torch.randperm(len(rows), generator=torch.Generator().manual_seed(order))]
        for start in range(0, len(shuffled), 4):
            with torch.no_grad():
                evaluation = evaluate_flow_rows(
                    smolvla, collator(shuffled[start : start + 4]), schedule=SDE, fingerprints=binding.fingerprints
                )
            assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros_like(evaluation.log_ratios("behavior")))


def test_a_checkpoint_loads_by_its_name_and_other_names_are_refused(tmp_path):
    checkpoint = save_tiny_libero_smolvla(tmp_path / "saved")
    policy, loaded = load_smolvla_checkpoint(str(checkpoint))
    assert loaded == checkpoint and policy.config.action_dim == 7
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="holds neither"):
        load_smolvla_checkpoint(str(empty))
    with pytest.raises(ValueError, match="which a revision cannot name"):
        load_smolvla_checkpoint(str(checkpoint), revision="main")
    with pytest.raises(ValueError, match="revision main may hold others"):
        load_smolvla_checkpoint(RELEASE_REPO, revision="main")
    with pytest.raises(ValueError, match="neither the release's Hub id"):
        load_smolvla_checkpoint("lerobot/smolvla_base")


def test_fingerprints_name_the_weights_the_inputs_and_the_statistics(tmp_path):
    """Each fingerprint moves with what it names and nothing else: the weights or the config file, the processing and
    the embodiment (the policy's cameras in their order), the statistics."""
    config, checkpoint = tiny_libero_smolvla_config(), _checkpoint(tmp_path)
    base = build_libero_fingerprints(config, checkpoint)
    assert base == build_libero_fingerprints(tiny_libero_smolvla_config(), _checkpoint(tmp_path))
    stats = {"mean": [0.0] * 7, "std": [1.0] * 7}
    changed = [
        ("checkpoint", build_libero_fingerprints(config, _checkpoint(tmp_path, weights=b"other weights"))),
        ("checkpoint", build_libero_fingerprints(config, _checkpoint(tmp_path, config=b'{"num_steps": 4}'))),
        ("processor", build_libero_fingerprints(tiny_libero_smolvla_config(tokenizer_max_length=9), checkpoint)),
        (
            "processor",
            build_libero_fingerprints(tiny_libero_smolvla_config(camera_names=("image2", "image")), checkpoint),
        ),
        ("normalization", build_libero_fingerprints(tiny_libero_smolvla_config(action_stats=stats), checkpoint)),
    ]
    for name, fingerprints in changed:
        differing = [
            field.name
            for field in dataclasses.fields(base)
            if getattr(base, field.name) != getattr(fingerprints, field.name)
        ]
        assert differing == [name]


def test_flow_sampling_names_a_schedule_and_nothing_else():
    assert resolve_flow_schedule(build_flow_sampling(SDE)) == SDE
    for sampling in ({"temperature": 0.0}, {**build_flow_sampling(ZERO), "temperature": 1.0}, {}):
        with pytest.raises(ValueError, match="Flow-SDE schedule alone"):
            resolve_flow_schedule(sampling)
    for fields in ({"kind": "zero", "scale": 0.0}, {**ZERO.to_json_dict(), "eta": 1.0}, "zero"):
        with pytest.raises(ValueError, match="is given by"):
            resolve_flow_schedule({"flow_schedule": fields})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
