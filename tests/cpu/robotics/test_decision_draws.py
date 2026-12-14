"""Each rollout decision draws from generators seeded by the run's seed, its episode, its rollout of that episode, its
index and what it draws. Two collections of one cohort under one seed repeat every episode on the fake LIBERO server
in any arrival order and batching. A decision draws the same span and noise alone, padded, or beside other decisions at
any row, also beside a span that runs longer than its own. Another seed draws other noise, and the derivation is
pinned."""

import asyncio

import numpy as np
import pytest

from halo.robotics.artifacts import TrajectoryStore, trajectory_identity
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts import policy_loading
from halo.robotics.rollouts.decision_draws import (
    DECISION_DRAWS_VERSION,
    DecisionKey,
    build_decision_generators,
    original_flow_generators,
)
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_libero_command_flow_expert, load_smolvla_libero_policy
from halo.robotics.rollouts.policy_workers import build_command_flow_sampling, build_flow_sampling
from tests.common.simulator_servers import LIBERO
from tests.common.smolvla_policy import CharacterTokenizer, save_tiny_libero_smolvla
from tests.common.tiny_vlm_backbones import (
    MOVE_TO,
    command_span_ids,
    force_command_span,
    libero_rows,
    save_tiny_command_flow_expert,
)

SIZE = 32
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
TEMPERATURE = 0.7
SEED = 11
EPISODE_SEEDS = (1, 2)
# The tokens an unforced span may draw past the forced span's length, so it runs longer than the forced one.
SPAN_SLACK = 2
# The seed version 1 gives the flow-noise generator of decision 0 of episode-1's first rollout under SEED.
PINNED_FLOW_NOISE_SEED = 1639402140600250329


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("checkpoints")
    return {
        "smolvla": save_tiny_libero_smolvla(root / "smolvla"),
        "command_flow": save_tiny_command_flow_expert(root / "command", "qwen3_5"),
    }


@pytest.fixture(autouse=True)
def character_tokenizer(monkeypatch):
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)


def _load(kind: str, checkpoints: dict, store: TrajectoryStore, *, seed: int = SEED, **batching):
    """The binding and worker of the ``kind`` policy."""
    load = load_smolvla_libero_policy if kind == "smolvla" else load_libero_command_flow_expert
    return load(str(checkpoints[kind]), store.images, store.tensors, device="cpu", seed=seed, **batching)


def _collection_sampling(kind: str, worker) -> dict:
    """The sampling settings a collection of ``kind`` runs under, a command flow expert's spans forced to
    :data:`MOVE_TO` in every row."""
    if kind == "smolvla":
        return build_flow_sampling(SDE)
    span = command_span_ids(worker.model, MOVE_TO)
    force_command_span(worker.model, span, TEMPERATURE)
    return build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=len(span))


def _record_forwards(worker) -> list[tuple[DecisionKey, ...]]:
    """A list that gains, per forward of ``worker``, the keys of the decisions it answered."""
    forwards = []
    act_batch = worker.act_batch

    def recorded(payloads, sampling, keys=None):
        forwards.append(tuple(keys))
        return act_batch(payloads, sampling, keys)

    worker.act_batch = recorded
    return forwards


def _collect(binding, worker, sampling, store: TrajectoryStore, specs) -> list:
    async def run():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2, success_at=0)) as pool:
            try:
                return await collect_rollouts(
                    pool, specs, binding, worker, RolloutSettings(sampling=sampling, executed_steps=1)
                )
            finally:
                await worker.close()

    trajectories = asyncio.run(run())
    for trajectory in trajectories:
        store.write(trajectory)
    return trajectories


@pytest.mark.parametrize("kind", ["smolvla", "command_flow"])
def test_two_collections_in_other_arrival_orders_repeat_every_episode(kind, checkpoints, tmp_path):
    """Two episodes of two rollouts each, collected twice under one seed: once in spec order, gathered into forwards
    of two decisions, and once in reverse order, one decision per forward. The forwards held other decisions, yet
    every rollout repeats its counterpart bit for bit: its spans, paths, actions, frames and record."""
    episodes = [LIBERO.episode(seed=seed, horizon=3, image_height=SIZE, image_width=SIZE) for seed in EPISODE_SEEDS]
    specs = [spec for spec in episodes for _ in range(2)]
    runs = {}
    for name, order, window in (("gathered", specs, 0.05), ("reversed", specs[::-1], 0.0)):
        store = TrajectoryStore(tmp_path / name)
        binding, worker = _load(kind, checkpoints, store, max_batch=2)
        sampling = _collection_sampling(kind, worker)
        worker.batch_window_s = window
        forwards = _record_forwards(worker)
        trajectories = _collect(binding, worker, sampling, store, order)
        assert len(group_rollouts(store)) == len(EPISODE_SEEDS)
        kinds = {decision.output.trace_kind for trajectory in trajectories for decision in trajectory.decisions}
        assert kinds == ({"flow_sde"} if kind == "smolvla" else {"command_flow", "flow_sde"})
        identities = {}
        for trajectory in trajectories:
            draws = dict(trajectory.provenance["draws"])
            rollout_index = draws.pop("rollout_index")
            assert draws == {"version": DECISION_DRAWS_VERSION, "seed": SEED}
            identities[(trajectory.episode.episode_id, rollout_index)] = trajectory_identity(trajectory)
        runs[name] = identities, forwards
    (gathered, gathered_forwards), (reversed_, reversed_forwards) = runs["gathered"], runs["reversed"]
    assert max(len(forward) for forward in gathered_forwards) > 1
    assert {len(forward) for forward in reversed_forwards} == {1}
    assert gathered_forwards[0] != reversed_forwards[0]
    assert sorted(gathered) == sorted(reversed_) == [(f"episode-{seed}", r) for seed in EPISODE_SEEDS for r in (0, 1)]
    assert gathered == reversed_


def _assert_same_answer(answer: dict, other: dict) -> None:
    assert answer.keys() == other.keys()
    for name, value in answer.items():
        assert np.array_equal(value, other[name]) if isinstance(value, np.ndarray) else value == other[name], name


def test_a_flow_decision_draws_alike_alone_or_beside_others_at_any_row(checkpoints, tmp_path):
    """One decision answered alone, its three padding rows repeating it, beside two others at row 2, and first of a
    full forward: its initial noise, every transition, its log-densities and its chunk are the same bits. Another seed
    draws other noise."""
    store = TrajectoryStore(tmp_path / "store")
    _, worker = _load("smolvla", checkpoints, store, max_batch=4)
    sampling = build_flow_sampling(SDE)
    payloads = [
        {**row, "state": [0.1 * row_index] * 8}
        for row_index, row in enumerate(libero_rows(store.images, ["pick up the bowl"] * 4))
    ]
    keys = [DecisionKey(f"episode-{index}", 0, index) for index in range(4)]
    alone = worker.act_batch(payloads[3:], sampling, keys[3:])[0]
    beside = worker.act_batch([payloads[0], payloads[1], payloads[3]], sampling, [keys[0], keys[1], keys[3]])[2]
    first = worker.act_batch([payloads[3], *payloads[:3]], sampling, [keys[3], *keys[:3]])[0]
    _assert_same_answer(alone, beside)
    _assert_same_answer(alone, first)
    _, reseeded = _load("smolvla", checkpoints, store, seed=SEED + 1, max_batch=4)
    other = reseeded.act_batch(payloads[3:], sampling, keys[3:])[0]
    assert not np.array_equal(other["flow_states"][0], alone["flow_states"][0])


def test_a_command_decision_draws_its_span_and_noise_alike_beside_a_longer_span(checkpoints, tmp_path):
    """A planning decision whose span is forced draws the same span, log-probabilities and path alone, its padding row
    repeating it, as beside a decision whose unforced span runs longer, so that forward runs more slots than its span.
    The unforced decision draws the same span alone at row 0 as beside it at row 1."""
    store = TrajectoryStore(tmp_path / "store")
    _, worker = _load("command_flow", checkpoints, store, max_batch=2)
    span = command_span_ids(worker.model, MOVE_TO)
    sampling = build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=len(span) + SPAN_SLACK)
    forced, free = [
        {**row, "feedback": None, "span_ids": None}
        for row in libero_rows(store.images, ["pick up the bowl", "open the drawer"])
    ]
    forced_key, free_key = DecisionKey("episode-forced", 0, 0), DecisionKey("episode-free", 1, 2)

    def answer(payloads, keys, forced_rows):
        with force_command_span(worker.model, span, TEMPERATURE, rows=forced_rows):
            return worker.act_batch(payloads, sampling, keys)

    forced_alone = answer([forced], [forced_key], [0, 1])[0]
    free_alone = answer([free], [free_key], [])[0]
    beside = answer([forced, free], [forced_key, free_key], [0])
    assert forced_alone["span_ids"] == span and forced_alone["command"] is not None
    assert len(beside[1]["span_ids"]) > len(span)
    _assert_same_answer(forced_alone, beside[0])
    _assert_same_answer(free_alone, beside[1])


def test_the_derivation_is_pinned_and_every_part_of_a_key_moves_it():
    """Version 1 seeds a key's generator with the pinned value, and the seed, each field of the key and the stream
    each give another generator."""
    key = DecisionKey("episode-1", 0, 0)
    pinned = build_decision_generators(SEED, [key], "flow_noise", "cpu")[0].initial_seed()
    assert pinned == PINNED_FLOW_NOISE_SEED
    variants = [
        (SEED + 1, key, "flow_noise"),
        (SEED, DecisionKey("episode-2", 0, 0), "flow_noise"),
        (SEED, DecisionKey("episode-1", 1, 0), "flow_noise"),
        (SEED, DecisionKey("episode-1", 0, 1), "flow_noise"),
        (SEED, key, "span_tokens"),
        (SEED, key, "action_noise"),
    ]
    seeds = {build_decision_generators(seed, [k], stream, "cpu")[0].initial_seed() for seed, k, stream in variants}
    assert len(seeds | {pinned}) == len(variants) + 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_original_flow_noise_is_pinned_and_independent_of_batch_order():
    first = DecisionKey("episode-1", 0, 0)
    second = DecisionKey("episode-1", 1, 0)
    for keys, seeds in (
        ([first, second], [16680222001428987349, 5849511489605077061]),
        ([second, first], [5849511489605077061, 16680222001428987349]),
    ):
        assert [g.initial_seed() for g in original_flow_generators(96510, keys, "cpu")] == seeds
    modern = build_decision_generators(96510, [first], "flow_noise", "cpu")[0]
    assert modern.initial_seed() != 16680222001428987349
