"""The key of a rollout decision, and the generators its random draws come from. A generator is seeded from the run's
seed, the decision's key and what it draws, so each decision draws the same values in any batch and arrival order."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from halo.robotics.artifacts import canonical_json

# Bumped whenever a key seeds its generators differently. A rollout records it with its seed.
DECISION_DRAWS_VERSION = 1

# What a generator draws: a flow decision's initial and transition noise, a command span's tokens, or a Gaussian
# policy's action noise. Each stream has a generator of its own, so the number of tokens a span draws shifts no noise.
DrawStream = Literal["flow_noise", "span_tokens", "action_noise"]


@dataclass(frozen=True)
class DecisionKey:
    """One decision of a collection: its episode, which of the rollouts of that episode it belongs to (numbered from 0
    in spec order), and its index within the rollout."""

    episode_id: str
    rollout_index: int
    decision_index: int


def _decision_seed(seed: int, key: DecisionKey, stream: DrawStream) -> int:
    """The leading 63 bits of the sha256 of the version, ``seed``, ``key`` and ``stream``, as a generator seed."""
    named = {
        "version": DECISION_DRAWS_VERSION,
        "seed": seed,
        "episode_id": key.episode_id,
        "rollout_index": key.rollout_index,
        "decision_index": key.decision_index,
        "stream": stream,
    }
    return int.from_bytes(hashlib.sha256(canonical_json(named)).digest()[:8], "big") >> 1


def original_flow_generators(
    seed: int, keys: Sequence[DecisionKey], device: torch.device | str
) -> list[torch.Generator]:
    """Reproduce the flow-decision/1 draws of the original Gemma Spatial run."""
    generators = []
    for key in keys:
        data = canonical_json(["flow-decision/1", seed, key.episode_id, key.rollout_index, key.decision_index])
        value = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
        generators.append(torch.Generator(device=device).manual_seed(value))
    return generators


def build_decision_generators(
    seed: int, keys: Sequence[DecisionKey], stream: DrawStream, device: torch.device | str
) -> list[torch.Generator]:
    """One generator on ``device`` per key, seeded from ``seed``, the key and ``stream`` alone."""
    return [torch.Generator(device=device).manual_seed(_decision_seed(seed, key, stream)) for key in keys]


def require_decision_keys(keys: Sequence[DecisionKey] | None, decisions: int, worker: str) -> Sequence[DecisionKey]:
    """``keys``, which must hold one key per decision. Raises when the caller gave none, since ``worker`` seeds each
    decision's draws from its key, and on a count other than ``decisions``."""
    if keys is None:
        raise ValueError(
            f"{worker} seeds each decision's draws from its DecisionKey, and this batch names none; collect through "
            "run_policy_episode, or pass act_batch one DecisionKey per payload"
        )
    if len(keys) != decisions:
        raise ValueError(f"{worker} answers {decisions} decisions, given {len(keys)} DecisionKeys")
    return keys
