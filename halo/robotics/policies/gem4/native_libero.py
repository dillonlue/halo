"""GEM-4-VLA's LIBERO releases on native LIBERO, the robot they were fine-tuned on, through LIBERO's shared decision: the
model reads agentview as its scene and the wrist camera, each resized to the release's training frames before SigLIP,
lerobot's 8-D state normalized with the release's statistics, the benchmark's instruction and the release's own domain
row; its 7-D chunk, the mean or a draw from its Gaussian, is denormalized with those statistics and its gripper turned
into LIBERO's command."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA, libero_actions_from_openvla
from halo.robotics.policies.gem4.normalization import denormalize, normalize
from halo.robotics.policies.gem4.processing import LIBERO_FRAME_SIZE, preprocess_frames, tokenize_instructions
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.gem4.robot_policy import gem4_sample_record
from halo.robotics.policies.libero_policy import LiberoPolicyBase, build_libero_embodiment, read_libero_frames
from halo.robotics.policies.policy_base import PreparedDecision
from halo.robotics.schema import PolicyFingerprints, PolicyOutput

# GEM-4's frame inputs and the LIBERO camera each reads.
GEM4_LIBERO_CAMERA_FOR = {"scene_image": LIBERO_SCENE_CAMERA, "wrist_image": LIBERO_WRIST_CAMERA}


def build_gem4_libero_batch(
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[Mapping[str, Any]],
    prompt_max_len: int,
    *,
    release: LiberoRelease,
) -> dict[str, torch.Tensor]:
    """GEM-4's forward inputs, on the CPU in fp32, for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: the frames of the LIBERO camera each frame
    input reads, resized to :data:`LIBERO_FRAME_SIZE` and through SigLIP's transform, the tokenized instruction, the
    8-D state normalized with ``release``'s statistics, and its domain row."""
    input_ids, attention_mask = tokenize_instructions(tokenizer, [row["instruction"] for row in rows], prompt_max_len)
    frames = {
        key: preprocess_frames(torch.from_numpy(read_libero_frames(rows, camera)), frame_size=LIBERO_FRAME_SIZE)
        for key, camera in GEM4_LIBERO_CAMERA_FOR.items()
    }
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    return {
        **frames,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "proprio": normalize(states, release.proprio_bounds),
        "domain_id": torch.full((len(rows),), release.domain_id),
    }


class Gem4NativeLiberoPolicy(LiberoPolicyBase):
    """A LIBERO ``release`` of any suite on native LIBERO, on its own domain row and statistics. A release run on
    another suite's scenes is a transfer test, so ``embodiment_adapter`` records the suite the release was fine-tuned
    on beside LIBERO's shared conversion, the domain row and the frame size; ``fingerprints``, recorded on every
    sampled output, name the weights, processor and statistics it samples with."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        *,
        release: LiberoRelease,
        fingerprints: PolicyFingerprints | None = None,
    ):
        embodiment = build_libero_embodiment(list(GEM4_LIBERO_CAMERA_FOR.items()))
        super().__init__(
            policy_id,
            images,
            embodiment_adapter={
                **embodiment,
                "release_suite": release.suite,
                "domain_id": release.domain_id,
                "frame_size": LIBERO_FRAME_SIZE,
            },
        )
        self.action_bounds = release.action_bounds
        self.proprio_bounds = release.proprio_bounds
        self.fingerprints = fingerprints

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw["actions"]`` is the normalized chunk ``[chunk, 7]``, the mean or a draw from the Gaussian,
        denormalized with the release's statistics, its gripper turned into LIBERO's command, and recorded unclipped;
        the rollout clips what it executes. A draw, which carries ``raw["log_probs"]``, is kept as
        :func:`gem4_sample_record` keeps it, so an update rescores it; the mean chunk keeps nothing more."""
        kept = {} if raw.get("log_probs") is None else gem4_sample_record(raw, self.fingerprints)
        normalized = torch.tensor(raw["actions"], dtype=torch.float32)
        actions = libero_actions_from_openvla(denormalize(normalized, self.action_bounds))
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in actions.double().numpy()),
            sampling=sampling,
            **kept,
        )
