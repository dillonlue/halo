"""Every flow-expert policy builder the shared Flow-SDE contract tests run over: the tiny backbone, and each VLM
conditioning family's tiny towers behind its adapter, each with the observation tensors of three decisions."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import build_libero_flow_observations
from tests.common.flow_expert_backbone import tiny_flow_expert_policy, tiny_observations
from tests.common.tiny_vlm_backbones import libero_rows, tiny_vlm_flow_policy

# Three decisions per batch, a pair of them alike, as the tiny backbone's instructions are.
_TINY_TASKS = {0: [2, 3, 2], 1: [3, 2, 3]}
_LIBERO_INSTRUCTIONS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the bowl",
    "pick up the black bowl on the stove and place it on the plate",
]


@dataclass(frozen=True)
class FlowPolicyCase:
    """``build(**config)`` draws the policy, ``config`` overriding its expert's. ``observations(policy, scratch,
    seed)`` gives three decisions' observation tensors, other decisions under seed 1 than under seed 0, any frames
    stored under ``scratch``. ``backbone_input(policy)`` is a backbone parameter every encode reads."""

    build: Callable[..., FlowExpertPolicy]
    observations: Callable[[FlowExpertPolicy, Path, int], dict[str, torch.Tensor]]
    backbone_input: Callable[[FlowExpertPolicy], nn.Parameter]


def _libero_observations(policy: FlowExpertPolicy, scratch: Path, seed: int) -> dict[str, torch.Tensor]:
    rows = libero_rows(ImageStore(scratch / "images"), _LIBERO_INSTRUCTIONS, seed)
    return build_libero_flow_observations(policy.adapter, rows, device="cpu")


def _vlm_case(model_type: str) -> FlowPolicyCase:
    return FlowPolicyCase(
        build=lambda **config: tiny_vlm_flow_policy(model_type, **config),
        observations=_libero_observations,
        backbone_input=lambda policy: policy.backbone.get_input_embeddings().weight,
    )


FLOW_POLICY_CASES = {
    "tiny": FlowPolicyCase(
        build=lambda **config: tiny_flow_expert_policy(seed=0, **config),
        observations=lambda _policy, _scratch, seed: tiny_observations(_TINY_TASKS[seed], seed=seed),
        backbone_input=lambda policy: policy.backbone.embed_tokens.weight,
    ),
    **{model_type: _vlm_case(model_type) for model_type in VLM_CONDITIONING_FAMILIES},
}
