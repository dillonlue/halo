"""The numerics a policy's inference forward computes recorded log-densities at, which a rollout records as its
``inference`` provenance and an update scoring those densities must match: the parameters' dtype, each tower's
attention kernel and the batch shape every forward holds, beside what each policy adds."""

from collections.abc import Mapping
from typing import Any

import torch
from transformers import PreTrainedModel

from halo.robotics.policies.flow_expert.model import FlowExpertPolicy


def forward_numerics(model: PreTrainedModel, *, batch_size: int, attention: Mapping[str, str]) -> dict[str, Any]:
    """``model``'s dtype (its first floating parameter's), the attention kernel of each tower ``attention`` names, and
    ``batch_size``, the rows every forward holds."""
    return {
        "dtype": str(model.dtype).removeprefix("torch."),
        "attn_implementation": dict(attention),
        "batch_size": batch_size,
    }


def fp32_rounding_numerics() -> dict[str, Any]:
    """The fp32 matmul precision and cuDNN TF32 setting a policy's fp32 path rounds under."""
    return {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def flow_expert_numerics(policy: FlowExpertPolicy, *, batch_size: int, attention: Mapping[str, str]) -> dict[str, Any]:
    """:func:`forward_numerics` of ``policy``'s backbone, the expert's dtype, and the fp32 rounding its fp32 path runs
    under."""
    return {
        **forward_numerics(policy.backbone, batch_size=batch_size, attention=attention),
        "expert_dtype": str(policy.expert.velocity_proj.weight.dtype).removeprefix("torch."),
        **fp32_rounding_numerics(),
    }
