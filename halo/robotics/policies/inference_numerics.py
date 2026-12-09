"""The numerics a policy's inference forward computes recorded log-densities at, which a rollout records as its
``inference`` provenance and an update scoring those densities must match: the parameters' dtype, each tower's
attention kernel and the batch shape every forward holds, beside what each policy adds."""

from collections.abc import Mapping
from typing import Any

from transformers import PreTrainedModel


def forward_numerics(model: PreTrainedModel, *, batch_size: int, attention: Mapping[str, str]) -> dict[str, Any]:
    """``model``'s dtype (its first floating parameter's), the attention kernel of each tower ``attention`` names, and
    ``batch_size``, the rows every forward holds."""
    return {
        "dtype": str(model.dtype).removeprefix("torch."),
        "attn_implementation": dict(attention),
        "batch_size": batch_size,
    }
