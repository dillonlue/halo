"""What names a policy's weights and its tokenizer for a fingerprint: every state-dict entry rounded to bf16, so the
dtype a policy loads in does not count, and the tokenizer's state without the padding and truncation each call sets."""

import hashlib
import json
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from halo.runtime.dtensor import full_cpu_tensor


def weights_fingerprint(model: nn.Module) -> str:
    """COLLECTIVE over a sharded entry's mesh, every rank alike. The sha256 over the name, shape and bytes of every
    state-dict entry, in state-dict order, each floating tensor rounded to bf16 first: the dtype a policy loads in is a
    numerics setting, not another checkpoint. A value head's entries are left out: it returns no action."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith("value_head."):
            continue
        data = full_cpu_tensor(tensor)
        data = (data.to(torch.bfloat16) if data.is_floating_point() else data).contiguous()
        digest.update(f"{name}:{data.dtype}:{list(data.shape)}:".encode())
        digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tokenizer_state(tokenizer: PreTrainedTokenizerBase) -> dict[str, Any]:
    """The backend tokenizer's serialized state: vocabulary, merges, added tokens, normalizer and templates."""
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    # Each call sets the padding and truncation it was asked for; neither changes a prompt's ids.
    for transient in ("padding", "truncation"):
        state.pop(transient, None)
    return state
