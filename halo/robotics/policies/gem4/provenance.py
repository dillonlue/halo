"""What identifies the GEM-4 policy behind a sampled chunk, so an update rescores it with that policy: sha256
fingerprints of its weights, processor and normalization statistics, and the numerics of the forward that computed
the chunk's log-densities."""

import hashlib
import json
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from halo.robotics.artifacts import canonical_json, sha256_hex
from halo.robotics.policies.gem4.checkpoints import gem4_bounds_blocks
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.normalization import BoundsQ99
from halo.robotics.policies.gem4.processing import CROP_SIZE, PROMPT_TEMPLATE, RESIZE_SHORTER_SIDE
from halo.robotics.policies.inference_numerics import forward_numerics
from halo.robotics.schema import PolicyFingerprints


def _weights_fingerprint(model: nn.Module) -> str:
    """The sha256 over the name, shape and bytes of every state-dict entry a sample depends on, in state-dict order,
    each floating tensor rounded to bf16 first: the dtype a policy loads in is a numerics setting, not another
    checkpoint. The value head reads the action head's states and returns no action, so attaching one changes
    nothing."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith("value_head."):
            continue
        data = tensor.detach().to("cpu")
        data = (data.to(torch.bfloat16) if data.is_floating_point() else data).contiguous()
        digest.update(f"{name}:{data.dtype}:{list(data.shape)}:".encode())
        digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def gem4_fingerprints(
    model: Gem4Policy, tokenizer: PreTrainedTokenizerBase, action_bounds: BoundsQ99, proprio_bounds: BoundsQ99
) -> PolicyFingerprints:
    """The weights as loaded, so another dtype or another growth of the release names another checkpoint; the
    tokenizer with GEM-4's prompt template and frame transform; and the q01/q99 bounds."""
    tokenizer_state = json.loads(tokenizer.backend_tokenizer.to_str())
    # Each call sets the padding and truncation it was asked for; neither changes a prompt GEM-4 builds.
    for transient in ("padding", "truncation"):
        tokenizer_state.pop(transient, None)
    processor = {
        "tokenizer": tokenizer_state,
        "prompt_template": PROMPT_TEMPLATE,
        "prompt_max_len": model.config.prompt_max_len,
        "frames": [RESIZE_SHORTER_SIDE, CROP_SIZE],
    }
    return PolicyFingerprints(
        checkpoint=_weights_fingerprint(model),
        processor=sha256_hex(canonical_json(processor)),
        normalization=sha256_hex(canonical_json(gem4_bounds_blocks(action_bounds, proprio_bounds))),
    )


def gem4_numerics(model: Gem4Policy, *, batch_size: int) -> dict[str, Any]:
    """How a forward of ``model`` computes a chunk's log-densities: the dtype, each tower's attention kernel, the
    batch shape, the action decoders' precision, and the exploration standard deviation of each action dimension. A
    forward at other numerics rounds the mean another way, or scores the sample at another spread."""
    config = model.config
    attention = {"text": config.text_config._attn_implementation, "vision": config.vision_config._attn_implementation}
    return {
        **forward_numerics(model, batch_size=batch_size, attention=attention),
        "fp32_action_decoder": config.fp32_action_decoder,
        "action_std": model.action_distribution.effective_log_std().exp().tolist(),
    }
