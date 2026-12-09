"""A tiny random SmolVLA policy of the release's architecture for CPU tests: a two-layer SmolVLM vision tower over 4x4
patches pixel-shuffled to four tokens, four text and four expert layers alternating self- and cross-attention,
observation inputs for it, a LIBERO-shaped variant saved as a checkpoint, at the release's dtypes when asked, and a
character tokenizer for its vocabulary."""

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import BatchEncoding, LlamaConfig
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig

from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.model import SmolVLAPolicy

TINY_IMAGE_SIZE = 32
TINY_PROMPT_LENGTH = 6
# Rows of tiny_smolvla_inputs' first instruction past this length are padding.
TINY_FIRST_PROMPT_TOKENS = 4
# The release's fp32 tensors: the projections lerobot builds beside the VLM, and the expert's cross-attention keys and
# values, rebuilt at the VLM's key width.
RELEASE_FP32_PREFIXES = (
    "state_proj.",
    "action_in_proj.",
    "action_out_proj.",
    "action_time_mlp_in.",
    "action_time_mlp_out.",
)


def tiny_smolvla_config(**overrides) -> SmolVLAConfig:
    text = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-5,
        pad_token_id=0,
    )
    vision = SmolVLMVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=TINY_IMAGE_SIZE,
        patch_size=8,
    )
    fields = {
        "text_config": text,
        "vision_config": vision,
        "scale_factor": 2,
        "state_dim": 3,
        "action_dim": 4,
        "max_state_dim": 6,
        "max_action_dim": 6,
        "chunk_size": 5,
        "tokenizer_max_length": 8,
        "state_stats": {"mean": [0.5, -1.0, 2.0], "std": [0.1, 2.0, 0.5]},
        "action_stats": {"mean": [0.1, -0.2, 0.3, -0.4], "std": [0.5, 1.5, 0.25, 1.0]},
    }
    fields.update(overrides)
    return SmolVLAConfig(**fields)


def tiny_smolvla_inputs(config: SmolVLAConfig, batch: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    """Forward observation kwargs for ``batch`` rows; the first instruction is padding past its fourth token."""
    generator = torch.Generator().manual_seed(seed)
    size = config.vision_config.image_size
    attention_mask = torch.ones(batch, TINY_PROMPT_LENGTH, dtype=torch.bool)
    attention_mask[0, TINY_FIRST_PROMPT_TOKENS:] = False
    input_ids = torch.randint(1, config.text_config.vocab_size, attention_mask.shape, generator=generator)
    state = torch.randn(batch, config.state_dim, generator=generator)
    return {
        "pixel_values": torch.rand(batch, len(config.camera_names), 3, size, size, generator=generator) * 2 - 1,
        "image_masks": torch.ones(batch, len(config.camera_names), dtype=torch.bool),
        "input_ids": input_ids * attention_mask,
        "attention_mask": attention_mask,
        "state": F.pad(state, (0, config.max_state_dim - config.state_dim)),
    }


def tiny_noisy_actions(config: SmolVLAConfig, batch: int = 2, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, config.chunk_size, config.max_action_dim, generator=generator)


def tiny_libero_smolvla_config(**overrides) -> SmolVLAConfig:
    """The tiny policy at LIBERO's widths: the 8-D state SmolVLA reads there and the 7-D action, padded to 8, with room
    for 40 instruction tokens, more than the fake LIBERO server's instructions hold."""
    fields = {
        "tokenizer_max_length": 40,
        "state_dim": 8,
        "action_dim": 7,
        "max_state_dim": 8,
        "max_action_dim": 8,
        "state_stats": {"mean": [0.1 * i for i in range(8)], "std": [0.5 + 0.25 * i for i in range(8)]},
        "action_stats": {"mean": [0.05 * i - 0.1 for i in range(7)], "std": [0.2 + 0.1 * i for i in range(7)]},
    }
    return tiny_smolvla_config(**{**fields, **overrides})


def release_dtype(name: str) -> torch.dtype:
    """The dtype the release stores the port's tensor ``name`` in: bf16 but for its fp32 tensors."""
    cross_attention = name.startswith("expert_layers.") and int(name.split(".")[1]) % 2 == 1
    if name.startswith(RELEASE_FP32_PREFIXES) or (cross_attention and (".k_proj." in name or ".v_proj." in name)):
        return torch.float32
    return torch.bfloat16


def save_tiny_libero_smolvla(directory: Path, seed: int = 0, *, release_dtypes: bool = False, **overrides) -> Path:
    """A tiny LIBERO-shaped policy, its config fields ``overrides`` changes, as ``save_pretrained`` writes it, which
    ``load_saved_policy`` reloads, each tensor in fp32 or, under ``release_dtypes``, at the dtype the release stores
    it in."""
    torch.manual_seed(seed)
    policy = SmolVLAPolicy(tiny_libero_smolvla_config(**overrides))
    state = {name: tensor.to(release_dtype(name)) for name, tensor in policy.state_dict().items()}
    policy.save_pretrained(directory, state_dict=state if release_dtypes else None)
    return directory


class CharacterTokenizer:
    """One id per character within the tiny vocabulary (0 pads), truncated to ``max_length`` and right-padded to the
    longest or to ``max_length``, as SmolVLA's processing calls a tokenizer."""

    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size

    def __call__(self, texts, *, max_length, truncation, padding, padding_side, return_tensors):
        assert (truncation, padding_side, return_tensors) == (True, "right", "pt") and padding in (
            "longest",
            "max_length",
        )
        ids = [[ord(c) % (self.vocab_size - 1) + 1 for c in text][:max_length] for text in texts]
        longest = max_length if padding == "max_length" else max(map(len, ids))
        return BatchEncoding(
            {
                "input_ids": torch.tensor([row + [0] * (longest - len(row)) for row in ids]),
                "attention_mask": torch.tensor([[1] * len(row) + [0] * (longest - len(row)) for row in ids]),
            }
        )
