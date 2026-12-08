"""A tiny random SmolVLA policy of the release's architecture for CPU tests: a two-layer SmolVLM vision tower over 4x4
patches pixel-shuffled to four tokens, four text and four expert layers alternating self- and cross-attention, and
observation inputs for it."""

import torch
import torch.nn.functional as F
from transformers import LlamaConfig
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig

from halo.robotics.policies.smolvla.config import SmolVLAConfig

TINY_IMAGE_SIZE = 32
TINY_PROMPT_LENGTH = 6
# Rows of tiny_smolvla_inputs' first instruction past this length are padding.
TINY_FIRST_PROMPT_TOKENS = 4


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
