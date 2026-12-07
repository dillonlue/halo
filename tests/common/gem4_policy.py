"""A tiny random GEM-4-VLA policy of the release's architecture for CPU tests: four Gemma-4 layers with KV sharing,
per-layer embeddings and both attention kinds, a three-layer SigLIP tower over 2x2 patches, and inputs for it."""

import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from halo.robotics.policies.gem4.config import Gem4Config

TINY_IMAGE_SIZE = 28


def tiny_gem4_config(**overrides) -> Gem4Config:
    text = Gemma4TextConfig(
        vocab_size=128,
        vocab_size_per_layer_input=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=8,
        use_double_wide_mlp=True,
    )
    vision = SiglipVisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        image_size=TINY_IMAGE_SIZE,
        patch_size=14,
        hidden_act="gelu",
    )
    fields = {
        "text_config": text,
        "vision_config": vision,
        "num_domains": 3,
        "action_dim": 3,
        "action_chunk_len": 2,
        "proprio_dim": 4,
        "prompt_max_len": 5,
        "num_soft_prompt_tokens": 2,
        "num_action_queries": 3,
        "head_layer_indices": (1, 4),
        "head_num_heads": 2,
        "bos_token_id": 2,
        "eos_token_id": 1,
        "action_token_start": 100,
        "scene_token_start": 104,
        "proprio_token_id": 110,
        "soft_prompt_token_start": 111,
        "wrist_token_start": 114,
    }
    fields.update(overrides)
    return Gem4Config(**fields)


def tiny_gem4_inputs(config: Gem4Config, domain_ids: tuple[int, ...] = (0, 2), seed: int = 0) -> dict:
    """Forward kwargs for ``len(domain_ids)`` samples; the first prompt is padded after three tokens."""
    generator = torch.Generator().manual_seed(seed)
    batch = len(domain_ids)
    size = config.vision_config.image_size
    prompt_mask = torch.ones(batch, config.prompt_max_len, dtype=torch.long)
    prompt_mask[0, 3:] = 0
    prompt_ids = torch.randint(3, 90, (batch, config.prompt_max_len), generator=generator) * prompt_mask
    return {
        "scene_image": torch.randn(batch, 3, size, size, generator=generator),
        "wrist_image": torch.randn(batch, 3, size, size, generator=generator),
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": prompt_mask,
        "proprio": torch.randn(batch, config.proprio_dim, generator=generator),
        "domain_id": torch.tensor(domain_ids),
    }


def tiny_gem4_actions(config: Gem4Config, batch: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, config.action_chunk_len, config.total_action_dim, generator=generator)
