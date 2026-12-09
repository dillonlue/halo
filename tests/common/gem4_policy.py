"""A tiny random GEM-4-VLA policy of the release's architecture for CPU tests: four Gemma-4 layers with KV sharing,
per-layer embeddings and both attention kinds, a three-layer SigLIP tower over 2x2 patches, and inputs for it; and the
same backbone behind a tiny flow expert, on a tiny LIBERO release's row and statistics."""

import json
from pathlib import Path

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.gem4 import checkpoints as gem4_checkpoints
from halo.robotics.policies.gem4 import flow_libero
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.flow_expert import Gem4ConditioningAdapter, build_gem4_flow_policy
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.processing import CROP_SIZE
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.gem4.robocasa import PANDA_OMRON_EXTRA_ACTION_DIM, ROBOCASA_NUM_DOMAINS
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.rollouts import policy_loading
from tests.common.flow_expert_backbone import tiny_flow_expert_config
from tests.common.tiny_models import word_level_tokenizer

TINY_IMAGE_SIZE = 28
# The words of GEM-4's prompt template, so a tiny tokenizer gives them ids of their own.
PROMPT_WORDS = ("what", "action", "should", "the", "robot", "take", "to")
# A tiny LIBERO release on LIBERO-Object's row, and a flow expert's own bounds over its demonstrations, all
# asymmetric, so a skipped normalization or a swapped bound moves a value.
TINY_LIBERO_RELEASE = LiberoRelease(
    suite="libero_object",
    domain_id=11,
    action_bounds=BoundsQ99(
        q01=(-0.5, -0.9, -0.9, -0.07, -0.12, -0.16, 0.0),
        q99=(0.8, 0.8, 0.9, 0.08, 0.15, 0.09, 1.0),
        mask=(True,) * 6 + (False,),
    ),
    proprio_bounds=BoundsQ99(
        q01=(-0.15, -0.26, 0.01, 2.75, -1.4, -0.69, 0.008, -0.04),
        q99=(0.09, 0.29, 0.34, 3.26, 0.32, 0.4, 0.04, -0.009),
        mask=(True,) * 8,
    ),
)
TINY_FLOW_PROPRIO_BOUNDS = BoundsQ99(
    q01=(-0.3, -0.3, 0.0, 2.5, -1.5, -0.7, 0.0, -0.045),
    q99=(0.2, 0.4, 1.3, 3.4, 1.0, 0.7, 0.045, 0.0),
    mask=(True,) * 8,
)
TINY_FLOW_ACTION_BOUNDS = BoundsQ99(
    q01=(-0.9, -0.7, -0.95, -0.1, -0.2, -0.3, -1.0), q99=(0.95, 0.85, 0.9, 0.15, 0.25, 0.2, 1.0), mask=(True,) * 7
)
# The tiny Gemma's second hidden state: below the last head layer (4), so the head's reads differ from the adapter's.
TINY_GEM4_FEATURE_LAYER = 2

# The entries of the tiny release's meta.json a LIBERO binding reads.
TINY_LIBERO_RELEASE_META = {
    "cfg": {
        "data": {"type": "libero_rlds", "dataset_name": "libero_object_no_noops", "unnorm_key": "s", "domain_id": 11}
    },
    "norm_stats": {
        "s": {
            "action": {
                name: list(getattr(TINY_LIBERO_RELEASE.action_bounds, name)) for name in ("q01", "q99", "mask")
            },
            "proprio": {name: list(getattr(TINY_LIBERO_RELEASE.proprio_bounds, name)) for name in ("q01", "q99")},
        }
    },
}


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
        "input_ids": prompt_ids,
        "attention_mask": prompt_mask,
        "proprio": torch.randn(batch, config.proprio_dim, generator=generator),
        "domain_id": torch.tensor(domain_ids),
    }


def tiny_gem4_actions(config: Gem4Config, batch: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, config.action_chunk_len, config.total_action_dim, generator=generator)


def _crop_vision_config() -> SiglipVisionConfig:
    """A tiny SigLIP tower reading the 224-pixel crop in four patches."""
    return SiglipVisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        image_size=CROP_SIZE,
        patch_size=CROP_SIZE // 2,
        hidden_act="gelu",
    )


def robocasa_tiny_gem4_config() -> Gem4Config:
    """The tiny policy at RoboCasa's shapes: a 224-pixel frame in four patches, 12-D actions, 8-D proprio, RoboCasa's
    domain rows and the release's prompt length, which cuts a longer instruction."""
    return tiny_gem4_config(
        vision_config=_crop_vision_config(),
        num_domains=ROBOCASA_NUM_DOMAINS,
        action_dim=7,
        extra_action_dim=PANDA_OMRON_EXTRA_ACTION_DIM,
        proprio_dim=8,
        action_chunk_len=4,
        prompt_max_len=Gem4Config.prompt_max_len,
    )


def libero_tiny_gem4_config() -> Gem4Config:
    """The tiny policy at the LIBERO-Object release's shapes, as released: 13 domain rows, an 8-step chunk of 7-D
    actions with no extra decoder, 8-D proprio, a 224-pixel frame and the release's prompt length."""
    return tiny_gem4_config(
        vision_config=_crop_vision_config(),
        num_domains=13,
        action_dim=7,
        proprio_dim=8,
        action_chunk_len=8,
        prompt_max_len=Gem4Config.prompt_max_len,
    )


def build_tiny_robocasa_gem4(path: Path, seed: int = 0) -> Path:
    """Save a seeded tiny RoboCasa GEM-4 checkpoint at ``path`` with a word-level tokenizer over the prompt template,
    the tokenizer a fine-tuned checkpoint carries in place of Gemma-4's."""
    torch.manual_seed(seed)
    Gem4Policy(robocasa_tiny_gem4_config()).save_pretrained(path)
    word_level_tokenizer(PROMPT_WORDS).save_pretrained(path)
    return Path(path)


def write_release_dir(path: Path, meta: dict) -> Path:
    """A release directory at ``path``: ``meta`` as its meta.json beside an empty model.pt."""
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps(meta))
    (path / "model.pt").write_bytes(b"")
    return path


def patch_tiny_release_loads(monkeypatch: pytest.MonkeyPatch, meta: dict) -> list[dict]:
    """Makes every load of a release's weights through policy_loading, the native-LIBERO loader's included, a seeded
    tiny model of the LIBERO release's shapes, with ``meta`` and a word-level tokenizer over the prompt template;
    returns the list of each load's keyword arguments."""
    calls = []

    def load_release(_path, **kwargs):
        calls.append(kwargs)
        torch.manual_seed(0)
        return Gem4Policy(libero_tiny_gem4_config()).eval(), meta

    monkeypatch.setattr(policy_loading, "load_release", load_release)
    monkeypatch.setattr(gem4_checkpoints, "load_release", load_release)
    monkeypatch.setattr(
        policy_loading, "load_gem4_tokenizer", lambda *_args, **_kwargs: word_level_tokenizer(PROMPT_WORDS)
    )
    return calls


def patch_tiny_flow_release_loads(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Every release load of the gem4 family: the seeded tiny release at the dtype and attention it asks for, and a
    word-level tokenizer over the prompt template; returns each load's keyword arguments."""
    loads = []

    def load_release(_path, **kwargs):
        loads.append(kwargs)
        torch.manual_seed(0)
        model = Gem4Policy._from_config(libero_tiny_gem4_config(), attn_implementation=kwargs["attn_implementation"])
        return model.to(kwargs["dtype"]).eval(), TINY_LIBERO_RELEASE_META

    monkeypatch.setattr(gem4_checkpoints, "load_release", load_release)
    monkeypatch.setattr(flow_libero, "load_gem4_tokenizer", lambda *_a, **_k: word_level_tokenizer(PROMPT_WORDS))
    return loads


def tiny_gem4_flow_adapter(backbone: Gem4Policy, *, action_head_features: bool = False) -> Gem4ConditioningAdapter:
    """The tiny release's adapter over ``backbone`` at :data:`TINY_GEM4_FEATURE_LAYER`, with a word-level tokenizer
    over the prompt template."""
    return Gem4ConditioningAdapter(
        backbone.config,
        word_level_tokenizer(PROMPT_WORDS),
        TINY_LIBERO_RELEASE,
        feature_layer=TINY_GEM4_FEATURE_LAYER,
        action_head_features=action_head_features,
        proprio_bounds=TINY_FLOW_PROPRIO_BOUNDS,
        action_bounds=TINY_FLOW_ACTION_BOUNDS,
    )


def tiny_gem4_flow_policy(seed: int = 0, *, action_head_features: bool = False, **expert) -> FlowExpertPolicy:
    """The tiny LIBERO-shaped GEM-4 behind a tiny expert over its 8x7 chunk, both drawn from ``seed``, in eval mode."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        backbone = Gem4Policy(libero_tiny_gem4_config())
        adapter = tiny_gem4_flow_adapter(backbone, action_head_features=action_head_features)
        config = tiny_flow_expert_config(**{"chunk_size": 8, "action_dim": 7, **expert})
        return build_gem4_flow_policy(backbone, adapter, config).eval()
