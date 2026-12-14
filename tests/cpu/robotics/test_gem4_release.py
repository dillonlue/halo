"""Reading upstream's GEM-4-VLA release into the port, on a tiny policy saved in upstream's layout: timm's SigLIP keys,
Gemma's unmerged LoRA factors and upstream's module names. Every tensor lands, LoRA merges to ``W + s B A``, the remapped
tower computes timm's features, and any key either side leaves over raises by name."""

import copy

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.release import (
    build_release_config,
    evenly_spread_layers,
    load_upstream_state,
    merge_lora,
    release_lora_scaling,
    release_norm_bounds,
)
from tests.common.gem4_policy import tiny_gem4_config, tiny_gem4_inputs

VISION = "vision_encoder.backbone.featurizer."
LANGUAGE = "gemma.text_model."
LORA_RANK = 2
LORA_SCALING = 2.0
ADAPTED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
UPSTREAM_NAMES = {
    "scene_projector.": "scene_proj.",
    "wrist_projector.": "wrist_proj.",
    "proprio_projector.": "proprio_proj.",
    "action_decoder.": "action_decoder.",
    "soft_prompts.": "soft_prompt_hub.embedding.",
    "action_queries": "action_query_hub.queries",
    "action_head.": "action_head.model.",
}
PORT_ONLY = ("action_distribution.", "extra_action_decoder.")
# The release's meta.json fields this port reads or checks (takaki99/GEM-4-FT-libero-object@2514a287).
RELEASE_MODEL_CFG = {
    "num_domains": 13,
    "compat_profile": "x_vla_adapter",
    "hidden_dim": 1536,
    "num_blocks": 18,
    "action_head_layer_mode": "even",
    "use_grad_checkpoint": True,
    "use_wrist_bridge": False,
    "wrist_in_llm": True,
    "wrist_view_dropout_p": 0.0,
    "ungated_streams": True,
    "use_proper_residual": True,
    "proper_ffn_mode": "proper_mlp",
    "layer_scale_init": 0.0001,
    "mlp_ratio": 1.0,
    "use_soft_prompt": True,
    "num_soft_prompt_tokens": 32,
    "soft_prompt_in_llm": True,
    "prompt_position": "after_vision",
    "include_proprio_placeholder": True,
    "proprio_in_llm": True,
    "prompt_max_len": 20,
    "prompt_in_task_stream": True,
    "proprio_in_task_stream": True,
    "soft_prompt_as_cross_attn_stream": True,
    "legacy_external_in_self_pool": False,
    "use_baseline_projectors": False,
    "proj_arch": "da_2layer",
    "proj_hidden_dim": 1536,
    "vision_placeholder_mode": "unused_range",
    "freeze_llm_and_aq": False,
    "freeze_action_queries": False,
    "wrap_llm_in_no_grad": False,
    "log_per_domain_loss": False,
    "lora": {"r": 64, "alpha": 128, "target_modules": list(ADAPTED), "dropout": 0.0},
}


def _release_meta(**model_overrides) -> dict:
    return {
        "cfg": {
            "model": {**RELEASE_MODEL_CFG, **model_overrides},
            "vision": {"type": "timm", "model_name": "google/siglip-so400m-patch14-224"},
            "language": {"model_name": "google/gemma-4-E2B"},
            "data": {"unnorm_key": "libero_object_no_noops"},
        },
        "norm_stats": {
            "libero_object_no_noops": {
                "action": {"q01": [-1.0, 0.0], "q99": [1.0, 2.0], "mask": [True, False]},
                "proprio": {"q01": [0.0], "q99": [4.0]},
            }
        },
    }


def _upstream_release(policy: Gem4Policy) -> tuple[dict, dict]:
    """The state dict upstream saves for ``policy``'s weights, each adapted Gemma projection split into a base weight
    and LoRA factors, and the port state that release must load as."""
    generator = torch.Generator().manual_seed(7)
    port = {name: tensor.detach().clone() for name, tensor in policy.state_dict().items()}
    expected = {name: tensor for name, tensor in port.items() if not name.startswith(PORT_ONLY)}
    upstream = {}
    vision = {name.removeprefix("vision_model."): t for name, t in port.items() if name.startswith("vision_model.")}
    upstream[VISION + "patch_embed.proj.weight"] = vision.pop("embeddings.patch_embedding.weight")
    upstream[VISION + "patch_embed.proj.bias"] = vision.pop("embeddings.patch_embedding.bias")
    upstream[VISION + "pos_embed"] = vision.pop("embeddings.position_embedding.weight")[None]
    for i in range(policy.config.vision_config.num_hidden_layers):
        layer, block = f"encoder.layers.{i}.", f"{VISION}blocks.{i}."
        for param in ("weight", "bias"):
            upstream[f"{block}attn.qkv.{param}"] = torch.cat(
                [vision.pop(f"{layer}self_attn.{p}_proj.{param}") for p in "qkv"]
            )
            for timm, hf in (("norm1", "layer_norm1"), ("norm2", "layer_norm2"), ("attn.proj", "self_attn.out_proj")):
                upstream[f"{block}{timm}.{param}"] = vision.pop(f"{layer}{hf}.{param}")
            for fc in ("fc1", "fc2"):
                upstream[f"{block}mlp.{fc}.{param}"] = vision.pop(f"{layer}mlp.{fc}.{param}")
    width = policy.config.vision_config.hidden_size
    upstream[VISION + "attn_pool.latent"] = vision.pop("head.probe")
    for param in ("weight", "bias"):
        packed = vision.pop(f"head.attention.in_proj_{param}")
        upstream[f"{VISION}attn_pool.q.{param}"], upstream[f"{VISION}attn_pool.kv.{param}"] = packed.split(
            [width, 2 * width]
        )
        for timm, hf in (("norm", "post_layernorm"), ("attn_pool.proj", "head.attention.out_proj")):
            upstream[f"{VISION}{timm}.{param}"] = vision.pop(f"{hf}.{param}")
        upstream[f"{VISION}attn_pool.norm.{param}"] = vision.pop(f"head.layernorm.{param}")
        for fc in ("fc1", "fc2"):
            upstream[f"{VISION}attn_pool.mlp.{fc}.{param}"] = vision.pop(f"head.mlp.{fc}.{param}")
    assert not vision, f"the test's own inverse mapping missed {sorted(vision)}"

    for name, tensor in port.items():
        if name.startswith("language_model."):
            rest = name.removeprefix("language_model.")
            module = rest.removesuffix(".weight")
            if rest.endswith(".weight") and module.rsplit(".", 1)[-1] in ADAPTED:
                base = torch.randn(tensor.shape, generator=generator)
                lora_a = torch.randn(LORA_RANK, tensor.shape[1], generator=generator)
                lora_b = torch.randn(tensor.shape[0], LORA_RANK, generator=generator)
                upstream[f"{LANGUAGE}{module}.base_layer.weight"] = base
                upstream[f"{LANGUAGE}{module}.lora_A.default.weight"] = lora_a
                upstream[f"{LANGUAGE}{module}.lora_B.default.weight"] = lora_b
                expected[name] = (base.double() + LORA_SCALING * lora_b.double() @ lora_a.double()).float()
            else:
                upstream[LANGUAGE + rest] = tensor
        elif not name.startswith(("vision_model.", *PORT_ONLY)):
            source = next(prefix for prefix in UPSTREAM_NAMES if name.startswith(prefix))
            upstream[UPSTREAM_NAMES[source] + name.removeprefix(source)] = tensor
    return upstream, expected


def _timm_features(upstream: dict, pixels: torch.Tensor, config: SiglipVisionConfig, blocks: int) -> torch.Tensor:
    """timm's ViT forward through its first ``blocks`` blocks, from timm's own tensors: what upstream's tower hands
    the projectors when ``blocks`` is the depth minus one."""

    def p(name: str) -> torch.Tensor:
        return upstream[VISION + name]

    width, heads = config.hidden_size, config.num_attention_heads
    x = F.conv2d(pixels, p("patch_embed.proj.weight"), p("patch_embed.proj.bias"), stride=config.patch_size)
    x = x.flatten(2).transpose(1, 2) + p("pos_embed")
    batch, tokens = x.shape[:2]
    for i in range(blocks):

        def b(name: str, i: int = i) -> torch.Tensor:
            return p(f"blocks.{i}.{name}")

        h = F.layer_norm(x, (width,), b("norm1.weight"), b("norm1.bias"), eps=1e-6)
        qkv = F.linear(h, b("attn.qkv.weight"), b("attn.qkv.bias"))
        q, k, v = qkv.reshape(batch, tokens, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, tokens, width)
        x = x + F.linear(attended, b("attn.proj.weight"), b("attn.proj.bias"))
        h = F.layer_norm(x, (width,), b("norm2.weight"), b("norm2.bias"), eps=1e-6)
        x = x + F.linear(
            F.gelu(F.linear(h, b("mlp.fc1.weight"), b("mlp.fc1.bias"))), b("mlp.fc2.weight"), b("mlp.fc2.bias")
        )
    return x


@pytest.fixture
def release():
    torch.manual_seed(0)
    source = Gem4Policy(tiny_gem4_config(extra_action_dim=2))
    upstream, expected = _upstream_release(source)
    torch.manual_seed(1)
    target = Gem4Policy(tiny_gem4_config(extra_action_dim=2)).eval()
    return upstream, expected, target


def test_every_release_tensor_lands_with_lora_merged(release):
    upstream, expected, target = release
    port_only = {k: v.clone() for k, v in target.state_dict().items() if k.startswith(PORT_ONLY)}
    assert port_only
    load_upstream_state(target, upstream, LORA_SCALING)
    loaded = target.state_dict()
    merged = [k for k in expected if k.startswith("language_model.") and k.removesuffix(".weight").endswith(ADAPTED)]
    assert len(merged) == 2 * 5 + 2 * 7
    for name, tensor in expected.items():
        if name in merged:
            torch.testing.assert_close(loaded[name], tensor, rtol=1e-6, atol=1e-5, msg=name)
        else:
            assert torch.equal(loaded[name], tensor), name
    for name, tensor in port_only.items():
        assert torch.equal(loaded[name], tensor), name


def test_a_bf16_release_merges_at_the_policys_precision(release):
    upstream, _, target = release
    upstream = {name: tensor.bfloat16() for name, tensor in upstream.items()}
    load_upstream_state(target, upstream, LORA_SCALING)
    module = "layers.0.self_attn.q_proj"
    base, lora_a, lora_b = (
        upstream[f"{LANGUAGE}{module}.{part}.weight"].double()
        for part in ("base_layer", "lora_A.default", "lora_B.default")
    )
    merged = (base + LORA_SCALING * lora_b @ lora_a).float()
    # fp32 summation error, three orders under the 4e-3 a bf16 rounding of the merge would leave.
    torch.testing.assert_close(target.state_dict()[f"language_model.{module}.weight"], merged, rtol=2e-6, atol=2e-6)


def test_the_remapped_tower_computes_timms_features(release):
    upstream, _, target = release
    load_upstream_state(target, upstream, LORA_SCALING)
    inputs = tiny_gem4_inputs(target.config)
    features = []
    handle = target.scene_projector.register_forward_pre_hook(lambda _m, args: features.append(args[0]))
    with torch.no_grad():
        target(**inputs)
    handle.remove()
    vision = target.config.vision_config
    reference = _timm_features(upstream, inputs["scene_image"], vision, blocks=vision.num_hidden_layers - 1)
    torch.testing.assert_close(features[0], reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda up: up.update({LANGUAGE + "layers.0.extra.weight": torch.zeros(1)}), "language_model.layers.0.extra"),
        (lambda up: up.update({"stray_module.weight": torch.zeros(1)}), "stray_module.weight"),
        (lambda up: up.pop("action_head.model.fc2.bias"), "action_head.fc2.bias"),
        (lambda up: up.pop(VISION + "attn_pool.kv.weight"), "attn_pool.kv.weight"),
    ],
    ids=["unknown_port_key", "unclaimed_release_key", "unfilled_port_tensor", "half_a_packed_projection"],
)
def test_a_key_left_over_on_either_side_raises_by_name(release, change, named):
    upstream, _, target = release
    upstream = dict(upstream)
    change(upstream)
    with pytest.raises((RuntimeError, KeyError), match=named):
        load_upstream_state(target, upstream, LORA_SCALING)


def test_a_lora_factor_without_its_pair_raises(release):
    upstream, _, target = release
    upstream = {k: v for k, v in upstream.items() if k != LANGUAGE + "layers.0.mlp.up_proj.lora_B.default.weight"}
    with pytest.raises(KeyError, match="no LoRA pair"):
        load_upstream_state(target, upstream, LORA_SCALING)


def test_a_release_loads_only_at_its_own_domain_count(release):
    upstream, _, target = release
    target.resize_domains(4)
    with pytest.raises(RuntimeError, match="resize_domains"):
        load_upstream_state(target, upstream, LORA_SCALING)


def test_merge_lora_is_the_unmerged_forward_left_unrounded():
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(6, 5, generator=generator, dtype=torch.float64)
    lora_a = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    lora_b = torch.randn(6, 3, generator=generator, dtype=torch.float64)
    x = torch.randn(4, 5, generator=generator, dtype=torch.float64)
    merged = merge_lora(base, lora_a, lora_b, 2.0)
    torch.testing.assert_close(x @ merged.T, x @ base.T + 2.0 * (x @ lora_a.T) @ lora_b.T)
    from_bf16 = merge_lora(base.bfloat16(), lora_a.bfloat16(), lora_b.bfloat16(), 2.0)
    exact = base.bfloat16().float() + 2.0 * lora_b.bfloat16().float() @ lora_a.bfloat16().float()
    assert from_bf16.dtype == torch.float32 and torch.equal(from_bf16, exact)
    with pytest.raises(ValueError, match="do not factor"):
        merge_lora(base, lora_a, lora_b.T, 2.0)


def test_the_release_meta_builds_the_ported_config():
    text = Gemma4TextConfig(hidden_size=1536, num_hidden_layers=35)
    vision = SiglipVisionConfig(hidden_size=1152, image_size=224, patch_size=14)
    config = build_release_config(_release_meta(), text, vision, extra_action_dim=5)
    assert config.head_layer_indices == tuple(range(1, 36, 2)) == evenly_spread_layers(18, 35)
    assert (config.num_domains, config.prompt_max_len, config.num_soft_prompt_tokens) == (13, 20, 32)
    assert (config.layer_scale_init, config.total_action_dim, config.num_image_tokens) == (1e-4, 12, 256)
    assert release_lora_scaling(_release_meta()) == 2.0
    action, proprio = release_norm_bounds(_release_meta())
    assert action.mask == (True, False) and proprio.mask == (True,) and proprio.q99 == (4.0,)
    assert evenly_spread_layers(1, 35) == (35,) and evenly_spread_layers(3, 5) == (1, 3, 5)


@pytest.mark.parametrize(
    "override",
    [{"proj_arch": "da_linear"}, {"wrist_view_dropout_p": 0.1}, {"use_wrist_pool": True}, {"hidden_dim": 2048}],
    ids=["other_projectors", "wrist_dropout", "unknown_field", "other_width"],
)
def test_a_release_of_another_architecture_is_refused(override):
    text = Gemma4TextConfig(hidden_size=1536, num_hidden_layers=35)
    with pytest.raises(ValueError, match="build_release_config"):
        build_release_config(_release_meta(**override), text, SiglipVisionConfig())


def test_a_release_on_another_tower_is_refused():
    meta = copy.deepcopy(_release_meta())
    meta["cfg"]["vision"]["type"] = "hf"
    text = Gemma4TextConfig(hidden_size=1536, num_hidden_layers=35)
    with pytest.raises(ValueError, match="timm"):
        build_release_config(meta, text, SiglipVisionConfig())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
