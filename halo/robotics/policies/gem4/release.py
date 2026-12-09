"""The upstream GEM-4-VLA release read into the port: its pinned sources, the config its ``meta.json`` implies, what a
LIBERO release's ``meta.json`` fixes for running it as trained, and its ``model.pt`` mapped key by key with the LoRA
adapters merged, every tensor on both sides accounted for. A policy saved from it reloads at the same precision."""

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_BACKEND
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.libero_policy import LIBERO_POLICY_STATE_DIM
from halo.robotics.policies.normalization import BoundsQ99

RELEASE_REPO = "takaki99/GEM-4-FT-libero-object"
RELEASE_REVISION = "2514a287c0d46bef65b86c6b3559294b7bdde310"
GEMMA_REPO = "google/gemma-4-E2B"
GEMMA_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
SIGLIP_REPO = "google/siglip-so400m-patch14-224"
SIGLIP_REVISION = "d04cf29fca7b6374f74d8bea1969314492266b5e"
# The release's domain row for LIBERO-Object.
LIBERO_OBJECT_DOMAIN_ID = 11
# Upstream's loader of one LIBERO suite's RLDS set (``<suite>_no_noops``): agentview as the scene and the wrist camera,
# the 8-D state of LEROBOT_LIBERO_STATE_LAYOUT and LIBERO's 7-D action, its gripper 1 open and 0 closed.
_LIBERO_DATA_TYPE = "libero_rlds"
_LIBERO_DATASET_SUFFIX = "_no_noops"

# The upstream ``VLAPolicyConfig`` values of the one architecture this port implements; any other is another model.
_PORTED_ARCHITECTURE = {
    "compat_profile": "x_vla_adapter",
    "action_head_layer_mode": "even",
    "use_wrist_bridge": False,
    "wrist_in_llm": True,
    "ungated_streams": True,
    "use_proper_residual": True,
    "proper_ffn_mode": "proper_mlp",
    "mlp_ratio": 1.0,
    "use_soft_prompt": True,
    "soft_prompt_in_llm": True,
    "prompt_position": "after_vision",
    "include_proprio_placeholder": True,
    "proprio_in_llm": True,
    "prompt_in_task_stream": True,
    "proprio_in_task_stream": True,
    "soft_prompt_as_cross_attn_stream": True,
    "legacy_external_in_self_pool": False,
    "use_baseline_projectors": False,
    "proj_arch": "da_2layer",
    "vision_placeholder_mode": "unused_range",
    "wrist_view_dropout_p": 0.0,
    "freeze_llm_and_aq": False,
    "freeze_action_queries": False,
    "wrap_llm_in_no_grad": False,
}
# Fields that size the port, read into its config, and upstream knobs that change only how upstream trained.
_SIZING_FIELDS = frozenset(
    {"num_domains", "hidden_dim", "proj_hidden_dim", "num_blocks", "num_soft_prompt_tokens", "prompt_max_len"}
    | {"layer_scale_init"}
)
_TRAINING_ONLY_FIELDS = frozenset({"use_grad_checkpoint", "log_per_domain_loss", "lora"})
# Port parameters no release holds: they keep their initialization.
_PORT_ONLY_PREFIXES = ("action_distribution.", "extra_action_decoder.")

_VISION_SOURCE = "vision_encoder.backbone.featurizer."
_LANGUAGE_SOURCE = "gemma.text_model."
_LORA_BASE = ".base_layer.weight"
_LORA_A = ".lora_A.default.weight"
_LORA_B = ".lora_B.default.weight"
# timm's SigLIP module names to transformers' SiglipVisionModel names: per block, then at the model's root.
_VISION_BLOCK_RENAMES = {
    "norm1": "layer_norm1",
    "norm2": "layer_norm2",
    "attn.proj": "self_attn.out_proj",
    "mlp.fc1": "mlp.fc1",
    "mlp.fc2": "mlp.fc2",
}
_VISION_ROOT_RENAMES = {
    "patch_embed.proj": "embeddings.patch_embedding",
    "norm": "post_layernorm",
    "attn_pool.proj": "head.attention.out_proj",
    "attn_pool.norm": "head.layernorm",
    "attn_pool.mlp.fc1": "head.mlp.fc1",
    "attn_pool.mlp.fc2": "head.mlp.fc2",
}
_POLICY_RENAMES = (
    ("scene_proj.", "scene_projector."),
    ("wrist_proj.", "wrist_projector."),
    ("proprio_proj.", "proprio_projector."),
    ("action_decoder.", "action_decoder."),
    ("soft_prompt_hub.embedding.", "soft_prompts."),
    ("action_query_hub.queries", "action_queries"),
    ("action_head.model.", "action_head."),
)


def resolve_backbone_configs() -> tuple[Gemma4TextConfig, SiglipVisionConfig]:
    """The Gemma-4-E2B text config and the SigLIP-so400m vision config at their pinned revisions. The vision MLP runs
    exact GELU: the release's tower is timm's, whose default activation that is, not the tanh form the hub config
    names."""
    text_config = AutoConfig.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION).text_config
    vision_config = AutoConfig.from_pretrained(SIGLIP_REPO, revision=SIGLIP_REVISION).vision_config
    vision_config.hidden_act = "gelu"
    return text_config, vision_config


def build_release_config(
    meta: dict, text_config: Gemma4TextConfig, vision_config: SiglipVisionConfig, *, extra_action_dim: int = 0
) -> Gem4Config:
    """The port's config for the release ``meta`` (its ``meta.json``); raises on any upstream setting naming an
    architecture other than the ported one."""
    model = meta["cfg"]["model"]
    unknown = sorted(set(model) - set(_PORTED_ARCHITECTURE) - _SIZING_FIELDS - _TRAINING_ONLY_FIELDS)
    differing = {k: model[k] for k, v in _PORTED_ARCHITECTURE.items() if k in model and model[k] != v}
    if unknown or differing:
        raise ValueError(
            f"build_release_config ports one GEM-4-VLA architecture; this release sets unknown fields {unknown} and "
            f"differs on {differing}"
        )
    if meta["cfg"]["vision"] != {"type": "timm", "model_name": SIGLIP_REPO}:
        raise ValueError(f"build_release_config expects timm's {SIGLIP_REPO} tower, got {meta['cfg']['vision']}")
    if meta["cfg"]["language"]["model_name"] != GEMMA_REPO:
        raise ValueError(f"build_release_config expects {GEMMA_REPO}, got {meta['cfg']['language']['model_name']}")
    hidden = text_config.hidden_size
    # Upstream reads a proj_hidden_dim of 0 as hidden_dim.
    if model["hidden_dim"] != hidden or model.get("proj_hidden_dim", 0) not in (0, hidden):
        raise ValueError(
            f"build_release_config: the release's hidden_dim {model['hidden_dim']} and proj_hidden_dim "
            f"{model.get('proj_hidden_dim')} must equal Gemma's hidden size {hidden}"
        )
    return Gem4Config(
        text_config=text_config,
        vision_config=vision_config,
        num_domains=model["num_domains"],
        extra_action_dim=extra_action_dim,
        prompt_max_len=model["prompt_max_len"],
        num_soft_prompt_tokens=model["num_soft_prompt_tokens"],
        head_layer_indices=evenly_spread_layers(model["num_blocks"], text_config.num_hidden_layers),
        layer_scale_init=model["layer_scale_init"],
    )


def evenly_spread_layers(num_blocks: int, num_layers: int) -> tuple[int, ...]:
    """Upstream's ``even`` mode: ``num_blocks`` hidden-state indices spread from 1 to ``num_layers``."""
    if num_blocks == 1:
        return (num_layers,)
    return tuple(int(round(1 + i * (num_layers - 1) / (num_blocks - 1))) for i in range(num_blocks))


def release_lora_scaling(meta: dict) -> float:
    """``alpha / r`` of the release's language-model LoRA."""
    lora = meta["cfg"]["model"]["lora"]
    if lora.get("use_rslora", False) or lora.get("dropout", 0.0):
        raise ValueError(f"release_lora_scaling merges plain LoRA without dropout, got {lora}")
    return lora["alpha"] / lora["r"]


def release_norm_stats(meta: dict) -> dict:
    """The statistics block of the data the release trained on (``norm_stats`` under its ``unnorm_key``)."""
    return meta["norm_stats"][meta["cfg"]["data"]["unnorm_key"]]


def release_norm_bounds(meta: dict) -> tuple[BoundsQ99, BoundsQ99]:
    """The ``(action, proprio)`` BOUNDS_Q99 statistics the release trained with."""
    stats = release_norm_stats(meta)
    return BoundsQ99.from_stats_block(stats["action"]), BoundsQ99.from_stats_block(stats["proprio"])


@dataclass(frozen=True)
class LiberoRelease:
    """What a LIBERO release's ``meta.json`` fixes for running it as trained: the suite its data came from, the domain
    row it was fine-tuned on and the BOUNDS_Q99 statistics of that data."""

    suite: str
    domain_id: int
    action_bounds: BoundsQ99
    proprio_bounds: BoundsQ99

    def __post_init__(self):
        widths = (len(self.action_bounds.q01), len(self.proprio_bounds.q01))
        expected = (LIBERO_ACTION_SPEC.dim, LIBERO_POLICY_STATE_DIM)
        if self.suite not in LIBERO_BACKEND.scene_splits or widths != expected:
            raise ValueError(
                f"a LIBERO release runs one suite of {list(LIBERO_BACKEND.scene_splits)} with statistics of a "
                f"{expected[0]}-D action and an {expected[1]}-D state; got suite {self.suite!r} with statistics of "
                f"{widths[0]} and {widths[1]}"
            )

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "LiberoRelease":
        """Raises for a release fine-tuned on anything but one LIBERO suite's RLDS set, whose cameras, state and action
        a LIBERO binding would not rebuild, and for statistics of another width than LIBERO's action and state."""
        data = meta["cfg"]["data"]
        dataset = str(data.get("dataset_name"))
        suite = dataset.removesuffix(_LIBERO_DATASET_SUFFIX)
        if data.get("type") != _LIBERO_DATA_TYPE or suite == dataset or suite not in LIBERO_BACKEND.scene_splits:
            raise ValueError(
                f"a LIBERO release is fine-tuned on one suite's {_LIBERO_DATA_TYPE} set, <suite>{_LIBERO_DATASET_SUFFIX} "
                f"for a suite of {list(LIBERO_BACKEND.scene_splits)}: agentview and the wrist camera, the 8-D eef "
                f"state and the 7-D action. This release names data type {data.get('type')!r} and dataset {dataset!r}"
            )
        action_bounds, proprio_bounds = release_norm_bounds(meta)
        return cls(
            suite=suite, domain_id=int(data["domain_id"]), action_bounds=action_bounds, proprio_bounds=proprio_bounds
        )


def merge_lora(base: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> torch.Tensor:
    """``W + scaling * B @ A`` in at least fp32, left unrounded: copying it into a parameter rounds it once, to the
    parameter's dtype rather than the checkpoint's."""
    rank = lora_a.shape[0]
    if lora_a.shape[1] != base.shape[1] or lora_b.shape != (base.shape[0], rank):
        raise ValueError(
            f"merge_lora: A {tuple(lora_a.shape)} and B {tuple(lora_b.shape)} do not factor W {tuple(base.shape)}"
        )
    dtype = torch.promote_types(base.dtype, torch.float32)
    return base.to(dtype) + scaling * (lora_b.to(dtype) @ lora_a.to(dtype))


def _vision_tensors(upstream: Mapping[str, torch.Tensor], key: str) -> Iterator[tuple[str, torch.Tensor, tuple]]:
    name = key[len(_VISION_SOURCE) :]
    if name == "pos_embed":
        yield "vision_model.embeddings.position_embedding.weight", upstream[key][0], (key,)
    elif name == "attn_pool.latent":
        yield "vision_model.head.probe", upstream[key], (key,)
    elif name.startswith("attn_pool.q."):
        # nn.MultiheadAttention packs [q; k; v] in one projection; timm keeps q apart from a packed [k; v].
        param = name.rsplit(".", 1)[1]
        kv = f"{_VISION_SOURCE}attn_pool.kv.{param}"
        yield f"vision_model.head.attention.in_proj_{param}", torch.cat([upstream[key], upstream[kv]]), (key, kv)
    elif name.startswith("attn_pool.kv."):
        return
    elif name.startswith("blocks."):
        _, index, rest = name.split(".", 2)
        layer = f"vision_model.encoder.layers.{index}"
        module, param = rest.rsplit(".", 1)
        if module == "attn.qkv":
            for projection, part in zip(("q_proj", "k_proj", "v_proj"), upstream[key].chunk(3), strict=True):
                yield f"{layer}.self_attn.{projection}.{param}", part, (key,)
        elif module in _VISION_BLOCK_RENAMES:
            yield f"{layer}.{_VISION_BLOCK_RENAMES[module]}.{param}", upstream[key], (key,)
    else:
        module, param = name.rsplit(".", 1)
        if module in _VISION_ROOT_RENAMES:
            yield f"vision_model.{_VISION_ROOT_RENAMES[module]}.{param}", upstream[key], (key,)


def _language_tensors(
    upstream: Mapping[str, torch.Tensor], key: str, lora_scaling: float
) -> Iterator[tuple[str, torch.Tensor, tuple]]:
    name = key[len(_LANGUAGE_SOURCE) :]
    if name.endswith((_LORA_A, _LORA_B)):
        return
    if name.endswith(_LORA_BASE):
        module = name[: -len(_LORA_BASE)]
        lora_a, lora_b = f"{_LANGUAGE_SOURCE}{module}{_LORA_A}", f"{_LANGUAGE_SOURCE}{module}{_LORA_B}"
        if lora_a not in upstream or lora_b not in upstream:
            raise KeyError(f"port_upstream_tensors: {key} has no LoRA pair {lora_a} / {lora_b}")
        merged = merge_lora(upstream[key], upstream[lora_a], upstream[lora_b], lora_scaling)
        yield f"language_model.{module}.weight", merged, (key, lora_a, lora_b)
    else:
        yield f"language_model.{name}", upstream[key], (key,)


def port_upstream_tensors(
    upstream: Mapping[str, torch.Tensor], lora_scaling: float
) -> Iterator[tuple[str, torch.Tensor, tuple[str, ...]]]:
    """``(port key, tensor, upstream keys it consumed)`` for every port tensor the release holds. An upstream key no
    rule claims yields nothing, so the caller sees it unconsumed."""
    for key in upstream:
        if key.startswith(_VISION_SOURCE):
            yield from _vision_tensors(upstream, key)
        elif key.startswith(_LANGUAGE_SOURCE):
            yield from _language_tensors(upstream, key, lora_scaling)
        else:
            for source, target in _POLICY_RENAMES:
                if key.startswith(source):
                    yield target + key[len(source) :], upstream[key], (key,)
                    break


def load_upstream_state(model: Gem4Policy, upstream: Mapping[str, torch.Tensor], lora_scaling: float) -> None:
    """Copy the release's tensors into ``model`` in place. Raises, listing the keys, when a release tensor goes
    unconsumed, names no port tensor or differs in shape, or a port tensor outside the port-only ones stays unfilled."""
    targets = model.state_dict(keep_vars=True)
    filled, consumed, unknown, mismatched = set(), set(), [], []
    for key, tensor, sources in port_upstream_tensors(upstream, lora_scaling):
        target = targets.get(key)
        if target is None:
            unknown.append(key)
        elif target.shape != tensor.shape:
            mismatched.append(f"{key}: release {tuple(tensor.shape)}, port {tuple(target.shape)}")
        else:
            with torch.no_grad():
                target.copy_(tensor)
            filled.add(key)
            consumed.update(sources)
    unconsumed = sorted(set(upstream) - consumed)
    unfilled = sorted(k for k in targets if k not in filled and not k.startswith(_PORT_ONLY_PREFIXES))
    if unknown or mismatched or unconsumed or unfilled:
        raise RuntimeError(
            "load_upstream_state: the release and the port disagree. Port keys the release maps to but the port "
            f"lacks: {unknown}; shape mismatches: {mismatched}; release tensors nothing consumed: {unconsumed}; port "
            f"tensors left unfilled: {unfilled}. Load the release at its own num_domains, then resize_domains."
        )


def read_release_meta(release_dir: str | Path) -> dict:
    """The release's ``meta.json``, read without its weights."""
    return json.loads((Path(release_dir) / "meta.json").read_text())


def load_release(
    release_dir: str | Path,
    *,
    extra_action_dim: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    attn_implementation: str | Mapping[str, str] | None = None,
) -> tuple[Gem4Policy, dict]:
    """The release in ``release_dir`` (its ``meta.json`` and ``model.pt``) as a :class:`Gem4Policy` built on
    ``device`` in ``dtype`` under ``attn_implementation`` (one kernel, or one per tower as ``{"text_config": ...,
    "vision_config": ...}``), with its ``meta.json``. ``model.pt`` is memory-mapped, never read whole into host
    memory. Upstream casts its whole policy to the run dtype, buffers included, to train and to serve, so its weights
    learned Gemma's RoPE at frequencies rounded to that dtype; the same cast here, after finalization rebuilds those
    non-persistent buffers in fp32, reproduces them."""
    release_dir = Path(release_dir)
    meta = read_release_meta(release_dir)
    text_config, vision_config = resolve_backbone_configs()
    config = build_release_config(meta, text_config, vision_config, extra_action_dim=extra_action_dim)
    with torch.device(device):
        model = Gem4Policy._from_config(config, dtype=dtype, attn_implementation=attn_implementation)
    upstream = torch.load(release_dir / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    load_upstream_state(model, upstream, release_lora_scaling(meta))
    finalize_loaded_model(model)
    return model.to(dtype), meta


def load_saved_policy(
    checkpoint: str | Path,
    *,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    attn_implementation: str | Mapping[str, str] | None = None,
) -> Gem4Policy:
    """A :class:`Gem4Policy` that ``save_pretrained`` wrote, at ``revision`` of a Hub repo, cast whole to ``dtype``
    after finalization as :func:`load_release` casts: no checkpoint holds the RoPE frequencies the policy learned at,
    and a bare ``from_pretrained`` rebuilds them in fp32."""
    model = Gem4Policy.from_pretrained(
        checkpoint, revision=revision, dtype=dtype, attn_implementation=attn_implementation
    )
    finalize_loaded_model(model)
    return model.to(device=device, dtype=dtype)
