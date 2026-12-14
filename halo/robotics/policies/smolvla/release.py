"""The HuggingFaceVLA/smolvla_libero release read into the port: its pinned sources, the config its ``config.json`` and
processor files imply, and its ``model.safetensors`` mapped key by key at the dtype each tensor is stored in. A policy
saved from the port reloads at the same dtypes, and either loads by the name a rollout is given."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMConfig

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.model import SmolVLAPolicy

RELEASE_REPO = "HuggingFaceVLA/smolvla_libero"
RELEASE_REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
# The release names this VLM, unpinned, for its config and tokenizer; the release's own tensors replace every weight.
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Instruct"
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"

# lerobot ``SmolVLAConfig`` values of the one architecture this port implements; any other is another model.
_PORTED_ARCHITECTURE = {
    "type": "smolvla",
    "n_obs_steps": 1,
    "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"},
    "empty_cameras": 0,
    "adapt_to_pi_aloha": False,
    "use_delta_joint_actions_aloha": False,
    "use_cache": True,
    "use_amp": False,
    "vlm_model_name": VLM_REPO,
    "add_image_special_tokens": False,
    "attention_mode": "cross_attn",
    "pad_language_to": "longest",
}
# Fields lerobot v0.6.0 writes when it saves a policy again, accepted only at the value the port implements.
_OPTIONAL_ARCHITECTURE = {"use_peft": False, "rtc_config": None, "compile_model": False}
# Fields lerobot reads as "no prefix padding" and "keep every VLM layer, one expert layer each" at any value <= 0.
_NON_POSITIVE_FIELDS = ("prefix_length", "num_vlm_layers", "num_expert_layers")
_SIZING_FIELDS = frozenset(
    {"input_features", "output_features", "chunk_size", "n_action_steps", "max_state_dim", "max_action_dim"}
    | {"resize_imgs_with_padding", "tokenizer_max_length", "num_steps", "self_attn_every_n_layers"}
    | {"expert_width_multiplier", "min_period", "max_period"}
)
# Fields that change only how lerobot trained, published or placed the policy.
_IGNORED_FIELDS = frozenset(
    {"device", "push_to_hub", "repo_id", "private", "tags", "license", "load_vlm_weights", "freeze_vision_encoder"}
    | {"train_expert_only", "train_state_proj", "optimizer_lr", "optimizer_betas", "optimizer_eps"}
    | {"optimizer_weight_decay", "optimizer_grad_clip_norm", "scheduler_warmup_steps", "scheduler_decay_steps"}
    | {"scheduler_decay_lr", "pretrained_path", "pretrained_revision", "compile_mode"}
)
_PREPROCESSOR_STEPS = (
    "rename_observations_processor",
    "to_batch_processor",
    "smolvla_new_line_processor",
    "tokenizer_processor",
    "device_processor",
    "normalizer_processor",
)
_POSTPROCESSOR_STEPS = ("device_processor", "unnormalizer_processor")
_CAMERA_PREFIX = "observation.images."
_STATE_KEY = "observation.state"
_ACTION_KEY = "action"
_TENSOR_RENAMES = (
    ("model.vlm_with_expert.vlm.model.vision_model.", "vision_model."),
    ("model.vlm_with_expert.vlm.model.connector.", "connector."),
    ("model.vlm_with_expert.vlm.model.text_model.embed_tokens.", "embed_tokens."),
    ("model.vlm_with_expert.vlm.model.text_model.layers.", "text_layers."),
    ("model.vlm_with_expert.lm_expert.layers.", "expert_layers."),
    ("model.vlm_with_expert.lm_expert.norm.", "expert_norm."),
    ("model.", ""),
)
# Release tensors lerobot loads and never reads: the language-model head and the text model's final norm.
_UNREAD_TENSORS = frozenset(
    {"model.vlm_with_expert.vlm.lm_head.weight", "model.vlm_with_expert.vlm.model.text_model.norm.weight"}
)


def _reject_other_processors(preprocessor: dict, postprocessor: dict, release: dict) -> None:
    """Raises unless the processor pipelines are the steps the port implements, at the release's settings."""
    pre, post = preprocessor["steps"], postprocessor["steps"]
    names = (tuple(step["registry_name"] for step in pre), tuple(step["registry_name"] for step in post))
    if names != (_PREPROCESSOR_STEPS, _POSTPROCESSOR_STEPS):
        raise ValueError(f"build_release_config ports the processor steps {_PREPROCESSOR_STEPS}, got {names}")
    tokenizer = dict(pre[3]["config"])
    expected = {
        "max_length": release["tokenizer_max_length"],
        "task_key": "task",
        "padding_side": "right",
        "padding": release["pad_language_to"],
        "truncation": True,
        "tokenizer_name": release["vlm_model_name"],
    }
    norm_maps = [pre[5]["config"]["norm_map"], post[1]["config"]["norm_map"]]
    # lerobot casts every float tensor on the device step to a non-null float_dtype.
    float_dtypes = [pre[4]["config"].get("float_dtype"), post[0]["config"].get("float_dtype")]
    if (
        pre[0]["config"]["rename_map"]
        or tokenizer != expected
        or any(m != release["normalization_mapping"] for m in norm_maps)
        or any(dtype is not None for dtype in float_dtypes)
    ):
        raise ValueError(
            f"build_release_config: the release's processors rename {pre[0]['config']['rename_map']}, tokenize with "
            f"{tokenizer}, normalize by {norm_maps} and cast floats to {float_dtypes}; the port implements no "
            f"renaming, {expected}, {release['normalization_mapping']} and no cast"
        )


def _feature_widths(release: dict, vision_size: int) -> tuple[tuple[str, ...], int, int]:
    """The camera names in input order, and the state and action widths; raises on any other feature layout."""
    inputs, outputs = release["input_features"], release["output_features"]
    cameras = tuple(key[len(_CAMERA_PREFIX) :] for key in inputs if key.startswith(_CAMERA_PREFIX))
    camera_specs = [inputs[_CAMERA_PREFIX + name] for name in cameras]
    if (
        set(inputs) != {*(_CAMERA_PREFIX + name for name in cameras), _STATE_KEY}
        or set(outputs) != {_ACTION_KEY}
        or any(spec["type"] != "VISUAL" or spec["shape"][0] != 3 for spec in camera_specs)
        or inputs[_STATE_KEY]["type"] != "STATE"
        or outputs[_ACTION_KEY]["type"] != "ACTION"
        or list(release["resize_imgs_with_padding"]) != [vision_size, vision_size]
    ):
        raise ValueError(
            f"build_release_config ports RGB cameras, one {_STATE_KEY} and one {_ACTION_KEY} resized to the vision "
            f"tower's {vision_size} pixels; the release declares {inputs}, {outputs} and "
            f"{release['resize_imgs_with_padding']}"
        )
    return cameras, inputs[_STATE_KEY]["shape"][0], outputs[_ACTION_KEY]["shape"][0]


def _mean_std(states: Mapping[str, torch.Tensor], key: str) -> dict[str, list[float]]:
    return {"mean": states[f"{key}.mean"].tolist(), "std": states[f"{key}.std"].tolist()}


def build_release_config(
    release: dict,
    preprocessor: dict,
    postprocessor: dict,
    processor_states: Mapping[str, Mapping[str, torch.Tensor]],
    vlm_config: SmolVLMConfig,
) -> SmolVLAConfig:
    """The port's config for the release's ``config.json`` (``release``) and processor pipelines, whose state files
    ``processor_states`` holds by name, on ``vlm_config``. Raises on any setting naming another architecture or
    processing, on a missing field, and when the normalizer and unnormalizer hold different action statistics."""
    required = set(_PORTED_ARCHITECTURE) | set(_NON_POSITIVE_FIELDS) | _SIZING_FIELDS
    if missing := sorted(required - set(release)):
        raise ValueError(f"build_release_config: the release's config.json lacks the fields {missing}")
    unknown = sorted(set(release) - required - set(_OPTIONAL_ARCHITECTURE) - _IGNORED_FIELDS)
    differing = {key: release[key] for key, value in _PORTED_ARCHITECTURE.items() if release[key] != value}
    differing |= {
        key: release[key] for key, value in _OPTIONAL_ARCHITECTURE.items() if release.get(key, value) != value
    }
    differing |= {key: release[key] for key in _NON_POSITIVE_FIELDS if release[key] > 0}
    if unknown or differing:
        raise ValueError(
            f"build_release_config ports one SmolVLA architecture; this release sets unknown fields {unknown} and "
            f"differs on {differing}"
        )
    _reject_other_processors(preprocessor, postprocessor, release)
    cameras, state_dim, action_dim = _feature_widths(release, vlm_config.vision_config.image_size)
    normalizer, unnormalizer = preprocessor["steps"][5], postprocessor["steps"][1]
    states = processor_states[normalizer["state_file"]]
    if _mean_std(states, _ACTION_KEY) != _mean_std(processor_states[unnormalizer["state_file"]], _ACTION_KEY):
        raise ValueError(
            "build_release_config: the release normalizes and unnormalizes its actions with other statistics"
        )
    if normalizer["config"]["eps"] != unnormalizer["config"]["eps"]:
        raise ValueError("build_release_config: the release's normalizer and unnormalizer differ in eps")
    return SmolVLAConfig(
        text_config=vlm_config.text_config,
        vision_config=vlm_config.vision_config,
        scale_factor=vlm_config.scale_factor,
        camera_names=cameras,
        state_dim=state_dim,
        action_dim=action_dim,
        **{key: release[key] for key in ("max_state_dim", "max_action_dim", "chunk_size", "n_action_steps")},
        **{key: release[key] for key in ("num_steps", "tokenizer_max_length", "expert_width_multiplier")},
        **{key: release[key] for key in ("self_attn_every_n_layers", "min_period", "max_period")},
        normalization_eps=normalizer["config"]["eps"],
        state_stats=_mean_std(states, _STATE_KEY),
        action_stats=_mean_std(states, _ACTION_KEY),
    )


def port_release_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The release's tensors under the port's names, the two lerobot never reads left out. Raises, listing them, on
    keys no rename claims."""
    state, unclaimed = {}, []
    for key, tensor in tensors.items():
        if key in _UNREAD_TENSORS:
            continue
        rename = next((rename for rename in _TENSOR_RENAMES if key.startswith(rename[0])), None)
        if rename is None:
            unclaimed.append(key)
        else:
            state[rename[1] + key[len(rename[0]) :]] = tensor
    if unclaimed:
        raise RuntimeError(f"port_release_tensors: no port name for the release tensors {sorted(unclaimed)}")
    return state


def load_policy_state(model: SmolVLAPolicy, state: Mapping[str, torch.Tensor], dtype: torch.dtype | None) -> None:
    """Make ``state``'s tensors ``model``'s parameters, each at the dtype it holds unless ``dtype`` casts them all, so
    a policy built on the meta device takes the release's mixed precision. Raises, listing the keys, when either side
    holds a key the other lacks or a shape differs."""
    expected = set(model.state_dict())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"load_policy_state: the port's parameters {missing} have no tensor, and the tensors {unexpected} no "
            "parameter"
        )
    # A fresh allocation per tensor: safetensors hands back CPU tensors as unaligned views of the file's mapping, on
    # which MKL picks other kernels than on the allocations lerobot's load copies into.
    model.load_state_dict(
        {key: tensor.to(dtype or tensor.dtype, copy=True) for key, tensor in state.items()}, strict=True, assign=True
    )


def _materialize(
    config: SmolVLAConfig, state: Mapping[str, torch.Tensor], dtype: torch.dtype | None, attn_implementation: str
) -> SmolVLAPolicy:
    with torch.device("meta"):
        model = SmolVLAPolicy._from_config(config, attn_implementation=attn_implementation)
    load_policy_state(model, state, dtype)
    finalize_loaded_model(model)
    configure_float32_matmul_precision()
    return model


def load_release(
    release_dir: str | Path | None = None,
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
    attn_implementation: str = "sdpa",
) -> SmolVLAPolicy:
    """The release in ``release_dir``, by default the pinned revision, as a :class:`SmolVLAPolicy` on ``device``. Each
    tensor keeps the dtype it is stored in (bf16 trunk and expert; fp32 state, action and time projections and the
    expert's cross-attention keys and values) unless ``dtype`` casts them all. The vision tower runs
    ``attn_implementation``, SDPA as in lerobot; fp32 matmuls are pinned to full precision."""
    release_dir = Path(release_dir or snapshot_download(RELEASE_REPO, revision=RELEASE_REVISION))
    preprocessor = json.loads((release_dir / "policy_preprocessor.json").read_text())
    postprocessor = json.loads((release_dir / "policy_postprocessor.json").read_text())
    states = {
        step["state_file"]: load_file(release_dir / step["state_file"])
        for pipeline in (preprocessor, postprocessor)
        for step in pipeline["steps"]
        if "state_file" in step
    }
    vlm_config = AutoConfig.from_pretrained(VLM_REPO, revision=VLM_REVISION)
    release = json.loads((release_dir / "config.json").read_text())
    config = build_release_config(release, preprocessor, postprocessor, states, vlm_config)
    tensors = load_file(release_dir / "model.safetensors", device=str(device))
    return _materialize(config, port_release_tensors(tensors), dtype, attn_implementation)


def load_saved_policy(
    checkpoint: str | Path,
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
    attn_implementation: str = "sdpa",
) -> SmolVLAPolicy:
    """A :class:`SmolVLAPolicy` that ``save_pretrained`` wrote, each tensor at the dtype it was saved in unless
    ``dtype`` casts them all; ``from_pretrained`` would load the whole policy at one dtype."""
    checkpoint = Path(checkpoint)
    config = SmolVLAConfig.from_pretrained(checkpoint)
    tensors = load_file(checkpoint / "model.safetensors", device=str(device))
    return _materialize(config, tensors, dtype, attn_implementation)


def load_smolvla_tokenizer():
    """The SmolVLM2 tokenizer at the pinned revision of the VLM the release's tokenizer step names."""
    return AutoTokenizer.from_pretrained(VLM_REPO, revision=VLM_REVISION)


def resolve_smolvla_checkpoint(model: str, revision: str | None = None) -> Path:
    """The directory ``model`` names: the release by its Hub id at the pinned revision, or a local directory holding
    the release's files or what ``save_pretrained`` wrote. Raises for another Hub id, a revision other than the pinned
    one, a revision beside a local directory, and a directory holding neither."""
    if model == RELEASE_REPO:
        if revision not in (None, RELEASE_REVISION):
            raise ValueError(
                f"the SmolVLA port loads {RELEASE_REPO} at {RELEASE_REVISION}, whose config and processors it was "
                f"checked against; revision {revision} may hold others"
            )
        return Path(snapshot_download(RELEASE_REPO, revision=RELEASE_REVISION))
    checkpoint = Path(model)
    if not checkpoint.is_dir():
        raise ValueError(
            f"{model} is neither the release's Hub id {RELEASE_REPO} nor a local directory: the SmolVLA port loads no "
            "other Hub repository"
        )
    if revision is not None:
        raise ValueError(f"{model} is a local directory, which a revision cannot name; drop the revision")
    if not ((checkpoint / "policy_preprocessor.json").is_file() or (checkpoint / "config.json").is_file()):
        raise ValueError(
            f"{model} holds neither the release's policy_preprocessor.json nor the config.json save_pretrained writes"
        )
    return checkpoint


def get_native_num_steps(checkpoint: Path) -> int:
    """The Euler step count of the policy at ``checkpoint``'s native sampler, read from its ``config.json`` without
    loading a weight: lerobot's config and the port's both name it ``num_steps``."""
    return int(json.loads((checkpoint / "config.json").read_text())["num_steps"])


def load_smolvla_checkpoint(
    model: str,
    *,
    revision: str | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[SmolVLAPolicy, Path]:
    """The policy ``model`` names (:func:`resolve_smolvla_checkpoint`) on ``device``, at its stored dtypes unless
    ``dtype`` casts every tensor, and the directory it loaded."""
    checkpoint = resolve_smolvla_checkpoint(model, revision)
    if (checkpoint / "policy_preprocessor.json").is_file():
        return load_release(checkpoint, dtype=dtype, device=device), checkpoint
    return load_saved_policy(checkpoint, dtype=dtype, device=device), checkpoint
