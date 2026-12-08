"""Reading the HuggingFaceVLA/smolvla_libero release into the port, on a tiny policy saved in lerobot's layout at the
release's mixed precision: every tensor lands under its port name at its stored dtype, a key either side leaves over
raises by name, the release's config and processor files build the ported config, the fields lerobot adds when it
saves a policy again pass at the values the port implements, any other architecture or processing and a missing field
are refused, and a saved policy reloads at the dtypes it was saved in."""

import copy

import pytest
import torch
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMConfig

from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.policies.smolvla.release import (
    VLM_REPO,
    build_release_config,
    load_policy_state,
    load_saved_policy,
    port_release_tensors,
)
from tests.common.smolvla_policy import (
    TINY_IMAGE_SIZE,
    tiny_noisy_actions,
    tiny_smolvla_config,
    tiny_smolvla_inputs,
)

# Port names to lerobot's, most specific first.
LEROBOT_NAMES = (
    ("vision_model.", "model.vlm_with_expert.vlm.model.vision_model."),
    ("connector.", "model.vlm_with_expert.vlm.model.connector."),
    ("embed_tokens.", "model.vlm_with_expert.vlm.model.text_model.embed_tokens."),
    ("text_layers.", "model.vlm_with_expert.vlm.model.text_model.layers."),
    ("expert_layers.", "model.vlm_with_expert.lm_expert.layers."),
    ("expert_norm.", "model.vlm_with_expert.lm_expert.norm."),
    ("", "model."),
)
UNREAD = ("model.vlm_with_expert.vlm.lm_head.weight", "model.vlm_with_expert.vlm.model.text_model.norm.weight")
# The release's fp32 tensors: the projections lerobot builds beside the VLM, and the expert's cross-attention keys and
# values, rebuilt at the VLM's key width.
FP32_PREFIXES = ("state_proj.", "action_in_proj.", "action_out_proj.", "action_time_mlp_in.", "action_time_mlp_out.")
STATS_FILE = "policy_preprocessor_step_5_normalizer_processor.safetensors"
UNNORMALIZER_FILE = "policy_postprocessor_step_1_unnormalizer_processor.safetensors"


def _stored_dtype(name: str) -> torch.dtype:
    cross_attention = name.startswith("expert_layers.") and int(name.split(".")[1]) % 2 == 1
    if name.startswith(FP32_PREFIXES) or (cross_attention and (".k_proj." in name or ".v_proj." in name)):
        return torch.float32
    return torch.bfloat16


def _lerobot_name(name: str) -> str:
    port, lerobot = next(pair for pair in LEROBOT_NAMES if name.startswith(pair[0]))
    return lerobot + name[len(port) :]


@pytest.fixture
def release() -> dict:
    """``state`` the port's tensors at the release's dtypes, ``tensors`` the same in lerobot's layout."""
    torch.manual_seed(0)
    state = {
        name: tensor.to(_stored_dtype(name))
        for name, tensor in SmolVLAPolicy(tiny_smolvla_config()).state_dict().items()
    }
    tensors = {_lerobot_name(name): tensor for name, tensor in state.items()}
    hidden = tiny_smolvla_config().text_config.hidden_size
    tensors[UNREAD[0]] = torch.randn(tiny_smolvla_config().text_config.vocab_size, hidden).bfloat16()
    tensors[UNREAD[1]] = torch.ones(hidden).bfloat16()
    return {"state": state, "tensors": tensors}


def _meta_policy() -> SmolVLAPolicy:
    with torch.device("meta"):
        return SmolVLAPolicy(tiny_smolvla_config())


def _release_files() -> tuple[dict, dict, dict, dict, SmolVLMConfig]:
    """The release's ``config.json``, processor pipelines and statistics at the tiny policy's sizes, and its VLM."""
    config = tiny_smolvla_config()
    features = {"type": "VISUAL", "shape": [3, 256, 256]}
    release = {
        "type": "smolvla",
        "n_obs_steps": 1,
        "input_features": {
            "observation.images.image": features,
            "observation.images.image2": features,
            "observation.state": {"type": "STATE", "shape": [config.state_dim]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [config.action_dim]}},
        "device": "cuda",
        "use_amp": False,
        "push_to_hub": True,
        "repo_id": "None",
        "private": None,
        "tags": None,
        "license": None,
        "chunk_size": config.chunk_size,
        "n_action_steps": 1,
        "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"},
        "max_state_dim": config.max_state_dim,
        "max_action_dim": config.max_action_dim,
        "resize_imgs_with_padding": [TINY_IMAGE_SIZE, TINY_IMAGE_SIZE],
        "empty_cameras": 0,
        "adapt_to_pi_aloha": False,
        "use_delta_joint_actions_aloha": False,
        "tokenizer_max_length": config.tokenizer_max_length,
        "num_steps": 10,
        "use_cache": True,
        "freeze_vision_encoder": True,
        "train_expert_only": True,
        "train_state_proj": True,
        "optimizer_lr": 0.0001,
        "optimizer_betas": [0.9, 0.95],
        "optimizer_eps": 1e-08,
        "optimizer_weight_decay": 1e-10,
        "optimizer_grad_clip_norm": 10,
        "scheduler_warmup_steps": 1000,
        "scheduler_decay_steps": 30000,
        "scheduler_decay_lr": 2.5e-06,
        "vlm_model_name": VLM_REPO,
        "load_vlm_weights": True,
        "add_image_special_tokens": False,
        "attention_mode": "cross_attn",
        "prefix_length": 0,
        "pad_language_to": "longest",
        "num_expert_layers": -1,
        "num_vlm_layers": 0,
        "self_attn_every_n_layers": 2,
        "expert_width_multiplier": 0.5,
        "min_period": 0.004,
        "max_period": 4.0,
    }
    norm = {"eps": 1e-08, "norm_map": release["normalization_mapping"]}
    tokenizer = {"max_length": config.tokenizer_max_length, "task_key": "task", "padding_side": "right"}
    tokenizer |= {"padding": "longest", "truncation": True, "tokenizer_name": VLM_REPO}
    preprocessor = {
        "steps": [
            {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
            {"registry_name": "to_batch_processor", "config": {}},
            {"registry_name": "smolvla_new_line_processor", "config": {}},
            {"registry_name": "tokenizer_processor", "config": tokenizer},
            {"registry_name": "device_processor", "config": {"device": "cuda", "float_dtype": None}},
            {"registry_name": "normalizer_processor", "config": dict(norm), "state_file": STATS_FILE},
        ]
    }
    postprocessor = {
        "steps": [
            {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": None}},
            {"registry_name": "unnormalizer_processor", "config": dict(norm), "state_file": UNNORMALIZER_FILE},
        ]
    }
    stats = {f"observation.state.{key}": torch.tensor(config.state_stats[key]) for key in ("mean", "std")}
    stats |= {f"action.{key}": torch.tensor(config.action_stats[key]) for key in ("mean", "std")}
    states = {STATS_FILE: stats, UNNORMALIZER_FILE: {key: v for key, v in stats.items() if key.startswith("action.")}}
    vlm = SmolVLMConfig(
        text_config=config.text_config.to_dict(), vision_config=config.vision_config.to_dict(), scale_factor=2
    )
    return release, preprocessor, postprocessor, states, vlm


def test_every_release_tensor_lands_at_its_stored_dtype(release):
    model = _meta_policy()
    load_policy_state(model, port_release_tensors(release["tensors"]), dtype=None)
    loaded = model.state_dict()
    assert set(loaded) == set(release["state"])
    for name, tensor in release["state"].items():
        assert loaded[name].dtype == tensor.dtype and torch.equal(loaded[name], tensor), name
    assert loaded["expert_layers.1.self_attn.k_proj.weight"].dtype == torch.float32
    assert loaded["expert_layers.0.self_attn.k_proj.weight"].dtype == torch.bfloat16


def test_a_dtype_casts_every_tensor(release):
    model = _meta_policy()
    load_policy_state(model, port_release_tensors(release["tensors"]), dtype=torch.float32)
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda t: t.pop("model.state_proj.bias"), "state_proj.bias"),
        (lambda t: t.update({"model.vlm_with_expert.extra.weight": torch.ones(1)}), "vlm_with_expert.extra.weight"),
        (lambda t: t.update({"policy.head.weight": torch.ones(1)}), "policy.head.weight"),
    ],
)
def test_a_key_left_over_on_either_side_raises_by_name(release, change, named):
    change(release["tensors"])
    with pytest.raises(RuntimeError, match=named):
        load_policy_state(_meta_policy(), port_release_tensors(release["tensors"]), dtype=None)


def test_a_misshapen_tensor_raises(release):
    release["tensors"]["model.action_out_proj.bias"] = torch.zeros(3)
    with pytest.raises(RuntimeError, match="action_out_proj.bias"):
        load_policy_state(_meta_policy(), port_release_tensors(release["tensors"]), dtype=None)


def test_the_release_files_build_the_ported_config():
    config = build_release_config(*_release_files())
    tiny = tiny_smolvla_config()
    assert config.camera_names == ("image", "image2") and config.n_action_steps == 1 and config.num_steps == 10
    for field in ("state_dim", "action_dim", "max_state_dim", "max_action_dim", "chunk_size", "tokenizer_max_length"):
        assert getattr(config, field) == getattr(tiny, field), field
    assert config.state_stats["std"] == torch.tensor(tiny.state_stats["std"]).tolist()
    assert config.action_stats["mean"] == torch.tensor(tiny.action_stats["mean"]).tolist()
    assert config.normalization_eps == 1e-8 and config.text_config.hidden_size == tiny.text_config.hidden_size


@pytest.mark.parametrize(
    "override",
    [
        {"attention_mode": "self_attn"},
        {"prefix_length": 4},
        {"num_vlm_layers": 2},
        {"use_amp": True},
        {"add_image_special_tokens": True},
        {"rtc_config": {"enabled": True}},
        {"compile_model": True},
        {"use_peft": True},
        {"action_horizon": 8},
        {"resize_imgs_with_padding": [16, 16]},
    ],
)
def test_a_release_of_another_architecture_is_refused(override):
    release, *rest = _release_files()
    with pytest.raises(ValueError, match="build_release_config"):
        build_release_config({**release, **override}, *rest)


def test_the_fields_lerobot_writes_on_saving_again_pass_at_the_ported_values():
    release, *rest = _release_files()
    saved_again = {"use_peft": False, "rtc_config": None, "compile_model": False, "compile_mode": "max-autotune"}
    saved_again |= {"pretrained_path": "/checkpoints/smolvla", "pretrained_revision": None}
    assert build_release_config({**release, **saved_again}, *rest).chunk_size == release["chunk_size"]


def test_a_missing_field_is_named():
    release, *rest = _release_files()
    del release["max_action_dim"]
    with pytest.raises(ValueError, match=r"lacks the fields \['max_action_dim'\]"):
        build_release_config(release, *rest)


def test_other_processing_is_refused():
    release, preprocessor, postprocessor, states, vlm = _release_files()
    padded = copy.deepcopy(preprocessor)
    padded["steps"][3]["config"]["padding"] = "max_length"
    with pytest.raises(ValueError, match="tokenize with"):
        build_release_config(release, padded, postprocessor, states, vlm)
    for pipeline, step in ((preprocessor, 4), (postprocessor, 0)):
        cast = copy.deepcopy(pipeline)
        cast["steps"][step]["config"]["float_dtype"] = "bfloat16"
        pipelines = (cast, postprocessor) if pipeline is preprocessor else (preprocessor, cast)
        with pytest.raises(ValueError, match="cast floats to"):
            build_release_config(release, *pipelines, states, vlm)
    shifted = copy.deepcopy(states)
    shifted[UNNORMALIZER_FILE]["action.mean"] = shifted[UNNORMALIZER_FILE]["action.mean"] + 1
    with pytest.raises(ValueError, match="other statistics"):
        build_release_config(release, preprocessor, postprocessor, shifted, vlm)


def test_a_saved_policy_reloads_at_its_dtypes(release, tmp_path):
    model = _meta_policy()
    load_policy_state(model, port_release_tensors(release["tensors"]), dtype=None)
    model.save_pretrained(tmp_path)
    reloaded = load_saved_policy(tmp_path)
    for name, tensor in model.state_dict().items():
        assert reloaded.state_dict()[name].dtype == tensor.dtype and torch.equal(reloaded.state_dict()[name], tensor)
    inputs, actions = tiny_smolvla_inputs(model.config), tiny_noisy_actions(model.config)
    with torch.no_grad():
        velocities = [
            m.velocity(actions, torch.full((2,), 0.4), m.encode_observation(inputs)) for m in (model, reloaded)
        ]
    assert torch.equal(*velocities)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
