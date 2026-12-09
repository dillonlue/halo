"""The reference half of the GEM-4-VLA parity check: upstream's own ``VLAPolicy`` forward on one fixed LIBERO batch,
written as an ``.npz`` that ``test_gem4_upstream_parity.py`` holds Halo's port to. It runs in upstream's pinned
environment (Python 3.10, torch 2.7.1, transformers 5.8.1, timm 1.0.27, peft 0.19.1, upstream's ``src`` on
``PYTHONPATH``), never in Halo's image, and reads only local files: the release directory and the Gemma-4-E2B config
and tokenizer."""

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from vla_project.data.normalization import normalize_action_q99, normalize_proprio_q99, q99_stats_from_block
from vla_project.data.transforms.image import SiglipImageTransform
from vla_project.data.transforms.language import GemmaPromptTokenizer
from vla_project.models.language.gemma4_wrapper import Gemma4Wrapper, _apply_lora
from vla_project.models.vision.factory import build_vision_encoder
from vla_project.models.vla_policy import VLAPolicy, VLAPolicyConfig

INSTRUCTIONS = (
    "pick up the alphabet soup and place it in the basket",
    "pick up the cream cheese and place it in the basket",
)
DOMAIN_ID = 11
FRAME_SIZE = 224
SEED = 0
# Gemma hidden states recorded beside the actions, by hidden-state index (0 is the embedding output).
RECORDED_LAYERS = (0, 1, 15, 35)
# Steps of the second row the loss ignores, so the reference loss pins the masking too.
MASKED_STEPS = 3
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _frames(rng: np.random.RandomState, count: int) -> np.ndarray:
    """``count`` smooth uint8 RGB frames: random 14x14 colour blocks upsampled to 224 and blended with a gradient."""
    blocks = rng.randint(0, 256, size=(count, 14, 14, 3)).astype(np.float32)
    coarse = blocks.repeat(16, axis=1).repeat(16, axis=2)
    ramp = np.linspace(0.0, 255.0, FRAME_SIZE, dtype=np.float32)
    gradient = (ramp[None, :, None, None] + ramp[None, None, :, None]) / 2.0
    return np.clip(0.75 * coarse + 0.25 * gradient, 0, 255).astype(np.uint8)


def _transformed(frames: np.ndarray) -> torch.Tensor:
    transform = SiglipImageTransform(size=FRAME_SIZE, training=False)
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    return torch.stack([transform(frame) for frame in pixels])


def build_upstream_policy(
    release: Path, gemma: Path, dtype: torch.dtype, device: torch.device
) -> tuple[VLAPolicy, dict]:
    """``ModelRuntime.from_export``'s build with no download: timm and Gemma start from their configs and every weight
    comes from ``model.pt``, loaded strictly."""
    meta = json.loads((release / "meta.json").read_text())
    model_cfg = dict(meta["cfg"]["model"])
    lora = model_cfg.pop("lora")
    create_model = timm.create_model
    timm.create_model = lambda *args, **kwargs: create_model(*args, **{**kwargs, "pretrained": False})
    try:
        vision = build_vision_encoder(vision_type=meta["cfg"]["vision"]["type"], model_name=None)
    finally:
        timm.create_model = create_model
    language = Gemma4Wrapper(_skip_load=True)
    full = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(gemma), dtype=torch.bfloat16)
    inner = getattr(full, "model", full)
    language.text_model = getattr(inner, "language_model", inner)
    language.num_layers = language.text_model.config.num_hidden_layers
    for parameter in language.parameters():
        parameter.requires_grad = False
    _apply_lora(language.text_model, lora)
    policy = VLAPolicy(VLAPolicyConfig(**model_cfg), vision, language).to(device).to(dtype)
    state = torch.load(release / "model.pt", map_location="cpu", weights_only=True)
    policy.load_state_dict(state, strict=True)
    return policy.eval(), meta


def _record(policy: VLAPolicy, batch: dict) -> dict:
    """The forward's actions and loss, with the tensors its stages hand on, captured by forward hooks."""
    seen = {}

    def keep(name, read=lambda out: out):
        # A forward hook returning a value replaces the module's output, so this one returns None.
        def hook(_module, _inputs, out) -> None:
            seen.setdefault(name, []).append(read(out))

        return hook

    hooks = [
        policy.vision_encoder.register_forward_hook(keep("vision")),
        policy.gemma.register_forward_hook(keep("hidden", lambda out: out.hidden_states)),
        policy.input_packer.register_forward_hook(keep("input_ids", lambda out: out.input_ids)),
        policy.action_head.register_forward_hook(keep("head")),
    ]
    with torch.no_grad():
        actions, loss = policy(batch)
    for hook in hooks:
        hook.remove()
    record = {
        "actions": actions,
        "loss": loss,
        "scene_features": seen["vision"][0],
        "wrist_features": seen["vision"][1],
        "input_ids": seen["input_ids"][0],
        "head_hidden": seen["head"][0],
    }
    record.update({f"hidden_{layer}": seen["hidden"][0][:, layer] for layer in RECORDED_LAYERS})
    return {name: value.detach().float().cpu().numpy() for name, value in record.items()}


def _merge_lora(policy: VLAPolicy) -> int:
    merged = 0
    for module in policy.gemma.text_model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "merge"):
            module.merge()
            merged += 1
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", type=Path, required=True, help="directory holding the release's model.pt")
    parser.add_argument("--gemma", type=Path, required=True, help="google/gemma-4-E2B snapshot: config + tokenizer")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    dtype = DTYPES[args.dtype]
    torch.manual_seed(SEED)
    policy, meta = build_upstream_policy(args.release, args.gemma, dtype, device)
    stats = meta["norm_stats"][meta["cfg"]["data"]["unnorm_key"]]

    rng = np.random.RandomState(SEED)
    count = len(INSTRUCTIONS)
    scene_frames, wrist_frames = _frames(rng, count), _frames(rng, count)
    proprio_stats, action_stats = q99_stats_from_block(stats["proprio"]), q99_stats_from_block(stats["action"])
    span = (proprio_stats.q99 - proprio_stats.q01).numpy()
    raw_proprio = (proprio_stats.q01.numpy() + rng.uniform(-0.1, 1.1, size=(count, 8)) * span).astype(np.float32)
    action_span = (action_stats.q99 - action_stats.q01).numpy()
    raw_actions = (action_stats.q01.numpy() + rng.uniform(0.0, 1.0, size=(count, 8, 7)) * action_span).astype(
        np.float32
    )
    raw_actions[..., 6] = rng.randint(0, 2, size=(count, 8)).astype(np.float32)
    action_mask = np.ones((count, 8), dtype=bool)
    action_mask[1, -MASKED_STEPS:] = False
    prompt = GemmaPromptTokenizer(model_name=str(args.gemma), max_len=policy.cfg.prompt_max_len).batch(
        list(INSTRUCTIONS)
    )
    proprio = normalize_proprio_q99(torch.from_numpy(raw_proprio), proprio_stats)
    target = normalize_action_q99(torch.from_numpy(raw_actions), action_stats)
    scene, wrist = _transformed(scene_frames), _transformed(wrist_frames)
    batch = {
        "domain_id": torch.full((count,), DOMAIN_ID, dtype=torch.long, device=device),
        "scene_image": scene.to(device, dtype),
        "wrist_image": wrist.to(device, dtype),
        "prompt_input_ids": prompt["input_ids"].to(device),
        "prompt_attention_mask": prompt["attention_mask"].to(device),
        "proprio": proprio.to(device, dtype),
        "target_action": target.to(device, dtype),
        "action_mask": torch.from_numpy(action_mask).to(device),
        "wrist_mask": torch.ones(count, dtype=torch.bool, device=device),
    }
    record = _record(policy, batch)
    repeat = _record(policy, batch)
    merged_layers = _merge_lora(policy)
    merged = _record(policy, batch)
    print(f"merged {merged_layers} LoRA layers", flush=True)
    for name in ("actions", "head_hidden"):
        print(f"{name}: repeat max|diff| {np.abs(record[name] - repeat[name]).max():.3e}", flush=True)
        print(f"{name}: merged-LoRA max|diff| {np.abs(record[name] - merged[name]).max():.3e}", flush=True)
    print(f"loss {float(record['loss']):.6f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        dtype=np.array(args.dtype),
        instructions=np.array(INSTRUCTIONS),
        domain_id=np.array(DOMAIN_ID),
        scene_frames=scene_frames,
        wrist_frames=wrist_frames,
        scene_image=scene.numpy(),
        wrist_image=wrist.numpy(),
        prompt_input_ids=prompt["input_ids"].numpy(),
        prompt_attention_mask=prompt["attention_mask"].numpy(),
        raw_proprio=raw_proprio,
        proprio=proprio.numpy(),
        raw_actions=raw_actions,
        target_action=target.numpy(),
        action_mask=action_mask,
        merged_actions=merged["actions"],
        repeat_actions=repeat["actions"],
        **record,
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
