"""The reference half of the SmolVLA parity check: lerobot v0.6.0's own sampler on each ``obs_stepNN_inputs``
batch (lerobot's preprocessed LIBERO observation) of a reference directory, written beside it at three precisions for
``test_smolvla_upstream_parity.py``. It runs in an environment built from lerobot v0.6.0's own lock, never in Halo's
image, and reads only local files: the release and the SmolVLM2 config and tokenizer at the revisions Halo pins."""

import argparse
import copy
import json
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from safetensors.torch import load_file, save_file

# Each observation's noise: a CPU generator seeded NOISE_SEED + step.
NOISE_SEED = 20261207
BATCH_KEYS = (
    "observation.images.image",
    "observation.images.image2",
    "observation.state",
    "observation.language.tokens",
    "observation.language.attention_mask",
)
VARIANTS = ("native_tf32", "native_highest", "fp32_highest")


def _set_tf32(enabled: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    torch.set_float32_matmul_precision("high" if enabled else "highest")


def _trace(policy, postprocessor, batch: dict, noise: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every Euler state and velocity of ``policy``'s sampler from ``noise``, its prefix and its chunk."""
    model = policy.model
    denoise, sample, embed = model.denoise_step, model.sample_actions, model.embed_prefix
    states, velocities, recorded = [], [], {}

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        states.append(x_t.clone())
        velocities.append(
            denoise(prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=x_t, timestep=timestep)
        )
        recorded.setdefault("timesteps", []).append(timestep[0].float())
        return velocities[-1]

    def sample_actions(*args, **kwargs):
        recorded["final"] = sample(*args, **kwargs)
        return recorded["final"]

    def embed_prefix(*args, **kwargs):
        recorded["prefix"] = embed(*args, **kwargs)
        return recorded["prefix"]

    model.denoise_step, model.sample_actions, model.embed_prefix = denoise_step, sample_actions, embed_prefix
    try:
        policy.reset()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(
                {key: value.clone() for key, value in batch.items()}, noise=noise.clone()
            )
            unnormalized = postprocessor(chunk)
    finally:
        del model.denoise_step, model.sample_actions, model.embed_prefix
    prefix_embs, prefix_pad_masks, prefix_att_masks = recorded["prefix"]
    out = {
        "noise": noise.float(),
        "timesteps": torch.stack(recorded["timesteps"]),
        "x": torch.stack([*states, recorded["final"]]),
        "v": torch.stack(velocities),
        "sample_actions_out": recorded["final"],
        "action_chunk_normalized": chunk,
        "action_chunk_unnormalized": unnormalized,
        "prefix_embs": prefix_embs.float(),
        "prefix_pad_masks": prefix_pad_masks,
        "prefix_att_masks": prefix_att_masks,
    }
    return {key: value.detach().cpu().contiguous() for key, value in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="the HuggingFaceVLA/smolvla_libero snapshot directory")
    parser.add_argument("--reference-dir", required=True, type=Path, help="holds manifest.json and the inputs files")
    parser.add_argument("--out-dir", type=Path, help="where the variant files go; the reference directory by default")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out_dir = args.out_dir or args.reference_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    config = PreTrainedConfig.from_pretrained(args.release)
    config.device = args.device
    policy = SmolVLAPolicy.from_pretrained(args.release, config=config).eval()
    policies = {"native_tf32": policy, "native_highest": policy, "fp32_highest": copy.deepcopy(policy).float().eval()}
    _, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=args.release,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    # lerobot's evaluation benchmarks cuDNN's convolution algorithms.
    torch.backends.cudnn.benchmark = True
    manifest = json.loads((args.reference_dir / "manifest.json").read_text())
    for step in manifest["observation_steps"]:
        inputs = load_file(args.reference_dir / f"obs_step{step:02d}_inputs.safetensors")
        batch = {key: inputs[f"batch.{key}"].to(args.device) for key in BATCH_KEYS}
        generator = torch.Generator().manual_seed(NOISE_SEED + step)
        noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=generator).to(args.device)
        for variant in VARIANTS:
            _set_tf32(variant == "native_tf32")
            out = _trace(policies[variant], postprocessor, batch, noise)
            save_file(out, str(out_dir / f"obs_step{step:02d}_{variant}.safetensors"))
            print(f"step {step} {variant}: first action {out['action_chunk_unnormalized'][0, 0].tolist()}", flush=True)


if __name__ == "__main__":
    main()
