#!/usr/bin/env python
"""SmolVLA's port against lerobot v0.6.0's own sampler on LIBERO-Object observations. The directory that
``HALO_TEST_SMOLVLA_REFERENCE`` names holds, per observation, lerobot's preprocessed batch and, at three precisions,
its noise and every Euler state and velocity (``smolvla_upstream_reference.py`` writes them). This loads the release
from the local Hub cache at the matching dtype and holds to them the preprocessing, the prefix embeddings, the velocity
at each of lerobot's own states, and the states, velocities and chunks of the native sampler run through the Flow-SDE
``zero`` schedule: fp32 to fixed tolerances, bf16 to lerobot's own bf16 noise at that observation. A stochastic trace
then rescores to ratio 1, with and without grad. Skips without either."""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.torch import load_file

from halo.env import env_str
from halo.robotics.policies.distributions.flow_sde import path_log_ratio, rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.smolvla.normalization import normalize_mean_std
from halo.robotics.policies.smolvla.processing import (
    frames_to_unit_range,
    pad_vector,
    pixel_values_from_frames,
    tokenize_instructions,
)
from halo.robotics.policies.smolvla.release import RELEASE_REPO, RELEASE_REVISION, load_release, load_smolvla_tokenizer
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# Each reference precision: the port's dtype (None keeps the release's bf16 trunk and fp32 heads) and whether fp32
# matmuls may run in TF32.
VARIANTS = {"native_tf32": (None, True), "native_highest": (None, False), "fp32_highest": (torch.float32, False)}
# Max |port - lerobot| over the fp32 sampler's states, velocities and chunks. On an H200 the port matches bit for bit;
# another GPU's kernels perturb the sampler, which amplifies a perturbation about seventyfold from its first to its
# last step after 10 actions (lerobot's bf16 and fp32 velocities part by 0.03, then by 2.2).
FP32_TOLERANCE = 1e-3
# Max |port - lerobot| over fp32 velocities at lerobot's own states, which no earlier step perturbs.
FP32_STEP_TOLERANCE = 1e-4
# Max |port - lerobot| over the fp32 prefix embeddings, relative to their largest entry (about 3,300).
FP32_PREFIX_RELATIVE_TOLERANCE = 1e-5
# The trajectory a stochastic trace rescores: FlowVLA-RL's setting.
STOCHASTIC_SCHEDULE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=10)


def _skip(reason: str) -> None:
    log(f"SKIP: {reason}")
    sys.exit(0)


def _max_diff(port: torch.Tensor, reference: torch.Tensor) -> float:
    return float((port.detach().float().cpu() - reference.float()).abs().max())


def _set_tf32(enabled: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def _observation(model, inputs: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """The forward's observation tensors from lerobot's preprocessed batch, resized on ``device`` as lerobot resizes."""
    config = model.config
    size = config.vision_config.image_size
    frames = [inputs[f"batch.observation.images.{camera}"].to(device) for camera in config.camera_names]
    pixel_values = torch.stack([pixel_values_from_frames(batch, size) for batch in frames], dim=1)
    return {
        "pixel_values": pixel_values,
        "image_masks": torch.ones(pixel_values.shape[:2], dtype=torch.bool, device=device),
        "input_ids": inputs["batch.observation.language.tokens"].to(device),
        "attention_mask": inputs["batch.observation.language.attention_mask"].to(device),
        "state": pad_vector(inputs["batch.observation.state"], config.max_state_dim).to(device),
    }


def _native_sample(model, observation: dict, reference: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """The prefix embeddings, every velocity and the trace of the ``zero`` schedule from the reference's noise, and the
    velocity at each of the reference's own states and times."""
    seen = {}
    hook = model.text_layers[0].register_forward_pre_hook(lambda _module, args: seen.update(prefix=args[0]))
    velocities = []
    with torch.no_grad():
        conditioning = model.encode_observation(observation)
        hook.remove()

        def velocity_fn(x, tau):
            velocities.append(model.velocity(x, tau, conditioning))
            return velocities[-1]

        trace = sample_flow_trace(velocity_fn, model.config.native_schedule, reference["noise"].to(device))
        at_reference = [
            model.velocity(state.to(device), time.expand(state.shape[0]).to(device), conditioning)
            for state, time in zip(reference["x"][:-1], reference["timesteps"], strict=True)
        ]
    return {
        "prefix": seen["prefix"],
        "v": torch.stack(velocities),
        "step_v": torch.stack(at_reference),
        "trace": trace,
    }


@gpu_test_main(exact_world_size=1, prefix="smolvla_upstream_parity", partial_state=False)
def run(ctx) -> dict:
    reference_dir = Path(env_str("HALO_TEST_SMOLVLA_REFERENCE") or "")
    if not (reference_dir / "manifest.json").is_file():
        _skip("set HALO_TEST_SMOLVLA_REFERENCE to a directory written by smolvla_upstream_reference.py")
    try:
        release_dir = snapshot_download(RELEASE_REPO, revision=RELEASE_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        _skip(f"{RELEASE_REPO}@{RELEASE_REVISION} is not in the local Hub cache")
    manifest = json.loads((reference_dir / "manifest.json").read_text())
    instruction = manifest["checks"]["source_episode"]["task_language"]
    # lerobot's evaluation benchmarks cuDNN's convolution algorithms; the references were captured that way.
    torch.backends.cudnn.benchmark = True
    models = {
        dtype: load_release(release_dir, dtype=dtype, device=ctx.device).eval() for dtype in (None, torch.float32)
    }
    tokenizer = load_smolvla_tokenizer()
    config = models[None].config
    checks, metrics = {}, {}

    for step in manifest["observation_steps"]:
        tag = f"step{step:02d}"
        inputs = load_file(reference_dir / f"obs_{tag}_inputs.safetensors")

        def preprocessing_matches() -> None:
            ids, mask = tokenize_instructions(tokenizer, [instruction], config.tokenizer_max_length)
            assert torch.equal(ids, inputs["batch.observation.language.tokens"]), ids
            assert torch.equal(mask, inputs["batch.observation.language.attention_mask"]), mask
            state = normalize_mean_std(
                inputs["env_processed.observation.state"], config.state_stats, config.normalization_eps
            )
            assert torch.equal(state, inputs["batch.observation.state"]), _max_diff(
                state, inputs["batch.observation.state"]
            )
            for index, camera in enumerate(config.camera_names):
                # LIBERO's environment processor turns both frames 180 degrees before the policy reads them.
                frames = frames_to_unit_range(inputs[f"raw.pixels.{camera}"][None].flip(1, 2))
                assert torch.equal(frames, inputs[f"batch.observation.images.{camera}"]), camera
                pixels = pixel_values_from_frames(frames.to(ctx.device), config.vision_config.image_size)
                metrics[f"{tag}_pixels{index}_max_diff"] = diff = _max_diff(pixels, inputs[f"prepared.image{index}"])
                assert diff == 0.0, f"{camera} pixels differ by {diff:.3e}"

        record_check(checks, f"{tag}_preprocessing_matches", preprocessing_matches)

        references = {name: load_file(reference_dir / f"obs_{tag}_{name}.safetensors") for name in VARIANTS}
        native, exact = references["native_highest"], references["fp32_highest"]
        # A bf16 port is held to bf16's own noise at this observation: how far lerobot's bf16 run sits from its fp32
        # one. At one velocity call that is measured where both share their input, the first state; two bf16 calls
        # each that far from the fp32 one may sit twice as far apart.
        bounds = {
            "native": {
                "prefix": _max_diff(native["prefix_embs"], exact["prefix_embs"]),
                "step_v": 2 * _max_diff(native["v"][0], exact["v"][0]),
                "v": _max_diff(native["v"], exact["v"]),
                "x": _max_diff(native["x"], exact["x"]),
                "chunk": _max_diff(native["action_chunk_unnormalized"], exact["action_chunk_unnormalized"]),
            },
            "fp32": {
                "prefix": FP32_PREFIX_RELATIVE_TOLERANCE * float(exact["prefix_embs"].abs().max()),
                "step_v": FP32_STEP_TOLERANCE,
                "v": FP32_TOLERANCE,
                "x": FP32_TOLERANCE,
                "chunk": FP32_TOLERANCE,
            },
        }
        for name, (dtype, tf32) in VARIANTS.items():
            reference, model = references[name], models[dtype]
            _set_tf32(tf32)
            log(f"  {tag} {name}: fp32 matmul precision {torch.get_float32_matmul_precision()}")
            sample = _native_sample(model, _observation(model, inputs, ctx.device), reference, ctx.device)
            _set_tf32(False)
            trace = sample["trace"]
            found = {
                "prefix": _max_diff(sample["prefix"], reference["prefix_embs"]),
                "step_v": _max_diff(sample["step_v"], reference["v"]),
                "v": _max_diff(sample["v"], reference["v"]),
                "x": _max_diff(trace.states.transpose(0, 1), reference["x"]),
                "chunk": _max_diff(model.decode_actions(trace.states[:, -1]), reference["action_chunk_unnormalized"]),
            }
            metrics.update({f"{tag}_{name}_{key}_max_diff": value for key, value in found.items()})
            bound = bounds["fp32" if dtype == torch.float32 else "native"]

            def sampler_matches(found=found, bound=bound, trace=trace, reference=reference) -> None:
                assert torch.equal(trace.times[:-1], reference["timesteps"]), (trace.times, reference["timesteps"])
                assert all(found[key] <= bound[key] for key in bound), (found, bound)

            record_check(checks, f"{tag}_{name}_sampler_matches", sampler_matches)
        metrics.update({f"{tag}_native_bound_{key}": value for key, value in bounds["native"].items()})

    def stochastic_trace_rescores_to_ratio_one() -> None:
        model = models[None]
        inputs = load_file(reference_dir / f"obs_step{manifest['observation_steps'][0]:02d}_inputs.safetensors")
        observation = _observation(model, inputs, ctx.device)
        generator = torch.Generator(ctx.device).manual_seed(0)
        noise = torch.randn(4, config.chunk_size, config.max_action_dim, generator=generator, device=ctx.device)
        observation = {key: value.expand(4, *value.shape[1:]) for key, value in observation.items()}
        with torch.no_grad():
            sampled = model.encode_observation(observation)
            trace = sample_flow_trace(
                lambda x, tau: model.velocity(x, tau, sampled), STOCHASTIC_SCHEDULE, noise, generator
            )
            fresh = model.encode_observation(observation)
            rescored = rescore_flow_trace(
                lambda x, tau: model.velocity(x, tau, fresh), trace, STOCHASTIC_SCHEDULE
            ).log_densities
        assert torch.equal(rescored, trace.log_densities), _max_diff(rescored, trace.log_densities)
        # lerobot's trainable set: the expert, the state projection and the action and time projections.
        for module in (model.vision_model, model.connector, model.embed_tokens, model.text_layers):
            module.requires_grad_(False)
        trained = model.encode_observation(observation)
        graded = rescore_flow_trace(
            lambda x, tau: model.velocity(x, tau, trained), trace, STOCHASTIC_SCHEDULE
        ).log_densities
        metrics["grad_rescore_log_ratio_max_abs"] = float(path_log_ratio(graded, trace.log_densities).abs().max())
        graded.sum().backward()
        assert torch.equal(graded.detach(), trace.log_densities), metrics["grad_rescore_log_ratio_max_abs"]
        assert (
            model.state_proj.weight.grad.abs().sum() > 0
            and model.expert_layers[-1].mlp.down_proj.weight.grad.abs().sum() > 0
        )
        assert model.text_layers[0].self_attn.q_proj.weight.grad is None

    record_check(checks, "stochastic_trace_rescores_to_ratio_one", stochastic_trace_rescores_to_ratio_one)
    for name, value in metrics.items():
        log(f"  {name}: {value:.4e}")
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
