#!/usr/bin/env python
"""GEM-4-VLA's port against upstream's own forward on one LIBERO batch. ``gem4_upstream_reference.py``, run in
upstream's pinned environment, wrote the batch and upstream's outputs to the ``.npz`` that ``HALO_TEST_GEM4_REFERENCE``
names; this loads the release from the local Hub cache into the port at the reference's dtype and holds the prompt
tokens, frame transform, normalization and every stage of the forward to upstream's. Skips without either file."""

import os
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoTokenizer

from halo.env import env_str
from halo.robotics.policies.gem4.normalization import normalize
from halo.robotics.policies.gem4.processing import preprocess_frames, tokenize_instructions
from halo.robotics.policies.gem4.release import (
    GEMMA_REPO,
    GEMMA_REVISION,
    RELEASE_REPO,
    RELEASE_REVISION,
    load_release,
    release_norm_bounds,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
# Upstream's hidden states the reference records, by hidden-state index, that the head also reads.
COMPARED_LAYERS = (1, 15, 35)
# Max |port - upstream| over the 2x8x7 normalized actions in fp32, where only summation order differs: the merged LoRA
# and two torch builds' kernels. A bf16 port is held to upstream's own spread instead.
FP32_ACTION_TOLERANCE = 1e-4
# The SigLIP transform: one bicubic resize, so float32 rounding apart at most.
PIXEL_TOLERANCE = 1e-5


def _max_diff(port: torch.Tensor, reference: np.ndarray) -> float:
    return float((port.detach().float().cpu() - torch.from_numpy(reference).float()).abs().max())


def _relative_diff(port: torch.Tensor, reference: np.ndarray) -> float:
    """Max |port - upstream| over max |upstream|: a stage's error at its own scale."""
    return _max_diff(port, reference) / float(np.abs(reference).max())


def _skip(reason: str) -> None:
    log(f"SKIP: {reason}")
    sys.exit(0)


@gpu_test_main(exact_world_size=1, prefix="gem4_upstream_parity", partial_state=False)
def run(ctx) -> dict:
    reference_path = env_str("HALO_TEST_GEM4_REFERENCE") or ""
    if not os.path.isfile(reference_path):
        _skip("set HALO_TEST_GEM4_REFERENCE to an .npz written by gem4_upstream_reference.py")
    try:
        release_dir = snapshot_download(RELEASE_REPO, revision=RELEASE_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        _skip(f"{RELEASE_REPO}@{RELEASE_REVISION} is not in the local Hub cache")
    reference = np.load(reference_path)
    dtype_name = str(reference["dtype"])
    dtype = DTYPES[dtype_name]
    model, meta = load_release(release_dir, dtype=dtype, device=ctx.device)
    model.eval()
    # Upstream builds Gemma in bf16 and casts after, so its fp32 run scales token embeddings by a bf16-rounded factor.
    embed_scale = model.language_model.embed_tokens.embed_scale
    embed_scale.copy_(embed_scale.bfloat16())
    action_bounds, proprio_bounds = release_norm_bounds(meta)
    checks, metrics = {}, {}

    def prompts_match() -> None:
        tokenizer = AutoTokenizer.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)
        ids, mask = tokenize_instructions(tokenizer, list(reference["instructions"]), model.config.prompt_max_len)
        assert torch.equal(ids, torch.from_numpy(reference["prompt_input_ids"])), (ids, reference["prompt_input_ids"])
        assert torch.equal(mask, torch.from_numpy(reference["prompt_attention_mask"]))

    def frames_match() -> None:
        for camera in ("scene", "wrist"):
            pixels = preprocess_frames(torch.from_numpy(reference[f"{camera}_frames"]))
            metrics[f"{camera}_pixels_max_diff"] = diff = _max_diff(pixels, reference[f"{camera}_image"])
            assert diff <= PIXEL_TOLERANCE, f"{camera} pixels differ by {diff:.3e}"

    def normalization_matches() -> None:
        proprio = normalize(torch.from_numpy(reference["raw_proprio"]), proprio_bounds)
        actions = normalize(torch.from_numpy(reference["raw_actions"]), action_bounds)
        assert torch.equal(proprio, torch.from_numpy(reference["proprio"]))
        assert torch.equal(actions, torch.from_numpy(reference["target_action"]))

    record_check(checks, "prompt_tokens_match", prompts_match)
    record_check(checks, "frames_match", frames_match)
    record_check(checks, "normalization_matches", normalization_matches)

    seen: dict[str, list] = {"vision": [], "language": [], "head": []}
    hooks = [
        model.vision_model.register_forward_hook(lambda _m, _i, out: seen["vision"].append(out.hidden_states[-2])),
        model.language_model.register_forward_hook(lambda _m, _i, out: seen["language"].append(out.hidden_states)),
        model.action_head.register_forward_hook(lambda _m, _i, out: seen["head"].append(out)),
    ]
    count = len(reference["instructions"])
    with torch.no_grad():
        output = model(
            scene_image=torch.from_numpy(reference["scene_image"]).to(ctx.device, dtype),
            wrist_image=torch.from_numpy(reference["wrist_image"]).to(ctx.device, dtype),
            prompt_input_ids=torch.from_numpy(reference["prompt_input_ids"]).to(ctx.device),
            prompt_attention_mask=torch.from_numpy(reference["prompt_attention_mask"]).to(ctx.device),
            proprio=torch.from_numpy(reference["proprio"]).to(ctx.device, dtype),
            domain_id=torch.full((count,), int(reference["domain_id"]), device=ctx.device),
            wrist_mask=torch.ones(count, dtype=torch.bool, device=ctx.device),
            actions=torch.from_numpy(reference["target_action"]).to(ctx.device, dtype),
            action_mask=torch.from_numpy(reference["action_mask"]).to(ctx.device),
        )
    for hook in hooks:
        hook.remove()

    metrics["scene_features_relative_diff"] = _relative_diff(seen["vision"][0], reference["scene_features"])
    metrics["wrist_features_relative_diff"] = _relative_diff(seen["vision"][1], reference["wrist_features"])
    for layer in COMPARED_LAYERS:
        hidden = seen["language"][0][layer]
        metrics[f"hidden_{layer}_relative_diff"] = _relative_diff(hidden, reference[f"hidden_{layer}"])
    metrics["head_hidden_relative_diff"] = _relative_diff(seen["head"][0], reference["head_hidden"])
    metrics["actions_max_diff"] = _max_diff(output.mean_actions, reference["actions"])
    metrics["actions_vs_upstream_merged_max_diff"] = _max_diff(output.mean_actions, reference["merged_actions"])
    metrics["upstream_merged_vs_unmerged_max_diff"] = float(
        np.abs(reference["merged_actions"] - reference["actions"]).max()
    )
    metrics["upstream_repeat_max_diff"] = float(np.abs(reference["repeat_actions"] - reference["actions"]).max())
    metrics["loss"] = float(output.loss)
    metrics["upstream_loss"] = float(reference["loss"])
    for name, value in metrics.items():
        log(f"  {dtype_name} {name}: {value:.4e}")

    def actions_match() -> None:
        # In bf16, rounding the merged LoRA once per weight moves upstream's own actions as far as any kernel does:
        # the port may sit no further from upstream than upstream merged sits from upstream unmerged.
        tolerance = FP32_ACTION_TOLERANCE if dtype_name == "fp32" else metrics["upstream_merged_vs_unmerged_max_diff"]
        assert metrics["actions_max_diff"] <= tolerance, f"actions differ by {metrics['actions_max_diff']:.3e}"
        assert abs(metrics["loss"] - metrics["upstream_loss"]) <= tolerance, (
            metrics["loss"],
            metrics["upstream_loss"],
        )

    record_check(checks, f"{dtype_name}_actions_match_upstream", actions_match)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
