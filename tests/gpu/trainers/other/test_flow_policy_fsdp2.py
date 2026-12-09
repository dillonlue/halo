#!/usr/bin/env python
"""Flow-SDE GRPO of a tiny SmolVLA or flow-expert policy through ContinuousPolicyTrainer on one GPU and on two under
FSDP2: the wrapped forward receives the velocity's noisy actions and times in fp32, paths sampled at the update's
numerics score at ratio 1 with no gap to their recorded densities, and both runs sample the same paths.

Under ``--precision frozen_trunk`` (the trunk frozen in bf16, the action expert and its projections trained in fp32
under fp32 AdamW, the expert's shard groups fp32 alone) both steps log the same loss and gradient norm on one GPU and
on two. Under ``bf16`` (the whole policy bf16) the first step does; the second step's gaps are reported, not held:
one GPU accumulates its two micro-batches' bf16 gradients in bf16 where two reduce theirs in fp32, so their first
updates round apart.

    HALO_TEST_NPROC=2 python tests/gpu/trainers/other/test_flow_policy_fsdp2.py --policy smolvla --precision bf16
"""

import argparse
import json
import sys
from pathlib import Path

from tests.common.entry_scripts import run_launch
from tests.common.harness import gpu_test_main
from tests.common.ports import free_port
from tests.common.rank_log import log

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--policy", choices=("smolvla", "flow_expert"), required=True)
parser.add_argument("--precision", choices=("bf16", "frozen_trunk"), required=True)
ARGS = parser.parse_args()
# fp32 trainables on one GPU against two: their losses and gradients sum one batch in another order.
FP32_RTOL = 1e-5


def _relative_gap(first: float, second: float) -> float:
    return abs(first - second) / max(abs(first), abs(second), 1e-12)


@gpu_test_main(prefix="flow_policy_fsdp2", partial_state=False, process_group=False)
def run(ctx):
    out = Path(ctx.output_dir)
    checks, results = {}, {}
    for world in (1, 2):
        argv = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={world}",
            f"--master_port={free_port()}",
            "-m",
            "tests.common.flow_policy_fsdp2",
            "--policy",
            ARGS.policy,
            "--precision",
            ARGS.precision,
            "--out",
            str(out),
        ]
        log(f"{ARGS.policy}: two steps on {world} GPU(s)")
        checks[f"{world}_gpu_run_exits_cleanly"] = run_launch(argv).returncode == 0
        if not checks[f"{world}_gpu_run_exits_cleanly"]:
            return {"checks": checks}
        results[world] = json.loads((out / f"world{world}.json").read_text())
    one, two = results[1], results[2]
    log(f"{ARGS.policy}: one GPU {one['history']}; two GPUs {two['history']}")
    sample_gap = max(
        abs(a - b)
        for first, second in zip(one["rollout_log_probs"], two["rollout_log_probs"], strict=True)
        for a, b in zip(first, second, strict=True)
    )
    (first_one, second_one), (first_two, second_two) = one["history"], two["history"]
    checks["two_gpus_wrap_the_policy_in_fsdp2"] = two["wrapped"].startswith("FSDP")
    checks["velocity_inputs_reach_the_wrapped_forward_in_fp32"] = all(
        run["received"] == ["torch.float32"] for run in (one, two)
    )
    checks["just_sampled_paths_score_at_ratio_1"] = all(
        (run["history"][0]["ratio"], run["history"][0]["rollout_gap"]) == (1.0, 0.0) for run in (one, two)
    )
    checks["one_and_two_gpus_sample_the_same_paths"] = sample_gap == 0.0
    second_gaps = {
        name: _relative_gap(second_one[name], second_two[name]) for name in ("loss", "grad_norm", "policy_loss")
    }
    if ARGS.precision == "bf16":
        checks["one_and_two_gpus_log_one_first_step"] = all(
            first_one[name] == first_two[name] for name in ("loss", "grad_norm", "policy_loss")
        )
    else:
        checks["trainables_are_fp32_under_fp32_adamw"] = all(
            run["trainable_dtypes"] == ["torch.float32"] and run["optimizer"] == "AdamW" for run in (one, two)
        )
        first_gaps = [_relative_gap(first_one[name], first_two[name]) for name in second_gaps]
        checks["one_and_two_gpus_log_both_steps_alike"] = max(*first_gaps, *second_gaps.values()) < FP32_RTOL
    return {
        "checks": checks,
        "metrics": {
            "sample_gap": sample_gap,
            **{f"second_{name}_relative_gap": gap for name, gap in second_gaps.items()},
        },
    }


if __name__ == "__main__":
    run()
