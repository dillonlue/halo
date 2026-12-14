#!/usr/bin/env python
"""Write a native flow policy's RL starting checkpoint: ``--model`` with the parameters its update trains,
``--trainable-scope`` (the action expert unless set), stored in fp32 and the rest as they were. Rounds sample from and
update this checkpoint, so the worker draws at the numerics the update trains at; the release's bf16 expert would take
whole-ulp steps. A flow expert libero_flow_sft.py saved already stores its heads in fp32."""

import argparse
import json
from pathlib import Path
from typing import get_args

from halo.checkpoint.config_export import finalize_exported_config
from halo.configs.robotics import RobotTrainableScope
from halo.robotics.rl.policy_bindings import resolve_flow_loading, resolve_rl_binding
from halo.robotics.rl.trainable_scope import apply_fp32_to_scope


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy", required=True, help="the native flow policy's model, as a recipe's policy names it (smolvla)"
    )
    parser.add_argument("--model", required=True, help="Hub id or checkpoint directory to start from")
    parser.add_argument(
        "--trainable-scope",
        default="action_expert",
        choices=get_args(RobotTrainableScope),
        help="what the update trains, stored in fp32 (default action_expert)",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory the checkpoint is saved to")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    binding = resolve_rl_binding(args.policy, action_expert="native_flow")
    policy, loaded = resolve_flow_loading(binding).load(args.model, device="cpu")
    cast = apply_fp32_to_scope(policy, args.trainable_scope)
    policy.save_pretrained(args.out)
    finalize_exported_config(policy.config, str(args.out), source=str(loaded))
    dtypes: dict[str, int] = {}
    for parameter in policy.parameters():
        name = str(parameter.dtype).removeprefix("torch.")
        dtypes[name] = dtypes.get(name, 0) + parameter.numel()
    print(json.dumps({"model": str(loaded), "out": str(args.out), "cast_to_fp32": cast, "parameter_dtypes": dtypes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
