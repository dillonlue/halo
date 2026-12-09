#!/usr/bin/env python
"""Check that the trainer scores recorded RoboCasa rollouts as the inference worker did, before any RL step.

For every sampled decision of the rollouts in ``--store``, a completion that decoded into no action included, rebuilds
the decision's input from the trajectory (it must hash to the recorded digest and render the recorded prompt ids),
recomputes the log-likelihood of the recorded output through the policy's training forward (a GEM-4 chunk at the
worker's batch size), and compares it with the log-likelihood the worker recorded. Fails when the largest gap exceeds
``--tolerance``."""

import argparse
import json
from pathlib import Path
from typing import get_args

import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.policies.chat_policy import ActionFormat, ChatPromptFormat, ChatPromptVersion
from halo.robotics.rl.recorded_likelihoods import (
    chat_token_logprobs,
    gem4_action_logprobs,
    prepare_recorded,
    recorded_numerics,
    sampled_action_std,
    sampled_decisions,
)
from halo.robotics.robocasa import ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_loading import (
    GEM4_BOUNDS_FILE,
    load_chat_policy,
    load_gem4_policy,
    read_gem4_bounds,
    resolve_chat_prompt_version,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True, choices=["chat", "gem4"], help="policy kind")
    parser.add_argument("--model", required=True, help="the checkpoint the rollouts were sampled from")
    parser.add_argument("--revision", default=None, help="Hub revision of --model")
    parser.add_argument(
        "--action-format",
        default="action_tokens",
        choices=get_args(ActionFormat),
        help="chat policies: the answer format the rollouts were collected with (action_tokens)",
    )
    parser.add_argument(
        "--prompt-version",
        type=int,
        default=None,
        choices=get_args(ChatPromptVersion),
        help="chat policies: how a decision's text parts are separated; the checkpoint's recorded version when given "
        "none, which a differing one raises against, and the default for a Hub release",
    )
    parser.add_argument("--store", type=Path, required=True, help="rollouts collected with temperature > 0")
    parser.add_argument("--device", default="cuda", help="device (default cuda)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="largest allowed |delta log-prob| (0.05)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = TrajectoryStore(args.store)
    if args.policy == "chat":
        policy, worker = load_chat_policy(
            args.model,
            args.revision,
            ChatPromptFormat(
                args.action_format,
                ROBOCASA_CAMERAS,
                ROBOCASA_STATE_KEYS,
                prompt_version=resolve_chat_prompt_version(args.model, args.prompt_version),
            ),
            store.images,
            device=args.device,
        )
    else:
        action_bounds, proprio_bounds = read_gem4_bounds(args.store / GEM4_BOUNDS_FILE)
        # Scored at the batch size and decoder precision the worker sampled with; a store that recorded none, at one
        # decision a forward, as its worker most often ran.
        numerics = recorded_numerics(store)
        policy, worker = load_gem4_policy(
            args.model,
            store.images,
            revision=args.revision,
            action_bounds=action_bounds,
            proprio_bounds=proprio_bounds,
            device=args.device,
            action_std=sampled_action_std(store),
            **(
                {"max_batch": 1}
                if numerics is None
                else {"max_batch": numerics["batch_size"], "fp32_action_decoder": numerics["fp32_action_decoder"]}
            ),
        )
    model = worker.model.eval()
    gaps = []
    with torch.no_grad():
        for trajectory in store:
            for decision, recorded in sampled_decisions(trajectory):
                output = decision.output
                prepared = prepare_recorded(policy, trajectory, decision)
                if args.policy == "chat":
                    scored = chat_token_logprobs(model, worker.processor, prepared, output.token_ids, output.sampling)
                else:
                    scored = gem4_action_logprobs(
                        model, worker.tokenizer, prepared, output.policy_actions, worker.max_batch
                    )
                gaps.append((scored.float().cpu().flatten() - recorded).abs())
    if not gaps:
        raise SystemExit(f"{args.store} holds no sampled decision with recorded log-likelihoods")
    every = torch.cat(gaps)
    report = {
        "decisions": len(gaps),
        "elements": every.numel(),
        "max_abs_gap": float(every.max()),
        "mean_abs_gap": float(every.mean()),
        "p99_abs_gap": float(every.quantile(0.99)) if every.numel() > 1 else float(every.max()),
        "tolerance": args.tolerance,
    }
    print(json.dumps(report), flush=True)
    return 0 if report["max_abs_gap"] <= args.tolerance else 1


if __name__ == "__main__":
    raise SystemExit(main())
