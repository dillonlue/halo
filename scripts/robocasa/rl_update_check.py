#!/usr/bin/env python
"""Take one GRPO update on recorded RoboCasa rollouts and check that it moved the policy toward its advantages.

Groups the rollouts in ``--store`` by episode (every member must share the recorded initial state), scores each
episode with the ``--reward`` terms, takes group-relative advantages with Halo's own GRPO function, and applies one
AdamW step to the parameters matching ``--trainable`` on the clipped surrogate. Token policies score their sampled
tokens, a completion that decoded into no action included; GEM-4 scores its Gaussian action elements. It then
rescores the same decisions and fails unless the advantage-weighted change of their log-likelihoods is positive.
This is a check of the objective and the likelihoods, single-process; training runs through Halo's trainers."""

import argparse
import json
import re
from pathlib import Path
from typing import get_args

import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.policies.chat_policy import ActionFormat, ChatPromptFormat, ChatPromptVersion
from halo.robotics.rl.episode_rewards import episode_reward
from halo.robotics.rl.recorded_likelihoods import (
    chat_token_logprobs,
    gem4_action_logprobs,
    prepare_recorded,
    recorded_numerics,
    sampled_action_std,
    sampled_decisions,
)
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.robocasa import ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_loading import (
    GEM4_BOUNDS_FILE,
    load_chat_policy,
    load_gem4_policy,
    read_gem4_bounds,
    resolve_chat_prompt_version,
)
from halo.trainers.grpo.objective.advantages import group_relative_advantages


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
    parser.add_argument(
        "--store", type=Path, required=True, help="grouped rollouts (collect_rollouts.py --group-size)"
    )
    parser.add_argument("--reward", action="append", required=True, help="term=weight, once per reward term")
    parser.add_argument("--trainable", required=True, help="regex over parameter names the step updates")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (1e-4; bf16 weights round less)")
    parser.add_argument("--clip", type=float, default=0.2, help="ratio clip epsilon (0.2)")
    parser.add_argument("--device", default="cuda", help="device (default cuda)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = TrajectoryStore(args.store)
    weights = {item.split("=")[0]: float(item.split("=")[1]) for item in args.reward}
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
    pattern = re.compile(args.trainable)
    trainable = [p for name, p in model.named_parameters() if pattern.search(name)]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(bool(pattern.search(name)))
    if not trainable:
        raise SystemExit(f"--trainable {args.trainable!r} matches no parameter")

    try:
        groups = group_rollouts(store)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    rewards = torch.tensor([episode_reward(t, weights) for members in groups for t in members])
    advantages = group_relative_advantages(rewards, len(groups[0]), scale_rewards="group")
    if not advantages.abs().gt(0).any():
        raise SystemExit(f"every group tied on rewards {rewards.tolist()}: no advantage to learn from")
    samples = []
    for trajectory, advantage in zip((t for members in groups for t in members), advantages.tolist(), strict=True):
        for decision, recorded in sampled_decisions(trajectory):
            if advantage != 0:
                samples.append((trajectory, decision, advantage, recorded))

    def score(trajectory, decision):
        prepared = prepare_recorded(policy, trajectory, decision)
        output = decision.output
        if args.policy == "chat":
            return chat_token_logprobs(model, worker.processor, prepared, output.token_ids, output.sampling).flatten()
        return gem4_action_logprobs(
            model, worker.tokenizer, prepared, output.policy_actions, worker.max_batch
        ).flatten()

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    elements = sum(old.numel() for *_, old in samples)
    total_loss, before = 0.0, []
    for trajectory, decision, advantage, old in samples:
        new = score(trajectory, decision)
        before.append(new.detach().cpu())
        ratio = (new - old.to(new.device)).exp()
        surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - args.clip, 1 + args.clip) * advantage)
        loss = -surrogate.sum() / elements
        loss.backward()
        total_loss += float(loss)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1e9))
    snapshot = [p.detach().clone() for p in trainable]
    optimizer.step()
    changed = sum(int(not torch.equal(p, s)) for p, s in zip(trainable, snapshot, strict=True))
    with torch.no_grad():
        after = [score(t, d).cpu() for t, d, *_ in samples]
    weighted_change = sum(
        advantage * float((a - b).sum()) for (_, _, advantage, _), a, b in zip(samples, after, before, strict=True)
    )
    receipt = {
        "groups": len(groups),
        "group_size": len(groups[0]),
        "rewards": rewards.tolist(),
        "advantages": [round(a, 4) for a in advantages.tolist()],
        "decisions": len(samples),
        "elements": elements,
        "loss": total_loss,
        "grad_norm": grad_norm,
        "trainable_tensors": len(trainable),
        "tensors_changed": changed,
        "advantage_weighted_logprob_change": weighted_change,
        "first_ratio_gap": float((before[0] - samples[0][3]).abs().max()),
    }
    print(json.dumps(receipt), flush=True)
    return 0 if changed and weighted_change > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
