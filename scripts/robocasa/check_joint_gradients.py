#!/usr/bin/env python
"""Check a command flow policy's joint update on a few recorded decisions before a run: that it scores them at the
log-densities the worker recorded, per branch, and where its gradient goes, the norm per parameter group of the gradient
of its span tokens' summed log-likelihood, of its transitions' (planning and motor decisions apart, then together) and of
both. Prints the norms, the gaps and the failures as one JSON line, and exits 1 on any failure."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertPolicy
from halo.robotics.policies.libero_flow_families import is_command_flow_family, resolve_libero_flow_family
from halo.robotics.rl.command_flow_evaluation import CommandFlowSdeEvaluator
from halo.robotics.rl.command_flow_update_rows import (
    CommandFlowUpdateCollator,
    command_decision_kind,
    command_flow_update_rows,
)
from halo.robotics.rl.policy_evaluation import PolicyEvaluation
from halo.robotics.rl.recorded_likelihoods import recorded_numerics, recorded_sampling, verify_behavior_policy
from halo.robotics.rl.trainable_scope import apply_trainable_scope
from halo.robotics.rollouts.policy_workers import resolve_command_flow_sampling
from halo.robotics.schema import RobotTrajectory

# The parameter groups a norm is reported over, and the ones each branch's gradient must reach; a branch must reach no
# other group.
GROUPS = ("vision", "layers_below_read", "layers_from_read", "embeddings_and_head", "expert")
REACHED = {
    "command": ("vision", "layers_below_read", "layers_from_read", "embeddings_and_head"),
    "flow": ("vision", "layers_below_read", "embeddings_and_head", "expert"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="command flow expert the rollouts were sampled from")
    parser.add_argument("--store", type=Path, required=True, help="trajectory store of its rollouts")
    parser.add_argument("--policy-version", type=int, default=0, help="version the rollouts were sampled at")
    parser.add_argument(
        "--decisions",
        type=int,
        default=None,
        help="decisions checked, scored in batches of the worker's rows (default: one batch of them)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="largest norm of the joint gradient minus the sum, relative to the larger of the two (default 1e-4)",
    )
    parser.add_argument(
        "--gap-tolerance",
        type=float,
        default=ContinuousPolicyConfig.behavior_gap_tolerance,
        help="largest gap, in nats, of a scored unit to the worker's log-density (default: the update's "
        "behavior_gap_tolerance)",
    )
    parser.add_argument("--device", default="cuda", help="device of the policy (default cuda)")
    return parser.parse_args(argv)


def parameter_groups(policy: CommandFlowExpertPolicy) -> dict[str, list[nn.Parameter]]:
    """Each parameter of ``policy`` in one of :data:`GROUPS`: the text decoder's layers split at the adapter's read
    layer, its final norm with the layers past it, its embeddings with the output head, the expert, and the rest of
    the backbone, the vision tower and projector."""
    backbone = policy.backbone
    decoder = backbone.get_decoder()
    owner = {
        id(p): "embeddings_and_head"
        for module in (backbone.get_input_embeddings(), backbone.get_output_embeddings())
        for p in module.parameters()
    }
    for index, layer in enumerate(decoder.layers):
        group = "layers_below_read" if index < policy.adapter.feature_layer else "layers_from_read"
        owner.update({id(p): group for p in layer.parameters() if id(p) not in owner})
    owner.update({id(p): "layers_from_read" for p in decoder.parameters() if id(p) not in owner})
    owner.update({id(p): "expert" for p in policy.expert.parameters()})
    groups = {name: [] for name in GROUPS}
    for parameter in policy.parameters():
        groups[owner.get(id(parameter), "vision")].append(parameter)
    return groups


def chosen_decisions(trajectories: Sequence[RobotTrajectory], size: int) -> list[tuple[RobotTrajectory, int]]:
    """The first ``size`` decisions of ``trajectories``, the first of each kind (planning, motor, a span that parsed to
    nothing) leading, read from their records."""
    every = [(trajectory, index) for trajectory in trajectories for index in range(len(trajectory.decisions))]
    first = {}
    for position, (trajectory, index) in enumerate(every):
        first.setdefault(command_decision_kind(trajectory, trajectory.decisions[index]), position)
    leading = sorted(first.values())
    order = leading + [position for position in range(len(every)) if position not in first.values()]
    return [every[position] for position in order[:size]]


def _carried_span_length(trajectory: RobotTrajectory, index: int) -> int:
    """How many tokens the span a motor decision carries holds, read from the decision that sampled it; 0 for a
    decision that sampled its own."""
    source = trajectory.decisions[index].command_from
    return 0 if source is None else len(trajectory.decisions[source].output.token_ids)


def _to_device(value: Any, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {name: _to_device(item, device) for name, item in value.items()}
    return value


def _branch_masks(evaluation: PolicyEvaluation, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The ``[N, U]`` counted units of each likelihood sum the check differentiates: the span tokens (``command``),
    the transitions of planning and of motor decisions, all transitions (``flow``) and every unit (``joint``)."""
    counted, branches = evaluation.unit_mask, CommandFlowSdeEvaluator.BRANCHES
    tokens = counted & (evaluation.unit_branch == branches.index("command"))
    transitions = counted & (evaluation.unit_branch == branches.index("flow"))
    planning = batch["observations"]["span_sampled"][:, None]
    return {
        "command": tokens,
        "flow_planning": transitions & planning,
        "flow_motor": transitions & ~planning,
        "flow": transitions,
        "joint": counted,
    }


def _group_norms(groups: dict[str, list[nn.Parameter]]) -> dict[str, float]:
    """Each group's norm of the gradients its parameters hold, 0 where none reached them."""
    norms = {}
    for group, members in groups.items():
        held = [p.grad.norm() for p in members if p.grad is not None]
        norms[group] = float(torch.stack(held).norm()) if held else 0.0
    return norms


def check_joint_gradients(
    policy: CommandFlowExpertPolicy,
    batches: Sequence[dict[str, Any]],
    carried: Sequence[Sequence[int]],
    evaluator: CommandFlowSdeEvaluator,
    *,
    tolerance: float,
    gap_tolerance: float,
) -> dict[str, Any]:
    """The checks over ``batches``, each at the worker's batch shape, as ``evaluator`` scores them under ``policy``'s
    trained parameters; ``carried`` gives, per batch and row, the length of the span a motor decision carries (0
    otherwise). Each branch's gradient is accumulated in the parameters' ``grad`` and its group norms read before the
    next, so the check holds one gradient copy beside the model. It fails when a branch's largest gap to the worker's
    log-densities passes ``gap_tolerance``; when in a group the joint gradient differs from the token gradient plus the
    flow gradient by more than ``tolerance`` of the larger norm; when the token gradient misses a backbone group or
    reaches the expert, or the flow gradient misses the expert, the vision tower, the layers below the read layer or
    the embeddings, or reaches a layer at or above it; and when a motor decision's transitions send no gradient to an
    input position of the span it carries."""
    groups = {name: [p for p in members if p.requires_grad] for name, members in parameter_groups(policy).items()}
    embedded, inputs = [], []

    def keep(_module, _args, output):
        output.retain_grad()
        embedded.append(output)

    hook = policy.backbone.get_input_embeddings().register_forward_hook(keep)
    try:
        evaluations = []
        for batch in batches:
            before = len(embedded)
            evaluations.append(evaluator.evaluate(policy, batch, level="factor", with_values=False))
            inputs.append(embedded[before])
    finally:
        hook.remove()
    gaps = dict.fromkeys(CommandFlowSdeEvaluator.BRANCHES, 0.0)
    losses: dict[str, torch.Tensor] = {}
    for evaluation, batch in zip(evaluations, batches, strict=True):
        units = evaluation.unit_sums(evaluation.log_probs)
        gap = evaluation.unit_sums(evaluation.log_probs - evaluation.behavior_log_probs).detach().abs()
        for name, mask in _branch_masks(evaluation, batch).items():
            losses[name] = losses.get(name, 0) + units[mask].sum()
            if name in gaps and bool(mask.any()):
                gaps[name] = max(gaps[name], float(torch.nan_to_num(gap[mask], nan=float("inf")).max()))

    def backward(loss: torch.Tensor, *, retain: bool = True, clear: bool = True) -> None:
        if clear:
            policy.zero_grad(set_to_none=True)
            for tensor in inputs:
                tensor.grad = None
        loss.backward(retain_graph=retain)

    norms, uncarried = {}, 0
    for name in ("command", "flow_planning", "flow_motor", "flow"):
        backward(losses[name])
        norms[name] = _group_norms(groups)
        if name != "flow_motor":
            continue
        for tensor, lengths, batch in zip(inputs, carried, batches, strict=True):
            starts = batch["observations"]["attention_mask"].sum(1).tolist()
            for row, (start, length) in enumerate(zip(starts, lengths, strict=True)):
                span = None if tensor.grad is None else tensor.grad[row, start : start + length]
                uncarried += int(length > 0 and (span is None or not bool(span.any(-1).all())))
    backward(losses["joint"])
    norms["joint"] = _group_norms(groups)
    backward(-losses["command"], clear=False)
    backward(-losses["flow"], retain=False, clear=False)
    norms["joint_minus_sum"] = _group_norms(groups)
    policy.zero_grad(set_to_none=True)
    failures = [
        f"{branch}: a unit scores {gap:.3g} nats from the worker's log-density, past {gap_tolerance}"
        for branch, gap in gaps.items()
        if gap > gap_tolerance
    ]
    for group in GROUPS:
        scale = max(norms["joint"][group], norms["command"][group] + norms["flow"][group])
        if norms["joint_minus_sum"][group] > tolerance * scale:
            failures.append(
                f"{group}: the joint gradient differs from the token gradient plus the flow gradient by "
                f"{norms['joint_minus_sum'][group]:.3g}, past {tolerance} of {scale:.3g}"
            )
        for branch, reached in REACHED.items():
            if (norms[branch][group] > 0) != (group in reached):
                failures.append(
                    f"{group}: the {branch} gradient {'reaches' if group not in reached else 'does not reach'} it"
                )
    if uncarried:
        failures.append(
            f"{uncarried} motor decision(s) send no flow gradient to every input position of the span they carry"
        )
    counts = {"planning": 0, "motor": 0, "invalid": 0}
    for batch in batches:
        sampled, path, real = batch["observations"]["span_sampled"], batch["has_path"], batch["decision_mask"]
        counts["planning"] += int((sampled & path & real).sum())
        counts["motor"] += int((~sampled & real).sum())
        counts["invalid"] += int((~path & real).sum())
    return {"decisions": counts, "gaps": gaps, "norms": norms, "failures": failures}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    family = resolve_libero_flow_family(args.model)
    if not is_command_flow_family(family):
        raise SystemExit(f"{args.model} holds a {family.name!r} expert, which samples no command span")
    store = TrajectoryStore(args.store)
    trajectories = list(store)
    sampling = resolve_command_flow_sampling(recorded_sampling(trajectories))
    numerics = recorded_numerics(trajectories)
    if numerics is None:
        raise SystemExit(f"{args.store} records no inference numerics, so no batch shape reproduces its scores")
    rows_per_batch = numerics["batch_size"]
    chosen = chosen_decisions(trajectories, args.decisions or rows_per_batch)
    policy, directory = family.load(args.model, device=args.device)
    verify_behavior_policy(trajectories, None, family.numerics(policy, batch_size=rows_per_batch), required=True)
    apply_trainable_scope(policy, "full")
    binding = family.binding(str(args.model), policy, directory, store.images, store.tensors)
    collator = CommandFlowUpdateCollator(family.observations(policy, device=args.device), rows_per_batch)
    batches, carried = [], []
    for start in range(0, len(chosen), rows_per_batch):
        part = chosen[start : start + rows_per_batch]
        rows = [
            command_flow_update_rows(
                trajectory, store.tensors, binding, policy_version=args.policy_version, decisions=[i]
            )
            for trajectory, i in part
        ]
        batches.append(_to_device(collator([row for (row,) in rows]), args.device))
        lengths = [_carried_span_length(trajectory, i) for trajectory, i in part]
        carried.append(lengths + [0] * (rows_per_batch - len(part)))
    evaluator = CommandFlowSdeEvaluator(sampling, binding.fingerprints)
    receipt = check_joint_gradients(
        policy.train(), batches, carried, evaluator, tolerance=args.tolerance, gap_tolerance=args.gap_tolerance
    )
    print(json.dumps(receipt))
    return 1 if receipt["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
