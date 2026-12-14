"""The parameters a flow policy's RL update trains: its action expert, the modules its class names in
``ACTION_EXPERT_MODULES``, beside a frozen trunk; the trunk, its other top-level modules, beside a frozen expert; or the
whole policy. Each trains in fp32, as the checkpoint stores it: a bf16 optimizer step moves a weight by a whole bf16 ulp
or not at all, and a transition's density, summed over every action coordinate, turns those jumps into nats."""

import torch
from torch import nn
from transformers import TrainingArguments

from halo.optimizers.prefix_learning_rates import PrefixLearningRates


def _scope_modules(policy: nn.Module, scope: str) -> list[nn.Module]:
    if scope == "full":
        return [policy]
    expert = type(policy).ACTION_EXPERT_MODULES
    if scope == "action_expert":
        return [getattr(policy, name) for name in expert]
    if scope == "backbone":
        return [module for name, module in policy.named_children() if name not in expert]
    raise ValueError(f"trainable_scope {scope!r} is not 'action_expert', 'backbone' or 'full'")


def apply_trainable_scope(policy: nn.Module, scope: str) -> None:
    """Trains ``scope`` of ``policy`` and freezes the rest. Raises, changing nothing, unless every parameter of
    ``scope`` is stored in fp32."""
    trained = {id(p): name for module in _scope_modules(policy, scope) for name, p in module.named_parameters()}
    stored = sorted({str(p.dtype) for p in policy.parameters() if id(p) in trained and p.dtype != torch.float32})
    if stored:
        raise ValueError(
            f"trainable_scope {scope!r} holds {stored} parameters, which a bf16 optimizer step moves by whole ulps: "
            "store the scope in fp32 with prepare_flow_rl.py, then sample from and update that checkpoint"
        )
    for parameter in policy.parameters():
        parameter.requires_grad_(id(parameter) in trained)


def build_expert_learning_rates(
    policy: nn.Module, args: TrainingArguments, rate: float | None
) -> PrefixLearningRates | None:
    """The learning rates that step ``policy``'s action expert, the modules its class names in
    ``ACTION_EXPERT_MODULES``, at ``rate`` beside the rest at ``args.learning_rate``; None without a rate."""
    if rate is None:
        return None
    return PrefixLearningRates(args, {f"{name}.": rate for name in type(policy).ACTION_EXPERT_MODULES})


def apply_fp32_to_scope(policy: nn.Module, scope: str) -> int:
    """Casts every floating parameter and buffer of ``scope`` to fp32; returns how many parameters changed dtype."""
    cast = 0
    for module in _scope_modules(policy, scope):
        cast += sum(p.dtype != torch.float32 for p in module.parameters() if p.is_floating_point())
        module.float()
    return cast
