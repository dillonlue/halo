"""Learning rates of their own for the parameters under given name prefixes, through the HF Trainer's
``optimizer_cls_and_kwargs``: the run's stock optimizer over HF's weight-decay split, each prefix's trainable parameters
moved into groups at its rate before the learning-rate schedule is built over them; and the check, as training begins,
that the optimizer the run stepped holds those rates, which an optimizer the toolkit builds instead never does."""

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers import Trainer, TrainerCallback, TrainingArguments

from halo.optimizers.param_groups import decay_groups, split_param_groups


class PrefixLearningRates(TrainerCallback):
    """``rates`` maps a parameter-name prefix, such as ``"expert."``, to the learning rate every trainable parameter
    named under it steps at; every other parameter steps at ``args.learning_rate``, and a schedule scales each group
    from its own rate, so a floor such as ``cosine_with_min_lr``'s ``min_lr_rate`` holds per group. Hand
    :attr:`optimizer_cls_and_kwargs` to the trainer and the object itself to its callbacks. Raises on no prefix, one
    inside another, or a rate that is not a finite number above 0."""

    def __init__(self, args: TrainingArguments, rates: Mapping[str, float]):
        nested = sorted(
            (inner, outer) for inner in rates for outer in rates if inner != outer and inner.startswith(outer)
        )
        invalid = {
            prefix: rate
            for prefix, rate in rates.items()
            if isinstance(rate, bool) or not isinstance(rate, int | float) or not (math.isfinite(rate) and rate > 0)
        }
        if not rates or nested or invalid:
            raise ValueError(
                f"PrefixLearningRates takes at least one prefix, none inside another, each at a finite rate above 0; "
                f"got {dict(rates)}, nested {nested}, invalid {invalid}"
            )
        self.args = args
        self.rates = dict(rates)

    @property
    def optimizer_cls_and_kwargs(self) -> tuple[Callable[[], Callable[..., torch.optim.Optimizer]], dict[str, Any]]:
        """The pair the Trainer takes as ``optimizer_cls_and_kwargs``: a factory, which it calls with no argument and
        calls the result on the model being trained."""
        return (lambda: self.build_optimizer), {}

    def build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """``args``' optimizer class and settings as the Trainer resolves them, over HF's weight-decay split of
        ``model``'s trainable parameters, each prefix's then moved into sibling groups at its rate. Raises on an
        optimizer the Trainer builds from the model rather than from groups, on parameters a single update cannot hold
        together (plain tensors beside DTensors, or DTensors of two meshes), and on a prefix no trainable parameter is
        named under."""
        optimizer_cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, model)
        coupled = sorted({"params", "model", "optimizer_dict"} & set(kwargs))
        if not (isinstance(optimizer_cls, type) and issubclass(optimizer_cls, torch.optim.Optimizer)) or coupled:
            raise ValueError(
                f"PrefixLearningRates builds a stock optimizer over param groups, and optim={self.args.optim!r} builds "
                f"from the model ({coupled or optimizer_cls}); pick a plain optimizer such as adamw_torch_fused"
            )
        named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        meshes = {parameter.device_mesh if isinstance(parameter, DTensor) else None for _, parameter in named}
        if len(meshes) > 1:
            raise ValueError(
                "PrefixLearningRates groups every trainable parameter under one update, and these lie on "
                f"{len(meshes)} device meshes or beside plain tensors; train them under one mesh"
            )
        # HF's own rule, the one its stock build splits by; it reads no trainer state.
        decay = Trainer.get_decay_parameter_names(None, model)
        optimizer = optimizer_cls(decay_groups(named, decay, self.args.weight_decay), **kwargs)
        for prefix, rate in self.rates.items():
            moved = [parameter for name, parameter in named if name.startswith(prefix)]
            if not moved:
                raise ValueError(
                    f"PrefixLearningRates: no trainable parameter of {type(model).__name__} is named under "
                    f"{prefix!r}; name a prefix of the parameters that train"
                )
            split_param_groups(optimizer, moved, lr=rate)
        return optimizer

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        """Raises when a trainable parameter under a prefix steps at another rate than its own, the rate each group
        started its schedule from: the run built its optimizer through a path that never calls
        :meth:`build_optimizer`, such as AdamWBF16 under ``bf16``, a toolkit-named optimizer or the tensor-type split
        of ``fp32_non_ep_params``."""
        stepped = getattr(optimizer, "optimizer", optimizer)
        started = {
            id(parameter): group.get("initial_lr", group["lr"])
            for group in stepped.param_groups
            for parameter in group["params"]
        }
        off = sorted(
            name
            for prefix, rate in self.rates.items()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name.startswith(prefix) and started.get(id(parameter)) != rate
        )
        if off:
            raise ValueError(
                f"PrefixLearningRates: {off[:3]} and {max(len(off) - 3, 0)} more step at another rate than "
                f"{self.rates}: {type(stepped).__name__} was built without these groups; train with a stock optimizer "
                "(optim adamw_torch_fused, bf16_optimizer false, fp32_non_ep_params false)"
            )
