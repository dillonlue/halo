"""Parameter grouping: the weight-decay split every toolkit optimizer builds from, the tensor-type split a stock
optimizer needs under FSDP2 + EP, and the split that gives some parameters settings of their own."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torch.nn import Parameter

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def decay_groups(
    named_parameters: Iterable[tuple[str, Parameter]],
    decay_parameters: Collection[str] | None,
    weight_decay: float,
    *,
    keep_empty: bool = False,
) -> list[dict[str, Any]]:
    """``[decay group, no-decay group]`` with names under torch's ``param_names`` key, which SR optimizers key noise
    by. ``keep_empty`` keeps an empty group, as the group count defines the index space of a saved optimizer state and
    of a scheduler's per-group updates."""
    decay_names = None if decay_parameters is None else set(decay_parameters)
    decay: list[tuple[str, Parameter]] = []
    no_decay: list[tuple[str, Parameter]] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        (decay if decay_names is None or name in decay_names else no_decay).append((name, param))

    return [
        {
            "params": [param for _, param in named],
            "param_names": [name for name, _ in named],
            "weight_decay": group_decay,
        }
        for named, group_decay in ((decay, weight_decay), (no_decay, 0.0))
        if named or keep_empty
    ]


def build_tensor_type_grouped_optimizer(
    model: torch.nn.Module,
    args: Any,
    decay_parameters: Sequence[str],
    get_optimizer_cls_and_kwargs: Callable[[Any, torch.nn.Module], tuple[type, dict]],
):
    """The args' optimizer over groups split by (weight decay, dtype, tensor type). FSDP2 params are DTensors and
    FSDP-ignored EP params plain tensors, which one foreach/fused update cannot mix. foreach stays off, since torch
    refuses it beside fused."""
    decay_names = set(decay_parameters)
    groups: dict[tuple, list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = args.weight_decay if n in decay_names else 0.0
        groups.setdefault((wd, p.dtype, isinstance(p, DTensor)), []).append(p)

    optimizer_cls, optimizer_kwargs = get_optimizer_cls_and_kwargs(args, model)
    optimizer_kwargs.pop("foreach", None)
    fused = bool(optimizer_kwargs.pop("fused", False))
    grouped = [
        {"params": params, "weight_decay": wd, "foreach": False, "fused": fused}
        for (wd, _dtype, _is_dt), params in groups.items()
    ]
    # Factory-style optimizers (GaLore/LOMO/layerwise) couple kwargs to the model; forwarding would bind params twice.
    coupled = {"params", "model", "optimizer_dict"} & set(optimizer_kwargs)
    if coupled:
        raise ValueError(
            f"optim={getattr(args, 'optim', None)!r} builds with model-coupled kwargs "
            f"{sorted(coupled)}, which the tensor-type-grouped split cannot forward — pick a "
            f"plain optimizer for fp32_non_ep_params."
        )
    optimizer = optimizer_cls(grouped, **optimizer_kwargs)

    if is_global_main_process():
        for (wd, dtype, is_dt), params in groups.items():
            count = sum(p.numel() for p in params)
            logger.info(
                f"  Optimizer group: {dtype} {'DTensor' if is_dt else 'Tensor'}, wd={wd}, {count / 1e6:.1f}M params, "
                f"{'fused' if fused else 'single-tensor'}"
            )
    return optimizer


def split_param_groups(optimizer: torch.optim.Optimizer, params: Iterable[Parameter], **settings: Any) -> set[int]:
    """Move ``params`` out of each group of a freshly built ``optimizer`` into a sibling group that keeps that group's
    settings but ``settings`` (a learning rate of their own, say), names included under ``param_names``, and return
    the ids of the parameters moved. A group left empty stays, as the group count defines the index space of a saved
    optimizer state. Raises on an optimizer whose ``param_groups`` is a property over optimizers of its own (Muon's
    scalar AdamW), where an added group would step under neither."""
    if isinstance(getattr(type(optimizer), "param_groups", None), property):
        raise ValueError(
            f"{type(optimizer).__name__} exposes param_groups as a view over optimizers of its own, so a group split "
            "off it would never step; give these parameters their settings under an optimizer that owns its groups, "
            "such as AdamW"
        )
    moved = {id(param) for param in params}
    taken_ids: set[int] = set()
    for group in list(optimizer.param_groups):
        taken = {index for index, param in enumerate(group["params"]) if id(param) in moved}
        if not taken:
            continue
        taken_ids |= {id(group["params"][index]) for index in taken}
        sibling = {key: value for key, value in group.items() if key not in ("params", "param_names")} | settings
        for key in ("params", "param_names"):
            if key in group:
                entries = group[key]
                sibling[key] = [entry for index, entry in enumerate(entries) if index in taken]
                group[key] = [entry for index, entry in enumerate(entries) if index not in taken]
        optimizer.add_param_group(sibling)
    return taken_ids
