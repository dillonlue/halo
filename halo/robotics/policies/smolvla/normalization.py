"""SmolVLA's MEAN_STD normalization of the state and unnormalization of the actions, in fp32 as lerobot's normalizer
and unnormalizer processor steps compute them."""

import torch


def _stats_tensors(stats: dict, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``mean`` and ``std`` on ``like``'s device; raises unless both match its last dimension."""
    if stats is None:
        raise ValueError("SmolVLAConfig carries no MEAN_STD statistics: load the policy from its release")
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=like.device)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=like.device)
    if like.shape[-1:] != mean.shape or mean.shape != std.shape:
        raise ValueError(
            f"MEAN_STD statistics of {tuple(mean.shape)} values do not fit a last dimension of {like.shape[-1]}"
        )
    return mean, std


def normalize_mean_std(values: torch.Tensor, stats: dict, eps: float) -> torch.Tensor:
    """``(x - mean) / (std + eps)`` over the last dimension, in fp32."""
    mean, std = _stats_tensors(stats, values)
    return (values.float() - mean) / (std + eps)


def unnormalize_mean_std(values: torch.Tensor, stats: dict) -> torch.Tensor:
    """``x·std + mean`` over the last dimension, in fp32; lerobot's inverse leaves ``eps`` out."""
    mean, std = _stats_tensors(stats, values)
    return values.float() * std + mean
