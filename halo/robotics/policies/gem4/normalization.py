"""GEM-4-VLA's BOUNDS_Q99 normalization of actions and proprio: each masked dimension maps its 1st..99th percentile
range onto [-1, 1] and clips, and an unmasked one (a binary gripper) passes through unchanged."""

from dataclasses import dataclass

import numpy as np
import torch

_MIN_SPAN = 1e-8


@dataclass(frozen=True)
class BoundsQ99:
    """Per-dimension 1st and 99th percentiles, and which dimensions are normalized."""

    q01: tuple[float, ...]
    q99: tuple[float, ...]
    mask: tuple[bool, ...]

    def __post_init__(self):
        if not len(self.q01) == len(self.q99) == len(self.mask):
            raise ValueError(
                f"BoundsQ99 needs one q01, q99 and mask entry per dimension, got {len(self.q01)}, {len(self.q99)} "
                f"and {len(self.mask)}"
            )

    @classmethod
    def from_stats_block(cls, block: dict) -> "BoundsQ99":
        """Read an ``action`` or ``proprio`` block of a ``dataset_statistics.json`` or the release's ``norm_stats``;
        a block without ``mask`` normalizes every dimension."""
        q01 = tuple(float(v) for v in block["q01"])
        mask = tuple(bool(v) for v in block.get("mask", [True] * len(q01)))
        return cls(q01=q01, q99=tuple(float(v) for v in block["q99"]), mask=mask)

    def _tensors(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if like.shape[-1] != len(self.q01):
            raise ValueError(f"BoundsQ99 holds {len(self.q01)} dimensions, got a last dimension of {like.shape[-1]}")
        q01 = torch.tensor(self.q01, dtype=like.dtype, device=like.device)
        q99 = torch.tensor(self.q99, dtype=like.dtype, device=like.device)
        return q01, q99, torch.tensor(self.mask, device=like.device)


def compute_bounds_q99(values: np.ndarray | torch.Tensor, mask: tuple[bool, ...] | None = None) -> BoundsQ99:
    """The bounds of ``values`` ``[N, D]`` (every action or proprio row of a dataset), quantiles taken in fp32 as
    upstream takes them; ``mask`` defaults to normalizing every dimension."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"compute_bounds_q99 needs a non-empty [N, D] array, got shape {array.shape}")
    array = array.astype(np.float32)
    mask = tuple(True for _ in range(array.shape[1])) if mask is None else tuple(mask)
    q01 = np.quantile(array, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(array, 0.99, axis=0).astype(np.float32)
    return BoundsQ99(q01=tuple(q01.tolist()), q99=tuple(q99.tolist()), mask=mask)


def normalize(values: torch.Tensor, bounds: BoundsQ99, *, clip: bool = True) -> torch.Tensor:
    """``2 (x - q01) / (q99 - q01) - 1`` on the masked dimensions of ``values`` ``[..., D]``, clipped to [-1, 1] unless
    ``clip`` is False; unclipped, it inverts :func:`denormalize` everywhere, which recovering a Gaussian sample that
    left [-1, 1] needs."""
    q01, q99, mask = bounds._tensors(values)
    scaled = 2.0 * (values - q01) / (q99 - q01).clamp_min(_MIN_SPAN) - 1.0
    return torch.where(mask, scaled.clamp(-1.0, 1.0) if clip else scaled, values)


def denormalize(values: torch.Tensor, bounds: BoundsQ99) -> torch.Tensor:
    """The inverse of :func:`normalize` inside the clip: ``(x + 1) / 2 (q99 - q01) + q01`` on the masked dimensions."""
    q01, q99, mask = bounds._tensors(values)
    return torch.where(mask, (values + 1.0) * 0.5 * (q99 - q01) + q01, values)
