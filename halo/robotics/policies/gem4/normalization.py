"""The BOUNDS_Q99 statistics GEM-4-VLA normalizes with, taken from a dataset's rows as upstream takes them."""

import numpy as np
import torch

from halo.robotics.datasets.normalization_statistics import percentile_bounds
from halo.robotics.policies.normalization import BoundsQ99


def compute_bounds_q99(values: np.ndarray | torch.Tensor, mask: tuple[bool, ...] | None = None) -> BoundsQ99:
    """The bounds of ``values`` ``[N, D]`` (every action or proprio row of a dataset), the percentiles interpolated in
    float32 by :func:`percentile_bounds`; ``mask`` defaults to normalizing every dimension."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    q01, q99 = percentile_bounds(array, interpolation=np.float32)
    mask = tuple(True for _ in range(q01.shape[0])) if mask is None else tuple(mask)
    return BoundsQ99(q01=tuple(q01.astype(np.float32).tolist()), q99=tuple(q99.astype(np.float32).tolist()), mask=mask)
