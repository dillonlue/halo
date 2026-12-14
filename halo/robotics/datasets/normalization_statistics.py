"""Per-dimension normalization statistics of demonstration states or actions, the fields of OpenVLA's
``dataset_statistics.json`` (mean, standard deviation, extremes, 1st and 99th percentiles), and the percentile bounds
every policy's normalizer is fitted with."""

from typing import Any

import numpy as np


def _float32_rows(values: np.ndarray) -> np.ndarray:
    rows = np.asarray(values, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError(f"normalization statistics need a non-empty [N, D] array, got shape {rows.shape}")
    return rows


def percentile_bounds(values: np.ndarray, *, interpolation: type[np.floating]) -> tuple[np.ndarray, np.ndarray]:
    """The 1st and 99th percentiles per dimension of ``values`` ``[N, D]`` rounded to float32, by numpy's linear
    method in ``interpolation`` precision, in that dtype."""
    rows = _float32_rows(values).astype(interpolation)
    return np.quantile(rows, 0.01, axis=0), np.quantile(rows, 0.99, axis=0)


def normalization_statistics(values: np.ndarray) -> dict[str, Any]:
    """The statistics of ``values`` ``[N, D]`` rounded to float32, per dimension, and ``count`` ``N``. Mean and
    population std accumulate in float32 in row order, and the percentiles interpolate in float64: over LIBERO-Object's
    rows in episode order, each reproduces GEM-4's ``meta.json`` exactly."""
    rows = _float32_rows(values)
    q01, q99 = percentile_bounds(rows, interpolation=np.float64)
    return {
        "mean": rows.mean(axis=0).tolist(),
        "std": rows.std(axis=0).tolist(),
        "min": rows.min(axis=0).tolist(),
        "max": rows.max(axis=0).tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "count": int(rows.shape[0]),
    }
