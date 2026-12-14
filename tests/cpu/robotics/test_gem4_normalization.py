"""BOUNDS_Q99 normalization of actions and proprio: the 1st..99th percentile range maps onto [-1, 1] and clips, an
unmasked dimension passes through, denormalize inverts inside the clip, and the bounds are the data's quantiles."""

import numpy as np
import pytest
import torch

from halo.robotics.policies.gem4.normalization import compute_bounds_q99
from halo.robotics.policies.normalization import BoundsQ99, denormalize, normalize

BOUNDS = BoundsQ99(q01=(-2.0, 0.0, 1.0), q99=(2.0, 1.0, 1.0), mask=(True, False, True))


def test_normalize_maps_the_percentile_range_to_unit_and_clips():
    values = torch.tensor([[-2.0, 0.3, 1.0], [0.0, 5.0, 1.0], [2.0, -7.0, 1.0], [6.0, 0.5, 1.0], [-3.0, 0.5, 1.0]])
    normalized = normalize(values, BOUNDS)
    torch.testing.assert_close(normalized[:, 0], torch.tensor([-1.0, 0.0, 1.0, 1.0, -1.0]))
    assert torch.equal(normalized[:, 1], values[:, 1])
    # A constant dimension divides by the 1e-8 floor instead of zero, so it lands on -1 and stays finite.
    assert torch.equal(normalized[:, 2], torch.full((5,), -1.0))


def test_denormalize_inverts_normalize_inside_the_clip():
    generator = torch.Generator().manual_seed(0)
    bounds = BoundsQ99(q01=(-0.5, 0.1, -3.0), q99=(0.8, 0.9, 4.0), mask=(True, True, False))
    values = torch.rand(64, 3, generator=generator) * torch.tensor([1.3, 0.8, 7.0]) + torch.tensor([-0.5, 0.1, -3.0])
    torch.testing.assert_close(denormalize(normalize(values, bounds), bounds), values, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        denormalize(torch.tensor([[1.0, -1.0, 0.25]]), bounds), torch.tensor([[0.8, 0.1, 0.25]])
    )


def test_bounds_are_the_datas_quantiles_in_fp32():
    generator = np.random.default_rng(0)
    data = generator.normal(size=(1000, 4)).astype(np.float64) * [1.0, 2.0, 0.1, 5.0]
    bounds = compute_bounds_q99(data, mask=(True, True, False, True))
    expected_q01 = np.quantile(data.astype(np.float32), 0.01, axis=0).astype(np.float32)
    expected_q99 = np.quantile(data.astype(np.float32), 0.99, axis=0).astype(np.float32)
    assert bounds.q01 == tuple(expected_q01.tolist()) and bounds.q99 == tuple(expected_q99.tolist())
    assert bounds.mask == (True, True, False, True)
    assert compute_bounds_q99(torch.from_numpy(data)).mask == (True,) * 4


def test_bounds_keep_the_float32_interpolation():
    """On these rows a float64 interpolation rounds to another float32: the bounds keep float32's, bit for bit."""
    data = np.random.default_rng(14).normal(size=(64, 1)).astype(np.float32)
    bounds = compute_bounds_q99(data)
    # Scalar quantiles: a list of them is a float64 array, which promotes the interpolation to float64.
    in_float32 = [np.quantile(data, q, axis=0).astype(np.float32)[0].item() for q in (0.01, 0.99)]
    in_float64 = [np.quantile(data.astype(np.float64), q, axis=0).astype(np.float32)[0].item() for q in (0.01, 0.99)]
    assert [bounds.q01[0], bounds.q99[0]] == in_float32 != in_float64


def test_malformed_inputs_raise():
    with pytest.raises(ValueError, match="one q01, q99 and mask entry"):
        BoundsQ99(q01=(0.0,), q99=(1.0, 2.0), mask=(True,))
    with pytest.raises(ValueError, match="last dimension"):
        normalize(torch.zeros(2, 4), BOUNDS)
    with pytest.raises(ValueError, match="non-empty"):
        compute_bounds_q99(np.zeros((0, 3)))


def test_a_stats_block_reads_with_or_without_a_mask():
    with_mask = BoundsQ99.from_stats_block({"q01": [0, 1], "q99": [2, 3], "mask": [True, False]})
    without = BoundsQ99.from_stats_block({"q01": [0, 1], "q99": [2, 3], "mean": [1, 2]})
    assert with_mask == BoundsQ99(q01=(0.0, 1.0), q99=(2.0, 3.0), mask=(True, False))
    assert without.mask == (True, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
