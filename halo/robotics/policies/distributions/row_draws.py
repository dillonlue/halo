"""Random draws over a batch from one generator, or from one generator per row, so that each row's draw depends on its
own generator alone and not on the rows beside it."""

from collections.abc import Sequence

import torch

# One generator drawing across the batch, one generator per row, or None for torch's default generator.
RowGenerators = torch.Generator | Sequence[torch.Generator] | None


def _per_row(generator: RowGenerators, rows: int) -> Sequence[torch.Generator] | None:
    """``generator`` when it holds one generator per row, None when one generator or none draws across the batch.
    Raises on a sequence whose length is not ``rows``."""
    if generator is None or isinstance(generator, torch.Generator):
        return None
    if len(generator) != rows:
        raise ValueError(f"one generator per row draws {rows} rows, got {len(generator)} generators")
    return generator


def draw_normal(shape: Sequence[int], generator: RowGenerators, *, device: torch.device | str) -> torch.Tensor:
    """fp32 standard normals shaped ``[B, ...]``. One generator draws across the batch; a sequence of B generators
    draws row ``b`` from ``generator[b]``."""
    rows = _per_row(generator, shape[0])
    if rows is None:
        return torch.randn(tuple(shape), generator=generator, dtype=torch.float32, device=device)
    return torch.stack(
        [torch.randn(tuple(shape[1:]), generator=row, dtype=torch.float32, device=device) for row in rows]
    )


def draw_categorical(probs: torch.Tensor, generator: RowGenerators) -> torch.Tensor:
    """One index per row of ``probs [B, V]``, drawn in proportion to the row's entries. One generator draws across the
    batch; a sequence of B generators draws row ``b`` from ``generator[b]``."""
    rows = _per_row(generator, probs.shape[0])
    if rows is None:
        return torch.multinomial(probs, 1, generator=generator).squeeze(1)
    return torch.cat(
        [torch.multinomial(row_probs, 1, generator=row) for row_probs, row in zip(probs, rows, strict=True)]
    )
