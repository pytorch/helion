"""Reductions over an axis along which a value repeats."""

from __future__ import annotations

from typing import Annotated
from typing import cast

import torch

import helion
import helion.language as hl

BROADCAST_PHYSICAL_CONFIGS = ((8, 4, 1), (16, 4, 4), (64, 32, 1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def broadcast_rdim(
    x: torch.Tensor,
    use_sum: hl.constexpr,
    permuted: Annotated[bool, hl.constexpr] = False,
) -> torch.Tensor:
    output = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        rdim = hl.zeros([rows, 8]).size(1)
        repeated = x[rows].reshape(rows.block_size, 1).expand(rows.block_size, rdim)
        if permuted:
            columns = repeated.permute(1, 0)
            if use_sum:
                output[rows] = columns.sum(0)
            else:
                output[rows] = columns.amax(0)
        elif use_sum:
            output[rows] = repeated.sum(-1)
        else:
            output[rows] = repeated.amax(-1)
    return output


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def broadcast_count(
    x: torch.Tensor,
    copies: hl.constexpr,
    reexpand: hl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
) -> torch.Tensor:
    output = torch.empty_like(x, dtype=torch.int64)
    for tile in hl.tile(x.shape):
        predicate = x[tile].reshape(-1, 1) > 0
        repeated = predicate.expand(predicate.shape[0], cast("int", copies))
        if reexpand == 2:
            expanded = repeated.expand(1, predicate.shape[0], cast("int", copies))
            reduced = expanded.sum(2).reshape(-1)
        else:
            if reexpand == 1:
                repeated = repeated.expand(predicate.shape[0], cast("int", copies))
            padded = repeated[:, :, None]
            reduced = padded.sum(1).reshape(-1)
        output[tile] = reduced
    return output


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def max_after_masking_first_positive(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        values = x[row, :]
        col = hl.arange(x.size(1))
        first = torch.where(values > 0, col, x.size(1)).amin(-1)
        out[row] = torch.where(col == first[:, None], 0.0, values).amax(-1)


def row_tile_config(rows: int) -> helion.Config:
    return helion.Config(
        block_sizes=[rows], num_threads=[8, 16], cute_vector_widths=[4, 1]
    )
