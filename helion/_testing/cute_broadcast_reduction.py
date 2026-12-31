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


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_whole_row_variances(
    x: torch.Tensor, y: torch.Tensor, variances: torch.Tensor
) -> None:
    """Zeros: the variances of rows that hold one value each."""
    for row in hl.tile(x.size(0)):
        repeated = x[row][:, None].expand_as(y[row, :])
        variances[row] = repeated.var(-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def sums_of_a_carried_row(x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor) -> None:
    """``sums[i]`` is ``x[i]`` added four times per column of ``y``."""
    for row in hl.tile(x.size(0)):
        carried = hl.zeros([row, y.size(1)])
        for _ in range(4):
            carried = carried + x[row][:, None]
        sums[row] = carried.sum(-1)


def row_tile_config(rows: int) -> helion.Config:
    return helion.Config(
        block_sizes=[rows], num_threads=[8, 16], cute_vector_widths=[4, 1]
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_whole_rows(x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor) -> None:
    """``sums[i]`` is ``x[i]`` added once per column of ``y``, in one reduction."""
    for row in hl.tile(x.size(0)):
        repeated = x[row][:, None].expand_as(y[row, :])
        sums[row] = repeated.sum(-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_columns(
    x: torch.Tensor, columns: hl.constexpr, sums: torch.Tensor
) -> None:
    """``sums[i]`` is ``x[i]`` added ``columns`` times, a literal size."""
    for row in hl.tile(x.size(0)):
        repeated = x[row][:, None].expand(row, cast("int", columns))  # pyrefly: ignore[bad-argument-type]
        sums[row] = repeated.sum(-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_nested_sums(x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor) -> None:
    """``sums[i]`` is ``x[i]`` added once per column of ``y``, over two dims."""
    for row in hl.tile(x.size(0)):
        repeated = x[row][:, None, None].expand(row, 4, y.size(1) // 4)  # pyrefly: ignore[bad-argument-type]
        sums[row] = repeated.sum(-1).sum(-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def window_peaks(x: torch.Tensor, peaks: torch.Tensor) -> None:
    """Every element of ``peaks`` is the largest of its 32 columns of ``x``."""
    for row, col in hl.tile(x.shape):
        windows = row.block_size * (col.block_size // 32)
        peak = x[row, col].reshape(windows, 32).amax(1)
        repeated = peak[:, None].expand(windows, 32)
        peaks[row, col] = repeated.reshape(row.block_size, col.block_size)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_row_sums(x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor) -> None:
    """``sums[i]`` is ``x[i]`` added once per column of ``y``."""
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(y.size(1)):
            repeated = x[row][:, None].expand_as(y[row, col])
            total = total + repeated.sum(-1)
        sums[row] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_and_own_row_sums(
    x: torch.Tensor, y: torch.Tensor, sums: torch.Tensor
) -> None:
    """``sums[i]`` is the sum of ``x[i] + y[i, j]`` over the columns of ``y``."""
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(y.size(1)):
            repeated = x[row][:, None].expand_as(y[row, col])
            total = total + repeated.sum(-1) + y[row, col].sum(-1)
        sums[row] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def repeated_whole_row_means(
    x: torch.Tensor, y: torch.Tensor, means: torch.Tensor
) -> None:
    """``means[i]`` is the mean of ``x[i]`` over the columns of ``y``."""
    for row in hl.tile(x.size(0)):
        repeated = x[row][:, None].expand_as(y[row, :])
        means[row] = repeated.mean(-1)


def column_tile_config(
    threads: int, width: int, layout: str = "blocked"
) -> helion.Config:
    """A row per block, tiles of 256 columns on ``threads`` threads, each with
    vectors of ``width`` columns."""
    return helion.Config(
        block_sizes=[1, 256],
        num_threads=[0, threads],
        cute_vector_widths=[1, width],
        cute_lane_layouts=["blocked", layout],
    )
