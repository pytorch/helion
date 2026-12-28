"""Kernels that take ``torch.max(x, dim)`` and ``torch.min(x, dim)`` in
device code, with rows that tell eager's pair of values and indices apart
from other answers: ties, a zero of both signs, NaN and infinities."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from helion._compiler import device_ir
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator


def max_and_min_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The maximum of each row and its index, unpacked, and the minimum and
    its index with ``keepdim``."""
    m, _ = x.size()
    high = torch.empty([m], dtype=x.dtype, device=x.device)
    high_index = torch.empty([m], dtype=torch.int64, device=x.device)
    low = torch.empty([m, 1], dtype=x.dtype, device=x.device)
    low_index = torch.empty([m, 1], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        value, index = torch.max(x[rows, :], -1)
        high[rows] = value
        high_index[rows] = index
        value, index = torch.min(x[rows, :], 1, keepdim=True)
        low[rows, :] = value
        low_index[rows, :] = index
    return high, high_index, low, low_index


def max_down_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The maximum of each column, over a dim that is not the last one, read
    through the result's fields."""
    _, n = x.size()
    values = torch.empty([n], dtype=x.dtype, device=x.device)
    indices = torch.empty([n], dtype=torch.int64, device=x.device)
    for cols in hl.tile(n):
        result = torch.max(x[:, cols], 0)
        values[cols] = result.values
        indices[cols] = result.indices
    return values, indices


def row_maximum(x: torch.Tensor) -> torch.Tensor:
    """The values of ``torch.max`` alone."""
    m, _ = x.size()
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for rows in hl.tile(m):
        out[rows] = torch.max(x[rows, :], -1).values
    return out


def extremum_rows(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """16 rows of 28 elements, each of the first ten a pattern of four
    repeated along the row, so that every element of a pattern recurs in
    later lanes and loop iterations, and six random rows, the first of which
    holds a NaN at 3 that in chunks of 16 meets a number in its lane
    (element 19).  For an integer ``dtype``, rounded random rows (ties)
    alone; for bool, random rows in which about one element in six is True,
    a row of False and a row of True.  28 elements are a reduction that CuTe
    keeps persistent (up to 32), over padded lanes, and in chunks of 16 a
    chunk and a masked tail."""
    x = torch.randn(16, 28, generator=torch.Generator().manual_seed(0))
    if dtype == torch.bool:
        rows = x > 1.0
        rows[0] = False
        rows[1] = True
        return rows
    if not dtype.is_floating_point:
        return (x * 3).round().to(dtype)
    nan, inf = float("nan"), float("inf")
    patterns = [
        [3.0, 1.0, 3.0, 2.0],  # ties of the maximum
        [-1.0, -1.0, -5.0, -1.0],  # ties of both
        [1.0, nan, 2.0, nan],  # the first NaN wins
        [nan, 1.0, 2.0, 3.0],
        [-0.0, 0.0, -1.0, -2.0],  # the maximum: the first zero is -0.0
        [0.0, -0.0, -1.0, -2.0],
        [1.0, 2.0, 0.0, -0.0],  # the minimum: the first zero is 0.0
        [1.0, 2.0, -0.0, 0.0],
        [-inf, -inf, -inf, -inf],
        [inf, inf, -inf, -inf],
    ]
    for row, pattern in enumerate(patterns):
        x[row] = torch.tensor(pattern * 7)
    x[10, 3] = nan
    return x.to(dtype)


def max_of_an_element(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.max`` over dim 0 of a 0-dim tensor, ``x[2, 1]``: the element
    and index 0, broadcast over a tile of rows."""
    m, _ = x.size()
    values = torch.empty([m], dtype=x.dtype, device=x.device)
    indices = torch.empty([m], dtype=torch.int64, device=x.device)
    for rows in hl.tile(m):
        value, index = torch.max(x[2, 1], 0)
        values[rows] = value
        indices[rows] = index
    return values, indices


@contextlib.contextmanager
def mean_decomposed_through_max() -> Iterator[None]:
    """Device code traced with ``aten.mean.dim`` decomposed into the values of
    ``torch.max`` over its dim, as a registered decomposition can call
    ``torch.max``: FX gives the nodes of the nested decomposition the
    outermost operation, ``aten.mean.dim``, as their ``original_aten``."""
    table = device_ir.select_decomp_table()

    def mean_through_max(
        x: torch.Tensor,
        dim: list[int],
        keepdim: bool = False,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        (reduced,) = dim
        return torch.max(x, reduced, keepdim).values

    with patch.object(
        device_ir,
        "select_decomp_table",
        lambda: {**table, torch.ops.aten.mean.dim: mean_through_max},
    ):
        yield
