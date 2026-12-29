"""A tile loop that CuTe folds as one reduction (a carried fold).

A loop that folds each tile's ``hl.reduce`` into loop-carried values with
the reduction's own combine function::

    for tile in hl.tile(n):
        chunk = hl.reduce(combine, inputs, dim=<tile's dim>)
        carry = combine(carry, chunk)

is one reduction over the loop's whole extent (``carried_fold.prove``).  Its
tile is sized and threaded like any other: every thread folds the lanes it
holds of a trip in a tree, enters the partial into a binary counter of its
own, and the threads of a cell join behind the loop, the carried value as
the fold's first operand (``carried_fold_lowering``).  Any other loop over a
tile that such an ``hl.reduce`` reduces keeps one element a trip.

The proof and the generated code are checked on CPU.  ``cute_cta_emulator``
runs the generated kernels as Python, thread by thread, which checks what a
kernel folds and joins for inputs whose result does not depend on rounding;
the ``cuda`` tests run the kernels on a device.
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import logging
import re
from typing import TYPE_CHECKING

from packaging.version import Version
import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import carried_fold
from helion._compiler.cute import carried_fold_lowering
from helion._compiler.cute.autotune import search_surface
from helion._compiler.cute.cutedsl_compat import installed_cute_dsl_version
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_better_benchmark import common
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_cta_emulator import emulate
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _plus_one(left, right):
    """Associative and commutative, without an identity among the values
    the tests fold (it is -1)."""
    return left + right + 1.0


def _times_two(left, right):
    return (left + right) * 2.0


def _welford(left, right):
    """``torch._inductor.runtime.triton_helpers.welford_combine``."""
    mean_1, m2_1, weight_1 = left
    mean_2, m2_2, weight_2 = right
    delta = mean_2 - mean_1
    new_weight = weight_1 + weight_2
    w2_over_w = torch.where(new_weight == 0.0, 0.0, weight_2 / new_weight)
    return (
        mean_1 + delta * w2_over_w,
        m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w,
        new_weight,
    )


def _peak_count(left, right):
    """The largest magnitude and a count: exact, whatever the grouping."""
    return torch.maximum(left[0].abs(), right[0].abs()), left[1] + right[1]


def _fmax_sum(left, right):
    return torch.fmax(left[0], right[0]), left[1] + right[1]


def _lerp_sum(left, right):
    return torch.lerp(left[0], right[0], 0.5), left[1] + right[1]


def _mirrored(left, right):
    return left + torch.flip(right, [0])


def _xor(left, right):
    """Exact on booleans, whatever the grouping."""
    return torch.logical_xor(left, right)


def _larger(left, right):
    return torch.where(left > right, left, right)


def _absorbing(left, right):
    """The smaller of two operands that absorb a one (in fp32, 2**24
    does), zero for an operand that does not: associative and commutative,
    and it computes on each operand alone before the two meet."""
    kept_left = torch.where(left + 1.0 == left, left, 0.0)
    kept_right = torch.where(right + 1.0 == right, right, 0.0)
    return torch.minimum(kept_left, kept_right)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_plus_one(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_plus_one_right(x: torch.Tensor) -> torch.Tensor:
    """The carried value as the combine's right operand, from 3."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.full([tile_m], 3.0, dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1, other=2.0)
            acc = _plus_one(chunk, acc)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_welford(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    mean_out = torch.empty([m], dtype=torch.float32, device=x.device)
    m2_out = torch.empty([m], dtype=torch.float32, device=x.device)
    weight_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        mean = hl.zeros([tile_m], dtype=torch.float32)
        m2 = hl.zeros([tile_m], dtype=torch.float32)
        weight = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n].to(torch.float32)
            chunk = hl.reduce(
                _welford,
                (values, torch.zeros_like(values), torch.ones_like(values)),
                dim=1,
            )
            mean, m2, weight = _welford((mean, m2, weight), chunk)
        mean_out[tile_m] = mean
        m2_out[tile_m] = m2
        weight_out[tile_m] = weight
    return mean_out, m2_out, weight_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_block_welford(
    x: torch.Tensor, block_rows: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Welford statistics of blocks of ``block_rows`` rows per column, the
    last block partial: a masked row has no weight.  The loop captures
    ``first`` ahead of its carried values."""
    rows, channels = x.shape
    blocks = (rows + block_rows - 1) // block_rows
    mean_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    m2_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    weight_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    for tile_b, tile_c in hl.tile([blocks, channels]):
        first = tile_b.index * block_rows
        mean = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        m2 = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        weight = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(block_rows):
            row = first[:, None] + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < block_rows)
            values = hl.load(x, [row, tile_c], extra_mask=valid[:, :, None]).to(
                torch.float32
            )
            counts = torch.where(valid[:, :, None], 1.0, 0.0) + torch.zeros_like(values)
            chunk = hl.reduce(
                _welford, (values, torch.zeros_like(values), counts), dim=1
            )
            mean, m2, weight = _welford((mean, m2, weight), chunk)
        mean_out[tile_b, tile_c] = mean
        m2_out[tile_b, tile_c] = m2
        weight_out[tile_b, tile_c] = weight
    return mean_out, m2_out, weight_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_masked_constants(
    x: torch.Tensor, block_rows: hl.constexpr, step: hl.constexpr
) -> torch.Tensor:
    """A weight that is a constant where a row is in its block, and
    arithmetic on that constant: ``(16777216.0 + step) - 16777216.0``."""
    rows, channels = x.shape
    blocks = (rows + block_rows - 1) // block_rows
    out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    for tile_b, tile_c in hl.tile([blocks, channels]):
        first = tile_b.index * block_rows
        acc = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(block_rows):
            row = first[:, None] + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < block_rows)
            values = hl.load(x, [row, tile_c], extra_mask=valid[:, :, None])
            big = torch.where(valid[:, :, None], 16777216.0, 0.0) + torch.zeros_like(
                values
            )
            weights = (big + step) - 16777216.0
            chunk = hl.reduce(_plus_one, values * weights, dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_b, tile_c] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_constant_lanes(x: torch.Tensor, value: hl.constexpr) -> torch.Tensor:
    """Every element is the constant ``value``."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            lanes = torch.full_like(x[tile_m, tile_n], value)
            chunk = hl.reduce(_plus_one, lanes, dim=1, other=value)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_peak_count(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    peak_out = torch.empty([m], dtype=torch.float32, device=x.device)
    count_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        peak = hl.zeros([tile_m], dtype=torch.float32)
        count = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_peak_count, (values, torch.ones_like(values)), dim=1)
            peak, count = _peak_count((peak, count), chunk)
        peak_out[tile_m] = peak
        count_out[tile_m] = count
    return peak_out, count_out


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", fast_math=False
)
def _fold_fmax(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    peak_out = torch.empty([m], dtype=torch.float32, device=x.device)
    sum_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        peak = hl.zeros([tile_m], dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_fmax_sum, (values, values), dim=1)
            peak, total = _fmax_sum((peak, total), chunk)
        peak_out[tile_m] = peak
        sum_out[tile_m] = total
    return peak_out, sum_out


# The same loop under ``fast_math``: only there is a loop folded whose update
# a statement computes natively and a combine function from a decomposition.
_fold_fmax_fast_math = helion.kernel(
    _fold_fmax.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=True,
)


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", fast_math=False
)
def _fold_fmin(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        low = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            low = torch.fmin(low, hl.reduce(torch.fmin, x[tile_m, tile_n], dim=1))
        out[tile_m] = low
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_fixed_block(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=8):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_fixed_outer(x: torch.Tensor) -> torch.Tensor:
    """A grid tile of a fixed block size: its threads are in no config."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m, block_size=2):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_xor(x: torch.Tensor) -> torch.Tensor:
    """Boolean carried values: the parity of a row."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.bool, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.bool)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_xor, x[tile_m, tile_n], dim=1)
            acc = _xor(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_named_like_the_fold(x: torch.Tensor) -> torch.Tensor:
    """A carried value with the name the fold would give its counter."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        carried_fold_count = hl.full([tile_m], 3.0, dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            carried_fold_count = _plus_one(carried_fold_count, chunk)
        out[tile_m] = carried_fold_count
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_in_branch(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """The loop on one side of a branch on a run-time value."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        if flag[0] > 0:
            for tile_n in hl.tile(n):
                chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
                acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_sliced_carry(x: torch.Tensor) -> torch.Tensor:
    """Carried values with a dim that no tile walks."""
    m, n, k = x.shape
    out = torch.empty([m, k], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, k], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n, :], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m, :] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_two_roots(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    for tile in hl.tile(m):
        sums[tile] = x[tile, :].sum(1)
    return out, sums


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _fold_dynamic(x: torch.Tensor) -> torch.Tensor:
    """A loop whose extent is a run-time value."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(x.size(1)):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _whole_dim(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = hl.reduce(_plus_one, x[row, :], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _builtin_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + x[tile_m, tile_n].sum(1)
        out[tile_m] = acc
    return out


# Loops that are not the fold.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_fp64_carry(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float64, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float64)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_permuted(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    a_out = torch.empty([m], dtype=torch.float32, device=x.device)
    b_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m], dtype=torch.float32)
        b = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_peak_count, (values, values), dim=1)
            a, b = _peak_count((b, a), chunk)
        a_out[tile_m] = a
        b_out[tile_m] = b
    return a_out, b_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_carry_read(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    a_out = torch.empty([m], dtype=torch.float32, device=x.device)
    b_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m], dtype=torch.float32)
        b = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_peak_count, (values, values), dim=1)
            a, b = _peak_count((a, b), chunk)
            b = b + a
        a_out[tile_m] = a
        b_out[tile_m] = b
    return a_out, b_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_other_function(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    a_out = torch.empty([m], dtype=torch.float32, device=x.device)
    b_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m], dtype=torch.float32)
        b = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_fmax_sum, (values, values), dim=1)
            a, b = _peak_count((a, b), chunk)
        a_out[tile_m] = a
        b_out[tile_m] = b
    return a_out, b_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lerp_update(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    a_out = torch.empty([m], dtype=torch.float32, device=x.device)
    b_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m], dtype=torch.float32)
        b = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            values = x[tile_m, tile_n]
            chunk = hl.reduce(_lerp_sum, (values, values), dim=1)
            a, b = _lerp_sum((a, b), chunk)
        a_out[tile_m] = a
        b_out[tile_m] = b
    return a_out, b_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_pointwise(x: torch.Tensor) -> torch.Tensor:
    """On one cell the update is the combine; over the grid tile's cells it
    mirrors them, which the combine of two cells does not."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_mirrored, x[tile_m, tile_n], dim=1)
            acc = _mirrored(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_alone(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A second reduction over the tile beside the fold."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
            total = total + x[tile_m, tile_n].sum(1)
        out[tile_m] = acc
        sums[tile_m] = total
    return out, sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_storing(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    copy = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
            copy[tile_m, tile_n] = x[tile_m, tile_n]
        out[tile_m] = acc
    return out, copy


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _not_one_graph(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A second reduction over the tile on a side that the block size
    decides: at one element a trip the side is left out."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    side = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
            if tile_n.block_size > 1:
                side[tile_m] = hl.reduce(_times_two, x[tile_m, tile_n], dim=1)
        out[tile_m] = acc
    return out, side


def _bind(kernel: helion.Kernel, *shapes: tuple[int, ...]):
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, tuple(torch.zeros(shape) for shape in shapes))


def _proofs(bound: object) -> list[object]:
    """The proof of every loop graph of ``bound`` that reduces a tile of its
    own with a custom combine."""
    device_ir = bound.host_function.device_ir
    with bound.env, bound.host_function:
        results = [
            carried_fold.prove(info, device_ir.graphs)
            for info in device_ir.graphs
            if isinstance(info, ForLoopGraphInfo)
        ]
    return [result for result in results if result is not None]


def _render(kernel: helion.Kernel, shape: tuple[int, ...], **config: object) -> str:
    bound = _bind(kernel, shape)
    with mock_cuda_unavailable(), forbid_native_compile():
        if not config:
            return bound.to_code(bound.config_spec.default_config())
        return bound.to_code(helion.Config(**config))


def _device_body(code: str) -> list[ast.stmt]:
    (function,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    return function.body


def _calls(code: str, path: str) -> list[ast.Call]:
    return [
        node
        for statement in _device_body(code)
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == path
    ]


def _shuffles(code: str) -> list[int]:
    """The strides of the warp shuffles of the kernel, each once."""
    strides: list[int] = []
    for call in _calls(code, "cute.arch.shuffle_sync_bfly"):
        stride = ast.literal_eval(call.args[1])
        if stride not in strides:
            strides.append(stride)
    return strides


def _slots(code: str) -> int:
    """The slots of the fold's binary counter."""
    return len(set(re.findall(r"carried_fold_slot(\d+)_0 = ", code)))


def _launch(code: str) -> tuple[int, ...]:
    (block,) = re.findall(r"block=\((\d+), (\d+), (\d+)\)", code)
    return tuple(int(extent) for extent in block)


# ---------------------------------------------------------------------------
# The proof.


@pytest.mark.parametrize(
    ("kernel", "shapes", "carried_left", "captured"),
    [
        pytest.param(_fold_plus_one, [(4, 64)], True, (0,), id="one-tensor"),
        pytest.param(_fold_plus_one_right, [(4, 64)], False, (0,), id="right"),
        pytest.param(_fold_welford, [(4, 64)], True, (0, 1, 2), id="welford"),
        pytest.param(
            _fold_fmax_fast_math, [(4, 64)], True, (0, 1), id="fmax-fast-math"
        ),
        pytest.param(_fold_in_branch, [(4, 64), (1,)], True, (0,), id="branch"),
    ],
)
def test_a_loop_that_folds_its_tiles_reductions_is_proven(
    kernel: helion.Kernel,
    shapes: list[tuple[int, ...]],
    carried_left: bool,
    captured: tuple[int, ...],
) -> None:
    # ``fmax`` is proven, under ``fast_math``, although the loop's body and
    # the combine's helper graph are traced under different decomposition
    # tables (the body keeps ``aten.fmax``, the helper decomposes it): the
    # update is traced again the way the helper was.
    bound = _bind(kernel, *shapes)
    (proof,) = _proofs(bound)
    assert isinstance(proof, carried_fold.CarriedFold), proof
    assert proof.carried_left is carried_left
    assert proof.captured == captured
    spec = bound.config_spec
    assert spec.cute_carried_fold_block_ids == {proof.block_id}
    assert all(size.structural_pin is None for size in spec.block_sizes)


def test_the_carried_values_are_found_behind_a_captured_value() -> None:
    # The loop captures ``first`` ahead of the values it carries: the
    # carried placeholders are the ones the phis behind the loop name.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_fold_block_welford, (torch.zeros((100, 6)), 24))
    (proof,) = _proofs(bound)
    assert isinstance(proof, carried_fold.CarriedFold), proof
    assert proof.captured == (1, 2, 3)


@pytest.mark.parametrize(
    ("repro", "kernel_name", "make_args"),
    [
        pytest.param(
            "var_mean_var_mean_5cc92f5d49c1",
            "bn_welford_partials",
            lambda module: (
                torch.empty([32, 256, 56, 56], dtype=torch.bfloat16)
                .view(32, 256, 56 * 56)
                .permute(0, 2, 1),
                module.SPLITS,
            ),
            id="5cc92",
        ),
        pytest.param(
            "var_mean_mean_e790938418f4",
            "bn_welford_row_partials",
            lambda module: (
                torch.empty([128 * 56 * 56, 144], dtype=torch.bfloat16),
                module.ROWS_PER_SPLIT,
            ),
            id="e7909",
        ),
    ],
)
def test_the_looped_batchnorm_ports_are_proven_for_a_cuda_target(
    repro: str, kernel_name: str, make_args: object
) -> None:
    # The fast-math statistics kernels of the two better-benchmark ports
    # that loop over a block's rows, bound for a CUDA device on CPU tensors:
    # the update holds constants of that device, so the proof must not run
    # it.  The default mode has no ``hl.reduce`` and no carried fold.
    with gb300_target(), patch_target_facts(num_sm=152):
        for backend, folds in (("cute_fast_math", 1), ("cute", 0)):
            module = common().load_port(repro, backend)
            bound = getattr(module, kernel_name)._bind_isolated(make_args(module))
            proofs = _proofs(bound)
            assert len(proofs) == folds, (backend, proofs)
            assert all(isinstance(p, carried_fold.CarriedFold) for p in proofs), proofs
            spec = bound.config_spec
            assert len(spec.cute_carried_fold_block_ids) == folds
            assert spec.cute_carried_fold_joining_block_ids == (
                spec.cute_carried_fold_block_ids
            )
    assert not torch.cuda.is_initialized()


def test_a_decomposed_update_is_the_combine_that_decomposes_alike() -> None:
    # ``torch.lerp`` has one decomposition, eager's arithmetic
    # (``device_ir._lerp_decomp``), in the loop's body and in the helper
    # graph: the update that calls it is the reduction's combine.
    bound = _bind(_lerp_update, (4, 64))
    (proof,) = _proofs(bound)
    assert isinstance(proof, carried_fold.CarriedFold), proof
    spec = bound.config_spec
    assert len(spec.cute_carried_fold_block_ids) == 1
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    ("kernel", "reason"),
    [
        pytest.param(_not_fp64_carry, "carried value is torch.float64", id="dtype"),
        pytest.param(_not_permuted, "not the hl.reduce's combine", id="permuted"),
        pytest.param(_not_carry_read, "not the hl.reduce's combine", id="carry-read"),
        pytest.param(_not_other_function, "not the hl.reduce's combine", id="other"),
        pytest.param(_not_pointwise, "neither a pointwise operation", id="flip"),
        pytest.param(_not_alone, "not one carried value per input", id="second"),
        pytest.param(_not_storing, "neither the fold nor", id="store"),
        pytest.param(_not_one_graph, "neither the fold nor", id="side"),
        # The update is the combine, but a statement computes it natively
        # and a combine function from its decomposition, which can return
        # another zero on a tie between +0.0 and -0.0.
        pytest.param(_fold_fmax, "only under the fast_math setting", id="fmax"),
        pytest.param(_fold_fmin, "computes aten.fmin.default of", id="fmin"),
    ],
)
def test_a_loop_that_is_not_the_fold_keeps_one_element_a_trip(
    kernel: helion.Kernel, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="helion._compiler.cute.search_surface"):
        bound = _bind(kernel, (4, 64))
    (proof,) = _proofs(bound)
    assert isinstance(proof, carried_fold.Refusal), proof
    assert reason in proof.reason, proof.reason
    spec = bound.config_spec
    assert not spec.cute_carried_fold_block_ids
    assert [size.structural_pin for size in spec.block_sizes] == [None, 1]
    assert reason in (spec.block_sizes[1].structural_pin_reason or "")
    assert spec.default_config().block_sizes[1] == 1
    # The reason is logged once, at bind.
    logged = [
        record.getMessage()
        for record in caplog.records
        if "holds one element a trip" in record.getMessage()
    ]
    assert len(logged) == 1 and reason in logged[0], logged


def test_the_fast_math_refusal_names_what_differs() -> None:
    # The proof compares the update as the loop's body holds it with the
    # combine function's graph, whatever makes them differ: the reason
    # names the operations that only the body calls, and the zero of a tie
    # only where ``torch.fmax`` or ``torch.fmin`` is among them.
    def dag(*calls: str) -> tuple[tuple[object, ...], tuple[int, ...]]:
        rows = [("operand", 0), ("operand", 1)]
        rows += [("call", call, (0, 1), ()) for call in calls]
        return tuple(rows), (len(rows) - 1,)

    select = dag("aten.gt.Tensor", "aten.where.self")
    fmax = carried_fold._not_as_stated(dag("aten.fmax.default"), select)
    assert "computes aten.fmax.default of" in fmax and "+0.0 and -0.0" in fmax
    other = carried_fold._not_as_stated(dag("aten.hypot.default"), select)
    assert "computes aten.hypot.default of" in other and "0.0" not in other
    rewired = carried_fold._not_as_stated(dag("aten.where.self"), select)
    assert "in another form" in rewired and "aten." not in rewired
    for reason in (fmax, other, rewired):
        assert reason.endswith("only under the fast_math setting")


def _deep_maximum(left, right):
    """A value that every level reads twice: 2**48 paths to the operands."""
    value = torch.maximum(left, right)
    for _ in range(48):
        value = torch.maximum(value, value)
    return value


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_deep_maximum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_deep_maximum, x[tile_m, tile_n], dim=1)
            acc = _deep_maximum(acc, chunk)
        out[tile_m] = acc
    return out


def test_the_proof_grows_with_the_graph_and_not_with_its_paths() -> None:
    # The update and the combine are compared as tables with one row per
    # distinct subexpression.  A key that nests a value once per read is
    # compared and hashed once per path: this proof would not end.
    bound = _bind(_fold_deep_maximum, (4, 64))
    (proof,) = _proofs(bound)
    assert isinstance(proof, carried_fold.CarriedFold), proof
    assert len(proof.update) == 49
    helper = bound.host_function.device_ir.graphs[proof.helper_graph_id]
    placeholders = helper.graph.find_nodes(op="placeholder")
    rows, outs = carried_fold._graph_keys(
        helper.graph, {node: index for index, node in enumerate(placeholders)}
    )
    assert len(rows) == 51 and len(outs) == 1


def test_a_refused_loop_compiles_at_its_default_config() -> None:
    # The second reduction is on a side that only a config with several
    # elements a trip emits: the loop is refused whole, so the tile keeps
    # its pin and the default config its code.
    code = _render(_not_one_graph, (4, 64))
    assert "carried_fold_count" not in code
    assert "range(cutlass.Int32(0), cutlass.Int32(64))" in code


# ---------------------------------------------------------------------------
# The generated code.


def test_one_element_a_trip_enters_the_counter() -> None:
    # One thread, one lane: every element is a group of its own.  64
    # groups need seven slots, and nothing joins.
    code = _render(_fold_plus_one, (4, 64), block_sizes=[1, 1], num_threads=[1, 1])
    assert _slots(code) == 7
    assert "carried_fold_count = carried_fold_count + 1" in code
    assert "_lanes" not in code and not _shuffles(code)
    # The carried name is assigned behind the loop, from the carried value.
    body = _device_body(code)
    (loop,) = [statement for statement in body if isinstance(statement, ast.For)]
    assert "acc" not in {
        target.id
        for node in ast.walk(loop)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert f"carried_fold_acc = cutlass.Float32({_D}(acc))" in code
    # The rolled lane and the carried value are values of the device where
    # a combine reads them: a combine may compute on one operand alone.
    assert f"{_D}(reduce_input_0_0)" in code


@pytest.mark.parametrize(
    ("extent", "slots"),
    # The partials a thread enters: 1, 2, 3, 7, 8, 9, 255, 256, 257.
    [
        (8, 1),
        (16, 2),
        (24, 2),
        (56, 3),
        (64, 4),
        (72, 4),
        (2040, 8),
        (2048, 9),
        (2056, 9),
    ],
)
def test_the_counter_has_a_slot_per_bit_of_the_groups(extent: int, slots: int) -> None:
    code = _render(
        _fold_plus_one,
        (2, extent),
        block_sizes=[1, 8],
        num_threads=[1, 1],
        cute_lane_unroll=8,
    )
    assert _slots(code) == slots
    # The last slot is occupied from its first partial on.
    assert f"carried_fold_count >> {slots - 1} != 0" in code


def test_a_few_rolled_lanes_are_one_group() -> None:
    # Eight lanes a thread that no knob unrolled: the lane loop becomes a
    # trace-time loop, its lanes one group, so the counter's chain of slots
    # stands once in the loop and holds the eight trips' partials.
    code = _render(_fold_plus_one, (4, 64), block_sizes=[1, 8], num_threads=[1, 1])
    assert "for lane_1 in cutlass.range_constexpr(8)" in code
    assert "carried_fold_lanes.append(" in code
    assert code.count("carried_fold_count = carried_fold_count + 1") == 1
    assert _slots(code) == 4


def test_a_lane_of_a_long_rolled_loop_is_a_group_of_its_own() -> None:
    code = _render(_fold_plus_one, (4, 128), block_sizes=[1, 64], num_threads=[1, 1])
    assert "for lane_1 in range(64)" in code
    assert "_lanes" not in code
    assert _slots(code) == 8


def test_unrolled_lanes_fold_in_a_tree() -> None:
    # Eight trace-time lanes: seven combines, neighbours first, then the
    # counter; the tile divides the extent, so no lane can be absent.
    code = _render(
        _fold_welford,
        (4, 64),
        block_sizes=[1, 8],
        num_threads=[1, 1],
        cute_lane_unroll=8,
    )
    body = "\n".join(code.splitlines())
    assert "carried_fold_lanes.append(" in body
    assert "_present" not in body
    loop = next(
        statement for statement in _device_body(code) if isinstance(statement, ast.For)
    )
    # The combine tests its weight once: seven times in the tree and once
    # per slot of the counter.
    assert ast.unparse(loop).count("operator.eq(") == 7 + 4
    assert "carried_fold_lanes_2[1]" in ast.unparse(loop)
    assert _slots(code) == 4


def test_a_tile_that_does_not_divide_its_extent_leaves_lanes_out() -> None:
    # 100 elements in tiles of 16: the lanes past the extent are no
    # elements, and a group without one enters nothing.
    code = _render(
        _fold_plus_one,
        (4, 100),
        block_sizes=[1, 16],
        num_threads=[1, 2],
        cute_lane_unroll=8,
    )
    assert "carried_fold_lanes_present.append(mask_1)" in code
    assert re.search(r"if carried_fold_node_present_\d+:", code)


def test_the_threads_of_a_warp_join_behind_the_loop() -> None:
    # Two cells a CTA, eight threads a cell: the cell's threads are two
    # lanes apart in the warp.
    code = _render(
        _fold_plus_one,
        (4, 256),
        block_sizes=[2, 64],
        num_threads=[2, 8],
        cute_lane_unroll=8,
    )
    assert _launch(code) == (2, 8, 1)
    assert _shuffles(code) == [2, 4, 8]
    assert "cute.arch.thread_idx()[1]) == 0" in code
    assert "sync_threads" not in code and "alloc_smem" not in code
    body = _device_body(code)
    loop = next(statement for statement in body if isinstance(statement, ast.For))
    assert "shuffle" not in ast.unparse(loop)


def test_the_warps_of_a_cta_join_through_shared_memory() -> None:
    code = _render(
        _fold_welford,
        (4, 2048),
        block_sizes=[1, 512],
        num_threads=[1, 128],
        cute_lane_unroll=4,
    )
    assert _launch(code) == (128, 1, 1)
    assert _shuffles(code) == [1, 2, 4, 8, 16]
    # A partial and a flag of each of the four warps, one barrier before
    # they are read and one behind.
    assert len(_calls(code, "cute.arch.alloc_smem")) == 4
    assert len(_calls(code, "cute.arch.sync_threads")) == 2
    assert code.count("carried_fold_warp_partial") // 2 >= 12


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_largest_byte(x: torch.Tensor) -> torch.Tensor:
    """A comparing combine over unsigned bytes."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.uint8, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.uint8)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_larger, x[tile_m, tile_n], dim=1)
            acc = _larger(acc, chunk)
        out[tile_m] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_absorbing_constants(x: torch.Tensor, value: hl.constexpr) -> torch.Tensor:
    """Constant lanes folded into a constant carried value."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.full([tile_m], value, dtype=torch.float32)
        for tile_n in hl.tile(n):
            lanes = torch.full_like(x[tile_m, tile_n], value)
            chunk = hl.reduce(_absorbing, lanes, dim=1, other=value)
            acc = _absorbing(acc, chunk)
        out[tile_m] = acc
    return out


def test_the_warps_partials_are_read_as_their_unsigned_type() -> None:
    # CuTe reads an element of a shared-memory buffer of an unsigned type as
    # the signed type of its width (``dtypes.cute_unsigned_buffer_read``):
    # uncast, the tree over the warps' partials would compare 255 as -1.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _fold_largest_byte, (torch.zeros((4, 256), dtype=torch.uint8),)
        )
        code = bound.to_code(helion.Config(block_sizes=[1, 64], num_threads=[1, 64]))
    assert _launch(code) == (64, 1, 1)
    reads = re.findall(r"carried_fold_warp_partial\w* = (.*)", code)
    assert len(reads) == 2, reads
    assert all(
        re.fullmatch(r"cutlass\.Uint8\(carried_fold_shared\w*\[\d\]\)", read)
        for read in reads
    ), reads


def test_a_lane_enters_the_tree_as_a_value_of_the_device() -> None:
    # The DSL holds a lane that is a constant as a number and computes an
    # operation of two numbers itself, in doubles: 8388608 + 8388608 + 1 is
    # 16777217 there and 16777216 in fp32, so a tree over such lanes would
    # return what no fp32 fold returns.  Every lane is made a value of the
    # device before the tree combines it, with or without a mask.
    with mock_cuda_unavailable(), forbid_native_compile():
        whole = cpu_bind(_fold_constant_lanes, (torch.zeros((4, 16)), 8388608.0))
        code = whole.to_code(helion.Config(block_sizes=[1, 4], num_threads=[1, 1]))
        masked = cpu_bind(_fold_constant_lanes, (torch.zeros((4, 18)), 8388608.0))
        partial = masked.to_code(helion.Config(block_sizes=[1, 4], num_threads=[1, 1]))
    for source in (code, partial):
        appended = re.findall(r"carried_fold_lanes(?:_\d+)?\.append\((.*)\)\n", source)
        assert appended and all(value.startswith(f"{_D}(") for value in appended), (
            appended
        )
    assert "lanes_present" not in code and "lanes_present" in partial
    # Loaded lanes too: the helper leaves a value of the device as it is.
    loaded = _render(_fold_plus_one, (4, 64), block_sizes=[1, 8], num_threads=[1, 1])
    appended = re.findall(r"carried_fold_lanes(?:_\d+)?\.append\((.*)\)\n", loaded)
    assert appended and all(value.startswith(f"{_D}(") for value in appended)
    # A rolled lane and the carried value: this combine computes on each
    # operand alone (``x + 1.0 == x``) before the two meet.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_fold_absorbing_constants, (torch.zeros((4, 16)), 16777216.0))
        (proof,) = _proofs(bound)
        rolled = bound.to_code(helion.Config(block_sizes=[1, 1], num_threads=[1, 1]))
    assert isinstance(proof, carried_fold.CarriedFold), proof
    assert "carried_fold_lanes" not in rolled
    assert f"carried_fold_acc = cutlass.Float32({_D}(acc))" in rolled
    # (the lane is assigned once and read through the helper alone)
    reads = rolled.count(f"{_D}(reduce_input_0_0)")
    assert reads >= 1 and rolled.count("reduce_input_0_0") == 1 + reads


def test_a_fixed_block_size_is_folded_at_its_size() -> None:
    # The kernel's own size is no config's to change: eight elements a trip
    # on the eight threads the launch gives the tile, one warp.
    code = _render(_fold_fixed_block, (4, 64), block_sizes=[1])
    assert "carried_fold_count" in code
    assert _launch(code) == (8, 1, 1)
    assert _shuffles(code) == [1, 2, 4]


@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        pytest.param(_fold_in_branch, [(4, 64), (1,)], id="branch"),
        pytest.param(_fold_sliced_carry, [(4, 64, 16)], id="sliced-carry"),
        pytest.param(_fold_two_roots, [(4, 64)], id="two-roots"),
    ],
)
def test_a_fold_that_cannot_join_folds_on_one_thread(
    kernel: helion.Kernel, shapes: list[tuple[int, ...]]
) -> None:
    # A loop under a branch, beside another root or with a carried dim that
    # no tile walks: the tile's threads could not join behind it, so the
    # default config and every other one fold on one thread, which needs no
    # collective.
    bound = _bind(kernel, *shapes)
    spec = bound.config_spec
    assert spec.cute_carried_fold_block_ids
    assert not spec.cute_carried_fold_joining_block_ids
    with mock_cuda_unavailable(), forbid_native_compile():
        code = bound.to_code(spec.default_config())
    assert "carried_fold_count" in code
    assert "carried_fold_other" not in code and "sync_threads" not in code


def test_a_grid_tile_of_a_fixed_block_size_folds_on_one_thread() -> None:
    # The fixed tile's threads are in no config sequence, so the normalizer
    # cannot count them below the fold's: the fold may not join, a config
    # that asks for several threads folds on one, and the default config
    # renders.
    bound = _bind(_fold_fixed_outer, (4, 4096))
    spec = bound.config_spec
    assert spec.cute_carried_fold_block_ids
    assert not spec.cute_carried_fold_joining_block_ids
    with bound.env:
        normalized = spec.normalized_config(
            helion.Config(block_sizes=[1024], num_threads=[128])
        )
    assert normalized.config["num_threads"] == [1]
    with mock_cuda_unavailable(), forbid_native_compile():
        code = bound.to_code(spec.default_config())
    assert "carried_fold_count" in code
    assert "carried_fold_other" not in code and "sync_threads" not in code


def test_one_thread_on_the_tile_needs_no_join() -> None:
    code = _render(_fold_dynamic, (4, 64), block_sizes=[4, 16], num_threads=[4, 1])
    assert "carried_fold_count" in code
    assert "carried_fold_other" not in code and "sync_threads" not in code


def test_a_run_time_extent_takes_sixteen_slots() -> None:
    code = _render(_fold_dynamic, (4, 64), block_sizes=[4, 16], num_threads=[4, 1])
    assert _slots(code) == 16
    assert "carried_fold_count >> 15 != 0" in code


@pytest.mark.parametrize(
    ("config", "threads"),
    [
        # One warp: the threads below times the tile's are at most 32.
        ({"block_sizes": [2, 64], "num_threads": [2, 8]}, [2, 8]),
        ({"block_sizes": [16, 16], "num_threads": [16, 2]}, [16, 2]),
        # Whole warps of a CTA that holds one cell.
        ({"block_sizes": [1, 512], "num_threads": [1, 128]}, [1, 128]),
        # Neither: one thread on the tile, with the tile's elements as lanes.
        ({"block_sizes": [32, 32]}, [0, 1]),
        ({"block_sizes": [4, 64], "num_threads": [4, 16]}, [4, 1]),
        ({"block_sizes": [2, 128], "num_threads": [2, 64]}, [2, 1]),
        # Several cells a thread: no lane loop may hold the join.
        ({"block_sizes": [4, 16], "num_threads": [1, 2]}, [1, 1]),
    ],
)
def test_normalization_keeps_the_thread_groups_the_fold_joins(
    config: dict[str, object], threads: list[int]
) -> None:
    bound = _bind(_fold_plus_one, (64, 1024))
    spec = bound.config_spec
    with bound.env:
        normalized = spec.normalized_config(helion.Config(**config))
        again = spec.normalized_config(normalized)
    assert normalized.config["num_threads"] == threads
    assert normalized.config["block_sizes"] == config["block_sizes"]
    assert again == normalized
    with mock_cuda_unavailable(), forbid_native_compile():
        bound.to_code(normalized)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_packed_rows(x: torch.Tensor) -> torch.Tensor:
    """A grid tile of one row, which ``cute_tiles_per_block`` packs."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    block_m = hl.register_block_size(1, 1)
    for tile_m in hl.tile(m, block_size=block_m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


def test_threads_that_join_take_no_tile_pack() -> None:
    # A pack puts the grid's tiles on a thread axis that no config sequence
    # counts, below the threads that join: the lowering refuses that group.
    # A config that asks for both keeps the join; with one thread on the
    # fold's tile the pack stays.
    bound = _bind(_fold_packed_rows, (8, 1024))
    spec = bound.config_spec
    assert "cute_tiles_per_block" in spec._flat_fields()
    assert spec.cute_carried_fold_joining_block_ids
    with bound.env:
        joined = spec.normalized_config(
            helion.Config(
                block_sizes=[1, 256], num_threads=[0, 128], cute_tiles_per_block=2
            )
        )
        alone = spec.normalized_config(
            helion.Config(
                block_sizes=[1, 16], num_threads=[0, 1], cute_tiles_per_block=2
            )
        )
        again = spec.normalized_config(joined)
    assert joined.config["num_threads"][1] == 128
    assert joined.config["cute_tiles_per_block"] == 1
    assert again == joined
    assert alone.config["cute_tiles_per_block"] == 2
    with mock_cuda_unavailable(), forbid_native_compile():
        assert _shuffles(bound.to_code(joined)) == [1, 2, 4, 8, 16]
        assert "carried_fold_count" in bound.to_code(alone)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_beside_impure_asm(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An inline assembly that the kernel declares impure, in the root."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    first = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        first[tile_m] = hl.inline_asm_elementwise(
            "mov.f32 $0, $1;",
            "=f,f",
            [x[tile_m, 0]],
            dtype=torch.float32,
            is_pure=False,
            pack=1,
        )
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out, first


def test_a_fold_beside_an_impure_asm_folds_on_one_thread() -> None:
    # Every thread of the fold's tile runs the root's statements, and an
    # impure inline assembly has no guard that keeps it to one thread of an
    # axis it does not index: threads on the tile would repeat it, where it
    # ran once a row while the tile held one element a trip.
    bound = _bind(_fold_beside_impure_asm, (4, 64))
    spec = bound.config_spec
    assert spec.cute_carried_fold_block_ids
    assert not spec.cute_carried_fold_joining_block_ids
    with bound.env:
        normalized = spec.normalized_config(
            helion.Config(block_sizes=[2, 64], num_threads=[2, 8])
        )
    assert normalized.config["num_threads"] == [2, 1]
    assert normalized.config["block_sizes"] == [2, 64]
    with mock_cuda_unavailable(), forbid_native_compile():
        code = bound.to_code(normalized)
    assert "carried_fold_count" in code and not _shuffles(code)
    assert _launch(code) == (2, 1, 1)
    # (the same fold without the assembly joins its threads)
    assert _bind(
        _fold_plus_one, (4, 64)
    ).config_spec.cute_carried_fold_joining_block_ids


def test_the_folds_tile_takes_packets_and_no_loop_split() -> None:
    bound = _bind(_fold_plus_one, (64, 1024))
    spec = bound.config_spec
    with bound.env:
        normalized = spec.normalized_config(
            helion.Config(
                block_sizes=[1, 64],
                num_threads=[1, 1],
                cute_vector_widths=[1, 4],
                cute_tail_peel=True,
            )
        )
    assert normalized.config["cute_vector_widths"] == [1, 4]
    assert normalized.config.get("cute_tail_peel", False) is False


_PACKETS = {
    "block_sizes": [1, 64],
    "num_threads": [1, 4],
    "cute_vector_widths": [1, 4],
    "cute_lane_unroll": 2,
}


def test_a_threads_packets_are_one_group() -> None:
    # Four threads with 16 lanes each, loaded as four packets of four: the
    # lanes of a thread's unrolled packets are trace-time loops in each
    # other, and all sixteen are one group, one tree and one entry into the
    # counter a trip.
    code = _render(_fold_plus_one, (64, 1024), **_PACKETS)
    assert code.count("carried_fold_count = carried_fold_count + 1") == 1
    assert len(_calls(code, "cute.arch.load")) == 1
    assert "carried_fold_lanes[15]" in code and "carried_fold_lanes[16]" not in code
    # 16 trips: the counter's slots are those of sixteen groups.
    assert _slots(code) == 5
    # The same elements in the same tree as sixteen scalar lanes a thread.
    scalar = _render(
        _fold_plus_one,
        (64, 1024),
        block_sizes=[1, 64],
        num_threads=[1, 4],
        cute_lane_unroll=16,
    )
    assert _slots(scalar) == 5 and "carried_fold_lanes[15]" in scalar


def test_a_group_is_at_most_thirty_two_nested_lanes() -> None:
    # Eight packets of eight a thread: the eight unrolled packets would be a
    # group of 64, so a group is one block of the unroll's and the counter
    # takes the two blocks of a trip one after the other.
    code = _render(
        _fold_plus_one,
        (64, 1024),
        block_sizes=[1, 256],
        num_threads=[1, 4],
        cute_vector_widths=[1, 8],
        cute_lane_unroll=4,
    )
    assert "carried_fold_lanes[31]" in code and "carried_fold_lanes[32]" not in code
    assert code.count("carried_fold_count = carried_fold_count + 1") == 1
    # Four trips of two groups.
    assert _slots(code) == 4


def test_a_valid_group_of_packets_loads_without_a_guard() -> None:
    # 1000 elements on packets of four: the last trips hold packets past
    # the extent.  A group whose packets all hold elements loads them
    # without the guard that points a packet past the end at the tensor's
    # start, and tests its lanes once, from index arithmetic alone.
    code = _render(
        _fold_plus_one,
        (64, 1000),
        **_PACKETS,
        cute_fold_valid_groups=True,
        cute_uniform_lane_compares=True,
    )
    valid, general = _branches(code)
    (loaded,) = [line for line in valid.splitlines() if "cute.arch.load(" in line]
    assert " if " not in loaded
    (guarded,) = [line for line in general.splitlines() if "cute.arch.load(" in line]
    assert " if " in guarded
    assert "lanes_present" not in valid and "lanes_present" in general
    predicate = code[: code.index("if carried_fold_group_valid")]
    assert (
        "cute.arch.load" not in predicate[predicate.index("carried_fold_group_valid") :]
    )
    # The copy, and each statement of its condition, behind a trace-time
    # test (``guard_valid_copies``).
    guard = "if cutlass.const_expr(carried_fold_group_valid is not False):"
    assert valid.startswith(guard)
    assert predicate.count(guard) == predicate.count("_cute_fold_all_hold(") >= 1


def test_the_default_config_folds_every_fold_kernel() -> None:
    for kernel in (
        _fold_plus_one,
        _fold_welford,
        _fold_peak_count,
        _fold_fmax_fast_math,
    ):
        code = _render(kernel, (64, 1000))
        assert "carried_fold_count" in code, kernel.name


def test_a_natively_computed_update_is_folded_under_fast_math_only() -> None:
    # ``torch.fmax`` in a statement is the native operation; in a combine
    # function it is the decomposition, a select.  Without ``fast_math``
    # the loop keeps one element a trip and its update the native call;
    # with it the loop is one reduction and every combine is the select.
    native = "_cute_numeric_extremum("
    plain = _render(_fold_fmax, (64, 1000))
    assert "carried_fold_count" not in plain
    assert "range(cutlass.Int32(0), cutlass.Int32(1000))" in plain
    (update,) = [line for line in plain.splitlines() if f"peak = {native}" in line]
    assert "reduce_input_0_0" in update
    folded = _render(_fold_fmax_fast_math, (64, 1000))
    assert "carried_fold_count" in folded
    assert native not in folded


def test_a_fold_takes_the_accumulated_stores_off_with_the_sink() -> None:
    # ``cute_accumulate_stores`` asks for ``cute_vloop_sink``, and strict
    # normalization refuses it without (``_normalize_accumulate_stores_sink``,
    # which runs ahead of the folds' rule).  A carried fold switches the sink
    # off: the store knob goes with it, so the config that comes out
    # normalizes strictly.
    bound = _bind(_fold_welford, (64, 1000))
    assert bound.config_spec.cute_carried_fold_block_ids
    config: dict[str, object] = {
        "cute_vloop_sink": True,
        "cute_accumulate_stores": True,
    }
    search_surface._normalize_carried_folds(bound.config_spec, config)
    assert config["cute_vloop_sink"] is False
    assert config["cute_accumulate_stores"] is False


# ---------------------------------------------------------------------------
# cute_fold_valid_groups.


_VALID = {
    "block_sizes": [1, 16],
    "num_threads": [1, 2],
    "cute_lane_unroll": 8,
    "cute_fold_valid_groups": True,
}


def _branches(code: str) -> tuple[str, str]:
    """The two copies of the fold's group: the one for a group whose index
    conditions all hold, and the general one."""
    (branch,) = [
        node
        for statement in _device_body(code)
        for node in ast.walk(statement)
        if isinstance(node, ast.If)
        and re.fullmatch(r"carried_fold_group_valid(_\d+)?", ast.unparse(node.test))
    ]
    return (
        "\n".join(ast.unparse(statement) for statement in branch.body),
        "\n".join(ast.unparse(statement) for statement in branch.orelse),
    )


def test_a_valid_group_folds_its_literals() -> None:
    # 100 rows in blocks of 24 on tiles of 16: a group whose lanes are all
    # rows of the block has weight 1 in every lane, so its tree divides by
    # nothing and its loads have no guard; any other group is folded as
    # without the knob.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_fold_block_welford, (torch.zeros((100, 6)), 24))
        code = bound.to_code(
            helion.Config(
                **{**_VALID, "block_sizes": [1, 1, 16], "num_threads": [1, 1, 2]}
            )
        )
    valid, general = _branches(code)
    assert " / " not in valid and "cute.math.div" not in valid
    assert " / " in general or "cute.math.div" in general
    assert ".load() if " not in valid and ".load() if " in general
    assert "lanes_present" not in valid and "lanes_present" in general
    # The weights of the tree's levels: 1 and 1, 2 and 2, 4 and 4.
    assert "cutlass.Float32(0.5)" in valid
    # The loads' list and one list of lanes: the values.  The other two
    # inputs are literals.
    assert valid.count(".append(") == 2 and general.count(".append(") == 5
    # One condition for the group, from the lanes' index arithmetic alone.
    predicate = code[: code.index("if carried_fold_group_valid")]
    assert ".load()" not in predicate[predicate.index("carried_fold_group_valid") :]


def test_the_groups_condition_runs_index_statements_only() -> None:
    # Four rows a thread in two unrolled pairs: the rolled loop over the
    # pairs is made a trace-time loop around them, and the group's one
    # condition is taken from the index statements of both loops.  The list
    # of the pair's loads, which the outer loop creates beside them, is no
    # index statement and stays out of the condition's loops (a list the
    # branch behind them creates again is another type to the DSL).
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_fold_block_welford, (torch.zeros((100, 6)), 24))
        code = bound.to_code(
            helion.Config(
                block_sizes=[1, 2, 4],
                num_threads=[1, 2, 1],
                cute_lane_unroll=2,
                cute_fold_valid_groups=True,
            )
        )
    assert "_lane_unroll_loads_0 = []" in code
    predicate = code[: code.index("if carried_fold_group_valid")]
    predicate = predicate[predicate.index("carried_fold_group_valid") :]
    assert "_lane_unroll_loads" not in predicate and ".load()" not in predicate
    assert predicate.count("cutlass.range_constexpr(2)") >= 2
    valid, general = _branches(code)
    assert "carried_fold_lanes[3]" in valid and "carried_fold_lanes[4]" not in valid


def test_a_name_that_a_loop_assigns_is_no_literal() -> None:
    # The valid copy's statements take a name that is assigned once, to a
    # literal, as that literal.  A trace-time loop that assigns the name
    # again makes it a value of the trip, in the loop and behind it; a name
    # that the loop only reads stays the literal.
    module = ast.parse(
        "x = cutlass.Float32(1.0)\n"
        "for lane in cutlass.range_constexpr(2):\n"
        "    y = x + cutlass.Float32(1.0)\n"
        "    x = y\n"
        "z = x\n"
        "w = cutlass.Float32(2.0)\n"
        "for lane in cutlass.range_constexpr(2):\n"
        "    u = w + cutlass.Float32(1.0)\n"
        "t = w\n"
    )
    carried_fold_lowering._fold_statement_literals(module.body, {})
    assert ast.unparse(module) == (
        "x = cutlass.Float32(1.0)\n"
        "for lane in cutlass.range_constexpr(2):\n"
        "    y = x + cutlass.Float32(1.0)\n"
        "    x = y\n"
        "z = x\n"
        "w = cutlass.Float32(2.0)\n"
        "for lane in cutlass.range_constexpr(2):\n"
        "    u = cutlass.Float32(3.0)\n"
        "t = cutlass.Float32(2.0)"
    )


@pytest.mark.parametrize(
    "expression",
    [
        # Subnormal operands with a normal quotient: a division that flushes
        # them to zero returns a NaN.
        (
            "cute.math.div(cutlass.Float32(5.877471754111438e-39), "
            "cutlass.Float32(5.877471754111438e-39), approx=True, ftz=True)"
        ),
        # A divisor above 2**126: an approximate fp32 division returns zero.
        (
            "cute.math.div(cutlass.Float32(1.7014118346046923e+38), "
            "cutlass.Float32(1.7014118346046923e+38), approx=True, ftz=True)"
        ),
        "cutlass.Float32(1.0) / cutlass.Float32(1.7014118346046923e+38)",
        # A subnormal operand, and a subnormal result.
        "cutlass.Float32(5.877471754111438e-39) * cutlass.Float32(2.0)",
        "cutlass.Float32(1.1754943508222875e-38) * cutlass.Float32(0.5)",
        "cutlass.Float32(5.877471754111438e-39) < cutlass.Float32(1.0)",
        # A negative zero has no spelling that keeps its sign in the DSL's
        # constant cache.
        "cutlass.Float32(0.0) * -2.0",
        "cutlass.Float32(0.0) * cutlass.Float32(-1.0)",
        # The DSL computes with literals at Python's precision and narrows
        # the result when it emits it: a sum that fp32 would round (the DSL
        # gives 1.0 for the whole expression, fp32 arithmetic 0.0), an
        # operand that fp32 does not hold, an integer above 2**24 (which
        # the DSL compares in fp64).
        (
            "cutlass.Float32(16777216.0) + cutlass.Float32(1.0)"
            " - cutlass.Float32(16777216.0)"
        ),
        "cutlass.Float32(0.1) + cutlass.Float32(0.25)",
        "cutlass.Float32(1.0) * 0.1",
        "cutlass.Float32(4294967296.0) < 4294967297",
        # Two Python floats are fp32 numbers once a select between them is
        # a run-time value: 1.1 is none.
        "1.0 + 0.1",
        "0.1 < 0.3",
        # An integer outside Int32 makes the DSL's operation an fp64 one.
        "cutlass.Float32(1.0) * 4294967296",
        # A quotient that underflows to zero is not the exact one.
        "cutlass.Float32(1.1754943508222875e-38) / cutlass.Float32(16777216.0)",
        # A bare float that meets an integer outside Int32 is an fp64
        # operation at run time; integers have a width there.
        "1.0 * 4294967296",
        "2147483647 + 1",
        # The floats that have no literal: Python would raise here.
        "float('inf') / 0.0",
        "float('nan') < 1.0",
    ],
)
def test_literals_the_device_may_compute_otherwise_are_not_folded(
    expression: str,
) -> None:
    node = ast.parse(expression, mode="eval").body
    folded = carried_fold_lowering._Literals({}).visit(node)
    assert ast.unparse(folded) == ast.unparse(ast.parse(expression, mode="eval").body)


_D = carried_fold_lowering._DEVICE


# The copy for a group whose index conditions hold resolves the selects on
# them.  A select that the general copy runs on the device hands on a value
# of the device of its type; a constant that stood in its place as it is
# written would be one the DSL computes with when it traces the kernel
# (Python's arithmetic: floats at full precision, integers without a width,
# a division by zero an error).  So the operand a resolved select keeps is
# handed to the DSL as a value of the device (``_D``), and so is every
# literal the folder computes from one.  Each case is a way a constant
# could reach the DSL's own arithmetic otherwise.
@pytest.mark.parametrize(
    ("source", "resolved"),
    [
        # A weight of one: what is exact is folded, and what is left meets
        # the device's values as one of them.
        ("w = 1.0 if valid else 0.0\ny = x * w", f"w = {_D}(1.0)\ny = x * {_D}(1.0)"),
        (
            (
                "w = 1.0 if valid else 0.0\nn = w + w\n"
                "q = cute.math.div(w, n, approx=True)\ny = x * q"
            ),
            f"w = {_D}(1.0)\nn = {_D}(2.0)\nq = {_D}(0.5)\ny = x * {_D}(0.5)",
        ),
        # A kept operand that is a value of the device already.
        ("y = x if valid else 0.0", f"y = {_D}(x)"),
        # A sum that fp32 rounds, a constant that fp32 does not hold, a
        # Boolean in integer arithmetic, a division by zero: operations of
        # the device on its values, as in the general copy.
        (
            "w = 16777216.0 if valid else 0.0\ny = x * ((w + 1.0) - 16777216.0)",
            f"w = {_D}(16777216.0)\ny = x * ({_D}(16777216.0) + 1.0 - 16777216.0)",
        ),
        ("y = x * (0.1 if valid else 0.0)", f"y = x * {_D}(0.1)"),
        (
            "b = True if valid else flag\ny = (b + 2147483647) > 2147483647",
            f"b = {_D}(True)\ny = {_D}(True) + 2147483647 > 2147483647",
        ),
        (
            (
                "for lane in cutlass.range_constexpr(2):\n"
                "    y = lane // (0 if valid else 1)"
            ),
            f"for lane in cutlass.range_constexpr(2):\n    y = lane // {_D}(0)",
        ),
        # A kept operand that is neither a literal nor a value of the
        # device: the index of a trace-time loop.
        (
            (
                "for lane in cutlass.range_constexpr(2):\n"
                "    p = (lane == 0) if valid else (sample.load() > 0)\n"
                "    y = 1.0 / (0.0 if p else x)"
            ),
            (
                "for lane in cutlass.range_constexpr(2):\n"
                f"    p = {_D}(lane == 0)\n"
                "    y = 1.0 / (0.0 if p else x)"
            ),
        ),
        # A select that the folder decides on a value of the device.
        (
            (
                "wt = 1.0 if valid else 0.0\n"
                "y = x * cutlass.Int32(0.99999999 if wt == 1.0 else 0.0)"
            ),
            f"wt = {_D}(1.0)\ny = x * cutlass.Int32({_D}(0.99999999))",
        ),
        # A select is resolved where its condition is predicates alone: how
        # the DSL runs a select is the whole condition's to decide (``False
        # and valid`` is Python's False, and Python selects).
        ("y = x if valid and inside else 0.0", f"y = {_D}(x)"),
        (
            "y = x * cutlass.Int32(0.0 if False and valid else 0.99999999)",
            "y = x * cutlass.Int32(0.0 if False and valid else 0.99999999)",
        ),
        (
            "y = x * (0.5 if valid and flag else 0.0)",
            "y = x * (0.5 if valid and flag else 0.0)",
        ),
        # A select inside a kept operand, and one inside a dropped one.
        (
            "y = (x if flag else 1.0) if valid else (2.0 if valid else x)",
            f"y = {_D}(x if flag else 1.0)",
        ),
        # One value of the device for every select: the DSL's select
        # unwraps a list of one element, each select for itself.
        (
            "y = ([[1.0]] if inside else [[2.0]]) if valid else [3.0]",
            f"y = {_D}({_D}([[1.0]]))",
        ),
        # Nothing inside a select that stays is resolved: Python evaluates
        # its operands only as its condition decides.
        (
            "y = (1.0 / lane if valid else 0.0) if False and valid else x",
            "y = (1.0 / lane if valid else 0.0) if False and valid else x",
        ),
        # A division that the DSL emits for the device in either copy is a
        # value of the device once it is folded.
        (
            (
                "v = cute.math.div(1.0, 4.0, approx=True)\n"
                "y = x * ((v + 16777216.0) - 16777216.0)"
            ),
            f"v = {_D}(0.25)\ny = x * ({_D}(0.25) + 16777216.0 - 16777216.0)",
        ),
        # Nothing that only this copy holds as a constant: the statements'
        # own constants are the same in the general copy.
        ("c = 0.1 + 0.2\ny = x * c", "c = 0.1 + 0.2\ny = x * c"),
    ],
)
def test_a_copy_for_valid_lanes_holds_a_value_of_the_device_where_a_select_stood(
    source: str, resolved: str
) -> None:
    copies, presence = carried_fold_lowering._valid_statements(
        ast.parse(source).body,
        frozenset({"valid", "inside"}),
        "carried_fold",
    )
    assert "\n".join(ast.unparse(copy) for copy in copies) == resolved
    assert not presence


def test_the_predicates_are_the_conditions_of_the_selects_the_copy_resolves() -> None:
    # In the order Python evaluates them.  A condition with a literal or a
    # loaded value in it gives none, and nothing inside such a select does:
    # the group's condition evaluates its predicates when the kernel is
    # traced, and ``False and 7 // lane > 0`` never divides.
    def predicates(source: str) -> list[str]:
        return [
            ast.unparse(part)
            for part in carried_fold_lowering._resolvable(
                ast.parse(source, mode="eval").body,
                lambda part: (
                    carried_fold_lowering._literal(part) is None
                    and ".load()" not in ast.unparse(part)
                ),
            )
        ]

    assert predicates("a if p and q else b") == ["p", "q"]
    assert predicates("a if False and 7 // lane > 0 else b") == []
    assert predicates("a if p and x.load() > 0 else b") == []
    # (The operand a resolved select drops is not read.)
    assert predicates("(a if q else b) if p else (c if r else d)") == ["p", "q"]
    assert predicates("(a if 7 // lane > 0 else b) if False and p else c") == []
    assert predicates("f(a if p else b, c if q else d)") == ["p", "q"]
    # Nor does what Python may skip give one: an operand of ``and`` or
    # ``or`` behind the first, a comparison behind the first of a chain, a
    # lambda's body.
    assert predicates("False and (a if 7 // lane > 0 else b)") == []
    assert predicates("(a if p else b) or (c if q else d)") == ["p"]
    assert predicates("x < (a if p else b) < (c if q else d)") == ["p"]
    assert predicates("f(lambda: a if p else b)") == []


def test_a_condition_spelled_like_a_predicate_that_is_none_leaves_one_copy() -> None:
    # The copy resolves a select by the spelling of its condition.  A group
    # in which that spelling is also the condition of a select that is no
    # predicate where it stands (the name holds a loaded value in another
    # loop; the select is behind an ``and``) gets no copy.
    def sources(second: str, extra: str = "") -> list[str] | None:
        holder = ast.parse(
            "for lane in cutlass.range_constexpr(2):\n"
            "    p = base + lane < n\n"
            f"{extra}"
            "    fold = (fold, 0, True, x if p else y)\n"
            "for lane in cutlass.range_constexpr(2):\n"
            f"    p = {second}\n"
            "    fold = (fold, 0, True, x if p else y)\n"
        ).body
        found = carried_fold_lowering._group_predicates(holder, "fold")
        return None if found is None else sorted(found.sources)

    assert sources("base + lane < n") == ["p"]
    assert sources("flags.load() > 0") is None
    assert sources("base + lane < n", "    b = flag and (x if p else y)\n") is None
    # In the operand that a resolved select drops, nothing is resolved.
    assert sources("base + lane < n", "    b = x if p else (y if p else z)\n") == ["p"]
    # A nested loop reads the names as they are where it stands: ``p`` is
    # assigned behind it, so its select's condition is no predicate.
    nested = ast.parse(
        "for outer in cutlass.range_constexpr(2):\n"
        "    for lane in cutlass.range_constexpr(2):\n"
        "        fold = (fold, 0, True, x if p else y)\n"
        "    p = base + outer < n\n"
        "    q = z if p else w\n"
    ).body
    assert carried_fold_lowering._group_predicates(nested, "fold") is None


def test_a_condition_that_writes_what_the_group_reads_first_leaves_one_copy() -> None:
    # The group's condition runs the lanes' index statements ahead of the
    # two copies, under the lanes' names.  A group that reads such a name
    # before it assigns it (here the nested loop reads the ``p`` of before
    # the group on its first trip) would read what the condition left.
    def sources(first: str) -> list[str] | None:
        holder = ast.parse(
            "for outer in cutlass.range_constexpr(2):\n"
            "    for lane in cutlass.range_constexpr(2):\n"
            f"        fold = (fold, 0, True, {first})\n"
            "    p = base + outer < n\n"
            "    q = z if p else w\n"
        ).body
        found = carried_fold_lowering._group_predicates(holder, "fold")
        return None if found is None else sorted(found.sources)

    assert sources("x") == ["p"]
    assert sources("x if p != 0 else y") is None
    assert sources("x + outer") == ["p"]
    reads = carried_fold_lowering._reads_before_assigning
    assert reads(ast.parse("a = b\nb = 1").body, {"b"})
    assert not reads(ast.parse("b = 1\na = b").body, {"b"})
    assert not reads(ast.parse("a, b = 1, 2\nc = a + b").body, {"a", "b"})
    assert reads(ast.parse("b = b + 1").body, {"b"})
    assert reads(ast.parse("xs[i] = 1\ni = 0").body, {"i"})
    loop = "for i in cutlass.range_constexpr({trips}):\n    a = i\n"
    assert not reads(ast.parse(loop.format(trips=2)).body, {"i", "a"})
    # Only what is sure to assign counts: no augmented assignment of a
    # name not yet assigned, no loop that may have no trip, no target of
    # a comprehension.
    assert reads(ast.parse("b += 1\nb = 0").body, {"b"})
    assert not reads(ast.parse("b = 0\nb += 1").body, {"b"})
    assert reads(ast.parse(loop.format(trips=0) + "b = a").body, {"a"})
    assert reads(ast.parse("for i in range(n):\n    a = 0\nb = a").body, {"a"})
    # (A bound in a DSL integer type may wrap: no trip is sure.)
    wraps = loop.format(trips="cutlass.Int32(4294967295)") + "b = a"
    assert reads(ast.parse(wraps).body, {"a"})
    assert reads(ast.parse("t = [0 for b in (0,)]\na = b\nb = 1").body, {"b"})


def test_a_condition_that_a_pass_rewrote_is_refused() -> None:
    # ``guard_valid_copies`` puts each statement of a group's condition and
    # the copy for valid lanes behind a trace-time test.  It knows them by
    # their form; a kernel in which another pass changed that form is not
    # compiled with an unguarded copy.
    def guarded(source: str) -> str:
        body = carried_fold_lowering.guard_valid_copies(ast.parse(source).body)
        return "\n".join(ast.unparse(statement) for statement in body)

    assert guarded(
        "h = _cute_fold_all_hold(h, t)\nif h:\n    a = 1\nelse:\n    a = 2"
    ) == (
        "if cutlass.const_expr(h is not False):\n"
        "    h = _cute_fold_all_hold(h, t)\n"
        "if h:\n"
        "    if cutlass.const_expr(h is not False):\n"
        "        a = 1\n"
        "else:\n"
        "    a = 2"
    )
    for rewritten in (
        "u = t\nh = _cute_fold_all_hold(h, u) & k\nif h:\n    a = 1",
        "h = _cute_fold_all_hold(h, t)\nk = h\nif k:\n    a = 1",
    ):
        with pytest.raises(exc.BackendUnsupported, match="rewrote the condition"):
            guarded(rewritten)


_HELPERS_PROBE = """
import collections

import numpy as np

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from helion._compiler.cute.fold_valid_groups import all_hold
from helion._compiler.cute.fold_valid_groups import device_value

seen = {}
Pair = collections.namedtuple("Pair", "first second")


def kind(value):
    if isinstance(value, (tuple, list)):
        return type(value).__name__, [kind(element) for element in value]
    payload = getattr(value, "value", value)
    return type(value).__name__, not isinstance(payload, (bool, int, float))


def kinds(values):
    return type(values).__name__, [kind(value) for value in values]


@cute.jit
def traced(x: cutlass.Int32, z: cutlass.Float32, floats: cute.Tensor, ints: cute.Tensor):
    # The DSL's own selects, and its ``and``.
    seen["select"] = kind(0.1 if x < 4 else 0.2)
    seen["typed select"] = kind(0.1 if cutlass.Boolean(True) else 0.2)
    seen["python select"] = kind(0.1 if True else 0.2)
    seen["tuple select"] = kinds((0.99999999, 7) if x < 4 else (0.0, 7))
    seen["list select"] = kind([0.99999999] if x < 4 else [0.0])
    seen["nested select"] = kind(([[1.0]] if x < 4 else [[2.0]]) if x > 1 else [3.0])
    seen["named select"] = kind(Pair(0.99999999, 7) if x < 4 else Pair(0.0, 7))
    seen["and"] = kind((x < 4) and (x > 1))
    seen["and False"] = kind((x < 4) and False)
    seen["False and"] = kind(False and (x < 4))
    # ``device_value``.
    seen["float"] = kind(device_value(0.1))
    seen["int"] = kind(device_value(7))
    seen["bool"] = kind(device_value(True))
    seen["Float64"] = kind(device_value(cutlass.Float64(0.1)))
    seen["device"] = device_value(z) is z
    seen["tuple"] = kinds(device_value((0.99999999, 7)))
    seen["lists"] = kinds(device_value([0.5, z])), kind(device_value([0.99999999]))
    seen["nested"] = kind(device_value(device_value([[1.0]])))
    seen["named"] = kind(device_value(Pair(0.99999999, 7)))
    # Arithmetic on constants is the DSL's own, when it traces; with a
    # value of the device it is the device's.
    big = cutlass.Float32(16777216.0)
    constants = (big + 1.0) - 16777216.0
    values = (device_value(big) + 1.0) - 16777216.0
    seen["constants"] = kind(constants)
    seen["values"] = kind(values)
    floats[0] = constants
    floats[1] = values
    ints[0] = cutlass.Int32(0.99999999)
    ints[1] = cutlass.Int32(device_value((0.99999999, 7))[0])
    # A negative zero behind a positive one in the same context.
    ints[2] = cutlass.Float32(device_value(0.0)).bitcast(cutlass.Int32)
    ints[3] = device_value(-0.0).bitcast(cutlass.Int32)
    ints[4] = (-0.0 if x < 4 else 0.0).bitcast(cutlass.Int32)
    half = cutlass.BFloat16(device_value(cutlass.BFloat16(0.0)))
    ints[7] = cutlass.Int32(half.bitcast(cutlass.Uint16))
    half = device_value(cutlass.BFloat16(-0.0))
    ints[8] = cutlass.Int32(half.bitcast(cutlass.Uint16))
    byte = cutlass.Float8E4M3FN(device_value(cutlass.Float8E4M3FN(0.0)))
    ints[9] = cutlass.Int32(byte.bitcast(cutlass.Uint8))
    byte = device_value(cutlass.Float8E4M3FN(-0.0))
    ints[10] = cutlass.Int32(byte.bitcast(cutlass.Uint8))
    byte = cutlass.Float8E5M2(device_value(cutlass.Float8E5M2(0.0)))
    ints[11] = cutlass.Int32(byte.bitcast(cutlass.Uint8))
    byte = device_value(cutlass.Float8E5M2(-0.0))
    ints[12] = cutlass.Int32(byte.bitcast(cutlass.Uint8))
    # ``all_hold``: conditions of the device, and one Python decides, after
    # which nothing is evaluated and the copy is not traced.
    holds = all_hold(cutlass.Boolean(True), x < 4)
    seen["holds"] = kind(holds)
    # A constant of a DSL type is Python's to decide on CuTe DSL 4.9.0,
    # which then skips the operand it does not select: the same False.
    seen["typed holds"] = all_hold(holds, cutlass.Boolean(True))
    typed = all_hold(holds, cutlass.Boolean(False))
    if cutlass.const_expr(typed is not False):
        typed = all_hold(typed, 1 // 0 > 0)
    seen["typed for good"] = all_hold(typed, x < 4)
    ran = cutlass.Int32(0)
    if holds:
        if cutlass.const_expr(holds is not False):
            seen["copy traced"] = True
            ran = cutlass.Int32(1)
    else:
        ran = cutlass.Int32(2)
    ints[5] = ran
    python = all_hold(holds, 3 < 4)
    seen["python holds"] = python
    if cutlass.const_expr(python is not False):
        python = all_hold(python, 1 // 0 > 0)
    seen["for good"] = all_hold(python, x < 4)
    ran = cutlass.Int32(0)
    if python:
        if cutlass.const_expr(python is not False):
            seen["python copy traced"] = True
            ran = cutlass.Int32(1)
    else:
        ran = cutlass.Int32(2)
    ints[6] = ran


floats = np.zeros(2, dtype=np.float32)
ints = np.zeros(13, dtype=np.int32)
traced(cutlass.Int32(3), cutlass.Float32(2.0), from_dlpack(floats), from_dlpack(ints))
"""


def test_the_helpers_of_a_copy_for_valid_lanes_do_what_the_dsls_select_does(
    tmp_path: Path,
) -> None:
    # Traced and run by the DSL itself, on CPU (it reads a function's
    # source from its file).  ``device_value`` gives a constant the type and
    # the kind of value that a select on the device hands on; ``all_hold``
    # is a bare False, for good, once Python decides a condition in some
    # release (a bare Python value, a constant of a DSL type), and the
    # generated code's trace-time test of it keeps the next condition from
    # being evaluated and the copy from being traced.
    pytest.importorskip("cutlass")
    path = tmp_path / "fold_valid_groups_probe.py"
    path.write_text(_HELPERS_PROBE)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    device = ("Float32", True)
    # CuTe DSL 4.9.0 decides a select on a constant of a DSL type when it
    # traces, as Python's; up to 4.8.1 that select runs on the device.
    installed = installed_cute_dsl_version()
    assert installed is not None
    typed = ("float", False) if installed >= Version("4.9.0") else device
    assert module.seen == {
        "select": device,
        "typed select": typed,
        "python select": ("float", False),
        "tuple select": ("tuple", [device, ("Int32", True)]),
        "list select": device,
        "nested select": device,
        "named select": module.seen["named"],
        "and": ("Boolean", True),
        "and False": ("Boolean", True),
        "False and": ("bool", False),
        "float": device,
        "int": ("Int32", True),
        "bool": ("Boolean", True),
        "Float64": ("Float64", True),
        "device": True,
        "tuple": ("tuple", [device, ("Int32", True)]),
        "lists": (("list", [device, device]), device),
        "nested": device,
        "named": module.seen["named select"],
        "constants": ("Float32", False),
        "values": device,
        "holds": ("Boolean", True),
        "typed holds": False,
        "typed for good": False,
        "copy traced": True,
        "python holds": False,
        "for good": False,
    }
    # The constants' sum is Python's (1.0), the value's is fp32's (0.0).
    assert module.floats.tolist() == [1.0, 0.0]
    # A cast of the constant truncates it; of the value, fp32's 1.0.  The
    # zeros keep their signs, as the DSL's select keeps them (fp32, and at
    # the end bf16 and the two FP8 types).  The copy runs under conditions
    # of the device and not under Python's.
    assert module.ints.tolist() == [
        *(0, 1, 0, -(2**31), -(2**31), 1, 2, 0, 2**15),
        *(0, 0x80, 0, 0x80),
    ]
    # A named tuple is what the DSL's select makes of it, with values of
    # the device.
    assert module.seen["named"][1] == [device, ("Int32", True)]


def test_literals_fold_as_ieee_arithmetic_does() -> None:
    fold = carried_fold_lowering._Literals({})
    for expression, expected in (
        ("cutlass.Float32(1.0) + cutlass.Float32(2.0)", "cutlass.Float32(3.0)"),
        ("cutlass.Float32(3.0) / cutlass.Float32(4.0)", "cutlass.Float32(0.75)"),
        # No power of two: the quotient is the division's to round.
        (
            "cutlass.Float32(1.0) / cutlass.Float32(3.0)",
            "cutlass.Float32(1.0) / cutlass.Float32(3.0)",
        ),
        ("cutlass.Float32(1.0) if 2.0 == 2.0 else x", "cutlass.Float32(1.0)"),
        # Exact in fp32, operands and result: Welford's literal weights.
        ("cutlass.Float32(16.0) * cutlass.Float32(0.5)", "cutlass.Float32(8.0)"),
        ("cutlass.Float32(8.0) + 8", "cutlass.Float32(16.0)"),
        # A comparison of DSL values is a DSL Boolean, of Python's a bool.
        ("cutlass.Float32(3.0) < 4", "cutlass.Boolean(True)"),
        ("3.0 < 4", "True"),
        # fp64 arithmetic is Python's: folded as it rounds.
        (
            "cutlass.Float64(0.1) + cutlass.Float64(0.2)",
            "cutlass.Float64(0.30000000000000004)",
        ),
        # Python scalars: integers as Python computes them within Int32,
        # floats where fp32 holds operands and result.
        ("2 + 3", "5"),
        ("2147483647 - 1", "2147483646"),
        ("1.0 + 2.0", "3.0"),
        ("1.0 / 2.0", "0.5"),
        ("cutlass.Float32(1.0) * 65536", "cutlass.Float32(65536.0)"),
        ("-cutlass.Float32(2.0)", "cutlass.Float32(-2.0)"),
    ):
        folded = fold.visit(ast.parse(expression, mode="eval").body)
        assert ast.unparse(folded) == expected, expression


def test_a_literal_from_a_value_of_the_device_is_one() -> None:
    # What the folder computes from a constant that stands for a value of
    # the device stands for one too.  A select that it decides is Python's
    # where its condition is a bare Python value in the general copy as
    # well; on a value of the device the DSL runs it on the device, and its
    # operand is a value of the device.  A select on a bare constant of a
    # DSL type stays as it is written: the general copy has the same, and
    # which of the two it is depends on the DSL's release.
    fold = carried_fold_lowering._Literals({})
    for expression, expected in (
        (
            f"{_D}(cutlass.Float32(1.0)) + cutlass.Float32(1.0)",
            f"{_D}(cutlass.Float32(2.0))",
        ),
        (f"{_D}(1.0) == 1.0", f"{_D}(True)"),
        (f"0.5 if {_D}(True) else x", f"{_D}(0.5)"),
        # One for every select: each unwraps a list of one element.
        (
            f"([[1.0]] if {_D}(True) else [[2.0]]) if {_D}(True) else [3.0]",
            f"{_D}({_D}([[1.0]]))",
        ),
        (f"(0.5 if {_D}(True) else x) if {_D}(True) else y", f"{_D}(0.5)"),
        (f"x * {_D}(0.5)", f"x * {_D}(0.5)"),
        ("0.5 if True else x", "0.5"),
        ("0.5 if 2.0 == 2.0 else x", "0.5"),
        ("0.5 if cutlass.Boolean(True) else x", "0.5 if cutlass.Boolean(True) else x"),
        (
            "0.5 if cutlass.Float32(3.0) < 4 else 1.0 + 2.0",
            "0.5 if cutlass.Boolean(True) else 3.0",
        ),
        (f"0.5 if cutlass.Boolean({_D}(True)) else x", f"{_D}(0.5)"),
        # A constant that the device holds as another number is none the
        # folder computes with.
        (f"{_D}(0.1) + 0.5", f"{_D}(0.1) + 0.5"),
        (f"{_D}(4294967296) + 1", f"{_D}(4294967296) + 1"),
        # The DSL emits ``cute.math.div`` for the device whatever its
        # operands: its folded quotient is a value of the device.
        (
            "cute.math.div(cutlass.Float32(3.0), cutlass.Float32(2.0), approx=True)",
            f"{_D}(cutlass.Float32(1.5))",
        ),
        ("cute.math.div(1.0, 4.0, approx=True)", f"{_D}(0.25)"),
    ):
        folded = fold.visit(ast.parse(expression, mode="eval").body)
        assert ast.unparse(folded) == expected, expression


def test_a_constant_under_a_resolved_select_is_a_value_of_the_device() -> None:
    # In a row's block the weight is arithmetic on a constant that a select
    # on the row's index hands on: ``(16777216.0 + step) - 16777216.0``.
    # With a step of 2 the folder computes it, as the device does (2.0).
    # With a step of 1 the sum is no fp32 number: the device rounds it and
    # the weight is 0.0, where the DSL would compute 1.0 from the constants
    # when it traces the kernel.  The copy for a valid group hands the DSL
    # the constant as a value of the device, so the device computes there
    # too (``test_cuda_valid_groups_compute_constants_on_the_device``).
    config = helion.Config(
        block_sizes=[1, 2, 8],
        num_threads=[1, 2, 1],
        cute_lane_unroll=8,
        cute_fold_valid_groups=True,
    )
    for step, folded in ((2.0, True), (1.0, False)):
        with mock_cuda_unavailable(), forbid_native_compile():
            bound = cpu_bind(_fold_masked_constants, (torch.zeros((100, 6)), 24, step))
            code = bound.to_code(config)
        valid, _general = _branches(code)
        # The sum is the folder's where it is exact, and the device's.
        assert (f"= {_D}(cutlass.Float32(16777216.0)) + 1.0" in valid) != folded, step
        assert (f"= {_D}(cutlass.Float32(2.0))" in valid) == folded, step
        # A load is a value of the device as it stands.
        assert ".load()\n" in valid and f"{_D}((" not in valid
        # Each condition, and the copy, behind a trace-time test that no
        # condition before it was Python's to decide.
        guard = "if cutlass.const_expr(carried_fold_group_valid is not False):"
        conditions = code.count("carried_fold_group_valid = _cute_fold_all_hold(")
        assert conditions >= 1 and code.count(guard) == conditions + 1
        assert valid.startswith(guard)


def test_a_tree_of_literal_lanes_is_the_devices_where_it_is_not_exact() -> None:
    # The general copy combines its lanes on the device: a partial tile's
    # selects on their presence hand on fp32 values at every node of the
    # tree.  With the presence resolved the lanes are literals.  2 + 2 + 1
    # and on are fp32 numbers, which the folder computes; 8388608 +
    # 8388608 + 1 is none, and the node is a value of the device that the
    # next one adds to on the device, as the general copy does.
    config = helion.Config(
        block_sizes=[1, 16],
        num_threads=[1, 2],
        cute_lane_unroll=8,
        cute_fold_valid_groups=True,
    )
    for value, exact in ((2.0, True), (8388608.0, False)):
        with mock_cuda_unavailable(), forbid_native_compile():
            bound = cpu_bind(_fold_constant_lanes, (torch.zeros((64, 1000)), value))
            code = bound.to_code(config)
        valid, _general = _branches(code)
        nodes = valid.count(f" = {_D}(cutlass.Float32(v_")
        assert nodes == (0 if exact else 7), value
        assert (f"{_D}(cutlass.Float32(23.0))" in valid) == exact, value


def test_a_group_without_index_conditions_has_one_copy() -> None:
    # The tile divides the extent and nothing is masked: no select to
    # resolve, so the knob leaves the code as it is.
    config = {"block_sizes": [1, 8], "num_threads": [1, 1], "cute_lane_unroll": 8}
    off = _render(_fold_welford, (4, 64), **config)
    on = _render(_fold_welford, (4, 64), **config, cute_fold_valid_groups=True)
    assert "carried_fold_group_valid" not in on
    assert on == off


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cute_fold_all_hold(x: torch.Tensor) -> torch.Tensor:
    """``_fold_plus_one`` under the name of a helper of the copy for valid
    lanes."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            chunk = hl.reduce(_plus_one, x[tile_m, tile_n], dim=1)
            acc = _plus_one(acc, chunk)
        out[tile_m] = acc
    return out


def test_a_kernel_named_as_a_helper_keeps_one_element_a_trip() -> None:
    # The generated module defines the host function, by the kernel's name,
    # after it imported the helper of that name: the calls of the fold's
    # code would reach the host function.  The loop is refused, the tile
    # keeps its pin and the kernel the code it had.
    kernel = _cute_fold_all_hold
    assert kernel.name in carried_fold.HELPERS
    bound = _bind(kernel, (4, 100))
    (refusal,) = _proofs(bound)
    assert isinstance(refusal, carried_fold.Refusal)
    assert "named as a helper" in refusal.reason
    spec = bound.config_spec
    assert not spec.cute_carried_fold_block_ids
    assert spec.default_config().block_sizes[1] == 1
    code = _render(kernel, (4, 100))
    assert "carried_fold_count" not in code
    assert not _calls(code, "_cute_fold_all_hold")
    assert not _calls(code, "_cute_fold_device_value")
    # (the same loop under another name is folded)
    assert isinstance(
        _proofs(_bind(_fold_plus_one, (4, 100)))[0], carried_fold.CarriedFold
    )


def test_the_knob_needs_a_fold_and_unrolled_lanes() -> None:
    bound = _bind(_fold_plus_one, (4, 100))
    spec = bound.config_spec
    with bound.env:
        rolled = spec.normalized_config(
            helion.Config(
                block_sizes=[1, 16], num_threads=[1, 1], cute_fold_valid_groups=True
            )
        )
        packets = spec.normalized_config(
            helion.Config(
                block_sizes=[1, 16],
                num_threads=[1, 1],
                cute_vector_widths=[1, 4],
                cute_fold_valid_groups=True,
            )
        )
    assert rolled.config["cute_fold_valid_groups"] is False
    # A packet's vector lanes are a trace-time group without an unroll.
    assert packets.config["cute_fold_valid_groups"] is True
    assert "cute_fold_valid_groups" in spec.default_config().config
    without = _bind(_builtin_sum, (4, 100)).config_spec
    assert "cute_fold_valid_groups" not in without.default_config().config
    with pytest.raises(exc.InvalidConfig, match="cute_fold_valid_groups requires"):
        without.normalize(helion.Config(cute_fold_valid_groups=True))


# ---------------------------------------------------------------------------
# Seeds.


def test_a_fold_kernel_gets_layout_seeds() -> None:
    bound = _bind(_fold_plus_one, (64, 4096))
    spec = bound.config_spec
    seeds = [
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_fold_valid_groups")
    ]
    assert [
        (
            seed["block_sizes"],
            seed["num_threads"],
            seed.get("cute_vector_widths", [1, 1])[1],
        )
        for seed in seeds
    ] == [
        ([1, 4096], [1, 128], 16),
        ([1, 1024], [1, 128], 1),
        ([1, 512], [1, 32], 8),
        ([16, 16], [16, 2], 1),
        ([32, 8], [0, 1], 1),
    ]
    for seed in seeds:
        packet = seed.get("cute_vector_widths", [1, 1])[1]
        assert seed["cute_lane_unroll"] == min(
            16, seed["block_sizes"][1] // max(1, seed["num_threads"][1]) // packet
        )
        with bound.env:
            normalized = spec.normalized_config(helion.Config(**seed)).config
        assert {key: normalized[key] for key in seed} == seed
    # The first of them is the autotune-off default, and renders (the
    # layouts' own tests render the others' forms).
    default = spec.default_config().config
    assert {key: default[key] for key in seeds[0]} == seeds[0]
    with mock_cuda_unavailable(), forbid_native_compile():
        assert "carried_fold_count" in bound.to_code(spec.default_config())


def test_a_fold_that_cannot_join_gets_the_one_thread_seed() -> None:
    bound = _bind(_fold_in_branch, (64, 4096), (1,))
    seeds = [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_fold_valid_groups")
    ]
    assert [(seed["block_sizes"], seed["num_threads"]) for seed in seeds] == [
        ([32, 8], [0, 1])
    ]


def test_kernels_without_a_fold_are_as_they_were() -> None:
    # A whole-dim custom reduction rolls and joins as before, and a built-in
    # sum over a tile's dim goes through the lane split: neither has a
    # carried fold, a seed of one or its knob.
    for kernel in (_whole_dim, _builtin_sum):
        bound = _bind(kernel, (64, 1000))
        spec = bound.config_spec
        assert not spec.cute_carried_fold_block_ids
        assert not _proofs(bound)
        assert not any(
            "cute_fold_valid_groups" in seed.config
            for seed in spec.compiler_seed_configs
        )
        with mock_cuda_unavailable(), forbid_native_compile():
            assert "carried_fold_count" not in bound.to_code(spec.default_config())


# ---------------------------------------------------------------------------
# The generated kernels, run on CPU.


_LAYOUTS = [
    pytest.param({"block_sizes": [1, 1], "num_threads": [1, 1]}, id="one-element"),
    pytest.param({"block_sizes": [2, 8], "num_threads": [1, 1]}, id="rolled-lanes"),
    pytest.param({"block_sizes": [1, 64], "num_threads": [1, 1]}, id="long-lane-loop"),
    pytest.param(
        {"block_sizes": [1, 16], "num_threads": [1, 1], "cute_lane_unroll": 4},
        id="groups-of-four",
    ),
    pytest.param(
        {"block_sizes": [2, 64], "num_threads": [2, 8], "cute_lane_unroll": 8},
        id="one-warp",
    ),
    pytest.param(
        {
            "block_sizes": [1, 16],
            "num_threads": [1, 2],
            "cute_lane_unroll": 8,
            "cute_lane_layouts": ["blocked", "strided"],
        },
        id="strided",
    ),
    pytest.param(
        {"block_sizes": [1, 256], "num_threads": [1, 128], "cute_lane_unroll": 2},
        id="four-warps",
    ),
    pytest.param(
        {"block_sizes": [4, 8], "num_threads": [4, 8]}, id="one-lane-a-thread"
    ),
    pytest.param(
        {**_PACKETS, "cute_uniform_lane_compares": True}, id="packets-in-a-warp"
    ),
    pytest.param(
        {
            "block_sizes": [4, 32],
            "num_threads": [4, 1],
            "cute_vector_widths": [1, 4],
        },
        id="rolled-packets",
    ),
]


def _emulated(
    kernel: helion.Kernel, args: tuple[object, ...], **config: object
) -> tuple[torch.Tensor, ...]:
    """What the kernel generated for ``config`` returns on the CPU emulator.

    The emulator runs scalar kernels, so the packed lane pairs stay out:
    ``cute_pair_lane_math`` is on wherever a kernel offers it and its
    config leaves it out."""
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        chosen = helion.Config(**config) if config else spec.default_config()
        if "cute_pair_lane_math" in spec._flat_fields():
            chosen = helion.Config(**{**chosen.config, "cute_pair_lane_math": False})
        code = bound.to_code(chosen)
    result = emulate(code, kernel.name, args)
    return result if isinstance(result, tuple) else (result,)


@functools.cache
def _integers(shape: tuple[int, ...]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(-40, 40, shape, generator=generator).to(torch.float32)


def _has_trace_time_group(config: dict[str, object]) -> bool:
    """Whether a layout has a group that ``cute_fold_valid_groups`` copies."""
    return config.get("cute_lane_unroll", 1) != 1 or "cute_vector_widths" in config


# Ten layouts by three extents (a multiple of every tile, one that leaves
# a partial last tile and threads without an element, one shorter than a
# tile): the masks differ by extent in every layout.  A layout with a
# trace-time group runs with ``cute_fold_valid_groups`` off and on.
@pytest.mark.parametrize("config", _LAYOUTS)
@pytest.mark.parametrize("extent", [512, 300, 5])
def test_emulated_exact_folds_match_the_reference(
    config: dict[str, object], extent: int
) -> None:
    # Sums of small integers with one more per combine, a largest magnitude
    # and a count: every grouping gives the same fp32 values, so a lane
    # that is folded twice, left out or folded although it is no element
    # changes the result.
    x = _integers((4, extent))
    for knob in (False, True) if _has_trace_time_group(config) else (False,):
        layout = {**config, "cute_fold_valid_groups": True} if knob else config
        (out,) = _emulated(_fold_plus_one, (x,), **layout)
        assert torch.equal(out, x.sum(1) + extent)
        # The carried value is the combine's right operand and is not zero.
        (right,) = _emulated(_fold_plus_one_right, (x,), **layout)
        assert torch.equal(right, x.sum(1) + extent + 3)
        peak, count = _emulated(_fold_peak_count, (x,), **layout)
        assert torch.equal(peak, x.abs().amax(1))
        assert torch.equal(count, torch.full_like(count, extent))


@pytest.mark.parametrize(
    "config",
    [
        {"block_sizes": [4, 16], "num_threads": [4, 1], "cute_lane_unroll": 4},
        {"block_sizes": [2, 64], "num_threads": [2, 8], "cute_lane_unroll": 8},
        {"block_sizes": [1, 256], "num_threads": [1, 128], "cute_lane_unroll": 2},
    ],
    ids=["one-thread", "one-warp", "four-warps"],
)
def test_emulated_boolean_folds_match_the_reference(config: dict[str, object]) -> None:
    # The parity of a row.  Shared memory holds no Boolean (one bit gives an
    # allocation no alignment), so the warps' partials cross it as Int32.
    generator = torch.Generator().manual_seed(2)
    x = torch.rand((4, 300), generator=generator) < 0.5
    with mock_cuda_unavailable(), forbid_native_compile():
        code = cpu_bind(_fold_xor, (x,)).to_code(helion.Config(**config))
    assert "alloc_smem(cutlass.Boolean" not in code
    # A warp's partial is read back from its Int32 as a Boolean.
    staged = re.findall(r"carried_fold_warp_partial\w* = \w+\[\d+\] != 0", code)
    assert len(staged) == config["num_threads"][1] // 32 * (
        config["num_threads"][1] > 32
    )
    assert torch.equal(emulate(code, _fold_xor.name, (x,)), x.sum(1) % 2 == 1)


def test_emulated_fold_keeps_a_carry_named_like_its_counter() -> None:
    # The fold's counter and slots take their names from the allocator: a
    # carried value called ``carried_fold_count`` keeps its 3.
    x = _integers((4, 300))
    for config in (
        {"block_sizes": [1, 16], "num_threads": [1, 1], "cute_lane_unroll": 4},
        {"block_sizes": [1, 256], "num_threads": [1, 128], "cute_lane_unroll": 2},
    ):
        (out,) = _emulated(_fold_named_like_the_fold, (x,), **config)
        assert torch.equal(out, x.sum(1) + 300 + 3)


def test_emulated_fmax_tie_is_the_reductions_under_fast_math_only() -> None:
    # A peak that starts at +0.0 over elements of -0.0.  Without
    # ``fast_math`` the loop is not folded: its update is the statement's
    # native call, which returns +0.0, as eager PyTorch does on a GPU.
    # Under ``fast_math`` the update is computed as the reduction computes
    # its combine, from the combine function's graph, where ``torch.fmax``
    # is the decomposition that returns its right operand on a tie: -0.0,
    # as on Triton (docs/backends.md).  (The emulator's native extremum is
    # PTX's definition; ``test_cuda_an_fmax_tie_is_eagers_zero_without_fast_math``
    # is the device's.)
    x = torch.full((4, 64), -0.0)
    layout: dict[str, object] = {"block_sizes": [1, 1], "num_threads": [1, 1]}
    peak, total = _emulated(_fold_fmax, (x,), **layout)
    assert not torch.signbit(peak).any()
    assert torch.equal(total, torch.zeros_like(total))
    peak, total = _emulated(_fold_fmax_fast_math, (x,), **layout)
    assert torch.signbit(peak).all()
    assert torch.equal(total, torch.zeros_like(total))


@pytest.mark.parametrize("config", _LAYOUTS)
def test_emulated_welford_statistics_match_float64(config: dict[str, object]) -> None:
    x = _integers((4, 300)) / 8
    values = x.double()
    for knob in (False, True) if _has_trace_time_group(config) else (False,):
        mean, m2, weight = _emulated(
            _fold_welford, (x,), **config, cute_fold_valid_groups=knob
        )
        expected = values.mean(1)
        torch.testing.assert_close(mean.double(), expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            m2.double(), ((values - expected[:, None]) ** 2).sum(1), rtol=1e-5, atol=0
        )
        assert torch.equal(weight, torch.full_like(weight, 300))


@pytest.mark.parametrize(
    "config",
    [
        {"block_sizes": [1, 1, 16], "num_threads": [1, 1, 2], "cute_lane_unroll": 8},
        {"block_sizes": [2, 4, 16], "num_threads": [2, 4, 2], "cute_lane_unroll": 8},
        {"block_sizes": [1, 2, 64], "num_threads": [1, 2, 1], "cute_lane_unroll": 16},
    ],
)
def test_emulated_valid_groups_return_the_general_folds_bits(
    config: dict[str, object],
) -> None:
    # 100 rows in blocks of 24: four whole blocks and one of four rows, and
    # tiles of 16 or 64 that end past a block.  The copy of a group whose
    # rows are all in the block folds its literal weights at compile time;
    # in IEEE fp32 without contraction, which is what the emulator runs,
    # that changes no bit of any result.
    x = _integers((100, 6)) / 8
    off = _emulated(_fold_block_welford, (x, 24), **config)
    on = _emulated(_fold_block_welford, (x, 24), **config, cute_fold_valid_groups=True)
    for general, valid in zip(off, on, strict=True):
        assert torch.equal(general, valid)
    mean, m2, weight = on
    for block in range(5):
        rows = x[block * 24 : (block + 1) * 24].double()
        torch.testing.assert_close(
            mean[block].double(), rows.mean(0), rtol=1e-5, atol=1e-5
        )
        assert torch.equal(weight[block], torch.full_like(weight[block], rows.size(0)))


def test_emulated_folds_that_cannot_join() -> None:
    x = _integers((4, 100))
    (out,) = _emulated(_fold_in_branch, (x, torch.ones(1)))
    assert torch.equal(out, x.sum(1) + 100)
    # The branch not taken: the carried value as it was.
    (out,) = _emulated(_fold_in_branch, (x, torch.zeros(1)))
    assert torch.equal(out, torch.zeros(4))
    (out,) = _emulated(_fold_fixed_block, (x,), block_sizes=[2])
    assert torch.equal(out, x.sum(1) + 100)
    (out,) = _emulated(_fold_dynamic, (x,))
    assert torch.equal(out, x.sum(1) + 100)


# ---------------------------------------------------------------------------
# On a device.


def _run(
    kernel: helion.Kernel, args: tuple[object, ...], **config: object
) -> tuple[torch.Tensor, ...]:
    bound = kernel.bind(args)
    if config:
        compiled = bound.compile_config(helion.Config(**config))
    else:
        compiled = bound.compile_config(bound.config_spec.default_config())
    result = compiled(*args)
    return result if isinstance(result, tuple) else (result,)


_DEVICE_LAYOUTS = [
    pytest.param({}, id="default"),
    *_LAYOUTS,
    pytest.param(
        {
            "block_sizes": [1, 1024],
            "num_threads": [1, 128],
            "cute_lane_unroll": 8,
            "cute_uniform_lane_compares": True,
            "cute_fold_valid_groups": True,
        },
        id="cell-seed",
    ),
    pytest.param(
        {
            "block_sizes": [2, 64],
            "num_threads": [2, 8],
            "cute_lane_unroll": 8,
            "cute_fold_valid_groups": True,
        },
        id="one-warp-valid-groups",
    ),
    pytest.param(
        {
            "block_sizes": [1, 2048],
            "num_threads": [1, 128],
            "cute_vector_widths": [1, 8],
            "cute_lane_unroll": 2,
            "cute_uniform_lane_compares": True,
            "cute_fold_valid_groups": True,
        },
        id="cell-seed-packets",
    ),
]


# Fourteen layouts (the default config, one element a trip, rolled and
# unrolled lanes, a warp, strided lanes, four warps, one lane a thread,
# packets in a warp, on one thread and across warps, and the knob's two
# copies in one warp and across warps) by three extents (a multiple of
# every tile, a partial last tile with threads that hold no element, an
# extent below a tile): each layout masks differently at each extent.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("config", _DEVICE_LAYOUTS)
@pytest.mark.parametrize("extent", [4096, 1000, 5])
def test_cuda_exact_folds_match_the_reference(
    config: dict[str, object], extent: int
) -> None:
    x = _integers((6, extent)).to(DEVICE)
    (out,) = _run(_fold_plus_one, (x,), **config)
    torch.testing.assert_close(out, x.sum(1) + extent, rtol=0, atol=0)
    (right,) = _run(_fold_plus_one_right, (x,), **config)
    torch.testing.assert_close(right, x.sum(1) + extent + 3, rtol=0, atol=0)
    peak, count = _run(_fold_peak_count, (x,), **config)
    torch.testing.assert_close(peak, x.abs().amax(1), rtol=0, atol=0)
    torch.testing.assert_close(count, torch.full_like(count, extent), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_boolean_folds_match_the_reference() -> None:
    # The default config (the warps of a CTA, joined through shared memory),
    # one warp and one thread.
    generator = torch.Generator().manual_seed(2)
    x = (torch.rand((6, 3000), generator=generator) < 0.5).to(DEVICE)
    expected = x.sum(1) % 2 == 1
    for config in (
        {},
        {"block_sizes": [2, 64], "num_threads": [2, 8], "cute_lane_unroll": 8},
        {"block_sizes": [2, 16], "num_threads": [2, 1], "cute_lane_unroll": 4},
    ):
        (out,) = _run(_fold_xor, (x,), **config)
        assert torch.equal(out, expected), config


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("config", _DEVICE_LAYOUTS)
def test_cuda_welford_statistics_match_float64(config: dict[str, object]) -> None:
    generator = torch.Generator().manual_seed(1)
    x = (torch.randn((6, 3000), generator=generator) * 2 + 0.75).to(
        DEVICE, torch.bfloat16
    )
    mean, m2, weight = _run(_fold_welford, (x,), **config)
    values = x.double()
    expected = values.mean(1)
    torch.testing.assert_close(mean.double(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        m2.double(), ((values - expected[:, None]) ** 2).sum(1), rtol=1e-5, atol=0
    )
    torch.testing.assert_close(weight, torch.full_like(weight, 3000), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "config",
    [
        {"block_sizes": [1, 1, 16], "num_threads": [1, 1, 2], "cute_lane_unroll": 8},
        {"block_sizes": [4, 4, 16], "num_threads": [4, 4, 2], "cute_lane_unroll": 8},
        {"block_sizes": [1, 1, 64], "num_threads": [1, 1, 32], "cute_lane_unroll": 2},
        {"block_sizes": [2, 16, 8], "num_threads": [2, 16, 1], "cute_lane_unroll": 8},
    ],
)
def test_cuda_valid_groups_fold_a_blocks_rows(config: dict[str, object]) -> None:
    # 1000 rows in blocks of 96: ten whole blocks and one of 40 rows, whose
    # masked rows have no weight.  The knob's copy of a whole group and the
    # general copy fold the same tree; FMA contraction may differ between
    # them, so they are held to the float64 statistics and not to each
    # other's bits (the reading to take on a device is in the test below).
    generator = torch.Generator().manual_seed(2)
    x = (torch.randn((1000, 17), generator=generator) * 2 + 0.75).to(
        DEVICE, torch.bfloat16
    )
    for knob in (False, True):
        mean, m2, weight = _run(
            _fold_block_welford, (x, 96), **config, cute_fold_valid_groups=knob
        )
        for block in range(11):
            rows = x[block * 96 : (block + 1) * 96].double()
            expected = rows.mean(0)
            torch.testing.assert_close(
                mean[block].double(), expected, rtol=1e-5, atol=1e-6
            )
            torch.testing.assert_close(
                m2[block].double(), ((rows - expected) ** 2).sum(0), rtol=1e-5, atol=0
            )
            assert (weight[block] == rows.size(0)).all()


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_valid_groups_return_the_general_folds_bits() -> None:
    # The knob's copy folds the same tree with literal weights.  On a GB300
    # it changes no bit of these results (as on the CPU emulator, which does
    # not contract); a compiler that contracts the two copies' products
    # differently would make this a comparison within a tolerance.
    generator = torch.Generator().manual_seed(3)
    x = (torch.randn((1000, 17), generator=generator) * 2 + 0.75).to(
        DEVICE, torch.bfloat16
    )
    config = {
        "block_sizes": [1, 1, 64],
        "num_threads": [1, 1, 8],
        "cute_lane_unroll": 8,
    }
    off = _run(_fold_block_welford, (x, 96), **config)
    on = _run(_fold_block_welford, (x, 96), **config, cute_fold_valid_groups=True)
    for general, valid in zip(off, on, strict=True):
        torch.testing.assert_close(general, valid, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_valid_groups_compute_constants_on_the_device() -> None:
    # Constants under the selects that the knob's copy resolves, in
    # arithmetic that fp32 rounds.  A row's weight in its block is
    # ``(16777216.0 + 1.0) - 16777216.0``: 0.0 on the device, so a block
    # folds zeros (a row past the tensor loads one) and returns the number
    # of its rows, 24; the DSL's own arithmetic on the constants would make
    # the weight 1.0 and return the rows' sum as well.  And lanes that all
    # hold 8388608.0, whose tree rounds at its first node.  The knob's copy
    # returns the general copy's bits.
    x = _integers((100, 6)).to(DEVICE) + 3
    layout = {"block_sizes": [1, 2, 8], "num_threads": [1, 2, 1], "cute_lane_unroll": 8}
    for knob in (False, True):
        (out,) = _run(
            _fold_masked_constants, (x, 24, 1.0), **layout, cute_fold_valid_groups=knob
        )
        torch.testing.assert_close(out, torch.full_like(out, 24.0), rtol=0, atol=0)
    lanes = torch.zeros((64, 1000), device=DEVICE)
    layout = {"block_sizes": [1, 16], "num_threads": [1, 2], "cute_lane_unroll": 8}
    (off,) = _run(_fold_constant_lanes, (lanes, 8388608.0), **layout)
    (on,) = _run(
        _fold_constant_lanes, (lanes, 8388608.0), **layout, cute_fold_valid_groups=True
    )
    torch.testing.assert_close(on, off, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_constant_lanes_are_combined_in_fp32() -> None:
    # Sixteen lanes of 8388608.0 in groups of four, none of them masked.
    # Every fp32 combine drops its one (8388608 + 8388608 + 1 is 16777216,
    # and so on up), so the fold is 2**27.  Combined as the DSL's numbers,
    # in doubles, a group is 33554435, which fp32 rounds up, and the fold
    # 2**27 + 16.
    x = torch.zeros((4, 16), device=DEVICE)
    (out,) = _run(
        _fold_constant_lanes, (x, 8388608.0), block_sizes=[1, 4], num_threads=[1, 1]
    )
    torch.testing.assert_close(out, torch.full_like(out, 2.0**27), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_combine_computes_on_one_operand_on_the_device() -> None:
    # One element a trip, constant lanes of 2**24 and a constant carried
    # value of 2**24: in fp32 each absorbs the combine's one and the fold is
    # 2**24.  Computed as the DSL's numbers, in doubles, neither does, and
    # the fold is zero.
    x = torch.zeros((4, 16), device=DEVICE)
    for sizes in ([1, 1], [1, 4]):
        (out,) = _run(
            _fold_absorbing_constants,
            (x, 16777216.0),
            block_sizes=sizes,
            num_threads=[1, 1],
        )
        torch.testing.assert_close(out, torch.full_like(out, 2.0**24), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_warps_join_unsigned_partials() -> None:
    # Two warps on a row of 32 bytes of 255 and 32 of 1: the first warp's
    # partial is 255, which the tree over the warps' partials must not read
    # from shared memory as -1.
    x = torch.ones((4, 64), dtype=torch.uint8, device=DEVICE)
    x[:, :32] = 255
    (out,) = _run(_fold_largest_byte, (x,), block_sizes=[1, 64], num_threads=[1, 64])
    torch.testing.assert_close(out, torch.full_like(out, 255), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "config", [_DEVICE_LAYOUTS[0], _DEVICE_LAYOUTS[4], _DEVICE_LAYOUTS[-2]]
)
def test_cuda_a_non_finite_element_reaches_the_statistics(
    config: dict[str, object],
) -> None:
    # An infinity or a NaN at the first lane, the last lane of a group, the
    # middle and the last element: the mean of its row is not finite, as
    # the recurrence returns it, and the other rows are untouched.  One
    # compile per layout (the default config, one warp with groups of
    # eight, four warps with the knob's two copies).
    bound = _fold_welford.bind((_integers((4, 1000)).to(DEVICE),))
    compiled = bound.compile_config(
        helion.Config(**config) if config else bound.config_spec.default_config()
    )
    clean = [0, 2, 3]
    for position in (0, 7, 500, 999):
        for value in (float("inf"), float("nan")):
            x = _integers((4, 1000)).to(DEVICE) / 8
            x[1, position] = value
            mean, _m2, weight = compiled(x)
            assert not torch.isfinite(mean[1]), (position, value)
            torch.testing.assert_close(
                mean[clean].double(), x[clean].double().mean(1), rtol=1e-5, atol=1e-6
            )
            torch.testing.assert_close(
                weight, torch.full_like(weight, 1000), rtol=0, atol=0
            )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_folds_that_cannot_join() -> None:
    x = _integers((6, 1000)).to(DEVICE)
    for flag, expected in (
        (1.0, x.sum(1) + 1000),
        (0.0, torch.zeros(6, device=DEVICE)),
    ):
        (out,) = _run(_fold_in_branch, (x, torch.full((1,), flag, device=DEVICE)))
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    (out,) = _run(_fold_fixed_block, (x,), block_sizes=[2])
    torch.testing.assert_close(out, x.sum(1) + 1000, rtol=0, atol=0)
    (out,) = _run(_fold_dynamic, (x,))
    torch.testing.assert_close(out, x.sum(1) + 1000, rtol=0, atol=0)
    cube = _integers((6, 100, 16)).to(DEVICE)
    (out,) = _run(_fold_sliced_carry, (cube,))
    torch.testing.assert_close(out, cube.sum(1) + 100, rtol=0, atol=0)
    out, sums = _run(_fold_two_roots, (x,))
    torch.testing.assert_close(out, x.sum(1) + 1000, rtol=0, atol=0)
    torch.testing.assert_close(sums, x.sum(1), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_an_empty_extent_returns_the_carried_value() -> None:
    x = torch.zeros((6, 0), device=DEVICE)
    (out,) = _run(_fold_dynamic, (x,))
    torch.testing.assert_close(out, torch.zeros(6, device=DEVICE), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_an_fmax_tie_is_eagers_zero_without_fast_math() -> None:
    # ``test_emulated_fmax_tie_is_the_reductions_under_fast_math_only`` on a
    # device, at the default config and at one element a trip.
    x = torch.full((4, 64), -0.0, device=DEVICE)
    eager = torch.fmax(torch.zeros(4, device=DEVICE), x[:, 0])
    assert not torch.signbit(eager).any()
    for config in ({}, {"block_sizes": [1, 1], "num_threads": [1, 1]}):
        peak, _ = _run(_fold_fmax, (x,), **config)
        assert not torch.signbit(peak).any(), config
        peak, _ = _run(_fold_fmax_fast_math, (x,), **config)
        assert torch.signbit(peak).all(), config


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("config", [{}, _LAYOUTS[4].values[0], _LAYOUTS[6].values[0]])
def test_cuda_the_fold_agrees_with_the_reference_mode(
    config: dict[str, object],
) -> None:
    # The reference mode runs ``hl.tile(n)`` as one tile: the carried value
    # combined with the reduction of every element.  For these combines the
    # grouping changes no bit.
    x = _integers((6, 1000)).to(DEVICE)
    for kernel in (_fold_plus_one, _fold_plus_one_right, _fold_peak_count):
        reference = helion.kernel(
            kernel.fn, backend="cute", static_shapes=True, ref_mode=helion.RefMode.EAGER
        )(x)
        compiled = _run(kernel, (x,), **config)
        reference = reference if isinstance(reference, tuple) else (reference,)
        for got, want in zip(compiled, reference, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_the_fold_agrees_with_triton() -> None:
    # Triton reduces each tile with ``tl.reduce`` and folds the tiles in
    # sequence; for an exact combine it returns the same bits, for Welford
    # the same statistics.
    pytest.importorskip("triton")
    x = _integers((6, 1000)).to(DEVICE)
    peak, count = helion.kernel(
        _fold_peak_count.fn,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
    )(x)
    # What ``test_cuda_exact_folds_match_the_reference`` holds CuTe's fold
    # of this input to, at its default config among others.
    torch.testing.assert_close(peak, x.abs().amax(1), rtol=0, atol=0)
    torch.testing.assert_close(count, torch.full_like(count, 1000), rtol=0, atol=0)
    values = x / 8
    triton = helion.kernel(
        _fold_welford.fn, backend="triton", static_shapes=True, autotune_effort="none"
    )(values)
    config = _LAYOUTS[6].values[0]
    for got, want in zip(_run(_fold_welford, (values,), **config), triton, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
