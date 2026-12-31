from __future__ import annotations

import ast
import functools
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion import _utils
from helion._compat import use_tileir_tunables
from helion._compiler.static_loop_unroller import StaticLoopUnroller
from helion._compiler.static_loop_unroller import unroll_static_loops
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfFn
from helion._testing import skipIfLowVRAM
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfPallas
from helion._testing import skipIfRefEager
from helion._testing import skipIfSharedMemoryLessThan
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import xfailIfPallas
from helion._testing import xfailIfPallasTpu
from helion._testing import xfailIfTileIR
from helion._testing.device_loop_bound_kernels import LOOPS_OVER_A_SIZE
from helion._testing.device_loop_bound_kernels import loop_args
from helion._testing.device_loop_bound_kernels import loop_expected
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

datadir = Path(__file__).parent / "data"
basic_kernels = import_path(datadir / "basic_kernels.py")
FIXED_BLOCK_SIZE = 16
BLOCK_SIZE_CHOICES = (32, 256)


@helion.kernel
def device_loop_3d(x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    if output is None:
        out = torch.empty_like(x)
    else:
        out = output
    a, b, c, d = x.shape
    for tile_a in hl.tile(a):
        for tile_b, tile_c, tile_d in hl.tile([b, c, d]):
            out[tile_a, tile_b, tile_c, tile_d] = torch.sin(
                x[tile_a, tile_b, tile_c, tile_d]
            )
    return out


@helion.kernel(static_shapes=False)
def nested_loop_kernel(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    # Outer loop becomes grid (no tl.range)
    for tile_outer in hl.tile(x.size(0)):
        # Inner loop becomes device loop with tl.range
        for tile_inner in hl.tile(x.size(1)):
            out[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return out


@helion.kernel()
def inplace_nested_loop_kernel(x: torch.Tensor) -> torch.Tensor:
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            x[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return x


@helion.kernel()
def store_through_nested_if_alias(x: torch.Tensor) -> torch.Tensor:
    # y is x itself whenever the branch runs: the loop reads and writes x.
    y = torch.empty_like(x)
    if x.size(0) > 1:
        y = x.moveaxis(0, 0)
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            y[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return x


@helion.kernel()
def store_through_conditional_expression_alias(x: torch.Tensor) -> torch.Tensor:
    y = x.ravel().view(x.shape) if x.size(0) > 1 else torch.empty_like(x)
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            y[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return x


@helion.kernel()
def store_through_broadcast_to_alias(x: torch.Tensor) -> torch.Tensor:
    y = torch.broadcast_to(x, x.shape)
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            y[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return x


@helion.kernel()
def store_to_nested_if_fresh_buffer(x: torch.Tensor) -> torch.Tensor:
    # Both bindings are fresh allocations: the loop never writes x.
    y = torch.empty_like(x)
    if x.size(0) > 1:
        y = torch.zeros_like(x)
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            y[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return y


@helion.kernel()
def store_to_view_sized_by_argument(x: torch.Tensor) -> torch.Tensor:
    # y views a fresh buffer; only its shape comes from x.
    rows, cols = x.shape
    y = torch.empty([rows * cols], device=x.device, dtype=x.dtype).view(rows, cols)
    for tile_outer in hl.tile(rows):
        for tile_inner in hl.tile(cols):
            y[tile_outer, tile_inner] = x[tile_outer, tile_inner] + 1
    return y


@helion.kernel()
def inplace_then_independent_reduction(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], device=a.device, dtype=a.dtype)
    for tile in hl.tile(x.size(0)):
        x[tile] = x[tile] + 1
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return x, out


@helion.kernel()
def atomic_then_independent_reduction(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], device=a.device, dtype=a.dtype)
    for tile_outer in hl.tile(x.size(0)):
        for tile_inner in hl.tile(x.size(1)):
            hl.atomic_add(x, [tile_outer, tile_inner], 1.0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return x, out


@helion.kernel()
def store_with_output_metadata(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0), block_size=1):
        _metadata = (
            out.device,
            out.dim(),
            out.dtype,
            out.ndim,
            out.ndimension(),
            out.shape,
            out.size(),
            out.stride(),
        )
        hl.store(out, [tile], x[tile].to(out.dtype))


@helion.kernel()
def store_with_output_read(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0), block_size=1):
        prior = hl.load(out, [tile])
        hl.store(out, [tile], (x[tile] + prior).to(out.dtype))


@helion.kernel()
def reread_in_inner_loop(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # ``d`` is stored and re-read inside the ``tile_n`` loop: that loop and
    # the grid loop around it hold the pair; the K loop does not.
    m, k = x.size()
    n = w.size(1)
    d = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
            d[tile_m, tile_n] = acc.to(x.dtype)
            out[tile_m, tile_n] = d[tile_m, tile_n] * 2
    return out


@helion.kernel()
def reread_after_inner_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The store precedes the inner loop that re-reads it: only the grid
    # loop's region holds both.
    m, n = y.size()
    d = torch.empty_like(x)
    out = torch.empty_like(y)
    for tile_m in hl.tile(m):
        d[tile_m] = x[tile_m] + 1
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = y[tile_m, tile_n] * d[tile_m][:, None]
    return out


@helion.kernel(static_shapes=True)
def pages_from_loaded_start(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # Each row's pages run from a loaded start: two stores an iteration, at
    # positions apart by a constant whatever the start (an opaque value).
    for t in hl.tile(starts.size(0), block_size=1):
        p0 = hl.load(starts, [t.begin])
        for i in hl.tile(8, block_size=1):
            for j in hl.static_range(2):
                pos = (p0 + 2 * i.begin + j) * 64 + hl.arange(64)
                hl.store(out, [t.begin, pos], pos.to(torch.float32))
    return out


@helion.kernel(static_shapes=True)
def pages_from_loaded_count(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A loaded start and a loaded count: the unmasked stores bound the count
    # (in bounds, 128 apart an iteration, within the row's 4096).
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin])
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            for j in hl.static_range(2):
                pos = (p0 + 2 * i.begin + j) * 64 + hl.arange(64)
                hl.store(out, [t.begin, pos], pos.to(torch.float32))
    return out


@helion.kernel(static_shapes=True)
def masked_pages_from_loaded_count(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # Masked stores whose mask bounds their own positions (pos < 4000), the
    # positions computed in int32 (an int64 start's page times 64, cut to the
    # arange's int32): a touched element is in bounds and below the bound,
    # so a position past int32's top (negative) would be in the mask and out
    # of bounds; the positions never wrap, and the iterations stay apart.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            for j in hl.static_range(2):
                pos = (p0 + 2 * i.begin + j) * 64 + hl.arange(64)
                hl.store(
                    out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4000
                )
    return out


@helion.kernel(static_shapes=True)
def masked_pages_from_int32_start(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The same with an int32 start: the lowering adds the int32 start and the
    # loop index's product in 64 bits, so a position past int32's top stays
    # positive (out of the mask), and positions 2**25 iterations apart meet:
    # no count bound.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin])
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            pos = (p0 + i.begin) * 64 + hl.arange(64)
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4000)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_huge_step(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A step of 2**32 - 64 (an int32 step of -64): a masked position can step
    # over the negative values, so the mask bounds no count.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            pos = (p0 + i.begin) * 4294967232 + hl.arange(32)
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4096)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_bound_per_run(
    starts: torch.Tensor, out: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    # The masked store's bound b changes from one run of the inner loop to the
    # next: a run whose store touches nothing (b <= 0) has no count bound, so
    # the loads of that run (positions masked by two conditions) may meet an
    # earlier run's stores modulo 2**32.
    for t in hl.tile(starts.size(0) - 4, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        for j in hl.tile(2, block_size=1):
            n = hl.load(starts, [t.begin + 1 + j.begin])
            b = hl.load(starts, [t.begin + 3 + j.begin])
            acc = hl.zeros([1024], dtype=torch.float32)
            for i in hl.tile(n, block_size=1):
                pos = p0 * 64 + i.begin * 16777216 + hl.arange(64)
                hl.store(out, [j.begin, pos], pos.to(torch.float32), extra_mask=pos < b)
                q = p0 * 64 - 1024 - i.begin * 1024 + hl.arange(1024)
                acc = acc + hl.load(out, [0, q], extra_mask=(q >= 0) & (q < 4096))
            hl.store(dst, [t.begin, j.begin], acc.sum())
    return out


@helion.kernel(static_shapes=True)
def masked_pages_bound_every_run(
    starts: torch.Tensor, out: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    # The same with one bound over every run: a store that touches an element
    # in one run bounds every run (each of its negative positions would be in
    # the mask and out of bounds).
    for t in hl.tile(starts.size(0) - 4, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        b = hl.load(starts, [t.begin + 3])
        for j in hl.tile(2, block_size=1):
            n = hl.load(starts, [t.begin + 1 + j.begin])
            acc = hl.zeros([1024], dtype=torch.float32)
            for i in hl.tile(n, block_size=1):
                pos = p0 * 64 + i.begin * 16777216 + hl.arange(64)
                hl.store(out, [j.begin, pos], pos.to(torch.float32), extra_mask=pos < b)
                q = p0 * 64 - 1024 - i.begin * 1024 + hl.arange(1024)
                acc = acc + hl.load(out, [0, q], extra_mask=(q >= 0) & (q < 4096))
            hl.store(dst, [t.begin, j.begin], acc.sum())
    return out


@helion.kernel(static_shapes=True)
def masked_rows_from_loaded_count(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The paged logits' odd-width store: two rows a store, the mask the
    # positions broadcast over the rows (``+ rows * 0``) below a loaded bound
    # no iteration changes.
    for t in hl.tile(starts.size(0) - 2, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        limit = hl.load(starts, [t.begin + 2]) * 64
        rows = 2 * (t.begin % 2) + hl.arange(2)
        for i in hl.tile(n, block_size=1):
            pos = (p0 + 2 * i.begin) * 64 + hl.arange(128)
            hl.store(
                out,
                [rows[:, None], pos[None, :]],
                (pos[None, :] + rows[:, None] * 0).to(torch.float32),
                extra_mask=(pos[None, :] + rows[:, None] * 0) < limit,
            )
    return out


@helion.kernel(static_shapes=True)
def masked_overlapping_pages(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A masked store 128 wide at a step of 64: consecutive iterations meet
    # whatever the count.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            pos = (p0 + i.begin) * 64 + hl.arange(128)
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4000)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_with_second_condition(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A second condition in the mask: a lane it masks may hold a wrapped
    # position, so the mask bounds no count.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            lanes = hl.arange(64)
            pos = (p0 + i.begin) * 64 + lanes
            hl.store(
                out,
                [t.begin, pos],
                pos.to(torch.float32),
                extra_mask=(pos < 4000) & (lanes < 32),
            )
    return out


@helion.kernel(static_shapes=True)
def masked_pages_below_other_values(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A mask on other values than the positions bounds no count.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            lanes = hl.arange(64)
            pos = (p0 + i.begin) * 64 + lanes
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=lanes < n)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_below_moving_bound(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A bound that changes from iteration to iteration (a lane of an
    # iteration with a negative bound may hold a wrapped position) bounds no
    # count.
    for t in hl.tile(starts.size(0) - 1, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n = hl.load(starts, [t.begin + 1])
        for i in hl.tile(n, block_size=1):
            pos = (p0 + i.begin) * 64 + hl.arange(64)
            hl.store(
                out,
                [t.begin, pos],
                pos.to(torch.float32),
                extra_mask=pos < n * 64 - i.begin,
            )
    return out


@helion.kernel(static_shapes=True)
def masked_pages_from_widened_start(
    starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The start an int32 value plus the grid's index, outside the loop: the
    # lowering adds them in int64, so a position past int32's top stays
    # positive on the device (masked off, in no fault) and the mask bounds no
    # count.
    for t in hl.tile(starts.size(0) - 2, block_size=1):
        base = hl.load(starts, [t.begin]) + t.begin
        n = hl.load(starts, [t.begin + 1])
        z = hl.load(starts, [t.begin + 2]).to(torch.int64)
        for i in hl.tile(n, block_size=1):
            pos = base + ((z + i.begin) * 97 + hl.arange(64))
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4096)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_wrapped_part(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # int64 positions whose int32 part wraps: their device values are that
    # part's residues plus an int64 offset, no residues of 2**64 (past int32's
    # top they may stay positive), so the mask bounds no count.
    for t in hl.tile(starts.size(0) - 2, block_size=1):
        p0 = hl.load(starts, [t.begin])
        z = hl.load(starts, [t.begin + 1]).to(torch.int64)
        n = hl.load(starts, [t.begin + 2])
        for i in hl.tile(n, block_size=1):
            part = p0 + (hl.arange(64) + i.begin * 97)
            pos = part + (z + hl.zeros([64], dtype=torch.int64))
            hl.store(out, [t.begin, pos], pos.to(torch.float32), extra_mask=pos < 4096)
    return out


@helion.kernel(static_shapes=True)
def masked_pages_unrolled_runs(
    starts: torch.Tensor, out: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    # masked_pages_bound_per_run's runs as static_range copies of the loop
    # (two loops over one block): each copy's mask bounds its own runs only.
    for t in hl.tile(starts.size(0) - 4, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        for j in hl.static_range(2):
            n = hl.load(starts, [t.begin + 1 + j])
            b = hl.load(starts, [t.begin + 3 + j])
            acc = hl.zeros([1024], dtype=torch.float32)
            for i in hl.tile(n, block_size=1):
                pos = p0 * 64 + i.begin * 16777216 + hl.arange(64)
                hl.store(out, [j, pos], pos.to(torch.float32), extra_mask=pos < b)
                q = p0 * 64 - 1024 - i.begin * 1024 + hl.arange(1024)
                acc = acc + hl.load(out, [0, q], extra_mask=(q >= 0) & (q < 4096))
            hl.store(dst, [t.begin, j], acc.sum())
    return out


@helion.kernel(static_shapes=True)
def masked_pages_sibling_loop(
    starts: torch.Tensor, out: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    # A second loop over the first's block (its block size), another extent:
    # the first loop's mask bounds the first loop's runs, not the second's.
    for t in hl.tile(starts.size(0) - 4, block_size=1):
        p0 = hl.load(starts, [t.begin]).to(torch.int64)
        n1 = hl.load(starts, [t.begin + 1])
        n2 = hl.load(starts, [t.begin + 2])
        b = hl.load(starts, [t.begin + 3])
        for a in hl.tile(n1, block_size=1):
            pos = p0 * 64 + a.begin * 16777216 + hl.arange(64)
            hl.store(out, [0, pos], pos.to(torch.float32), extra_mask=pos < b)
        acc = hl.zeros([1024], dtype=torch.float32)
        for a2 in hl.tile(n2, block_size=a.block_size):
            q = p0 * 64 - 1024 - a2.begin * 1024 + hl.arange(1024)
            acc = acc + hl.load(out, [0, q], extra_mask=(q >= 0) & (q < 4096))
        hl.store(dst, [t.begin, 0], acc.sum())
    return out


@helion.kernel(static_shapes=True)
def start_carried_by_loop(starts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # The start is loaded again each iteration: another value each time.
    for t in hl.tile(starts.size(0) - 8, block_size=1):
        p = hl.load(starts, [t.begin])
        for i in hl.tile(8, block_size=1):
            pos = p * 64 + hl.arange(64)
            hl.store(out, [t.begin, pos], pos.to(torch.float32))
            p = hl.load(starts, [t.begin + 1 + i.begin])
    return out


@helion.kernel(autotune_effort="none")
def long_elif_chain(x: torch.Tensor, op: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if op == 0:
            out[tile] = x[tile] + 0
        elif op == 1:
            out[tile] = x[tile] + 1
        elif op == 2:
            out[tile] = x[tile] + 2
        elif op == 3:
            out[tile] = x[tile] + 3
        elif op == 4:
            out[tile] = x[tile] + 4
        elif op == 5:
            out[tile] = x[tile] + 5
        elif op == 6:
            out[tile] = x[tile] + 6
        elif op == 7:
            out[tile] = x[tile] + 7
        elif op == 8:
            out[tile] = x[tile] + 8
        elif op == 9:
            out[tile] = x[tile] + 9
        elif op == 10:
            out[tile] = x[tile] + 10
        elif op == 11:
            out[tile] = x[tile] + 11
        elif op == 12:
            out[tile] = x[tile] + 12
        elif op == 13:
            out[tile] = x[tile] + 13
        elif op == 14:
            out[tile] = x[tile] + 14
        elif op == 15:
            out[tile] = x[tile] + 15
        elif op == 16:
            out[tile] = x[tile] + 16
        elif op == 17:
            out[tile] = x[tile] + 17
        elif op == 18:
            out[tile] = x[tile] + 18
        elif op == 19:
            out[tile] = x[tile] + 19
        elif op == 20:
            out[tile] = x[tile] + 20
        else:
            out[tile] = x[tile]
    return out


def _thread_barrier() -> str:
    """The block-wide barrier the backend emits between racing accesses."""
    if _get_backend() == "cute":
        return "cute.arch.sync_threads()"
    return "tl.debug_barrier()"


@onlyBackends(["triton", "cute", "pallas"])
class TestLoops(RefEagerTestBase, TestCase):
    def test_inplace_ops_on_loop_values(self) -> None:
        """In-place ops on device-loop values (``acc.mul_(y)``) mutate SSA values
        and lower as their functional twins on every backend."""

        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                acc = x[tile]
                acc.mul_(y[tile])
                acc.add_(1.0)
                acc.sub_(x[tile])
                out[tile] = acc
            return out

        x = torch.randn([1024], device=DEVICE)
        y = torch.randn([1024], device=DEVICE)
        code, result = code_and_output(fn, (x, y), block_size=128)
        torch.testing.assert_close(result, x * y + 1.0 - x)

    def test_a_constant_beside_an_outer_loops_flag_in_a_branch_test(self) -> None:
        """``if True and flag:`` in an inner loop reads ``flag`` from the outer
        loop: the traced ``and`` hands back its operand, which rebinds no
        value (a check that took any new node of an input for an in-place
        update refused this kernel)."""

        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                flag = x[tile_m, 0].sum() > 0
                for tile_n in hl.tile(x.size(1)):
                    if True and flag:
                        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
                    else:
                        out[tile_m, tile_n] = x[tile_m, tile_n]
            return out

        x = torch.rand([64, 32], device=DEVICE) + 0.5
        for sign, scale in ((1.0, 2.0), (-1.0, 1.0)):
            _code, result = code_and_output(fn, (sign * x,), block_sizes=[16, 16])
            torch.testing.assert_close(result, sign * x * scale)

    def test_inplace_ops_on_loop_carries(self) -> None:
        """An in-place op on a value a device loop or a branch carries out
        (``acc.add_(x)``) updates the carried value, as ``acc = acc + x`` does,
        instead of leaving the value it had before."""

        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            block_n = hl.register_block_size(n)
            out = torch.empty([m], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    acc.add_(x[tile_m, tile_n])
                total = acc.sum(-1)
                if flags[0] > 0:
                    total.mul_(2.0)
                out[tile_m] = total
            return out

        x = torch.randn([64, 256], device=DEVICE)
        for flag in (0, 3):
            flags = torch.tensor([flag], dtype=torch.int32, device=DEVICE)
            code, result = code_and_output(fn, (x, flags), block_sizes=[32, 16])
            expected = x.sum(-1) * (2.0 if flag else 1.0)
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_inplace_op_result_bound_to_a_second_name(self) -> None:
        """An in-place op returns its receiver, so ``seen = acc.add_(x)`` binds
        two names to one tensor; after the device loop or the branch each name
        keeps its own value, on the branch's path that skips the op too."""

        @helion.kernel(autotune_effort="none")
        def fn(
            x: torch.Tensor, flags: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m, n = x.shape
            block_n = hl.register_block_size(n)
            totals = torch.empty([m], dtype=torch.float32, device=x.device)
            doubled = torch.empty([m], dtype=torch.float32, device=x.device)
            seen_sums = torch.empty([m], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
                seen = hl.full([tile_m, block_n], 1.0, dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_n):
                    seen = acc.add_(x[tile_m, tile_n])
                total = acc.sum(-1)
                twice = hl.zeros([tile_m], dtype=torch.float32)
                if flags[0] > 0:
                    twice = total.mul_(2.0)
                totals[tile_m] = total
                doubled[tile_m] = twice
                seen_sums[tile_m] = seen.sum(-1)
            return totals, doubled, seen_sums

        x = torch.randn([64, 256], device=DEVICE)
        row_sums = x.sum(-1)
        for flag in (0, 3):
            flags = torch.tensor([flag], dtype=torch.int32, device=DEVICE)
            code, (totals, doubled, seen_sums) = code_and_output(
                fn, (x, flags), block_sizes=[32, 16]
            )
            torch.testing.assert_close(
                totals, row_sums * (2.0 if flag else 1.0), rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                doubled,
                row_sums * 2.0 if flag else torch.zeros_like(row_sums),
                rtol=1e-4,
                atol=1e-4,
            )
            torch.testing.assert_close(seen_sums, row_sums, rtol=1e-4, atol=1e-4)

    @xfailIfPallas(
        "Pallas lowers only statically counted while loops (StaticLoopUnroller)"
    )
    @xfailIfTileIR("tileir produces wrong results for a zero-trip while loop")
    def test_inplace_ops_on_while_loop_carries(self) -> None:
        """An in-place op in a ``while`` body updates the value the loop carries
        out, and its result bound to a second name (``result = total.add_(1.0)``)
        keeps its own value, also when the loop never runs."""

        @helion.kernel(autotune_effort="none")
        def fn(
            x: torch.Tensor, flags: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            totals = torch.empty_like(x)
            results = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                total = x[tile]
                result = hl.zeros([tile], dtype=torch.float32)
                count = flags[0]
                while count > 0:
                    result = total.add_(1.0)
                    count = count - 1
                totals[tile] = total
                results[tile] = result
            return totals, results

        x = torch.randn([64], device=DEVICE)
        for count in (0, 3):
            flags = torch.tensor([count], dtype=torch.int32, device=DEVICE)
            code, (totals, results) = code_and_output(fn, (x, flags), block_size=32)
            torch.testing.assert_close(totals, x + count)
            torch.testing.assert_close(
                results, x + count if count else torch.zeros_like(x)
            )

    @skipIfRefEager("StaticLoopUnroller unit test does not execute a kernel")
    def test_static_unroller_rejects_multiple_counter_updates(self) -> None:
        node = ast.parse("while i < 4:\n    i += 1\n    i += 1\n").body[0]
        assert isinstance(node, ast.While)

        unroller = StaticLoopUnroller()

        self.assertIsNone(unroller._extract_induction_delta(node.body, "i"))
        self.assertIsNone(unroller._unroll_counted_while(node, {"i": 0}))

    @skipIfRefEager("StaticLoopUnroller unit test does not execute a kernel")
    def test_static_unroller_nested_counted_while_updates_once(self) -> None:
        node = ast.parse(
            "while j < 2:\n    while i < 2:\n        i += 1\n    j += 1\n"
        ).body[0]
        assert isinstance(node, ast.While)

        env = {"i": 0, "j": 0}
        unroller = StaticLoopUnroller()
        unrolled = unroller._unroll_counted_while(node, env)

        self.assertIsNotNone(unrolled)
        assert unrolled is not None
        self.assertEqual(len(unrolled), 4)
        self.assertTrue(all(isinstance(stmt, ast.AugAssign) for stmt in unrolled))
        self.assertEqual(env["j"], 2)

    @skipIfRefEager("StaticLoopUnroller unit test does not execute a kernel")
    def test_static_unroller_keeps_loop_with_break_in_if_rolled(self) -> None:
        source = (
            "for i in [1, 2]:\n"
            "    if a:\n"
            "        y = i\n"
            "    elif b:\n"
            "        break\n"
            "for j in [3, 4]:\n"
            "    z = j\n"
        )
        holder = SimpleNamespace(body=ast.parse(source).body)
        unroll_static_loops(holder)
        # The loop with the break stays a loop; the other one unrolls.
        self.assertIsInstance(holder.body[0], ast.For)
        self.assertEqual(len(holder.body), 5)

    @skipIfRefEager("counts the static loop unroller's visits")
    def test_long_elif_chain_unrolls_linearly(self) -> None:
        # Static loop unrolling visits each branch of an if/elif chain a fixed
        # number of times: doubling the chain doubles the visits, and a 21-way
        # chain binds and runs.
        def visits(length: int) -> int:
            source = "for i in range(n):\n" + "".join(
                f"    {'el' if k else ''}if op == {k}:\n        y = {k}\n"
                for k in range(length)
            )
            holder = SimpleNamespace(body=ast.parse(source).body)
            with patch.object(
                StaticLoopUnroller,
                "visit_If",
                autospec=True,
                side_effect=StaticLoopUnroller.visit_If,
            ) as visit_if:
                unroll_static_loops(holder)
            return visit_if.call_count

        self.assertEqual(visits(10), 2 * visits(5))
        x = torch.randn(64, device=DEVICE)
        torch.testing.assert_close(long_elif_chain(x, 20), x + 20)

    def test_pointwise_device_loop(self):
        args = (torch.randn([512, 512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.pointwise_device_loop,
            args,
            block_sizes=[32, 32],
        )
        torch.testing.assert_close(result, torch.sigmoid(args[0] + 1))

    @xfailIfPallas("while loops and atomic CAS not supported on pallas")
    @skipIfRefEager(
        "Atomic CAS while loop codegen requires compiled mode, not ref eager"
    )
    def test_while_atomic_cas_pass(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[1]), autotune_effort="none")
        def kernel(grad_x_lock: torch.Tensor) -> torch.Tensor:
            for idx in hl.tile(grad_x_lock.size(0)):
                while hl.atomic_cas(grad_x_lock, [idx], 0, 1) == 1:
                    pass
                hl.atomic_cas(grad_x_lock, [idx], 1, 0)
            return grad_x_lock

        grad_x_lock = torch.ones(16, device=DEVICE, dtype=torch.int32)
        bound = kernel.bind((grad_x_lock,))
        code = bound.to_triton_code(bound.config_spec.default_config())
        if _get_backend() == "cute":
            self.assertIn("cute.arch.atomic_cas", code)
        else:
            self.assertIn("tl.atomic_cas", code)
        self.assertIn("while while_cond", code)
        self.assertIn("while_cond =", code)

    def test_while_accumulates_tensor(self) -> None:
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                acc = torch.zeros_like(x[tile])
                steps = torch.zeros([], device=x.device, dtype=torch.int32)
                while steps < 4:
                    acc = acc + 1
                    steps = steps + 1
                out[tile] = acc
            return out

        x = torch.zeros(16, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(kernel, (x,))
        torch.testing.assert_close(result, torch.full_like(x, 4.0))

    @xfailIfPallas(
        "Pallas lowers only statically counted while loops (StaticLoopUnroller)"
    )
    def test_while_carries_a_float_computed_from_a_tunable(self) -> None:
        # ``e`` is a number of the config ahead of the loop (-1.25), and the
        # float that the loop carries inside it: the body's sum reads the
        # carried value in each iteration, the product in the body too, and
        # the one behind the loop the last sum.  The body read the number
        # that ``e`` was ahead of the loop, so that the loop added 0.5 once.
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                t = hl.register_tunable("t", EnumFragment(choices=(-1.5, -2.5)))
                e = t + 0.25
                acc = torch.zeros_like(x[tile])
                steps = hl.full([], 0, dtype=torch.int32)
                limit = limits[0]
                while steps < limit:
                    acc = acc + x[tile] * e
                    e = e + 0.5
                    steps = steps + 1
                out[0, tile] = acc
                out[1, tile] = x[tile] * e
            return out

        x = torch.arange(1, 17, device=DEVICE, dtype=torch.float32)
        for count in (0, 1, 3):
            limits = torch.tensor([count], device=DEVICE, dtype=torch.int32)
            for t in (-1.5, -2.5):
                with self.subTest(count=count, t=t):
                    _, result = code_and_output(
                        kernel, (x, limits), block_sizes=[8], t=t
                    )
                    e = t + 0.25
                    acc = torch.zeros_like(x)
                    for _ in range(count):
                        acc = acc + x * e
                        e = e + 0.5
                    torch.testing.assert_close(result, torch.stack([acc, x * e]))

    @xfailIfPallas(
        "Pallas lowers only statically counted while loops (StaticLoopUnroller)"
    )
    def test_while_updates_carried_values_from_their_old_values(self) -> None:
        # Both updates read the values before the iteration: the body must not
        # read ``left`` after it holds the new value.
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for row in hl.grid(x.size(0)):
                lane = hl.arange(x.size(1))
                left = x[row, lane]
                right = left + 1
                steps = hl.full([], 0, dtype=torch.int32)
                limit = limits[row]
                while steps < limit:
                    left, right = left + right, left - right
                    steps = steps + 1
                out[row, lane] = left + 10 * right
            return out

        x = torch.arange(48, device=DEVICE, dtype=torch.float32).reshape(3, 16)
        limits = torch.tensor([0, 1, 3], device=DEVICE, dtype=torch.int32)
        expected = torch.empty_like(x)
        for row, limit in enumerate(limits.tolist()):
            left, right = x[row], x[row] + 1
            for _ in range(limit):
                left, right = left + right, left - right
            expected[row] = left + 10 * right
        code, result = code_and_output(kernel, (x, limits))
        torch.testing.assert_close(result, expected)

    @skipIfRefEager(
        "Ref eager mode does not raise StatementNotSupported for while/else"
    )
    def test_while_else_not_supported(self) -> None:
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                flag = 0
                while flag == 0:
                    flag = 1
                else:
                    out[tile] = x[tile]
            return out

        x = torch.randn(4, device=DEVICE, dtype=torch.float32)
        with self.assertRaises(helion.exc.StatementNotSupported):
            kernel.bind((x,))

    @skipIfLowVRAM("Test requires high VRAM for [128, 128, 128, 128] tensors")
    def test_3d_device_loop0(self):
        args = (torch.randn([128, 128, 128, 128], device=DEVICE),)
        code, result = code_and_output(
            device_loop_3d,
            args,
            block_sizes=[1, 8, 8, 8],
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    @skipIfLowVRAM("Test requires high VRAM for [128, 128, 128, 128] tensors")
    def test_3d_device_loop1(self):
        x = torch.randn([128, 128, 128, 128], device=DEVICE)
        # An output argument retains the serial loop axes under CuTe's
        # fresh-output partition promotion, so these controls remain exercised.
        args = (x, torch.empty_like(x))
        code, result = code_and_output(
            device_loop_3d,
            args,
            block_sizes=[2, 8, 4, 1],
            loop_order=[1, 0, 2],
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    @xfailIfPallas("large 4D tensors may exceed TPU VMEM")
    @skipIfLowVRAM("Test requires high VRAM for [128, 128, 128, 128] tensors")
    def test_3d_device_loop2(self):
        x = torch.randn([128, 128, 128, 128], device=DEVICE)
        args = (x, torch.empty_like(x))
        code, result = code_and_output(
            device_loop_3d,
            args,
            block_sizes=[4, 128, 1, 1],
            flatten_loops=[True],
            loop_order=[2, 0, 1],
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfLowVRAM("Test requires high VRAM for [128, 128, 128, 128] tensors")
    def test_3d_device_loop3(self):
        x = torch.randn([128, 128, 128, 128], device=DEVICE)
        args = (x, torch.empty_like(x))
        code, result = code_and_output(
            device_loop_3d,
            args,
            block_sizes=[2, 8, 4, 1],
            loop_order=[2, 0, 1],
            indexing="block_ptr",
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    @xfailIfPallasTpu("uses Triton-specific config options (block_ptr, pid_type)")
    def test_flattened_tile_with_unit_axis(self):
        @helion.kernel(
            config=helion.Config(
                block_sizes=[1, 16],
                flatten_loops=[True],
                indexing=["block_ptr", "pointer", "pointer"],
                l2_groupings=[1],
                load_eviction_policies=["first"],
                loop_orders=[[1, 0]],
                num_stages=1,
                num_warps=1,
                pid_type="flat",
                range_flattens=[None] if not use_tileir_tunables() else [],
                range_multi_buffers=[None] if not use_tileir_tunables() else [],
                range_num_stages=[0] if not use_tileir_tunables() else [],
                range_unroll_factors=[0] if not use_tileir_tunables() else [],
                range_warp_specializes=[],
            ),
            static_shapes=True,
        )
        def silu_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x, dtype=x.dtype, device=x.device)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] * torch.sigmoid(x[tile])
            return out

        x = torch.randn((1, 100), dtype=HALF_DTYPE, device=DEVICE)
        code, result = code_and_output(silu_kernel, (x,))
        torch.testing.assert_close(result, torch.sigmoid(x) * x, rtol=1e-3, atol=1e-3)

    @skipUnlessBackends(["triton", "cute"])
    @skipIfRefEager("checks configs, which reference mode does not read")
    def test_flatten_loops_asked_for_a_tile_that_gathers_from_itself(self):
        # The block holds a row. A flattened tile of 64 elements held the end of one
        # row and the start of the next, and loaded what the tile with the rest of the
        # row had not stored yet.
        @helion.kernel(static_shapes=True)
        def add_one_and_gather(x, y, rows, cols):
            for i, j in hl.tile(x.size(), block_size=[None, 64]):
                y[i, j] = x[i, j] + 1
                x[i, j] = hl.load(y, [rows[i, j], cols[i, j]])

        source = torch.arange(4096 * 60, dtype=torch.float32, device=DEVICE)
        source = source.view(4096, 60)
        rows = torch.arange(4096, device=DEVICE)[:, None].expand(4096, 60)
        cols = torch.arange(59, -1, -1, device=DEVICE).expand(4096, 60)
        x, y = source.clone(), torch.zeros_like(source)
        code_and_output(
            add_one_and_gather,
            (x, y, rows.contiguous(), cols.contiguous()),
            block_sizes=[1],
            flatten_loops=[True],
        )
        torch.testing.assert_close(x, (source + 1).flip(1), rtol=0, atol=0)

    def _run_flattened_in_guarded_buffers(
        self, fn: object, shape: tuple[int, int], **config: object
    ) -> None:
        """``fn(x, out)``, which doubles ``x``, at ``flatten_loops=[True]``.
        Both tensors lead larger buffers: a load past ``x`` reads its buffer,
        and a store past ``out`` lands in the zeros behind it."""
        size = shape[0] * shape[1]
        x_buffer = torch.arange(12 * size, dtype=torch.float32, device=DEVICE) % 1024
        out_buffer = torch.zeros(12 * size, device=DEVICE)
        x = x_buffer[:size].view(shape)
        _code, result = code_and_output(
            fn, (x, out_buffer[:size].view(shape)), flatten_loops=[True], **config
        )
        torch.testing.assert_close(result, x * 2.0, rtol=0, atol=0)
        self.assertEqual(int(out_buffer[size:].count_nonzero()), 0)

    @skipUnlessBackends(["triton", "cute"])
    @skipIfRefEager("checks configs, which reference mode does not read")
    def test_flatten_loops_asked_for_a_tile_with_explicit_block_sizes(self):
        """A guard of the layout that the compiler has: at
        ``flatten_loops=[True]`` the lanes of a root tile with a
        ``block_size`` argument walk the loop's elements, as with sizes the
        config sets.  Read as a step between elements, which the argument is
        for ``hl.grid``, each lane would index a tile's begin, and the lanes
        past the last tile would store out of bounds (2032 of 2048 elements
        wrong and 112 stores past the tensor for block sizes of 8 and 16)."""

        @helion.kernel(static_shapes=True)
        def both_explicit(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_m, tile_n in hl.tile(out.size(), block_size=[8, 16]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        @helion.kernel(static_shapes=True)
        def one_explicit(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_m, tile_n in hl.tile(out.size(), block_size=[8, None]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        @helion.kernel(static_shapes=True)
        def wider_than_a_block(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            for tile_m, tile_n in hl.tile(out.size(), block_size=[2048, None]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        for fn, block_sizes in ((both_explicit, []), (one_explicit, [16])):
            with self.subTest(fn=fn.__name__):
                self._run_flattened_in_guarded_buffers(
                    fn, (64, 32), block_sizes=block_sizes
                )
        with self.subTest(fn=wider_than_a_block.__name__):
            # 8192 elements a tile.  CuTe's block has fewer threads: its
            # threads walk the tile in a lane loop.
            threads = {"num_threads": [0]} if _get_backend() == "cute" else {}
            self._run_flattened_in_guarded_buffers(
                wider_than_a_block, (4096, 64), block_sizes=[4], **threads
            )

    @skipUnlessBackends(["triton", "cute"])
    @skipIfRefEager("checks configs, which reference mode does not read")
    def test_flatten_loops_asked_for_tiles_with_registered_block_sizes(self):
        """Block sizes from ``hl.register_block_size`` reach the tile as its
        ``block_size`` argument too.  A guard, as above: read as steps, the
        flattened lanes would index rows and columns a block size apart, far
        past the tensor.  (Two loops over the same registered sizes share
        the slot and are refused flattened: test_config_api.py.)"""

        @helion.kernel(static_shapes=True)
        def registered(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            block_m = hl.register_block_size(out.size(0))
            block_n = hl.register_block_size(out.size(1))
            for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
                out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
            return out

        self._run_flattened_in_guarded_buffers(
            registered, (64, 32), block_sizes=[8, 16]
        )

    # Pallas runs its loops over a size in test_pallas.py.
    @skipUnlessBackends(["triton", "cute"])
    def test_device_loop_over_a_size_or_a_tuple(self):
        """A loop inside a root loop takes its bounds and steps as they are
        written: ``hl.tile(w.size())``, a tuple of begins, a grid with a
        tuple of steps (test_device_loop_bounds.py runs the same kernels'
        code on the CPU)."""
        for fn, block_sizes in LOOPS_OVER_A_SIZE:
            with self.subTest(fn=fn.__name__):
                x, w, out = loop_args(fn, DEVICE)
                _code, result = code_and_output(
                    helion.kernel(fn, static_shapes=True),
                    (x, w, out),
                    block_sizes=block_sizes,
                )
                torch.testing.assert_close(
                    result, loop_expected(fn, x, w), rtol=0, atol=0
                )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @xfailIfPallasTpu(
        "emit_pipeline + block_ptr indexing fails Mosaic alignment proof "
        "on the trailing 16-block dim (E2003)"
    )
    def test_loop_fixed_block(self):
        @helion.kernel(config={"block_sizes": [], "indexing": "block_ptr"})
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            a, b, c = x.shape
            for tile_a, tile_b in hl.tile([a, b], block_size=[4, 8]):
                for tile_c in hl.tile(c, block_size=16):
                    out[tile_a, tile_b, tile_c] = torch.sin(x[tile_a, tile_b, tile_c])
            return out

        args = (torch.randn([128, 128, 128], device=DEVICE),)
        code, result = code_and_output(
            fn,
            args,
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "range loop hints are only exercised on Triton and CuTe",
    )
    def test_fixed_block_unroll_and_pipeline(self):
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bhn = x.size(0)
            c = x.size(1)
            for tile_bhn in hl.tile(bhn, block_size=1):
                for tile_c in hl.tile(c, block_size=FIXED_BLOCK_SIZE):
                    x_block = x[tile_bhn, tile_c].float()
                    out[tile_bhn, tile_c] = x_block
            return out

        args = (torch.randn((1, 64), device=DEVICE, dtype=HALF_DTYPE),)
        _, result = code_and_output(
            fn,
            args,
            range_num_stages=[0, 2],
            range_unroll_factors=[0, 2],
        )
        torch.testing.assert_close(result, args[0])

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_loop_arg_block(self):
        @helion.kernel(config={"block_sizes": [], "indexing": "block_ptr"})
        def fn(x: torch.Tensor, block_size: int) -> torch.Tensor:
            out = torch.empty_like(x)
            (a,) = x.shape
            for tile_a in hl.tile(a, block_size=block_size):
                out[tile_a] = torch.sin(x[tile_a])
            return out

        args = (torch.randn([1024], device=DEVICE), 32)
        code, result = code_and_output(
            fn,
            args,
        )
        torch.testing.assert_close(result, torch.sin(args[0]))

    def test_three_level_matmul(self):
        @helion.kernel(static_shapes=True)
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
            )
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                    out[tile_m, tile_n] = acc
            return out

        args = (
            torch.randn([256, 512], device=DEVICE),
            torch.randn([512, 128], device=DEVICE),
        )
        code, result = code_and_output(matmul, args, block_sizes=[16, 64, 64])
        torch.testing.assert_close(
            result, functools.reduce(torch.matmul, args), atol=1e-1, rtol=1e-2
        )

    @skipIfPallas("Requires int indexing which is unavailable on TPUs")
    def test_use_block_size_var_without_hl_tile(self):
        """Test that block size var can be used without hl.tile()."""

        @helion.kernel(static_shapes=False)
        def copy_blockwise(x: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            BLOCK = hl.register_block_size(4, 16)
            out = torch.zeros_like(x)
            num_tiles = (n + BLOCK - 1) // BLOCK
            for tile_id in hl.grid(num_tiles):
                base = tile_id * BLOCK
                idx = base + hl.arange(BLOCK)
                mask = idx < n
                values = hl.load(x, [idx], extra_mask=mask)
                hl.store(out, [idx], values, extra_mask=mask)
            return out

        x = torch.arange(37, device=DEVICE, dtype=torch.float32)
        for block_size in (4, 8, 16):
            with self.subTest(block_size=block_size):
                code, result = code_and_output(
                    copy_blockwise, (x,), block_sizes=[block_size]
                )
                torch.testing.assert_close(result, x)
                if _get_backend() == "triton":
                    self.assertIn(f"_BLOCK_SIZE_0 = tl.constexpr({block_size})", code)
                    self.assertIn("tl.arange(0, _BLOCK_SIZE_0)", code)

    @skipIfPallas("scalar tile.count stores are not supported on pallas")
    def test_tile_count_with_begin_end(self) -> None:
        @helion.kernel
        def fn(begin: int, end: int, device: torch.device) -> torch.Tensor:
            out = torch.zeros([1], dtype=torch.int32, device=device)
            for tile in hl.tile(begin, end, block_size=32):
                out[0] = tile.count
            return out

        begin, end = 10, 97
        _, result = code_and_output(fn, (begin, end, DEVICE))
        expected = torch.tensor(
            [(end - begin + 32 - 1) // 32], dtype=torch.int32, device=DEVICE
        )
        torch.testing.assert_close(result, expected)

    @xfailIfPallas("data-dependent bounds hit JAX tracing issues on pallas")
    def test_data_dependent_bounds1(self):
        @helion.kernel()
        def fn(x: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            bs = hl.register_block_size(x.size(1))
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0, bs])
                for tile1 in hl.tile(end[0], block_size=bs):
                    acc += x[tile0, tile1]
                out[tile0] = acc.sum(-1)
            return out

        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.tensor([200], device=DEVICE, dtype=torch.int64),
        )
        code, result = code_and_output(fn, args, block_sizes=[32, 32])
        torch.testing.assert_close(result, args[0][:, : args[1][0].item()].sum(-1))

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_data_dependent_bounds2(self):
        @helion.kernel()
        def fn(x: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0])
                for tile1 in hl.tile(end[0]):
                    acc += x[tile0, tile1].sum(-1)
                out[tile0] = acc
            return out

        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.tensor([200], device=DEVICE, dtype=torch.int32),
        )
        code, result = code_and_output(
            fn, args, block_sizes=[32, 32], indexing="block_ptr"
        )
        expected = args[0][:, : args[1][0].item()].sum(-1)
        if _get_backend() == "cute":
            torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-5)
        else:
            torch.testing.assert_close(result, expected)

    @xfailIfPallas("int64 index dtype not supported on Pallas")
    def test_data_dependent_bounds3(self):
        @helion.kernel()
        def fn(x: torch.Tensor, end0: torch.Tensor, end1: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0], dtype=x.dtype)
                for tile1, tile2 in hl.tile([end0[0], end1[0]]):
                    # TODO(jansel): make this version work
                    # acc += x[tile0, tile1, tile2].reshape(tile0, -1).sum(-1)
                    acc += x[tile0, tile1, tile2].sum(-1).sum(-1)
                out[tile0] = acc
            return out

        args = (
            torch.randn([32, 256, 256], device=DEVICE, dtype=torch.float64),
            torch.tensor([200], device=DEVICE, dtype=torch.int64),
            torch.tensor([150], device=DEVICE, dtype=torch.int64),
        )
        code, result = code_and_output(fn, args, block_sizes=[32, 32, 32])
        torch.testing.assert_close(
            result, args[0][:, : args[1][0].item(), : args[2][0].item()].sum(-1).sum(-1)
        )

    @xfailIfPallas("data-dependent bounds hit JAX tracing issues on pallas")
    def test_data_dependent_bounds4(self):
        @helion.kernel()
        def fn(x: torch.Tensor, begin: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            bs = hl.register_block_size(8192)
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0, bs])
                for tile1 in hl.tile(begin[0], end[0], block_size=bs):
                    acc += x[tile0, tile1]
                out[tile0] = acc.sum(-1)
            return out

        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.tensor([100], device=DEVICE, dtype=torch.int64),
            torch.tensor([200], device=DEVICE, dtype=torch.int64),
        )
        code, result = code_and_output(fn, args, block_sizes=[32, 32])
        torch.testing.assert_close(
            result, args[0][:, args[1][0].item() : args[2][0].item()].sum(-1)
        )

    @xfailIfPallas("data-dependent bounds hit JAX tracing issues on pallas")
    def test_data_dependent_bounds5(self):
        @helion.kernel()
        def fn(x: torch.Tensor, begin: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for tile0 in hl.tile(x.size(0)):
                acc = hl.zeros([tile0])
                for (tile1,) in hl.tile([begin[0]], [end[0]]):
                    acc += x[tile0, tile1].sum(-1)
                out[tile0] = acc
            return out

        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.tensor([100], device=DEVICE, dtype=torch.int64),
            torch.tensor([200], device=DEVICE, dtype=torch.int64),
        )
        code, result = code_and_output(fn, args, block_sizes=[32, 32])
        torch.testing.assert_close(
            result, args[0][:, args[1][0].item() : args[2][0].item()].sum(-1)
        )

    @xfailIfPallas("config_spec introspection not applicable on pallas")
    @skipIfRefEager(
        "Accessing config_spec.block_sizes is not supported in ref eager mode"
    )
    def test_register_block_size_minimum(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bs = hl.register_block_size(32, 256)
            for tile0 in hl.tile(x.size(0), block_size=bs):
                out[tile0] = x[tile0] + 1
            return out

        args = (torch.randn([1024], device=DEVICE, dtype=torch.float32),)
        code, result = code_and_output(fn, args, block_size=64)
        torch.testing.assert_close(result, args[0] + 1)
        spec = fn.bind(args).config_spec.block_sizes[0]
        self.assertEqual(spec.size_hint, 1024)
        self.assertEqual(spec.min_size, 32)
        self.assertEqual(spec.max_size, 256)

    @xfailIfPallas("config_spec introspection not applicable on pallas")
    @skipIfRefEager(
        "Accessing config_spec.block_sizes is not supported in ref eager mode"
    )
    def test_register_block_size_host_bounds(self):
        # min/max may come from host values rather than literals, including via
        # `*args` unpacking of a global tuple.
        @helion.kernel()
        def starred(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bs = hl.register_block_size(*BLOCK_SIZE_CHOICES)
            for tile0 in hl.tile(x.size(0), block_size=bs):
                out[tile0] = x[tile0] + 1
            return out

        @helion.kernel()
        def indexed(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bs = hl.register_block_size(BLOCK_SIZE_CHOICES[0], BLOCK_SIZE_CHOICES[1])
            for tile0 in hl.tile(x.size(0), block_size=bs):
                out[tile0] = x[tile0] + 1
            return out

        args = (torch.randn([1024], device=DEVICE, dtype=torch.float32),)
        for fn in (starred, indexed):
            code, result = code_and_output(fn, args, block_size=64)
            torch.testing.assert_close(result, args[0] + 1)
            spec = fn.bind(args).config_spec.block_sizes[0]
            self.assertEqual((spec.min_size, spec.max_size), BLOCK_SIZE_CHOICES)

    def test_tile_starred_args(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            sizes = [x.size(0), x.size(1)]
            for tile0, tile1 in hl.tile(*[sizes]):
                out[tile0, tile1] = x[tile0, tile1] + 1
            return out

        args = (torch.randn([64, 64], device=DEVICE, dtype=torch.float32),)
        code, result = code_and_output(fn, args, block_sizes=[16, 16])
        torch.testing.assert_close(result, args[0] + 1)

    @skipIfRefEager("checks the CuTe lowering of a block-sized slice reduction")
    @skipUnlessBackends(["cute"])
    def test_full_slice_of_block_sized_buffer_reduction(self):
        """``buf[:, :].sum(-1)`` of a buffer sized by the block the inner loop
        tiles: the slice's reduction dim reuses that tile's variable after its
        loop ended, and meets the loop only through the buffer's memory, so
        CuTe does not refuse it as a slice beside the tile
        (``test_block_sized_buffer_slices.py``).  Where CuTe lowers it, the
        dim combines across its threads, so each row's total is the tile
        loop's atomics once, not once per lane.  Where CuTe has no lowering (e.g.
        ``BackendUnsupported: reduction lane owner is not proven``), the
        refusal is the expected safe outcome: it must refuse rather than
        reduce with that dim's synthetic lane loop, which would repeat the
        tile loop's atomics once per lane."""

        @helion.kernel(static_shapes=True)
        def row_sums(y: torch.Tensor) -> torch.Tensor:
            bt, v = y.shape
            block_size_n = hl.register_block_size(v)
            loss_sum = torch.zeros(
                [64, block_size_n], dtype=torch.float32, device=y.device
            )
            rows = torch.zeros([64], dtype=torch.float32, device=y.device)
            for tile_bt in hl.tile(bt, block_size=64):
                loss_sum[:, :] = hl.zeros([64, block_size_n], dtype=torch.float32)
                for tile_v in hl.tile(v, block_size=block_size_n):
                    hl.atomic_add(loss_sum, [tile_bt, tile_v], y[tile_bt, tile_v])
                rows[:] = loss_sum[:, :].sum(dim=-1)
            return rows

        y = torch.randn(64, 128, device=DEVICE)
        try:
            _code, result = code_and_output(row_sums, (y,), block_sizes=[128])
        except helion.exc.BackendUnsupported as error:
            self.assertIn("reduction lane owner is not proven", str(error))
            return
        torch.testing.assert_close(result, y.sum(dim=-1))

    def test_register_block_size_codegen_size_hint(self):
        @helion.kernel(static_shapes=True)
        def kernel_fixed_block_size(
            y_pred: torch.Tensor,
            y_true: torch.Tensor,
        ) -> torch.Tensor:
            BT, V_local = y_pred.shape

            loss = torch.zeros((BT,), dtype=torch.float32, device=y_pred.device)
            kl_loss = torch.zeros_like(y_pred)

            block_size_n = hl.register_block_size(V_local)
            BT_SIZE = 64
            loss_sum = torch.zeros(
                [BT_SIZE, block_size_n], dtype=torch.float32, device=y_pred.device
            )

            for tile_bt in hl.tile(BT, block_size=BT_SIZE):
                loss_sum[:, :] = hl.zeros([BT_SIZE, block_size_n], dtype=torch.float32)
                for tile_v in hl.tile(V_local, block_size=block_size_n):
                    y_true_val = y_true[tile_bt, tile_v]
                    kl_loss[tile_bt, tile_v] = y_true_val
                    hl.atomic_add(loss_sum, [tile_bt, tile_v], kl_loss[tile_bt, tile_v])

                loss[tile_bt] = loss_sum[:, :].sum(dim=-1)

            return torch.sum(loss) / BT

        y_pred = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        y_true = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        args = (y_pred, y_true)

        try:
            code, result = code_and_output(
                kernel_fixed_block_size, args, block_sizes=[128]
            )
        except helion.exc.BackendUnsupported as error:
            if _get_backend() == "cute" and (
                "reduction lane owner is not proven" in str(error)
            ):
                self.skipTest(
                    "CuTe has no lowering for reducing the full slice "
                    "loss_sum[:, :] of a buffer sized by a block: "
                    f"{error}"
                )
            raise

        expected = y_true[:, :].sum() / y_pred.size(0)
        torch.testing.assert_close(result, expected)

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_reorder_with_register_block_size(self):
        @helion.kernel(
            config={
                "block_sizes": [32, 32],
                "indexing": "block_ptr",
                "loop_order": [1, 0],
            }
        )
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bs0 = hl.register_block_size(1024)
            bs1 = hl.register_block_size(1024)
            for tile0, tile1 in hl.tile(x.size(), block_size=[bs0, bs1]):
                out[tile0, tile1] = x[tile0, tile1] + 1
            return out

        args = (torch.randn([2048, 2048], device=DEVICE),)
        code, result = code_and_output(fn, args)
        torch.testing.assert_close(result, args[0] + 1)

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_l2_grouping_with_register_block_size(self):
        @helion.kernel(
            config={
                "block_sizes": [32, 16],
                "indexing": "block_ptr",
                "l2_grouping": 8,
            }
        )
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            bs0 = hl.register_block_size(1024)
            bs1 = hl.register_block_size(1024)
            for tile0, tile1 in hl.tile(x.size(), block_size=[bs0, bs1]):
                out[tile0, tile1] = x[tile0, tile1] + 1
            return out

        args = (torch.randn([2048, 2048], device=DEVICE),)
        code, result = code_and_output(fn, args)
        torch.testing.assert_close(result, args[0] + 1)

    @xfailIfPallas(
        "in-place mutation of unpacked tuple args not detected by pallas launcher"
    )
    def test_multiple_for_loop_1d(self):
        @helion.kernel
        def addToBoth(a, b, c):
            x0, c0 = a
            x1, c1 = b
            x2, c2 = c
            for tile in hl.tile(x0.size()):
                x0[tile] += c0
            for tile in hl.tile(x1.size()):
                x1[tile] += c1
            for tile in hl.tile(x2.size()):
                x2[tile] += c2
            return x0, x1, x2

        constants = [2, 4, 8]
        args = [(torch.ones(5, device=DEVICE), constants[i]) for i in range(3)]
        eager_results = [t + c for t, c in args]

        code, compiled_result = code_and_output(addToBoth, args)

        assert isinstance(compiled_result, tuple)
        for e, c in zip(eager_results, compiled_result, strict=False):
            torch.testing.assert_close(e, c)

    @xfailIfPallas(
        "in-place mutation of unpacked tuple args not detected by pallas launcher"
    )
    def test_multiple_for_loop_2d(self):
        @helion.kernel
        def addToBoth(a, b, c):
            x0, c0 = a
            x1, c1 = b
            x2, c2 = c

            a_n, a_m = x0.shape
            b_n, b_m = x1.shape
            c_n, c_m = x2.shape

            for tile_n in hl.tile(a_n):
                for tile_m in hl.tile(a_m):
                    x0[tile_n, tile_m] += c0
            for tile_n in hl.tile(b_n):
                for tile_m in hl.tile(b_m):
                    x1[tile_n, tile_m] += c1
            for tile_n in hl.tile(c_n):
                for tile_m in hl.tile(c_m):
                    x2[tile_n, tile_m] += c2
            return x0, x1, x2

        constants = [2, 4, 8]
        args = [(torch.ones(5, 10, device=DEVICE), constants[i]) for i in range(3)]
        eager_results = [t + c for t, c in args]

        code, compiled_result = code_and_output(addToBoth, args)

        assert isinstance(compiled_result, tuple)
        for e, c in zip(eager_results, compiled_result, strict=False):
            torch.testing.assert_close(e, c)

    @xfailIfPallas(
        "in-place mutation of unpacked tuple args not detected by pallas launcher"
    )
    def test_multiple_for_loop_2d_multiple_tile(self):
        @helion.kernel
        def addToBoth(a, b, c):
            x0, c0 = a
            x1, c1 = b
            x2, c2 = c

            a_n, a_m = x0.shape
            b_n, b_m = x1.shape
            c_n, c_m = x2.shape

            for tile_n, tile_m in hl.tile([a_n, a_m]):
                x0[tile_n, tile_m] += c0
            for tile_n, tile_m in hl.tile([b_n, b_m]):
                x1[tile_n, tile_m] += c1
            for tile_n, tile_m in hl.tile([c_n, c_m]):
                x2[tile_n, tile_m] += c2
            return x0, x1, x2

        constants = [2, 4, 8]
        args = [(torch.ones(5, 10, device=DEVICE), constants[i]) for i in range(3)]
        eager_results = [t + c for t, c in args]

        code, compiled_result = code_and_output(addToBoth, args)

        assert isinstance(compiled_result, tuple)
        for e, c in zip(eager_results, compiled_result, strict=False):
            torch.testing.assert_close(e, c)

    def test_chebyshev_polynomials(self):
        """Test nested loops with sequential computation - Chebyshev polynomials."""

        def chebyshev_torch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            # x has shape (B, C)
            # w has shape (N, C), where N corresponds to order of Chebyshev polynomials
            # this function combines building Chebyshev polynomials with x and contracting with w, i.e.
            # 1. (B, C) -> (B, N, C)
            # 2. (B, N, C), (N, C) -> (B, C)
            assert w.size(0) >= 2
            # build weighted Chebyshev polynomials
            T0 = torch.ones_like(x)
            T1 = x
            acc = T0 * w[0] + T1 * w[1]
            for n in range(2, w.size(0)):
                T_new = 2 * x * T1 - T0
                acc = acc + T_new * w[n]
                T0 = T1
                T1 = T_new
            return acc

        @helion.kernel(autotune_effort="none")
        def chebyshev_kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            B, C = x.shape
            N, C = w.shape
            hl.specialize(N)
            out = torch.zeros((B, C), device=x.device, dtype=x.dtype)
            assert N >= 2, "assume N>= 2 for simplicity"
            for b_tile, c_tile in hl.tile([B, C]):
                in_x = x[b_tile, c_tile]
                T0 = hl.full((b_tile, c_tile), 1.0, x.dtype)
                T1 = in_x
                acc = w[0, c_tile][None, :] * T0 + w[1, c_tile][None, :] * T1
                two_x = 2.0 * in_x
                for order in hl.tile(2, N, block_size=1):
                    new_T = two_x * T1 - T0
                    acc = acc + w[order, c_tile] * new_T
                    T0 = T1
                    T1 = new_T
                out[b_tile, c_tile] = acc
            return out

        # test tensors
        args = (
            torch.randn(123, 64, device=DEVICE, dtype=torch.float32),
            torch.randn(5, 64, device=DEVICE, dtype=torch.float32),
        )

        code, result = code_and_output(chebyshev_kernel, args)
        expected = chebyshev_torch(args[0], args[1])
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_loop_unroll1(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
                for i in [1, 2, 3]:
                    out[tile] += i
            return out

        x = torch.randn(4, device=DEVICE)
        code, output = code_and_output(fn, (x,))
        torch.testing.assert_close(output, x + 6)

    def test_loop_unroll2(self):
        @helion.kernel()
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            a = 1
            b = 2
            c = 3
            for tile in hl.tile(x.size()):
                out[tile] = x[tile]
                for i in (a, b, c):
                    out[tile] += i
            return out

        x = torch.randn(4, device=DEVICE)
        code, output = code_and_output(fn, (x,))
        torch.testing.assert_close(output, x + 6)

    def test_variable_assignment_phi_nodes(self):
        """Test for phi node issue with variable assignments like U1 = two_x.

        This test ensures that simple variable assignments create new variables
        rather than aliases, preventing phi node issues when the source variable
        gets mutated in loops.
        """

        @helion.kernel(autotune_effort="none")
        def kernel_with_assignment(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            B, C = x.shape
            N, _ = w.shape
            hl.specialize(N)
            grad_x = torch.zeros_like(x)

            for b_tile, c_tile in hl.tile([B, C]):
                in_x = x[b_tile, c_tile]
                two_x = 2.0 * in_x

                # This assignment should create a new variable, not an alias
                U1 = two_x
                U0 = hl.full((b_tile, c_tile), 1.0, x.dtype)

                acc = w[0, c_tile] * U0 + w[1, c_tile] * U1

                for order in hl.tile(2, N, block_size=1):
                    acc += w[order, c_tile] * U1
                    U_new = two_x * U1 - U0
                    U0 = U1
                    U1 = U_new

                grad_x[b_tile, c_tile] = acc
            return grad_x

        @helion.kernel(autotune_effort="none")
        def kernel_without_assignment(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            B, C = x.shape
            N, _ = w.shape
            hl.specialize(N)
            grad_x = torch.zeros_like(x)

            for b_tile, c_tile in hl.tile([B, C]):
                in_x = x[b_tile, c_tile]
                two_x = 2.0 * in_x

                # Direct use without assignment
                U1 = 2.0 * in_x
                U0 = hl.full((b_tile, c_tile), 1.0, x.dtype)

                acc = w[0, c_tile] * U0 + w[1, c_tile] * U1

                for order in hl.tile(2, N, block_size=1):
                    acc += w[order, c_tile] * U1
                    U_new = two_x * U1 - U0
                    U0 = U1
                    U1 = U_new

                grad_x[b_tile, c_tile] = acc
            return grad_x

        # Test with small tensor
        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        w = torch.randn(5, 8, device=DEVICE, dtype=torch.float32)

        code1, result1 = code_and_output(kernel_with_assignment, (x, w))
        code2, result2 = code_and_output(kernel_without_assignment, (x, w))

        # Both should produce identical results
        torch.testing.assert_close(result1, result2, rtol=1e-5, atol=1e-5)

    @skipIfTileIR("tileir backend will ignore `range_unroll_factors` hint")
    @skipIfNotTriton(
        "asserts the tl.range hint kwargs; CuTe accepts the key but emits "
        "identical code"
    )
    def test_range_unroll_factors(self):
        # Test configuration validation - that range_unroll_factors works
        args = (torch.randn([64, 32], device=DEVICE),)

        # Test with range_unroll_factors = [0, 0] (no unrolling for device loop)
        code0, result0 = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_unroll_factors=[0, 0]
        )

        # Test with range_unroll_factors = [0, 2] (unroll factor 2 for device loop)
        code2, result2 = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_unroll_factors=[0, 2]
        )

        torch.testing.assert_close(result0, result2)
        torch.testing.assert_close(result0, args[0] + 1)
        self.assertNotEqualCode(code0, code2)
        self.assertNotIn("loop_unroll_factor", code0)

    @pytest.mark.sm120
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (12, 0), reason="Warp specialization requires CUDA capability >= 12.0"
    )
    @skipIfNotTriton(
        "asserts the tl.range hint kwargs; CuTe accepts the key but emits "
        "identical code"
    )
    def test_range_warp_specialize(self):
        # Test configuration validation - that range_warp_specialize works
        args = (torch.randn([64, 32], device=DEVICE),)

        # Test with range_warp_specializes = [None, None] (no warp specialization for device loop)
        code_none, result_none = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_warp_specializes=[None, None],
        )

        # Test with range_warp_specializes = [None, True] (warp specialization enabled for device loop)
        code_true, result_true = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_warp_specializes=[None, True],
        )

        # Test with range_warp_specializes = [None, False] (warp specialization disabled for device loop)
        code_false, result_false = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_warp_specializes=[None, False],
        )

        torch.testing.assert_close(result_none, result_true)
        torch.testing.assert_close(result_none, result_false)
        torch.testing.assert_close(result_none, args[0] + 1)

        # Ensure different code is generated for different settings
        self.assertNotEqualCode(code_none, code_true)
        self.assertNotEqualCode(code_none, code_false)
        self.assertNotEqualCode(code_true, code_false)

        # Check that warp_specialize appears in the generated code
        self.assertNotIn("warp_specialize", code_none)
        self.assertIn("warp_specialize=True", code_true)
        self.assertIn("warp_specialize=False", code_false)

    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfNotTriton(
        "asserts the tl.range hint kwargs; CuTe accepts the key but emits "
        "identical code"
    )
    def test_range_num_stages(self):
        # Test configuration validation - that range_num_stages works
        args = (torch.randn([64, 32], device=DEVICE),)

        # Test with range_num_stages = [0, 0] (no num_stages for device loop)
        code0, result0 = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_num_stages=[0, 0]
        )

        # Test with range_num_stages = [0, 3] (num_stages=3 for device loop)
        code3, result3 = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_num_stages=[0, 3]
        )

        torch.testing.assert_close(result0, result3)
        torch.testing.assert_close(result0, args[0] + 1)
        self.assertNotEqualCode(code0, code3)
        # Check that range_num_stages parameter appears in tl.range call
        self.assertNotIn(
            "tl.range(0, tl.cast(x_size_1, tl.int32), _BLOCK_SIZE_1, num_stages=",
            code0,
        )
        self.assertIn(
            "tl.range(0, tl.cast(x_size_1, tl.int32), _BLOCK_SIZE_1, num_stages=3)",
            code3,
        )

    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    @skipIfFn(
        lambda: not _utils.triton_is_available(),
        "range_num_stages metadata requires the installed Triton range API",
    )
    def test_range_num_stages_preserved_without_aliasing(self):
        args = (torch.randn([16, 16], device=DEVICE),)
        spec = nested_loop_kernel.bind(args).config_spec
        self.assertGreater(len(spec.range_num_stages), 0)

    @xfailIfPallas("range_num_stages is Triton-specific")
    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    def test_output_metadata_read_does_not_disable_range_num_stages(self):
        x = torch.randn([16], device=DEVICE)
        out = torch.empty_like(x)
        spec = store_with_output_metadata.bind((x, out)).config_spec
        self.assertGreater(len(spec.range_num_stages), 0)
        normalized = spec.normalized_config(
            helion.Config(pid_type="persistent_blocked", range_num_stages=[1])
        )
        self.assertEqual(normalized.range_num_stages, [1])

    @skipIfRefEager("not supported in ref eager mode")
    def test_output_data_read_disables_range_num_stages(self):
        x = torch.randn([16], device=DEVICE)
        out = torch.empty_like(x)
        spec = store_with_output_read.bind((x, out)).config_spec
        self.assertTrue(all(item.pinned for item in spec.range_num_stages))

    @skipIfRefEager("not supported in ref eager mode")
    def test_range_num_stages_pinned_for_inplace_kernel(self):
        # triton#8259: every loop of the in-place nest keeps its slot (the
        # config shape does not depend on the alias analysis) pinned to 0.
        args = (torch.randn([16, 16], device=DEVICE),)
        spec = inplace_nested_loop_kernel.bind(args).config_spec
        self.assertTrue(all(item.pinned for item in spec.range_num_stages))
        slots = len(spec.range_num_stages)
        normalized = spec.normalized_config(
            helion.Config(block_sizes=[16, 16], range_num_stages=[3] * slots)
        )
        if "range_num_stages" in spec.supported_config_keys():
            self.assertEqual(normalized.range_num_stages, [0] * slots)
        else:
            # Backends without this hint retain the alias analysis but drop
            # its config key during normalization.
            self.assertNotIn("range_num_stages", normalized.config)

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="range_warp_specialize is offered from Blackwell on"
    )
    @skipIfRefEager("not supported in ref eager mode")
    def test_range_warp_specialize_pinned_for_rereads(self):
        # Triton's warp specialization distributes a loop body over partitions
        # by data flow, so a store and a later load of the same storage in one
        # loop region end up unordered (the re-read saw stale memory).  Such a
        # loop keeps its slot, pinned to None; loops whose region holds only
        # one side of the pair keep the knob.
        x = torch.randn([64, 32], device=DEVICE, dtype=torch.float16)
        w = torch.randn([32, 64], device=DEVICE, dtype=torch.float16)
        spec = reread_in_inner_loop.bind((x, w)).config_spec
        self.assertEqual(
            [item.pinned for item in spec.range_warp_specialize],
            [True, True, False],
        )
        normalized = spec.normalized_config(
            helion.Config(
                block_sizes=[16, 16, 16], range_warp_specializes=[True, True, True]
            )
        )
        self.assertEqual(normalized.range_warp_specializes, [None, None, True])

        x = torch.randn([64], device=DEVICE)
        y = torch.randn([64, 32], device=DEVICE)
        spec = reread_after_inner_loop.bind((x, y)).config_spec
        self.assertEqual(
            [item.pinned for item in spec.range_warp_specialize], [True, False]
        )

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="range_warp_specialize is offered from Blackwell on"
    )
    @skipIfRefEager("not supported in ref eager mode")
    def test_range_warp_specialize_with_loaded_starts(self):
        # A loaded scalar index is one opaque value in every iteration of a
        # loop it is outside: stores at constant offsets from it never meet
        # (modulo 2**32, the count bounded by an unmasked store or by a mask
        # below its own int32 positions), so their loops keep the knob; a
        # value the loop carries, stores that meet, or a distance no count
        # bounds, pins them where the walk carries hazards across iterations
        # (the backend's intra_loop_barriers_carry_iterations; CuTe's own
        # barrier pass orders consecutive iterations instead).
        starts = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        out = torch.zeros([16, 4096], device=DEVICE)
        dst = torch.zeros([16, 2], device=DEVICE)
        for kernel, args, across_iterations in (
            (pages_from_loaded_start, (starts, out), [False] * 2),
            (pages_from_loaded_count, (starts, out), [False] * 2),
            (masked_pages_from_loaded_count, (starts, out), [False] * 2),
            (masked_rows_from_loaded_count, (starts, out), [False] * 2),
            (masked_pages_from_int32_start, (starts, out), [True] * 2),
            (masked_pages_huge_step, (starts, out), [True] * 2),
            (masked_overlapping_pages, (starts, out), [True] * 2),
            (masked_pages_with_second_condition, (starts, out), [True] * 2),
            (masked_pages_below_other_values, (starts, out), [True] * 2),
            (masked_pages_below_moving_bound, (starts, out), [True] * 2),
            # (the grid and j loops carry the runs of i; i's own run is bounded)
            (masked_pages_bound_per_run, (starts, out, dst), [True, True, False]),
            (masked_pages_bound_every_run, (starts, out, dst), [False] * 3),
            (masked_pages_from_widened_start, (starts, out), [True] * 2),
            (masked_pages_wrapped_part, (starts, out), [True] * 2),
            (start_carried_by_loop, (starts, out), [True] * 2),
        ):
            with self.subTest(kernel=kernel.name):
                bound = kernel.bind(args)
                carries = bound.env.backend.intra_loop_barriers_carry_iterations
                self.assertEqual(
                    [item.pinned for item in bound.config_spec.range_warp_specialize],
                    [pinned and carries for pinned in across_iterations],
                )

    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="range_warp_specialize is offered from Blackwell on"
    )
    @skipIfRefEager("not supported in ref eager mode")
    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute", "tileir"),
        "Pallas/JAX emits no thread barrier",
    )
    def test_masked_store_bounds_its_own_loop(self):
        # A masked store's mask bounds the runs of its own loop: a second loop
        # over its block (a static_range copy, a sibling taking its block
        # size), whose loads may meet its stores modulo 2**32, follows a
        # barrier, which the grid loop's body takes (pinned); the loop over
        # the block takes none (each copy's run bounded by its own mask).
        starts = torch.zeros([16], device=DEVICE, dtype=torch.int32)
        out = torch.zeros([16, 4096], device=DEVICE)
        dst = torch.zeros([16, 2], device=DEVICE)
        for kernel in (masked_pages_unrolled_runs, masked_pages_sibling_loop):
            with self.subTest(kernel=kernel.name):
                bound = kernel.bind((starts, out, dst))
                self.assertEqual(
                    [item.pinned for item in bound.config_spec.range_warp_specialize],
                    [True, False],
                )
                if _get_backend() != "triton":
                    continue  # (CuTe orders inter-loop accesses with its own pass)
                code = bound.to_triton_code(bound.config_spec.default_config())
                body = next(
                    node
                    for node in ast.parse(code).body
                    if isinstance(node, ast.FunctionDef)
                    and node.name.startswith("_helion_")
                ).body
                loops = [i for i, node in enumerate(body) if isinstance(node, ast.For)]
                self.assertEqual(len(loops), 2)
                self.assertIn(
                    "tl.debug_barrier()",
                    [ast.unparse(node) for node in body[loops[0] + 1 : loops[1]]],
                )

    @skipIfRefEager("not supported in ref eager mode")
    def test_range_num_stages_pinned_for_host_aliases(self):
        # triton#8259: a store through a host alias of x in a loop that reads
        # x, whether the alias is bound in a nested ``if``, a conditional
        # expression or by an op the analysis does not list.
        args = (torch.randn([16, 16], device=DEVICE),)
        for kernel in (
            store_through_nested_if_alias,
            store_through_conditional_expression_alias,
            store_through_broadcast_to_alias,
        ):
            with self.subTest(kernel=kernel.name):
                spec = kernel.bind(args).config_spec
                self.assertTrue(all(item.pinned for item in spec.range_num_stages))

    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    @skipIfFn(
        lambda: not _utils.triton_is_available(),
        "range_num_stages metadata requires the installed Triton range API",
    )
    def test_range_num_stages_preserved_for_fresh_host_buffers(self):
        # A nested-if rebinding to another fresh buffer, and a view of a fresh
        # buffer whose shape arguments come from x (scalars share no storage).
        args = (torch.randn([16, 16], device=DEVICE),)
        for kernel in (
            store_to_nested_if_fresh_buffer,
            store_to_view_sized_by_argument,
        ):
            with self.subTest(kernel=kernel.name):
                spec = kernel.bind(args).config_spec
                self.assertGreater(len(spec.range_num_stages), 0)
                self.assertFalse(any(item.pinned for item in spec.range_num_stages))

    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    @skipIfFn(
        lambda: not _utils.triton_is_available(),
        "range_num_stages metadata requires the installed Triton range API",
    )
    def test_inplace_loop_only_disables_its_own_pipeline(self):
        args = (
            torch.randn([16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
        )
        spec = inplace_then_independent_reduction.bind(args).config_spec
        pinned = {
            block_id: item.pinned
            for item in spec.range_num_stages
            for block_id in item.block_ids
        }
        self.assertEqual(pinned, {0: True, 1: False, 2: False, 3: False})

    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    @skipIfFn(
        lambda: not _utils.triton_is_available(),
        "range_num_stages metadata requires the installed Triton range API",
    )
    def test_atomic_loop_only_disables_its_own_pipeline(self):
        args = (
            torch.randn([16, 16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
        )
        spec = atomic_then_independent_reduction.bind(args).config_spec
        stages = spec.range_num_stages
        self.assertTrue(stages.block_id_lookup(1).pinned)
        self.assertFalse(stages.block_id_lookup(4).pinned)

    @xfailIfPallas("range_num_stages is Triton-specific")
    @skipIfTileIR("tileir backend will ignore `range_num_stages` hint")
    @skipIfRefEager("not supported in ref eager mode")
    def test_config_saved_without_pinned_slots_still_loads(self):
        # Before pinning, the triton#8259 workaround removed the atomic nest's
        # slots: such a config lists only the free loops' values, and they
        # must land on those loops rather than shift onto the pinned ones.
        args = (
            torch.randn([16, 16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
            torch.randn([16, 16], device=DEVICE),
        )
        spec = atomic_then_independent_reduction.bind(args).config_spec
        pinned = [item.pinned for item in spec.range_num_stages]
        self.assertEqual(pinned, [True, True, False, False])
        for saved in ([1, 3], [2, 2, 1, 3]):
            with self.subTest(saved=saved):
                normalized = spec.normalized_config(
                    helion.Config(
                        block_sizes=[16, 16, 16, 16, 16],
                        pid_type="persistent_blocked",
                        range_num_stages=saved,
                    )
                )
                self.assertEqual(normalized.range_num_stages, [0, 0, 1, 3])

    @skipIfTileIR("tileir backend will ignore `range_multi_buffers` hint")
    @skipIfNotTriton(
        "asserts the tl.range hint kwargs; CuTe accepts the key but emits "
        "identical code"
    )
    def test_range_multi_buffers(self):
        # Test configuration validation - that range_multi_buffers works
        args = (torch.randn([64, 32], device=DEVICE),)

        # Test with range_multi_buffers = [None, None] (no disallow_acc_multi_buffer for device loop)
        code_none, result_none = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_multi_buffers=[None, None],
        )

        # Test with range_multi_buffers = [None, True] (disallow_acc_multi_buffer=False for device loop)
        code_true, result_true = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_multi_buffers=[None, True],
        )

        # Test with range_multi_buffers = [None, False] (disallow_acc_multi_buffer=True for device loop)
        code_false, result_false = code_and_output(
            nested_loop_kernel,
            args,
            block_sizes=[32, 16],
            range_multi_buffers=[None, False],
        )

        torch.testing.assert_close(result_none, result_true)
        torch.testing.assert_close(result_none, result_false)
        torch.testing.assert_close(result_none, args[0] + 1)
        self.assertNotEqualCode(code_none, code_true)
        self.assertNotEqualCode(code_none, code_false)
        self.assertNotEqualCode(code_true, code_false)
        # Check that disallow_acc_multi_buffer parameter appears in tl.range call
        self.assertNotIn("disallow_acc_multi_buffer", code_none)
        self.assertIn("disallow_acc_multi_buffer=False", code_true)
        self.assertIn("disallow_acc_multi_buffer=True", code_false)

    @skipIfTileIR("tileir backend will ignore `range_flattens` hint")
    @skipIfNotTriton(
        "asserts the tl.range hint kwargs; CuTe accepts the key but emits "
        "identical code"
    )
    def test_range_flatten(self):
        # Test configuration validation - that range_flatten works
        args = (torch.randn([64, 32], device=DEVICE),)

        # Test with range_flattens = [None, None] (default, no flatten parameter)
        code_none, result_none = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_flattens=[None, None]
        )

        # Test with range_flattens = [None, True] (flatten=True for device loop)
        code_true, result_true = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_flattens=[None, True]
        )

        # Test with range_flattens = [None, False] (flatten=False for device loop)
        code_false, result_false = code_and_output(
            nested_loop_kernel, args, block_sizes=[32, 16], range_flattens=[None, False]
        )

        torch.testing.assert_close(result_none, result_true)
        torch.testing.assert_close(result_none, result_false)
        torch.testing.assert_close(result_none, args[0] + 1)
        self.assertNotEqualCode(code_none, code_true)
        self.assertNotEqualCode(code_none, code_false)
        self.assertNotEqualCode(code_true, code_false)
        # Check that flatten parameter appears in tl.range call
        self.assertNotIn("flatten", code_none)
        self.assertIn("flatten=True", code_true)
        self.assertIn("flatten=False", code_false)

    def test_specialize_shape_sequence(self):
        @helion.kernel()
        def specialize_shape_kernel(x: torch.Tensor) -> torch.Tensor:
            shape = hl.specialize(x.shape)
            m, n = shape
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([m, n]):
                out[tile_m, tile_n] = x[tile_m, tile_n] + 1
            return out

        args = (torch.randn([32, 16], device=DEVICE),)
        code, result = code_and_output(
            specialize_shape_kernel,
            args,
            block_sizes=[16, 8],
        )
        torch.testing.assert_close(result, args[0] + 1)
        self.assertIn("shape = (32, 16)", code)

    @skipIfTileIR("tileir backend will ignore `static_ranges` hint")
    @skipIfNotTriton(
        "asserts tl.static_range; CuTe accepts static_ranges but emits the same loop"
    )
    def test_static_range_2d(self):
        @helion.kernel()
        def nested_loop_kernel_2d(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            # The return value of hl.specialized is a LiteralType and thus a tl.constexpr.
            # TODO(joydddd): support static_range in for tile_m in hl.tile([x.size(1)])
            M = hl.specialize(x.size(1))
            N = hl.specialize(x.size(2))
            # Outer loop becomes grid (no tl.range)
            for tile_outer in hl.tile(x.size(0)):
                # Inner loop becomes device loop with tl.range / tl.static_range
                # Specialize on x.size(1) to allow range_staitic
                for tile_m, tile_n in hl.tile([M, N]):
                    out[tile_outer, tile_m, tile_n] = x[tile_outer, tile_m, tile_n] + 1
            return out

        args = (torch.randn([64, 32, 4], device=DEVICE),)

        # Test with static_ranges = [True] (use tl.static_range for device loop)
        code_true, result_true = code_and_output(
            nested_loop_kernel_2d, args, block_sizes=[16, 16, 1], static_ranges=[True]
        )

        # Test with static_ranges = [False] (use tl.range for device loop)
        code_false, result_false = code_and_output(
            nested_loop_kernel_2d, args, block_sizes=[16, 16, 1], static_ranges=[False]
        )

        # Test default
        code_default, result_default = code_and_output(
            nested_loop_kernel_2d, args, block_sizes=[16, 16, 1]
        )

        # Ignore range kwargs when static_range is set to True.
        code_ignore, result_ignore = code_and_output(
            nested_loop_kernel_2d,
            args,
            block_sizes=[16, 16, 1],
            static_ranges=[True],
            range_unroll_factors=[2],
            range_num_stages=[3],
            range_multi_buffers=[True],
            range_flattens=[True],
        )

        torch.testing.assert_close(result_false, result_true)
        torch.testing.assert_close(result_true, args[0] + 1)
        self.assertEqualCode(code_default, code_false)
        self.assertEqualCode(code_ignore, code_true)
        self.assertNotEqualCode(code_true, code_false)
        # Check that tl.range / tl.static_range is used according to setups.
        self.assertIn("tl.range", code_false)
        self.assertIn("tl.static_range", code_true)

    @skipIfTileIR("tileir backend will ignore `static_ranges` hint")
    @skipIfNotTriton(
        "asserts tl.static_range; CuTe accepts static_ranges but emits the same loop"
    )
    def test_static_range_scalar(self):
        @helion.kernel()
        def nested_loop_kernel_scalar(x: torch.Tensor) -> torch.Tensor:
            world_size = 4
            # Outer loop becomes grid (no tl.range)
            for tile_outer in hl.tile(x.size(0)):
                # Inner loop becomes device loop with tl.range / tl.static_range
                # Specialize on x.size(1) to allow range_staitic
                for _rank in range(world_size):
                    x[tile_outer] = x[tile_outer] + 1
            return x

        x = torch.randn([64], device=DEVICE)

        # Test with static_ranges = [True] (use tl.static_range for device loop)
        code_true, result_true = code_and_output(
            nested_loop_kernel_scalar,
            (x.clone(),),
            block_sizes=[16],
            static_ranges=[True],
        )

        # Test with static_ranges = [False] (use tl.range for device loop)
        code_false, result_false = code_and_output(
            nested_loop_kernel_scalar,
            (x.clone(),),
            block_sizes=[16],
            static_ranges=[False],
        )

        # Test default
        code_default, result_default = code_and_output(
            nested_loop_kernel_scalar,
            (x.clone(),),
            block_sizes=[
                16,
            ],
        )

        torch.testing.assert_close(result_default, result_true)
        torch.testing.assert_close(result_default, result_false)
        torch.testing.assert_close(result_default, x + 4)
        self.assertNotEqualCode(code_default, code_true)
        self.assertNotEqualCode(code_true, code_false)
        self.assertEqualCode(code_default, code_false)
        # Check that tl.range / tl.static_range is used according to setups.
        self.assertIn("tl.range", code_false)
        self.assertIn("tl.static_range", code_true)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "static_ranges is only exercised on Triton and CuTe",
    )
    def test_static_range_casting(self):
        @helion.kernel()
        def nested_loop_kernel_w_casting(x: torch.Tensor) -> torch.Tensor:
            world_size = 4
            for tile_outer in hl.tile(x.size(0)):
                # A static range makes ``rank`` a compile-time int, which the
                # float add must cast.
                for rank in range(world_size):
                    x[tile_outer] = x[tile_outer] + rank
            return x

        x = torch.randn([64], device=DEVICE)

        # Test with static_ranges = [True] (use tl.static_range for device loop)
        code, result = code_and_output(
            nested_loop_kernel_w_casting,
            (x.clone(),),
            block_sizes=[16],
            static_ranges=[True],
        )

        torch.testing.assert_close(result, x + 6)
        if _get_backend() == "triton":
            # CuTe accepts static_ranges but emits the same loop either way.
            self.assertIn("tl.static_range", code)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "asserts the L2-grouped program id mapping Triton and CuTe share",
    )
    def test_l2_grouping_3d(self):
        """Test L2 grouping with 3D tensors - grouping should apply to innermost 2 dimensions."""

        @helion.kernel(autotune_effort="none")
        def add_3d_kernel_l2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.grid(x.size()):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([16, 32, 64], device=DEVICE),
            torch.randn([16, 32, 64], device=DEVICE),
        )

        # Test with l2_grouping config
        code, result = code_and_output(add_3d_kernel_l2, args, l2_grouping=4)

        # Verify correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)

        # Check that L2 grouping variables are present
        self.assertIn("num_pid_m", code)
        self.assertIn("num_pid_n", code)
        self.assertIn("group_id", code)
        self.assertIn("inner_2d_pid", code)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "asserts the L2-grouped program id mapping Triton and CuTe share",
    )
    def test_l2_grouping_4d(self):
        """Test L2 grouping with 4D tensors - grouping should apply to innermost 2 dimensions."""

        @helion.kernel(autotune_effort="none")
        def add_4d_kernel_l2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.grid(x.size()):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([8, 16, 32, 64], device=DEVICE),
            torch.randn([8, 16, 32, 64], device=DEVICE),
        )

        # Test with l2_grouping config
        code, result = code_and_output(add_4d_kernel_l2, args, l2_grouping=2)

        # Verify correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)

        # Check that L2 grouping is applied to fastest varying dimensions (pid_0, pid_1)
        self.assertIn("num_blocks_0", code)  # First outer dimension
        self.assertIn("num_blocks_1", code)  # Second outer dimension
        self.assertIn("num_pid_m", code)  # L2 M dimension (fastest varying)
        self.assertIn("num_pid_n", code)  # L2 N dimension (second fastest varying)
        self.assertIn("group_id", code)  # L2 grouping
        # Verify L2 grouping is applied to pid_0 and pid_1 (fastest varying)
        self.assertIn("pid_0 = first_pid_m", code)
        self.assertIn("pid_1 = inner_2d_pid % num_pid_in_group // group_size_m", code)
        # L2 grouping should be working correctly now

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "asserts the L2-grouped program id mapping Triton and CuTe share",
    )
    def test_l2_grouping_with_loop_order(self):
        """Test L2 grouping with loop order permutation - should apply to fastest varying dims."""

        @helion.kernel(autotune_effort="none")
        def add_3d_kernel_reordered(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = x.new_empty(x.size())
            for tile in hl.grid(x.size()):
                result[tile] = x[tile] + y[tile]
            return result

        args = (
            torch.randn([8, 16, 32], device=DEVICE),
            torch.randn([8, 16, 32], device=DEVICE),
        )

        # Test with loop order [2,1,0] (reverse order) and L2 grouping
        # This should apply L2 grouping to original tensor dimensions 2,1 (fastest varying)
        code, result = code_and_output(
            add_3d_kernel_reordered, args, l2_grouping=4, loop_order=[2, 1, 0]
        )

        # Verify correctness
        expected = args[0] + args[1]
        torch.testing.assert_close(result, expected)

        # Verify L2 grouping is applied to pid_0, pid_1 (fastest varying in reordered space)
        self.assertIn("pid_0 = first_pid_m", code)
        self.assertIn("pid_1 = inner_2d_pid % num_pid_in_group // group_size_m", code)
        # Check that offsets map correctly for the reordered dimensions
        self.assertIn("offset_2 = pid_0", code)  # Original dim 2 = fastest varying
        self.assertIn(
            "offset_1 = pid_1", code
        )  # Original dim 1 = second fastest varying
        self.assertIn("offset_0 = pid_2", code)  # Original dim 0 = slowest varying

    def test_full_with_dynamic_fill_value(self):
        """Test hl.full with dynamic fill value from scalar tensor."""

        @helion.kernel(autotune_effort="none")
        def kernel_with_dynamic_fill(
            x: torch.Tensor, fill_value: torch.Tensor
        ) -> torch.Tensor:
            B, C = x.shape
            out = torch.empty_like(x)

            for b_tile, c_tile in hl.tile([B, C]):
                # Use scalar tensor as fill value
                filled = hl.full((b_tile, c_tile), fill_value[0], x.dtype)
                out[b_tile, c_tile] = x[b_tile, c_tile] + filled

            return out

        x = torch.randn(4, 8, device=DEVICE, dtype=torch.float32)
        fill_value = torch.tensor([3.5], device=DEVICE, dtype=torch.float32)

        code, result = code_and_output(kernel_with_dynamic_fill, (x, fill_value))

        # Verify correctness
        expected = x + fill_value[0]
        torch.testing.assert_close(result, expected)

    def test_nested_loop_accumulator(self):
        """Test variable scoping with nested loops and accumulator pattern."""

        @helion.kernel()
        def nested_loop_accumulator(x: torch.Tensor) -> torch.Tensor:
            B, N, M = x.size()
            out = torch.zeros_like(x)

            # Outer loop (like processing each batch in jagged)
            for tile_b in hl.tile(B):
                # Initialize accumulator for this batch
                acc = hl.zeros([tile_b], dtype=torch.float32)

                # First nested loop: accumulate values
                for tile_n in hl.tile(N):
                    for tile_m in hl.tile(M):
                        vals = x[tile_b, tile_n, tile_m].to(torch.float32)
                        # Accumulate sum
                        acc = acc + vals.sum(dim=2).sum(dim=1)

                # Compute average from accumulated sum
                avg = acc / (N * M)

                # Second nested loop: use the average
                for tile_n in hl.tile(N):
                    for tile_m in hl.tile(M):
                        vals = x[tile_b, tile_n, tile_m].to(torch.float32)
                        result = vals - avg[:, None, None]
                        out[tile_b, tile_n, tile_m] = result.to(x.dtype)

            return out

        x = torch.randn(2, 4, 8, device=DEVICE, dtype=torch.float32)

        code, result = code_and_output(
            nested_loop_accumulator,
            (x,),
            block_sizes=[1, 2, 4, 2, 4],
        )

        expected = torch.zeros_like(x)
        for b in range(x.size(0)):
            batch_sum = x[b].sum()
            batch_avg = batch_sum / (x.size(1) * x.size(2))
            expected[b] = x[b] - batch_avg

        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    @skipIfPallas("TPU runtime crash with three-pass reduction pattern")
    def test_three_pass_kernel(self):
        """Test variable scoping with three-pass pattern like layer norm."""

        @helion.kernel()
        def three_pass_kernel(x: torch.Tensor) -> torch.Tensor:
            B, M = x.size()
            out = torch.zeros_like(x)

            for tile_b in hl.tile(B):
                # Pass 1: Compute sum
                sum_val = hl.zeros([tile_b], dtype=torch.float32)
                for tile_m in hl.tile(M):
                    sum_val = sum_val + x[tile_b, tile_m].to(torch.float32).sum(dim=1)

                # Pass 2: Compute sum of squares
                sum_sq = hl.zeros([tile_b], dtype=torch.float32)
                for tile_m in hl.tile(M):
                    vals = x[tile_b, tile_m].to(torch.float32)
                    sum_sq = sum_sq + (vals * vals).sum(dim=1)

                # Compute mean and variance
                mean = sum_val / M
                var = sum_sq / M - mean * mean
                std = torch.sqrt(var + 1e-6)

                # Pass 3: Normalize using mean and std
                for tile_m in hl.tile(M):
                    vals = x[tile_b, tile_m].to(torch.float32)
                    # Error likely here - mean and std might not be accessible
                    normalized = (vals - mean[:, None]) / std[:, None]
                    out[tile_b, tile_m] = normalized.to(x.dtype)

            return out

        x = torch.randn(4, 16, device=DEVICE, dtype=torch.float32)

        code, result = code_and_output(
            three_pass_kernel,
            (x,),
            block_sizes=[2, 8, 8, 8],
        )

        expected = torch.zeros_like(x)
        for b in range(x.size(0)):
            batch_data = x[b]
            mean = batch_data.mean()
            var = batch_data.var(unbiased=False)
            std = torch.sqrt(var + 1e-6)
            expected[b] = (batch_data - mean) / std

        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfTileIR("tileir backend will ignore `range_unroll_factors` hint")
    @skipIfNotTriton(
        "asserts how Triton's num_stages and tl.range unroll/pipeline hints "
        "interact; CuTe accepts the keys but emits no such hints"
    )
    def test_unroll_with_pipelining(self):
        @helion.kernel(static_shapes=True)
        def matmul(
            x: torch.Tensor,
            y: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            k2, n = y.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        a = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16)

        code, result = code_and_output(
            matmul,
            (a, b),
            block_sizes=[64, 16, 16],
            indexing="block_ptr",
            loop_orders=[[1, 0]],
            pid_type="persistent_blocked",
            range_num_stages=[4, 2],
            range_unroll_factors=[4, 4],
        )

        expected = torch.matmul(a, b)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

        # Logic for modifying num_stages and loop unrolling factors should
        # change num_stages=1
        self.assertIn("num_stages=1", code)

        one_warp_code, one_warp_result = code_and_output(
            matmul,
            (a, b),
            block_sizes=[64, 16, 16],
            indexing="block_ptr",
            loop_orders=[[1, 0]],
            num_warps=1,
            pid_type="persistent_blocked",
            range_num_stages=[4, 2],
            range_unroll_factors=[4, 4],
        )
        torch.testing.assert_close(one_warp_result, expected, atol=1e-2, rtol=1e-2)
        self.assertIn("num_stages=4", one_warp_code)

        if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0):
            effective_multi_warp_code, effective_multi_warp_result = code_and_output(
                matmul,
                (a, b),
                block_sizes=[64, 16, 16],
                indexing="block_ptr",
                loop_orders=[[1, 0]],
                num_warps=1,
                pid_type="persistent_blocked",
                range_num_stages=[4, 2],
                range_unroll_factors=[4, 4],
                range_warp_specializes=[None, True],
            )
            torch.testing.assert_close(
                effective_multi_warp_result,
                expected,
                atol=1e-2,
                rtol=1e-2,
            )
            self.assertIn("warp_specialize=True", effective_multi_warp_code)
            self.assertIn("num_warps=4", effective_multi_warp_code)
            self.assertNotIn("num_stages=4", effective_multi_warp_code)

    def test_loop_with_symbolic_bounds(self):
        @helion.kernel(
            config=helion.Config(
                block_sizes=[128, 128, 1],
            )
        )
        def fn(x) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros([m, n], dtype=torch.float32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                for inner_n in hl.tile(tile_n.begin, tile_n.end):
                    out[tile_m, inner_n] = x[tile_m, inner_n]
            return out

        x = torch.randn(128, 1024, dtype=torch.float32, device=DEVICE)
        torch.testing.assert_close(fn(x), x)

    @skipIfRefEager("inspects generated code; ref eager never lowers a kernel")
    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "asserts on the rendered bound; Pallas lowers a dependent tile "
        "bound through its own loop codegen and never reaches this path",
    )
    def test_min_max_over_derived_tile_edge_keeps_its_own_formula(self):
        """A tile edge folded into ``min``/``max`` must keep its own formula.

        ``min``/``max`` are device function replacements, so they fold their
        operands into one sympy expression at trace time.  That drops the
        ``tile_end``/``tile_count``/``tile_id`` op and leaves a bare symbol,
        whose origin then has to be honored when it is rendered.  Emitting the
        loop offset for all of them substitutes ``tile.begin``: for an end
        bound that is a zero trip count on the first tile.

        The 200x200 input is deliberately not a multiple of the 128 block, so
        the final tile is partial and the end has to clamp.
        """
        cfg = helion.Config(block_sizes=[128, 128])

        @helion.kernel(config=cfg)
        def end_min(x) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile_q in hl.tile(x.size(0)):
                acc = hl.zeros([tile_q], dtype=torch.float32)
                for tile_k in hl.tile(0, min(x.size(1), tile_q.end)):
                    acc += x[tile_q, tile_k].sum(-1)
                out[tile_q] = acc.to(out.dtype)
            return out

        @helion.kernel(config=cfg)
        def end_max(x) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile_q in hl.tile(x.size(0)):
                acc = hl.zeros([tile_q], dtype=torch.float32)
                for tile_k in hl.tile(0, max(8, tile_q.end)):
                    acc += x[tile_q, tile_k].sum(-1)
                out[tile_q] = acc.to(out.dtype)
            return out

        @helion.kernel(config=cfg)
        def count_min(x) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile_q in hl.tile(x.size(0)):
                acc = hl.zeros([tile_q], dtype=torch.float32)
                for tile_k in hl.tile(0, min(x.size(1), tile_q.count)):
                    acc += x[tile_q, tile_k].sum(-1)
                out[tile_q] = acc.to(out.dtype)
            return out

        @helion.kernel(config=cfg)
        def id_min(x) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile_q in hl.tile(x.size(0)):
                acc = hl.zeros([tile_q], dtype=torch.float32)
                for tile_k in hl.tile(0, min(x.size(1), 2 * tile_q.id + 1)):
                    acc += x[tile_q, tile_k].sum(-1)
                out[tile_q] = acc.to(out.dtype)
            return out

        x = torch.randn(200, 200, device=DEVICE)
        # Each edge renders its own formula; the offset alone would mean begin.
        # The id case also pins the parenthesization: unbracketed, ``2 *
        # offset_0 // BLOCK`` would floor-divide the product instead.
        if _get_backend() == "cute":
            end, tile_id = (
                "tile_offset_0 + _BLOCK_SIZE_0",
                "2 * (tile_offset_0 // _BLOCK_SIZE_0)",
            )
        else:
            end, tile_id = (
                "offset_0 + _BLOCK_SIZE_0",
                "2 * (offset_0 // _BLOCK_SIZE_0)",
            )
        for label, kernel, fragment in (
            ("end/min", end_min, end),
            ("end/max", end_max, end),
            ("id", id_min, tile_id),
        ):
            with self.subTest(edge=label):
                # Codegen the declared config, not the spec default: the
                # partial final tile depends on the 128 block size.
                code = kernel.bind((x,)).to_triton_code(cfg)
                rendered = [ln for ln in code.splitlines() if "symnode_0 = " in ln]
                self.assertTrue(rendered, f"no rendered bound in:\n{code}")
                self.assertIn(fragment, rendered[0])

        # Both row tiles use min(200, ceil(200 / 128)) columns.
        torch.testing.assert_close(count_min(x), x[:, :2].sum(-1))

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "Pallas/JAX emits no thread barrier",
    )
    @skipIfSharedMemoryLessThan(
        131072, reason="block sizes exceed device shared memory limit"
    )
    def test_sequential_loops_global_memory_barrier(self):
        """Sequential device loops that store then load the same global buffer
        need tl.debug_barrier() between the sibling loops so all warps see
        prior stores (Triton; portable across ROCm and num_warps)."""

        @helion.kernel(autotune_effort="none")
        def two_phase_kernel(
            x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
        ) -> torch.Tensor:
            m, n = x.size()
            k = a.size(1)
            c = torch.empty([m, k], dtype=x.dtype, device=x.device)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                for tile_k in hl.tile(k):
                    c[tile_m, tile_k] = torch.relu(x[tile_m, :] @ a[:, tile_k])
                for tile_n in hl.tile(n):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = torch.addmm(acc, c[tile_m, tile_k], b[tile_k, tile_n])
                    out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(42)
        m, n, k = 128, 128, 128
        x = torch.randn([m, n], device=DEVICE, dtype=torch.float32)
        a = torch.randn([n, k], device=DEVICE, dtype=torch.float32)
        b = torch.randn([k, n], device=DEVICE, dtype=torch.float32)

        expected = torch.relu(x @ a) @ b

        for num_warps in (2, 4):
            code, result = code_and_output(
                two_phase_kernel,
                (x, a, b),
                block_sizes=[128, 128, 128, 128],
                num_warps=num_warps,
                num_stages=2,
            )
            torch.testing.assert_close(result, expected, atol=0.15, rtol=0.01)
            self.assertIn(_thread_barrier(), code)

    @skipIfRefEager("reduction rolling is a codegen-time transformation")
    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "asserts the rolled loop in Triton/CuTe codegen",
    )
    def test_reduction_loop_rolling_emits_inner_for_loop(self):
        """With ``reduction_loop`` set, the per-tile reduction is rolled into
        an explicit inner Triton for-loop over chunks of the reduction dim.

        This replaces an earlier, brittle test that reached into
        ``bound.host_function.device_ir.build_codegen_graphs`` and asserted on
        ``ReductionLoopGraphInfo`` directly.  Asserting on the generated code
        verifies the same end-to-end behavior (rolling actually happens) without
        coupling to compiler internals.
        """

        @helion.kernel(autotune_effort="none")
        def reduction_roll_kernel(x: torch.Tensor) -> torch.Tensor:
            n, _m = x.size()
            out = torch.empty([n], dtype=x.dtype, device=x.device)
            for tile_n in hl.tile(n):
                out[tile_n] = x[tile_n, :].sum(-1)
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            reduction_roll_kernel,
            (x,),
            block_size=8,
            reduction_loop=32,
        )
        # Rolled reductions emit an inner ``for r0_<n> in tl.range(...)`` loop
        # (CuTe: ``for roffset_<n> in range(...)``) walking chunks of the
        # reduction dim; the un-rolled path computes the whole reduction with a
        # single ``tl.sum`` and has no such for-loop.
        rolled_loop = (
            r"for\s+roffset_\d+\s+in\s+range\("
            if _get_backend() == "cute"
            else r"for\s+\w+\s+in\s+tl\.range\("
        )
        self.assertRegex(
            code,
            rolled_loop,
            msg="expected an inner reduction for-loop in the generated code",
        )
        torch.testing.assert_close(result, x.sum(-1), rtol=1e-4, atol=1e-4)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "Pallas/JAX emits no thread barrier, so the negative assertion is trivial",
    )
    @skipIfSharedMemoryLessThan(
        65536, reason="block sizes exceed device shared memory limit"
    )
    def test_sequential_loops_no_barrier_without_cross_loop_raw(self):
        """Independent sequential device loops should not get an inter-loop barrier."""

        @helion.kernel(autotune_effort="none")
        def independent_loops(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
            out2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    out1[tile_m, tile_n] = x[tile_m, tile_n] * 2
                for tile_n in hl.tile(n):
                    out2[tile_m, tile_n] = x[tile_m, tile_n] + 1
            return out2

        x = torch.randn(64, 64, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            independent_loops,
            (x,),
            block_sizes=[64, 64, 64],
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(result, x + 1)
        self.assertNotIn(_thread_barrier(), code)

    @skipIfNotTriton(
        "asserts the tl.debug_barrier codegen; CuTe orders inter-loop accesses with its own per-access barrier pass"
    )
    def test_sequential_loops_device_local_carry_has_no_barrier(self):
        @helion.kernel(autotune_effort="none")
        def two_pass_sum(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                total = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n):
                    total += x[tile_m, tile_n].sum(dim=1)
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = x[tile_m, tile_n] + total[:, None]
            return out

        x = torch.randn(32, 64, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            two_pass_sum,
            (x,),
            block_sizes=[8, 16, 16],
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(result, x + x.sum(dim=1, keepdim=True))
        self.assertNotIn("tl.debug_barrier()", code)

    @skipIfNotTriton(
        "asserts the tl.debug_barrier codegen; CuTe orders inter-loop accesses with its own per-access barrier pass"
    )
    def test_sequential_loops_atomic_add_requires_barrier(self):
        @helion.kernel(autotune_effort="none")
        def write_then_atomic_add(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    x[tile_m, tile_n] = 0.0
                for tile_n in hl.tile(n):
                    hl.atomic_add(x, [tile_m, tile_n], 1.0)
            return x

        x = torch.zeros(32, 64, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            write_then_atomic_add,
            (x,),
            block_sizes=[8, 16, 16],
            num_warps=4,
            num_stages=1,
        )
        self.assertIn("tl.debug_barrier()", code)
        torch.testing.assert_close(result, torch.ones_like(x))

    @skipIfNotTriton(
        "asserts the tl.debug_barrier codegen; CuTe orders inter-loop accesses with its own per-access barrier pass"
    )
    def test_sequential_loops_barrier_tracks_storage_aliases(self):
        @helion.kernel(autotune_effort="none")
        def write_then_read_view(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            alias = x.view(m, n)
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_n in hl.tile(n):
                    x[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
                for tile_n in hl.tile(n):
                    out[tile_m, tile_n] = alias[tile_m, tile_n] + 1.0
            return out

        x = torch.randn(32, 64, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(
            write_then_read_view,
            (x.clone(),),
            block_sizes=[8, 16, 16],
            num_warps=4,
            num_stages=1,
        )
        self.assertIn("tl.debug_barrier()", code)
        torch.testing.assert_close(result, x * 2.0 + 1.0)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "Pallas/JAX emits no thread barrier",
    )
    def test_intra_loop_store_then_load_barrier(self):
        """A store to a tensor followed by a load of the same tensor *within one
        loop body* (using a different-shaped index) is a cross-thread
        read-after-write; codegen must emit tl.debug_barrier() between them so the
        store is visible before the reload (multi-warp, Triton)."""

        @helion.kernel(autotune_effort="none")
        def store_then_reload(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            for tile_m in hl.tile(m):
                # store the whole row, then read back a slice of it (different
                # index shape -> different thread<->element layout -> RAW race).
                row = x[tile_m, :] * 2.0
                x[tile_m, :] = row
                half = hl.arange(n // 2)
                lo = x[tile_m, half]
                hi = x[tile_m, half + n // 2]
                x[tile_m, half] = hi
                x[tile_m, half + n // 2] = lo
            return x

        torch.manual_seed(0)
        m, n = 64, 128
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        expected = x * 2.0
        expected = torch.cat([expected[:, n // 2 :], expected[:, : n // 2]], dim=-1)
        for num_warps in (4, 8):
            code, result = code_and_output(
                store_then_reload,
                (x.clone(),),
                block_sizes=[1],
                num_warps=num_warps,
                num_stages=2,
            )
            self.assertIn(_thread_barrier(), code)
            torch.testing.assert_close(result, expected)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "Pallas/JAX emits no thread barrier, so the negative assertion is trivial",
    )
    def test_intra_loop_load_before_store_no_barrier(self):
        """A load that precedes the store (read-modify-write) is not a hazard and
        must not get an intra-loop barrier."""

        @helion.kernel(autotune_effort="none")
        def load_then_store(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            for tile_m in hl.tile(m):
                row = x[tile_m, :]  # load BEFORE any store to x
                x[tile_m, :] = row + 1.0
            return x

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            load_then_store,
            (x.clone(),),
            block_sizes=[1],
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(result, x + 1.0)
        self.assertNotIn(_thread_barrier(), code)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "Pallas/JAX emits no thread barrier",
    )
    def test_intra_loop_barrier_tracks_storage_aliases(self):
        @helion.kernel(autotune_effort="none")
        def store_then_load_view(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            alias = x.view(m, n)
            for tile_m in hl.tile(m):
                x[tile_m, :] = x[tile_m, :] * 2.0
                half = hl.arange(n // 2)
                lo = alias[tile_m, half]
                hi = alias[tile_m, half + n // 2]
                x[tile_m, half] = hi
                x[tile_m, half + n // 2] = lo
            return x

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        expected = x * 2.0
        expected = torch.cat([expected[:, 64:], expected[:, :64]], dim=-1)
        code, result = code_and_output(
            store_then_load_view,
            (x.clone(),),
            block_sizes=[1],
            num_warps=4,
            num_stages=2,
        )
        self.assertIn(_thread_barrier(), code)
        torch.testing.assert_close(result, expected)

    @skipIfFn(
        lambda: _get_backend() not in ("triton", "cute"),
        "intra-loop barriers are Triton and CuTe codegen (Pallas/JAX emits no "
        "thread barrier)",
    )
    def test_intra_loop_barrier_crosses_if_subgraph(self):
        @helion.kernel(autotune_effort="none")
        def store_then_load_in_branch(
            x: torch.Tensor, flag: torch.Tensor
        ) -> torch.Tensor:
            m, n = x.shape
            for tile_m in hl.tile(m):
                x[tile_m, :] = x[tile_m, :] * 2.0
                if flag[0] > 0:
                    half = hl.arange(n // 2)
                    lo = x[tile_m, half]
                    hi = x[tile_m, half + n // 2]
                    x[tile_m, half] = hi
                    x[tile_m, half + n // 2] = lo
            return x

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        flag = torch.ones(1, device=DEVICE)
        expected = x * 2.0
        expected = torch.cat([expected[:, 64:], expected[:, :64]], dim=-1)
        code, result = code_and_output(
            store_then_load_in_branch,
            (x.clone(), flag),
            block_sizes=[1],
            num_warps=4,
            num_stages=2,
        )
        if _get_backend() == "cute":
            # ``flag`` and ``x`` are separate storages in this launch (the
            # bound kernel's cache-keyed disjointness fact), so nothing writes
            # the flag and the branch is CTA-uniform: its store/reload pair
            # is ordered by a block-wide barrier inside it.
            self.assertTrue(
                any(
                    "cute.arch.sync_threads()" in ast.unparse(node.body)
                    for node in ast.walk(ast.parse(code))
                    if isinstance(node, ast.If)
                ),
                code,
            )
        else:
            self.assertIn("tl.debug_barrier()", code)
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
