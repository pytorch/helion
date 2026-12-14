"""Tile dependency analysis against the enumeration oracle
(helion._testing.tile_dependency_oracle).

Small kernels that each stress one rule of the analysis: offset, overlapping,
transposed, strided and reshaped views, clamps, floor division and remainders
of negative values, mixed radices, element sizes, diagonals, unequal blocks,
masks, gathers, loops that do not start at 0, reaching-definition kills, and
dynamic shapes.  Each case pins the precision of its relations (exact,
superset, failed) and what the oracle cannot check; every relation must
contain the truth in bytes, counts and orders must match it, regions must
contain the bytes (and equal them where called exact), and every overlapping
pair of tasks must be ordered.  The chain kernels of test_cross_loop_codegen
and the verify megakernels run the oracle in their own modules.
"""

from __future__ import annotations

import dataclasses
import random
from types import SimpleNamespace
from typing import cast
from unittest import mock

import numpy as np
import pytest
import sympy
import torch
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import PythonMod

import helion
from helion._compiler import tile_dependency as td
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCudaBuilt
from helion._testing import tile_dependency_oracle as oracle
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _kernel(fn):
    return helion.kernel(fn, static_shapes=True, autotune_effort="none")


def _dynamic(fn):
    return helion.kernel(fn, static_shapes=False, autotune_effort="none")


@_kernel
def negative_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    part = tmp[:, 64:128]
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, 64]):
        part[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


@_kernel
def positive_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    part = tmp[:, 64:128]
    out = torch.empty((rows, 64), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 64]):
        out[tr, tc] = part[tr, tc] * 2
    return out


@_kernel
def carrying_offset_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    shifted = tmp.view(-1)[32 : 32 + (rows - 1) * width].view(rows - 1, width)
    out = torch.empty((rows - 1, width), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows - 1, width]):
        out[tr, tc] = shifted[tr, tc] * 2
    return out


@_kernel
def shifted_equal_views(x: torch.Tensor) -> torch.Tensor:
    """Equal-shape views of one buffer at offsets 0 and 32 (qkv offset views)."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    low, middle = tmp[:, :64], tmp[:, 32:96]
    out = torch.empty((rows, 64), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, 64]):
        low[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 64]):
        out[tr, tc] = middle[tr, tc] * 2
    return out


@_kernel
def arena_slots(x: torch.Tensor) -> torch.Tensor:
    """A flat arena carved into slots at elements 0 and 48 that overlap."""
    (n,) = x.size()
    arena = torch.empty((2 * n,), dtype=x.dtype, device=x.device)
    first, second = arena[:n], arena[48 : 48 + n]
    out = torch.empty_like(x)
    for t in hl.tile(n):
        first[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = second[t] * 2
    return out


@_kernel
def clamp_min(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [torch.clamp(t.index, min=100)]) * 2
    return out


@_kernel
def clamp_max(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [torch.clamp(t.index, max=20)]) * 2
    return out


@_kernel
def negative_remainder(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [(t.index - 40) % n]) * 2
    return out


@_kernel
def shifted_floor_division(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = hl.load(tmp, [(t.index + 40) // 2]) * 2
    return out


@_kernel
def where_shift(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = (
            hl.load(tmp, [torch.where(t.index < 64, t.index + 64, t.index - 64)]) * 2
        )
    return out


@_kernel
def maximum_constant(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = (
            hl.load(tmp, [torch.maximum(t.index, torch.full_like(t.index, 100))]) * 2
        )
    return out


@_kernel
def elementwise_lane_sum(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((n // 2,), dtype=x.dtype, device=x.device)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n // 2, block_size=16):
        out[t] = hl.load(tmp, [t.index + hl.arange(16)]) * 2
    return out


@_kernel
def compound_remainder(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        col = (64 * (tc.id % 3)) % 96 + tc.index % 16
        out[tr, tc] = hl.load(tmp, [tr.index[:, None], col[None, :]]) * 2
    return out


@_kernel
def clipped_mixed_radix(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for ta, tb in hl.tile([4, 40], block_size=[1, 16]):
        idx = ta.id * 48 + tb.index
        hl.store(tmp, [idx], hl.load(x, [idx]) + 1)
    for t in hl.tile(n):
        out[t] = tmp[t] * 2
    return out


@_kernel
def head_split_view(x: torch.Tensor) -> torch.Tensor:
    """[T, H*D] written by column tiles, read as [T, H, D] by pairs of heads."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    heads = tmp.view(rows, 8, width // 8)
    out = torch.empty((rows, 8, width // 8), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, th in hl.tile([rows, 8], block_size=[16, 2]):
        out[tr, th, :] = heads[tr, th, :] * 2
    return out


@_kernel
def grouped_head_view(x: torch.Tensor) -> torch.Tensor:
    """[T, 12*256] written by tiles of 8 columns, read as [T, 12, 4, 64] a group
    of heads at a time: the column a producer task writes is divided by a chain
    of divisors (``n // 32``, ``n % 32 // 8``, ``n % 8``)."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    groups = tmp.view(rows, 12, 4, width // 48)
    out = torch.empty((rows, 8, 4, width // 48), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width], block_size=[1, 8]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tg in hl.tile([rows, 8], block_size=[1, 1]):
        out[tr, tg, :, :] = groups[tr, tg, :, :] * 2
    return out


@_kernel
def three_level_head_view(x: torch.Tensor) -> torch.Tensor:
    """[T, 768] written by tiles of 8 columns, read as [T, 4, 3, 2, 32] one
    (group, head, half) at a time: a chain of three divisors of the producer's
    tile (``n // 24``, ``n % 24 // 8``, ``n % 8 // 4``, ``n % 4``)."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    parts = tmp.view(rows, 4, 3, 2, width // 24)
    out = torch.empty_like(parts)
    for tr, tc in hl.tile([rows, width], block_size=[1, 8]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, ti, tj, tk in hl.tile([rows, 4, 3, 2], block_size=[1, 1, 1, 1]):
        out[tr, ti, tj, tk, :] = parts[tr, ti, tj, tk, :] * 2
    return out


@_kernel
def partial_head_groups(x: torch.Tensor) -> torch.Tensor:
    """grouped_head_view's producer over 11.5 of the 12 groups: its task count
    (368) is no multiple of the top divisor (32)."""
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    groups = tmp.view(rows, 12, 4, width // 48)
    out = torch.empty((rows, 8, 4, width // 48), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width * 23 // 24], block_size=[1, 8]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tg in hl.tile([rows, 8], block_size=[1, 1]):
        out[tr, tg, :, :] = groups[tr, tg, :, :] * 2
    return out


@_kernel
def digit_of_a_quotient(x: torch.Tensor) -> torch.Tensor:
    """A producer task's middle digit spelled ``n // 8 % 4`` (no remainder of
    the bare coordinate): outside the mixed radix's spellings, so a sound
    superset."""
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    cells = tmp.view(rows, 3, 4, 8, width // 96)
    inputs = x.view(rows, 3, 4, 8, width // 96)
    out = torch.empty((rows, 3, 4, width // 96), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, 96], block_size=[1, 1]):
        n = tc.begin
        cells[tr, n // 32, n // 8 % 4, n % 8, :] = (
            inputs[tr, n // 32, n // 8 % 4, n % 8, :] + 1
        )
    for tr, tg, th in hl.tile([rows, 3, 4], block_size=[1, 1, 1]):
        out[tr, tg, th, :] = torch.sum(cells[tr, tg, th, :, :], dim=1)
    return out


@_kernel
def diagonal_blocks(x: torch.Tensor) -> torch.Tensor:
    """One tile axis indexes two dimensions."""
    n, _ = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t, t] = x[t, t] + 1
    for tr, tc in hl.tile([n, n]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


@_kernel
def unequal_blocks(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width], block_size=[32, 32]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width], block_size=[16, 48]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


@_kernel
def wider_element_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    raw = tmp.view(torch.int8)
    out = torch.empty((rows, 2 * width), dtype=torch.int8, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 2 * width]):
        out[tr, tc] = raw[tr, tc]
    return out


@_kernel
def narrower_element_view(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    raw = tmp.view(torch.int8)[:n]
    out = torch.empty((n,), dtype=torch.int8, device=x.device)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        out[t] = raw[t]
    return out


def _upper_bytes_of_written_half(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    upper = tmp.view(torch.int8)[n // 2 : n]
    out = torch.empty((n // 2,), dtype=torch.int8, device=x.device)
    for t in hl.tile(n // 2):
        tmp[t] = x[t] + 1
    for t in hl.tile(n // 2):
        out[t] = upper[t]
    return out


upper_bytes_of_written_half = _kernel(_upper_bytes_of_written_half)


def _upper_bytes_after_another_edge(x: torch.Tensor) -> torch.Tensor:
    """As above, with an unrelated dependency that starts an implicit stage
    between the two roots (implicit stages are no barriers)."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    aux = torch.empty_like(x)
    upper = tmp.view(torch.int8)[n // 2 : n]
    out = torch.empty((n // 2,), dtype=torch.int8, device=x.device)
    for t in hl.tile(n // 2):
        tmp[t] = x[t] + 1
        aux[t] = x[t] + 2
    for t in hl.tile(n // 2):
        aux[t] = aux[t] * 2
    for t in hl.tile(n // 2):
        out[t] = upper[t]
    return out


@_kernel
def negative_slice(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr in hl.tile(rows):
        tmp[tr, :] = x[tr, :] + 1
    for tr in hl.tile(rows):
        out[tr, 0:-16] = tmp[tr, 0:-16] * 2
    return out


@_kernel
def transposed_view(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    tt = tmp.t()
    out = torch.empty((width, rows), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tc, tr in hl.tile([width, rows]):
        out[tc, tr] = tt[tc, tr] * 2
    return out


@_kernel
def two_divisors(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width], block_size=[16, 1]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 384], block_size=[16, 1]):
        c = tc.begin
        out[tr, tc.begin % width] = hl.load(
            tmp, [tr.index, ((c % 192) // 96) * 96 + c % 96]
        )
    return out


@_kernel
def strided_rows(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((rows // 2, width), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows // 2, width]):
        out[tr, tc] = hl.load(tmp, [(tr.index * 2 + 1)[:, None], tc.index[None, :]])
    return out


@_kernel
def masked_rewrite(x: torch.Tensor) -> torch.Tensor:
    """The middle root rewrites only the first 100 elements (an explicit mask)."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        tmp[t] = x[t] + 1
    for t in hl.tile(n):
        hl.store(tmp, [t], x[t] * 3, extra_mask=t.index < 100)
    for t in hl.tile(n):
        out[t] = tmp[t] * 2
    return out


def _partial_rewrite(x: torch.Tensor) -> torch.Tensor:
    """The middle root rewrites 64 columns: the last root's other columns
    still read the first root's write (a reaching definition)."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, 64]):
        tmp[tr, tc] = x[tr, tc] * 3
    for tr, tc in hl.tile([rows, width]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


partial_rewrite = _kernel(_partial_rewrite)


@_kernel
def gather_rows(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Rows picked by loaded indices (data-dependent)."""
    _, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((rows.size(0), width), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile(x.size()):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows.size(0), width]):
        picked = rows[tr]
        out[tr, tc] = hl.load(tmp, [picked[:, None], tc.index[None, :]]) * 2
    return out


@_kernel
def offset_begin(x: torch.Tensor) -> torch.Tensor:
    """A root loop and a nested loop that do not start at 0."""
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty((rows,), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width - 32], block_size=[16, 16]):
        tmp[tr, tc + 32] = x[tr, tc] + 1
    for tr, tc in hl.tile([16, 32], [rows, width], block_size=[16, 16]):
        out[tr] = tmp[tr, tc].sum(-1)
    return out


@_kernel
def split_k_partials(x: torch.Tensor) -> torch.Tensor:
    """Partials of four K splits (a nested loop from its split's begin), then
    their sum."""
    rows, width = x.size()
    partial = torch.empty((4, rows), dtype=torch.float32, device=x.device)
    out = torch.empty((rows,), dtype=torch.float32, device=x.device)
    for ts, tr in hl.tile([4, rows], block_size=[1, 16]):
        acc = hl.zeros([tr], dtype=torch.float32)
        quarter = width // 4
        for tk in hl.tile(ts.begin * quarter, (ts.begin + 1) * quarter, block_size=16):
            acc = acc + x[tr, tk].to(torch.float32).sum(-1)
        partial[ts.begin, tr] = acc
    for tr in hl.tile(rows):
        out[tr] = partial[:, tr].sum(0)
    return out


@_kernel
def wider_consumer_tiles(x: torch.Tensor) -> torch.Tensor:
    """Six producer tiles of 16 under two consumer tiles of 48 (a fan-in of
    three, no power of two)."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=48):
        out[t] = tmp[t] * 2
    return out


def _unequal_tails(x: torch.Tensor) -> torch.Tensor:
    """Tiles of 16 and 24 that both clip at a length neither divides."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=24):
        out[t] = tmp[t] * 2
    return out


@_kernel
def two_stores_one_tile(x: torch.Tensor) -> torch.Tensor:
    """A producer task stores its tile twice."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
        tmp[t] = tmp[t] * 3
    for t in hl.tile(n, block_size=16):
        out[t] = tmp[t] * 2
    return out


@_kernel
def in_place_update(x: torch.Tensor) -> torch.Tensor:
    """The consumer reads and rewrites the producer's tile (read and write
    after write), and a last root reads the rewrite."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        tmp[t] = tmp[t] * 3
    for t in hl.tile(n, block_size=32):
        out[t] = tmp[t] * 2
    return out


@_kernel
def write_after_read(x: torch.Tensor) -> torch.Tensor:
    """A root overwrites the input tiles an earlier root read."""
    (n,) = x.size()
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        out[t] = x[t] * 2
    for t in hl.tile(n, block_size=32):
        x[t] = out[t] + 1
    return out


@_kernel
def data_columns_of_keyed_rows(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Loaded column indices of each consumer's own rows: the rows still key
    the producers."""
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty((rows, cols.size(0)), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tk in hl.tile([rows, cols.size(0)], block_size=[16, 16]):
        picked = cols[tk]
        out[tr, tk] = hl.load(tmp, [tr.index[:, None], picked[None, :]]) * 2
    return out


@_kernel
def overlapping_reads(x: torch.Tensor) -> torch.Tensor:
    """Each consumer reads its tile and the tile 16 elements on."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    later = tmp[16:]
    out = torch.empty((n - 16,), dtype=x.dtype, device=x.device)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n - 16, block_size=32):
        out[t] = tmp[t] + later[t]
    return out


@_kernel
def tile_id_scalars(x: torch.Tensor) -> torch.Tensor:
    """One value per tile, stored and loaded at the tile's id."""
    (n,) = x.size()
    tmp = torch.empty((n // 128,), dtype=x.dtype, device=x.device)
    out = torch.empty((n // 128,), dtype=x.dtype, device=x.device)
    for t in hl.tile(n, block_size=128):
        tmp[t.id] = x[t].sum(-1)
    for t in hl.tile(n, block_size=128):
        out[t.id] = tmp[t.id] * 2
    return out


@_kernel
def rows_beside_a_written_half(x: torch.Tensor) -> torch.Tensor:
    """Task i writes the first 16 columns of row i; task (j, k) reads rows
    2j, 2j + 1 and columns 8k..8k+7: only k < 2 meet a write."""
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for ti in hl.tile(rows, block_size=1):
        tmp[ti, :16] = x[ti, :16] + 1
    for tj, tk in hl.tile([rows, width], block_size=[2, 8]):
        out[tj, tk] = tmp[tj, tk] * 2
    return out


@_kernel
def masked_and_shifted_indices(x: torch.Tensor) -> torch.Tensor:
    """Task t of 16 reads tmp[(16 t + 16 + i) & 255] (the next producer's
    tile, wrapping) and tmp[(16 t + i) >> 1] (half of producer t // 2's)."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        out[t] = hl.load(tmp, [(t.index + 16) & 255]) + hl.load(tmp, [t.index >> 1])
    return out


def _views_of_an_offset_input(x: torch.Tensor) -> torch.Tensor:
    """``x`` starts past its storage's start (its sizes and strides are
    specialized, its offset stays symbolic, shared by its views); task r
    reads row r of x as rows of 32, producers 2r and 2r + 1."""
    hl.specialize(x.size())
    hl.specialize(x.stride())
    (n,) = x.size()
    rows = x.view(n // 32, 32)
    out = torch.empty_like(rows)
    for t in hl.tile(n, block_size=16):
        x[t] = x[t] + 1
    for r in hl.tile(n // 32, block_size=1):
        out[r, :] = rows[r, :] * 2
    return out


@_kernel
def reversed_tiles(x: torch.Tensor) -> torch.Tensor:
    """The consumer reads the producer's tiles back to front."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        out[t] = hl.load(tmp, [n - 1 - t.index]) * 2
    return out


def _two_nested_reads(x: torch.Tensor) -> torch.Tensor:
    """One task's two nested loops read two buffers the same producers write."""
    rows, width = x.size()
    tmp1 = torch.empty_like(x)
    tmp2 = torch.empty_like(x)
    out = torch.empty((rows,), dtype=x.dtype, device=x.device)
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        tmp1[tr, tc] = x[tr, tc] + 1
        tmp2[tr, tc] = x[tr, tc] + 2
    for tr in hl.tile(rows, block_size=16):
        acc = hl.zeros([tr], dtype=torch.float32)
        for tk in hl.tile(width, block_size=16):
            acc = acc + tmp2[tr, tk].sum(-1)
        for tk in hl.tile(width, block_size=16):
            acc = acc + tmp1[tr, tk].sum(-1)
        out[tr] = acc
    return out


def _update_then_copy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two arguments a call may pass overlapping."""
    (n,) = a.size()
    out = torch.empty_like(b)
    for tile in hl.tile(n, block_size=16):
        a[tile] = a[tile] + 1
    for tile in hl.tile(n, block_size=16):
        out[tile] = b[tile]
    return out


@_kernel
def nested_windows(x: torch.Tensor) -> torch.Tensor:
    """Each consumer task's nested iterations read consecutive windows."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for g in hl.tile(n // 64, block_size=1):
        for k in hl.tile(4, block_size=1):
            base = g.begin * 64 + k.begin * 16
            out[base + hl.arange(16)] = hl.load(tmp, [base + hl.arange(16)]) * 2
    return out


@_kernel
def wrapped_index(x: torch.Tensor) -> torch.Tensor:
    """Each consumer reads its own tile through an index that 32-bit
    integers wrap by ``2**32`` (``65536 * 65536``)."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        out[t] = hl.load(tmp, [t.index * 65536 * 65536 + t.index]) * 2
    return out


@_kernel
def remainder_inside_a_quotient(x: torch.Tensor) -> torch.Tensor:
    """Consumer task t reads producer tile ``((t % 16) // 2) % 16``: the
    inner remainder is no term of the outer one's dividend."""
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        slot = ((t.id % 16) // 2) % 16
        out[t] = hl.load(tmp, [slot * 16 + hl.arange(16)]) * 2
    return out


def _reads_the_upper_half(x: torch.Tensor) -> torch.Tensor:
    """A view at a symbolic offset under dynamic shapes."""
    rows, width = x.size()
    tmp = torch.empty((rows, 2 * width), dtype=x.dtype, device=x.device)
    upper = tmp[:, width:]
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, 2 * width]):
        tmp[tr, tc] = 1.0
    for tr, tc in hl.tile([rows, width]):
        out[tr, tc] = upper[tr, tc] * x[tr, tc]
    return out


def _updates_input_in_place(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    for tr, tc in hl.tile([rows, width]):
        x[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width]):
        x[tr, tc] = x[tr, tc] * 2
    return x


def _rebinds_an_input_to_a_view(x: torch.Tensor) -> torch.Tensor:
    x = x[:, 64:]
    rows, width = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width]):
        tmp[tr, tc] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


def _stores_reshaped_pairs_of_a_run(x: torch.Tensor) -> torch.Tensor:
    """Root 0's tiles over 40 store pairs 2i, 2i + 1 of their lanes'
    indices through a reshape, which takes them off the position a tile mask
    cuts: the last tile (32 to 47 at blocks of 16) stores x[64:96], 80 to 95
    past its loop, which root 1's task over them waits for."""
    out = torch.empty_like(x)
    for t in hl.tile(40):
        run = t.begin + hl.arange(t.block_size)
        pairs = (run[:, None] * 2 + hl.arange(2)[None, :]).reshape([t.block_size * 2])
        x[pairs] = hl.zeros([t.block_size * 2], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
    return out


def _stores_reshaped_pairs_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    """``_stores_reshaped_pairs_of_a_run`` through the tile's own indices."""
    out = torch.empty_like(x)
    for t in hl.tile(40):
        pairs = (t.index[:, None] * 2 + hl.arange(2)[None, :]).reshape(
            [t.block_size * 2]
        )
        x[pairs] = hl.zeros([t.block_size * 2], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
    return out


def _stores_pairs_past_short_rows(x: torch.Tensor) -> torch.Tensor:
    """Root 0's row r stores columns 64 to 95 through its tile's pairs and,
    with the lanes past the loop's end a reshape unmasks, 96 to 127: row
    r + 1's columns 0 to 31, which root 1's task r + 1 reads."""
    out = torch.empty([x.size(0), 32], device=x.device)
    for r in hl.tile(x.size(0) - 1, block_size=1):
        for t in hl.tile(16, block_size=32):
            pairs = (t.index[:, None] * 2 + hl.arange(2)[None, :]).reshape([64])
            x[r, 64 + pairs] = hl.zeros([1, 64], dtype=x.dtype)
    for r in hl.tile(x.size(0), block_size=1):
        out[r, :] = x[r, hl.arange(32)]
    return out


def _f32(*shape: int) -> tuple[torch.Tensor]:
    return (torch.randn(shape) * 100,)


def _half(*shape: int) -> tuple[torch.Tensor]:
    return ((torch.randn(shape) * 100).half(),)


def _int16(*shape: int) -> tuple[torch.Tensor]:
    return ((torch.randn(shape) * 100).to(torch.int16),)


def _stores_beside_a_loop_that_runs_no_task(x: torch.Tensor, n: int) -> torch.Tensor:
    """Root 0's inner hl.tile(n, n) runs no task (its site has no domain; the
    evaluator has no coordinate to range over, which raised); root 1's task
    over rows waits for root 0's store of column 5."""
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        for u in hl.tile(n, n, block_size=16):
            x[t, (u.index - u.begin) // 3] = hl.zeros([t.block_size, 16], dtype=x.dtype)
        x[t, 5] = hl.zeros([t.block_size], dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        out[t, :] = x[t, :] * 2
    return out


# name: (kernel, args, precision (exact, superset, failed) relations, reasons
# the oracle may leave something unchecked).  Each row is one rule; a change
# of precision is a change of the analysis and must be deliberate.
CASES = {
    "negative_offset_view": (negative_offset_view, _f32(64, 256), (1, 0, 0), ()),
    "positive_offset_view": (positive_offset_view, _f32(64, 256), (1, 0, 0), ()),
    "carrying_offset_view": (carrying_offset_view, _f32(36, 64), (0, 0, 1), ()),
    "shifted_equal_views": (shifted_equal_views, _f32(64, 128), (1, 0, 0), ()),
    "arena_slots": (arena_slots, _f32(256), (1, 0, 0), ()),
    "clamp_min": (clamp_min, _f32(256), (1, 0, 0), ()),
    "clamp_max": (clamp_max, _f32(256), (1, 0, 0), ()),
    "negative_remainder": (negative_remainder, _f32(256), (0, 1, 0), ()),
    "shifted_floor_division": (shifted_floor_division, _f32(256), (1, 0, 0), ()),
    "where_shift": (where_shift, _f32(128), (0, 1, 0), ()),
    "maximum_constant": (maximum_constant, _f32(256), (0, 1, 0), ()),
    "elementwise_lane_sum": (elementwise_lane_sum, _f32(256), (1, 0, 0), ()),
    "compound_remainder": (compound_remainder, _f32(32, 192), (1, 0, 0), ()),
    "clipped_mixed_radix": (clipped_mixed_radix, _f32(192), (1, 0, 0), ()),
    "head_split_view": (head_split_view, _f32(64, 128), (1, 0, 0), ()),
    "grouped_head_view": (grouped_head_view, _f32(2, 3072), (1, 0, 0), ()),
    # Symbolic view strides are not provably injective: all to all.
    "grouped_head_view_dynamic": (
        _dynamic(grouped_head_view.fn),
        _f32(2, 3072),
        (0, 0, 1),
        (),
    ),
    "three_level_head_view": (three_level_head_view, _f32(2, 768), (1, 0, 0), ()),
    "partial_head_groups": (partial_head_groups, _f32(2, 3072), (1, 0, 0), ()),
    "digit_of_a_quotient": (digit_of_a_quotient, _f32(2, 768), (0, 1, 0), ()),
    "diagonal_blocks": (diagonal_blocks, _f32(64, 64), (1, 0, 0), ()),
    "unequal_blocks": (unequal_blocks, _f32(64, 128), (1, 0, 0), ()),
    "wider_element_view": (wider_element_view, _half(32, 64), (1, 0, 0), ()),
    "narrower_element_view": (narrower_element_view, _int16(256), (1, 0, 0), ()),
    "upper_bytes_of_written_half": (
        upper_bytes_of_written_half,
        _int16(256),
        (1, 0, 0),
        (),
    ),
    "negative_slice": (negative_slice, _f32(32, 64), (1, 0, 0), ()),
    "transposed_view": (transposed_view, _f32(64, 48), (1, 0, 0), ()),
    "two_divisors": (two_divisors, _f32(32, 192), (1, 0, 0), ()),
    "strided_rows": (strided_rows, _f32(64, 32), (1, 0, 0), ()),
    "masked_rewrite": (masked_rewrite, _f32(256), (1, 2, 0), ()),
    "partial_rewrite": (partial_rewrite, _f32(64, 128), (3, 0, 0), ()),
    "gather_rows": (
        gather_rows,
        (*_f32(64, 128), torch.randint(0, 64, (48,))),
        (0, 1, 0),
        (),
    ),
    "offset_begin": (offset_begin, _f32(64, 128), (0, 0, 1), ()),
    "split_k_partials": (split_k_partials, _f32(64, 128), (1, 0, 0), ()),
    "nested_windows": (nested_windows, _f32(256), (1, 0, 0), ()),
    "wrapped_index": (wrapped_index, _f32(256), (0, 0, 1), ()),
    "remainder_inside_a_quotient": (
        remainder_inside_a_quotient,
        _f32(512),
        (0, 1, 0),
        (),
    ),
    "dynamic_upper_half": (
        _dynamic(_reads_the_upper_half),
        _f32(64, 128),
        (0, 0, 1),
        (),
    ),
    "wider_consumer_tiles": (wider_consumer_tiles, _f32(96), (1, 0, 0), ()),
    "unequal_tails": (_dynamic(_unequal_tails), _f32(65), (1, 0, 0), ()),
    "two_stores_one_tile": (two_stores_one_tile, _f32(128), (2, 0, 0), ()),
    "in_place_update": (in_place_update, _f32(128), (3, 0, 0), ()),
    "write_after_read": (write_after_read, _f32(128), (2, 0, 0), ()),
    "data_columns_of_keyed_rows": (
        data_columns_of_keyed_rows,
        (*_f32(64, 128), torch.randint(0, 128, (32,))),
        (0, 1, 0),
        (),
    ),
    "overlapping_reads": (overlapping_reads, _f32(144), (2, 0, 0), ()),
    "tile_id_scalars": (tile_id_scalars, _f32(512), (1, 0, 0), ()),
    "rows_beside_a_written_half": (
        rows_beside_a_written_half,
        _f32(8, 32),
        (1, 0, 0),
        (),
    ),
    "reversed_tiles": (reversed_tiles, _f32(128), (1, 0, 0), ()),
    "masked_and_shifted_indices": (
        masked_and_shifted_indices,
        _f32(256),
        (2, 0, 0),
        (),
    ),
    "views_of_an_offset_input": (
        _dynamic(_views_of_an_offset_input),
        ((torch.randn(300) * 100)[7:263],),
        (1, 0, 0),
        (),
    ),
    "rebound_input_view": (
        _kernel(_rebinds_an_input_to_a_view),
        _f32(64, 192),
        (1, 0, 0),
        (),
    ),
    "reshaped_pairs_of_a_run": (
        _kernel(_stores_reshaped_pairs_of_a_run),
        _f32(128),
        (1, 0, 0),
        (),
    ),
    "reshaped_pairs_of_a_tile": (
        _kernel(_stores_reshaped_pairs_of_a_tile),
        _f32(128),
        (1, 0, 0),
        (),
    ),
    "beside_a_loop_that_runs_no_task": (
        _kernel(_stores_beside_a_loop_that_runs_no_task),
        (*_f32(64, 32), 5),
        (1, 0, 1),
        ("no domain for site",),
    ),
    # Lanes past a loop's end leave their dimension: no incidence.
    "pairs_past_short_rows": (
        _kernel(_stores_pairs_past_short_rows),
        _f32(4, 96),
        (0, 0, 1),
        (),
    ),
}


def _check(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    runtime_args: tuple[object, ...] | None = None,
) -> oracle.Report:
    with cuda_metadata_trace():
        return oracle.check(
            kernel,
            args,
            oracle.uniform_config(kernel, args),
            runtime_args=runtime_args,
        )


@skipUnlessCudaBuilt()
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("name", sorted(CASES))  # one case per rule (see CASES)
def test_relations_contain_the_truth(name: str) -> None:
    kernel, args, precision, unchecked = CASES[name]
    report = _check(kernel, args)
    report.assert_sound(unchecked=unchecked)
    assert report.precision == precision, (report.precision, report.failures)
    assert report.ordered > 0, report


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("length", [1, 31, 33, 65, 127])
def test_a_dynamic_relation_holds_at_every_length(length: int) -> None:
    """One dynamic-shape relation of tiles of 16 and 24 is exact at lengths
    neither divides, one tile of each included."""
    report = _check(_dynamic(_unequal_tails), _f32(length))
    report.assert_sound()
    assert report.precision == (1, 0, 0), (report.precision, report.failures)


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_an_input_updated_in_place_under_dynamic_shapes() -> None:
    """The binding compiled from a contiguous input serves an expanded view
    (the dynamic cache key leaves strides out), whose rows alias."""
    kernel = _dynamic(_updates_input_in_place)
    contiguous = torch.randn(64, 128)
    expanded = torch.randn(1, 128).expand(64, 128)
    report = _check(kernel, (contiguous,), runtime_args=(expanded,))
    report.assert_sound()
    assert report.precision == (0, 0, 3) and report.ordered == 3, report


@_kernel
def _masked_runs(x: torch.Tensor, broadcast: hl.constexpr) -> torch.Tensor:
    """Tiles of 64 over the first 100 of 128 elements through
    ``t.begin + hl.arange(t.block_size)`` (or that run broadcast to the
    tile's block): pointer indexing masks the lanes past 100 (an axis a
    running loop's block sizes takes its tile mask), so elements [100, 128)
    keep the first loop's write and the last loop reads it."""
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=64):
        tmp[t] = x[t]
    for t in hl.tile(100, block_size=64):
        if broadcast:
            run = hl.zeros([t.block_size], dtype=torch.int32) + t.begin
            run = run + hl.arange(64)
        else:
            run = t.begin + hl.arange(t.block_size)
        tmp[run] = hl.load(x, [run]) * 2
    for t in hl.tile(x.size(0), block_size=64):
        out[t] = tmp[t]
    return out


@_kernel
def _masked_group_run(x: torch.Tensor) -> torch.Tensor:
    """Root 1's task c stores row c of ``tmp`` through a broadcast group whose
    shared position its first tensor (one value a task, of shape [1, block])
    sizes: codegen masks the run's lanes past the loop's end, so the second
    row keeps the first loop's write past 36."""
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for r, c in hl.tile([2, 64], block_size=[1, 16]):
        tmp[r, c] = x[r, c]
    for t in hl.tile(100, block_size=64):
        row = hl.zeros([1, t.block_size], dtype=torch.int32) + t.begin // 64
        tmp[row, hl.arange(64)] = x[t.begin // 64, :][None, :] * 2
    for r, c in hl.tile([2, 64], block_size=[1, 16]):
        out[r, c] = tmp[r, c]
    return out


@_kernel
def _squeezed_tile_run(x: torch.Tensor) -> torch.Tensor:
    """Root 1 stores through its tile's indices unsqueezed and squeezed back
    (``tl.reshape``): still masked past 100, so ``tmp[100:128]`` keeps the
    first loop's write."""
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=16):
        tmp[t] = x[t]
    for t in hl.tile(100, block_size=64):
        tmp[t.index[:, None].squeeze(1)] = x[t] * 2
    for t in hl.tile(x.size(0), block_size=16):
        out[t] = tmp[t]
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize(
    ("kernel", "args"),
    [(_masked_group_run, _f32(2, 64)), (_squeezed_tile_run, _f32(128))],
    ids=["group", "squeezed"],
)
def test_a_masked_position_keeps_a_later_roots_edge(
    kernel: helion.Kernel, args: tuple[object, ...]
) -> None:
    report = _check(kernel, args)
    report.assert_sound()
    with cuda_metadata_trace():
        bound = kernel.bind(args)
    graph = bound.host_function.device_ir.tile_dependency_graph
    assert any(e.producer_root == 0 and e.consumer_root == 2 for e in graph.edges)


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("broadcast", (False, True))
def test_a_masked_run_covers_only_its_lanes(broadcast: bool) -> None:
    args = (*_f32(128), broadcast)
    report = _check(_masked_runs, args)
    report.assert_sound()
    assert report.ordered > 0, report
    # The run's store kills nothing: the last loop waits for the first.
    with cuda_metadata_trace():
        graph = _masked_runs.bind(args).host_function.device_ir.tile_dependency_graph
    assert any(e.producer_root == 0 and e.consumer_root == 2 for e in graph.edges)


@_kernel
def _packed_groups_after_store(x: torch.Tensor) -> torch.Tensor:
    """Task t of the second loop reads groups 4t to 4t + 3 of ``staged``
    through a packed load: its elements [64t, 64t + 64), the first loop's
    tile t (the offsets count 16-element groups, no dimension's indices)."""
    staged = torch.empty_like(x)
    out = torch.empty((x.size(0) // 16, 16), dtype=torch.float16, device=x.device)
    for tile in hl.tile(x.size(0), block_size=64):
        staged[tile] = x[tile] + 1
    for tile in hl.tile(x.size(0) // 16, block_size=4):
        lanes = hl.load_bfloat16_x16_to_float16(staged, tile.index)
        for i in hl.static_range(16):
            out[tile, i] = lanes[i]
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_packed_load_reads_groups_not_a_dimension() -> None:
    report = _check(
        _packed_groups_after_store, (torch.randn(4096, dtype=torch.bfloat16),)
    )
    report.assert_sound()


@_kernel
def _rank_shifted_columns(x: torch.Tensor) -> torch.Tensor:
    """Task (r, c) writes row tile r at columns 64 + 16 c (a constant, as a
    rank's own compiled into a peer store); task (r, c) of the second loop
    reads its own tile."""
    rows, width = x.size()
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([rows, width // 2], block_size=[16, 16]):
        tmp[tr, tc + 64] = x[tr, tc] + 1
    for tr, tc in hl.tile([rows, width], block_size=[16, 16]):
        out[tr, tc] = tmp[tr, tc] * 2
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_peer_endpoints_keep_only_rank_free_ranges() -> None:
    """On the peer graph (``peer_counter_graph``) every rank compiles its own
    constants into an index: the shifted columns may be any rank's, so a
    consumer waits for every producer of its row tile, while the row tiles,
    spanning their dimension on every rank, stay exact (and keyed)."""
    args = _f32(64, 128)
    with cuda_metadata_trace():
        bound = _rank_shifted_columns.bind(args)
        config = oracle.uniform_config(_rank_shifted_columns, args)
    host = bound.host_function
    graph = host.device_ir.tile_dependency_graph
    assert graph is not None
    hints, _runtime = oracle.instance_values(bound, args, None)
    with bound.env, host:
        roots, sites = td.instantiate_coordinate_domains(
            graph, axis_geometry=oracle._axis_geometry(bound, config)
        )
        peer = dataclasses.replace(
            graph,
            accesses=tuple(
                dataclasses.replace(access, rank_invariant=True)
                for access in graph.accesses
            ),
        )
        matrices = []
        for dependencies in (graph, peer):
            (incidence,) = (
                relation.incidence
                for relation in td.instantiate_symbolic_dependencies(
                    dependencies,
                    root_domains=roots,
                    site_domains=sites,
                    prove_nonnegative=bound.env.known_nonnegative,
                )
                if (relation.producer_root, relation.consumer_root) == (0, 1)
            )
            assert incidence is not None and incidence.keys_by_item is not None
            consumers = oracle.Points.of(incidence.items_by_key.source_domain, hints)
            producers = oracle.Points.of(incidence.items_by_key.target_domain, hints)
            matrices.append(
                oracle.relation_matrix(
                    incidence.items_by_key, consumers, producers, hints
                )
            )
    local, rank_free = matrices
    rows = (
        consumers.coordinates[consumers.axes[0]][:, None]
        == producers.coordinates[producers.axes[0]][None, :]
    )
    np.testing.assert_array_equal(rank_free, rows)
    assert (local <= rank_free).all() and local.sum() < rank_free.sum()


@skipUnlessCudaBuilt()
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("rung", [1, 2])
def test_coarser_rungs_contain_the_truth(rung: int) -> None:
    """The scheduler's ladder only adds pairs: every case's relations on a
    coarser rung are sound, counts and orders too."""
    with oracle.coarsened(rung):
        for kernel, args, _precision, unchecked in CASES.values():
            _check(kernel, args).assert_sound(unchecked=unchecked)


def _random_relation(
    rng: random.Random,
) -> tuple[td.CoordinateRelation, td.CoordinateDomain, td.CoordinateDomain]:
    """1-3 pieces from consumer (g [, nested k]) to producer (p [, nested q]):
    affine, quotient, remainder, decreasing, clipped, constant bounds; some
    strided."""
    g_axis, k_axis, p_axis, q_axis = 10, 11, 20, 21
    g, k = td.coordinate_axis_symbol(g_axis), td.coordinate_axis_symbol(k_axis)
    ng, nk, np_, nq = (rng.randint(1, 5), rng.randint(1, 4), rng.randint(2, 16), 2)
    nested_consumer, nested_producer = rng.random() < 0.75, rng.random() < 0.3
    consumer_axes = ((g_axis, ng), (k_axis, nk))[: 2 if nested_consumer else 1]
    producer_axes = ((p_axis, np_), (q_axis, nq))[: 2 if nested_producer else 1]
    kk = k if nested_consumer else sympy.Integer(0)
    pieces = []
    for _ in range(rng.randint(1, 3)):
        bounds = []
        for axis, count in consumer_axes:
            lo = rng.randint(0, count - 1)
            bounds.append(
                (axis, lo, rng.randint(lo + 1, count), 2 if rng.random() < 0.15 else 1)
            )
        a, b, c, w = (
            rng.randint(0, 4),
            rng.randint(0, 3),
            rng.randint(0, 3),
            rng.randint(1, 4),
        )
        begin, end = {
            "affine": (a * g + b * kk + c, a * g + b * kk + c + w),
            "quotient": (
                a * g + b * FloorDiv(kk + c, 2),
                a * g + b * FloorDiv(kk + c, 2) + w,
            ),
            "remainder": (
                PythonMod(a * g + kk + c, np_),
                PythonMod(a * g + kk + c, np_) + 1,
            ),
            "decreasing": (np_ - w - a * g - b * kk, np_ - a * g - b * kk),
            "clipped": (a * g + b * kk, sympy.Min(a * g + b * kk + w + c, np_)),
            "constant": (sympy.Integer(c), sympy.Integer(c + w)),
        }[
            rng.choice(
                [
                    "affine",
                    "affine",
                    "quotient",
                    "remainder",
                    "decreasing",
                    "clipped",
                    "constant",
                ]
            )
        ]
        targets = [(p_axis, begin, end, 2 if rng.random() < 0.15 else 1)]
        if nested_producer:
            targets.append((q_axis, sympy.Integer(0), sympy.Integer(nq), 1))
        pieces.append(td._CoordinateRelationPiece(tuple(bounds), tuple(targets)))
    consumer = td.CoordinateDomain(tuple(a for a, _ in consumer_axes), consumer_axes)
    producer = td.CoordinateDomain(tuple(a for a, _ in producer_axes), producer_axes)
    roots = (
        td.CoordinateDomain((g_axis,), ((g_axis, ng),)),
        td.CoordinateDomain((p_axis,), ((p_axis, np_),)),
    )
    return td.CoordinateRelation(consumer, producer, tuple(pieces)), *roots


def _targets_in_domain(relation: td.CoordinateRelation, source: oracle.Points) -> bool:
    """Every nonempty target range of each source point inside its axis."""
    env = source.symbols()
    counts = dict(relation.target_domain.axis_counts_items)
    for piece in relation.pieces:
        guard = oracle._guard(piece, source, env)
        for axis, begin, end, _step in piece.target_ranges:
            low, high = (
                np.broadcast_to(
                    np.asarray(oracle.evaluate(bound, env)), (source.count,)
                )
                for bound in (begin, end)
            )
            nonempty = guard & (high > low)
            if (low[nonempty] < 0).any() or (high[nonempty] > counts[axis]).any():
                return False
    return True


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
@pytest.mark.parametrize("seed", range(4))
def test_coarser_rungs_contain_random_relations(seed: int) -> None:
    """A relation's keys pair with its items; each rung of coarser_incidence
    contains its relation, keeps its targets in the producer domain, pairs its
    keys with its items, counts and orders them, and rung 2 is one key
    (random relations, enumerated)."""
    rng = random.Random(seed)
    checked = 0
    while checked < 200:
        relation, consumer_root, producer_root = _random_relation(rng)
        consumer = oracle.Points.of(relation.source_domain, {})
        producer = oracle.Points.of(relation.target_domain, {})
        try:
            original = oracle.relation_matrix(relation, consumer, producer, {})
        except oracle.Skip:
            continue
        if not original.any():
            continue
        checked += 1
        incidence = td.Incidence.from_fibers(relation)
        if incidence.keys_by_item is not None:
            # The relation's own keys (its converse) pair with its items.
            keys = oracle.relation_matrix(
                incidence.keys_by_item, producer, consumer, {}
            )
            assert (keys == original.T).all(), (seed, relation, incidence.keys_by_item)
        for rung in (1, 2):
            coarse = td.coarser_incidence(
                incidence,
                rung,
                consumer_root=consumer_root,
                producer_root=producer_root,
            )
            if coarse is None:
                continue
            items = oracle.relation_matrix(coarse.items_by_key, consumer, producer, {})
            assert not (original & ~items).any(), (seed, rung, relation, coarse)
            # (relation_matrix drops targets outside the producer domain.)
            assert not _targets_in_domain(relation, consumer) or _targets_in_domain(
                coarse.items_by_key, consumer
            ), (seed, rung, relation, coarse)
            assert coarse.keys_by_item is not None
            keys = oracle.relation_matrix(coarse.keys_by_item, producer, consumer, {})
            assert (keys == items.T).all(), (seed, rung, relation, coarse)
            report = oracle.Report()
            fake = cast("oracle._Oracle", SimpleNamespace(report=report, hints={}))
            oracle._Oracle.check_counts(fake, "rung", coarse, items, consumer, producer)
            assert not report.findings, report.findings
            if rung == 2:
                assert (items == items[0]).all(), (seed, relation, coarse)


@skipUnlessCudaBuilt()
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_the_oracle_finds_views_compared_in_elements() -> None:
    """Counted in elements, not bytes, an int8 view of int16 elements pairs
    consumer c with producer c: the relation misses bytes, or no relation
    orders the roots, also across an implicit stage."""
    x = torch.zeros(256, dtype=torch.int16)
    for fn, kinds in (
        (narrower_element_view.fn, {"unsound", "unordered"}),
        (_upper_bytes_of_written_half, {"unordered"}),
        (_upper_bytes_after_another_edge, {"unordered"}),
    ):
        with mock.patch.object(td, "_element_size", lambda access: 1):
            # A fresh kernel: a cached binding has the guard.
            report = _check(_kernel(fn), (x,))
        assert report.kinds() == kinds, (fn.__name__, report.findings)


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_the_oracle_finds_a_write_killed_by_a_partial_rewrite() -> None:
    """A rewrite that covered every write it overlaps would kill the first
    root's write for all of the last root's reads: a chain still links the
    roots, but not the tasks reading the columns the rewrite leaves."""
    with mock.patch.object(td, "_region_must_cover", lambda cover, target: True):
        report = _check(_kernel(_partial_rewrite), _f32(64, 128))
    assert report.kinds() == {"unordered"}, report.findings


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_the_oracle_finds_a_nested_read_without_its_wait() -> None:
    """Without the first nested loop's dependency, its read runs before the
    task's only wait (in the second loop): a chain reaches the task, but not
    the read."""
    build = td.build_tile_dependency_graph

    def without_tmp2(*args: object, **kwargs: object) -> td.TileDependencyGraph:
        graph = build(*args, **kwargs)
        kept = []
        for edge in graph.edges:
            dependencies = tuple(
                d
                for d in edge.access_dependencies
                if graph.accesses[d.consumer_access_id].tensor_name != "tmp2"
            )
            if dependencies:
                kept.append(dataclasses.replace(edge, access_dependencies=dependencies))
        return dataclasses.replace(graph, edges=tuple(kept))

    _check(_kernel(_two_nested_reads), _f32(64, 128)).assert_sound()
    with mock.patch.object(td, "build_tile_dependency_graph", without_tmp2):
        report = _check(_kernel(_two_nested_reads), _f32(64, 128))
    assert report.kinds() == {"unordered"}, report.findings


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR rejects implicit cross-loop dependencies")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_the_oracle_compares_arguments_by_their_call_storage() -> None:
    """Arguments the call passes as one tensor are one buffer (one allocation,
    of inexact layouts): ordered, and without the dependency of b's read on
    a's write, unordered."""
    build = td.build_tile_dependency_graph

    def without_edges(*args: object, **kwargs: object) -> td.TileDependencyGraph:
        return dataclasses.replace(build(*args, **kwargs), edges=())

    t = torch.randn(64)
    report = _check(_kernel(_update_then_copy), (t, t))
    report.assert_sound()
    assert report.precision == (0, 0, 1), report.failures
    with mock.patch.object(td, "build_tile_dependency_graph", without_edges):
        report = _check(_kernel(_update_then_copy), (t, t))
    assert report.kinds() == {"unordered"}, report.findings
