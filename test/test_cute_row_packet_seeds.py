"""Row seeds outside ``CuteReductionTileHeuristic``
(``heuristics/cute_row_packets.py``): rows that are no whole number of warps
of 16-byte packets, which pack several rows into a warp; the warp rows of
grids too large for one row per CTA; the packet rows of such grids that
those leave out; and the slices a kernel sweeps beside its row reduction,
which take one packet per row thread."""

from __future__ import annotations

import functools
from itertools import starmap
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics import cute_row_packets
from helion._compiler.cute.autotune.heuristics.cute import CuteReductionTileHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteSharedLoadLaneJamHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteEvictFirstRowsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteFlooredPacketRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteFlooredWarpRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteLaneSplitCtaRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteLaneSplitRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteLooplessVectorRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteMaskedTailRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteSliceSweepPacketHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteSubwarpRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    CuteWideRowReloadHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import _full_slices_meet
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    _row_is_no_run_of_packets,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    row_packet_seed_configs,
)
from helion._compiler.cute.autotune.heuristics.cute_row_packets import (
    slice_packet_entries,
)
from helion._compiler.cute.autotune.heuristics.cute_row_stream_retention import (
    CuteRowStreamRetentionHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import without_packed_register_row_twins
from helion._testing.cute_codegen import without_wide_row_reload_seed
from helion._testing.cute_dropout_rows import dropout_residual_norm
from helion._testing.cute_row_seed_kernels import batch_norm_training_flat_runs
from helion._testing.cute_row_seed_kernels import grid_first_elements_then_row_norm
from helion._testing.cute_row_seed_kernels import masked_softmax_backward_rows
from helion._testing.cute_row_seed_kernels import row_and_half_norms
from helion._testing.cute_row_seed_kernels import row_norm_then_tiled_columns
from helion._testing.cute_row_seed_kernels import rows_over_two_sums
from helion._testing.cute_row_seed_kernels import softmax_rows
from helion._testing.cute_row_seed_kernels import softmax_rows_inner_block_size_first
from helion._testing.cute_row_seed_kernels import softmax_rows_over_two_tiles
from helion._testing.registered_reduction import registered_scale_sum
import helion.language as hl
from helion.runtime.config import Config

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

ROW_HEURISTICS = (
    CuteFlooredWarpRowHeuristic,
    CuteSubwarpRowHeuristic,
    CuteMaskedTailRowHeuristic,
    CuteSliceSweepPacketHeuristic,
    CuteFlooredPacketRowHeuristic,
)


@pytest.fixture(autouse=True)
def _cpu_only() -> Iterator[None]:
    with cpu_target():
        yield


def residual_layernorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    rows, hidden = x.shape
    out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        summed = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        mean = torch.mean(summed, dim=-1, keepdim=True)
        centered = summed - mean
        var = torch.mean(centered * centered, dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + 1e-6)
        y = y * weight[None, :].to(torch.float32) + bias[None, :].to(torch.float32)
        out[tile, :] = y.to(out.dtype)
    return out


def rmsnorm_rotate(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """An RMSNorm over each ``(token, head)`` row, then a rotation that
    sweeps the row's two halves: the reduced row beside a half-row slice."""
    tokens, heads, dim = x.shape
    half = dim // 2
    out = torch.empty([tokens, heads, dim], dtype=x.dtype, device=x.device)
    for tile_t, tile_h in hl.tile([tokens, heads]):
        row = x[tile_t, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile_t, tile_h, :half].to(torch.float32) * rstd * weight[:half]
        hi = x[tile_t, tile_h, half:].to(torch.float32) * rstd * weight[half:]
        cos_lo = cos[tile_t, :half].to(torch.float32)[:, None, :]
        cos_hi = cos[tile_t, half:].to(torch.float32)[:, None, :]
        sin_lo = sin[tile_t, :half].to(torch.float32)[:, None, :]
        sin_hi = sin[tile_t, half:].to(torch.float32)[:, None, :]
        out[tile_t, tile_h, :half] = (lo * cos_lo - hi * sin_lo).to(out.dtype)
        out[tile_t, tile_h, half:] = (hi * cos_hi + lo * sin_hi).to(out.dtype)
    return out


def flag_then_rmsnorm_rotate(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    flag: torch.Tensor,
) -> torch.Tensor:
    """``rmsnorm_rotate`` after a root loop of its own over the tokens."""
    tokens, heads, dim = x.shape
    half = dim // 2
    out = torch.empty([tokens, heads, dim], dtype=x.dtype, device=x.device)
    for tile in hl.tile(tokens):
        flag[tile] = cos[tile, 0]
    for tile_t, tile_h in hl.tile([tokens, heads]):
        row = x[tile_t, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile_t, tile_h, :half].to(torch.float32) * rstd * weight[:half]
        hi = x[tile_t, tile_h, half:].to(torch.float32) * rstd * weight[half:]
        cos_lo = cos[tile_t, :half].to(torch.float32)[:, None, :]
        cos_hi = cos[tile_t, half:].to(torch.float32)[:, None, :]
        sin_lo = sin[tile_t, :half].to(torch.float32)[:, None, :]
        sin_hi = sin[tile_t, half:].to(torch.float32)[:, None, :]
        out[tile_t, tile_h, :half] = (lo * cos_lo - hi * sin_lo).to(out.dtype)
        out[tile_t, tile_h, half:] = (hi * cos_hi + lo * sin_hi).to(out.dtype)
    return out


def scaled_channel_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Each ``[channels, n]`` matrix divided by its row sums, times a
    per-channel scale: every value carries the channel slice beside the
    reduced row, and the channel slice, which nothing reduces, is a loaded
    vector's stride-1 dim."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        values = x[tile, :, :].to(torch.float32)
        normed = values / values.sum(-1, keepdim=True)
        scaled = normed * scale[:].to(torch.float32)[None, :, None]
        out[tile, :, :] = scaled.to(out.dtype)
    return out


def column_norm(x: torch.Tensor) -> torch.Tensor:
    """Each column divided by its mean: the reduced full slice walks the
    strided dim."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(1)):
        col = x[:, tile].to(torch.float32)
        out[:, tile] = (col / col.mean(0, keepdim=True)).to(out.dtype)
    return out


def row_sum_scales_computed_tail(x: torch.Tensor) -> torch.Tensor:
    """The second half of each row times the row's sum, sliced from a bound
    the kernel computes: ``n`` is a value of its graph."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        n = row.size(1) // 2
        total = row.sum(-1, keepdim=True)
        out[tile, n:] = (x[tile, n:].to(torch.float32) * total).to(out.dtype)
    return out


def row_mean_and_max(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The row's mean and max stored to vectors, beside the scaled row."""
    rows = x.size(0)
    out = torch.empty_like(x)
    mean = torch.empty([rows], dtype=torch.float32, device=x.device)
    amax = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        row_mean = row.mean(-1)
        row_max = row.amax(-1)
        mean[tile] = row_mean
        amax[tile] = row_max
        out[tile, :] = ((row - row_mean[:, None]) / row_max[:, None]).to(out.dtype)
    return out, mean, amax


def rmsnorm_in_place(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm stored over its input."""
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt((row * row).mean(-1, keepdim=True) + 1e-6)
        x[tile, :] = (row * rstd).to(x.dtype)
    return x


def rmsnorm_per_row_scale(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        inv = torch.rsqrt((row * row).mean(-1) + 1e-6)
        if scale.size(0) == x.size(0):
            weight = scale[tile]
        else:
            weight = scale[2 * tile.index]
        out[tile, :] = (row * inv[:, None] * weight[:, None]).to(out.dtype)
    return out


def rmsnorm_first_quarter(x: torch.Tensor) -> torch.Tensor:
    """The first quarter of each row, scaled by the whole row's RMS: a
    quarter-row slice swept beside the reduced row."""
    rows, dim = x.shape
    quarter = dim // 4
    out = torch.empty([rows, quarter], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile, :] = (x[tile, :quarter].to(torch.float32) * rstd).to(out.dtype)
    return out


def row_sums(x: torch.Tensor) -> torch.Tensor:
    """A row sum alone: no load or store of the row after the reduction."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def rows_scaled_by_another_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The rows of ``y`` times the sums of the rows of ``x``, a tensor of
    another width: the swept slice is a row of another tensor."""
    out = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        out[tile, :] = (y[tile, :].to(torch.float32) * total).to(out.dtype)
    return out


def row_argmax_scale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = x.shape
    out = torch.empty([rows, dim], dtype=x.dtype, device=x.device)
    idx = torch.empty([rows], dtype=torch.int64, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        idx[tile] = torch.argmax(row, dim=-1)
        out[tile, :] = (row / row.amax(-1, keepdim=True)).to(out.dtype)
    return out, idx


def matmul_beside_row_norm(
    x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A projection ``x @ w`` and a row normalization of ``z`` in one tile."""
    rows = z.size(0)
    out = torch.empty_like(z)
    proj = torch.empty([rows, w.size(1)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        proj[tile, :] = x[tile, :].to(torch.float32) @ w[:, :]
        row = z[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    return out, proj


def grid_row_norm(x: torch.Tensor) -> torch.Tensor:
    """A row reduction over ``hl.grid``: no tile axis indexes the rows."""
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        row = x[i, :].to(torch.float32)
        out[i, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    return out


def row_sums_over_a_scale_matrix(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Each row's sum times the row of ``scale``, stored across a third dim
    as wide as the reduced row: the store spans the row block and the block
    of ``scale``'s rows, and its value carries only the second."""
    rows, dim = x.shape
    out = torch.empty([rows, scale.size(1), dim], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        scaled = total * scale[tile, :].to(torch.float32)
        out[tile, :, :] = scaled[:, :, None].to(out.dtype)
    return out


def row_sums_added_over_a_scale_matrix(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``row_sums_over_a_scale_matrix`` with an atomic for its store: the
    atomic's subscript spans the row block and the block of ``scale``'s
    rows."""
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        scaled = total * scale[tile, :].to(torch.float32)
        hl.atomic_add(out, [tile, slice(None), slice(None)], scaled[:, :, None])
    return out


def row_sums_of_literal_copies(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The rows of ``y`` times the sums of 64 copies of the rows of ``x``:
    the copies carry the row beside a literal dim of ``y``'s width."""
    out = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        copies = row[:, None, :].expand(-1, 64, -1)
        out[tile, :] = (copies.sum(-1) * y[tile, :].to(torch.float32)).to(out.dtype)
    return out


def row_sums_of_outer_products(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each row of ``x`` times each element of the row of ``y``, summed over
    the row of ``x``: the products carry both rows as dims."""
    out = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        products = row[:, None, :] * y[tile, :].to(torch.float32)[:, :, None]
        out[tile, :] = products.sum(-1).to(out.dtype)
    return out


def row_sums_scale_outer_products(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """The outer product of the rows of ``a`` and ``b`` times the sum of the
    row of ``x``: the rows of ``a`` and ``b`` meet each other in the
    product, and neither meets the reduced row."""
    out = torch.empty([x.size(0), a.size(1), b.size(1)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1)
        outer = (
            a[tile, :].to(torch.float32)[:, :, None]
            * b[tile, :].to(torch.float32)[:, None, :]
        )
        out[tile, :, :] = (outer * total[:, None, None]).to(out.dtype)
    return out


def rmsnorm_heads_of_128_batches(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm over each ``(batch, head)`` row, the batch axis fixed at
    128 batches a CTA."""
    out = torch.empty_like(x)
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[128, None]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_b, tile_h, :] = (row * rstd).to(out.dtype)
    return out


def rmsnorm_heads_of_one_batch(x: torch.Tensor) -> torch.Tensor:
    """``rmsnorm_heads_of_128_batches`` with the batch axis fixed at one
    batch a CTA."""
    out = torch.empty_like(x)
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_b, tile_h, :] = (row * rstd).to(out.dtype)
    return out


def rmsnorm_four_heads_a_cta(x: torch.Tensor) -> torch.Tensor:
    """``rmsnorm_heads_of_128_batches`` with the head axis, the innermost,
    fixed at four heads a CTA instead."""
    out = torch.empty_like(x)
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[None, 4]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_b, tile_h, :] = (row * rstd).to(out.dtype)
    return out


def rmsnorm_heads_of_batches(x: torch.Tensor, batches: int) -> torch.Tensor:
    """``rmsnorm_heads_of_128_batches`` with the batches a CTA an argument."""
    out = torch.empty_like(x)
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[batches, None]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_b, tile_h, :] = (row * rstd).to(out.dtype)
    return out


def row_norm_then_four_columns_a_tile(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization, then a device loop over the columns of ``y`` in
    tiles fixed at four columns."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
        for tile_c in hl.tile(y.size(1), block_size=4):
            doubled[tile, tile_c] = y[tile, tile_c] * 2
    return out, doubled


def clock_rows(x: torch.Tensor) -> torch.Tensor:
    """Each row's clock stamps minus their maximum: the stamps come from an
    impure inline assembly, which the store reads again after the
    reduction."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        stamp = hl.inline_asm_elementwise(
            "mov.u32 $0, %clock;", "=r", [x[tile, :]], torch.int32, False, 1
        ).to(torch.float32)
        out[tile, :] = (stamp - stamp.amax(-1, keepdim=True)).to(out.dtype)
    return out


def rmsnorm_rows_of_many(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm whose row tile takes a registered block size of 128 rows
    or more."""
    out = torch.empty_like(x)
    block_size = hl.register_block_size(128, 256)
    for tile in hl.tile(x.size(0), block_size=block_size):
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt((row * row).mean(-1, keepdim=True) + 1e-6)
        out[tile, :] = (row * rstd).to(out.dtype)
    return out


def every_other_element_norm(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm over every other element of each row: the reduced row is a
    stepped slice, at stride 2 of a contiguous tensor."""
    rows, dim = x.shape
    out = torch.empty([rows, dim // 2], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        row = x[tile, ::2].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile, :] = (row * rstd).to(out.dtype)
    return out


def rmsnorm_rotate_interleaved(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """An RMSNorm over each row, then a rotation of its interleaved pairs:
    the stepped slices ``x[tile, ::2]`` and ``x[tile, 1::2]`` walk the half
    block, swept beside the contiguous reduced row."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        even = x[tile, ::2].to(torch.float32) * rstd
        odd = x[tile, 1::2].to(torch.float32) * rstd
        cos_half = cos[tile, :].to(torch.float32)
        sin_half = sin[tile, :].to(torch.float32)
        out[tile, ::2] = (even * cos_half - odd * sin_half).to(out.dtype)
        out[tile, 1::2] = (odd * cos_half + even * sin_half).to(out.dtype)
    return out


def doubled_rows(x: torch.Tensor) -> torch.Tensor:
    """Pointwise over a full-slice row, which registers a reduction loop
    that nothing reduces."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = (x[tile, :].to(torch.float32) * 2).to(out.dtype)
    return out


def row_over_half_sum(x: torch.Tensor) -> torch.Tensor:
    """Each row divided by the sum of its first half: the row comes first, so
    it holds the kernel's reduction loop, but only the half is reduced."""
    half = x.size(1) // 2
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        total = x[tile, :half].to(torch.float32).sum(-1, keepdim=True)
        out[tile, :] = (row / total).to(out.dtype)
    return out


def doubled_elements(x: torch.Tensor) -> torch.Tensor:
    """Pointwise over a vector: no full slice, so no reduction loop."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
    return out


def gathered_row_layernorm(
    in0: torch.Tensor,
    in1: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Swin's patch merging and LayerNorm as helion.inductor emits them
    (better-benchmark var_mean_6de4787c0d2d_d431181f): each row of ``4 c``
    gathers the ``c`` channels of a 2x2 patch's four pixels from two inputs
    through ``hl.arange`` index expressions over the size of ``rdim``, which
    keep the row out of a reduction loop."""
    rows, cols, width = out.shape
    c = width // 4
    for tile_y, tile_x in hl.tile([rows, cols]):
        rdim = hl.zeros([tile_x, width]).size(1)
        lane = hl.arange(rdim)
        index = (
            c * (lane // (2 * c))
            + 2 * c * tile_x.index.reshape([tile_x, 1])
            + 2 * c * cols * ((lane // c) % 2)
            + 4 * c * cols * tile_y.index.reshape([tile_y, 1, 1])
            + lane % c
        )
        row = in0[index].to(torch.float32) + in1[index].to(torch.float32)
        mean = torch.sum(row, -1) / width
        centered = row - mean.reshape([tile_y, tile_x, 1])
        var = torch.sum(centered * centered, -1) / width
        normed = centered * torch.rsqrt(var + 1e-5).reshape([tile_y, tile_x, 1])
        affine = normed * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        out[tile_y, tile_x, :] = affine.to(out.dtype)
    return out


def iota_indexed_rows(x: torch.Tensor) -> torch.Tensor:
    """Each row over its sum, read through an ``hl.arange`` that indexes the
    load itself, which keeps the row out of a reduction loop at any
    width."""
    rows, width = x.shape
    out = torch.empty_like(x)
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        vals = x[tile, hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (vals / torch.sum(vals, -1, keepdim=True)).to(out.dtype)
    return out


def pooled_row_batchnorm(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A BatchNorm over the 2 x 2 average pool of ``x`` (NCHW, 32 x 4 x 16 x
    16; DenseNet's transitions): each of the 4 channels' 32 x 64 pooled
    elements averages a window whose four elements its row gathers two
    apart, at ``2 * (a % 8) + 32 * ((a // 8) % 8) + 256 * c + 1024 * (a //
    64)`` plus 0, 1, 16 and 17."""
    for tile in hl.tile(4):
        rdim = hl.zeros([tile, 2048]).size(1)
        a = hl.arange(rdim)
        c = tile.index.reshape([tile, 1])
        base = 2 * (a % 8) + 32 * ((a // 8) % 8) + 256 * c + 1024 * (a // 64)
        window = (
            x[base].to(torch.float32)
            + x[base + 1].to(torch.float32)
            + x[base + 16].to(torch.float32)
            + x[base + 17].to(torch.float32)
        ) / 4.0
        mean = torch.sum(window, -1) / 2048.0
        d = window - mean.reshape([tile, 1])
        rstd = torch.rsqrt(torch.sum(d * d, -1) / 2048.0 + 1e-5)
        out[64 * c + 256 * (a // 64) + a % 64] = (d * rstd.reshape([tile, 1])).to(
            out.dtype
        )
    return out


def gathered_row_argmax(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The index of the largest element of each row of ``x``, read through
    ``hl.arange`` as ``gathered_row_layernorm`` reads its rows."""
    rows = out.size(0)
    width = x.size(0) // rows
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        row = x[width * tile.index.reshape([tile, 1]) + hl.arange(rdim)]
        out[tile] = torch.argmax(row, -1)
    return out


def rows_at_offsets(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row ``i`` of ``out`` is row ``i`` of the flat ``x`` over its sum,
    gathered through ``hl.arange``."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * tile.index.reshape([tile, 1])
        row = x[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def rows_at_offsets_read_twice(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``rows_at_offsets`` loading its rows of ``x`` a second time for the
    numerator: two loads read every element."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * tile.index.reshape([tile, 1])
        row = x[start + hl.arange(rdim)].to(torch.float32)
        again = x[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (again / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def rows_at_offsets_mod_two(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``rows_at_offsets`` reading row ``i % 2`` of ``x``: every other row
    of ``out`` reads the same two rows."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * (tile.index.reshape([tile, 1]) % 2)
        row = x[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def rows_at_offsets_halved(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``rows_at_offsets`` reading row ``i // 2`` of ``x``: neighbouring
    rows of ``out`` read the same row."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * (tile.index.reshape([tile, 1]) // 2)
        row = x[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def input_named_rows(input: torch.Tensor, out: torch.Tensor) -> torch.Tensor:  # noqa: A002
    """``rows_at_offsets`` with its gathered tensor named after a builtin,
    which FX renames in its graph (``input_1``)."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * tile.index.reshape([tile, 1])
        row = input[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def rows_at_shifted_digits(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Row ``i`` of ``out`` gathers ``512 * i + 2 * (a % 256) + (a + 1) //
    256`` from the flat ``x``: the offset inside the ``//`` makes lane 511 of
    row ``i`` and lane 0 of row ``i + 1`` read one element."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        lane = hl.arange(rdim)
        start = width * tile.index.reshape([tile, 1])
        row = x[start + 2 * (lane % 256) + (lane + 1) // 256].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def rows_ignoring_batch(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``rows_at_offsets`` in a root loop whose first axis is fixed at one
    block, which the gather leaves out: every batch reads the same rows."""
    batch, rows, width = out.shape
    for tile_b, tile in hl.tile([batch, rows], block_size=[1, None]):
        rdim = hl.zeros([tile, width]).size(1)
        start = width * tile.index.reshape([tile, 1])
        row = x[start + hl.arange(rdim)].to(torch.float32)
        normed = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
        out[tile_b, tile, :] = normed[None, :, :]
    return out


def gathered_rows_in_pairs(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``rows_at_offsets`` over a ``[rows, cols]`` grid whose inner axis is
    fixed at two blocks."""
    rows, cols, width = out.shape
    for tile_y, tile_x in hl.tile([rows, cols], block_size=[None, 2]):
        rdim = hl.zeros([tile_x, width]).size(1)
        start = width * (
            cols * tile_y.index.reshape([tile_y, 1, 1])
            + tile_x.index.reshape([tile_x, 1])
        )
        row = x[start + hl.arange(rdim)].to(torch.float32)
        out[tile_y, tile_x, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def embedding_row_norm(
    table: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each row of ``out`` is the table row ``ids`` names over its sum,
    gathered from the flat ``table`` through ``hl.arange`` (which keeps the
    row out of a reduction loop) at an offset the kernel loads."""
    rows, width = out.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        start = ids[tile].reshape([tile, 1]) * width
        row = table[start + hl.arange(rdim)].to(torch.float32)
        out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
    return out


def dropout_residual_layernorm(
    seed: torch.Tensor,
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A dropout of ``x``, a residual add and a LayerNorm as helion.inductor
    emits them (better-benchmark var_mean_05100ef55a7f_cfc55f11): the rows
    load as slices, and the ``hl.arange`` offsets of the ``hl.rand`` keep
    the row out of a reduction loop."""
    rows, width = residual.shape
    for tile in hl.tile(rows):
        rdim = hl.zeros([tile, width]).size(1)
        offsets = (hl.arange(rdim) + width * tile.index.reshape([tile, 1])).to(
            torch.int32
        )
        keep = (
            hl.rand([], seed=seed[()], offsets=offsets.to(torch.int64) & 0xFFFFFFFF)
            > 0.1
        )
        dropped = keep.to(torch.float32) * x[tile, :].to(torch.float32)
        row = residual[tile, :] + dropped * 1.1111111111111112
        mean = torch.sum(row, -1) / width
        centered = row - mean.reshape([tile, 1])
        var = torch.sum(centered * centered, -1) / width
        normed = centered * torch.rsqrt(var + 1e-12).reshape([tile, 1])
        out[tile, :] = (normed * weight[:] + bias[:]).to(out.dtype)
    return out


def masked_softmax_over_heads(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """A softmax over the keys of each ``(batch, head, query)`` row, plus a
    mask the heads share: three tile axes over the rows."""
    batch, heads, queries, _ = scores.shape
    out = torch.empty_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, queries]):
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + mask[tile_b, tile_q, :].to(torch.float32)[:, None, :, :]
        )
        out[tile_b, tile_h, tile_q, :] = torch.softmax(x, dim=-1).to(out.dtype)
    return out


def kept_scores_softmax(scores: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """A softmax over the scores a bool mask keeps: the row is loaded from
    a bool tensor beside the scores."""
    out = torch.empty_like(scores)
    for tile in hl.tile(scores.size(0)):
        x = torch.where(keep[tile, :], scores[tile, :], -3.0e38)
        out[tile, :] = torch.softmax(x.to(torch.float32), dim=-1).to(out.dtype)
    return out


def scores_plus_counts(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """A softmax over each row of scores plus a row of integer counts: the
    row is loaded from an integer tensor beside the scores."""
    out = torch.empty_like(scores)
    for tile in hl.tile(scores.size(0)):
        x = scores[tile, :] + counts[tile, :].to(torch.float32)
        out[tile, :] = torch.softmax(x, dim=-1)
    return out


def weighted_count_sums(counts: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The sum of each row of counts times a row of weights that every row
    shares."""
    out = torch.empty([counts.size(0)], dtype=torch.float32, device=counts.device)
    for tile in hl.tile(counts.size(0)):
        row = counts[tile, :].to(torch.float32) * weights[:].to(torch.float32)[None, :]
        out[tile] = row.sum(-1)
    return out


def row_sums_for_each_batch(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The sums of the rows of ``x``, stored for each batch of ``out`` with
    the batch axis fixed at one batch a CTA: the batches share the rows."""
    for tile_b, tile_m in hl.tile([out.size(0), out.size(1)], block_size=[1, None]):
        out[tile_b, tile_m] = x[tile_m, :].to(torch.float32).sum(-1)[None, :]
    return out


def window_row_sums(
    scores: torch.Tensor, offsets: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    """The sum of each ``(batch, head, query)`` row of a window's scores,
    plus an int64 offset row and a shift row that the batches and heads
    share."""
    batch, heads, queries, _ = scores.shape
    out = torch.empty(
        [batch, heads, queries], dtype=torch.float32, device=scores.device
    )
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, queries]):
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + offsets[tile_q, :].to(torch.float32)[None, None, :, :]
            + shift[tile_q, :].to(torch.float32)[None, None, :, :]
        )
        out[tile_b, tile_h, tile_q] = torch.sum(x, dim=-1)
    return out


def pairwise_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The L1 distance of every row of ``a`` to every row of ``b``: the
    rows of either are shared along the other's tile axis."""
    out = torch.empty([a.size(0), b.size(0)], dtype=torch.float32, device=a.device)
    for tile_i, tile_j in hl.tile([a.size(0), b.size(0)]):
        difference = (
            a[tile_i, :].to(torch.float32)[:, None, :]
            - b[tile_j, :].to(torch.float32)[None, :, :]
        )
        out[tile_i, tile_j] = torch.sum(torch.abs(difference), dim=-1)
    return out


@functools.cache
def _bound(
    fn: Callable[..., object],
    *shapes: tuple[int, ...] | int,
    dtype: torch.dtype = torch.bfloat16,
    fp32: tuple[int, ...] = (),
    fp64: tuple[int, ...] = (),
    boolean: tuple[int, ...] = (),
    int32: tuple[int, ...] = (),
    every_other: tuple[int, ...] = (),
    padded: tuple[int, ...] = (),
    pad: int = 8,
    static_shapes: bool = True,
) -> BoundKernel:
    """``fn`` bound on CPU, once a module, to ``dtype`` tensors of
    ``shapes`` (an int is passed as it is); the arguments at the positions
    ``fp32`` are float32, those at ``fp64`` float64, those at ``boolean``
    bool, those at ``int32`` int32, those at ``every_other`` are views of
    every other element of rows twice as long, and those at ``padded`` views
    of the first elements of rows ``pad`` elements longer."""

    def argument(index: int, shape: tuple[int, ...] | int) -> torch.Tensor | int:
        if isinstance(shape, int):
            return shape
        kind = dtype
        if index in fp32:
            kind = torch.float32
        elif index in fp64:
            kind = torch.float64
        elif index in boolean:
            kind = torch.bool
        elif index in int32:
            kind = torch.int32
        if index in every_other:
            return torch.empty(*shape[:-1], 2 * shape[-1], dtype=kind)[..., ::2]
        if index in padded:
            row = torch.empty(*shape[:-1], shape[-1] + pad, dtype=kind)
            return row[..., : shape[-1]]
        return torch.empty(*shape, dtype=kind)

    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="full",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    with cpu_target():
        return cpu_bind(kernel, tuple(starmap(argument, enumerate(shapes))))


def _layernorm(rows: int, hidden: int, **options: object) -> BoundKernel:
    return _bound(
        residual_layernorm,
        (rows, hidden),
        (rows, hidden),
        (hidden,),
        (hidden,),
        **options,
    )


@functools.cache
def _window_sums(
    batch: int, heads: int, pitch: int = 56, offsets: torch.dtype = torch.int64
) -> BoundKernel:
    """``window_row_sums`` on the 49 x 49 windows of ``batch * heads`` bf16
    planes padded to ``pitch`` x ``pitch`` (a row's 49 keys lie ``pitch``
    apart in memory), with 49 x 49 offsets of the dtype ``offsets`` and bf16
    shifts, whose rows lie 49 apart."""
    planes = torch.empty(batch * heads, pitch, pitch, dtype=torch.bfloat16)
    kernel = helion.kernel(
        window_row_sums, backend="cute", static_shapes=True, autotune_effort="full"
    )
    with cpu_target():
        return cpu_bind(
            kernel,
            (
                planes[:, :49, :49].view(batch, heads, 49, 49),
                torch.empty(49, 49, dtype=offsets),
                torch.empty(49, 49, dtype=torch.bfloat16),
            ),
        )


def _rotate(tokens: int, heads: int, dim: int) -> BoundKernel:
    """``rmsnorm_rotate`` on bf16 rows with an fp32 weight."""
    return _bound(
        rmsnorm_rotate,
        (tokens, heads, dim),
        (dim,),
        (tokens, dim),
        (tokens, dim),
        fp32=(1,),
    )


def _retention_twins(twins: list[Config]) -> list[Config]:
    """The carriers of the stream-retention twins ``twins``
    (``cute_row_stream_retention``), a pair per carrier: each twin without
    the policies and the packet form it adds, after checking that the first
    of a pair retains the first of the two streams and streams the second,
    and the second the other way round."""
    carriers = []
    for index, twin in enumerate(twins):
        policies = [
            policy for policy in twin.config["load_eviction_policies"] if policy
        ]
        # The streams' slots alternate.
        first, second = (
            ("l1_l2_last", "nc_l2_first")
            if index % 2 == 0
            else ("nc_l2_first", "l1_l2_last")
        )
        assert set(policies[::2]) == {first}
        assert set(policies[1::2]) == {second}
        assert twin.config["cute_wide_packet_hints"] is True
        carriers.append(
            Config.from_dict(
                {
                    key: value
                    for key, value in twin.config.items()
                    if key not in ("load_eviction_policies", "cute_wide_packet_hints")
                }
            )
        )
    return carriers


@functools.cache
def _render(bound: BoundKernel, seed: Config) -> str:
    """The code of ``seed`` as the search compiles it: normalized, which must
    keep everything the seed spells."""
    generation = bound.config_spec.create_config_generation()
    _, normalized = generation.canonicalize_flat(generation.flatten(seed))
    for key, value in seed.config.items():
        assert normalized.config[key] == value, key
    return bound.to_code(normalized)


def _lane_jams(bound: BoundKernel) -> list[Config]:
    """The two seeds of ``CuteSharedLoadLaneJamHeuristic`` for a kernel whose
    grid lanes share a load: they stand ahead of the rows in the kernel's
    seeds, as the heuristic stands ahead of the row families, and no row
    family leads with them."""
    jams = CuteSharedLoadLaneJamHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    assert len(jams) == 2
    assert all(seed.config["cute_grid_lane_jam"] is True for seed in jams)
    assert not any(seed in bound.config_spec.autotuner_lead_seeds for seed in jams)
    return jams


def _seeds(
    heuristic: type[
        CuteSubwarpRowHeuristic
        | CuteFlooredWarpRowHeuristic
        | CuteFlooredPacketRowHeuristic
        | CuteMaskedTailRowHeuristic
        | CuteSliceSweepPacketHeuristic
        | CuteLaneSplitRowHeuristic
        | CuteLooplessVectorRowHeuristic
        | CuteLaneSplitCtaRowHeuristic
    ],
    bound: BoundKernel,
) -> list[Config]:
    """The seeds of ``heuristic`` for ``bound``, each of them rendered: a
    seed the lowering refuses is a search slot spent on nothing, and the
    families emit three seeds at most, so no test checks a seed's values
    without compiling it."""
    seeds = heuristic.get_seed_configs(bound.env, bound.host_function.device_ir)
    for seed in seeds:
        _render(bound, seed)
    return seeds


def _values(seeds: list[Config], key: str) -> list[object]:
    return [seed.config[key] for seed in seeds]


def _scalar_accesses(code: str) -> int:
    """Element loads and stores of ``code`` that are not packets."""
    return len(re.findall(r"\)\.load\(\)|\)\.store\(", code))


def test_row_threads_follow_the_packet_count() -> None:
    row_threads = CuteSubwarpRowHeuristic.row_threads
    # 16 packets: one per thread.  24 and 48 packets: 8 and 16 threads of
    # three.  32-byte packets halve the count.
    assert row_threads(128, 8) == 16
    assert row_threads(192, 8) == 8
    assert row_threads(384, 8) == 16
    assert row_threads(96, 4) == 8
    assert row_threads(128, 8, 32) == 8
    assert row_threads(192, 8, 32) == 4
    # Whole warps of 16-byte packets belong to the warp rows at either
    # packet width.
    assert row_threads(256, 8) is None
    assert row_threads(768, 8) is None
    assert row_threads(256, 8, 32) is None
    # A thread walks at most 16 16-byte packets: 15 on each of 16 or 4
    # threads, not 17, 25 (8 threads) or 125 (4 threads).
    assert row_threads(1920, 8) == 16
    assert row_threads(480, 8) == 4
    assert row_threads(960, 4) == 16
    assert row_threads(2176, 8) is None
    assert row_threads(1088, 4) is None
    assert row_threads(1600, 8) is None
    assert row_threads(4000, 8) is None
    # 32-byte packets count twice: seven on 8 threads, not nine or 15.
    assert row_threads(896, 8, 32) == 8
    assert row_threads(1152, 8, 32) is None
    assert row_threads(1920, 8, 32) is None
    # No whole number of packets, or too few threads to share a row.
    assert row_threads(100, 8) is None
    assert row_threads(72, 8, 32) is None
    assert row_threads(200, 8) is None
    assert row_threads(48, 8) is None
    assert row_threads(96, 8, 32) is None


def test_non_power_of_two_row_below_the_occupancy_floor_gets_seeds() -> None:
    # 25216 rows exceed the grid budget at one row per CTA, so the search
    # floor is two rows and the one-row heuristics decline the kernel.
    bound = _layernorm(25216, 192)
    spec = bound.config_spec
    assert spec.block_sizes[0].autotuner_min == 2
    assert not CuteReductionTileHeuristic.is_eligible(
        bound.env, bound.host_function.device_ir
    )
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    # 8 threads of three 16-byte packets, then 4 threads of three 32-byte
    # packets, 8 rows per CTA.
    assert _values(seeds, "block_sizes") == [[8], [8]]
    assert _values(seeds, "num_threads") == [[8, 8], [8, 4]]
    for seed, width in zip(seeds, (8, 16), strict=True):
        config = seed.config
        assert config["reduction_loops"] == [192]
        assert (
            spec.cute_vector_widths.config_get(config["cute_vector_widths"], 1) == width
        )
        assert spec.cute_lane_layouts.config_get(config["cute_lane_layouts"], 1) == (
            "strided"
        )
        assert config["cute_reduction_reloads"] == ["register_prefetch"]
    # The kernel's seeds are these two and, behind them, their twins that
    # retain one of the two input streams in L2 (``_retention_twins``).  The
    # unrolled masked row's seed follows: a warp per row holding one 16-byte
    # packet per thread, four rows per CTA.
    assert spec.compiler_seed_configs[:2] == seeds
    *twins, unrolled = spec.compiler_seed_configs[len(seeds) :]
    assert _retention_twins(twins) == [
        seeds[0],
        seeds[0],
        seeds[1],
        seeds[1],
    ]
    assert unrolled.config["num_threads"] == [4, 32]
    assert spec.autotuner_heuristics == [
        CuteSubwarpRowHeuristic.name,
        CuteRowStreamRetentionHeuristic.name,
        "cute_unrolled_masked_rows",
    ]
    # The search takes the seeds as they are.
    pairs = spec.create_config_generation().seed_flat_config_pairs()
    assert [normalized.config["num_threads"] for _, normalized in pairs] == [
        [8, 8],
        [8, 4],
        [8, 8],
        [8, 8],
        [8, 4],
        [8, 4],
        [4, 32],
    ]
    code = _render(bound, seeds[1])
    assert "block=(4, 8, 1)" in code
    assert "VectorType.get([16]" in code
    assert _scalar_accesses(code) == 0
    # Strided lanes: a thread's three packets are a third of the row apart.
    assert "thread_idx()[0]) * 16 + cutlass.Int32(reduction_lane_1) * 64" in code


def test_32_byte_packets_need_sm100(monkeypatch: pytest.MonkeyPatch) -> None:
    bound = _layernorm(25216, 192)
    spec = bound.config_spec
    assert spec.target_device_capability == (10, 0)
    monkeypatch.setattr(spec, "target_device_capability", (9, 0))
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "num_threads") == [[8, 8]]


def test_short_power_of_two_row_gets_one_packet_per_thread() -> None:
    bound = _layernorm(2048, 128)
    device_ir = bound.host_function.device_ir
    assert CuteReductionTileHeuristic.warp_rows_seed_configs(bound.env, device_ir) == []
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "num_threads") == [[8, 16], [8, 8]]
    assert _values(seeds, "reduction_loops") == [[128], [128]]
    assert all(seed in bound.config_spec.compiler_seed_configs for seed in seeds)


def test_rows_per_cta_start_at_the_occupancy_floor() -> None:
    # The seeds ask for 8 rows per CTA; this grid's floor is 16.
    bound = _layernorm(151552, 128)
    spec = bound.config_spec
    assert spec.block_sizes[0]._fragment(spec).low == 16
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "block_sizes") == [[16], [16]]
    assert _values(seeds, "num_threads") == [[16, 16], [16, 8]]


def test_rows_per_cta_stop_at_the_axis() -> None:
    # Four heads: the innermost tile axis holds four rows at most.
    bound = _rotate(64, 4, 128)
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "block_sizes") == [[1, 4], [1, 4]]
    assert _values(seeds, "num_threads") == [[0, 4, 16, 16], [0, 4, 8, 8]]


def test_rows_per_cta_go_to_the_innermost_tile_axis() -> None:
    # The inner tile axis, block 0, takes a block size registered before the
    # loop, so it is the first block size and the batch axis the last.
    bound = _bound(softmax_rows_inner_block_size_first, (64, 8, 128))
    spec = bound.config_spec
    assert [item.block_id for item in spec.block_sizes] == [0, 1]
    assert bound.host_function.device_ir.grid_block_ids == [[1, 0]]
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "block_sizes") == [[8, 1], [8, 1]]
    assert _values(seeds, "num_threads") == [[8, 0, 16], [8, 0, 8]]
    assert "block=(16, 8, 1)" in _render(bound, seeds[0])


def test_cta_holds_a_warp_of_threads_and_no_more_than_it_launches() -> None:
    # One head: the innermost tile axis holds one row, of 16 or 8 threads,
    # which is less than a warp at either packet width.
    one_head = _rotate(4096, 1, 128)
    spec = one_head.config_spec
    assert spec.block_sizes[1]._fragment(spec).high == 1
    assert CuteSubwarpRowHeuristic.row_threads(128, 8) == 16
    assert _seeds(CuteSubwarpRowHeuristic, one_head) == []
    assert CuteSubwarpRowHeuristic.name not in spec.autotuner_heuristics
    # A row tile of 128 rows or more: 128 rows of 16 threads are twice the
    # 1024 threads a CTA launches, 128 rows of 8 threads fill it.
    many = _bound(rmsnorm_rows_of_many, (4096, 128))
    spec = many.config_spec
    assert spec.block_sizes[0]._fragment(spec).low == 128
    seeds = _seeds(CuteSubwarpRowHeuristic, many)
    assert _values(seeds, "block_sizes") == [[128]]
    assert _values(seeds, "num_threads") == [[128, 8]]
    assert "block=(8, 128, 1)" in _render(many, seeds[0])


def _one_row_only(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    rows = hl.register_block_size(1, 1)
    for tile in hl.tile(x.size(0), block_size=rows):
        out[tile] = x[tile, :].sum(-1)
    return out


def _sum_view(buffer: torch.Tensor) -> torch.Tensor:
    x = buffer.as_strided((256, 1536), (1536, 1), 5)
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1)
    return out


def _broadcast_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(256, dtype=x.dtype, device=x.device)
    for tile in hl.tile(256):
        out[tile] = x[tile, :].sum(-1)
    return out


def test_evict_first_rows_follow_the_existing_seeds() -> None:
    bound = _bound(row_sums, (256, 1536), dtype=torch.float32)
    spec = bound.config_spec
    assert spec.autotuner_heuristics[-1] == CuteEvictFirstRowsHeuristic.name
    seed = spec.compiler_seed_configs[-1]
    assert seed.config["block_sizes"] == [2]
    assert seed.config["num_threads"] == [2, 256]
    assert seed.config["reduction_loops"] == [512]
    assert seed.config["cute_vector_widths"] == [2, 1]
    assert seed.config["load_eviction_policies"] == ["first", ""]
    code = _render(bound, seed)
    assert "block=(256, 2, 1)" in code
    assert "VectorType.get([2], cutlass.Uint32.mlir_type)" in code
    assert "eviction_priority='evict_first'" in code


def test_evict_first_rows_need_one_aligned_read_per_input() -> None:
    shape = (256, 1536)
    for bound in (
        _bound(row_sums, (256, 1024), dtype=torch.float32),
        _bound(row_sums, (256, 1537), dtype=torch.float32),
        _bound(row_sums, (256, 3072), dtype=torch.bfloat16),
        _bound(row_sums, shape, padded=(0,), pad=1, dtype=torch.float32),
        _bound(_one_row_only, shape, dtype=torch.float32),
        # A singleton input can broadcast even with a nonzero row stride.
        _bound(_broadcast_sum, (1, 1536), dtype=torch.float32),
        _bound(row_sums_for_each_batch, shape, (4, 256), dtype=torch.float32),
        _bound(rmsnorm_in_place, shape, dtype=torch.float32),
    ):
        assert (
            CuteEvictFirstRowsHeuristic.name
            not in bound.config_spec.autotuner_heuristics
        )
    # The wrapper views this argument at an absolute offset. Its first
    # packet is misaligned even if the trace's stand-in starts at zero.
    odd = torch.empty(256 * 1536 + 8)[1:]
    view = cpu_bind(
        helion.kernel(_sum_view, backend="cute", static_shapes=True), (odd,)
    )
    assert CuteEvictFirstRowsHeuristic.name not in view.config_spec.autotuner_heuristics


def test_evict_first_rows_decline_misaligned_or_overlapping_inputs() -> None:
    for x in (
        torch.empty(256 * 1536 + 1)[1:].view(256, 1536),
        torch.empty(2046).unfold(0, 1536, 2),
    ):
        bound = cpu_bind(
            helion.kernel(row_sums, backend="cute", static_shapes=True), (x,)
        )
        assert (
            CuteEvictFirstRowsHeuristic.name
            not in bound.config_spec.autotuner_heuristics
        )


@pytest.mark.parametrize("width, threads", [(3072, 128), (8192, 256)])
@without_packed_register_row_twins()
def test_wide_row_reload_keeps_two_passes(width: int, threads: int) -> None:
    fn = import_example("rms_norm").rms_norm_fwd.fn
    bound = _bound(fn, (256, width), (width,))
    spec = bound.config_spec
    assert spec.autotuner_heuristics[-1] == CuteWideRowReloadHeuristic.name
    seed = spec.compiler_seed_configs[-1]
    assert seed.config["num_threads"] == [1, threads]
    assert seed.config["reduction_loops"] == [threads * 16]
    assert seed.config["load_eviction_policies"] == [
        "last",
        "l2_last",
        "l2_last",
        "",
        "",
    ]
    code = _render(bound, seed)
    if width == 3072:
        assert seed.config["cute_vector_widths"] == [16, 1]
        assert "_cute_load_l2_evict_last_32b(x.iterator" in code
        assert "_cute_load_l2_evict_last_32b(weight.iterator" in code
    else:
        assert seed.config["cute_vector_widths"] == [8, 1]
        assert seed.config["cute_store_policy"] == "streaming"
        assert "_cute_load_l2_evict_last(x.iterator" in code
        assert "_cute_load_l2_evict_last(weight.iterator" in code
        assert "_cute_store_u16x8_streaming(out.iterator" in code


@without_packed_register_row_twins()
def test_wide_row_reload_preserves_the_seed_prefix() -> None:
    fn = import_example("rms_norm").rms_norm_fwd.fn
    args = (
        torch.empty(8, 3072, dtype=torch.bfloat16),
        torch.empty(3072, dtype=torch.bfloat16),
    )
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    with cpu_target():
        with without_wide_row_reload_seed():
            prior = cpu_bind(kernel, args).config_spec
            prefix = list(prior.compiler_seed_configs)
        current = cpu_bind(kernel, args).config_spec
        assert current.compiler_seed_configs[:-1] == prefix
        assert current.autotuner_heuristics[-1] == CuteWideRowReloadHeuristic.name
        assert current.compiler_default_config == prior.compiler_default_config


def test_wide_row_reload_needs_aligned_rows_and_a_shared_vector() -> None:
    fn = import_example("rms_norm").rms_norm_fwd.fn
    for bound in (
        _bound(fn, (256, 1024), (1024,)),
        _bound(fn, (256, 4096), (4096,), padded=(0,)),
        _bound(fn, (256, 4096), (4096,), dtype=torch.float32),
        _bound(rmsnorm_per_row_scale, (3072, 3072), (3072,)),
        _bound(rmsnorm_per_row_scale, (1536, 3072), (3072,)),
        _bound(row_sums, (256, 4096)),
    ):
        assert (
            CuteWideRowReloadHeuristic.name
            not in bound.config_spec.autotuner_heuristics
        )


def _streamed_row(
    op: str,
    rows: int,
    *,
    width: int = 4096,
    capability: tuple[int, int] = (10, 7),
    offset: int = 0,
    weight_offset: int = 0,
) -> BoundKernel:
    rms = op == "rms"
    example = (
        import_example("rms_norm").rms_norm_fwd
        if rms
        else import_example("softmax").softmax
    )
    kernel = helion.kernel(
        example.fn,
        backend="cute",
        static_shapes=True,
        fast_math=not rms,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    dtype = torch.bfloat16 if rms else torch.float32
    x = torch.empty(rows * width + offset, dtype=dtype)[offset:].view(rows, width)
    args = (
        (x, torch.empty(width + weight_offset, dtype=dtype)[weight_offset:])
        if rms
        else (x,)
    )
    return cpu_bind(kernel, args, capability=capability)


@pytest.mark.parametrize(
    ("op", "width", "threads", "chunk"),
    [
        ("rms", 2048, 64, 2048),
        ("rms", 4096, 64, 2048),
        ("rms", 8192, 128, 2048),
        ("softmax", 2048, 64, 2048),
        ("softmax", 4096, 128, 4096),
        ("softmax", 8192, 128, 4096),
    ],
)
def test_sm107_streamed_row_default_keeps_the_reference_scalar(
    op: str, width: int, threads: int, chunk: int
) -> None:
    # Different heights from the measured rows, still larger than L2.
    rms = op == "rms"
    rows = (49152 if rms else 24576) * 4096 // width
    bound = _streamed_row(op, rows, width=width)
    spec = bound.config_spec
    default = spec.default_config()
    promoted = spec.compiler_default_config
    assert promoted is not None and promoted in spec.compiler_seed_configs
    for sibling in spec.compiler_seed_configs:
        if sibling is not promoted:
            assert (
                sibling.get("cute_vector_widths") is not promoted["cute_vector_widths"]
            )
    assert default.block_sizes == [1]
    assert default.config["num_threads"] == [1, threads]
    assert default.config["cute_vector_widths"] == [16 if rms else 4, 1]
    assert default.config["cute_lane_layouts"] == ["strided", "blocked"]
    assert default.config["reduction_loops"] == [chunk]
    assert default.config["cute_reduction_reloads"] == [
        "register" if rms else "register_prefetch"
    ]
    assert default.config["cute_independent_reduction"]
    assert default.config["cute_replicated_reduction"]
    if rms:
        assert default.config["cute_lane_unroll"] == (1 if width == 8192 else 2)
        assert default.config["cute_wide_packet_hints"]
        assert default.config["load_eviction_policies"] == [
            "l2_last",
            "",
            "l2_last",
            "",
            "",
        ]
    else:
        assert default.config["cute_warp_fp32_redux"]
        assert default.config["load_eviction_policies"] == ["l2_last", "", "", ""]
    reference = spec.autotune_reference_config()
    assert reference.config["cute_vector_widths"] == [1, 1]
    assert reference.config["reduction_loops"] == [4096 if width == 8192 else 1024]
    assert "_cute_load_l2_evict_last" in bound.to_code(default)


@pytest.mark.parametrize("width", [4096, 8192])
def test_sm107_streamed_row_default_stays_ahead_of_the_twins(width: int) -> None:
    """The launch-bound twins of a row's seeds stand behind every other
    seed, the promoted default among them: the seeds without the twins are
    a prefix of the seeds with them."""
    rows = 49152 * 4096 // width
    with without_packed_register_row_twins():
        plain = _streamed_row("rms", rows, width=width).config_spec
    spec = _streamed_row("rms", rows, width=width).config_spec
    old, seeds = plain.compiler_seed_configs, spec.compiler_seed_configs
    assert plain.compiler_default_config in old
    assert spec.compiler_default_config == plain.compiler_default_config
    assert len(seeds) > len(old) and seeds[: len(old)] == old


@pytest.mark.parametrize("op", ["rms", "softmax"])
@pytest.mark.parametrize("case", ["unaligned", "sm103", "small"])
def test_sm107_streamed_row_default_requires_aligned_large_rows(
    op: str, case: str
) -> None:
    bound = _streamed_row(
        op,
        32 if case == "small" else 32768,
        capability=(10, 3) if case == "sm103" else (10, 7),
        offset=int(case == "unaligned"),
    )
    assert bound.config_spec.compiler_default_config is None


@pytest.mark.parametrize("width", [2048, 4096, 8192])
def test_sm107_streamed_row_declines_misaligned_weight(width: int) -> None:
    bound = _streamed_row("rms", 49152, width=width, weight_offset=1)
    assert bound.config_spec.compiler_default_config is None


@pytest.mark.parametrize("op", ["rms", "softmax"])
def test_sm107_streamed_row_declines_an_unmeasured_width(op: str) -> None:
    bound = _streamed_row(op, 32768, width=6144)
    assert bound.config_spec.compiler_default_config is None


def test_one_row_plan_serves_the_five_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The warp rows above the floor, their twins with packets on the quarter
    # rows and the packet row: three of the five families, in the order they
    # are appended.
    shapes = [(25216, 256)]
    bound = _bound(rmsnorm_first_quarter, *shapes)
    env, device_ir = bound.env, bound.host_function.device_ir
    families = row_packet_seed_configs(env, device_ir)
    assert families == [
        (heuristic.name, heuristic.get_seed_configs(env, device_ir))
        for heuristic in ROW_HEURISTICS
    ]
    assert [len(seeds) for _, seeds in families] == [2, 0, 0, 2, 1]
    assert bound.config_spec.autotuner_heuristics[-3:] == [
        CuteFlooredWarpRowHeuristic.name,
        CuteSliceSweepPacketHeuristic.name,
        CuteFlooredPacketRowHeuristic.name,
    ]
    # The packet row's 16 threads take the quarter row four elements each.
    (packet_row,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert packet_row.config["num_threads"] == [4, 16, 16]
    assert packet_row.config["cute_vector_widths"] == [16, 4, 1]
    # A bind makes the plan twice: for the SM-count fact of the packet rows
    # (``register_facts``, on a floored grid alone) and for the five
    # families' seeds, which share one.
    plans = []
    row_plan = cute_row_packets._row_plan
    monkeypatch.setattr(
        cute_row_packets,
        "_row_plan",
        lambda env, device_ir: plans.append(row_plan(env, device_ir)) or plans[-1],
    )
    rebound = _bound.__wrapped__(rmsnorm_first_quarter, *shapes)
    assert len(plans) == 2
    assert rebound.config_spec.compiler_seed_configs == (
        bound.config_spec.compiler_seed_configs
    )


def test_rows_of_whole_warps_of_packets_keep_the_warp_rows() -> None:
    bound = _layernorm(2048, 256)
    assert _seeds(CuteSubwarpRowHeuristic, bound) == []
    assert CuteSubwarpRowHeuristic.name not in bound.config_spec.autotuner_heuristics
    # No slice is swept beside this row: the warp rows get no twin.  One row
    # per CTA is searchable, so ``CuteReductionTileHeuristic`` seeded them.
    assert _seeds(CuteSliceSweepPacketHeuristic, bound) == []
    assert _seeds(CuteFlooredWarpRowHeuristic, bound) == []
    assert CuteReductionTileHeuristic.warp_rows_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    # The seeds open no knob: the search space is the shorter row's.
    short = _layernorm(2048, 128)
    assert (
        bound.config_spec.structural_fingerprint()
        == short.config_spec.structural_fingerprint()
    )


def test_warp_rows_above_the_occupancy_floor_are_seeded() -> None:
    # As at 192 wide, 25216 rows put the search floor at two rows, so
    # ``CuteReductionTileHeuristic`` declines; its warp rows hold 2 and 4.
    bound = _layernorm(25216, 256)
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert spec.block_sizes[0]._fragment(spec).low == 2
    assert not CuteReductionTileHeuristic.is_eligible(bound.env, device_ir)
    seeds = _seeds(CuteFlooredWarpRowHeuristic, bound)
    assert seeds == CuteReductionTileHeuristic.warp_rows_seed_configs(
        bound.env, device_ir
    )
    assert _values(seeds, "block_sizes") == [[2], [4]]
    assert _values(seeds, "num_threads") == [[2, 32], [4, 32]]
    # The packet row follows them
    # (``test_packet_rows_follow_the_16_byte_warp_rows``), and behind it
    # the twins of the first two row seeds, the warp rows, that retain one
    # of the two input streams.
    assert spec.compiler_seed_configs[:2] == seeds
    assert spec.compiler_seed_configs[2:3] == _seeds(
        CuteFlooredPacketRowHeuristic, bound
    )
    assert _retention_twins(spec.compiler_seed_configs[3:]) == [
        seeds[0],
        seeds[0],
        seeds[1],
        seeds[1],
    ]
    assert spec.autotuner_heuristics == [
        CuteFlooredWarpRowHeuristic.name,
        CuteFlooredPacketRowHeuristic.name,
        CuteRowStreamRetentionHeuristic.name,
    ]


def test_floored_warp_rows_read_the_row_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One row per CTA is searchable here.  The floored family reads that
    # floor itself: another reason for ``CuteReductionTileHeuristic`` to
    # decline a row kernel, a gate it has or gains, is no floor.
    bound = _layernorm(2048, 256)
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert spec.block_sizes[0]._fragment(spec).low == 1
    monkeypatch.setattr(
        CuteReductionTileHeuristic,
        "is_eligible",
        classmethod(lambda cls, env, device_ir: False),
    )
    assert CuteReductionTileHeuristic.warp_rows_seed_configs(bound.env, device_ir)
    assert _seeds(CuteFlooredWarpRowHeuristic, bound) == []


def _row_entry(bound: BoundKernel, seed: Config, key: str) -> object:
    """The entry of the reduced row in the per-block list ``key`` of ``seed``."""
    spec = bound.config_spec
    (loop,) = spec.reduction_loops
    return getattr(spec, key).config_get(seed.config[key], loop.block_id)


def _floors(bound: BoundKernel) -> list[int]:
    spec = bound.config_spec
    return [item._fragment(spec).low for item in spec.block_sizes]


def test_packet_row_threads_follow_the_packet_count() -> None:
    row_trip = CuteFlooredPacketRowHeuristic.row_trip
    # A power of two of packets: one per thread, the row one trip.
    assert row_trip(256, 16) == (16, 256)
    assert row_trip(128, 8) == (16, 128)
    assert row_trip(1024, 16) == (64, 1024)
    # No packet tiles 49 elements: four threads in trips of a packet each.
    assert row_trip(49, 4) == (4, 16)
    assert row_trip(100, 8) == (4, 32)
    # Whole packets that are no power of two of them, fewer than four, or
    # more than two warps of them.
    assert row_trip(768, 16) is None
    assert row_trip(32, 16) is None
    assert row_trip(2048, 16) is None
    # No packet tiles the row, of one trip or of more than sixteen.
    assert row_trip(12, 8) is None
    assert row_trip(1001, 8) is None


def test_packet_rows_take_a_floor_above_the_warp_rows() -> None:
    # 65536 rows start the search at 8 rows per CTA, above the four of the
    # warp rows, and the row is whole warps of packets: no other family
    # seeds the kernel.
    bound = _layernorm(65536, 256)
    spec = bound.config_spec
    assert _floors(bound) == [8]
    assert not _has_warp_rows(bound)
    # One 32-byte packet on each of 16 threads, the row one trip, and the
    # floor's 8 rows: four warps.
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert seed.config == {
        "block_sizes": [8],
        "num_threads": [8, 16],
        "reduction_loops": [256],
        "cute_vector_widths": [16, 1],
        "cute_lane_layouts": ["strided", "blocked"],
        "cute_reduction_reloads": ["register_prefetch"],
    }
    # Behind it, its twins that retain one of the two input streams: the
    # packet row is the kernel's row plan.
    assert spec.compiler_seed_configs[:1] == [seed]
    assert _retention_twins(spec.compiler_seed_configs[1:]) == [seed, seed]
    assert spec.autotuner_heuristics == [
        CuteFlooredPacketRowHeuristic.name,
        CuteRowStreamRetentionHeuristic.name,
    ]
    # The search times it right after the promoted default.
    assert spec.autotuner_lead_seeds == [seed]
    code = _render(bound, seed)
    assert "block=(16, 8, 1)" in code
    assert "VectorType.get([16]" in code
    assert _scalar_accesses(code) == 0


def test_packet_rows_hold_every_tile_axis_at_its_floor() -> None:
    # The batch axis starts at two blocks, which the other families do not
    # hold: they keep the outer axes at one.
    bound = _bound(masked_softmax_over_heads, (64, 16, 256, 128), (64, 256, 128))
    spec = bound.config_spec
    assert _floors(bound) == [2, 1, 4]
    # 8 threads of a 32-byte packet on the 128 keys; the floors' 8 rows have
    # a thread each: two warps.  The tile axes run innermost first.
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert seed.config["block_sizes"] == [2, 1, 4]
    assert seed.config["num_threads"] == [2, 0, 4, 8]
    assert seed.config["reduction_loops"] == [128]
    assert _row_entry(bound, seed, "cute_vector_widths") == 16
    assert seed.config["loop_orders"] == [[2, 1, 0]]
    assert spec.compiler_seed_configs == [*_lane_jams(bound), seed]
    assert spec.autotuner_lead_seeds == [seed]
    code = _render(bound, seed)
    assert "block=(8, 4, 2)" in code
    assert _scalar_accesses(code) == 0
    # Three tile axes that start at two blocks would take a fourth thread
    # axis beside the row's, and a launch has three: the lowering would walk
    # the two batches of a CTA on one thread, 32 threads for the 64 spelled.
    crowded = _bound(masked_softmax_over_heads, (64, 64, 64, 128), (64, 64, 128))
    assert _floors(crowded) == [2, 2, 2]
    assert _seeds(CuteFlooredPacketRowHeuristic, crowded) == []
    assert crowded.config_spec.compiler_seed_configs == _lane_jams(crowded)


def test_packet_rows_follow_the_16_byte_warp_rows() -> None:
    bound = _layernorm(25216, 256)
    spec = bound.config_spec
    warp_rows = _seeds(CuteFlooredWarpRowHeuristic, bound)
    assert _values(warp_rows, "num_threads") == [[2, 32], [4, 32]]
    # The floor's two rows of 16 threads are one warp: two more rows fill
    # the second.
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert seed.config["block_sizes"] == [4]
    assert seed.config["num_threads"] == [4, 16]
    assert _row_entry(bound, seed, "cute_vector_widths") == 16
    # (behind the three, the retention twins of the first two row seeds:
    # ``test_warp_rows_above_the_occupancy_floor_are_seeded``)
    assert spec.compiler_seed_configs[:3] == [*warp_rows, seed]
    assert _retention_twins(spec.compiler_seed_configs[3:]) == [
        warp_rows[0],
        warp_rows[0],
        warp_rows[1],
        warp_rows[1],
    ]
    assert spec.autotuner_lead_seeds == [seed]


def test_packet_row_that_is_a_warp_row_is_not_seeded_twice() -> None:
    # The rows of ``x`` and the residual lie 264 apart: they start on 8
    # elements, a 16-byte packet, and a warp of those on each of the floor's
    # two rows is the first of the warp rows.
    bound = _layernorm(25216, 256, padded=(0, 1))
    spec = bound.config_spec
    assert _floors(bound) == [2]
    warp_rows = _seeds(CuteFlooredWarpRowHeuristic, bound)
    assert _values(warp_rows, "num_threads") == [[2, 32], [4, 32]]
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []
    # (the warp rows and their retention twins)
    assert spec.compiler_seed_configs[:2] == warp_rows
    assert _retention_twins(spec.compiler_seed_configs[2:]) == [
        warp_rows[0],
        warp_rows[0],
        warp_rows[1],
        warp_rows[1],
    ]
    assert spec.autotuner_heuristics == [
        CuteFlooredWarpRowHeuristic.name,
        CuteRowStreamRetentionHeuristic.name,
    ]
    assert spec.autotuner_lead_seeds == []
    # Beside a swept quarter row the packet row would spell the row's 32
    # threads for the slice, which the first warp row's twin with packets on
    # the slice leaves on them: one layout in two configs.
    quarter = _bound(rmsnorm_first_quarter, (25216, 256), padded=(0,))
    spec = quarter.config_spec
    warp_rows = _seeds(CuteFlooredWarpRowHeuristic, quarter)
    twins = _seeds(CuteSliceSweepPacketHeuristic, quarter)
    assert _values(twins, "num_threads") == [[2, 32, 0], [4, 32, 0]]
    assert _values(twins, "cute_vector_widths") == [[8, 2, 1], [8, 2, 1]]
    assert _seeds(CuteFlooredPacketRowHeuristic, quarter) == []
    assert spec.compiler_seed_configs == [*warp_rows, *twins]
    assert spec.autotuner_lead_seeds == []
    # Over three tile axes the packet row would be the first warp row with
    # the tile axes reversed.
    heads = _bound(
        masked_softmax_over_heads, (32, 16, 64, 256), (32, 64, 256), padded=(0,)
    )
    spec = heads.config_spec
    assert _floors(heads) == [1, 1, 2]
    warp_rows = _seeds(CuteFlooredWarpRowHeuristic, heads)
    assert _values(warp_rows, "num_threads") == [[0, 0, 2, 32], [0, 0, 4, 32]]
    assert _seeds(CuteFlooredPacketRowHeuristic, heads) == []
    assert spec.compiler_seed_configs == [*_lane_jams(heads), *warp_rows]
    assert spec.autotuner_lead_seeds == []


def test_packet_rows_need_32_byte_packets(monkeypatch: pytest.MonkeyPatch) -> None:
    # Before sm_100 a packet is 16 bytes, which no measurement covers: 32
    # threads on the 256-wide rows, two elements of the window's offsets.
    for bound in (_layernorm(25216, 256), _window_sums(128, 8)):
        assert _seeds(CuteFlooredPacketRowHeuristic, bound)
        monkeypatch.setattr(bound.config_spec, "target_device_capability", (9, 0))
        assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []


def test_packet_is_32_bytes_of_the_widest_element_on_the_row() -> None:
    # fp32 scores beside a bool mask: eight scores, not the 32 elements of
    # the mask the reduction reads.
    kept = _bound(
        kept_scores_softmax, (25216, 128), (25216, 128), fp32=(0,), boolean=(1,)
    )
    fact = kept.config_spec.reduction_kernel_fact
    assert fact is not None
    assert fact.reductions[0].input_load_itemsize == 1
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, kept)
    assert _row_entry(kept, seed, "cute_vector_widths") == 8
    assert seed.config["num_threads"] == [4, 16]
    assert "VectorType.get([8]" in _render(kept, seed)


def test_rows_no_packet_tiles_take_trips_of_four_threads() -> None:
    # 49 bf16 keys a row, stored 56 apart, beside an int64 offset row: four
    # elements to a packet (32 bytes of the offsets, and the keys' rows do
    # not start on 16 elements).  The shifts, whose rows lie 49 apart, are
    # shared by the batches and heads: they load element by element and do
    # not narrow the packet.
    bound = _window_sums(128, 8)
    spec = bound.config_spec
    assert _floors(bound) == [4, 1, 1]
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert _row_entry(bound, seed, "cute_vector_widths") == 4
    # Four threads in trips of 16 elements, the last of one element.  The
    # floors' four rows are 16 threads: the missing rows go to the heads,
    # which they divide, not to the 49 queries.
    assert seed.config["reduction_loops"] == [16]
    assert seed.config["block_sizes"] == [4, 4, 1]
    assert seed.config["num_threads"] == [4, 4, 1, 4]
    assert seed.config["loop_orders"] == [[2, 1, 0]]
    assert spec.compiler_seed_configs == [*_lane_jams(bound), seed]
    code = _render(bound, seed)
    assert "block=(4, 4, 4)" in code
    assert "VectorType.get([4]" in code


def test_packet_starts_on_the_rows_of_every_stream() -> None:
    # With bf16 offsets the widest element leaves the 49 keys 16 to a
    # packet, but their rows lie 56 apart: every row starts on 8 elements,
    # not on 16.  Two trips of four such packets.
    bound = _window_sums(128, 8, offsets=torch.bfloat16)
    assert _floors(bound) == [4, 1, 1]
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert _row_entry(bound, seed, "cute_vector_widths") == 8
    assert seed.config["reduction_loops"] == [32]
    assert seed.config["num_threads"] == [4, 4, 1, 4]
    code = _render(bound, seed)
    assert "VectorType.get([8]" in code
    assert "VectorType.get([16]" not in code
    # Contiguous keys lie 49 apart, so no packet starts on every row, where
    # the offsets alone would leave the keys four to a packet.
    contiguous = _window_sums(128, 8, pitch=49)
    assert _floors(contiguous) == [4, 1, 1]
    assert _seeds(CuteFlooredPacketRowHeuristic, contiguous) == []
    assert contiguous.config_spec.compiler_seed_configs == _lane_jams(contiguous)


def test_packet_starts_on_the_rows_of_integer_streams() -> None:
    # int32 counts load as packets of the fp32 scores' carrier, so their rows
    # hold the packet too: stored 260 apart they start on four elements,
    # where the scores alone would take eight (and the counts would load
    # element by element).  64 threads of four on each of the floor's rows.
    shapes = [(25216, 256), (25216, 256)]
    bound = _bound(
        scores_plus_counts, *shapes, fp32=(0,), int32=(1,), padded=(1,), pad=4
    )
    assert _floors(bound) == [2]
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert _row_entry(bound, seed, "cute_vector_widths") == 4
    assert seed.config["num_threads"] == [2, 64]
    code = _render(bound, seed)
    assert "VectorType.get([4]" in code
    assert _scalar_accesses(code) == 0
    # Integer rows alone are no stream to seed on: beside fp32 weights that
    # every row shares, these rows of 128 int32 would pass for 16 packets of
    # eight.
    counts = _bound(weighted_count_sums, (25216, 128), (128,), fp32=(1,), int32=(0,))
    assert _floors(counts) == [2]
    assert CuteFlooredPacketRowHeuristic.row_trip(128, 8) == (16, 128)
    assert _seeds(CuteFlooredPacketRowHeuristic, counts) == []
    assert counts.config_spec.autotuner_lead_seeds == []


def test_rows_without_a_stream_get_no_packet_rows() -> None:
    # Each operand's rows are shared along the other's tile axis: no tensor
    # has a row for every row of the grid, so nothing holds a packet to an
    # alignment (rows stored 100 apart rendered element by element under a
    # 16-element packet).  These rows of 128 bf16 would pass for eight
    # 32-byte packets.
    bound = _bound(pairwise_distances, (512, 128), (512, 128))
    assert _floors(bound) == [4, 4]
    assert CuteFlooredPacketRowHeuristic.row_trip(128, 16) == (8, 128)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []
    assert bound.config_spec.compiler_seed_configs == _lane_jams(bound)
    assert bound.config_spec.autotuner_lead_seeds == []


def layernorm_of_a_reshaped_argument(
    buffer: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """``residual_layernorm`` of rows that the wrapper views in ``buffer``,
    placed by ``buffer`` itself."""
    rows, hidden = residual.shape
    x = buffer.view(rows, hidden)
    out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        summed = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        mean = torch.mean(summed, dim=-1, keepdim=True)
        centered = summed - mean
        var = torch.mean(centered * centered, dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + 1e-6)
        y = y * weight[None, :].to(torch.float32) + bias[None, :].to(torch.float32)
        out[tile, :] = y.to(out.dtype)
    return out


def layernorm_of_an_absolute_view(
    buffer: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """``residual_layernorm`` of rows that the wrapper views in ``buffer``
    at a storage offset of its own choosing."""
    rows, hidden = residual.shape
    x = buffer.as_strided((rows, hidden), (hidden, 1), 1)
    out = torch.empty([rows, hidden], dtype=x.dtype, device=x.device)
    for tile in hl.tile(rows):
        summed = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        mean = torch.mean(summed, dim=-1, keepdim=True)
        centered = summed - mean
        var = torch.mean(centered * centered, dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + 1e-6)
        y = y * weight[None, :].to(torch.float32) + bias[None, :].to(torch.float32)
        out[tile, :] = y.to(out.dtype)
    return out


def rows_of_a_view_scaled_by_another_sum(
    x: torch.Tensor, buffer: torch.Tensor
) -> torch.Tensor:
    """``rows_scaled_by_another_sum`` with the swept rows viewed by the
    wrapper in ``buffer`` at a storage offset of its own choosing."""
    y = buffer.as_strided((x.size(0), 64), (64, 1), 1)
    out = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        out[tile, :] = (y[tile, :].to(torch.float32) * total).to(out.dtype)
    return out


def rows_of_a_view_indexed_by_an_arange(
    x: torch.Tensor, buffer: torch.Tensor
) -> torch.Tensor:
    """``rows_of_a_view_scaled_by_another_sum`` with the swept rows indexed
    by an ``hl.arange`` of their extent instead of a slice."""
    y = buffer.as_strided((x.size(0), 64), (64, 1), 1)
    out = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        index = hl.arange(64)
        out[tile, :] = (y[tile, index].to(torch.float32) * total).to(out.dtype)
    return out


def rows_flagged_into_a_view(
    x: torch.Tensor, y: torch.Tensor, buffer: torch.Tensor
) -> torch.Tensor:
    """``rows_scaled_by_another_sum`` that stores the sign of each scaled
    element, as a bool, into rows that the wrapper views in ``buffer`` at a
    storage offset of its own choosing."""
    flags = buffer.as_strided((x.size(0), 64), (64, 1), 1)
    for tile in hl.tile(x.size(0)):
        total = x[tile, :].to(torch.float32).sum(-1, keepdim=True)
        flags[tile, :] = (y[tile, :].to(torch.float32) * total) > 0
    return flags


def test_slices_of_a_wrapper_view_get_no_packet_rows() -> None:
    # Keep the packet row seed off wrapper views of arguments, both on
    # the row itself and on a slice swept beside it. The same rows in
    # arguments of their own are seeded.
    name = CuteFlooredPacketRowHeuristic.name

    def bind(fn: Callable[..., object], *args: torch.Tensor) -> BoundKernel:
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="full",
            ignore_warnings=[
                helion.exc.FastMathUnused,
                helion.exc.TensorOperationInWrapper,
            ],
        )
        return cpu_bind(kernel, args)

    rows, hidden = 25216, 256
    operands = [
        torch.empty(rows, hidden, dtype=torch.bfloat16),
        torch.empty(hidden, dtype=torch.bfloat16),
        torch.empty(hidden, dtype=torch.bfloat16),
    ]
    # The rows reshaped from an argument that starts its storage, where the
    # proof is right, and the reviewers' case: 30 bytes into its storage and
    # 2 more for the view, read as 32 bytes in and 2 bytes into a packet.
    whole = torch.empty(rows * hidden, dtype=torch.bfloat16)
    odd = torch.empty(rows * hidden + 16, dtype=torch.bfloat16)[15:]
    assert odd.as_strided((rows, hidden), (hidden, 1), 1).data_ptr() % 32 == 2
    # 6 bytes into its storage and 2 more for the view of the swept rows:
    # read as 8 bytes in, the slice's packet, and 2 bytes into one.
    swept = torch.empty(65536 * 64 + 4, dtype=torch.bfloat16)[3:]
    wide = torch.empty(65536, 256, dtype=torch.bfloat16)
    for bound, floors in (
        (bind(layernorm_of_a_reshaped_argument, whole, *operands), [2]),
        (bind(layernorm_of_an_absolute_view, odd, *operands), [2]),
        (bind(rows_of_a_view_scaled_by_another_sum, wide, swept), [8]),
        # The same rows through an index that is no slice,
        (bind(rows_of_a_view_indexed_by_an_arange, wide, swept), [8]),
        # and a store of a dtype that loads no packet and stores bytes as
        # one: 3 bytes into its storage and 1 more for the view.
        (
            bind(
                rows_flagged_into_a_view,
                wide,
                torch.empty(65536, 64, dtype=torch.bfloat16),
                torch.empty(65536 * 64 + 4, dtype=torch.bool)[3:],
            ),
            [8],
        ),
    ):
        assert _floors(bound) == floors
        assert name not in bound.config_spec.autotuner_heuristics
        assert bound.config_spec.autotuner_lead_seeds == []
    assert name in _layernorm(rows, hidden).config_spec.autotuner_heuristics
    scaled = _bound(rows_scaled_by_another_sum, (65536, 256), (65536, 64))
    assert name in scaled.config_spec.autotuner_heuristics


def test_tile_axis_fixed_at_one_block_is_an_axis_of_the_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One batch a CTA: the batch axis is no block size of the config.  Rows
    # that its batches share are no stream.
    shared = _bound(row_sums_for_each_batch, (65536, 256), (4, 65536), fp32=(1,))
    spec = shared.config_spec
    assert spec.cute_tile_fixed_block_sizes == {0: 1}
    assert [item.block_id for item in spec.block_sizes] == [1]
    assert _floors(shared) == [8]
    assert _seeds(CuteFlooredPacketRowHeuristic, shared) == []
    assert CuteFlooredPacketRowHeuristic.name not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []
    # The rows of ``x`` here are a stream, one for every batch and head.
    bound = _bound(rmsnorm_heads_of_one_batch, (4, 65536, 256))
    spec = bound.config_spec
    assert spec.cute_tile_fixed_block_sizes == {0: 1}
    assert _floors(bound) == [8]
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, bound)
    assert seed.config["block_sizes"] == [8]
    assert seed.config["num_threads"] == [8, 16]
    assert spec.autotuner_lead_seeds == [seed]
    # The grid is the 8192 CTAs of the heads for each of the 4 batches:
    # eight for each of 4096 SMs, and no more.
    monkeypatch.setattr("helion.runtime.get_num_sm", lambda device: 4096)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == [seed]
    monkeypatch.setattr("helion.runtime.get_num_sm", lambda device: 4097)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []


def test_slice_without_a_packet_gets_no_packet_rows() -> None:
    # The 64-wide rows of ``y`` are swept beside the 256-wide row: four
    # elements on each of its 16 threads.
    shapes = [(65536, 256), (65536, 64)]
    packets = _bound(rows_scaled_by_another_sum, *shapes)
    (seed,) = _seeds(CuteFlooredPacketRowHeuristic, packets)
    assert seed.config["num_threads"] == [8, 16, 16]
    assert seed.config["cute_vector_widths"] == [16, 4, 1]
    # As fp64 they load no packets: no seed.
    scalar = _bound(rows_scaled_by_another_sum, *shapes, fp64=(1,))
    assert _floors(scalar) == [8]
    assert _seeds(CuteFlooredPacketRowHeuristic, scalar) == []
    assert scalar.config_spec.compiler_seed_configs == []


def test_floor_that_does_not_divide_its_axis_gets_no_packet_rows() -> None:
    # With 16 heads the 49 queries start at two blocks: a CTA of two would
    # mask every load.
    bound = _window_sums(128, 16)
    assert _floors(bound) == [4, 1, 2]
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []
    assert bound.config_spec.compiler_seed_configs == _lane_jams(bound)
    # Nor do the rows a CTA is missing go to an axis they do not divide:
    # 25218 rows in blocks of four.
    bound = _layernorm(25218, 256)
    assert _floors(bound) == [2]
    assert _has_warp_rows(bound)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []


def test_packet_rows_need_a_floored_grid_of_small_ctas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One row per CTA is searchable: ``CuteReductionTileHeuristic`` seeds
    # the rows.
    assert _seeds(CuteFlooredPacketRowHeuristic, _layernorm(2048, 256)) == []
    # A row the subwarp rows seed keeps theirs: the eight 32-byte packets
    # of 128 elements would be the second of them again.
    subwarp = _layernorm(25216, 128)
    assert _floors(subwarp) == [2]
    assert CuteFlooredPacketRowHeuristic.row_trip(128, 16) == (8, 128)
    assert _values(_seeds(CuteSubwarpRowHeuristic, subwarp), "num_threads") == [
        [8, 16],
        [8, 8],
    ]
    assert _seeds(CuteFlooredPacketRowHeuristic, subwarp) == []
    assert subwarp.config_spec.autotuner_lead_seeds == []
    # A floor of 16 rows of 16 threads is eight warps.
    wide = _layernorm(151552, 256)
    assert _floors(wide) == [16]
    assert _seeds(CuteFlooredPacketRowHeuristic, wide) == []
    assert wide.config_spec.compiler_seed_configs == []
    # 6304 CTAs are fewer than eight for each of 1024 SMs.
    bound = _layernorm(25216, 256)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound)
    monkeypatch.setattr("helion.runtime.get_num_sm", lambda device: 1024)
    assert _seeds(CuteFlooredPacketRowHeuristic, bound) == []


@pytest.mark.parametrize(
    "order", [(1024, 148), (148, 1024)], ids=["more-sms-first", "fewer-first"]
)
def test_a_device_of_fewer_sms_binds_again_and_gets_the_packet_row(
    order: tuple[int, int],
) -> None:
    # 6304 CTAs are eight for each of 148 SMs and not for each of 1024.  The
    # binding is keyed on the count with or without the seed, so in either
    # order the second device binds for itself.
    kernel = helion.kernel(
        residual_layernorm,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    args = (
        torch.empty(25216, 256, dtype=torch.bfloat16),
        torch.empty(25216, 256, dtype=torch.bfloat16),
        torch.empty(256, dtype=torch.bfloat16),
        torch.empty(256, dtype=torch.bfloat16),
    )
    name = CuteFlooredPacketRowHeuristic.name
    bounds = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them
        # on that device's SM count (a CPU tensor's key has none).
        with cpu_render_target(fake_device_sm_count=num_sm, num_sm=num_sm):
            bounds[num_sm] = kernel.bind(args)
    assert name not in bounds[1024].config_spec.autotuner_heuristics
    assert name in bounds[148].config_spec.autotuner_heuristics
    for bound in bounds.values():
        assert "device_num_sm" in bound.env.compiler_fact_specialization_facts


def test_packet_rows_key_on_the_count_by_their_other_gates() -> None:
    # The key goes with every gate but the count's: a floored grid whose
    # packet row no count seeds (a row the subwarp rows seed, a floor of
    # eight warps) is not keyed, nor is a grid without a floor.
    for bound, keyed in (
        (_layernorm(25216, 256), True),
        (_layernorm(25216, 128), False),
        (_layernorm(151552, 256), False),
        (_layernorm(2048, 256), False),
    ):
        facts = CuteFlooredPacketRowHeuristic.register_facts(
            bound.env, bound.host_function.device_ir
        )
        assert facts == (frozenset({"device_num_sm"}) if keyed else frozenset())


def test_warp_rows_get_a_twin_with_packets_on_the_swept_slices() -> None:
    # Block ids: 0 tokens, 1 heads, 2 the 256-wide row, 3 its 128-wide halves.
    bound = _rotate(64, 4, 256)
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert slice_packet_entries(bound.env, device_ir, 2, 32) == ({3: 32}, {3: 4})
    warp_rows = CuteReductionTileHeuristic.warp_rows_seed_configs(bound.env, device_ir)
    twins = _seeds(CuteSliceSweepPacketHeuristic, bound)
    assert _values(twins, "block_sizes") == [[1, 2], [1, 4]]
    for seed, twin in zip(warp_rows, twins, strict=True):
        assert seed.config["num_threads"] == twin.config["num_threads"]
        widths = twin.config["cute_vector_widths"]
        assert spec.cute_vector_widths.config_get(widths, 2) == 8
        assert spec.cute_vector_widths.config_get(widths, 3) == 4
    # Appended after every older seed, whose list is unchanged.
    seeds = spec.compiler_seed_configs
    assert seeds[-2:] == twins
    assert all(seed in seeds[:-2] for seed in warp_rows)
    assert spec.autotuner_heuristics[-1] == CuteSliceSweepPacketHeuristic.name
    # The warp-rows seed sweeps the halves as scalars; its twin as packets on
    # the same 32 threads a row.
    scalar = _render(bound, warp_rows[0])
    packets = _render(bound, twins[0])
    assert "block=(32, 2, 1)" in scalar
    assert "block=(32, 2, 1)" in packets
    assert _scalar_accesses(scalar) > 0
    assert _scalar_accesses(packets) == 0
    assert "VectorType.get([4]" in packets


def test_slice_share_is_one_vector_within_the_packet() -> None:
    # Block 3: the 96-wide halves of a 192-wide bf16 row, beside which the
    # fp32 weight is sliced, so a 16-byte packet is four elements.
    bound = _rotate(64, 4, 192)
    device_ir = bound.host_function.device_ir

    def entries(threads: int, packet_bytes: int = 16) -> object:
        return slice_packet_entries(bound.env, device_ir, 2, threads, packet_bytes)

    assert entries(24) == ({3: 24}, {3: 4})
    # Three elements a thread are no vector; 40 threads do not divide the
    # slice; one element a thread is no packet.
    assert entries(32) is None
    assert entries(40) is None
    assert entries(96) is None
    # Eight elements a thread are 32 bytes of the weight.
    assert entries(12) is None
    assert entries(12, 32) == ({3: 12}, {3: 8})
    # The row's 8 and 4 threads leave the halves 12 and 24 elements a
    # thread: no packet, so no seed.
    assert CuteSubwarpRowHeuristic.row_threads(192, 8) == 8
    assert _seeds(CuteSubwarpRowHeuristic, bound) == []


def test_warp_rows_without_slice_packets_get_no_twin() -> None:
    # 256-wide halves on 32 row threads are 8 elements a thread: one 16-byte
    # packet of the bf16 row, but 32 bytes of the fp32 weight sliced beside
    # it.
    bound = _rotate(64, 4, 512)
    device_ir = bound.host_function.device_ir
    assert CuteReductionTileHeuristic.warp_rows_seed_configs(bound.env, device_ir)
    assert slice_packet_entries(bound.env, device_ir, 2, 32) is None
    assert _seeds(CuteSliceSweepPacketHeuristic, bound) == []
    assert (
        CuteSliceSweepPacketHeuristic.name not in bound.config_spec.autotuner_heuristics
    )


def test_subwarp_rows_carry_the_slice_packets() -> None:
    bound = _rotate(64, 8, 128)
    spec = bound.config_spec
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "block_sizes") == [[1, 8], [1, 8]]
    assert _values(seeds, "num_threads") == [[0, 8, 16, 16], [0, 8, 8, 8]]
    for seed, (row, half) in zip(seeds, ((8, 4), (16, 8)), strict=True):
        widths = seed.config["cute_vector_widths"]
        assert spec.cute_vector_widths.config_get(widths, 2) == row
        assert spec.cute_vector_widths.config_get(widths, 3) == half
    assert _seeds(CuteSliceSweepPacketHeuristic, bound) == []
    code = _render(bound, seeds[1])
    assert "block=(8, 8, 1)" in code
    assert _scalar_accesses(code) == 0
    # Left to the backend, the halves take more threads than the row's 8 and
    # an axis of their own, where they run scalar.
    threads = list(seeds[1].config["num_threads"])
    threads[spec.num_threads.block_id_to_index(3)] = 0
    own_axis = bound.to_code(
        Config.from_dict(seeds[1].config | {"num_threads": threads})
    )
    assert _scalar_accesses(own_axis) > 0
    # The seeds open no knob: the search space is the wider row's.
    wide = _rotate(64, 4, 256)
    assert spec.structural_fingerprint() == wide.config_spec.structural_fingerprint()


def test_full_slices_meet_as_the_lowering_reads_them() -> None:
    # ``x[tile, :, :]`` holds the channel slice beside the reduced row, so
    # the two need the cross product of their coordinates and thread axes
    # of their own.
    bound = _bound(scaled_channel_rows, (64, 64, 256), (64,))
    spec = bound.config_spec
    fact = spec.reduction_kernel_fact
    assert fact is not None
    (row,) = {descriptor.block_id for descriptor in fact.reductions}
    (channels,) = spec.reduction_block_ids - {row}
    assert spec.cute_static_reduction_extents == {channels: 64, row: 256}
    assert _full_slices_meet(bound.env, bound.host_function.device_ir)
    for heuristic in ROW_HEURISTICS:
        assert _seeds(heuristic, bound) == []
    # The half rows of the rotation, block 3, meet the row, block 2, in no
    # value and no access: they are swept beside it, on its thread axis.
    rotate = _rotate(64, 4, 256)
    assert rotate.config_spec.cute_static_reduction_extents == {2: 256, 3: 128}
    assert not _full_slices_meet(rotate.env, rotate.host_function.device_ir)


def test_tile_axis_fixed_at_one_block_keeps_the_seeds() -> None:
    # One batch a CTA adds no threads: the CTA is the seeds' 8 rows of 8 and
    # of 4 threads.
    bound = _bound(rmsnorm_heads_of_one_batch, (256, 16, 192))
    spec = bound.config_spec
    assert spec.cute_tile_fixed_block_sizes == {0: 1}
    assert [item.block_id for item in spec.block_sizes] == [1]
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "block_sizes") == [[8], [8]]
    assert _values(seeds, "num_threads") == [[8, 8], [8, 4]]
    assert "block=(8, 8, 1)" in _render(bound, seeds[0])
    assert "block=(4, 8, 1)" in _render(bound, seeds[1])


def test_a_thread_walks_at_most_sixteen_packets() -> None:
    # 1920 elements are 15 packets on each of 16 threads.  As 32-byte
    # packets they would be 15 on each of 8 threads, 480 bytes a thread: no
    # seed at that width.
    bound = _layernorm(2048, 1920)
    spec = bound.config_spec
    seeds = _seeds(CuteSubwarpRowHeuristic, bound)
    assert _values(seeds, "num_threads") == [[8, 16]]
    widths = seeds[0].config["cute_vector_widths"]
    assert spec.cute_vector_widths.config_get(widths, 1) == 8
    code = _render(bound, seeds[0])
    assert "block=(16, 8, 1)" in code
    assert code.count("for reduction_lane_1 in range(15)") == 3
    # The row is loaded once and its packets stay in registers for the two
    # later sweeps.
    assert code.count("cute.arch.load(x.iterator") == 1
    assert "_fuse_cache_0[" in code
    # 1600 elements would be 25 packets on each of 8 threads, 4000 elements
    # 125 on each of 4: no seed, at either packet width.
    for hidden in (1600, 4000):
        wide = _layernorm(2048, hidden)
        assert _seeds(CuteSubwarpRowHeuristic, wide) == []
        assert CuteSubwarpRowHeuristic.name not in wide.config_spec.autotuner_heuristics


def test_rows_no_packet_tiles_take_trips_of_packets() -> None:
    # 196 bf16 elements are 24.5 16-byte packets and 49 8-byte ones: no
    # power-of-two thread count tiles them, so the subwarp rows decline.
    # The row takes 8-byte packets on 16 threads, a trip of 64 elements,
    # three trips plus one packet; 8 rows per CTA.
    bound = _layernorm(2048, 196)
    spec = bound.config_spec
    assert _seeds(CuteSubwarpRowHeuristic, bound) == []
    (seed,) = _seeds(CuteMaskedTailRowHeuristic, bound)
    assert CuteMaskedTailRowHeuristic.name in spec.autotuner_heuristics
    values = seed.config
    assert values["block_sizes"] == [8]
    assert values["num_threads"] == [8, 16]
    assert values["reduction_loops"] == [64]
    assert spec.cute_vector_widths.config_get(values["cute_vector_widths"], 1) == 4
    code = _render(bound, seed)
    assert "block=(16, 8, 1)" in code
    # Over two tile axes the rows' axis also leads the CTA order: a second
    # seed, the first with the reversed loop order.
    over_tiles = _bound(softmax_rows_over_two_tiles, (32, 64, 196))
    first, reversed_order = _seeds(CuteMaskedTailRowHeuristic, over_tiles)
    assert first.config["block_sizes"] == [1, 8]
    assert "loop_orders" not in first.config
    assert reversed_order.config == {**first.config, "loop_orders": [[1, 0]]}


def _softmax_backward(rows: int, keys: int) -> BoundKernel:
    """``masked_softmax_backward_rows`` over [4, 2, rows] rows of ``keys``,
    bound on CPU."""
    bf16, fp32, flag = torch.bfloat16, torch.float32, torch.bool
    args = tuple(
        torch.empty(shape, dtype=dtype)
        for shape, dtype in (
            ((4, 2, rows, keys), bf16),
            ((4, 2, rows, keys), flag),
            ((4, 2, rows, keys), bf16),
            ((4, 2, rows), fp32),
            ((4, 2, rows), fp32),
            ((4, rows, keys), flag),
            ((4, 2, rows, keys), bf16),
        )
    )
    kernel = helion.kernel(
        masked_softmax_backward_rows,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    with cpu_target():
        return cpu_bind(kernel, args)


def test_lane_split_rows_take_rows_of_threads() -> None:
    # A softmax backward's rows of 128 keys: no reduction loop, so no other
    # row family seeds them.  8 rows of the innermost tile axis per CTA, with
    # 16 threads of 2-element packets on the row (4 trips of 32) and with 8
    # threads of 8-element packets (2 trips of 64).
    bound = _softmax_backward(128, 128)
    spec = bound.config_spec
    assert not spec.reduction_loops
    for heuristic in ROW_HEURISTICS:
        assert _seeds(heuristic, bound) == []
    seeds = _seeds(CuteLaneSplitRowHeuristic, bound)
    assert CuteLaneSplitRowHeuristic.name in spec.autotuner_heuristics
    (row,) = spec.reduction_block_ids
    assert _values(seeds, "block_sizes") == [[1, 1, 8], [1, 1, 8]]
    assert [
        spec.num_threads.config_get(seed.config["num_threads"], row) for seed in seeds
    ] == [16, 8]
    assert [
        spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], row)
        for seed in seeds
    ] == [2, 8]
    # Rows of 512 keys take both layouts (16 packets of 2 per thread at
    # most); rows of 4096 would give each thread 128 or 64 packets, past the
    # subwarp rows' MAX_THREAD_PACKETS, and take none.
    assert len(_seeds(CuteLaneSplitRowHeuristic, _softmax_backward(16, 512))) == 2
    assert _seeds(CuteLaneSplitRowHeuristic, _softmax_backward(16, 4096)) == []
    # A row that a reduction loop rolls is the row plan's: rows of 96 keys
    # (whose kernel has the loop) and the LayerNorm's.
    rolled = _softmax_backward(128, 96)
    assert rolled.config_spec.reduction_loops
    assert _seeds(CuteLaneSplitRowHeuristic, rolled) == []
    assert _seeds(CuteLaneSplitRowHeuristic, _layernorm(2048, 196)) == []


def test_lone_lane_split_rows_past_a_warp_take_one_row_per_cta() -> None:
    # The BatchNorm helion.inductor emits through a flat index of its row of
    # 512 bf16 elements holds 64 threads of 8-element packets or 128 of
    # 4-element ones: one row per CTA in registers, with the bounds the
    # launch proves dropped, after every older family.
    bound = _bound(
        batch_norm_training_flat_runs,
        (262144,),
        *[(512,)] * 6,
        (262144,),
        fp32=(1, 2, 3, 4, 5, 6),
    )
    spec = bound.config_spec
    assert spec.cute_proven_bounds_enabled
    seeds = _seeds(CuteLaneSplitCtaRowHeuristic, bound)
    assert spec.compiler_seed_configs[-2:] == seeds
    assert CuteLaneSplitCtaRowHeuristic.name in spec.autotuner_heuristics
    assert _values(seeds, "block_sizes") == [[1], [1]]
    assert _values(seeds, "num_threads") == [[1, 64], [1, 128]]
    assert _values(seeds, "cute_vector_widths") == [[8, 1], [4, 1]]
    assert _values(seeds, "cute_reduction_reloads") == [
        ["register_prefetch"],
        ["register_prefetch"],
    ]
    assert _values(seeds, "cute_proven_bounds") == [True, True]


@pytest.mark.parametrize("width", [512, 2000])
def test_a_lone_row_read_as_slices_takes_neither_knob_nor_seeds(width: int) -> None:
    # A dropout, residual add and LayerNorm whose loads read the row as
    # slices (``x[row, :]``): no flat index for the launch to prove, so no
    # knob and no one-row-per-CTA seed, at 512 elements (whole warps of
    # 4-element packets) as at 2000.
    bound = _bound(dropout_residual_norm, (19, width), (19, width), 123, fp32=(1,))
    assert not bound.config_spec.cute_proven_bounds_enabled
    assert _seeds(CuteLaneSplitCtaRowHeuristic, bound) == []
    assert (
        CuteLaneSplitCtaRowHeuristic.name not in bound.config_spec.autotuner_heuristics
    )


def _rows_as_slices(x: torch.Tensor) -> torch.Tensor:
    """The rows of 512 elements of ``x`` read as slices, as helion.inductor
    reads a row it names by ``hl.zeros`` (no reduction loop rolls it), and
    summed with their lane numbers."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        rdim = hl.zeros([row, 512]).size(1)
        values = x[row, :].to(torch.float32) + hl.arange(rdim).to(torch.float32)
        out[row] = values.sum(-1)
    return out


def _rows_gathered(flat: torch.Tensor, rows: int) -> torch.Tensor:
    """The rows of 512 elements of ``flat`` read through a flat index, as
    helion.inductor reads a row it gathers, and summed."""
    out = torch.empty([rows], dtype=torch.float32, device=flat.device)
    for row in hl.tile(rows):
        rdim = hl.zeros([row, 512]).size(1)
        index = 512 * row.index.reshape([row, 1]) + hl.arange(rdim)  # pyrefly: ignore
        out[row] = flat[index].to(torch.float32).sum(-1)
    return out


def test_only_a_gathered_lone_row_takes_the_knob_and_the_one_row_seeds() -> None:
    # The same rows of 512 fp32 elements: read as slices, the kernel keeps
    # its search space and its seeds; gathered through a flat index, it
    # takes the knob and the one-row-per-CTA seeds at 16- and 8-byte
    # packets (128 and 256 threads), each with the bounds the launch proves.
    sliced = _bound(_rows_as_slices, (4096, 512), fp32=(0,))
    assert not sliced.config_spec.cute_proven_bounds_enabled
    assert _seeds(CuteLaneSplitCtaRowHeuristic, sliced) == []
    gathered = _bound(_rows_gathered, (4096 * 512,), 4096, fp32=(0,))
    assert gathered.config_spec.cute_proven_bounds_enabled
    seeds = _seeds(CuteLaneSplitCtaRowHeuristic, gathered)
    assert gathered.config_spec.compiler_seed_configs[-2:] == seeds
    assert _values(seeds, "num_threads") == [[1, 128], [1, 256]]
    assert _values(seeds, "cute_vector_widths") == [[4, 1], [2, 1]]
    assert _values(seeds, "cute_proven_bounds") == [True, True]


def test_rows_over_several_tile_axes_keep_proven_bounds_closed() -> None:
    # A softmax backward's rows of 512 keys over three tile axes are no lone
    # row: no seed, and the knob stays closed.
    bound = _softmax_backward(16, 512)
    assert _seeds(CuteLaneSplitCtaRowHeuristic, bound) == []
    assert not bound.config_spec.cute_proven_bounds_enabled


def _gathered_row_beside_a_vector(x: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    """A lone row of 512 elements gathered from ``flat`` through a flat
    index, added to each row's element of ``x``."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        rdim = hl.zeros([row, 512]).size(1)
        index = 512 * row.index.reshape([row, 1]) + hl.arange(rdim)  # pyrefly: ignore
        out[row] = x[row] + flat[index].sum(-1)
    return out


def test_the_lone_row_knob_reads_no_tensor_size() -> None:
    # A lone gathered row beside a vector of 511 or 512 rows: the knob and
    # the search space follow the structure alone, the same at both sizes.
    specs = [
        _bound(
            _gathered_row_beside_a_vector, (length,), (length * 512,), fp32=(0, 1)
        ).config_spec
        for length in (511, 512)
    ]
    assert [spec.cute_proven_bounds_enabled for spec in specs] == [True, True]
    assert specs[0].structural_fingerprint() == specs[1].structural_fingerprint()


def test_a_gathered_lone_row_takes_the_knob_at_every_width() -> None:
    # Rows read through an ``hl.arange`` that indexes their load, which keeps
    # them out of a reduction loop at any width.  At 1024 bf16 elements the
    # load's last dim is 1024; at 768 and 2000 it is the symbol of the
    # reduction block padded to a power of two.  The row is gathered at all
    # three widths, so the knob opens and the search space is the same; the
    # seeds plant where the row takes whole warps of packets: 128 and 256
    # threads at 1024, 96 and 192 at 768, none at 2000 (250 or 500).
    bounds = [_bound(iota_indexed_rows, (4096, width)) for width in (1024, 768, 2000)]
    specs = [bound.config_spec for bound in bounds]
    assert [spec.cute_proven_bounds_enabled for spec in specs] == [True] * 3
    assert len({spec.structural_fingerprint() for spec in specs}) == 1
    seeds = [_seeds(CuteLaneSplitCtaRowHeuristic, bound) for bound in bounds]
    assert [_values(row_seeds, "num_threads") for row_seeds in seeds] == [
        [[1, 128], [1, 256]],
        [[1, 96], [1, 192]],
        [],
    ]
    assert _values(seeds[1], "cute_vector_widths") == [[8, 1], [4, 1]]
    # The padded row's one row per CTA lowers: 96 and 192 threads.
    for seed, threads in zip(seeds[1], (96, 192), strict=True):
        assert f"block=({threads}, 1, 1)" in _render(bounds[1], seed)


def test_a_lone_row_bound_with_dynamic_shapes_keeps_proven_bounds_closed() -> None:
    # The BatchNorm above bound with dynamic shapes: the bounds the launch
    # proves are a fact of one exact binding, so neither the knob nor the
    # one-row-per-CTA seeds.
    bound = _bound(
        batch_norm_training_flat_runs,
        (262144,),
        *[(512,)] * 6,
        (262144,),
        fp32=(1, 2, 3, 4, 5, 6),
        static_shapes=False,
    )
    assert not bound.config_spec.cute_proven_bounds_enabled
    assert _seeds(CuteLaneSplitCtaRowHeuristic, bound) == []


def test_rows_a_packet_tiles_take_no_trips() -> None:
    # 192 elements are 24 packets on 8 threads: the subwarp rows'.  49 are
    # no whole packets at any width, 4000 are 16 trips of 128 and more.
    # 1600 are 8 threads of 25 packets, past the subwarp rows' cap: no
    # subwarp seed, and no masked-tail one either.
    for hidden, subwarp in ((192, True), (49, False), (4000, False), (1600, False)):
        bound = _layernorm(2048, hidden)
        assert bool(_seeds(CuteSubwarpRowHeuristic, bound)) == subwarp, hidden
        assert _seeds(CuteMaskedTailRowHeuristic, bound) == [], hidden


# Row kernels beyond the residual LayerNorm and the rotated RMSNorm, one case
# per structure and family: every seed a family emits for them is rendered
# (``_seeds``).  The values are the fired families' seed counts.
@pytest.mark.parametrize(
    ("kernel", "shapes", "options", "expected"),
    [
        pytest.param(
            softmax_rows, [(2048, 192)], {}, {"subwarp": 2}, id="two reductions"
        ),
        pytest.param(
            softmax_rows,
            [(25216, 256)],
            {},
            {"floored": 2},
            id="two reductions, floored grid",
        ),
        pytest.param(
            row_mean_and_max,
            [(2048, 384)],
            {},
            {"subwarp": 2},
            id="reductions stored to vectors",
        ),
        pytest.param(
            rmsnorm_in_place, [(2048, 128)], {}, {"subwarp": 2}, id="in-place rows"
        ),
        pytest.param(
            rmsnorm_first_quarter,
            [(25216, 256)],
            {},
            {"floored": 2, "twins": 2},
            id="quarter-row slice, floored grid",
        ),
        pytest.param(
            rmsnorm_first_quarter,
            [(2048, 128)],
            {"dtype": torch.float16},
            {"subwarp": 2},
            id="quarter-row slice, fp16",
        ),
        pytest.param(
            row_sums,
            [(2048, 96)],
            {"dtype": torch.float32},
            {"subwarp": 2},
            id="row sum alone, fp32",
        ),
        pytest.param(
            rows_scaled_by_another_sum,
            [(2048, 192), (2048, 64)],
            {},
            {"subwarp": 2},
            id="rows of another tensor swept",
        ),
    ],
)
def test_seeds_render_on_other_row_kernels(
    kernel: Callable[..., object],
    shapes: list[tuple[int, ...]],
    options: dict[str, object],
    expected: dict[str, int],
) -> None:
    bound = _bound(kernel, *shapes, **options)
    fact = bound.config_spec.reduction_kernel_fact
    assert fact is not None
    assert len({descriptor.block_id for descriptor in fact.reductions}) == 1
    fired = {
        label: len(_seeds(heuristic, bound))
        for label, heuristic in (
            ("floored", CuteFlooredWarpRowHeuristic),
            ("subwarp", CuteSubwarpRowHeuristic),
            ("masked tail", CuteMaskedTailRowHeuristic),
            ("twins", CuteSliceSweepPacketHeuristic),
        )
    }
    assert {label: count for label, count in fired.items() if count} == expected


def test_row_accesses_are_read_without_the_other_gates() -> None:
    # Called on its own, in any order with the plan's other gates.  A slice
    # from a bound the kernel computes is read as the graph spells it, a
    # node (taking its extent raises a TypeError), so it declines every
    # block.
    computed = _bound(row_sum_scales_computed_tail, (2048, 128))
    for block_id in computed.config_spec.reduction_block_ids:
        assert _row_is_no_run_of_packets(
            computed.env, computed.host_function.device_ir, block_id
        )
    # A row walked along a strided dim; a contiguous row.
    column = _bound(column_norm, (192, 192))
    assert _row_is_no_run_of_packets(column.env, column.host_function.device_ir, 1)
    rows = _layernorm(2048, 192)
    assert not _row_is_no_run_of_packets(rows.env, rows.host_function.device_ir, 1)
    # A row that is a stepped slice of a contiguous tensor.
    stepped = _bound(every_other_element_norm, (2048, 384))
    assert _row_is_no_run_of_packets(stepped.env, stepped.host_function.device_ir, 1)


def test_stepped_slices_of_the_half_block_leave_the_row_its_packets() -> None:
    # Block 1 is the contiguous 256-wide row and block 2 its interleaved
    # halves, ``x[tile, ::2]`` and ``x[tile, 1::2]``, which no load or store
    # of the row walks: the warp rows keep their twins.
    bound = _bound(rmsnorm_rotate_interleaved, (2048, 256), (2048, 128), (2048, 128))
    spec = bound.config_spec
    device_ir = bound.host_function.device_ir
    assert spec.cute_static_reduction_extents == {1: 256, 2: 128}
    assert not _row_is_no_run_of_packets(bound.env, device_ir, 1)
    assert _row_is_no_run_of_packets(bound.env, device_ir, 2)
    twins = _seeds(CuteSliceSweepPacketHeuristic, bound)
    assert _values(twins, "num_threads") == [[2, 32, 0], [4, 32, 0]]
    assert _values(twins, "cute_vector_widths") == [[8, 4, 1], [8, 4, 1]]
    assert all(seed in spec.compiler_seed_configs for seed in twins)
    # The row and the contiguous half rows of cos and sin load as packets;
    # the interleaved elements of x and out stay scalar.
    code = _render(bound, twins[0])
    assert "VectorType.get([8]" in code
    assert code.count("VectorType.get([4]") == 2
    assert _scalar_accesses(code) == 4


def test_slice_of_a_dtype_without_packets_gets_no_seed_at_either_width() -> None:
    # The 16-wide rows of ``y`` are swept beside the 128-wide bf16 row.  As
    # bf16 they are one 4-byte vector on each of the 8 threads of the
    # 32-byte seed (16 threads would leave them one element each).
    packets = _bound(rows_scaled_by_another_sum, (2048, 128), (2048, 16))
    device_ir = packets.host_function.device_ir
    assert slice_packet_entries(packets.env, device_ir, 1, 16) is None
    assert slice_packet_entries(packets.env, device_ir, 1, 8, 32) == ({2: 8}, {2: 2})
    seeds = _seeds(CuteSubwarpRowHeuristic, packets)
    assert _values(seeds, "num_threads") == [[8, 8, 8]]
    assert _values(seeds, "cute_vector_widths") == [[16, 2, 1]]
    # As fp64 they load no packets: no entry at 16 or at 32 bytes, where
    # the width of "no vector" times two would pass for one, and no seed.
    scalar = _bound(rows_scaled_by_another_sum, (2048, 128), (2048, 16), fp64=(1,))
    device_ir = scalar.host_function.device_ir
    assert scalar.config_spec.cute_static_reduction_extents == {1: 128, 2: 16}
    for threads, packet_bytes in ((16, 16), (8, 32), (4, 32)):
        assert (
            slice_packet_entries(scalar.env, device_ir, 1, threads, packet_bytes)
            is None
        )
    assert _seeds(CuteSubwarpRowHeuristic, scalar) == []
    assert CuteSubwarpRowHeuristic.name not in scalar.config_spec.autotuner_heuristics


# One kernel per gate of ``_row_plan``, each a row that would get seeds if
# its gate were dropped, and one that the plan takes and every family
# declines (``_outer_tile_axis_above_its_floor``).  A case binds its kernel
# and checks the facts that make it the case it names.


def _reduced_blocks(bound: BoundKernel) -> set[int]:
    fact = bound.config_spec.reduction_kernel_fact
    assert fact is not None
    return {descriptor.block_id for descriptor in fact.reductions}


def _loop_blocks(bound: BoundKernel) -> list[int]:
    return [loop.block_id for loop in bound.config_spec.reduction_loops]


def _row_floor(bound: BoundKernel) -> int:
    spec = bound.config_spec
    return spec.block_sizes[len(spec.block_sizes) - 1]._fragment(spec).low


def _has_warp_rows(bound: BoundKernel) -> bool:
    """Whether ``CuteReductionTileHeuristic`` has warp rows for the kernel,
    which two of the families would read past their own gate."""
    return bool(
        CuteReductionTileHeuristic.warp_rows_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    )


def _second_root_loop() -> BoundKernel:
    # An hl.grid loop of its own before the row loop.  It has no block size,
    # so ``CuteReductionTileHeuristic`` seeds the rows; the families need
    # one root grid.
    bound = _bound(grid_first_elements_then_row_norm, (2048, 192), (2048,), fp32=(1,))
    assert bound.host_function.device_ir.grid_block_ids == [[0], [1]]
    assert CuteReductionTileHeuristic.is_eligible(
        bound.env, bound.host_function.device_ir
    )
    return bound


def _second_root_loop_with_a_block_size() -> BoundKernel:
    bound = _bound(
        flag_then_rmsnorm_rotate,
        (64, 4, 256),
        (256,),
        (64, 256),
        (64, 256),
        (64,),
        fp32=(1,),
    )
    assert len(bound.host_function.device_ir.grid_block_ids) == 2
    return bound


def _tile_loop_nested_in_the_row_loop() -> BoundKernel:
    # Block 2 tiles the columns of ``y`` in a device loop: the seeds would
    # put their rows per CTA on it.
    bound = _bound(row_norm_then_tiled_columns, (2048, 192), (2048, 64))
    assert bound.host_function.device_ir.grid_block_ids == [[0]]
    assert [item.block_id for item in bound.config_spec.block_sizes] == [0, 2]
    return bound


def _registered_block_size_that_no_loop_tiles() -> BoundKernel:
    # The rows are an ``hl.grid`` axis, block 1; the kernel's one block size
    # is the knob it divides by.
    bound = _bound(registered_scale_sum, (2048, 192))
    assert bound.host_function.device_ir.grid_block_ids == [[1]]
    assert [item.block_id for item in bound.config_spec.block_sizes] == [0]
    return bound


def _matmul_beside_the_row() -> BoundKernel:
    bound = _bound(matmul_beside_row_norm, (2048, 64), (64, 32), (2048, 192), fp32=(1,))
    assert bound.config_spec.matmul_facts
    assert len(bound.config_spec.reduction_loops) == 1
    return bound


def _no_tile_axis() -> BoundKernel:
    bound = _bound(grid_row_norm, (2048, 128))
    assert not bound.config_spec.block_sizes
    return bound


def _loop_that_nothing_reduces() -> BoundKernel:
    bound = _bound(doubled_rows, (2048, 128))
    assert len(bound.config_spec.reduction_loops) == 1
    return bound


def _loop_on_a_row_beside_the_reduced_one() -> BoundKernel:
    bound = _bound(row_over_half_sum, (2048, 128))
    assert _loop_blocks(bound) == [1]
    assert _reduced_blocks(bound) == {2}
    assert bound.config_spec.cute_static_reduction_extents == {1: 128, 2: 64}
    return bound


def _two_reduced_blocks(bound: BoundKernel) -> BoundKernel:
    # The loop's row, block 1, is reduced, and so is block 2: the row's
    # first half, or the 64-wide rows of ``y``.
    assert _reduced_blocks(bound) == {1, 2}
    assert _loop_blocks(bound) == [1]
    return bound


def _half_row_reduced_beside_the_row() -> BoundKernel:
    return _two_reduced_blocks(_bound(row_and_half_norms, (2048, 128)))


def _half_row_reduced_above_the_occupancy_floor() -> BoundKernel:
    bound = _two_reduced_blocks(_bound(row_and_half_norms, (25216, 256)))
    assert _row_floor(bound) == 2
    return bound


def _rows_of_a_second_tensor_reduced() -> BoundKernel:
    return _two_reduced_blocks(_bound(rows_over_two_sums, (2048, 192), (2048, 64)))


def _no_reduction_loop() -> BoundKernel:
    bound = _bound(doubled_elements, (2048,))
    assert not bound.config_spec.reduction_loops
    return bound


def _argmax_row() -> BoundKernel:
    bound = _bound(row_argmax_scale, (2048, 192))
    assert bound.config_spec.cute_indexed_reduction_block_ids
    return bound


def _loop_pinned_persistent() -> BoundKernel:
    # A sweep of the row's loop would read the clock a second time, so the
    # row stays persistent and its loop slot is pinned: normalization takes
    # the rolled trip out of a seed.
    bound = _bound(clock_rows, (2048, 128))
    (loop,) = bound.config_spec.reduction_loops
    assert loop.pinned
    return bound


def _loop_pinned_persistent_above_the_occupancy_floor() -> BoundKernel:
    bound = _bound(clock_rows, (25216, 256))
    (loop,) = bound.config_spec.reduction_loops
    assert loop.pinned
    assert _row_floor(bound) == 2
    assert _has_warp_rows(bound)
    return bound


def _argmax_row_above_the_occupancy_floor() -> BoundKernel:
    bound = _bound(row_argmax_scale, (25216, 256))
    assert _row_floor(bound) == 2
    # The floored warp rows would read these past the plan.
    assert _has_warp_rows(bound)
    return bound


def _column_reduction_on_a_square_tensor() -> BoundKernel:
    return _bound(column_norm, (192, 192))


def _rows_of_a_strided_view() -> BoundKernel:
    # ``x`` is every other element of 384-wide rows: no dim of it has stride
    # 1, so its rows are no runs of packets.
    return _layernorm(2048, 192, every_other=(0,))


def _row_sliced_with_a_step() -> BoundKernel:
    # ``x[tile, ::2]``: the 192-wide row is every other element of a
    # contiguous 384-wide one, whose stride-1 dim it walks at stride 2.
    bound = _bound(every_other_element_norm, (2048, 384))
    assert bound.config_spec.cute_static_reduction_extents == {1: 192}
    return bound


def _row_sliced_with_a_step_above_the_occupancy_floor() -> BoundKernel:
    bound = _bound(every_other_element_norm, (25216, 512))
    assert bound.config_spec.cute_static_reduction_extents == {1: 256}
    assert _row_floor(bound) == 2
    assert _has_warp_rows(bound)
    return bound


def _second_slice_meets_the_row(bound: BoundKernel) -> BoundKernel:
    # Block 1 is the 128-wide reduced row, which every load and store walks
    # at stride 1, and block 2 a 64-wide slice that nothing reduces.  The
    # lowering finds the two in one value or one access.
    assert bound.config_spec.cute_static_reduction_extents == {1: 128, 2: 64}
    assert _reduced_blocks(bound) == {1}
    assert _loop_blocks(bound) == [1]
    device_ir = bound.host_function.device_ir
    assert not _row_is_no_run_of_packets(bound.env, device_ir, 1)
    assert _full_slices_meet(bound.env, device_ir)
    return bound


def _store_across_the_row_and_a_second_slice() -> BoundKernel:
    # ``out[tile, :, :]`` spans the rows of ``scale`` and the reduced row;
    # no value of the kernel carries both.
    return _second_slice_meets_the_row(
        _bound(row_sums_over_a_scale_matrix, (128, 128), (128, 64))
    )


def _atomic_across_the_row_and_a_second_slice() -> BoundKernel:
    # The same region, added to with an atomic: the lowering refuses the
    # rolled row of these seeds.
    return _second_slice_meets_the_row(
        _bound(
            row_sums_added_over_a_scale_matrix,
            (128, 128),
            (128, 64),
            (128, 64, 128),
            fp32=(2,),
        )
    )


def _literal_dim_of_a_second_slice_beside_the_row() -> BoundKernel:
    # ``expand(-1, 64, -1)``: the 64 is an int, which the lowering matches
    # to block 2 by its extent.
    return _second_slice_meets_the_row(
        _bound(row_sums_of_literal_copies, (2048, 128), (2048, 64))
    )


def _value_with_the_row_and_a_second_slice() -> BoundKernel:
    return _second_slice_meets_the_row(
        _bound(row_sums_of_outer_products, (2048, 128), (2048, 64))
    )


def _two_swept_slices_in_one_value() -> BoundKernel:
    # Blocks 2 and 3, the 32-wide rows of ``a`` and the 64-wide rows of
    # ``b``, would each take the 16 threads of the 128-wide reduced row,
    # block 1, as two and four elements a thread.  Their product carries
    # both, so only one of them could index the row's axis.
    bound = _bound(row_sums_scale_outer_products, (2048, 128), (2048, 32), (2048, 64))
    spec = bound.config_spec
    assert spec.cute_static_reduction_extents == {1: 128, 2: 32, 3: 64}
    assert _reduced_blocks(bound) == {1}
    assert _loop_blocks(bound) == [1]
    device_ir = bound.host_function.device_ir
    assert not _row_is_no_run_of_packets(bound.env, device_ir, 1)
    assert slice_packet_entries(bound.env, device_ir, 1, 16) == (
        {2: 16, 3: 16},
        {2: 2, 3: 4},
    )
    assert _full_slices_meet(bound.env, device_ir)
    return bound


def _outer_tile_axis_fixed_at_128_batches() -> BoundKernel:
    # Block 0, the batch axis, is no block size of the config.  It takes 128
    # threads of its own, which would leave the 8 rows of 8 threads one
    # thread a row.
    bound = _bound(rmsnorm_heads_of_128_batches, (256, 16, 192))
    spec = bound.config_spec
    assert spec.cute_tile_fixed_block_sizes == {0: 128}
    assert [item.block_id for item in spec.block_sizes] == [1]
    return bound


def _innermost_tile_axis_fixed_at_four_heads() -> BoundKernel:
    # The rows per CTA would go to the batch axis, beside four heads each.
    bound = _bound(rmsnorm_four_heads_a_cta, (256, 16, 192))
    spec = bound.config_spec
    assert spec.cute_tile_fixed_block_sizes == {1: 4}
    assert [item.block_id for item in spec.block_sizes] == [0]
    return bound


def _nested_tile_loop_fixed_at_four_columns() -> BoundKernel:
    # Block 2, the columns of ``y``, is fixed, so the kernel's one block
    # size tiles the rows; its four columns take a thread axis beside the
    # rows per CTA and the row's threads.
    bound = _bound(row_norm_then_four_columns_a_tile, (2048, 192), (2048, 64))
    spec = bound.config_spec
    assert spec.cute_tile_fixed_block_sizes == {2: 4}
    assert [item.block_id for item in spec.block_sizes] == [0]
    assert bound.host_function.device_ir.grid_block_ids == [[0]]
    return bound


def _tile_axis_fixed_at_an_argument() -> BoundKernel:
    # One batch a CTA, but as an int argument: no size known to the seeds.
    bound = _bound(rmsnorm_heads_of_batches, (256, 16, 192), 1)
    spec = bound.config_spec
    assert spec.cute_tile_symbolic_fixed_blocks == {0}
    assert not spec.cute_tile_fixed_block_sizes
    return bound


def _slice_from_a_computed_bound() -> BoundKernel:
    # ``x[tile, n:]``: the slice starts at a node of the kernel's graph,
    # whose value the plan does not resolve, so which block it walks is
    # unknown.
    bound = _bound(row_sum_scales_computed_tail, (2048, 128))
    assert _loop_blocks(bound) == [1]
    assert _reduced_blocks(bound) == {1}
    assert bound.config_spec.cute_static_reduction_extents[1] == 128
    return bound


def _dynamic_row() -> BoundKernel:
    bound = _layernorm(2048, 192, static_shapes=False)
    assert not bound.config_spec.cute_static_reduction_extents
    return bound


def _fp64_row() -> BoundKernel:
    return _layernorm(2048, 48, dtype=torch.float64)


def _outer_tile_axis_above_its_floor() -> BoundKernel:
    # 200000 tokens of 4 heads: the token axis starts at 32 blocks.  The plan
    # takes the kernel (``outer_floored``): the families that hold the outer
    # axes at one block skip it, and 32 tokens of 8 threads are eight warps,
    # more than the packet rows put in a CTA.
    bound = _rotate(200000, 4, 128)
    spec = bound.config_spec
    assert spec.block_sizes[0]._fragment(spec).low == 32
    return bound


# 30 cases, one per way a kernel fails the plan or, with an outer tile axis
# above its floor, every family of it: the argmax row, the pinned loop and the
# stepped row twice, as the sub-warp rows and the floored warp rows read the
# plan for different row lengths.
@pytest.mark.parametrize(
    "declined",
    [
        _second_root_loop,
        _second_root_loop_with_a_block_size,
        _tile_loop_nested_in_the_row_loop,
        _registered_block_size_that_no_loop_tiles,
        _matmul_beside_the_row,
        _no_tile_axis,
        _loop_that_nothing_reduces,
        _loop_on_a_row_beside_the_reduced_one,
        _no_reduction_loop,
        _argmax_row,
        _argmax_row_above_the_occupancy_floor,
        _loop_pinned_persistent,
        _loop_pinned_persistent_above_the_occupancy_floor,
        _column_reduction_on_a_square_tensor,
        _rows_of_a_strided_view,
        _row_sliced_with_a_step,
        _row_sliced_with_a_step_above_the_occupancy_floor,
        _store_across_the_row_and_a_second_slice,
        _atomic_across_the_row_and_a_second_slice,
        _literal_dim_of_a_second_slice_beside_the_row,
        _value_with_the_row_and_a_second_slice,
        _two_swept_slices_in_one_value,
        _outer_tile_axis_fixed_at_128_batches,
        _innermost_tile_axis_fixed_at_four_heads,
        _nested_tile_loop_fixed_at_four_columns,
        _tile_axis_fixed_at_an_argument,
        _slice_from_a_computed_bound,
        _dynamic_row,
        _fp64_row,
        _outer_tile_axis_above_its_floor,
    ],
    ids=lambda case: case.__name__.strip("_").replace("_", " "),
)
def test_kernels_without_a_packet_row_get_no_seed(
    declined: Callable[[], BoundKernel],
) -> None:
    bound = declined()
    for heuristic in ROW_HEURISTICS:
        assert _seeds(heuristic, bound) == []
        assert heuristic.name not in bound.config_spec.autotuner_heuristics


@pytest.mark.parametrize(
    "shared",
    [
        _half_row_reduced_beside_the_row,
        _half_row_reduced_above_the_occupancy_floor,
        _rows_of_a_second_tensor_reduced,
    ],
    ids=lambda case: case.__name__.strip("_").replace("_", " "),
)
def test_a_second_row_on_the_same_threads_leaves_the_seeds(
    shared: Callable[[], BoundKernel],
) -> None:
    """Block 2 indexes the thread axis of block 1."""
    bound = shared()
    seeds = [seed for heuristic in ROW_HEURISTICS for seed in _seeds(heuristic, bound)]
    for seed in seeds[:1] + seeds[-1:]:
        code = bound.to_code(seed)
        assert "thread_idx()[1]" in code and "thread_idx()[2]" not in code
    assert len(seeds) >= 2


@functools.cache
def _gathered_rows(
    width: int,
    dtype: torch.dtype = torch.bfloat16,
    capability: tuple[int, int] = (10, 0),
    rows: int = 16,
) -> BoundKernel:
    """``gathered_row_layernorm`` over ``rows`` x 2 rows of ``width``
    elements, bound on CPU for ``capability``."""
    cols = 2
    flat = rows * cols * width
    args = tuple(
        torch.empty(shape, dtype=dtype)
        for shape in ((flat,), (flat,), (width,), (width,), (rows, cols, width))
    )
    kernel = helion.kernel(
        gathered_row_layernorm,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    with cpu_target():
        return cpu_bind(kernel, args, capability=capability)


def _row_layouts(bound: BoundKernel, seeds: list[Config]) -> list[tuple[int, int]]:
    """Each seed's threads and vector width on the kernel's row."""
    spec = bound.config_spec
    (row,) = spec.reduction_block_ids
    return [
        (
            spec.num_threads.config_get(seed.config["num_threads"], row),
            spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], row),
        )
        for seed in seeds
    ]


def test_loopless_rows_take_one_vector_per_thread() -> None:
    # Rows of 1024 bf16 elements gathered through ``hl.arange``: no reduction
    # loop, so ``CuteReductionTileHeuristic`` declines the kernel and this
    # family seeds its one-vector rows after every other seed: 128 threads
    # of 16-byte packets and 64 of 32-byte ones, one row per CTA, register
    # reloads, each rendered with its row's loads as packets.
    bound = _gathered_rows(1024)
    spec = bound.config_spec
    assert not spec.reduction_loops
    seeds = _seeds(CuteLooplessVectorRowHeuristic, bound)
    assert spec.compiler_seed_configs[-len(seeds) :] == seeds
    assert CuteLooplessVectorRowHeuristic.name in spec.autotuner_heuristics
    assert CuteReductionTileHeuristic.name not in spec.autotuner_heuristics
    layouts = _row_layouts(bound, seeds)
    assert layouts == [(128, 8), (64, 16)]
    for seed, (threads, _) in zip(seeds, layouts, strict=True):
        assert seed.config["block_sizes"] == [1, 1]
        assert "reduction_loops" not in seed.config
        assert seed.config["cute_reduction_reloads"] == ["register_prefetch"]
        code = _render(bound, seed)
        assert f"block=({threads}, 1, 1)" in code
        assert "_helion_affine_load" in code
        assert _scalar_accesses(code) == 0
    # fp32 rows take 4 and 8 elements a packet; rows of 4096 take 512 and 256
    # threads, within the budget; sm_90 loads no 32-byte packet.
    fp32 = _gathered_rows(1024, torch.float32)
    assert _row_layouts(fp32, _seeds(CuteLooplessVectorRowHeuristic, fp32)) == [
        (256, 4),
        (128, 8),
    ]
    wide = _gathered_rows(4096)
    assert _row_layouts(wide, _seeds(CuteLooplessVectorRowHeuristic, wide)) == [
        (512, 8),
        (256, 16),
    ]
    older = _gathered_rows(1024, capability=(9, 0))
    assert _row_layouts(older, _seeds(CuteLooplessVectorRowHeuristic, older)) == [
        (128, 8)
    ]
    # 8192 x 2 rows start the search at two rows per CTA on the outer axis
    # (``ConfigSpec.raise_grid_block_minimums``); the seeds' one row per CTA
    # lies below that floor, and the search's encoding keeps it (``_render``).
    floored = _gathered_rows(1024, rows=8192)
    floored_spec = floored.config_spec
    assert floored_spec.block_sizes[0]._fragment(floored_spec).low == 2
    assert _row_layouts(floored, _seeds(CuteLooplessVectorRowHeuristic, floored)) == [
        (128, 8),
        (64, 16),
    ]


def test_rows_gathered_lanes_apart_take_the_thread_budget() -> None:
    # The pooled BatchNorm's row gathers its window's elements two apart: no
    # packet forms, so its one seed is the row on the 1024-thread budget, two
    # elements a thread (3.29 us at a BatchNorm of 88 such channels, where
    # 256 threads of 8 read 4.64).  The rows that gather consecutive elements
    # keep their packet rows (test_loopless_rows_take_one_vector_per_thread).
    pooled = _bound(pooled_row_batchnorm, (32 * 4 * 16 * 16,), (32 * 4 * 64,))
    assert not pooled.config_spec.reduction_loops
    seeds = _seeds(CuteLooplessVectorRowHeuristic, pooled)
    assert _row_layouts(pooled, seeds) == [(1024, 2)]
    (seed,) = seeds
    assert seed.config["cute_reduction_reloads"] == ["register_prefetch"]
    assert "block=(1024, 1, 1)" in _render(pooled, seed)
    assert _row_layouts(
        _gathered_rows(2048),
        _seeds(CuteLooplessVectorRowHeuristic, _gathered_rows(2048)),
    ) == [(256, 8), (128, 16)]


def test_loopless_rows_decline_without_the_layout() -> None:
    # Rows of 128 bf16 elements hold 16 or 8 threads of packets, less than a
    # warp (the lane split rows seed them); fp64 rows load no packets; the
    # bool masks a softmax's backward loads along its rows of 512 keys are
    # no 2- or 4-byte floats (the lane split rows seed it); an argmax row
    # combines within a warp.
    kernel = helion.kernel(
        gathered_row_argmax,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
    )
    argmax = cpu_bind(
        kernel,
        (
            torch.empty(16 * 1024, dtype=torch.bfloat16),
            torch.empty(16, dtype=torch.int64),
        ),
    )
    assert argmax.config_spec.cute_indexed_reduction_block_ids
    for bound in (
        _gathered_rows(128),
        _gathered_rows(1024, torch.float64),
        _softmax_backward(16, 512),
        argmax,
    ):
        assert not bound.config_spec.reduction_loops
        assert _seeds(CuteLooplessVectorRowHeuristic, bound) == []
        assert (
            CuteLooplessVectorRowHeuristic.name
            not in bound.config_spec.autotuner_heuristics
        )
    # A row whose ``hl.arange`` indexes its load stays out of a loop at any
    # width: 1024 elements take the two seeds, 768 none.
    power_of_two = _bound(iota_indexed_rows, (16, 1024))
    assert not power_of_two.config_spec.reduction_loops
    assert _row_layouts(
        power_of_two, _seeds(CuteLooplessVectorRowHeuristic, power_of_two)
    ) == [(128, 8), (64, 16)]
    not_power_of_two = _bound(iota_indexed_rows, (16, 768))
    assert not not_power_of_two.config_spec.reduction_loops
    assert not_power_of_two.config_spec.cute_static_reduction_extents == {1: 768}
    assert _seeds(CuteLooplessVectorRowHeuristic, not_power_of_two) == []
    # A row that a reduction loop rolls gets the reduction tile heuristic's
    # own one-vector rows.
    rolled = _layernorm(2048, 1024)
    assert _seeds(CuteLooplessVectorRowHeuristic, rolled) == []
    one_vector = CuteReductionTileHeuristic.multiwarp_vector_row_seed_config(
        rolled.env, rolled.host_function.device_ir
    )
    assert one_vector is not None
    assert one_vector in rolled.config_spec.compiler_seed_configs


@functools.cache
def _dropout_rows(width: int, rows: int = 64) -> BoundKernel:
    """``dropout_residual_layernorm`` over ``rows`` rows of ``width``
    elements (an fp32 residual and weights, a bf16 input and output), bound
    on CPU."""
    args = (
        torch.zeros((), dtype=torch.int64),
        torch.empty(rows, width),
        torch.empty(rows, width, dtype=torch.bfloat16),
        torch.empty(width),
        torch.empty(width),
        torch.empty(rows, width, dtype=torch.bfloat16),
    )
    kernel = helion.kernel(
        dropout_residual_layernorm,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    with cpu_target():
        return cpu_bind(kernel, args)


def test_loopless_rows_read_as_slices_take_no_seed() -> None:
    # A dropout, residual add and LayerNorm whose rows load as slices: the
    # ``hl.rand`` offsets keep the row out of a reduction loop, as the
    # gathers keep Swin's, but every load reads it through ``x[tile, :]``
    # (``_row_loads_slices``), so the family stays out at every width that
    # would take its one-vector rows if gathered.
    for width in (256, 512, 1024, 2048):
        bound = _dropout_rows(width)
        spec = bound.config_spec
        assert not spec.reduction_loops
        assert spec.reduction_block_ids
        assert _seeds(CuteLooplessVectorRowHeuristic, bound) == []
        assert CuteLooplessVectorRowHeuristic.name not in spec.autotuner_heuristics


def test_a_padded_row_is_read_along_its_extent() -> None:
    # A row of 768 elements is padded to 1024 lanes: the ``hl.arange`` that
    # indexes its load, and the load, carry the reduction block's symbol as
    # their last dim, not 768.  The load is one along the row all the same,
    # and a gather (``_row_loads_slices`` false), as at 1024 elements.
    for width in (768, 1024):
        bound = _bound(iota_indexed_rows, (16, width))
        env, device_ir = bound.env, bound.host_function.device_ir
        (block_id,) = bound.config_spec.reduction_block_ids
        assert bound.config_spec.cute_static_reduction_extents == {block_id: width}
        along = list(cute_row_packets._loads_along_row(env, device_ir, width))
        assert len(along) == 1
        assert not cute_row_packets._row_loads_slices(env, device_ir, block_id)


def test_one_warp_gathered_rows_take_a_two_row_twin() -> None:
    # Rows of 512 bf16 elements gathered as Swin's (better-benchmark
    # var_mean_6de4787c0d2d_2eb9cc7a): the 32-byte one-vector row is one
    # warp (32 threads of 16 elements), so it gets its twin after the
    # one-vector rows: two rows of the inner row axis per CTA, each row on
    # its 32 threads and one packet, and streaming loads on the two inputs
    # the gathers read once.  The weight and bias keep their policies.
    bound = _gathered_rows(512)
    seeds = _seeds(CuteLooplessVectorRowHeuristic, bound)
    assert bound.config_spec.compiler_seed_configs[-len(seeds) :] == seeds
    assert _row_layouts(bound, seeds) == [(64, 8), (32, 16), (32, 16)]
    twin = seeds[-1]
    assert twin.config["block_sizes"] == [1, 2]
    assert twin.config["num_threads"] == [0, 2, 32]
    assert twin.config["load_eviction_policies"] == ["streaming", "streaming", "", ""]
    assert "load_eviction_policies" not in seeds[1].config
    code = _render(bound, twin)
    assert "block=(32, 2, 1)" in code
    assert "_helion_affine_load" in code
    assert _scalar_accesses(code) == 0
    # A row of two warps keeps one row per CTA: the 1024-wide rows' seeds
    # stay the two one-vector rows (``test_loopless_rows_take_one_vector_per_thread``).
    assert len(_seeds(CuteLooplessVectorRowHeuristic, _gathered_rows(1024))) == 2
    # An offset the kernel loads (an embedding row) is no read-once gather:
    # the twin keeps plain loads.
    kernel = helion.kernel(
        embedding_row_norm,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
    )
    embedding = cpu_bind(
        kernel,
        (
            torch.empty(64 * 512, dtype=torch.bfloat16),
            torch.empty(16, dtype=torch.int64),
            torch.empty(16, 512, dtype=torch.bfloat16),
        ),
    )
    gathered = _seeds(CuteLooplessVectorRowHeuristic, embedding)
    assert _row_layouts(embedding, gathered) == [(64, 8), (32, 16), (32, 16)]
    assert gathered[-1].config["block_sizes"] == [2]
    assert "load_eviction_policies" not in gathered[-1].config


def test_gather_twin_ignores_a_dead_read_of_the_same_input() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="full")
    def gather(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        rows, width = out.shape
        for tile in hl.tile(rows):
            rdim = hl.zeros([tile, width]).size(1)
            start = width * tile.index.reshape([tile, 1])
            if tile.block_size > 2:
                hl.device_print("first", x[0])
            row = x[start + hl.arange(rdim)].to(torch.float32)
            out[tile, :] = (row / torch.sum(row, -1, keepdim=True)).to(out.dtype)
        return out

    bound = cpu_bind(
        gather,
        (
            torch.empty(16 * 512, dtype=torch.bfloat16),
            torch.empty(16, 512, dtype=torch.bfloat16),
        ),
    )
    twin = _seeds(CuteLooplessVectorRowHeuristic, bound)[-1]
    assert twin in bound.config_spec.compiler_seed_configs
    assert twin.block_sizes == [2]
    assert twin.get("load_eviction_policies") == ["streaming", ""]


def test_twin_streams_only_gathers_proven_to_read_once() -> None:
    # ``streaming`` goes to a gather whose index gives every row and lane an
    # element of its own (``_reads_rows_once``): row i reading row i of a
    # flat input, also when FX renames the input (an argument named
    # ``input``).  Rows that read the same rows of the input again (``i %
    # 2``, ``i // 2``), a second load of the same rows, lanes that meet
    # across rows through an offset inside a ``//``, and a root loop axis
    # fixed at one block that the gather leaves out keep their twin with
    # plain loads.
    def bind(fn: Callable[..., object], flat: int, out: tuple[int, ...]) -> BoundKernel:
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=True, autotune_effort="full"
        )
        return cpu_bind(
            kernel,
            (
                torch.empty(flat, dtype=torch.bfloat16),
                torch.empty(out, dtype=torch.bfloat16),
            ),
        )

    for fn, flat, out, streamed in (
        (rows_at_offsets, 16 * 512, (16, 512), True),
        (input_named_rows, 16 * 512, (16, 512), True),
        (rows_at_offsets_mod_two, 16 * 512, (16, 512), False),
        (rows_at_offsets_halved, 16 * 512, (16, 512), False),
        (rows_at_offsets_read_twice, 16 * 512, (16, 512), False),
        (rows_at_shifted_digits, 17 * 512, (16, 512), False),
        (rows_ignoring_batch, 16 * 512, (4, 16, 512), False),
    ):
        bound = bind(fn, flat, out)
        seeds = _seeds(CuteLooplessVectorRowHeuristic, bound)
        assert _row_layouts(bound, seeds) == [(64, 8), (32, 16), (32, 16)], fn
        twin = seeds[-1]
        assert twin.config["block_sizes"][-1] == 2, fn
        if streamed:
            assert twin.config["load_eviction_policies"][0] == "streaming"
        else:
            assert "load_eviction_policies" not in twin.config, fn
    # A tile loop fixed at more than one block takes no seed of this family.
    pairs = bind(gathered_rows_in_pairs, 16 * 4 * 512, (16, 4, 512))
    assert not pairs.config_spec.reduction_loops
    assert _seeds(CuteLooplessVectorRowHeuristic, pairs) == []
