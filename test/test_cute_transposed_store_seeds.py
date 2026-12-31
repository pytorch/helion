"""The seeds of a transposed tile store
(``helion/_compiler/cute/autotune/heuristics/cute_transposed_store_seeds.py``,
``helion/_compiler/cute/transposed_stores.py``)."""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.cute import staged_loads
from helion._compiler.cute import staged_stores
from helion._compiler.cute.autotune.heuristics import postprocess_seed_configs
from helion._compiler.cute.autotune.heuristics.cute_fallback_tile import (
    CuteFallbackTileHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tile_packets import (
    CuteTilePacketsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_transposed_store_seeds import (
    CuteTransposedStoreSeedsHeuristic,
)
from helion._compiler.cute.autotune.search_surface import enable_cute_proven_bounds
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import multi_shape_fingerprint
from helion._testing.cute_grid_lane_jam_kernels import centered_rows
from helion._testing.cute_grid_lane_jam_kernels import centered_rows_transposed
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import ReductionLoopSpec
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_NAME = "cute_transposed_store_seeds"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pad_and_transpose(
    x: torch.Tensor, padded: hl.constexpr, transpose_first: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` zero-padded to ``padded`` columns, stored transposed and as is:
    the shape of better-benchmark's ``pad_vocab_and_transpose``, which
    ``sum_6119d597d188`` stores transposed first and ``sum_81b4fd73f8d1``
    padded first (each store has the other's tile contiguous)."""
    rows, cols = x.shape
    out_t = torch.empty([padded, rows], dtype=x.dtype, device=x.device)
    out = torch.empty([rows, padded], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, padded]):
        in_range = tile_c.index < cols
        value = hl.load(x, [tile_r, tile_c], extra_mask=in_range[None, :])
        value = torch.where(in_range[None, :], value, 0.0)
        if transpose_first:
            out_t[tile_c, tile_r] = value.permute(1, 0)
        out[tile_r, tile_c] = value
        if not transpose_first:
            out_t[tile_c, tile_r] = value.permute(1, 0)
    return out_t, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pad_transposed_table(
    xt: torch.Tensor,
    column_flags: torch.Tensor,
    row_flags: torch.Tensor,
    padded: hl.constexpr,
    mask: hl.constexpr,
) -> torch.Tensor:
    """The shape of better-benchmark's ``pad_vocab`` (``pointwise_644fa7675014``):
    ``xt``, the permuted view of a ``[cols, rows]`` table, zero-padded to
    ``padded`` columns.  The load has ``tile_r`` contiguous, the store
    ``tile_c``, and the load's mask keeps the table's columns.  ``mask``
    picks the mask: the columns alone as a ``[1, tile_c]`` tensor (0) or a
    ``[tile_c]`` one (1), with a flag loaded per column (2) or a bound that
    moves with ``tile_c.begin`` (3), all of them one value along ``tile_r``;
    or a term computed from ``tile_r``: its index (4), a flag loaded per row
    (5), its begin (6), a tensor of its size (7)."""
    rows, cols = xt.shape
    out = torch.empty([rows, padded], dtype=xt.dtype, device=xt.device)
    for tile_r, tile_c in hl.tile([rows, padded]):
        columns = (tile_c.index < cols)[None, :]
        if mask == 0:
            kept = columns
        elif mask == 1:
            kept = tile_c.index < cols
        elif mask == 2:
            kept = columns & (column_flags[tile_c] > 0)[None, :]
        elif mask == 3:
            kept = (tile_c.index < cols + tile_c.begin)[None, :]
        elif mask == 4:
            kept = columns & (tile_r.index < rows)[:, None]
        elif mask == 5:
            kept = columns & (row_flags[tile_r] > 0)[:, None]
        elif mask == 6:
            kept = (tile_c.index < cols + tile_r.begin)[None, :]
        else:
            ones = hl.full([tile_r], 1, dtype=torch.int32)
            kept = columns & (ones > 0)[:, None]
        value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
        out[tile_r, tile_c] = torch.where(kept, value, 0.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pad_transposed_table_in_branches(
    xt: torch.Tensor,
    column_flags: torch.Tensor,
    row_flags: torch.Tensor,
    padded: hl.constexpr,
    mask: hl.constexpr,
) -> torch.Tensor:
    """``_pad_transposed_table`` with the mask and the load in different
    graphs: branches that codegen folds away stand between them.  ``mask``
    picks the form.  The load under a branch, its mask computed before it:
    the columns (0), with the index of ``tile_r`` (1), with a flag loaded
    per row and the load in the ``else`` (2); two branches down: the columns
    (3), a bound that moves with ``tile_r.begin`` (4).  The load after a
    branch that rebinds its mask: with a flag loaded per column (5), with a
    bound that moves with ``tile_r.begin`` (6)."""
    rows, cols = xt.shape
    out = torch.empty([rows, padded], dtype=xt.dtype, device=xt.device)
    for tile_r, tile_c in hl.tile([rows, padded]):
        columns = (tile_c.index < cols)[None, :]
        if mask == 0:
            if tile_r.block_size > 1:
                value = hl.load(xt, [tile_r, tile_c], extra_mask=columns)
                out[tile_r, tile_c] = torch.where(columns, value, 0.0)
        elif mask == 1:
            kept = columns & (tile_r.index < rows - 3)[:, None]
            if tile_r.block_size > 1:
                value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
                out[tile_r, tile_c] = torch.where(kept, value, 0.0)
        elif mask == 2:
            kept = columns & (row_flags[tile_r] > 0)[:, None]
            if tile_r.block_size > 4096:
                out[tile_r, tile_c] = 0.0
            else:
                value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
                out[tile_r, tile_c] = torch.where(kept, value, 0.0)
        elif mask == 3:
            if tile_r.block_size > 1:
                if tile_c.block_size > 1:
                    value = hl.load(xt, [tile_r, tile_c], extra_mask=columns)
                    out[tile_r, tile_c] = torch.where(columns, value, 0.0)
        elif mask == 4:
            kept = (tile_c.index < cols + tile_r.begin)[None, :]
            if tile_r.block_size > 1:
                if tile_c.block_size > 1:
                    value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
                    out[tile_r, tile_c] = torch.where(kept, value, 0.0)
        else:
            kept = tile_c.index < cols
            if tile_c.block_size > 1:
                if mask == 5:
                    kept = kept & (column_flags[tile_c] > 0)
                else:
                    kept = kept & (tile_c.index < cols + tile_r.begin)
            value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
            out[tile_r, tile_c] = torch.where(kept[None, :], value, 0.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pad_transposed_table_by_a_tile_scalar(
    xt: torch.Tensor, padded: hl.constexpr, scalar: hl.constexpr
) -> torch.Tensor:
    """``_pad_transposed_table`` with the load under a branch codegen folds
    away and its mask built there from a scalar of a tile that is computed
    before the branch.  ``scalar`` picks it: the begin of ``tile_r`` as an
    integer bound (0), as a float bound (1), as a comparison (2), or the
    begin of ``tile_c`` (3).  The branch's graph reads an integer and a
    comparison as symbols, with no input, and captures a float."""
    rows, cols = xt.shape
    out = torch.empty([rows, padded], dtype=xt.dtype, device=xt.device)
    for tile_r, tile_c in hl.tile([rows, padded]):
        columns = (tile_c.index < cols)[None, :]
        if scalar == 0:
            limit = cols + tile_r.begin
        elif scalar == 1:
            limit = tile_r.begin * 0.5 + cols
        elif scalar == 2:
            limit = tile_r.begin > 0
        else:
            limit = cols + tile_c.begin
        if tile_c.block_size > 1:
            if scalar == 2:
                kept = columns & limit
            else:
                kept = (tile_c.index < limit)[None, :]
            value = hl.load(xt, [tile_r, tile_c], extra_mask=kept)
            out[tile_r, tile_c] = torch.where(kept, value, 0.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_transpose(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty([cols, rows], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        out[tile_c, tile_r] = (x[tile_r, tile_c] * 2).T
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_input_copy(xt: torch.Tensor) -> torch.Tensor:
    """``_scaled_transpose`` with the load transposed against a plain store."""
    cols, rows = xt.shape
    out = torch.empty([rows, cols], dtype=xt.dtype, device=xt.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        out[tile_r, tile_c] = (xt[tile_c, tile_r] * 2).T
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_column_transpose(x: torch.Tensor) -> torch.Tensor:
    """``_scaled_transpose`` with column tiles of 2048 or more."""
    rows, cols = x.shape
    out = torch.empty([cols, rows], dtype=x.dtype, device=x.device)
    block_c = hl.register_block_size(2048, 4096)
    for tile_r, tile_c in hl.tile([rows, cols], block_size=[None, block_c]):
        out[tile_c, tile_r] = (x[tile_r, tile_c] * 2).T
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _nested_transpose(x: torch.Tensor) -> torch.Tensor:
    """``_scaled_transpose`` with the column tiles in a loop of their own."""
    rows, cols = x.shape
    out = torch.empty([cols, rows], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        for tile_c in hl.tile(cols):
            out[tile_c, tile_r] = (x[tile_r, tile_c] * 2).T
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_beside_a_row_loop(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_scaled_transpose`` and a loop over ``y`` of a tile of its own."""
    rows, cols = x.shape
    out = torch.empty([cols, rows], dtype=x.dtype, device=x.device)
    out_y = torch.empty_like(y)
    for tile_r, tile_c in hl.tile([rows, cols]):
        out[tile_c, tile_r] = (x[tile_r, tile_c] * 2).T
    for tile_n in hl.tile(y.size(0)):
        out_y[tile_n] = y[tile_n] + 1
    return out, out_y


def _cast_and_transpose(x: torch.Tensor, out_t: torch.Tensor) -> torch.Tensor:
    """``x`` cast to ``out_t``'s dtype and stored transposed into ``out_t`` and
    as is: the shape of better-benchmark's ``cast_and_transpose``
    (``pointwise_52fe1925ccda``), whose ``out_t`` is the first columns of a
    padded buffer."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


_cast_both_ways = helion.kernel(
    _cast_and_transpose, backend="cute", static_shapes=True, autotune_effort="none"
)
_cast_both_ways_dynamic = helion.kernel(
    _cast_and_transpose, backend="cute", static_shapes=False, autotune_effort="none"
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_cast_both_ways(
    x: torch.Tensor, out_t: torch.Tensor, lane: hl.constexpr
) -> torch.Tensor:
    """``_cast_both_ways`` of ``x`` one column over (``lane``: the load's
    subscript on its contiguous dim is the tile's index plus a scalar) or
    one row down."""
    rows, cols = out_t.shape[1], out_t.shape[0]
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        if lane:
            value = x[tile_r, tile_c.index + 1]
        else:
            value = x[tile_r.index + 1, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_cast_both_ways_under_a_new_axis(
    x: torch.Tensor, out_t: torch.Tensor, lane: hl.constexpr
) -> torch.Tensor:
    """``_shifted_cast_both_ways`` with a new axis ahead of every load's and
    store's subscripts."""
    rows, cols = out_t.shape[1], out_t.shape[0]
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        if lane:
            value = x[None, tile_r, tile_c.index + 1]
        else:
            value = x[None, tile_r.index + 1, tile_c]
        out_t[None, tile_c, tile_r] = value.permute(0, 2, 1).to(out_t.dtype)
        out[None, tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_both_ways(
    x: torch.Tensor, y: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` of ``x + y``: two loads of the tile."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c] + y[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_both_layouts(
    x: torch.Tensor, yt: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` of ``x`` plus the transposed ``yt``, a load that
    has the store's tile on its contiguous dim."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c] + yt[tile_c, tile_r].permute(1, 0)
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_window_both_ways(
    x: torch.Tensor, out_t: torch.Tensor, begin: hl.constexpr, end: hl.constexpr
) -> torch.Tensor:
    """``_cast_both_ways`` of the columns from ``begin`` to ``end``."""
    rows = x.size(0)
    out = torch.zeros_like(x, dtype=out_t.dtype)
    for tile_r, tile_c in hl.tile([0, begin], [rows, end]):
        value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_if(
    x: torch.Tensor, out_t: torch.Tensor, flag: torch.Tensor, predicate: hl.constexpr
) -> torch.Tensor:
    """``_cast_both_ways`` under a branch, a graph of its own: on a tensor's
    value, on a block size (which codegen folds away) or on a tile's
    begin."""
    rows, cols = x.shape
    out = torch.zeros([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        if predicate == "tensor":
            taken = flag[0] > 0
        elif predicate == "block size":
            taken = tile_c.block_size > 32
        else:
            taken = tile_r.begin > 0
        if taken:
            value = x[tile_r, tile_c]
            out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
            out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_of_a_branch_load(
    x: torch.Tensor, out_t: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` with the load alone under a branch on a tensor's
    value, the two stores after it."""
    rows, cols = x.shape
    out = torch.zeros([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = hl.zeros([tile_r, tile_c], dtype=x.dtype)
        if flag[0] > 0:
            value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_into_both(
    x: torch.Tensor, out_t: torch.Tensor, out: torch.Tensor, masked: hl.constexpr
) -> torch.Tensor:
    """``_cast_both_ways`` into an ``out`` that is an argument, stored under
    an extra mask if ``masked``."""
    rows, cols = x.shape
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        if masked:
            hl.store(out, [tile_r, tile_c], value.to(out.dtype), extra_mask=value > 0)
        else:
            out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_into_a_branch(
    x: torch.Tensor, out_t: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` with the two stores alone under a branch on a
    tensor's value, the load before it."""
    rows, cols = x.shape
    out = torch.zeros([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c]
        if flag[0] > 0:
            out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
            out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_beside_a_copy(
    x: torch.Tensor,
    y: torch.Tensor,
    out_t: torch.Tensor,
    flag: torch.Tensor,
    branch: hl.constexpr,
) -> torch.Tensor:
    """A copy of ``x`` beside a transposed cast of ``y``, which sits under a
    branch on a tensor's value (``branch``) or beside the copy."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        out[tile_r, tile_c] = x[tile_r, tile_c].to(out.dtype)
        if branch:
            if flag[0] > 0:
                out_t[tile_c, tile_r] = y[tile_r, tile_c].permute(1, 0).to(out_t.dtype)
        else:
            out_t[tile_c, tile_r] = y[tile_r, tile_c].permute(1, 0).to(out_t.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_beside_a_reduction(
    x: torch.Tensor, y: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` of ``x`` plus the row sums of ``y``: a reduction
    dim beside the two tiles."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c] + y[tile_r, :].sum(-1)[:, None]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_beside_row_sums(x: torch.Tensor, out_t: torch.Tensor) -> torch.Tensor:
    """A transposed cast of ``x`` beside its row sums, a reduction of the
    tile's lanes."""
    rows, cols = x.shape
    sums = torch.zeros([rows], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        hl.atomic_add(sums, [tile_r], value.sum(-1))
    return sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_beside_rows(
    x: torch.Tensor, y: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``_cast_both_ways`` and a copy of whole rows of ``y``, whose untiled
    dim takes threads."""
    rows, cols = x.shape
    out = torch.empty_like(y)
    for tile_r, tile_c in hl.tile([rows, cols]):
        out_t[tile_c, tile_r] = x[tile_r, tile_c].permute(1, 0).to(out_t.dtype)
        out[tile_r, :] = y[tile_r, :] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_in_place(x: torch.Tensor, flip: hl.constexpr) -> torch.Tensor:
    """A square ``x`` stored transposed into itself (``flip``) or, with its
    sign flipped, as it was loaded, beside a transposed copy."""
    n = x.size(0)
    out_t = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([n, n]):
        value = x[tile_r, tile_c]
        if flip:
            x[tile_c, tile_r] = value.permute(1, 0)
        else:
            out_t[tile_c, tile_r] = value.permute(1, 0)
            x[tile_r, tile_c] = -value
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_beside_a_flip(
    x: torch.Tensor, out_t: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """A transposed cast of a square ``x`` beside ``z`` stored transposed
    into itself, read with the store's tile contiguous: not a load the
    first store transposes."""
    n = x.size(0)
    for tile_r, tile_c in hl.tile([n, n]):
        out_t[tile_c, tile_r] = x[tile_r, tile_c].permute(1, 0).to(out_t.dtype)
        z[tile_r, tile_c] = z[tile_c, tile_r].permute(1, 0)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _index_sums_both_ways(out_t: torch.Tensor) -> torch.Tensor:
    """A tile of index sums stored transposed and as is: each store is the
    other's witness, and nothing is loaded."""
    rows, cols = out_t.shape[1], out_t.shape[0]
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=out_t.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = (tile_r.index[:, None] + tile_c.index[None, :]).to(out.dtype)
        out_t[tile_c, tile_r] = value.permute(1, 0)
        out[tile_r, tile_c] = value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cast_both_ways_in_blocks(
    x: torch.Tensor, out_t: torch.Tensor, rows_low: hl.constexpr, cols_low: hl.constexpr
) -> torch.Tensor:
    """``_cast_both_ways`` with registered tiles: the smallest block of the
    rows is ``rows_low``, that of the columns ``cols_low``."""
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=out_t.dtype, device=x.device)
    block_r = hl.register_block_size(rows_low, 2 * rows_low)
    block_c = hl.register_block_size(cols_low, 2 * cols_low)
    for tile_r, tile_c in hl.tile([rows, cols], block_size=[block_r, block_c]):
        value = x[tile_r, tile_c]
        out_t[tile_c, tile_r] = value.permute(1, 0).to(out_t.dtype)
        out[tile_r, tile_c] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.shape):
        out[tile_r, tile_c] = x[tile_r, tile_c] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.shape):
        out[tile_r, tile_c] = x[tile_r, tile_c] * scale[tile_r][:, None]
    return out


def _to_channels_last(x: torch.Tensor) -> torch.Tensor:
    """``[N, C, S]`` copied into the channels-last ``[N, S, C]``: the layout
    copy of better-benchmark's ``pointwise_06377502b8f5``."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


_channels_last = helion.kernel(
    _to_channels_last, backend="cute", static_shapes=True, autotune_effort="none"
)
_channels_last_dynamic = helion.kernel(
    _to_channels_last, backend="cute", static_shapes=False, autotune_effort="none"
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last(x: torch.Tensor) -> torch.Tensor:
    """The reverse copy: channels-last ``[N, S, C]`` into ``[N, C, S]``."""
    n, plane, channels = x.shape
    out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_s, tile_c].permute(0, 2, 1)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _from_channels_last_scaled(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The same copy times an element that the wrapper takes from a tensor."""
    n, plane, channels = x.shape
    scale = scales[0]
    out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        scaled = x[tile_n, tile_s, tile_c] * scale[()]
        out[tile_n, tile_c, tile_s] = scaled.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fold_center(
    x: torch.Tensor, mean: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """MobileViT's fold, centered by a per-patch-position statistic: the
    loads run along y, the store along w, of two elements (no 16-byte
    packet), the statistic along x."""
    for tile_v, tile_w, tile_z, tile_y, tile_u, tile_x in hl.tile(out.shape):
        m = mean[tile_v, tile_w, tile_z, tile_u, tile_x]
        v = x[tile_v, tile_w, tile_z, tile_y, tile_u, tile_x].to(torch.float32)
        out[tile_v, tile_w, tile_z, tile_y, tile_u, tile_x] = (
            v - m[:, :, :, None, :, :]
        ).to(out.dtype)
    return out


def _fold_args(
    device: torch.device | str = "cpu", z: int = 8, y: int = 64, u: int = 4, x: int = 4
) -> tuple[torch.Tensor, ...]:
    """[v 2, w 2, z, y, u, x] views (by default [2, 2, 8, 64, 4, 4]): the
    input stride-1 along y, the statistic along x, the output along w."""
    inp = torch.randn(z, 2, 2, u, x, y, device=device).to(torch.bfloat16)
    mean = torch.randn(z, 2, 2, u, x, device=device)
    out = torch.empty(z, y, u, 2, x, 2, dtype=torch.bfloat16, device=device)
    return (
        inp.permute(1, 2, 0, 5, 3, 4),
        mean.permute(1, 2, 0, 3, 4),
        out.permute(3, 5, 0, 1, 2, 4),
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` into a tensor of the caller."""
    n, channels, plane = x.shape
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_if(
    x: torch.Tensor, flag: torch.Tensor, predicate: hl.constexpr
) -> torch.Tensor:
    """``_to_channels_last`` under a branch, a graph of its own: on a
    tensor's value, on a block size (which codegen folds away) or on a
    tile's begin."""
    n, channels, plane = x.shape
    out = torch.zeros([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        if predicate == "tensor":
            taken = flag[0] > 0
        elif predicate == "block size":
            taken = tile_c.block_size > 4
        else:
            taken = tile_s.begin > 0
        if taken:
            out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_beside_a_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` and a loop over ``y`` of a tile of its own."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    out_y = torch.empty_like(y)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    for tile_k in hl.tile(y.size(0)):
        out_y[tile_k] = y[tile_k] + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_beside_rows(
    x: torch.Tensor, y: torch.Tensor, reduce: hl.constexpr
) -> torch.Tensor:
    """``_to_channels_last`` beside whole rows of ``y``, whose untiled dim
    takes threads: a copy of them, or (``reduce``) their sums."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    out_y = torch.empty_like(y)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        if reduce:
            value = value + y[tile_n, :].sum(-1)[:, None, None].to(x.dtype)
        else:
            out_y[tile_n, :] = y[tile_n, :] + 1
        out[tile_n, tile_s, tile_c] = value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_and_channel_sums(x: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` beside the sums over the positions, a reduction
    of the tile's lanes."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    sums = torch.zeros([n, channels], dtype=torch.float32, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s]
        out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
        hl.atomic_add(sums, [tile_n, tile_c], value.to(torch.float32).sum(-1))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_of_a_sum(
    x: torch.Tensor, y: torch.Tensor, into_y: hl.constexpr
) -> torch.Tensor:
    """``x + y`` of as many channels as positions stored channels-last, and
    (``into_y``) into the second load's tensor as well."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = (x[tile_n, tile_c, tile_s] + y[tile_n, tile_c, tile_s]).permute(0, 2, 1)
        out[tile_n, tile_s, tile_c] = value
        if into_y:
            y[tile_n, tile_s, tile_c] = value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_of_either(
    x: torch.Tensor, y: torch.Tensor, split: hl.constexpr
) -> torch.Tensor:
    """The first ``split`` positions of ``x`` and the others of ``y``, stored
    channels-last: two loads and a selection, nothing computed."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        first = (tile_s.index < split)[None, None, :]
        value = torch.where(first, x[tile_n, tile_c, tile_s], y[tile_n, tile_c, tile_s])
        out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_and_an_atomic(x: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` beside an atomic add of the whole tile."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    acc = torch.zeros([n, channels, plane], dtype=torch.float32, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s]
        out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
        hl.atomic_add(acc, [tile_n, tile_c, tile_s], value.to(torch.float32))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_in_two_phases(x: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last``, then the doubled values over it."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    hl.barrier()
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1) * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_by_a_plane(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x`` in its own layout, every row scaled by an element of ``y``,
    which is contiguous along the tile of the rows."""
    out = torch.empty_like(x)
    for tile_n, tile_c, tile_s, tile_w in hl.tile(x.shape):
        scale = y[tile_n, tile_c, tile_s]
        out[tile_n, tile_c, tile_s, tile_w] = (
            x[tile_n, tile_c, tile_s, tile_w] * scale[:, :, :, None]
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_along_a_fourth_tile(y: torch.Tensor, width: hl.constexpr) -> torch.Tensor:
    """Every element of ``y`` plus the index along a new last dim of
    ``width``: no load has the store's four tiles."""
    n, channels, plane = y.shape
    out = torch.empty([n, channels, plane, width], dtype=y.dtype, device=y.device)
    for tile_n, tile_c, tile_s, tile_w in hl.tile([n, channels, plane, width]):
        value = y[tile_n, tile_c, tile_s]
        out[tile_n, tile_c, tile_s, tile_w] = (
            value[:, :, :, None] + tile_w.index[None, None, None, :]
        ).to(y.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_layouts_summed_in_fp64(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x`` plus the channels-last ``y``, stored as fp64 in ``x``'s
    layout."""
    n, channels, plane = x.shape
    out = torch.empty([n, channels, plane], dtype=torch.float64, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        total = x[tile_n, tile_c, tile_s] + y[tile_n, tile_s, tile_c].permute(0, 2, 1)
        out[tile_n, tile_c, tile_s] = total.to(torch.float64)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stacked_columns(dev_ptrs: torch.Tensor, example: torch.Tensor) -> torch.Tensor:
    """The tensors a stack tensor names, one per row of the output."""
    count = hl.specialize(dev_ptrs.size(0))
    length = example.size(0)
    out = torch.empty(count, length, dtype=example.dtype, device=dev_ptrs.device)
    for tile in hl.tile(length):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        out[:, tile] = tensors[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_both_ways(x: torch.Tensor) -> torch.Tensor:
    """Sums of two elements of each row of ``x``, stored along both tiles
    of the square they fill."""
    n, k = x.shape
    out = torch.empty([n, k, k], dtype=x.dtype, device=x.device)
    for tile_n, tile_a, tile_b in hl.tile([n, k, k]):
        value = x[tile_n, tile_a][:, :, None] + x[tile_n, tile_b][:, None, :]
        out[tile_n, tile_a, tile_b] = value
        out[tile_n, tile_b, tile_a] = value.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_in_place(x: torch.Tensor, flip: hl.constexpr) -> torch.Tensor:
    """``x`` of as many channels as positions stored channels-last into
    itself (``flip``) or, with its sign flipped, as it was loaded, beside a
    channels-last copy."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s]
        if flip:
            x[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
        else:
            out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
            x[tile_n, tile_c, tile_s] = -value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_masked(x: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` with an extra mask on the store."""
    n, channels, plane = x.shape
    out = torch.zeros([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        hl.store(out, [tile_n, tile_s, tile_c], value, extra_mask=value > 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_masked_positions(
    x: torch.Tensor, keep: hl.constexpr
) -> torch.Tensor:
    """``_to_channels_last`` with an extra mask on the store that keeps the
    first ``keep`` positions: a mask of tile indexes, which computes nothing
    of the values."""
    n, channels, plane = x.shape
    out = torch.zeros([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        kept = (tile_s.index < keep)[None, :, None]
        hl.store(out, [tile_n, tile_s, tile_c], value, extra_mask=kept)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_masked_load(
    x: torch.Tensor, keep: hl.constexpr
) -> torch.Tensor:
    """``_from_channels_last`` with an extra mask on the load: the first
    ``keep`` channels, zeros for the others."""
    n, plane, channels = x.shape
    out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        kept = (tile_c.index < keep)[None, None, :]
        value = hl.load(x, [tile_n, tile_s, tile_c], extra_mask=kept)
        out[tile_n, tile_c, tile_s] = value.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_literal_mask(
    x: torch.Tensor, mask: hl.constexpr
) -> torch.Tensor:
    """``_from_channels_last`` with ``mask`` written for the load's extra
    mask: a literal (``True``, ``False``), or none."""
    n, plane, channels = x.shape
    out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        value = hl.load(x, [tile_n, tile_s, tile_c], extra_mask=mask)
        out[tile_n, tile_c, tile_s] = value.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_copy_literal_mask(x: torch.Tensor, mask: hl.constexpr) -> torch.Tensor:
    """A transposed copy in two tiles, with ``mask`` written for the load's
    extra mask: a literal (``True``, ``False``), or none."""
    rows, cols = x.shape
    out = torch.empty([cols, rows], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        value = hl.load(x, [tile_r, tile_c], extra_mask=mask)
        out[tile_c, tile_r] = value.permute(1, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_padded(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    """``_from_channels_last`` into rows zero-padded by ``pad`` positions:
    the load's mask keeps the positions the activation has, which the tile
    of the store's contiguous dim indexes (better-benchmark's
    ``transpose_key_pad_tokens``, ``pointwise_2db21af13668``)."""
    n, plane, channels = x.shape
    out = torch.empty([n, channels, plane + pad], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane + pad, channels]):
        kept = (tile_s.index < plane)[None, :, None]
        value = hl.load(x, [tile_n, tile_s, tile_c], extra_mask=kept)
        out[tile_n, tile_c, tile_s] = torch.where(kept, value, 0.0).permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_per_channel_tile(x: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` with the batch and position tiles in a loop of
    their own under the channel tiles."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(channels):
        for tile_n, tile_s in hl.tile([n, plane]):
            out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_under_a_loop(x: torch.Tensor, rounds: torch.Tensor) -> torch.Tensor:
    """``_to_channels_last`` with its three tiles in a loop under another
    tile's (one copy per tile of ``rounds``)."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for _tile_r in hl.tile(rounds.size(0)):
        for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
            out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_window(
    x: torch.Tensor, out: torch.Tensor, begin: hl.constexpr, end: hl.constexpr
) -> torch.Tensor:
    """``_channels_last_into`` for the channels from ``begin`` to ``end``."""
    n, _, plane = x.shape
    for tile_n, tile_c, tile_s in hl.tile([0, begin, 0], [n, end, plane]):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_window(
    x: torch.Tensor, out: torch.Tensor, begin: hl.constexpr, end: hl.constexpr
) -> torch.Tensor:
    """The reverse copy for the channels from ``begin`` to ``end``."""
    n, plane, _ = x.shape
    for tile_n, tile_s, tile_c in hl.tile([0, 0, begin], [n, plane, end]):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_s, tile_c].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_shifted_store(
    x: torch.Tensor, out: torch.Tensor, lane: hl.constexpr
) -> torch.Tensor:
    """``_channels_last_into`` through a store subscript that adds a scalar
    to a tile's index: 16 channels into the rows of ``out`` (``lane``), or
    two rows down."""
    n, channels, plane = x.shape
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        if lane:
            out[tile_n, tile_s, tile_c.index + 16] = value
        else:
            out[tile_n, tile_s.index + 2, tile_c] = value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_shifted_load(
    x: torch.Tensor, out: torch.Tensor, lane: hl.constexpr
) -> torch.Tensor:
    """The reverse copy through a load subscript that adds a scalar to a
    tile's index: of the channels of ``x`` from 16 on (``lane``), or of its
    rows from two down."""
    n, channels, plane = out.shape
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        if lane:
            value = x[tile_n, tile_s, tile_c.index + 16]
        else:
            value = x[tile_n, tile_s.index + 2, tile_c]
        out[tile_n, tile_c, tile_s] = value.permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_wide_channel_tiles(
    x: torch.Tensor, smallest: hl.constexpr
) -> torch.Tensor:
    """``_to_channels_last`` with channel tiles of ``smallest`` or more."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    block_c = hl.register_block_size(smallest, 2048)
    for tile_n, tile_c, tile_s in hl.tile(
        [n, channels, plane], block_size=[None, block_c, None]
    ):
        out[tile_n, tile_s, tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _nchw_to_nhwc(x: torch.Tensor) -> torch.Tensor:
    """The same layout change over four tiles."""
    n, channels, height, width = x.shape
    out = torch.empty([n, height, width, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_h, tile_w in hl.tile([n, channels, height, width]):
        out[tile_n, tile_h, tile_w, tile_c] = x[tile_n, tile_c, tile_h, tile_w].permute(
            0, 2, 3, 1
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_n, tile_c, tile_s in hl.tile(x.shape):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_c, tile_s] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_keys(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    """``[B, heads, D, S]`` contiguous along ``D`` (a view of ``[B, S, heads,
    D]``) copied into rows of ``S + pad`` positions, zero in the padding:
    better-benchmark's ``transpose_key_pad_tokens``
    (``pointwise_2db21af13668``)."""
    batch, heads, dim, seq = x.shape
    out = torch.empty([batch, heads, dim, seq + pad], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_d, tile_s in hl.tile([batch, heads, dim, seq + pad]):
        kept = (tile_s.index < seq)[None, None, None, :]
        value = hl.load(x, [tile_b, tile_h, tile_d, tile_s], extra_mask=kept)
        out[tile_b, tile_h, tile_d, tile_s] = torch.where(kept, value, 0.0)
    return out


def _keys(
    batch: int, heads: int, dim: int, seq: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """The argument of ``_padded_keys``: ``[batch, heads, dim, seq]``."""
    return torch.empty(batch, seq, heads, dim, dtype=dtype).permute(0, 2, 3, 1)


def _rows_of_a_wider_buffer(
    batch: int,
    rows: int,
    columns: int,
    *,
    gap: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """A ``[batch, rows, columns]`` view whose batch elements lie ``gap``
    elements apart in a wider buffer: the strides inside a batch element
    are a contiguous tensor's, the batch dim's is the caller's."""
    size = rows * columns
    buffer = torch.empty(batch, size + gap, dtype=dtype)
    return buffer[:, :size].view(batch, rows, columns)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_keys_through_fp32(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    """``_padded_keys`` with the conversions of better-benchmark's port: the
    loaded value goes to fp32 for the selection and back."""
    batch, heads, dim, seq = x.shape
    out = torch.empty([batch, heads, dim, seq + pad], dtype=x.dtype, device=x.device)
    for tile_b, tile_h, tile_d, tile_s in hl.tile([batch, heads, dim, seq + pad]):
        kept = (tile_s.index < seq)[None, None, None, :]
        value = hl.load(x, [tile_b, tile_h, tile_d, tile_s], extra_mask=kept)
        value = torch.where(kept, value.to(torch.float32), 0.0)
        out[tile_b, tile_h, tile_d, tile_s] = value.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_of_gelu(x: torch.Tensor) -> torch.Tensor:
    """``_channels_last`` of ``gelu(x)``: a layout change that computes."""
    n, channels, plane = x.shape
    out = torch.empty([n, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels, plane]):
        value = torch.nn.functional.gelu(x[tile_n, tile_c, tile_s])
        out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
    return out


def _search(bound: BoundKernel) -> dict[str, tuple[object, ...]]:
    """The fields of the search space with what the search tries of each."""
    return {
        cast("str", row[0]): row[1:]
        for row in bound.config_spec.structural_fingerprint()
    }


def _batched_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The single-axis seeds of a batched layout change: default store policy,
    loop order set, and exactly one vectorized axis."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_store_policy") == "default"
        and "loop_orders" in seed.config
        and sum(1 for w in seed.config.get("cute_vector_widths", ()) if w > 1) == 1
    ]


def _is_tile_through_smem(seed: helion.Config) -> bool:
    """Whether ``seed`` is a tile of ``_staged_tile_seeds``: a thread with neighbours
    along y stores single values, and one with packets of x strides over y."""
    layouts = seed.config.get("cute_lane_layouts", ())
    packets = max(seed.config.get("cute_vector_widths", (1,))) > 1
    return bool(
        seed.config.get("cute_staged_load")
        and "blocked" in layouts
        and ("strided" in layouts) is packets
    )


def _tiles_through_smem(bound: BoundKernel) -> list[list[int]]:
    """The threads of the seeds whose tile goes through a shared-memory image."""
    return [
        seed.config["num_threads"]
        for seed in bound.config_spec.compiler_seed_configs
        if _is_tile_through_smem(seed)
    ]


def test_an_element_that_the_wrapper_takes_costs_no_seed() -> None:
    # Nothing has asked for the input behind ``scale`` before the seeds do, and that
    # needs the host function: without one the kernel lost all seeds of this file.
    x = torch.empty(4, 48, 96, dtype=torch.bfloat16)
    scales = torch.empty(3, dtype=torch.bfloat16)
    with cpu_render_target():
        plain = cpu_bind(_from_channels_last, (x,))
        scaled = cpu_bind(_from_channels_last_scaled, (x, scales))
        assert _batched_seeds(plain)
        assert _batched_seeds(scaled) == _batched_seeds(plain)
        assert _tiles_through_smem(plain)
        assert not _tiles_through_smem(scaled)


def _direct_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """All other seeds of the heuristic, those behind the other families' too."""
    host = bound.host_function
    assert host is not None
    bound.config_spec.seeds.later_seeds = []
    with bound.env:
        seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
            bound.env, host.device_ir
        )
    seeds += bound.config_spec.seeds.later_seeds
    return [dict(seed.config) for seed in seeds if not _is_tile_through_smem(seed)]


def _register_transpose_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The 2D register-tile transpose seeds: default store policy, loop order
    set, and two vectorized axes (both load and store contiguous dims)."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_store_policy") == "default"
        and "loop_orders" in seed.config
        and sum(1 for w in seed.config.get("cute_vector_widths", ()) if w > 1) == 2
    ]


def _seeds(bound: BoundKernel, packet: int) -> list[dict[str, object]]:
    """The seeds with 64 threads along the columns, two along the rows and
    ``packet``-row vectors."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("num_threads") == [2, 64]
        and seed.config.get("cute_vector_widths") == [packet, 1]
    ]


def _load_packet_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The seeds with the packets on the load's tile: the only ones that
    name a loop order and strided lanes on that tile alone (the store-packet
    seeds stride both) without a store policy (the batched ones) or a
    CTAs-per-SM minimum (the wide-row seeds of the pointwise heuristic),
    and no tile through shared memory (``_is_tile_through_smem``).
    The pointwise heuristic's row tiles name a loop order and no lane
    layouts."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if "loop_orders" in seed.config
        and sorted(seed.config.get("cute_lane_layouts", ())) == ["blocked", "strided"]
        and not {"cute_store_policy", "cute_min_blocks_per_mp"} & set(seed.config)
        and not _is_tile_through_smem(seed)
    ]


def _padded_rows(cols: int, rows: int, dtype: torch.dtype) -> torch.Tensor:
    """A ``[cols, rows]`` view of a buffer whose rows are padded to a
    multiple of 16 elements, as the port's ``out_t`` is."""
    return torch.empty(cols, rows + (-rows) % 16, dtype=dtype)[:, :rows]


@pytest.mark.parametrize("transpose_first", [True, False])
def test_bf16_seeds_give_the_threads_packets_of_rows(transpose_first: bool) -> None:
    """With either store first.  Stored first, the padded copy is transposed
    against ``out_t`` as well; the seeds follow ``out_t``, the store the load
    disagrees with, and do not run the threads along the rows, where every
    warp load would read rows apart."""
    args = (torch.empty(4096, 8189, dtype=torch.bfloat16), 8192, transpose_first)
    with cpu_render_target():
        bound = cpu_bind(_pad_and_transpose, args)
        assert _NAME in bound.config_spec.autotuner_heuristics
        seeds = _seeds(bound, 16)
        # 32-byte packets of the rows, two threads per column, 64 threads
        # along the columns; four and two column lanes per thread.
        assert [seed["block_sizes"] for seed in seeds] == [[32, 256], [64, 128]]
        assert [seed["num_threads"] for seed in seeds] == [[2, 64], [2, 64]]
        assert [seed["cute_vector_widths"] for seed in seeds] == [[16, 1], [16, 1]]
        assert [seed["cute_lane_unroll"] for seed in seeds] == [4, 2]
        # Thread axis 0 along the columns: their tile leads the loop order,
        # and both tiles' lanes are strided.
        assert [seed["loop_orders"] for seed in seeds] == [[[1, 0]], [[1, 0]]]
        assert [seed["cute_lane_layouts"] for seed in seeds] == [["strided"] * 2] * 2
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
    # Every lane's loads issue before the stores.
    assert "_lane_unroll_loads_0" in code


def test_a_transposed_load_runs_the_threads_along_the_store_rows() -> None:
    """The store's other dim is its rows here: 64 threads along them, which
    lead the loop order, and the packets along its columns."""
    with cpu_render_target():
        bound = cpu_bind(
            _transposed_input_copy, (torch.empty(4096, 2048, dtype=torch.bfloat16),)
        )
        seeds = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("num_threads") == [64, 2]
            and not seed.config.get("cute_staged_load")
        ]
    assert [seed["block_sizes"] for seed in seeds] == [[256, 32], [128, 64]]
    assert [seed["cute_vector_widths"] for seed in seeds] == [[1, 16], [1, 16]]
    assert [seed["loop_orders"] for seed in seeds] == [[[0, 1]], [[0, 1]]]
    assert [seed["cute_lane_layouts"] for seed in seeds] == [["strided"] * 2] * 2


def test_fp32_seeds_hold_eight_rows_per_packet() -> None:
    with cpu_render_target():
        bound = cpu_bind(_scaled_transpose, (torch.randn(2048, 4096),))
        seeds = _seeds(bound, 8)
    assert [seed["block_sizes"] for seed in seeds] == [[16, 256], [32, 128]]
    assert [seed["cute_vector_widths"] for seed in seeds] == [[8, 1], [8, 1]]


def test_one_byte_seeds_take_the_widest_vector_the_spec_admits() -> None:
    # 32 one-byte rows would fill the 32-byte packet, but no vector width
    # reaches 32 elements: the seeds take 16, which the autotuner's transfer
    # keeps (a width of 32 would be an invalid config, dropped there).
    x = torch.randint(-8, 8, (2048, 4096), dtype=torch.int8)
    with cpu_render_target():
        bound = cpu_bind(_scaled_transpose, (x,))
        seeds = _seeds(bound, 16)
        generation = bound.config_spec.create_config_generation()
        transferred = [
            dict(config.config) for _, config in generation.seed_flat_config_pairs()
        ]
    assert [seed["block_sizes"] for seed in seeds] == [[64, 256], [128, 128]]
    for seed in seeds:
        assert any(seed.items() <= config.items() for config in transferred)


def test_a_wide_column_tile_keeps_the_largest_lane_unroll() -> None:
    """Column tiles of 2048 over 64 threads hold 32 lanes per thread, past
    the largest ``cute_lane_unroll`` factor: the seeds take 16, which the
    autotuner's transfer keeps (it turned 32 into 1, losing the
    loads-first lanes)."""
    with cpu_render_target():
        bound = cpu_bind(_wide_column_transpose, (torch.empty(1024, 8192),))
        # The registered block comes first in the config's lists.
        seeds = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("num_threads") == [64, 2]
        ]
        generation = bound.config_spec.create_config_generation()
        transferred = [
            dict(config.config) for _, config in generation.seed_flat_config_pairs()
        ]
    assert [seed["block_sizes"] for seed in seeds] == [[2048, 16], [2048, 32]]
    assert [seed["cute_lane_unroll"] for seed in seeds] == [16, 16]
    for seed in seeds:
        assert any(seed.items() <= config.items() for config in transferred)


def test_another_loops_tile_keeps_its_default_size() -> None:
    # The seeds size the transposed pair; the other loop's tile takes its
    # default (a seed with that slot left out was dropped).
    with cpu_render_target():
        bound = cpu_bind(
            _transpose_beside_a_row_loop,
            (torch.empty(2048, 4096), torch.empty(1000)),
        )
        default = bound.config_spec.default_config().config["block_sizes"]
        seeds = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_lane_layouts") == ["strided", "strided", "blocked"]
        ]
    assert [seed["block_sizes"] for seed in seeds] == [
        [16, 256, default[2]],
        [32, 128, default[2]],
    ]


def test_one_column_lane_per_thread_unrolls_nothing() -> None:
    # 32 columns over 32 threads: one column lane each, nothing to unroll.
    with cpu_render_target():
        bound = cpu_bind(
            _scaled_transpose, (torch.empty(256, 32, dtype=torch.bfloat16),)
        )
        seeds = [
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_lane_layouts") == ["strided"] * 2
        ]
    assert [seed["block_sizes"] for seed in seeds] == [[32, 32], [64, 32]]
    assert [seed["cute_lane_unroll"] for seed in seeds] == [1, 1]


def test_no_seeds_for_tiles_of_nested_loops() -> None:
    # No loop order spans both tiles, so the seeds could neither lead with
    # the column dim nor unroll lanes the two loops share.
    with cpu_render_target():
        bound = cpu_bind(_nested_transpose, (torch.empty(256, 512),))
        assert _NAME not in bound.config_spec.autotuner_heuristics


def test_packet_seeds_follow_the_branches_codegen_folds() -> None:
    """A branch is a graph of its own.  One on a block size is folded away
    when the code is generated, and the accesses under it keep their
    packets and their seeds; under one on a tensor's value or on a tile's
    begin the lowering loads and stores a tile's lanes one by one, and the
    seeds planted on a packet proof, the load-packet seed and the batched
    ones, are not planted.  (The store-packet seeds of a rank-2 store,
    which prove no packets, are planted under every branch.)"""
    bf16 = torch.bfloat16
    out_t = _padded_rows(256, 1001, bf16)
    x = torch.empty(1001, 256)
    wide = torch.empty(4, 96, 48, dtype=bf16)
    flag = torch.ones(1)
    with cpu_render_target():
        bound = cpu_bind(_cast_both_ways_if, (x, out_t, flag, "block size"))
        (seed,) = _load_packet_seeds(bound)
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        assert "block=(2, 32, 1)" in code
        assert code.count("cute.arch.load(") == 1
        bound = cpu_bind(_channels_last_if, (wide, flag, "block size"))
        seeds = _batched_seeds(bound)
        assert len(seeds) == 6
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1

        for predicate in ("tensor", "begin"):
            bound = cpu_bind(_cast_both_ways_if, (x, out_t, flag, predicate))
            assert len(_seeds(bound, 16)) == 2
            assert _load_packet_seeds(bound) == []
            bound = cpu_bind(_channels_last_if, (wide, flag, predicate))
            assert _NAME not in bound.config_spec.autotuner_heuristics


def test_no_seeds_without_a_transposed_store() -> None:
    with cpu_render_target():
        bound = cpu_bind(_copy, (torch.randn(256, 512),))
        assert _NAME not in bound.config_spec.autotuner_heuristics


def test_no_seeds_beside_a_row_broadcast() -> None:
    # ``scale`` has the store's rows on its contiguous dim, but it indexes
    # only the rows; an expanded column (strides (1, 0)) has them contiguous
    # too, and its other dim does not move: nothing in either kernel is
    # transposed.
    with cpu_render_target():
        for bound in (
            cpu_bind(_scale_rows, (torch.empty(256, 512), torch.empty(256))),
            cpu_bind(_copy, (torch.empty(256, 1).expand(256, 512),)),
        ):
            assert _NAME not in bound.config_spec.autotuner_heuristics


def test_a_load_that_takes_packets_seeds_two_packet_threads() -> None:
    """The shape of ``pointwise_52fe1925ccda``, small: fp32 ``[1001, 256]``
    cast to bf16 and stored as is and transposed, into rows of 1001 elements
    that no packet divides.  The load takes 32-byte packets of its rows, so
    one seed has two threads along them on thread axis 0 (their tile leads
    the loop order), each with four packets, the two threads' packets
    alternating (strided lanes), and 32 threads along the transposed rows.
    A bf16 load has 16 elements to the packet and tiles twice as long.  The
    other seeds keep their places: a twin whose load is one element into its
    storage, which no packet survives, has the same seeds but this one."""
    bf16 = torch.bfloat16
    out_t = _padded_rows(256, 1001, bf16)
    with cpu_render_target():
        bound = cpu_bind(_cast_both_ways, (torch.empty(1001, 256), out_t))
        (seed,) = _load_packet_seeds(bound)
        assert seed == {
            "block_sizes": [32, 64],
            "num_threads": [32, 2],
            "cute_vector_widths": [1, 8],
            "cute_lane_layouts": ["blocked", "strided"],
            "loop_orders": [[1, 0]],
        }
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        # Two packet threads on thread axis 0, 32 rows on axis 1; the load
        # and the untransposed store take packets.
        assert "block=(2, 32, 1)" in code
        assert code.count("cute.arch.load(") == 1
        assert code.count("_cute_store_u16_vec(") == 1

        seeds = [dict(s.config) for s in bound.config_spec.compiler_seed_configs]
        offset = torch.empty(1001 * 256 + 1)[1:].view(1001, 256)
        twin = cpu_bind(_cast_both_ways, (offset, out_t))
        assert _load_packet_seeds(twin) == []
        assert [s for s in seeds if s != seed] == [
            dict(s.config) for s in twin.config_spec.compiler_seed_configs
        ]

        bound = cpu_bind(_cast_both_ways, (torch.empty(1001, 256, dtype=bf16), out_t))
        (seed,) = _load_packet_seeds(bound)
        assert seed["block_sizes"] == [32, 128]
        assert seed["num_threads"] == [32, 2]
        assert seed["cute_vector_widths"] == [1, 16]


def test_a_load_packet_seed_beside_the_stores_packet_seeds() -> None:
    """Where the transposed rows take packets too (1024 elements), the
    store's seeds stay first and this one follows.  A store that only
    transposes gets it as well, and a transposed load beside a plain store
    has the packet threads along its rows, which are the store's columns."""
    with cpu_render_target():
        bound = cpu_bind(
            _cast_both_ways,
            (torch.empty(1024, 256), torch.empty(256, 1024, dtype=torch.bfloat16)),
        )
        seeds = [dict(s.config) for s in bound.config_spec.compiler_seed_configs]
        (seed,) = _load_packet_seeds(bound)
        store_seeds = _seeds(bound, 16)
        assert len(store_seeds) == 2
        assert [seeds.index(s) for s in store_seeds] == [
            seeds.index(seed) - 2,
            seeds.index(seed) - 1,
        ]

        bound = cpu_bind(_scaled_transpose, (torch.randn(2048, 4096),))
        (seed,) = _load_packet_seeds(bound)
        assert seed["block_sizes"] == [32, 64]
        assert seed["num_threads"] == [32, 2]

        bound = cpu_bind(
            _transposed_input_copy, (torch.empty(4096, 2048, dtype=torch.bfloat16),)
        )
        (seed,) = _load_packet_seeds(bound)
        assert seed == {
            "block_sizes": [128, 32],
            "num_threads": [2, 32],
            "cute_vector_widths": [16, 1],
            "cute_lane_layouts": ["strided", "blocked"],
            "loop_orders": [[0, 1]],
        }


def test_larger_smallest_blocks_take_more_packets_and_rows() -> None:
    """The seed's tiles are the search's: a smallest block of 256 columns
    gives each of the two packet threads 16 packets, one of 64 or 256 rows
    that many threads along them, and one of 512 rows, which would be 1024
    threads, no seed."""
    x = torch.empty(2048, 2048)
    out_t = torch.empty(2048, 2048, dtype=torch.bfloat16)
    with cpu_render_target():
        for rows_low, cols_low, sizes in (
            (64, 256, [64, 256]),
            (256, 64, [256, 64]),
            (512, 64, None),
        ):
            bound = cpu_bind(_cast_both_ways_in_blocks, (x, out_t, rows_low, cols_low))
            seeds = _load_packet_seeds(bound)
            if sizes is None:
                assert seeds == []
                continue
            (seed,) = seeds
            assert seed["block_sizes"] == sizes
            assert seed["num_threads"] == [sizes[0], 2]
            assert seed["cute_vector_widths"] == [1, 8]


def test_no_load_packet_seed_for_tiles_smaller_than_the_seeds() -> None:
    """The largest block of a tile is its extent rounded up to a power of
    two: 32 fp32 columns hold four of the seed's eight packets, 64 bf16
    columns likewise, and 16 rows half its threads.  40 columns and 17 rows
    get the seed's blocks, as partial tiles."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        for x in (
            torch.empty(1001, 32),
            torch.empty(1001, 64, dtype=bf16),
            torch.empty(16, 256),
        ):
            rows, cols = x.shape
            bound = cpu_bind(_cast_both_ways, (x, _padded_rows(cols, rows, bf16)))
            assert _NAME in bound.config_spec.autotuner_heuristics
            assert _load_packet_seeds(bound) == []
        bound = cpu_bind(
            _cast_both_ways, (torch.empty(17, 40), _padded_rows(40, 17, bf16))
        )
        (seed,) = _load_packet_seeds(bound)
        assert seed["block_sizes"] == [32, 64]


def test_load_packet_seeds_need_packets_the_lowering_proves() -> None:
    """The conditions of the batched seeds' packets, for the loads a rank-2
    store transposes; the heuristic's other seeds do not depend on them.
    Every refusal has a twin beside it that differs in the one condition and
    gets the seed."""
    bf16 = torch.bfloat16
    out_t = _padded_rows(256, 1001, bf16)
    x = torch.empty(1001, 256)
    offset = torch.empty(1001 * 256 + 1)[1:].view(1001, 256)
    with cpu_render_target():
        for kernel, args in (
            # Packets are bf16, fp16 and fp32.
            (
                _cast_both_ways,
                (x.to(torch.int32), _padded_rows(256, 1001, torch.int32)),
            ),
            (_cast_both_ways, (x.double(), out_t)),
            # Rows of 250 elements, which end inside a packet, as does a
            # tile of the first 252 of 256.
            (_cast_both_ways, (torch.empty(1001, 250), _padded_rows(250, 1001, bf16))),
            (_cast_window_both_ways, (x, out_t, 0, 252)),
            # Tiles that begin four elements into a packet.
            (_cast_window_both_ways, (x, out_t, 4, 252)),
            # A base one element into its storage, and rows 260 elements
            # apart: packets off their alignment.
            (_cast_both_ways, (offset, out_t)),
            (_cast_both_ways, (torch.empty(1001, 260)[:, :256], out_t)),
            # A mask computed from the packets' tile is not proven uniform
            # over a packet, nor a scalar added to the tile's index along
            # the rows a multiple of it.
            (_pad_and_transpose, (x, 256, True)),
            (_shifted_cast_both_ways, (torch.empty(1001, 264), out_t, True)),
            # No static extent to prove the packets on.
            (_cast_both_ways_dynamic, (x, out_t)),
            # A tile stored both ways that nothing loads.
            (_index_sums_both_ways, (_padded_rows(256, 1001, torch.float32),)),
            # The store of the tile the other way round takes no packets: a
            # base one element into its storage, an extra mask.
            (
                _cast_into_both,
                (
                    x,
                    out_t,
                    torch.empty(1001 * 256 + 1, dtype=bf16)[1:].view(1001, 256),
                    False,
                ),
            ),
            (_cast_into_both, (x, out_t, torch.empty(1001, 256, dtype=bf16), True)),
            # An access of the two tiles under a branch on a tensor's value,
            # a graph of its own, where the lowering takes no packets: the
            # load, the stores, or the transposed store and its load beside
            # a copy whose load sits in the loop.
            (_cast_both_ways_of_a_branch_load, (x, out_t, torch.ones(1))),
            (_cast_both_ways_into_a_branch, (x, out_t, torch.ones(1))),
            (_transpose_beside_a_copy, (x, x.clone(), out_t, torch.ones(1), True)),
            # Not pointwise: beside a reduction of the tile's lanes the
            # seed's config does not render.
            (_transpose_beside_row_sums, (x, out_t)),
            # The CTA is not the pair's alone: the threads of a reduction
            # dim or of the untiled dim of whole rows take thread axis 0,
            # and another root loop's the place of the two packet threads.
            (_cast_both_ways_beside_a_reduction, (x, torch.empty(1001, 64), out_t)),
            (_cast_both_ways_beside_rows, (x, torch.empty(1001, 8), out_t)),
            (
                _transpose_beside_a_row_loop,
                (torch.empty(2048, 4096), torch.empty(1000)),
            ),
            # A store into a tensor the kernel loads: transposed into
            # itself, which the code generator refuses, also for a tensor
            # the store does not transpose; and as it was loaded, which
            # renders the layout and is declined on purpose (no in-place
            # kernel was measured).
            (_transpose_in_place, (torch.empty(1024, 1024), True)),
            (
                _transpose_beside_a_flip,
                (
                    torch.empty(1024, 1024),
                    torch.empty(1024, 1024, dtype=bf16),
                    torch.empty(1024, 1024),
                ),
            ),
            (_transpose_in_place, (torch.empty(1024, 1024), False)),
            # Two loads: packets of 8 and of 16 elements, and one load that
            # takes none.
            (_sum_both_ways, (x, x.to(bf16), out_t)),
            (_sum_both_ways, (x, offset, out_t)),
        ):
            bound = cpu_bind(kernel, args)
            assert _NAME in bound.config_spec.autotuner_heuristics
            assert _load_packet_seeds(bound) == []

        # Before SM100 a packet is 16 bytes at most.
        bound = cpu_bind(_cast_both_ways, (x, out_t), capability=(9, 0))
        assert _load_packet_seeds(bound) == []

        for kernel, args in (
            (_cast_into_both, (x, out_t, torch.empty(1001, 256, dtype=bf16), False)),
            (_cast_window_both_ways, (x, out_t, 8, 248)),
            (_cast_both_ways, (torch.empty(1001, 264)[:, :256], out_t)),
            # A scalar added to the index of the other tile moves no packet.
            (_shifted_cast_both_ways, (torch.empty(1002, 256), out_t, False)),
            (_sum_both_ways, (x, x, out_t)),
            (_transpose_beside_a_copy, (x, x.clone(), out_t, torch.ones(1), False)),
            # A load with the store's tile contiguous is not one the store
            # transposes: its packets are not asked for.
            (_sum_of_both_layouts, (x, torch.empty(256, 1001), out_t)),
        ):
            bound = cpu_bind(kernel, args)
            (seed,) = _load_packet_seeds(bound)
            assert seed["cute_vector_widths"] == [1, 8]
            # The layout the seed names: two packet threads, packet loads.
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            assert "block=(2, 32, 1)" in code
            assert "cute.arch.load(" in code


def _table_args(dtype: torch.dtype, mask: int) -> tuple[object, ...]:
    """``_pad_transposed_table`` on the permuted view of a ``[1001, 256]``
    table, padded to 1008 columns."""
    return (
        torch.empty(1001, 256, dtype=dtype).permute(1, 0),
        torch.empty(1008, dtype=torch.int32),
        torch.empty(256, dtype=torch.int32),
        1008,
        mask,
    )


@pytest.mark.parametrize("mask", [0, 1, 2, 3])
def test_a_mask_over_the_stores_tile_keeps_the_load_packet_seed(mask: int) -> None:
    """The shape of ``pointwise_644fa7675014``, small: the permuted view of a
    bf16 ``[1001, 256]`` table padded to 1008 columns.  The load's mask
    keeps the table's columns: it reads the tile of the store's contiguous
    dim and nothing of the tile the load has contiguous, so it is one value
    over each packet of the load, the lowering keeps the packets, and the
    kernel gets the load-packet seed: two packet threads along the load's
    tile, four 32-byte packets each, 32 threads along the padded rows.
    However the mask is built from the columns: a ``[1, tile_c]`` tensor, a
    ``[tile_c]`` one, with a flag loaded per column (an element load of its
    own beside the packet), or with a bound that moves with the tile's
    begin.  An fp32 table has 8 elements to the packet and tiles half as
    long."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        bound = cpu_bind(_pad_transposed_table, _table_args(bf16, mask))
        (seed,) = _load_packet_seeds(bound)
        assert seed == {
            "block_sizes": [128, 32],
            "num_threads": [2, 32],
            "cute_vector_widths": [16, 1],
            "cute_lane_layouts": ["strided", "blocked"],
            "loop_orders": [[0, 1]],
        }
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        # Two packet threads on thread axis 0, 32 padded rows on axis 1; the
        # table is loaded in packets, under the mask, and in no other way.
        assert "block=(2, 32, 1)" in code
        assert code.count("cute.arch.load(xt.iterator + ") == 1
        assert "(xt.iterator + " not in code.replace(
            "cute.arch.load(xt.iterator + ", ""
        )
        assert code.count(".load()") == (1 if mask == 2 else 0)

        bound = cpu_bind(_pad_transposed_table, _table_args(torch.float32, mask))
        (seed,) = _load_packet_seeds(bound)
        assert seed["block_sizes"] == [64, 32]
        assert seed["num_threads"] == [2, 32]
        assert seed["cute_vector_widths"] == [8, 1]


@pytest.mark.parametrize("mask", [4, 5, 6, 7])
def test_a_mask_computed_from_the_loads_tile_gets_no_load_packet_seed(
    mask: int,
) -> None:
    """A seed does not prove a mask that is computed from the tile of the
    load's contiguous dim uniform over a packet, whatever the lowering makes
    of it at a given extent: a term over the tile's index, a flag loaded per
    row, a bound that moves with the tile's begin (the mask tensor has the
    columns' shape and reads the tile through a scalar), a tensor created
    with the tile's size.  The kernel keeps its other seeds: with the
    tile's index in the mask they are the seeds of the twin whose mask
    reads the columns alone, but that one."""
    with cpu_render_target():
        bound = cpu_bind(_pad_transposed_table, _table_args(torch.bfloat16, mask))
        assert _NAME in bound.config_spec.autotuner_heuristics
        assert _load_packet_seeds(bound) == []
        if mask == 4:
            twin = cpu_bind(_pad_transposed_table, _table_args(torch.bfloat16, 0))
            (seed,) = _load_packet_seeds(twin)
            assert [
                dict(s.config) for s in bound.config_spec.compiler_seed_configs
            ] == [
                dict(s.config)
                for s in twin.config_spec.compiler_seed_configs
                if dict(s.config) != seed
            ]


@pytest.mark.parametrize("mask", [True, False])
def test_a_literal_mask_counts_as_a_mask_of_the_load(mask: bool) -> None:
    """A literal written for a load's ``extra_mask`` is no node of the graph:
    it stays the Python value among the load's arguments, and the seeds have
    nothing to follow.  It counts as a mask (the load's lowering takes a
    mask tensor only, so no config of such a kernel renders and a seed would
    prove nothing about it).  A bf16 ``[1001, 256]`` copied transposed, into
    rows that no packet divides, keeps the heuristic and every seed of the
    copy without a mask but the load-packet seed.  Reading the literal as a
    node raised inside the guard that drops a heuristic, and the kernel lost
    the heuristic's seeds without a word."""
    x = torch.empty(1001, 256, dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(_transposed_copy_literal_mask, (x, mask))
        assert _NAME in bound.config_spec.autotuner_heuristics
        assert _load_packet_seeds(bound) == []
        twin = cpu_bind(_transposed_copy_literal_mask, (x, None))
        (seed,) = _load_packet_seeds(twin)
        assert seed["cute_vector_widths"] == [1, 16]
        assert [dict(s.config) for s in bound.config_spec.compiler_seed_configs] == [
            dict(s.config)
            for s in twin.config_spec.compiler_seed_configs
            if dict(s.config) != seed
        ]


@pytest.mark.parametrize("mask", [0, 3, 5])
def test_a_mask_from_another_graph_over_the_stores_tile_keeps_the_seed(
    mask: int,
) -> None:
    """The load and its mask need not share a graph.  A mask over the
    columns that is computed before a branch codegen folds away, the load
    under it, one branch down or two, reaches the load's graph as a capture;
    one that such a branch rebinds, with a flag loaded per column, reaches
    the load after it as the branch's result.  Neither reads the tile the
    load has contiguous: the kernel gets the load-packet seed and its config
    loads the table in packets."""
    with cpu_render_target():
        bound = cpu_bind(
            _pad_transposed_table_in_branches, _table_args(torch.bfloat16, mask)
        )
        (seed,) = _load_packet_seeds(bound)
        assert seed["block_sizes"] == [128, 32]
        assert seed["num_threads"] == [2, 32]
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        assert code.count("cute.arch.load(xt.iterator + ") == 1
        assert "(xt.iterator + " not in code.replace(
            "cute.arch.load(xt.iterator + ", ""
        )


@pytest.mark.parametrize("mask", [1, 2, 4, 6])
def test_a_mask_from_another_graph_that_reads_the_loads_tile_gets_no_seed(
    mask: int,
) -> None:
    """What a mask reads is followed out of the load's graph.  Computed
    before a folded branch from the index of the tile the load has
    contiguous, or from a flag loaded per row (the load in the ``else``),
    it is a capture of the branch, and the seed's config would load the
    table element by element; two branches up, moving with the tile's
    begin, it is a capture of a capture.  Rebound under a branch to move
    with the tile's begin, it is the branch's result.  None gets the
    load-packet seed, as the same masks get none in the load's own graph
    (``test_a_mask_computed_from_the_loads_tile_gets_no_load_packet_seed``)."""
    with cpu_render_target():
        bound = cpu_bind(
            _pad_transposed_table_in_branches, _table_args(torch.bfloat16, mask)
        )
        assert _NAME in bound.config_spec.autotuner_heuristics
        assert _load_packet_seeds(bound) == []
        if mask in (1, 2):
            twin = cpu_bind(
                _pad_transposed_table_in_branches, _table_args(torch.bfloat16, 0)
            )
            (seed,) = _load_packet_seeds(twin)
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            assert "cute.arch.load(xt.iterator + " not in code


@pytest.mark.parametrize("scalar", [0, 1, 2, 3])
def test_a_mask_built_from_a_tile_scalar_of_another_graph(scalar: int) -> None:
    """A tile's begin (its end, extent, count and id likewise) is a symbol
    of its own, and a graph that did not compute it reads it without an
    input: a bound that moves with the begin of the load's tile, computed
    before a folded branch as an integer or as a comparison, reaches the
    mask under the branch that way (as a float it is a capture of the
    branch) and still counts as reading the tile, so the load gets no
    load-packet seed.  The begin of the store's tile keeps the seed, whose
    config loads the table in packets."""
    with cpu_render_target():
        bound = cpu_bind(
            _pad_transposed_table_by_a_tile_scalar,
            (torch.empty(1001, 256, dtype=torch.bfloat16).permute(1, 0), 1008, scalar),
        )
        assert _NAME in bound.config_spec.autotuner_heuristics
        seeds = _load_packet_seeds(bound)
        if scalar != 3:
            assert seeds == []
            return
        (seed,) = seeds
        assert seed["num_threads"] == [2, 32]
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        assert code.count("cute.arch.load(xt.iterator + ") == 1


def test_a_new_axis_leaves_a_shifted_subscript_on_its_dim() -> None:
    """Behind a new axis a subscript is one position past the dim it
    indexes (``x[None, tile_r, tile_c.index + 1]``), and the access's fact
    names the dims.  The load's packets are asked of the subscript on its
    contiguous dim, as without the new axis: a scalar added there gets no
    load-packet seed, one added to the other tile's index gets the seed and
    its layout."""
    out_t = _padded_rows(256, 1001, torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(
            _shifted_cast_both_ways_under_a_new_axis,
            (torch.empty(1001, 264), out_t, True),
        )
        assert _NAME in bound.config_spec.autotuner_heuristics
        assert _load_packet_seeds(bound) == []

        bound = cpu_bind(
            _shifted_cast_both_ways_under_a_new_axis,
            (torch.empty(1002, 256), out_t, False),
        )
        (seed,) = _load_packet_seeds(bound)
        assert seed["cute_vector_widths"] == [1, 8]
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
        assert "block=(2, 32, 1)" in code
        assert "cute.arch.load(" in code


def test_the_load_packet_seed_leaves_the_search_space_as_it_was() -> None:
    """The seed opens no knob: a load it declines (one element into its
    storage) has the search space of one it serves."""
    out_t = _padded_rows(256, 1001, torch.bfloat16)
    with cpu_render_target():
        served = cpu_bind(_cast_both_ways, (torch.empty(1001, 256), out_t))
        declined = cpu_bind(
            _cast_both_ways, (torch.empty(1001 * 256 + 1)[1:].view(1001, 256), out_t)
        )
        assert len(_load_packet_seeds(served)) == 1
        assert _load_packet_seeds(declined) == []
        assert (
            served.config_spec.structural_fingerprint()
            == declined.config_spec.structural_fingerprint()
        )


def test_a_batched_layout_change_stores_whole_sectors() -> None:
    """NCHW to channels-last: the store has the channels contiguous, the load
    the positions.  Every thread stores one packet of channels and loads it
    at one position; the channel threads lead the thread order.  (Rows of 50
    positions hold no packets of the load.)"""
    with cpu_render_target():
        bound = cpu_bind(
            _channels_last, (torch.empty(4, 96, 50, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        assert _NAME in spec.autotuner_heuristics
        seeds = _batched_seeds(bound)
        # 32-byte packets on two threads beside 16 and 32 positions, 16-byte
        # packets on four threads beside 8; the batch tile at its smallest
        # block (a 4-image batch is searched from 1).
        assert [seed["block_sizes"] for seed in seeds] == [
            [1, 32, 16],
            [1, 32, 32],
            [1, 32, 8],
        ]
        assert [seed["num_threads"] for seed in seeds] == [
            [1, 2, 16],
            [1, 2, 32],
            [1, 4, 8],
        ]
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 16, 1],
            [1, 16, 1],
            [1, 8, 1],
        ]
        for seed in seeds:
            assert seed["loop_orders"] == [[1, 2, 0]]
            assert seed["cute_lane_layouts"] == ["blocked"] * 3
            # No loads-first unroll: one packet per thread has nothing to
            # unroll, and the knob stays closed where only these seeds fire.
            assert "cute_lane_unroll" not in seed
        generation = spec.create_config_generation()
        transferred = [
            dict(config.config) for _, config in generation.seed_flat_config_pairs()
        ]
        for seed in seeds:
            assert any(seed.items() <= config.items() for config in transferred)
        # Each seed's thread stores its packet with one flush: a 32-byte one
        # and a 16-byte one.
        for seed, lanes in ((seeds[0], 16), (seeds[2], 8)):
            code = bound.to_code(spec.normalized_config(helion.Config(**seed)))
            assert code.count("_cute_store_u16_vec(") == 1
            assert f"cutlass.range_constexpr({lanes})" in code
            assert "_lane_unroll_loads_" not in code


def test_a_store_that_takes_no_packets_gets_packets_of_the_load() -> None:
    """Channels-last to NCHW with 49 positions: the stored rows hold no
    packet, the loaded rows of 96 channels do.  Every thread loads one
    packet of channels and stores it at one position; a warp of position
    threads leads the thread order, so each scalar store of a warp writes 32
    consecutive positions."""
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last, (torch.empty(4, 49, 96, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        assert _NAME in spec.autotuner_heuristics
        seeds = _batched_seeds(bound)
        # 32 position threads beside one and two threads of 32-byte packets
        # and two of 16-byte ones, plus 64 position threads beside two of
        # 32-byte packets for rows > 32 elements.
        assert [seed["block_sizes"] for seed in seeds] == [
            [1, 32, 16],
            [1, 32, 32],
            [1, 32, 16],
            [2, 64, 32],
        ]
        assert [seed["num_threads"] for seed in seeds] == [
            [1, 32, 1],
            [1, 32, 2],
            [1, 32, 2],
            [2, 64, 2],
        ]
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 16],
            [1, 1, 16],
            [1, 1, 8],
            [1, 1, 16],
        ]
        # The store's contiguous tile, the positions, leads here too.
        assert [seed["loop_orders"] for seed in seeds] == [[[1, 2, 0]]] * 4
        generation = spec.create_config_generation()
        transferred = [
            dict(config.config) for _, config in generation.seed_flat_config_pairs()
        ]
        for seed in seeds:
            assert any(seed.items() <= config.items() for config in transferred)
        code = bound.to_code(spec.normalized_config(helion.Config(**seeds[0])))
        assert code.count("cute.arch.load(") == 1
        assert "cutlass.range_constexpr(16)" in code
        assert "_cute_store_u16_vec(" not in code

        # Before SM100 the 16-byte packets alone (32- and 64-position wide-store).
        bound = cpu_bind(
            _from_channels_last,
            (torch.empty(4, 49, 96, dtype=torch.bfloat16),),
            capability=(9, 0),
        )
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 8],
            [1, 1, 8],
        ]

        # A load one element into its storage holds no aligned packet.
        offset = torch.empty(4 * 49 * 96 + 1, dtype=torch.bfloat16)[1:]
        bound = cpu_bind(_from_channels_last, (offset.view(4, 49, 96),))
        assert _NAME not in bound.config_spec.autotuner_heuristics


def test_both_sides_packets_seed_the_stores_first() -> None:
    # 48 positions and 96 channels: either side's rows hold 32-byte packets.
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last, (torch.empty(4, 48, 96, dtype=torch.bfloat16),)
        )
        seeds = _batched_seeds(bound)
        # A masked store keeps the load's seeds.
        masked = cpu_bind(
            _channels_last_masked, (torch.empty(4, 96, 48, dtype=torch.bfloat16),)
        )
        masked_seeds = _batched_seeds(masked)
    assert [seed["cute_vector_widths"] for seed in seeds] == [
        [1, 16, 1],
        [1, 16, 1],
        [1, 8, 1],
        [1, 1, 16],
        [1, 1, 16],
        [1, 1, 8],
    ]
    assert [seed["cute_vector_widths"] for seed in masked_seeds] == [
        [1, 1, 16],
        [1, 1, 16],
        [1, 1, 8],
        [1, 1, 16],
    ]


def test_a_batched_fp32_seed_holds_eight_channels_per_packet() -> None:
    with cpu_render_target():
        bound = cpu_bind(_channels_last, (torch.empty(4, 64, 50),))
        seeds = _batched_seeds(bound)
        assert [seed["block_sizes"] for seed in seeds] == [
            [1, 16, 16],
            [1, 16, 32],
            [1, 16, 8],
        ]
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 8, 1],
            [1, 8, 1],
            [1, 4, 1],
        ]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
    assert code.count("_cute_store_u32_vec(") == 1


def test_four_tiles_keep_both_batch_tiles_at_their_smallest_block() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            _nchw_to_nhwc, (torch.empty(4, 96, 7, 7, dtype=torch.bfloat16),)
        )
        seeds = _batched_seeds(bound)
    # The width tile is the load's contiguous one: 7 positions take 8
    # threads in every seed, so two of the three shapes coincide.
    assert [seed["block_sizes"] for seed in seeds] == [[1, 32, 1, 8], [1, 32, 1, 8]]
    assert [seed["num_threads"] for seed in seeds] == [[1, 2, 1, 8], [1, 4, 1, 8]]
    assert [seed["cute_vector_widths"] for seed in seeds] == [
        [1, 16, 1, 1],
        [1, 8, 1, 1],
    ]
    # Channels, width, then the batch tiles.
    assert [seed["loop_orders"] for seed in seeds] == [[[1, 3, 0, 2]]] * 2


def test_larger_smallest_blocks_take_more_threads() -> None:
    """A large grid starts the search at larger blocks
    (``raise_grid_block_minimums``): the batch tile takes a thread per
    element of its smallest block and the 16-byte seed's position tile its
    smallest block.  (Rows of 4100 positions hold no packets of the load.)"""
    with cpu_render_target():
        bound = cpu_bind(
            _channels_last, (torch.empty(256, 2048, 4100, dtype=torch.bfloat16),)
        )
        seeds = _batched_seeds(bound)
    assert [seed["block_sizes"] for seed in seeds] == [
        [8, 32, 16],
        [8, 32, 32],
        [8, 32, 16],
    ]
    assert [seed["num_threads"] for seed in seeds] == [
        [8, 2, 16],
        [8, 2, 32],
        [8, 4, 16],
    ]


def test_a_smallest_block_past_the_cta_gets_no_seed() -> None:
    """Every thread takes one packet of the channel tile's smallest block
    and one position beside it.  Channel tiles of 512 or more take 32 x 16
    and 64 x 8 threads, a seed's whole CTA, and 32 x 32 would be past it:
    that shape gets no seed and the other two keep theirs.  Channel tiles
    of 1024 or more leave no shape a CTA.  (Rows of 50 positions hold no
    packets of the load.)"""
    x = torch.empty(2, 2048, 50, dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(_channels_last_wide_channel_tiles, (x, 512))
        seeds = _batched_seeds(bound)
        # The registered channel block comes first.
        assert [seed["block_sizes"] for seed in seeds] == [[512, 1, 16], [512, 1, 8]]
        assert [seed["num_threads"] for seed in seeds] == [[32, 1, 16], [64, 1, 8]]
        bound = cpu_bind(_channels_last_wide_channel_tiles, (x, 1024))
        assert _NAME not in bound.config_spec.autotuner_heuristics


def test_a_16_byte_target_gets_the_16_byte_seed_alone() -> None:
    # Before SM100 a packet is 16 bytes at most.
    with cpu_render_target():
        bound = cpu_bind(
            _channels_last,
            (torch.empty(4, 96, 50, dtype=torch.bfloat16),),
            capability=(9, 0),
        )
        seeds = _batched_seeds(bound)
    assert [seed["cute_vector_widths"] for seed in seeds] == [[1, 8, 1]]
    assert [seed["num_threads"] for seed in seeds] == [[1, 4, 8]]


def test_batched_seeds_need_packets_the_lowering_proves() -> None:
    """72-channel bf16 rows (144 bytes) hold 16-byte packets only; 60-channel
    rows (120 bytes) hold none, as do the 289-position rows the two
    BatchNorm kernels of ``pointwise_06377502b8f5`` store into, a base one
    element into its storage, and a view that ends inside a packet.  (Rows
    of 50 positions hold no packets of the load.)"""
    bf16 = torch.bfloat16
    with cpu_render_target():
        bound = cpu_bind(_channels_last, (torch.empty(4, 72, 50, dtype=bf16),))
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [[1, 8, 1]]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1

        bound = cpu_bind(_channels_last, (torch.empty(4, 60, 50, dtype=bf16),))
        assert _direct_seeds(bound) == []

        # ``out`` as an argument: aligned, it gets the seeds.
        x = torch.empty(4, 96, 50, dtype=bf16)
        bound = cpu_bind(_channels_last_into, (x, torch.empty(4, 50, 96, dtype=bf16)))
        assert len(_batched_seeds(bound)) == 3
        offset = torch.empty(4 * 50 * 96 + 1, dtype=bf16)[1:].view(4, 50, 96)
        bound = cpu_bind(_channels_last_into, (x, offset))
        assert _direct_seeds(bound) == []
        # 88 of 96 channels: the rows are 32-byte aligned, but the tile's 88
        # channels are whole 16-byte packets only.
        narrow = torch.empty(4, 50, 96, dtype=bf16)[:, :, :88]
        bound = cpu_bind(
            _channels_last_into, (torch.empty(4, 88, 50, dtype=bf16), narrow)
        )
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [[1, 8, 1]]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1


def test_batched_seeds_need_tiles_that_begin_on_a_packet() -> None:
    """A tile's packets start at its begin plus multiples of their width:
    channel tiles that begin at 16 keep every seed, those that begin at 8
    the 16-byte one, and those that begin at 3 none (the lowering stores
    their channels one by one).  The same for the packets of a load.  (Rows
    of 50 positions hold no packets of the other side.)"""
    bf16 = torch.bfloat16
    wide = torch.empty(3, 128, 50, dtype=bf16)
    last = torch.empty(3, 50, 128, dtype=bf16)
    with cpu_render_target():
        bound = cpu_bind(_channels_last_window, (wide, last, 16, 112))
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 16, 1],
            [1, 16, 1],
            [1, 8, 1],
        ]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1

        bound = cpu_bind(_channels_last_window, (wide, last, 8, 104))
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [[1, 8, 1]]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1

        bound = cpu_bind(_channels_last_window, (wide, last, 3, 99))
        assert _direct_seeds(bound) == []

        bound = cpu_bind(_from_channels_last_window, (last, wide, 8, 104))
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 8],
            [1, 1, 8],
        ]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("cute.arch.load(") == 1

        bound = cpu_bind(_from_channels_last_window, (last, wide, 3, 99))
        assert _direct_seeds(bound) == []


def test_both_sides_packets_seed_2d_register_transpose() -> None:
    """When both load and store contiguous dims hold >=8B packets (e.g.
    channels-last [4, 48, 96] -> [4, 96, 48]), ``_register_transpose_seeds``
    plants 2D vector configs (load-contiguous first, store-contiguous second)
    that lower via ``hoist_transposed_vector_loads`` with zero shared memory."""
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last, (torch.empty(4, 48, 96, dtype=torch.bfloat16),)
        )
        reg_seeds = _register_transpose_seeds(bound)
        assert reg_seeds
        assert reg_seeds[0]["cute_vector_widths"] == [1, 8, 16]
        assert reg_seeds[0]["loop_orders"] == [[2, 1, 0]]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**reg_seeds[0]))
        )
        assert "_reg2d_vec" in code
        assert "_cute_store_u16_vec(" in code
        assert "alloc_smem(" not in code


def test_a_masked_load_gets_no_packets_of_its_own() -> None:
    """A masked load keeps a packet only where its mask is uniform over the
    packet: the first 40 of 96 channels end inside a 32-byte packet, whose
    channels the lowering then loads one by one.  A seed does not prove a
    mask that is computed from the packets' own tile, so such a load gets no
    load-packet seed (rows of 50 positions hold no packets of the store).
    The packets of the store's tile do not depend on it: rows of 48
    positions keep the three store seeds."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last_masked_load, (torch.empty(4, 50, 96, dtype=bf16), 40)
        )
        assert _direct_seeds(bound) == []

        bound = cpu_bind(
            _from_channels_last_masked_load, (torch.empty(4, 48, 96, dtype=bf16), 40)
        )
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 16, 1],
            [1, 16, 1],
            [1, 8, 1],
        ]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1


@pytest.mark.parametrize("mask", [True, False])
def test_a_literal_mask_counts_as_a_mask_of_a_batched_load(mask: bool) -> None:
    """The batched seeds read a load's mask as the rank-2 ones do
    (``test_a_literal_mask_counts_as_a_mask_of_the_load``), and the staged
    store's floors read it once more behind the seeds, outside the guard
    that drops a heuristic which raises: a literal read as a node failed the
    bind there.  The kernel binds, and gets what a load under a mask of its
    own tile gets (``test_a_masked_load_gets_no_packets_of_its_own``): no
    seed where the store holds no packets, the three store seeds where it
    does, and no staged seed.  Without a mask it has the three load seeds
    and the staged seed as well."""
    bf16 = torch.bfloat16
    stores = [[1, 16, 1], [1, 16, 1], [1, 8, 1]]
    loads = [[1, 1, 16], [1, 1, 16], [1, 1, 8]]
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last_literal_mask, (torch.empty(4, 50, 96, dtype=bf16), mask)
        )
        assert _direct_seeds(bound) == []

        x = torch.empty(4, 48, 96, dtype=bf16)
        bound = cpu_bind(_from_channels_last_literal_mask, (x, mask))
        assert [seed["cute_vector_widths"] for seed in _batched_seeds(bound)] == stores
        assert _staged_seeds(bound) == []

        twin = cpu_bind(_from_channels_last_literal_mask, (x, None))
        assert [seed["cute_vector_widths"] for seed in _batched_seeds(twin)] == [
            *stores,
            *loads,
        ]
        assert len(_staged_seeds(twin)) == 1


def test_a_mask_over_the_stores_tile_keeps_the_batched_load_seeds() -> None:
    """The shape of ``pointwise_2db21af13668``'s key, small: a channels-last
    activation of 49 positions stored channel-first into rows padded to 50,
    which hold no packet.  The load's mask keeps the activation's positions:
    it reads the tile of the store's contiguous dim and nothing of the
    channels, so it is one value over each packet of channels, the lowering
    keeps the packets, and the kernel gets the load seeds of the unpadded
    copy (``test_a_store_that_takes_no_packets_gets_packets_of_the_load``),
    whose configs render one predicated packet load.  The last seed is the
    wide-load seed of ``_register_transpose_seeds`` (64 store threads beside
    a store dim that takes no packet of 8 bytes or more), which renders the
    same load."""
    with cpu_render_target():
        bound = cpu_bind(
            _from_channels_last_padded,
            (torch.empty(4, 49, 96, dtype=torch.bfloat16), 1),
        )
        spec = bound.config_spec
        seeds = _batched_seeds(bound)
        assert [seed["block_sizes"] for seed in seeds] == [
            [1, 32, 16],
            [1, 32, 32],
            [1, 32, 16],
            [2, 64, 32],
        ]
        assert [seed["num_threads"] for seed in seeds] == [
            [1, 32, 1],
            [1, 32, 2],
            [1, 32, 2],
            [2, 64, 2],
        ]
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 16],
            [1, 1, 16],
            [1, 1, 8],
            [1, 1, 16],
        ]
        for seed in seeds:
            code = bound.to_code(spec.normalized_config(helion.Config(**seed)))
            assert code.count("cute.arch.load(x.iterator + ") == 1
            assert ".load()" not in code


def test_a_batch_tile_without_a_thread_per_element_gets_no_batched_seed() -> None:
    """A batch of 512 is searched from blocks of 16, and a CTA of 512 threads
    has 16 for the batch tile beside 32 threads of the two other tiles, 8
    beside 64.  With fewer threads than elements the batch tile's lanes run
    in a loop inside the vector loop, where the lowering loads and stores
    them one by one, so the shapes with 64 threads get no seed there: NCHW
    to channels-last keeps two of its three store-packet seeds and one of
    its three load-packet seeds, and a channels-last activation stored into
    padded rows (the shape of ``pointwise_2db21af13668``'s key) one
    load-packet seed under its mask, beside the wide-load seed of
    ``_register_transpose_seeds``.  Each seed that is planted renders its
    packets.  A batch of 64, searched from blocks of 2, keeps every shape,
    the wide-load seed's included."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        bound = cpu_bind(_channels_last, (torch.empty(512, 96, 48, dtype=bf16),))
        spec = bound.config_spec
        seeds = _batched_seeds(bound)
        assert [seed["block_sizes"] for seed in seeds] == [
            [16, 32, 16],
            [16, 32, 8],
            [16, 32, 16],
        ]
        assert [seed["num_threads"] for seed in seeds] == [
            [16, 2, 16],
            [16, 4, 8],
            [16, 32, 1],
        ]
        for seed, stored in zip(seeds, (True, True, False), strict=True):
            code = bound.to_code(spec.normalized_config(helion.Config(**seed)))
            assert code.count("_cute_store_u16_vec(") == (1 if stored else 0)
            assert code.count("cute.arch.load(") == (0 if stored else 1)

        bound = cpu_bind(
            _from_channels_last_padded, (torch.empty(512, 49, 96, dtype=bf16), 1)
        )
        seed, wide = _batched_seeds(bound)
        assert seed["block_sizes"] == [16, 32, 16]
        assert seed["num_threads"] == [16, 32, 1]
        assert seed["cute_vector_widths"] == [1, 1, 16]
        assert wide["num_threads"] == [2, 64, 2]
        for planted in (seed, wide):
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**planted))
            )
            assert code.count("cute.arch.load(x.iterator + ") == 1
            assert ".load()" not in code

        bound = cpu_bind(
            _from_channels_last_padded, (torch.empty(64, 49, 96, dtype=bf16), 1)
        )
        seeds = _batched_seeds(bound)
        assert [seed["block_sizes"] for seed in seeds] == [
            [2, 32, 16],
            [2, 32, 32],
            [2, 32, 16],
            [2, 64, 32],
        ]
        assert [seed["num_threads"] for seed in seeds] == [
            [2, 32, 1],
            [2, 32, 2],
            [2, 32, 2],
            [2, 64, 2],
        ]
        for seed in seeds:
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            assert code.count("cute.arch.load(x.iterator + ") == 1
            assert ".load()" not in code


def test_a_shifted_subscript_gets_no_packets_of_its_own() -> None:
    """A subscript that adds a scalar to a tile's index reads as the tile in
    the access's fact, and the lowering of a tile's lane packets admits it
    for loads only.  A store with one keeps its lanes scalar, on its
    contiguous dim (``tile_c.index + 16``) and on another
    (``tile_s.index + 2``): it gets no store-packet seed, and the load keeps
    its three.  A load with one on its contiguous dim keeps the packets the
    scalar leaves aligned, which a seed does not prove: it gets no
    load-packet seed, and the store keeps its three.  One on another dim of
    the load moves no packet: all six."""
    bf16 = torch.bfloat16
    store_seeds = [[1, 16, 1], [1, 16, 1], [1, 8, 1]]
    load_seeds = [[1, 1, 16], [1, 1, 16], [1, 1, 8]]
    wide_load_seeds = [*load_seeds, [1, 1, 16]]
    with cpu_render_target():
        x = torch.empty(4, 96, 48, dtype=bf16)
        for lane, shape in ((True, (4, 48, 112)), (False, (4, 50, 96))):
            bound = cpu_bind(
                _channels_last_shifted_store, (x, torch.empty(shape, dtype=bf16), lane)
            )
            seeds = _batched_seeds(bound)
            assert [seed["cute_vector_widths"] for seed in seeds] == wide_load_seeds
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seeds[0]))
            )
            assert code.count("cute.arch.load(") == 1
            assert "_cute_store_u16_vec(" not in code

        out = torch.empty(4, 96, 48, dtype=bf16)
        bound = cpu_bind(
            _from_channels_last_shifted_load,
            (torch.empty(4, 48, 112, dtype=bf16), out, True),
        )
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == store_seeds
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert code.count("_cute_store_u16_vec(") == 1
        assert "cute.arch.load(" not in code

        bound = cpu_bind(
            _from_channels_last_shifted_load,
            (torch.empty(4, 50, 96, dtype=bf16), out, False),
        )
        seeds = _batched_seeds(bound)
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            *store_seeds,
            *load_seeds,
        ]
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[3]))
        )
        assert code.count("cute.arch.load(") == 1


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.float64])
def test_the_batched_seeds_of_other_dtypes(dtype: torch.dtype) -> None:
    # The seeds in packets of one side are for bf16, fp16 and fp32 only: rows of
    # 48 positions and 96 channels would hold the packets of either side.  An int32
    # tile goes through shared memory, whose image takes 2- and 4-byte values of any
    # kind, or through registers (test_integers_get_register_transposes).
    with cpu_render_target():
        bound = cpu_bind(_channels_last, (torch.empty(4, 96, 48, dtype=dtype),))
        in_registers = _register_transpose_seeds(bound)
        assert _direct_seeds(bound) == in_registers
        assert bool(in_registers) is (dtype == torch.int32)
        assert bool(_tiles_through_smem(bound)) is (dtype == torch.int32)


def test_no_batched_seeds_without_a_layout_change_the_seeds_serve() -> None:
    bf16 = torch.bfloat16
    with cpu_render_target():
        for kernel, args in (
            # The same tile contiguous on both sides.
            (_batched_scale, (torch.empty(4, 96, 48, dtype=bf16),)),
            (
                _channels_last,
                (torch.empty(4, 48, 96, dtype=bf16).permute(0, 2, 1),),
            ),
            # A masked store takes no packets (and rows of 50 positions hold
            # none of the load).
            (_channels_last_masked, (torch.empty(4, 96, 50, dtype=bf16),)),
            # No loop order spans the three tiles (the channel tiles, whose
            # packets the store would take, are the root loop's).
            (
                _channels_last_per_channel_tile,
                (torch.empty(4, 96, 48, dtype=bf16),),
            ),
            # The three tiles of a loop under a root loop: its threads and
            # packets are not a launch grid's.
            (
                _channels_last_under_a_loop,
                (torch.empty(4, 96, 48, dtype=bf16), torch.empty(4)),
            ),
            # Dynamic shapes: no static extent to prove the packets on.
            (_channels_last_dynamic, (torch.empty(4, 96, 48, dtype=bf16),)),
        ):
            bound = cpu_bind(kernel, args)
            assert _direct_seeds(bound) == []
            # The masked store writes one value at a time, from the image.
            assert bool(_tiles_through_smem(bound)) is (kernel is _channels_last_masked)


def test_batched_seeds_need_a_kernel_that_renders_their_layout() -> None:
    """The admission the batched seeds share with the load-packet seed: a
    pointwise kernel whose only blocks with threads are the store's tiles
    and which stores into no tensor it loads.
    Every refusal is ``_channels_last`` with one thing beside it; alone it
    gets the six seeds, at either shape."""
    bf16 = torch.bfloat16
    x = torch.empty(4, 96, 48, dtype=bf16)
    square = torch.empty(4, 96, 96, dtype=bf16)
    with cpu_render_target():
        for alone in (x, square):
            assert len(_batched_seeds(cpu_bind(_channels_last, (alone,)))) == 6
        bound = cpu_bind(_channels_last_of_a_sum, (square, square.clone(), False))
        assert len(_batched_seeds(bound)) == 6
        for kernel, args in (
            # Not pointwise: beside a reduction of the tile's lanes four of
            # the six seeds do not render.  An atomic add of the whole tile
            # keeps the layouts and is declined with it on purpose.
            (_channels_last_and_channel_sums, (x,)),
            (_channels_last_and_an_atomic, (x,)),
            # The untiled dim of whole rows, copied or summed, takes thread
            # axis 0: CTAs of up to 1024 threads.
            (_channels_last_beside_rows, (x, torch.empty(4, 8), False)),
            (_channels_last_beside_rows, (x, torch.empty(4, 64), True)),
            # Another root loop's threads: the store-packet seeds render no
            # packet store.
            (_channels_last_beside_a_loop, (x, torch.empty(1000))),
            # A store into a tensor the kernel loads: channels-last into
            # itself, which the code generator refuses, for the first load
            # and for a second one; and as it was loaded, which renders the
            # layout and is declined on purpose (no in-place kernel was
            # measured).
            (_channels_last_in_place, (square, True)),
            (_channels_last_of_a_sum, (square, square.clone(), True)),
            (_channels_last_in_place, (x, False)),
        ):
            bound = cpu_bind(kernel, args)
            assert _NAME not in bound.config_spec.autotuner_heuristics


def test_batched_seeds_leave_the_search_space_as_it_was() -> None:
    """The seeds open no knob: a shape they decline (60-channel rows of 50
    positions) has the search space of one they serve."""
    with cpu_render_target():
        served = cpu_bind(
            _channels_last, (torch.empty(4, 96, 48, dtype=torch.bfloat16),)
        )
        declined = cpu_bind(
            _channels_last, (torch.empty(4, 60, 50, dtype=torch.bfloat16),)
        )
        assert len(_batched_seeds(served)) == 6
        assert _direct_seeds(declined) == []
        assert (
            served.config_spec.structural_fingerprint()
            == declined.config_spec.structural_fingerprint()
        )


def test_a_store_tile_without_a_packet_seeds_staged_loads_of_the_loads_packets() -> (
    None
):
    """The fold's store runs along w, two elements, which no 16-byte packet
    divides: the staged-load seed puts one 32-byte packet of y per thread,
    the threads on x, u and z from the innermost out (128 of them), y first
    in the loop order and the others innermost first; the staged pass then
    images the statistic and relabels the threads for the stores.  A 3-D
    layout change whose whole power-of-two tiles leave fewer than a warp
    (49 positions of 4 images) gets no such seed."""
    with cpu_render_target():
        bound = cpu_bind(_fold_center, _fold_args())
        spec = bound.config_spec
        staged = [
            dict(seed.config)
            for seed in spec.compiler_seed_configs
            if seed.config.get("cute_staged_load") and "loop_orders" in seed.config
        ]
        assert len(staged) == 1, staged
        (seed,) = staged
        assert seed["block_sizes"] == [1, 1, 8, 16, 4, 4]
        assert seed["num_threads"] == [1, 1, 8, 1, 4, 4]
        assert seed["cute_vector_widths"] == [1, 1, 1, 16, 1, 1]
        assert seed["loop_orders"] == [[3, 5, 4, 2, 1, 0]]
        generation = spec.create_config_generation()
        transferred = [
            dict(config.config) for _, config in generation.seed_flat_config_pairs()
        ]
        assert any(seed.items() <= config.items() for config in transferred)
        code = bound.to_code(spec.normalized_config(helion.Config(**seed)))
        assert "_cta_image" in code
        assert "block=(4, 4, 8)" in code
        bound = cpu_bind(
            _from_channels_last, (torch.empty(4, 49, 96, dtype=torch.bfloat16),)
        )
        assert not any(
            seed.config.get("cute_staged_load") and "loop_orders" in seed.config
            for seed in bound.config_spec.compiler_seed_configs
        )


def test_a_staged_load_packet_seed_keeps_block_floors_and_three_thread_axes() -> None:
    """The fold at twice the z of MobileViT's: its grid raises the floor of
    z's block to 16 (raise_grid_block_minimums), more than the 8 threads x and
    u would leave it; the seed reserves z's floor first and u takes fewer
    threads, so the CTA still holds 128.  At [2, 2, 4, 64, 2, 2] the tiles
    that take threads beyond the launch's three axes would run as lane
    loops, and the three that get axes hold 16 threads, below a warp: no
    such seed, while the heuristic's batched seeds stay."""
    with cpu_render_target():
        bound = cpu_bind(_fold_center, _fold_args(z=256, y=240))
        seeds = [dict(seed.config) for seed in bound.config_spec.compiler_seed_configs]
        staged = [
            seed
            for seed in seeds
            if seed.get("cute_staged_load") and "loop_orders" in seed
        ]
        assert len(staged) == 1, staged
        (seed,) = staged
        assert seed["num_threads"] == [1, 1, 16, 1, 2, 4]
        assert seed["block_sizes"] == [1, 1, 16, 16, 2, 4]
        bound = cpu_bind(_fold_center, _fold_args(z=4, u=2, x=2))
        assert _batched_seeds(bound)
        assert not any(
            seed.config.get("cute_staged_load") and "loop_orders" in seed.config
            for seed in bound.config_spec.compiler_seed_configs
        )


# A transposed store beside a looped row reduction (``_rolled_seeds``).


_centered_rows_transposed = helion.kernel(
    centered_rows_transposed,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copied_rows_transposed(x: torch.Tensor, out_t: torch.Tensor) -> torch.Tensor:
    """Whole rows stored transposed: a full slice and no reduction of it."""
    rows, _ = x.shape
    for tile_r in hl.tile(rows):
        out_t[:, tile_r] = (x[tile_r, :] * 2).permute(1, 0)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_sums_transposed(
    x: torch.Tensor, out: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """A column kernel: the tile is the contiguous dim of the load and of
    ``out``, and only the transposed store walks the reduced rows."""
    _, columns = x.shape
    sums = torch.empty([columns], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(columns):
        v = x[:, tile_c].to(torch.float32)
        out[:, tile_c] = v.to(out.dtype)
        out_t[tile_c, :] = v.permute(1, 0).to(out_t.dtype)
        sums[tile_c] = torch.sum(v, dim=0)
    return sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_into_their_input(x: torch.Tensor, out_t: torch.Tensor) -> None:
    """The rows are stored back where they were loaded."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
        x[tile_r, :] = centered.to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_even_rows_transposed(
    x: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store has an ``extra_mask`` that differs per row."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        even = (tile_r.index % 2 == 0)[None, :]
        hl.store(
            out_t,
            [slice(None), tile_r],
            centered.permute(1, 0).to(out_t.dtype),
            extra_mask=even,
        )
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_batched_rows_transposed(
    x: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """Two root tiles: the store has rank 3."""
    batch, rows, n = x.shape
    for tile_b, tile_r in hl.tile([batch, rows]):
        v = x[tile_b, tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[tile_b, :, tile_r] = centered.permute(0, 2, 1).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_beside_a_loop(
    x: torch.Tensor, out_t: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A device loop's tile takes a block size and threads of its own."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
        for tile_n in hl.tile(n):
            out[tile_r, tile_n] = x[tile_r, tile_n] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_and_an_atomic(
    x: torch.Tensor, out_t: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        total = torch.sum(v, dim=-1)
        out_t[:, tile_r] = (v - total[:, None] / n).permute(1, 0).to(out_t.dtype)
        hl.atomic_add(counts, [tile_r.index % 4], total)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_from_three(
    x: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """Rows 3 to ``rows - 13``, 80 of 96: the row tiles begin at 3, where no
    packet of ``out_t`` starts aligned."""
    rows, n = x.shape
    for tile_r in hl.tile(3, rows - 13):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_one_over(
    x: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """Every row is stored one column of ``out_t`` to the right of its own:
    the store's subscript is the tile's index plus a scalar."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r.index + 1] = centered.permute(1, 0).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_and_a_copy(
    x: torch.Tensor, out_t: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """A second root loop, with a tile of its own."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
    for tile_m in hl.tile(y.size(0)):
        y[tile_m] = y[tile_m] * 2
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_transposed_plus_a_narrow_sum(
    x: torch.Tensor, y: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """``y``'s 16 columns are a second reduction dim, with threads of its
    own."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        narrow = torch.sum(y[tile_r, :].to(torch.float32), dim=-1, keepdim=True)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n + narrow
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _centered_rows_of_any_count_transposed(
    x: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """The rows' length is specialized, their count is not."""
    n = hl.specialize(x.size(1))
    hl.specialize(out_t.size(0))
    for tile_r in hl.tile(x.size(0)):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _argmax_rows_transposed(
    x: torch.Tensor, out_t: torch.Tensor, best: torch.Tensor
) -> torch.Tensor:
    """The rows' reduction is an argmax, which reduces in warps of at most
    32 threads and keeps its lanes rolled."""
    rows, _ = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        best[tile_r] = torch.argmax(v, dim=-1)
        out_t[:, tile_r] = (v * 2).permute(1, 0).to(out_t.dtype)
    return out_t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _centered_rows_scattered(
    x: torch.Tensor, index: torch.Tensor, out_t: torch.Tensor
) -> torch.Tensor:
    """The rows are scattered along the reduced dim: an index tensor where
    the transposed store has its full slice."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[index[:], tile_r] = centered.permute(1, 0).to(out_t.dtype)
    return out_t


def _jam_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The seeds that jam the rows of a looped reduction's tile."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_grid_lane_jam")
    ]


def _takes_row_packets(seed: dict[str, object]) -> bool:
    """Whether a jam seed's threads take packets of the reduced dim
    (``ROLLED_PACKET_SHAPE``'s seed; ``ROLLED_SHAPE``'s take one element)."""
    return max(cast("list[int]", seed["cute_vector_widths"])) > 1


def _rolled_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """``ROLLED_SHAPE``'s seeds: a packet of rows and one element of the
    reduced dim a thread."""
    return [seed for seed in _jam_seeds(bound) if not _takes_row_packets(seed)]


def _rolled_packet_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """``ROLLED_PACKET_SHAPE``'s seeds: two packets of rows and a packet of
    the reduced dim a thread."""
    return [seed for seed in _jam_seeds(bound) if _takes_row_packets(seed)]


def _transposed_rows(
    rows: int = 64,
    columns: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    out_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_centered_rows_transposed``'s arguments: ``[rows, columns]`` rows
    and outputs, ``out_t`` a contiguous ``[columns, rows]`` by default."""
    if out_t is None:
        out_t = torch.empty(columns, rows, dtype=dtype)
    x = torch.empty(rows, columns, dtype=dtype)
    return x, out_t, torch.empty_like(x)


def _transposed_stores(code: str) -> tuple[int, int]:
    """``out_t``'s packet stores and scalar stores in ``code``."""
    lines = [line.strip() for line in code.splitlines()]
    return (
        sum("_vec(out_t.iterator" in line for line in lines),
        sum(line.startswith("(out_t.iterator") for line in lines),
    )


def _rolled_code(bound: BoundKernel, seed: dict[str, object]) -> str:
    """``bound``'s code under ``seed``, which names its layout: no lane loop
    is left."""
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    assert "for lane_0 in range(" not in code
    return code


def test_a_rolled_transposed_store_gets_a_packet_of_rows_per_thread() -> None:
    """The rows of a column are adjacent in ``out_t``: every thread takes
    eight bf16 rows, a 16-byte packet, as lanes the jam interleaves into
    the reduction's loop and stores as one packet, and the CTA's 1024
    threads run along the columns, one element each."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows())
        spec = bound.config_spec
        assert _NAME in spec.autotuner_heuristics
        (seed,) = _rolled_seeds(bound)
        assert seed == {
            "block_sizes": [8],
            "num_threads": [1, 1024],
            "reduction_loops": [1024],
            "cute_vector_widths": [1, 1],
            "cute_lane_layouts": ["blocked", "blocked"],
            # The second sweep reads the first one's loads from registers.
            "cute_reduction_reloads": ["register"],
            "cute_grid_lane_jam": True,
        }
        # The seed opens the knob to the search, and survives its transfer.
        assert spec._flat_fields()["cute_grid_lane_jam"].search_choices == (
            False,
            True,
        )
        generation = ConfigGeneration(spec)
        config = helion.Config(**seed)
        _flat, roundtrip = generation.canonicalize_flat(generation.flatten(config))
        assert roundtrip in [seed for _, seed in generation.seed_flat_config_pairs()]
        code = _rolled_code(bound, seed)
    assert "block=(1024, 1, 1)" in code
    assert _transposed_stores(code) == (1, 0)


@pytest.mark.parametrize(
    ("args", "lanes"),
    [
        # Four fp32 rows are a packet.
        (_transposed_rows(dtype=torch.float32), 4),
        # The lanes divide the rows: 72, 62 and 63 of them, and 60 where
        # the columns of ``out_t`` stay 64 elements apart.
        (_transposed_rows(72), 8),
        (_transposed_rows(62), 2),
        (_transposed_rows(63), 1),
        (_transposed_rows(1), 1),
        (
            _transposed_rows(
                60, out_t=torch.empty(2048, 64, dtype=torch.bfloat16)[:, :60]
            ),
            4,
        ),
        # They need not divide the columns ``out_t`` has beside the rows.
        (
            _transposed_rows(out_t=torch.empty(2048, 72, dtype=torch.bfloat16)[:, :68]),
            8,
        ),
        # Columns of ``out_t`` 68 elements apart: every other one starts
        # eight bytes into a 16-byte packet.
        (
            _transposed_rows(out_t=torch.empty(2048, 68, dtype=torch.bfloat16)[:, :64]),
            4,
        ),
        # ``out_t`` two bytes into its storage: no packet is aligned.
        (
            _transposed_rows(out_t=torch.empty(2048, 65, dtype=torch.bfloat16)[:, 1:]),
            1,
        ),
        # Elements of one and of eight bytes are stored one by one.
        (_transposed_rows(dtype=torch.int8), 1),
        (_transposed_rows(dtype=torch.float64), 1),
    ],
    # One case per way a packet is no packet of the jam's: the dtype, the
    # rows it has to divide (down to a single lane, apart from the layout,
    # and not the tensor's width), the stride between columns and the
    # tensor's base.
    ids=[
        "fp32",
        "72_rows",
        "62_rows",
        "63_rows",
        "1_row",
        "60_rows_64_apart",
        "68_wide",
        "odd_stride",
        "offset",
        "int8",
        "fp64",
    ],
)
def test_the_rolled_seed_takes_the_lanes_the_jam_stores_as_a_packet(
    args: tuple[torch.Tensor, ...], lanes: int
) -> None:
    """Fewer lanes where a 16-byte packet is none of the jam's, down to one
    (a row per CTA): the seed is planted at every static shape and dtype,
    so the knob it opens is searchable at each of them."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        reference = cpu_bind(_centered_rows_transposed, _transposed_rows())
        bound = cpu_bind(_centered_rows_transposed, args)
        (seed,) = _rolled_seeds(bound)
        assert seed["block_sizes"] == [lanes]
        assert multi_shape_fingerprint(bound) == multi_shape_fingerprint(reference)
        code = _rolled_code(bound, seed)
    # The lanes' stores are one packet.
    assert _transposed_stores(code) == ((1, 0) if lanes > 1 else (0, 1))


@pytest.mark.parametrize(
    ("columns", "threads", "reload"),
    [(500, 512, "register"), (16, 16, "register"), (50257, 1024, "gmem")],
)
def test_the_rolled_seed_runs_the_threads_along_the_reduced_dim(
    columns: int, threads: int, reload: str
) -> None:
    """One element per thread and trip, a row shorter than the CTA in one
    masked trip; a row of 50 trips reloads from memory (eight lanes of 50
    cached elements do not fit the jam's registers)."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=columns))
        (seed,) = _rolled_seeds(bound)
        assert seed["num_threads"] == [1, threads]
        assert seed["reduction_loops"] == [threads]
        assert seed["cute_reduction_reloads"] == [reload]
        code = _rolled_code(bound, seed)
    assert _transposed_stores(code) == (1, 0)


def test_a_row_too_short_to_loop_takes_one_lane() -> None:
    """Four columns are fewer than a looped reduction's smallest chunk: the
    row's reduction is persistent, with no loop to jam the rows into, so
    the seed is a row per CTA."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=4))
        (seed,) = _rolled_seeds(bound)
        assert seed["block_sizes"] == [1]
        code = _rolled_code(bound, seed)
    assert _transposed_stores(code) == (0, 1)


@pytest.mark.parametrize(
    ("columns", "twin"), [(2500, True), (2048, False), (500, False)]
)
def test_a_rolled_seed_with_a_partial_last_chunk_has_a_proven_bounds_twin(
    columns: int, twin: bool
) -> None:
    """Where the kernel has ``cute_proven_bounds`` and the row's chunks
    leave a partial last one, the seed has a twin under the knob: its
    complete chunks run apart, without their bounds predicates.  A row of
    whole chunks, or of one masked chunk, has nothing to peel."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=columns))
        (plain,) = _rolled_seeds(bound)
        host = bound.host_function
        assert host is not None
        with bound.env:
            enable_cute_proven_bounds(bound.config_spec)
            seeds = [
                dict(seed.config)
                for seed in CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                    bound.env, host.device_ir
                )
                if seed.config.get("cute_grid_lane_jam")
            ]
        seeds = [seed for seed in seeds if not _takes_row_packets(seed)]
        if not twin:
            assert seeds == [plain]
            return
        assert seeds == [plain, plain | {"cute_proven_bounds": True}]
        code = _rolled_code(bound, seeds[0])
        peeled = _rolled_code(bound, seeds[1])
    # The complete chunks' packet and the masked last chunk's.
    assert _transposed_stores(code) == (1, 0)
    assert _transposed_stores(peeled) == (2, 0)


def test_a_rolled_transposed_store_gets_a_seed_of_row_packets() -> None:
    """Beside the seed of one element a thread: two packets of rows a
    thread (16 bf16 lanes), two elements of the row a thread and trip on
    512 strided threads, two trips a chunk.  A warp then loads and stores
    128 consecutive bytes of each row, and the jam stores every column's
    rows as two packets."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=4096))
        spec = bound.config_spec
        (seed,) = _rolled_packet_seeds(bound)
        assert seed == {
            "block_sizes": [16],
            "num_threads": [1, 512],
            "reduction_loops": [2048],
            "cute_vector_widths": [2, 1],
            "cute_lane_layouts": ["strided", "blocked"],
            # Sixteen lanes of two chunks of four elements a thread do not
            # fit the jam's registers: the second sweep reloads.
            "cute_reduction_reloads": ["gmem"],
            "cute_grid_lane_jam": True,
        }
        # It stands behind the seeds of one element a thread, and survives
        # its transfer to the search.
        assert _jam_seeds(bound) == [*_rolled_seeds(bound), seed]
        generation = ConfigGeneration(spec)
        config = helion.Config(**seed)
        _flat, roundtrip = generation.canonicalize_flat(generation.flatten(config))
        assert roundtrip in [seed for _, seed in generation.seed_flat_config_pairs()]
        code = _rolled_code(bound, seed)
    assert "block=(512, 1, 1)" in code
    # Two trips of the threads a chunk, a packet of two elements each.
    assert "for reduction_lane_1 in range(2):" in code
    assert "cutlass.Int32(cute.arch.thread_idx()[0]) * 2" in code
    assert _transposed_stores(code) == (2, 0)
    lines = [line.strip() for line in code.splitlines()]
    # The rows' own stores are packets too, one a lane.
    assert sum("_cute_store_u16_vec(out.iterator" in line for line in lines) == 16


@pytest.mark.parametrize(
    ("columns", "bounds", "reload"),
    [(2048, False, "register"), (2500, True, "gmem"), (50257, True, "gmem")],
)
def test_the_row_packet_seed_peels_a_partial_last_chunk(
    columns: int, bounds: bool, reload: str
) -> None:
    """Where the kernel has ``cute_proven_bounds`` and the row's chunks of
    2048 leave a partial last one, the seed is its form under the knob (the
    lanes' bounds predicates are what it would be slow by): the complete
    chunks run apart.  It has no twin without the knob."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=columns))
        host = bound.host_function
        assert host is not None
        with bound.env:
            enable_cute_proven_bounds(bound.config_spec)
            seeds = [
                dict(seed.config)
                for seed in CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                    bound.env, host.device_ir
                )
                if seed.config.get("cute_grid_lane_jam")
            ]
        (seed,) = [seed for seed in seeds if _takes_row_packets(seed)]
        assert seed.get("cute_proven_bounds", False) is bounds
        assert seed["reduction_loops"] == [2048]
        assert seed["cute_reduction_reloads"] == [reload]
        code = _rolled_code(bound, seed)
    # The complete chunks' two packets, and the masked last chunk's.
    assert _transposed_stores(code) == ((4, 0) if bounds else (2, 0))


@pytest.mark.parametrize(
    "args",
    [
        # A row shorter than the seed's chunk has no complete chunk.
        _transposed_rows(columns=2000),
        # Rows that two packets do not divide: 72 and 8 of them.
        _transposed_rows(72, columns=4096),
        _transposed_rows(8, columns=4096),
        # The jam stores no whole packet: columns of ``out_t`` 68 elements
        # apart, elements of eight bytes.
        _transposed_rows(
            columns=4096, out_t=torch.empty(4096, 68, dtype=torch.bfloat16)[:, :64]
        ),
        _transposed_rows(columns=4096, dtype=torch.float64),
    ],
    ids=["short_row", "72_rows", "8_rows", "odd_stride", "fp64"],
)
def test_no_row_packet_seed_where_two_packets_are_no_lanes(
    args: tuple[torch.Tensor, ...],
) -> None:
    """The seed is planted where the jam stores two whole packets of rows a
    thread and the row has a complete chunk; the seed of one element a
    thread stands either way, and the search space is the same (but for
    ``cute_staged_load``, which is offered by the dtype of a transposed
    sum: ``staged_load_offered``)."""

    def space(bound: BoundKernel) -> list[object]:
        return [
            field
            for field in bound.config_spec.structural_fingerprint()
            if field != ("cute_staged_load",)
        ]

    with cpu_render_target(reduction_smem_budget_bytes=232448):
        reference = cpu_bind(_centered_rows_transposed, _transposed_rows(columns=4096))
        bound = cpu_bind(_centered_rows_transposed, args)
        assert _rolled_packet_seeds(bound) == []
        assert len(_rolled_seeds(bound)) == 1
        assert space(bound) == space(reference)


def test_fp32_rows_take_two_packets_of_four_rows() -> None:
    """An fp32 packet of the store's contiguous dim is four rows: the seed
    jams eight, with two elements of the row a thread."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(
            _centered_rows_transposed,
            _transposed_rows(columns=4096, dtype=torch.float32),
        )
        (seed,) = _rolled_packet_seeds(bound)
        assert seed["block_sizes"] == [8]
        assert seed["cute_vector_widths"] == [2, 1]
        code = _rolled_code(bound, seed)
    assert _transposed_stores(code) == (2, 0)


def test_rows_copied_transposed_are_seeded_without_a_reduction() -> None:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x, out_t, _ = _transposed_rows()
        bound = cpu_bind(_copied_rows_transposed, (x, out_t))
        (seed,) = _rolled_seeds(bound)
        assert seed["block_sizes"] == [8]
        code = _rolled_code(bound, seed)
    assert _transposed_stores(code) == (1, 0)


def test_rows_from_a_tile_begin_of_three_take_one_lane() -> None:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x, out_t, _ = _transposed_rows(96)
        bound = cpu_bind(_centered_rows_transposed_from_three, (x, out_t))
        (seed,) = _rolled_seeds(bound)
    assert seed["block_sizes"] == [1]


def test_rows_of_a_symbolic_count_get_no_rolled_seed() -> None:
    """No lanes are proven to divide a symbolic count of rows."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x, out_t, _ = _transposed_rows()
        bound = cpu_bind(_centered_rows_of_any_count_transposed, (x, out_t))
        host = bound.host_function
        assert host is not None
        heuristic = CuteTransposedStoreSeedsHeuristic
        with bound.env:
            (store,) = heuristic._rolled_stores(bound.env, host.device_ir)
            assert heuristic._rolled_lanes(bound.env, host.device_ir, store) is None
        assert _rolled_seeds(bound) == []
        fields = bound.config_spec._flat_fields()
        assert fields["cute_grid_lane_jam"].search_choices == (False,)


def test_a_pinned_reduction_loop_gets_no_rolled_seed() -> None:
    """A pinned slot's dim stays persistent: there is no loop to jam the
    rows into."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows())
        spec = bound.config_spec
        host = bound.host_function
        assert host is not None
        heuristic = CuteTransposedStoreSeedsHeuristic
        with bound.env:
            assert len(heuristic._rolled_stores(bound.env, host.device_ir)) == 1
            (slot,) = spec.reduction_loops
            spec.reduction_loops[0] = ReductionLoopSpec(
                block_id=slot.block_id,
                size_hint=slot.size_hint,
                persistent_reason="rolled by older versions",
            )
            assert heuristic._rolled_stores(bound.env, host.device_ir) == []


def test_a_kernel_without_the_jam_knob_gets_no_rolled_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seed turns ``cute_grid_lane_jam`` on: where the kernel's spec
    does not take the key, a config that names it is invalid."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_centered_rows_transposed, _transposed_rows())
        spec = bound.config_spec
        host = bound.host_function
        assert host is not None
        heuristic = CuteTransposedStoreSeedsHeuristic
        with bound.env:
            assert len(heuristic._rolled_stores(bound.env, host.device_ir)) == 1
            takes = type(spec).supports_config_key
            monkeypatch.setattr(
                type(spec),
                "supports_config_key",
                lambda self, key: key != "cute_grid_lane_jam" and takes(self, key),
            )
            assert heuristic._rolled_stores(bound.env, host.device_ir) == []


def test_no_rolled_seed_where_its_layout_does_not_render() -> None:
    """By the kernel's structure: no transposed store, a column kernel
    (nothing it loads has the reduced dim contiguous), a store into a
    loaded tensor, an ``extra_mask``, a shifted subscript, a second root
    tile, a second root loop, a device loop's tile, a second reduction dim,
    an atomic, an argmax, a scatter along the reduced dim, and a kernel of
    dynamic shapes."""
    x, out_t, out = _transposed_rows()
    bf16 = torch.bfloat16
    batched = torch.empty(2, 64, 2048, dtype=bf16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        for kernel, args in (
            (
                helion.kernel(centered_rows, backend="cute", static_shapes=True),
                (x, out),
            ),
            (_column_sums_transposed, (x, out, out_t)),
            (_centered_rows_into_their_input, (x, out_t)),
            (_centered_even_rows_transposed, (x, out_t)),
            (
                _centered_rows_transposed_one_over,
                (x, torch.empty(2048, 65, dtype=bf16)),
            ),
            (
                _centered_batched_rows_transposed,
                (batched, torch.empty(2, 2048, 64, dtype=bf16)),
            ),
            (_centered_rows_transposed_and_a_copy, (x, out_t, torch.empty(4096))),
            (_centered_rows_transposed_beside_a_loop, (x, out_t, out)),
            (
                _centered_rows_transposed_plus_a_narrow_sum,
                (x, torch.empty(64, 16, dtype=bf16), out_t),
            ),
            (_centered_rows_transposed_and_an_atomic, (x, out_t, torch.empty(4))),
            (
                _argmax_rows_transposed,
                (x, out_t, torch.empty(64, dtype=torch.int64)),
            ),
            (
                _centered_rows_scattered,
                (x, torch.empty(2048, dtype=torch.int64), out_t),
            ),
            (
                helion.kernel(
                    centered_rows_transposed, backend="cute", static_shapes=False
                ),
                (x, out_t, out),
            ),
        ):
            bound = cpu_bind(kernel, args)
            assert _rolled_seeds(bound) == [], kernel.name
            fields = bound.config_spec._flat_fields()
            assert fields["cute_grid_lane_jam"].search_choices == (False,)


# ---------------------------------------------------------------------------
# A batched layout change whose stores the block stages
# ---------------------------------------------------------------------------

_SEARCHED = ("enum", "False", "True", "search", "False", "True")
_NO_UNROLL = ("enum", "1", "2", "4", "8", "16", "search", "1")


# Channels-last activations: rows of 96 channels, then 60 channels and 50
# positions (no packet and no block divide them), 24 channels beside rows of
# 289 positions, rows of 2100, and one position, one channel or one of each
# (every stride is 1 there).
_LAYOUT_SHAPES = (
    (4, 48, 96),
    (3, 50, 60),
    (5, 289, 24),
    (7, 2100, 32),
    (4, 1, 96),
    (4, 48, 1),
    (4, 1, 1),
)


def test_a_batched_layout_change_offers_the_staged_store_at_every_shape() -> None:
    """The kernel's structure opens ``cute_staged_store`` and, for several
    packets of the load's tile per thread, ``cute_vloop_sink``, and leaves
    ``cute_lane_unroll`` as it was, with one search space at every shape
    apart from ``cute_staged_load`` (``multi_shape_fingerprint``)."""
    with cpu_render_target():
        bounds = [
            cpu_bind(_from_channels_last, (torch.empty(shape, dtype=torch.bfloat16),))
            for shape in _LAYOUT_SHAPES
        ]
        for bound in bounds:
            assert bound.config_spec.cute_staged_batched_store_sites
            search = _search(bound)
            assert search["cute_staged_store"] == ()
            assert search["cute_vloop_sink"] == _SEARCHED
            assert search["cute_lane_unroll"] == _NO_UNROLL
            assert multi_shape_fingerprint(bound) == multi_shape_fingerprint(bounds[0])
            spec = bound.config_spec
            config = spec.normalized_config(
                helion.Config(
                    **{**spec.default_config().config, "cute_staged_store": True}
                )
            )
            assert config.config["cute_staged_store"] is True


# The kernels of the structure, each with the static shapes its search space
# is compared at: batch, channel and position counts with and without a
# packet or a block dividing them, and extents of 1 in every dim, alone and
# together.  A tensor whose dims inside the batch dims all have extent 1 has
# every stride 1, a permuted view as one in its own order, so no reading of
# strides keeps the padded keys at ``(4, 1, 1, 49)`` and ``(4, 1, 1, 1)``
# together and a same-layout copy at those shapes apart from them.
_SITE_SHAPES: dict[str, tuple[tuple[int, ...], ...]] = {
    "from channels last": (
        (4, 48, 96),
        (8, 48, 96),
        (4, 96, 96),
        (4, 48, 192),
        (4, 50, 96),
        (4, 48, 100),
        (3, 50, 60),
        (5, 289, 24),
        (7, 2100, 32),
        (4, 48, 8),
        (4, 2, 96),
        (4, 48, 2),
        (1, 48, 96),
        (4, 1, 96),
        (4, 48, 1),
        (4, 1, 1),
        (512, 49, 384),
    ),
    "to channels last": (
        (4, 96, 64),
        (8, 96, 64),
        (4, 96, 48),
        (4, 100, 50),
        (4, 384, 289),
        (128, 768, 289),
        (4, 2, 64),
        (4, 96, 2),
        (1, 96, 64),
        (4, 1, 64),
        (4, 96, 1),
    ),
    "padded keys": (
        (512, 16, 32, 49),
        (256, 16, 32, 49),
        (512, 8, 32, 49),
        (512, 16, 64, 49),
        (512, 16, 32, 100),
        (40, 6, 32, 49),
        (40, 5, 16, 49),
        (4096, 16, 32, 49),
        (512, 16, 32, 300),
        (512, 16, 24, 49),
        (2, 2, 2, 2),
        (1, 16, 32, 49),
        (512, 1, 32, 49),
        (512, 16, 1, 49),
        (512, 16, 32, 1),
        (4, 1, 1, 49),
        (4, 1, 1, 1),
    ),
    "two loads": (
        (4, 48, 96),
        (8, 50, 100),
        (3, 50, 60),
        (4, 48, 1),
        (4, 1, 96),
    ),
    "NCHW to NHWC": (
        (4, 96, 8, 8),
        (4, 96, 1, 1),
        (4, 96, 1, 8),
        (4, 96, 8, 1),
        (4, 1, 8, 8),
        (1, 96, 8, 8),
        (4, 1, 1, 8),
        (4, 1, 8, 1),
        (4, 1, 1, 1),
        (3, 60, 5, 7),
    ),
    "the same layout": (
        (4, 96, 48),
        (3, 50, 60),
        (4, 1, 48),
        (4, 96, 1),
        (4, 1, 1),
    ),
    # An input expanded along one dim: its stride there is 0 where the dim
    # has several elements and a plain tensor's where it has one.
    "the same layout, dim 0 expanded": (
        (1, 96, 48),
        (4, 96, 48),
        (4, 1, 48),
    ),
    "the same layout, dim 1 expanded": (
        (4, 1, 48),
        (4, 96, 48),
    ),
    "from channels last, dim 0 expanded": (
        (1, 48, 96),
        (4, 48, 96),
    ),
    "from channels last, dim 2 expanded": (
        (4, 48, 1),
        (4, 48, 96),
    ),
}


def _site_call(
    kind: str, shape: tuple[int, ...]
) -> tuple[helion.Kernel, tuple[object, ...]]:
    """The kernel of ``_SITE_SHAPES[kind]`` and its arguments at ``shape``."""
    bf16 = torch.bfloat16
    if kind == "padded keys":
        return _padded_keys, (_keys(*shape), 7)
    kind, _, expanded = kind.partition(", dim ")
    if expanded:
        held = list(shape)
        held[int(expanded[0])] = 1
        x = torch.empty(held, dtype=bf16).expand(shape)
    else:
        x = torch.empty(shape, dtype=bf16)
    if kind == "two loads":
        return _channels_last_of_a_sum, (x, torch.empty_like(x), False)
    kernel = {
        "from channels last": _from_channels_last,
        "to channels last": _channels_last,
        "NCHW to NHWC": _nchw_to_nhwc,
        "the same layout": _batched_scale,
    }[kind]
    return kernel, (x,)


# One case per kernel of ``_SITE_SHAPES`` and, for the expanded inputs, per
# dim whose stride changes with its extent.
@pytest.mark.parametrize("kind", list(_SITE_SHAPES))
def test_the_search_space_is_the_same_at_every_shape(kind: str) -> None:
    """``autotune_multi`` takes a kernel's shapes together only when their
    search spaces are equal (it compares ``multi_shape_fingerprint``): every
    shape of ``_SITE_SHAPES`` is a site, with one fingerprint per kernel,
    whatever the strides its tensors bind to there, a broadcast input's stride
    of 0 among them."""
    with cpu_render_target():
        fingerprints = set()
        for shape in _SITE_SHAPES[kind]:
            kernel, args = _site_call(kind, shape)
            bound = cpu_bind(kernel, args)
            assert bound.config_spec.cute_staged_batched_store_sites, shape
            fingerprints.add(multi_shape_fingerprint(bound))
        assert len(fingerprints) == 1


def test_a_kernel_that_keeps_its_layout_has_the_knobs_too() -> None:
    """The admission reads no stride: a copy in the layout it was loaded in
    has the structure of a layout change, so the staged store is offered
    and the sink searched there too; its default config with the knob set
    is accepted."""
    with cpu_render_target():
        for kernel, args in (
            (_batched_scale, (torch.empty(4, 96, 48, dtype=torch.bfloat16),)),
            (
                _scaled_by_a_plane,
                (
                    torch.empty(4, 6, 48, 96, dtype=torch.bfloat16),
                    torch.empty(4, 6, 48, dtype=torch.bfloat16),
                ),
            ),
        ):
            bound = cpu_bind(kernel, args)
            spec = bound.config_spec
            assert spec.cute_staged_batched_store_sites
            search = _search(bound)
            assert search["cute_staged_store"] == ()
            assert search["cute_vloop_sink"] == _SEARCHED
            config = spec.normalized_config(
                helion.Config(
                    **{**spec.default_config().config, "cute_staged_store": True}
                )
            )
            assert config.config["cute_staged_store"] is True


# One case per condition of ``staged_batched_store_sites``.
@pytest.mark.parametrize(
    "case",
    [
        "no load over the store's tiles",
        "a load over other tiles only",
        "rank 2",
        "dynamic shapes",
        "a second stored tensor",
        "two phases",
        "in place",
        "an atomic",
        "int8",
        "fp64",
        "fp64 from bf16 loads",
    ],
)
def test_the_staged_store_is_not_offered_off_the_structure(case: str) -> None:
    """Each leaves the search space as it was and rejects the knob: two
    stores along two tiles without a load of their tiles, a plane spread
    along a fourth tile (its load has three of the store's four tiles), a
    rank-2 transposed store (its rows are as long as the tile is wide),
    dynamic shapes, a second stored tensor (another loop's), a second
    phase, a store into the tensor the kernel loads, a kernel that is not
    pointwise, and dtypes the staged flush has no packets of (stored from
    loads of those dtypes, and fp64 from bf16 loads)."""
    bf16 = torch.bfloat16
    kernel, args = {
        "no load over the store's tiles": (
            _stored_both_ways,
            (torch.empty(4, 48, dtype=bf16),),
        ),
        "a load over other tiles only": (
            _plane_along_a_fourth_tile,
            (torch.empty(4, 6, 48, dtype=bf16), 96),
        ),
        "rank 2": (_scaled_transpose, (torch.empty(96, 512),)),
        "dynamic shapes": (
            _channels_last_dynamic,
            (torch.empty(4, 96, 48, dtype=bf16),),
        ),
        "a second stored tensor": (
            _channels_last_beside_a_loop,
            (torch.empty(4, 96, 48, dtype=bf16), torch.empty(64, dtype=bf16)),
        ),
        "two phases": (
            _channels_last_in_two_phases,
            (torch.empty(4, 96, 48, dtype=bf16),),
        ),
        "in place": (
            _channels_last_in_place,
            (torch.empty(4, 48, 48, dtype=bf16), True),
        ),
        "an atomic": (
            _channels_last_and_an_atomic,
            (torch.empty(4, 96, 48, dtype=bf16),),
        ),
        "int8": (_from_channels_last, (torch.empty(4, 48, 96, dtype=torch.int8),)),
        "fp64": (_from_channels_last, (torch.empty(4, 48, 96, dtype=torch.float64),)),
        "fp64 from bf16 loads": (
            _two_layouts_summed_in_fp64,
            (torch.empty(4, 96, 48, dtype=bf16), torch.empty(4, 48, 96, dtype=bf16)),
        ),
    }[case]
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert not spec.cute_staged_batched_store_sites
        search = _search(bound)
        assert "cute_staged_store" not in search
        assert search["cute_vloop_sink"][-2:] == ("search", "False")
        with pytest.raises(exc.InvalidConfig, match="cute_staged_store requires"):
            spec.normalized_config(
                helion.Config(
                    **{**spec.default_config().config, "cute_staged_store": True}
                )
            )


def test_a_stack_tensor_access_has_no_layout_to_read() -> None:
    """A load through ``hl.stacktensor_like`` names a tuple, not a traced
    tensor: the kernel binds, and it is no site."""
    args = (
        torch.zeros(4, dtype=torch.uint64),
        torch.empty(4, dtype=torch.bfloat16),
    )
    with cpu_render_target():
        spec = cpu_bind(_stacked_columns, args).config_spec
        assert spec.pointwise_facts
        assert not spec.cute_staged_batched_store_sites


# ---------------------------------------------------------------------------
# The seed of a batched layout change whose stores the block stages
# ---------------------------------------------------------------------------


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_ahead_of_the_batch(x: torch.Tensor) -> torch.Tensor:
    """Channels-last ``[N, S, C]`` into ``[C, N, S]``: the batch dim lies
    between the channels and the positions of the output."""
    n, plane, channels = x.shape
    out = torch.empty([channels, n, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
        out[tile_c, tile_n, tile_s] = x[tile_n, tile_s, tile_c].permute(2, 0, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_shifted_back(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The channels of ``x`` from 16 on, stored channels-last from the
    first channel of ``out`` on: tiles that begin at 16 and a store
    subscript that adds -16 to the tile's index."""
    n, channels, plane = x.shape
    for tile_n, tile_c, tile_s in hl.tile([0, 16, 0], [n, channels, plane]):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        out[tile_n, tile_s, tile_c.index + (-16)] = value
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_channels_last_in_channel_tiles(
    x: torch.Tensor, smallest: hl.constexpr
) -> torch.Tensor:
    """``_from_channels_last`` with channel tiles of ``smallest`` or more."""
    n, plane, channels = x.shape
    out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
    block_c = hl.register_block_size(smallest, 2048)
    for tile_n, tile_s, tile_c in hl.tile(
        [n, plane, channels], block_size=[None, None, block_c]
    ):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_s, tile_c].permute(0, 2, 1)
    return out


def _staged_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The seeds that stage their stores."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_staged_store")
    ]


def _renders_staged(bound: BoundKernel, seed: dict[str, object]) -> bool:
    """Whether ``seed``'s code is the layout the staged seed names: every
    block stages (a shared-memory image and its barrier, no direct store of
    the output) and the loads are packets (no element load)."""
    code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    return (
        "cute.arch.alloc_smem(" in code
        and "cute.arch.sync_threads()" in code
        and ".load()" not in code
        and code.count("(out.iterator + ")
        == code.count("cute.arch.store(out.iterator + ")
    )


def test_the_staged_seed_opens_no_knob() -> None:
    """The shapes of ``test_a_batched_layout_change_offers_the_staged_store_
    at_every_shape``: the seed is planted at the first and declined at the
    others, which that test shows to share its search space."""
    with cpu_render_target():
        assert [
            len(
                _staged_seeds(
                    cpu_bind(
                        _from_channels_last,
                        (torch.empty(shape, dtype=torch.bfloat16),),
                    )
                )
            )
            for shape in _LAYOUT_SHAPES
        ] == [1, 0, 0, 0, 0, 0, 0]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_twice(
    x: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    """One ``[N, C, S]`` tensor stored channels-last in two types."""
    for tile_n, tile_s, tile_c in hl.tile(out.shape):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        out[tile_n, tile_s, tile_c] = value
        other[tile_n, tile_s, tile_c] = value.to(other.dtype)


@pytest.mark.parametrize(
    ("other", "seeded"),
    [
        pytest.param(torch.empty(4, 64, 96, dtype=torch.bfloat16), True, id="bf16"),
        pytest.param(torch.empty(4, 64, 96), True, id="fp32"),
        # The second output is contiguous along the load's tile.
        pytest.param(
            torch.empty(4, 96, 64, dtype=torch.bfloat16).permute(0, 2, 1),
            False,
            id="in_the_layout_of_the_input",
        ),
        # Its rows begin 2 bytes into a packet.
        pytest.param(
            torch.empty(4 * 64 * 96 + 8, dtype=torch.bfloat16)[1:-7].view(4, 64, 96),
            False,
            id="off_a_packet",
        ),
    ],
)
def test_two_stores_of_one_layout_change_get_the_staged_seed(
    other: torch.Tensor, seeded: bool
) -> None:
    args = (torch.empty(4, 96, 64), torch.empty(4, 64, 96), other)
    with cpu_render_target():
        bound = cpu_bind(_channels_last_twice, args)
        assert bound.config_spec.cute_staged_batched_store_sites
        seeds = _staged_seeds(bound)
        assert len(seeds) == seeded
        for seed in seeds:
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            assert code.count("cute.arch.alloc_smem(") == 2
            assert code.count("cute.arch.sync_threads()") == 1
            assert ".load()" not in code


def test_an_export_plants_no_staged_seed_for_two_arguments() -> None:
    args = (torch.empty(4, 96, 64), torch.empty(4, 64, 96), torch.empty(4, 64, 96))
    with cpu_render_target():
        bound = cpu_bind(_channels_last_twice, args)
        assert len(_staged_seeds(bound)) == 1
        host = bound.host_function
        with bound.env, host:
            heuristic = CuteTransposedStoreSeedsHeuristic
            assert heuristic._staged_layout(bound.env, host.device_ir) is not None
            bound.config_spec.unversioned_aot_owner = True
            assert heuristic._staged_layout(bound.env, host.device_ir) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_into_a_view(
    x: torch.Tensor, out: torch.Tensor, others: torch.Tensor
) -> None:
    other = others[1:]
    for tile_n, tile_s, tile_c in hl.tile(out.shape):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        out[tile_n, tile_s, tile_c] = value
        other[tile_n, tile_s, tile_c] = value


def test_a_cache_that_takes_the_binding_later_drops_that_seed() -> None:
    # Only the staged seed rests on an address here: the others that do are planted for
    # arguments and the kernel's own tensors, not for a view (``addresses_are_traced``).
    args = (torch.empty(4, 96, 64), torch.empty(4, 64, 96), torch.empty(5, 64, 96))
    with cpu_render_target():
        bound = cpu_bind(_channels_last_into_a_view, args)
        assert len(_staged_seeds(bound)) == 1
        cache = object.__new__(AOTAutotuneCache)
        cache.kernel = bound
        cache._hold_to_exported_code(bound, args)
        assert not _staged_seeds(bound)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_thrice(
    x: torch.Tensor, out: torch.Tensor, others: list[torch.Tensor]
) -> None:
    for tile_n, tile_s, tile_c in hl.tile(out.shape):
        value = x[tile_n, tile_c, tile_s].permute(0, 2, 1)
        out[tile_n, tile_s, tile_c] = value
        others[0][tile_n, tile_s, tile_c] = value * 2
        others[1][tile_n, tile_s, tile_c] = value * 3


def test_two_outputs_in_one_argument_are_no_site() -> None:
    # Nothing tells the members of a list apart, so the pass would decline.
    out, *others = (torch.empty(4, 64, 96) for _ in range(3))
    with cpu_render_target():
        bound = cpu_bind(_channels_last_thrice, (torch.empty(4, 96, 64), out, others))
        assert not bound.config_spec.cute_staged_batched_store_sites


def test_the_images_of_two_stores_share_the_seeds_budget() -> None:
    # The seed's tile holds whole rows of the store: 32 x 128 elements here, 16 KiB of
    # fp32 or 8 KiB of bf16. The images of all stores may take 24 KiB.
    x = torch.empty(4, 128, 128)
    fp32 = torch.empty(4, 128, 128)
    with cpu_render_target():
        assert len(_staged_seeds(cpu_bind(_channels_last_into, (x, fp32)))) == 1
        for other, seeded in ((fp32.bfloat16(), True), (fp32.clone(), False)):
            bound = cpu_bind(_channels_last_twice, (x, fp32, other))
            assert len(_staged_seeds(bound)) == seeded


def test_a_layout_change_beside_other_loads_gets_the_knob_without_the_seed() -> None:
    """Two loads stored channels-last, at a shape where one load gets the
    seed: the staged store can stage it, so the knob is offered, but the
    seed is proven for a pure layout change, one load and its stores.  The
    sum of two loads computes; the selection between two loads moves values
    only and is declined for its second load."""
    x = torch.empty(4, 96, 64, dtype=torch.bfloat16)
    with cpu_render_target():
        assert len(_staged_seeds(cpu_bind(_channels_last, (x,)))) == 1
        for kernel, last in (
            (_channels_last_of_a_sum, False),
            (_channels_last_of_either, 32),
        ):
            bound = cpu_bind(kernel, (x, torch.empty_like(x), last))
            assert bound.config_spec.cute_staged_batched_store_sites
            assert "cute_staged_store" in _search(bound)
            assert _staged_seeds(bound) == []


def test_a_pure_layout_change_gets_the_staged_seed_behind_the_direct_ones() -> None:
    """The keys of ``pointwise_2db21af13668``: rows of 32 bf16 (64 bytes)
    loaded, rows of 56 stored.  Four packet threads hold a row and two heads
    sit behind them on thread axis 1 (a cache line per row of eight
    threads); 16 token threads take four tokens each, strided, with the
    V-loop sunk under them; the batch tile has one element, under the
    occupancy floor of a batch of 512, which the heuristic lowers."""
    with cpu_render_target():
        bound = cpu_bind(_padded_keys, (_keys(512, 16, 32, 49), 7))
        spec = bound.config_spec
        seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
        (seed,) = _staged_seeds(bound)
        # (behind it the tiles whose loads go through shared memory)
        assert seeds[: -len(_tiles_through_smem(bound))][-1] == seed
        assert seed == {
            "block_sizes": [1, 2, 32, 64],
            "num_threads": [1, 2, 4, 16],
            "cute_vector_widths": [1, 1, 8, 1],
            "cute_lane_layouts": ["blocked", "blocked", "blocked", "strided"],
            "loop_orders": [[2, 1, 3, 0]],
            "cute_vloop_sink": True,
            "cute_staged_store": True,
        }
        # The batch tile's sizes: 1 to 512, where the floor kept 16 and up.
        fragment = spec.block_sizes.block_id_lookup(0)._fragment(spec)
        assert (fragment.low, fragment.high) == (1, 512)
        code = bound.to_code(spec.normalized_config(helion.Config(**seed)))
        # 4096 blocks of 4 x 2 x 16 threads.
        assert "(4096,), x, out, block=(4, 2, 16)" in code
        # One predicated 16-byte packet per token lane, no element load.
        assert code.count("_cute_load_v16b_if(") == 1
        assert "for lane_3 in range(4):" in code
        assert ".load()" not in code
        # Every store staged: 2 heads x 32 rows x 56 and seven gaps of a
        # packet, one after each packet thread's 8 rows.
        assert "= cute.arch.alloc_smem(cutlass.BFloat16, 3640, alignment=16)" in code
        assert code.count("(out.iterator + ") == code.count(
            "cute.arch.store(out.iterator + "
        )
        assert (
            "+ cutlass.Int32(1 * cutlass.Int32(cute.arch.thread_idx()[0]) + "
            "4 * cutlass.Int32(cute.arch.thread_idx()[1])) * 8).store(" in code
        )
        assert "// cutlass.Uint32(56)) * 1) * 8" in code


@pytest.mark.parametrize(
    ("kernel", "args", "seed"),
    [
        # Rows of 64 elements: eight packet threads hold a line themselves.
        (
            _padded_keys,
            (_keys(40, 6, 64, 49), 7),
            {
                "block_sizes": [1, 1, 64, 64],
                "num_threads": [1, 1, 8, 16],
                "cute_vector_widths": [1, 1, 8, 1],
                "loop_orders": [[2, 3, 0, 1]],
            },
        ),
        # Six heads: two divide them.  Rows of 16 fp32 (four packets).
        (
            _padded_keys,
            (_keys(40, 6, 16, 49, torch.float32), 7),
            {
                "block_sizes": [1, 2, 16, 64],
                "num_threads": [1, 2, 4, 16],
                "cute_vector_widths": [1, 1, 4, 1],
                "loop_orders": [[2, 1, 3, 0]],
            },
        ),
        # Rows of 96 in blocks of four packets: no block holds a whole row,
        # so the heads behind it continue no row of threads.
        (
            _padded_keys,
            (_keys(40, 6, 96, 49), 7),
            {
                "block_sizes": [1, 1, 32, 64],
                "num_threads": [1, 1, 4, 16],
                "cute_vector_widths": [1, 1, 8, 1],
                "loop_orders": [[2, 3, 0, 1]],
            },
        ),
        # Five heads: no two of them side by side; the row's four packet
        # threads read half a line.
        (
            _padded_keys,
            (_keys(40, 5, 32, 49), 7),
            {
                "block_sizes": [1, 1, 32, 64],
                "num_threads": [1, 1, 4, 16],
                "cute_vector_widths": [1, 1, 8, 1],
                "loop_orders": [[2, 3, 0, 1]],
            },
        ),
        # Three tiles: 96 channels in blocks of four packets, the positions
        # (the store's tile, whose threads follow) continuing the rows.
        (
            _from_channels_last,
            (torch.empty(4, 48, 96, dtype=torch.bfloat16),),
            {
                "block_sizes": [1, 64, 32],
                "num_threads": [1, 16, 4],
                "cute_vector_widths": [1, 1, 8],
                "loop_orders": [[2, 1, 0]],
            },
        ),
        # The first 96 of the loaded tensor's 128 channels: the tile's rows
        # of 96, in blocks of four packets as above (blocks of eight would
        # divide 128 and leave the tile a partial block).
        (
            _from_channels_last_window,
            (
                torch.empty(4, 48, 128, dtype=torch.bfloat16),
                torch.empty(4, 96, 48, dtype=torch.bfloat16),
                0,
                96,
            ),
            {
                "block_sizes": [1, 64, 32],
                "num_threads": [1, 16, 4],
                "cute_vector_widths": [1, 1, 8],
                "loop_orders": [[2, 1, 0]],
            },
        ),
        # Rows of one packet: eight rows of the plane side by side.
        (
            _nchw_to_nhwc,
            (torch.empty(4, 96, 8, 8, dtype=torch.bfloat16),),
            {
                "block_sizes": [1, 128, 8, 8],
                "num_threads": [1, 32, 8, 1],
                "cute_vector_widths": [1, 1, 1, 8],
                "loop_orders": [[3, 2, 1, 0]],
            },
        ),
    ],
)
def test_the_staged_seed_lays_the_packet_threads_along_the_loads_rows(
    kernel: helion.Kernel, args: tuple[object, ...], seed: dict[str, object]
) -> None:
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        (found,) = _staged_seeds(bound)
        assert {key: found[key] for key in seed} == seed
        code = bound.to_code(spec.normalized_config(helion.Config(**found)))
        # Packet loads only, and no direct store: every block stages.
        assert ".load()" not in code
        assert "cute.arch.alloc_smem(" in code
        assert code.count("(out.iterator + ") == code.count(
            "cute.arch.store(out.iterator + "
        )


# One case per condition of ``_staged_layout`` (the block's thread count,
# the index limit and the grid's block limit have tests of their own): the
# grid is its conditions.
@pytest.mark.parametrize(
    "case",
    [
        "a kernel that computes",
        "a mask over the loaded rows",
        "no block divides the row",
        "a quarter line",
        "the image past half the budget",
        "an unaligned output",
        "an output in the input's storage",
        "a strided output",
        "rows of a wider buffer",
        "the batch inside the block's rows",
        "the batch inside a block of whole rows",
        "a window of a dim",
        "a store shifted back onto its dim",
        "a masked store",
        "a third thread axis past 64",
        "a store tile of two elements",
        "a smallest block past the seed's",
        "a grid past the budget",
    ],
)
def test_no_staged_seed_where_its_layout_would_not_render(case: str) -> None:
    """The knob stays offered and the seed is not planted: a gelu between
    the load and the store (its code calls what the staged store's proof
    does not know, which only a render would show; the batch tile keeps its
    occupancy floor of 8), a load masked
    along its own tile (no packets), 48 positions per row (blocks of 64 and
    32 do not divide them, a block of 16 reads a quarter line), rows of 16
    with five heads (one row of two packet threads), 400 positions of 32
    channels (25600 bytes of image), an output one element into its
    storage, one that overlaps the input's storage, one of every second row
    of a buffer (the block's rows are not back to back), one whose batch
    elements are four elements apart in a wider buffer (a block's span
    then starts off a packet; the batch tile keeps its occupancy floor of
    16), an output with the
    batch dim between the channels and the positions (three blocks of
    channels: one batch element of a block is no span; nor is it with all
    32 channels in the block and four batch elements), the first 64 of 128
    channels (tiles that do not cover the output's dim), channels 16 to 112
    stored from channel 0 on (they cover it through a shifted subscript),
    a store under an ``extra_mask`` over the first 40 positions (what it
    leaves out is a hole in the block's span; the batch tile keeps its
    occupancy floor of 8), 300
    positions behind two heads' rows (128 threads of the store's tile on
    the third thread axis, which takes 64), two channels (a thread's two
    packets are adjacent in the output and stored as a row vector, so the
    block stages nothing; the batch tile keeps its occupancy floor of 16),
    channel tiles of 64 and up where the seed's hold 32, and a batch of
    4096 (32768 blocks of one batch element and two heads, which keeps the
    occupancy floor up)."""
    bf16 = torch.bfloat16
    shared = torch.empty(2 * 4 * 96 * 64, dtype=bf16)
    kernel, args = {
        "a kernel that computes": (
            _channels_last_of_gelu,
            (torch.empty(256, 96, 64, dtype=bf16),),
        ),
        "a mask over the loaded rows": (
            _from_channels_last_masked_load,
            (torch.empty(4, 48, 96, dtype=bf16), 90),
        ),
        "no block divides the row": (
            _channels_last,
            (torch.empty(4, 96, 48, dtype=bf16),),
        ),
        "a quarter line": (_padded_keys, (_keys(40, 5, 16, 49), 7)),
        "the image past half the budget": (
            _from_channels_last,
            (torch.empty(4, 400, 32, dtype=bf16),),
        ),
        "an unaligned output": (
            _channels_last_into,
            (
                torch.empty(4, 96, 64, dtype=bf16),
                torch.empty(4 * 64 * 96 + 1, dtype=bf16)[1:].view(4, 64, 96),
            ),
        ),
        "an output in the input's storage": (
            _channels_last_into,
            (
                shared[: 4 * 96 * 64].view(4, 96, 64),
                shared[4 * 96 * 32 : 4 * 96 * 96].view(4, 64, 96),
            ),
        ),
        "a strided output": (
            _channels_last_into,
            (
                torch.empty(4, 96, 64, dtype=bf16),
                torch.empty(4, 128, 96, dtype=bf16)[:, ::2],
            ),
        ),
        "rows of a wider buffer": (
            _channels_last_into,
            (
                torch.empty(1024, 96, 128, dtype=bf16),
                _rows_of_a_wider_buffer(1024, 128, 96, gap=4),
            ),
        ),
        "the batch inside the block's rows": (
            _channels_ahead_of_the_batch,
            (torch.empty(4, 48, 96, dtype=bf16),),
        ),
        "the batch inside a block of whole rows": (
            _channels_ahead_of_the_batch,
            (torch.empty(4, 48, 32, dtype=bf16),),
        ),
        "a window of a dim": (
            _from_channels_last_window,
            (
                torch.empty(3, 48, 128, dtype=bf16),
                torch.empty(3, 128, 48, dtype=bf16),
                0,
                64,
            ),
        ),
        "a store shifted back onto its dim": (
            _channels_last_shifted_back,
            (torch.empty(4, 112, 64, dtype=bf16), torch.empty(4, 64, 96, dtype=bf16)),
        ),
        "a masked store": (
            _channels_last_masked_positions,
            (torch.empty(256, 96, 64, dtype=bf16), 40),
        ),
        "a third thread axis past 64": (_padded_keys, (_keys(40, 6, 16, 293), 7)),
        "a store tile of two elements": (
            _channels_last,
            (torch.empty(8192, 2, 64, dtype=bf16),),
        ),
        "a smallest block past the seed's": (
            _from_channels_last_in_channel_tiles,
            (torch.empty(4, 48, 96, dtype=bf16), 64),
        ),
        "a grid past the budget": (_padded_keys, (_keys(4096, 16, 32, 49), 7)),
    }[case]
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert spec.cute_staged_batched_store_sites
        assert _staged_seeds(bound) == []
        floor = {
            "a grid past the budget": 16,
            "a kernel that computes": 8,
            "a masked store": 8,
            "a store tile of two elements": 16,
            "rows of a wider buffer": 16,
        }.get(case)
        if floor is not None:
            fragment = spec.block_sizes.block_id_lookup(0)._fragment(spec)
            assert fragment.low == floor
            assert spec.cute_staged_lowered_floors == ()


def test_the_staged_seed_is_planted_for_the_twins_of_the_declined() -> None:
    """The neighbours of ``test_no_staged_seed_where_its_layout_would_not_
    render``'s cases that the seed serves, each rendered: each condition
    decides alone."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        for kernel, args in (
            (_from_channels_last, (torch.empty(4, 48, 96, dtype=bf16),)),
            (_channels_last, (torch.empty(4, 96, 64, dtype=bf16),)),
            (_padded_keys, (_keys(40, 6, 16, 49), 7)),
            (_from_channels_last, (torch.empty(4, 380, 32, dtype=bf16),)),
            (
                _channels_last_into,
                (
                    torch.empty(4, 96, 64, dtype=bf16),
                    torch.empty(4, 64, 96, dtype=bf16),
                ),
            ),
            (_channels_ahead_of_the_batch, (torch.empty(1, 48, 32, dtype=bf16),)),
            (
                _from_channels_last_in_channel_tiles,
                (torch.empty(4, 48, 96, dtype=bf16), 32),
            ),
            (_padded_keys, (_keys(1024, 16, 32, 49), 7)),
            # The masked store's kernel without the mask, 150 positions
            # behind the two heads' rows (64 threads on the third axis),
            # three channels (one thread of four lanes, one masked), batch
            # elements a whole packet apart in a wider buffer, and the
            # padded keys through the port's dtype conversions.
            (_channels_last, (torch.empty(256, 96, 64, dtype=bf16),)),
            (_padded_keys, (_keys(40, 6, 16, 143), 7)),
            (_padded_keys_through_fp32, (_keys(40, 6, 16, 49), 7)),
            (_channels_last, (torch.empty(8192, 3, 64, dtype=bf16),)),
            (
                _channels_last_into,
                (
                    torch.empty(1024, 96, 128, dtype=bf16),
                    _rows_of_a_wider_buffer(1024, 128, 96, gap=8),
                ),
            ),
        ):
            bound = cpu_bind(kernel, args)
            (seed,) = _staged_seeds(bound)
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            # Every block stages, from packet loads.
            assert "cute.arch.alloc_smem(" in code, args
            assert ".load()" not in code, args
            assert code.count("(out.iterator + ") == code.count(
                "cute.arch.store(out.iterator + "
            ), args


def test_a_planted_staged_seed_stages_on_the_callers_layouts() -> None:
    """Outputs and inputs whose batch elements lie apart in a wider buffer
    (``_rows_of_a_wider_buffer``): strides of the caller's, outside a
    block's span.  The seed is planted where every block's span starts on
    a packet, each planted seed renders staged, and where none is planted
    no floor comes down.  One case per value of an axis: the gap between
    the output's batch elements (none, part of a packet, whole packets,
    whole packets and one element), the elements of a packet (eight bf16,
    four fp32), a batch of four and one of 1024 with a floored batch tile,
    the gap on the input (the load's packet proof holds it to whole
    packets), and an empty batch."""
    bf16, fp32 = torch.bfloat16, torch.float32
    with cpu_render_target():
        for batch, dtype, out_gap, in_gap, planted in (
            (4, bf16, 0, 0, True),
            (4, bf16, 1, 0, False),
            (4, bf16, 4, 0, False),
            (4, bf16, 8, 0, True),
            (4, bf16, 4097, 0, False),
            (1024, bf16, 4, 0, False),
            (1024, bf16, 4096, 0, True),
            (4, fp32, 2, 0, False),
            (4, fp32, 4, 0, True),
            (4, bf16, 0, 1, False),
            (4, bf16, 0, 8, True),
            (0, bf16, 0, 0, False),
        ):
            case = (batch, dtype, out_gap, in_gap)
            _channels_last_into.reset()
            bound = cpu_bind(
                _channels_last_into,
                (
                    _rows_of_a_wider_buffer(batch, 96, 128, gap=in_gap, dtype=dtype),
                    _rows_of_a_wider_buffer(batch, 128, 96, gap=out_gap, dtype=dtype),
                ),
            )
            spec = bound.config_spec
            seeds = _staged_seeds(bound)
            assert len(seeds) == planted, case
            assert all(_renders_staged(bound, seed) for seed in seeds), case
            if not planted:
                assert spec.cute_staged_lowered_floors == (), case
            if batch == 1024:
                low = spec.block_sizes.block_id_lookup(0)._fragment(spec).low
                assert low == (1 if planted else 16), case
    _channels_last_into.reset()


@pytest.fixture
def reset_under_patch() -> Iterator[Callable[[helion.Kernel], None]]:
    """Reset one of the module's kernels for a bind under a monkeypatch, and
    once more when the test ends, passed or failed: a kernel that a failed
    assertion left bound under the patch would fail the tests that bind it
    afterwards in the same worker."""
    kernels: list[helion.Kernel] = []

    def reset(kernel: helion.Kernel) -> None:
        kernel.reset()
        kernels.append(kernel)

    yield reset
    for kernel in kernels:
        kernel.reset()


def test_the_staged_seed_keeps_to_the_seeds_block(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
) -> None:
    """150 positions of two heads' rows: 64 token threads behind the eight
    packet threads' rows, the 512 threads of a seed's block.  (At today's
    shared-memory budget the image's bound implies it: a smaller block
    shows the condition.)"""
    args = (_keys(40, 6, 32, 143), 7)
    with cpu_render_target():
        (seed,) = _staged_seeds(cpu_bind(_padded_keys, args))
        assert seed["num_threads"] == [1, 2, 4, 64]
        monkeypatch.setattr(CuteTransposedStoreSeedsHeuristic, "SEED_CTA_THREADS", 256)
        reset_under_patch(_padded_keys)
        assert _staged_seeds(cpu_bind(_padded_keys, args)) == []


@pytest.mark.parametrize("target", [128, 148])
def test_staged_floor_uses_the_grid_budget_of_the_bound_device(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
    target: int,
) -> None:
    # 8960 programs fit on the 148-SM target but exceed 128 * 64.
    # The current device is the other one in each case.
    with cpu_render_target(fake_device_sm_count=276 - target, num_sm=target):
        monkeypatch.setattr(ConfigSpec, "grid_compute_units", lambda self: target)
        reset_under_patch(_padded_keys)
        bound = cpu_bind(_padded_keys, (_keys(1120, 16, 32, 49), 7))
        assert bool(_staged_seeds(bound)) is (target == 148)


@pytest.mark.parametrize("raised", ["before", "since"])
def test_the_staged_seed_lowers_no_floor_of_another_surface(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
    raised: str,
) -> None:
    """Padded keys of 1024 batch elements: the seed's block of one batch
    element lies under the occupancy floor, which comes down once the
    seeds are planted (the direct seeds are sized at the floor's block of
    16).  Under a floor of two that another surface raised before the
    occupancy floor, or one it has raised to 32 since, the seed is not
    planted and the tile's floor stays."""
    args = (_keys(1024, 16, 32, 49), 7)
    occupancy_floor = ConfigSpec.raise_grid_block_minimums

    def raise_minimums(spec: ConfigSpec) -> None:
        batch = spec.block_sizes.block_id_lookup(0)
        if raised == "before":
            batch.autotuner_min = 2
        occupancy_floor(spec)
        if raised == "since":
            batch.autotuner_min = 32

    with cpu_render_target():
        bound = cpu_bind(_padded_keys, args)
        spec = bound.config_spec
        batch = spec.block_sizes.block_id_lookup(0)
        assert batch.occupancy_floor == (1, 16)
        assert batch._fragment(spec).low == 1
        (seed,) = _staged_seeds(bound)
        assert seed["block_sizes"][0] == 1
        # The other seeds keep the floor's block, as without the staged seed.
        direct = _batched_seeds(bound)
        assert direct
        assert {seed["block_sizes"][0] for seed in direct} == {16}

        monkeypatch.setattr(ConfigSpec, "raise_grid_block_minimums", raise_minimums)
        reset_under_patch(_padded_keys)
        bound = cpu_bind(_padded_keys, args)
        spec = bound.config_spec
        batch = spec.block_sizes.block_id_lookup(0)
        assert spec.cute_staged_batched_store_sites
        assert _staged_seeds(bound) == []
        assert batch._fragment(spec).low == {"before": 16, "since": 32}[raised]


@pytest.mark.parametrize(
    ("kernel", "shape", "floor"),
    [
        (_from_channels_last, (512, 49, 384), 16),
        (_channels_last, (256, 96, 64), 8),
        (_nchw_to_nhwc, (256, 96, 8, 8), 16),
    ],
)
def test_the_staged_seed_leaves_every_other_seed_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    floor: int,
) -> None:
    """The heuristics size their seeds from the search floor they see
    (``cute_pointwise_vec`` its batch tile), so the floor under the staged
    seed comes down after all of them: the other seeds, in their order, are
    the ones planted without the staged seed, which comes last of its
    heuristic's, and the search then starts the batch tile at one.  A
    second round of seeding (``compiler_seed_configs`` on the bound kernel)
    plants the seeds of the first."""
    args = (torch.empty(shape, dtype=torch.bfloat16),)
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
        (staged,) = _staged_seeds(bound)
        batch = spec.block_sizes.block_id_lookup(0)
        assert batch.occupancy_floor == (1, floor)
        assert batch._fragment(spec).low == 1
        assert staged["block_sizes"][0] == 1

        # A second round of seeding on the bound kernel starts from the
        # floors of the first: the same seeds, the staged one among them.
        with bound.env, bound.host_function:
            again = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        assert [dict(seed.config) for seed in again] == seeds
        assert batch._fragment(spec).low == 1

        monkeypatch.setattr(
            CuteTransposedStoreSeedsHeuristic,
            "_staged_layout",
            classmethod(lambda cls, env, device_ir: None),
        )
        reset_under_patch(kernel)
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert spec.block_sizes.block_id_lookup(0)._fragment(spec).low == floor
        without = [dict(seed.config) for seed in spec.compiler_seed_configs]
        assert _staged_seeds(bound) == []
        assert [seed for seed in seeds if seed != staged] == without
        assert {seed["block_sizes"][0] for seed in without} >= {floor}


def test_no_floor_is_lowered_with_the_heuristics_disabled() -> None:
    """``disable_autotuner_heuristics`` plants no seed, so the batch tile of
    the padded keys keeps its occupancy floor."""
    unseeded = helion.kernel(
        _padded_keys.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    with cpu_render_target():
        bound = cpu_bind(unseeded, (_keys(1024, 16, 32, 49), 7))
        spec = bound.config_spec
        batch = spec.block_sizes.block_id_lookup(0)
        assert spec.cute_staged_batched_store_sites
        assert not spec.compiler_seed_configs
        assert batch.occupancy_floor == (1, 16)
        assert batch._fragment(spec).low == 16


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "site", "floor"),
    [
        (_batched_scale, (512, 49, 384), torch.float64, False, 16),
        (_channels_last_masked, (256, 96, 64), torch.bfloat16, True, 8),
    ],
)
def test_a_floor_another_surface_lowered_stays_down(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    site: bool,
    floor: int,
) -> None:
    """A round of seeding puts back the floors the staged seed lowered and
    no other.  A batch tile's floor that another surface lowered after the
    occupancy floor was raised (as the resident-reduction seeds lower one)
    stays down, in the first round and in a second: on an fp64 copy, which
    is no site, and on a masked store of the staged-store class, where the
    seed is not planted."""
    occupancy_floor = ConfigSpec.raise_grid_block_minimums

    def raise_then_lower(spec: ConfigSpec) -> None:
        occupancy_floor(spec)
        spec.block_sizes.block_id_lookup(0).drop_occupancy_floor()

    monkeypatch.setattr(ConfigSpec, "raise_grid_block_minimums", raise_then_lower)
    reset_under_patch(kernel)
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.empty(shape, dtype=dtype),))
        spec = bound.config_spec
        batch = spec.block_sizes.block_id_lookup(0)
        assert bool(spec.cute_staged_batched_store_sites) == site
        assert _staged_seeds(bound) == []
        assert batch.occupancy_floor == (1, floor)
        assert batch._fragment(spec).low == 1
        with bound.env, bound.host_function:
            compiler_seed_configs(bound.env, bound.host_function.device_ir)
        assert batch._fragment(spec).low == 1


def test_no_floor_is_lowered_where_the_seed_is_not_planted(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
) -> None:
    """A heuristic whose seeds fail plants none (``compiler_seed_configs``
    goes on to the next one): the batch tile of the padded keys keeps its
    occupancy floor."""

    def fail(
        cls: type[CuteTransposedStoreSeedsHeuristic], env: object, device_ir: object
    ) -> list[helion.Config]:
        raise RuntimeError("no seeds")

    monkeypatch.setattr(
        CuteTransposedStoreSeedsHeuristic, "get_seed_configs", classmethod(fail)
    )
    reset_under_patch(_padded_keys)
    with cpu_render_target():
        bound = cpu_bind(_padded_keys, (_keys(1024, 16, 32, 49), 7))
        spec = bound.config_spec
        batch = spec.block_sizes.block_id_lookup(0)
        assert spec.cute_staged_batched_store_sites
        assert _staged_seeds(bound) == []
        assert batch.occupancy_floor == (1, 16)
        assert batch._fragment(spec).low == 16


@pytest.mark.parametrize("tensor", ["stored", "loaded"])
def test_the_staged_seed_keeps_every_index_below_the_index_limit(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
    tensor: str,
) -> None:
    """The staged store's proof holds every index to 32 bits, a masked
    lane's too, in both tensors, by their own strides.  Stored: the last
    block of the padded keys reaches element 39 x 10752 + 5 x 1792 + 31 x
    56 + 63 = 430087 of the output (56 positions in a block of 64).
    Loaded: channels-last from batch elements 4096 elements apart in a
    wider buffer reaches element 3 x 16384 + 127 x 128 + 127 = 65535 of the
    input (96 channels in a block of 128), past the output's 49183.  The
    limit is the staged store's own (``span_layout`` asks it for the seed
    and for the proof): one more than the reach is planted and renders
    staged, the reach itself is not planted."""
    kernel, args, reach = {
        "stored": (_padded_keys, (_keys(40, 6, 32, 49), 7), 430087),
        "loaded": (
            _channels_last_into,
            (
                _rows_of_a_wider_buffer(4, 96, 128, gap=4096),
                torch.empty(4, 128, 96, dtype=torch.bfloat16),
            ),
            65535,
        ),
    }[tensor]
    with cpu_render_target():
        for limit, planted in ((reach + 1, 1), (reach, 0)):
            monkeypatch.setattr(staged_stores, "_INDEX_RANGE", (-limit, limit))
            reset_under_patch(kernel)
            bound = cpu_bind(kernel, args)
            seeds = _staged_seeds(bound)
            assert len(seeds) == planted
            assert all(_renders_staged(bound, seed) for seed in seeds)


def test_the_staged_seed_keeps_to_the_grid_the_staged_store_takes(
    monkeypatch: pytest.MonkeyPatch,
    reset_under_patch: Callable[[helion.Kernel], None],
) -> None:
    """The staged store declines a grid past its block limit
    (``grid_admitted``, asked for the seed and for the pass), under an
    occupancy floor or not: one batch element of three blocks of two heads
    is three blocks, and the seed lowers no floor for them."""
    args = (_keys(1, 6, 32, 49), 7)
    with cpu_render_target():
        for limit, planted in ((3, 1), (2, 0)):
            monkeypatch.setattr(staged_stores, "_MAX_BLOCKS", limit)
            reset_under_patch(_padded_keys)
            bound = cpu_bind(_padded_keys, args)
            seeds = _staged_seeds(bound)
            assert len(seeds) == planted
            assert all(_renders_staged(bound, seed) for seed in seeds)
            assert bound.config_spec.cute_staged_lowered_floors == ()


def test_register_transpose_seeds_admit_lane_invariant_load_mask() -> None:
    """A batched transpose whose load ``extra_mask`` depends only on the
    store-contiguous tile (not the load-contiguous tile) still gets 2D
    register-transpose seeds that lower to ``_reg2d_vec`` + predicated wide
    loads, while a load mask varying along the load-contiguous tile declines."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def padded_transpose(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_z, tile_y, tile_x in hl.tile([64, 256, 56]):
            mask = tile_x.index < 49
            val = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=mask)
            out0[tile_z, tile_y, tile_x] = torch.where(mask, val, 0.0)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def lane_masked_transpose(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_z, tile_y, tile_x in hl.tile([64, 256, 56]):
            mask = (tile_y.index < 200).reshape([tile_y, 1])
            val = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=mask)
            out0[tile_z, tile_y, tile_x] = torch.where(mask, val, 0.0)

    bf16 = torch.bfloat16
    in0 = torch.empty_strided((64, 256, 49), (256 * 49, 1, 256), dtype=bf16)
    out0 = torch.empty_strided((64, 256, 56), (256 * 56, 56, 1), dtype=bf16)
    with cpu_render_target():
        bound = cpu_bind(padded_transpose, (in0, out0), capability=(10, 3))
        reg_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if not s.config.get("cute_staged_load")
            and s.config.get("cute_vector_widths", [1, 1, 1])[1] > 1
            and s.config.get("cute_vector_widths", [1, 1, 1])[2] > 1
        ]
        assert len(reg_seeds) >= 1
        code = bound.to_code(bound.config_spec.normalized_config(reg_seeds[0]))
        assert "_reg2d_vec" in code
        assert "_cute_load_v32b_if(" in code
        assert "_cute_store_u16_vec(" in code

        # Negative control: mask varies along the load-contiguous tile (tile_y).
        in0_bad = torch.empty_strided((64, 200, 56), (256 * 56, 1, 256), dtype=bf16)
        bound_bad = cpu_bind(lane_masked_transpose, (in0_bad, out0), capability=(10, 3))
        reg_bad = [
            s
            for s in bound_bad.config_spec.compiler_seed_configs
            if not s.config.get("cute_staged_load")
            and s.config.get("cute_vector_widths", [1, 1, 1])[1] > 1
            and s.config.get("cute_vector_widths", [1, 1, 1])[2] > 1
        ]
        assert reg_bad == []


def test_gathered_load_transposed_store_opens_staged_load_and_seeds() -> None:
    """A pointwise kernel with gathered/windowed loads contiguous along
    ``tile_x`` feeding a store contiguous along ``tile_y`` opens
    ``cute_transposed_load_sites`` and plants ``cute_staged_load=True`` seeds
    that stage the store through ``_cta_store`` with coalesced packet flushes,
    while broadcast loads, odd unaligned store strides, and reductions decline."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def nhwc_to_nchw_pool(in0: torch.Tensor, out0: torch.Tensor) -> None:
        n, hw, c = out0.size()
        for tile_z, tile_y, tile_x in hl.tile([n, hw, c]):
            a = in0[2 * tile_y.index + 289 * tile_z.index.reshape([tile_z, 1]), tile_x]
            b = in0[
                1 + 2 * tile_y.index + 289 * tile_z.index.reshape([tile_z, 1]), tile_x
            ]
            out0[tile_z, tile_y, tile_x] = torch.maximum(a, b)

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def broadcast_not_transposed(
        in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor
    ) -> None:
        for tile_z, tile_y, tile_x in hl.tile([64, 32, 16]):
            v0 = in0[tile_z, tile_y, tile_x]
            v1 = in1[tile_z.index // 4, tile_y].reshape([tile_z, tile_y, 1])
            out0[tile_z, tile_y, tile_x] = v0 + v1

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def gathered_reduction(
        in0: torch.Tensor, out0: torch.Tensor, out_sum: torch.Tensor
    ) -> None:
        # Same-graph gathered load contiguous along tile_x + transposed store
        # contiguous along tile_y, beside a reduction over tile_x: every
        # gathered-transpose condition holds except the reduction exclusion.
        for tile_z, tile_y in hl.tile([16, 64]):
            for tile_x in hl.tile(128):
                val = in0[
                    2 * tile_y.index + 289 * tile_z.index.reshape([tile_z, 1]), tile_x
                ]
                out0[tile_z, tile_y, tile_x] = val
            out_sum[tile_z, tile_y] = torch.sum(
                in0[2 * tile_y.index + 289 * tile_z.index.reshape([tile_z, 1]), :].to(
                    torch.float32
                ),
                dim=-1,
            )

    bf16 = torch.bfloat16
    with cpu_render_target():
        # 1) 8x8 (64, 16B aligned) and 14x14 (196, 8B aligned) both open
        # cute_staged_load and emit _cta_store with coalesced global flushes,
        # XOR-swizzled SMEM, and load-coalesced CTA ordering.
        for hw, c in ((64, 256), (196, 256)):
            in0 = torch.empty_strided((16 * 1225, c), (c, 1), dtype=bf16)
            out0 = torch.empty_strided((16, hw, c), (hw * c, 1, hw), dtype=bf16)
            bound = cpu_bind(nhwc_to_nchw_pool, (in0, out0), capability=(10, 3))
            assert bound.config_spec.cute_transposed_load_sites
            staged = [
                s
                for s in bound.config_spec.compiler_seed_configs
                if s.config.get("cute_staged_load")
            ]
            assert len(staged) >= 2
            code = bound.to_code(bound.config_spec.normalized_config(staged[0]))
            assert "_cta_store = cute.arch.alloc_smem(" in code
            assert "cute.arch.store(out0.iterator" in code
            assert "cute.arch.load(in0.iterator" in code
            assert "_cta_order_index" in code
            assert "^" in code

        # Full-row 2D tile (block_y == store_extent == 64) still stages via
        # _cta_store with 2D row/col recovery rather than declining as rows==1.
        in_full = torch.empty_strided((16 * 1225, 256), (256, 1), dtype=bf16)
        out_full = torch.empty_strided((16, 64, 256), (64 * 256, 1, 64), dtype=bf16)
        bound_full = cpu_bind(
            nhwc_to_nchw_pool, (in_full, out_full), capability=(10, 3)
        )
        cfg_full = bound_full.config_spec.normalized_config(
            helion.Config.from_dict(
                {
                    "block_sizes": [1, 64, 64],
                    "num_threads": [1, 32, 8],
                    "cute_vector_widths": [1, 1, 8],
                    "cute_lane_layouts": ["blocked", "blocked", "blocked"],
                    "loop_orders": [[0, 1, 2]],
                    "cute_staged_load": True,
                }
            )
        )
        code_full = bound_full.to_code(cfg_full)
        assert "_cta_store = cute.arch.alloc_smem(" in code_full
        assert "^" in code_full

        # 2) Odd spatial stride (289 bf16) and size-1 dims (C=1, HW=1, N=1):
        # all keep the exact same structural_fingerprint (no autotune_multi
        # split at any shape), plant no gathered staged seeds on odd strides,
        # and stage_cta_loads declines store-mode staging at render time.
        in_odd = torch.empty_strided((16 * 1225, 256), (256, 1), dtype=bf16)
        out_odd = torch.empty_strided((16, 289, 256), (289 * 256, 1, 289), dtype=bf16)
        bound_odd = cpu_bind(nhwc_to_nchw_pool, (in_odd, out_odd), capability=(10, 3))
        assert bound_odd.config_spec.cute_transposed_load_sites
        assert (
            bound_odd.config_spec.structural_fingerprint()
            == bound_full.config_spec.structural_fingerprint()
        )
        for n_s, hw_s, c_s in ((16, 64, 1), (16, 1, 256), (1, 1, 1)):
            in_s = torch.empty_strided((n_s * 1225, c_s), (c_s, 1), dtype=bf16)
            out_s = torch.empty_strided(
                (n_s, hw_s, c_s), (hw_s * c_s, 1, hw_s), dtype=bf16
            )
            bound_s = cpu_bind(nhwc_to_nchw_pool, (in_s, out_s), capability=(10, 3))
            assert bound_s.config_spec.cute_transposed_load_sites
            assert (
                bound_s.config_spec.structural_fingerprint()
                == bound_full.config_spec.structural_fingerprint()
            )
        assert not any(
            s.config.get("cute_staged_load")
            for s in bound_odd.config_spec.compiler_seed_configs
        )
        cfg_odd = bound_odd.config_spec.normalized_config(
            helion.Config(
                block_sizes=[1, 16, 64],
                num_threads=[1, 16, 8],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                loop_orders=[[0, 1, 2]],
                cute_staged_load=True,
            )
        )
        assert "_cta_store = cute.arch.alloc_smem(" not in bound_odd.to_code(cfg_odd)

        # 3) Broadcast 2D load beside contiguous 3D load/store: NOT transposed.
        bound_bcast = cpu_bind(
            broadcast_not_transposed,
            (
                torch.empty((64, 32, 16), dtype=bf16),
                torch.empty((16, 32), dtype=bf16),
                torch.empty((64, 32, 16), dtype=bf16),
            ),
            capability=(10, 3),
        )
        assert not bound_bcast.config_spec.cute_transposed_load_sites

        # 4) Same-graph gathered load + transposed store beside a reduction:
        # declined specifically by the reduction guard in transposed_load_sites.
        bound_red = cpu_bind(
            gathered_reduction,
            (
                torch.empty_strided((16 * 1225, 128), (128, 1), dtype=bf16),
                torch.empty_strided((16, 64, 128), (64 * 128, 1, 64), dtype=bf16),
                torch.empty((16, 64), dtype=torch.float32),
            ),
            capability=(10, 3),
        )
        assert bound_red.config_spec.reduction_block_ids
        assert not bound_red.config_spec.cute_transposed_load_sites


def test_permuted_inner_seeds_cover_4d_head_permute_copies() -> None:
    """A 4D ``[B, H, S, D] <-> [B, S, H, D]`` copy sharing unit-stride ``D``
    gets unit-batch 2D ``(H, S)`` seeds with wide inner-dim packets, while a
    plain contiguous 4D copy (same mid-stride axis) gets none."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def head_permute_4d(in0: torch.Tensor, out0: torch.Tensor) -> None:
        for tile_w, tile_z, tile_y, tile_x in hl.tile([256, 8, 56, 32]):
            mask = (tile_y.index < 49).reshape([1, 1, tile_y, 1])
            val = hl.load(in0, [tile_w, tile_z, tile_y, tile_x], extra_mask=mask)
            out0[tile_w, tile_z, tile_y, tile_x] = torch.where(mask, val, 0.0)

    bf16 = torch.bfloat16
    in_perm = torch.empty_strided((256, 8, 49, 32), (37632, 32, 768, 1), dtype=bf16)
    out_perm = torch.empty_strided((256, 8, 56, 32), (14336, 1792, 32, 1), dtype=bf16)
    in_same = torch.empty_strided((256, 8, 49, 32), (12544, 1568, 32, 1), dtype=bf16)
    with cpu_render_target():
        bound = cpu_bind(head_permute_4d, (in_perm, out_perm), capability=(10, 3))
        perm_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("block_sizes") == [1, 8, 8, 32]
            and s.config.get("num_threads") == [1, 8, 8, 2]
        ]
        assert len(perm_seeds) == 1
        code = bound.to_code(bound.config_spec.normalized_config(perm_seeds[0]))
        assert "_cute_store_u16_vec(" in code

        bound_same = cpu_bind(head_permute_4d, (in_same, out_perm), capability=(10, 3))
        assert not any(
            s.config.get("block_sizes") == [1, 8, 8, 32]
            for s in bound_same.config_spec.compiler_seed_configs
        )


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _rank2_pad_transpose(in0: torch.Tensor, out0: torch.Tensor) -> None:
    m, n = out0.shape
    src_n = in0.size(1)
    for tile_y, tile_x in hl.tile([m, n]):
        mask = tile_x.index < src_n
        val = hl.load(in0, [tile_y, tile_x], extra_mask=mask.reshape([1, tile_x]))
        out0[tile_y, tile_x] = torch.where(mask.reshape([1, tile_x]), val, 0.0).to(
            torch.bfloat16
        )


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _narrow_sliding_unfold(
    in0: torch.Tensor, out0: torch.Tensor, seq_len: hl.constexpr, pad: hl.constexpr
) -> None:
    total, chan, win = out0.shape
    for tile_z, tile_y, tile_x in hl.tile([total, chan, win]):
        pos = (-pad) + tile_x.index + (tile_z.index.reshape([tile_z, 1]) % seq_len)
        mask = (pos >= 0) & (pos < seq_len)
        idx = (-pad) + tile_x.index + tile_z.index.reshape([tile_z, 1])
        val = hl.load(
            in0,
            [idx, tile_y],
            extra_mask=mask.reshape([tile_z, tile_x, 1]),
        ).permute(0, 2, 1)
        out0[tile_z, tile_y, tile_x] = torch.where(
            mask.reshape([tile_z, 1, tile_x]), val, 0.0
        ).to(torch.bfloat16)


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _strided_narrow_unfold(
    in0: torch.Tensor, out0: torch.Tensor, seq_len: hl.constexpr, pad: hl.constexpr
) -> None:
    total, chan, win = out0.shape
    for tile_z, tile_y, tile_x in hl.tile([total, chan, win]):
        pos = (-pad) + tile_x.index + 2 * (tile_z.index.reshape([tile_z, 1]) % seq_len)
        mask = (pos >= 0) & (pos < seq_len)
        idx = (-pad) + tile_x.index + 2 * tile_z.index.reshape([tile_z, 1])
        val = hl.load(
            in0,
            [idx, tile_y],
            extra_mask=mask.reshape([tile_z, tile_x, 1]),
        ).permute(0, 2, 1)
        out0[tile_z, tile_y, tile_x] = torch.where(
            mask.reshape([tile_z, 1, tile_x]), val, 0.0
        ).to(torch.bfloat16)


def test_rank2_staged_load_seed_emitted_and_renders_smem() -> None:
    """Rank-2 pure-tile transposes emit ``cute_staged_load=True`` SMEM seeds
    (``rank2_staged_load_stores`` -> ``_rank2_staged_load_seeds``), while
    kernels with a competing rank-2 store in the opposite orientation or grids
    below ``RANK2_STAGED_MIN_CTAS`` decline."""
    with cpu_render_target():
        in0 = torch.empty_strided((1024, 50265), (1, 1024), dtype=torch.bfloat16)
        out0 = torch.empty_strided((1024, 50272), (50272, 1), dtype=torch.bfloat16)
        bound = cpu_bind(_rank2_pad_transpose, (in0, out0), capability=(10, 3))
        staged_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and math.prod(s.config["num_threads"]) == 256
        ]
        assert len(staged_seeds) == 2
        assert staged_seeds[0].config["block_sizes"] == [256, 64]
        assert staged_seeds[0].config["num_threads"] == [64, 4]
        assert staged_seeds[0].config["cute_lane_layouts"] == ["strided", "strided"]
        assert staged_seeds[1].config["block_sizes"] == [128, 64]
        assert staged_seeds[1].config["num_threads"] == [32, 8]
        code = bound.to_code(bound.config_spec.normalized_config(staged_seeds[0]))
        assert "_cta_image" in code
        assert "_cute_store_u16_vec(" in code

        # Competing rank-2 store in the opposite orientation (`_cast_both_ways`)
        # with packet-aligned 16384-element rows (512x16384 -> >=128 CTAs):
        # `_rank2_staged_load_seeds` would accept it on its own, so
        # `rank2_staged_load_stores`'s opposite-store check decides the refusal.
        x = torch.empty((16384, 512), dtype=torch.float32)
        out_t = torch.empty((512, 16384), dtype=torch.bfloat16)
        bound_both = cpu_bind(_cast_both_ways, (x, out_t), capability=(10, 3))
        assert not any(
            s.config.get("cute_staged_load") is True
            for s in bound_both.config_spec.compiler_seed_configs
        )

        # Small rank-2 transpose whose 256x64 and 128x64 grids fall below
        # `RANK2_STAGED_MIN_CTAS` (1500x384 -> 36 and 72 CTAs) declines so large
        # 256-thread SMEM tiles do not underutilize the GPU.
        in_small_r2 = torch.empty_strided((1500, 384), (1, 1500), dtype=torch.bfloat16)
        out_small_r2 = torch.empty_strided((1500, 384), (384, 1), dtype=torch.bfloat16)
        bound_small_r2 = cpu_bind(
            _rank2_pad_transpose, (in_small_r2, out_small_r2), capability=(10, 3)
        )
        assert not any(
            s.config.get("cute_staged_load") is True
            and math.prod(s.config["num_threads"]) == 256
            for s in bound_small_r2.config_spec.compiler_seed_configs
        )

        # Sub-range tile loop (`hl.tile([128, 128])`) over a large (4096, 4096)
        # tensor: the 128-CTA cutoff counts the tiled loop range (2 CTAs), not
        # the full tensor dimensions (2048 CTAs), so it declines cleanly.
        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def _subrange_transpose(src: torch.Tensor, dst: torch.Tensor) -> None:
            for tile_y, tile_x in hl.tile([128, 128]):
                dst[tile_y, tile_x] = src[tile_y, tile_x]

        in_big = torch.empty_strided((4096, 4096), (1, 4096), dtype=torch.bfloat16)
        out_big = torch.empty_strided((4096, 4096), (4096, 1), dtype=torch.bfloat16)
        bound_sub = cpu_bind(_subrange_transpose, (in_big, out_big), capability=(10, 3))
        assert not any(
            s.config.get("cute_staged_load") is True
            and math.prod(s.config["num_threads"]) == 256
            for s in bound_sub.config_spec.compiler_seed_configs
        )


def test_gathered_linear_staged_store_seeds_narrow_inner_dim() -> None:
    """Gathered-load transposed stores with narrow/odd inner store dims
    (``2 <= store_extent < 16``) emit 1D linear ``cute_staged_store=True``
    seeds whose load blocks divide the channel dim cleanly, survive flat
    search-space transfer, and render both vectorized gathered loads and
    128-bit coalesced staged store flushes."""
    with cpu_render_target():
        for total, chan, win, seq_len in (
            (4096, 192, 7, 256),
            (4096, 256, 9, 256),
            (4096, 384, 9, 256),
        ):
            pad = (win - 1) // 2
            in0 = torch.empty((total, chan), dtype=torch.bfloat16)
            out0 = torch.empty((total, chan, win), dtype=torch.bfloat16)
            bound = cpu_bind(
                _narrow_sliding_unfold,
                (in0, out0, seq_len, pad),
                capability=(10, 3),
            )
            assert bound.config_spec.cute_lane_gather_store_sites is True
            staged_seeds = [
                s
                for s in bound.config_spec.compiler_seed_configs
                if s.config.get("cute_staged_store") is True
            ]
            assert 1 <= len(staged_seeds) <= 5
            for seed in staged_seeds:
                assert chan % seed.config["block_sizes"][1] == 0
                assert seed.config["loop_orders"] == [[0, 2, 1]]
            # Verify `cute_staged_store=True` survives flat-spec transfer into
            # the autotuner's initial population.
            cg = bound.config_spec.create_config_generation()
            flat_staged = [
                cfg
                for _, cfg in cg.seed_flat_config_pairs()
                if cfg.get("cute_staged_store") is True
            ]
            assert len(flat_staged) == len(staged_seeds)
            code = bound.to_code(bound.config_spec.normalized_config(staged_seeds[0]))
            assert "alloc_smem" in code
            assert "_cta_stage_packet" in code
            assert "ir.VectorType.get(" in code.split("sync_threads")[0]

        # Non-packet-aligned channel dim (chan=12 bf16 takes no 16B/32B load
        # packet) declines cleanly.
        in_small = torch.empty((64, 12), dtype=torch.bfloat16)
        out_small = torch.empty((64, 12, 7), dtype=torch.bfloat16)
        bound_small = cpu_bind(
            _narrow_sliding_unfold, (in_small, out_small, 16, 3), capability=(10, 3)
        )
        assert not any(
            s.config.get("cute_staged_store") is True
            for s in bound_small.config_spec.compiler_seed_configs
        )

        # Scaled/strided gather where `cute_lane_gather_store_sites` is False
        # must not emit `cute_staged_store=True` seeds (which would fail
        # normalization or lose the knob during flat-spec transfer).
        in_strided = torch.empty((512, 256), dtype=torch.bfloat16)
        out_strided = torch.empty((256, 256, 7), dtype=torch.bfloat16)
        bound_strided = cpu_bind(
            _strided_narrow_unfold,
            (in_strided, out_strided, 128, 3),
            capability=(10, 3),
        )
        assert bound_strided.config_spec.cute_lane_gather_store_sites is False
        assert not any(
            s.config.get("cute_staged_store") is True
            for s in bound_strided.config_spec.compiler_seed_configs
        )

        # Padded output window (stride 8 on dim 1 for extent 7) leaves holes in
        # the CTA span, so `span_layout` declines and no staged seed is planted.
        in_pad = torch.empty((4096, 192), dtype=torch.bfloat16)
        out_pad = torch.empty((4096, 192, 8), dtype=torch.bfloat16)[..., :7]
        bound_pad = cpu_bind(
            _narrow_sliding_unfold, (in_pad, out_pad, 256, 3), capability=(10, 3)
        )
        assert not any(
            s.config.get("cute_staged_store") is True
            for s in bound_pad.config_spec.compiler_seed_configs
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_mod_transpose(in0: torch.Tensor, out0: torch.Tensor) -> None:
    z, y, x = out0.size()
    for tile_z, tile_y, tile_x in hl.tile([z, y, x]):
        row = (
            512 * tile_x.index
            + 8192 * (tile_z.index.reshape([tile_z, 1]) % 16)
            + (tile_z.index.reshape([tile_z, 1]) // 16)
        )
        out0[tile_z, tile_y, tile_x] = in0[row, tile_y].permute(0, 2, 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dual_output_masked_batched_transpose(
    in0: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    s, h, d = in0.size()
    for tile_z, tile_y, tile_x in hl.tile([s, h, d]):
        mask = tile_x.index < 64
        v0 = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=mask).to(torch.float32)
        v1 = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=~mask).to(torch.float32)
        val = torch.where(mask, v0 * 2.0, v1).to(torch.bfloat16)
        out0[tile_z, tile_y, tile_x] = val
        out1[tile_z, tile_y, tile_x] = val


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_only_batched_transpose(in0: torch.Tensor, out1: torch.Tensor) -> None:
    s, h, d = in0.size()
    for tile_z, tile_y, tile_x in hl.tile([s, h, d]):
        mask = tile_x.index < 64
        v0 = hl.load(in0, [tile_z, tile_y, tile_x], extra_mask=mask).to(torch.float32)
        out1[tile_z, tile_y, tile_x] = (v0 * 2.0).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unmasked_dual_output_batched_transpose(
    in0: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    s, h, d = in0.size()
    for tile_z, tile_y, tile_x in hl.tile([s, h, d]):
        val = (in0[tile_z, tile_y, tile_x].to(torch.float32) * 2.0).to(torch.bfloat16)
        out0[tile_z, tile_y, tile_x] = val
        out1[tile_z, tile_y, tile_x] = val


def test_gathered_mod_transpose_relabels_and_seeds_multi_batch() -> None:
    """CTA-uniform ``_cute_python_mod`` (both at top level and inside counted
    batch loops) is recognized by ``staged_stores``/``staged_loads``, so
    ``stage_cta_loads`` observes the gathered load, relabels threads for
    coalesced loads, swizzles ``_cta_store``, and ``_gathered_staged_store_seeds``
    plants multi-batch CTAs (4 and 8) alongside batch-1 when the 2D box is
    <= 4 KiB."""
    in0 = torch.empty((131072, 64), dtype=torch.bfloat16)
    out0 = torch.empty((8192, 64, 16), dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(
            _gathered_mod_transpose, (in0, out0), capability=(10, 3), num_sm=160
        )
        staged = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
        ]
        batch_sizes = {s.config["block_sizes"][0] for s in staged}
        assert {1, 4, 8} <= batch_sizes
        for cfg in staged:
            code = bound.to_code(cfg)
            assert "_cta_store = cute.arch.alloc_smem(" in code
            assert "_cta_thread_" in code
            assert "_cta_store_swizzle" in code
        gen = bound.config_spec.create_config_generation()
        gen_batches = {
            cfg.config["block_sizes"][0]
            for _, cfg in gen.seed_flat_config_pairs()
            if cfg.config.get("cute_staged_load") is True
        }
        assert {1, 4, 8} <= gen_batches


def test_the_sms_of_the_kernels_device_decide_on_multi_batch_seeds() -> None:
    """Four of 1120 batches a CTA are 280 CTAs: two waves on 128 SMs, not on 148."""
    args = (
        torch.empty((131072, 64), dtype=torch.bfloat16),
        torch.empty((1120, 64, 16), dtype=torch.bfloat16),
    )
    batches = {}
    for num_sm in (128, 148):
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them on that
        # device's SM count.
        with cpu_render_target(fake_device_sm_count=num_sm, num_sm=num_sm):
            seeds = _gathered_mod_transpose.bind(args).config_spec.compiler_seed_configs
        batches[num_sm] = {
            seed.config["block_sizes"][0]
            for seed in seeds
            if seed.config.get("cute_staged_load") is True
        }
    assert batches == {128: {1, 4}, 148: {1}}


def test_load_interpreter_warp_offset_guards_mult_and_cta_symbols() -> None:
    """``_LoadInterpreter._eval_warp_offset`` must not zero a thread-varying
    product when the other factor is an unknown CTA-uniform expression, and
    ``record_pointer_access`` must strip all CTA symbols whenever any term uses
    the warp-only fallback (including symbols from exact terms after it)."""
    interp = staged_loads._LoadInterpreter(
        tensor="out0",
        sites=(),
        terms={},
        site_tests={},
        stores={},
        load_calls={},
        strides={("in0", 0): 64, ("in0", 1): 1},
        constexpr_values={},
        thread_block_dims=(8, 16, 1),
    )
    interp.execute(ast.parse("offset_0 = cute.arch.block_idx()[0]").body[0])
    interp.execute(ast.parse("offset_1 = cute.arch.block_idx()[1]").body[0])
    interp.depth = 1
    tid = interp.eval(ast.parse("cute.arch.thread_idx()[0]", mode="eval").body)
    assert isinstance(tid, staged_stores._Affine)
    interp.bind("indices_1", tid)
    # Inside a counted loop (depth > 0), _cute_python_mod(offset_0, 16) is
    # CTA-uniform but not promoted to a top-level _Symbol.
    interp.execute(ast.parse("u = _cute_python_mod(offset_0, 16)").body[0])
    assert "u" in interp.uniform_names
    # Multiplying thread-varying indices_1 by unknown uniform `u` must decline
    # instead of returning _Affine(0).
    prod = ast.parse("indices_1 * u", mode="eval").body
    assert interp._eval_warp_offset(prod) is None
    # Recording `in0.iterator + u * 64 + (offset_1 + indices_1)` must strip
    # `offset_1`'s CTA symbol even though it appears AFTER the fallback term `u`.
    ptr = ast.parse("in0.iterator + u * 64 + (offset_1 + indices_1)", mode="eval").body
    interp.record_pointer_access(ptr, "in0", 2, 8, interp.observed_loads)
    assert len(interp.observed_loads) == 1
    assert not interp.observed_loads[0].offset.symbols


def test_dual_output_masked_batched_transpose_seeds_staged_store() -> None:
    """A rank-3+ batched layout store whose load is masked or shares the kernel
    with a store contiguous on ``store.other`` gets ``_batched_staged_store_seeds``
    vectorizing along ``store.other`` while staging the transposed output."""
    in0 = torch.empty((128, 16, 256), dtype=torch.bfloat16)
    out0 = torch.empty((128, 16, 256), dtype=torch.bfloat16)
    out1 = torch.empty_strided((128, 16, 256), (1, 32768, 128), dtype=torch.bfloat16)
    with cpu_render_target():
        # Both masked load and competing store on store.other.
        bound = cpu_bind(
            _dual_output_masked_batched_transpose,
            (in0, out0, out1),
            capability=(10, 3),
            num_sm=160,
        )
        other_vec_staged = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["cute_vector_widths"][2] == 8
        ]
        assert other_vec_staged
        for cfg in other_vec_staged:
            code = bound.to_code(cfg)
            assert "_cta_store = cute.arch.alloc_smem(" in code
            assert "_cute_store_u16_vec(" in code
            assert "cute.arch.load(in0.iterator + " in code
            assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in code
        gen = bound.config_spec.create_config_generation()
        assert any(
            cfg.config.get("cute_staged_load") is True
            and cfg.config["cute_vector_widths"][2] == 8
            for _, cfg in gen.seed_flat_config_pairs()
        )
        # Masked-only single-output batched layout store.
        bound_masked = cpu_bind(
            _masked_only_batched_transpose,
            (in0, out1),
            capability=(10, 3),
            num_sm=160,
        )
        masked_staged = [
            s
            for s in bound_masked.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["cute_vector_widths"][2] == 8
        ]
        assert masked_staged
        code_masked = bound_masked.to_code(masked_staged[0])
        assert "cute.arch.load(in0.iterator + " in code_masked
        assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in code_masked
        # Unmasked dual-output batched layout store.
        bound_dual = cpu_bind(
            _unmasked_dual_output_batched_transpose,
            (in0, out0, out1),
            capability=(10, 3),
            num_sm=160,
        )
        dual_staged = [
            s
            for s in bound_dual.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["cute_vector_widths"][2] == 8
        ]
        assert dual_staged
        code_dual = bound_dual.to_code(dual_staged[0])
        assert "_cta_store = cute.arch.alloc_smem(" in code_dual
        assert "_cute_store_u16_vec(" in code_dual


def test_batched_staged_store_seed_pairs_its_lanes_into_the_image() -> None:
    """The seeds of ``_batched_staged_store_seeds`` leave ``cute_pair_lane_math``
    out, so they render with it on: the masked half's product is one packed
    multiply per two lanes, and ``stage_cta_loads``, which runs after the
    pairs, still stages the transposed output, both lanes of a pair storing
    into the image.  With the knob off the lanes are scalar and the staging
    is the same."""
    in0 = torch.empty((128, 16, 256), dtype=torch.bfloat16)
    out0 = torch.empty((128, 16, 256), dtype=torch.bfloat16)
    out1 = torch.empty_strided((128, 16, 256), (1, 32768, 128), dtype=torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(
            _dual_output_masked_batched_transpose,
            (in0, out0, out1),
            capability=(10, 3),
            num_sm=160,
        )
        seed = next(
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["cute_vector_widths"][2] == 8
        )
        assert "cute_pair_lane_math" not in seed.config
        paired = bound.to_code(seed)
        scalar = bound.to_code(
            helion.Config(**{**seed.config, "cute_pair_lane_math": False})
        )
    assert paired.count("cute.arch.mul_packed_f32x2(") == 1
    assert "_packed_f32x2(" not in scalar
    staging = [
        line
        for line in scalar.splitlines()
        if "_cta_" in line and "indices_2" not in line
    ]
    assert any("_cta_store = cute.arch.alloc_smem(" in line for line in staging)
    for code, stores in ((paired, 2), (scalar, 1)):
        # The image, the barrier and the flush are the same; each lane's
        # store goes to the image and none to ``out1`` itself.
        assert [
            line
            for line in code.splitlines()
            if "_cta_" in line and "indices_2" not in line
        ] == staging
        assert code.count(")).store(cutlass.BFloat16(") == stores
        assert code.count("(_cta_store + (") == stores + 1
        assert code.count("out1.iterator") == 1
        assert code.count("cute.arch.store(out1.iterator + ") == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_odd_store_cat(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor
) -> None:
    b, g, c, s = out0.size()
    for tile_b, tile_g, tile_c, tile_s in hl.tile([b, g, c, s]):
        use0 = (tile_b.index < b // 2).reshape([tile_b, 1, 1, 1])
        idx0 = (
            tile_s.index
            + s * tile_g.index.reshape([tile_g, 1])
            + (s * g) * tile_b.index.reshape([tile_b, 1, 1])
        )
        v0 = (
            hl.load(in0, [idx0, tile_c], extra_mask=use0)
            .permute(0, 1, 3, 2)
            .to(torch.float32)
        )
        idx1 = (
            tile_s.index
            + s * tile_c.index.reshape([tile_c, 1])
            + (s * c) * tile_g.index.reshape([tile_g, 1, 1])
            + (s * c * g) * (tile_b.index - b // 2).reshape([tile_b, 1, 1, 1])
        )
        v1 = hl.load(in1, [idx1], extra_mask=~use0).to(torch.float32)
        out0[tile_b, tile_g, tile_c, tile_s] = torch.where(use0, v0, v1).to(
            torch.bfloat16
        )


def test_gathered_wide_store_load_packet_seeds_odd_store() -> None:
    """A gathered transposed store with odd inner store dim > 32 (e.g. 49) has
    no >=8B store packet (``flush_width is None``) so ``_gathered_staged_store_seeds``
    falls back to unstaged wide-store (64 store threads) 16B/32B load-packet
    seeds with unit batch blocks and predicated/guarded lanes."""
    bf16 = torch.bfloat16
    b, g, c, s = 8, 6, 128, 49
    in0 = torch.empty_strided(((b // 2) * g * s, c), (c, 1), dtype=bf16)
    in1 = torch.empty((b // 2) * g * c * s, dtype=bf16)
    out0 = torch.empty((b, g, c, s), dtype=bf16)
    with cpu_render_target():
        bound = cpu_bind(
            _gathered_odd_store_cat, (in0, in1, out0), capability=(10, 3), num_sm=160
        )
        wide_seeds = [
            s_cfg
            for s_cfg in bound.config_spec.compiler_seed_configs
            if not s_cfg.config.get("cute_staged_load")
            and s_cfg.config.get("cute_vector_widths", [1, 1, 1, 1])[2] in (8, 16)
            and s_cfg.config.get("block_sizes", [0, 0, 0, 0])[3] == 64
        ]
        assert len(wide_seeds) == 2
        for cfg in wide_seeds:
            assert cfg.config["block_sizes"][:2] == [1, 1]
            assert cfg.config["num_threads"][3] == 64
            assert cfg.config.get("cute_guarded_lanes") is True
            assert cfg.config.get("cute_predicated_element_loads") is True
            assert cfg.config["loop_orders"] == [[3, 2, 0, 1]]
        code = bound.to_code(wide_seeds[0])
        assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in code
        assert "alloc_smem(" not in code
        gen = bound.config_spec.create_config_generation()
        assert any(
            cfg.config["block_sizes"] == [1, 1, 16, 64]
            and cfg.config["cute_vector_widths"] == [1, 1, 8, 1]
            for _, cfg in gen.seed_flat_config_pairs()
        )
        # Narrow odd store dim <= 32 (e.g. 25) gets no 64-thread wide-store seed.
        s_small = 25
        bound_small = cpu_bind(
            _gathered_odd_store_cat,
            (
                torch.empty_strided(((b // 2) * g * s_small, c), (c, 1), dtype=bf16),
                torch.empty((b // 2) * g * c * s_small, dtype=bf16),
                torch.empty((b, g, c, s_small), dtype=bf16),
            ),
            capability=(10, 3),
            num_sm=160,
        )
        assert not any(
            not s_cfg.config.get("cute_staged_load")
            and s_cfg.config.get("block_sizes", [0, 0, 0, 0])[3] == 64
            and s_cfg.config.get("cute_vector_widths", [1, 1, 1, 1])[2] >= 8
            for s_cfg in bound_small.config_spec.compiler_seed_configs
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_transpose_scale(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile(x.shape):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_c, tile_s] * 2
    return out


def test_register_transpose_seeds_include_128b_line_and_half_reg_shapes() -> None:
    """On SM100+, ``_register_transpose_seeds`` supplements the 64B-load
    ``[1, 32, 128]`` seeds with a 128B-load-line ``[1, 64, 64]`` 1-warp seed
    (``vec=[1, 16, 8]``) and a half-register 16B-load ``[1, 32, 64]`` 1-warp
    seed (``vec=[1, 8, 8]``), both rendering zero-SMEM 2D register transposes."""
    bf16 = torch.bfloat16
    x = torch.empty_strided((16, 256, 128), (32768, 1, 256), dtype=bf16)
    with cpu_render_target():
        bound = cpu_bind(_batched_transpose_scale, (x,), capability=(10, 3), num_sm=160)
        reg = _register_transpose_seeds(bound)
        shapes = [
            (s["block_sizes"], s["num_threads"], s["cute_vector_widths"]) for s in reg
        ]
        assert ([1, 64, 64], [1, 4, 8], [1, 16, 8]) in shapes
        assert ([1, 32, 64], [1, 4, 8], [1, 8, 8]) in shapes
        for target_vw in ([1, 16, 8], [1, 8, 8]):
            seed = next(
                s
                for s in reg
                if s["cute_vector_widths"] == target_vw and s["block_sizes"][2] == 64
            )
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seed))
            )
            assert "_reg2d_vec" in code
            assert "_cute_store_u16_vec(" in code
            assert "alloc_smem(" not in code


def _transposed(n: int, y: int, x: int, dtype: torch.dtype) -> torch.Tensor:
    """An ``[n, y, x]`` tensor that is contiguous along y."""
    return torch.empty(n, x, y, dtype=dtype).transpose(1, 2)


def _tiles(seeds: list[dict[str, object]]) -> list[tuple[object, ...]]:
    return [
        (seed["block_sizes"], seed["num_threads"], seed["cute_vector_widths"])
        for seed in seeds
    ]


def _short_row_seeds(bound: BoundKernel, itemsize: int) -> list[dict[str, object]]:
    """The tiles of ``_staged_tile_seeds`` that hold more than one line of y."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if _is_tile_through_smem(seed)
        and math.prod(seed.config["block_sizes"][:2]) * itemsize > 128
    ]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_transpose_in(
    x: torch.Tensor, z_low: hl.constexpr, y_high: hl.constexpr
) -> torch.Tensor:
    """``_batched_transpose_scale`` with a range of its own for the blocks of z and y."""
    block_z = hl.register_block_size(z_low, 16)
    block_y = hl.register_block_size(1, y_high)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile(x.shape, block_size=[block_z, block_y, None]):
        out[tile_n, tile_c, tile_s] = x[tile_n, tile_c, tile_s] * 2
    return out


def test_short_rows_get_a_tile_of_4_kb() -> None:
    """Rows of 8 bf16 cut the tile of a line to 64 y by 8 x, 1 KB.  Two lines of y
    and two z make it 4 KB, and where y is short, more z do.  fp32 gets no such tile."""
    bf16, fp32 = torch.bfloat16, torch.float32
    with cpu_render_target():
        for (n, y, x, dtype), tile in (
            ((512, 192, 8, bf16), ([2, 128, 8], [1, 64, 1], [1, 1, 8])),
            ((512, 40, 8, bf16), ([8, 32, 8], [1, 32, 1], [1, 1, 8])),
            ((512, 192, 16, bf16), ([1, 128, 16], [1, 64, 1], [1, 1, 16])),
            # No more z than there are, and none beyond the last one where y is high.
            ((1, 256, 8, bf16), ([1, 128, 8], [1, 64, 1], [1, 1, 8])),
            ((512, 256, 8, bf16), ([2, 128, 8], [1, 64, 1], [1, 1, 8])),
            ((513, 256, 8, bf16), ([1, 256, 8], [1, 64, 1], [1, 1, 8])),
            ((513, 384, 8, bf16), ([1, 256, 8], [1, 64, 1], [1, 1, 8])),
        ):
            bound = cpu_bind(_batched_transpose_scale, (_transposed(n, y, x, dtype),))
            seeds = _short_row_seeds(bound, dtype.itemsize)
            assert _tiles(seeds) == [tile]
            code = bound.to_code(
                bound.config_spec.normalized_config(helion.Config(**seeds[0]))
            )
            assert "_cta_image" in code
        # 200 y leave no higher tile, also where the rows of x are 256 apart.  Nor do
        # rows of 256 that lie 64 apart, over one another.  Rows of 383, or 301 apart,
        # take no packets.
        apart = _transposed(513, 256, 8, bf16)[:, :200]
        over = torch.empty(5, 704, dtype=bf16).unfold(1, 256, 64).transpose(1, 2)
        odd = _transposed(513, 384, 8, bf16)[:, :383]
        for x, tile in (
            (_transposed(513, 200, 8, bf16), [2, 128, 8]),
            (apart, [2, 128, 8]),
            (over, [4, 64, 8]),
            (odd, [2, 128, 8]),
            (_transposed(513, 301, 8, bf16)[:, :300], [2, 128, 8]),
            (_transposed(513, 384, 8, bf16)[:, :382], [1, 256, 8]),
        ):
            seeds = _short_row_seeds(cpu_bind(_batched_transpose_scale, (x,)), 2)
            assert _tiles(seeds) == [(tile, [1, 64, 1], [1, 1, 8])]
        # 64 y of fp32 are two lines, by four z also where some of these are left over.
        for n, tile in ((2, [2, 64, 8]), (512, [4, 64, 8]), (513, [4, 64, 8])):
            args = (_transposed(n, 256, 8, fp32),)
            seeds = _short_row_seeds(cpu_bind(_transposed_as_bf16, args), 2)
            assert _tiles(seeds)[-1][0] == tile
        # int16 loads as bf16 does.
        for y, tile in ((384, [1, 256, 8]), (383, [2, 128, 8])):
            args = (_transposed(513, 384, 8, torch.int16)[:, :y],)
            seeds = _short_row_seeds(cpu_bind(_transposed_as_bf16, args), 2)
            assert _tiles(seeds)[-1][0] == tile
        # A range that the kernel registers keeps the tile.
        for z_low, y_high, tile in (
            (1, 128, [2, 128, 8]),
            (2, 512, [2, 128, 8]),
            (1, 512, [1, 256, 8]),
        ):
            args = (_transposed(513, 256, 8, bf16), z_low, y_high)
            seeds = _short_row_seeds(cpu_bind(_batched_transpose_in, args), 2)
            assert _tiles(seeds) == [(tile, [1, 64, 1], [1, 1, 8])]
        # Rows of 48 bytes, of 14, which take no packets, and of fp32.
        for x, dtype in ((24, bf16), (7, bf16), (8, fp32), (4, fp32)):
            args = (_transposed(512, 192, x, dtype),)
            bound = cpu_bind(_batched_transpose_scale, args)
            assert not _short_row_seeds(bound, dtype.itemsize)
        # Two dims have no z to add.
        args = (_transposed(1, 50000, 8, bf16)[0], torch.empty(50000, 8, dtype=bf16))
        seeds = cpu_bind(_rank2_pad_transpose, args).config_spec.compiler_seed_configs
        tiles = [dict(seed.config) for seed in seeds if _is_tile_through_smem(seed)]
        assert _tiles(tiles) == [([64, 8], [64, 1], [1, 8])]


def test_rows_of_8_byte_packets_get_a_line_by_a_line() -> None:
    """Rows of 100 bf16 take packets of 8 bytes and no wider ones.  The tiles of
    single values stay, and one more tile stores these packets."""
    bf16, fp32 = torch.bfloat16, torch.float32
    with cpu_render_target():
        for (y, x, dtype), tile in (
            ((192, 100, bf16), ([1, 64, 64], [1, 8, 16], [1, 1, 4])),
            ((192, 50, fp32), ([1, 32, 32], [1, 8, 16], [1, 1, 2])),
            # Rows of 96 take 32 bytes, and rows of 20 are shorter than a line.
            ((192, 96, bf16), None),
            ((192, 20, bf16), None),
        ):
            args = (_transposed(16, y, x, dtype),)
            bound = cpu_bind(_batched_transpose_scale, args)
            seeds = [
                dict(seed.config)
                for seed in bound.config_spec.compiler_seed_configs
                if _is_tile_through_smem(seed)
            ]
            narrow = [
                seed
                for seed in seeds
                if max(cast("list[int]", seed["cute_vector_widths"])) * dtype.itemsize
                == 8
            ]
            assert _tiles(narrow) == ([tile] if tile else [])
            assert len(seeds) - len(narrow) == 3
            for seed in narrow:
                code = bound.to_code(
                    bound.config_spec.normalized_config(helion.Config(**seed))
                )
                assert "_cta_image" in code
                assert "_vec(out.iterator" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_as_bf16(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    for tile_n, tile_y, tile_x in hl.tile(x.shape):
        out[tile_n, tile_y, tile_x] = x[tile_n, tile_y, tile_x].to(torch.bfloat16)
    return out


def test_narrow_heights_store_16_bytes_a_thread() -> None:
    """140 and 74 bf16 along y take packets of 8 and of 4 bytes.  A tile of 64 y by 32 x
    has four threads along x there, not two, and the hardware turns the image's rows."""
    bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32

    def tiles(
        y: int, x: int, pitch: int, dtype: torch.dtype
    ) -> tuple[BoundKernel, list[helion.Config]]:
        source = torch.empty(16, x, pitch, dtype=dtype)[:, :, :y].transpose(1, 2)
        bound = cpu_bind(_batched_transpose_scale, (source,))
        seeds = bound.config_spec.compiler_seed_configs
        return bound, [seed for seed in seeds if _is_tile_through_smem(seed)]

    with cpu_render_target():
        for y, x, pitch, dtype, vector in (
            (140, 64, 144, bf16, 8),
            (74, 64, 74, bf16, 8),
            (100, 32, 100, fp16, 8),
            # Packets of 16 bytes along y, and none.
            (128, 64, 128, bf16, 16),
            (75, 64, 80, bf16, 16),
            # Rows of 24 are no packets of 32 bytes, and fp32 values too long to turn.
            (140, 24, 144, bf16, 8),
            (70, 64, 70, fp32, 8),
        ):
            bound, staged = tiles(y, x, pitch, dtype)
            line = 64 if dtype.itemsize == 2 else 32
            for seed, threads in zip(staged[:2], (64, 128), strict=True):
                columns = 32 // vector
                assert _tiles([dict(seed.config)]) == [
                    ([1, line, 32], [1, threads // columns, columns], [1, 1, vector])
                ]
                code = bound.to_code(bound.config_spec.normalized_config(seed))
                turned = "_cute_ldsm_x4_trans_b16(_cta_image" in code
                assert turned == (vector == 8 and dtype != fp32)
        # Rows of 16 give no tile four threads: each stores the whole row.
        _bound, staged = tiles(140, 16, 144, bf16)
        assert {tuple(seed["cute_vector_widths"]) for seed in staged} == {(1, 1, 16)}
        # Beside a store that lies as the loads, 32 bytes stay.
        source = torch.empty(16, 64, 144, dtype=bf16)[:, :, :140].transpose(1, 2)
        args = (source, torch.empty(16, 140, 64, dtype=bf16), source.clone(), None)
        seeds = cpu_bind(_transposed_twice, args).config_spec.compiler_seed_configs
        staged = [seed for seed in seeds if _is_tile_through_smem(seed)]
        assert [seed["cute_vector_widths"] for seed in staged[:2]] == [[1, 1, 16]] * 2


def test_heights_of_4_byte_packets_get_half_a_line() -> None:
    """74 bf16 along y take packets of 4 bytes only, and no transpose in registers.  A
    tile of half a line of y joins the others where the rows are whole cache lines."""
    bf16, fp32 = torch.bfloat16, torch.float32
    tile = ([1, 32, 64], [1, 8, 8], [1, 1, 8])
    with cpu_render_target():
        for y, x, dtype, more in (
            (74, 64, bf16, True),
            (46, 128, bf16, True),
            # 76 takes 8 bytes, 75 no packet, and rows of 96 are no whole lines.
            (76, 64, bf16, False),
            (75, 64, bf16, False),
            (74, 96, bf16, False),
            (74, 32, fp32, False),
        ):
            source = torch.empty(16, x, 80, dtype=dtype)[:, :, :y].transpose(1, 2)
            bound = cpu_bind(_batched_transpose_scale, (source,))
            seeds = [
                dict(seed.config)
                for seed in bound.config_spec.compiler_seed_configs
                if _is_tile_through_smem(seed)
            ]
            assert (tile in _tiles(seeds)) == more
            assert len(seeds) == 3 + more
            if more:
                assert not _register_transpose_seeds(bound)
                code = bound.to_code(
                    bound.config_spec.normalized_config(helion.Config(**seeds[-1]))
                )
                assert "_cta_image" in code
                assert "_vec(out.iterator" in code
        # Where the rows of ``x`` lie an odd number of values apart, y takes no packet,
        # and one fp32 value is none (two of the first tiles are one there).
        for dtype, y, pitch, tiles in ((bf16, 74, 75, 3), (fp32, 75, 75, 2)):
            source = torch.empty(16, 64, pitch, dtype=dtype)[:, :, :y].transpose(1, 2)
            seeds = cpu_bind(
                _transposed_as_bf16, (source,)
            ).config_spec.compiler_seed_configs
            assert sum(map(_is_tile_through_smem, seeds)) == tiles
        # Rows of 32 fp32 are whole lines, and get no such tile from bf16 values either.
        source = torch.empty(16, 32, 80, dtype=bf16)[:, :, :74].transpose(1, 2)
        out = torch.empty(16, 74, 32, dtype=fp32)
        args = (source, out, torch.empty_like(out), None)
        spec = cpu_bind(_transposed_twice, args).config_spec
        assert any(map(_is_tile_through_smem, spec.compiler_seed_configs))
        assert not spec.seeds.later_seeds
        # Rows 100 values apart begin on no packet of 16 bytes.
        source = torch.empty(16, 64, 80, dtype=bf16)[:, :, :74].transpose(1, 2)
        for pitch, more in ((96, True), (100, False)):
            out = torch.empty(16 * 74 * pitch, dtype=bf16)
            bound = cpu_bind(_transposed_into_flat_rows, (source, out, pitch))
            seeds = bound.config_spec.compiler_seed_configs
            assert (tile in _tiles([dict(seed.config) for seed in seeds])) == more
        # In two dims y is long, and little of the last tile is empty.
        args = (_transposed(1, 50002, 64, bf16)[0], torch.empty(50002, 64, dtype=bf16))
        bound = cpu_bind(_rank2_pad_transpose, args)
        seeds = bound.config_spec.compiler_seed_configs
        tiles = _tiles([dict(seed.config) for seed in seeds])
        assert ([32, 64], [8, 8], [1, 8]) not in tiles
        # ... and four threads along x read them, so that the hardware turns them.
        seed = seeds[tiles.index(([64, 32], [16, 4], [1, 8]))]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
        assert "_cute_ldsm_x4_trans_b16(_cta_image" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_into_flat_rows(
    x: torch.Tensor, out: torch.Tensor, pitch: hl.constexpr
) -> None:
    n, rows, columns = x.shape
    for tile_n, tile_y, tile_x in hl.tile([n, rows, columns]):
        first = (
            pitch * tile_y.index[:, None] + pitch * rows * tile_n.index[:, None, None]
        )
        out[tile_x.index + first] = x[tile_n, tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _turned_around(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    again: torch.Tensor,
    shift: hl.constexpr,
) -> None:
    """``x`` into ``out``, whose rows lie along the tile before the last, and into
    ``again``; with a ``shift`` plus ``y`` at a computed index."""
    n, columns, rows = x.shape
    for tile_n, tile_x, tile_y in hl.tile([n, columns, rows]):
        value = x[tile_n, tile_x, tile_y]
        if shift:
            value = value + y[tile_n, tile_x, (tile_y.index + shift) % rows]
        out[tile_n, tile_x, tile_y] = value
        again[tile_n, tile_x, tile_y] = value


def test_tiles_through_smem_run_the_stored_tile_innermost() -> None:
    """The rows of ``out`` lie along the second of three tiles, and a thread that has
    several values along the last tile stores packets only where the second runs
    innermost."""
    bf16, fp32 = torch.bfloat16, torch.float32
    with cpu_render_target():
        for columns, dtype in ((48, bf16), (48, fp32), (8, bf16)):
            x = torch.empty(16, columns, 192, dtype=dtype)
            bound = cpu_bind(_channels_last, (x,))
            spec = bound.config_spec
            seeds = [
                dict(seed.config)
                for seed in spec.compiler_seed_configs
                if _is_tile_through_smem(seed)
            ]
            several = [
                seed["block_sizes"][2] > seed["num_threads"][2] for seed in seeds
            ]
            assert set(several) == {True, False}
            for seed, many in zip(seeds, several, strict=True):
                assert seed.get("loop_orders") == ([[0, 2, 1]] if many else None)
            for many in (True, False):
                seed = seeds[several.index(many)]
                for order, packets in (([0, 2, 1], True), ([0, 1, 2], not many)):
                    config = helion.Config(**{**seed, "loop_orders": [order]})
                    code = bound.to_code(spec.normalized_config(config))
                    assert "_cta_image" in code
                    assert ("_vec(out.iterator" in code) is packets
        # Rows of 51 take no packet: a thread stores one value in every order.
        spec = cpu_bind(_channels_last, (torch.empty(16, 51, 192, dtype=bf16),))
        for seed in spec.config_spec.compiler_seed_configs:
            if seed.config.get("cute_staged_load"):
                assert "loop_orders" not in seed.config
        # The rows of ``out`` lie along the last tile.
        spec = cpu_bind(_batched_transpose_scale, (_transposed(16, 192, 48, bf16),))
        for seed in spec.config_spec.compiler_seed_configs:
            if _is_tile_through_smem(seed):
                assert "loop_orders" not in seed.config
        # The written order stays beside a store that lies as the load.  A load at a
        # computed index changes nothing.
        x = torch.empty(16, 48, 192, dtype=bf16)
        turned = torch.empty(16, 192, 48, dtype=bf16).transpose(1, 2)
        for again, shift, order in (
            (turned.clone(memory_format=torch.preserve_format), 0, [[0, 2, 1]]),
            (torch.empty_like(x), 0, None),
            (turned.clone(memory_format=torch.preserve_format), 5, [[0, 2, 1]]),
        ):
            args = (x, torch.empty_like(x), turned, again, shift)
            bound = cpu_bind(_turned_around, args)
            seeds = [
                seed.config
                for seed in bound.config_spec.compiler_seed_configs
                if _is_tile_through_smem(seed)
                and seed.config["cute_vector_widths"][1] > 1
                and seed.config["block_sizes"][2] > seed.config["num_threads"][2]
            ]
            assert seeds
            assert all(seed.get("loop_orders") == order for seed in seeds)


def test_loads_of_8_bytes_get_register_transposes() -> None:
    """Rows of 60 bf16 are whole packets of 8 bytes and no wider ones: 8 of them by
    2 of the store's widest packets, and 4 by 4 stores of 8 bytes."""
    with cpu_render_target():
        for x, tiles in (
            (
                96,
                [
                    ([1, 32, 32], [1, 8, 4], [1, 4, 8]),
                    ([1, 32, 64], [1, 8, 8], [1, 4, 8]),
                    ([2, 32, 32], [2, 8, 2], [1, 4, 16]),
                    ([4, 16, 16], [4, 4, 4], [1, 4, 4]),
                ],
            ),
            # The stores take packets of 8 bytes only as well.
            (
                100,
                [
                    ([1, 32, 16], [1, 8, 4], [1, 4, 4]),
                    ([1, 32, 32], [1, 8, 8], [1, 4, 4]),
                    ([2, 32, 8], [2, 8, 2], [1, 4, 4]),
                    ([4, 16, 16], [4, 4, 4], [1, 4, 4]),
                ],
            ),
        ):
            args = (_transposed(16, 60, x, torch.bfloat16),)
            bound = cpu_bind(_batched_transpose_scale, args)
            seeds = _register_transpose_seeds(bound)
            assert _tiles(seeds) == tiles
            for seed in seeds[-2:]:
                code = bound.to_code(
                    bound.config_spec.normalized_config(helion.Config(**seed))
                )
                assert "_reg2d_vec" in code
                assert "alloc_smem(" not in code
        # Rows 104 values apart begin on a packet of 8, not of 16.
        x = _transposed(16, 60, 96, torch.bfloat16)
        for pitch, packet in ((104, 8), (112, 16)):
            out = torch.empty(16 * 60 * pitch, dtype=torch.bfloat16)
            bound = cpu_bind(_transposed_into_flat_rows, (x, out, pitch))
            widths = [
                cast("list[int]", seed["cute_vector_widths"])[2]
                for seed in _register_transpose_seeds(bound)
            ]
            assert max(widths) == packet
        # None where a launch may have a tensor at another address than the trace: the
        # wrapper takes an element of the second one.
        args = (torch.empty(16, 96, 60, dtype=torch.bfloat16), torch.empty(3))
        assert not _register_transpose_seeds(cpu_bind(_from_channels_last_scaled, args))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _channels_last_of_joined_rows(
    x: torch.Tensor, y: torch.Tensor, keep: hl.constexpr
) -> torch.Tensor:
    """The channels of ``x`` and behind them those of ``y``, which holds them for all
    n in one matrix, stored channels-last (``keep``: channels-first as well)."""
    n, channels, plane = x.shape
    more = y.size(0) // n
    out = torch.empty([n, plane, channels + more], dtype=x.dtype, device=x.device)
    first = torch.empty([n, channels + more, plane], dtype=x.dtype, device=x.device)
    for tile_n, tile_c, tile_s in hl.tile([n, channels + more, plane]):
        in_x = (tile_c.index < channels)[None, :, None]
        a = hl.load(x, [tile_n, tile_c, tile_s], extra_mask=in_x)
        row = tile_c.index[None, :] - channels + more * tile_n.index[:, None]
        b = hl.load(y, [row, tile_s], extra_mask=~in_x)
        value = torch.where(in_x, a, b)
        out[tile_n, tile_s, tile_c] = value.permute(0, 2, 1)
        if keep:
            first[tile_n, tile_c, tile_s] = value
    return out


def test_several_loads_get_a_register_transpose_of_short_packets() -> None:
    """Each load holds its own packets in registers: 16 bytes of each by 8 of the
    store.  One load has the wider ones alone."""
    x = torch.empty(16, 128, 128, dtype=torch.bfloat16)
    with cpu_render_target():
        one = cpu_bind(_channels_last, (x,))
        two = cpu_bind(_channels_last_of_a_sum, (x, x.clone(), False))
        assert _tiles(_register_transpose_seeds(two)) == [
            *_tiles(_register_transpose_seeds(one)),
            ([2, 16, 32], [2, 4, 4], [1, 4, 8]),
        ]
        # Rows at computed indices are contiguous along the same tile.
        rows = torch.empty(16 * 32, 128, dtype=torch.bfloat16)
        for keep in (False, True):
            joined = cpu_bind(_channels_last_of_joined_rows, (x[:, :96], rows, keep))
            tiles = _tiles(_register_transpose_seeds(joined))
            assert (([2, 16, 32], [2, 4, 4], [1, 4, 8]) in tiles) == (not keep)
        # Not beside a load or a store of the other order, or of another item size.
        wide = x.to(torch.float32)
        for args in (
            (x, x.transpose(1, 2).contiguous().transpose(1, 2), False),
            (x, wide, False),
            (wide, x, False),
        ):
            bound = cpu_bind(_channels_last_of_a_sum, args)
            assert ([2, 16, 32], [2, 4, 4], [1, 4, 8]) not in _tiles(
                _register_transpose_seeds(bound)
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_beside(
    x: torch.Tensor, y: torch.Tensor, axis: hl.constexpr, again: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x + y``, ``y`` of all dims or (``axis``) one value of it for each n, each row
    (``"2 * n, rows"``: at an index that the kernel computes) or each column, and
    (``again``) stored a second time in the order of ``x``."""
    n, rows, columns = x.shape
    out = torch.empty([n, rows, columns], dtype=x.dtype, device=x.device)
    turned = torch.empty([n, columns, rows], dtype=x.dtype, device=x.device)
    for tile_n, tile_y, tile_x in hl.tile([n, rows, columns]):
        if axis == "columns":
            other = y[tile_x][None, None, :]
        elif axis == "rows":
            other = y[tile_n, tile_y][:, :, None]
        elif axis == "2 * n, rows":
            other = y[tile_n.index * 2, tile_y][:, :, None]
        elif axis == "n":
            other = y[tile_n][:, None, None]
        else:
            other = y[tile_n, tile_y, tile_x]
        value = x[tile_n, tile_y, tile_x] + other
        out[tile_n, tile_y, tile_x] = value
        if again:
            turned[tile_n, tile_x, tile_y] = value.transpose(1, 2)
    return out, turned


def test_no_register_transpose_beside_a_tensor_that_lies_otherwise() -> None:
    """The packets of ``x`` run across the rows of a tensor in the other order, which
    then takes single values, and so do those of a vector.  Beside a load of one, two of
    the tiles through shared memory stay of the seeds that some kernels get, beside one
    of a value for each row the third as well, and beside a store into the other order,
    none."""
    bf16, int32 = torch.bfloat16, torch.int32
    with cpu_render_target():
        for rows, columns, dtype, transposes, tile, stays in (
            # Packets of 8 bytes along both rows.
            (60, 100, bf16, 4, ([1, 32, 64], [1, 8, 16], [1, 1, 4]), True),
            # Packets of 4 bytes along those of ``x``: half a line.
            (74, 64, bf16, 0, ([1, 32, 64], [1, 8, 8], [1, 1, 8]), True),
            # The tile of 4 KB.
            (256, 8, bf16, 0, ([2, 128, 8], [1, 64, 1], [1, 1, 8]), False),
            (192, 8, bf16, 0, ([2, 128, 8], [1, 64, 1], [1, 1, 8]), False),
            (96, 48, int32, 5, None, False),
        ):
            x = _transposed(16, rows, columns, dtype)
            twin = _transposed(16, rows, columns, dtype)
            for y, axis, again, alike in (
                (twin, "all", False, True),
                (torch.empty(16, dtype=dtype), "n", False, True),
                (torch.empty(16, rows, columns, dtype=dtype), "all", False, False),
                (torch.empty(columns, dtype=dtype), "columns", False, False),
                (torch.empty(16, rows, dtype=dtype), "rows", False, False),
                (torch.empty(32, rows, dtype=dtype), "2 * n, rows", False, True),
                (twin, "all", True, False),
            ):
                bound = cpu_bind(_transposed_beside, (x, y, axis, again))
                if transposes:
                    found = _register_transpose_seeds(bound)
                    assert len(found) == (transposes if alike else 0)
                if tile:
                    seeds = [
                        seed
                        for seed in bound.config_spec.compiler_seed_configs
                        if _is_tile_through_smem(seed)
                    ]
                    tiles = _tiles([dict(seed.config) for seed in seeds])
                    beside = axis == "rows" or (stays and not again)
                    assert (tile in tiles) == (alike or beside)
                    if axis == "rows" and rows != 192:
                        # The loads of ``x`` go through the image, and none past it.  (The
                        # last tile of 192 rows is cut: there the values for each row do.)
                        code = bound.to_code(seeds[tiles.index(tile)])
                        assert "_cta_image" in code
                        assert "= (x.iterator +" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_twice(
    x: torch.Tensor, out: torch.Tensor, again: torch.Tensor, flat: hl.constexpr
) -> None:
    """``x`` stored into ``out`` and into ``again``, there with ``flat`` at an index into
    one dim whose rows lie along that tile (``"rows, turned"``: of the value's
    transpose, whose index is ``flat_row_store``'s)."""
    n, rows, columns = x.shape
    for tile_n, tile_y, tile_x in hl.tile([n, rows, columns]):
        value = x[tile_n, tile_y, tile_x]
        out[tile_n, tile_y, tile_x] = value
        batch = rows * columns * tile_n.index[:, None, None]
        if flat == "columns":
            again[tile_x.index + columns * tile_y.index[:, None] + batch] = value
        elif flat == "rows":
            again[tile_y.index[:, None] + rows * tile_x.index + batch] = value
        elif flat == "rows, turned":
            index = tile_y.index + rows * tile_x.index[:, None] + batch
            again[index] = value.transpose(1, 2)
        else:
            again[tile_n, tile_y, tile_x] = value


def test_no_new_seed_beside_a_second_output_that_lies_otherwise() -> None:
    """Rows of 60 bf16 get register transposes and one more tile.  Beside a second
    output they do where it is contiguous along x as well."""
    n, rows, columns = 16, 60, 100
    x = _transposed(n, rows, columns, torch.bfloat16)
    out = torch.empty(n, rows, columns, dtype=x.dtype)
    along_n = torch.empty(rows, columns, n, dtype=x.dtype).permute(2, 0, 1)
    with cpu_render_target():
        for again, flat, alike in (
            (torch.empty_like(out), None, True),
            (torch.empty_like(x), None, False),
            (along_n, None, False),
            (torch.empty(out.numel(), dtype=x.dtype), "columns", True),
            (torch.empty(out.numel(), dtype=x.dtype), "rows", False),
            (torch.empty(out.numel(), dtype=x.dtype), "rows, turned", False),
        ):
            spec = cpu_bind(_transposed_twice, (x, out, again, flat)).config_spec
            assert bool(spec.autotuner_lead_seeds) is alike
            assert bool(spec.seeds.later_seeds) is alike


def test_a_heuristic_that_fails_leaves_no_later_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The register transposes of the second output fail.  Those of the first are found
    by then, and are not planted either: the ranking drops the whole heuristic."""
    heuristic = CuteTransposedStoreSeedsHeuristic
    transposes = heuristic._register_transpose_seeds
    calls = 0

    def fails_at_the_second(*args: Any, traced: bool = False) -> list[helion.Config]:
        nonlocal calls
        calls += traced
        if calls == 2:
            raise RuntimeError
        return transposes(*args, traced=traced)

    x = _transposed(16, 60, 100, torch.bfloat16)
    out = torch.empty(16, 60, 100, dtype=x.dtype)
    with cpu_render_target():
        bound = cpu_bind(_transposed_twice, (x, out, torch.empty_like(out), None))
        host = bound.host_function
        assert host is not None
        assert bound.config_spec.seeds.later_seeds
        monkeypatch.setattr(heuristic, "_register_transpose_seeds", fails_at_the_second)
        with bound.env:
            compiler_seed_configs(bound.env, host.device_ir)
        assert calls == 2
        assert not bound.config_spec.seeds.later_seeds
        assert heuristic.name not in bound.config_spec.autotuner_heuristics


def test_new_seeds_lead_a_search_behind_the_first_tile() -> None:
    """A short search times only some of the seeds.  Where a kernel gets seeds beside
    its first three tiles through shared memory, the first tile leads such a search,
    then these.  They stand behind the others in the list."""
    bf16 = torch.bfloat16
    with cpu_render_target():
        for batch, rows, columns, more in (
            (16, 60, 100, 5),
            (16, 192, 8, 1),
            (16, 74, 64, 1),
            (16, 192, 96, 0),
            # With one z and 40 y the tile of short rows is the first tile.
            (1, 40, 8, 0),
        ):
            x = torch.empty(batch, columns, rows + rows % 4, dtype=bf16)
            x = x[:, :, :rows].transpose(1, 2)
            spec = cpu_bind(_batched_transpose_scale, (x,)).config_spec
            seeds, leads = spec.compiler_seed_configs, spec.autotuner_lead_seeds
            first = next(seed for seed in seeds if _is_tile_through_smem(seed))
            assert leads == ([first, *seeds[-more:]] if more else [])
            assert seeds.index(first) < len(seeds) - more
            names = spec.autotuner_heuristics
            assert names.count(CuteTransposedStoreSeedsHeuristic.name) == 1
        # Of two outputs both get it, or only that of bf16: then only its first tile
        # leads, not that of the other with its packets of 8 values.
        x = _transposed(16, 192, 16, bf16)
        for dtype in (bf16, torch.float32):
            outs = (torch.empty(x.shape, dtype=d) for d in (bf16, dtype))
            bound = cpu_bind(_transposed_twice, (x, *outs, None))
            spec, host = bound.config_spec, bound.host_function
            leads = spec.autotuner_lead_seeds
            assert _tiles([dict(seed.config) for seed in leads]) == [
                ([1, 64, 16], [1, 64, 1], [1, 1, 16]),
                ([1, 128, 16], [1, 64, 1], [1, 1, 16]),
            ]
        # Nothing leads where the list has them already.
        assert host is not None
        spec.autotuner_lead_seeds = []
        with bound.env:
            postprocess_seed_configs(
                bound.env, host.device_ir, list(spec.compiler_seed_configs)
            )
        assert not spec.autotuner_lead_seeds


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_and_the_others(
    first: torch.Tensor, others: torch.Tensor
) -> torch.Tensor:
    n, rows, columns = others.shape
    out = torch.empty([n, rows, columns + 1], dtype=first.dtype, device=first.device)
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        is_first = (tile_x.index < 1)[None, None, :]
        left = hl.load(first, [tile_n, tile_y, tile_x], extra_mask=is_first)
        right = hl.load(
            others, [tile_n, tile_y, tile_x.index - 1], extra_mask=~is_first
        )
        out[tile_n, tile_y, tile_x] = torch.where(is_first, left, right)
    return out


def test_new_seeds_stand_behind_the_fallback_seed() -> None:
    """Rows of four columns from two tensors have no other seed than the one that a nest
    of tiles without a seed gets.  That one stays, and leads.  Where the seeds are ranked
    again for an unversioned AOT bundle, it is alone."""
    parts = (_transposed(65536, 4, x, torch.bfloat16) for x in (1, 3))
    fallback = CuteFallbackTileHeuristic.name
    with cpu_render_target():
        bound = cpu_bind(_first_column_and_the_others, tuple(parts))
        spec, host = bound.config_spec, bound.host_function
        assert spec.autotuner_heuristics == [
            fallback,
            CuteTransposedStoreSeedsHeuristic.name,
            CuteTilePacketsHeuristic.name,
        ]
        # The seeds of plain tiles stand behind them, and do not lead.
        seeds = spec.autotuner_lead_seeds
        assert len(seeds) == 3
        assert spec.compiler_seed_configs == [*seeds, *spec.cute_tile_packet_seeds]
        assert spec.seeds_rest_on_addresses
        spec.unversioned_aot_owner = True
        assert host is not None
        with bound.env:
            again = compiler_seed_configs(bound.env, host.device_ir)
        assert again == seeds[:1]
        assert spec.autotuner_heuristics == [fallback]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_two(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        total = a[tile_n, tile_y, tile_x].to(torch.float32)
        total = total + b[tile_n, tile_y, tile_x].to(torch.float32)
        out[tile_n, tile_y, tile_x] = total.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_of_three(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        total = a[tile_n, tile_y, tile_x].to(torch.float32)
        total = total + b[tile_n, tile_y, tile_x].to(torch.float32)
        total = total + c[tile_n, tile_y, tile_x].to(torch.float32)
        out[tile_n, tile_y, tile_x] = total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rows_and_a_bias(x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        out[tile_n, tile_y, tile_x] = x[tile_n, tile_y, tile_x] + bias[tile_y, None]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_and_gathered_rows(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        total = a[tile_n, tile_y, tile_x] + b[tile_n, tile_y, tile_x]
        out[tile_n, tile_y, tile_x] = total + c[tile_n, ids[tile_y], tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_over_batches(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``_sum_of_two`` with 4 elements or more of the first axis in a tile"""
    sizes = [hl.register_block_size(4, 64), None, None]
    for tile_n, tile_y, tile_x in hl.tile(out.shape, block_size=sizes):
        total = a[tile_n, tile_y, tile_x].to(torch.float32)
        out[tile_n, tile_y, tile_x] = total + b[tile_n, tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_over_two_batches(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    sizes = [hl.register_block_size(2, 64), hl.register_block_size(2, 64), None, None]
    for tile_m, tile_n, tile_y, tile_x in hl.tile(out.shape, block_size=sizes):
        total = a[tile_m, tile_n, tile_y, tile_x].to(torch.float32)
        out[tile_m, tile_n, tile_y, tile_x] = total + b[tile_m, tile_n, tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_and_high_bits(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, high: torch.Tensor
) -> None:
    for tile_n, tile_y, tile_x in hl.tile(out.shape):
        bits = b[tile_n, tile_y, tile_x]
        out[tile_n, tile_y, tile_x] = a[tile_n, tile_y, tile_x] + bits.float()
        high[tile_n, tile_y, tile_x] = (bits >> 4).to(torch.bfloat16)


def _packets_of_the_load(bound: BoundKernel) -> list[dict[str, object]]:
    """The seeds whose threads take packets of another tile than the stores', and pass
    nothing through shared memory."""
    return [
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if max(seed.config["cute_vector_widths"][:-1]) > 1
        and seed.config["cute_vector_widths"][-1] == 1
        and not seed.config.get("cute_staged_load")
        and not seed.config.get("cute_staged_store")
    ]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_thread_with_a_packet_loads_the_other_tensors_first(
    dtype: torch.dtype,
) -> None:
    """Rows of 75 values take no packets, so a thread that has one of ``a`` along the
    columns loads ``b`` one value at a time."""
    a = _transposed(64, 128, 75, dtype)
    b, out = torch.empty(64, 128, 75, dtype=dtype), torch.empty(64, 128, 75)
    with cpu_render_target():
        bound = cpu_bind(_sum_of_two, (a, b, out))
        seeds = _packets_of_the_load(bound)
        assert seeds
        assert {seed["cute_lane_unroll"] for seed in seeds} == {2}
        for unroll in (1, 2):
            config = helion.Config(**{**seeds[0], "cute_lane_unroll": unroll})
            code = bound.to_code(bound.config_spec.normalized_config(config))
            # The lane that stores a value loads it, or takes it from a list.
            lane = code[code.rindex("for vec_lane_1 in") : code.rindex(").store(")]
            assert ("b.iterator" in lane) is (unroll == 1)
            assert ("= _lane_unroll_loads_" in lane) is (unroll == 2)


def test_a_thread_with_four_packets_loads_the_other_tensors_first() -> None:
    # Two of its packets of 8 values at a time, and 16 values of the other tensor
    x, out_t = torch.empty(1001, 256), _padded_rows(256, 1001, torch.bfloat16)
    with cpu_render_target():
        bound = cpu_bind(_sum_of_both_layouts, (x, torch.empty(256, 1001), out_t))
        (seed,) = _load_packet_seeds(bound)
        assert seed["cute_lane_unroll"] == 2
        config = bound.config_spec.normalized_config(helion.Config(**seed))
        assert "_lane_unroll_loads_" in bound.to_code(config)
        # Nothing beside the packets
        (seed,) = _load_packet_seeds(cpu_bind(_sum_both_ways, (x, x, out_t)))
        assert "cute_lane_unroll" not in seed


def test_a_thread_holds_no_more_values_than_its_registers_take() -> None:
    # Packets of 16 and of 8 values, with as many of ``b`` beside each
    a = _transposed(64, 128, 75, torch.bfloat16)
    b, out = torch.empty(64, 128, 75, dtype=torch.bfloat16), torch.empty(64, 128, 75)
    limit = patch.object(CuteTransposedStoreSeedsHeuristic, "MAX_LOADS_FIRST", 15)
    with cpu_render_target(), limit:
        seeds = _packets_of_the_load(cpu_bind(_sum_of_two, (a, b, out)))
    first = {
        (max(seed["cute_vector_widths"]), "cute_lane_unroll" in seed) for seed in seeds
    }
    assert first == {(16, False), (8, True)}


def test_a_tensor_that_may_take_no_packets_counts_as_single_values() -> None:
    # Packets of 16 bf16 values. ``b`` starts one element into its storage, and a packet
    # of 16 fp32 values is too wide, so a thread loads 16 values of either and 16 of ``c``.
    a, c = _transposed(64, 128, 75, torch.bfloat16), torch.empty(64, 128, 75)
    storage = torch.empty(64 * 75 * 128 + 1, dtype=torch.bfloat16)
    limit = patch.object(CuteTransposedStoreSeedsHeuristic, "MAX_LOADS_FIRST", 31)
    with cpu_render_target():
        for b in (
            storage[1:].view(64, 75, 128).transpose(1, 2),
            _transposed(64, 128, 75, torch.float32),
        ):
            args = (a, b, c, torch.empty(64, 128, 75))
            bound = cpu_bind(_sum_of_three, args)
            seeds = _packets_of_the_load(bound)
            (seed, *_) = (s for s in seeds if max(s["cute_vector_widths"]) == 16)
            assert seed["cute_lane_unroll"] == 2
            config = bound.config_spec.normalized_config(helion.Config(**seed))
            code = bound.to_code(config)
            assert "cute.arch.load(a.iterator" in code
            assert "cute.arch.load(b.iterator" not in code
            with limit:
                seeds = _packets_of_the_load(cpu_bind(_sum_of_three, args))
            assert not any(
                "cute_lane_unroll" in seed
                for seed in seeds
                if max(seed["cute_vector_widths"]) == 16
            )


def test_a_load_at_a_loaded_index_counts() -> None:
    # Beside a packet of 16 a thread loads 16 values each of ``b``, ``ids`` and ``c``.
    a = _transposed(64, 128, 75, torch.bfloat16)
    b, c = (torch.empty(64, 128, 75, dtype=torch.bfloat16) for _ in range(2))
    args = (a, b, c, torch.empty(128, dtype=torch.int64), torch.empty_like(b))
    for most, first in ((48, True), (47, False)):
        limit = patch.object(CuteTransposedStoreSeedsHeuristic, "MAX_LOADS_FIRST", most)
        with cpu_render_target(), limit:
            seeds = _packets_of_the_load(cpu_bind(_sum_and_gathered_rows, args))
        found = {
            "cute_lane_unroll" in seed
            for seed in seeds
            if max(seed["cute_vector_widths"]) == 16
        }
        assert found == {first}


def test_a_thread_with_several_elements_of_another_tile_keeps_its_seed() -> None:
    # Beside 64 threads along the rows, 2 are left for the 4 rows of the batch. And a
    # launch has no fourth axis for the threads of a fourth tile.
    a = _transposed(64, 128, 75, torch.bfloat16)
    b, out = torch.empty(64, 128, 75, dtype=torch.bfloat16), torch.empty(64, 128, 75)
    wide = _transposed(8 * 64, 128, 75, torch.bfloat16).view(8, 64, 128, 75)
    wide_b = torch.empty(8, 64, 128, 75, dtype=torch.bfloat16)
    with cpu_render_target():
        for kernel, args, axes in (
            (_sum_over_batches, (a, b, out), 3),
            (_sum_over_two_batches, (wide, wide_b, torch.empty(8, 64, 128, 75)), 4),
        ):
            seeds = _packets_of_the_load(cpu_bind(kernel, args))
            first = [seed for seed in seeds if "cute_lane_unroll" in seed]
            assert first and len(first) < len(seeds)
            threaded = [sum(t > 1 for t in seed["num_threads"]) for seed in seeds]
            assert max(threaded) == axes
            for seed in seeds:
                sizes, threads = seed["block_sizes"], seed["num_threads"]
                whole = all(s <= t for s, t in zip(sizes[:-2], threads, strict=False))
                fits = whole and sum(t > 1 for t in threads) <= 3
                assert (seed in first) is fits


def test_threads_with_nothing_beside_their_packets_keep_their_seeds() -> None:
    a = _transposed(64, 128, 75, torch.bfloat16)
    out = torch.empty(64, 128, 75)
    with cpu_render_target():
        for kernel, args in (
            (_batched_transpose_scale, (a,)),
            (_sum_of_two, (a, a.clone(), out)),
            (_rows_and_a_bias, (a, torch.empty(128, dtype=torch.bfloat16), out)),
        ):
            bound = cpu_bind(kernel, args)
            seeds = _packets_of_the_load(bound)
            assert seeds
            assert not any("cute_lane_unroll" in seed for seed in seeds)
            assert _search(bound)["cute_lane_unroll"] == _NO_UNROLL


def test_the_search_space_stays_the_same_at_every_shape_and_layout() -> None:
    # Only some of these shapes get such a seed, and ``autotune_multi`` takes them all.
    def sums(*shape: int, turned: bool = True) -> tuple[torch.Tensor, ...]:
        plain = torch.empty(shape, dtype=torch.bfloat16)
        first = _transposed(*shape, torch.bfloat16) if turned else plain.clone()
        return first, plain, torch.empty(shape)

    with cpu_render_target():
        bounds = [
            cpu_bind(_sum_of_two, args)
            for args in (
                sums(64, 128, 75),
                sums(64, 125, 75),
                sums(64, 1, 75),
                sums(64, 128, 75, turned=False),
            )
        ]
        found = [bool(b.config_spec.cute_loads_first_seeds) for b in bounds]
        assert found == [True, False, False, False]
        assert {_search(b)["cute_lane_unroll"] for b in bounds} == {_NO_UNROLL}
        assert len(set(map(multi_shape_fingerprint, bounds))) == 1
        # The search starts from them all the same.
        generation = bounds[0].config_spec.create_config_generation()
        seeds = [dict(seed.config) for _, seed in generation.seed_flat_config_pairs()]
        assert any(seed.get("cute_lane_unroll") == 2 for seed in seeds)


def test_a_copy_of_such_a_seed_leaves_the_search_space_the_same() -> None:
    # On this target the copy with packed bit fields is one of an eight-wide seed.
    bounds = []
    for columns in (128, 125):
        a, out = (
            _transposed(64, columns, 75, torch.float32),
            torch.empty(64, columns, 75),
        )
        bits, high = (
            torch.empty_like(out, dtype=d) for d in (torch.int8, torch.bfloat16)
        )
        args = (a, bits, out, high)
        with cpu_render_target(capability=(10, 7)):
            bounds.append(cpu_bind(_sum_and_high_bits, args, capability=(10, 7)))
    copies = [
        seed.config
        for seed in bounds[0].config_spec.compiler_seed_configs
        if seed.config.get("cute_signed_bitfield_bf16")
    ]
    assert any(copy.get("cute_lane_unroll") == 2 for copy in copies)
    assert len(set(map(multi_shape_fingerprint, bounds))) == 1


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_integers_get_register_transposes(dtype: torch.dtype) -> None:
    """The packets carry bytes, so integers get the tiles of floats.  They get none
    where a launch may have a tensor at another address than the trace."""
    x = torch.empty(16, 48, 96, dtype=dtype)
    floats = torch.float32 if dtype == torch.int32 else torch.bfloat16
    with cpu_render_target():
        bound = cpu_bind(_from_channels_last, (x,))
        seeds = _register_transpose_seeds(bound)
        assert bound.config_spec.seeds_rest_on_addresses
        twin = cpu_bind(_from_channels_last, (x.to(floats),))
        assert _tiles(seeds) == _tiles(_register_transpose_seeds(twin))
        code = bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**seeds[0]))
        )
        assert "_reg2d_vec" in code
        assert "alloc_smem(" not in code
        # Rows of 133 values take no packet, of integers no more than of floats.
        odd = cpu_bind(_from_channels_last, (torch.empty(16, 133, 96, dtype=dtype),))
        assert _direct_seeds(odd) == []
        # The wrapper takes an element of ``scales``.
        scales = torch.empty(3, dtype=dtype)
        placed = cpu_bind(_from_channels_last_scaled, (x, scales))
        assert not _register_transpose_seeds(placed)
        # An unversioned AOT bundle launches the code for inputs at any address.
        bound.config_spec.unversioned_aot_owner = True
        assert _direct_seeds(bound) == []


@pytest.mark.cuda
@skipIfNotCUDA()
@onlyBackends(["cute"])
class TestCuteTransposedStoreSeeds(TestCase):
    # One seed per dtype: the seeds of a dtype differ in tile shape only.
    def test_seeds_are_bitwise_torch(self) -> None:
        # 1021 columns padded to 1100 and 200 rows: partial tiles along both
        # dims, with either store first.
        x = torch.randn(200, 1021, device=DEVICE).to(torch.bfloat16)
        expected = torch.nn.functional.pad(x, (0, 79))
        for transpose_first in (True, False):
            args = (x, 1100, transpose_first)
            seed = _seeds(_pad_and_transpose.bind(args), 16)[0]
            _, (out_t, out) = code_and_output(_pad_and_transpose, args, **seed)
            torch.testing.assert_close(out_t, expected.t(), rtol=0, atol=0)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_fp32_and_int8_seeds_are_bitwise_torch(self) -> None:
        # Partial tiles along both dims: 100 (and 96) rows, 520 columns.
        for x, packet in (
            (torch.randn(100, 520, device=DEVICE), 8),
            (torch.randint(-32, 32, (96, 520), device=DEVICE, dtype=torch.int8), 16),
        ):
            seed = _seeds(_scaled_transpose.bind((x,)), packet)[0]
            _, out = code_and_output(_scaled_transpose, (x,), **seed)
            torch.testing.assert_close(out, (x * 2).t(), rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_the_load_packet_seed_is_bitwise_torch(self) -> None:
        # Partial tiles along both dims: 200 rows in tiles of 32, 528 columns
        # in tiles of 64 (fp32: the last tile holds two of its eight packets)
        # and of 128 (bf16: one of its eight), into rows padded to 208.
        bf16 = torch.bfloat16
        seeds = {}
        for dtype in (torch.float32, bf16):
            x = torch.randn(200, 528, device=DEVICE).to(dtype)
            padded = torch.zeros(528, 208, device=DEVICE, dtype=bf16)
            args = (x, padded[:, :200])
            (seeds[dtype],) = _load_packet_seeds(_cast_both_ways.bind(args))
            code, out = code_and_output(_cast_both_ways, args, **seeds[dtype])
            assert "cute.arch.load(" in code
            torch.testing.assert_close(out, x.to(bf16), rtol=0, atol=0)
            torch.testing.assert_close(padded[:, :200], x.to(bf16).t(), rtol=0, atol=0)
            # The padding keeps its zeros.
            assert not padded[:, 200:].any()
        # The fp32 seed pinned on a load whose packets are not proven (one
        # element into its storage): scalar loads.
        x = torch.randn(200 * 528 + 1, device=DEVICE)[1:].view(200, 528)
        padded = torch.zeros(528, 208, device=DEVICE, dtype=bf16)
        args = (x, padded[:, :200])
        assert _load_packet_seeds(_cast_both_ways.bind(args)) == []
        code, out = code_and_output(_cast_both_ways, args, **seeds[torch.float32])
        assert "cute.arch.load(" not in code
        torch.testing.assert_close(out, x.to(bf16), rtol=0, atol=0)
        torch.testing.assert_close(padded[:, :200], x.to(bf16).t(), rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_the_load_packet_seed_under_a_column_mask_is_bitwise_torch(self) -> None:
        # The permuted view of a [1001, 256] table padded to 1008 columns:
        # the last tile of 32 columns holds 16, seven of them padding.  The
        # mask of the table's columns alone, and with a flag per column
        # that drops every third one.
        flags = (torch.arange(1008, device=DEVICE) % 3 != 0).to(torch.int32)
        row_flags = torch.ones(256, device=DEVICE, dtype=torch.int32)
        for dtype in (torch.bfloat16, torch.float32):
            table = torch.randn(1001, 256, device=DEVICE).to(dtype)
            padded = torch.nn.functional.pad(table.t(), (0, 7))
            for mask in (0, 2):
                args = (table.permute(1, 0), flags, row_flags, 1008, mask)
                (seed,) = _load_packet_seeds(_pad_transposed_table.bind(args))
                code, out = code_and_output(_pad_transposed_table, args, **seed)
                assert "cute.arch.load(xt.iterator + " in code
                expected = (
                    padded
                    if mask == 0
                    else torch.where(flags.bool()[None, :], padded, 0.0)
                )
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_batched_seeds_are_bitwise_torch(self) -> None:
        # Partial tiles along both lane dims: 80 bf16 channels in tiles of
        # 32 (the last tile holds one of its two packets), 72 fp32 channels
        # in tiles of 16, 50 positions in tiles of 16 and 8.  The 32-byte
        # and the 16-byte seed for bf16, the 32-byte one for fp32.
        for x, picks in (
            (torch.randn(3, 80, 50, device=DEVICE).to(torch.bfloat16), (0, 2)),
            (torch.randn(3, 72, 50, device=DEVICE), (0,)),
        ):
            seeds = _batched_seeds(_channels_last.bind((x,)))
            assert len(seeds) == 3
            for pick in picks:
                code, out = code_and_output(_channels_last, (x,), **seeds[pick])
                assert "_vec(" in code
                torch.testing.assert_close(out, x.permute(0, 2, 1), rtol=0, atol=0)
        # The load's packets where the store takes none: 50 positions in
        # tiles of 32 threads, 80 channels in packets of 16 (one thread, and
        # two with the last tile holding one of its two packets).
        x = torch.randn(3, 50, 80, device=DEVICE).to(torch.bfloat16)
        seeds = _batched_seeds(_from_channels_last.bind((x,)))
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 16],
            [1, 1, 16],
            [1, 1, 8],
            [1, 1, 16],
        ]
        for seed in (*seeds[:2], seeds[3]):
            code, out = code_and_output(_from_channels_last, (x,), **seed)
            assert "cute.arch.load(" in code
            torch.testing.assert_close(out, x.permute(0, 2, 1), rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_a_sum_of_two_layouts_is_bitwise_torch(self) -> None:
        for dtype in (torch.bfloat16, torch.float32):
            a = torch.randn(6, 75, 80, device=DEVICE).to(dtype).transpose(1, 2)
            b = torch.randn(6, 80, 75, device=DEVICE).to(dtype)
            out = torch.empty(6, 80, 75, device=DEVICE)
            seeds = _packets_of_the_load(_sum_of_two.bind((a, b, out)))
            assert seeds
            for seed in seeds:
                assert seed["cute_lane_unroll"] == 2
                out.fill_(math.nan)
                code, _ = code_and_output(_sum_of_two, (a, b, out), **seed)
                assert "_lane_unroll_loads_" in code
                torch.testing.assert_close(out, a.float() + b.float(), rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_store_seeds_beside_a_masked_load_are_bitwise_torch(self) -> None:
        # The first 40 of 80 channels, zeros for the others, into rows of 48
        # positions in tiles of 32 and 16 (the last tile of 32 holds one of
        # its two packets): the 32-byte and the 16-byte store seed.
        x = torch.randn(3, 48, 80, device=DEVICE).to(torch.bfloat16)
        expected = x.permute(0, 2, 1).clone()
        expected[:, 40:] = 0
        args = (x, 40)
        seeds = _batched_seeds(_from_channels_last_masked_load.bind(args))
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 16, 1],
            [1, 16, 1],
            [1, 8, 1],
        ]
        for seed in (seeds[1], seeds[2]):
            code, out = code_and_output(_from_channels_last_masked_load, args, **seed)
            assert "_cute_store_u16_vec(" in code
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_batched_load_seeds_under_a_position_mask_are_bitwise_torch(self) -> None:
        # 50 positions (tiles of 32: the last holds 18) padded to 51 and 80
        # channels in packets of 16 and of 8 (two threads: the last tile of
        # 32 channels holds one of its two packets).  The last seed is the
        # wide-load seed of ``_register_transpose_seeds``.
        x = torch.randn(3, 50, 80, device=DEVICE).to(torch.bfloat16)
        expected = torch.nn.functional.pad(x.permute(0, 2, 1), (0, 1))
        args = (x, 1)
        seeds = _batched_seeds(_from_channels_last_padded.bind(args))
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 1, 16],
            [1, 1, 16],
            [1, 1, 8],
            [1, 1, 16],
        ]
        assert seeds[-1]["num_threads"] == [2, 64, 2]
        for seed in seeds:
            code, out = code_and_output(_from_channels_last_padded, args, **seed)
            assert "cute.arch.load(x.iterator + " in code
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_seeds_beside_a_shifted_subscript_are_bitwise_torch(self) -> None:
        # The packets of the other side beside a subscript that adds a
        # scalar to a tile's index: the load's under a store 16 channels
        # into its rows and under one two rows down (48 positions in tiles
        # of 32: the last tile holds one of its two packets), and the
        # store's under a load of the channels from 16 on.
        bf16 = torch.bfloat16
        x = torch.randn(3, 80, 48, device=DEVICE).to(bf16)
        for lane, shape in ((True, (3, 48, 96)), (False, (3, 50, 80))):
            expected = torch.zeros(shape, device=DEVICE, dtype=bf16)
            if lane:
                expected[:, :, 16:] = x.permute(0, 2, 1)
            else:
                expected[:, 2:] = x.permute(0, 2, 1)
            args = (x, torch.zeros(shape, device=DEVICE, dtype=bf16), lane)
            seeds = _batched_seeds(_channels_last_shifted_store.bind(args))
            assert [seed["cute_vector_widths"] for seed in seeds] == [
                [1, 1, 16],
                [1, 1, 16],
                [1, 1, 8],
                [1, 1, 16],
            ]
            code, out = code_and_output(_channels_last_shifted_store, args, **seeds[1])
            assert "cute.arch.load(" in code
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        x = torch.randn(3, 48, 96, device=DEVICE).to(bf16)
        args = (x, torch.zeros(3, 80, 48, device=DEVICE, dtype=bf16), True)
        seeds = _batched_seeds(_from_channels_last_shifted_load.bind(args))
        assert [seed["cute_vector_widths"] for seed in seeds] == [
            [1, 16, 1],
            [1, 16, 1],
            [1, 8, 1],
        ]
        code, out = code_and_output(_from_channels_last_shifted_load, args, **seeds[1])
        assert "_cute_store_u16_vec(" in code
        expected = x[:, :, 16:].permute(0, 2, 1)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_a_batched_seed_is_bitwise_torch_on_other_layouts(self) -> None:
        """A seed's config on layouts its packets are not proven on (a
        pinned config meets any input): what the lowering cannot prove it
        stores as scalars."""
        bf16 = torch.bfloat16
        aligned = (
            torch.empty(3, 96, 50, device=DEVICE, dtype=bf16),
            torch.empty(3, 50, 96, device=DEVICE, dtype=bf16),
        )
        wide, narrow = (
            seed
            for seed in _batched_seeds(_channels_last_into.bind(aligned))
            if seed["num_threads"] in ([1, 2, 16], [1, 4, 8])
        )
        values = torch.randn(3, 96, 100, device=DEVICE).to(bf16)
        # The load contiguous along the channels as well (a permuted view),
        # the store one element into its storage: no packet is aligned.
        permuted = values[:, :, :50].permute(0, 2, 1).contiguous().permute(0, 2, 1)
        offset = torch.zeros(3 * 50 * 96 + 1, device=DEVICE, dtype=bf16)[1:]
        # A strided load, and a store into 88 of the 96 channels of a wider
        # buffer: the rows end inside a 32-byte packet (scalar stores) and on
        # a 16-byte one (packets; the last tile holds three of its four).
        strided = values[:, :88, ::2]
        buffer = torch.zeros(3, 50, 96, device=DEVICE, dtype=bf16)
        # The load and the store in one storage.
        shared = torch.zeros(2, 3 * 96 * 50, device=DEVICE, dtype=bf16)
        shared[0] = values[:, :, 50:].reshape(-1)
        for x, out, seed, packets in (
            (permuted, offset.view(3, 50, 96), wide, False),
            (strided, buffer[:, :, :88], wide, False),
            (strided, buffer[:, :, :88], narrow, True),
            (shared[0].view(3, 96, 50), shared[1].view(3, 50, 96), wide, True),
        ):
            expected = x.permute(0, 2, 1).clone()
            code, result = code_and_output(_channels_last_into, (x, out), **seed)
            assert ("_cute_store_u16_vec(" in code) == packets
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # The channels past the view keep their zeros.
        assert not buffer[:, :, 88:].any()

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_batched_seeds_off_a_tile_begin_are_bitwise_torch(self) -> None:
        """Channel tiles that begin at 8 keep the 16-byte seed (88 channels
        in tiles of 32: the last tile holds three of its four packets), for
        the store's packets and for the load's.  Tiles that begin at 3 get
        no seed; a seed of tiles that begin at 0 pinned on them stores
        scalars."""
        bf16 = torch.bfloat16
        values = torch.randn(3, 128, 50, device=DEVICE).to(bf16)
        expected = torch.zeros(3, 50, 128, device=DEVICE, dtype=bf16)
        expected[:, :, 8:96] = values.permute(0, 2, 1)[:, :, 8:96]

        args = (values, torch.zeros(3, 50, 128, device=DEVICE, dtype=bf16), 8, 96)
        (seed,) = _batched_seeds(_channels_last_window.bind(args))
        assert seed["cute_vector_widths"] == [1, 8, 1]
        code, out = code_and_output(_channels_last_window, args, **seed)
        assert "_cute_store_u16_vec(" in code
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

        last = values.permute(0, 2, 1).contiguous()
        args = (last, torch.zeros(3, 128, 50, device=DEVICE, dtype=bf16), 8, 96)
        seeds = _batched_seeds(_from_channels_last_window.bind(args))
        assert [s["cute_vector_widths"] for s in seeds] == [[1, 1, 8], [1, 1, 8]]
        for seed in seeds:
            code, out = code_and_output(_from_channels_last_window, args, **seed)
            assert "cute.arch.load(" in code
            torch.testing.assert_close(out, expected.permute(0, 2, 1), rtol=0, atol=0)

        args = (values, torch.zeros(3, 50, 128, device=DEVICE, dtype=bf16), 0, 96)
        wide = _batched_seeds(_channels_last_window.bind(args))[0]
        assert wide["cute_vector_widths"] == [1, 16, 1]
        args = (values, torch.zeros(3, 50, 128, device=DEVICE, dtype=bf16), 3, 99)
        assert _batched_seeds(_channels_last_window.bind(args)) == []
        code, out = code_and_output(_channels_last_window, args, **wide)
        assert "_cute_store_u16_vec(" not in code
        expected = torch.zeros(3, 50, 128, device=DEVICE, dtype=bf16)
        expected[:, :, 3:99] = values.permute(0, 2, 1)[:, :, 3:99]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_the_staged_load_seeds_are_bitwise_torch(self) -> None:
        args = _fold_args(DEVICE)
        packet, *_, tile = (
            dict(seed.config)
            for seed in _fold_center.bind(args).config_spec.compiler_seed_configs
            if seed.config.get("cute_staged_load")
        )
        assert "loop_orders" in packet
        assert "loop_orders" not in tile
        x, mean, out = args
        expected = (x.float() - mean[:, :, :, None, :, :]).to(torch.bfloat16)
        for seed in (packet, tile):
            out.zero_()
            code, result = code_and_output(_fold_center, args, **seed)
            assert "_cta_image" in code
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_the_rolled_seed_is_bitwise_the_default_config(self) -> None:
        """The seed's jammed rows and packets against the default config
        (a row per CTA), bf16 and fp32, a masked last chunk of columns."""
        for dtype, columns in ((torch.bfloat16, 2048), (torch.float32, 1500)):
            x = torch.randn(64, columns, device=DEVICE).to(dtype)
            outputs = []
            for seeded in (False, True):
                out_t = torch.full((columns, 64), -7.0, device=DEVICE, dtype=dtype)
                out = torch.full((64, columns), -7.0, device=DEVICE, dtype=dtype)
                args = (x, out_t, out)
                config = {}
                if seeded:
                    (config,) = _rolled_seeds(_centered_rows_transposed.bind(args))
                code, _ = code_and_output(_centered_rows_transposed, args, **config)
                assert ("_vec(out_t.iterator" in code) == seeded
                outputs.append((out_t, out))
            (default_t, default), (seeded_t, seeded_out) = outputs
            torch.testing.assert_close(seeded_out, default, rtol=0, atol=0)
            torch.testing.assert_close(seeded_t, default_t, rtol=0, atol=0)
            torch.testing.assert_close(seeded_t, seeded_out.t(), rtol=0, atol=0)
            reference = x.double() - x.double().mean(-1, keepdim=True)
            torch.testing.assert_close(
                seeded_out.double(), reference, rtol=2e-2, atol=2e-2
            )

    def test_staged_layout_changes_are_bitwise_torch(self) -> None:
        # Padded keys with the packet threads along the loaded rows and the
        # V-loop sunk under four token lanes.  Five batch elements of six
        # heads in blocks of two heads: every store staged.  Blocks of four
        # heads: the last holds two and keeps its direct stores.  Two batch
        # elements of two heads are no span of the output: direct stores.
        layout: dict[str, object] = {
            "cute_vector_widths": [1, 1, 8, 1],
            "cute_lane_layouts": ["blocked", "blocked", "blocked", "strided"],
            "loop_orders": [[2, 1, 3, 0]],
            "cute_vloop_sink": True,
            "cute_staged_store": True,
        }
        x = torch.randn(5, 49, 6, 32, device=DEVICE).to(torch.bfloat16)
        x = x.permute(0, 2, 3, 1)
        expected = torch.nn.functional.pad(x, (0, 7))
        for blocks, threads, staged, direct in (
            ([1, 2, 32, 64], [1, 2, 4, 16], True, 0),
            ([1, 4, 32, 64], [1, 4, 4, 16], True, 1),
            ([2, 2, 32, 64], [2, 2, 4, 8], False, 1),
        ):
            code, out = code_and_output(
                _padded_keys, (x, 7), block_sizes=blocks, num_threads=threads, **layout
            )
            assert ("cute.arch.sync_threads()" in code) == staged
            # The staged images carry gaps (``_bank_spread``).
            assert ("// cutlass.Uint32(" in code) == staged
            assert (
                code.count("(out.iterator + ")
                - code.count("cute.arch.store(out.iterator + ")
                == direct
            )
            assert ".load()" not in code
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # fp32 channels-last into rows of 50 positions (a masked tail in the
        # tile of 64), four-element packets.
        x = torch.randn(3, 50, 96, device=DEVICE)
        code, out = code_and_output(
            _from_channels_last,
            (x,),
            block_sizes=[1, 64, 16],
            num_threads=[1, 16, 4],
            cute_vector_widths=[1, 1, 4],
            cute_lane_layouts=["blocked", "strided", "blocked"],
            loop_orders=[[2, 1, 0]],
            cute_vloop_sink=True,
            cute_staged_store=True,
        )
        assert "cute.arch.sync_threads()" in code
        torch.testing.assert_close(out, x.permute(0, 2, 1), rtol=0, atol=0)

    def test_the_staged_seed_is_bitwise_torch(self) -> None:
        # Padded keys: five batch elements and six heads in blocks of one
        # and two, rows of 32 bf16 and of 16 fp32 in packets of 16 bytes,
        # 49 positions padded to 56 in a tile of 64 (four token lanes per
        # thread, the last ones masked), every store staged in an image
        # with gaps.
        for dtype, dim in ((torch.bfloat16, 32), (torch.float32, 16)):
            x = torch.randn(5, 49, 6, dim, device=DEVICE).to(dtype).permute(0, 2, 3, 1)
            args = (x, 7)
            (seed,) = _staged_seeds(_padded_keys.bind(args))
            assert seed["num_threads"] == [1, 2, 4, 16]
            code, out = code_and_output(_padded_keys, args, **seed)
            assert "cute.arch.sync_threads()" in code
            assert "// cutlass.Uint32(" in code
            assert code.count("(out.iterator + ") == code.count(
                "cute.arch.store(out.iterator + "
            )
            expected = torch.nn.functional.pad(x, (0, 7))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # Three tiles, both ways: 96 channels in blocks of 32 beside 50
        # positions (a masked tail in the tile of 64), and 64 positions
        # beside 96 channels in a tile of 128.
        x = torch.randn(3, 50, 96, device=DEVICE).to(torch.bfloat16)
        (seed,) = _staged_seeds(_from_channels_last.bind((x,)))
        code, out = code_and_output(_from_channels_last, (x,), **seed)
        assert "cute.arch.sync_threads()" in code
        torch.testing.assert_close(out, x.permute(0, 2, 1), rtol=0, atol=0)
        x = torch.randn(3, 96, 64, device=DEVICE).to(torch.bfloat16)
        (seed,) = _staged_seeds(_channels_last.bind((x,)))
        code, out = code_and_output(_channels_last, (x,), **seed)
        assert "cute.arch.sync_threads()" in code
        torch.testing.assert_close(out, x.permute(0, 2, 1), rtol=0, atol=0)
        # Four tiles: rows of one packet, eight rows of the plane side by
        # side.
        x = torch.randn(3, 96, 8, 8, device=DEVICE).to(torch.bfloat16)
        (seed,) = _staged_seeds(_nchw_to_nhwc.bind((x,)))
        code, out = code_and_output(_nchw_to_nhwc, (x,), **seed)
        assert "cute.arch.sync_threads()" in code
        torch.testing.assert_close(out, x.permute(0, 2, 3, 1), rtol=0, atol=0)

    def test_gathered_linear_staged_store_seed_is_bitwise_torch(self) -> None:
        b, seq_len, chan, win = 4, 32, 192, 7
        pad = (win - 1) // 2
        in0 = torch.randn(b * seq_len, chan, dtype=torch.bfloat16, device=DEVICE)
        out0 = torch.empty(b * seq_len, chan, win, dtype=torch.bfloat16, device=DEVICE)
        args = (in0, out0, seq_len, pad)
        bound = _narrow_sliding_unfold.bind(args)
        staged = [
            dict(s.config)
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_store") is True
        ]
        assert staged
        code, _ = code_and_output(_narrow_sliding_unfold, args, **staged[0])
        assert "_cta_stage_packet" in code
        ref = torch.zeros(b, seq_len, chan, win, dtype=torch.bfloat16, device=DEVICE)
        x3 = in0.view(b, seq_len, chan)
        for k in range(win):
            shift = k - pad
            src_lo = max(0, shift)
            src_hi = min(seq_len, seq_len + shift)
            dst_lo = max(0, -shift)
            dst_hi = dst_lo + (src_hi - src_lo)
            ref[:, dst_lo:dst_hi, :, k] = x3[:, src_lo:src_hi, :]
        torch.testing.assert_close(
            out0.view(b, seq_len, chan, win), ref, rtol=0, atol=0
        )

    def test_rank2_staged_load_seed_is_bitwise_torch(self) -> None:
        raw = torch.randn(8184, 512, dtype=torch.bfloat16, device=DEVICE)
        in0 = raw.transpose(0, 1)  # shape (512, 8184), stride (1, 512)
        out0 = torch.empty(512, 8192, dtype=torch.bfloat16, device=DEVICE)
        args = (in0, out0)
        bound = _rank2_pad_transpose.bind(args)
        staged = [
            dict(s.config)
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
        ]
        assert staged
        code, _ = code_and_output(_rank2_pad_transpose, args, **staged[0])
        assert "_cta_image" in code
        assert "_cute_store_u16_vec(" in code
        expected = torch.nn.functional.pad(in0, (0, 8))
        torch.testing.assert_close(out0, expected, rtol=0, atol=0)

    def test_gathered_mod_transpose_multi_batch_is_bitwise_torch(self) -> None:
        raw = torch.randn(256, 512, 64, dtype=torch.bfloat16, device=DEVICE)
        in0 = raw.view(131072, 64)
        out0 = torch.empty(8192, 64, 16, dtype=torch.bfloat16, device=DEVICE)
        bound = _gathered_mod_transpose.bind((in0, out0))
        mb = [
            dict(s.config)
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["block_sizes"][0] == 4
        ]
        assert mb
        code, _ = code_and_output(_gathered_mod_transpose, (in0, out0), **mb[0])
        assert "_cta_store = cute.arch.alloc_smem(" in code
        assert "_cta_thread_" in code
        ref = raw.view(16, 16, 512, 64).permute(2, 0, 3, 1).contiguous().view_as(out0)
        torch.testing.assert_close(out0, ref, rtol=0, atol=0)

    def test_dual_output_masked_batched_transpose_is_bitwise_torch(self) -> None:
        in0 = torch.randn(128, 16, 256, dtype=torch.bfloat16, device=DEVICE)
        out0 = torch.empty_like(in0)
        out1 = torch.empty_strided(
            (128, 16, 256), (1, 32768, 128), dtype=torch.bfloat16, device=DEVICE
        )
        bound = _dual_output_masked_batched_transpose.bind((in0, out0, out1))
        staged = [
            dict(s.config)
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load") is True
            and s.config["cute_vector_widths"][2] == 8
        ]
        assert staged
        code, _ = code_and_output(
            _dual_output_masked_batched_transpose, (in0, out0, out1), **staged[0]
        )
        assert "_cta_store = cute.arch.alloc_smem(" in code
        expected = torch.cat(
            [(in0[:, :, :64].float() * 2.0).to(torch.bfloat16), in0[:, :, 64:]], dim=-1
        )
        torch.testing.assert_close(out0, expected, rtol=0, atol=0)
        torch.testing.assert_close(out1, expected, rtol=0, atol=0)

    def test_gathered_wide_store_load_packet_seed_is_bitwise_torch(self) -> None:
        b, g, c, s = 8, 6, 128, 49
        raw0 = torch.randn(b // 2, g, s, c, dtype=torch.bfloat16, device=DEVICE)
        raw1 = torch.randn(b // 2, g, c, s, dtype=torch.bfloat16, device=DEVICE)
        in0 = raw0.reshape((b // 2) * g * s, c)
        in1 = raw1.reshape(-1)
        out0 = torch.empty(b, g, c, s, dtype=torch.bfloat16, device=DEVICE)
        bound = _gathered_odd_store_cat.bind((in0, in1, out0))
        wide_seed = next(
            dict(s_cfg.config)
            for s_cfg in bound.config_spec.compiler_seed_configs
            if not s_cfg.config.get("cute_staged_load")
            and s_cfg.config.get("block_sizes") == [1, 1, 16, 64]
            and s_cfg.config.get("cute_vector_widths") == [1, 1, 8, 1]
        )
        code, _ = code_and_output(
            _gathered_odd_store_cat, (in0, in1, out0), **wide_seed
        )
        assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in code
        assert "alloc_smem(" not in code
        expected = torch.cat([raw0.permute(0, 1, 3, 2), raw1], dim=0)
        torch.testing.assert_close(out0, expected, rtol=0, atol=0)

    def test_register_transpose_half_reg_seed_is_bitwise_torch(self) -> None:
        raw = torch.randn(16, 128, 256, dtype=torch.bfloat16, device=DEVICE)
        x = raw.transpose(1, 2)
        bound = _batched_transpose_scale.bind((x,))
        reg = _register_transpose_seeds(bound)
        half_seed = next(
            s
            for s in reg
            if s["block_sizes"] == [1, 32, 64] and s["cute_vector_widths"] == [1, 8, 8]
        )
        code, out = code_and_output(_batched_transpose_scale, (x,), **half_seed)
        assert "_reg2d_vec" in code
        assert "alloc_smem(" not in code
        torch.testing.assert_close(out, x * 2, rtol=0, atol=0)

    @skipIfCudaCapabilityLessThan((10, 0), reason="32-byte packets need SM100")
    def test_register_transpose_128b_line_seed_is_bitwise_torch(self) -> None:
        raw = torch.randn(16, 128, 256, dtype=torch.bfloat16, device=DEVICE)
        x = raw.transpose(1, 2)
        bound = _batched_transpose_scale.bind((x,))
        reg = _register_transpose_seeds(bound)
        line128_seed = next(
            s
            for s in reg
            if s["block_sizes"] == [1, 64, 64]
            and s["num_threads"] == [1, 4, 8]
            and s["cute_vector_widths"] == [1, 16, 8]
        )
        code, out = code_and_output(_batched_transpose_scale, (x,), **line128_seed)
        assert "_reg2d_vec" in code
        assert "alloc_smem(" not in code
        torch.testing.assert_close(out, x * 2, rtol=0, atol=0)

    def test_short_rows_and_short_packets_are_bitwise_torch(self) -> None:
        # The last tile of z and of y is a part of one.
        for dtype, (n, y, x) in (
            (torch.bfloat16, (37, 200, 8)),
            # (An odd number of z and room for a higher tile: one z a tile.)
            (torch.bfloat16, (37, 300, 8)),
            (torch.bfloat16, (9, 60, 100)),
            (torch.bfloat16, (9, 74, 64)),
            (torch.int32, (9, 152, 40)),
            (torch.int16, (9, 168, 56)),
        ):
            source = torch.randint(-99, 99, (n, x, y), device=DEVICE).to(dtype)
            source = source.transpose(1, 2)
            bound = _batched_transpose_scale.bind((source,))
            # The first tile, then those of short rows, of short packets or of half a line
            # and the transposes in registers.
            leads = bound.config_spec.autotuner_lead_seeds
            assert len(leads) > 1
            for seed in leads[1:]:
                config = dict(seed.config)
                _, out = code_and_output(_batched_transpose_scale, (source,), **config)
                assert torch.equal(out, source * 2), (dtype, config)

    def test_the_hardwares_transpose_is_bitwise_torch(self) -> None:
        # A block of 8 by 8 values is one read.  The last tiles of z, y and x are parts.
        for dtype, kernel, shape, index in (
            # 64 y by 32 x on two and on four warps, and 16 y by 32 x.
            (torch.bfloat16, _batched_transpose_scale, (9, 200, 24), 0),
            (torch.float16, _batched_transpose_scale, (9, 104, 56), 1),
            (torch.int16, _batched_transpose_scale, (9, 200, 24), 2),
            # The stored tile is the second of three, 8 values to a thread, and 16 where
            # the GPU stores 32 bytes at once.
            (torch.bfloat16, _channels_last, (9, 24, 200), 0),
            (torch.bfloat16, _channels_last, (9, 48, 136), 0),
        ):
            x = torch.randint(-99, 99, shape, device=DEVICE).to(dtype)
            if kernel is _batched_transpose_scale:
                x = x.transpose(1, 2).contiguous().transpose(1, 2)
                expected = x * 2
            else:
                expected = x.permute(0, 2, 1)
            # (Those of int16 store single values.  Another type takes these as well.)
            bound = kernel.bind((x.to(torch.bfloat16),))
            stored = 1 if kernel is _channels_last else 2
            tiles = [
                dict(seed.config)
                for seed in bound.config_spec.compiler_seed_configs
                if _is_tile_through_smem(seed) and seed["num_threads"][stored] == 4
            ]
            config = tiles[index]
            code, out = code_and_output(kernel, (x,), **config)
            assert "_cute_ldsm_x4_trans_b16(" in code, (dtype, shape, config)
            assert torch.equal(out, expected), (dtype, shape, config)
