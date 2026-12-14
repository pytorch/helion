"""Device helpers for grouped tcgen05 worklist pointwise epilogues and scatter-add sinks.

Used by ``tcgen05/grouped_epilogue.py`` and ``tcgen05/store_epilogue.py`` for:
- TMA-stored grouped epilogues with per-group rowvec (``b[group, col]``) and
  per-row scalar (``rw[row]``) auxiliary loads, and
- D-less vectorized ``red.global.add.v4.f32`` scatter-add sinks
  (``hl.atomic_add(out, [tok[row], col], ...)``).
"""

from __future__ import annotations

from typing import Any
from typing import cast

import cutlass
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op

from ._tcgen05_row_placement_runtime import lanes_own_rows
from .vec_utils import red_add_f32_vec

__all__ = [
    "lane_subtile_origin",
    "lanes_own_rows",
    "load_grouped_aux_by_coords",
    "load_rowvec_slice",
    "red_add_f32_scalar",
    "scatter_add_by_coords_nm",
    "scatter_add_row0_zeros_once",
    "scatter_add_row_v4",
]


@dsl_user_op
def red_add_f32_scalar(
    ptr: object,
    val: object,
    *,
    loc: object | None = None,
    ip: object | None = None,
) -> None:
    """Fire-and-forget relaxed GPU-scope scalar ``red.global.add.f32``."""
    llvm.inline_asm(
        None,
        [ptr, cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def lane_subtile_origin(
    tiled_copy: cute.TiledCopy,
    coordinates: cute.Tensor,
    lane: cutlass.Int32,
    subtile: cutlass.Int32,
) -> tuple[cutlass.Int32, cutlass.Int32]:
    """Return ``(first_m, first_n)`` owned by ``lane`` in ``subtile``."""
    cells = tiled_copy.get_slice(lane).partition_D(coordinates)
    cells = cute.group_modes(cells, 3, cute.rank(cells))
    run = cells[(None, None, None, subtile)]
    return cutlass.Int32(run[0][0]), cutlass.Int32(run[0][1])


@cute.jit
def load_rowvec_slice(
    src: cute.Tensor,
    group: cutlass.Int32,
    col_base: cutlass.Int32,
    n_size: cutlass.Constexpr[int],
    dst: cute.Tensor,
    is_grouped: cutlass.Constexpr[bool],
) -> None:
    """Load ``cute.size(dst)`` consecutive columns of ``src[group, col_base:]``
    (or 1D ``src[col_base:]``) into register fragment ``dst``."""
    elems = cutlass.const_expr(cute.size(dst))
    flat_dst = cute.make_tensor(dst.iterator, cute.make_layout(elems))
    row_ptr = (
        src.iterator
        + cutlass.Int64(group) * cutlass.Int64(cast("Any", src.layout).stride[0])
        if cutlass.const_expr(is_grouped)
        else src.iterator
    )
    if cutlass.const_expr(n_size % elems == 0):
        if col_base < cutlass.Int32(n_size):
            cute.autovec_copy(
                cute.make_tensor(
                    row_ptr + cutlass.Int64(col_base), cute.make_layout(elems)
                ),
                flat_dst,
            )
        else:
            for j in cutlass.range_constexpr(elems):
                flat_dst[j] = dst.element_type(0)
    elif col_base + cutlass.Int32(elems) <= cutlass.Int32(n_size):
        cute.autovec_copy(
            cute.make_tensor(
                row_ptr + cutlass.Int64(col_base), cute.make_layout(elems)
            ),
            flat_dst,
        )
    else:
        for j in cutlass.range_constexpr(elems):
            c = col_base + cutlass.Int32(j)
            flat_dst[j] = (
                (row_ptr + cutlass.Int64(c)).load()
                if c < cutlass.Int32(n_size)
                else dst.element_type(0)
            )


@cute.jit
def load_grouped_aux_by_coords(
    src: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    coordinates: cute.Tensor,
    lane: cutlass.Int32,
    subtile: cutlass.Int32,
    tile_rows: cutlass.Int32,
    tile_cols: cutlass.Int32,
    group: cutlass.Int32,
    global_m_start: cutlass.Int32,
    live_rows: cutlass.Int32,
    n_size: cutlass.Constexpr[int],
    dst: cute.Tensor,
    kind: cutlass.Constexpr[str],
    is_nm: cutlass.Constexpr[bool],
) -> None:
    """Load an aux vector (``group_rowvec``, ``rowvec``, or ``row_scalar``)
    into ``dst`` for any T2R atom layout using the partitioned coordinates."""
    cells = tiled_copy.get_slice(lane).partition_D(coordinates)
    cells = cute.group_modes(cells, 3, cute.rank(cells))
    run = cells[(None, None, None, subtile)]
    elems = cutlass.const_expr(cute.size(dst))
    flat_dst = cute.make_tensor(dst.iterator, cute.make_layout(elems))
    if cutlass.const_expr(kind == "row_scalar"):
        src_stride0 = cast("Any", src.layout).stride[0]
        base_ptr = src.iterator + cutlass.Int64(global_m_start) * cutlass.Int64(
            src_stride0
        )
        stride0 = cutlass.Int64(src_stride0)
        for j in cutlass.range_constexpr(elems):
            coord = run[j]
            r = tile_rows + cutlass.Int32(
                coord[1] if cutlass.const_expr(is_nm) else coord[0]
            )
            flat_dst[j] = (
                (base_ptr + cutlass.Int64(r) * stride0).load()
                if r < live_rows
                else dst.element_type(0)
            )
    else:
        row_ptr = (
            src.iterator
            + cutlass.Int64(group) * cutlass.Int64(cast("Any", src.layout).stride[0])
            if cutlass.const_expr(kind == "group_rowvec")
            else src.iterator
        )
        for j in cutlass.range_constexpr(elems):
            coord = run[j]
            c = tile_cols + cutlass.Int32(
                coord[0] if cutlass.const_expr(is_nm) else coord[1]
            )
            flat_dst[j] = (
                (row_ptr + cutlass.Int64(c)).load()
                if c < cutlass.Int32(n_size)
                else dst.element_type(0)
            )


@cute.jit
def scatter_add_row_v4(
    out: cute.Tensor,
    tok_row: cutlass.Int64,
    col_base: cutlass.Int32,
    n_size: cutlass.Constexpr[int],
    r_vals: cute.Tensor,
    use_vec4: cutlass.Constexpr[bool],
) -> None:
    """Emit relaxed fp32 scatter-adds for one lane's contiguous column run in
    M,N orientation into ``out[tok_row, col_base:]``."""
    elems = cutlass.const_expr(cute.size(r_vals))
    flat = cute.make_tensor(r_vals.iterator, cute.make_layout(elems))
    row_ptr = out.iterator + tok_row * cutlass.Int64(cast("Any", out.layout).stride[0])
    if cutlass.const_expr(use_vec4 and elems % 4 == 0 and n_size % 4 == 0):
        for chunk in cutlass.range_constexpr(elems // 4):
            c = col_base + cutlass.Int32(chunk * 4)
            in_bounds = (
                col_base < cutlass.Int32(n_size)
                if cutlass.const_expr(n_size % elems == 0)
                else c < cutlass.Int32(n_size)
            )
            if in_bounds:
                red_add_f32_vec(
                    (row_ptr + cutlass.Int64(c)).llvm_ptr,
                    [
                        flat[chunk * 4],
                        flat[chunk * 4 + 1],
                        flat[chunk * 4 + 2],
                        flat[chunk * 4 + 3],
                    ],
                )
    else:
        for j in cutlass.range_constexpr(elems):
            c = col_base + cutlass.Int32(j)
            if c < cutlass.Int32(n_size):
                red_add_f32_scalar((row_ptr + cutlass.Int64(c)).llvm_ptr, flat[j])


@cute.jit
def scatter_add_row0_zeros_once(
    out: cute.Tensor,
    offs: cute.Tensor,
    groups: cutlass.Constexpr[int],
    m_size: cutlass.Constexpr[int],
    n_size: cutlass.Constexpr[int],
    single_entry_extent: cutlass.Constexpr[bool],
) -> None:
    """When ``fast_math=False``, add ``+0.0`` to ``out[0, :n_size]`` from CTA 0
    whenever at least one invalid row masks ``tok`` to 0 so pre-existing
    ``-0.0`` entries in row 0 canonicalize to ``+0.0``.  Note the residual
    documented in ``atomic_ops._cute_where_zero_elision`` (e): if a single
    persistent thread writes a valid ``tok == 0`` row that underflows to
    ``-0.0`` and later hits an invalid row for the same column, skipping the
    invalid row's ``+0.0`` add can leave ``-0.0`` instead of ``+0.0``."""
    bidx, bidy, bidz = cute.arch.block_idx()
    if (
        bidx == cutlass.Int32(0)
        and bidy == cutlass.Int32(0)
        and bidz == cutlass.Int32(0)
    ):
        has_invalid = cutlass.Boolean(True)
        if cutlass.const_expr(groups == 1):
            stride0 = cutlass.Int64(cast("Any", offs.layout).stride[0])
            offs_it = cast("Any", offs.iterator)
            if cutlass.const_expr(single_entry_extent):
                has_invalid = cutlass.Int32(offs_it.load()) < cutlass.Int32(m_size)
            else:
                s0 = cutlass.Int32(offs_it.load())
                e0 = cutlass.Int32((offs_it + stride0).load())
                has_invalid = s0 != cutlass.Int32(0) or (e0 - s0) < cutlass.Int32(
                    m_size
                )
        if has_invalid:
            c = cutlass.Int32(cute.arch.thread_idx()[0])
            ntid = cutlass.Int32(cute.arch.block_dim()[0])
            while c < cutlass.Int32(n_size):
                red_add_f32_scalar(
                    (out.iterator + cutlass.Int64(c)).llvm_ptr,
                    cutlass.Float32(0.0),
                )
                c = c + ntid


@cute.jit
def scatter_add_by_coords_nm(
    out: cute.Tensor,
    tok: cute.Tensor,
    tiled_copy: cute.TiledCopy,
    coordinates: cute.Tensor,
    lane: cutlass.Int32,
    subtile: cutlass.Int32,
    tile_rows: cutlass.Int32,
    tile_cols: cutlass.Int32,
    global_m_start: cutlass.Int32,
    live_rows: cutlass.Int32,
    n_size: cutlass.Constexpr[int],
    r_vals: cute.Tensor,
) -> None:
    """Emit relaxed fp32 scatter-adds for any T2R atom layout in N,M orientation."""
    cells = tiled_copy.get_slice(lane).partition_D(coordinates)
    cells = cute.group_modes(cells, 3, cute.rank(cells))
    run = cells[(None, None, None, subtile)]
    elems = cutlass.const_expr(cute.size(r_vals))
    flat = cute.make_tensor(r_vals.iterator, cute.make_layout(elems))
    tok_stride0_raw = cast("Any", tok.layout).stride[0]
    tok_base = tok.iterator + cutlass.Int64(global_m_start) * cutlass.Int64(
        tok_stride0_raw
    )
    tok_stride0 = cutlass.Int64(tok_stride0_raw)
    out_stride0 = cutlass.Int64(cast("Any", out.layout).stride[0])
    for j in cutlass.range_constexpr(elems):
        coord = run[j]
        c = tile_cols + cutlass.Int32(coord[0])
        r = tile_rows + cutlass.Int32(coord[1])
        if r < live_rows and c < cutlass.Int32(n_size):
            tok_row = cutlass.Int64((tok_base + cutlass.Int64(r) * tok_stride0).load())
            ptr = (out.iterator + tok_row * out_stride0 + cutlass.Int64(c)).llvm_ptr
            red_add_f32_scalar(ptr, flat[j])
