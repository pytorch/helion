"""Device helpers for grouped tcgen05 worklist gathered-A & pointwise-prologue warps.

Shared low-level SM100 PTX/gather4/cp.async primitives live in
``_tcgen05_ptx_helpers.py``; this module implements the grouped-A warp
producers (``cpasync``, ``gather4``, and ``ldst`` vector/scalar load/store).
"""

from __future__ import annotations

from typing import Any
from typing import cast

import cutlass
import cutlass.cute as cute

from ._tcgen05_ptx_helpers import GATHER4_BOX_COLS as _GATHER_COLS
from ._tcgen05_ptx_helpers import cp_async_16_zfill
from ._tcgen05_ptx_helpers import cp_async_commit
from ._tcgen05_ptx_helpers import cp_async_wait
from ._tcgen05_ptx_helpers import gather4_desc_addr
from ._tcgen05_ptx_helpers import gather4_load
from ._tcgen05_ptx_helpers import ld_global_i32_pred
from ._tcgen05_ptx_helpers import ld_global_i64_pred
from ._tcgen05_ptx_helpers import load_gathered_row
from ._tcgen05_ptx_helpers import make_gather4_atom
from ._tcgen05_ptx_helpers import st_shared_zero_16b
from .device.sync import fence_release_shared_cluster
from .device.sync import mbar_arrive_relaxed_cluster
from .device.sync import mbar_wait_shared_cluster

__all__ = [
    "arrive_coop_a_full",
    "arrive_merged_ab_full",
    "cp_async_16_zfill",
    "cp_async_commit",
    "cp_async_wait",
    "cpasync_drain_tail",
    "cpasync_gather_tile",
    "deinterleave_vec16_to_ssa",
    "gather4_desc_addr",
    "gather4_issue_k_stage",
    "gather4_load",
    "gather4_load_tile_rows",
    "ld_global_scalar",
    "ld_global_vec8_into",
    "ld_global_vec8_strided_into",
    "ld_global_vec16_into",
    "load_gathered_row",
    "make_gather4_atom",
    "st_shared_rmem_vec8_16b",
    "st_shared_vec8_16b",
    "st_shared_zero_16b",
    "wait_merged_ab_full",
    "wait_shared_cluster",
]


@cute.jit
def arrive_merged_ab_full(
    ab_pipeline: object,
    stage_index: cutlass.Int32,
    is_two_cta: cutlass.Constexpr[bool],
) -> None:
    """Arrive on the merged ``ab_pipeline`` full barrier (cluster-scoped release
    and arrive onto the leader CTA in 2-CTA mode per ``device/sync.py``)."""
    bar = cast("Any", ab_pipeline).sync_object_full.get_barrier(stage_index)
    if cutlass.const_expr(is_two_cta):
        leader = (
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            // cutlass.Int32(2)
            * cutlass.Int32(2)
        )
        fence_release_shared_cluster()
        mbar_arrive_relaxed_cluster(bar, leader)
    else:
        cute.arch.mbarrier_arrive(bar)


@cute.jit
def arrive_coop_a_full(
    bar: cute.Pointer,
    leader: cutlass.Int32,
) -> None:
    """Release peer shared memory and arrive at cluster scope on ``bar``."""
    fence_release_shared_cluster()
    mbar_arrive_relaxed_cluster(bar, leader)


@cute.jit
def wait_shared_cluster(
    bar: cute.Pointer,
    phase: cutlass.Int32,
) -> None:
    """Cluster-scope mbarrier wait + shared::cluster acquire (``device/sync.py``)."""
    mbar_wait_shared_cluster(bar, phase)


@cute.jit
def wait_merged_ab_full(
    ab_pipeline: object,
    stage_index: cutlass.Int32,
    phase: cutlass.Int32,
) -> None:
    """Cluster-scope wait on the merged ``ab_pipeline`` full barrier for 2-CTA
    A-producer handoffs."""
    bar = cast("Any", ab_pipeline).sync_object_full.get_barrier(stage_index)
    mbar_wait_shared_cluster(bar, phase)


@cute.jit
def _cpasync_k_loop(
    smem_ptr: cute.Pointer,
    rowaddr: cute.Tensor,
    nbytes: cute.Tensor,
    ab_pipeline: object,
    issue_state: object,
    commit_state: object,
    pending: cutlass.Int32,
    warp_idx: cutlass.Int32,
    lane_idx: cutlass.Int32,
    k_tiles: cutlass.Constexpr[int],
    cta_rows: cutlass.Constexpr[int],
    bk: cutlass.Constexpr[int],
    num_a_warps: cutlass.Constexpr[int],
    warp_begin: cutlass.Constexpr[int],
    cp_lag: cutlass.Constexpr[int],
    is_two_cta: cutlass.Constexpr[bool],
    decoupled: cutlass.Constexpr[bool],
) -> tuple[object, object, cutlass.Int32]:
    """Run the pipelined ``cp.async.cg`` K-loop from precomputed ``(rowaddr, nbytes)``."""
    ab_pipe = cast("Any", ab_pipeline)
    iss = cast("Any", issue_state)
    com = cast("Any", commit_state)
    R = 4 * num_a_warps
    J = (cta_rows + R - 1) // R
    CH = bk // _GATHER_COLS
    chunk_bytes = cta_rows * 128
    stage_bytes = CH * chunk_bytes

    t = (warp_idx - cutlass.Int32(warp_begin)) * cutlass.Int32(32) + lane_idx
    q = t % cutlass.Int32(8)
    r0 = t // cutlass.Int32(8)
    swz = (q ^ (r0 & cutlass.Int32(7))) * cutlass.Int32(16)
    s_base = smem_ptr.toint()

    for k_tile in cutlass.range(0, k_tiles, 1, unroll=1):
        if cutlass.const_expr(decoupled):
            ab_pipe.producer_acquire(iss)
        else:
            ab_pipe.sync_object_empty.wait(iss.index, iss.phase)
        dst0 = (
            s_base
            + iss.index * cutlass.Int32(stage_bytes)
            + r0 * cutlass.Int32(128)
            + swz
        )
        kb = cutlass.Int64(k_tile) * cutlass.Int64(bk * 2)
        for c in cutlass.range_constexpr(CH):
            for j in cutlass.range_constexpr(J):
                if cutlass.const_expr(cta_rows % R == 0) or r0 + cutlass.Int32(
                    R * j
                ) < cutlass.Int32(cta_rows):
                    cp_async_16_zfill(
                        dst0 + cutlass.Int32(c * chunk_bytes + j * R * 128),
                        rowaddr[j] + kb + cutlass.Int64(c * 128),
                        nbytes[j],
                    )
        cp_async_commit()
        iss.advance()
        if pending == cutlass.Int32(cp_lag):
            cp_async_wait(cp_lag)
            if not cutlass.const_expr(is_two_cta):
                cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane_idx == cutlass.Int32(0):
                # For 2-CTA, cp_async_wait completes each lane's cp.async.cg
                # into its generic view, sync_warp orders all 32 lanes ahead of
                # lane 0, and arrive_merged_ab_full issues
                # fence_release_shared_cluster() followed by
                # mbar_arrive_relaxed_cluster to the CTA pair's leader rank.
                arrive_merged_ab_full(ab_pipe, com.index, is_two_cta)
            com.advance()
        else:
            pending = pending + cutlass.Int32(1)
    return iss, com, pending


@cute.jit
def cpasync_gather_tile(
    x: cute.Tensor,
    idx: cute.Tensor,
    keep_tensor: cute.Tensor,
    smem_ptr: cute.Pointer,
    ab_pipeline: object,
    issue_state: object,
    commit_state: object,
    pending: cutlass.Int32,
    warp_idx: cutlass.Int32,
    lane_idx: cutlass.Int32,
    tile_row_base: cutlass.Int32,
    tile_local_base: cutlass.Int32,
    problem_m: cutlass.Int32,
    x_rows: cutlass.Int32,
    k_tiles: cutlass.Constexpr[int],
    cta_rows: cutlass.Constexpr[int],
    bk: cutlass.Constexpr[int],
    num_a_warps: cutlass.Constexpr[int],
    warp_begin: cutlass.Constexpr[int],
    cp_lag: cutlass.Constexpr[int],
    is_two_cta: cutlass.Constexpr[bool],
    index_div: cutlass.Constexpr[int],
    has_keep: cutlass.Constexpr[bool],
    keep_bound: cutlass.Constexpr[int],
    decoupled: cutlass.Constexpr[bool] = False,
) -> tuple[object, object, cutlass.Int32]:
    """Gather all K stages of one work tile into 1024-byte-aligned SW128 SMEM
    via lagged ``cp.async.cg`` and signal the merged ``ab_pipeline`` (or
    decoupled ``PipelineAsyncUmma`` when ``decoupled=True``).

    ``pending`` (in-flight uncommitted ``cp.async`` groups, <= ``cp_lag``) is
    carried across work tiles so tile ``t``'s trailing stages overlap tile
    ``t + 1``'s setup and initial K loads without a per-tile ``wait_group 0``
    bubble; call :func:`cpasync_drain_tail` (or
    :func:`cpasync_drain_tail_decoupled`) once after the persistent loop."""
    R = 4 * num_a_warps
    J = (cta_rows + R - 1) // R
    t = (warp_idx - cutlass.Int32(warp_begin)) * cutlass.Int32(32) + lane_idx
    q = t % cutlass.Int32(8)
    r0 = t // cutlass.Int32(8)

    x_base = cast("Any", x.iterator).toint()
    ld_bytes = cutlass.Int64(cast("Any", x.layout).stride[0]) * cutlass.Int64(2)

    idx_is_i32 = idx.element_type == cutlass.Int32
    idx_base = cast("Any", idx.iterator).toint()
    idx_sb = cutlass.Int64(cast("Any", idx.layout).stride[0]) * cutlass.Int64(
        4 if cutlass.const_expr(idx_is_i32) else 8
    )
    keep_is_i32 = keep_tensor.element_type == cutlass.Int32
    keep_base = cast("Any", keep_tensor.iterator).toint()
    keep_sb = cutlass.Int64(cast("Any", keep_tensor.layout).stride[0]) * cutlass.Int64(
        4 if cutlass.const_expr(keep_is_i32) else 8
    )

    # Phase 1: issue all J (idx + optional keep) global loads branchlessly back
    # to back so ptxas emits parallel predicated LDG.E.32 / LDG.E.64 instructions
    # instead of serializing per-row ``if valid:`` blocks behind BSSY/BSYNC.
    raw_arr = cute.make_rmem_tensor(
        (J,), cutlass.Int32 if cutlass.const_expr(idx_is_i32) else cutlass.Int64
    )
    ev_arr = cute.make_rmem_tensor(
        (J,), cutlass.Int32 if cutlass.const_expr(keep_is_i32) else cutlass.Int64
    )
    valid_arr = cute.make_rmem_tensor((J,), cutlass.Int32)
    for j in cutlass.range_constexpr(J):
        r = r0 + cutlass.Int32(R * j)
        in_tile = (
            cutlass.Boolean(True)
            if cutlass.const_expr(cta_rows % R == 0)
            else (r < cutlass.Int32(cta_rows))
        )
        valid = in_tile and (tile_local_base + r < problem_m)
        valid_arr[j] = cutlass.Int32(1) if valid else cutlass.Int32(0)
        gs = cutlass.Int64(tile_row_base + r)
        if cutlass.const_expr(idx_is_i32):
            raw_arr[j] = ld_global_i32_pred(idx_base + gs * idx_sb, valid)
        else:
            raw_arr[j] = ld_global_i64_pred(idx_base + gs * idx_sb, valid)
        if cutlass.const_expr(has_keep):
            if cutlass.const_expr(keep_is_i32):
                ev_arr[j] = ld_global_i32_pred(keep_base + gs * keep_sb, valid)
            else:
                ev_arr[j] = ld_global_i64_pred(keep_base + gs * keep_sb, valid)

    # Phase 2: pure branchless arithmetic (power-of-2 arithmetic right shift is
    # exact two's-complement floor division) to compute row addresses and masks.
    rowaddr = cute.make_rmem_tensor((J,), cutlass.Int64)
    nbytes = cute.make_rmem_tensor((J,), cutlass.Int32)
    pow2_div = index_div > 1 and (index_div & (index_div - 1)) == 0
    for j in cutlass.range_constexpr(J):
        ok = valid_arr[j] != cutlass.Int32(0)
        if cutlass.const_expr(idx_is_i32):
            rv = raw_arr[j]
            if cutlass.const_expr(pow2_div):
                rv = rv >> cutlass.Int32(index_div.bit_length() - 1)
            elif cutlass.const_expr(index_div > 1):
                rv = rv // cutlass.Int32(index_div)
            ok = ok and (rv >= cutlass.Int32(0)) and (rv < x_rows)
            if cutlass.const_expr(has_keep):
                if cutlass.const_expr(keep_is_i32 and keep_bound <= 0x7FFFFFFF):
                    ok = ok and (ev_arr[j] < cutlass.Int32(keep_bound))
                else:
                    ok = ok and (cutlass.Int64(ev_arr[j]) < cutlass.Int64(keep_bound))
            r32 = rv if ok else cutlass.Int32(0)
        else:
            rv64 = raw_arr[j]
            if cutlass.const_expr(pow2_div):
                rv64 = rv64 >> cutlass.Int64(index_div.bit_length() - 1)
            elif cutlass.const_expr(index_div > 1):
                rv64 = rv64 // cutlass.Int64(index_div)
            ok = ok and (rv64 >= cutlass.Int64(0)) and (rv64 < cutlass.Int64(x_rows))
            if cutlass.const_expr(has_keep):
                if cutlass.const_expr(keep_is_i32 and keep_bound <= 0x7FFFFFFF):
                    ok = ok and (ev_arr[j] < cutlass.Int32(keep_bound))
                else:
                    ok = ok and (cutlass.Int64(ev_arr[j]) < cutlass.Int64(keep_bound))
            r32 = cutlass.Int32(rv64) if ok else cutlass.Int32(0)
        rowaddr[j] = (
            x_base
            + cutlass.Int64(r32) * ld_bytes
            + cutlass.Int64(q * cutlass.Int32(16))
        )
        nbytes[j] = cutlass.Int32(16) if ok else cutlass.Int32(0)

    return _cpasync_k_loop(
        smem_ptr,
        rowaddr,
        nbytes,
        ab_pipeline,
        issue_state,
        commit_state,
        pending,
        warp_idx,
        lane_idx,
        k_tiles,
        cta_rows,
        bk,
        num_a_warps,
        warp_begin,
        cp_lag,
        is_two_cta,
        decoupled,
    )


@cute.jit
def sched_preload_gathered_rows(
    idx: cute.Tensor,
    keep_tensor: cute.Tensor,
    pre_rows_ptr: cute.Pointer,
    tile_m: cutlass.Int32,
    problem_m: cutlass.Int32,
    global_m_start: cutlass.Int32,
    x_rows: cutlass.Int32,
    cta_rows: cutlass.Constexpr[int],
    source_m_tile: cutlass.Constexpr[int],
    cluster_m: cutlass.Constexpr[int],
    index_div: cutlass.Constexpr[int],
    has_keep: cutlass.Constexpr[bool],
    keep_bound: cutlass.Constexpr[int],
) -> None:
    """Cooperatively preload ``cta_rows`` gathered row indices across all 32
    lanes of the scheduler warp into one ``pre_rows_smem`` stage."""
    lane = cute.arch.lane_idx()
    cta_rank = (
        (
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            & cutlass.Int32(1)
        )
        if cutlass.const_expr(cluster_m > 1)
        else cutlass.Int32(0)
    )
    tile_local_base = tile_m * cutlass.Int32(source_m_tile) + cta_rank * cutlass.Int32(
        cta_rows
    )
    tile_row_base = global_m_start + tile_local_base

    idx_is_i32 = idx.element_type == cutlass.Int32
    idx_base = cast("Any", idx.iterator).toint()
    idx_sb = cutlass.Int64(cast("Any", idx.layout).stride[0]) * cutlass.Int64(
        4 if cutlass.const_expr(idx_is_i32) else 8
    )
    keep_is_i32 = keep_tensor.element_type == cutlass.Int32
    keep_base = cast("Any", keep_tensor.iterator).toint()
    keep_sb = cutlass.Int64(cast("Any", keep_tensor.layout).stride[0]) * cutlass.Int64(
        4 if cutlass.const_expr(keep_is_i32) else 8
    )

    J = cta_rows // 32
    raw_arr = cute.make_rmem_tensor(
        (J,), cutlass.Int32 if cutlass.const_expr(idx_is_i32) else cutlass.Int64
    )
    ev_arr = cute.make_rmem_tensor(
        (J,), cutlass.Int32 if cutlass.const_expr(keep_is_i32) else cutlass.Int64
    )
    valid_arr = cute.make_rmem_tensor((J,), cutlass.Int32)
    for j in cutlass.range_constexpr(J):
        r = lane + cutlass.Int32(32 * j)
        valid = tile_local_base + r < problem_m
        valid_arr[j] = cutlass.Int32(1) if valid else cutlass.Int32(0)
        gs = cutlass.Int64(tile_row_base + r)
        if cutlass.const_expr(idx_is_i32):
            raw_arr[j] = ld_global_i32_pred(idx_base + gs * idx_sb, valid)
        else:
            raw_arr[j] = ld_global_i64_pred(idx_base + gs * idx_sb, valid)
        if cutlass.const_expr(has_keep):
            if cutlass.const_expr(keep_is_i32):
                ev_arr[j] = ld_global_i32_pred(keep_base + gs * keep_sb, valid)
            else:
                ev_arr[j] = ld_global_i64_pred(keep_base + gs * keep_sb, valid)

    rows_smem = cute.make_tensor(pre_rows_ptr, cute.make_layout((cta_rows,)))
    pow2_div = index_div > 1 and (index_div & (index_div - 1)) == 0
    for j in cutlass.range_constexpr(J):
        r = lane + cutlass.Int32(32 * j)
        ok = valid_arr[j] != cutlass.Int32(0)
        if cutlass.const_expr(idx_is_i32):
            rv = raw_arr[j]
            if cutlass.const_expr(pow2_div):
                rv = rv >> cutlass.Int32(index_div.bit_length() - 1)
            elif cutlass.const_expr(index_div > 1):
                rv = rv // cutlass.Int32(index_div)
            ok = ok and (rv >= cutlass.Int32(0)) and (rv < x_rows)
            if cutlass.const_expr(has_keep):
                if cutlass.const_expr(keep_is_i32 and keep_bound <= 0x7FFFFFFF):
                    ok = ok and (ev_arr[j] < cutlass.Int32(keep_bound))
                else:
                    ok = ok and (cutlass.Int64(ev_arr[j]) < cutlass.Int64(keep_bound))
            rows_smem[r] = rv if ok else cutlass.Int32(-1)
        else:
            rv64 = raw_arr[j]
            if cutlass.const_expr(pow2_div):
                rv64 = rv64 >> cutlass.Int64(index_div.bit_length() - 1)
            elif cutlass.const_expr(index_div > 1):
                rv64 = rv64 // cutlass.Int64(index_div)
            ok = ok and (rv64 >= cutlass.Int64(0)) and (rv64 < cutlass.Int64(x_rows))
            if cutlass.const_expr(has_keep):
                if cutlass.const_expr(keep_is_i32 and keep_bound <= 0x7FFFFFFF):
                    ok = ok and (ev_arr[j] < cutlass.Int32(keep_bound))
                else:
                    ok = ok and (cutlass.Int64(ev_arr[j]) < cutlass.Int64(keep_bound))
            rows_smem[r] = cutlass.Int32(rv64) if ok else cutlass.Int32(-1)


@cute.jit
def cpasync_load_prestaged_rows(
    x: cute.Tensor,
    pre_rows_ptr: cute.Pointer,
    warp_idx: cutlass.Int32,
    lane_idx: cutlass.Int32,
    cta_rows: cutlass.Constexpr[int],
    num_a_warps: cutlass.Constexpr[int],
    warp_begin: cutlass.Constexpr[int],
) -> tuple[cute.Tensor, cute.Tensor]:
    """Read this lane's ``J`` pre-staged row indices from SMEM into registers
    before releasing ``sched_pipeline``."""
    R = 4 * num_a_warps
    J = (cta_rows + R - 1) // R
    t = (warp_idx - cutlass.Int32(warp_begin)) * cutlass.Int32(32) + lane_idx
    q = t % cutlass.Int32(8)
    r0 = t // cutlass.Int32(8)
    x_base = cast("Any", x.iterator).toint()
    ld_bytes = cutlass.Int64(cast("Any", x.layout).stride[0]) * cutlass.Int64(2)
    rows_smem = cute.make_tensor(pre_rows_ptr, cute.make_layout((cta_rows,)))
    rowaddr = cute.make_rmem_tensor((J,), cutlass.Int64)
    nbytes = cute.make_rmem_tensor((J,), cutlass.Int32)
    for j in cutlass.range_constexpr(J):
        r = r0 + cutlass.Int32(R * j)
        if cutlass.const_expr(cta_rows % R == 0) or r < cutlass.Int32(cta_rows):
            r32 = rows_smem[r]
            ok = r32 >= cutlass.Int32(0)
            safe_r = r32 if ok else cutlass.Int32(0)
            rowaddr[j] = (
                x_base
                + cutlass.Int64(safe_r) * ld_bytes
                + cutlass.Int64(q * cutlass.Int32(16))
            )
            nbytes[j] = cutlass.Int32(16) if ok else cutlass.Int32(0)
        else:
            rowaddr[j] = x_base + cutlass.Int64(q * cutlass.Int32(16))
            nbytes[j] = cutlass.Int32(0)
    return rowaddr, nbytes


@cute.jit
def cpasync_gather_tile_prestaged(
    smem_ptr: cute.Pointer,
    rowaddr: cute.Tensor,
    nbytes: cute.Tensor,
    ab_pipeline: object,
    issue_state: object,
    commit_state: object,
    pending: cutlass.Int32,
    warp_idx: cutlass.Int32,
    lane_idx: cutlass.Int32,
    k_tiles: cutlass.Constexpr[int],
    cta_rows: cutlass.Constexpr[int],
    bk: cutlass.Constexpr[int],
    num_a_warps: cutlass.Constexpr[int],
    warp_begin: cutlass.Constexpr[int],
    cp_lag: cutlass.Constexpr[int],
    is_two_cta: cutlass.Constexpr[bool],
    decoupled: cutlass.Constexpr[bool],
) -> tuple[object, object, cutlass.Int32]:
    """Run the ``cp.async.cg`` K-loop from rows pre-staged by warp 6."""
    return _cpasync_k_loop(
        smem_ptr,
        rowaddr,
        nbytes,
        ab_pipeline,
        issue_state,
        commit_state,
        pending,
        warp_idx,
        lane_idx,
        k_tiles,
        cta_rows,
        bk,
        num_a_warps,
        warp_begin,
        cp_lag,
        is_two_cta,
        decoupled,
    )


@cute.jit
def cpasync_drain_tail(
    ab_pipeline: object,
    commit_state: object,
    pending: cutlass.Int32,
    lane_idx: cutlass.Int32,
    is_two_cta: cutlass.Constexpr[bool],
) -> None:
    """Drain the trailing ``pending`` (<= ``cp_lag``) ``cp.async`` groups once
    after the persistent work-tile loop exits."""
    ab_pipe = cast("Any", ab_pipeline)
    com = cast("Any", commit_state)
    cp_async_wait(0)
    if not cutlass.const_expr(is_two_cta):
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_warp()
    for _ in cutlass.range(0, pending, 1, unroll=1):
        if lane_idx == cutlass.Int32(0):
            arrive_merged_ab_full(ab_pipe, com.index, is_two_cta)
        com.advance()


@cute.jit
def cpasync_drain_tail_decoupled(
    a_pipeline: object,
    commit_state: object,
    issue_state: object,
    pending: cutlass.Int32,
    lane_idx: cutlass.Int32,
) -> None:
    """Drain trailing ``cp.async`` groups into a decoupled ``PipelineAsyncUmma``
    and wait for the consumer to release all in-flight stages."""
    a_pipe = cast("Any", a_pipeline)
    com = cast("Any", commit_state)
    iss = cast("Any", issue_state)
    cp_async_wait(0)
    cute.arch.sync_warp()
    for _ in cutlass.range(0, pending, 1, unroll=1):
        if lane_idx == cutlass.Int32(0):
            arrive_merged_ab_full(a_pipe, com.index, True)
        com.advance()
    a_pipe.producer_tail(iss)


@cute.jit
def gather4_load_tile_rows(
    idx: cute.Tensor,
    keep_tensor: cute.Tensor,
    lane_idx: cutlass.Int32,
    tile_row_base: cutlass.Int32,
    tile_local_base: cutlass.Int32,
    problem_m: cutlass.Int32,
    x_rows: cutlass.Int32,
    cta_rows: cutlass.Constexpr[int],
    index_div: cutlass.Constexpr[int],
    has_keep: cutlass.Constexpr[bool],
    keep_bound: cutlass.Constexpr[int],
) -> tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32]:
    """Load the calling warp-5 lane's 4 row indices for ``tile::gather4``
    plus ``valid_groups = ceil(valid_rows / 4)`` so decode tiles only issue
    TMA gather4 loads for 4-row groups that contain at least one valid row."""
    rows = cute.make_rmem_tensor((4,), cutlass.Int32)
    for j in cutlass.range_constexpr(4):
        rows[j] = x_rows
    valid_rows = min(
        max(problem_m - tile_local_base, cutlass.Int32(0)),
        cutlass.Int32(cta_rows),
    )
    valid_groups = (valid_rows + cutlass.Int32(3)) // cutlass.Int32(4)
    if lane_idx < valid_groups:
        base = lane_idx * cutlass.Int32(4)
        for j in cutlass.range_constexpr(4):
            v, ok = load_gathered_row(
                idx,
                keep_tensor,
                tile_row_base + base + cutlass.Int32(j),
                tile_local_base + base + cutlass.Int32(j),
                problem_m,
                x_rows,
                index_div,
                has_keep,
                keep_bound,
            )
            rows[j] = v if ok else x_rows
    return rows[0], rows[1], rows[2], rows[3], valid_groups


@cute.jit
def gather4_issue_k_stage(
    smem_ptr: cute.Pointer,
    desc: cutlass.Int64,
    mbar_ptr: cute.Pointer,
    lane_idx: cutlass.Int32,
    stage_index: cutlass.Int32,
    k_tile: cutlass.Int32,
    r0: cutlass.Int32,
    r1: cutlass.Int32,
    r2: cutlass.Int32,
    r3: cutlass.Int32,
    valid_groups: cutlass.Int32,
    cta_rows: cutlass.Constexpr[int],
    bk: cutlass.Constexpr[int],
) -> None:
    """Issue one K stage of sparse 1-CTA ``tile::gather4`` loads across
    ``valid_groups`` active warp-5 lanes with dynamic ``mbarrier_expect_tx``."""
    CH = bk // _GATHER_COLS
    chunk_bytes = cta_rows * 128
    stage_bytes = CH * chunk_bytes
    g4_bytes = valid_groups * cutlass.Int32(CH * 512)
    if lane_idx == cutlass.Int32(0) and g4_bytes > cutlass.Int32(0):
        cute.arch.mbarrier_expect_tx(mbar_ptr, g4_bytes)
    cute.arch.sync_warp()
    if lane_idx < valid_groups:
        dst0 = (
            smem_ptr.toint()
            + stage_index * cutlass.Int32(stage_bytes)
            + lane_idx * cutlass.Int32(512)
        )
        mbar_smem = mbar_ptr.toint()
        col0 = k_tile * cutlass.Int32(bk)
        for c in cutlass.range_constexpr(CH):
            gather4_load(
                dst0 + cutlass.Int32(c * chunk_bytes),
                desc,
                col0 + cutlass.Int32(c * _GATHER_COLS),
                r0,
                r1,
                r2,
                r3,
                mbar_smem,
            )


@cute.jit
def ld_global_vec8_into(
    ptr_i64: cutlass.Int64,
    dst: cute.Tensor,
    elem_dtype: object,
    elem_bits: cutlass.Constexpr[int],
) -> None:
    """Coalesced load of 8 contiguous elements into a pre-allocated ``(8,)`` rmem slice."""
    et = cast("Any", elem_dtype)
    copy_bits = min(128, 8 * elem_bits)
    ptr = cute.make_ptr(
        et, ptr_i64, cute.AddressSpace.gmem, assumed_align=copy_bits // 8
    )
    cp = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), et, num_bits_per_copy=copy_bits
    )
    cute.copy(cp, cute.make_tensor(ptr, cute.make_layout((8,))), dst)


@cute.jit
def ld_global_vec16_into(
    ptr_i64: cutlass.Int64,
    dst: cute.Tensor,
    elem_dtype: object,
    elem_bits: cutlass.Constexpr[int],
) -> None:
    """Coalesced load of 16 contiguous elements (8 interleaved pairs) into ``(16,)`` rmem."""
    et = cast("Any", elem_dtype)
    copy_bits = min(128, 16 * elem_bits)
    ptr = cute.make_ptr(
        et, ptr_i64, cute.AddressSpace.gmem, assumed_align=copy_bits // 8
    )
    cp = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), et, num_bits_per_copy=copy_bits
    )
    cute.copy(cp, cute.make_tensor(ptr, cute.make_layout((16,))), dst)


@cute.jit
def deinterleave_vec16_to_ssa(
    src: cute.Tensor,
    elem_dtype: object,
) -> tuple[object, object]:
    """De-interleave a pre-loaded ``(16,)`` rmem slice into even/odd 8-element TensorSSA."""
    et = cast("Any", elem_dtype)
    r0 = cute.make_rmem_tensor((8,), et)
    r1 = cute.make_rmem_tensor((8,), et)
    for i in cutlass.range_constexpr(8):
        r0[i] = src[2 * i]
        r1[i] = src[2 * i + 1]
    return r0.load(), r1.load()


@cute.jit
def ld_global_vec8_strided_into(
    ptr_i64: cutlass.Int64,
    dst: cute.Tensor,
    stride_elems: cutlass.Constexpr[int],
    elem_dtype: object,
) -> None:
    """Strided load of 8 elements into a pre-allocated ``(8,)`` rmem slice."""
    et = cast("Any", elem_dtype)
    ptr = cute.make_ptr(et, ptr_i64, cute.AddressSpace.gmem)
    g = cute.make_tensor(ptr, cute.make_layout((8,), stride=(stride_elems,)))
    for i in cutlass.range_constexpr(8):
        dst[i] = g[i]


@cute.jit
def ld_global_scalar(
    tensor: cute.Tensor,
    idx: cutlass.Int32,
) -> object:
    """Load one scalar element from a 1-D global tensor."""
    stride = cutlass.Int64(cast("Any", tensor.layout).stride[0])
    return cast("Any", tensor.iterator + cutlass.Int64(idx) * stride).load()


@cute.jit
def st_shared_rmem_vec8_16b(
    dst_smem_i32: cutlass.Int32,
    src_rmem: cute.Tensor,
    elem_dtype: object,
) -> None:
    """Store an ``(8,)`` 16-bit rmem vector (16 bytes) to SW128 shared memory."""
    et = cast("Any", elem_dtype)
    s_ptr = cute.make_ptr(et, dst_smem_i32, cute.AddressSpace.smem, assumed_align=16)
    cp = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), et, num_bits_per_copy=128)
    cute.copy(cp, src_rmem, cute.make_tensor(s_ptr, cute.make_layout((8,))))


@cute.jit
def st_shared_vec8_16b(
    dst_smem_i32: cutlass.Int32,
    val_ssa: cute.TensorSSA,
    elem_dtype: object,
) -> None:
    """Store an 8-element 16-bit ``TensorSSA`` (16 bytes) to SW128 shared memory."""
    et = cast("Any", elem_dtype)
    r = cute.make_rmem_tensor((8,), et)
    r.store(val_ssa.to(et))
    st_shared_rmem_vec8_16b(dst_smem_i32, r, et)
