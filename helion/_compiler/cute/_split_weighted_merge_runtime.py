"""Four-warp split-sharded weighted reduction for a complete output tile."""

from __future__ import annotations

from typing import cast

import cutlass
import cutlass.cute as cute

from ._warp_mma_runtime import ldg_v4_f32
from .reduce_helpers import _cute_nan_max
from .reduce_helpers import _warp_reduce_max
from .reduce_helpers import _warp_reduce_sum
from .split_merge_layout import merge_scratch_bytes


@cute.jit
def parallel_split_weighted_merge(
    lse: cute.Tensor,
    values: cute.Tensor,
    output: cute.Tensor,
    row_base: cute.Numeric,
    col_base: cute.Numeric,
    live_raw: cute.Numeric,
    rows: cutlass.Constexpr,
    columns: cutlass.Constexpr,
    capacity: cutlass.Constexpr,
    fast_math: cutlass.Constexpr = False,
) -> None:
    x, y, z = cute.arch.thread_idx()
    dx, dy, _ = cute.arch.block_dim()
    tid = cutlass.Int32(x + dx * (y + dy * z))
    warp, lane = tid // 32, tid % 32
    live = cutlass.min(cutlass.max(cutlass.Int32(live_raw), 0), capacity)
    packets = columns // 4
    lanes = rows * packets
    shards = 128 // lanes
    score_tiles = (capacity + 31) // 32
    pitch = score_tiles * 32
    area = rows * columns
    arena = cutlass.utils.SmemAllocator().allocate(
        merge_scratch_bytes(rows, columns, capacity), 16
    )
    weights = cute.recast_ptr(arena, dtype=cutlass.Float32)
    denominator = weights + rows * pitch
    partials = denominator + rows

    # A warp per row produces its scores once for all column packets.
    if warp < rows:
        rid = cutlass.Int64(row_base) + warp
        scores = cute.make_rmem_tensor((score_tiles,), cutlass.Float32)
        top = cutlass.Float32(float("-inf"))
        for tile in cutlass.range_constexpr(score_tiles):
            split = tile * 32 + lane
            score = cutlass.Float32(float("-inf"))
            if split < live:
                score = cutlass.Float32(lse[cutlass.Int64(split), rid])
            scores[tile] = score
            top = _cute_nan_max(top, score)
        top = _warp_reduce_max(top, threads_in_group=32)
        if top == cutlass.Float32(float("-inf")):
            top = cutlass.Float32(0)
        den = cutlass.Float32(0)
        for tile in cutlass.range_constexpr(score_tiles):
            split = tile * 32 + lane
            weight = cutlass.Float32(0)
            if split < live:
                weight = cute.math.exp2(scores[tile] - top, fastmath=fast_math)
            (weights + warp * pitch + split).store(weight)
            den += weight
        den = _warp_reduce_sum(den, threads_in_group=32)
        if lane == 0:
            (denominator + warp).store(den)
    cute.arch.sync_threads()

    row = lane // packets % rows
    packet = lane % packets
    shard = tid // lanes
    layout = cast("cute.Layout", values.layout)
    strides = cast("tuple[cute.Numeric, cute.Numeric, cute.Numeric]", layout.stride)
    base = (
        values.iterator
        + (cutlass.Int64(row_base) + row) * cutlass.Int64(strides[1])
        + cutlass.Int64(col_base)
        + 4 * packet
    )
    sums = cute.make_rmem_tensor((4,), cutlass.Float32)
    sums.fill(cutlass.Float32(0))
    for tile in cutlass.range_constexpr((capacity + shards - 1) // shards):
        split = tile * shards + shard
        if split < live:
            data = ldg_v4_f32(
                (base + cutlass.Int64(split) * cutlass.Int64(strides[0])).toint()
            )
            weight = (weights + row * pitch + split).load()
            for j in cutlass.range_constexpr(4):
                sums[j] = sums[j] + weight * data[j]
    for j in cutlass.range_constexpr(4):
        acc = sums[j]
        for level in cutlass.range_constexpr((32 // lanes).bit_length() - 1):
            acc += cute.arch.shuffle_sync_bfly(acc, lanes << level)
        if lane < lanes:
            (partials + warp * area + row * columns + packet * 4 + j).store(acc)
    cute.arch.sync_threads()
    if tid < area:
        p = partials + tid
        total = (p.load() + (p + area).load()) + (
            (p + 2 * area).load() + (p + 3 * area).load()
        )
        den = (denominator + tid // columns).load()
        if cutlass.const_expr(fast_math):
            quotient = cute.math.div(total, den, approx=True, ftz=True)
        else:
            quotient = total / den
        output[
            cutlass.Int64(row_base) + tid // columns,
            cutlass.Int64(col_base) + tid % columns,
        ] = cutlass.BFloat16(quotient)
    # A persistent CTA can immediately reuse the arena for its next tile.
    cute.arch.sync_threads()
