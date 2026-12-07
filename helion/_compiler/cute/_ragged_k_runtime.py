"""Device operations for partial rows and wrapped flat indices in a ragged-K operand."""

from __future__ import annotations

from typing import cast

import cutlass
import cutlass.cute as cute
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout


@cute.jit
def epilogue_coordinates(
    thr_mma: cute.ThrMma,
    t2r: cute.ThrCopy,
    r2s: cute.TiledCopy,
    shape: cutlass.Constexpr,
    epi_tile: cute.Tile,
    subtile: cutlass.Int32,
) -> cute.Tensor:
    identity = cute.make_identity_tensor(shape)
    tile = transform_partitioned_tensor_layout(thr_mma.partition_C(identity))
    registers = r2s.retile(t2r.partition_D(cute.flat_divide(tile, epi_tile)))
    grouped = cute.group_modes(registers, 3, cute.rank(registers))
    return grouped[None, None, None, subtile]


@cute.jit
def _row_values(
    coordinates: cute.Tensor,
    i: cutlass.Constexpr,
    matrix: cute.Tensor,
    buffer: cute.Tensor,
    origin: cutlass.Int64,
    pitch: cutlass.Constexpr,
    elements: cutlass.Constexpr,
    matrix_rows: cutlass.Constexpr,
    left: cutlass.Constexpr,
    m_start: cutlass.Int32,
    n_start: cutlass.Int32,
    row: cutlass.Int32,
) -> tuple[cutlass.Float32, cutlass.Float32]:
    n, m = cast("tuple[cutlass.Int32, cutlass.Int32]", coordinates[i])
    if cutlass.const_expr(left):
        feature, column = m_start + m, n_start + n
    else:
        feature, column = n_start + n, m_start + m
    address = origin + cutlass.Int64(row) * pitch + cutlass.Int64(feature)
    buffered = cutlass.Float32(0)
    other = cutlass.Float32(0)
    if address >= 0 and address < elements:
        buffered = cutlass.Float32((buffer.iterator + address).load())
    if row >= 0 and row < matrix_rows:
        other = cutlass.Float32(cast("cutlass.Numeric", matrix[row, column]))
    return buffered, other


@cute.jit
def accumulate_edges(
    acc: cute.Tensor,
    coordinates: cute.Tensor,
    matrix: cute.Tensor,
    buffer: cute.Tensor,
    origin: cutlass.Int64,
    pitch: cutlass.Constexpr,
    elements: cutlass.Constexpr,
    matrix_rows: cutlass.Constexpr,
    left: cutlass.Constexpr,
    m_start: cutlass.Int32,
    n_start: cutlass.Int32,
    start: cutlass.Int32,
    count: cutlass.Int32,
    head: cutlass.Int32,
    tail: cutlass.Int32,
) -> None:
    """Add the edge products in FP32 before the output conversion.

    An MMA that already accumulated 0 * infinity, or overflowed before
    cancellation with the edge product, cannot be corrected by an add.
    Recompute a lane with a nonfinite result in source row order. A NaN
    from a whole row can therefore cost a scalar pass over the entire group.
    """
    redo = cutlass.Boolean(False)
    for side in cutlass.range(2, unroll=1):
        offset = head if side == 0 else tail
        if offset >= 0:
            for i in cutlass.range_constexpr(cute.size(acc)):
                buffered, other = _row_values(
                    coordinates,
                    i,
                    matrix,
                    buffer,
                    origin,
                    pitch,
                    elements,
                    matrix_rows,
                    left,
                    m_start,
                    n_start,
                    start + offset,
                )
                corrected = cutlass.Float32(
                    cast("cutlass.Numeric", acc[i]) + buffered * other
                )
                acc[i] = corrected
                absolute = corrected.bitcast(cutlass.Uint32) & cutlass.Uint32(
                    0x7FFFFFFF
                )
                redo = redo | (absolute >= cutlass.Uint32(0x7F800000))
    if redo:
        acc.fill(cutlass.Float32(0))
        for k in cutlass.range(count, unroll=1):
            for i in cutlass.range_constexpr(cute.size(acc)):
                buffered, other = _row_values(
                    coordinates,
                    i,
                    matrix,
                    buffer,
                    origin,
                    pitch,
                    elements,
                    matrix_rows,
                    left,
                    m_start,
                    n_start,
                    start + k,
                )
                acc[i] = acc[i] + buffered * other


@cute.jit
def wrapped_fragment(
    destination: cute.Tensor,
    matrix: cute.Tensor,
    buffer: cute.Tensor,
    offsets: cute.Tensor,
    group: cutlass.Int32,
    origin: cutlass.Int64,
    m: cutlass.Int32,
    n: cutlass.Int32,
    pitch: cutlass.Constexpr,
    elements: cutlass.Constexpr,
    matrix_rows: cutlass.Constexpr,
    left: cutlass.Constexpr,
    divisor: cutlass.Constexpr,
    inverse: cutlass.Constexpr,
    tile_k: cutlass.Constexpr,
) -> None:
    """Contract rows whose flat indices may wrap into the buffer.

    For long groups each output element can visit all resident matrix rows
    and up to ceil(elements / divisor) buffer positions.
    """
    begin = cast("cutlass.Integer", offsets[cutlass.Int64(group)])
    end = cast("cutlass.Integer", offsets[cutlass.Int64(group) + 1])
    start = cutlass.Int32(begin)
    wide_count = cutlass.Int64(max(end - begin, 0))
    low_count = cutlass.Int64(max(cutlass.Int32(wide_count), 0))
    # The loop bound narrows to Int32 but its final tile compares lane
    # indices with the original count. A positive wide count can thus
    # activate the remainder of the last tile, up to 2**31 rows in all.
    count = min(wide_count, ((low_count + tile_k - 1) // tile_k) * tile_k)
    acc = cute.make_rmem_tensor(destination.shape, cutlass.Float32)
    acc.fill(cutlass.Float32(0))
    # With a short group, evaluate the original indices directly, including
    # the Int32 multiplication and addition. A long group can contain up
    # to 2**31-1 rows while the operands hold only a handful.
    direct = count <= (elements + divisor - 1) // divisor
    lo = cutlass.Int32(0) if direct else max(start, cutlass.Int32(0))
    hi = (
        cutlass.Int32(count)
        if direct
        else cutlass.Int32(max(min(cutlass.Int64(start) + count, matrix_rows), 0))
    )
    for k in cutlass.range(lo, hi, 1, unroll=1):
        row = cutlass.Int32(start + cutlass.Int32(k)) if direct else cutlass.Int32(k)
        for i in cutlass.range_constexpr(cute.size(acc)):
            if cutlass.const_expr(left):
                feature, column = m, n + i
            else:
                feature, column = n + i, m
            address = cutlass.Int32(origin) + row * cutlass.Int32(pitch) + feature
            buffered = cutlass.Float32(0)
            other = cutlass.Float32(0)
            if address >= 0 and address < elements:
                buffered = (buffer.iterator + address).load().to(cutlass.Float32)
            if row >= 0 and row < matrix_rows:
                other = cast("cutlass.Numeric", matrix[row, column]).to(cutlass.Float32)
            acc[i] = acc[i] + buffered * other

    if not direct:
        # The loop above covered every matrix row in the group. For a
        # missing matrix row, only 0 * NaN/Inf can affect its column.
        # Solve base + k*pitch == element (mod 2**32) for each possible
        # buffer element. The solutions are k0 + j*period. The matrix
        # holds fewer than one period of rows (matrix_rows*pitch < 2**31).
        period = cutlass.const_expr((1 << 32) // divisor)
        for i in cutlass.range_constexpr(cute.size(acc)):
            if cutlass.const_expr(left):
                feature = cutlass.Int32(m)
            else:
                feature = cutlass.Int32(n + i)
            base = cutlass.Int32(origin) + start * cutlass.Int32(pitch) + feature
            residue = cutlass.Int64(base & (divisor - 1))
            invalid = cutlass.Boolean(False)
            candidates = cutlass.Int32(
                (cutlass.Int64(elements + divisor - 1) - residue) // divisor
            )
            for j in cutlass.range(candidates, unroll=1):
                at = residue + cutlass.Int64(j) * divisor
                k0 = (((at - cutlass.Int64(base)) // divisor) * inverse) & (period - 1)
                if k0 < count:
                    row = cutlass.Int32(cutlass.Int64(start) + k0)
                    if row < 0 or row >= matrix_rows or k0 + period < count:
                        value = (buffer.iterator + at).load().to(cutlass.Float32)
                        bits = value.bitcast(cutlass.Uint32) & cutlass.Uint32(
                            0x7FFFFFFF
                        )
                        invalid = invalid | (bits >= cutlass.Uint32(0x7F800000))
            if invalid:
                acc[i] = cutlass.Float32(float("nan"))
    result = cute.make_rmem_tensor(destination.shape, destination.element_type)
    result.store(acc.load().to(destination.element_type))
    cute.autovec_copy(result, destination)
