"""CTA-local prefix sums of a contiguous row with modular int32 addition."""

from __future__ import annotations

from typing import cast

import cutlass
import cutlass.cute as cute
import cutlass.utils


def _matrix_strides(tensor: cute.Tensor) -> tuple[int | cutlass.Int64, ...]:
    # The launcher builds a flat mode per dimension for these 1-D/2-D tensors.
    return cast(
        "tuple[int | cutlass.Int64, ...]", cast("cute.Layout", tensor.layout).stride
    )


def _packet_layout(tensor: cute.Tensor, packet: int) -> bool:
    # Inspect the actual launch schema. A dynamic or unaligned layout can
    # always use the scalar path, including when the traced input was aligned.
    strides = _matrix_strides(tensor)
    if not cute.is_static(strides):
        return False
    fixed = cast("tuple[int, ...]", strides)
    return (
        cast("cute.Pointer", tensor.iterator).alignment >= 4 * packet
        and fixed[-1] == 1
        and (len(fixed) == 1 or fixed[0] % packet == 0)
    )


def _require_extent(tensor: cute.Tensor, rank: int, rows: int, width: int) -> None:
    # The closed host prefix derives these extents from keyed inputs. A
    # caller invoking an already-compiled wrapper with incompatible tensors
    # must not launch a grid or scan axis specialized for another shape.
    shape = (width,) if rank == 1 else (rows, width)
    if not cute.is_static(tensor.shape) or tensor.shape != shape:
        raise ValueError("blocked prefix launch does not match its bound tensor shape")


@cute.jit
def blocked_prefix(
    source: cute.Tensor,
    destination: cute.Tensor,
    row: cutlass.Int32,
    rank: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    width: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    requested_packet: cutlass.Constexpr,
    exclusive: cutlass.Constexpr,
) -> None:
    # Each lane owns adjacent packets. Pad only its last run and keep the
    # zero-filled lanes participating in both warp scans and CTA barriers.
    _require_extent(source, rank, rows, width)
    _require_extent(destination, rank, rows, width)
    packet = 1
    if cutlass.const_expr(
        requested_packet > 1
        and _packet_layout(source, requested_packet)
        and _packet_layout(destination, requested_packet)
    ):
        packet = requested_packet
    src_ptr = cast("cute.Pointer", source.iterator)
    dst_ptr = cast("cute.Pointer", destination.iterator)
    src_strides = _matrix_strides(source)
    dst_strides = _matrix_strides(destination)
    if cutlass.const_expr(cute.rank(source) == 2):
        src_ptr = src_ptr + cute.assume(
            cutlass.Int64(row) * src_strides[0], divby=packet
        )
        dst_ptr = dst_ptr + cute.assume(
            cutlass.Int64(row) * dst_strides[0], divby=packet
        )
    src_stride = src_strides[-1]
    dst_stride = dst_strides[-1]
    warps = threads // 32
    packets = (width + threads * packet - 1) // (threads * packet)
    items = packets * packet
    tid = cute.arch.thread_idx()[0]
    lane, warp = tid % 32, tid // 32
    scratch = cutlass.utils.SmemAllocator()
    totals = scratch.allocate_tensor(
        cutlass.Int32, cute.make_layout((warps,)), byte_alignment=16
    )
    prefixes = cute.make_rmem_tensor(cute.make_layout((items,)), cutlass.Int32)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=32 * packet
    )
    total = cutlass.Int32(0)
    for p in cutlass.range_constexpr(packets):
        base = tid * items + p * packet
        values = cute.make_rmem_tensor(cute.make_layout((packet,)), cutlass.Int32)
        values.fill(cutlass.Int32(0))
        if base + packet <= width:
            src = cute.make_tensor(
                src_ptr + cute.assume(cutlass.Int64(base) * src_stride, divby=packet),
                cute.make_layout((packet,)),
            )
            cute.copy(atom, src, values)
        elif cutlass.const_expr(width % packet != 0):
            for j in cutlass.range_constexpr(packet):
                if base + j < width:
                    values[j] = (src_ptr + cutlass.Int64(base + j) * src_stride).load()
        for j in cutlass.range_constexpr(packet):
            if cutlass.const_expr(exclusive):
                prefixes[p * packet + j] = total
            total = total + values[j]
            if cutlass.const_expr(not exclusive):
                prefixes[p * packet + j] = total

    inclusive = total
    for counter in cutlass.range_constexpr(5):
        offset = 1 << counter
        peer = cute.arch.shuffle_sync_up(inclusive, offset)
        if lane >= offset:
            inclusive = inclusive + peer
    if lane == 31:
        totals[warp] = inclusive
    cute.arch.sync_threads()
    if warp == 0:
        value = cutlass.Int32(0)
        if lane < warps:
            value = totals[lane]
        carry = value
        for counter in cutlass.range_constexpr((threads // 32).bit_length() - 1):
            offset = 1 << counter
            peer = cute.arch.shuffle_sync_up(carry, offset)
            if lane >= offset:
                carry = carry + peer
        if lane < warps:
            totals[lane] = carry - value
    cute.arch.sync_threads()

    before = totals[warp] + (inclusive - total)
    for p in cutlass.range_constexpr(packets):
        base = tid * items + p * packet
        values = cute.make_rmem_tensor(cute.make_layout((packet,)), cutlass.Int32)
        for j in cutlass.range_constexpr(packet):
            values[j] = before + prefixes[p * packet + j]
        if base + packet <= width:
            dst = cute.make_tensor(
                dst_ptr + cute.assume(cutlass.Int64(base) * dst_stride, divby=packet),
                cute.make_layout((packet,)),
            )
            cute.copy(atom, values, dst)
        elif cutlass.const_expr(width % packet != 0):
            for j in cutlass.range_constexpr(packet):
                if base + j < width:
                    (dst_ptr + cutlass.Int64(base + j) * dst_stride).store(values[j])
