# pyrefly: ignore-errors
"""Load the lanes of a fragment that starts off a packet boundary, under
``cute_realign_packet_loads``.

A vector lane loop loads its fragment as one packet only where the fragment
starts on the packet's boundary (``affine_vector_io``).  A tensor whose rows
are no multiple of the packet apart (``[N, C, 3025]`` bf16: a row starts at
any of eight offsets from a sixteen-byte boundary) fails that for most rows
and loads them one element at a time.  ``realigned_packet_load`` reads the
two aligned packets that cover such a fragment and shifts its lanes into
place on 64-bit words: two wide loads and a funnel shift for the lanes of
one packet.

Only bytes between the tensor's first and last element are read, all of them
the storage's: in a view with gaps between its rows (``buf[:, :1021]``)
some are bytes of the gaps, whose values are dropped.  The first packet
starts at the packet boundary at or below the fragment, which is at or past
the tensor's first element because the tensor's base is on a boundary.  The
second packet is needed for the fragment's last ``shift`` lanes; a fragment
on the boundary needs none of it and reads the first packet again, so the
load never starts past the fragment.  The caller proves that a second packet
which is read ends at or before the tensor's last element
(``affine_vector_io.static_tensor_extent``), for a tensor that launches
with the sizes and strides of the trace: the caller takes the helper only
in a kernel whose tensors every launch has with the traced layout
(``promote_output_axis.launches_traced_tensors``).

Called during ``@cute.kernel`` tracing (plain Python building MLIR), like
``vec_utils``.
"""

from __future__ import annotations

import cutlass
from cutlass._mlir import ir
import cutlass.cute as cute

from .affine_vector_io import REALIGNED_PACKET_BYTES

__all__ = ["realigned_packet_load"]


def _packet_words(pointer: object, words: int) -> list[cutlass.Uint64]:
    if words == 2:
        packet = cute.arch.load(
            pointer, ir.VectorType.get([2], cutlass.Uint64.mlir_type)
        )
        return [cutlass.Uint64(packet[0]), cutlass.Uint64(packet[1])]
    packet = cute.arch.load(pointer, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
    return [
        cutlass.Uint64(packet[0]) | (cutlass.Uint64(packet[1]) << cutlass.Uint64(32))
    ]


def realigned_packet_load(
    ptr: object, shift: object, lanes: int, carrier: type[cutlass.Numeric]
) -> list[cutlass.Numeric]:
    """The ``lanes`` elements at ``ptr`` as ``carrier`` values, bit for bit.

    ``shift`` is the distance of ``ptr`` from the packet boundary below it,
    in elements (``0 <= shift < lanes``); ``lanes`` elements of ``carrier``
    are a packet of 8 or 16 bytes."""
    bits = carrier.width
    words = lanes * bits // 64
    assert lanes * bits // 8 in REALIGNED_PACKET_BYTES, (lanes, carrier)
    shift = cutlass.Int32(shift)
    aligned = ptr - shift
    step = cutlass.select_(shift != 0, cutlass.Int32(lanes), cutlass.Int32(0))
    loaded = [*_packet_words(aligned, words), *_packet_words(aligned + step, words)]
    distance = cutlass.Uint64(shift) * cutlass.Uint64(bits)
    if words == 2:
        upper = shift >= lanes // 2
        loaded = [
            cutlass.select_(upper, loaded[index + 1], loaded[index])
            for index in range(3)
        ]
        distance = distance & cutlass.Uint64(63)
    # ``(word << 1) << (63 - distance)`` is ``word << (64 - distance)`` and
    # zero for a distance of zero, where a shift by 64 is undefined.
    realigned = [
        (loaded[index] >> distance)
        | ((loaded[index + 1] << cutlass.Uint64(1)) << (cutlass.Uint64(63) - distance))
        for index in range(words)
    ]
    return [
        carrier(realigned[lane * bits // 64] >> cutlass.Uint64(lane * bits % 64))
        for lane in range(lanes)
    ]
