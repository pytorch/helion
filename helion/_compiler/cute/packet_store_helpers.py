"""Cache-policy forms of the byte packet flushes (``cute_store_policy``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
from cutlass._mlir.dialects import vector

from ._mlir_compat import ir
from .l2_policy import store_u32x4_l2_evict_last
from .l2_policy import store_u32x4_streaming
from .vec_utils import _store_fp8_vec
from .vec_utils import store_u8_vec
from .vec_utils import store_u64_vec

if TYPE_CHECKING:
    from collections.abc import Callable


def _store_v16b_as_words(
    ptr: object, packed: object, store_words: Callable[[object, list[object]], None]
) -> None:
    """Store an already packed 16-byte integer packet through ``store_words``.

    ``lower_packet_store_policy`` selects these helpers only for full 16-byte
    packets (and, for the L2 hint, on the validated target); bitcasting the
    carrier keeps every bit.
    """
    (raw,) = cutlass.extract_mlir_values(packed)
    packet_type = ir.VectorType(raw.type)
    assert packet_type.shape[0] * packet_type.element_type.width == 128
    words = vector.bitcast(ir.VectorType.get([4], cutlass.Uint32.mlir_type), raw)
    store_words(
        ptr,
        [cutlass.Uint32(vector.extract(words, [], [index])) for index in range(4)],
    )


def store_v16b_l2_evict_last(ptr: object, packed: object) -> None:
    _store_v16b_as_words(ptr, packed, store_u32x4_l2_evict_last)


def store_v16b_streaming(ptr: object, packed: object) -> None:
    _store_v16b_as_words(ptr, packed, store_u32x4_streaming)


def store_fp8e4m3fn_vec_l2_evict_last(ptr: object, values: list) -> None:
    _store_fp8_vec(
        ptr, values, cutlass.Float8E4M3FN, packet_store=store_v16b_l2_evict_last
    )


def store_fp8e5m2_vec_l2_evict_last(ptr: object, values: list) -> None:
    _store_fp8_vec(
        ptr, values, cutlass.Float8E5M2, packet_store=store_v16b_l2_evict_last
    )


def store_fp8e4m3fn_vec_streaming(ptr: object, values: list) -> None:
    _store_fp8_vec(ptr, values, cutlass.Float8E4M3FN, packet_store=store_v16b_streaming)


def store_fp8e5m2_vec_streaming(ptr: object, values: list) -> None:
    _store_fp8_vec(ptr, values, cutlass.Float8E5M2, packet_store=store_v16b_streaming)


def store_u8_vec_l2_evict_last(ptr: object, values: list) -> None:
    store_u8_vec(ptr, values, packet_store=store_v16b_l2_evict_last)


def store_u8_vec_streaming(ptr: object, values: list) -> None:
    store_u8_vec(ptr, values, packet_store=store_v16b_streaming)


def store_u64_vec_l2_evict_last(ptr: object, values: list) -> None:
    store_u64_vec(ptr, values, packet_store=store_v16b_l2_evict_last)


def store_u64_vec_streaming(ptr: object, values: list) -> None:
    store_u64_vec(ptr, values, packet_store=store_v16b_streaming)
