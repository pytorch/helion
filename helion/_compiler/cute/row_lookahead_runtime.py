"""Device helpers of ``cute_row_lookahead_stages`` (``row_lookahead``).

A thread's own 16-byte slots of the lookahead buffer: the ``copy_slot_16b*``
helpers issue the ``cp.async.cg`` copy of one packet into a slot (plain, or
under the fixed L2 evict-first / evict-last policy descriptor, which is
validated for SM103 with CUDA 13 only: ``row_lookahead`` emits those two
where ``cutedsl_compat.fixed_l2_evict_last_store_policy_supported`` holds and
declares the hinted ``cp.async`` SASS check), and ``load_slot_16b`` reads a
slot back as the vector type of the packet load it replaces.  The PTX rows
are ``device/ptx.py``'s; each carries side effects, so the compiler keeps a
slot's read ahead of the next copy into it, in program order.
"""

from __future__ import annotations

import cutlass
from cutlass._mlir.dialects import vector
from cutlass.cutlass_dsl import dsl_user_op

from ._mlir_compat import ir
from .cache_hint_forms import L2_EVICT_FIRST_POLICY
from .device.ptx import cp_async_16
from .device.ptx import cp_async_16_l2
from .device.ptx import lds_v4_b32
from .l2_policy import _L2_EVICT_LAST_POLICY


@dsl_user_op
def copy_slot_16b(
    slot: object, pointer: object, *, loc: object = None, ip: object = None
) -> None:
    """``cp.async.cg`` of the 16 bytes at global ``pointer`` into the shared
    address ``slot``."""
    cp_async_16(slot, pointer.toint(loc=loc, ip=ip), loc=loc, ip=ip)  # pyrefly: ignore[missing-attribute]


@dsl_user_op
def copy_slot_16b_evict_first(
    slot: object, pointer: object, *, loc: object = None, ip: object = None
) -> None:
    """``copy_slot_16b`` under the fixed L2 evict-first policy descriptor."""
    cp_async_16_l2(
        slot,
        pointer.toint(loc=loc, ip=ip),  # pyrefly: ignore[missing-attribute]
        cutlass.Int64(L2_EVICT_FIRST_POLICY),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def copy_slot_16b_evict_last(
    slot: object, pointer: object, *, loc: object = None, ip: object = None
) -> None:
    """``copy_slot_16b`` under the fixed L2 evict-last policy descriptor."""
    cp_async_16_l2(
        slot,
        pointer.toint(loc=loc, ip=ip),  # pyrefly: ignore[missing-attribute]
        cutlass.Int64(_L2_EVICT_LAST_POLICY),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_slot_16b(
    slot: object,
    vector_type: ir.VectorType,
    *,
    loc: object = None,
    ip: object = None,
) -> ir.Value:
    """The 16 bytes at the shared address ``slot`` (one ``ld.shared.v4.b32``),
    reinterpreted as ``vector_type``."""
    words = lds_v4_b32(slot, loc=loc, ip=ip)
    assert isinstance(words, tuple)
    packed_type = ir.VectorType.get([4], cutlass.Uint32.mlir_type)
    packed = vector.from_elements(
        packed_type,
        [word.ir_value(loc=loc, ip=ip) for word in words],
        loc=loc,
        ip=ip,
    )
    if str(vector_type) == str(packed_type):
        return packed
    return vector.bitcast(vector_type, packed, loc=loc, ip=ip)
