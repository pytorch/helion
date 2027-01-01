# pyrefly: ignore-errors
"""Atomics for the CuTe backend that the DSL or ptxas gets wrong.

NVVM/PTX has no native ``atom.max``/``atom.min`` for floating-point types
(only integer types support these). The CUTLASS DSL's ``cute.arch.atomic_max``
/ ``cute.arch.atomic_min`` therefore lower a float operand to an invalid
``nvvm.atomicrmw (f32, max)`` combination, which aborts the process with
``LLVM ERROR: Invalid AtomicType and Op combination for nvvm.atomicrmw``.

The standard workaround (used by CUDA's ``atomicMax(float*)`` emulation and by
CUTLASS's own :func:`cute.arch.atomic_fmax`) reinterprets the float bit pattern
as an integer and dispatches to the *integer* atomics, which are natively
supported:

  * For a non-negative ``val`` (sign bit clear) the IEEE-754 bit pattern is
    monotonic when read as a signed ``i32``, so a signed integer atomic
    reproduces the float comparison.
  * For a negative ``val`` (sign bit set) the ordering inverts, so we flip
    max<->min and operate on the *unsigned* integer representation.

This handles mixed-sign contents of the target cell correctly (the same
property that makes the CUDA idiom correct), and emits only integer atomics
that the CuTe backend already supports.

Only float32 is implemented here; that is what Helion's float atomic
max/min lowering needs for the test suite. A 16-bit float max or min would
need the loop of ``_swap_half`` and is intentionally left unsupported.

The add and the compare-and-swap of a 16-bit element are that loop
(``half_atomics.py`` says why).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
from cutlass import BFloat16
from cutlass import Float16
from cutlass import Float32
from cutlass import Int32
from cutlass import Int64
from cutlass import Uint16
from cutlass import Uint32
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op

if TYPE_CHECKING:
    from cutlass._mlir import ir


@dsl_user_op
def atomic_max_float32(
    ptr: cute.Pointer,
    val: Float32,
    *,
    sem: str = "relaxed",
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    """Atomic float32 max via integer-bitcast dispatch to integer atomics.

    Returns the previous float32 value stored at ``ptr``.
    """
    intval = llvm.bitcast(Int32.mlir_type, val.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

    def neg_body() -> Int32:
        # Negative val: float order inverts, use unsigned min.
        return Int32(
            Uint32(
                cute.arch.atomic_min(ptr, Uint32(intval), sem=sem, loc=loc, ip=ip)
            ).ir_value(loc=loc, ip=ip)
        )

    def nonneg_body() -> Int32:
        # Non-negative val: signed order matches float order, use signed max.
        return cute.arch.atomic_max(ptr, Int32(intval), sem=sem, loc=loc, ip=ip)

    old_intval = cutlass.cutlass_dsl.if_generate(
        Int32(intval) < Int32(0),
        neg_body,
        nonneg_body,
        [],
        [Int32],
        loc=loc,
        ip=ip,
    )
    assert not isinstance(old_intval, list)
    return Float32(
        llvm.bitcast(
            Float32.mlir_type, old_intval.ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


@dsl_user_op
def atomic_min_float32(
    ptr: cute.Pointer,
    val: Float32,
    *,
    sem: str = "relaxed",
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    """Atomic float32 min via integer-bitcast dispatch to integer atomics.

    Returns the previous float32 value stored at ``ptr``.
    """
    intval = llvm.bitcast(Int32.mlir_type, val.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

    def neg_body() -> Int32:
        # Negative val: float order inverts, use unsigned max.
        return Int32(
            Uint32(
                cute.arch.atomic_max(ptr, Uint32(intval), sem=sem, loc=loc, ip=ip)
            ).ir_value(loc=loc, ip=ip)
        )

    def nonneg_body() -> Int32:
        # Non-negative val: signed order matches float order, use signed min.
        return cute.arch.atomic_min(ptr, Int32(intval), sem=sem, loc=loc, ip=ip)

    old_intval = cutlass.cutlass_dsl.if_generate(
        Int32(intval) < Int32(0),
        neg_body,
        nonneg_body,
        [],
        [Int32],
        loc=loc,
        ip=ip,
    )
    assert not isinstance(old_intval, list)
    return Float32(
        llvm.bitcast(
            Float32.mlir_type, old_intval.ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
    )


def _swap_half(
    ptr: ir.Value | cute.Pointer,
    dtype: type,
    step: str,
    operands: list,
    sem: str | None,
    scope: str | None,
) -> object:
    """Swap the 16-bit element at ``ptr`` for the one that ``step`` computes, and return
    the old one.

    The loop is over the 32-bit word around the element. ``step`` computes ``next`` from
    ``seen``, the word, ``$2``, the bits of the element in it, and the ``operands`` at
    the place of the element, ``$3`` and on. The other bits of the word stay as they
    are: what lies there is another element, or not of this tensor at all. The loop ends
    once nobody else has changed the word meanwhile.
    """
    if isinstance(ptr, cute.Pointer):
        ptr = ptr.llvm_ptr
    address = Int64(llvm.ptrtoint(Int64.mlir_type, ptr))
    bit = Uint32(address & Int64(2)) << Uint32(3)
    inputs = [
        address & Int64(-4),
        Uint32(0xFFFF) << bit,
        *(Uint32(dtype(operand).bitcast(Uint16)) << bit for operand in operands),
    ]
    # The ``lop3`` is ``next & $2 | seen & ~$2``.
    seen = llvm.inline_asm(
        Uint32.mlir_type,
        [value.ir_value() for value in inputs],
        f"""
        {{
          .reg .b32 seen, half, next, old;
          .reg .pred equal, again;
          ld.global.b32 seen, [$1];
        swap:
          {step}
          lop3.b32 next, next, seen, $2, 0xe4;
          atom.{sem or "relaxed"}.{scope or "gpu"}.global.cas.b32 old, [$1], seen, next;
          setp.ne.b32 again, old, seen;
          mov.b32 seen, old;
          @again bra swap;
          mov.b32 $0, seen;
        }}
        """,
        ",".join(["=r", "l", *("r" for _ in inputs[1:])]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return Uint16(Uint32(seen) >> bit).bitcast(dtype)


def atomic_add_f16(
    ptr: ir.Value | cute.Pointer,
    val: Float16,
    *,
    sem: str | None = None,
    scope: str | None = None,
) -> Float16:
    """``cute.arch.atomic_add`` of a ``Float16`` in global memory."""
    return _swap_half(ptr, Float16, "add.f16x2 next, seen, $3;", [val], sem, scope)


def atomic_add_bf16(
    ptr: ir.Value | cute.Pointer,
    val: BFloat16,
    *,
    sem: str | None = None,
    scope: str | None = None,
) -> BFloat16:
    """``atomic_add_f16`` for ``BFloat16``, from sm_90 on."""
    return _swap_half(ptr, BFloat16, "add.bf16x2 next, seen, $3;", [val], sem, scope)


def atomic_cas_b16(
    ptr: ir.Value | cute.Pointer,
    *,
    cmp: object,
    val: object,
    sem: str | None = None,
    scope: str | None = None,
) -> object:
    """``cute.arch.atomic_cas`` of a 16-bit element in global memory. An element that is
    not ``cmp`` is swapped for itself, so the order of ``sem`` holds in both cases."""
    step = (
        "and.b32 half, seen, $2; setp.eq.b32 equal, half, $3; "
        "selp.b32 next, $4, seen, equal;"
    )
    return _swap_half(ptr, type(cmp), step, [cmp, val], sem, scope)
