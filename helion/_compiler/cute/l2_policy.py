# pyrefly: ignore-errors
"""L2 cache-policy load helpers for CuTe codegen.

``cute.arch.load`` exposes L1 eviction priorities and the ``.cs`` cache
operator, but not L2 policy-descriptor hints.  Triton's ``evict_last``
lowers to ``createpolicy.fractional.L2::evict_last`` + a cache-hint load,
which keeps up to ~L2-size of a streaming input resident across other
traffic (including do_bench's flush) — measured worth ~1.7% on an fp32
elementwise mul on B200.  This emits the same PTX via inline asm.

Called during ``@cute.kernel`` tracing (plain Python building MLIR),
like ``vec_utils``.

The ``load_v{4,8,16,32}b_*`` packet loads are ``_policy_load`` rows, declared
as plain ``name = _policy_load(...)`` assignments so the standalone exporter
copies each by name; ``cache_policy_loads.PACKET_LOAD_HELPERS`` lists the
rows generated code binds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import vector as _vector_dialect
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
import torch

from . import cutedsl_compat
from .cache_hint_forms import L2_EVICT_FIRST_POLICY
from .cache_hint_forms import L2_POLICY_FORMS
from .cutedsl_compat import L2_EVICT_LAST_STORE_ABI_VERSION

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "L2_EVICT_LAST_STORE_ABI_VERSION",
    "fixed_l2_evict_last_store_policy_supported",
    "load_f32x2_to_bf16x2_evict_first",
    "load_f32x2_to_fp16x2_evict_first",
    "load_f32x4_to_e4m3x4_evict_first",
    "load_u32_evict_first",
    "load_u32x2_evict_first",
    "load_u32x4_evict_first",
    "store_scalar_l2_evict_first",
    "store_scalar_l2_evict_last",
    "store_scalar_streaming",
    "store_u16x8_streaming",
    "store_u32x4",
    "store_u32x4_streaming",
]


def _vector_operand(words: int) -> str:
    """The PTX destination operand of a ``words``-word load: a brace list
    for the ``.v2``/``.v4``/``.v8`` forms, a bare register for the scalar
    form."""
    registers = ",".join(f"${index}" for index in range(words))
    return f"{{{registers}}}" if words > 1 else registers


def _vector_suffix(words: int) -> str:
    return f".v{words}.b32" if words > 1 else ".b32"


def _policy_assembly(words: int, family: str) -> str:
    """``createpolicy.fractional.L2::<policy>`` + a cache-hinted load of
    ``words`` 32-bit words (32, 16, 8 or 4 bytes; the 32-byte ``.v8`` form
    is SM100+ PTX) in the form of the L2 cache-policy ``family``
    (``L2_POLICY_FORMS``: its descriptor's policy and its L1 qualifier)."""
    level1, policy = L2_POLICY_FORMS[family]
    return (
        "{\n"
        ".reg .b64 pol;\n"
        f"createpolicy.fractional.L2::{policy}.b64 pol, 1.0;\n"
        f"ld.global{level1}.L2::cache_hint{_vector_suffix(words)} "
        f"{_vector_operand(words)}, [${words}], pol;\n"
        "}"
    )


_ASM_STORE_V4_B32_L2_EVICT_LAST = (
    "st.global.L2::cache_hint.v4.u32 [$0], {$1,$2,$3,$4}, $5;"
)
_L2_EVICT_LAST_POLICY = 0x14F0000000000000
# Plain 128-bit coalesced global store (normal L2 write-back allocation so an
# immediate consumer such as a block-scaled GEMM can hit the output in L2).
_ASM_STORE_V4_U32 = "st.global.v4.u32 [$0], {$1,$2,$3,$4};"
# The ``.cs`` (cache streaming) operator: evict-first at L1 and L2, so an
# output written once does not displace the inputs the next launch re-reads.
# Portable PTX (no policy descriptor).
_ASM_STORE_V4_B32_STREAMING = "st.global.cs.v4.b32 [$0], {$1,$2,$3,$4};"


def in_two_words(ptr: object, dtype: type[cutlass.Numeric]) -> bool:
    """Whether an access that names its own width takes the element at ``ptr`` as
    two words of 4 bytes: an ``int64`` at an address that the launch found to be a
    multiple of 4 alone, where ``Pointer.load`` and ``Pointer.store`` split it too."""
    return dtype in (cutlass.Int64, cutlass.Uint64) and ptr.alignment == 4


@dsl_user_op
def scalar_policy_load(
    ptr: object,
    dtype: type[cutlass.Numeric],
    policy: str,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Numeric:
    """Load scalar bits with the exact selected first/last/streaming policy.

    Side effects and the memory clobber keep the load ordered with surrounding
    memory operations. The unsigned carrier avoids numerical conversion of
    floating point values, signed zero, NaNs and signed integer high bits.
    """
    assert dtype in (
        cutlass.Float32,
        cutlass.Float64,
        cutlass.Int32,
        cutlass.Int64,
        cutlass.Uint32,
        cutlass.Uint64,
    )
    suffix = {
        "first": ".L1::evict_first",
        "last": ".L1::evict_last",
        "streaming": ".cs",
    }[policy]
    wide = dtype in (cutlass.Float64, cutlass.Int64, cutlass.Uint64)
    carrier = cutlass.Uint64 if wide else cutlass.Uint32
    address = ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    assembly = f"ld.global{suffix}.b{64 if wide else 32} $0, [$1];"
    if in_two_words(ptr, dtype):
        assembly = (
            f"{{ .reg .b32 lo, hi; ld.global{suffix}.b32 lo, [$1]; "
            f"ld.global{suffix}.b32 hi, [$1+4]; mov.b64 $0, {{lo, hi}}; }}"
        )
    bits = llvm.inline_asm(
        carrier.mlir_type,
        [address],
        assembly,
        "=l,l,~{memory}" if wide else "=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if dtype in (cutlass.Float32, cutlass.Float64):
        bits = llvm.bitcast(dtype.mlir_type, bits, loc=loc, ip=ip)
    return dtype(bits)


def fixed_l2_evict_last_store_policy_supported(
    target_device_capability: tuple[int, int] | None,
) -> bool:
    """Whether the validated opaque store-policy descriptor is safe to emit.

    The descriptor was obtained from CUDA 13 for SM103.  It is intentionally
    not treated as a portable PTX constant; other targets/toolchains fall back
    by making the source transform ineligible.
    """
    return cutedsl_compat.fixed_l2_evict_last_store_policy_supported(
        target_device_capability,
        torch.version.cuda,
    )


@dsl_user_op
def _load_vector_with_policy(
    ptr: object,
    vec_type: ir.VectorType,
    assembly: str,
    *,
    words: int = 4,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> ir.Value:
    """Load ``words`` aligned 32-bit words and bitcast them to the requested
    vector type (``words`` is 8, 4, 2 or 1: a 32-, 16-, 8- or 4-byte packet)."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    u32 = cutlass.Uint32.mlir_type
    # One output is the scalar result type; two or more form a struct.
    res_ty = llvm.StructType.get_literal([u32] * words) if words > 1 else u32
    res = llvm.inline_asm(
        res_ty,
        [addr],
        assembly,
        ",".join(["=r"] * words + ["l"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    vals = (
        [
            llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)  # pyrefly: ignore
            for i in range(words)
        ]
        if words > 1
        else [res]
    )
    v4_ty = ir.VectorType.get([words], u32)
    v4 = _vector_dialect.from_elements(v4_ty, vals, loc=loc, ip=ip)
    if str(vec_type) == str(v4_ty):
        return v4
    return _vector_dialect.bitcast(vec_type, v4, loc=loc, ip=ip)


def _policy_load(name: str, words: int, family: str) -> Callable[..., ir.Value]:
    """The ``@dsl_user_op`` loading one ``words``-word packet (``4 * words``
    bytes) with the hint of the L2 cache-policy ``family`` (``l2_last``,
    ``l1_l2_first`` or ``l1_l2_last``), bitcast to the requested vector
    type."""
    assembly = _policy_assembly(words, family)

    def load(
        ptr: object,
        vec_type: ir.VectorType,
        *,
        loc: ir.Location | None = None,
        ip: ir.InsertionPoint | None = None,
    ) -> ir.Value:
        return _load_vector_with_policy(
            ptr, vec_type, assembly, words=words, loc=loc, ip=ip
        )

    load.__name__ = load.__qualname__ = name
    load.__doc__ = f"{4 * words}-byte vector load with the ``{family}`` cache hint."
    return dsl_user_op(load)


load_v4b_l2_evict_last = _policy_load("load_v4b_l2_evict_last", 1, "l2_last")
load_v4b_l1_l2_evict_first = _policy_load(
    "load_v4b_l1_l2_evict_first", 1, "l1_l2_first"
)
load_v4b_l1_l2_evict_last = _policy_load("load_v4b_l1_l2_evict_last", 1, "l1_l2_last")
load_v8b_l2_evict_last = _policy_load("load_v8b_l2_evict_last", 2, "l2_last")
load_v8b_l1_l2_evict_first = _policy_load(
    "load_v8b_l1_l2_evict_first", 2, "l1_l2_first"
)
load_v8b_l1_l2_evict_last = _policy_load("load_v8b_l1_l2_evict_last", 2, "l1_l2_last")
load_v16b_l2_evict_last = _policy_load("load_v16b_l2_evict_last", 4, "l2_last")
load_v16b_l1_l2_evict_first = _policy_load(
    "load_v16b_l1_l2_evict_first", 4, "l1_l2_first"
)
load_v16b_l1_l2_evict_last = _policy_load("load_v16b_l1_l2_evict_last", 4, "l1_l2_last")
# 32-byte packets (``cute_vector_widths`` 8 fp32 / 16 bf16-fp16 on SM100+):
# one ``ld.global...v8.b32`` carrying the same policies as the 16-byte forms.
# Rendered only under the ``cute_wide_packet_hints`` config knob
# (``cache_policy_loads.hint_wide_packets``).
load_v32b_l2_evict_last = _policy_load("load_v32b_l2_evict_last", 8, "l2_last")
load_v32b_l1_l2_evict_first = _policy_load(
    "load_v32b_l1_l2_evict_first", 8, "l1_l2_first"
)
load_v32b_l1_l2_evict_last = _policy_load("load_v32b_l1_l2_evict_last", 8, "l1_l2_last")


def _store_u32x4_l2_evict_last(ptr: object, values: list[object]) -> None:
    """Store four packed words with the CUDA L2 ``evict_last`` policy."""

    assert len(values) == 4
    address = ptr.toint().ir_value()
    words = [cutlass.Uint32(value).ir_value() for value in values]
    policy = cutlass.Uint64(_L2_EVICT_LAST_POLICY).ir_value()
    llvm.inline_asm(
        None,
        [address, *words, policy],
        _ASM_STORE_V4_B32_L2_EVICT_LAST,
        "l,r,r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _pack_u16x8(values: list[object]) -> list[object]:
    """Eight Uint16 lanes as four little-endian Uint32 words."""

    assert len(values) == 8
    return [
        cutlass.Uint32(values[index])
        | (cutlass.Uint32(values[index + 1]) << cutlass.Uint32(16))
        for index in range(0, 8, 2)
    ]


def store_u16x8_l2_evict_last(ptr: object, values: list[object]) -> None:
    """Store one 16-byte Uint16 fragment with an L2 retention hint."""

    _store_u32x4_l2_evict_last(ptr, _pack_u16x8(values))


def store_u32x4_l2_evict_last(ptr: object, values: list[object]) -> None:
    """Store one 16-byte Uint32 fragment with an L2 retention hint."""

    _store_u32x4_l2_evict_last(ptr, values)


def _store_u32x4_streaming(ptr: object, values: list[object]) -> None:
    """Store four packed words with the ``.cs`` streaming cache operator."""

    assert len(values) == 4
    address = ptr.toint().ir_value()
    words = [cutlass.Uint32(value).ir_value() for value in values]
    llvm.inline_asm(
        None,
        [address, *words],
        _ASM_STORE_V4_B32_STREAMING,
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def store_u16x8_streaming(ptr: object, values: list[object]) -> None:
    """Store one 16-byte Uint16 fragment as a streaming (evict-first) store."""

    _store_u32x4_streaming(ptr, _pack_u16x8(values))


def store_u32x4_streaming(ptr: object, values: list[object]) -> None:
    """Store one 16-byte Uint32 fragment as a streaming (evict-first) store."""

    _store_u32x4_streaming(ptr, values)


# ``cute_scalar_store_policy``: one element stored with a cache policy, the
# call ``scalar_store_policy.lower_scalar_store_policy`` writes for
# ``ptr.store(value)``.  The element types whose bits ``Pointer.store`` writes
# as one 1-, 2-, 4- or 8-byte word.
_SCALAR_STORE_TYPES = frozenset(
    {
        cutlass.Float64,
        cutlass.Int64,
        cutlass.Uint64,
        cutlass.Float32,
        cutlass.Int32,
        cutlass.Uint32,
        cutlass.Float16,
        cutlass.BFloat16,
        cutlass.Int16,
        cutlass.Uint16,
        cutlass.Int8,
        cutlass.Uint8,
        cutlass.Float8E4M3FN,
        cutlass.Float8E5M2,
    }
)
# The register class of a stored word of each width: a 16-bit register holds
# a byte too (PTX lets a store's source register be wider than its type).
_SCALAR_STORE_REGISTERS = {8: "h", 16: "h", 32: "r", 64: "l"}
# The fixed descriptors of the L2 policies (validated for SM103 with CUDA 13;
# ``scalar_store_policy.scalar_store_policy_supported``).
_SCALAR_STORE_DESCRIPTORS = {
    "l2_evict_last": _L2_EVICT_LAST_POLICY,
    "l2_evict_first": L2_EVICT_FIRST_POLICY,
}


def _store_scalar(
    ptr: object,
    value: object,
    policy: str,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> None:
    """Store ``value`` at ``ptr`` as ``ptr.store(value)`` does, with the cache
    policy ``policy``: the value converted to the pointer's element type as
    ``Pointer.store`` converts it, and its bits written as one
    ``st.global.L2::cache_hint.b{8,16,32,64}`` with the policy's descriptor,
    or one ``st.global.cs`` for ``streaming``.

    A pointer to another memory space, or to elements of another type
    (``cutlass.Boolean``, the packed sub-byte floats), takes the plain store:
    the code ``ptr.store(value)`` was.  So does one to an ``int64`` at an address
    that is a multiple of 4 alone (``in_two_words``)."""
    dtype = ptr.dtype
    if (
        dtype not in _SCALAR_STORE_TYPES
        or ptr.memspace != cute.AddressSpace.gmem
        or in_two_words(ptr, dtype)
    ):
        ptr.store(value, loc=loc, ip=ip)
        return
    if isinstance(value, cutlass.Numeric):
        if value.dtype is not dtype:
            value = value.to(dtype, loc=loc, ip=ip)
    else:
        value = dtype(value, loc=loc, ip=ip)
    width = dtype.width
    bits = value.ir_value(loc=loc, ip=ip)
    word = ir.IntegerType.get_signless(width)
    if bits.type != word:
        bits = arith.bitcast(word, bits, loc=loc, ip=ip)
    if width == 8:
        bits = arith.extui(ir.IntegerType.get_signless(16), bits, loc=loc, ip=ip)
    register = _SCALAR_STORE_REGISTERS[width]
    address = ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    if policy == "streaming":
        operands = [address, bits]
        assembly = f"st.global.cs.b{width} [$0], $1;"
        constraints = f"l,{register}"
    else:
        descriptor = cutlass.Uint64(_SCALAR_STORE_DESCRIPTORS[policy])
        operands = [address, bits, descriptor.ir_value(loc=loc, ip=ip)]
        assembly = f"st.global.L2::cache_hint.b{width} [$0], $1, $2;"
        constraints = f"l,{register},l"
    llvm.inline_asm(
        None,
        operands,
        assembly,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_scalar_l2_evict_last(
    ptr: object,
    value: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """``ptr.store(value)`` with the L2 ``evict_last`` policy."""
    _store_scalar(ptr, value, "l2_evict_last", loc=loc, ip=ip)


@dsl_user_op
def store_scalar_l2_evict_first(
    ptr: object,
    value: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """``ptr.store(value)`` with the L2 ``evict_first`` policy."""
    _store_scalar(ptr, value, "l2_evict_first", loc=loc, ip=ip)


@dsl_user_op
def store_scalar_streaming(
    ptr: object,
    value: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """``ptr.store(value)`` with the ``.cs`` streaming operator (evict-first
    at L1 and L2)."""
    _store_scalar(ptr, value, "streaming", loc=loc, ip=ip)


def _load_u32_words_evict_first(
    ptr: object,
    words: int,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> list[ir.Value]:
    """Load ``words`` aligned 32-bit words with ``L1::evict_first`` /
    ``L2::evict_first`` and a ``~{memory}`` clobber for PDL ordering safety."""
    addr = ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    u32 = cutlass.Uint32.mlir_type
    res_ty = llvm.StructType.get_literal([u32] * words) if words > 1 else u32
    res = llvm.inline_asm(
        res_ty,
        [addr],
        _policy_assembly(words, "l1_l2_first"),
        ",".join(["=r"] * words + ["l", "~{memory}"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if words == 1:
        return [res]
    return [llvm.extractvalue(u32, res, [i], loc=loc, ip=ip) for i in range(words)]


@dsl_user_op
def load_u32_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Uint32:
    """Coalesced 4-byte ``Uint32`` load with ``L1/L2::evict_first``."""
    return cutlass.Uint32(_load_u32_words_evict_first(ptr, 1, loc=loc, ip=ip)[0])


@dsl_user_op
def load_u32x2_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> tuple[cutlass.Uint32, cutlass.Uint32]:
    """Coalesced 8-byte ``v2.b32`` load with ``L1/L2::evict_first``."""
    w0, w1 = _load_u32_words_evict_first(ptr, 2, loc=loc, ip=ip)
    return cutlass.Uint32(w0), cutlass.Uint32(w1)


@dsl_user_op
def load_u32x4_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> tuple[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32]:
    """Coalesced 16-byte ``v4.b32`` load with ``L1/L2::evict_first``."""
    w0, w1, w2, w3 = _load_u32_words_evict_first(ptr, 4, loc=loc, ip=ip)
    return (
        cutlass.Uint32(w0),
        cutlass.Uint32(w1),
        cutlass.Uint32(w2),
        cutlass.Uint32(w3),
    )


@dsl_user_op
def load_f32x4_to_e4m3x4_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Uint32:
    """Coalesced 16-byte ``f32x4`` load packed into 4 ``e4m3fn`` bytes."""
    f32 = cutlass.Float32.mlir_type
    i16 = cutlass.Int16.mlir_type
    i32 = cutlass.Uint32.mlir_type
    f = [
        llvm.bitcast(f32, w, loc=loc, ip=ip)
        for w in _load_u32_words_evict_first(ptr, 4, loc=loc, ip=ip)
    ]
    lo = llvm.inline_asm(
        i16,
        [f[1], f[0]],
        "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
        "=h,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    hi = llvm.inline_asm(
        i16,
        [f[3], f[2]],
        "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $2;",
        "=h,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo32 = llvm.zext(i32, lo, loc=loc, ip=ip)
    hi32 = llvm.zext(i32, hi, loc=loc, ip=ip)
    return cutlass.Uint32(lo32) | (cutlass.Uint32(hi32) << cutlass.Uint32(16))


@dsl_user_op
def load_f32x2_to_bf16x2_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Uint32:
    """Coalesced 8-byte ``f32x2`` load packed into 2 ``bf16`` lanes."""
    f32 = cutlass.Float32.mlir_type
    i32 = cutlass.Uint32.mlir_type
    f0, f1 = [
        llvm.bitcast(f32, w, loc=loc, ip=ip)
        for w in _load_u32_words_evict_first(ptr, 2, loc=loc, ip=ip)
    ]
    packed = llvm.inline_asm(
        i32,
        [f1, f0],
        "cvt.rn.bf16x2.f32 $0, $1, $2;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(packed)


@dsl_user_op
def load_f32x2_to_fp16x2_evict_first(
    ptr: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> cutlass.Uint32:
    """Coalesced 8-byte ``f32x2`` load packed into 2 ``fp16`` lanes."""
    f32 = cutlass.Float32.mlir_type
    i32 = cutlass.Uint32.mlir_type
    f0, f1 = [
        llvm.bitcast(f32, w, loc=loc, ip=ip)
        for w in _load_u32_words_evict_first(ptr, 2, loc=loc, ip=ip)
    ]
    packed = llvm.inline_asm(
        i32,
        [f1, f0],
        "cvt.rn.f16x2.f32 $0, $1, $2;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(packed)


@dsl_user_op
def store_u32x4(
    ptr: object,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Coalesced 16-byte ``v4.u32`` global store with ``~{memory}`` for PDL safety."""
    address = ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            address,
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        _ASM_STORE_V4_U32,
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
