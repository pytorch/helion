# pyrefly: ignore-errors
"""Vector pack/store helpers for CuTe codegen.

Called during ``@cute.kernel`` tracing (plain Python; builds MLIR IR
directly), so no ``@cute.jit`` wrapper is needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import vector as _vector_dialect
import cutlass.cute as cute

if TYPE_CHECKING:
    from collections.abc import Callable


def packets_fit(*tensors: tuple, width: int, runtime_strides: bool) -> bool:
    """Whether packets of ``width`` elements fit the tensors of the launch that is being
    compiled: each ``(tensor, element type, lane dim)`` is at a multiple of the packet (of
    16 bytes at most, which is what a launch tells), of the element type that the code was
    generated for, and its rows start at multiples of a packet.

    ``runtime_strides`` is the answer for a tensor whose strides the launch does not bake
    into the code (a kernel with a matmul)."""
    for tensor, element_type, lane_dim in tensors:
        pointer = tensor.iterator
        # (the DSL shows a pointer to Uint8, which a bool tensor has, as one to Int8)
        if pointer.dtype.mlir_type != element_type.mlir_type:
            return False
        if pointer.alignment < min(16, width * element_type.width // 8):
            return False
        layout = zip(tensor.layout.shape, tensor.layout.stride, strict=True)
        for dim, (size, stride) in enumerate(layout):
            if not (isinstance(size, int) and isinstance(stride, int)):
                if not runtime_strides:
                    return False
            elif size > 1 and (stride != 1 if dim == lane_dim else stride % width):
                return False
    return True


def store_u8_vec(
    ptr: object,
    vals: list,
    *,
    packet_store: Callable[[object, object], None] | None = None,
) -> None:
    """Store 2/4/8/16 byte lanes as one naturally aligned integer packet."""
    store = cute.arch.store if packet_store is None else packet_store
    if len(vals) == 16:
        words = []
        for start in (0, 8):
            packed = cutlass.Uint64(0)
            for index, value in enumerate(vals[start : start + 8]):
                packed = packed | (cutlass.Uint64(value) << (8 * index))
            words.append(packed.ir_value())
        packet = _vector_dialect.from_elements(
            ir.VectorType.get([2], cutlass.Uint64.mlir_type), words
        )
        store(ptr, packet)
        return
    carrier = {2: cutlass.Uint16, 4: cutlass.Uint32, 8: cutlass.Uint64}[len(vals)]
    packed = carrier(0)
    for index, value in enumerate(vals):
        packed = packed | (carrier(value) << (8 * index))
    # ``Uint16 << int`` promotes to Int32: store exactly ``len(vals)`` bytes.
    store(ptr, carrier(packed))


def _store_fp8_vec(
    ptr: object,
    vals: list,
    dtype: type,
    *,
    packet_store: Callable[[object, object], None] | None = None,
) -> None:
    store = cute.arch.store if packet_store is None else packet_store
    source_dtype = type(vals[0])
    if source_dtype in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16) and all(
        type(value) is source_dtype and isinstance(value.value, ir.Value)
        for value in vals
    ):
        # For runtime values, one vector truncation lowers to the scalar
        # constructor's cvt.rn.satfinite, with the lanes converted in pairs.
        # Literal-backed wrappers still hold the original Python float;
        # emitting them in the source dtype first would add another rounding.
        source_type = ir.VectorType.get([len(vals)], source_dtype.mlir_type)
        values = [value.ir_value() for value in vals]
        source = _vector_dialect.from_elements(
            source_type,
            values,
        )
        converted = arith.truncf(
            ir.VectorType.get([len(vals)], dtype.mlir_type), source
        )
        carrier = {
            2: cutlass.Uint16,
            4: cutlass.Uint32,
            8: cutlass.Uint64,
            16: cutlass.Uint64,
        }[len(vals)]
        packed = _vector_dialect.bitcast(
            ir.VectorType.get([max(1, len(vals) // 8)], carrier.mlir_type), converted
        )
        if len(vals) == 16:
            store(ptr, packed)
            return
        scalar = _vector_dialect.extract(packed, [], [0])
        store(ptr, carrier(scalar))
    else:
        store_u8_vec(
            ptr,
            [dtype(value).bitcast(cutlass.Uint8) for value in vals],
            packet_store=packet_store,
        )


def store_fp8e4m3fn_vec(ptr: object, vals: list) -> None:
    """Convert lanes to E4M3FN and store them as one byte packet."""
    _store_fp8_vec(ptr, vals, cutlass.Float8E4M3FN)


def store_fp8e5m2_vec(ptr: object, vals: list) -> None:
    """Convert lanes to E5M2 and store them as one byte packet."""
    _store_fp8_vec(ptr, vals, cutlass.Float8E5M2)


def store_u16_vec(ptr: object, vals: list) -> None:
    """Pack ``len(vals)`` ``cutlass.Uint16`` scalars into one vector value
    and store it through ``ptr`` (a ``cute.Pointer``), emitting a single
    ST.32/ST.64/ST.128 instead of per-element 2-byte stores.

    ``vals`` is a compile-time Python list collected across an unrolled
    ``cutlass.range_constexpr(V)`` lane loop.
    """
    vecty = ir.VectorType.get([len(vals)], cutlass.Uint16.mlir_type)
    packed = _vector_dialect.from_elements(vecty, [v.ir_value() for v in vals])
    cute.arch.store(ptr, packed)


def store_u32_vec(ptr: object, vals: list) -> None:
    """``store_u16_vec`` for ``cutlass.Uint32`` lanes (fp32 stores bitcast
    their values to Uint32 first): one ST.64/ST.128 instead of per-element
    4-byte stores."""
    vecty = ir.VectorType.get([len(vals)], cutlass.Uint32.mlir_type)
    packed = _vector_dialect.from_elements(vecty, [v.ir_value() for v in vals])
    cute.arch.store(ptr, packed)


def store_u64_vec(
    ptr: object,
    vals: list,
    *,
    packet_store: Callable[[object, object], None] | None = None,
) -> None:
    """``store_u32_vec`` for ``cutlass.Uint64`` lanes (int64/float64 stores
    bitcast their values to Uint64 first): one ST.128/ST.256 instead of
    per-element 8-byte stores."""
    store = cute.arch.store if packet_store is None else packet_store
    vecty = ir.VectorType.get([len(vals)], cutlass.Uint64.mlir_type)
    packed = _vector_dialect.from_elements(vecty, [v.ir_value() for v in vals])
    store(ptr, packed)


def red_add_f32_vec(ptr: object, vals: list) -> None:
    """One ``red.global.add.v2/v4.f32`` for ``len(vals)`` fp32 lanes at ``ptr``.

    ``ptr`` is the ``llvm_ptr`` of a ``cute.Pointer`` to a naturally aligned
    8- or 16-byte span of global memory; ``vals`` are the per-lane
    ``cutlass.Float32`` addends collected across an unrolled
    ``cutlass.range_constexpr(V)`` lane loop (the atomic twin of
    ``store_u32_vec``).  A fire-and-forget relaxed gpu-scope reduction, the
    ordering ``cute.arch.atomic_add(..., sem='relaxed')`` gives, issued as a
    single sm_90+ vector instruction instead of ``V`` scalar atomics.
    """
    width = len(vals)
    assert width in (2, 4), width
    operands = ", ".join(f"${i}" for i in range(1, width + 1))
    llvm.inline_asm(
        None,
        [ptr, *(cutlass.Float32(v).ir_value() for v in vals)],
        f"red.global.add.v{width}.f32 [$0], {{{operands}}};",
        ",".join(["l", *(["f"] * width)]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _red_add_half_vec(ptr: object, vals: list, dtype: object, suffix: str) -> None:
    width = len(vals)
    assert width in (2, 4, 8), width
    i16 = ir.IntegerType.get_signless(16)
    halves = [arith.bitcast(i16, dtype(v).ir_value()) for v in vals]  # pyrefly: ignore
    words = width // 2
    pack = " ".join(
        f"mov.b32 w{i}, {{${2 * i + 1}, ${2 * i + 2}}};" for i in range(words)
    )
    regs = ", ".join(f"w{i}" for i in range(words))
    vector = "" if words == 1 else f".v{words}"
    operand = regs if words == 1 else f"{{{regs}}}"
    llvm.inline_asm(
        None,
        [ptr, *halves],
        f"{{ .reg .b32 {regs}; {pack} "
        f"red.global.add.noftz{vector}.{suffix} [$0], {operand}; }}",
        ",".join(["l", *(["h"] * width)]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def red_add_f16_vec(ptr: object, vals: list) -> None:
    """``red_add_f32_vec`` for ``cutlass.Float16`` lanes: one
    ``red.global.add.noftz{.v2,.v4}.f16x2`` of 2 / 4 / 8 consecutive halves
    at ``ptr`` (4-, 8- or 16-byte aligned).  Each half is added with the
    same ``noftz`` fp16 arithmetic as the scalar ``atom.add.noftz.f16``, so
    the per-element result is the one the scalar atomic produces; on sm_100
    ptxas lowers the scalar form to a compare-and-swap loop, this one to a
    native ``REDG.E.ADD.F16``.  The ``.v2`` / ``.v4`` forms need sm_90."""
    _red_add_half_vec(ptr, vals, cutlass.Float16, "f16x2")


def red_add_bf16_vec(ptr: object, vals: list) -> None:
    """``red_add_f16_vec`` for ``cutlass.BFloat16`` lanes
    (``red.global.add.noftz{.v2,.v4}.bf16x2``, sm_90+)."""
    _red_add_half_vec(ptr, vals, cutlass.BFloat16, "bf16x2")


def signed_bitfield_to_bf16_packed(
    packet: object, bit_offset: int, bit_width: int, lanes: int
) -> list:
    """Exactly convert contained signed byte fields in increasing lane order.

    Insert BF16 exponent bits into the magnitude/sign halves, then subtract
    the two exactly represented integers. The zero result is positive zero.
    Only the existing 2/4/8-byte packet is read; a two-byte packet emits one pair.
    """
    assert lanes in (2, 4, 8)
    assert 1 <= bit_width <= 8 and 0 <= bit_offset <= 8 - bit_width
    magnitude = (1 << (bit_width - 1)) - 1
    sign = 1 << (bit_width - 1)
    magnitude_mask = 0xFF00FF00 | magnitude | (magnitude << 16)
    sign_mask = 0xFF00FF00 | sign | (sign << 16)
    values = []
    for group in range(max(1, lanes // 4)):
        word = cutlass.Uint32(packet >> (32 * group))
        prefix = "{ .reg .b32 field; .reg .b32 l<3>; "
        if lanes != 2:
            prefix += ".reg .b32 h<3>; "
        prefix += (
            f"shr.b32 field, {{$r0}}, {bit_offset}; prmt.b32 l0, field, 0x43, 0x4140; "
        )
        if lanes != 2:
            prefix += "prmt.b32 h0, field, 0x43, 0x4342; "
        prefix += f"and.b32 l1, l0, {magnitude_mask}; "
        if lanes != 2:
            prefix += f"and.b32 h1, h0, {magnitude_mask}; "
        prefix += f"and.b32 l2, l0, {sign_mask}; "
        if lanes != 2:
            prefix += f"and.b32 h2, h0, {sign_mask}; "
        prefix += "sub.bf16x2 {$w0}, l1, l2; "
        if lanes == 2:
            low = cute.arch.inline_ptx(
                prefix + "}",
                write_only_types=[cutlass.Uint32],
                read_only_args=[word],
            )
            values.extend([cutlass.Uint16(low & 65535), cutlass.Uint16(low >> 16)])
        else:
            low, high = cute.arch.inline_ptx(
                prefix + "sub.bf16x2 {$w1}, h1, h2; }",
                write_only_types=[cutlass.Uint32, cutlass.Uint32],
                read_only_args=[word],
            )
            values.extend(
                [
                    cutlass.Uint16(low & 65535),
                    cutlass.Uint16(low >> 16),
                    cutlass.Uint16(high & 65535),
                    cutlass.Uint16(high >> 16),
                ]
            )
    return values


def signed_bytes_to_bf16_words(word: object) -> tuple:
    """Exactly convert the four signed bytes of a 32-bit word to BF16: bytes
    0 and 1 in the first returned word, bytes 2 and 3 in the second.

    The conversion of ``signed_bitfield_to_bf16_packed`` for whole bytes,
    with the two packed words left whole: a tensor-core fragment takes them
    as they are.  A zero byte converts to positive zero.
    """
    return cute.arch.inline_ptx(
        "{ .reg .b32 l<3>; .reg .b32 h<3>; "
        "prmt.b32 l0, {$r0}, 0x43, 0x4140; prmt.b32 h0, {$r0}, 0x43, 0x4342; "
        "and.b32 l1, l0, 0xff7fff7f; and.b32 h1, h0, 0xff7fff7f; "
        "and.b32 l2, l0, 0xff80ff80; and.b32 h2, h0, 0xff80ff80; "
        "sub.bf16x2 {$w0}, l1, l2; sub.bf16x2 {$w1}, h1, h2; }",
        write_only_types=[cutlass.Uint32, cutlass.Uint32],
        read_only_args=[cutlass.Uint32(word)],
    )


def signed_bytes_to_f16_words(word: object) -> tuple:
    """``signed_bytes_to_bf16_words`` for ``cutlass.Float16`` lanes.

    Each byte lands under the exponent of 128 with its low seven bits as
    the top of the mantissa (``128 + m``); its sign bit, one position
    higher, is the exponent's lowest bit of the subtrahend (128 or 256).
    Both are exact in FP16, and so is their difference, the byte's value.
    """
    return cute.arch.inline_ptx(
        "{ .reg .b32 l<3>; .reg .b32 h<3>; "
        "prmt.b32 l0, {$r0}, 0x0b, 0x4140; prmt.b32 h0, {$r0}, 0x0b, 0x4342; "
        "shl.b32 l0, l0, 3; shl.b32 h0, h0, 3; "
        "and.b32 l1, l0, 0x5bf85bf8; and.b32 h1, h0, 0x5bf85bf8; "
        "and.b32 l2, l0, 0x5c005c00; and.b32 h2, h0, 0x5c005c00; "
        "sub.f16x2 {$w0}, l1, l2; sub.f16x2 {$w1}, h1, h2; }",
        write_only_types=[cutlass.Uint32, cutlass.Uint32],
        read_only_args=[cutlass.Uint32(word)],
    )
