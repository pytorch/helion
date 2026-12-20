"""PTX conversion and nibble-unpack device helpers for tcgen05 operand-A and
operand-B prologues (int8/u4/e4m3/fp32 -> bf16/fp32 ``TensorSSA`` helpers).

Kept separate from :mod:`helion._compiler.cute.epilogue_helpers` and
:mod:`helion._compiler.cute._tcgen05_prologue_runtime` so prologue PTX helpers
stay out of flash and launch-prologue helper cache keys.
"""

from __future__ import annotations

from typing import Any
from typing import cast

from cutlass import BFloat16
from cutlass import Float32
from cutlass import Int32
from cutlass import Uint32
from cutlass import const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import vector
import cutlass.cute as cute
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op


def _ptx_asm(
    res_ty: object,
    args: list[object],
    text: str,
    cons: str,
    *,
    loc: object = None,
    ip: object = None,
) -> object:
    return llvm.inline_asm(
        res_ty,
        args,
        text,
        cons,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _vec_type(shape: list[int], elem: object) -> object:
    return cast("Any", ir).VectorType.get(shape, elem)


def _i32_words_to_bf16_ssa(
    words: list[object], shape: int | object, *, loc: object = None, ip: object = None
) -> cute.TensorSSA:
    i32 = T.i32()
    n_words = len(words)
    n_elems = 2 * n_words
    vec = vector.from_elements(_vec_type([n_words], i32), words, loc=loc, ip=ip)
    bf_vec = llvm.bitcast(_vec_type([n_elems], T.bf16()), vec, loc=loc, ip=ip)
    out_shape = (shape,) if isinstance(shape, int) else shape
    # pyrefly: ignore [unexpected-keyword]
    return cute.TensorSSA(bf_vec, out_shape, dtype=BFloat16, loc=loc, ip=ip)


def _tensorssa_to_i32_words(
    x: cute.TensorSSA, num_words: int, *, loc: object = None, ip: object = None
) -> list[object]:
    i32 = T.i32()
    v32 = llvm.bitcast(
        _vec_type([num_words], i32),
        x.ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return [vector.extract(v32, [], [i], loc=loc, ip=ip) for i in range(num_words)]


def _i8_to_bf16_ssa(
    x: object,
    num_words: int,
    *,
    preserve_shape: bool = False,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert an ``Int8`` ``TensorSSA`` holding ``4 * num_words`` elements to
    exact ``BFloat16`` using SM100 ``cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2``
    (scale 2^6 = 64). Every int8 value ``[-128, 127]`` has <= 8 significant bits
    and converts with zero rounding error."""
    x_ssa = cast("cute.TensorSSA", x)
    words = _tensorssa_to_i32_words(x_ssa, num_words, loc=loc, ip=ip)
    i32 = T.i32()
    outs: list[object] = []
    for w in words:
        for half in (0, 1):
            outs.append(
                _ptx_asm(
                    i32,
                    [w],
                    "{\n\t.reg .b16 q<2>;\n\t.reg .b16 sc;\n\t"
                    "mov.b32 {q0, q1}, $1;\n\tmov.b16 sc, 0x8585;\n\t"
                    f"cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, q{half}, sc;\n\t}}",
                    "=r,r",
                    loc=loc,
                    ip=ip,
                )
            )
    return _i32_words_to_bf16_ssa(
        outs, x_ssa.shape if preserve_shape else 4 * num_words, loc=loc, ip=ip
    )


@dsl_user_op
def i8x8_to_bf16x8(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert an 8-element ``Int8`` ``TensorSSA`` to exact ``BFloat16``."""
    return _i8_to_bf16_ssa(x, 2, preserve_shape=False, loc=loc, ip=ip)


@dsl_user_op
def i8x16_to_bf16x16(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert a 16-element ``Int8`` ``TensorSSA`` (preserving its shape) to
    exact ``BFloat16``."""
    return _i8_to_bf16_ssa(x, 4, preserve_shape=True, loc=loc, ip=ip)


def _u4sym_i32_words(
    w_in: object, *, loc: object = None, ip: object = None
) -> list[object]:
    """Unpack one ``Uint32`` (8 unsigned 4-bit nibbles, low nibble first) into
    4 packed ``i32`` words holding 8 exact ``BFloat16`` values ``(nibble - 8)``
    via SM100 ``s2f6x2`` (scale 2^2 = 4)."""
    i32 = T.i32()
    w = Uint32(cast("int", w_in)).ir_value(loc=loc, ip=ip)
    hi = _ptx_asm(
        i32,
        [w],
        "lop3.b32 $0, $1, 0x88888888, 0xF0F0F0F0, 0x28;",
        "=r,r",
        loc=loc,
        ip=ip,
    )
    w4 = arith.shli(w, arith.constant(i32, 4, loc=loc, ip=ip), loc=loc, ip=ip)
    lo = _ptx_asm(
        i32,
        [w4],
        "lop3.b32 $0, $1, 0x88888880, 0xF0F0F0F0, 0x28;",
        "=r,r",
        loc=loc,
        ip=ip,
    )
    p0 = _ptx_asm(
        i32, [lo, hi], "prmt.b32 $0, $1, $2, 0x5140;", "=r,r,r", loc=loc, ip=ip
    )
    p1 = _ptx_asm(
        i32, [lo, hi], "prmt.b32 $0, $1, $2, 0x7362;", "=r,r,r", loc=loc, ip=ip
    )
    outs: list[object] = []
    for p in (p0, p1):
        for half in (0, 1):
            outs.append(
                _ptx_asm(
                    i32,
                    [p],
                    "{\n\t.reg .b16 q<2>;\n\t.reg .b16 sc;\n\t"
                    "mov.b32 {q0, q1}, $1;\n\tmov.b16 sc, 0x8181;\n\t"
                    f"cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, q{half}, sc;\n\t}}",
                    "=r,r",
                    loc=loc,
                    ip=ip,
                )
            )
    return outs


def _u4_bias128_i32_words(
    w_in: object, *, loc: object = None, ip: object = None
) -> list[object]:
    """Unpack one ``Uint32`` (8 unsigned 4-bit nibbles, low nibble first) into
    4 packed ``i32`` words holding 8 exact ``BFloat16`` values ``(128.0 + nibble)``."""
    i32 = T.i32()
    w = Uint32(cast("int", w_in)).ir_value(loc=loc, ip=ip)
    t: list[object] = []
    for shift in (0, 4, 8, 12):
        ws = (
            w
            if shift == 0
            else arith.shrui(
                w, arith.constant(i32, shift, loc=loc, ip=ip), loc=loc, ip=ip
            )
        )
        t.append(
            _ptx_asm(
                i32,
                [ws],
                "lop3.b32 $0, $1, 0x000F000F, 0x43004300, 0xEA;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )
    o0 = _ptx_asm(
        i32, [t[0], t[1]], "prmt.b32 $0, $1, $2, 0x5410;", "=r,r,r", loc=loc, ip=ip
    )
    o1 = _ptx_asm(
        i32, [t[2], t[3]], "prmt.b32 $0, $1, $2, 0x5410;", "=r,r,r", loc=loc, ip=ip
    )
    o2 = _ptx_asm(
        i32, [t[0], t[1]], "prmt.b32 $0, $1, $2, 0x7632;", "=r,r,r", loc=loc, ip=ip
    )
    o3 = _ptx_asm(
        i32, [t[2], t[3]], "prmt.b32 $0, $1, $2, 0x7632;", "=r,r,r", loc=loc, ip=ip
    )
    return [o0, o1, o2, o3]


@dsl_user_op
def u4sym_x8_to_bf16x8(
    w_in: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Unpack one ``Uint32`` holding 8 unsigned 4-bit nibbles (low nibble first)
    into an 8-element ``BFloat16`` ``TensorSSA`` holding exact ``(nibble - 8)``."""
    return _i32_words_to_bf16_ssa(
        _u4sym_i32_words(w_in, loc=loc, ip=ip), 8, loc=loc, ip=ip
    )


@dsl_user_op
def u4sym_x16_to_bf16x16(
    w_lo: object,
    w_hi: object,
    shape: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Unpack two ``Uint32`` words (16 contiguous 4-bit nibbles) into a
    ``shape``-shaped 16-element ``BFloat16`` ``TensorSSA`` of exact ``(nibble - 8)``."""
    words = _u4sym_i32_words(w_lo, loc=loc, ip=ip) + _u4sym_i32_words(
        w_hi, loc=loc, ip=ip
    )
    return _i32_words_to_bf16_ssa(words, shape, loc=loc, ip=ip)


@dsl_user_op
def u4_x8_to_bf16x8_bias128(
    w_in: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Unpack one ``Uint32`` holding 8 unsigned 4-bit nibbles (low nibble first)
    into an 8-element ``BFloat16`` ``TensorSSA`` holding exact ``(128.0 + nibble)``."""
    return _i32_words_to_bf16_ssa(
        _u4_bias128_i32_words(w_in, loc=loc, ip=ip), 8, loc=loc, ip=ip
    )


@dsl_user_op
def u4_x16_to_bf16x16_bias128(
    w_lo: object,
    w_hi: object,
    shape: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Unpack two ``Uint32`` words (16 contiguous 4-bit nibbles) into a
    ``shape``-shaped 16-element ``BFloat16`` ``TensorSSA`` of exact ``(128.0 + nibble)``."""
    words = _u4_bias128_i32_words(w_lo, loc=loc, ip=ip) + _u4_bias128_i32_words(
        w_hi, loc=loc, ip=ip
    )
    return _i32_words_to_bf16_ssa(words, shape, loc=loc, ip=ip)


def _e4m3_word_to_f32_vals(
    w: object,
    *,
    loc: object = None,
    ip: object = None,
) -> list[object]:
    """Convert one 32-bit word of 4 ``Float8E4M3FN`` values to 4 ``Float32``
    IR values via ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16``."""
    f32 = T.f32()
    vals: list[object] = []
    for half in (0, 1):
        pair = _ptx_asm(
            cast("Any", ir).Type.parse("!llvm.struct<(f32, f32)>"),
            [w],
            "{\n\t.reg .b16 b<2>;\n\t.reg .b32 h32;\n\t.reg .b16 h<2>;\n\t"
            "mov.b32 {b0, b1}, $2;\n\t"
            f"cvt.rn.f16x2.e4m3x2 h32, b{half};\n\t"
            "mov.b32 {h0, h1}, h32;\n\t"
            "cvt.f32.f16 $0, h0;\n\t"
            "cvt.f32.f16 $1, h1;\n\t}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        vals.extend(
            (
                llvm.extractvalue(f32, pair, [0], loc=loc, ip=ip),
                llvm.extractvalue(f32, pair, [1], loc=loc, ip=ip),
            )
        )
    return vals


@dsl_user_op
def e4m3x8_to_f32x8(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert an 8-element ``Float8E4M3FN`` ``TensorSSA`` to bit-exact
    ``Float32`` (preserving NaN and all subnormals) via ``cvt.rn.f16x2.e4m3x2``
    and ``cvt.f32.f16``."""
    x_ssa = cast("cute.TensorSSA", x)
    w0, w1 = _tensorssa_to_i32_words(x_ssa, 2, loc=loc, ip=ip)
    f32_vals = [
        *_e4m3_word_to_f32_vals(w0, loc=loc, ip=ip),
        *_e4m3_word_to_f32_vals(w1, loc=loc, ip=ip),
    ]
    vec = vector.from_elements(_vec_type([8], T.f32()), f32_vals, loc=loc, ip=ip)
    # pyrefly: ignore [unexpected-keyword]
    return cute.TensorSSA(vec, (8,), dtype=Float32, loc=loc, ip=ip)


@dsl_user_op
def e4m3x16_to_f32x16(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert a 16-element ``Float8E4M3FN`` ``TensorSSA`` (one TMEM-A K-group)
    to bit-exact ``Float32`` via ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16``."""
    x_ssa = cast("cute.TensorSSA", x)
    words = _tensorssa_to_i32_words(x_ssa, 4, loc=loc, ip=ip)
    f32_vals: list[object] = []
    for w in words:
        f32_vals.extend(_e4m3_word_to_f32_vals(w, loc=loc, ip=ip))
    vec = vector.from_elements(_vec_type([16], T.f32()), f32_vals, loc=loc, ip=ip)
    # pyrefly: ignore [unexpected-keyword]
    return cute.TensorSSA(vec, x_ssa.shape, dtype=Float32, loc=loc, ip=ip)


@dsl_user_op
def f32x8_to_bf16x8(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert an 8-element ``Float32`` ``TensorSSA`` to ``BFloat16`` using
    packed ``cvt.rn.bf16x2.f32`` (4 instructions for 8 elements)."""
    x_ssa = cast("cute.TensorSSA", x)
    i32 = T.i32()
    x_ir = x_ssa.ir_value(loc=loc, ip=ip)
    outs: list[object] = []
    for i in range(4):
        f0 = vector.extract(x_ir, [], [2 * i], loc=loc, ip=ip)
        f1 = vector.extract(x_ir, [], [2 * i + 1], loc=loc, ip=ip)
        # Note: cvt.rn.bf16x2.f32 d, a, b puts b in low 16 bits and a in high 16 bits.
        outs.append(
            _ptx_asm(
                i32,
                [f1, f0],
                "cvt.rn.bf16x2.f32 $0, $1, $2;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )
    return _i32_words_to_bf16_ssa(outs, 8, loc=loc, ip=ip)


@dsl_user_op
def ldsm_x2_trans_b8(
    addr: object,
    *,
    loc: object = None,
    ip: object = None,
) -> tuple[object, object, object, object]:
    """Warp-level ``ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8`` loading
    two 16x16 8-bit MN-major tiles from SW128 SMEM into four 32-bit transposed
    K-contiguous registers per thread."""
    i32 = T.i32()
    res = llvm.inline_asm(
        cast("Any", ir).Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [Int32(cast("int", addr)).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def i8x4_word_to_bf16x4(
    w_in: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert one 32-bit word holding 4 ``Int8`` values to exact ``BFloat16``
    using SM100 ``cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2``."""
    i32 = T.i32()
    w = Int32(cast("int", w_in)).ir_value(loc=loc, ip=ip)
    outs = [
        _ptx_asm(
            i32,
            [w],
            "{\n\t.reg .b16 q<2>;\n\t.reg .b16 sc;\n\t"
            "mov.b32 {q0, q1}, $1;\n\tmov.b16 sc, 0x8585;\n\t"
            f"cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2 $0, q{half}, sc;\n\t}}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
        for half in (0, 1)
    ]
    return _i32_words_to_bf16_ssa(outs, 4, loc=loc, ip=ip)


@dsl_user_op
def e4m3x4_word_to_f32x4(
    w_in: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cute.TensorSSA:
    """Convert one 32-bit word holding 4 ``Float8E4M3FN`` values to exact
    ``Float32`` via ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16``."""
    w = Int32(cast("int", w_in)).ir_value(loc=loc, ip=ip)
    f32_vals = _e4m3_word_to_f32_vals(w, loc=loc, ip=ip)
    vec = vector.from_elements(_vec_type([4], T.f32()), f32_vals, loc=loc, ip=ip)
    # pyrefly: ignore [unexpected-keyword]
    return cute.TensorSSA(vec, (4,), dtype=Float32, loc=loc, ip=ip)


@dsl_user_op
def bf16x4_to_i32x2(
    x: object,
    *,
    loc: object = None,
    ip: object = None,
) -> tuple[object, object]:
    """Pack a 4-element ``Float32`` or ``BFloat16`` ``TensorSSA`` into two
    32-bit ``BFloat16x2`` words for ``tcgen05.st.16x256b.x2``."""
    x_ssa = cast("cute.TensorSSA", x)
    i32 = T.i32()
    if const_expr(x_ssa.dtype is Float32):
        x_ir = x_ssa.ir_value(loc=loc, ip=ip)
        outs = []
        for i in range(2):
            f0 = vector.extract(x_ir, [], [2 * i], loc=loc, ip=ip)
            f1 = vector.extract(x_ir, [], [2 * i + 1], loc=loc, ip=ip)
            outs.append(
                _ptx_asm(
                    i32,
                    [f1, f0],
                    "cvt.rn.bf16x2.f32 $0, $1, $2;",
                    "=r,f,f",
                    loc=loc,
                    ip=ip,
                )
            )
        return (Int32(outs[0]), Int32(outs[1]))
    w0, w1 = _tensorssa_to_i32_words(x_ssa.to(BFloat16), 2, loc=loc, ip=ip)
    return (Int32(w0), Int32(w1))


@dsl_user_op
def tmem_st_16x256b_x2(
    taddr: object,
    r0: object,
    r1: object,
    r2: object,
    r3: object,
    r4: object,
    r5: object,
    r6: object,
    r7: object,
    *,
    loc: object = None,
    ip: object = None,
) -> None:
    """Warp-level ``tcgen05.st.sync.aligned.16x256b.x2.b32`` writing two
    16x8-column TMEM fragments (16 rows x 32 bf16s) directly from 8 registers."""
    args = [
        Int32(cast("int", v)).ir_value(loc=loc, ip=ip)
        for v in (taddr, r0, r1, r2, r3, r4, r5, r6, r7)
    ]
    llvm.inline_asm(
        None,
        args,
        "tcgen05.st.sync.aligned.16x256b.x2.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
