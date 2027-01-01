"""Packed f32x2 epilogue helpers for CuTe-generated tcgen05 epilogues."""

from __future__ import annotations

from itertools import starmap
import math
import struct
from typing import TYPE_CHECKING
from typing import cast

from cutlass import BFloat16
from cutlass import Float32
from cutlass import Int32
from cutlass import Uint32
from cutlass import const_expr
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import vector
import cutlass.cute as cute
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op

from helion.language._gelu_tanh_approx import GELU_ERF_INV_SQRT2
from helion.language._gelu_tanh_approx import GELU_TANH_APPROX_CUBIC
from helion.language._gelu_tanh_approx import GELU_TANH_APPROX_KAPPA

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._mlir_compat import ir

# Heuristic compile-time cap: the target tcgen05 epilogue fragments are
# well below this, while larger pointwise tiles should avoid thousands
# of Python-unrolled MLIR ops.
_PACKED_MAX_UNROLLED_ELEMENTS = 512
# Process 4 packed f32x2 pairs (8 fp32 values) op-major at a time: the SM100
# epilogue runs one warp per SMSP, so interleaving 4 independent FFMA2/MUFU
# chains hides pipe latency without inflating live register pressure.
_PACKED_CHUNK_PAIRS = 4

_LOG2_E = math.log2(math.e)
_SILU_DIV_SCALE_THRESHOLD = float.fromhex("0x1.0p+126")

# Fast-math GELU (erf form) 3-term minimax tanh approximation:
#   x2 = min(x^2, 20.0)
#   gelu(x) ~= 0.5 * x * (1 + tanh.approx(x * (c1 + x2 * (c3 + c5 * x2))))
# Clamping x^2 to 20.0 keeps the quartic strictly positive for all finite and
# infinite inputs (no large-|x| sign flip, preserves -0.0, +-inf, NaN) while
# holding max |error| <= 3.0e-5 vs fp64 gelu_erf (vs 4.7e-4 for standard
# gelu_tanh) at the cost of a single MUFU tanh.approx.f32.
_GELU_ERF_FAST_C1 = 0.797457904
_GELU_ERF_FAST_C3 = 0.0370509493
_GELU_ERF_FAST_C5 = -0.0003588524
_GELU_ERF_FAST_X2_MAX_HEX = "0f41A00000"  # 20.0f

# Libdevice ``__nv_erff`` exact polynomial coefficients (CUDA 13.2 / sm_100; those of
# 13.0 differ):
#   |x| >= ERF_THR: copysign(1 - ex2(-|x + x * P_big(|x|)|), x)
#   |x| <  ERF_THR: x + x * P_small(x^2)
# Evaluating both branches in packed f32x2 FFMA2 and selecting per lane matches
# ``cute.math.erf`` bit for bit (0 ULP) across FP32, NaN, and +-inf.
_ERF_THR = 1.003758430480957
_ERF_BIG = (
    6.7848181060981e-05,
    -0.0009299388038925827,
    0.006954224780201912,
    -0.03752800449728966,
    0.1566874235868454,
    0.9144431948661804,
    0.6287218928337097,
)
_ERF_SMALL = (
    6.749860040144995e-05,
    -0.0007647646707482636,
    0.005143017042428255,
    -0.026827244088053703,
    0.11282869428396225,
    -0.3761255741119385,
    0.12837916612625122,
)

# Libdevice ``__nv_tanhf`` exact arithmetic (CUDA 13 / sm_100), t = |x|:
#   t >= TANH_THR: copysign(1 - 2 * rcp(ex2(t * 2*log2(e)) + 1), x)
#   t <  TANH_THR: x + x * (x^2 * Q(x^2) + 0.0)
# matches ``cute.math.tanh`` bit for bit (0 ULP) across FP32, NaN, and +-inf.
# Libdevice also returns 1.0 from t = 9.010913848876953 on, where the first form
# rounds to it anyway.
_TANH_K = 2.885390043258667
_TANH_THR = 0.6000000238418579
_TANH_Q = (
    0.01573968306183815,
    -0.05230396240949631,
    0.13315297663211823,
    -0.33332768082618713,
)


# Libdevice ``__nv_log1pf`` exact polynomial and range-reduction constants
# (CUDA 13 / sm_100): branchless packed f32x2 evaluation matches
# ``cute.math.log1p`` bit for bit (0 ULP) across FP32, -1.0, -0.0, NaN, +-inf.
def _f32_hex(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


_LOG1P_COEFFS = tuple(
    _f32_hex(bits)
    for bits in (
        0xBD39BF78,
        0x3DD80012,
        0xBE0778E0,
        0x3E146475,
        0xBE2A68DD,
        0x3E4CAF9E,
        0xBE800042,
        0x3EAAAAE6,
        0xBF000000,
    )
)
_LOG1P_LN2 = _f32_hex(0x3F317218)
_LOG1P_TWO_M23 = _f32_hex(0x34000000)

_F32Pair = tuple[Float32, Float32]


def _copysign_f32_ptx(
    mag: Float32,
    sign: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    """Single-instruction ``copysign.f32`` (lowers to ``LOP3.LUT``).

    Using PTX ``copysign.f32`` instead of ``cute.math.copysign`` prevents NVVM
    from commuting a trailing ``cvt.rn.bf16.f32`` ahead of the sign copy (which
    otherwise lowers to a multi-instruction ``PRMT``/``HFMA2.BF16_V2`` sequence).
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [sign.ir_value(loc=loc, ip=ip), mag.ir_value(loc=loc, ip=ip)],
            "copysign.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _add_one_rz_f32(
    x: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "add.rz.f32 $0, $1, 0f3F800000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _log1p_special_f32(
    x: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, 0f7F800000, 0f7F800000;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _exp_f32x2_parts_ptx(
    x0: Float32,
    x1: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> tuple[Float32, Float32, Float32, Float32]:
    """``(p0, p1, s0, s1)`` with ``p_i * s_i`` bit-identical to
    ``cute.math.exp(x_i)`` (CUDA 13 libdevice ``__nv_expf`` with packed
    ``f32x2`` FMAs). Kept inline here so ``epilogue_helpers`` stays a leaf
    helper module for flash/grouped host-wrapper cache dependencies."""
    res_ty = llvm.StructType.get_literal(  # pyrefly: ignore[missing-attribute]
        [T.f32(), T.f32(), T.f32(), T.f32()]
    )
    packed = llvm.inline_asm(
        res_ty,
        [x0.ir_value(loc=loc, ip=ip), x1.ir_value(loc=loc, ip=ip)],
        "{.reg .f32 t0, t1, n0, n1, r0, r1, c1, half, k252, kmag, kpos, l2e, c2;"
        " .reg .b64 x, t, n, nt, r, kk252, kkmag, kkpos, ll2e, cc2;"
        " mov.b32 c1, 0f3BBB989D; mov.b32 half, 0f3F000000;"
        " mov.b32 k252, 0f437C0000; mov.b32 kmag, 0f4B400001;"
        " mov.b32 kpos, 0f4B40007F; mov.b32 l2e, 0f3FB8AA3B; mov.b32 c2, 0f32A57060;"
        " fma.rn.f32 t0, $4, c1, half; cvt.sat.f32.f32 t0, t0;"
        " fma.rn.f32 t1, $5, c1, half; cvt.sat.f32.f32 t1, t1;"
        " mov.b64 t, {t0, t1}; mov.b64 x, {$4, $5};"
        " mov.b64 kk252, {k252, k252}; mov.b64 kkmag, {kmag, kmag};"
        " mov.b64 kkpos, {kpos, kpos}; mov.b64 ll2e, {l2e, l2e}; mov.b64 cc2, {c2, c2};"
        " fma.rm.f32x2 n, t, kk252, kkmag; sub.rn.f32x2 nt, kkpos, n;"
        " fma.rn.f32x2 r, x, ll2e, nt; fma.rn.f32x2 r, x, cc2, r;"
        " mov.b64 {n0, n1}, n; shl.b32 $2, n0, 23; shl.b32 $3, n1, 23;"
        " mov.b64 {r0, r1}, r; ex2.approx.ftz.f32 $0, r0; ex2.approx.ftz.f32 $1, r1;}",
        "=f,=f,=f,=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), packed, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), packed, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), packed, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), packed, [3], loc=loc, ip=ip)),
    )


def _rcp_approx_ftz_impl(
    x: object,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(x).ir_value(  # pyrefly: ignore[bad-argument-type]
                    loc=loc, ip=ip
                )
            ],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _select_f32(
    pred: object,
    a: Float32,
    b: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        arith.select(
            pred.ir_value(loc=loc, ip=ip),  # type: ignore[attr-defined]
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


def _apply_packed_f32x2(
    x: Float32 | cute.TensorSSA,
    chunk_fn: Callable[[list[_F32Pair]], list[_F32Pair]],
    scalar_fallback: Callable[[Float32 | cute.TensorSSA], Float32 | cute.TensorSSA],
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32 | cute.TensorSSA:
    """Apply ``chunk_fn`` op-major over chunks of packed ``f32x2`` pairs."""
    if const_expr(not isinstance(x, cute.TensorSSA)):
        return scalar_fallback(x)

    # pyrefly does not narrow through ``const_expr``; the runtime guard
    # above keeps the generated path on TensorSSA values only.
    x_tensor = cast("cute.TensorSSA", x)
    element_count = cute.size(x_tensor.shape)
    if const_expr(
        x_tensor.dtype is not Float32
        or element_count < 2
        or element_count % 2 != 0
        or element_count > _PACKED_MAX_UNROLLED_ELEMENTS
    ):
        return scalar_fallback(x_tensor)

    pair_count = element_count // 2
    values: list[Float32] = []
    for base in range(0, pair_count, _PACKED_CHUNK_PAIRS):
        end = min(base + _PACKED_CHUNK_PAIRS, pair_count)
        chunk: list[_F32Pair] = [
            (x_tensor[2 * i], x_tensor[2 * i + 1]) for i in range(base, end)
        ]
        for out0, out1 in chunk_fn(chunk):
            values.extend((out0, out1))

    vec = vector.from_elements(
        T.vector(element_count, T.f32()),
        tuple(value.ir_value(loc=loc, ip=ip) for value in values),
        loc=loc,
        ip=ip,
    )
    # pyrefly: ignore [unexpected-keyword]
    return cute.TensorSSA(vec, x_tensor.shape, dtype=Float32, loc=loc, ip=ip)


def _horner_chunk(u: list[_F32Pair], coeffs: tuple[float, ...]) -> list[_F32Pair]:
    c0, c1 = coeffs[0], coeffs[1]
    res = [cute.arch.fma_packed_f32x2(p, (c0, c0), (c1, c1)) for p in u]
    for ci in coeffs[2:]:
        res = [
            cute.arch.fma_packed_f32x2(r, p, (ci, ci))
            for r, p in zip(res, u, strict=True)
        ]
    return res


def _erf_libdevice_chunk(
    xs: list[_F32Pair],
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> list[_F32Pair]:
    ts = [(cute.math.abs(x0), cute.math.abs(x1)) for x0, x1 in xs]
    ss = [cute.arch.mul_packed_f32x2(p, p) for p in xs]
    big_poly = _horner_chunk(ts, _ERF_BIG)
    big_arg = [
        cute.arch.fma_packed_f32x2(bp, x, x) for bp, x in zip(big_poly, xs, strict=True)
    ]
    big_exp = [
        (
            cute.math.exp2(-cute.math.abs(b0), approx=True, ftz=True),
            cute.math.exp2(-cute.math.abs(b1), approx=True, ftz=True),
        )
        for b0, b1 in big_arg
    ]
    big_mag = [cute.arch.add_packed_f32x2((-e0, -e1), (1.0, 1.0)) for e0, e1 in big_exp]
    big = [
        (
            _copysign_f32_ptx(m0, x0, loc=loc, ip=ip),
            _copysign_f32_ptx(m1, x1, loc=loc, ip=ip),
        )
        for (m0, m1), (x0, x1) in zip(big_mag, xs, strict=True)
    ]
    small_poly = _horner_chunk(ss, _ERF_SMALL)
    small = [
        cute.arch.fma_packed_f32x2(sp, x, x)
        for sp, x in zip(small_poly, xs, strict=True)
    ]
    return [
        (
            _select_f32(t0 >= _ERF_THR, b0, s0, loc=loc, ip=ip),
            _select_f32(t1 >= _ERF_THR, b1, s1, loc=loc, ip=ip),
        )
        for (t0, t1), (b0, b1), (s0, s1) in zip(ts, big, small, strict=True)
    ]


def _tanh_libdevice_chunk(
    xs: list[_F32Pair],
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> list[_F32Pair]:
    ts = [(cute.math.abs(x0), cute.math.abs(x1)) for x0, x1 in xs]
    ss = [cute.arch.mul_packed_f32x2(x, x) for x in xs]
    tks = [cute.arch.mul_packed_f32x2(t, (_TANH_K, _TANH_K)) for t in ts]
    es = [
        (
            cute.math.exp2(k0, approx=True, ftz=True),
            cute.math.exp2(k1, approx=True, ftz=True),
        )
        for k0, k1 in tks
    ]
    ds = [cute.arch.add_packed_f32x2(e, (1.0, 1.0)) for e in es]
    rs = [
        (
            cute.math.rcp(d0, approx=True, ftz=True),
            cute.math.rcp(d1, approx=True, ftz=True),
        )
        for d0, d1 in ds
    ]
    big_mag = [cute.arch.fma_packed_f32x2(r, (-2.0, -2.0), (1.0, 1.0)) for r in rs]
    big = [
        (
            _copysign_f32_ptx(m0, x0, loc=loc, ip=ip),
            _copysign_f32_ptx(m1, x1, loc=loc, ip=ip),
        )
        for (m0, m1), (x0, x1) in zip(big_mag, xs, strict=True)
    ]
    # ``x^2 * Q(x^2)`` is -0.0 for a zero, and adding 0.0 keeps the zero's sign in
    # ``x + x * (...)``.  From its bits: the DSL's cache of constants does not tell
    # 0.0 from a -0.0 of the kernel.
    zero_bits = Int32(0).ir_value(loc=loc, ip=ip)
    zero = Float32(arith.bitcast(T.f32(), zero_bits, loc=loc, ip=ip))
    qs = _horner_chunk(ss, _TANH_Q)
    qss = [
        cute.arch.fma_packed_f32x2(q, s, (zero, zero))
        for q, s in zip(qs, ss, strict=True)
    ]
    small = [cute.arch.fma_packed_f32x2(q, x, x) for q, x in zip(qss, xs, strict=True)]
    return [
        (
            _select_f32(t0 >= _TANH_THR, b0, s0, loc=loc, ip=ip),
            _select_f32(t1 >= _TANH_THR, b1, s1, loc=loc, ip=ip),
        )
        for (t0, t1), (b0, b1), (s0, s1) in zip(ts, big, small, strict=True)
    ]


def _log1p_libdevice_chunk(
    xs: list[_F32Pair],
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> list[_F32Pair]:
    def _bitcast_i32(v: Float32) -> Int32:
        return Int32(arith.bitcast(T.i32(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))

    def _bitcast_f32(v: Int32) -> Float32:
        return Float32(
            arith.bitcast(T.f32(), v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        )

    def _reduce_lane(xv: Float32) -> tuple[Int32, Float32, Float32]:
        u = _add_one_rz_f32(xv, loc=loc, ip=ip)
        eb = (_bitcast_i32(u) - Int32(1061158912)) & Int32(-8388608)
        x_scaled = _bitcast_f32(_bitcast_i32(xv) - eb)
        c_scaled = _bitcast_f32(Int32(1082130432) - eb)
        return eb, x_scaled, c_scaled

    reds = [(_reduce_lane(x0), _reduce_lane(x1)) for x0, x1 in xs]
    gs = [
        cute.arch.fma_packed_f32x2((r0[2], r1[2]), (0.25, 0.25), (-1.0, -1.0))
        for r0, r1 in reds
    ]
    fs = [
        cute.arch.add_packed_f32x2(g, (r0[1], r1[1]))
        for g, (r0, r1) in zip(gs, reds, strict=True)
    ]
    ks = [
        cute.arch.mul_packed_f32x2(
            (Float32(r0[0]), Float32(r1[0])), (_LOG1P_TWO_M23, _LOG1P_TWO_M23)
        )
        for r0, r1 in reds
    ]
    ps = _horner_chunk(fs, _LOG1P_COEFFS)
    fps = list(starmap(cute.arch.mul_packed_f32x2, zip(fs, ps, strict=True)))
    polys = [
        cute.arch.fma_packed_f32x2(fp, f, f) for fp, f in zip(fps, fs, strict=True)
    ]
    raw = [
        cute.arch.fma_packed_f32x2(k, (_LOG1P_LN2, _LOG1P_LN2), poly)
        for k, poly in zip(ks, polys, strict=True)
    ]

    zero = Float32(0.0)
    u_inf = Uint32(2139095040)
    i_neg_one = Int32(-1082130432)

    def _fixup_lane(xv: Float32, rv: Float32) -> Float32:
        xb = _bitcast_i32(xv)
        u_lt = (
            Uint32(arith.bitcast(T.i32(), xv.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))
            < u_inf
        )
        s_gt = xb > i_neg_one
        sp = _log1p_special_f32(xv, loc=loc, ip=ip)
        t1 = _select_f32(s_gt, sp, rv, loc=loc, ip=ip)
        # Only -0.0 gets here equal to zero.  ``xv`` stands for its constant,
        # which the DSL's cache of constants does not tell from 0.0.
        t2 = _select_f32(xv == zero, xv, t1, loc=loc, ip=ip)
        return _select_f32(u_lt, rv, t2, loc=loc, ip=ip)

    return [
        (_fixup_lane(x0, r0), _fixup_lane(x1, r1))
        for (x0, x1), (r0, r1) in zip(xs, raw, strict=True)
    ]


@dsl_user_op
def rcp_approx_ftz(
    x: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    """Approximate f32 reciprocal using the native CUDA instruction."""
    return _rcp_approx_ftz_impl(x, loc=loc, ip=ip)


@dsl_user_op
def sigmoid_approx_ftz_f32(
    x: object,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    """FP32 sigmoid with the bare native approximate reciprocal: 0 where the
    sigmoid is subnormal (arguments in about (-88.72, -87.34)), which
    ``torch.sigmoid`` is not (``math_templates.SIGMOID_TEMPLATE``).  Only
    the rank-1 recurrence's gate uses it, a ``fast_math``-only lowering."""
    value = Float32(x)  # pyrefly: ignore[bad-argument-type]
    return _rcp_approx_ftz_impl(
        1.0 + cute.math.exp2(value * -_LOG2_E),
        loc=loc,
        ip=ip,
    )


def _min_x2_cap_f32(
    x2: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [x2.ir_value(loc=loc, ip=ip)],
            f"min.f32 $0, $1, {_GELU_ERF_FAST_X2_MAX_HEX};",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _gelu_erf_exact_expr(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    if const_expr(fastmath):
        if isinstance(x, Float32):
            x2 = _min_x2_cap_f32(x * x, loc=loc, ip=ip)
            arg = x * (
                _GELU_ERF_FAST_C1 + x2 * (_GELU_ERF_FAST_C3 + _GELU_ERF_FAST_C5 * x2)
            )
            return 0.5 * x * (1.0 + cute.math.tanh(arg, fastmath=True))
        xf = x.to(Float32) if x.element_type != Float32 else x
        x2_raw = xf * xf
        x2 = cute.where(x2_raw < 20.0, x2_raw, 20.0)
        arg = xf * (
            _GELU_ERF_FAST_C1 + x2 * (_GELU_ERF_FAST_C3 + _GELU_ERF_FAST_C5 * x2)
        )
        out = 0.5 * xf * (1.0 + cute.math.tanh(arg, fastmath=True))
        return out.to(x.element_type) if x.element_type != Float32 else out
    return 0.5 * x * (1.0 + cute.math.erf(x * GELU_ERF_INV_SQRT2, fastmath=False))


# Direct L_inf fit for ``erf(y) ~= tanh(y * (c1 + y^2 * (c3 + y^2 * c5)))``
# with ``y^2`` capped at 10.0 (``0x41200000``, where ``erf(sqrt(10)) ~= 0.999992``
# and ``tanh(arg) == 1.0`` in FP32 so large ``|y|`` and ``+-inf`` stay exact
# ``+-1.0``). Polynomial-fit error evaluated with exact ``torch.tanh`` in FP32
# vs FP64 ``torch.erf`` over ``[0, 6]`` + ``{10, 100, 1e10, inf}``: max abs
# error ``3.05e-4`` (at ``y ~= 1.74``), max rel error ``3.10e-4`` (for
# ``|y| > 1e-3``); hardware ``tanh.approx.f32`` adds up to its documented
# ``~2^-11`` relative error.
_ERF_FAST_C1 = 1.1283681560242194
_ERF_FAST_C3 = 0.10292296942994913
_ERF_FAST_C5 = -0.000758503302842618
_ERF_FAST_Y2_MAX_HEX = "0f41200000"  # 10.0f


def _min_y2_cap_f32(
    y2: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [y2.ir_value(loc=loc, ip=ip)],
            f"min.f32 $0, $1, {_ERF_FAST_Y2_MAX_HEX};",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def erf_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``erf(x)`` evaluated op-major in packed f32x2.

    ``fastmath=False`` evaluates the exact libdevice ``__nv_erff`` polynomial
    in packed ``f32x2`` (0 ULP vs ``cute.math.erf`` across all FP32, ``-0.0``,
    NaN, and ``+-inf``).  ``fastmath=True`` (opt-in fused-epilogue fast path;
    pointwise ``erf`` keeps ``cute.math.erf(..., fastmath=True)``) evaluates
    the 3-term minimax ``tanh.approx.f32`` approximation directly in ``x``
    (single MUFU op per element; exact-``tanh`` polynomial-fit max abs error
    ``<= 3.05e-4`` at ``|x| ~= 1.74``, max rel error ``<= 3.10e-4`` for
    ``|x| > 1e-3``, exact ``+-1.0`` at ``+-inf``, before ``tanh.approx.f32``'s
    ``~2^-11`` PTX tolerance).
    """

    def _fast_scalar(v: Float32 | cute.TensorSSA) -> Float32 | cute.TensorSSA:
        if isinstance(v, Float32):
            y2 = _min_y2_cap_f32(v * v, loc=loc, ip=ip)
        else:
            y2_raw = v * v
            y2 = cute.where(y2_raw < 10.0, y2_raw, 10.0)
        arg = v * (_ERF_FAST_C1 + y2 * (_ERF_FAST_C3 + _ERF_FAST_C5 * y2))
        return cute.math.tanh(arg, fastmath=True)

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            y2s = [
                (
                    _min_y2_cap_f32(sq0, loc=loc, ip=ip),
                    _min_y2_cap_f32(sq1, loc=loc, ip=ip),
                )
                for sq0, sq1 in (cute.arch.mul_packed_f32x2(p, p) for p in xs)
            ]
            polys = [
                cute.arch.fma_packed_f32x2(
                    y2,
                    (_ERF_FAST_C5, _ERF_FAST_C5),
                    (_ERF_FAST_C3, _ERF_FAST_C3),
                )
                for y2 in y2s
            ]
            polys = [
                cute.arch.fma_packed_f32x2(y2, poly, (_ERF_FAST_C1, _ERF_FAST_C1))
                for y2, poly in zip(y2s, polys, strict=True)
            ]
            args = list(
                starmap(cute.arch.mul_packed_f32x2, zip(xs, polys, strict=True))
            )
            return [
                (
                    cute.math.tanh(a0, fastmath=True),
                    cute.math.tanh(a1, fastmath=True),
                )
                for a0, a1 in args
            ]
        return _erf_libdevice_chunk(xs, loc=loc, ip=ip)

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: (
            _fast_scalar(v)
            if const_expr(fastmath)
            else cute.math.erf(v, fastmath=False)
        ),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def gelu_erf_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """GELU (erf form) with op-major packed f32x2 arithmetic for fp32 TensorSSA.

    ``fastmath`` selects a single-MUFU ``tanh.approx.f32`` minimax polynomial
    (max error < 5e-5 vs fp64 exact GELU); the default computes the exact
    libdevice ``__nv_erff`` polynomial in packed ``f32x2`` (0 ULP vs
    ``cute.math.erf``).
    """

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            x2s = [
                (
                    _min_x2_cap_f32(sq0, loc=loc, ip=ip),
                    _min_x2_cap_f32(sq1, loc=loc, ip=ip),
                )
                for sq0, sq1 in (cute.arch.mul_packed_f32x2(p, p) for p in xs)
            ]
            polys = [
                cute.arch.fma_packed_f32x2(
                    x2,
                    (_GELU_ERF_FAST_C5, _GELU_ERF_FAST_C5),
                    (_GELU_ERF_FAST_C3, _GELU_ERF_FAST_C3),
                )
                for x2 in x2s
            ]
            polys = [
                cute.arch.fma_packed_f32x2(
                    x2, poly, (_GELU_ERF_FAST_C1, _GELU_ERF_FAST_C1)
                )
                for x2, poly in zip(x2s, polys, strict=True)
            ]
            args = list(
                starmap(cute.arch.mul_packed_f32x2, zip(xs, polys, strict=True))
            )
            erfs = [
                (
                    cute.math.tanh(a0, fastmath=True),
                    cute.math.tanh(a1, fastmath=True),
                )
                for a0, a1 in args
            ]
        else:
            scaled = [
                cute.arch.mul_packed_f32x2(p, (GELU_ERF_INV_SQRT2, GELU_ERF_INV_SQRT2))
                for p in xs
            ]
            erfs = _erf_libdevice_chunk(scaled, loc=loc, ip=ip)
        # Preserve ``0.5 * x * (1.0 + erf(x * inv_sqrt2))`` so signed zeros
        # (``-0.0`` and ``x <= -6`` where ``erf == -1``) match eager and the
        # scalar fallback bit for bit.
        half_xs = [cute.arch.mul_packed_f32x2((0.5, 0.5), p) for p in xs]
        one_plus_e = [cute.arch.add_packed_f32x2((1.0, 1.0), e) for e in erfs]
        return list(
            starmap(cute.arch.mul_packed_f32x2, zip(half_xs, one_plus_e, strict=True))
        )

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: _gelu_erf_exact_expr(v, fastmath, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def erf_f32x2(
    a: Float32,
    b: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> _F32Pair:
    """``cute.math.erf`` of two fp32 scalars, bit for bit, with the packed
    arithmetic of :func:`erf_exact_f32x2`."""
    return _erf_libdevice_chunk([(a, b)], loc=loc, ip=ip)[0]


@dsl_user_op
def tanh_f32x2(
    a: Float32,
    b: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> _F32Pair:
    """``cute.math.tanh`` of two fp32 scalars, bit for bit, with the packed
    arithmetic of :func:`tanh_exact_f32x2`."""
    return _tanh_libdevice_chunk([(a, b)], loc=loc, ip=ip)[0]


@dsl_user_op
def tanh_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``tanh`` with op-major packed f32x2 libdevice arithmetic (0 ULP vs
    ``cute.math.tanh``), or ``cute.math.tanh(..., fastmath=True)`` under
    ``fast_math``."""

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            return [
                (
                    cute.math.tanh(x0, fastmath=True),
                    cute.math.tanh(x1, fastmath=True),
                )
                for x0, x1 in xs
            ]
        return _tanh_libdevice_chunk(xs, loc=loc, ip=ip)

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: cute.math.tanh(v, fastmath=fastmath),
        loc=loc,
        ip=ip,
    )


def _gelu_tanh_scalar_expr(
    x: Float32 | cute.TensorSSA, fastmath: bool = False
) -> Float32 | cute.TensorSSA:
    inner = GELU_TANH_APPROX_KAPPA * (x + GELU_TANH_APPROX_CUBIC * (x * x * x))
    return 0.5 * x * (1.0 + cute.math.tanh(inner, fastmath=fastmath))


@dsl_user_op
def gelu_tanh_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """Tanh-approx GELU with op-major packed f32x2 cubic and ``tanh``.

    Preserves PyTorch's exact grouping ``0.5 * x * (1.0 + tanh(kappa *
    (x + 0.044715 * (x * x * x))))`` so signed zeros (e.g. ``-0.0``,
    ``x <= -5.2``) and all finite FP32 results match eager and pointwise
    ``_gelu_tanh_approx`` bit for bit (0 ULP).
    """

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        x2s = [cute.arch.mul_packed_f32x2(p, p) for p in xs]
        x3s = list(starmap(cute.arch.mul_packed_f32x2, zip(x2s, xs, strict=True)))
        inners = [
            cute.arch.fma_packed_f32x2(
                x3, (GELU_TANH_APPROX_CUBIC, GELU_TANH_APPROX_CUBIC), p
            )
            for x3, p in zip(x3s, xs, strict=True)
        ]
        zs = [
            cute.arch.mul_packed_f32x2(
                u, (GELU_TANH_APPROX_KAPPA, GELU_TANH_APPROX_KAPPA)
            )
            for u in inners
        ]
        if const_expr(fastmath):
            ts = [
                (
                    cute.math.tanh(z0, fastmath=True),
                    cute.math.tanh(z1, fastmath=True),
                )
                for z0, z1 in zs
            ]
        else:
            ts = _tanh_libdevice_chunk(zs, loc=loc, ip=ip)
        half_xs = [cute.arch.mul_packed_f32x2((0.5, 0.5), p) for p in xs]
        one_plus_ts = [cute.arch.add_packed_f32x2((1.0, 1.0), t) for t in ts]
        return list(
            starmap(cute.arch.mul_packed_f32x2, zip(half_xs, one_plus_ts, strict=True))
        )

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: _gelu_tanh_scalar_expr(v, fastmath),
        loc=loc,
        ip=ip,
    )


def _silu_div_scalar_expr(
    x: Float32 | cute.TensorSSA, fastmath: bool = False
) -> Float32 | cute.TensorSSA:
    if const_expr(fastmath):
        return x * cute.math.rcp(
            cute.math.exp2(x * -_LOG2_E, fastmath=True) + 1.0,
            approx=True,
            ftz=True,
        )
    return x / (1.0 + cute.math.exp(-x))


@dsl_user_op
def silu_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    exact_div: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``x / (1 + exp(-x))`` evaluated op-major in packed f32x2.

    Without ``fastmath``, computes ``exp(-x)`` via packed
    ``_exp_f32x2_parts_ptx`` and contracts ``p * s + 1.0`` into
    ``fma_packed_f32x2``. Because ``d = 1 + exp(-x) >= 1``, scaling ``x`` and
    ``d`` by ``0.25`` only when ``d > 2**126`` eliminates ``div.full.f32``'s
    dead ``|d| < 2**-126`` scaling while preserving tiny and subnormal
    numerators (``|x| < 2**-124``) and matching ``div.full.f32`` bit for bit
    (under ``exact_div=True`` it keeps ``x / d`` to match ``div.rn.f32``).
    Under ``fastmath``, computes
    ``x * rcp.approx.ftz(ex2.approx.ftz(-x * log2(e)) + 1.0)``.
    """

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            scaled = [cute.arch.mul_packed_f32x2(p, (-_LOG2_E, -_LOG2_E)) for p in xs]
            exps = [
                (
                    cute.math.exp2(s0, fastmath=True),
                    cute.math.exp2(s1, fastmath=True),
                )
                for s0, s1 in scaled
            ]
            denoms = [cute.arch.add_packed_f32x2(e, (1.0, 1.0)) for e in exps]
            rcps = [
                (
                    cute.math.rcp(d0, approx=True, ftz=True),
                    cute.math.rcp(d1, approx=True, ftz=True),
                )
                for d0, d1 in denoms
            ]
            return list(starmap(cute.arch.mul_packed_f32x2, zip(xs, rcps, strict=True)))
        parts = [
            _exp_f32x2_parts_ptx(Float32(-x0), Float32(-x1), loc=loc, ip=ip)
            for x0, x1 in xs
        ]
        denoms = [
            cute.arch.fma_packed_f32x2((p0, p1), (s0, s1), (1.0, 1.0))
            for p0, p1, s0, s1 in parts
        ]
        if const_expr(exact_div):
            return [
                (x0 / d0, x1 / d1)
                for (x0, x1), (d0, d1) in zip(xs, denoms, strict=True)
            ]
        thr = Float32(_SILU_DIV_SCALE_THRESHOLD)
        qtr = Float32(0.25)
        one = Float32(1.0)
        scales = [
            (
                _select_f32(d0 > thr, qtr, one, loc=loc, ip=ip),
                _select_f32(d1 > thr, qtr, one, loc=loc, ip=ip),
            )
            for d0, d1 in denoms
        ]
        d_sc = list(
            starmap(cute.arch.mul_packed_f32x2, zip(denoms, scales, strict=True))
        )
        r_sc = [
            (
                cute.math.rcp(d0, approx=True, ftz=True),
                cute.math.rcp(d1, approx=True, ftz=True),
            )
            for d0, d1 in d_sc
        ]
        x_sc = list(starmap(cute.arch.mul_packed_f32x2, zip(xs, scales, strict=True)))
        return list(starmap(cute.arch.mul_packed_f32x2, zip(x_sc, r_sc, strict=True)))

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: _silu_div_scalar_expr(v, fastmath),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def log1p_f32x2(
    a: Float32,
    b: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> _F32Pair:
    """``cute.math.log1p`` of two fp32 scalars, bit for bit, with the packed
    polynomial of :func:`log1p_exact_f32x2`."""
    return _log1p_libdevice_chunk([(a, b)], loc=loc, ip=ip)[0]


@dsl_user_op
def log1p_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``log1p(x)`` evaluated op-major in branchless packed f32x2 (0 ULP vs
    ``cute.math.log1p``), or ``cute.math.log1p(..., fastmath=True)`` under
    ``fastmath``."""

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            return [
                (
                    cute.math.log1p(x0, fastmath=True),
                    cute.math.log1p(x1, fastmath=True),
                )
                for x0, x1 in xs
            ]
        return _log1p_libdevice_chunk(xs, loc=loc, ip=ip)

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: cute.math.log1p(v, fastmath=fastmath),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def exp_exact_f32x2(
    x: Float32 | cute.TensorSSA,
    fastmath: bool = False,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``exp(x)`` evaluated op-major in packed f32x2 via ``exp_f32x2_parts``
    (0 ULP vs ``cute.math.exp``), or ``ex2.approx(x * log2(e))`` under
    ``fastmath``."""

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        if const_expr(fastmath):
            scaled = [cute.arch.mul_packed_f32x2(p, (_LOG2_E, _LOG2_E)) for p in xs]
            return [
                (
                    cute.math.exp2(s0, fastmath=True),
                    cute.math.exp2(s1, fastmath=True),
                )
                for s0, s1 in scaled
            ]
        parts = [_exp_f32x2_parts_ptx(x0, x1, loc=loc, ip=ip) for x0, x1 in xs]
        # Leave the final p * s as plain scalar multiplies so NVVM can contract
        # exp(v) + c into FFMA identically to scalar cute.math.exp.
        return [(p0 * s0, p1 * s1) for p0, p1, s0, s1 in parts]

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: (
            cute.math.exp2(v * _LOG2_E, fastmath=True)
            if const_expr(fastmath)
            else cute.math.exp(v)
        ),
        loc=loc,
        ip=ip,
    )


def _bf16_roundtrip_f32x2_ptx(
    x0: Float32,
    x1: Float32,
    *,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> _F32Pair:
    """Bit-exact packed ``f32 -> bf16 -> f32`` RNE via ``cvt.rn.bf16x2.f32`` +
    ``prmt.b32``. Halves SM100 XU-pipe ``F2F.BF16.F32`` contention with
    ``MUFU.EX2``/``MUFU.RCP`` compared to scalar ``.to(BFloat16).to(Float32)``."""
    packed = llvm.inline_asm(
        T.i32(),
        [x0.ir_value(loc=loc, ip=ip), x1.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0_bits = llvm.inline_asm(
        T.i32(),
        [packed],
        "prmt.b32 $0, $1, 0, 0x1044;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r1_bits = llvm.inline_asm(
        T.i32(),
        [packed],
        "prmt.b32 $0, $1, 0, 0x3244;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = Float32(
        arith.bitcast(T.f32(), r0_bits, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    r1 = Float32(
        arith.bitcast(T.f32(), r1_bits, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return r0, r1


@dsl_user_op
def rounded_mul_f32x2(
    x: Float32 | cute.TensorSSA,
    y: Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """``x * y`` in packed ``f32x2`` pairs, rounded before the next operation.
    A plain ``x * y + z`` may become one FMA."""

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        return [cute.arch.mul_packed_f32x2(p, (y, y)) for p in xs]

    return _apply_packed_f32x2(
        x, _chunk, lambda v: _chunk([(v, v)])[0][0], loc=loc, ip=ip
    )


@dsl_user_op
def bf16_roundtrip_f32x2(
    x: Float32 | cute.TensorSSA,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32 | cute.TensorSSA:
    """Bit-exact IEEE-754 ``f32 -> bf16 -> f32`` round-to-nearest-even in
    packed ``f32x2`` pairs (matches ``x.to(BFloat16).to(Float32)`` bit-for-bit
    across finite, zero, infinity, subnormal, and NaN bit patterns)."""

    def _chunk(xs: list[_F32Pair]) -> list[_F32Pair]:
        return [_bf16_roundtrip_f32x2_ptx(x0, x1, loc=loc, ip=ip) for x0, x1 in xs]

    return _apply_packed_f32x2(
        x,
        _chunk,
        lambda v: (
            v.to(BFloat16).to(Float32)
            if const_expr(isinstance(v, cute.TensorSSA))
            else Float32(BFloat16(v))
        ),
        loc=loc,
        ip=ip,
    )
