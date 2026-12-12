"""``torch.hypot`` for CuTe codegen, as eager's CUDA kernel computes it.

Called during ``@cute.kernel`` tracing (plain Python), so no ``@cute.jit``
wrapper is needed.

Eager calls the CUDA math library's ``hypotf`` and ``hypot``, and CuTe DSL
has no ``hypot``.  The two functions below are those routines step by step
(libdevice's ``__nv_hypotf``, compiled as nvcc compiles it: no flush to zero
and a correctly rounded square root, and ``__nv_hypot``), so a kernel's
result is eager's bit for bit:

* both operands are scaled by one power of two, taken from the exponent of
  the larger, so that neither square overflows or underflows;
* the sum of the squares is one fma, of the larger operand's square and the
  rounded square of the smaller;
* fp32 takes the correctly rounded square root; fp64 multiplies the sum by
  an approximate reciprocal square root that one correction step refines;
* the larger operand is the result when the smaller is zero, and an
  infinite operand gives infinity also next to a NaN.

The multiplies are explicit ``mul.rn`` instructions, like the fma and the
square root: no step is left to what the device compiler contracts.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

from .inline_asm_helpers import inline_asm_elementwise

_NEAREST = cute.math.RoundingMode.NEAREST_EVEN


def _select(
    condition: cutlass.Boolean, if_value: cutlass.Numeric, else_value: cutlass.Numeric
) -> cutlass.Numeric:
    return type(else_value)(cutlass.select_(condition, if_value, else_value))


def _hypot_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Numeric:
    one = 0x3F800000
    a_bits = cute.math.abs(a).bitcast(cutlass.Int32)
    b_bits = cute.math.abs(b).bitcast(cutlass.Int32)
    # The magnitudes ordered by their bits, as signed integers like the
    # library's: a NaN is the larger operand.
    small_bits = _select(a_bits < b_bits, a_bits, b_bits)
    large_bits = _select(a_bits < b_bits, b_bits, a_bits)
    small = small_bits.bitcast(cutlass.Float32)
    large = large_bits.bitcast(cutlass.Float32)
    # The larger operand's exponent, its low two bits cleared, plus one.
    exponent = (large_bits & cutlass.Int32(-0x2000000)) - cutlass.Int32(one - 0x800000)
    scale = (cutlass.Int32(one) - exponent).bitcast(cutlass.Float32)
    unscale = (cutlass.Int32(one) + exponent).bitcast(cutlass.Float32)
    small_scaled = cute.math.mul(small, scale, rounding=_NEAREST)
    large_scaled = cute.math.mul(large, scale, rounding=_NEAREST)
    squares = cute.math.fma(
        large_scaled,
        large_scaled,
        cute.math.mul(small_scaled, small_scaled, rounding=_NEAREST),
        rounding=_NEAREST,
    )
    result = cute.math.mul(
        cute.math.sqrt(squares, rounding=_NEAREST), unscale, rounding=_NEAREST
    )
    result = _select(small == cutlass.Float32(0.0), large, result)
    infinity = cutlass.Int32(0x7F800000)
    return _select(small_bits == infinity, small, result)


def _hypot_f64(a: cutlass.Float64, b: cutlass.Float64) -> cutlass.Numeric:
    one = 0x3FF0000000000000
    # Ordered as unsigned integers like the library's: ``abs.f64`` passes a
    # NaN through with its sign, and it is the larger operand here too.
    a_bits = cute.math.abs(a).bitcast(cutlass.Uint64)
    b_bits = cute.math.abs(b).bitcast(cutlass.Uint64)
    small_bits = _select(a_bits < b_bits, a_bits, b_bits)
    large_bits = _select(a_bits < b_bits, b_bits, a_bits)
    small = small_bits.bitcast(cutlass.Float64)
    large = large_bits.bitcast(cutlass.Float64)
    # The larger operand's exponent, its low two bits cleared, plus one.
    exponent = (large_bits & cutlass.Uint64(0xFFC0000000000000)) - cutlass.Uint64(
        one - 0x10000000000000
    )
    scale = (cutlass.Uint64(one) - exponent).bitcast(cutlass.Float64)
    unscale = (cutlass.Uint64(one) + exponent).bitcast(cutlass.Float64)
    small_scaled = cute.math.mul(small, scale, rounding=_NEAREST)
    large_scaled = cute.math.mul(large, scale, rounding=_NEAREST)
    squares = cute.math.fma(
        large_scaled,
        large_scaled,
        cute.math.mul(small_scaled, small_scaled, rounding=_NEAREST),
        rounding=_NEAREST,
    )
    # The largest finite double in place of an infinite or NaN sum, for the
    # reciprocal square root only: the product below takes the sum itself.
    largest = cutlass.Uint64(0x7FEFFFFFFFFFFFFF).bitcast(cutlass.Float64)
    finite = _select(squares < largest, squares, largest)
    estimate = cutlass.Float64(
        inline_asm_elementwise(
            (finite,),
            asm="rsqrt.approx.ftz.f64 $0, $1;",
            constraints="=d,d",
            dtype=cutlass.Float64,
            is_pure=True,
        )
    )
    # One correction step: with e = 1 - finite * estimate**2, the reciprocal
    # square root is estimate * (1 + e / 2 + 3 * e**2 / 8).
    error = cute.math.fma(
        finite,
        -cute.math.mul(estimate, estimate, rounding=_NEAREST),
        cutlass.Float64(1.0),
        rounding=_NEAREST,
    )
    reciprocal = cute.math.fma(
        cute.math.fma(
            cutlass.Float64(0.375), error, cutlass.Float64(0.5), rounding=_NEAREST
        ),
        cute.math.mul(error, estimate, rounding=_NEAREST),
        estimate,
        rounding=_NEAREST,
    )
    result = cute.math.mul(
        cute.math.mul(squares, reciprocal, rounding=_NEAREST),
        unscale,
        rounding=_NEAREST,
    )
    result = _select(small == cutlass.Float64(0.0), large, result)
    # An infinite smaller operand, or a NaN one (both operands are NaN then).
    infinity = cutlass.Uint64(0x7FF0000000000000)
    return _select(small_bits >= infinity, small, result)


def hypot(a: cutlass.Numeric, b: cutlass.Numeric) -> cutlass.Numeric:
    """``sqrt(a * a + b * b)`` of two Float32 or two Float64 values, as the
    CUDA math library's ``hypotf`` and ``hypot`` round it."""
    if isinstance(a, cutlass.Float64):
        return _hypot_f64(a, b)  # pyrefly: ignore[bad-argument-type]
    return _hypot_f32(a, b)  # pyrefly: ignore[bad-argument-type]
