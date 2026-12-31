# pyrefly: ignore-errors
"""Device helpers of ``cute_compensated_sums`` (``compensated_sums.py`` has
the rewrite and the argument): an fp64 sum of fp32 terms held in three fp32
registers.

``cs_add`` adds one term: two error-free additions (Knuth's TwoSum, six
fp32 operations each) and a plain one, thirteen fp32 instructions and no
branch.  With ``s = fl(hi + t)`` the first yields the ``e`` with
``s + e == hi + t`` exactly, the second adds ``e`` to ``lo`` the same way
and the third adds what that left to ``ll``.

The additions are written with their rounding mode (``add.rn.f32``): the
assembler never merges such an instruction with a multiplication, and a
term is often a product.  ``fl(hi + a * b)`` taken as one fused
multiply-add is not ``fl(hi + t)``, and the errors read back from it would
be those of another sum.
"""

from __future__ import annotations

import cutlass
from cutlass._mlir.dialects import arith
from cutlass.cutlass_dsl import dsl_user_op

from .device.ptx import ptx_op

_F32 = cutlass.Float32

# The exponent field of an fp32 number: all ones in an infinity or a NaN.
_EXPONENT = 0x7F800000

cs_add = ptx_op(
    "cs_add",
    # Every operand is read before the first result is written: a result
    # may be given the register of an operand.
    "{ .reg .f32 s, p, q, e, w, f; "
    "add.rn.f32 s, $3, $6; "
    "sub.rn.f32 p, s, $3; "
    "sub.rn.f32 q, s, p; "
    "sub.rn.f32 q, $3, q; "
    "sub.rn.f32 p, $6, p; "
    "add.rn.f32 e, q, p; "
    "add.rn.f32 w, $4, e; "
    "sub.rn.f32 p, w, $4; "
    "sub.rn.f32 q, w, p; "
    "sub.rn.f32 q, $4, q; "
    "sub.rn.f32 p, e, p; "
    "add.rn.f32 f, q, p; "
    "add.rn.f32 f, $5, f; "
    "mov.f32 $0, s; mov.f32 $1, w; mov.f32 $2, f; }",
    (_F32, _F32, _F32, _F32),
    (_F32, _F32, _F32),
    side_effects=False,
    memory=False,
    doc=(
        "``(hi, lo, ll)`` with the fp32 term ``t`` added: ``hi`` the fp32 "
        "sum, ``lo`` the sum of its rounding errors, ``ll`` that of the "
        "errors of ``lo``.  Operands ``hi, lo, ll, t``."
    ),
)


def _not_finite(value: cutlass.Float32) -> cutlass.Boolean:
    bits = cutlass.Uint32(value.bitcast(cutlass.Uint32)) & cutlass.Uint32(_EXPONENT)
    return bits == cutlass.Uint32(_EXPONENT)


def cs_not_finite(
    hi: cutlass.Float32, lo: cutlass.Float32, ll: cutlass.Float32
) -> cutlass.Boolean:
    """Whether one of the three registers is an infinity or a NaN.  ``hi``,
    the running fp32 sum, stays one once it is: a term was not finite, or
    the partial sums left fp32.  ``lo`` and ``ll`` are NaNs beside a finite
    ``hi`` where an error-free addition passed through an infinity: with
    ``hi = -3 * 2**103`` and the largest fp32 number as the term, the sum
    is finite and ``s - hi`` rounds to ``2**128``."""
    return _not_finite(hi) | _not_finite(lo) | _not_finite(ll)


@dsl_user_op
def cs_total(
    hi: cutlass.Float32,
    lo: cutlass.Float32,
    ll: cutlass.Float32,
    *,
    loc: object = None,
    ip: object = None,
) -> cutlass.Float64:
    """The three registers as one fp64 value: the widenings are exact and
    the two additions round once each.

    Where both errors are zero the value is ``hi`` itself.  A window whose
    terms are all ``-0.0`` leaves ``hi`` at the ``-0.0`` it starts from and
    the errors at ``+0.0``, and the additions would return ``+0.0`` for it
    where the fp64 statements add ``-0.0`` to their accumulator."""
    total = (cutlass.Float64(hi) + cutlass.Float64(lo)) + cutlass.Float64(ll)
    exact = (lo == _F32(0.0)) & (ll == _F32(0.0))
    return cutlass.Float64(
        arith.select(
            cutlass.Boolean(exact).ir_value(loc=loc, ip=ip),
            cutlass.Float64(hi).ir_value(loc=loc, ip=ip),
            cutlass.Float64(total).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )
