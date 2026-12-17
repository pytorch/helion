"""Triton-backend sympy expression printer.

``HelionTritonPrinter`` customises inductor's ``TritonPrinter``; it is also the
base class for the Cute and Pallas printers
(``helion/_compiler/{cute,pallas}/printer.py``).  Moved out of
``device_function.py`` so each backend owns its own printer.
"""

from __future__ import annotations

import re
from typing import cast

import sympy
from torch._inductor.codegen.triton import TritonPrinter
from torch._inductor.utils import device_supports_fp64
from torch._inductor.virtualized import V

from ... import exc
from ..._compat import INDUCTOR_ROUNDS_BY_HELPER
from ..compile_environment import CompileEnvironment
from ..host_function import FloatSymbol

# The modules of a Triton kernel, which Inductor's printer names in the text
# of every function that a printer building on it does not override.
_TRITON_MODULE = re.compile(
    r"\b(?:tl|tl_math|triton_helpers|helion_triton_helpers|libdevice)\."
)


# The smallest float32 is 1.4e-45 and the largest 3.4e38: ``round(s, n)``
# past 45 places is ``s``, and to a place above the 45th before the point a
# zero.
_FLOAT32_DECIMAL_PLACES = 45


def scalar_float_type() -> str:
    """The float type scalar math computes in: float64 where the device of
    the compile environment has one."""
    device = CompileEnvironment.current().device
    return "tl.float64" if device_supports_fp64(device) else "tl.float32"


def was_an_integer(expr: sympy.Basic) -> sympy.Basic:
    """``expr`` as generated code named it while every symbol was named an
    integer: its float scalars' symbols as integer symbols, and what the
    installed PyTorch makes of the expression then.  Where PyTorch takes
    the rounding of an integer symbol for the integer, ``FloorToInt(s)`` is
    ``s`` there and ``FloorToInt(s % r)`` is ``s % r``: the kernel computed
    with the unrounded scalar.  A PyTorch that keeps the rounding of an
    integer symbol hands the expression back with it, and the kernel had
    Inductor's text of the rounding."""
    return expr.xreplace(
        {
            symbol: sympy.Symbol(symbol.name, integer=True)
            for symbol in expr.atoms(FloatSymbol)
        }
    )


def refuse_rounding_that_sympy_kept(backend: str, expr: sympy.Expr) -> None:
    """Refuse a rounding of a scalar to an integer on ``backend`` when SymPy
    kept it while every symbol was named an integer (``was_an_integer``).
    It was Inductor's Triton text then, on a backend whose kernels have no
    Triton module, and its kernel ended in an error: a rounding of a
    quotient or of an integer scalar's float, for example, and ``round``
    of any operand.

    What SymPy dropped then is not refused.  A kernel with ``math.floor``,
    ``math.ceil`` or ``math.trunc`` of a float scalar itself (a float
    argument, or a float that the host computed), or with the floor or the
    ceiling of a remainder of float scalars, compiled, computing with the
    unrounded scalar, and is rounded now.  An operand that has only Triton
    text (``abs(s)`` under a truncation) is refused where it is printed.
    (PyTorch drops the truncation of a remainder for float symbols as
    well, so none arrives here: KNOWN_GAPS.md,
    scalar-truncation-rewritten-before-lowering.)

    A PyTorch that keeps the rounding of an integer symbol dropped none of
    these: every kernel with a rounding of a scalar ended in the error of
    Inductor's text there, and every one is refused, the floor of a float
    argument among them.  Rounded with the backend's function it would
    read the float32 argument (the ceiling of 1 + 2**-30 would be 1), a
    wrong number where there was an error.

    What a refused rounding would compute reads a float32 argument or
    divides in float32, which can miss Python's number:
    ``math.trunc(0.7 / 0.1)`` is 6 in Python and 7 in float32
    (KNOWN_GAPS.md, float-arguments-read-as-fp32); ``s // r`` of float
    scalars is the float of such a floor (KNOWN_GAPS.md,
    host-scalar-float-floor-division).  It stays an error, by name."""
    if isinstance(was_an_integer(expr), type(expr)):
        raise exc.BackendUnsupported(backend, f"scalar expression {expr}")


def names_triton_module(text: str) -> bool:
    """Whether printed ``text`` calls into a module of a Triton kernel: for
    a backend whose kernels have none, a function without a form of its own,
    to refuse when it is printed and not when the kernel is compiled."""
    return _TRITON_MODULE.search(text) is not None


class HelionTritonPrinter(TritonPrinter):
    """Custom Triton printer that does the following:

    - Avoids wrapping float literals in tl.full().
     Inductor's default TritonPrinter prints SymPy Float as a 0-D Triton value
     via tl.full([], <val>, tl.float64). We override this to emit the raw numeric
     literal, letting downstream type promotion and casts handle dtype.

    - Avoids triton_helpers.div_floor_integer(...) calls when both operands are
      provably non-negative integers. TritonPrinter by default converts
      floor(u1/2) to triton_helpers.div_floor_integer(...). We override this to
      emit u1 // 2 only when the numerator is known to be non-negative and the
      denominator is a positive integer, so that we keep helper calls for cases
      that rely on floor semantics with mixed signs.
    """

    @staticmethod
    def _get_scalar_float_type() -> str:
        """The float type of scalar math, for the form Inductor prints
        with it (``TruncToFloat``).

        Inductor's own reads the device of its graph, and no graph is
        installed where Helion prints a scalar expression: ``s ** r`` of
        float scalars ended in "'NullHandler' object has no attribute
        'current_device'" (``_print_FloatPow`` refuses it by name now).
        The compile environment has the device.
        """
        return scalar_float_type()

    def _print_PowByNatural(self, expr: sympy.Expr) -> str:
        """``n ** m`` of integers with an exponent that is no constant.

        Inductor's form is ``libdevice.pow`` of the two as floats: a float
        where the expression is an integer (the address of a load became
        ``x + pow_1 * 1`` with that float), and another number than the
        power past 2**53.  It asked its graph for the device first and
        ended as ``s ** r`` did.  Refused by name, for the backend that
        prints; ``n ** 2`` is printed as ``n * n``, as before.
        """
        backend = CompileEnvironment.current().backend.name
        raise exc.BackendUnsupported(backend, f"scalar expression {expr}")

    def _print_FloatPow(self, expr: sympy.Expr) -> str:
        """``s ** r`` with a float scalar in it, in device code.

        Inductor's form asked its graph for the device first and ended in
        the internal error (``_get_scalar_float_type``).  Refused by name,
        for the backend that prints.  Python computes the power, and every
        scalar operation behind it, in doubles, and a float scalar of the
        kernel is a float32.  As a float32 the power loses its last bits
        ahead of ``s ** r - c``.  As a float64 among float32 scalars it is
        right only where every scalar it meets is converted first and the
        operation that takes it converts it back: a name, a branch or a
        loop hides it from that operation, a sum of three terms adds its
        two float32 terms first, and ``round(s ** r, n)`` rounds to a
        float32.  A host statement above the device loop computes the
        power in doubles, and the kernel takes its number as an argument.
        """
        backend = CompileEnvironment.current().backend.name
        raise exc.BackendUnsupported(
            backend,
            f"scalar expression {expr} (a power with a float scalar in device "
            "code; compute it in a host statement above the device loop)",
        )

    # Inductor hands the three roundings to ``_print_rounding_to_int`` only
    # where it has that method (``INDUCTOR_ROUNDS_BY_HELPER``); a PyTorch
    # without it prints each in the method of its class.  Each is handed to
    # this printer's method here, so that it, and the method of a printer
    # that builds on this one, prints or refuses the rounding under every
    # PyTorch.
    def _print_FloorToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "floor")

    def _print_CeilToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "ceil")

    def _print_TruncToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "trunc")

    def _inductor_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        """Inductor's text of the rounding ``expr``: of its one method where
        the installed PyTorch has it, of the method of the rounding's class
        where it has not."""
        if INDUCTOR_ROUNDS_BY_HELPER:
            return super()._print_rounding_to_int(expr, rounding)
        inductor = {
            "floor": TritonPrinter._print_FloorToInt,
            "ceil": TritonPrinter._print_CeilToInt,
            "trunc": TritonPrinter._print_TruncToInt,
        }
        return inductor[rounding](self, expr)

    def _print_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        """``math.floor``, ``math.ceil`` or ``math.trunc`` of a scalar.

        Inductor's text rounds the operand as it is, a float32 for a float
        argument, and libdevice's float32 floor and ceiling flush a
        subnormal to zero: the floor of -2**-149 was 0 on a B200, where
        Python has -1.  An operand that holds a float scalar is widened
        first, exactly, to float64 where the device has one, as
        ``round(s, n)`` widens it, and rounded by Inductor's helper where
        the installed PyTorch has it and by the libdevice call that the
        helper makes for a float where it has not.  Any other operand keeps
        Inductor's text, as before; the helper's path for an integer is
        exact (a quotient of integers is a float32 there: KNOWN_GAPS.md,
        int-quotient-divided-in-float32).

        The rounding calls libdevice, which only Triton's compiler runs.  On
        TileIR, whose compiler fails on those calls, on FlyDSL, and for a
        printer that builds on this one without a form of its own, a
        rounding that SymPy dropped while each symbol was named an integer
        (that of a scalar, ``math.floor(s)``, and of a remainder of scalars,
        ``math.floor(s % r)``) stays dropped: the operand is printed
        unrounded, so a kernel that rounds a whole float compiles and
        computes as it did (KNOWN_GAPS.md,
        float-scalar-rounding-without-libdevice).  ``round(s)`` is no such
        case: SymPy kept it, and those backends failed on its text, as they
        do.  A PyTorch that keeps the rounding of an integer symbol dropped
        none: there the text of every rounding names libdevice on those
        backends, as it did."""
        (operand,) = expr.args
        if not operand.has(FloatSymbol):
            return self._inductor_rounding_to_int(expr, rounding)
        value = self._print(operand)  # pyrefly: ignore [missing-attribute]
        if (
            not CompileEnvironment.current().backend.uses_triton_compiler
            and not isinstance(was_an_integer(expr), type(expr))
        ):
            return value
        widened = f"tl.cast({value}, {scalar_float_type()})"
        index_dtype = V.kernel.index_dtype
        if INDUCTOR_ROUNDS_BY_HELPER:
            return f"triton_helpers.rounding_to_int({widened}, {index_dtype}, '{rounding}')"
        return f"libdevice.{rounding}({widened}).to({index_dtype})"

    def _print_RoundDecimal(self, expr: sympy.Expr) -> str:
        """``round(s, n)`` of a float scalar, as a float32.

        The parent rounds ``10**n * s`` in the scalar's float32 and
        multiplies by the float32 ``10**-n``: the float32 0.85 times ten is
        8.5 exactly, a tie that rounds to 8, where the number is above 0.85
        and Python rounds it to 0.9.  In float64 the product of a float32
        and ``10**n`` is exact through ``n`` = 12 and rounds once beyond, so
        it is on the number's side of a tie (but for a near-tie at a large
        ``n``), and the quotient rounds to the float32 of Python's decimal.
        A device without float64 has only the parent's float32 product.
        An operand that was an integer while each symbol was named one, a
        bare scalar, failed in the parent (an assertion) and is refused
        there; any other operand keeps the parent's form, as before
        (KNOWN_GAPS.md, round-decimal-in-float32-without-float64)."""
        number, digits = expr.args
        value = self._print(number)  # pyrefly: ignore [missing-attribute]
        places = int(digits)  # pyrefly: ignore [bad-argument-type]
        if places > _FLOAT32_DECIMAL_PLACES:
            # Rounding past the 45th place moves a float32 by less than half
            # of the smallest one: the number itself.
            return f"tl.cast({value}, tl.float32)"
        float_type = scalar_float_type()
        if float_type != "tl.float64":
            # pyrefly: ignore [missing-attribute]
            if was_an_integer(number).is_integer:
                raise exc.BackendUnsupported(
                    "triton",
                    f"scalar expression {expr} on a device without float64",
                )
            return super()._print_RoundDecimal(expr)
        # Below the last place of the largest float32 every finite one
        # rounds to a zero of its sign, as it does at that place.
        places = max(places, -_FLOAT32_DECIMAL_PLACES)
        value = f"tl.cast({value}, {float_type})"
        # A power of ten that float64 holds (exactly through 10**22), on the
        # side it scales.
        scale = repr(10.0 ** abs(places))
        if places >= 0:
            rounded = f"libdevice.nearbyint({value} * {scale}) / {scale}"
        else:
            rounded = f"libdevice.nearbyint({value} / {scale}) * {scale}"
        return f"tl.cast({rounded}, tl.float32)"

    def _print_IntegerPowerOfTwo(self, expr: sympy.Expr) -> str:
        # The shared scalar lowering proved that this positive integer fits
        # signed Int64. Keep the result integer for indexing and bitwise ops.
        shift = self.doprint(cast("sympy.Expr", expr.args[0]))
        return f"(tl.full((), 1, tl.int64) << ({shift}))"

    def _print_Float(self, expr: sympy.Expr) -> str:
        return str(expr)

    def _print_ToFloat(self, expr: sympy.Expr) -> str:
        assert expr.func.__name__ == "ToFloat" and len(expr.args) == 1
        # Keep this conversion inside its parent arithmetic expression.
        # pyrefly: ignore [missing-attribute]
        return f"(({self._print(expr.args[0])}) + 0.0)"

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        from ..device_function import DeviceFunction

        lhs, rhs = expr.args
        # Only use // operator when:
        # 1. RHS is an integer constant
        # 2. LHS is a constexpr argument (autotune parameter like block size)
        # This ensures TMA descriptors get compile-time constants while preserving
        if (
            isinstance(rhs, sympy.Integer)
            and getattr(lhs, "name", None) in DeviceFunction.current()._constexpr_args
        ):
            # pyrefly: ignore [missing-attribute]
            lhs_str = self._print(lhs)
            # pyrefly: ignore [missing-attribute]
            rhs_str = self._print(rhs)
            if not (lhs.is_Integer or lhs.is_Symbol):
                lhs_str = f"({lhs_str})"
            return f"{lhs_str} // {rhs_str}"
        return super()._print_FloorDiv(expr)


def texpr(expr: sympy.Expr) -> str:
    return HelionTritonPrinter().doprint(expr)
