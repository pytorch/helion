"""Cute-backend sympy expression printer.

``HelionCutePrinter`` extends :class:`~helion._compiler.triton.printer.HelionTritonPrinter`
to avoid Triton runtime helpers in device expressions.  Moved out of
``device_function.py`` so each backend owns its own printer.
"""

from __future__ import annotations

from typing import NoReturn
from typing import cast

import sympy

from ... import exc
from ..host_function import FloatSymbol
from ..scalar_expressions import OrderedFloat
from ..triton.printer import HelionTritonPrinter
from ..triton.printer import names_triton_module
from ..triton.printer import was_an_integer


def cute_float_rounding(rounding: str, operand: str) -> str:
    """Round a scalar in Float64. Python's round takes ties to even."""
    if rounding == "round":
        rounding = "roundeven"
    return f"cute.math.{rounding}(cutlass.Float64({operand}))"


class HelionCutePrinter(HelionTritonPrinter):
    """CuTe printer that avoids Triton runtime helpers in device expressions."""

    def doprint(self, expr: sympy.Expr, **options: bool) -> str:
        """``expr`` as CuTe text.  A function with no CuTe form here would be
        printed by Inductor's Triton printer, with a Triton name that fails
        only once the kernel is compiled: it is refused instead."""
        text = super().doprint(expr, **options)
        if names_triton_module(text):
            self._refuse(expr)
        return text

    def _refuse(self, expr: sympy.Expr) -> NoReturn:
        raise exc.BackendUnsupported("cute", f"scalar expression {expr}")

    def _print_basic_expr(self, expr: sympy.Basic) -> str:
        return self.doprint(cast("sympy.Expr", expr))

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        return f"(({self._print_basic_expr(lhs)}) // ({self._print_basic_expr(rhs)}))"

    def _print_CleanDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        return f"(({self._print_basic_expr(lhs)}) // ({self._print_basic_expr(rhs)}))"

    def _print_CeilDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        lhs_printed = self._print_basic_expr(lhs)
        rhs_printed = self._print_basic_expr(rhs)
        return f"((({lhs_printed}) + ({rhs_printed}) - 1) // ({rhs_printed}))"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        # ``s % r`` of float scalars.  The forms below are the remainder of
        # integers: the DSL failed on them when it traced the kernel
        # ("integer modulo requires integer operands").  A remainder of
        # roundings (``math.floor(s) % 3``) is one of integers.
        if any(
            arg.has(FloatSymbol, sympy.Float) and arg.is_integer is not True  # pyrefly: ignore[missing-attribute]
            for arg in expr.args
        ):
            self._refuse(expr)
        left, right = self._print_basic_expr(lhs), self._print_basic_expr(rhs)
        if (
            lhs.is_nonnegative is True  # pyrefly: ignore[missing-attribute]
            and rhs.is_positive is True  # pyrefly: ignore[missing-attribute]
        ):
            return f"(({left}) % ({right}))"
        return f"_cute_python_mod({left}, {right})"

    def _print_PowByNatural(self, expr: sympy.Expr) -> str:
        raise exc.BackendUnsupported("cute", "unproved scalar integer power")

    def _print_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        """Round a preserved tunable sum or a float scalar itself (a
        float argument, or a float that the host computed).

        SymPy dropped that rounding while every symbol was named an integer,
        and the kernel computed with the unrounded scalar.  Here it is the
        Int64 of the float rounding (``cute_float_rounding``).  A rounding
        of an ordinary compound expression failed when the DSL compiled
        the kernel. For a quotient or an integer scalar's float it was Inductor's
        ``triton_helpers.rounding_to_int``, and the truncation of ``abs(s)``,
        which SymPy dropped too, left ``tl_math.abs``.  It reads a float32
        argument or divides in float32, which can miss Python's number
        (``math.trunc(0.7 / 0.1)`` is 6 in Python and 7 in float32;
        KNOWN_GAPS.md, float-arguments-read-as-fp32), and so does
        ``s // r`` of float scalars, the float of such a floor
        in the symbolic form printed here. These stay errors by name.

        A PyTorch that keeps the rounding of an integer symbol dropped
        none (``was_an_integer``): there the rounding of the scalar itself
        was Inductor's text too, an error, and it is refused with the
        others.
        """
        (operand,) = expr.args
        # A preserved sum can be the operand of a rounding that used to
        # reach us as just a symbol, e.g. ceil((s + h) - h). The mixed
        # expression printer has widened the operands before the sum.
        if not isinstance(operand, OrderedFloat) and (
            not isinstance(operand, FloatSymbol)
            or isinstance(was_an_integer(expr), type(expr))
        ):
            self._refuse(expr)
        value = self._print_basic_expr(operand)
        return f"cutlass.Int64({cute_float_rounding(rounding, value)})"

    def _print_Abs(self, expr: sympy.Expr) -> str:
        # Inductor's printer calls ``tl_math.abs``.
        return f"abs({self._print_basic_expr(expr.args[0])})"

    def _print_RoundToInt(self, expr: sympy.Expr) -> str:
        return self._print_rounding_to_int(expr, "round")

    # The parent refuses ``s ** r`` of float scalars itself, with the name of
    # the compile environment's backend.  It is refused ahead of it, with
    # this printer's text and no compile environment.
    def _print_FloatPow(self, expr: sympy.Expr) -> str:
        self._refuse(expr)

    def _print_RoundDecimal(self, expr: sympy.Expr) -> str:
        # ``round(s, n)``: the parent's form is Triton's, and asks the
        # compile environment for a float type first.
        self._refuse(expr)

    def _print_Function(self, expr: sympy.Expr) -> str:
        # No printer has a form for this function (``OpaqueUnaryFn_exp``):
        # sympy would print its class name, which no module has.
        self._refuse(expr)

    def _print_IntegerPowerOfTwo(self, expr: sympy.Expr) -> str:
        return f"(cutlass.Int64(1) << ({self._print_basic_expr(expr.args[0])}))"


def cute_texpr(expr: sympy.Expr) -> str:
    return HelionCutePrinter().doprint(expr)
