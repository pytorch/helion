"""Metal-backend sympy expression printer.

Inductor's ``TritonPrinter`` prints a ``FloorDiv`` or ``PythonMod`` whose
operand signs sympy can't prove as a ``triton_helpers`` call, which MSL
doesn't have.  Metal prints such an expression with Python semantics instead,
using PyTorch's ``c10::metal`` helpers, and leaves every other expression as
``HelionTritonPrinter`` prints it.
"""

from __future__ import annotations

from typing import cast

import sympy
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import PythonMod

from ... import exc
from ..device_function import DeviceFunction
from ..host_function import FloatSymbol
from ..triton.printer import HelionTritonPrinter
from ..triton.printer import names_triton_module
from ..triton.printer import refuse_rounding_that_sympy_kept
from .msl_expr import cast_source


def _operands(node: sympy.Basic) -> tuple[sympy.Expr, sympy.Expr]:
    return cast("tuple[sympy.Expr, sympy.Expr]", node.args)


def _needs_helper(node: sympy.Basic) -> bool:
    """Whether ``texpr`` prints *node*, a ``FloorDiv`` or ``PythonMod``, as a
    Triton helper call.

    Mirrors the plain-operator cases of ``TritonPrinter._print_FloorDiv`` /
    ``_print_PythonMod`` (both operands nonnegative) and of
    ``HelionTritonPrinter._print_FloorDiv`` (a constexpr divided by an
    integer).
    """
    lhs, rhs = _operands(node)
    if (
        lhs.is_nonnegative  # pyrefly: ignore[missing-attribute]
        and rhs.is_nonnegative  # pyrefly: ignore[missing-attribute]
    ):
        return False
    return not (
        isinstance(node, FloorDiv)
        and isinstance(rhs, sympy.Integer)
        and isinstance(lhs, sympy.Symbol)
        and lhs.name in DeviceFunction.current()._constexpr_args
    )


class _MetalPrinter(HelionTritonPrinter):
    """Prints ``IntTrueDiv`` (Python's ``/`` on integers) as a float division:
    ``texpr`` prints it as a bare ``/``, which MSL evaluates as an integer
    division.  Prints the rounding of a float scalar to an integer with MSL's
    function, where ``texpr`` calls a Triton helper."""

    def _print_IntTrueDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = _operands(expr)
        return f"({cast_source('float', self.doprint(lhs))} / ({self.doprint(rhs)}))"

    def _print_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        """``math.floor``, ``math.ceil`` or ``math.trunc`` of a float scalar
        itself, or the floor or the ceiling of a remainder of float
        scalars: the roundings that the kernel computed without while SymPy
        dropped them.  A rounding that SymPy kept then, ``round`` among
        them, stays the error it was (``refuse_rounding_that_sympy_kept``)."""
        refuse_rounding_that_sympy_kept("metal", expr)
        # The operand is printed as the rest of the expression is: under the
        # signed-index printer a float scalar stays a float and a remainder
        # is ``c10.metal.remainder``, which takes floats too.
        (operand,) = expr.args
        value = self.doprint(cast("sympy.Expr", operand))
        return cast_source("long", f"metal.{rounding}({value})")

    def _print_RoundToInt(self, expr: sympy.Expr) -> str:
        # SymPy never dropped ``round`` of a scalar: refused there.
        return self._print_rounding_to_int(expr, "round")


class _SignedIndexPrinter(_MetalPrinter):
    """Prints an expression in 64-bit signed arithmetic.

    Metal's index values (offsets, ``tid``, ``tgid``) are ``uint``, so a
    subtraction can wrap before a division sees it.  Casting every leaf but
    a float scalar's to ``long`` makes each intermediate the exact Python
    integer; a ``uint`` leaf up to 2**32 - 1 converts exactly.  The walker
    lowers ``//`` to ``c10::metal::floor_divide``; it and
    ``c10::metal::remainder`` follow Python's floor semantics for any operand
    signs.
    """

    def _print_Symbol(self, expr: sympy.Symbol) -> str:
        # A float scalar's symbol (``named_symbol``) stays a float: cast to
        # long, ``s % r`` was the remainder of the truncated operands.
        if isinstance(expr, FloatSymbol):
            return expr.name
        return cast_source("long", expr.name)

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = _operands(expr)
        return f"(({self.doprint(lhs)}) // ({self.doprint(rhs)}))"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        lhs, rhs = _operands(expr)
        return f"c10.metal.remainder({self.doprint(lhs)}, {self.doprint(rhs)})"


def metal_texpr(expr: sympy.Expr) -> str:
    """``expr`` as Metal device text.  A function with no form here would be
    Inductor's Triton text (``round(s, 1)`` of a float argument is a
    ``libdevice`` call), which MSL does not have: it is refused."""
    text = _print(expr)
    if names_triton_module(text):
        raise exc.BackendUnsupported("metal", f"scalar expression {expr}")
    return text


def _print(expr: sympy.Expr) -> str:
    # The whole expression is signed, not just the division: its other leaves
    # are uint too, and a signed quotient added to a wrapped uint term stays
    # wrong.
    if any(_needs_helper(node) for node in expr.atoms(FloorDiv, PythonMod)):
        return _SignedIndexPrinter().doprint(expr)
    return _MetalPrinter().doprint(expr)
