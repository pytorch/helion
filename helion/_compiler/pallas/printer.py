"""Pallas-backend sympy expression printer.

``HelionPallasPrinter`` extends :class:`~helion._compiler.triton.printer.HelionTritonPrinter`
to emit plain Python operators instead of Triton runtime helpers.  Moved out of
``device_function.py`` so each backend owns its own printer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from torch.utils._sympy.printers import PRECEDENCE

from ..triton.printer import HelionTritonPrinter

if TYPE_CHECKING:
    import sympy


class HelionPallasPrinter(HelionTritonPrinter):
    """Pallas printer that emits plain Python operators instead of Triton runtime helpers."""

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        level = PRECEDENCE["Atom"] - 0.5
        lhs_expr = cast("sympy.Expr", lhs)
        rhs_expr = cast("sympy.Expr", rhs)
        return f"({self.parenthesize(lhs_expr, level)} // {self.parenthesize(rhs_expr, level)})"

    def _print_PythonMod(self, expr: sympy.Expr) -> str:
        lhs, rhs = expr.args
        level = PRECEDENCE["Atom"] - 0.5
        lhs_expr = cast("sympy.Expr", lhs)
        rhs_expr = cast("sympy.Expr", rhs)
        return f"({self.parenthesize(lhs_expr, level)} % {self.parenthesize(rhs_expr, level)})"

    # Python's ``and`` / ``or`` / ``not`` ask their operand for its truth,
    # which a JAX tracer does not give, and the printer sees names only: it
    # cannot tell a traced operand from one that Python decides while the
    # kernel is traced, where kernels rely on Python's own operators.  So the
    # text calls the helpers of ``truth_ops``, which ask when it runs.  Every
    # operand is printed once, and the operands after the first are lambdas,
    # evaluated only where Python would evaluate them.

    def _print_And(self, expr: sympy.Expr) -> str:
        return self._truth_call("_helion_and", expr.args)

    def _print_Or(self, expr: sympy.Expr) -> str:
        return self._truth_call("_helion_or", expr.args)

    def _print_Not(self, expr: sympy.Expr) -> str:
        return self._truth_call("_helion_not", expr.args)

    def _truth_call(self, helper: str, args: tuple[sympy.Basic, ...]) -> str:
        # pyrefly: ignore [missing-attribute]
        first, *rest = (self._print(arg) for arg in args)
        return f"{helper}({', '.join([first, *(f'lambda: {arg}' for arg in rest)])})"


def pallas_texpr(expr: sympy.Expr) -> str:
    return HelionPallasPrinter().doprint(expr)
