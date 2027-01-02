"""Pallas-backend sympy expression printer.

``HelionPallasPrinter`` extends :class:`~helion._compiler.triton.printer.HelionTritonPrinter`
to emit plain Python operators instead of Triton runtime helpers.  Moved out of
``device_function.py`` so each backend owns its own printer.
"""

from __future__ import annotations

from typing import cast

import sympy
import torch
from torch.utils._sympy.printers import PRECEDENCE

from ... import exc
from ..device_function import DeviceFunction
from ..host_function import FLOAT_ROUNDINGS
from ..host_function import HostFunction
from ..triton.printer import HelionTritonPrinter
from ..triton.printer import names_triton_module
from ..triton.printer import refuse_rounding_that_sympy_kept


def _with_a_positive_zero(rounded: str) -> str:
    """``rounded``, the text of a float rounding, with +0.0 for its zero, as
    the float of Python's integer 0 is: ``jnp.ceil(-0.25)`` is -0.0.  A
    selection, since XLA folds ``+ 0.0`` away."""
    return f"jnp.where({rounded} == 0, 0.0, {rounded})"


def rounding_stays_a_float(value: object) -> bool:
    """Whether ``value``, an integer to type propagation, is a float in this
    printer's text: a ``torch.SymInt`` whose expression holds ``math.floor``,
    ``math.ceil``, ``math.trunc`` or ``round`` of a scalar.  Each of them
    stays a float here (``_print_rounding_to_int``, ``_print_RoundToInt``),
    and so does arithmetic over one.  A rounding that a host statement
    computed is the host's integer. A rounding settled by the config is
    an integer literal, even in a larger expression like m + ceil(h).

    A tensor of integers does not take such a value
    (``codegen.scalar_in_tensor_dtype`` refuses it by name)."""
    if not isinstance(value, torch.SymInt):
        return False
    expr = value._sympy_()
    if expr in HostFunction.current().expr_to_origin:
        return False
    if not isinstance(expr, sympy.Expr) or not expr.has(*FLOAT_ROUNDINGS):
        return False
    _, resolved = DeviceFunction.current()._resolve_for_config(expr)
    return isinstance(resolved, sympy.Expr) and resolved.has(*FLOAT_ROUNDINGS)


class HelionPallasPrinter(HelionTritonPrinter):
    """Pallas printer that emits plain Python operators instead of Triton runtime helpers."""

    def doprint(self, expr: sympy.Expr, **options: bool) -> str:
        """``expr`` as Pallas text.  A function with no form here would be
        Inductor's Triton text, a NameError when the kernel runs: it is
        refused instead."""
        text = super().doprint(expr, **options)
        if names_triton_module(text):
            raise exc.BackendUnsupported("pallas", f"scalar expression {expr}")
        return text

    def _print_rounding_to_int(self, expr: sympy.Expr, rounding: str) -> str:
        # ``math.floor``, ``math.ceil`` or ``math.trunc`` of a float scalar
        # itself, or the floor or the ceiling of a remainder of float
        # scalars, the roundings that the kernel computed without while
        # SymPy dropped them: ``jnp`` has a function of each name.  A
        # rounding that SymPy kept then stays the error it was
        # (``refuse_rounding_that_sympy_kept``).  The rounded value stays a
        # float: an integer here is an int32 (a TPU has no int64), which
        # does not hold a whole float from 2**31, and the kernel computed
        # with the float before.  An index and a loop's bound take it as
        # they take any value.
        refuse_rounding_that_sympy_kept("pallas", expr)
        value = self._print(expr.args[0])  # pyrefly: ignore [missing-attribute]
        return _with_a_positive_zero(f"jnp.{rounding}({value})")

    def _print_RoundToInt(self, expr: sympy.Expr) -> str:
        # A preserved tunable sum rounds to nearest, ties to even.
        return self._print_rounding_to_int(expr, "round")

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
