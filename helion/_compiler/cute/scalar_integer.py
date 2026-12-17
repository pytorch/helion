"""Integer-kind proofs for scalar expressions in generated CuTe code."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from ..device_function import Argument
    from ..device_function import DeviceFunction


_INTEGER_CASTS = frozenset(
    f"cutlass.{name}" for name in ("Int32", "Int64", "Uint32", "Uint64")
)
# Binary operators that keep integer operands integral.
_INTEGER_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.LShift,
    ast.RShift,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
)


def integer_address_parameter_kinds(
    fn: DeviceFunction,
    arguments: Iterable[Argument],
    constexpr_values: Mapping[str, int],
    *,
    renames: Mapping[str, str] | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Integral and non-Boolean integral parameters in an emitted signature."""
    from ..device_function import NumericArgument
    from ..device_function import TensorPropertyArg
    from ..host_function import HostFunction

    parameters = tuple(arguments)
    symbolic = {
        argument.name
        for expr, argument in fn._expr_args.items()
        if expr.assumptions0.get("integer") is True
    }
    integers = symbolic | constexpr_values.keys()
    nonboolean = symbolic | {
        name for name, value in constexpr_values.items() if type(value) is int
    }
    host_args = (
        HostFunction.current().params.arguments if HostFunction.has_current() else {}
    )
    for argument in parameters:
        if isinstance(argument, TensorPropertyArg):
            integers.add(argument.name)
            nonboolean.add(argument.name)
        elif isinstance(argument, NumericArgument):
            value = host_args.get(argument.host_str())
            if type(value) is bool or argument.host_str() in ("True", "False"):
                integers.add(argument.name)
                nonboolean.discard(argument.name)
            elif isinstance(value, (int, torch.SymInt)):
                integers.add(argument.name)
                nonboolean.add(argument.name)

    names = renames or {}

    def renamed(known: set[str]) -> frozenset[str]:
        # Retain a kind only when every formal collapsed onto its name has it.
        unknown = {names.get(a.name, a.name) for a in parameters if a.name not in known}
        return frozenset(names.get(n, n) for n in known) - unknown

    return renamed(integers), renamed(nonboolean)


def _pointer_root_name(pointer: ast.expr) -> str | None:
    """Return the root tensor name of a ``<tensor>.iterator + ...`` pointer."""
    while isinstance(pointer, ast.BinOp) and isinstance(pointer.op, ast.Add):
        pointer = pointer.left
    if (
        isinstance(pointer, ast.Attribute)
        and pointer.attr == "iterator"
        and isinstance(pointer.value, ast.Name)
    ):
        return pointer.value.id
    return None


def _integer_expression(
    node: ast.expr,
    lane: str,
    known: AbstractSet[str],
    *,
    integer_tensors: AbstractSet[str] = frozenset(),
) -> bool:
    # Tensor facts are for kind-only analysis of an existing value. They do
    # not prove that re-evaluating a load is safe; replay proofs leave them empty.
    if integer_tensors and isinstance(node, ast.IfExp):
        # A predicated load retains integer kind when both possible values
        # are integral. The original predicate and its evaluation stay in place.
        return all(
            _integer_expression(value, lane, known, integer_tensors=integer_tensors)
            for value in (node.body, node.orelse)
        )
    if (
        integer_tensors
        and isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and not node.args
        and not node.keywords
    ):
        return _pointer_root_name(node.func.value) in integer_tensors
    if (
        integer_tensors
        and isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_cute_element_policy_load"
        and len(node.args) >= 1
    ):
        return _pointer_root_name(node.args[0]) in integer_tensors
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.Name):
        return node.id == lane or node.id in known
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
    ):
        value = node.value
        if (
            isinstance(value, ast.Call)
            and ast.unparse(value.func)
            in {"cute.arch.block_idx", "cute.arch.thread_idx"}
            and not value.args
            and not value.keywords
        ):
            return 0 <= node.slice.value < 3
        return (
            isinstance(value, ast.Attribute)
            and value.attr == "stride"
            and isinstance(value.value, ast.Attribute)
            and value.value.attr == "layout"
            and isinstance(value.value.value, ast.Name)
            and node.slice.value >= 0
        )
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in _INTEGER_CASTS
        and len(node.args) == 1
        and not node.keywords
    ):
        # A direct scalar conversion is exact replay. Arithmetic before the
        # cast must already be integral: float rounding can destroy adjacency
        # or change a rematerialized predicate through contraction.
        return isinstance(node.args[0], ast.Name) or _integer_expression(
            node.args[0], lane, known, integer_tensors=integer_tensors
        )
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_cute_python_mod"
        and len(node.args) == 2
        and not node.keywords
    ):
        # The printer's integer remainder (``i % d`` of an index), integral
        # like the ``%`` operator below.
        return all(
            _integer_expression(arg, lane, known, integer_tensors=integer_tensors)
            for arg in node.args
        )
    if (
        integer_tensors
        and isinstance(node, ast.Call)
        and ast.unparse(node.func) in {"cute.math.min", "cute.math.max"}
        and len(node.args) == 2
    ):
        return all(
            _integer_expression(arg, lane, known, integer_tensors=integer_tensors)
            for arg in node.args
        )
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Invert)
    ):
        return _integer_expression(
            node.operand, lane, known, integer_tensors=integer_tensors
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, _INTEGER_OPERATORS):
        return _integer_expression(
            node.left, lane, known, integer_tensors=integer_tensors
        ) and _integer_expression(
            node.right, lane, known, integer_tensors=integer_tensors
        )
    return False
