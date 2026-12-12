"""Widen to float the small integers a kernel converts to bfloat, directly.

A kernel that converts an integer to bfloat and then computes in float
converts each value three times.  int4_gemm's two 4-bit codes of a byte,
``b_lo.to(torch.bfloat16)`` multiplied into a bfloat matmul's float
accumulator, reach the scalar contraction as::

    v_10 = static_cast(bfloat, static_cast(float, b_lo))  # b_lo in [-16, 15]
    dot = static_cast(float, a) * static_cast(float, v_10) + ...

and a lane copy's conversion to bfloat is ``helion_bf16_cast``, an integer
round to nearest even (``lane_fold._round_bf16_cast``).  An integer of
magnitude at most 256 is a bfloat value, so both conversions give back the
float they start from, which the Metal compiler does not see.  Each float
widening of such a conversion reads the integer's float instead
(``static_cast(float, b_lo)``), and the conversion, left unread, goes.

The integer ranges come from the kernel's own arithmetic (:class:`_Ranges`):
an integer element's type, a mask by a nonnegative value, a shift by a
constant, sums, differences and products, negations, selects, tests and
integer casts.  Unsigned 32- and 64-bit values, whose arithmetic wraps where
an ``int``'s would not, have no range; narrower types promote to ``int``.
Only an integer a name holds is widened: the name, assigned once, holds the
same value where the widening reads it, where an expression could read
storage written in between (a lane array's element).
"""

from __future__ import annotations

import ast
import collections
from typing import TYPE_CHECKING
from typing import TypeGuard

import torch

from .lane_fold import BF16_CAST
from .lane_fold import MASKED_LOAD
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .mpp_matmul import assigned_names

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The largest magnitude of the integers every one of which bfloat holds:
#: its 8 significant bits.
EXACT_MAGNITUDE = 256

#: How many nested expressions, definitions followed included, a range is
#: followed through; past them it is unknown, and the walk stays well inside
#: Python's recursion limit.
_FOLLOWED_DEPTH = 200

#: The ranges of the MSL integer types an integer cast names.
_TYPE_RANGES: dict[str, tuple[int, int]] = {
    "char": (-(2**7), 2**7 - 1),
    "uchar": (0, 2**8 - 1),
    "short": (-(2**15), 2**15 - 1),
    "ushort": (0, 2**16 - 1),
    "int": (-(2**31), 2**31 - 1),
}

#: The range a computed integer may take: past it an MSL ``int`` wraps.
_INT_RANGE = _TYPE_RANGES["int"]


#: Integer element types whose MSL arithmetic wraps unsigned (``uint``,
#: ``ulong``), where the ranges' sums and differences would not.
_UNSIGNED_WIDE = (torch.uint32, torch.uint64)


def integer_buffer_ranges(
    tensor_dtypes: Mapping[str, torch.dtype],
) -> dict[str, tuple[int, int]]:
    """The range of each integer or bool tensor's elements, by name; none
    for unsigned 32- and 64-bit elements (:data:`_UNSIGNED_WIDE`)."""
    ranges: dict[str, tuple[int, int]] = {}
    for name, dtype in tensor_dtypes.items():
        if dtype == torch.bool:
            ranges[name] = (0, 1)
        elif (
            not dtype.is_floating_point
            and not dtype.is_complex
            and dtype not in _UNSIGNED_WIDE
        ):
            info = torch.iinfo(dtype)
            ranges[name] = (int(info.min), int(info.max))
    return ranges


def widen_exact_int_bf16(
    stmts: list[ast.stmt], buffer_ranges: Mapping[str, tuple[int, int]]
) -> list[ast.stmt]:
    """``stmts`` with each float widening of a bfloat conversion of an
    integer that bfloat holds (:data:`EXACT_MAGNITUDE`) reading the
    integer's float (the module docstring).  ``buffer_ranges`` are the
    ranges of the integer tensors' elements (:func:`integer_buffer_ranges`)."""
    root = ast.Module(body=list(stmts), type_ignores=[])
    stores = collections.Counter(
        name for node in ast.walk(root) for name in assigned_names(node)
    )
    # The value of each name assigned once: a name assigned again (a loop's
    # carry, a name an element loop binds again) or not at all (a parameter
    # of the launch) is followed no further.
    defs = {
        s.targets[0].id: s.value
        for s in ast.walk(root)
        if isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and stores[s.targets[0].id] == 1
    }
    ranges = _Ranges(defs, buffer_ranges)
    # A widening a conversion to bfloat narrows again (a staged tile's
    # store) computes nothing in float: it stays, the round trip of a
    # bfloat value that the conversions after it fold.
    narrowed = {id(node.args[-1]) for node in ast.walk(root) if _converts_to_bf16(node)}
    widened: dict[int, ast.expr] = {}
    for node in ast.walk(root):
        if not (_is_float_cast(node) and isinstance(name := node.args[1], ast.Name)):
            continue
        if id(node) in narrowed:
            continue
        integer = _converted_integer(defs.get(name.id))
        if not (isinstance(integer, ast.Name) and integer.id in defs):
            # Only a name assigned once holds the value where the widening
            # reads it that it held where the conversion is.
            continue
        held = ranges.of(integer, 0)
        if (
            held is not None
            and -EXACT_MAGNITUDE <= held[0] <= held[1] <= EXACT_MAGNITUDE
        ):
            widened[id(node)] = _call("static_cast", _name("float"), _name(integer.id))
    if not widened:
        return stmts
    return [_Replace(widened).visit(stmt) for stmt in root.body]


def _converts_to_bf16(node: ast.AST) -> TypeGuard[ast.Call]:
    """Whether ``node`` converts its last argument to bfloat:
    ``static_cast(bfloat, x)`` or ``helion_bf16_cast(x)``."""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        return False
    if node.func.id == BF16_CAST:
        return len(node.args) == 1
    return (
        node.func.id == "static_cast"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "bfloat"
    )


def _converted_integer(value: ast.expr | None) -> ast.expr | None:
    """The integer ``x`` of a bfloat conversion through float,
    ``static_cast(bfloat, static_cast(float, x))`` or ``helion_bf16_cast(
    static_cast(float, x))``; None for any other value."""
    if value is None or not _converts_to_bf16(value):
        return None
    widened = value.args[-1]
    return widened.args[1] if _is_float_cast(widened) else None


def _is_float_cast(node: ast.AST) -> TypeGuard[ast.Call]:
    """Whether ``node`` is ``static_cast(float, x)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "static_cast"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "float"
        and not node.keywords
    )


class _Replace(ast.NodeTransformer):
    def __init__(self, values: Mapping[int, ast.expr]) -> None:
        self.values = values

    def visit_Call(self, node: ast.Call) -> ast.AST:
        value = self.values.get(id(node))
        if value is not None:
            return ast.copy_location(value, node)
        return self.generic_visit(node)


class _Ranges:
    """The ranges of integer expressions, each name's found once."""

    def __init__(
        self,
        defs: Mapping[str, ast.expr],
        buffer_ranges: Mapping[str, tuple[int, int]],
    ) -> None:
        self.defs = defs
        self.buffer_ranges = buffer_ranges
        self.names: dict[str, tuple[int, int] | None] = {}

    def of(self, node: ast.expr, depth: int) -> tuple[int, int] | None:
        """The least and greatest values the integer ``node`` takes, None
        where unknown or where ``node`` may not be an integer: an integer or
        bool constant; a name assigned once, its value's; an element of an
        integer tensor (``buffer_ranges``), a masked one's with its integer
        masked-off value; a test, 0 to 1; an integer cast, its operand's
        within the type, else the type's; a mask by a nonnegative value, 0
        to that value's greatest; a shift by a constant; a sum, difference,
        product or negation inside ``int``; a select, both values'."""
        if depth >= _FOLLOWED_DEPTH:
            return None
        depth += 1
        if isinstance(node, ast.Constant):
            value = node.value
            return (int(value), int(value)) if isinstance(value, (bool, int)) else None
        if isinstance(node, ast.Name):
            return self._name(node.id, depth)
        if isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        ):
            return (0, 1)
        if isinstance(node, ast.IfExp):
            body = self.of(node.body, depth)
            orelse = self.of(node.orelse, depth)
            if body is None or orelse is None:
                return None
            return (min(body[0], orelse[0]), max(body[1], orelse[1]))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.of(node.operand, depth)
            return None if operand is None else _inside((-operand[1], -operand[0]))
        if isinstance(node, ast.BinOp):
            return self._binary(node, depth)
        if isinstance(node, ast.Call):
            return self._call(node, depth)
        return None

    def _name(self, name: str, depth: int) -> tuple[int, int] | None:
        if name not in self.defs:
            return None
        if name not in self.names:
            self.names[name] = None  # a cycle has no range
            self.names[name] = self.of(self.defs[name], depth)
        return self.names[name]

    def _binary(self, node: ast.BinOp, depth: int) -> tuple[int, int] | None:
        left = self.of(node.left, depth)
        right = self.of(node.right, depth)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return _inside((left[0] + right[0], left[1] + right[1]))
        if isinstance(node.op, ast.Sub):
            return _inside((left[0] - right[1], left[1] - right[0]))
        if isinstance(node.op, ast.Mult):
            products = [a * b for a in left for b in right]
            return _inside((min(products), max(products)))
        if isinstance(node.op, ast.BitAnd):
            # Two's complement: a mask by a nonnegative value is at least 0
            # and at most that value.
            bounds = [hi for lo, hi in (left, right) if lo >= 0]
            return (0, min(bounds)) if bounds else None
        if isinstance(node.op, ast.RShift) and right[0] == right[1]:
            shift = right[0]
            if 0 <= shift < 32:
                # Arithmetic for a signed value, logical for a nonnegative one:
                # the same on the values the range holds.
                return (left[0] >> shift, left[1] >> shift)
        return None

    def _call(self, node: ast.Call, depth: int) -> tuple[int, int] | None:
        if node.keywords:
            return None
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "static_cast"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Name)
        ):
            limits = _TYPE_RANGES.get(node.args[0].id)
            if limits is None:
                return None
            operand = self.of(node.args[1], depth)
            if (
                operand is not None
                and limits[0] <= operand[0] <= operand[1] <= limits[1]
            ):
                return operand
            return limits
        return self._load(node, depth)

    def _load(self, node: ast.Call, depth: int) -> tuple[int, int] | None:
        """The range of an integer tensor's element: an unmasked
        ``tl.load``, or a masked one (under its mask or through
        ``_helion_masked``) with its masked-off value's range too."""
        other: ast.expr | None = None
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == MASKED_LOAD
            and len(node.args) == 3
        ):
            other = node.args[2]
            load = tl_load(node.args[0])
            if load is None or load_mask_other(load) is not None:
                return None
        else:
            load = tl_load(node)
            if load is None:
                return None
            if (masked := load_mask_other(load)) is not None:
                other = masked[1]
                if other is None:
                    return None
        base = pointer_base(load.args[0])
        held = None if base is None else self.buffer_ranges.get(base)
        if held is None:
            return None
        if other is None:
            return held
        masked_off = self.of(other, depth)
        if masked_off is None:
            return None
        return (min(held[0], masked_off[0]), max(held[1], masked_off[1]))


def _inside(bounds: tuple[int, int]) -> tuple[int, int] | None:
    """``bounds``, or None where they leave ``int``, where MSL would wrap."""
    lo, hi = bounds
    return bounds if _INT_RANGE[0] <= lo <= hi <= _INT_RANGE[1] else None


def _name(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _call(func: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=_name(func), args=list(args), keywords=[])
