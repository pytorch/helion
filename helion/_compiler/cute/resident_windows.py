"""The window of a tensor that the features of a resident row read.

A row of a resident reduction (``resident_reductions``) is staged as one
contiguous copy when its features are contiguous.  A load at another function
of the feature reads no contiguous row, but often the most part of one: the 62
leading elements of each run of 64 (a padded buffer that a view flattens,
``x[64 * (r // 62) + r % 62 + pitch * row]``), or a row reversed or permuted.
``feature_window`` splits such an offset into a part of the row and
a part of the feature, and evaluates the second for every feature: the stage
then holds the window from its least to its greatest value, and each load
reads its element there.  Where the row reads nothing of some sectors in
between, but its features come in whole packets, the stage holds just those
packets in feature order.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import itertools
import operator
from typing import TYPE_CHECKING

from ._ast_pass_utils import call_path_str
from .affine_vector_io import _PYTHON_MOD
from .persistent_branch_vec import _lane_scale_value

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

# The least that a load reads from the memory, and the packets of an async copy,
# in bytes.
_SECTOR_BYTES = 32
_COPY_BYTES = (16, 8, 4)


@dataclasses.dataclass(frozen=True)
class FeatureWindow:
    """A stage of ``count`` elements, copied ``packet`` at a time.  Feature
    ``r`` reads ``position`` in it.  The stage holds either the span at
    ``base + first`` or, when packed, whole packets copied from the original
    offsets of their first features."""

    base: str
    first: int
    count: int
    position: str
    packet: int
    packed: bool = False


def feature_window(
    offset: ast.expr,
    index_name: str,
    features: int,
    tensor_strides: Mapping[tuple[str, int], int],
    is_integer: Callable[[ast.expr], bool],
    *,
    itemsize: int,
    alignment: int = 16,
) -> FeatureWindow | None:
    """The window of a load at ``offset`` in a tensor of ``itemsize`` bytes an
    element that starts at a multiple of ``alignment`` bytes, or ``None``
    where the features' part of the offset depends on the row, is no known
    integer function, or skips sectors and comes in no whole packets."""
    base: list[str] = []
    feature: list[str] = []

    def constant(node: ast.expr) -> int | None:
        # Only fold literals and proven strides. An affine cancellation in
        # (1 + Int32(4 * shift) - 4 * Int32(shift)) * r would read x[r]
        # instead of x[2 * r] for a floating shift of 0.3.
        return _lane_scale_value(node, tensor_strides)

    def names(node: ast.expr) -> set[str]:
        return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}

    def scaled(node: ast.expr, scale: int) -> str:
        term = f"({ast.unparse(node)})"
        return term if scale == 1 else f"{scale} * {term}"

    def split(node: ast.expr, scale: int) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            return split(node.left, scale) and split(node.right, sign * scale)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == "cutlass.Int32"
            and len(node.args) == 1
            and index_name in names(node)
        ):
            # (``Int32(row + r - 0.5)`` is no sum of the casts of its terms)
            return is_integer(node.args[0]) and split(node.args[0], scale)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, other in ((node.left, node.right), (node.right, node.left)):
                value = constant(factor)
                if value is not None and index_name in names(other):
                    return split(other, scale * value)
        value = constant(node)
        if value is not None:
            feature.append(str(scale * value))
            return True
        if index_name not in names(node):
            base.append(scaled(node, scale))
            return True
        if names(node) - {index_name, "cutlass", _PYTHON_MOD}:
            return False
        feature.append(scaled(node, scale))
        return True

    if not split(offset, 1) or index_name not in names(offset):
        return None
    position = " + ".join(feature)
    bounds = _bounds(position, index_name, features, itemsize, alignment)
    if bounds is None:
        return None
    first, count, packet, packed = bounds
    if packed:
        position = index_name
    elif first:
        position = f"{position} - {first}"
    return FeatureWindow(
        base=" + ".join(base) or "0",
        first=first,
        count=count,
        position=position,
        packet=packet,
        packed=packed,
    )


def packet_elements(itemsize: int, alignment: int) -> list[int]:
    """The elements that one async copy can take from an address at a multiple
    of ``alignment`` bytes, the widest copy first."""
    return [
        size // itemsize
        for size in _COPY_BYTES
        if size <= alignment and size % itemsize == 0
    ]


@functools.lru_cache(maxsize=256)
def _bounds(
    position: str, index_name: str, features: int, itemsize: int, alignment: int
) -> tuple[int, int, int, bool] | None:
    """The start, length, packet and packing of the window, independent of the
    row."""
    evaluated = _evaluate(ast.parse(position, mode="eval").body, index_name, features)
    packets = packet_elements(itemsize, alignment)
    if not packets or evaluated is None or min(values := evaluated[0]) < 0:
        return None
    # One copy at base + column needs no address for each packet.  Wherever the row
    # starts, it reads no sector between those of the loads if they leave out less
    # than one: 3 of every 4 elements of FP32, but not 32 of every 64 of BF16.
    left_out = max(
        (after - at - 1 for at, after in itertools.pairwise(sorted({*values}))),
        default=0,
    )
    if left_out * itemsize < _SECTOR_BYTES:
        packet = packets[0]
        first = min(values) // packet * packet
        count = -(-(max(values) + 1 - first) // packet) * packet
        return first, count, packet, False
    # A permuted tensor can have a whole plane between consecutive runs:
    #   flat[(r // 32) * plane + row * 32 + r % 32]
    # Copy each packet from its first feature to shared[r:r+packet]. Check
    # every lane: a run of 30, for example, can end inside a packet of 8.
    for packet in packets:
        if features % packet == 0 and all(
            at % packet == 0
            and values[start : start + packet] == [*range(at, at + packet)]
            for start, at in zip(
                range(0, features, packet), values[::packet], strict=True
            )
        ):
            return 0, features, packet, True
    return None


_OPERATORS: dict[type[ast.operator | ast.unaryop], Callable[..., int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}


def _evaluate(
    expression: ast.expr, index_name: str, features: int
) -> tuple[list[int], bool] | None:
    """The value of integer arithmetic on literals and on the Int32
    ``index_name``, for each of its values below ``features``, and whether
    Python computes it, ahead of the device.  ``None`` where the device may
    compute another one: it wraps in Int32, and truncates the quotient of a
    negative dividend that is floored here."""
    compute: Callable[..., int] | None = None
    ahead = True
    match expression:
        case ast.Constant(value=int(value)) if type(value) is int:
            return [value] * features, True
        case ast.Name(id=name) if name == index_name:
            return [*range(features)], False
        case ast.UnaryOp(op=op, operand=operand):
            operands = [operand]
        case ast.BinOp(left=left, op=op, right=right):
            operands = [left, right]
        case ast.Call(func=function, args=operands, keywords=[]):
            op, name = None, call_path_str(function)
            if name == "cutlass.Int32" and len(operands) == 1:
                ahead, compute = False, operator.pos
            elif name == "abs" and len(operands) == 1:
                compute = abs
            elif name == _PYTHON_MOD and len(operands) == 2:
                compute = operator.mod
        case _:
            return None
    # (by class: the nodes of a device function can be of their own types)
    for kind, run in _OPERATORS.items():
        compute = run if isinstance(op, kind) else compute
    sides = [_evaluate(operand, index_name, features) for operand in operands]
    if compute is None or not all(sides):
        return None
    columns = [side[0] for side in sides if side is not None]
    ahead = ahead and all(side[1] for side in sides if side is not None)
    if not ahead and not all(map(_fits_int64, columns)):
        return None
    if compute in (operator.floordiv, operator.mod) and (
        0 in columns[1]
        or not ahead
        and (
            min(columns[1]) < 0 or isinstance(op, ast.operator) and min(columns[0]) < 0
        )
    ):
        return None
    if compute in (operator.pow, operator.lshift, operator.rshift):
        count = max(columns[1])
        bits = max(value.bit_length() for value in columns[0])
        if compute is operator.pow:
            bits *= count
        elif compute is operator.lshift:
            bits += count
        # (``2**2**20`` has a million bits)
        if min(columns[1]) < 0 or bits > 128:
            return None
    result = [*map(compute, *columns)]
    if not ahead and not (min(result) >= -(2**31) and max(result) < 2**31):
        return None
    return result, ahead


def _fits_int64(values: list[int]) -> bool:
    """Whether the DSL has these integers as they are: ``2**64 - 1`` is -1 there."""
    return min(values) >= -(2**63) and max(values) < 2**63


def python_integer(expression: ast.expr) -> int | None:
    """The value of arithmetic on integer literals, which Python computes."""
    evaluated = _evaluate(expression, "", 1)
    return evaluated[0][0] if evaluated is not None and evaluated[1] else None


_COMPARISONS: dict[type[ast.cmpop], Callable[[int, int], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def holds_for_each(test: ast.expr, index_name: str, features: int) -> bool:
    """Whether ``test`` compares integers and is true for each value of
    ``index_name`` below ``features``: ``r < 1000`` or ``999 >= r`` for 1000."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    sides = [
        _evaluate(side, index_name, features)
        for side in (test.left, test.comparators[0])
    ]
    compare = next(
        (run for kind, run in _COMPARISONS.items() if isinstance(test.ops[0], kind)),
        None,
    )
    return (
        compare is not None
        and sides[0] is not None
        and sides[1] is not None
        and _fits_int64(sides[0][0] + sides[1][0])
        and all(map(compare, sides[0][0], sides[1][0]))
    )
