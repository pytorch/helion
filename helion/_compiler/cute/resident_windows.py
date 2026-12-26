"""The window of a tensor that the features of a resident row read.

A row of a resident reduction (``resident_reductions``) is staged as one
contiguous copy when its features are contiguous.  A load at another function
of the feature reads no contiguous row, but often the most part of one: the 62
leading elements of each run of 64 (a padded buffer that a view flattens,
``x[64 * (r // 62) + r % 62 + pitch * row]``), or a row reversed or permuted.
``feature_window`` splits such an offset into a part of the row and
a part of the feature, and evaluates the second for every feature: the stage
then holds the window from its least to its greatest value, and each load
reads its element there. When that span has too many gaps but whole packets
are contiguous, the stage holds just those packets in feature order.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import operator
from typing import TYPE_CHECKING

from ._ast_pass_utils import call_path_str
from .affine_vector_io import _PYTHON_MOD
from .persistent_branch_vec import _lane_scale_value

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

# A window is staged when the row reads at least this share of its elements,
# one in ``_WINDOW_SPARSITY``: a copy of at most twice what the row needs.  Two
# grains (below) are staged for whatever the row reads of them.
_WINDOW_SPARSITY = 2
# The elements of a 16-byte copy of the narrowest dtype staged. Round a
# dense window's start and length to this grain. Packed rows instead use
# the packet of the actual dtype.
_WINDOW_GRAIN = 8


@dataclasses.dataclass(frozen=True)
class FeatureWindow:
    """A stage of ``count`` elements. Feature ``r`` reads ``position`` in it.
    The stage holds either the span at ``base + first`` or, when packed,
    whole packets copied from the original offsets of their first features."""

    base: str
    first: int
    count: int
    position: str
    packed: bool = False


def feature_window(
    offset: ast.expr,
    index_name: str,
    features: int,
    tensor_strides: Mapping[tuple[str, int], int],
    is_integer: Callable[[ast.expr], bool],
    *,
    packet: int | None = None,
) -> FeatureWindow | None:
    """The window of a load at ``offset``, or ``None`` where the features'
    part of it depends on the row, is no known integer function, or reads
    too little of its window in runs shorter than a packet."""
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
    bounds = _bounds(position, index_name, features, packet)
    if bounds is None:
        return None
    first, count, packed = bounds
    if packed:
        position = index_name
    elif first:
        position = f"{position} - {first}"
    return FeatureWindow(
        base=" + ".join(base) or "0",
        first=first,
        count=count,
        position=position,
        packed=packed,
    )


@functools.lru_cache(maxsize=256)
def _bounds(
    position: str, index_name: str, features: int, packet: int | None
) -> tuple[int, int, bool] | None:
    """The start, length and packing of the window, independent of the row."""
    values = _values(ast.parse(position, mode="eval").body, index_name, features)
    if not values or min(values) < 0:
        return None
    first = min(values) // _WINDOW_GRAIN * _WINDOW_GRAIN
    count = -(-(max(values) + 1 - first) // _WINDOW_GRAIN) * _WINDOW_GRAIN
    # Keep the existing copy at base + column when the window fits its
    # density budget. No per-packet address calculation is needed there.
    # Count distinct positions: 1024 features read just 8 elements at
    # ``128 * (r // 128)``.
    distinct = len(set(values))
    if count <= _WINDOW_SPARSITY * max(distinct, _WINDOW_GRAIN):
        return first, count, False
    # A permuted tensor can have a whole plane between consecutive runs:
    #   flat[(r // 32) * plane + row * 32 + r % 32]
    # Copy each packet from its first feature to shared[r:r+packet]. Check
    # every lane: a run of 30, for example, can end inside a packet of 8.
    # Whole packets also make _stage_width(features, dtype) exactly the
    # width whose adjacency we prove here.
    if packet is None or features % packet:
        return None
    for start in range(0, features, packet):
        at = values[start]
        if at % packet or values[start : start + packet] != list(
            range(at, at + packet)
        ):
            return None
    return 0, features, True


def _values(node: ast.expr, index_name: str, features: int) -> list[int] | None:
    """The value of ``node`` for each feature, or ``None`` where the device
    may compute another one than this does: anything but sums, products,
    floor divisions and moduli by a positive literal, or a value on the way
    that wraps in Int32."""
    result: list[int] | None = None
    match node:
        case ast.Constant(value=int(value)) if type(value) is int:
            result = [value] * features
        case ast.Name(id=name) if name == index_name:
            result = [*range(features)]
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            if values := _values(operand, index_name, features):
                result = [-value for value in values]
        case ast.BinOp(left=left, op=ast.Add() | ast.Sub() | ast.Mult() as op):
            sides = [_values(side, index_name, features) for side in (left, node.right)]
            if sides[0] and sides[1]:
                compute = _ARITHMETIC[type(op)]
                result = [*map(compute, sides[0], sides[1])]
        case ast.BinOp(left=left, op=ast.FloorDiv(), right=right):
            divisor = _positive_literal(right)
            values = _values(left, index_name, features)
            # (a negative dividend: floored here, truncated or not there)
            if divisor and values and min(values) >= 0:
                result = [value // divisor for value in values]
        case ast.Call(args=[operand, *rest], keywords=[]):
            name = call_path_str(node.func)
            if name == "cutlass.Int32" and not rest:
                result = _values(operand, index_name, features)
            elif name == _PYTHON_MOD and len(rest) == 1:
                divisor = _positive_literal(rest[0])
                values = _values(operand, index_name, features)
                if divisor and values:
                    result = [value % divisor for value in values]
    if result and min(result) >= -(2**31) and max(result) < 2**31:
        return result
    return None


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _positive_literal(node: ast.expr) -> int | None:
    """The value of an integer literal that is positive as an Int32."""
    while (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == "cutlass.Int32"
        and len(node.args) == 1
    ):
        node = node.args[0]
    value = node.value if isinstance(node, ast.Constant) else None
    return value if type(value) is int and 0 < value < 2**31 else None
