"""Address a flat tile's tensors by the remainder of its flat offset
(``cute_merged_flat_packets``).

A flattened tile over several dims walks one flat offset and decodes every
dim's coordinate from it, the last dim fastest::

    offsets = lane_base + cutlass.Int32(vec_lane)
    indices_2 = offsets % 3025
    indices_1 = offsets // 3025 % 128
    indices_0 = offsets // 387200

A tensor that the tile does not cover (a part of a concatenation along dim
1: ``x0[tile_n, tile_c, tile_s]`` under ``tile_c.index < 64``) is addressed
coordinate by coordinate, ``indices_0 * 193600 + indices_1 * 3025 +
indices_2``, and masked by one of them, ``indices_1 < 64``.  Where the
innermost extent is a multiple of the vector lanes, the lanes of a packet
share every outer coordinate (``lane_invariant_division``) and step by one
along the innermost.  Where it is not (3025 elements a row and eight
lanes), a packet crosses rows: its lanes hold two values of ``indices_1``,
neither coordinate is the lane's base plus the lane, and the loads stay
single elements behind a division and a remainder each.

The tensor is still contiguous across those rows.  Two neighbouring
coordinates ``hi = (o // (P * E)) % F`` and ``lo = (o // P) % E`` whose
strides are ``E * s`` and ``s`` address ``s * ((o // P) % (E * F))``: the
remainder of the offset by both extents.  With ``P = 1`` and ``E * F`` a
multiple of the lanes that is the base's remainder plus the lane, which
the affine vectorizer takes as a packet.  A shift of the outer coordinate
(the second part's ``indices_1 - 64``) moves the remainder by a constant.
A bound on a coordinate is a bound on the remainder below it: ``(o // P) %
E < K`` exactly when ``o % (P * E) < K * P``, one value for a packet when
``P * E`` and ``K * P`` are multiples of the lanes.

``FlatCoordinates`` follows the coordinates a vector loop's body decodes
from its lane offsets and rewrites two things in the statements behind
them, for ``lane_invariant_division``'s copy of the loop that the affine
vectorizer tries where the loop as written declines:

- a pointer's last two (or more) coordinate terms, where the strides say
  that the tensor is contiguous across them and their joint extent is a
  multiple of the lanes, become one term of the base's remainder plus the
  lane;
- a comparison of a coordinate with an integer constant, where the
  remainder it bounds is one value for the packet, compares the base's
  remainder.

Both are integer identities for a lane offset that is proven nonnegative
with no step wrapping (the caller's ``offsets``): every index, mask and
address keeps its value, so the loop computes what it computed.  What
changes is what the vectorizer can prove about it.  Coordinates are
recognized by their spelling (``o % E``, ``o // P % E``, ``o // P``, sums
with integer constants, signed casts, names bound to these), strides are
the tensors' static ones.  Anything else is left as it is.

A shifted coordinate is one only while it fits Int32 for every value the
coordinate takes: ``indices_1 + 2147483640`` wraps at channel 8, where the
kernel's comparison of it reads the wrapped value and an integer identity
does not.  Where an operand is unsigned the kernel's arithmetic is unsigned
(the DSL promotes a mixed pair of one width to unsigned): a coordinate that
is under an unsigned cast, is decoded from one (``cutlass.Uint32(o) //
3025``), or is shifted by or compared with an unsigned value
(``indices_1 - cutlass.Uint32(64)``, ``< cutlass.Uint32(64)``, a name that
holds one).  Such a coordinate takes no shift below zero
(``cutlass.Uint32(indices_1) - 64`` wraps at channel 0), and such a
comparison takes no negative side; a signed cast around a value makes it
signed again (``FlatCoordinates.unsigned``).
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from ._ast_pass_utils import reparse_expr

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
_SIGNED_CASTS = frozenset(("cutlass.Int32", "cutlass.Int64"))
_UNSIGNED_CASTS = frozenset(("cutlass.Uint32", "cutlass.Uint64"))
# ``(digit operand, digit < bound)`` of a comparison call and operator: the
# four that say ``digit < bound`` or ``digit >= bound``.
_CALLS: dict[str, tuple[int, bool]] = {
    "operator.lt": (0, True),
    "operator.ge": (0, False),
    "operator.gt": (1, True),
    "operator.le": (1, False),
}
_OPERATORS: tuple[tuple[type[ast.cmpop], int, bool], ...] = (
    (ast.Lt, 0, True),
    (ast.GtE, 0, False),
    (ast.Gt, 1, True),
    (ast.LtE, 1, False),
)


@dataclasses.dataclass(frozen=True)
class Coordinate:
    """``(o // prefix) % extent + shift`` of a lane offset ``o`` whose base
    is spelled ``base``; ``extent`` None for a quotient that does not wrap
    (a flat tile's outermost coordinate)."""

    base: str
    prefix: int
    extent: int | None
    shift: int = 0
    # The names ``base`` reads: the coordinate holds while none is rebound.
    reads: frozenset[str] = frozenset()
    # Under an unsigned cast: the kernel computes with it as an unsigned
    # value.
    unsigned: bool = False


@dataclasses.dataclass(frozen=True)
class FlatOffset:
    """A lane offset ``base + lane`` of the vector loop: ``base`` a multiple
    of the lanes, nonnegative, and ``upper`` an upper bound of the offset,
    both proven with no step wrapping."""

    base: ast.expr
    upper: int


class FlatCoordinates:
    """The coordinates one vector loop decodes from its lane offsets, by the
    names bound to them, and the rewrites of the module docstring."""

    def __init__(
        self,
        strides: Mapping[tuple[str, int], int],
        lane: str,
        width: int,
        constant_of: Callable[[ast.expr], int | None],
        holds_unsigned: Callable[[ast.AST], bool],
    ) -> None:
        self.strides = strides
        self.lane = lane
        self.width = width
        # The value of an integer constant, through casts and names, and
        # whether an expression holds an unsigned cast or reads a name
        # whose value holds one (``lane_invariant_division._Facts``).
        self.constant_of = constant_of
        self.holds_unsigned = holds_unsigned
        self.names: dict[str, Coordinate] = {}
        self.rewrites = 0

    def unsigned(self, node: ast.expr) -> bool:
        """Whether the kernel computes ``node`` as an unsigned value: it is
        under an unsigned cast, or an operand of its arithmetic is, with no
        signed cast around it.  A name by the coordinate bound to it, else
        by what its value holds."""
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            path = call_path_str(node.func)
            if path in _SIGNED_CASTS:
                return False
            if path in _UNSIGNED_CASTS:
                return True
        if isinstance(node, ast.Constant):
            return False
        if isinstance(node, ast.Name):
            found = self.names.get(node.id)
            return found.unsigned if found is not None else self.holds_unsigned(node)
        if isinstance(node, ast.BinOp):
            return self.unsigned(node.left) or self.unsigned(node.right)
        return self.holds_unsigned(node)

    def bind(self, target: str, coordinate: Coordinate | None) -> None:
        self.names.pop(target, None)
        if coordinate is not None:
            self.names[target] = coordinate

    def forget(self, names: AbstractSet[str]) -> None:
        """Drop the coordinates bound to ``names`` and those whose base
        reads one of them: a rebound name is another value."""
        for name, coordinate in list(self.names.items()):
            if name in names or coordinate.reads & names:
                del self.names[name]

    def coordinate(
        self, node: ast.expr, offsets: Mapping[str, FlatOffset]
    ) -> Coordinate | None:
        """The coordinate ``node`` spells, of a lane offset in ``offsets``
        (by name; a coordinate's own ``base`` is that offset's base)."""
        if isinstance(node, ast.Name):
            found = self.names.get(node.id)
            if found is not None and any(
                ast.unparse(offset.base) == found.base for offset in offsets.values()
            ):
                return found
            return None
        if isinstance(node, ast.Call):
            path = call_path_str(node.func)
            if len(node.args) != 1 or node.keywords:
                return None
            if path in _SIGNED_CASTS:
                inner = self.coordinate(node.args[0], offsets)
                if inner is None or not inner.unsigned:
                    return inner
                return dataclasses.replace(inner, unsigned=False)
            if path in _UNSIGNED_CASTS:
                # A shifted coordinate may be negative, which an unsigned
                # cast does not keep.
                inner = self.coordinate(node.args[0], offsets)
                if inner is None or inner.shift != 0:
                    return None
                return dataclasses.replace(inner, unsigned=True)
            return None
        if not isinstance(node, ast.BinOp):
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = 1 if isinstance(node.op, ast.Add) else -1
            pairs = [(node.left, node.right)]
            if sign == 1:
                pairs.append((node.right, node.left))
            for operand, constant in pairs:
                shift = self.constant_of(constant)
                inner = self.coordinate(operand, offsets)
                if shift is not None and inner is not None:
                    shifted = dataclasses.replace(
                        inner,
                        shift=inner.shift + sign * shift,
                        unsigned=inner.unsigned or self.unsigned(constant),
                    )
                    # The sum as the kernel computes it, in 32 bits: no
                    # value of the coordinate may wrap it, below zero
                    # either where the kernel's arithmetic is unsigned.
                    top = self.top(shifted, offsets)
                    if (
                        top is None
                        or shifted.shift < (0 if shifted.unsigned else _INT32_MIN)
                        or top + shifted.shift > _INT32_MAX
                    ):
                        return None
                    return shifted
            return None
        if not isinstance(node.op, (ast.Mod, ast.FloorDiv)):
            return None
        divisor = self.constant_of(node.right)
        if divisor is None or divisor <= 0:
            return None
        dividend = _strip_casts(node.left)
        if isinstance(dividend, ast.Name) and dividend.id in offsets:
            base = offsets[dividend.id].base
            inner = Coordinate(
                ast.unparse(base), 1, None, reads=frozenset(names_read(base))
            )
        else:
            found = self.coordinate(dividend, offsets)
            if found is None or found.extent is not None or found.shift:
                return None
            inner = found
        # The quotient or remainder of a nonnegative offset is the same
        # number either way; what an unsigned operand changes is the
        # arithmetic on it afterwards.
        unsigned = self.unsigned(node.left) or self.unsigned(node.right)
        if isinstance(node.op, ast.Mod):
            return dataclasses.replace(inner, extent=divisor, unsigned=unsigned)
        return dataclasses.replace(
            inner, prefix=inner.prefix * divisor, unsigned=unsigned
        )

    def top(
        self, coordinate: Coordinate, offsets: Mapping[str, FlatOffset]
    ) -> int | None:
        """The largest value of ``coordinate`` without its shift: its extent
        less one, or the quotient of its offset's upper bound."""
        if coordinate.extent is not None:
            return coordinate.extent - 1
        uppers = [
            offset.upper
            for offset in offsets.values()
            if ast.unparse(offset.base) == coordinate.base
        ]
        return max(uppers) // coordinate.prefix if uppers else None

    def rewrite(self, value: ast.expr, offsets: Mapping[str, FlatOffset]) -> ast.expr:
        """``value`` with its merged pointer terms and base comparisons."""
        if not self.names or not offsets:
            return value
        owner = self
        bases = {ast.unparse(offset.base): offset for offset in offsets.values()}

        class Merge(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.Call)
                found = _CALLS.get(call_path_str(visited.func) or "")
                if found is None or len(visited.args) != 2 or visited.keywords:
                    return visited
                side, below = found
                compared = owner.compare(
                    visited.args[side], visited.args[1 - side], below, offsets, bases
                )
                return visited if compared is None else compared

            def visit_Compare(self, node: ast.Compare) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.Compare)
                if len(visited.ops) != 1:
                    return visited
                operands = [visited.left, visited.comparators[0]]
                for op, side, below in _OPERATORS:
                    if isinstance(visited.ops[0], op):
                        compared = owner.compare(
                            operands[side], operands[1 - side], below, offsets, bases
                        )
                        return visited if compared is None else compared
                return visited

            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.BinOp)
                if not isinstance(visited.op, ast.Add):
                    return visited
                merged = owner.merge(visited, offsets, bases)
                return visited if merged is None else merged

        result = Merge().visit(value)
        assert isinstance(result, ast.expr)
        return result

    def compare(
        self,
        digit: ast.expr,
        bound: ast.expr,
        below: bool,
        offsets: Mapping[str, FlatOffset],
        bases: Mapping[str, FlatOffset],
    ) -> ast.expr | None:
        """``digit < bound`` (``below``) or ``digit >= bound`` on the base's
        remainder, where that is the comparison's value for every lane."""
        coordinate = self.coordinate(digit, offsets)
        limit = self.constant_of(bound)
        if coordinate is None or limit is None:
            return None
        if (coordinate.unsigned or self.unsigned(bound)) and (
            limit < 0 or coordinate.shift < 0
        ):
            # The kernel compares the two as unsigned values, where a
            # negative one is a large one.
            return None
        width = self.width
        if coordinate.prefix % width == 0:
            # One value a packet as it is: its quotient divides the base.
            return None
        # ``(o // P) % E + shift < limit`` iff ``o % (P * E) < (limit - shift)
        # * P``: the remainder is the coordinate times ``P`` plus less than
        # ``P``.  (Without the wrap, ``o`` itself.)
        threshold = (limit - coordinate.shift) * coordinate.prefix
        modulus = (
            None if coordinate.extent is None else coordinate.prefix * coordinate.extent
        )
        if (
            threshold % width
            or abs(threshold) > _INT32_MAX
            or (modulus is not None and (modulus % width or modulus > _INT32_MAX))
        ):
            return None
        left = reparse_expr(bases[coordinate.base].base)
        if modulus is not None:
            left = ast.BinOp(left=left, op=ast.Mod(), right=ast.Constant(modulus))
        self.rewrites += 1
        return ast.Compare(
            left=left,
            ops=[ast.Lt() if below else ast.GtE()],
            comparators=[ast.Constant(threshold)],
        )

    def term(
        self, node: ast.expr, offsets: Mapping[str, FlatOffset]
    ) -> tuple[Coordinate, int, ast.expr] | None:
        """``(coordinate, stride, the stride as written)`` of a pointer term
        ``coordinate * stride`` (either order)."""
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
            return None
        for index, scale in ((node.left, node.right), (node.right, node.left)):
            stride = self.stride(scale)
            if stride is None:
                continue
            coordinate = self.coordinate(index, offsets)
            if coordinate is not None:
                return coordinate, stride, scale
        return None

    def stride(self, node: ast.expr) -> int | None:
        """The value of an integer constant or of a tensor's static stride,
        ``T.layout.stride[k]``, under integer casts."""
        constant = self.constant_of(node)
        if constant is not None:
            return constant
        node = _strip_casts(node)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "stride"
            and isinstance(node.value.value, ast.Attribute)
            and node.value.value.attr == "layout"
            and isinstance(node.value.value.value, ast.Name)
        ):
            return self.strides.get((node.value.value.value.id, node.slice.value))
        return None

    def merge(
        self,
        node: ast.BinOp,
        offsets: Mapping[str, FlatOffset],
        bases: Mapping[str, FlatOffset],
    ) -> ast.expr | None:
        """``rest + hi * (E * s) + lo * s`` as ``rest + remainder * s``."""
        low = self.term(node.right, offsets)
        if low is None:
            return None
        coordinate, stride, scale = low
        width = self.width
        if coordinate.prefix != 1 or (
            coordinate.extent is not None and coordinate.extent % width == 0
        ):
            # No remainder of the offset itself, or one that is the base's
            # plus the lane already.
            return None
        rest = node.left
        joined = False
        while (
            coordinate.extent is not None
            and isinstance(rest, ast.BinOp)
            and isinstance(rest.op, ast.Add)
            and (high := self.term(rest.right, offsets)) is not None
            and high[0].base == coordinate.base
            and high[0].prefix == coordinate.prefix * coordinate.extent
            and high[1] == coordinate.extent * stride
        ):
            coordinate = dataclasses.replace(
                coordinate,
                extent=(
                    None
                    if high[0].extent is None
                    else coordinate.extent * high[0].extent
                ),
                shift=high[0].shift * coordinate.extent + coordinate.shift,
            )
            rest = rest.left
            joined = True
        if not joined or (
            coordinate.extent is not None and coordinate.extent % width != 0
        ):
            return None
        # The merged index times its stride stays inside Int32, as each of
        # the terms it replaces does for the elements the tensor holds.  It
        # is written as an Int32 whatever the signedness of the coordinates
        # it joins: an address takes their numbers, which are the same
        # either way (an unsigned coordinate is never shifted below zero).
        offset = bases[coordinate.base]
        top = offset.upper if coordinate.extent is None else coordinate.extent - 1
        reach = max(abs(coordinate.shift), abs(top + coordinate.shift))
        if reach * abs(stride) > _INT32_MAX:
            return None
        index: ast.expr = reparse_expr(offset.base)
        if coordinate.extent is not None:
            index = ast.BinOp(
                left=index, op=ast.Mod(), right=ast.Constant(coordinate.extent)
            )
        index = ast.BinOp(
            left=index, op=ast.Add(), right=ast.Name(id=self.lane, ctx=ast.Load())
        )
        if coordinate.shift:
            index = ast.BinOp(
                left=index,
                op=ast.Add() if coordinate.shift > 0 else ast.Sub(),
                right=ast.Constant(abs(coordinate.shift)),
            )
        self.rewrites += 1
        return ast.BinOp(
            left=rest,
            op=ast.Add(),
            right=ast.BinOp(
                left=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="cutlass", ctx=ast.Load()),
                        attr="Int32",
                        ctx=ast.Load(),
                    ),
                    args=[index],
                    keywords=[],
                ),
                op=ast.Mult(),
                right=reparse_expr(scale),
            ),
        )


def _strip_casts(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and call_path_str(node.func) in _SIGNED_CASTS | _UNSIGNED_CASTS
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    return node
