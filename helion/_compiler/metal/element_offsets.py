"""Fragment operand elements' view addresses as a lane base plus a constant.

A fragment run's loop writes each lane element of its A and B fragments in
its own block (``fragment_mma``'s ``element_lines``): the element's index
``_fi`` and the step ``_fs`` are compile-time constants there, and its
positions (``_e_m``, ``_e_k``, ``_e_n``, :meth:`FragmentAtom.side_decls`)
each sum lane terms (``_fm``, ``_fn``, a SIMD group's row base) and constant
terms (of ``_fi`` and ``_fs``).  A view's element loads at
``static_cast(int, (o + _e_k)) * stride + ...`` (``_view_terms``), so each
element's offset adds its own constant inside the loop-varying origin's
sum.  The Metal compiler then keeps a per-element loop-invariant part of
each address live across a K loop (lane terms plus the element's
constant), where the elements could share one loop-varying lane base and
each add its constant as the load's immediate offset.

:func:`split_element_offsets` rewrites an element's view loads so that its
constant comes last: ``(static_cast(int, (o + static_cast(int, lane))) *
stride + ...) + c``, where ``lane + c`` is the position the declaration
gives (an ``int``: the cast keeps a SIMD group's ``uint`` index from
wrapping an origin below 0).  The values are the same.  An element of a dim
clamped at its extent (``fragment_mma._CLAMPED``, a row or column past M's
or N's extent, whose value is never stored) whose position lies past the
extent for every lane, its constant alone reaching it, reads 0 instead of
loading: at a few rows, the rows of a 16-row fragment past them.  Its lane
terms must be at least 0 for that: only the lane indices ``_fm`` and ``_fn``
and the SIMD group's index, times positive constants (:data:`_LANE_NAMES`).
"""

from __future__ import annotations

import ast
import copy
import operator
from typing import TYPE_CHECKING

from .lane_fold import INSIDE_LOAD
from .lane_fold import tl_load
from .operand_elements import SIMDGROUP

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection

#: The names a declaration's constant terms may read: the element's index
#: and the step, compile-time constants in the element's block.
_CONSTANT_NAMES = frozenset({"_fi", "_fs"})

#: The names of lane terms known to be at least 0: a lane's row and column
#: indices in its fragment and its SIMD group's index.
_LANE_NAMES = frozenset({"_fm", "_fn", SIMDGROUP})


def split_element_offsets(
    body: list[ast.stmt],
    decls: tuple[str, ...],
    step: int,
    element: int,
    names: Collection[str],
    clamped: Collection[str],
) -> list[ast.stmt]:
    """``body``, a view element's statements under ``decls`` (``"name =
    expr"`` each) at step ``step`` and element index ``element``, with its
    loads' offsets as a lane base plus a constant over the positions in
    ``names``, and 0 for a load whose position in ``clamped`` (dims clamped
    at their extent, whose tile origins are at least 0) lies past a
    constant extent at every lane (the module docstring)."""
    splits = {}
    for decl in decls:
        name, _, expr = decl.partition("=")
        name = name.strip()
        if name not in names:
            continue
        split = _split(ast.parse(expr.strip(), mode="eval").body, step, element)
        if split is not None:
            splits[name] = split
    if not splits:
        return body
    rewriter = _Rewrite(splits, frozenset(clamped))
    return [rewriter.visit(copy.deepcopy(stmt)) for stmt in body]


def _split(
    expr: ast.expr, step: int, element: int
) -> tuple[ast.expr | None, int, bool] | None:
    """``expr`` as its lane terms (None if it has none), the value of its
    constant terms at ``step`` and ``element``, and whether the lane terms
    are at least 0 (only :data:`_LANE_NAMES`, times positive constants);
    None where a term reads both kinds."""
    terms = _terms(expr)
    if terms is None:
        return None
    lane: list[ast.expr] = []
    constant = 0
    nonnegative = True
    for coefficient, term in terms:
        names = {n.id for n in ast.walk(term) if isinstance(n, ast.Name)}
        if names <= _CONSTANT_NAMES:
            value = _evaluate(term, {"_fi": element, "_fs": step})
            if value is None:
                return None
            constant += coefficient * value
        elif names & _CONSTANT_NAMES:
            return None
        else:
            nonnegative = nonnegative and (
                coefficient > 0
                and names <= _LANE_NAMES
                and not any(
                    isinstance(n, (ast.Sub, ast.USub, ast.Invert))
                    for n in ast.walk(term)
                )
            )
            lane.append(
                term
                if coefficient == 1
                else ast.BinOp(ast.Constant(coefficient), ast.Mult(), term)
            )
    if not lane:
        return None, constant, True
    base = lane[0]
    for term in lane[1:]:
        base = ast.BinOp(base, ast.Add(), term)
    return base, constant, nonnegative


#: The integer operations a constant term may use.
_OPERATIONS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Mult: operator.mul,
    ast.RShift: operator.rshift,
    ast.LShift: operator.lshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}


def _evaluate(node: ast.expr, names: dict[str, int]) -> int | None:
    """The value of the integer expression ``node`` of ``names``; None for
    any other expression."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        left = _evaluate(node.left, names)
        right = _evaluate(node.right, names)
        if left is None or right is None:
            return None
        return _OPERATIONS[type(node.op)](left, right)
    return None


def _terms(expr: ast.expr, coefficient: int = 1) -> list[tuple[int, ast.expr]] | None:
    """``expr`` as a sum of coefficients times terms, distributing an
    integer constant over a parenthesized sum; None for a subtraction."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _terms(expr.left, coefficient)
        right = _terms(expr.right, coefficient)
        return None if left is None or right is None else [*left, *right]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub):
        return None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        for factor, rest in ((expr.left, expr.right), (expr.right, expr.left)):
            if (
                isinstance(factor, ast.Constant)
                and type(factor.value) is int
                and isinstance(rest, ast.BinOp)
                and isinstance(rest.op, ast.Add)
            ):
                return _terms(rest, coefficient * factor.value)
    return [(coefficient, expr)]


class _Rewrite(ast.NodeTransformer):
    """Each view load's offset with the elements' constants last; a load of
    a position every lane holds past a clamped dim's extent, 0."""

    def __init__(
        self,
        splits: dict[str, tuple[ast.expr | None, int, bool]],
        clamped: frozenset[str],
    ) -> None:
        self.splits = splits
        self.clamped = clamped

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        load = tl_load(node)
        if load is None or not load.args:
            return node
        offset = _pointer_offset(load.args[0])
        if offset is None:
            return node
        rewritten = self._split_offset(offset)
        if rewritten is _PAST:
            return ast.Constant(0)
        if not isinstance(rewritten, ast.expr):
            return node
        pointer = load.args[0]
        assert isinstance(pointer, ast.BinOp)
        load.args[0] = ast.BinOp(pointer.left, ast.Add(), rewritten)
        for keyword in load.keywords:
            if keyword.arg == INSIDE_LOAD and (
                inside := _pointer_offset(keyword.value)
            ):
                moved = self._split_offset(inside)
                if isinstance(moved, ast.expr):
                    assert isinstance(keyword.value, ast.BinOp)
                    keyword.value = ast.BinOp(keyword.value.left, ast.Add(), moved)
        return node

    def _split_offset(self, offset: ast.expr) -> ast.expr | object | None:
        """``offset`` (a sum of ``_view_terms``' terms) with the split
        terms' constants added last, :data:`_PAST` where a term's position
        lies past its clamped extent at every lane, None where no term
        splits or where the folded constant would not fit the terms' type
        (int, or long for a wide view)."""
        terms = _flatten(offset)
        lane_terms: list[ast.expr] = []
        constants: list[ast.expr] = []
        constant = 0
        changed = False
        narrow = False
        for term in terms:
            split = self._term(term)
            if split is _PAST:
                return _PAST
            if split is None:
                lane_terms.append(term)
                continue
            assert isinstance(split, tuple)
            changed = True
            lane_term, value, stride, kind = split
            narrow = narrow or kind == "int"
            lane_terms.append(lane_term)
            if isinstance(stride, ast.Constant) and type(stride.value) is int:
                constant += value * stride.value
            elif value:
                # In the term's type: a wide view's runtime stride times
                # the constant may pass 2**31.
                factor: ast.expr = ast.Constant(value)
                if kind == "long":
                    factor = ast.Call(
                        ast.Name("static_cast", ast.Load()),
                        [ast.Name("long", ast.Load()), factor],
                        [],
                    )
                constants.append(ast.BinOp(factor, ast.Mult(), stride))
        if not changed:
            return None
        bound = 2**31 if narrow else 2**63
        if not -bound < constant < bound:
            # An element in the view lies at an offset in [0, 2**31) (a view
            # whose offsets may pass int is wide, its terms long), and each
            # sum of int terms, the offsets of some dims less their
            # constants, then lies in (-constant, offset]: inside int while
            # the constant is, whatever the origins.  A wide view's constant
            # must fit long, as its literal.  Past either, the terms stay
            # as they are.
            return None
        if constant:
            constants.append(ast.Constant(constant))
        result = lane_terms[0]
        for term in lane_terms[1:]:
            result = ast.BinOp(result, ast.Add(), term)
        for term in constants:
            result = ast.BinOp(result, ast.Add(), term)
        return result

    def _term(
        self, term: ast.expr
    ) -> tuple[ast.expr, int, ast.expr, str] | object | None:
        """A ``static_cast(T, position) * stride`` term as its lane term, its
        constant, its stride and ``T``; :data:`_PAST` for a clamped position
        past its extent at every lane; None for any other term."""
        if not (
            isinstance(term, ast.BinOp)
            and isinstance(term.op, ast.Mult)
            and _is_cast(term.left)
        ):
            return None
        cast = term.left
        assert isinstance(cast, ast.Call)
        kind, position = cast.args
        assert isinstance(kind, ast.Name)
        stride = term.right
        at = _position(position)
        if at is not None:
            origin, name = at
            split = self.splits.get(name)
            if split is None:
                return None
            lane, value, _ = split
            if (
                value < 0
                or kind.id == "int"
                and not (
                    isinstance(stride, ast.Constant)
                    and type(stride.value) is int
                    and stride.value >= 0
                )
            ):
                # An int term's split needs its stride known and at least 0
                # (:meth:`_split_offset` bounds the sums by it).
                return None
            # The lane terms in the declared position's type: a SIMD group's
            # index is a uint, which an origin below 0 would wrap.
            moved = (
                origin
                if lane is None
                else ast.BinOp(
                    origin,
                    ast.Add(),
                    ast.Call(
                        ast.Name("static_cast", ast.Load()),
                        [ast.Name("int", ast.Load()), lane],
                        [],
                    ),
                )
            )
            lane_term = ast.BinOp(
                ast.Call(cast.func, [kind, moved], []), ast.Mult(), stride
            )
            return lane_term, value, stride, kind.id
        clamped = _clamped(position)
        if clamped is not None and clamped[0] in self.clamped:
            name, extent = clamped
            split = self.splits.get(name)
            # The origin (a tile's first row or column) and the lane terms
            # are at least 0, so a constant at the extent puts every lane
            # past it.
            if split is not None and split[2] and split[1] >= extent:
                return _PAST
        return None


#: :meth:`_Rewrite._term`'s answer for a position past its extent.
_PAST = object()


def _pointer_offset(pointer: ast.expr) -> ast.expr | None:
    """The offset of ``tensor + (offset)``, else None."""
    if (
        isinstance(pointer, ast.BinOp)
        and isinstance(pointer.op, ast.Add)
        and isinstance(pointer.left, ast.Name)
    ):
        return pointer.right
    return None


def _flatten(expr: ast.expr) -> list[ast.expr]:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return [*_flatten(expr.left), *_flatten(expr.right)]
    return [expr]


def _is_cast(node: ast.expr) -> bool:
    """Whether ``node`` is ``static_cast(int, x)`` or ``static_cast(long, x)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "static_cast"
        and len(node.args) == 2
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in ("int", "long")
    )


def _position(node: ast.expr) -> tuple[ast.expr, str] | None:
    """The origin and position name of ``(origin + name)``."""
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and isinstance(node.right, ast.Name)
    ):
        return node.left, node.right.id
    return None


def _clamped(node: ast.expr) -> tuple[str, int] | None:
    """The position name and constant extent of a clamped position,
    ``(o + name) if (o + name) < extent else o``."""
    if not (
        isinstance(node, ast.IfExp)
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Lt)
        and isinstance(extent := node.test.comparators[0], ast.Constant)
        and type(extent.value) is int
    ):
        return None
    at = _position(node.body)
    tested = _position(node.test.left)
    if (
        at is None
        or tested is None
        or at[1] != tested[1]
        or ast.dump(at[0]) != ast.dump(tested[0])
    ):
        return None
    if ast.dump(node.orelse) != ast.dump(at[0]):
        return None
    return at[1], extent.value
