"""Proof that a tile loop over a runtime range runs whole tiles alone.

``for tile in hl.tile(0, end, block_size=step)`` ends in a partial tile
unless ``end`` is a multiple of ``step``.  Helion masks the elements of such
a tile past ``end`` (the Triton lowering puts the loop's mask on every load
along a dim of the block's size), so a lowering that stages the loop's tiles
without predicates has to know there is none.  The paged-attention example
walks the pages below the causal diagonal that way::

    full_pages = (diag_start // (pages * page_size)) * pages
    full_pages = torch.minimum(full_pages, num_blocks)
    for tile_p in hl.tile(full_pages, block_size=pages):
        ...

``full_pages`` is a multiple of ``pages`` where the first operand of the
minimum is the smaller one, which the kernel's arithmetic implies under its
root guard (``q_block_offset < query_len``).  ``WholeRange`` proves exactly
that shape:

- ``end`` is ``x * step``, or ``minimum(x * step, other)`` with
  ``x * step <= other``;
- ``a <= minimum(b, c)`` from ``a <= b`` and ``a <= c``;
- ``(d // (m * p)) * m <= (k + p - 1) // p`` from ``d <= k`` for positive
  ``m`` and ``p``: whole tiles of ``m`` pages below ``d`` keys are pages
  below ``d``, and the pages of ``k`` keys cover ``k``;
- ``a <= b`` for sums, differences and products whose difference is a
  known nonnegative value plus a nonnegative constant: the root guard's
  ``lhs < rhs`` gives ``rhs - lhs - 1``, a block size ``s`` gives ``s - 1``.

The values are the kernel's integers, taken exactly: the proof assumes that
the sums, differences and products it looks through do not overflow their
dtype (lengths and offsets of an indexable tensor; the example subtracts
its int32 lengths before ``index_dtype=torch.int64`` widens them).  The
lowering does not rest on that assumption alone: a loop proved whole
asserts it per CTA where it runs, and an input that breaks it stops the
kernel instead of staging a tile past the range (``Loop.whole_trips``).  A
value the proof does not look through (a load, a reduction, a quotient
inside a sum) is one unknown integer.

Anything else is not proved, and the caller keeps the loop's tile mask.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable

    from torch.fx import Node

_ADD = (torch.ops.aten.add.Tensor, operator.add)
_SUB = (torch.ops.aten.sub.Tensor, operator.sub)
_MUL = (torch.ops.aten.mul.Tensor, operator.mul)
_MIN = (torch.ops.aten.minimum.default,)
_LT = (torch.ops.aten.lt.Tensor, torch.ops.aten.lt.Scalar)
_FLOOR_DIV = (torch.ops.aten.div.Tensor_mode,)


def _minus(lhs: sympy.Expr, rhs: sympy.Expr) -> sympy.Expr:
    return sympy.expand(sympy.Add(lhs, sympy.Mul(sympy.Integer(-1), rhs)))


def _is_call(value: object, targets: tuple[object, ...]) -> bool:
    return (
        isinstance(value, torch.fx.Node)
        and value.op == "call_function"
        and value.target in targets
    )


class WholeRange:
    """The proof over the nodes of one kernel: ``resolve`` follows a node to
    the value it copies (``_new_var``, a guarded graph's placeholder),
    ``block_sizes`` are the symbols known to be at least one, and ``guard``
    is the root ``if``'s test, which holds wherever the loop runs."""

    def __init__(
        self,
        resolve: Callable[[Node], Node],
        block_sizes: Iterable[sympy.Symbol],
        guard: Node | None = None,
    ) -> None:
        self.resolve = resolve
        self.unknowns: dict[Node, sympy.Symbol] = {}
        # The expanded value of each node (a value used twice is expanded
        # once: ``y = y + y`` chains do not double the work).
        self.values: dict[Node, sympy.Expr | None] = {}
        self.block_sizes = frozenset(block_sizes)
        # Expressions known to be nonnegative.
        self.facts: list[sympy.Expr] = [
            _minus(symbol, sympy.Integer(1)) for symbol in self.block_sizes
        ]
        if guard is not None:
            test = self.resolve(guard)
            if _is_call(test, _LT) and len(test.args) == 2 and not test.kwargs:
                lhs, rhs = self.value(test.args[0]), self.value(test.args[1])
                if lhs is not None and rhs is not None:
                    self.facts.append(_minus(_minus(rhs, lhs), sympy.Integer(1)))

    # -- values ----------------------------------------------------------------

    def value(self, value: object) -> sympy.Expr | None:
        """``value`` as an exact integer expression: a literal, a symbolic
        int, or a 0-d integer tensor -- sums, differences and products
        expanded, anything else one unknown.  None for what is no integer
        of the kernel."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return sympy.Integer(value)
        if not isinstance(value, torch.fx.Node):
            return None
        node = self.resolve(value)
        if node not in self.values:
            self.values[node] = self.node_value(node)
        return self.values[node]

    def node_value(self, node: Node) -> sympy.Expr | None:
        """``value`` of a resolved node."""
        val = node.meta.get("val")
        if isinstance(val, bool):
            return None
        if isinstance(val, int):
            return sympy.Integer(val)
        if isinstance(val, torch.SymInt):
            return sympy.expand(val._sympy_())
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 0
            or val.dtype not in (torch.int32, torch.int64)
        ):
            return None
        if (
            (_is_call(node, _ADD) or _is_call(node, _SUB) or _is_call(node, _MUL))
            and len(node.args) == 2
            and not node.kwargs
        ):
            lhs, rhs = self.value(node.args[0]), self.value(node.args[1])
            if lhs is not None and rhs is not None:
                if _is_call(node, _ADD):
                    return sympy.expand(sympy.Add(lhs, rhs))
                if _is_call(node, _SUB):
                    return _minus(lhs, rhs)
                return sympy.expand(sympy.Mul(lhs, rhs))
        unknown = self.unknowns.get(node)
        if unknown is None:
            unknown = self.unknowns[node] = sympy.Symbol(
                f"_whole_range_{len(self.unknowns)}", integer=True
            )
        return unknown

    def nonnegative(self, expr: sympy.Expr) -> bool:
        """Whether ``expr`` is a nonnegative constant, or one known
        nonnegative value plus such a constant."""
        expr = sympy.expand(expr)
        if expr.is_Integer:
            return int(expr) >= 0
        for fact in self.facts:
            rest = _minus(expr, fact)
            if rest.is_Integer and int(rest) >= 0:
                return True
        return False

    def positive(self, expr: sympy.Expr | None) -> bool:
        """Whether ``expr`` is at least one: a positive constant, a block
        size, a product of such, or one plus a nonnegative value."""
        if expr is None:
            return False
        if expr.is_Integer:
            return int(expr) >= 1
        if expr in self.block_sizes:
            return True
        if expr.is_Mul:
            return all(self.positive(cast("sympy.Expr", f)) for f in expr.args)
        return self.nonnegative(_minus(expr, sympy.Integer(1)))

    # -- shapes ----------------------------------------------------------------

    def integer(self, node: Node) -> bool:
        """Whether ``node`` is a 0-d integer tensor of the kernel."""
        val = node.meta.get("val")
        return (
            isinstance(val, torch.Tensor)
            and val.ndim == 0
            and val.dtype in (torch.int32, torch.int64)
        )

    def floor_div(self, value: object) -> tuple[object, sympy.Expr] | None:
        """``(a, b)`` of ``a // b`` with a positive ``b``."""
        if not isinstance(value, torch.fx.Node):
            return None
        node = self.resolve(value)
        if (
            not _is_call(node, _FLOOR_DIV)
            or len(node.args) != 2
            or dict(node.kwargs) != {"rounding_mode": "floor"}
            or not self.integer(node)
        ):
            return None
        divisor = self.value(node.args[1])
        if not self.positive(divisor):
            return None
        assert divisor is not None
        return node.args[0], divisor

    def product(self, value: object) -> tuple[object, object] | None:
        """The operands of a product."""
        if not isinstance(value, torch.fx.Node):
            return None
        node = self.resolve(value)
        if (
            not _is_call(node, _MUL)
            or len(node.args) != 2
            or node.kwargs
            or not self.integer(node)
        ):
            return None
        return node.args[0], node.args[1]

    def whole_tiles(
        self, value: object
    ) -> tuple[object, sympy.Expr, sympy.Expr] | None:
        """``(d, m * p, m)`` of ``(d // (m * p)) * m``: ``m`` times the
        whole multiples of ``m * p`` below ``d``."""
        operands = self.product(value)
        if operands is None:
            return None
        for quotient, factor in (operands, operands[::-1]):
            parts = self.floor_div(quotient)
            scale = self.value(factor)
            if parts is not None and scale is not None and self.positive(scale):
                return parts[0], parts[1], scale
        return None

    def covering(self, value: object) -> tuple[object, sympy.Expr] | None:
        """``(k, p)`` of ``(k + p - 1) // p``: the multiples of ``p`` that
        cover ``k``."""
        parts = self.floor_div(value)
        if parts is None:
            return None
        numerator, divisor = parts
        if not isinstance(numerator, torch.fx.Node):
            return None
        node = self.resolve(numerator)
        # ``k + p - 1`` as traced: ``(k + p) - 1`` or ``k + (p - 1)``.
        if (
            _is_call(node, _SUB)
            and len(node.args) == 2
            and not node.kwargs
            and self.integer(node)
            and self.value(node.args[1]) == 1
        ):
            inner = node.args[0]
            if not isinstance(inner, torch.fx.Node):
                return None
            inner = self.resolve(inner)
            offset = sympy.Integer(1)
        else:
            inner, offset = node, sympy.Integer(0)
        if (
            not _is_call(inner, _ADD)
            or len(inner.args) != 2
            or inner.kwargs
            or not self.integer(inner)
        ):
            return None
        for covered, padding in (inner.args, inner.args[::-1]):
            pad = self.value(padding)
            # pad - offset == divisor - 1
            if pad is not None and _minus(
                sympy.Add(pad, sympy.Integer(1)), sympy.Add(offset, divisor)
            ) == sympy.Integer(0):
                return covered, divisor
        return None

    # -- the proof ---------------------------------------------------------------

    def less_equal(self, lhs: object, rhs: object) -> bool:
        """Whether ``lhs <= rhs`` is proved."""
        if isinstance(rhs, torch.fx.Node):
            node = self.resolve(rhs)
            if (
                _is_call(node, _MIN)
                and len(node.args) == 2
                and not node.kwargs
                and self.integer(node)
            ):
                return self.less_equal(lhs, node.args[0]) and self.less_equal(
                    lhs, node.args[1]
                )
        tiles, cover = self.whole_tiles(lhs), self.covering(rhs)
        if tiles is not None and cover is not None:
            below, tile, scale = tiles
            covered, unit = cover
            # tile == scale * unit: the tiles are ``scale`` units each.
            if _minus(tile, sympy.Mul(scale, unit)) == sympy.Integer(0):
                return self.less_equal(below, covered)
        left, right = self.value(lhs), self.value(rhs)
        if left is None or right is None:
            return False
        return self.nonnegative(_minus(right, left))

    def multiple(self, value: object, step: sympy.Expr) -> bool:
        """Whether ``value`` is ``x * step`` for an integer ``x``."""
        if isinstance(value, int) and not isinstance(value, bool):
            return value == 0
        operands = self.product(value)
        if operands is None:
            return False
        return any(
            self.value(factor) == step and self.value(other) is not None
            for factor, other in (operands, operands[::-1])
        )

    def whole(self, end: object, step: sympy.Expr) -> bool:
        """Whether a range from zero to ``end`` is proved to be a whole
        number of ``step``s (``step`` at least one)."""
        if not self.positive(step):
            return False
        if self.multiple(end, step):
            return True
        if not isinstance(end, torch.fx.Node):
            return False
        node = self.resolve(end)
        if (
            not _is_call(node, _MIN)
            or len(node.args) != 2
            or node.kwargs
            or not self.integer(node)
        ):
            return False
        return any(
            self.multiple(smaller, step) and self.less_equal(smaller, other)
            for smaller, other in (node.args, node.args[::-1])
        )
