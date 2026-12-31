"""Prove that two Scalar stores to one pointer cannot write the same element."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .lane_fold import is_store
from .lane_fold import lane_extent
from .mpp_matmul import assigned_names

if TYPE_CHECKING:
    from collections.abc import Mapping

_Interval = tuple[int, int]


@dataclass(frozen=True)
class _Definition:
    expr: ast.expr
    scope: dict[str, _Fact]


_Fact = _Definition | _Interval


class StoreOffsets:
    """Integer address expressions and the bindings in scope at each store.

    Each thread and loop iteration is allowed to vary independently for each
    store. We bound their offset difference modulo powers of two: an outer
    row-stride term disappears even if its row index is unknown, leaving two
    disjoint windows within a row. Restricting the periods to powers of two
    up to 2**32 also makes the test independent of 32-bit index wraparound.

    With ``within``, compare stores in a single thread's execution of that
    lane loop. Values defined before the loop are fixed across its lanes,
    so equal terms in those values cancel in the difference. The lane and
    every nested loop index still vary independently at the two stores.
    """

    def __init__(
        self,
        context: list[ast.stmt],
        renames: Mapping[str, str],
        frame: tuple[int, int, int],
        *,
        within: ast.For | None = None,
        constants: Mapping[str, int] | None = None,
    ) -> None:
        self.constants = constants or {}
        self.renames = renames
        self.frame = frame
        self.scopes: dict[ast.Call, dict[str, _Fact]] = {}
        self.writes = Counter(
            self._name(name)
            for s in context
            for n in ast.walk(s)
            for name in assigned_names(n)
        )
        self.varying = (
            None
            if within is None
            else {
                self._name(name) for n in ast.walk(within) for name in assigned_names(n)
            }
        )
        # Each captured definition has one writer and refers only to earlier
        # definitions. Reuse its expansion across uses and pairs of stores.
        self._expanded: dict[
            tuple[str, int, int], tuple[_Interval | None, Counter[str]]
        ] = {}
        self.lane = None
        if (
            within is not None
            and isinstance(within.target, ast.Name)
            and (extent := lane_extent(within)) is not None
        ):
            self.lane = (self._name(within.target.id), extent)
        self._collect(context, {})

    def _name(self, name: str) -> str:
        return self.renames.get(name, name)

    def _capture(self, expr: ast.expr, scope: dict[str, _Fact]) -> dict[str, _Fact]:
        return {
            name: scope[name]
            for node in ast.walk(expr)
            if isinstance(node, ast.Name) and (name := self._name(node.id)) in scope
        }

    def _collect(self, stmts: list[ast.stmt], scope: dict[str, _Fact]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.For, ast.If, ast.While)):
                inner = scope.copy()
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                    name, bound = self._name(stmt.target.id), stmt.iter
                    if (
                        self.writes[name] == 1
                        and isinstance(bound, ast.Call)
                        and isinstance(bound.func, ast.Name)
                        and bound.func.id == "range"
                        and len(bound.args) == 1
                        and (extent := _int(bound.args[0])) is not None
                        and extent > 0
                    ):
                        inner[name] = (0, extent - 1)
                    elif (
                        self.varying is not None
                        and self.writes[name] == 1
                        and isinstance(bound, ast.Call)
                        and ast.unparse(bound.func) in ("range", "tl.range")
                        and 2 <= len(bound.args) <= 3
                        and (start := _int(bound.args[0])) is not None
                        and (end := _int(bound.args[1])) is not None
                        and start < end
                    ):
                        # A lane within a tile can pass the largest
                        # iteration origin. Count only actual steps if
                        # the tile width is known.
                        step = 1
                        if len(bound.args) == 3:
                            arg = bound.args[2]
                            if isinstance(arg, ast.Name) and not self.writes[arg.id]:
                                step = self.constants.get(arg.id, 1)
                            else:
                                step = _int(arg) or 1
                        step = max(step, 1)
                        last = start + ((end - 1 - start) // step) * step
                        inner[name] = (start, last)
                self._collect(stmt.body, inner)
                self._collect(stmt.orelse, scope.copy())
            elif isinstance(stmt, ast.Expr) and is_store(stmt.value):
                self.scopes[stmt.value] = self._capture(stmt.value.args[0], scope)
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if (
                    isinstance(target, ast.Name)
                    and self.writes[name := self._name(target.id)] == 1
                ):
                    scope[name] = _Definition(
                        stmt.value, self._capture(stmt.value, scope)
                    )

    def disjoint(self, first: ast.Call, second: ast.Call) -> bool:
        for shift in range(1, 33):
            period = 1 << shift
            a = self._offset(first, period)
            b = self._offset(second, period)
            if a is not None and b is not None and a[2] == b[2]:
                lo, hi = a[0] - b[1], a[1] - b[0]
                if -(-lo // period) > hi // period:
                    return True
        return False

    def disjoint_lanes(self, store: ast.Call) -> bool:
        """A single address expression can alias across nested iterations.

        The two lane indices must differ. Bound every other loop index
        independently and check that even the closest lane residues have
        more separation than the width of that interval.
        """
        if self.lane is None:
            return False
        lane, extent = self.lane
        for shift in range(1, 33):
            period = 1 << shift
            bounds = self._offset(store, period, keep_lane=True)
            if bounds is None:
                continue
            low, high, terms = bounds
            stride = terms[lane]
            if stride and all(
                high - low < (delta * stride) % period
                for delta in range(1 - extent, extent)
                if delta
            ):
                return True
        return False

    def _offset(
        self, store: ast.Call, period: int, *, keep_lane: bool = False
    ) -> tuple[int, int, Counter[str]] | None:
        scope = self.scopes.get(store)
        if scope is None:
            return None
        ptr = store.args[0]
        lo = hi = 0
        terms: Counter[str] = Counter()
        # Strip the common base pointer; codegen writes base + element offset.
        while isinstance(ptr, ast.BinOp) and isinstance(ptr.op, ast.Add):
            value = self._bounds(ptr.right, 1, period, scope, terms)
            if value is None:
                return None
            lo += value[0]
            hi += value[1]
            ptr = ptr.left
        if isinstance(ptr, ast.Name) and self.writes[self._name(ptr.id)] == 0:
            if self.lane is not None and not keep_lane:
                lane, extent = self.lane
                a, b = _scale((0, extent - 1), terms.pop(lane, 0))
                lo += a
                hi += b
            return (lo, hi, terms)
        return None

    def _bounds(
        self,
        expr: ast.expr,
        scale: int,
        period: int,
        scope: dict[str, _Fact],
        terms: Counter[str],
    ) -> _Interval | None:
        if scale % period == 0:
            return (0, 0)
        if (constant := _int(expr)) is not None:
            return (scale * constant, scale * constant)
        if isinstance(expr, ast.BinOp):
            if isinstance(expr.op, ast.Mult):
                if (left := _int(expr.left)) is not None:
                    return self._bounds(expr.right, scale * left, period, scope, terms)
                if (right := _int(expr.right)) is not None:
                    return self._bounds(expr.left, scale * right, period, scope, terms)
            if isinstance(expr.op, (ast.Add, ast.Sub)):
                rhs_scale = -scale if isinstance(expr.op, ast.Sub) else scale
                a = self._bounds(expr.left, scale, period, scope, terms)
                b = self._bounds(expr.right, rhs_scale, period, scope, terms)
                if a is not None and b is not None:
                    return (a[0] + b[0], a[1] + b[1])
        if isinstance(expr, ast.Name):
            name = self._name(expr.id)
            fact = scope.get(name)
            if isinstance(fact, tuple):
                if self.lane is not None and name == self.lane[0]:
                    terms[name] += scale
                    return (0, 0)
                return _scale(fact, scale)
            if fact is not None:
                key = (name, scale, period)
                if key not in self._expanded:
                    parts: Counter[str] = Counter()
                    bounds = self._bounds(fact.expr, scale, period, fact.scope, parts)
                    self._expanded[key] = bounds, parts
                bounds, parts = self._expanded[key]
                if bounds is not None:
                    terms.update(parts)
                    return bounds
            # An opaque loop input (e.g. pid * block_size) is still a
            # common base. Don't equate a use before a write with one after.
            if (
                self.varying is not None
                and name not in self.varying
                and (fact is not None or not self.writes[name])
            ):
                terms[name] += scale
                return (0, 0)
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "tid"
            and (axis := _int(expr.slice)) is not None
            and 0 <= axis < len(self.frame)
        ):
            if self.varying is not None and not self.writes["tid"]:
                terms[f"tid[{axis}]"] += scale
                return (0, 0)
            return _scale((0, self.frame[axis] - 1), scale)
        return None


def _scale(bounds: _Interval, scale: int) -> _Interval:
    a, b = bounds
    return (a * scale, b * scale) if scale >= 0 else (b * scale, a * scale)


def _int(expr: ast.expr) -> int | None:
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        value = _int(expr.operand)
        return -value if value is not None else None
    return None
