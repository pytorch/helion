"""Prove that two Scalar stores to one pointer cannot write the same element."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .lane_fold import is_store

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
    """

    def __init__(
        self,
        context: list[ast.stmt],
        renames: Mapping[str, str],
        frame: tuple[int, int, int],
    ) -> None:
        self.renames = renames
        self.frame = frame
        self.scopes: dict[ast.Call, dict[str, _Fact]] = {}
        self.writes = Counter(
            self._name(n.id)
            for s in context
            for n in ast.walk(s)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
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
            if a is not None and b is not None:
                lo, hi = a[0] - b[1], a[1] - b[0]
                if -(-lo // period) > hi // period:
                    return True
        return False

    def _offset(self, store: ast.Call, period: int) -> _Interval | None:
        scope = self.scopes.get(store)
        if scope is None:
            return None
        ptr = store.args[0]
        lo = hi = 0
        # Strip the common base pointer; codegen writes base + element offset.
        while isinstance(ptr, ast.BinOp) and isinstance(ptr.op, ast.Add):
            value = self._bounds(ptr.right, 1, period, scope, frozenset())
            if value is None:
                return None
            lo += value[0]
            hi += value[1]
            ptr = ptr.left
        if isinstance(ptr, ast.Name) and self.writes[self._name(ptr.id)] == 0:
            return (lo, hi)
        return None

    def _bounds(
        self,
        expr: ast.expr,
        scale: int,
        period: int,
        scope: dict[str, _Fact],
        seen: frozenset[str],
    ) -> _Interval | None:
        if scale % period == 0:
            return (0, 0)
        if (constant := _int(expr)) is not None:
            return (scale * constant, scale * constant)
        if isinstance(expr, ast.BinOp):
            if isinstance(expr.op, ast.Mult):
                if (left := _int(expr.left)) is not None:
                    return self._bounds(expr.right, scale * left, period, scope, seen)
                if (right := _int(expr.right)) is not None:
                    return self._bounds(expr.left, scale * right, period, scope, seen)
            if isinstance(expr.op, (ast.Add, ast.Sub)):
                rhs_scale = -scale if isinstance(expr.op, ast.Sub) else scale
                a = self._bounds(expr.left, scale, period, scope, seen)
                b = self._bounds(expr.right, rhs_scale, period, scope, seen)
                if a is not None and b is not None:
                    return (a[0] + b[0], a[1] + b[1])
        if isinstance(expr, ast.Name) and (name := self._name(expr.id)) not in seen:
            fact = scope.get(name)
            if isinstance(fact, tuple):
                return _scale(fact, scale)
            if fact is not None:
                return self._bounds(fact.expr, scale, period, fact.scope, seen | {name})
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "tid"
            and (axis := _int(expr.slice)) is not None
            and 0 <= axis < len(self.frame)
        ):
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
