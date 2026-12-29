"""Keep CuTe guard preprocessing linear using dominating Boolean type facts.

CuTe DSL 4.8 duplicates its accumulated left operand when folding a flat ``and``
or ``or`` (four copies per operand, so an N-term chain costs 4^N nodes).
Reassociate only pure Boolean operands, preserving their values, evaluation
order and short-circuit boundaries. Definitions supply types, never substituted
expressions. Run after variable renaming so aliases cannot conceal a write.
A long chain with another operand is computed in parts where it is an assigned
value or the test of an ``if`` (``_in_parts``).
"""

from __future__ import annotations

import ast
from collections import Counter
import copy
from functools import partial
from typing import TypeVar
from typing import cast

from ..ast_extension import ExtendedAST
from ..ast_read_writes import binding_targets
from .affine_vector_io import _pure_boolean_guard
from .affine_vector_io import chain_in_parts
from .materialized_fission import fresh_local_name

_AST = TypeVar("_AST", bound=ast.AST)
_ANALYSIS_BUDGET = 32768
# The operands that a chain keeps if one of them is not known to be Boolean. DSL 4.8
# takes 0.2 s for 8 of them, and four times as long for each one more. Passes that run
# after this one find some shorter chains by their form
# (``cooperative_row_normalization``).
_UNSPLIT_OPERANDS = 8
# These leaf nodes carry neither a binding nor control flow.
_SYNTAX_LEAVES = (
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)
_OPAQUE_BINDINGS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.NamedExpr,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.Match,
    ast.Yield,
    ast.YieldFrom,
    ast.Return,
    ast.Raise,
    ast.Break,
    ast.Continue,
)


def _copy_node(node: _AST) -> _AST:
    result = (
        cast("_AST", node.copy()) if isinstance(node, ExtendedAST) else copy.copy(node)
    )
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            setattr(result, field, list(value))
    return result


# A chain of more terms than this is paired as well where several statements
# write one of its names. Seven terms are 4^6 copies of the first. Pairs of
# the guards of a gather take longer than the flat chain does,
#     x[i].load() if v_3 and mask_0 and mask_2 and i < 15426257 else 0.0
# 5.7 against 3.9 ms for a sum over [77, 200341] on GB300, so a chain that
# compiles in time stays flat.
_FLAT_TERMS = 6


def _stable_bindings(
    body: list[ast.stmt],
) -> tuple[frozenset[str], frozenset[str]] | None:
    """Names that hold values of one type: those written once, and with them
    those whose writes are all Boolean guards. Each lane loop over a tile
    writes such a name,
        mask_2 = indices_2 < 97
    """
    writes: Counter[str] = Counter()
    boolean_writes: Counter[str] = Counter()
    has_flat_conjunction = False
    remaining = _ANALYSIS_BUDGET
    for visited, node in enumerate(ast.walk(ast.Module(body=body, type_ignores=[]))):
        # Count all visits here, including the leaves in a large literal tuple.
        # Its leaves do not consume the budget for expressions and names
        # that can affect the proof of a single assignment.
        if visited >= 2 * _ANALYSIS_BUDGET:
            return None
        if isinstance(node, _SYNTAX_LEAVES):
            continue
        if remaining == 0 or isinstance(node, _OPAQUE_BINDINGS):
            return None
        remaining -= 1
        has_flat_conjunction |= isinstance(node, ast.BoolOp) and len(node.values) > 2
        # Generated lvalues can carry Load context. A subscript or attribute
        # write also invalidates facts about the root object.
        for target in binding_targets(node):
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            if isinstance(target, ast.Name):
                writes[target.id] += 1
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _pure_boolean_guard(node.value)
        ):
            boolean_writes[node.targets[0].id] += 1
    if not has_flat_conjunction:
        return None
    once = frozenset(name for name, count in writes.items() if count == 1)
    return once, once | {
        name for name, count in writes.items() if count == boolean_writes[name]
    }


class _Reassociate(ast.NodeTransformer):
    def __init__(self, boolean_names: frozenset[str], once: frozenset[str]) -> None:
        self.boolean_names = boolean_names
        self.once = once

    def visit(self, node: _AST) -> _AST:
        # Generated ASTs can share nodes across scopes. Own the node and its
        # child lists before visiting, so a local proof never rewrites another
        # occurrence where those Boolean facts do not dominate.
        return super().visit(_copy_node(node))

    def visit_Lambda(self, node: ast.Lambda) -> ast.expr:
        # Reduction callbacks have their own parameter scope. Keep the entire
        # expression, including defaults, unchanged instead of importing facts
        # about identically named outer bindings into that scope.
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        names = self.boolean_names
        if len(node.values) <= _FLAT_TERMS:
            names &= self.once
        if not (
            isinstance(node.op, (ast.And, ast.Or))
            and len(node.values) > 2
            and all(
                _pure_boolean_guard(value, boolean_names=names) for value in node.values
            )
        ):
            return node
        result = node.values[-1]
        for value in reversed(node.values[:-1]):
            result = ast.copy_location(
                ast.BoolOp(
                    op=ast.And() if isinstance(node.op, ast.And) else ast.Or(),
                    values=[value, result],
                ),
                node,
            )
        return result


def _in_parts(value: ast.expr, used: set[str]) -> tuple[list[ast.stmt], ast.expr]:
    """``value``, and what runs ahead of it: the parts of a long chain, as for the
    bounds of the 16 lanes of a packet beside ``v = first | second``, a mask for which
    there is no fact::

        guard_0 = i0 < 129 and i1 < 129 and i2 < 129 and i3 < 129
        guard_1 = guard_0 and i4 < 129 and i5 < 129 and i6 < 129
        ...
        if guard_4 and v:
    """
    if not isinstance(value, ast.BoolOp) or len(value.values) <= _UNSPLIT_OPERANDS:
        return [], value
    return chain_in_parts(value, "_helion_guard", partial(fresh_local_name, used))


def reassociate_boolean_guards(body: list[ast.stmt]) -> list[ast.stmt]:
    """Use definite Boolean values without expanding definitions.

    Each branch/loop receives its dominating facts, then learns its own local
    definitions in statement order. New facts never escape a conditional or
    potentially zero-trip loop. Counting every syntactic write first excludes
    rebindings to another type, including conditional/loop-carried and
    through-value writes. Lambdas remain opaque and unchanged; other binding
    scopes and oversized inputs decline before any mutation.
    """
    bindings = _stable_bindings(body)
    if bindings is None:
        return body
    once, stable = bindings

    used = {
        node.id
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Name)
    }

    def visit(statements: list[ast.stmt], incoming: frozenset[str]) -> None:
        boolean_names = set(incoming)
        result: list[ast.stmt] = []
        for original in statements:
            statement = _copy_node(original)
            rewriter = _Reassociate(frozenset(boolean_names), once)
            if isinstance(statement, ast.Assign):
                setup, statement.value = _in_parts(
                    rewriter.visit(statement.value), used
                )
                result.extend(setup)
                if (
                    len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and statement.targets[0].id in stable
                    and _pure_boolean_guard(
                        statement.value, boolean_names=frozenset(boolean_names)
                    )
                ):
                    boolean_names.add(statement.targets[0].id)
            elif isinstance(statement, ast.If):
                setup, statement.test = _in_parts(rewriter.visit(statement.test), used)
                result.extend(setup)
                visit(statement.body, frozenset(boolean_names))
                visit(statement.orelse, frozenset(boolean_names))
            elif isinstance(statement, (ast.For, ast.While)):
                if isinstance(statement, ast.For):
                    statement.iter = rewriter.visit(statement.iter)
                else:
                    statement.test = rewriter.visit(statement.test)
                visit(statement.body, frozenset(boolean_names))
                visit(statement.orelse, frozenset(boolean_names))
            elif isinstance(statement, ast.Expr):
                statement.value = rewriter.visit(statement.value)
            result.append(statement)
        statements[:] = result

    visit(body, frozenset())
    return body
