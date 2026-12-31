"""Run a loop once per value of a condition it does not change
(``cute_unswitch_selects``).

Role: kernel-definition pass.

A kernel that joins two computations by a condition of the tile, not of the
element (``torch.where(first, a, b)`` with ``first`` a comparison of the
tile's channel, each side loaded under ``extra_mask``), computes both sides
for every element and selects::

    c = operator.lt(row, 64)
    d = operator.ge(row, 64)
    for offset in range(...):
        pa = cute.arch.load(A if c and ... else ANCHOR_A, <packet>)
        pb = cute.arch.load(B if d and ... else ANCHOR_B, <packet>)
        for lane in cutlass.range_constexpr(V):
            a = f(<lane of pa> if c and ... else <zero>)
            b = g(<lane of pb> if d and ... else <zero>)
            value = a if c else b
            ...

A thread loads every packet of the side it does not take from the tensor's
anchor and runs that side's arithmetic on zeros.  The pass copies the loop
under the condition, folds the condition in each copy and drops what the
fold leaves unread::

    if c:
        for offset in range(...):
            pa = cute.arch.load(A if ... else ANCHOR_A, <packet>)
            for lane in cutlass.range_constexpr(V):
                a = f(<lane of pa> if ... else <zero>)
                value = a
                ...
    else:
        for offset in range(...):   # the loads and the arithmetic of ``b``

What it requires of a loop and a condition (it leaves the loop as it is
otherwise):

- The condition is a name bound once in the kernel, by a comparison of
  values that are themselves bound once and computed without a call that
  reads memory or has an effect (``_stable``), ahead of the loop in the
  loop's own statement list: one value per thread for all of the loop.
- The loop reads it, under its own name or a copy of it made inside the
  loop (``x = c``, the trace's copy of a captured value), as a term of the
  test of a select or of an ``if``.
- Every call in the loop computes a value of its operands, loads, or stores
  to memory (``_runs_in_one_thread``): a cross-thread reduce or a barrier
  under a condition that only some threads of a block take would wait for
  the others.  The stores keep their statements and their order in each
  copy, so nothing here depends on what they alias.  A device helper that
  an earlier pass wrote into the loop (the sums of
  ``cute_compensated_sums`` and of ``cute_fixed_point_sums``) is no call
  that ``_value_call`` knows: such a loop stays one loop.
- A compile-time list that the loop appends to is bound in the loop
  (``_fills_outer_lists``): a list bound around it (the lanes that
  ``cute_lane_unroll`` collects ahead of their arithmetic) has one length
  where the two copies come back together, and both would fill it.
- The loop has no ``break``, ``continue`` or ``return``.

In a copy, the names of the condition are ``True`` or ``False``, and so are
the names of a comparison of the same operands that is the same or its
complement: ``ne`` beside ``eq`` for any operands, and ``operator.ge(row,
64)`` beside ``operator.lt(row, 64)`` (``gt`` beside ``le``) where both
operands are integers by their spelling (``_Scope.integral``).  A NaN is
neither below a number nor at least it, so two ordered comparisons of
floats are both false there and no complements; each is then a condition of
its own.
Conjunctions, disjunctions, negations, selects and ``if`` statements with a
constant operand are folded.  An assignment that the fold leaves without a
reader, in the copy or anywhere outside the loop, is dropped when its value
is computed without effect (a load counts: a packet nobody reads need not
be loaded); so are the statements that only it read, to a fixed point.

A loop is unswitched on at most ``MAX_CONDITIONS`` conditions, the one with
the most select uses first, so a kernel's code grows by a bounded factor.
The values every statement computes are the ones it computed before: only
statements whose results nothing reads are gone.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import statement_lists
from .packet_access import is_store_call
from .pair_lane_math import PACKED_LANE_CALLS
from .scalar_integer import _integer_expression

if TYPE_CHECKING:
    from ..device_ir import DeviceIR

# The conditions one loop is unswitched on: each doubles the loop's code.
MAX_CONDITIONS = 2

_COMPLEMENT = {"lt": "ge", "ge": "lt", "le": "gt", "gt": "le", "eq": "ne", "ne": "eq"}
# The comparisons whose complement holds for every operand, a NaN included.
_EXACT_COMPLEMENTS = frozenset({"eq", "ne"})
_COMPARE_OPS: dict[type[ast.cmpop], str] = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}


def has_invariant_select_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces a select on a condition that a loop does
    not change: an ``aten.where`` in a loop's graph (a rolled reduction's or
    an ``hl.tile`` device loop's) whose condition the graph takes from
    around it.  What offers ``cute_unswitch_selects`` to the autotuner.
    Structure only: the pass proves each loop on the generated code, and a
    kernel it takes no loop of renders the same either way."""
    # At call time: the device IR imports the compile environment, which
    # imports this backend.
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo

    for info in device_ir.graphs:
        if not isinstance(info, (ForLoopGraphInfo, ReductionLoopGraphInfo)):
            continue
        for node in info.graph.find_nodes(
            op="call_function", target=torch.ops.aten.where.self
        ):
            condition = node.args[0]
            if isinstance(condition, torch.fx.Node) and condition.op == "placeholder":
                return True
    return False


def _value_call(call: ast.Call) -> bool:
    """Whether ``call`` computes a value of its operands or loads: a call
    the relocation proofs take for pure or a load, or a packed call that
    the lane pairs put in place of such code (``PACKED_LANE_CALLS``; the
    half fold's helper reads the packet or the tensor it is given)."""
    return (
        _is_proven_relocatable_call(call, allow_load=True)
        or call_path_str(call.func) in PACKED_LANE_CALLS
    )


def _value_names(node: ast.expr) -> set[str]:
    """The names ``node`` reads as values: not the names its calls call
    (``operator`` of ``operator.lt``, a helper's own name), which the
    calls' proofs answer for."""
    called = {
        id(child)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        for child in ast.walk(call.func)
    }
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Load)
        and id(child) not in called
    }


def _bindings(body: list[ast.stmt]) -> dict[str, list[ast.expr | None]]:
    """Every binding of each name in ``body``: the value of a plain
    assignment to the name alone, ``None`` for any other binding (a loop
    target, a tuple's element, an augmented assignment)."""
    found: dict[str, list[ast.expr | None]] = {}
    for statement in ast.walk(ast.Module(body=body, type_ignores=[])):
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            found.setdefault(statement.targets[0].id, []).append(statement.value)
            continue
        targets: list[ast.expr] = []
        if isinstance(statement, ast.Assign):
            targets = list(statement.targets)
        elif isinstance(
            statement, (ast.AugAssign, ast.AnnAssign, ast.For, ast.NamedExpr)
        ):
            targets = [statement.target]
        elif isinstance(statement, ast.With):
            targets = [
                item.optional_vars
                for item in statement.items
                if item.optional_vars is not None
            ]
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Name):
                    found.setdefault(node.id, []).append(None)
    return found


class _Scope:
    """The kernel's single bindings, and the comparisons among them."""

    def __init__(self, body: list[ast.stmt], parameters: frozenset[str]) -> None:
        self.bindings = _bindings(body)
        self.parameters = parameters
        self._stable: dict[str, bool] = {}
        self._integral: dict[str, bool] = {}

    def single(self, name: str) -> ast.expr | None:
        """The value of ``name``'s one binding, a plain assignment."""
        values = self.bindings.get(name)
        if values is None or len(values) != 1:
            return None
        return values[0]

    def stable(self, node: ast.expr, active: frozenset[str] = frozenset()) -> bool:
        """Whether ``node`` is one value for a thread from where its names
        are bound: every call computes a value of its operands (no load, no
        reduce), and every name is a parameter of the kernel or bound once,
        by such an expression."""
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and not _is_proven_relocatable_call(
                child, allow_load=False
            ):
                return False
            if isinstance(child, (ast.Subscript, ast.Starred, ast.Lambda)):
                # (a coordinate, ``cute.arch.block_idx()[0]``, is one value)
                if not (
                    isinstance(child, ast.Subscript)
                    and isinstance(child.value, ast.Call)
                    and isinstance(child.slice, ast.Constant)
                ):
                    return False
        for name in _value_names(node):
            if name in active:
                return False
            known = self._stable.get(name)
            if known is None:
                value = self.single(name)
                known = (name in self.parameters and name not in self.bindings) or (
                    value is not None and self.stable(value, active | {name})
                )
                self._stable[name] = known
            if not known:
                return False
        return True

    def expanded(self, node: ast.expr, active: frozenset[str] = frozenset()) -> str:
        """``node`` with every name that is bound once to a stable value
        replaced by that value: two comparisons of the same values have the
        same text."""
        return ast.unparse(_Expand(self, active).visit(deep_clone(node)))

    def integral(self, operand: str) -> bool:
        """Whether an operand of a comparison (as ``expanded``) is an integer
        by its spelling: integer constants, coordinates of the launch,
        integer casts, the module's block sizes (``_BLOCK_SIZE_n``, which no
        statement binds) and integer arithmetic on these.  A parameter of
        the kernel, of any type, is none."""
        known = self._integral.get(operand)
        if known is None:
            node = ast.parse(operand, mode="eval").body
            block_sizes = frozenset(
                child.id
                for child in ast.walk(node)
                if isinstance(child, ast.Name)
                and child.id.startswith("_BLOCK_SIZE_")
                and child.id not in self.bindings
                and child.id not in self.parameters
            )
            known = self._integral[operand] = _integer_expression(node, "", block_sizes)
        return known

    def comparison(self, name: str) -> tuple[str, str, str] | None:
        """``(operation, left, right)`` of ``name`` where it is bound once
        to a comparison of stable values, the operands as ``expanded``."""
        value = self.single(name)
        if value is None or not self.stable(value):
            return None
        operation: str | None = None
        operands: list[ast.expr] = []
        if (
            isinstance(value, ast.Call)
            and (path := call_path_str(value.func)) is not None
            and path.startswith("operator.")
            and path.rsplit(".", 1)[-1] in _COMPLEMENT
            and len(value.args) == 2
            and not value.keywords
        ):
            operation, operands = path.rsplit(".", 1)[-1], list(value.args)
        elif (
            isinstance(value, ast.Compare)
            and len(value.ops) == 1
            and type(value.ops[0]) in _COMPARE_OPS
        ):
            operation = _COMPARE_OPS[type(value.ops[0])]
            operands = [value.left, value.comparators[0]]
        if operation is None:
            return None
        return operation, self.expanded(operands[0]), self.expanded(operands[1])


class _Expand(ast.NodeTransformer):
    """``_Scope.expanded``: each name by its one stable binding."""

    def __init__(self, scope: _Scope, active: frozenset[str]) -> None:
        self.scope = scope
        self.active = active

    def visit_Name(self, node: ast.Name) -> ast.AST:
        value = self.scope.single(node.id)
        if (
            value is None
            or node.id in self.active
            or not self.scope.stable(value, self.active | {node.id})
        ):
            return node
        return ast.parse(
            self.scope.expanded(value, self.active | {node.id}), mode="eval"
        ).body


def _runs_in_one_thread(loop: ast.For) -> bool:
    """Whether every statement of ``loop`` is one thread's own: no call but
    a computation of a value, a load, a store to memory or an append to a
    compile-time list, and no jump out of the loop."""
    for node in ast.walk(loop):
        if isinstance(
            node, (ast.Break, ast.Continue, ast.Return, ast.While, ast.With, ast.Try)
        ):
            return False
        if not isinstance(node, ast.Call):
            continue
        if _value_call(node) or is_store_call(node):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Name)
        ):
            continue
        if call_path_str(node.func) in ("range", "cutlass.range_constexpr"):
            continue
        return False
    return True


def _fills_outer_lists(statements: list[ast.stmt]) -> bool:
    """Whether the statements append to a compile-time list they do not
    bind themselves (the lanes that ``cute_lane_unroll`` collects ahead of
    their arithmetic): a list has one length where two statement lists
    come back together, so each has to fill its own."""
    module = ast.Module(body=statements, type_ignores=[])
    own = {
        target.id
        for node in ast.walk(module)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id not in own
        for node in ast.walk(module)
    )


def _copies(loop: ast.For, names: frozenset[str], scope: _Scope) -> set[str]:
    """The names ``loop`` binds only as copies of one of ``names``
    (``x = c``), which hold its value wherever the loop reads them."""
    found: set[str] = set()
    inside = _bindings([loop])
    for name, values in inside.items():
        if (
            values
            and len(scope.bindings.get(name, ())) == len(values)
            and all(
                isinstance(value, ast.Name) and value.id in names for value in values
            )
        ):
            found.add(name)
    return found


def _test_terms(test: ast.expr) -> list[ast.expr]:
    """The operands of a test's conjunctions and disjunctions."""
    if isinstance(test, ast.BoolOp):
        return [term for value in test.values for term in _test_terms(value)]
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _test_terms(test.operand)
    return [test]


def _select_uses(loop: ast.For, names: set[str]) -> int:
    """The selects and ``if`` statements of ``loop`` whose test has one of
    ``names`` as a term."""
    return sum(
        isinstance(node, (ast.IfExp, ast.If))
        and any(
            isinstance(term, ast.Name) and term.id in names
            for term in _test_terms(node.test)
        )
        for node in ast.walk(loop)
    )


class _Fold(ast.NodeTransformer):
    """Replace the names of ``values`` by their constants and fold what a
    constant decides."""

    def __init__(self, values: dict[str, bool]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self.values:
            return ast.copy_location(ast.Constant(value=self.values[node.id]), node)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        decided = isinstance(node.op, ast.Or)
        kept: list[ast.expr] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and type(value.value) is bool:
                if value.value is decided:
                    return ast.copy_location(ast.Constant(value=decided), node)
                continue
            kept.append(value)
        if not kept:
            return ast.copy_location(ast.Constant(value=not decided), node)
        if len(kept) == 1:
            return kept[0]
        node.values = kept
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Not)
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is bool
        ):
            return ast.copy_location(ast.Constant(value=not node.operand.value), node)
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return node.body if node.test.value else node.orelse
        return node

    def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return (node.body if node.test.value else node.orelse) or [ast.Pass()]
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in self.values
        ):
            # A copy of the condition, a constant here.
            return None
        return self.generic_visit(node)


def _droppable(statement: ast.stmt) -> set[str] | None:
    """The names an assignment binds, where dropping it drops no effect:
    its value is computed by calls proven free of effects (a load counts),
    and its targets are names."""
    if not isinstance(statement, ast.Assign):
        return None
    names: set[str] = set()
    for target in statement.targets:
        elements = target.elts if isinstance(target, ast.Tuple) else [target]
        for element in elements:
            if not isinstance(element, ast.Name):
                return None
            names.add(element.id)
    if not all(
        _value_call(node)
        for node in ast.walk(statement.value)
        if isinstance(node, ast.Call)
    ):
        return None
    return names


def _drop_unread(loop: ast.For, outside: set[str]) -> None:
    """Drop from ``loop`` the assignments whose names nothing reads, in the
    loop or among ``outside`` (the names the rest of the kernel reads), to a
    fixed point."""
    changed = True
    while changed:
        changed = False
        read = set(outside)
        for node in ast.walk(loop):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                read.add(node.id)
        for statements in statement_lists([loop]):
            kept: list[ast.stmt] = []
            for statement in statements:
                names = _droppable(statement)
                if names is not None and not names & read:
                    changed = True
                    continue
                kept.append(statement)
            if len(kept) != len(statements):
                statements[:] = kept or [ast.Pass()]


def _reads_outside(body: list[ast.stmt], loop: ast.For) -> set[str]:
    """The names ``body`` reads outside ``loop``."""
    inside = {id(node) for node in ast.walk(loop)}
    return {
        node.id
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and id(node) not in inside
    }


def _unswitch(
    body: list[ast.stmt],
    statements: list[ast.stmt],
    index: int,
    scope: _Scope,
    budget: int,
    ahead: list[str] | None = None,
) -> bool:
    """Unswitch the loop at ``statements[index]`` on the condition with the
    most select uses in it among ``ahead`` (the comparisons bound ahead of
    the loop in ``statements``, where not given); True where the loop was
    replaced."""
    loop = statements[index]
    assert isinstance(loop, ast.For)
    if budget <= 0 or not _runs_in_one_thread(loop) or _fills_outer_lists([loop]):
        return False
    if ahead is None:
        ahead = [
            name
            for statement in statements[:index]
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and scope.comparison(name := statement.targets[0].id) is not None
        ]
    outside = _reads_outside(body, loop)
    best: tuple[int, str, dict[str, bool]] | None = None
    for name in ahead:
        comparison = scope.comparison(name)
        assert comparison is not None
        operation, left, right = comparison
        values: dict[str, bool] = {}
        for other in ahead:
            facts = scope.comparison(other)
            if facts is None or facts[1:] != (left, right):
                continue
            if facts[0] == operation:
                values[other] = True
            elif facts[0] == _COMPLEMENT[operation] and (
                operation in _EXACT_COMPLEMENTS
                or (scope.integral(left) and scope.integral(right))
            ):
                values[other] = False
        for other, value in list(values.items()):
            for copy in _copies(loop, frozenset({other}), scope):
                # (a copy that a statement outside the loop reads keeps its
                # assignment, and with it its name)
                if copy not in outside:
                    values[copy] = value
        uses = _select_uses(loop, set(values))
        if uses and (best is None or uses > best[0]):
            best = (uses, name, values)
    if best is None:
        return False
    _uses, name, values = best
    arms: list[ast.For] = []
    for taken in (True, False):
        arm = _Fold({key: value is taken for key, value in values.items()}).visit(
            deep_clone(loop)
        )
        assert isinstance(arm, ast.For)
        _drop_unread(arm, outside)
        arms.append(arm)
    if all(ast.dump(arm) == ast.dump(loop) for arm in arms):
        return False
    switch = ast.If(
        test=ast.Name(id=name, ctx=ast.Load()), body=[arms[0]], orelse=[arms[1]]
    )
    statements[index] = ast.copy_location(switch, loop)
    # Each copy on another of the loop's conditions.
    rest = [other for other in ahead if other not in values]
    for branch in (switch.body, switch.orelse):
        _unswitch(body, branch, 0, scope, budget - 1, rest)
    return True


def unswitch_selects(
    body: list[ast.stmt], parameters: frozenset[str] = frozenset()
) -> list[ast.stmt]:
    """Unswitch the loops of ``body`` (a kernel definition's statements) on
    the conditions they do not change; see the module docstring.
    ``parameters``: the kernel's parameters, values no statement binds."""
    scope = _Scope(body, parameters)
    for statements in statement_lists(body, outer_first=True):
        for index, statement in enumerate(statements):
            if isinstance(statement, ast.For):
                _unswitch(body, statements, index, scope, MAX_CONDITIONS)
    return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])).body
