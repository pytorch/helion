"""Run a shifted row's chunk from one of two statement lists: whole, or by
element (``cute_realign_reduction_rows``).

Role: kernel-definition pass.

A looped reduction whose row loop is shifted onto its packets' grid
(``CuteLoopedReductionEmitter.emit_lane_loop_body``) binds, per thread and
trip, whether the thread's chunk lies inside the row with every access's
packet on its tensor's boundary, and selects on it per element::

    base = offset + thread * V + lane * threads * V - shift
    p = cute.arch.load(A + base if <the chunk is inside the row> else ANCHOR)
    whole = base >= 0 and base + (V - 1) < N and <phases agree>
    for v in cutlass.range_constexpr(V):
        index = base + cutlass.Int32(v)
        mask = index >= 0 and index < N
        a = (<lane v of p> if whole else (A + index).load()) if mask else 0
        ...
        if not whole and mask:
            (OUT + index).store(value)
    if whole:
        <store the packet>

Only a row's first and last chunks are not whole, and every element of
every chunk pays the selects.  The pass moves the statements behind the
predicate under it, once with the predicate true and once with it false,
folds each copy and drops what the fold leaves unread::

    whole = ...
    if whole:
        for v in cutlass.range_constexpr(V):
            a = <lane v of p>
            ...
        <store the packet>
    else:
        for v in cutlass.range_constexpr(V):
            index = base + cutlass.Int32(v)
            mask = index >= 0 and index < N
            a = (A + index).load() if mask else 0
            ...
            if mask:
                (OUT + index).store(value)

In the whole copy an element mask ``index >= 0 and index < N`` of a V-loop
is true as well, where ``index`` is the chunk's base plus the V-loop's
variable and the predicate holds ``base >= 0`` and ``base + K < N`` with
``K`` at least the V-loop's last lane: integer facts of the names as the
statements bind them, checked on the statements (``_element_masks``).

What it requires (it leaves the statements as they are otherwise): the
predicate is a name the emitter made (``PREDICATE_PREFIX``), bound once in
its statement list and the lists under it by comparisons of names, and
every call behind it
computes a value, loads, stores, or appends to a compile-time list
(``unswitch_selects._runs_in_one_thread``): a cross-thread reduce or a
barrier under a condition that only some threads take would wait for the
others.  A compile-time list that the statements behind the predicate fill
is bound among them (``unswitch_selects._fills_outer_lists``; the emitter
binds the predicate ahead of a packet store's list, and the lanes that
``cute_lane_unroll`` collects in lists around the lane loop keep their
selects).  Stores keep their statements and their order in each copy, and
every statement that is kept computes the value it computed before.
"""

from __future__ import annotations

import ast

from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import statement_lists
from .unswitch_selects import _droppable
from .unswitch_selects import _fills_outer_lists
from .unswitch_selects import _Fold
from .unswitch_selects import _runs_in_one_thread

# The emitter's name for the whole-chunk predicate of a looped reduction
# whose row loop is shifted: a roll that is not keeps its statements.
PREDICATE_PREFIX = "reduction_grid_chunk_full_"
_INTEGER_CASTS = ("cutlass.Int32", "cutlass.Int64", "int")
# The calls of a predicate: integer arithmetic and comparisons of names.
_PURE_CALLS = (
    *_INTEGER_CASTS,
    "_cute_python_mod",
    "operator.lt",
    "operator.le",
    "operator.gt",
    "operator.ge",
    "operator.eq",
    "operator.ne",
)


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return [term for value in test.values for term in _conjuncts(value)]
    return [test]


def _predicate(statement: ast.stmt) -> tuple[str, list[ast.expr]] | None:
    """``(name, conjuncts)`` of a whole-chunk predicate's binding: a
    condition over names, constants, integer arithmetic and comparisons,
    which reads no memory."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id.startswith(PREDICATE_PREFIX)
    ):
        return None
    for node in ast.walk(statement.value):
        if isinstance(node, ast.Call) and (
            call_path_str(node.func) not in _PURE_CALLS or node.keywords
        ):
            return None
        if isinstance(node, (ast.Subscript, ast.Attribute, ast.NamedExpr)) and not (
            isinstance(node, ast.Attribute) and call_path_str(node) in _PURE_CALLS
        ):
            return None
    return statement.targets[0].id, _conjuncts(statement.value)


def _uncast(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and call_path_str(node.func) in _INTEGER_CASTS
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    return node


def _bounds(conjuncts: list[ast.expr]) -> tuple[str, int, str] | None:
    """``(base, K, N)`` where the conjuncts hold ``base >= 0`` and
    ``base + K < N``: the chunk's elements ``base .. base + K`` are inside
    ``[0, N)``.  ``N`` as source."""
    lower: set[str] = set()
    upper: list[tuple[str, int, str]] = []
    for conjunct in conjuncts:
        if not (
            isinstance(conjunct, ast.Compare)
            and len(conjunct.ops) == 1
            and len(conjunct.comparators) == 1
        ):
            continue
        left, right = _uncast(conjunct.left), conjunct.comparators[0]
        if (
            isinstance(conjunct.ops[0], ast.GtE)
            and isinstance(left, ast.Name)
            and isinstance(right, ast.Constant)
            and right.value == 0
            and type(right.value) is int
        ):
            lower.add(left.id)
        if (
            isinstance(conjunct.ops[0], ast.Lt)
            and isinstance(left, ast.BinOp)
            and isinstance(left.op, ast.Add)
            and isinstance(base := _uncast(left.left), ast.Name)
            and isinstance(left.right, ast.Constant)
            and type(left.right.value) is int
            and left.right.value >= 0
        ):
            upper.append((base.id, left.right.value, ast.unparse(right)))
    for base, last, extent in upper:
        if base in lower:
            return base, last, extent
    return None


def _assigned(statements: list[ast.stmt]) -> dict[str, int]:
    """How often the statements bind each name, loops' targets included."""
    counts: dict[str, int] = {}
    for node in ast.walk(ast.Module(body=statements, type_ignores=[])):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            counts[node.id] = counts.get(node.id, 0) + 1
    return counts


def _element_masks(
    statements: list[ast.stmt], bounds: tuple[str, int, str]
) -> set[str]:
    """The names that are true wherever the chunk is whole: the masks
    ``index >= 0 and index < N`` (or ``index < N``) a V-loop binds once for
    ``index = base + v``, with ``v`` its variable over at most ``K + 1``
    lanes and ``base``, ``index`` and the mask bound nowhere else behind the
    predicate."""
    base, last, extent = bounds
    counts = _assigned(statements)
    if counts.get(base):
        return set()
    masks: set[str] = set()
    for loop in ast.walk(ast.Module(body=statements, type_ignores=[])):
        if not (
            isinstance(loop, ast.For)
            and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Call)
            and call_path_str(loop.iter.func) == "cutlass.range_constexpr"
            and len(loop.iter.args) == 1
            and not loop.iter.keywords
            and isinstance(loop.iter.args[0], ast.Constant)
            and type(loop.iter.args[0].value) is int
            and 0 < loop.iter.args[0].value <= last + 1
            and counts.get(loop.target.id) == 1
        ):
            continue
        indices: set[str] = set()
        for statement in loop.body:
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and counts.get(statement.targets[0].id) == 1
            ):
                continue
            name, value = statement.targets[0].id, statement.value
            if (
                isinstance(value, ast.BinOp)
                and isinstance(value.op, ast.Add)
                and isinstance(left := _uncast(value.left), ast.Name)
                and left.id == base
                and isinstance(right := _uncast(value.right), ast.Name)
                and right.id == loop.target.id
            ):
                indices.add(name)
                continue
            terms = _conjuncts(value)
            if terms and all(_in_row(term, indices, extent) for term in terms):
                if any(_upper(term, indices, extent) for term in terms):
                    masks.add(name)
    return masks


def _upper(term: ast.expr, indices: set[str], extent: str) -> bool:
    return (
        isinstance(term, ast.Compare)
        and len(term.ops) == 1
        and isinstance(term.ops[0], ast.Lt)
        and isinstance(left := _uncast(term.left), ast.Name)
        and left.id in indices
        and ast.unparse(term.comparators[0]) == extent
    )


def _in_row(term: ast.expr, indices: set[str], extent: str) -> bool:
    """Whether ``term`` is ``index >= 0`` or ``index < N`` of one of
    ``indices``."""
    if _upper(term, indices, extent):
        return True
    return (
        isinstance(term, ast.Compare)
        and len(term.ops) == 1
        and isinstance(term.ops[0], ast.GtE)
        and isinstance(left := _uncast(term.left), ast.Name)
        and left.id in indices
        and isinstance(right := term.comparators[0], ast.Constant)
        and type(right.value) is int
        and right.value == 0
    )


def _drop_unread(statements: list[ast.stmt], outside: set[str]) -> None:
    """Drop from ``statements`` the assignments whose names nothing reads,
    in them or among ``outside``, to a fixed point
    (``unswitch_selects._drop_unread`` for a statement list)."""
    changed = True
    while changed:
        changed = False
        read = set(outside)
        for node in ast.walk(ast.Module(body=statements, type_ignores=[])):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                read.add(node.id)
        for nested in statement_lists(statements):
            kept: list[ast.stmt] = []
            for statement in nested:
                names = _droppable(statement)
                if names is not None and not names & read:
                    changed = True
                    continue
                kept.append(statement)
            if len(kept) != len(nested):
                nested[:] = kept or [ast.Pass()]


def _split(body: list[ast.stmt], statements: list[ast.stmt], index: int) -> bool:
    """Move the statements behind the predicate at ``statements[index]``
    under it, folded for each of its values; True where they were."""
    found = _predicate(statements[index])
    behind = statements[index + 1 :]
    if found is None or not behind:
        return False
    name, conjuncts = found
    if _assigned(statements).get(name) != 1:
        # (bound again behind its binding: not one value for the statements)
        return False
    probe = ast.For(
        target=ast.Name(id="_", ctx=ast.Store()),
        iter=ast.Call(func=ast.Name(id="range", ctx=ast.Load()), args=[], keywords=[]),
        body=behind,
        orelse=[],
    )
    if not _runs_in_one_thread(probe) or _fills_outer_lists(behind):
        return False
    uses = sum(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id == name
        for node in ast.walk(probe)
    )
    if not uses:
        return False
    inside = {id(node) for node in ast.walk(probe)}
    outside = {
        node.id
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and id(node) not in inside
    }
    bounds = _bounds(conjuncts)
    masks = _element_masks(behind, bounds) if bounds is not None else set()
    arms: list[list[ast.stmt]] = []
    for whole in (True, False):
        values = {name: whole}
        if whole:
            values.update(dict.fromkeys(masks, True))
        folded = _Fold(values).visit(
            ast.Module(body=[deep_clone(node) for node in behind], type_ignores=[])
        )
        arm = [
            statement
            for statement in folded.body
            if not (whole and _binds_only(statement, masks))
        ] or [ast.Pass()]
        _drop_unread(arm, outside)
        arms.append(arm)
    switch = ast.If(
        test=ast.Name(id=name, ctx=ast.Load()), body=arms[0], orelse=arms[1]
    )
    statements[index + 1 :] = [ast.copy_location(switch, statements[index])]
    return True


def _binds_only(statement: ast.stmt, names: set[str]) -> bool:
    return (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id in names
    )


def whole_chunk_arms(body: list[ast.stmt]) -> list[ast.stmt]:
    """Split the statements behind each whole-chunk predicate of ``body`` (a
    kernel definition's statements) by its value; see the module
    docstring."""
    for statements in statement_lists(body, outer_first=True):
        for index in range(len(statements)):
            if index < len(statements):
                _split(body, statements, index)
    return ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])).body
