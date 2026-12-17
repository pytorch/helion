"""Redistribute a terminal replicated slice after one full-group sum.

A scalar slice loop may consume the same collective on every iteration.
Once the collective, the pure fold of each thread's lanes into its operand
and its invariant pure consumers are before the loop, its independent
iterations can be assigned to distinct thread owners. Keep
this a single-root, straight-line transformation: no stores before the
slice, unknown effects, carry, nested control flow, or multi-axis groups.
"""

from __future__ import annotations

import ast
import copy
from itertools import pairwise
from typing import TYPE_CHECKING

from .affine_fold import Fact
from .affine_fold import evaluate
from .lane_fold import is_lane_loop
from .lane_fold import lane_extent
from .lane_fold import pointer_base
from .lane_fold import subscript_read
from .lane_fold import tl_load
from .lane_fold import tl_store
from .masked_branch import lane_call
from .multi_root import store_reads

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from fractions import Fraction


def distribute_slice_epilogue(
    stmts: list[ast.stmt],
    layout: tuple[int, int, int] | None,
    apart: Mapping[str, Collection[str]],
) -> list[ast.stmt]:
    """Hoist a loop-invariant full-X-group sum and give each slice lane one owner.

    ``apart`` maps each tensor parameter to those the call's buffers prove
    apart from it (``metal_jit``, ``buffer_overlap.lane_arg_relations``).
    Distinct owners reorder the output's stores against every load of the
    kernel, even unrelated statements that the store dependency proof does
    not see, so each buffer the kernel loads must be proven apart from the
    output.
    """
    if not stmts or layout is None or layout[0] < 2 or layout[1:] != (1, 1):
        return stmts
    loop = stmts[-1]
    if not is_lane_loop(loop) or loop.orelse:
        return stmts
    assert isinstance(loop.target, ast.Name)
    lane = loop.target.id
    extent = lane_extent(loop)
    if (
        not lane.startswith("slice_lane_")
        or extent is None
        or not 2 <= extent <= (1 << 31) - layout[0]
    ):
        return stmts
    prefix = stmts[:-1]
    if not all(_name_assignment(stmt) and _per_lane(stmt) for stmt in prefix):
        return stmts
    prefix_names = {
        name for stmt in prefix if (name := _name_assignment(stmt)) is not None
    }
    targets = [_name_assignment(stmt) for stmt in loop.body]
    locals_ = {name for name in targets if name is not None}
    if (
        len(prefix_names) != len(prefix)
        or len(locals_) != sum(name is not None for name in targets)
        or (locals_ | {lane}) & prefix_names
        or lane in locals_
    ):
        return stmts

    hoisted: list[ast.stmt] = []
    ready: set[str] = set()
    local_seen = {lane}
    body: list[ast.stmt] = []
    n_collectives = 0
    for stmt, name in zip(loop.body, targets, strict=True):
        used = _loads(stmt)
        if used & locals_ - local_seen:
            return stmts  # A carried use, or a read before its only definition.
        if name is None:
            if (
                not isinstance(stmt, ast.Expr)
                or (store := tl_store(stmt.value)) is None
                or not _per_lane(stmt, store)
            ):
                return stmts
            body.append(_without_writer_election(stmt, store))
            continue
        local_seen.add(name)
        assert isinstance(stmt, ast.Assign)
        invariant = not used & ({lane} | (locals_ - ready))
        if _full_group_sum(stmt.value, layout[0]):
            n_collectives += 1
            if not invariant or not _per_lane_except_sum(stmt.value):
                return stmts
        elif not _per_lane(stmt):
            return stmts
        elif not (
            invariant
            and not _reads_memory(stmt)
            # The collective's consumers, and before it the pure fold of a
            # thread's lanes into its operand (``lane_fold``), which reads
            # only the prefix.
            and (used & ready or not n_collectives)
        ):
            body.append(stmt)
            continue
        # Hoisted scalar consumers still run once on each thread; the store
        # proof below rejects any dependence on a varying prefix value.
        hoisted.append(stmt)
        ready.add(name)
    if n_collectives != 1:
        return stmts

    loaded: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (load := tl_load(node)) is not None:
                base = pointer_base(load.args[0])
                if base is None:
                    return stmts
                loaded.add(base)
            elif (buffer := subscript_read(node)) is not None:
                loaded.add(buffer)
    calls = [
        store
        for stmt in body
        if isinstance(stmt, ast.Expr) and (store := tl_store(stmt.value)) is not None
    ]
    outputs = {pointer_base(store.args[0]) for store in calls}
    if len(outputs) != 1:
        return stmts
    (output,) = outputs
    if output is None or output in loaded or not loaded <= set(apart.get(output, ())):
        return stmts
    stores = store_reads(body, stmts, {}, prove_values=True)
    # Only X varies in this layout. References to singleton Y/Z axes (e.g.
    # a row mask's tid[1] < 1) are invariant for all candidate owners.
    if (
        not stores
        or any(
            0
            in (
                part.address_axes | part.value_axes | part.mask_axes | part.control_axes
            )
            or part.matmul
            for part in stores
        )
        or not _disjoint_runs(body, lane, extent, prefix_names)
    ):
        return stmts

    # All threads have passed the collective. Only the owner computes this
    # lane's epilogue; separate slices and the original output layout remain.
    new_loop = copy.copy(loop)
    new_loop.iter = ast.parse(
        f"range(int(tid[0]), {extent}, {layout[0]})", mode="eval"
    ).body
    new_loop.body = body
    return [*prefix, *hoisted, new_loop]


#: The writer ``multi_root`` elects among the threads that all repeat a
#: replicated store (``_and_into_mask``).
_ELECTED_WRITER = "tid[0] == 0"


def _without_writer_election(stmt: ast.Expr, store: ast.Call) -> ast.Expr:
    """``stmt``, a store, without the elected-writer term of its mask: once
    each slice lane has one owner, that owner is the lane's only writer, and
    the replicas that the election chose among no longer run.  Their values
    agree (``multi_root`` elects only stores whose values and masks do not
    vary along the replicated axis), so the owner stores what the elected
    thread did."""
    if len(store.args) != 3:
        return stmt
    mask = store.args[2]
    if ast.unparse(mask) == _ELECTED_WRITER:
        rest: ast.expr = ast.Constant(None)
    elif (
        isinstance(mask, ast.BoolOp)
        and isinstance(mask.op, ast.And)
        and len(mask.values) == 2
        and ast.unparse(mask.values[0]) == _ELECTED_WRITER
    ):
        rest = mask.values[1]
    else:
        return stmt
    new = copy.deepcopy(stmt)
    new_store = tl_store(new.value)
    assert new_store is not None
    new_store.args[2] = copy.deepcopy(rest)
    return new


def _name_assignment(stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    return None


def _loads(tree: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _per_lane(tree: ast.AST, store: ast.Call | None = None) -> bool:
    return all(
        lane_call(node) and (node is store or tl_store(node) is None)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    )


def _group_call(expr: ast.expr) -> ast.Call | None:
    if (
        isinstance(expr, ast.Call)
        and ast.unparse(expr.func) == "static_cast"
        and len(expr.args) == 2
        and ast.unparse(expr.args[0]) == "float"
    ):
        expr = expr.args[1]
    if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "helion_red.group_sum":
        return expr
    return None


def _full_group_sum(expr: ast.expr, extent: int) -> bool:
    call = _group_call(expr)
    return (
        call is not None
        and not call.keywords
        and len(call.args) == 9
        and [ast.unparse(a) for a in call.args[3:]]
        == ["tid", "0", str(extent), "_TG_SIZE_X", "_TG_SIZE_Y", "_TG_SIZE_Z"]
    )


def _per_lane_except_sum(expr: ast.expr) -> bool:
    call = _group_call(expr)
    assert call is not None
    return all(_per_lane(arg) and not _reads_memory(arg) for arg in call.args)


def _reads_memory(tree: ast.AST) -> bool:
    return any(
        tl_load(node) is not None or subscript_read(node) is not None
        for node in ast.walk(tree)
    )


def _disjoint_runs(
    body: list[ast.stmt], lane: str, extent: int, prefix: set[str]
) -> bool:
    """Each store is a disjoint, unit-stride interval of the same row base."""
    # These are opaque integer terms, not known nonnegative or bounded.
    # Retain facts across evaluations: evaluating an expression may refer to
    # terms it introduces while folding an earlier assignment.
    facts = {name: Fact() for name in prefix | {lane}}
    env: dict[str, object] = {}
    base: tuple[tuple[str, Fraction], ...] | None = None
    starts = []
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            name = _name_assignment(stmt)
            assert name is not None
            if (value := evaluate(stmt.value, env, facts)) is not None:
                env[name] = value
            continue
        assert isinstance(stmt, ast.Expr)
        store = tl_store(stmt.value)
        assert store is not None
        ptr = store.args[0]
        if not (
            isinstance(ptr, ast.BinOp)
            and isinstance(ptr.op, ast.Add)
            and isinstance(ptr.left, ast.Name)
        ):
            return False
        offset = evaluate(ptr.right, env, facts)
        if (
            offset is None
            or dict(offset.terms).get(lane) != 1
            or offset.const.denominator != 1
        ):
            return False
        terms = tuple((name, coeff) for name, coeff in offset.terms if name != lane)
        if base is not None and terms != base:
            return False
        base = terms
        starts.append(int(offset.const))
    starts.sort()
    return all(a + extent <= b for a, b in pairwise(starts))
