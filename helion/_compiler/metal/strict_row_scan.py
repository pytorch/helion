"""Count the strict sibling row scans of a visible max and its exp-sum.

The max may permute its reads, since its replay restores zero signs and
NaNs; the denominator changes order only where its Kahan carry was emitted.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .deferred_reduction import _add
from .deferred_reduction import _assigned
from .deferred_reduction import _exposed
from .deferred_reduction import _group_reduction
from .deferred_reduction import _Kind
from .deferred_reduction import _reads
from .deferred_reduction import _target
from .lane_fold import tl_load
from .lane_fold import tl_store
from .online_softmax import _inline
from .online_softmax import _is_neg_inf
from .online_softmax import _substitute
from .online_softmax import _uncast

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class CountedScan:
    offset: str
    index: str
    extent: int
    source: str
    pitch: int
    mask: str | None = None
    masked_load: ast.Call | None = None


class _UnmaskInterior(ast.NodeTransformer):
    def __init__(self, mask: str) -> None:
        self.mask = mask

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        if isinstance(node.test, ast.Name) and node.test.id == self.mask:
            return self.visit(node.body)
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if (
            tl_load(node) is not None
            and len(node.args) == 2
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id == self.mask
        ):
            node.args[1] = ast.Constant(None)
            node.keywords = []
        return self.generic_visit(node)


@dataclass(frozen=True)
class ObservedMax:
    loop: ast.For
    store: ast.Expr
    buffer: str


@dataclass(frozen=True)
class CountedPair:
    maximum: CountedScan
    denominator: CountedScan
    width: int
    denominator_loop: ast.For
    denominator_collective: ast.Call
    observed_max: ObservedMax | None = None

    @property
    def source(self) -> str:
        return self.maximum.source

    def lower(self, stmts: list[ast.stmt], compensated_loops: set[ast.For]) -> None:
        """Only rewrite the common top-level scans, not the max replay clone."""
        ready = []
        for scan in (self.maximum, self.denominator):
            loop = next(
                (
                    stmt
                    for stmt in stmts
                    if isinstance(stmt, ast.For)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == scan.offset
                ),
                None,
            )
            if loop is None or not loop.body:
                return
            index = loop.body[0]
            if (
                not isinstance(index, ast.Assign)
                or _target(index) != scan.index
                or ast.unparse(index.value) != f"{scan.offset} + tid[0]"
            ):
                return
            ready.append((loop, index))
        if (observed := self.observed_max) is not None and (
            ready[0][0] is not observed.loop
            or ready[1][0] is not self.denominator_loop
            or observed.store not in stmts
            or not stmts.index(observed.loop)
            < stmts.index(observed.store)
            < stmts.index(self.denominator_loop)
        ):
            return
        compensated = (
            ready[1][0] is self.denominator_loop
            and self.denominator_loop in compensated_loops
        )
        if self.maximum.mask is not None and not compensated:
            return
        for (loop, index), scan, transpose in zip(
            ready,
            (self.maximum, self.denominator),
            (True, compensated),
            strict=True,
        ):
            trips, tail = divmod(scan.extent, self.width)
            if scan.mask is not None:
                assert trips and tail
                # Execute the old masked iteration at its original offset:
                # both neutral fills and the padded row pitch stay unchanged.
                suffix = copy.deepcopy(loop)
                boundary = trips * self.width
                suffix.iter = _expr(
                    f"tl.range({boundary}, {scan.extent}, {self.width})"
                )
                stmts.insert(stmts.index(loop) + 1, suffix)
                unmask = _UnmaskInterior(scan.mask)
                loop.body = [
                    unmask.visit(stmt)
                    for stmt in loop.body
                    if _target(stmt) != scan.mask
                ]
            loop.iter = _expr(f"tl.range(0, {trips}, 1)")
            # Each (thread, trip) maps bijectively onto [0, extent). The max
            # may permute those reads because the rare replay restores order.
            # A sum can transpose only if its exact original loop emitted
            # the compensation. Otherwise preserve its original lane order.
            index.value = _expr(
                f"{trips} * tid[0] + {scan.offset}"
                if transpose
                else f"{self.width} * {scan.offset} + tid[0]"
            )


def _expr(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


def _canonical_tail(
    loop: ast.For,
    collective: ast.Call,
    step: ast.expr,
    extent: int,
    *,
    maximum: bool,
    erase_mask: bool = False,
) -> tuple[ast.Call, str, ast.expr] | None:
    """The one load of a whole-width scan with its canonical ragged mask.

    The mask must guard the load and select the max identity *after* the
    operand's float casts. Replaying the original loop then keeps padding
    from participating as zero, even for all-negative or all-Inf rows.
    """
    if len(loop.body) < 4 or not isinstance(loop.target, ast.Name):
        return None
    index, mask_stmt, *_ = loop.body
    idx, mask = _target(index), _target(mask_stmt)
    if (
        idx is None
        or mask is None
        or not isinstance(index, ast.Assign)
        or not isinstance(mask_stmt, ast.Assign)
        or ast.unparse(index.value) != f"{loop.target.id} + tid[0]"
        or ast.unparse(mask_stmt.value)
        != f"tid[0] < {ast.unparse(step)} and {idx} < {extent}"
    ):
        return None
    loads = [load for n in ast.walk(loop) if (load := tl_load(n)) is not None]
    if len(loads) != 1:
        return None
    (load,) = loads
    if (
        len(load.args) != 2
        or not isinstance(load.args[1], ast.Name)
        or load.args[1].id != mask
        or len(load.keywords) != 1
        or load.keywords[0].arg != "other"
        or not isinstance(load.keywords[0].value, ast.Constant)
        or load.keywords[0].value.value != 0
    ):
        return None
    # Inline only the assignments before the last collective/carry update.
    # This matches the canonical guard even after name-renaming and does not
    # conflate a masked load's fallback value with the reduction identity.
    term = _inline(loop.body[:-2], collective.args[2])
    if term is None or not isinstance(select := _uncast(term), ast.IfExp):
        return None
    pred = _inline(loop.body[:2], mask_stmt.value)
    if pred is None or ast.dump(select.test) != ast.dump(pred):
        return None
    if not maximum:
        if not (
            isinstance(zero := _uncast(select.orelse), ast.Constant)
            and type(zero.value) in (int, float)
            and zero.value == 0
        ):
            return None
    elif not _is_neg_inf(select.orelse):
        return None
    # The interior rewrite only erases the two exact syntactic mask uses.
    # An alias of the predicate might inline correctly but would still need
    # its original definition in the emitted body.
    if (
        sum(_target(s) == idx for s in loop.body) != 1
        or sum(_target(s) == mask for s in loop.body) != 1
    ):
        return None
    if erase_mask and (
        _reads(ast.Module(loop.body, [])).count(mask) != 2
        or not any(
            isinstance(n, ast.IfExp)
            and isinstance(n.test, ast.Name)
            and n.test.id == mask
            for n in ast.walk(loop)
        )
    ):
        return None
    return load, mask, select.body


def canonical_tail_max_load(
    loop: ast.For, collective: ast.Call, step: ast.expr, extent: int
) -> ast.Call | None:
    tail = _canonical_tail(loop, collective, step, extent, maximum=True)
    if tail is None:
        return None
    load, _, operand = tail
    while (
        isinstance(operand, ast.Call)
        and ast.unparse(operand.func) == "static_cast"
        and len(operand.args) == 2
        and not operand.keywords
        and ast.unparse(operand.args[0]) in {"half", "bfloat", "float"}
    ):
        operand = operand.args[1]
    inlined_load = _inline(loop.body[:2], load)
    if inlined_load is None or ast.dump(operand) != ast.dump(inlined_load):
        return None
    return load


def _scan(
    loop: ast.For,
    stmts: list[ast.stmt],
    prefix: list[ast.stmt],
    *,
    column: str,
    ragged: bool = False,
    maximum: bool = False,
) -> tuple[CountedScan, ast.expr] | None:
    """One scalar per lane, in a unit-stride row owned by this threadgroup."""
    if len(loop.body) < 4 or not isinstance(loop.target, ast.Name):
        return None
    index, *body, _, _ = loop.body
    offset = loop.target.id
    assert isinstance(loop.iter, ast.Call)  # Positive complete group was proved.
    stop = loop.iter.args[1]
    assert isinstance(stop, ast.Constant) and type(stop.value) is int
    extent = stop.value
    if (
        not isinstance(index, ast.Assign)
        or (idx := _target(index)) is None
        or ast.unparse(index.value) != f"{offset} + tid[0]"
    ):
        return None
    args = ast.Module(body=stmts, type_ignores=[])
    reads = _reads(args)
    # No other use of the original byte/tile offset or column may survive.
    if (
        reads.count(offset) != 1
        or reads.count(idx) != 1 + ragged
        or sum(
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Store)
            and n.id in (offset, idx)
            for n in ast.walk(args)
        )
        != 2
    ):
        return None
    loads = [
        load
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if (load := tl_load(node)) is not None
    ]
    if len(loads) != 1:
        return None
    (load,) = loads
    reduction = _group_reduction(loop.body[-2])
    if reduction is None:
        return None
    mask = None
    if ragged:
        found = _canonical_tail(
            loop,
            reduction[1],
            loop.iter.args[2],
            extent,
            maximum=maximum,
            erase_mask=True,
        )
        if found is None or found[0] is not load:
            return None
        _, mask, term = found
        # The mask is local to the two recognized uses. In the comparison
        # below normalize its spelling, not the actual emitted tail.
        term = _UnmaskInterior(mask).visit(term)
        # _inline expanded the predicate; strip it on the only inlined load.
        for n in ast.walk(term):
            if (inside_load := tl_load(n)) is not None:
                inside_load.args[1] = ast.Constant(None)
                inside_load.keywords = []
    else:
        if len(load.args) != 2 or load.keywords or ast.unparse(load.args[-1]) != "None":
            return None
        term = _inline(loop.body[:-2], reduction[1].args[2])
        if term is None:
            return None
    ptr = load.args[0]
    if not (
        isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(ptr.left, ast.Name)
        and isinstance(ptr.right, ast.BinOp)
        and isinstance(ptr.right.op, ast.Add)
        and ast.unparse(ptr.right.right) in (idx, f"{idx} * 1")
    ):
        return None
    row = ptr.right.left
    if not (
        isinstance(row, ast.BinOp)
        and isinstance(row.op, ast.Mult)
        and isinstance(row.right, ast.Constant)
        and type(row.right.value) is int
        and (row.right.value >= extent if ragged else row.right.value == extent)
        and not _assigned(loop.body).intersection(_reads(row.left))
    ):
        return None
    row_number = _inline(prefix, row.left)
    if row_number is None or ast.unparse(row_number) != "tgid[0]":
        return None
    # Inlined dataflow naming the same per-lane input on a common induction
    # symbol, used only for matching. Do not emit the inlined expression.
    term = _substitute(_uncast(term), {offset: ast.Name(column, ast.Load())})
    return CountedScan(
        offset,
        idx,
        extent,
        ptr.left.id,
        row.right.value,
        mask,
        load if ragged else None,
    ), term


def _row_max_store(
    stmt: ast.Expr,
    carry: str,
    prefix: list[ast.stmt],
    stmts: list[ast.stmt],
    float_buffers: frozenset[str],
) -> str | None:
    """Match a sole, direct FP32 output of this threadgroup's maximum.

    This is not permission to move the store. The caller still needs the
    runtime read/write disjointness proof before specializing the scans.
    """
    store = tl_store(stmt.value)
    if store is None or len(store.args) != 3 or store.keywords:
        return None
    ptr, value, mask = store.args
    if not (
        isinstance(value, ast.Name)
        and value.id == carry
        and isinstance(mask, ast.Constant)
        and mask.value is None
        and isinstance(ptr, ast.BinOp)
        and isinstance(ptr.op, ast.Add)
        and isinstance(dst := ptr.left, ast.Name)
        and dst.id in float_buffers
    ):
        return None
    offset = ptr.right
    if (
        isinstance(offset, ast.BinOp)
        and isinstance(offset.op, ast.Mult)
        and isinstance(offset.right, ast.Constant)
        and type(offset.right.value) is int
        and offset.right.value == 1
    ):
        offset = offset.left
    row = _inline(prefix, offset)
    if row is None or ast.unparse(row) != "tgid[0]":
        return None
    if any(
        isinstance(n, ast.Name) and n.id == dst.id and n is not dst
        for n in ast.walk(ast.Module(stmts, []))
    ):
        return None
    return dst.id


def match_counted_pair(
    stmts: list[ast.stmt],
    maximum: ast.For,
    carry: str,
    width: int,
    is_complete: Callable[[ast.For], bool],
    whole_group: Callable[[ast.Call], bool],
    *,
    ragged: bool = False,
    float_buffers: frozenset[str] = frozenset(),
) -> CountedPair | None:
    """Find one sibling FP32 max/precise-exp-sum pair with equal row sources.

    A ragged stats scan may store the max once to a write-only row output
    before the sum identity. The store stays in place, after exact replay.
    The caller has proved strict replay safety and must check that this
    output cannot alias the scan's input at launch.
    """
    i = stmts.index(maximum)
    prefix = stmts[:i]
    j = i + 1
    observed = None
    if ragged and j < len(stmts) and isinstance(observation := stmts[j], ast.Expr):
        dst = _row_max_store(observation, carry, prefix, stmts, float_buffers)
        if dst is None:
            return None
        observed = ObservedMax(maximum, observation, dst)
        j += 1
    if j + 1 >= len(stmts):
        return None
    init, total = stmts[j : j + 2]
    if (
        not isinstance(init, ast.Assign)
        or (sum_name := _target(init)) is None
        or sum_name == carry
        or ast.unparse(init.value) not in ("float(0)", "float(0.0)")
        or not isinstance(total, ast.For)
        or not is_complete(total)
        or _assigned(stmts).intersection(["tgid", *_reads(total.iter)])
        or carry in _assigned(total.body)
        or len(total.body) < 4
        or _target(total.body[-1]) != sum_name
        or (reduction := _group_reduction(total.body[-2])) is None
        or reduction[2] is not _Kind.SUM
        or not whole_group(reduction[1])
    ):
        return None
    # The store changes no scalar bindings; the +0 initializer is the only
    # additional definition visible to the denominator scan.
    names = {n.id for s in stmts for n in ast.walk(s) if isinstance(n, ast.Name)}
    column = "_row_scan_column"
    while column in names:
        column += "_"
    a = _scan(maximum, stmts, prefix, column=column, ragged=ragged, maximum=True)
    b = _scan(total, stmts, [*prefix, init], column=column, ragged=ragged)
    if (
        a is None
        or b is None
        or a[0].extent != b[0].extent
        or a[0].source != b[0].source
        or a[0].pitch != b[0].pitch
        or (ragged and (a[0].extent <= width or a[0].extent % width == 0))
    ):
        return None
    loaded = a[1]
    # A max of values computed from the physical lane would change when a
    # column moves to another thread. Accept only a chain of scalar casts.
    while (
        isinstance(loaded, ast.Call)
        and ast.unparse(loaded.func) == "static_cast"
        and len(loaded.args) == 2
        and not loaded.keywords
        and ast.unparse(loaded.args[0]) in {"half", "bfloat", "float"}
    ):
        loaded = loaded.args[1]
    if tl_load(loaded) is None:
        return None
    term = b[1]
    if not (
        isinstance(term, ast.Call)
        and ast.unparse(term.func) == "metal.precise.exp"
        and len(term.args) == 1
        and not term.keywords
        and isinstance(diff := _uncast(term.args[0]), ast.BinOp)
        and isinstance(diff.op, ast.Sub)
        and isinstance(diff.right, ast.Name)
        and diff.right.id == carry
        and ast.dump(_uncast(diff.left)) == ast.dump(a[1])
    ):
        return None
    update = _add(total.body[-1], reduction[0])
    if update is None:
        return None
    previous = _inline(total.body[:-2], ast.Name(update[1], ast.Load()))
    locals_ = _assigned(total.body) - {sum_name}
    inside = set(ast.walk(total))
    root = ast.Module(stmts, [])
    if (
        not isinstance(previous, ast.Name)
        or previous.id != sum_name
        or locals_.intersection(_exposed(total.body))
        or any(
            isinstance(n, ast.Name) and n.id in locals_ and n not in inside
            for n in ast.walk(root)
        )
        or sum(
            isinstance(n, ast.Call) and ast.unparse(n.func).startswith("helion_red.")
            for n in inside
        )
        != 1
    ):
        return None
    return CountedPair(a[0], b[0], width, total, reduction[1], observed)
