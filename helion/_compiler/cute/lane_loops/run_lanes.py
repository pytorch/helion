"""Unroll a root tile axis held in registers into its runs.

Role: root-body rewrite (``CuteBackend.unroll_grid_lane_loops``), at the start
of ``DeviceGridState.wrap_body``, before the body is placed around its lane
loops and the barrier pass orders it.

A tile axis whose block is the whole axis, a small fixed size the kernel
reduces over, may run on one thread (its ``num_threads`` slot is 1,
``ConfigSpec.cute_register_run_blocks``): a BatchNorm over the runs of a
tile, ``x[tile_x, tile_q, :]`` with the ``Q`` images of an NCHW tensor on
``tile_q`` and a persistent row of ``W`` pixels, sums every run over the
row, then the runs::

    tmp3 = torch.sum(tmp0, -1)  # [tile_x, tile_q]: each run over the row
    tmp4 = torch.sum(tmp3, -1)  # [tile_x]: the runs

On one thread the tile axis is a lane loop of ``Q`` lanes around the whole
body, outside the row's own lane loop, and the run sum is a lane reduction
that the axis's lane owns (``threads_in_group=1``) over the row sums, which
the row's lane owns::

    for lane_1 in range(Q):
        for synthetic_lane_2 in ...:
            ...
            tmp3 = _helion_lane_reduce(v_0, ..., owner_lane="synthetic_lane_2")
            tmp4 = _helion_lane_reduce(
                tmp3, ..., threads_in_group=1, owner_lane="lane_1"
            )

No lane pass schedules that nest (each run would combine the row's threads
on its own), and the barrier pass refuses a body that reads statistics it
writes back in place beside it.  This pass unrolls the axis instead: every
statement that depends on the axis's lane runs once per run, on names of its
own (``v_0_q0`` .. ``v_0_q3``), with the lane a constant; every other
statement runs once.  A run reduction becomes the sum of its runs' values,
and where it sums row reductions read by nothing else, the runs are summed
first and the row reduced once::

    tmp4 = _helion_lane_reduce(
        (v_0_q0 + v_0_q1) + (v_0_q2 + v_0_q3), ..., owner_lane="synthetic_lane_2"
    )

which is the body a source that indexed each run by hand would have had
(``in0[tile_x, 0, :]`` .. ``in0[tile_x, 3, :]``): one cross-thread combine a
pass, each thread holding all the runs of its row elements, the row's
packets and register caches as the row lowering gives them, and the
barrier deferral of an in-place running statistic
(``lane_loops/barriers.py``) on the one lane loop left.  A row sum may also
be a cross-thread sum of a row without lanes, or a rolled row's: its device
loops keep their statements in place, those that differ from run to run run
once per run inside them, and each pass sums the runs into the row's one
accumulator (``acc = acc + ctor(total)``), whose combine runs once after the
loop.  The runs' total is summed right after its inputs, depth first and
without a cast of values already of the accumulator's dtype, so a product
contracts with its sum as in the hand-indexed body and a cross-thread sum
keeps its lane coordinates next to it (the replicated CTA reduction of
``vector_reduction_packets.py`` matches them); consecutive run copies of one
source line run run by run, as its lines do.

Numerics: a sum over the runs and the row adds the same values; per row
element the runs are added first, in a balanced tree, then the row's lanes
and threads as for any row, where the axis on threads summed each run over
the row and then the runs.  At equal configs the results are bitwise those
of the hand-indexed body.

The rewrite declines (the body keeps the lane loop, as before) unless the
body is a root body of plain assignments, guarded statements and device
loops whose headers no run changes, every name that differs from run to run
bound once (a folded accumulator excepted), a list that differs from run
to run (appended to by such a statement) bound in the body, not outside it;
the axis's lane setup defines indices only (no mask: the block is the whole
axis), which no other setup reads; every reduction its lane owns is a sum
with no thread group, a statement of the root body; and no vector operation
or relocation waits on the body.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import cast

from ...ast_read_writes import ReadWrites
from ...ast_read_writes import ast_rename
from ...device_function import DeviceFunction
from .._ast_pass_utils import assigned_name
from .._ast_pass_utils import deep_clone
from ..packet_access import match_packet_access
from ..reduce_call import CTA_REDUCES
from .markers import HELION_FINALIZED
from .markers import _dtype_ctor_from_identity
from .markers import _find_lane_reduce_call
from .markers import _is_lane_reduce_marker_assign
from .owner_guards import _has_observable_memory_write

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...tile_strategy import DeviceGridState
    from .markers import _LaneReduceMarker


def unroll_register_runs(
    state: DeviceGridState, body: list[ast.AST], runs: dict[int, int]
) -> list[ast.AST]:
    """Unroll the lane loops of ``state`` over the blocks of ``runs`` (block
    id -> size) that the configuration put on one thread; return the new
    body (``body`` when none unrolls)."""
    for lane_var, extent in list(state.lane_loops):
        # A lane loop over two blocks, of another run count, or one another
        # lowering owns (a vector wrapper's, a constexpr, undistributable,
        # reversed or component lane, a grid with deferred vector ops or
        # pending relocations) keeps its loop.
        blocks = state.lane_loop_block_ids.get(lane_var, frozenset())
        if len(blocks) != 1:
            continue
        (block_id,) = blocks
        if (
            runs.get(block_id) != extent
            or lane_var in state.vec_lane_wrappers
            or lane_var in state.constexpr_lane_vars
            or lane_var in state.undistributable_lane_vars
            or lane_var in state.reversed_lane_vars
            or lane_var in state.component_lane_vars
            or state.deferred_vector_ops
            or state.pending_relocations
        ):
            continue
        unrolled = _unroll(state, body, lane_var, extent)
        if unrolled is None:
            continue
        body = unrolled
        state.lane_loops.remove((lane_var, extent))
        state.lane_loop_block_ids.pop(lane_var, None)
        state.lane_loop_blocks.discard(block_id)
    return body


def _reads(stmt: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(stmt).reads)


def _writes(stmt: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(stmt).writes)


class _NamesToConstants(ast.NodeTransformer):
    """Replace the loads of names: by an int constant, or by a copy of an
    expression."""

    def __init__(self, values: dict[str, int | ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.values and isinstance(node.ctx, ast.Load):
            value = self.values[node.id]
            if isinstance(value, ast.expr):
                return ast.copy_location(deep_clone(value), node)
            return ast.copy_location(ast.Constant(value=value), node)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        # ``0 + i`` of an offset that became 0 (an int: a float zero or a
        # bool of the source stays, its sign and type with it).
        if isinstance(node.op, ast.Add):
            for zero, other in ((node.left, node.right), (node.right, node.left)):
                if (
                    isinstance(zero, ast.Constant)
                    and type(zero.value) is int
                    and zero.value == 0
                ):
                    return other
        return node


def _tree_statements(
    terms: list[str], result: str, function: DeviceFunction
) -> list[ast.stmt]:
    """``result`` = the balanced tree of sums of ``terms`` (adjacent pairs,
    level by level: ``((a + b) + (c + d)) + ((e + f) + (g + h))``), one
    statement a sum, emitted depth first as a body summing its runs in one
    expression is (``t0 = a + b; t1 = c + d; t2 = t0 + t1; ...``): pairs of
    adds the lane pairing (``cute_pair_lane_math``) can pack, and few
    partial sums live at once."""
    # The tree, level by level: a node is a term or a pair of nodes.
    nodes: list[object] = list(terms)
    while len(nodes) > 1:
        nodes = [
            (nodes[i], nodes[i + 1]) if i + 1 < len(nodes) else nodes[i]
            for i in range(0, len(nodes), 2)
        ]
    statements: list[ast.stmt] = []

    def emit(node: object, name: str | None) -> str:
        if isinstance(node, str):
            return node
        assert isinstance(node, tuple)
        left = emit(node[0], None)
        right = emit(node[1], None)
        target = name if name is not None else function.new_var(f"{result}_t")
        statements.append(_statement(f"{target} = {left} + {right}"))
        return target

    if isinstance(nodes[0], str):
        statements.append(_statement(f"{result} = {nodes[0]}"))
    else:
        emit(nodes[0], result)
    return statements


def _masked_value(
    producers: dict[str, ast.stmt],
    name: str,
    ctor: str,
    varying: set[str],
) -> tuple[str, str] | None:
    """``(value, mask)`` when ``name`` is bound to
    ``ctor(value) if mask else ctor(0)`` with a mask no run changes."""
    stmt = producers.get(name)
    if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.IfExp):
        return None
    choice = stmt.value
    value = _single_cast(choice.body, ctor)
    zero = _single_cast(choice.orelse, ctor)
    if (
        not isinstance(value, ast.Name)
        or not isinstance(zero, ast.Constant)
        or zero.value != 0
        or set(ReadWrites.from_ast(choice.test).reads) & varying
    ):
        return None
    return value.id, ast.unparse(choice.test)


def _reads_memory(stmt: ast.AST) -> bool:
    """Whether ``stmt`` loads from memory (a pointer's ``.load()`` or a load
    helper)."""
    return any(
        (access := match_packet_access(node)) is not None
        and access.kind not in ("store", "flush")
        for node in ast.walk(stmt)
    ) or any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and "load" in node.func.id
        for node in ast.walk(stmt)
    )


def _statement(source: str) -> ast.stmt:
    (stmt,) = ast.parse(source).body
    return ast.fix_missing_locations(stmt)


def _walk(statements: Sequence[ast.AST]) -> list[ast.AST]:
    """Every statement of ``statements`` in program order: the statements of
    a ``for`` loop's body after it; an ``if`` is one statement, its branches
    included."""
    result: list[ast.AST] = []
    for stmt in statements:
        result.append(stmt)
        if isinstance(stmt, ast.For):
            result.extend(_walk(stmt.body))
    return result


def _header_reads(stmt: ast.AST) -> set[str]:
    """The names a statement reads: a ``for`` loop's its iterator only."""
    if isinstance(stmt, ast.For):
        return set(ReadWrites.from_ast(stmt.iter).reads)
    return _reads(stmt)


def _header_writes(stmt: ast.AST) -> set[str]:
    """The names a statement binds: a ``for`` loop's its target only."""
    if isinstance(stmt, ast.For):
        return {node.id for node in ast.walk(stmt.target) if isinstance(node, ast.Name)}
    return _writes(stmt)


def _mutated(stmt: ast.AST) -> set[str]:
    """The names whose value a statement changes in place through a method
    call, as a packet store collects its lanes' values
    (``_reduction_store_vals_0.append(v)``, ``emitters/lane_packets.py``)
    before one flush stores the list; a ``for`` loop's header mutates none."""
    if isinstance(stmt, ast.For):
        return set()
    return {
        node.value.func.value.id
        for node in ast.walk(stmt)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
    }


@dataclasses.dataclass
class _Fold:
    """A run sum of row sums nothing else reads, summed over the runs first.

    ``rewrite`` (the row sum, or the update of a rolled row's accumulator)
    takes the runs' total of ``row_input`` in its place; ``once`` are the
    statements between it and the run sum, which run once."""

    run: ast.stmt
    row_input: str
    rewrite: ast.stmt
    once: list[ast.stmt]


def _unroll(
    state: DeviceGridState, body: list[ast.AST], lane_var: str, extent: int
) -> list[ast.AST] | None:
    setup = [stmt for stmt in state.lane_setup_statements if lane_var in _reads(stmt)]
    setup_names: set[str] = set()
    for stmt in setup:
        name = assigned_name(stmt)
        # Each run writes its index from one name (``indices_1 = tile_offset_1
        # + lane_1``); ``indices_1, x = ...`` or a second ``indices_1 =``
        # does not say which.
        if name is None or name in setup_names:
            return None
        setup_names.add(name)
    # A tile mask of the lane (``mask_1 = lane_1 < 4``) is the loop's own.
    if setup_names & state.tile_masks:
        return None
    others = [stmt for stmt in state.lane_setup_statements if stmt not in setup]
    # A statement around the body that reads the lane (``out = indices_1 +
    # 1`` after the loop) sees one run, not all of them.
    if any(
        _reads(stmt) & (setup_names | {lane_var})
        for stmt in [*others, *state.outer_prefix, *state.outer_suffix]
    ):
        return None

    statements = _walk(body)
    # No run copies a ``while`` loop or a loop's ``else``.
    if any(
        isinstance(node, ast.While) or (isinstance(node, ast.For) and node.orelse)
        for stmt in body
        for node in ast.walk(stmt)
    ):
        return None
    markers: dict[int, _LaneReduceMarker] = {}
    for stmt in statements:
        marker = _is_lane_reduce_marker_assign(stmt)
        if marker is not None:
            markers[id(stmt)] = marker
        elif not isinstance(stmt, ast.For) and any(
            _find_lane_reduce_call(node) is not None for node in ast.walk(stmt)
        ):
            # Markers are statements of the root body or of a device loop's:
            # ``consume(_helion_lane_reduce(...))`` is none.
            return None
    runs = {
        key: marker for key, marker in markers.items() if marker.owner_lane == lane_var
    }
    # Only plain sums over the runs on one thread are summed per run: a
    # ``'max'`` run reduction, a group's threads or a matmul keep the loop.
    if (
        not runs
        or any(
            marker.reduction_type != "sum"
            or marker.threads_in_group != 1
            or marker.group_span
            or marker.group_count != 1
            or marker.group_cluster_n != 1
            or marker.matmul_contribution
            or marker.strided_restore
            or marker.broadcast_owner
            or _dtype_ctor_from_identity(marker.identity_expr) is None
            for marker in runs.values()
        )
        # A run sum is a statement of the root body.
        or not {id(stmt) for stmt in body} >= set(runs)
    ):
        return None

    # The names that differ from run to run (a loop's accumulator of such a
    # value among them, and a list a run's values are appended to, which
    # each run then flushes on its own).
    bound = {name for stmt in statements for name in _header_writes(stmt)}
    # The names the body sees bound outside it, where a copy per run cannot
    # be made: a list there that a run appends to would be shared by the
    # runs, so such a body keeps its lane loop.
    outside = {
        name
        for stmt in (
            *state.lane_setup_statements,
            *state.outer_prefix,
            *state.outer_suffix,
            *(state.hoist_parent_statements or ()),
            *(
                inner
                for wrapper in state.vec_lane_wrappers.values()
                for inner in wrapper.outer_for.body
            ),
        )
        for name in _writes(stmt)
    } - bound
    varying = {lane_var, *setup_names}
    changed = True
    while changed:
        changed = False
        for stmt in statements:
            if id(stmt) in runs or not _header_reads(stmt) & varying:
                continue
            if _mutated(stmt) & outside:
                return None
            written = (_header_writes(stmt) | (_mutated(stmt) & bound)) - varying
            if written:
                varying |= written
                changed = True
    # A device loop whose trips differ from run to run (``for k in
    # range(indices_1)``) runs once for all of them.
    if any(
        isinstance(stmt, ast.For) and _header_reads(stmt) & varying
        for stmt in statements
    ):
        return None

    readers: dict[str, int] = {}
    for stmt in statements:
        for name in _header_reads(stmt):
            readers[name] = readers.get(name, 0) + 1
    producers: dict[str, ast.stmt] = {}
    bindings: dict[str, int] = {}
    for stmt in statements:
        for name in _header_writes(stmt):
            bindings[name] = bindings.get(name, 0) + 1
            producers[name] = cast("ast.stmt", stmt)
    in_loop = {id(stmt) for stmt in statements} - {id(stmt) for stmt in body}
    folds: dict[int, _Fold] = {}
    for stmt in body:
        marker = runs.get(id(stmt))
        if marker is None:
            continue
        fold = _row_sum_fold(
            cast("ast.stmt", stmt),
            marker,
            markers,
            producers,
            readers,
            bindings,
            varying,
            in_loop,
            body,
        )
        if fold is not None:
            folds[id(fold.rewrite)] = fold
    once = {id(link) for fold in folds.values() for link in fold.once}
    folded_runs = {id(fold.run) for fold in folds.values()}
    # A folded accumulator keeps its one name; every other name differing
    # from run to run is bound once and takes a name per run.
    accumulators = {
        name
        for fold in folds.values()
        for name in _header_writes(fold.rewrite)
        if name in _header_reads(fold.rewrite)
    }
    renamed = varying - {lane_var} - accumulators
    # A value a run binds twice (``v = ...; v = v + 1``) has no one copy.
    if any(bindings.get(name, 0) > 1 for name in renamed - setup_names):
        return None
    renames = DeviceFunction.current()._variable_renames
    if any(name in renames for name in renamed):
        return None

    function = DeviceFunction.current()
    copies = [
        {name: function.new_var(f"{name}_q{run}") for name in renamed}
        for run in range(extent)
    ]

    # Each run's indices.  The block is the whole axis, its one tile at
    # offset 0 (an axis of ``ConfigSpec.cute_register_run_blocks``, the only
    # ones unrolled here, begins at 0): an index that is then a constant
    # (``cutlass.Int32(2)``) is written into the run's statements, where the
    # addresses of its loads and stores fold it, and the loads of a run in two
    # sweeps are one expression (the persistent row's packets of a sweep are
    # its first sweep's, ``persistent_branch_vec.py``).  Any other index stays
    # a setup statement that reads no lane, placed ahead of the lane loops
    # where a statement reads it.
    (block_id,) = state.lane_loop_block_ids[lane_var]
    offset = {state.strategy.offset_var(block_id): 0}
    inline: list[dict[str, int | ast.expr]] = [{} for _ in range(extent)]
    kept_setup: list[ast.stmt] = []
    for stmt in setup:
        assert isinstance(stmt, ast.Assign)
        name = assigned_name(stmt)
        assert name is not None
        values = [
            _NamesToConstants({**offset, lane_var: run}).visit(deep_clone(stmt.value))
            for run in range(extent)
        ]
        if all(
            not (set(ReadWrites.from_ast(value).reads) - {"cutlass"})
            for value in values
        ):
            for run, value in enumerate(values):
                inline[run][name] = ast.fix_missing_locations(value)
        else:
            kept_setup.append(stmt)

    def copy(stmt: ast.AST, run: int, constants: dict[str, int]) -> ast.AST:
        result = _NamesToConstants({**inline[run], **constants, lane_var: run}).visit(
            deep_clone(stmt)
        )
        ast_rename(result, copies[run])
        return ast.fix_missing_locations(result)

    def touches(stmt: ast.AST) -> bool:
        return bool((_reads(stmt) | _writes(stmt)) & (varying - accumulators))

    # Each fold's runs' total is summed right after the last statement whose
    # value it reads (the run copies of the row input), where a body summing
    # its runs in one expression computes it: ahead of the row sum's own
    # statements (the lane coordinates of a cross-thread sum among them).
    anchors: dict[int, list[ast.stmt]] = {}
    totals: dict[int, str] = {}
    # A row input masked per run that only its fold read: the fold masks the
    # runs' total instead.
    dropped = set()
    for fold in folds.values():
        ctor = _dtype_ctor_from_identity(runs[id(fold.run)].identity_expr)
        assert ctor is not None
        # A row input masked to zero past the row's end (``x = ctor(v) if
        # mask else ctor(0)``), its mask one for every run: the runs' values
        # are summed and the total masked once.
        summed, mask = fold.row_input, None
        masked = _masked_value(producers, fold.row_input, ctor, varying)
        if masked is not None:
            summed, mask = masked
            if readers.get(fold.row_input) == 1:
                dropped.add(id(producers[fold.row_input]))
        total = function.new_var(f"{runs[id(fold.run)].result_var}_runs")
        # Values of the dtype already add as they are (a product then
        # contracts with its sum as in the hand-indexed body).
        typed = _of_dtype(ast.Name(id=summed, ctx=ast.Load()), ctor, producers)
        terms = [
            copies[run][summed] if typed else f"{ctor}({copies[run][summed]})"
            for run in range(extent)
        ]
        tree = _tree_statements(
            terms, total if mask is None else f"{total}_sum", function
        )
        if mask is not None:
            tree.append(
                _statement(f"{total} = {ctor}({total}_sum) if {mask} else {ctor}(0)")
            )
        anchors.setdefault(id(producers[summed]), []).extend(tree)
        totals[id(fold.rewrite)] = total

    def rebuild(statements: list[ast.AST]) -> list[ast.AST]:
        result: list[ast.AST] = []
        pending: list[ast.AST] = []

        def flush() -> None:
            # Consecutive statements of one source line that differ from run
            # to run (a load and its cast, a cast and its store) run run by
            # run, as the lines of a body indexing each run by hand do, unless
            # they both read and write memory (which would reorder an access
            # of one run across another run's).
            if not pending:
                return
            line = {
                getattr(getattr(stmt, "_location", None), "lineno", None)
                for stmt in pending
            }
            reads = any(_reads_memory(stmt) for stmt in pending)
            writes = any(_has_observable_memory_write(stmt) for stmt in pending)
            if (
                len(pending) > 1
                and len(line) == 1
                and None not in line
                and not (reads and writes)
            ):
                result.extend(
                    copy(stmt, run, {}) for run in range(extent) for stmt in pending
                )
            else:
                result.extend(
                    copy(stmt, run, {}) for stmt in pending for run in range(extent)
                )
            for stmt in pending:
                result.extend(anchors.get(id(stmt), ()))
            pending.clear()

        for stmt in statements:
            if (
                id(stmt) not in folds
                and id(stmt) not in once
                and id(stmt) not in dropped
                and id(stmt) not in runs
                and not isinstance(stmt, ast.For)
                and touches(stmt)
            ):
                line = getattr(getattr(stmt, "_location", None), "lineno", None)
                if pending and line != getattr(
                    getattr(pending[-1], "_location", None), "lineno", None
                ):
                    flush()
                pending.append(stmt)
                continue
            flush()
            fold = folds.get(id(stmt))
            if fold is not None:
                # The row sum once, over the runs' total.
                result.append(
                    ast_rename(deep_clone(stmt), {fold.row_input: totals[id(stmt)]})
                )
            elif id(stmt) in once:
                result.append(stmt)
            elif id(stmt) in dropped:
                continue
            elif id(stmt) in runs:
                marker = runs[id(stmt)]
                if id(stmt) in folded_runs:
                    # The row sum (and its casts) computed the runs' total.
                    result.append(
                        _statement(
                            f"{marker.result_var} = "
                            + marker.finalize_expr(marker.input_name)
                        )
                    )
                    continue
                ctor = _dtype_ctor_from_identity(marker.identity_expr)
                inputs = [
                    f"{ctor}({copies[run].get(marker.input_name, marker.input_name)})"
                    for run in range(extent)
                ]
                total = function.new_var(f"{marker.result_var}_runs")
                result.extend(_tree_statements(inputs, total, function))
                result.append(
                    _statement(f"{marker.result_var} = " + marker.finalize_expr(total))
                )
            elif isinstance(stmt, ast.For):
                # A device loop runs once; the statements of its body that
                # differ from run to run run once per run in it.
                if any(touches(inner) for inner in _walk(stmt.body)):
                    stmt.body = rebuild(stmt.body)  # type: ignore[assignment]
                result.append(stmt)
            else:
                result.append(stmt)
        flush()
        return result

    new_body = rebuild(body)
    position = state.lane_setup_statements.index(setup[0]) if setup else 0
    for stmt in setup:
        state.lane_setup_statements.remove(stmt)
    state.lane_setup_statements[position:position] = [
        copy(stmt, run, offset) for run in range(extent) for stmt in kept_setup
    ]
    return new_body


# The cross-thread sums a row reduction without lanes combines through: the
# grouped helpers (``reduce_call.CTA_REDUCES``) take ``(value, 'sum',
# identity, ...)``, the warp reduction ``(value, threads_in_group=...)``.
_WARP_SUM = "cute.arch.warp_reduction_sum"


def _single_cast(value: ast.expr, ctor: str) -> ast.expr | None:
    """The operand of ``ctor(x)``, or None."""
    if (
        isinstance(value, ast.Call)
        and ast.unparse(value.func) == ctor
        and len(value.args) == 1
        and not value.keywords
    ):
        return value.args[0]
    return None


def _is_ctor_value(value: ast.expr | None, ctor: str) -> bool:
    """Whether ``value`` is of the dtype ``ctor``: a ``ctor(x)`` cast, or a
    conditional choosing between two such values (a masked lane's zero)."""
    if isinstance(value, ast.IfExp):
        return _is_ctor_value(value.body, ctor) and _is_ctor_value(value.orelse, ctor)
    return value is not None and _single_cast(value, ctor) is not None


def _of_dtype(
    value: ast.expr, ctor: str, producers: dict[str, ast.stmt], depth: int = 0
) -> bool:
    """Whether ``value`` is surely of the dtype ``ctor``: a ``ctor(x)`` cast,
    a choice between two such values, a name bound to one, or arithmetic of
    such values with numbers (``v * v``, ``x - mean``, ``s / 392.0``)."""
    if depth > 32:
        return False
    if isinstance(value, ast.Name):
        producer = producers.get(value.id)
        return isinstance(producer, ast.Assign) and _of_dtype(
            producer.value, ctor, producers, depth + 1
        )
    if isinstance(value, ast.IfExp):
        return _of_dtype(value.body, ctor, producers, depth + 1) and _of_dtype(
            value.orelse, ctor, producers, depth + 1
        )
    if isinstance(value, ast.BinOp) and isinstance(
        value.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        operands = (value.left, value.right)
        typed = [_of_dtype(op, ctor, producers, depth + 1) for op in operands]
        numbers = [_is_number(op, producers) for op in operands]
        return any(typed) and all(t or n for t, n in zip(typed, numbers, strict=True))
    return _single_cast(value, ctor) is not None


def _is_number(value: ast.expr, producers: dict[str, ast.stmt]) -> bool:
    """A Python number, or a name bound to one (``v_1 = 392.0``)."""
    if isinstance(value, ast.Name):
        producer = producers.get(value.id)
        value = producer.value if isinstance(producer, ast.Assign) else value
    return isinstance(value, ast.Constant) and type(value.value) in (int, float)


def _ctor_name(
    operand: ast.expr, ctor: str, producers: dict[str, ast.stmt]
) -> str | None:
    """The name whose value of the dtype ``ctor`` ``operand`` is: ``ctor(x)``
    of a name, or a name bound to a value of that dtype."""
    inner = _single_cast(operand, ctor)
    if isinstance(inner, ast.Name):
        return inner.id
    if not isinstance(operand, ast.Name):
        return None
    producer = producers.get(operand.id)
    if isinstance(producer, ast.Assign) and _is_ctor_value(producer.value, ctor):
        return operand.id
    return None


def _row_sum_fold(
    run: ast.stmt,
    run_marker: _LaneReduceMarker,
    markers: dict[int, _LaneReduceMarker],
    producers: dict[str, ast.stmt],
    readers: dict[str, int],
    bindings: dict[str, int],
    varying: set[str],
    in_loop: set[int],
    body: list[ast.AST],
) -> _Fold | None:
    """The fold of ``run_marker`` (the statement ``run``) when it sums, over
    the runs, a row sum that nothing else reads.

    The row sum is a lane reduction (a ``sum`` marker of the run sum's
    identity whose result is cast to that dtype alone) or, for a row without
    lanes, a cross-thread sum (a grouped helper of that identity, or a warp
    sum) of a value of that dtype, followed by casts to it; that value is
    the row input, or a rolled row's accumulator: bound once in the root
    body to the identity and once in a device loop to ``acc + ctor(x)``, read
    by nothing else, whose ``x`` is then the row input.  Summing the runs'
    row inputs first and reducing the row once adds the same values."""
    ctor = _dtype_ctor_from_identity(run_marker.identity_expr)
    assert ctor is not None
    name = run_marker.input_name
    chain: list[ast.stmt] = []
    while True:
        # ``tmp3`` read again past the run sum, or bound in a device loop, is
        # no partial the runs can share.
        if (
            readers.get(name) != 1
            or bindings.get(name) != 1
            or name not in varying
            or name not in producers
        ):
            return None
        stmt = producers[name]
        if id(stmt) in in_loop:
            return None
        row = markers.get(id(stmt))
        if row is not None:
            # ``_helion_lane_reduce(v, 'max', ...)``, another identity or cast,
            # the runs' own lane, a uniform input or a matmul's part.
            if (
                row.owner_lane == run_marker.owner_lane
                or row.reduction_type != "sum"
                or row.input_name not in varying
                or row.matmul_contribution
                or row.identity_expr != run_marker.identity_expr
                or row.wrap_template != f"{ctor}({HELION_FINALIZED})"
            ):
                return None
            return _Fold(run, row.input_name, stmt, chain)
        if not isinstance(stmt, ast.Assign) or assigned_name(stmt) != name:
            return None
        value = stmt.value
        inner = _single_cast(value, ctor)
        if isinstance(inner, ast.Name) or isinstance(value, ast.Name):
            # A cast or a copy on the way to the run sum.
            chain.append(stmt)
            name = inner.id if isinstance(inner, ast.Name) else value.id  # type: ignore[union-attr]
            continue
        call = inner if isinstance(inner, ast.Call) else value
        if not isinstance(call, ast.Call) or not call.args:
            return None
        helper = ast.unparse(call.func)
        # ``_cute_grouped_reduce_shared_two_stage(acc, 'max', ...)``, another
        # identity, ``cute.arch.warp_reduction_max(acc)``, or an argument
        # that varies by run.
        if helper in CTA_REDUCES:
            if (
                len(call.args) < 3
                or not isinstance(call.args[1], ast.Constant)
                or call.args[1].value != "sum"
                or ast.unparse(call.args[2]) != run_marker.identity_expr
            ):
                return None
        elif helper != _WARP_SUM:
            return None
        others = [*call.args[1:], *(keyword.value for keyword in call.keywords)]
        if any(set(ReadWrites.from_ast(node).reads) & varying for node in others):
            return None
        operand = call.args[0]
        accumulator = _accumulator_update(
            operand,
            ctor,
            run_marker.identity_expr,
            producers,
            readers,
            bindings,
            varying,
            in_loop,
            body,
        )
        if accumulator is not None:
            init, update, row_input = accumulator
            return _Fold(run, row_input, update, [*chain, stmt, init])
        row_input = _ctor_name(operand, ctor, producers)
        if row_input is None or row_input not in varying:
            return None
        return _Fold(run, row_input, stmt, chain)


def _accumulator_update(
    operand: ast.expr,
    ctor: str,
    identity: str,
    producers: dict[str, ast.stmt],
    readers: dict[str, int],
    bindings: dict[str, int],
    varying: set[str],
    in_loop: set[int],
    body: list[ast.AST],
) -> tuple[ast.stmt, ast.stmt, str] | None:
    """``(init, update, x)`` when ``operand`` is a rolled row's accumulator:
    ``acc = identity`` in the root body, ``acc = acc + ctor(x)`` in a device
    loop of it (the last binding), and no other binding or read of ``acc``."""
    name = operand.id if isinstance(operand, ast.Name) else None
    if name is None or name not in varying or bindings.get(name) != 2:
        return None
    if readers.get(name) != 2:  # the update and the combine
        return None
    update = producers.get(name)
    if (
        not isinstance(update, ast.Assign)
        or id(update) not in in_loop
        or assigned_name(update) != name
        or not isinstance(update.value, ast.BinOp)
        or not isinstance(update.value.op, ast.Add)
        or not isinstance(update.value.left, ast.Name)
        or update.value.left.id != name
    ):
        return None
    row_input = _ctor_name(update.value.right, ctor, producers)
    if row_input is None or row_input not in varying:
        return None
    inits = [
        stmt
        for stmt in body
        if isinstance(stmt, ast.Assign)
        and assigned_name(stmt) == name
        and ast.unparse(stmt.value) == identity
    ]
    if len(inits) != 1:
        return None
    return cast("ast.stmt", inits[0]), update, row_input
