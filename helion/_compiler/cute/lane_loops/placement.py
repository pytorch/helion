"""Distribute a CuTe grid body over the synthetic lane loops it depends on.

``DeviceGridState.wrap_body`` nests every lane loop of a root body around the
whole body.  Each lane loop emulates one SIMD tile axis (a persistent
reduction's synthetic per-thread lanes, a tile block's per-thread elements),
so a statement that reads none of a loop's lane coordinates computes the same
values in every iteration of that loop.  Running it once, in program order,
outside the loop is exactly the tile program's meaning; running it inside
multiplies its work by the trip count.  ``concat2d_dim1_simple`` copies two
full slices of different widths in separate statements: with the second
slice's lane loop around the whole body, the first copy ran once per lane of
the second (27x the traffic at 2048 x (512 + 768)).

``distribute_lane_loops`` places every statement inside exactly the lane loops
whose coordinates it depends on, transitively through the names it reads and
through every definition of a name it writes (a per-lane accumulator keeps
its per-lane initialization).  Each lane loop is materialized once.  A
statement outside a loop is emitted before the loop when a later statement
inside depends on it, and after the loop when it depends on an earlier
statement inside; register and per-tensor memory dependences keep their
source order.  An atomic read-modify-write whose address names its tensor is
placed like a store: it depends on the lanes its address and value read and
its tensor orders it against every other access of that tensor.  It is never
repeated: when it runs inside a loop its values ignore (below), it is pinned
to the loop's first lane if the atomic is uniform along that loop's tile axis
(``cute/atomic_ops.py`` records those loops on the call: the leader thread's
first element is the tile's first, always in range; a loop that a reverse
scan runs backwards starts at the tile's last lane instead, which a partial
tile leaves out of range, and the atomic is issued there all the same,
because its guard holds no mask of an axis its index does not cover), and
the body is rejected otherwise.  A relaxed
atomic crosses accesses of other tensors; an acquire or release one orders
every memory access against itself.  A statement with effects the pass cannot
see whole (a barrier, a helper call of unknown purity, an atomic through a
pointer alias) is pinned inside every lane loop and orders every statement
that touches memory against itself; a pure register computation sharing no
local name with it (a constant, an index expression) crosses it, so
lane-invariant neighbours may still leave the loops around it.  A statement
binding a CTA or cluster reduce (an RMSNorm row's shared-memory or warp sum
beside the lane loop of a half-row slice) whose operands the pass sees whole
(register computations and plain loads) is placed by those operands instead
(``statements._assigns_a_collective_reduce``): every thread still reaches
it equally often, once outside a loop its operands ignore.

A vectorized lane loop also emits statements of its own around the body
(``LaneScope.attached``: the per-thread lane base, the packet loads hoisted
above the constexpr V-loop, the store flushes after it).  Each belongs to
the sites inside the loop that share with it a name the loop defines (the
packet a hoisted load binds, the buffer a flush reads), so a statement moved
across the loop with a register or memory dependence on one of them keeps
its side of those sites.  A statement moved across an outer loop also
crosses the attached statements of every loop nested in that outer loop's
instance.  A loop whose attached statements read an outer loop's values (a
packet load addressed by the outer lane's row index) nests inside that loop,
and so does every statement inside it, whether or not its own values change
with the outer loop; so does a loop that shares a statement with an outer
loop, since each loop is materialized once (the statements that need only
the inner loop then run inside the outer one too, rather than the whole
body running inside every loop).  A partial tile guards every access with
the masks of all its axes, so a statement whose address never changes with a
loop still reads the loop's mask and is placed inside it (a ``tile.begin``
access carries no lane mask).  Each statement therefore carries two lane
sets: the loops it is placed in, and the loops its values depend on, which
ignore the masks (a mask only skips the statement in the iterations past the
tile's end).

The transform fails closed.  A body containing compiler markers (lane
reductions, branch-local vector loads: the passes expanding them match the
full nest) keeps the original full nest, unchecked: that pass rebuilds the
nest.  Two markers are no such placeholders (``statements.read_placeholders``).
The reduction of a device loop nested in the body over that loop's own tile:
the lane split lowers it inside the nested loop's lane loop, wherever the
nested loop stands.  The comparison of an ``hl.rand`` draw with a
probability: the pass resolving it rewrites the call where it stands.  A
body whose only markers are of these kinds is checked and placed like a body
without markers, a nested loop by what it reads and a comparison as the
register computation it is (a tile loop's carried update beside a nested
loop's ``.sum(-1)`` or beside a dropout mask runs once per tile, outside the
tile's lanes); only, its full nest stays when it is the tile program, so
that the code of such a body does not change (``_full_nest_inexactness``).
When a statement has ordering conflicts on both sides of a loop, or a loop's
single instance would have to sit on both sides of another, the full nest is
kept.  Whichever nest is emitted, the placement or the original
one, is checked the same way: each of its loops repeats every statement it
runs whose values do not depend on it once per iteration, which is the tile
program's meaning only when the repetition is idempotent and no access to
the same tensor interleaves with it in an order the repetition changes: a
lane-invariant atomic accumulates once per iteration, an invariant store that
a later per-lane store overwrites is applied again by the next iteration, and
an invariant load re-reads what an earlier iteration's per-lane store wrote.
A device loop (or a ``while`` loop) of the body whose values depend on the
lane loop runs whole once per lane, so the accesses inside it whose values
do not are repeated with every iteration of it between two repetitions: a
load of a tensor the loop stores to, or a store to one it loads or stores
per lane, is observable there in any order, the first pass's later
iterations coming before the second pass's earlier ones; against the
statements around the loop each repetition sits at the loop's place, as a
lane-invariant statement of the list would.  A branch whose values depend
on the lane loop is emitted whole inside it too (its sides are not
distributed): a statement of its sides whose values do not is repeated once
per lane between the per-lane statements of the passes, and is checked like
a statement of the loop's own list (a first-column load beside the per-lane
update of its row re-reads what lane 0 stored).
The initial distribution rejects such a body (``BackendUnsupported``), and an
atomic placed in a loop its values ignore is pinned or rejected. A placement
is not exact by construction: the statements of an inner loop nested inside an
outer one by its hoisted packets run inside the outer loop whether or not
their values change with it, so a body that would be rejected as the full
nest is rejected as a placement too.

A reduction marker owned by a loop around the body defers this check. After
the lane split, ``place_kept_lane_loops`` checks the loops it left whole. A
loop holding its own reduction shares is rejected without an exact placement.
An enclosing loop whose children lowered all their reductions can also split
into two passes. Where neither schedule applies, it keeps its original body
for compatibility (KNOWN_GAPS.md, cute-enclosing-lane-loop-repeats-accesses).
An unrolled slice around a vector of rows (a register tile) keeps its original
body with a marker, with tensors that may share memory, and also where the
initial distribution rejects it (KNOWN_GAPS.md,
cute-register-tile-without-an-order). ``place_register_tile_accesses`` checks
the scalar form of that nest after the split.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import logging
import operator
from typing import TYPE_CHECKING
from typing import cast

from .... import exc
from ...ast_extension import create
from ...ast_extension import expr_from_string
from ...ast_extension import iter_statements
from ...ast_extension import statement_from_string
from ...ast_read_writes import HELION_ATOMIC_UNIFORM_LANES_ATTR
from ...ast_read_writes import HELION_BLOCK_UNIFORM_ATTR
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from ...ast_read_writes import HELION_VEC_LANE_OF_ATTR
from ...ast_read_writes import ReadWrites
from .._ast_pass_utils import HELION_BARRIER_CONTROL_ATTR
from .._ast_pass_utils import HELION_ROW_COPY_ATTR
from .._ast_pass_utils import _is_proven_relocatable_assignment
from .._ast_pass_utils import assigned_name
from .._ast_pass_utils import deep_clone
from .._ast_pass_utils import substitute_names
from .._ast_pass_utils import tensor_roots_may_alias
from .barriers import add_thread_barriers
from .markers import _HELION_LANE_REDUCE_MARKER
from .markers import HELION_LANE_KEPT_ATTR
from .markers import HELION_REDUCTION_VLOOP_ATTR
from .markers import _ascending_lane_loop_form
from .markers import _create_lane_loop
from .markers import _first_lane_test
from .markers import _is_constexpr_lane_iter
from .owner_guards import _has_impure_inline_asm
from .owner_guards import _is_isolated_store_statement
from .owner_guards import _memory_write_calls
from .statements import _METADATA_ATTRS
from .statements import LOGGER_NAME
from .statements import LanePlacement
from .statements import LaneScope
from .statements import _address_base
from .statements import _addressed_tensors
from .statements import _analyze
from .statements import _assigned_before
from .statements import _carried_writes
from .statements import _conflicts
from .statements import _conjuncts
from .statements import _depends
from .statements import _disjoint
from .statements import _exposed_reads
from .statements import _held_pointer_tensors
from .statements import _hinted_scalar_loads
from .statements import _is_atomic_call
from .statements import _is_collective_reduce
from .statements import _is_list_append
from .statements import _is_movable
from .statements import _iterates_device_range
from .statements import _plain_accesses
from .statements import _pointer_strategy_tensor
from .statements import _propagate_dataflow_lanes
from .statements import _propagate_dependence
from .statements import _propagate_lane_dependence
from .statements import _propagate_lanes
from .statements import _simple_statements
from .statements import _Statement
from .statements import _structural_markers
from .statements import _tensor_accesses
from .statements import _tensor_names
from .statements import _uniform_lanes_of
from .statements import _writes_an_unnamed_tensor
from .statements import is_barrier
from .statements import read_placeholders

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence


log = logging.getLogger(LOGGER_NAME)


def _repeated_carry(statement: _Statement, names: frozenset[str], lane_var: str) -> str:
    return (
        f"{ast.unparse(statement.node)} updates the loop-carried "
        f"{', '.join(sorted(names))} and would repeat once per {lane_var}"
    )


def _repeated_atomic(statement: _Statement, lane_var: str) -> str:
    tensors = ", ".join(sorted(statement.tensors_written))
    return f"a lane-invariant atomic on {tensors} would repeat once per {lane_var}"


def _pinned(node: ast.AST, predicate: str) -> ast.AST | None:
    """``node`` issuing its atomic only under ``predicate``.

    The atomic's expression statement, alone or as the one statement of a
    chain of branches (the codegen's mask guard inside a user branch), is
    guarded by ``predicate``; the original statement is left as it was.
    None for any other statement: one binding the atomic's result (the other
    lanes would read the placeholder) or one holding other work, which the
    predicate would skip along with it.
    """
    test = expr_from_string(predicate)
    assert isinstance(test, ast.expr)
    if isinstance(node, ast.Expr):
        return create(ast.If, test=test, body=[node], orelse=[])
    if (
        isinstance(node, ast.If)
        and len(node.body) == 1
        and all(isinstance(child, ast.Pass) for child in node.orelse)
    ):
        if isinstance(node.body[0], ast.Expr):
            guarded = create(ast.BoolOp, op=ast.And(), values=[node.test, test])
            return create(ast.If, test=guarded, body=node.body, orelse=node.orelse)
        inner = _pinned(node.body[0], predicate)
        if inner is not None:
            assert isinstance(inner, ast.stmt)
            return create(ast.If, test=node.test, body=[inner], orelse=node.orelse)
    return None


def _only_issues_atomics(node: ast.AST) -> bool:
    """Whether ``node`` is an atomic's expression statement, alone or as the
    one statement of a chain of branches (the statements ``_pinned``
    guards): it holds no work besides its atomics."""
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Call) and _is_atomic_call(node.value)
    return (
        isinstance(node, ast.If)
        and len(node.body) == 1
        and all(isinstance(child, ast.Pass) for child in node.orelse)
        and _only_issues_atomics(node.body[0])
    )


def _unpinnable(node: ast.AST, lane_vars: list[str]) -> str:
    """Why ``_pinned`` declined ``node`` for the atomics uniform along ``lane_vars``."""
    atomics = [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and _is_atomic_call(call)
        and _uniform_lanes_of(call) & set(lane_vars)
    ]
    if any(
        isinstance(child, ast.Assign) and any(child.value is call for call in atomics)
        for child in ast.walk(node)
    ):
        return (
            "the result of an atomic issued by one lane is not shared with the "
            "other lanes of its tile axis"
        )
    tensors = ", ".join(sorted(set().union(*(_tensor_names(call) for call in atomics))))
    return (
        f"a lane-invariant atomic on {tensors} issued at the first "
        f"{', '.join(lane_vars)} would skip the rest of its statement in the "
        "other lanes"
    )


def _varying_pin(statement: _Statement, lane_vars: list[str]) -> str:
    """Why ``statement`` cannot be issued at the first lane of ``lane_vars``."""
    tensors = ", ".join(sorted(statement.tensors_written))
    return (
        f"a lane-invariant atomic on {tensors} sits in a statement whose values "
        f"vary with {', '.join(lane_vars)}, so it cannot be issued at the first "
        "lane only"
    )


def _pin_conflict(
    statement: _Statement,
    lane_var: str,
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
    *,
    full_nest: bool,
) -> str | None:
    """Why issuing ``statement`` at the first iteration of ``lane_var``'s loop is observable.

    Pinned, the atomic runs after the first iteration's earlier accesses and
    before every later iteration's.  That is the tile program only when every
    other access of its tensors inside the loop varies with the loop and
    follows the atomic in program order, so that all of them see its effect as
    the program's do.  A per-lane access the atomic follows in program order
    is still applied by the later iterations after it; an access repeated by
    the loop sits in the same position every iteration; a load hoisted above
    the loop's V-loop precedes the atomic in the pinned iteration even when
    its site follows it; unknown effects may be any of these.  A fence (an
    atomic that is not relaxed) orders every memory access against itself, so
    pinned it leaves the other iterations' accesses unordered.
    """
    depth = next(
        index for index, scope in enumerate(scopes) if scope.lane_var == lane_var
    )
    inner = {scope.lane_var for scope in scopes[depth + 1 :]}
    inside = [
        other
        for other in statements
        if other is not statement and (full_nest or lane_var in other.lanes)
    ]
    used = inner if full_nest else _used_inner([*inside, statement], inner)
    hoisted = [other for loop in (lane_var, *sorted(used)) for other in attached[loop]]
    tensors = ", ".join(sorted(statement.tensors_written))

    def access(other: _Statement) -> str:
        return "store to" if other.tensors_written & statement.tensors else "load of"

    for other in [*inside, *hoisted]:
        if other.pinned:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would run beside a statement with unknown effects"
            )
        if statement.fence and other.tensors:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would not order the other lanes' accesses of "
                + ", ".join(sorted(other.tensors))
            )
        if not statement.tensors & other.tensors:
            continue
        if other.index < 0:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would run beside the loop's hoisted {access(other)} it"
            )
        if lane_var not in other.dataflow_lanes:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would run beside a repeated {access(other)} it"
            )
        if other.index < statement.index:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would follow a per-lane {access(other)} it in that "
                "lane only"
            )
    return None


def _pin_repeated_atomics(
    body: list[ast.AST],
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
    renames: Mapping[str, str],
    *,
    full_nest: bool,
) -> None:
    """Pin each atomic to the first lane of the uniform loops it runs in; reject the rest.

    An atomic runs inside every loop of ``lanes`` (inside every loop when the
    full nest is kept) and each loop is materialized once, so a loop its
    values ignore repeats it per iteration.  Along a loop whose tile axis the
    atomic is uniform on, issuing it at the loop's first lane and first
    vector lane is the tile program: the leader thread's first element is the
    tile's first along that axis, always in range, and a value that merely
    reads the loop's mask is the tile's value there.  The first lane of a
    loop that a reverse scan runs backwards is the tile's last, which a
    partial tile leaves out of range.  The pin is the tile program there
    because the atomic's statement reads no mask of that loop: its guard
    holds the masks of the axes its index covers and no other
    (``atomic_ops._cute_active_mask_predicate``), and a value over the
    loop's axis would make the atomic vary along it.  The guard makes the
    statement read the loop's coordinates, so it counts as varying with the
    loop from here on.  Any other repeated loop rejects the body, as does a
    pin that reorders the atomic against other accesses of its tensors
    (``_pin_conflict``), a statement ``_pinned`` cannot guard, and a
    statement whose values vary with the pinned loop (a compound statement
    holding per-lane work beside the uniform atomic, a branch on a per-lane
    condition): its atomic is uniform along the loop but the statement is
    not, and one lane's iteration would stand for all of them.  A compound
    statement is decided per atomic call: any call uniform along a loop it
    runs in without varying pins the whole statement.  ``body`` is updated in
    place.
    """
    order = {scope.lane_var: index for index, scope in enumerate(scopes)}
    by_lane = {scope.lane_var: scope for scope in scopes}
    for statement in statements:
        if not statement.atomic:
            continue
        runs_in = set(order) if full_nest else statement.lanes
        repeated = runs_in - statement.dataflow_lanes - statement.uniform_lanes
        if repeated:
            raise inexact_nest_error(
                _repeated_atomic(statement, min(repeated, key=order.__getitem__))
            )
        pinned = (runs_in & statement.partly_uniform_lanes) - statement.pinned_lanes
        if not pinned:
            continue
        lane_vars = sorted(pinned, key=order.__getitem__)
        for lane_var in lane_vars:
            reason = _pin_conflict(
                statement, lane_var, statements, scopes, attached, full_nest=full_nest
            )
            if reason is not None:
                raise inexact_nest_error(reason)
        predicate = " and ".join(by_lane[lane_var].first_lane for lane_var in lane_vars)
        node = _pinned(statement.node, predicate)
        if node is None:
            raise exc.BackendUnsupported("cute", _unpinnable(statement.node, lane_vars))
        varying = pinned & statement.dataflow_lanes
        if varying:
            raise inexact_nest_error(
                _varying_pin(statement, sorted(varying, key=order.__getitem__))
            )
        body[statement.index] = node
        statement.node = node
        statement.reads |= frozenset(
            renames.get(name, name)
            for name in ReadWrites.from_ast(ast.parse(predicate, mode="eval")).reads
        )
        statement.lanes |= pinned
        statement.dataflow_lanes |= pinned
        statement.pinned_lanes |= pinned
        # A later analysis of the same body (``check_full_nest`` after an
        # abandoned placement) sees the guard as the atomic's own dependence
        # on these loops and must not pin them again.
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and _is_atomic_call(call):
                setattr(
                    call,
                    HELION_ATOMIC_UNIFORM_LANES_ATTR,
                    _uniform_lanes_of(call) - pinned,
                )


def pin_atomics_left_in_lane_loops(body: list[ast.AST]) -> None:
    """Issue every atomic uniform along an enclosing lane loop at its first lane.

    Runs on the nest ``tile_strategy.split_lane_loop_reductions`` rebuilds for
    a body holding ``_helion_lane_reduce`` markers.  The split hoists the
    statements that read no lane out of its per-lane passes, but an atomic
    uniform along a loop whose statement reads a lane's copy of a value (a
    cached load) stays inside it and would run once per iteration.  Pinned
    before the split, an atomic would read the lane through its guard and
    lose the hoist.  Each such statement directly inside a lane loop's body
    is pinned to the loops' first iterations (``_pin_uniform_atomics``,
    ``_first_lane_test``); one nested deeper (in a branch or a device loop)
    rejects the body.  ``body`` is updated in place.
    """

    def visit(statements: list[ast.AST], loops: list[ast.For]) -> None:
        direct = bool(loops) and statements is loops[-1].body
        for position, node in enumerate(statements):
            if isinstance(node, ast.For) and getattr(
                node, HELION_LANE_LOOP_VAR_ATTR, None
            ) == ast.unparse(node.target):
                visit(cast("list[ast.AST]", node.body), [*loops, node])
                continue
            guarded = _pin_uniform_atomics(
                node,
                {
                    ast.unparse(loop.target): _first_lane_test(loop) if direct else ""
                    for loop in loops
                },
                {ast.unparse(loop.target): loop.body for loop in loops},
            )
            if guarded is not None:
                statements[position] = guarded
                continue
            for field in ("body", "orelse", "finalbody"):
                children = getattr(node, field, None)
                if isinstance(children, list) and children:
                    visit(children, loops)

    visit(body, [])


def _pin_atomics_beside_compiler_markers(
    body: list[ast.AST], scopes: list[LaneScope], markers: set[str]
) -> None:
    """Pin the atomics of a body the distribution leaves to a later pass.

    A body holding ``_helion_*`` placeholders (``markers``: a collective
    matmul's ``_helion_pending_collective_mma``) that the distribution does
    not read is neither redistributed nor checked; its caller wraps the full
    nest of ``scopes`` around it.  Each top-level statement of ``body`` with
    an atomic uniform along one of those loops (a tile counter beside the
    matmul's epilogue) is pinned to their first lanes
    (``_pin_uniform_atomics``, ``LaneScope.first_lane``).  A body whose
    placeholders the distribution reads (``read_placeholders``) is pinned
    the same way first, and then checked and, where its nest is not the
    tile program, placed.  A body holding only ``_helion_lane_reduce``
    markers is left to the split that rebuilds its loops
    (``pin_atomics_left_in_lane_loops``).  ``body`` is updated in place.
    """
    if markers <= {_HELION_LANE_REDUCE_MARKER}:
        return
    first_lanes = {scope.lane_var: scope.first_lane for scope in scopes}
    bodies = dict.fromkeys(first_lanes, body)
    for index, node in enumerate(body):
        guarded = _pin_uniform_atomics(node, first_lanes, bodies)
        if guarded is not None:
            body[index] = guarded


def _pin_uniform_atomics(
    node: ast.AST,
    first_lanes: Mapping[str, str],
    bodies: Mapping[str, Sequence[ast.AST]],
) -> ast.AST | None:
    """``node`` with its uniform atomics issued at their loops' first lanes.

    ``first_lanes`` maps the variables of the lane loops around ``node``,
    outermost first, to their first-lane tests ("" where ``node`` cannot take
    one), and ``bodies`` maps them to the statements a pin to that loop may
    reorder ``node`` against.  None when no atomic of ``node`` is recorded as
    uniform along those loops (``HELION_ATOMIC_UNIFORM_LANES_ATTR``).  A
    missing test, a statement ``_pinned`` cannot guard, or a pin
    ``_rebuilt_pin_conflict`` finds observable rejects the body.  The pinned
    atomics are uniform along those loops no longer.
    """
    calls = [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and _is_atomic_call(call)
        and _uniform_lanes_of(call) & first_lanes.keys()
    ]
    if not calls:
        return None
    pinned = [
        lane_var
        for lane_var in first_lanes
        if any(lane_var in _uniform_lanes_of(call) for call in calls)
    ]
    tests = [first_lanes[lane_var] for lane_var in pinned]
    guarded = _pinned(node, " and ".join(tests)) if all(tests) else None
    if guarded is None:
        raise exc.BackendUnsupported("cute", _unpinnable(node, pinned))
    reason = _rebuilt_pin_conflict(node, bodies[pinned[0]], pinned[0])
    if reason is not None:
        raise exc.BackendUnsupported("cute", reason)
    for call in calls:
        setattr(
            call,
            HELION_ATOMIC_UNIFORM_LANES_ATTR,
            _uniform_lanes_of(call) - set(pinned),
        )
    return guarded


def _rebuilt_pin_conflict(
    node: ast.AST, loop_body: Sequence[ast.AST], lane_var: str
) -> str | None:
    """Why issuing the atomic statement ``node`` at its loop's first lane is observable.

    Conservative ``_pin_conflict`` for the pins of a body a later pass still
    expands (``pin_atomics_left_in_lane_loops``,
    ``_pin_atomics_beside_compiler_markers``): any other access in
    ``loop_body`` of a tensor the atomic writes, or of any tensor for a
    fence, may be another lane's that the program orders after (or before)
    the atomic.  A call of unknown effects reaches only the tensors it
    mentions, except that a fence orders its unknown effects too.
    """
    atomic = _analyze(-1, node, {})
    tensors = ", ".join(sorted(atomic.tensors_written))

    def others(statements: Sequence[ast.AST]) -> Iterator[ast.AST]:
        for statement in statements:
            if statement is node:
                continue
            if any(child is node for child in ast.walk(statement)):
                for field in ("body", "orelse", "finalbody"):
                    yield from others(getattr(statement, field, None) or [])
            else:
                yield statement

    for statement in others(loop_body):
        other = _analyze(-1, statement, {})
        if atomic.fence and (other.tensors or other.pinned):
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would not order the other lanes' accesses around it"
            )
        if other.tensors & atomic.tensors_written:
            return (
                f"a lane-invariant atomic on {tensors} issued at the first "
                f"{lane_var} would run beside another access of its tensors "
                "in the loop"
            )
    return None


def _attribute_sites(
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
) -> None:
    """Record for every attached statement the body statements it belongs to.

    A hoisted load binds a packet the loop defines and its sites read it; a
    flush reads a store buffer that the loop's setup defines or that its site
    binds.  The loop's coordinates are read by every attached statement and
    relate none of them to a site.
    """
    for scope in scopes:
        inside = [s for s in statements if scope.lane_var in s.lanes]
        defined = (scope.names - scope.coordinates).union(*(s.writes for s in inside))
        for statement in attached[scope.lane_var]:
            links = (statement.reads | statement.writes) & defined
            statement.sites = tuple(
                s.index for s in inside if (s.reads | s.writes) & links
            )


def _used_inner(statements: list[_Statement], inner: set[str]) -> set[str]:
    used: set[str] = set()
    for statement in statements:
        used |= statement.lanes & inner
    return used


def _repeatable(statement: _Statement, written: frozenset[str]) -> bool:
    """Whether running ``statement`` once per lane of a loop its values ignore
    is the tile program by construction: a register computation or a load
    of tensors no statement of the body writes or reaches through an unknown
    call (``written``), with no store, atomic, fence or unknown effect of
    its own."""
    return not (
        statement.pinned
        or statement.atomic
        or statement.fence
        or statement.tensors_written
        or statement.tensors & written
    )


def _repeat_inside(
    statement: _Statement,
    trail: list[_Statement],
    statements: list[_Statement],
    lane_var: str,
    attached: dict[str, list[_Statement]],
    universe: list[_Statement],
) -> bool:
    """Move ``statement`` and the ``trail`` statements it depends on into the
    lane loop ``lane_var`` when every one of them is ``_repeatable`` and no
    statement left outside the loop reads a name they define, with the
    earlier definitions of any name a moved statement reads before assigning
    it (a loop's accumulator and its initial value), so that every pass
    starts it again.

    Returns ``False``, moving nothing, otherwise.  ``_place`` restarts the
    scope's placement with the enlarged inside (each move strictly grows it,
    so the restarts end).  ``written`` counts the tensors the loops' attached
    statements (hoisted loads, store flushes) write as well as the body's.
    A name a moved statement defines is visible only inside the loop: a
    reader anywhere in the body (``universe``, every group of every scope)
    that stays outside would be emitted after the loop reading an undefined
    name, so such a move is refused and the placement abandoned."""
    written = frozenset().union(
        *(other.tensors_written | other.opaque for other in statements),
        *(
            other.tensors_written | other.opaque
            for others in attached.values()
            for other in others
        ),
    )
    moved: list[_Statement] = []
    pending = [statement]
    while pending:
        current = pending.pop()
        if current in moved:
            continue
        if not _repeatable(current, written):
            return False
        moved.append(current)
        pending.extend(
            other for other in trail if other not in moved and _depends(other, current)
        )
        # A name the statement reads before assigning it (a loop's carry)
        # must start again in every pass: its earlier definitions outside the
        # loop move with it.
        carried = (current.exposed_reads & current.writes) - current.subscripted
        pending.extend(
            other
            for other in statements
            if other not in moved
            and other.index < current.index
            and lane_var not in other.lanes
            and other.writes & carried
        )
    defined = frozenset().union(*(other.writes for other in moved))
    for other in universe:
        if other in moved or lane_var in other.lanes:
            continue
        if other.reads & defined:
            log.debug(
                "lane placement abandoned at %s: statement %d reads %s outside "
                "the loop the definition would move into",
                lane_var,
                other.index,
                sorted(other.reads & defined),
            )
            return False
    for other in moved:
        other.lanes.add(lane_var)
    return True


def _place(
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
    universe: list[_Statement] | None = None,
) -> list[ast.AST | LanePlacement] | None:
    # ``universe`` is the whole body: the groups a scope splits off recurse
    # with their own ``statements`` and still need to see every reader.
    if universe is None:
        universe = statements
    if not scopes:
        return [statement.node for statement in statements]
    scope, rest = scopes[0], scopes[1:]
    inside = [s for s in statements if scope.lane_var in s.lanes]
    if not inside:
        return _place(statements, rest, attached, universe)
    outside = [s for s in statements if scope.lane_var not in s.lanes]
    if not outside:
        inner = _place(inside, rest, attached, universe)
        return None if inner is None else [LanePlacement(scope.lane_var, inner)]
    inner_vars = {inner_scope.lane_var for inner_scope in rest}
    # ``_propagate_lanes`` nests every loop a statement shares with this one
    # inside it, so no inner loop is used both inside and outside.
    assert not _used_inner(inside, inner_vars) & _used_inner(outside, inner_vars)
    before = {
        s.index
        for s in outside
        if any(t.index > s.index and _depends(s, t) for t in inside)
    }
    after = {
        s.index
        for s in outside
        if any(t.index < s.index and _depends(t, s) for t in inside)
    }
    # The hoisted loads and store flushes of this loop, and of the inner loops
    # nested in its instance, stand for their sites among ``inside``: a
    # conflicting statement keeps its side of all of those sites (of every
    # statement inside when the sites are unknown).
    nested = [
        other
        for lane_var in (scope.lane_var, *_used_inner(inside, inner_vars))
        for other in attached[lane_var]
    ]
    whole = (inside[0].index, inside[-1].index)
    for statement in outside:
        for other in nested:
            if not _conflicts(statement, other):
                continue
            positions = other.sites or whole
            if statement.index < min(positions):
                before.add(statement.index)
            elif statement.index > max(positions):
                after.add(statement.index)
            else:
                log.debug(
                    "lane placement abandoned at %s: statement %d conflicts with "
                    "an attached statement of the loop inside its span %s",
                    scope.lane_var,
                    statement.index,
                    positions,
                )
                return None
    # A load after one of the loop's device loops, within the loop's span,
    # stays after it, run once per lane, when it can repeat
    # (``_repeat_inside``): hoisted before the loop, its value would be held
    # in a register across that device loop in every lane, which the loop
    # doesn't read (a row scale the epilogue reads after a K loop).  The
    # later statements there that compute from it move with it, a loop or
    # branch among them (Metal's device loops sat in the lane loop whole
    # before ``device_range_calls``).  A loop or branch never starts a move,
    # and a statement that feeds the load (its address) or reads neither a
    # tensor nor such a load (a constant) keeps its place.
    loops = [t.index for t in inside if _iterates_device_range(t.node)]
    if loops:
        span = [
            s
            for s in outside
            if min(loops) < s.index < whole[1] and s.index not in after
        ]
        chosen = [
            s
            for s in span
            if s.tensors_read and not isinstance(s.node, (ast.For, ast.While, ast.If))
        ]
        grew = bool(chosen)
        while grew:
            grew = False
            for s in span:
                if s not in chosen and any(
                    s.index > c.index and c.writes & s.reads for c in chosen
                ):
                    chosen.append(s)
                    grew = True
        # Readers first: a statement moves only once no reader of it is
        # left outside the loop (``_repeat_inside``).
        moved = False
        for statement in sorted(chosen, key=lambda s: -s.index):
            if _repeat_inside(
                statement, [], statements, scope.lane_var, attached, universe
            ):
                moved = True
        if moved:
            return _place(statements, scopes, attached, universe)
    # A statement with no dependence on the loop keeps its side of the loop's
    # last statement; one that depends on a statement already placed after
    # the loop follows it there.
    lead: list[_Statement] = []
    trail: list[_Statement] = []
    for statement in outside:
        forced_after = (
            statement.index in after
            or statement.index > whole[1]
            or any(_depends(t, statement) for t in trail)
        )
        if forced_after:
            if statement.index in before:
                # Needed before the loop by a statement inside and after it
                # by the loop's ordering: a mask computed from a load that a
                # pinned statement inside (a call the pass cannot see
                # through, such as an is_pure=False inline asm) orders after
                # itself, feeding a store inside.  When the
                # statement and the trail it depends on only compute registers
                # and load tensors nothing in the body writes, running them
                # inside the loop once per lane is the tile program by
                # construction; the emitted nest is checked like any other.
                if not _repeat_inside(
                    statement, trail, statements, scope.lane_var, attached, universe
                ):
                    log.debug(
                        "lane placement abandoned at %s: statement %d must sit on "
                        "both sides of the loop (%s)",
                        scope.lane_var,
                        statement.index,
                        ast.unparse(statement.node)[:160],
                    )
                    return None
                return _place(statements, scopes, attached, universe)
            trail.append(statement)
        else:
            lead.append(statement)
    if _used_inner(lead, inner_vars) & _used_inner(trail, inner_vars):
        log.debug(
            "lane placement abandoned at %s: an inner loop is used both before "
            "and after it",
            scope.lane_var,
        )
        return None
    result: list[ast.AST | LanePlacement] = []
    for group in (lead, inside, trail):
        placed = _place(group, rest, attached, universe) if group else []
        if placed is None:
            return None
        if group is inside:
            result.append(LanePlacement(scope.lane_var, placed))
        else:
            result.extend(placed)
    return result


def _relative_order(first: _Statement, second: _Statement) -> str | None:
    """``"before"`` or ``"after"`` when ``first`` is wholly on one side of ``second``."""
    first_positions = first.positions()
    second_positions = second.positions()
    if not first_positions or not second_positions:
        return None
    if max(first_positions) < min(second_positions):
        return "before"
    if min(first_positions) > max(second_positions):
        return "after"
    return None


def _combines_registers(call: ast.Call) -> bool:
    """A combine of register values across threads or lanes: a collective
    reduce (``_is_collective_reduce``), or the reduction over a lane loop
    that a later pass expands.  It takes values and returns one; its
    shuffles, shared memory and barriers are its own."""
    return _is_collective_reduce(call) or (
        isinstance(call.func, ast.Name) and call.func.id == _HELION_LANE_REDUCE_MARKER
    )


def _has_unseen_accesses(statement: _Statement) -> bool:
    """Whether ``statement`` may read or write a tensor out of the pass's
    sight: a pinned statement, unless all that pins it are combines of
    register values (``_combines_registers``).

    A call of unknown effects may reach a tensor it does not name, through
    a pointer an earlier statement kept in a register, so a statement
    pinned by one counts as reading and writing every tensor it mentions.
    A loop pinned only by the cross-thread sum of a matmul or by a nested
    lane loop's reduction has no such call: its accesses are its loads and
    stores, which are in view (``tensors_read``, ``tensors_written``)."""
    return statement.pinned and not _is_movable(
        statement.node, also=_combines_registers
    )


def _repetition_conflict(
    repeated: _Statement, other: _Statement, other_varies: bool, shared: Iterable[str]
) -> str | None:
    """Why repeating ``repeated`` once per lane iteration around ``other`` is observable.

    ``other`` either varies with the loop (a per-lane access, whose earlier
    and later iterations surround every repetition) or is repeated alongside
    (the same access every iteration).  A statement with accesses the pass
    cannot see reads and writes every tensor (``_has_unseen_accesses``).
    """
    unseen = _has_unseen_accesses(repeated)
    other_unseen = _has_unseen_accesses(other)
    for tensor in sorted(shared):
        writes = unseen or tensor in repeated.tensors_written
        reads = unseen or tensor in repeated.tensors_read
        other_writes = other_unseen or tensor in other.tensors_written
        other_reads = other_unseen or tensor in other.tensors_read
        if not (writes or other_writes):
            continue
        order = _relative_order(other, repeated)
        if other_varies:
            # Only a store re-applied unchanged survives the surrounding
            # per-lane accesses: after per-lane stores it overwrites in every
            # order, or before per-lane loads that read its value either way.
            exact = (
                writes
                and not reads
                and (
                    (order == "before" and other_writes and not other_reads)
                    or (order == "after" and other_reads and not other_writes)
                )
            )
        else:
            # A read followed by a write of the tensor sees the previous
            # iteration's write.
            exact = (order == "before" and not (other_reads and writes)) or (
                order == "after" and not (reads and other_writes)
            )
        if not exact:
            access = "store to" if writes else "load of"
            other_access = (
                "atomic on"
                if other.atomic
                else "store to"
                if other_writes
                else "load of"
            )
            side = order or "around"
            return (
                f"a lane-invariant {access} {tensor} would repeat {side} "
                f"a{' per-lane' if other_varies else 'nother'} {other_access} it"
            )
    return None


def _pointer_tensors(node: ast.AST, renames: Mapping[str, str]) -> frozenset[str]:
    """The tensors ``node`` addresses through their pointers (``t.iterator``,
    or the pointer indexing strategy's ``tl.load(t + offset, ...)``).

    Those are the kernel's tensors as the memory-op codegen loads and stores
    them; a shared-memory view or register array an emitter builds itself is
    indexed by subscript.  A metadata query (``t.iterator.alignment``) is no
    access.
    """
    queried = {
        id(child.value)
        for child in ast.walk(node)
        if isinstance(child, ast.Attribute) and child.attr in _METADATA_ATTRS
    }
    tensors = {
        renames.get(child.value.id, child.value.id)
        for child in ast.walk(node)
        if isinstance(child, ast.Attribute)
        and child.attr == "iterator"
        and isinstance(child.value, ast.Name)
        and id(child) not in queried
    }
    for child in ast.walk(node):
        if (tensor := _pointer_strategy_tensor(child)) is not None:
            tensors.add(renames.get(tensor, tensor))
    return frozenset(tensors)


def _inexact_repeated_loop(
    loop: _Statement,
    statements: list[_Statement],
    scope: LaneScope,
    attached: list[_Statement],
    renames: Mapping[str, str],
    surrounding: Sequence[tuple[int, _Statement, bool]],
    ahead: Sequence[_Statement] | None = None,
) -> str | None:
    """Why repeating ``loop``, whose values change with ``scope``'s lane, once per lane is observable inside it.

    A loop of the body (a device loop, or a ``while`` loop) that reads the
    lane's values, or that a barrier or a call of unknown effects pins, runs
    whole in every iteration of the lane loop: the second lane's pass begins
    after the first pass ran every iteration of it.  A statement of its body
    whose values ignore the lane -- transitively, from the lane's coordinates
    through the setup, the body's definitions and the loop's own -- is
    repeated by every pass, and unlike a statement repeated on its own its
    repetitions are separated by every iteration of the loop.  A load of a
    tensor the loop stores to reads, in the second pass, what the first
    pass's iterations stored, those after it as much as those before it; a
    store to a tensor the loop loads, or stores per lane, lands after the
    first pass's accesses of it, which the program orders the other way
    round; and a load and a store of one tensor in one statement accumulate
    once per pass.  Two lane-invariant stores re-apply the same values in
    the same order.  Registers are the placement's business when
    the loop's accumulators are initialized within the pass; one
    carried in from outside the lane loop (an enclosing device loop's
    carry, read before the pass assigns it) is updated once per pass
    (``_carried_writes``).  What the pass assigns first is what it runs
    before the loop: the ``surrounding`` statements numbered below the
    loop, or ``ahead`` when the loop is no statement of that list (a loop
    inside a branch has its position among the branch's statements, and
    the loop list's statements have theirs).  A statement of unknown effects whose
    operands ignore the lane may read or write its tensors in every
    pass: it meets any other access of them in the loop.  Each pass
    also runs between the statements around the loop (``surrounding``: each
    with the loop's position in its numbering and whether it varies with the
    lane), and a lane-invariant statement of the body is checked against them
    like a lane-invariant statement at the loop's place
    (``_repetition_conflict``; a load of ``x[r, c0]`` in the loop re-reads,
    in the second pass, what the first pass's per-lane store after the loop
    wrote), on the tensors it addresses through their pointers
    (``_pointer_tensors``): an array an emitter builds and indexes itself (a
    warp-MMA accumulator fragment zeroed and read out around its K loop) is
    its scratch, filled again within each pass.  The per-lane accesses are
    the barrier pass's business, which pairs them through their address
    mappings (``add_thread_barriers``): the check here knows the names an
    access reads, not whether they change its element.
    """
    lane_var = scope.lane_var
    inside = [
        _analyze(index, node, renames)
        for index, node in enumerate(_simple_statements(loop.node))
    ]
    around = [
        _analyze(-1, node, renames)
        for statement in statements
        if statement is not loop
        for node in _simple_statements(statement.node)
    ]
    setup = [_analyze(-1, node, renames) for node in scope.setup]
    everything = [*around, *setup, *attached, *inside]
    seeds = [
        {lane_var} if statement.reads & scope.coordinates else set()
        for statement in everything
    ]
    dependences = _propagate_dependence(everything, seeds, scope.masks)
    varying = [lane_var in lanes for lanes in dependences[-len(inside) :]]
    # A variable the pass reads before assigning it is carried in from
    # outside the lane loop, where no pass initializes it again.
    prefix = (
        sorted(
            (other for _, other, _ in surrounding if 0 <= other.index < loop.index),
            key=operator.attrgetter("index"),
        )
        if ahead is None
        else list(ahead)
    )
    carried = _carried_writes(
        [*(other.node for other in prefix), *(statement.node for statement in inside)],
        renames,
    )[len(prefix) :]
    for statement, varies, updated in zip(inside, varying, carried, strict=True):
        if varies:
            continue
        if statement.pinned:
            # A call of unknown effects whose operands ignore the lane runs
            # again in every pass, between every iteration's accesses of its
            # tensors and the accesses around the loop: it may read what a
            # later iteration of the first pass stored, or store over it.
            for other_varies, shared in [
                *(
                    (other_varies, statement.tensors & other.tensors)
                    for other, other_varies in zip(inside, varying, strict=True)
                    if other is not statement
                ),
                *(
                    (
                        other_varies,
                        statement.tensors
                        & other.tensors
                        & _pointer_tensors(statement.node, renames),
                    )
                    for _, other, other_varies in surrounding
                ),
            ]:
                if not shared:
                    continue
                tensor = min(shared)
                return (
                    f"a call of unknown effects on {tensor} in a loop repeated "
                    f"whole once per {lane_var} meets "
                    f"a{' per-lane' if other_varies else 'nother'} access of it "
                    "across the passes"
                )
            continue
        if statement.atomic:
            return _repeated_atomic(statement, lane_var)
        if statement.tensors_read & statement.tensors_written:
            return (
                f"{ast.unparse(statement.node)} depends on its own result and "
                f"would repeat once per {lane_var}"
            )
        if updated := updated - statement.subscripted:
            return (
                f"{_repeated_carry(statement, updated, lane_var)} from a loop "
                "repeated whole"
            )
        for other, other_varies in zip(inside, varying, strict=True):
            if other is statement:
                continue
            for tensor in sorted(statement.tensors & other.tensors):
                writes = tensor in statement.tensors_written
                other_writes = other.pinned or tensor in other.tensors_written
                other_reads = other.pinned or tensor in other.tensors_read
                if not (writes or other_writes):
                    continue
                if writes and other_writes and not (other_reads or other_varies):
                    # Two lane-invariant stores, re-applied in program order.
                    continue
                other_access = (
                    "atomic on"
                    if other.atomic
                    else "store to"
                    if other_writes
                    else "load of"
                )
                return (
                    f"a lane-invariant {'store to' if writes else 'load of'} "
                    f"{tensor} in a loop repeated whole once per {lane_var} "
                    f"meets a{' per-lane' if other_varies else 'nother'} "
                    f"{other_access} it across the passes"
                )
        pointed = _pointer_tensors(statement.node, renames)
        for position, other, other_varies in surrounding:
            shared = statement.tensors & other.tensors & pointed
            if not shared:
                continue
            repeated = dataclasses.replace(statement, index=position, sites=())
            reason = _repetition_conflict(repeated, other, other_varies, shared)
            if reason is None:
                continue
            if (
                not statement.tensors_written
                and other.pinned
                and not other.atomic
                and not other.fence
                and scope.repeat_read_proof is not None
                and _repetition_conflict(
                    repeated,
                    dataclasses.replace(other, pinned=False),
                    other_varies,
                    shared,
                )
                is None
                and scope.repeat_read_proof(
                    other.node,
                    other.tensors_read,
                    other.tensors_written,
                    frozenset().union(
                        *(
                            _pointer_tensors(s.node, renames) | s.tensors_written
                            for s in (*everything, *(s for _, s, _ in surrounding))
                        )
                    ),
                )
            ):
                # Only the peer's memory summary was refined; its placement,
                # iteration count, register effects and barriers are unchanged.
                continue
            return f"{reason} once per {lane_var} from a loop repeated whole"
    return None


def _branch_items(
    node: ast.If, guards: frozenset[str] = frozenset()
) -> list[tuple[ast.AST, frozenset[str]]]:
    """The statements of ``node``'s sides in program order, nested branches flattened.

    Each comes with the conjuncts of the branches around it inside ``node``,
    ``guards`` included (``_guarded_statements``); a loop is one statement.
    """
    items: list[tuple[ast.AST, frozenset[str]]] = []
    for children, inside in (
        (node.body, guards | _conjuncts(node.test)),
        (node.orelse, guards),
    ):
        for child in children:
            if isinstance(child, ast.If):
                items.extend(_branch_items(child, inside))
            else:
                items.append((child, inside))
    return items


def _inexact_repeated_branch(
    branch: _Statement,
    executed: list[tuple[_Statement, bool]],
    statements: list[_Statement],
    scope: LaneScope,
    attached: list[_Statement],
    renames: Mapping[str, str],
    carried: frozenset[str],
) -> str | None:
    """Why repeating ``branch``, whose values change with ``scope``'s lane, once per lane is observable inside it.

    A branch is emitted whole inside the lane loop: its statements are not
    distributed, so every lane's pass runs each statement of its sides.  One
    whose values ignore the lane -- transitively, from the lane's
    coordinates through the setup and the definitions around and inside the
    branch -- is repeated once per lane between the per-lane statements of
    the passes, inside the branch as outside it, exactly like a
    lane-invariant statement of the loop's own list (``_inexact_nest``): a
    load of ``x[r, c0]`` before a per-lane store to ``x[r, c]`` re-reads, in
    the second lane's pass, the element the first pass stored.  The sides'
    statements (nested branches flattened, a device loop kept whole and
    checked as one, ``_inexact_repeated_loop``) are checked in program order
    against each other and, from the branch's position, against the loop's
    other statements.  Whether one changes with the lane is closed over the
    simple statements of such a loop all the same
    (``_propagate_lane_dependence``): a loop that adds up a value per element
    and a value per tile changes with the lane, the name it assigns per tile
    does not, and an update of a carried value by that name after the loop
    is the same in every lane.  A side some lanes skip only drops
    repetitions, and a statement guarded by the loop's first-lane predicate
    (an atomic ``_pin_repeated_atomics`` pinned) runs once.  ``carried`` names the
    variables the branch assigns that the lane's pass may have read before
    (``_carried_writes``): a statement of a side that assigns one without
    varying with the lane updates a loop-carried value once per lane.
    """
    lane_var = scope.lane_var
    items = _branch_items(cast("ast.If", branch.node))
    inside = [
        _analyze(position, node, renames)
        for position, (node, _guards) in enumerate(items)
    ]
    first_lane = (
        _conjuncts(cast("ast.expr", expr_from_string(scope.first_lane)))
        if scope.first_lane
        else None
    )
    around = [
        _analyze(-1, node, renames)
        for statement in statements
        if statement is not branch
        for node in _simple_statements(statement.node)
    ]
    setup = [_analyze(-1, node, renames) for node in scope.setup]
    everything = [*around, *setup, *attached, *inside]
    # A loop is one item of the branch and is checked as one.  Read as one
    # statement in the closure too, it would give every name it assigns the
    # lanes of everything it reads, and an update fed by its per-tile result
    # would count as per-lane work, which the rules below skip.
    changes = _propagate_lane_dependence(everything, scope, renames)
    changes = changes[-len(inside) :]
    varying = [
        statement.pinned or change
        for statement, change in zip(inside, changes, strict=True)
    ]
    for statement, varies, (_node, guards) in zip(inside, varying, items, strict=True):
        if varies:
            if isinstance(statement.node, (ast.For, ast.While)):
                context = [
                    *(other for other in statements if other is not branch),
                    *(other for other in inside if other is not statement),
                ]
                surrounding = [
                    *(
                        (statement.index, other, other_varies)
                        for other, other_varies in zip(inside, varying, strict=True)
                        if other is not statement
                    ),
                    *(
                        (branch.index, other, other_varies)
                        for other, other_varies in executed
                        if other is not branch
                    ),
                ]
                # Each pass runs the loop list's statements ahead of the
                # branch, then the branch's own ahead of the loop.  The two
                # lists are numbered apart, so the loop's position among the
                # branch's statements says nothing about the first.
                ahead = [
                    *sorted(
                        (
                            other
                            for other, _ in executed
                            if 0 <= other.index < branch.index
                        ),
                        key=operator.attrgetter("index"),
                    ),
                    *(other for other in inside if other.index < statement.index),
                ]
                reason = _inexact_repeated_loop(
                    statement, context, scope, attached, renames, surrounding, ahead
                )
                if reason is not None:
                    return reason
            continue
        if first_lane is not None and first_lane <= guards:
            # Issued at the loop's first lane only.
            continue
        if statement.atomic:
            return _repeated_atomic(statement, lane_var)
        if (statement.reads & statement.writes) - statement.subscripted or (
            statement.tensors_read & statement.tensors_written
        ):
            return (
                f"{ast.unparse(statement.node)} depends on its own result and "
                f"would repeat once per {lane_var} inside a branch"
            )
        if updated := (carried & statement.writes) - statement.subscripted:
            return f"{_repeated_carry(statement, updated, lane_var)} inside a branch"
        # Against the loop's other statements the branch's position orders it.
        at_branch = dataclasses.replace(statement, index=branch.index)
        pairs = [
            *(
                (statement, other, other_varies)
                for other, other_varies in zip(inside, varying, strict=True)
                if other is not statement
            ),
            *(
                (at_branch, other, other_varies)
                for other, other_varies in executed
                if other is not branch
            ),
        ]
        for repeated, other, other_varies in pairs:
            shared = repeated.tensors & other.tensors
            if not shared:
                continue
            reason = _repetition_conflict(repeated, other, other_varies, shared)
            if reason is not None:
                return f"{reason} once per {lane_var} inside a branch"
    return None


def _inexact_nest(
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
    *,
    full_nest: bool,
    renames: Mapping[str, str],
    deferred_atomics: bool = False,
) -> str | None:
    """Why the emitted lane loop nest computes something other than the program.

    Each loop repeats every statement it runs whose values do not depend on
    it (``dataflow_lanes``) once per iteration: a body statement placed inside
    it (every statement when the full nest is kept) that reads only the loop's
    mask or that the loop of a packet load it reads dragged in, an attached
    statement of an inner loop nested in the loop's instance that reads none
    of the loop's values.  A loop of the body (a device loop or a ``while``
    loop) whose values depend on the lane loop, that a barrier or a call
    of unknown effects inside it pins, or that iterates over a backend
    device-loop call (``_iterates_device_range``: it runs whole in every pass,
    its accumulators started again by the pass), still repeats the accesses
    inside it that do not, with every iteration of it between two
    repetitions and between the loop list's statements around it
    (``_inexact_repeated_loop``);
    so does a branch whose values depend on the lane loop, with its sides'
    statements (``_inexact_repeated_branch``).  Any other statement
    with unknown effects stays where the structure pins it and is not
    checked for repetition; it still orders the checked statements around
    it.  Run for the nest the caller emits: the original one, or the
    placement, in which a statement runs inside the loops of ``lanes`` and an
    inner loop's instance nests inside an outer loop's when a statement runs
    in both.  With ``deferred_atomics`` an atomic that is uniform along a
    loop is no finding of that loop: a later pass issues it at the loop's
    first lane (``_full_nest_inexactness``).  What else its statement does
    is checked like any statement's.  Nor, then, is a lane-invariant load
    that a per-lane atomic on its tensor precedes (``_loaded_behind_atomic``).
    """
    # That a repeated statement starts afresh in every pass is proven from
    # the statements; the effect of an inline asm the kernel declares impure
    # is not known, and its nest is judged as it always was, by every name a
    # statement reads before assigning it.
    deferred_updates: dict[ast.AST, set[str]] = {}
    opaque = any(_has_impure_inline_asm(s.node) for s in statements)
    for depth, scope in enumerate(scopes):
        lane_var = scope.lane_var
        inside = [s for s in statements if full_nest or lane_var in s.lanes]
        inner = {other.lane_var for other in scopes[depth + 1 :]}
        nested = inner if full_nest else _used_inner(inside, inner)
        executed = [
            (
                s,
                s.pinned
                or lane_var in s.dataflow_lanes
                or _iterates_device_range(s.node),
            )
            for s in inside
        ]
        executed.extend((s, True) for s in attached[lane_var])
        body = [s for s in inside if s.index >= 0]
        carried = dict(
            zip(
                (id(s) for s in body),
                _carried_writes([s.node for s in body], renames),
                strict=True,
            )
        )
        defined = dict(
            zip(
                (id(s) for s in body),
                _assigned_before([s.node for s in body], renames),
                strict=True,
            )
        )
        for other in scopes[depth + 1 :]:
            if other.lane_var in nested:
                executed.extend(
                    (s, s.pinned or lane_var in s.dataflow_lanes)
                    for s in attached[other.lane_var]
                )
        for statement, varies in executed:
            if varies:
                if statement.index >= 0 and isinstance(
                    statement.node, (ast.For, ast.While)
                ):
                    reason = _inexact_repeated_loop(
                        statement,
                        statements,
                        scope,
                        attached[lane_var],
                        renames,
                        [
                            (statement.index, other, other_varies)
                            for other, other_varies in executed
                            if other is not statement
                        ],
                    )
                    if reason is not None:
                        return reason
                elif statement.index >= 0 and isinstance(statement.node, ast.If):
                    reason = _inexact_repeated_branch(
                        statement,
                        executed,
                        statements,
                        scope,
                        attached[lane_var],
                        renames,
                        carried[id(statement)],
                    )
                    if reason is not None:
                        return reason
                continue
            if statement.atomic:
                if not (deferred_atomics and lane_var in statement.uniform_lanes):
                    return _repeated_atomic(statement, lane_var)
                if _only_issues_atomics(statement.node):
                    continue
            # A name the statement reads before assigning it holds an
            # earlier pass's value only when no earlier statement of this
            # pass assigned it: a loop that adds up into an accumulator
            # the pass has just initialized starts afresh in every lane.
            own = (
                (
                    statement.exposed_reads
                    if opaque
                    else _exposed_reads(
                        [statement.node],
                        defined.get(id(statement), frozenset()),
                        renames,
                        loop_bodies=True,
                    )
                )
                & statement.writes
            ) - statement.subscripted
            if own or (statement.tensors_read & statement.tensors_written):
                return (
                    f"{ast.unparse(statement.node)} depends on its own result and "
                    f"would repeat once per {lane_var}"
                )
            if updated := carried.get(id(statement), frozenset()) - (
                statement.subscripted
            ):
                return _repeated_carry(statement, updated, lane_var)
            for other, other_varies in executed:
                if other is statement:
                    continue
                shared = statement.tensors & other.tensors
                if deferred_atomics and other_varies:
                    deferred = _loaded_behind_atomic(statement, other, renames)
                    if deferred:
                        # The load needs all the updates, including those of
                        # the later lanes. Keep the nest for barrier placement
                        # and split it once the vector wrappers are in place.
                        deferred_updates.setdefault(other.node, set()).add(lane_var)
                        shared -= deferred
                if not shared:
                    continue
                reason = _repetition_conflict(statement, other, other_varies, shared)
                if reason is not None:
                    return f"{reason} once per {lane_var}"
    # Only an accepted nest needs these cuts. Failed attempts may
    # instead distribute the atomics and loads into different loops.
    for node, lanes in deferred_updates.items():
        setattr(node, ATOMIC_SWEEP_LANES, frozenset(lanes))
    return None


ATOMIC_SWEEP_LANES = "_helion_atomic_sweep_lanes"


def _loaded_behind_atomic(
    repeated: _Statement, other: _Statement, renames: Mapping[str, str]
) -> set[str]:
    """The tensors that ``repeated`` only loads and that ``other``, an
    atomic statement standing before it, writes through atomic calls only:
    a tensor an atomic call addresses (its pointer operand) and no other
    write of ``other`` touches.  A plain store beside the atomic keeps its
    conflict, whichever element of the tensor either addresses, and one
    whose tensor no name tells (``_writes_an_unnamed_tensor``) keeps every
    conflict.

    In a body behind placeholders, defer the load to the second pass of
    ``split_atomic_sweeps``. The barrier pass still places any required
    cross-thread wait between the atomic and the load.
    """
    if not other.atomic or _has_unseen_accesses(repeated):
        return set()
    if _relative_order(other, repeated) != "before":
        return set()
    if _writes_an_unnamed_tensor(other.node, skip=_is_atomic_call):
        # A plain store whose tensor no name tells may write any of them.
        return set()
    updated = {
        renames.get(tensor, tensor)
        for call in ast.walk(other.node)
        if isinstance(call, ast.Call) and _is_atomic_call(call)
        for tensor in _addressed_tensors(call.args[0])
    }
    _, otherwise = _tensor_accesses(other.node, skip=_is_atomic_call)
    updated -= {renames.get(tensor, tensor) for tensor in otherwise}
    return set(repeated.tensors_read & updated) - repeated.tensors_written


def _require_exact_nest(
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
    *,
    full_nest: bool,
    renames: Mapping[str, str],
    last_candidate: bool = False,
    deferred_atomics: bool = False,
) -> None:
    """Raise unless the nest is the tile program.  ``last_candidate`` says
    the other nest is none either: the full nest is checked after no
    placement was found, or the placement after the full nest failed
    (``unplaceable_nest_error``)."""
    reason = _inexact_nest(
        statements,
        scopes,
        attached,
        full_nest=full_nest,
        renames=renames,
        deferred_atomics=deferred_atomics,
    )
    if reason is not None:
        if last_candidate:
            raise unplaceable_nest_error(reason)
        raise inexact_nest_error(reason)


def _prepare(
    body: list[ast.AST],
    scopes: list[LaneScope],
    rename_groups: Mapping[str, str],
    reduces: frozenset[int] = frozenset(),
    *,
    unnamed_writes_every_tensor: bool = False,
) -> tuple[list[_Statement], list[LaneScope], dict[str, list[_Statement]]]:
    """The statements of ``body`` analyzed, and the scopes and their attached
    statements.  With ``unnamed_writes_every_tensor`` (a body that
    origin/main leaves whole: behind placeholders the distribution reads, a
    lane loop the lane split keeps whole, a root body whose lane loop a
    reverse scan reversed) a write whose tensor no name tells
    (``_writes_an_unnamed_tensor``: a store through a pointer of unknown
    origin) writes every tensor of the body."""

    def canonical(names: Iterable[str]) -> frozenset[str]:
        return frozenset(rename_groups.get(name, name) for name in names)

    unnamed_writes = (
        frozenset().union(*(_tensor_names(node) for node in body))
        if unnamed_writes_every_tensor
        else None
    )
    held = _held_pointer_tensors(body)

    scopes = [
        dataclasses.replace(
            scope,
            names=canonical(scope.names),
            coordinates=canonical(scope.coordinates),
            masks=canonical(scope.masks),
        )
        for scope in scopes
    ]
    statements = [
        _analyze(
            index,
            node,
            rename_groups,
            reduces=reduces,
            unnamed_writes=unnamed_writes,
            held=held,
        )
        for index, node in enumerate(body)
    ]
    attached = {
        scope.lane_var: [_analyze(-1, node, rename_groups) for node in scope.attached]
        for scope in scopes
    }
    defined = {name for statement in statements for name in statement.writes}
    for scope in scopes:
        defined |= scope.names
    for statement in statements:
        if statement.pinned:
            statement.touched = (statement.reads | statement.writes) & defined
    _propagate_dataflow_lanes(
        statements,
        scopes,
        {
            scope.lane_var: [
                *(_analyze(-1, node, rename_groups) for node in scope.setup),
                *attached[scope.lane_var],
            ]
            for scope in scopes
        },
        rename_groups,
    )
    return statements, scopes, attached


def _separate_guarded_gather_copies(
    body: list[ast.AST], scopes: list[LaneScope]
) -> None:
    """Give a leading gather copy its own guard if it can leave a lane loop.

    Placement treats an if as one statement. Keeping a copy with a
    per-column store would repeat the copy after each column's store.
    Keep the same conditions on the copy, including nested guards.
    Only pure setup can precede it, and its destination is private.
    """

    def gather_copy(stmt: ast.stmt) -> bool:
        return getattr(stmt, HELION_ROW_COPY_ATTR, None) == "gather"

    def take(side: list[ast.stmt]) -> tuple[list[ast.stmt], list[ast.stmt]]:
        for i, stmt in enumerate(side):
            if gather_copy(stmt):
                reads = ReadWrites.from_ast(stmt).reads
                if all(not scope.names.isdisjoint(reads) for scope in scopes):
                    break
                end = i + 1
                while end < len(side) and gather_copy(side[end]):
                    end += 1
                if end == len(side):
                    break
                copies: list[ast.stmt] = [deep_clone(copy) for copy in side[i:end]]
                rest = side[end:]
            elif isinstance(stmt, ast.If) and (pair := separate(stmt)):
                copies = [pair[0]]
                rest = [pair[1], *side[i + 1 :]]
            elif (
                _is_proven_relocatable_assignment(stmt, allow_load=False)
                and not _tensor_accesses(stmt)[0]
            ):
                continue
            else:
                break
            # The second guard still needs these names. Inline their
            # definitions in the copy to avoid rebinding a condition.
            for setup in reversed(side[:i]):
                name = assigned_name(setup)
                assert name is not None and isinstance(setup, ast.Assign)
                for copy in copies:
                    substitute_names(copy, {name: setup.value}, clone=deep_clone)
            return copies, [*side[:i], *rest]
        return [], side

    def separate(guard: ast.If) -> tuple[ast.If, ast.If] | None:
        if not getattr(guard, HELION_BLOCK_UNIFORM_ATTR, False) or not isinstance(
            guard.test, ast.Name
        ):
            return None
        first, then = take(guard.body)
        other, otherwise = take(guard.orelse)
        if not first and not other:
            return None

        def guarded(left: list[ast.stmt], right: list[ast.stmt]) -> ast.If:
            result = create(
                ast.If,
                test=deep_clone(guard.test),
                body=left or [ast.Pass()],
                orelse=right,
            )
            setattr(result, HELION_BLOCK_UNIFORM_ATTR, True)
            if call := getattr(guard, HELION_BARRIER_CONTROL_ATTR, None):
                setattr(result, HELION_BARRIER_CONTROL_ATTR, call)
            return result

        return guarded(first, other), guarded(then, otherwise)

    for i in reversed(range(len(body))):
        guard = body[i]
        if (
            isinstance(guard, ast.If)
            and getattr(guard, HELION_BLOCK_UNIFORM_ATTR, False)
            and any(map(gather_copy, iter_statements([guard])))
            and (pair := separate(guard))
        ):
            body[i : i + 1] = pair


def distribute_lane_loops(
    body: list[ast.AST],
    scopes: list[LaneScope],
    *,
    rename_groups: Mapping[str, str],
    keep_exact: bool = False,
    uniform_comparison: str | None = None,
    unnamed_writes_every_tensor: bool = False,
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] | None = None,
) -> list[ast.AST | LanePlacement] | None:
    """Place ``body`` statements inside only the lane loops they depend on.

    ``scopes`` lists the live lane loops from outermost to innermost with the
    names each defines; ``rename_groups`` maps every alias the device
    function will rename to its canonical name.  Returns the emission order
    of statements and ``LanePlacement`` loop instances, or ``None`` when every
    statement depends on every loop (the full nest is already right) or the
    transform cannot prove the redistribution safe and the full nest is
    exact.  Whichever nest is emitted is checked: it raises
    ``BackendUnsupported`` when a loop would repeat a memory access whose
    values ignore it around per-lane accesses of the same tensor, or an
    atomic sits in a loop its values ignore without being uniform along it
    (see the module docstring).  An atomic pinned to a loop's first lane
    replaces its statement in ``body``.

    With ``keep_exact`` the full nest stays whenever it is the tile program,
    and the body is placed only when it is not: for a nest built around the
    body before the body existed (a device loop's lane loops,
    ``check_lane_loop_nest``).

    A body holding a ``_helion_*`` placeholder is left to the pass expanding
    it, only its atomics pinned (``_pin_atomics_beside_compiler_markers``).
    The reduction of a device loop nested in the body and the comparison of
    an ``hl.rand`` draw are no such placeholders (``read_placeholders``):
    a body whose placeholders are all of these kinds is checked and placed
    with each of them read as the register computation of its operands,
    and keeps its full nest while that is the tile program, as with
    ``keep_exact`` (the generated code of such a body stays what it was);
    when neither nest is the tile program it is rejected like any other.
    ``uniform_comparison`` names the comparison's placeholder, or is None
    when the device function has none.  The caller gets it from the backend
    (``Backend.uniform_comparison_placeholder``): this module serves every
    backend with lane loops and reads no backend's state.

    With ``proven_disjoint_tensor_pairs`` a body with two tensors that are not
    among these pairs keeps its full nest, unchecked.  Accesses are ordered by
    the name of their tensor, so a statement could move past one that reaches the
    same memory by another name::

        for lane in cutlass.range_constexpr(8):
            (a.iterator + row * stride + lane).store(v)
            (b.iterator + row * stride).store(42.0)  # b = a.view_as(a)

    The second store reads no ``lane``.  Ahead of the loop, its element would end
    with ``v``.
    """
    if not body or not scopes:
        return None
    if proven_disjoint_tensor_pairs is not None and not _tensors_lie_apart(
        [*body, *(node for scope in scopes for node in scope.attached)],
        proven_disjoint_tensor_pairs,
    ):
        return None
    read = _placeholders_read(body, scopes, uniform_comparison)
    if read is None:
        return None
    reduces, placeholders = read
    keep_exact = keep_exact or placeholders
    unnamed_writes_every_tensor = unnamed_writes_every_tensor or placeholders
    if keep_exact and (
        _full_nest_inexactness(
            body,
            scopes,
            rename_groups,
            reduces,
            deferred_atomics=placeholders,
            unnamed_writes_every_tensor=unnamed_writes_every_tensor,
        )
        is None
    ):
        return None
    _separate_guarded_gather_copies(body, scopes)
    statements, scopes, attached = _prepare(
        body,
        scopes,
        rename_groups,
        reduces,
        unnamed_writes_every_tensor=unnamed_writes_every_tensor,
    )
    # A snapshot must leave the lanes that overwrite its row. Keep an
    # atomic's dependent read in its lanes for the sweep split even
    # when the full nest cannot stay together because of that copy.
    defer_atomics = placeholders and any(
        getattr(node, HELION_ROW_COPY_ATTR, False) for node in body
    )
    if defer_atomics:
        for update in statements:
            if not update.atomic:
                continue
            for read in statements[update.index + 1 :]:
                if update.tensors_written & read.tensors_read and _loaded_behind_atomic(
                    read, update, rename_groups
                ):
                    read.lanes.update(update.dataflow_lanes)
    placement = None
    if _propagate_lanes(statements, scopes, attached):
        _pin_repeated_atomics(
            body, statements, scopes, attached, rename_groups, full_nest=False
        )
        _attribute_sites(statements, scopes, attached)
        placement = _place(statements, list(scopes), attached)
    else:
        log.debug(
            "lane placement abandoned: a loop would have to nest inside a loop "
            "the original nest places inside it (%s)",
            [scope.lane_var for scope in scopes],
        )
    if placement is None:
        # The original nest is emitted.  A pin applied for the abandoned
        # placement stays (``pinned_lanes``); the loops it left are pinned or
        # rejected for the full nest.
        _pin_repeated_atomics(
            body, statements, scopes, attached, rename_groups, full_nest=True
        )
        _attribute_sites(statements, scopes, attached)
        _require_exact_nest(
            statements,
            scopes,
            attached,
            full_nest=True,
            renames=rename_groups,
            last_candidate=True,
        )
        return None
    # A placement is not exact by construction: an inner loop nested in an
    # outer one by ``requires`` runs its statements inside the outer loop
    # whether or not their values change with it.
    _require_exact_nest(
        statements,
        scopes,
        attached,
        full_nest=False,
        renames=rename_groups,
        last_candidate=keep_exact,
        deferred_atomics=defer_atomics,
    )
    every = {scope.lane_var for scope in scopes}
    if all(statement.lanes == every for statement in statements):
        # The placement is the original nest, which the caller emits as is.
        return None
    return placement


def _tensors_lie_apart(
    nodes: list[ast.AST],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    *,
    registers: frozenset[str] = frozenset(),
) -> bool:
    """Whether each access in ``nodes`` names its tensor, and every two tensors are
    proven to share no element.  Two views such as ``a`` and ``b = a.view(8, 4)`` are
    not: their subscripts do not tell whether they reach one element.  ``registers``
    names packets: ``packet[lane]`` reads no memory."""
    names = frozenset[str]().union(*map(_tensor_names, nodes)) - registers
    return all(
        _addressed_tensors(_address_base(address))
        for node in nodes
        for _, address in _plain_accesses(node)
    ) and all(
        frozenset(pair) in proven_disjoint_tensor_pairs
        for pair in itertools.combinations(names, 2)
    )


def _placeholders_read(
    body: list[ast.AST], scopes: list[LaneScope], uniform_comparison: str | None
) -> tuple[frozenset[int], bool] | None:
    """How the distribution reads the placeholders of ``body``: the calls it
    reads as register computations of their operands (``read_placeholders``)
    and whether ``body`` holds a placeholder at all, or None for a body with
    a placeholder it does not read, which is left to the pass expanding it.

    The atomics of a body with placeholders other than lane reductions are
    pinned first, as they have always been
    (``_pin_atomics_beside_compiler_markers``); ``body`` is updated in place.
    """
    markers = _structural_markers(body)
    if not markers:
        return frozenset(), False
    _pin_atomics_beside_compiler_markers(body, scopes, markers)
    read = read_placeholders(body, uniform_comparison)
    return None if read is None else (read, True)


def _full_nest_inexactness(
    body: list[ast.AST],
    scopes: list[LaneScope],
    rename_groups: Mapping[str, str],
    reduces: frozenset[int],
    *,
    deferred_atomics: bool,
    unnamed_writes_every_tensor: bool = False,
) -> str | None:
    """Why the full lane loop nest of ``body`` is not the tile program, or
    None; the calls of ``reduces`` are read as register computations of
    their operands (``read_placeholders``).

    A body without placeholders gets its atomics pinned: one that is uniform
    along a loop is issued at the loop's first lane (``body`` is updated in
    place).  With ``deferred_atomics``, for a body that holds placeholders,
    nothing is pinned.  Such a body used to keep its full nest unchecked,
    and an atomic of it that is uniform along a loop is issued at that
    loop's first lane, or rejected, by the lane split that lowers its
    reductions (``pin_atomics_left_in_lane_loops``), or has been pinned by
    the caller beside any other placeholder
    (``_pin_atomics_beside_compiler_markers``): that atomic's own repetition
    is not reported, everything else its statement does is
    (``_inexact_nest``).
    """
    statements, prepared, attached = _prepare(
        body,
        scopes,
        rename_groups,
        reduces,
        unnamed_writes_every_tensor=unnamed_writes_every_tensor or deferred_atomics,
    )
    _propagate_lanes(statements, prepared, attached)
    if not deferred_atomics:
        _pin_repeated_atomics(
            body, statements, prepared, attached, rename_groups, full_nest=True
        )
    _attribute_sites(statements, prepared, attached)
    return _inexact_nest(
        statements,
        prepared,
        attached,
        full_nest=True,
        renames=rename_groups,
        deferred_atomics=deferred_atomics,
    )


def place_kept_lane_loops(
    body: list[ast.AST],
    *,
    rename_groups: Mapping[str, str],
    masks: Collection[str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
) -> list[ast.AST]:
    """Place per-tile statements outside lane loops left whole by the split.

    A body that reduces over its own lanes is not checked when its nest is
    built: the lane split rebuilds that nest.  Where the split keeps the
    lane loop whole instead (``HELION_LANE_KEPT_ATTR``: each lane finalizes
    its share of the reduction and a carry across the lanes adds the shares
    up), its proof covers the readers of the reductions and nothing else,
    and the loop still repeats every other statement once per lane: a
    counter of the tiles beside the reduction advanced once per element.
    The kept loop is one lane loop around its body, with the reductions
    finalized, so it is checked and placed like any nest
    (``_inexact_nest``, ``_place``).  A lane's share changes with the lane
    whatever it is computed from (the same addend in every lane is still
    added once per lane), so the names holding the shares count as
    coordinates of the loop.

    A loop around reductions lowered in its children has no shares of its
    own. The new loops the split built to accumulate and consume the
    reduction are separate, even when they use the same lane variable.
    Movement across another argument's stores in an enclosing loop needs
    a proof that the two share no element
    (``proven_disjoint_tensor_pairs``). If one pass cannot
    preserve the order, try two (``_split_enclosing_loop``). With neither
    placement an enclosing loop keeps its original body, which can still
    repeat an access. A loop with shares retains its existing refusal.
    ``masks`` names the tile masks of the device function.
    """
    result: list[ast.AST] = []
    for node in body:
        for field in ("body", "orelse", "finalbody"):
            children = getattr(node, field, None)
            if isinstance(children, list) and all(
                isinstance(child, ast.stmt) for child in children
            ):
                setattr(
                    node,
                    field,
                    place_kept_lane_loops(
                        children,
                        rename_groups=rename_groups,
                        masks=masks,
                        proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
                    ),
                )
        shares = getattr(node, HELION_LANE_KEPT_ATTR, None)
        if shares is None:
            result.append(node)
            continue
        delattr(node, HELION_LANE_KEPT_ATTR)
        assert isinstance(node, ast.For) and isinstance(node.target, ast.Name)
        result.extend(
            _place_kept_lane_loop(
                node, shares, rename_groups, masks, proven_disjoint_tensor_pairs
            )
        )
    return result


def _order_enclosing_accesses(
    statements: list[_Statement],
    renames: Mapping[str, str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
) -> list[_Statement]:
    """Order each write against all accesses that could share an element with it.

    In particular, two overlapping arguments can have different fake storages
    under static shapes. Give each write every tensor it may reach, both for
    the repetition checks and for placement.

    In ``out[tile] = x[tile] + out[tile.begin]`` the barrier before the
    second load can pass the first when the tensors are disjoint. Only a
    still tagged barrier orders just the named tensors (see ``barriers._rely``).
    Keep it with a per-lane load, which a store to a previously untouched
    tensor can pass. Keep it pinned if a pointer's origin is unknown.
    """
    tensors = frozenset().union(*(s.tensors for s in statements))

    def aliases(roots: frozenset[str]) -> frozenset[str]:
        return frozenset(
            name
            for name in tensors
            if tensor_roots_may_alias(
                roots, frozenset({name}), proven_disjoint_tensor_pairs
            )
        )

    for statement in statements:
        if statement.tensors_written:
            statement.tensors_written = aliases(statement.tensors_written)
            statement.tensors |= statement.tensors_written

    # Only placement treats the tagged barrier as a memory access.
    ordered = [dataclasses.replace(s, lanes=set(s.lanes)) for s in statements]
    unknown = False
    for statement in ordered:
        if any(
            not _addressed_tensors(_address_base(address))
            for _, address in _plain_accesses(statement.node)
        ):
            statement.tensors = tensors
            unknown = True
        if statement.tensors:
            # A subscript can be memory even when every call is pure.
            # Keep it ordered against pinned operations too.
            statement.register_only = False
    accessed: frozenset[str] = frozenset()
    written: frozenset[str] = frozenset()
    for barrier, load in itertools.pairwise(ordered):
        accessed |= barrier.tensors
        written |= barrier.tensors_written
        flushed = getattr(barrier.node, HELION_RAW_BARRIER_TENSORS_ATTR, None)
        if unknown or not flushed or not load.tensors_read:
            continue
        roots = frozenset(renames.get(name, name) for name in flushed)
        if not roots & load.tensors_read:
            continue
        # The barrier can flush other pending writes too. Retain their
        # order against later accesses. A barrier moved with an invariant
        # load also stays on its side of every store.
        barrier.pinned = False
        barrier.lanes = set(load.lanes)
        barrier.tensors_written = aliases(roots) | written
        barrier.tensors = (
            (accessed | barrier.tensors_written) if load.lanes else tensors
        )
    return ordered


def _single_store(store: _Statement) -> bool:
    """One ordinary store, possibly masked."""
    calls = _memory_write_calls(store.node)
    return (
        bool(store.tensors_written)
        and not (store.atomic or store.pinned or store.tensors_read)
        and len(calls) == 1
        and _is_isolated_store_statement(store.node, calls[0])
    )


def _split_enclosing_loop(
    loop: ast.For,
    statements: list[_Statement],
    renames: Mapping[str, str],
    masks: frozenset[str],
    ordered: list[_Statement],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
    *,
    register_sweep: Callable[
        [list[_Statement], list[_Statement], list[ast.AST]], list[ast.AST] | None
    ]
    | None = None,
) -> list[ast.AST] | None:
    """Place stores and readbacks between two lane passes.

    A store to the first element can stand between two stores to the
    entire tile. In ``out[tile] = x[tile] + out[tile.begin]`` after storing
    a sum in the first element, x may overlap out. Complete the loads of
    x before the barrier, read back the sum once, then update out.
    For a register tile ``register_sweep`` checks and materializes each
    visit to the rows and columns, with the definitions that precede it.
    """
    from ..unroll_lane_loads import _MAX_UNROLLED_LANES
    from ..unroll_lane_loads import _MAX_UNROLLED_STATEMENTS
    from ..unroll_lane_loads import _has_extended_scalar_load
    from ..unroll_lane_loads import _trace_size
    from .split import _fresh_names

    assert isinstance(loop.target, ast.Name)
    lane = loop.target.id
    form = _ascending_lane_loop_form(loop)
    if (
        form is None
        or loop.orelse
        or getattr(loop, HELION_VEC_LANE_OF_ATTR, lane) != lane
        or getattr(loop, HELION_REDUCTION_VLOOP_ATTR, False)
    ):
        return None
    # Both passes must span all the packets of a tile. Analyze the lane
    # base and V-loop together for a wrapper without hoists or flushes.
    iterator, packets = form
    width = 1
    vector = None
    slot = lane
    last = loop.body[-1]
    if (
        isinstance(last, ast.For)
        and getattr(last, HELION_VEC_LANE_OF_ATTR, None) == lane
    ):
        vector_form = _ascending_lane_loop_form(last)
        if (
            vector_form is None
            or last.orelse
            or not isinstance(last.target, ast.Name)
            or len(loop.body) != 2
            or not statements[0].register_only
            or statements[0].tensors
            or not statements[0].lanes
        ):
            return None
        vector = last.target.id
        _, width = vector_form
        slot = f"{lane} * {width} + {vector}"
        coords = frozenset({lane, vector})
        statements, scopes, attached = _prepare(
            [loop.body[0], *last.body],
            [LaneScope(lane, coords, coordinates=coords, masks=masks)],
            renames,
            unnamed_writes_every_tensor=True,
        )
        _propagate_lanes(statements, scopes, attached)
        ordered = _order_enclosing_accesses(
            statements, renames, proven_disjoint_tensor_pairs
        )

    # Cut around the per-tile accesses before the final per-lane store.
    # Earlier per-lane stores and the barriers between them stay together.
    accesses = [s.index for s in statements if s.lanes and s.tensors]
    if len(accesses) < 2 or not _single_store(statements[-1]):
        return None
    start = accesses[0]
    previous = max(
        (i for i in accesses[:-1] if statements[i].tensors_written), default=start
    )
    between = [
        s.index
        for s in statements[previous + 1 : accesses[-1]]
        if (s.tensors and not s.lanes) or is_barrier(s.node)
    ]
    if not between:
        return None
    # A rolled loop's locals do not exist after it. Move invariant
    # assignments out of the first pass with the per-tile prefix, even
    # when they follow a lane's load and feed the middle store.
    fixed = [s for s in statements[: between[0]] if not s.lanes]
    setup = [s for s in statements[:start] if s.lanes]
    first = [s for s in statements[start : between[0]] if s.lanes]
    # A per-lane load can precede a readback in the source. Leave it in
    # the second pass only if it can cross that readback and its barrier.
    middle = [
        s
        for s in statements[between[0] : between[-1] + 1]
        if not s.lanes or is_barrier(s.node)
    ]
    middle_indices = {s.index for s in middle}
    second = [s for s in statements[between[0] :] if s.index not in middle_indices]
    if not second[-1].dataflow_lanes or not all(
        _is_proven_relocatable_assignment(s.node, allow_load=True) for s in second[:-1]
    ):
        return None
    if _single_store(first[-1]):
        if not all(
            is_barrier(s.node)
            or _is_proven_relocatable_assignment(s.node, allow_load=True)
            or (_single_store(s) and (not s.lanes or s.dataflow_lanes))
            for s in [*first, *middle]
        ):
            return None
    elif len(middle) == 2 and is_barrier(middle[0].node):
        if not (
            middle[1].tensors_read & second[-1].tensors_written
            and all(
                _is_proven_relocatable_assignment(s.node, allow_load=True)
                for s in [*first, middle[1]]
            )
        ):
            return None
    else:
        return None

    # Only pure index setup runs again. Every statement moved earlier
    # must be independent of those it passes. No carry may flow between
    # lanes, or redefinition invalidate a setup value or a saved input.
    def crosses_dependency(early: list[_Statement], late: list[_Statement]) -> bool:
        return any(
            s.index < t.index and _depends(ordered[s.index], ordered[t.index])
            for s in late
            for t in early
        )

    setup_names = frozenset().union(*(s.reads | s.writes for s in setup))
    if (
        any(not s.register_only or assigned_name(s.node) is None for s in setup)
        or any(
            s.index >= start
            and not _is_proven_relocatable_assignment(s.node, allow_load=True)
            for s in fixed
        )
        or crosses_dependency(fixed, [*setup, *first])
        or crosses_dependency(middle, second)
        or any(s.writes & setup_names for s in statements[start:])
        or any(s.writes & (t.reads | t.writes) for s in first for t in middle)
        or _exposed_reads(
            [s.node for s in statements], frozenset(), renames, loop_bodies=True
        )
        & frozenset().union(*(s.writes for s in statements))
    ):
        return None
    needed = _exposed_reads([s.node for s in second], frozenset(), renames)
    keep = [s for s in first if s.writes & needed]
    prefix = [s.node for s in fixed]
    if register_sweep is not None:
        # The read is shared by every row and column of a register tile.
        # Keep no lane values across these two-dimensional passes.
        if keep or len(middle) != 1 or not middle[0].tensors_read:
            return None
        read = middle[0].node
        before = register_sweep(setup, first, prefix)
        if before is None:
            return None
        after = register_sweep(setup, second, [*prefix, read])
        if after is None:
            return None
        return [
            *prefix,
            *before,
            statement_from_string("cute.arch.sync_threads()"),
            read,
            statement_from_string("cute.arch.sync_threads()"),
            *after,
        ]
    # A trace-time list names the exact SSA values of a load across the
    # barrier. Index the writes as well as the reads so an enclosing
    # placement sees the loop writing the list and keeps its initializer
    # with it. With nothing to save both loops can stay rolled.
    saves: list[tuple[str, str]] = []
    count = packets * width
    if keep:
        size = _trace_size(s.node for s in [*setup, *first, *setup, *second])
        if (
            count > _MAX_UNROLLED_LANES
            or size is None
            or count * (size + 2 * len(keep)) > _MAX_UNROLLED_STATEMENTS
            or _has_extended_scalar_load(loop)
        ):
            return None
        fresh = _fresh_names(loop, renames)
        for s in keep:
            name = assigned_name(s.node)
            if name is None:
                return None
            saves.append((name, fresh("lane_values")))

    def sweep(body: list[ast.AST]) -> ast.For:
        if vector is not None:
            assert isinstance(last, ast.For)
            vloop = deep_clone(last)
            vloop.body = cast("list[ast.stmt]", body[1:])
            body = [body[0], vloop]
        return _create_lane_loop(
            lane,
            packets,
            body,
            constexpr=bool(saves) or iterator == "cutlass.range_constexpr",
        )

    return [
        *prefix,
        *(statement_from_string(f"{buf} = [None] * {count}") for _, buf in saves),
        sweep(
            [
                *(s.node for s in setup),
                *(s.node for s in first),
                *(
                    statement_from_string(f"{buf}[{slot}] = {name}")
                    for name, buf in saves
                ),
            ]
        ),
        *(s.node for s in middle),
        sweep(
            [
                *(deep_clone(s.node) for s in setup),
                *(
                    statement_from_string(f"{name} = {buf}[{slot}]")
                    for name, buf in saves
                ),
                *(s.node for s in second),
            ]
        ),
    ]


def _place_kept_lane_loop(
    loop: ast.For,
    shares: frozenset[str],
    rename_groups: Mapping[str, str],
    masks: Collection[str],
    proven_disjoint_tensor_pairs: Collection[frozenset[str]],
) -> list[ast.AST]:
    assert isinstance(loop.target, ast.Name)
    lane_var = loop.target.id
    body = cast("list[ast.AST]", list(loop.body))
    names = frozenset({lane_var, *shares})
    scope = LaneScope(
        lane_var,
        names,
        coordinates=names,
        first_lane=_first_lane_test(loop),
        masks=frozenset(masks) & frozenset(ReadWrites.from_list(body).writes),
    )
    statements, scopes, attached = _prepare(
        body, [scope], rename_groups, unnamed_writes_every_tensor=True
    )
    propagation = statements
    if not shares and sum(isinstance(s.node, ast.For) for s in statements) > 1:
        # Two rolled reductions may each bind rindex and mask before
        # reading them. Only names read across statements or iterations
        # link their lane dependences. The copies share the sets of
        # lanes that propagation fills. Keep all writes for ordering.
        live = frozenset().union(
            *(
                _exposed_reads([s.node], frozenset(), rename_groups, loop_bodies=True)
                if isinstance(s.node, ast.For)
                else s.reads | s.writes
                for s in statements
            )
        )
        propagation = [
            dataclasses.replace(s, writes=s.writes & live) for s in statements
        ]
    _propagate_lanes(propagation, scopes, attached)
    _attribute_sites(statements, scopes, attached)
    ordered = (
        statements
        if shares
        else _order_enclosing_accesses(
            statements, rename_groups, proven_disjoint_tensor_pairs
        )
    )
    reason = _inexact_nest(
        statements, scopes, attached, full_nest=True, renames=rename_groups
    )
    if reason is None:
        return [loop]
    placement = _place(ordered, list(scopes), attached)
    placed = [
        dataclasses.replace(s, lanes=other.lanes)
        for s, other in zip(statements, ordered, strict=True)
    ]
    if (
        placement is None
        or all(lane_var in statement.lanes for statement in placed)
        or _inexact_nest(
            placed, scopes, attached, full_nest=False, renames=rename_groups
        )
        is not None
    ):
        if not shares:
            split = _split_enclosing_loop(
                loop,
                statements,
                rename_groups,
                scope.masks,
                ordered,
                proven_disjoint_tensor_pairs,
            )
            if split is not None:
                return split
            # KNOWN_GAPS.md, cute-enclosing-lane-loop-repeats-accesses.
            log.debug("kept enclosing lane loop unchanged: %s", reason)
            return [loop]
        raise unplaceable_nest_error(reason)
    log.debug("lane loop kept whole by the lane split redistributed: %s", reason)
    result: list[ast.AST] = []
    for item in placement:
        if isinstance(item, LanePlacement):
            loop.body = cast("list[ast.stmt]", item.items)
            result.append(loop)
        else:
            result.append(item)
    return result


def place_register_tile_accesses(
    body: list[ast.AST],
    slice_lanes: Collection[str],
    renames: Mapping[str, str],
    disjoint: Collection[frozenset[str]],
    axis_sizes: Mapping[int, int | None],
    *,
    waits: bool,
    grid: Mapping[int, int] | None = None,
) -> list[ast.AST]:
    """Place a slice wrapped around a single vector of rows.

    Where grid distribution leaves a register tile whole and the outer
    slice owns no reduction, a column store inside the row loop can still
    repeat for every column. Or, where no access repeats, a lane can store
    what a later one has to load: then load the whole tile before the first
    store. Only handle a top-level nest of constexpr loops without flushes,
    reached by the entire block. It may hold packets that it does not store
    to, beside the loop over the rows, where no access repeats.
    """
    result: list[ast.AST] = []
    for stmt in body:
        if (
            isinstance(stmt, ast.For)
            and getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None) in slice_lanes
            and _is_constexpr_lane_iter(stmt)
            and len(stmt.body) == 2
            and isinstance(stmt.body[1], ast.For)
            and not any(
                isinstance(n, (ast.Break, ast.Continue, ast.Return))
                for s in body
                for n in ast.walk(s)
            )
        ):
            placed = _place_register_tile(
                deep_clone(stmt),
                renames,
                disjoint,
                axis_sizes,
                result,
                waits=waits,
                grid=grid,
            )
            if placed is not None:
                result.extend(placed)
                continue
        result.append(stmt)
    return result


def _place_register_tile(
    columns: ast.For,
    renames: Mapping[str, str],
    disjoint: Collection[frozenset[str]],
    axis_sizes: Mapping[int, int | None],
    prefix: list[ast.AST],
    *,
    waits: bool,
    grid: Mapping[int, int] | None = None,
) -> list[ast.AST] | None:
    rows = columns.body[1]
    assert isinstance(rows, ast.For)
    form = _ascending_lane_loop_form(columns)
    if (
        form is None
        or form[1] == 1
        or _ascending_lane_loop_form(rows) != ("cutlass.range_constexpr", 1)
        or columns.orelse
        or rows.orelse
        or len(rows.body) < 2
        or not isinstance(columns.target, ast.Name)
        or not isinstance(rows.target, ast.Name)
    ):
        return None
    index = columns.body[0]
    base, *packets, vector = rows.body
    if (
        not isinstance(vector, ast.For)
        or not isinstance(vector.target, ast.Name)
        or vector.orelse
        or (vform := _ascending_lane_loop_form(vector)) is None
        or vform[0] != "cutlass.range_constexpr"
        or getattr(vector, HELION_VEC_LANE_OF_ATTR, None) != rows.target.id
        or not _is_proven_relocatable_assignment(index, allow_load=False)
        or not _is_proven_relocatable_assignment(base, allow_load=False)
        or (base_name := assigned_name(base)) is None
        or not all(
            _is_proven_relocatable_assignment(p, allow_load=True) for p in packets
        )
    ):
        return None

    # Check the proposed order on the scalar body. The column index and
    # the row base must be independent and neither can be carried.
    col, row = columns.target.id, vector.target.id
    c, v = frozenset({col}), frozenset({row})
    held = frozenset(filter(None, map(assigned_name, packets)))
    scopes = [
        LaneScope(
            row,
            v | held | {rows.target.id, base_name},
            coordinates=v,
            counts={row: vform[1]},
        ),
        LaneScope(col, c, coordinates=c, counts={col: form[1]}),
    ]
    flat: list[ast.AST] = [index, *vector.body]
    statements, scopes, attached = _prepare(flat, scopes, renames)
    written = frozenset().union(*(s.writes for s in statements))
    stored = frozenset().union(*(s.tensors_written for s in statements))
    row_base = _analyze(-1, base, renames)
    if (
        not statements[0].register_only
        or statements[0].dataflow_lanes != {col}
        or not row_base.register_only
        or (row_base.reads | row_base.writes) & (c | written)
        or row_base.reads & row_base.writes
        or _exposed_reads(flat, frozenset(), renames, loop_bodies=True) & written
    ):
        return None

    # The thread barrier proof compares accesses of one argument. Use
    # only direct accesses to disjoint arguments and no staging buffers.
    if (
        any(
            s.atomic or s.subscripted or (s.pinned and not is_barrier(s.node))
            for s in statements
        )
        or any(
            isinstance(n, ast.Call) and _is_list_append(n) for n in ast.walk(columns)
        )
        or not _tensors_lie_apart([columns], disjoint, registers=held)
    ):
        return None
    repeats = (
        _inexact_nest(statements, scopes, attached, full_nest=True, renames=renames)
        is not None
    )
    # The rows of a packet can be loaded again in a second pass, but no store may change
    # them, by any name of their tensor. (Around an access that a loop repeats the
    # passes have no such load.)
    if any(
        repeats or stored & {renames.get(name, name) for name in _tensor_names(p)}
        for p in packets
    ):
        return None
    if not _propagate_lanes(statements, scopes, attached):
        return None

    scalar_loads = _hinted_scalar_loads(columns)

    def ordered(
        placement: list[ast.AST | LanePlacement],
        checks: list[_Statement],
        order: list[LaneScope],
        ahead: list[ast.AST],
    ) -> bool:
        if (
            _inexact_nest(checks, order, attached, full_nest=False, renames=renames)
            is not None
        ):
            return False
        try:
            add_thread_barriers(
                placement,
                order,
                rename_groups=renames,
                axis_sizes=axis_sizes,
                definitions=[*prefix, base, *packets, *ahead],
                masks=frozenset(),
                scalar_loads=scalar_loads,
                waits=waits,
                grid=grid,
            )
        except exc.BackendUnsupported:
            # This is a candidate schedule. The incoming nest is still
            # available if its accesses cannot be ordered in this one.
            return False
        return True

    def materialize(items: list[ast.AST | LanePlacement]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for item in items:
            if not isinstance(item, LanePlacement):
                assert isinstance(item, ast.stmt)
                result.append(item)
            elif item.lane_var == row:
                tile = deep_clone(rows)
                inner = tile.body[-1]
                assert isinstance(inner, ast.For)
                inner.body = materialize(item.items)
                result.append(tile)
            else:
                outer = deep_clone(columns)
                outer.body = materialize(item.items)
                result.append(outer)
        return result

    def checked_sweep(body: list[ast.AST], ahead: list[ast.AST]) -> ast.For | None:
        # The column index precedes the vector of rows. Recheck each
        # sweep in that order. Depending on the row coordinate alone
        # does not prove that a load reads its own row (e.g. row ^ 1).
        checks, order, _ = _prepare(body, scopes[::-1], renames)
        checks[0].lanes.add(col)
        for check in checks[1:]:
            check.lanes.update((col, row))
        cells = LanePlacement(row, list(body[1:]))
        sweep: list[ast.AST | LanePlacement] = [LanePlacement(col, [body[0], cells])]
        if not ordered(sweep, checks, order, ahead):
            return None
        (loop,) = materialize(sweep)
        assert isinstance(loop, ast.For)
        return loop

    def register_sweep(
        setup: list[_Statement],
        step: list[_Statement],
        ahead: list[ast.AST],
        saved: int = 1,
    ) -> list[ast.AST] | None:
        from ..unroll_lane_loads import _MAX_UNROLLED_LANES
        from ..unroll_lane_loads import _MAX_UNROLLED_STATEMENTS
        from ..unroll_lane_loads import _has_extended_scalar_load
        from ..unroll_lane_loads import _trace_size
        from .split import _fresh_names

        def indices() -> list[ast.AST]:
            return [deep_clone(s.node) for s in setup]

        direct = checked_sweep([*indices(), *(s.node for s in step)], ahead)
        if direct is not None:
            return [direct]

        # A leading load can read a neighbour's element before the
        # store overwrites it. Save that input for the whole tile (with
        # ``saved`` more than one of them), then check both parts again
        # with the loads and the store separated.
        loads, rest = step[:saved], step[saved:]
        count = form[1] * vform[1]
        size = _trace_size(s.node for s in [*setup, *setup, *step])
        if (
            count > _MAX_UNROLLED_LANES
            or size is None
            or count * (size + 2 * saved) > _MAX_UNROLLED_STATEMENTS
            or not any(a.tensors_read & s.tensors_written for a in loads for s in rest)
            or _has_extended_scalar_load(columns)
        ):
            return None
        fresh_name = _fresh_names(columns, renames)
        slot = f"{col} * {vform[1]} + {row}"
        init: list[ast.AST] = []
        save: list[ast.AST] = []
        restore: list[ast.AST] = []
        for load in loads:
            name = assigned_name(load.node)
            if name is None or not _is_proven_relocatable_assignment(
                load.node, allow_load=True
            ):
                return None
            buf = fresh_name("tile_values")
            init.append(statement_from_string(f"{buf} = [None] * {count}"))
            save.append(statement_from_string(f"{buf}[{slot}] = {name}"))
            restore.append(statement_from_string(f"{name} = {buf}[{slot}]"))
        ahead = [*ahead, *init]
        reads = checked_sweep([*indices(), *(s.node for s in loads), *save], ahead)
        writes = checked_sweep([*indices(), *restore, *(s.node for s in rest)], ahead)
        if reads is None or writes is None:
            return None
        sync = statement_from_string("cute.arch.sync_threads()")
        return [*init, reads, sync, writes]

    if not repeats:
        # The nest runs each access as often as the program. A lane can still store
        # what a later one has to load, here the row that it trades places with::
        #
        #     out[row, :] = y[row, :] + out[row.index ^ 1, :]
        #
        # Then all lanes load it before the first one stores. One load of these rows
        # is enough if the others read what the same lane stores.
        first = min((s.index for s in statements if s.tensors_written), default=0)
        loads = [s for s in statements[:first] if s.tensors_read & stored]
        for saved in [*([load] for load in loads), *([loads] if loads[1:] else [])]:
            kept = {load.index for load in saved}
            setup: list[_Statement] = []
            rest: list[_Statement] = []
            # What each lane computes from a saved load, or from a value that it
            # computes behind them, stays behind them.
            behind = frozenset().union(*(load.writes for load in saved))
            for s in statements:
                if s.index in kept:
                    continue
                if (
                    s.index < max(kept)
                    and not s.reads & behind
                    and _is_proven_relocatable_assignment(
                        s.node, allow_load=not s.tensors_read & stored
                    )
                ):
                    setup.append(s)
                else:
                    rest.append(s)
                    behind |= s.writes
            if any(
                late.index < early.index and _depends(late, early)
                for early, late in itertools.combinations([*setup, *saved, *rest], 2)
            ):
                continue
            swept = register_sweep(setup, [*saved, *rest], [], len(saved))
            if swept is not None:
                # (One loop: the nest as it is keeps the order.)
                return swept if len(swept) > 1 else None
        return None

    uniform = [s for s in statements if s.tensors and not s.lanes]
    if len(uniform) == 1:
        (access,) = uniform
        # A read of one element for the entire tile can separate two visits
        # to all its elements. Retain the column / row order in both.
        if access.tensors_read and all(
            s.dataflow_lanes == {row, col} for s in statements if s.tensors and s.lanes
        ):
            split = _split_enclosing_loop(
                columns,
                statements,
                renames,
                frozenset(),
                statements,
                disjoint,
                register_sweep=register_sweep,
            )
            if split is not None:
                return split
        elif _single_store(access) and len(access.tensors_written) == 1:
            _sink_disjoint_store(statements, access)

    # A per-row store belongs beside the columns of that row.
    placement = _place(statements, scopes, attached)
    if placement is None or not ordered(placement, statements, scopes, []):
        return None
    return list(materialize(placement))


def _sink_disjoint_store(statements: list[_Statement], store: _Statement) -> None:
    """Place a per-tile store after independent work on other columns.

    In a register tile with disjoint arguments a store to out[t.begin, 1]
    can follow the row loop even across a later store to out[t, 0].
    """
    (tensor,) = store.tensors_written
    for other in statements[store.index + 1 :]:
        if _depends(store, other) and not (
            _single_store(other)
            and not (store.writes or other.writes)
            and tensor in store.regions
            and tensor in other.regions
            and _disjoint(store.regions[tensor], other.regions[tensor], shifts=None)
        ):
            return
    statements.append(statements.pop(store.index))
    for i, statement in enumerate(statements):
        statement.index = i


def check_full_nest(
    body: list[ast.AST],
    scopes: list[LaneScope],
    *,
    rename_groups: Mapping[str, str],
    uniform_comparison: str | None = None,
    unnamed_writes_every_tensor: bool = False,
) -> None:
    """Raise ``BackendUnsupported`` unless the full lane loop nest of ``body`` is exact.

    For a caller that falls back to that nest after a placement it cannot
    use; ``distribute_lane_loops`` performs the same check itself whenever it
    keeps the nest.  Pins the atomics of ``body`` like that function does,
    and reads the same placeholders (``uniform_comparison``).
    """
    reason = full_nest_inexactness(
        body,
        scopes,
        rename_groups=rename_groups,
        uniform_comparison=uniform_comparison,
        unnamed_writes_every_tensor=unnamed_writes_every_tensor,
    )
    if reason is not None:
        raise inexact_nest_error(reason)


def inexact_nest_error(reason: str) -> exc.BackendUnsupported:
    """The error for a lane loop nest that does not run the tile program."""
    return exc.BackendUnsupported(
        "cute", f"the lane loop nest is not the tile program: {reason}"
    )


def unplaceable_nest_error(reason: str) -> exc.BackendUnsupported:
    """``inexact_nest_error`` for a nest whose statements the distribution
    has also tried to place, each inside only the loops it depends on,
    without getting the tile program: the body has no lane nest."""
    return exc.BackendUnsupported(
        "cute",
        f"the lane loop nest is not the tile program: {reason} (the program "
        "runs each statement over the whole tile; a thread runs the loop's "
        "body once per element of its part of the tile, one after the other, "
        "and placing each statement inside only the loops it depends on "
        "does not give the tile program either)",
    )


def full_nest_inexactness(
    body: list[ast.AST],
    scopes: list[LaneScope],
    *,
    rename_groups: Mapping[str, str],
    uniform_comparison: str | None = None,
    unnamed_writes_every_tensor: bool = False,
) -> str | None:
    """Why the full lane loop nest of ``body`` is not the tile program, or None.

    ``check_full_nest`` without the raise.  Pins the atomics of ``body`` the
    same way.  None for a body holding a ``_helion_*`` placeholder, which
    the pass expanding it rebuilds, unless the distribution reads its
    placeholders (``_placeholders_read``, ``_full_nest_inexactness``).
    """
    if not body or not scopes:
        return None
    read = _placeholders_read(body, scopes, uniform_comparison)
    if read is None:
        return None
    reduces, placeholders = read
    return _full_nest_inexactness(
        body,
        scopes,
        rename_groups,
        reduces,
        deferred_atomics=placeholders,
        unnamed_writes_every_tensor=unnamed_writes_every_tensor,
    )


def definitions_precede_loop(
    placement: list[ast.AST | LanePlacement],
    lane_var: str,
    statements: list[ast.AST],
) -> bool:
    """Whether ``placement`` emits every statement before the loop of ``lane_var``.

    A packet load hoisted into that loop reads the statements' results, so
    they must be bound before the loop and outside it.  True when the loop is
    not materialized at all.
    """
    pending = {id(statement) for statement in statements}

    def walk(items: list[ast.AST | LanePlacement]) -> bool | None:
        for item in items:
            if isinstance(item, LanePlacement):
                if item.lane_var == lane_var:
                    return not pending
                verdict = walk(item.items)
                if verdict is not None:
                    return verdict
            else:
                pending.discard(id(item))
        return None

    verdict = walk(placement)
    return True if verdict is None else verdict


def statements_inside_loop(
    placement: list[ast.AST | LanePlacement], lane_var: str
) -> list[ast.AST]:
    """The statements ``placement`` emits inside the loop of ``lane_var``, in order.

    Statements of the loops nested in that instance are included: they run
    inside each of its iterations.  Empty when the loop is not materialized.
    """
    inside: list[ast.AST] = []

    def walk(items: list[ast.AST | LanePlacement], within: bool) -> None:
        for item in items:
            if isinstance(item, LanePlacement):
                walk(item.items, within or item.lane_var == lane_var)
            elif within:
                inside.append(item)

    walk(placement, False)
    return inside
