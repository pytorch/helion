"""Fold a vectorized lane loop's per-lane reductions across its lanes.

A device loop whose tile axis is wider than ``threads x V`` gives every
thread several packets per trip, walked by a synthetic lane loop
(``PerThreadNDTileStrategy``).  A reduction over that axis is lowered inside
the lane loop as a per-thread fold over the packet's ``V`` elements
(``hoist_warp_reduce``) followed by one cross-thread combine, so the lane
loop runs the combine, and everything downstream of it, once per lane::

    for lane in cutlass.range_constexpr(R):        # after unroll_lane_loads
        vec = _lane_unroll_loads_0[lane]
        acc = -inf
        for v in cutlass.range_constexpr(V):
            acc = fmax(acc, f(vec[v]))
        amax = reduce(acc, 'max', ...)              # one lane's 2048 elements
        m_new = max(m, amax); alpha = exp(m - m_new)
        ...second fold over vec, reduce(sum)...
        s = s * alpha + partial; m = m_new            # updated R times a trip

The tile program reduces the whole tile once per trip.  The two-pass lane
marker that gives scalar lane loops that structure declines vectorized ones
(``CuteBlockReductionEmitter.emit_device_lane_loop_marker``), so the per-lane
form above is what the strided reduce emits.  It computes the program only
when the consumers form an online fold (softmax's rescaled running sum);
``acc += sum(tile) ** 2`` squares per-lane partials.  It is also slow: a
16384-wide row at 128 threads x V16 x R2 runs 8 cross-thread rounds (two
block reductions each: shuffles, shared-memory round trips, barriers) where 4
suffice.

This pass rewrites each such loop (recorded at emission in
``cute_state.lane_fold_reduce_sites``, keyed by ``fold_site_key``) into one
trace-time lane loop per reduction, each lane keeping its own accumulator
for instruction-level parallelism, a balanced tree over the per-lane
partials, then ONE cross-thread combine; the statements between reductions
that read no lane value run once::

    parts = []
    for lane in cutlass.range_constexpr(R):
        vec = _lane_unroll_loads_0[lane]
        acc = -inf
        for v in cutlass.range_constexpr(V): ...
        parts.append(acc)
    acc = fmax(parts[0], parts[1])
    amax = reduce(acc, 'max', ...)                  # the whole tile
    m_new = ...; alpha = ...
    parts_1 = []
    for lane in cutlass.range_constexpr(R):
        vec = _lane_unroll_loads_0[lane]
        ...second fold...
        parts_1.append(acc_1)
    acc_1 = parts_1[0] + parts_1[1]
    s_part = reduce(acc_1, 'sum', ...)
    s = s * alpha + s_part; m = m_new

The loop must already be a trace-time loop (``unroll_lane_loads`` unrolls
the recorded loops completely, ``forced_full``).  A statement of the body is
lane-dependent when it reads the lane variable or a name a lane-dependent
statement wrote; the accumulator initializations a lane-dependent statement
overwrites before the next reduction count as lane-dependent too (they
re-initialize per lane).  Each reduction must reduce such a per-lane fold:
its accumulator initialized to the op's identity inside the lane body
(``_identity_init``) and read by that fold and the reduce only; a value
carried across the lanes (initialized before the loop) is rejected, as
folding its per-lane snapshots would count the early lanes several times.
Every lane-dependent statement must be a pure register computation, load or
register-cache store; one that no fold reads is dropped when dead and
otherwise re-run once per lane in a trailing lane loop (a two-pass kernel's
row cache for its second device loop), unless an invariant it reads is
redefined later in the body.  A reduction nested in control flow, a reduce
that is not a recorded site, a side effect in the lane body, or a reduction
that no fold knows (``_FOLD_OPS``) rejects the config
(``BackendUnsupported``) rather than keeping the per-lane form.

Stores behind the reductions.  One side effect has a place: a
lane-dependent statement behind the last reduction that stores lane values
to memory (``out[tile] = x`` behind the reductions over ``x``: an element's
``pointer.store``, a packet's ``_cute_store_*_vec``, bare or under branches
on lane values).  The tile program stores once per element after the tile's
reductions, so the statement runs in the trailing lane loop with the
statements that define what it reads, each name from the nearest statement
before it that binds the name whenever it runs: the folds of the reductions
bind the same lane temporaries and are not run again.  The list that
collects a packet store's lanes (``affine_vector_io``) is started in that
loop, once per lane.  The config is rejected where the loop would not
compute what the statement computes in place: a name it reads on some path
is bound under a condition, or per lane and once for all lanes, or
redefined behind it (compared through the final rename, which folds a
carried value's loop-output name into the name its readers use); a lane
value, or a name the loop reads or binds, has another spelling in the body
that the rename folds into it (which statements are per lane is decided on
the names as written); the list is not started empty for the store alone;
a name the loop binds is bound once for all lanes too, or a name it reads
is written at or behind its reader (a value carried across the lanes, whose
updates the folds have run); the lane variable is bound again in the lane
body; another lane value is kept for a reader
outside the loop; a tensor the kernel may store through, the loop's stores
among them, is not proven disjoint from every other tensor the device
function can reach (``lane_memory_order.MemoryFacts.stores_proven_apart``:
every tensor argument, whatever the kernel does with it; the trailing loop
reads a lane's values after the lanes before it stored and runs every
store of a lane ahead of the next lane's, where the program finishes one
store of a tile before it begins the next, and the barriers placed while
the nest was lowered order the accesses of one tensor name only, so the
next tile's packets may be loaded ahead of the stores); a lane-invariant
statement behind the store reads
memory or is a barrier (it would run ahead of the store); an assignment for
all lanes ahead of the store, a reduction's beside its own call too, calls
for an effect (an atomic's old value, a call that is not known: it runs once
where the body runs it once a lane);
or a read of the
lane body, a reduction's alone too, goes through a tensor the stores go
through or through an address that names no tensor argument
(``MemoryFacts.reads_a_stored_tensor``).  A store is rejected as before in
a lane body that holds a kind of statement the emitters do not write
(``lane_statements.emitted_forms_only``).
Stores
before the last reduction, atomics and subscript stores outside the register
caches are rejected as before.

Sites are recorded on every path that emits a cross-thread reduce inside a
vectorized lane loop: the grouped strided helpers and the direct single-warp
``cute.arch.warp_reduction_*`` (``CuteReductionEmitter.record_lane_fold_site``).

Online pair.  When the body holds exactly a ``max`` reduction followed by a
``sum`` reduction whose summands are ``exp(f(x) - m)`` with ``f(x)`` the very
value the max folded and ``m`` derived from the max's result (an online
softmax step), the two per-lane folds are fused into ONE pass over the
packets. Each lane sums against its own maximum, with zero in place of
-inf for the subtraction only. The cross-thread maximum determines the
original frame once. The rescale uses the true lane maximum, even for
-inf: this gives a zero factor for an empty lane under a finite frame
and NaN for an all--inf tile under a -inf frame. A +inf floor gives zero
for every finite lane. The frame must bound the maximum, so the rescale
cannot overflow. Other frames keep the two-fold form.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING

from ... import exc
from ..ast_extension import iter_statements
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_VEC_LANE_OF_ATTR
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import target_names
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import reparse_expr
from .analysis.online_pair import _strip_maximum_casts
from .lane_memory_order import MemoryFacts
from .lane_statements import emitted_forms_only
from .reduce_call import LANE_FOLD_REDUCES
from .reduce_call import direct_reduction_op
from .reduce_call import extremum_identity
from .reduce_call import is_extremum_carrier

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Mapping

# The grouped strided reduces (``LANE_FOLD_REDUCES``): the op is a string
# literal in ``args[1]``, the identity in ``args[2]``.
# The direct single-warp reduces (``CuteBackend.reduction_expr``, emitted
# when the CTA is one warp on the reduced axis): the op is in the name, or
# for the generic ``cute.arch.warp_reduction(x, op_fn, ...)`` in ``args[1]``.
_DIRECT_REDUCES = {
    "cute.arch.warp_reduction_sum": "sum",
    "cute.arch.warp_reduction_max": "max",
    "cute.arch.warp_reduction_min": "min",
}
_DIRECT_GENERIC = "cute.arch.warp_reduction"
# The ops that give a value back when every element holds it: such a
# reduction is the same over one copy a thread as over the block.
_IDEMPOTENT_OPS = frozenset({"max", "min", "any"})
_FOLD_OPS = frozenset({"sum", "max", "min", "prod", "any"})
# The identity literal of each op (``hoist_warp_reduce`` writes the
# per-lane accumulator's initialization as ``<dtype>(<literal>)``).
_IDENTITY_LITERALS = {
    "sum": frozenset({"0", "0.0"}),
    "max": frozenset({"float('-inf')"}),
    "min": frozenset({"float('inf')"}),
    "prod": frozenset({"1"}),
    "any": frozenset({"0"}),
}
_PARTS_PREFIX = "_fold_parts_"
_TREE_PREFIX = "_fold_tree_"
_BARRIER = "cute.arch.sync_threads"


def _reduce_helper(call: ast.Call) -> str | None:
    """The reduce helper or direct warp reduce ``call`` invokes, or None."""
    func = call.func
    if isinstance(func, ast.Name):
        return func.id if func.id in LANE_FOLD_REDUCES else None
    name = ast.unparse(func)
    if name in _DIRECT_REDUCES or name == _DIRECT_GENERIC:
        return name
    return None


def _canonical_identity(node: ast.expr) -> ast.expr:
    """``cutlass.Float32(cutlass.Float8E5M2(float('-inf')))`` ->
    ``cutlass.Float8E5M2(float('-inf'))``: the innermost dtype wrapper around
    the literal, which is the identity as its emitter wrote and recorded it.

    ``hoist_warp_reduce`` wraps a grouped helper's identity when it folds the
    input in another dtype than the identity's (fp32 for a narrower float);
    the key must survive that.  An identity it leaves alone is its own
    canonical form.
    """
    # ``_unwrap_casts`` returns another node exactly for a conversion.
    while (
        isinstance(node, ast.Call)
        and _unwrap_casts(node) is not node
        and _unwrap_casts(node.args[0]) is not node.args[0]
    ):
        node = node.args[0]
    return node


def fold_site_key(call: ast.Call | str) -> str:
    """A reduce call with its input replaced: the key of a fold site.

    ``hoist_warp_reduce`` rewrites the input of the call after it is
    emitted (the per-lane value becomes the ``_helion_vfold_acc_*``
    accumulator or its conversion, a grouped helper's identity is wrapped in
    the dtype the fold reduces in where that is another), so the key leaves
    the first argument out and keeps the identity's own dtype wrapper, the
    innermost one.
    """
    node = ast.parse(call if isinstance(call, str) else ast.unparse(call), mode="eval")
    expression = node.body
    if not isinstance(expression, ast.Call) or not expression.args:
        raise _reject(f"{ast.unparse(expression)} is not a reduce call")
    expression.args[0] = ast.Name(id="_", ctx=ast.Load())
    if _reduce_helper(expression) in LANE_FOLD_REDUCES and len(expression.args) >= 3:
        expression.args[2] = _canonical_identity(expression.args[2])
    return ast.unparse(ast.fix_missing_locations(expression))


def fold_site_identity(call: ast.Call | str) -> tuple[str, str]:
    """A fold site's key (``fold_site_key``) with the text of the value it
    reduces.  Two reduces of one shape share a key; the input tells them
    apart where nothing has rewritten it since the emission, as in a lane
    loop that ``hoist_warp_reduce`` leaves alone."""
    node = ast.parse(call if isinstance(call, str) else ast.unparse(call), mode="eval")
    expression = node.body
    if not isinstance(expression, ast.Call) or not expression.args:
        raise _reject(f"{ast.unparse(expression)} is not a reduce call")
    return fold_site_key(expression), ast.unparse(expression.args[0])


def _reduce_calls(node: ast.AST) -> list[ast.Call]:
    """Every cross-thread reduce call (grouped helper or direct) in ``node``."""
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and _reduce_helper(child) is not None
    ]


def _reduce_op(call: ast.Call) -> str | None:
    """The op of the reduce ``call`` as its emitter names it (``sum``,
    ``max``, ``min``, ``prod``, ``any``), or None for a combiner that is
    none of the emitted ones."""
    helper = _reduce_helper(call)
    if helper in _DIRECT_REDUCES:
        return _DIRECT_REDUCES[helper]
    op = call.args[1] if len(call.args) > 1 else None
    if helper in LANE_FOLD_REDUCES:
        value = op.value if isinstance(op, ast.Constant) else None
        return value if isinstance(value, str) else None
    return direct_reduction_op(op) if op is not None else None


def refuse_reductions_outside_their_lanes(
    body: list[ast.stmt], identities: Mapping[str, Collection[tuple[str, str]]]
) -> None:
    """Refuse a kernel in which a reduce recorded over a vectorized lane
    loop's block (``identities``: lane variable -> the
    ``fold_site_identity`` of each reduce emitted in its loop) stands
    outside that loop in ``body`` and is no maximum, minimum or ``any``.
    ``body`` is a kernel as the device-body passes receive it, before one
    of them rewrites a reduce's input, which tells two reduces of one shape
    apart.

    The lane-loop split moves a statement that reads no lane value out of
    the loop, a reduce like any other: ``torch.sum(torch.ones_like(v),
    dim=-1)``, or the sum of a row operand expanded over the tile, then
    stands at the tile's head and combines one value a thread, where the
    block has one for every element of the thread's packets.  The value is
    the same in every lane, so its maximum, its minimum and its ``any`` are
    what they are over the block (``_IDEMPOTENT_OPS``); a sum or a product
    is short by the thread's lanes, and no later pass folds a lane into a
    reduce that stands in no lane loop."""
    recorded = {identity for sites in identities.values() for identity in sites}

    def outside(node: ast.AST, lanes: frozenset[str]) -> ast.Call | None:
        if isinstance(node, ast.For):
            owner = getattr(node, HELION_VEC_LANE_OF_ATTR, None)
            lanes = lanes.union(
                (
                    name.id
                    for name in ast.walk(node.target)
                    if isinstance(name, ast.Name)
                ),
                () if owner is None else (owner,),
            )
        elif (
            isinstance(node, ast.Call)
            and node.args
            and _reduce_helper(node) is not None
            and _reduce_op(node) not in _IDEMPOTENT_OPS
            and (identity := fold_site_identity(node)) in recorded
            and not any(identity in identities.get(lane, ()) for lane in lanes)
        ):
            return node
        for child in ast.iter_child_nodes(node):
            if (found := outside(child, lanes)) is not None:
                return found
        return None

    for stmt in body:
        if (found := outside(stmt, frozenset())) is not None:
            raise exc.BackendUnsupported(
                "cute",
                "reduction over a vector lane loop's block left outside the "
                f"loop: {ast.unparse(found)} reduces a value that is the "
                "same in every lane once a thread, and is no maximum, "
                "minimum or any",
            )


def _site_operation(call: ast.Call) -> tuple[str, ast.expr | None]:
    """The reduction op of a reduce call and, for a grouped helper, its
    identity expression (None for the direct warp reduces)."""
    helper = _reduce_helper(call)
    assert helper is not None
    if helper in LANE_FOLD_REDUCES:
        if len(call.args) < 3:
            raise _reject("reduce call without an identity")
        op_node = call.args[1]
        if not isinstance(op_node, ast.Constant) or not isinstance(op_node.value, str):
            raise _reject(f"{ast.unparse(call)} has no literal reduction op")
        return op_node.value, call.args[2]
    if helper in _DIRECT_REDUCES:
        return _DIRECT_REDUCES[helper], None
    op = direct_reduction_op(call.args[1]) if len(call.args) > 1 else None
    if op is not None:
        return op, None
    raise _reject(f"{ast.unparse(call)} reduces with an op that has no lane fold")


def _identity_init(stmt: ast.stmt, accumulator: str) -> tuple[str, str] | None:
    """``accumulator = <dtype>(<literal>)`` -> (dtype, literal text), else None."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == accumulator
        and isinstance(stmt.value, ast.Call)
        and len(stmt.value.args) == 1
        and not stmt.value.keywords
        and ast.unparse(stmt.value.func).startswith("cutlass.")
    ):
        return None
    literal = stmt.value.args[0]
    if (
        isinstance(literal, ast.UnaryOp)
        and isinstance(literal.op, ast.USub)
        and isinstance(literal.operand, ast.Constant)
    ):
        # A negative number: the identity of an integer ``max``.
        literal = literal.operand
    if not (
        isinstance(literal, ast.Constant)
        or (
            isinstance(literal, ast.Call)
            and ast.unparse(literal.func) == "float"
            and len(literal.args) == 1
            and isinstance(literal.args[0], ast.Constant)
        )
    ):
        return None
    return ast.unparse(stmt.value.func), ast.unparse(stmt.value.args[0])


def _reduced_dtype(op: str, dtype: str, reduce_input: ast.expr) -> str:
    """The dtype the reduce of an accumulator of ``dtype`` combines in:
    ``dtype``, or the integer dtype ``reduce_input`` converts the accumulator
    to when ``dtype`` is that integer's extremum carrier
    (``reduce_call.is_extremum_carrier``: ``hoist_warp_reduce`` holds the
    maximum or minimum of an integer of at most 32 bits in a float)."""
    if op in ("max", "min") and isinstance(reduce_input, ast.Call):
        converted = ast.unparse(reduce_input.func)
        if is_extremum_carrier(dtype, converted):
            return converted
    return dtype


def _is_identity(op: str, dtype: str, literal: str) -> bool:
    """Whether ``literal`` is the identity a fold of ``op`` in ``dtype``
    starts from: an integer extremum starts from the dtype's lowest or
    highest value (``reduce_call.extremum_identity``, as ``hoist_warp_reduce``
    writes it), anything else from ``_IDENTITY_LITERALS``."""
    if op in ("max", "min"):
        identity = extremum_identity(dtype, op == "max")
        if identity is not None:
            return literal == identity
    return literal in _IDENTITY_LITERALS[op]


def _constexpr_extent(loop: ast.For) -> int | None:
    return loop_extent(loop, kinds=("constexpr",), minimum=None)


def _rolled_extent(loop: ast.For) -> int | None:
    """``for x in range(N)`` -> N; None for any other iterator."""
    return loop_extent(loop, kinds=("range",), minimum=None)


def _unwrap_casts(node: ast.expr) -> ast.expr:
    """``cutlass.Float32(x)`` -> ``x`` (repeatedly)."""
    while (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and ast.unparse(node.func).startswith("cutlass.")
    ):
        node = node.args[0]
    return node


def _literal_int(node: ast.expr) -> int | None:
    """``node``'s value where it is a literal ``int`` or its negation
    (``bool`` excluded)."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sign * node.value
    return None


def _ends_early(loop: ast.For | ast.While) -> bool:
    """Whether a ``break`` or ``continue`` of ``loop`` itself (not of a loop
    nested in it) may skip the rest of its body."""
    stack: list[ast.AST] = list(loop.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Break, ast.Continue)):
            return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            stack.extend(node.orelse)
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _runs_at_least_once(loop: ast.For) -> bool:
    """Whether ``loop`` runs its whole body at least once: a ``range`` or
    ``cutlass.range_constexpr`` of literal ints that is not empty (the
    V-loops, and loops of a constant extent), with no ``break`` or
    ``continue`` of its own."""
    call = loop.iter
    if (
        not isinstance(call, ast.Call)
        or call.keywords
        or not 1 <= len(call.args) <= 3
        or ast.unparse(call.func) not in _LOOP_ITERATORS
    ):
        return False
    bounds = [bound for arg in call.args if (bound := _literal_int(arg)) is not None]
    if len(bounds) != len(call.args):
        return False
    start, stop, step = (0, bounds[0], 1) if len(bounds) == 1 else (*bounds, 1)[:3]
    if step == 0:
        return False
    return len(range(start, stop, step)) >= 1 and not _ends_early(loop)


def _read_write_facts(node: ast.AST) -> tuple[set[str], set[str]]:
    """The names ``node`` reads and writes, as ``ReadWrites`` counts them (a
    subscript store reads and writes its base)."""
    rw = ReadWrites.from_ast(node)
    return set(rw.reads), set(rw.writes)


def _value_facts(node: ast.AST) -> tuple[set[str], set[str]]:
    """The names whose value ``node`` reads and the names it binds.  A
    subscript store reads its base's elements no more than it binds the
    base: it writes one element of a tensor (``_stored_bases``).  An
    augmented assignment reads its target (``x[i] += v`` reads the
    element)."""
    store_bases = {
        id(node.value)
        for node in ast.walk(node)
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, (ast.Store, ast.Del))
    }
    reads: set[str] = set()
    binds: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            if isinstance(child.ctx, ast.Store):
                binds.add(child.id)
            elif isinstance(child.ctx, ast.Load) and id(child) not in store_bases:
                reads.add(child.id)
        elif isinstance(child, ast.AugAssign):
            target = child.target
            base = target.value if isinstance(target, ast.Subscript) else target
            if isinstance(base, ast.Name):
                reads.add(base.id)
    return reads, binds


def _visit_definitions(
    statements: list[ast.stmt],
    defined: set[str],
    exposed: set[str],
    facts: Callable[[ast.AST], tuple[set[str], set[str]]] = _read_write_facts,
) -> None:
    """Walk ``statements`` in program order: add to ``exposed`` the names a
    statement reads that ``defined`` does not hold, and to ``defined`` the
    names assigned on every path (``facts`` gives a leaf's reads and
    writes).  Each block of an ``if`` starts from the names defined before
    the ``if``, so a name one block assigns does not hide the other block's
    read of its earlier value, and after the ``if`` a name counts as
    defined only where both blocks define it.  A ``for`` loop defines what
    its body defines only where it runs at least once
    (``_runs_at_least_once``); the body and ``else`` of any other loop
    define nothing after it (the body may run no time)."""
    for node in statements:
        if isinstance(node, ast.For):
            exposed.update(facts(node.iter)[0] - defined)
            runs = _runs_at_least_once(node)
            inner = defined if runs else set(defined)
            if isinstance(node.target, ast.Name):
                inner.add(node.target.id)
            _visit_definitions(node.body, inner, exposed, facts)
            _visit_definitions(
                node.orelse, inner if runs else set(defined), exposed, facts
            )
        elif isinstance(node, ast.If):
            exposed.update(facts(node.test)[0] - defined)
            body, orelse = set(defined), set(defined)
            _visit_definitions(node.body, body, exposed, facts)
            _visit_definitions(node.orelse, orelse, exposed, facts)
            defined |= body & orelse
        elif isinstance(node, ast.While):
            exposed.update(facts(node.test)[0] - defined)
            _visit_definitions(node.body, set(defined), exposed, facts)
            _visit_definitions(node.orelse, set(defined), exposed, facts)
        else:
            reads, writes = facts(node)
            exposed.update(reads - defined)
            defined.update(writes)


def _exposed_reads(stmt: ast.AST) -> set[str]:
    """Names ``stmt`` reads before defining them (its own loop targets and
    earlier assignments do not count; ``_visit_definitions`` gives the rules
    for blocks and loops)."""
    exposed: set[str] = set()
    _visit_definitions([stmt], set(), exposed)  # type: ignore[list-item]
    return exposed


def _plain_exposed_reads(stmt: ast.AST) -> set[str]:
    """The exposed reads this pass has always taken for a lane body without
    an ``if`` of its own (``_LaneFolder.fold_loop``): names ``stmt`` reads
    before an earlier part of it assigns them, where a loop's target and its
    body's assignments, and both blocks of an ``if`` in turn, count as
    assigned once visited (``_exposed_reads`` keeps what a block or a loop
    may not define)."""
    defined: set[str] = set()
    exposed: set[str] = set()

    def visit(statements: list[ast.stmt]) -> None:
        for node in statements:
            if isinstance(node, ast.For):
                exposed.update(set(ReadWrites.from_ast(node.iter).reads) - defined)
                if isinstance(node.target, ast.Name):
                    defined.add(node.target.id)
                visit(node.body)
                visit(node.orelse)
            elif isinstance(node, (ast.If, ast.While)):
                exposed.update(set(ReadWrites.from_ast(node.test).reads) - defined)
                visit(node.body)
                visit(node.orelse)
            else:
                rw = ReadWrites.from_ast(node)
                exposed.update(set(rw.reads) - defined)
                defined.update(rw.writes)

    visit([stmt])  # type: ignore[list-item]
    return exposed


def _definite_writes(statements: list[ast.stmt]) -> set[str]:
    """Names ``statements`` assign on every path through them
    (``_visit_definitions``)."""
    defined: set[str] = set()
    _visit_definitions(statements, defined, set())
    return defined


def _maybe_writes(statement: ast.stmt) -> set[str]:
    """Names ``statement`` assigns on some paths only: in one block of an
    ``if``, or in a loop that may not run its whole body
    (``_visit_definitions``)."""
    return _stored_names([statement]) - _definite_writes([statement])


def _loop_targets(statement: ast.stmt) -> set[str]:
    """Names the ``for`` loops in ``statement`` bind as targets, which
    ``ReadWrites`` leaves out of a statement's writes."""
    return {
        name.id
        for node in ast.walk(statement)
        if isinstance(node, ast.For)
        for name in ast.walk(node.target)
        if isinstance(name, ast.Name)
    }


def _stored_names(nodes: list[ast.stmt]) -> set[str]:
    """The names ``nodes`` assign anywhere (subscript stores excluded)."""
    return {
        node.id
        for statement in nodes
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _stored_bases(nodes: list[ast.stmt]) -> set[str]:
    """The names of the tensors ``nodes`` store an element of anywhere
    (``x[i] = v``, ``x[i] += v``)."""
    return {
        node.value.id
        for statement in nodes
        for node in ast.walk(statement)
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
    }


def _lane_carries(
    body: list[ast.stmt], dependent: list[bool], outside_reads: set[str]
) -> set[str]:
    """Names of the lane ``body`` whose value a lane may take from an earlier
    lane, which the fold's split lane loops (one per reduction) would not
    hand it.  ``body`` is a lane body ``_lane_body_problem`` accepts.

    A value a statement the fold keeps per lane (``dependent``) binds, or a
    tensor one stores an element of, read where the lane may not have
    assigned it yet: no earlier kept statement, nor the reading statement's
    own code before the read, binds it on every path (``_visit_definitions``
    in program order, both blocks of an ``if``).  Such a read takes the
    value an earlier lane left, or one from before the loop.  A store into
    an element binds nothing: a tensor the lane did not make holds the
    elements earlier lanes stored (``_value_facts``).  And a name the code
    after the lane loop reads that one block of an ``if`` binds and the
    other does not: the split loops need not leave the value the last lane
    did.  (No statement the fold leaves out of the lane loops touches a name
    a kept statement binds as ``fold_loop`` says, so it holds no such read
    either.)"""
    conditional: set[str] = set()
    for statement in body:
        if isinstance(statement, ast.If):
            # Straight-line blocks: a block binds every name it stores.
            conditional |= _stored_names(statement.body) ^ _stored_names(
                statement.orelse
            )
    kept_statements = [
        statement for statement, kept in zip(body, dependent, strict=True) if kept
    ]
    per_lane_writes = _stored_names(kept_statements) | _stored_bases(kept_statements)
    carried = conditional & outside_reads
    defined: set[str] = set()
    for statement, kept in zip(body, dependent, strict=True):
        exposed: set[str] = set()
        after = set(defined)
        _visit_definitions([statement], after, exposed, _value_facts)
        carried |= per_lane_writes & exposed
        if kept:
            defined = after
    return carried


# The statements a lane body's straight-line code may hold; each runs once
# per lane, or once per trip of a loop of literal extent (``For``, checked
# by ``_straight_line_problem``).
_STRAIGHT_LINE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Pass, ast.For)
_REFUSED_NAMES: dict[type[ast.AST], str] = {
    ast.If: "an if inside a loop or another if",
    ast.While: "a while loop",
    ast.Break: "a break",
    ast.Continue: "a continue",
    ast.Return: "a return",
    ast.Raise: "a raise",
    ast.Try: "a try",
    ast.With: "a with",
}


def _straight_line_problem(nodes: list[ast.stmt] | list[ast.expr]) -> str | None:
    """What in ``nodes`` may run other than once, or once per trip of a loop
    that runs every trip of a literal ``range`` or
    ``cutlass.range_constexpr`` of at least one trip (a V-loop, with a name
    target and no ``else``): a statement other than an assignment, an
    expression, ``pass`` or such a loop, or an assignment expression, a
    ``yield`` or an ``await``; None when nothing does."""
    for statement in nodes:
        for node in ast.walk(statement):
            if isinstance(node, ast.stmt) and not isinstance(node, _STRAIGHT_LINE):
                return _REFUSED_NAMES.get(
                    type(node), f"a {type(node).__name__.lower()} statement"
                )
            if isinstance(node, ast.NamedExpr):
                return "an assignment expression"
            if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom)):
                return "a yield or await"
            if isinstance(node, ast.For) and (
                node.orelse
                or not isinstance(node.target, ast.Name)
                or not _runs_at_least_once(node)
            ):
                return "a loop that may not run its whole range"
    return None


def _lane_body_problem(body: list[ast.stmt]) -> str | None:
    """What keeps the fold from analyzing the lane ``body``, or None: its
    statements are straight-line (``_straight_line_problem``), apart from
    ``if`` statements of the body itself whose test and blocks are.  The
    guarded packets of a lane are such an ``if``.  The fold's analysis then
    sees every statement run once per lane, or one block of an ``if``."""
    for statement in body:
        if isinstance(statement, ast.If):
            problem = (
                _straight_line_problem([statement.test])
                or _straight_line_problem(statement.body)
                or _straight_line_problem(statement.orelse)
            )
        else:
            problem = _straight_line_problem([statement])
        if problem is not None:
            return problem
    return None


def _reject(reason: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"cross-lane reduction fold: {reason}")


_PURE_CALLS = frozenset(
    {
        # Packed fp32 pair arithmetic (``factor_affine_reductions``), the
        # direct exp2 and the per-thread register fragment of the sibling
        # V-loop merge (``merge_sibling_v_loops``): register computations the
        # relocatable-call proof of ``tile_strategy`` does not list.
        "cute.arch.add_packed_f32x2",
        "cute.arch.sub_packed_f32x2",
        "cute.arch.mul_packed_f32x2",
        "cute.arch.fma_packed_f32x2",
        "cute.arch.exp2",
        "cute.arch.rcp_approx",
        "cute.make_rmem_tensor",
    }
)
_LOOP_ITERATORS = frozenset({"range", "cutlass.range_constexpr"})


def _element_index(index: ast.expr, int_names: frozenset[str] | None = None) -> bool:
    """An index that names one element: int literals and names joined by
    ``+``, ``-``, ``*``, ``//`` and ``%``, negated, or in an int cast; with
    ``int_names``, only those names (``_range_targets``)."""
    if isinstance(index, ast.Constant):
        return type(index.value) is int
    if isinstance(index, ast.Name):
        return int_names is None or index.id in int_names
    if isinstance(index, ast.UnaryOp):
        return isinstance(index.op, ast.USub) and _element_index(
            index.operand, int_names
        )
    if isinstance(index, ast.BinOp):
        return (
            isinstance(index.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
            and _element_index(index.left, int_names)
            and _element_index(index.right, int_names)
        )
    if isinstance(index, ast.Call):
        return (
            ast.unparse(index.func) in ("cutlass.Int32", "cutlass.Int64")
            and len(index.args) == 1
            and not index.keywords
            and _element_index(index.args[0], int_names)
        )
    return False


def _range_targets(statements: list[ast.stmt]) -> frozenset[str]:
    """Names that ``statements`` bind only as the targets of loops over a
    ``range`` or ``cutlass.range_constexpr`` call: they hold ints."""
    targets: set[str] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and ast.unparse(node.iter.func) in _LOOP_ITERATORS
            ):
                targets.add(node.target.id)
    range_targets = {
        id(node.target)
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter.func) in _LOOP_ITERATORS
    }
    bound_otherwise = {
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, (ast.Store, ast.Del))
        and id(node) not in range_targets
    }
    return frozenset(targets - bound_otherwise)


def _unlisted_caches(
    statements: list[ast.stmt], caches: frozenset[str]
) -> frozenset[str]:
    """The register caches in ``caches`` that ``statements`` use other than
    as codegen does: bound once, to ``cute.make_rmem_tensor(...)``, and
    otherwise only read or stored one element at a time (``cache[i]``, an
    ``_element_index`` of int literals and ``_range_targets``).  Another use
    (a second binding, a view such as ``cache[None]`` or ``cache[coord]``
    with another name, the bare name in a call or an assignment) may let
    another name hold the same registers."""
    int_names = _range_targets(statements)
    allocations: dict[str, int] = {}
    listed: set[int] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in caches
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "cute.make_rmem_tensor"
            ):
                allocations[node.targets[0].id] = (
                    allocations.get(node.targets[0].id, 0) + 1
                )
                listed.add(id(node.targets[0]))
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in caches
                and _element_index(node.slice, int_names)
            ):
                listed.add(id(node.value))
    unlisted = {name for name, count in allocations.items() if count != 1}
    unlisted.update(
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and node.id in caches and id(node) not in listed
    )
    return frozenset(unlisted)


def _register_caches(statements: list[ast.stmt]) -> frozenset[str]:
    """Names bound to ``cute.make_rmem_tensor(...)`` anywhere in ``statements``:
    the per-thread register caches a subscript store may fill."""
    return frozenset(
        node.targets[0].id
        for stmt in statements
        for node in ast.walk(stmt)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.make_rmem_tensor"
    )


def _pure_target(target: ast.expr, caches: frozenset[str]) -> bool:
    """A store target that touches registers only: a name, a tuple of names,
    or a subscript of a register cache."""
    if isinstance(target, ast.Name):
        return True
    if isinstance(target, (ast.Tuple, ast.List)):
        return all(_pure_target(elt, caches) for elt in target.elts)
    return (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id in caches
    )


def _exits_lane(node: ast.AST) -> bool:
    """Whether a ``break`` or ``continue`` in ``node`` leaves the lane loop
    that holds it (not only a loop nested in ``node``)."""
    if isinstance(node, (ast.Break, ast.Continue)):
        return True
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        return any(_exits_lane(child) for child in node.orelse)
    return any(_exits_lane(child) for child in ast.iter_child_nodes(node))


def _is_tensor_store(call: ast.Call) -> bool:
    """A generated store of register values to memory: an element's
    ``pointer.store(value)`` or a packet's ``_cute_store_*_vec(pointer,
    lanes)``."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr == "store"
    return (
        isinstance(func, ast.Name)
        and func.id.startswith("_cute_store_")
        and func.id.endswith("_vec")
    )


def _is_list_append(call: ast.Call) -> bool:
    """``name.append(value)``: a lane collected in a trace-time list."""
    func = call.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "append"
        and isinstance(func.value, ast.Name)
    )


def _stores_to_memory(stmt: ast.AST) -> bool:
    """Whether ``stmt`` holds a tensor store or collects a packet store's
    lanes (``_is_tensor_store``, ``_is_list_append``)."""
    return any(
        isinstance(node, ast.Call) and (_is_tensor_store(node) or _is_list_append(node))
        for node in ast.walk(stmt)
    )


# (of the statements the emitters write, ``lane_statements``: no ``while``
# and no ``with``)
_STORING_STATEMENTS = (ast.Assign, ast.For, ast.If, ast.Expr, ast.Pass)


def _appended_lists(stmt: ast.AST) -> set[str]:
    """Names of the trace-time lists ``stmt`` appends to
    (``name.append(value)``: the lanes of a packet store)."""
    return {
        node.func.value.id  # type: ignore[union-attr]
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call) and _is_list_append(node)
    }


def _empty_list_target(stmt: ast.stmt) -> str | None:
    """``name`` when ``stmt`` is ``name = []``."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.List)
        and not stmt.value.elts
    ):
        return stmt.targets[0].id
    return None


def _is_pure(
    stmt: ast.AST,
    caches: frozenset[str] = frozenset(),
    *,
    stores: bool = False,
    loads: bool = True,
    apart: ast.Call | None = None,
) -> bool:
    """Register arithmetic, casts, packet reads and (with ``loads``) loads
    only, stored to names or to the register caches in ``caches``.  With
    ``stores``, tensor stores of such values too (``_is_tensor_store``),
    bare or under branches on them, and the appends that collect a packet
    store's lanes in a trace-time list (``_appended_lists``).  ``apart`` is
    a call of ``stmt`` that is not asked (a reduction's own call; its
    arguments are)."""
    from ._ast_pass_utils import _is_proven_relocatable_call

    if stores:
        if not all(
            isinstance(node, _STORING_STATEMENTS)
            for node in ast.walk(stmt)
            if isinstance(node, ast.stmt)
        ):
            return False
    elif not isinstance(
        stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.If)
    ):
        return False
    iterators = {
        id(node.iter)
        for node in ast.walk(stmt)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter.func) in _LOOP_ITERATORS
        and node.orelse == []
    }
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            if node is apart:
                continue
            if id(node) in iterators or ast.unparse(node.func) in _PURE_CALLS:
                continue
            if stores and (_is_tensor_store(node) or _is_list_append(node)):
                continue
            if not _is_proven_relocatable_call(node, allow_load=loads):
                return False
        elif isinstance(node, ast.Assign):
            if not all(_pure_target(target, caches) for target in node.targets):
                return False
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)):
            if not _pure_target(node.target, caches):
                return False
        elif isinstance(
            node,
            (ast.Yield, ast.YieldFrom, ast.Await, ast.Delete, ast.Return, ast.Raise),
        ):
            return False
    # An ``if`` may hold an early exit of the lane loop, which the fold's split
    # lane loops cannot repeat per lane; one inside a loop nested in the
    # statement (a V-loop) ends only that loop, unless it sits in that loop's
    # ``else``.
    return not _exits_lane(stmt)


def _combine(op: str, dtype: str, a: str, b: str) -> str:
    if op == "sum":
        return f"({a}) + ({b})"
    if op == "max":
        if dtype == "cutlass.Float32":
            return f"cute.arch.fmax(({a}), ({b}), nan=True)"
        return f"cute.math.max(({a}), ({b}), propagate_nan=True)"
    if op == "min":
        if dtype == "cutlass.Float32":
            return f"cute.arch.fmin(({a}), ({b}), nan=True)"
        return f"cute.math.min(({a}), ({b}), propagate_nan=True)"
    if op == "prod":
        return f"({a}) * ({b})"
    if op == "any":
        return f"({a}) | ({b})"
    raise _reject(f"reduction {op!r} has no cross-lane combine")


_EXP_FUNCS = frozenset({"cute.math.exp2", "cute.math.exp", "cute.arch.exp2"})
_ELEMENT = "ELEM"


def _clone(stmt: ast.stmt) -> ast.stmt:
    return statement_from_string(ast.unparse(stmt))


class _Renamer(ast.NodeTransformer):
    def __init__(self, mapping: Mapping[str, str]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self.mapping:
            return ast.copy_location(
                ast.Name(id=self.mapping[node.id], ctx=ast.Load()), node
            )
        return node


def _renamed(stmt: ast.stmt, mapping: Mapping[str, str]) -> ast.stmt:
    """A copy of ``stmt`` with its reads (not its targets) renamed."""
    copy = _clone(stmt)
    _Renamer(mapping).visit(copy)
    return ast.fix_missing_locations(copy)


def _local_definitions(
    loop: ast.For, accumulator: str
) -> tuple[dict[str, ast.expr], dict[str, ast.expr]] | None:
    """The single definitions of V-loop locals and cache elements.

    Except for the accumulator, a local must be defined before its reads.
    A name with several definitions can refer to different values in
    the two loops even if both use the same spelling.
    """
    # The fingerprint substitutes a placeholder for the loop index, so
    # that index must keep its original value throughout the body.
    reads = target_names(loop.target)
    values: dict[str, ast.expr] = {}
    caches: dict[str, ast.expr] = {}
    for stmt in loop.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return None
        target = stmt.targets[0]
        reads.update(ReadWrites.from_ast(stmt.value).reads)
        if isinstance(target, ast.Name):
            if target.id == accumulator:
                continue
            if target.id in reads or target.id in values:
                return None
            values[target.id] = stmt.value
        elif (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and isinstance(target.slice, ast.Name)
            and isinstance(loop.target, ast.Name)
            and target.slice.id == loop.target.id
        ):
            if target.value.id in reads or target.value.id in caches:
                return None
            caches[target.value.id] = stmt.value
        elif not (
            isinstance(target, ast.Tuple) and accumulator in target_names(target)
        ):
            return None
    return values, caches


class _Fingerprint(ast.NodeTransformer):
    """The value of an expression as a function of the element: V-loop
    locals inlined, the element index replaced by a placeholder, register
    cache reads replaced by the fingerprint of what filled them (computed in
    the filling loop's own scope: the two V-loops reuse local names)."""

    def __init__(
        self,
        loop_var: str,
        locals_: Mapping[str, ast.expr],
        caches: Mapping[str, str],
        active: frozenset[str] = frozenset(),
    ) -> None:
        self.loop_var = loop_var
        self.locals = locals_
        self.caches = caches
        self.active = active

    def _inline(self, expression: ast.expr, name: str) -> ast.AST:
        nested = _Fingerprint(
            self.loop_var, self.locals, self.caches, self.active | {name}
        )
        return nested.visit(reparse_expr(expression))

    def visit_Name(self, node: ast.Name) -> ast.AST:
        # A bare index also stands for the position, even if it shadows
        # a scalar the other reduction reads under the same name.
        if node.id == self.loop_var:
            return ast.Name(id=_ELEMENT, ctx=ast.Load())
        if node.id in self.locals and node.id not in self.active:
            return self._inline(self.locals[node.id], node.id)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.slice, ast.Name) and node.slice.id == self.loop_var:
            value = node.value
            if isinstance(value, ast.Name) and value.id in self.caches:
                # A cache fill can be a compound expression. Substitute
                # its tree so the parent operation keeps its precedence.
                return ast.parse(self.caches[value.id], mode="eval").body
            return ast.Subscript(
                value=self.visit(value),
                slice=ast.Name(id=_ELEMENT, ctx=ast.Load()),
                ctx=ast.Load(),
            )
        return self.generic_visit(node)


def _fingerprint(
    expression: ast.expr,
    loop_var: str,
    locals_: Mapping[str, ast.expr],
    caches: Mapping[str, str],
) -> str:
    """Outer fp32 casts do not count: the V-fold wraps its input in one
    (``_rewrite_cast_wrapper``) that the exponential's minuend lacks."""
    tree = _Fingerprint(loop_var, locals_, caches).visit(reparse_expr(expression))
    assert isinstance(tree, ast.expr)
    return ast.unparse(ast.fix_missing_locations(_strip_float_casts(tree)))


def _cache_fingerprints(
    loop: ast.For, locals_: Mapping[str, ast.expr], fills: Mapping[str, ast.expr]
) -> dict[str, str]:
    """Each register cache the V-loop fills, as the fingerprint of its
    element expression in that loop's scope."""
    assert isinstance(loop.target, ast.Name)
    return {
        name: _fingerprint(fill, loop.target.id, locals_, {})
        for name, fill in fills.items()
    }


def _strip_float_casts(node: ast.expr) -> ast.expr:
    while (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and ast.unparse(node.func) == "cutlass.Float32"
    ):
        node = node.args[0]
    return node


def _max_fold_input(loop: ast.For, accumulator: str) -> ast.expr | None:
    """``acc = cute.arch.fmax(acc, X, nan=True)`` in the V-loop -> ``X``."""
    for stmt in loop.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == accumulator
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func) in ("cute.arch.fmax", "cute.math.max")
            and len(stmt.value.args) == 2
            and isinstance(stmt.value.args[0], ast.Name)
            and stmt.value.args[0].id == accumulator
        ):
            return stmt.value.args[1]
    return None


def _sum_fold_terms(loop: ast.For, accumulator: str) -> list[ast.expr] | None:
    """The summands of the V-loop's accumulations: ``t = t + T`` or the
    packed ``lo, hi = cute.arch.add_packed_f32x2((lo, hi), (T_lo, T_hi))``."""
    terms: list[ast.expr] = []
    for stmt in loop.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target, value = stmt.targets[0], stmt.value
        if (
            isinstance(target, ast.Name)
            and target.id == accumulator
            and isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Add)
            and isinstance(_strip_float_casts(value.left), ast.Name)
            and _strip_float_casts(value.left).id == target.id  # type: ignore[union-attr]
        ):
            terms.append(value.right)
        elif (
            isinstance(target, ast.Tuple)
            and isinstance(value, ast.Call)
            and ast.unparse(value.func) == "cute.arch.add_packed_f32x2"
            and len(value.args) == 2
            and isinstance(value.args[0], ast.Tuple)
            and isinstance(value.args[1], ast.Tuple)
        ):
            names = [ast.unparse(_strip_float_casts(e)) for e in value.args[0].elts]
            if names != [ast.unparse(t) for t in target.elts]:
                return None
            terms.extend(value.args[1].elts)
    return terms or None


@dataclasses.dataclass(frozen=True)
class _ExpTerm:
    """``exp(f - frame)`` in one of the lowered spellings."""

    func: str  # the exponential call
    keywords: str  # its keyword text (``, fastmath=True`` or empty)
    scale: str  # C for exp2((x - frame) * C), empty for exp or exp2 of the difference
    frame: str
    minuend: ast.expr

    def factor(self, lane_frame: str, global_frame: str) -> str:
        """``exp(frame_l - frame)``: brings a lane's sum to the global frame."""
        if self.scale:
            argument = f"(({lane_frame}) - ({global_frame})) * {self.scale}"
        else:
            argument = f"({lane_frame}) - ({global_frame})"
        return f"{self.func}({argument}{self.keywords})"


def _exp_term(node: ast.expr, locals_: Mapping[str, ast.expr]) -> _ExpTerm | None:
    def resolve(expression: ast.expr) -> ast.expr:
        """Strip casts and follow V-loop-local names to their definitions
        (``v_6 = v_1 - v_2`` is bound before the exponential reads it)."""
        seen: set[str] = set()
        expression = _strip_float_casts(expression)
        while (
            isinstance(expression, ast.Name)
            and expression.id in locals_
            and expression.id not in seen
        ):
            seen.add(expression.id)
            expression = _strip_float_casts(locals_[expression.id])
        return expression

    call = resolve(node)
    if not (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) in _EXP_FUNCS
        and len(call.args) == 1
    ):
        return None
    func = ast.unparse(call.func)
    keywords = "".join(f", {ast.unparse(keyword)}" for keyword in call.keywords)
    argument = resolve(call.args[0])
    if (
        isinstance(argument, ast.BinOp)
        and isinstance(argument.op, ast.Mult)
        and isinstance(argument.right, ast.Constant)
        and type(argument.right.value) is float
        and argument.right.value == math.log2(math.e)
        and func != "cute.math.exp"
    ):
        inner = resolve(argument.left)
        if (
            isinstance(inner, ast.BinOp)
            and isinstance(inner.op, ast.Sub)
            and isinstance(inner.right, ast.Name)
        ):
            return _ExpTerm(
                func,
                keywords,
                ast.unparse(argument.right),
                inner.right.id,
                inner.left,
            )
        return None
    if (
        isinstance(argument, ast.BinOp)
        and isinstance(argument.op, ast.Sub)
        and isinstance(argument.right, ast.Name)
    ):
        return _ExpTerm(func, keywords, "", argument.right.id, argument.left)
    return None


@dataclasses.dataclass
class _PairPlan:
    term: _ExpTerm
    independent: list[int]  # other invariants between the sites the sum fold needs


def _header_reads(stmt: ast.stmt) -> set[str]:
    """Names a compound statement's own header reads (loop iterator, branch
    test, context items)."""
    if isinstance(stmt, ast.For):
        return set(ReadWrites.from_ast(stmt.iter).reads)
    if isinstance(stmt, (ast.If, ast.While)):
        return set(ReadWrites.from_ast(stmt.test).reads)
    if isinstance(stmt, ast.With):
        return {
            name
            for item in stmt.items
            for name in ReadWrites.from_ast(item.context_expr).reads
        }
    return set()


class _LaneFolder:
    def __init__(
        self,
        sites_by_lane: Mapping[str, frozenset[str]],
        new_var: Callable[[str], str],
        caches: frozenset[str],
        rename_groups: Mapping[str, str],
        memory: MemoryFacts,
        unlisted: frozenset[str] = frozenset(),
    ) -> None:
        self.sites_by_lane = sites_by_lane
        self.new_var = new_var
        self.rename_groups = rename_groups
        self.memory = memory
        # Names bound to ``cute.make_rmem_tensor`` anywhere in the kernel:
        # the per-thread register caches a lane body may fill (a two-pass
        # kernel's row cache for its second device loop is allocated outside
        # the lane body).
        self.caches = caches
        # Those of them the kernel uses other than codegen does
        # (``_unlisted_caches``).
        self.unlisted = unlisted

    def canonical(self, name: str) -> str:
        """The name the final rename gives ``name``."""
        return self.rename_groups.get(name, name)

    def visit_block(
        self, statements: list[ast.stmt], outer_reads: frozenset[str] = frozenset()
    ) -> list[ast.stmt]:
        """``outer_reads``: the exposed reads of every statement of the
        enclosing blocks other than the ancestors of this block (a lane
        value written here can be observed by any of them, after the
        enclosing loops or through their back edges)."""
        exposed: list[set[str]] | None = None

        def outside_reads(position: int) -> frozenset[str]:
            nonlocal exposed
            if exposed is None:
                exposed = [_exposed_reads(stmt) for stmt in statements]
            return outer_reads.union(
                *(
                    exposed[other]
                    for other in range(len(statements))
                    if other != position
                )
            )

        result: list[ast.stmt] = []
        for position, stmt in enumerate(statements):
            if isinstance(stmt, (ast.For, ast.If, ast.While, ast.With)):
                inner_reads = outside_reads(position) | _header_reads(stmt)
                stmt.body = self.visit_block(stmt.body, inner_reads)  # type: ignore[assignment]
                if not isinstance(stmt, ast.With):
                    stmt.orelse = self.visit_block(stmt.orelse, inner_reads)  # type: ignore[assignment]
            if folds_lane_loop(stmt, self.sites_by_lane):
                assert isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name)
                result.extend(
                    self.fold_loop(
                        stmt,
                        self.sites_by_lane[stmt.target.id],
                        set(outside_reads(position)),
                    )
                )
                continue
            result.append(stmt)
        return result

    def fold_loop(
        self, loop: ast.For, keys: frozenset[str], outside_reads: set[str]
    ) -> list[ast.stmt]:
        lane = loop.target.id  # type: ignore[union-attr]
        extent = _constexpr_extent(loop)
        if extent is None:
            raise _reject(f"lane loop {lane} is not unrolled at trace time")
        lanes = extent
        body = list(loop.body)
        sites: dict[int, ast.Call] = {}
        for index, stmt in enumerate(body):
            calls = _reduce_calls(stmt)
            if not calls:
                continue
            if (
                len(calls) != 1
                or not isinstance(stmt, ast.Assign)
                or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name)
            ):
                # Also a reduce the V-fold left per element inside the
                # ``range_constexpr(V)`` loop (an integer reduction).
                raise _reject(
                    f"reduction in {lane} is not a plain assignment of the lane body"
                )
            if fold_site_key(calls[0]) not in keys:
                # A reduce emitted by a path that did not record its site,
                # or whose call a later pass rewrote: the per-lane form would
                # be kept silently.
                raise _reject(
                    f"{ast.unparse(calls[0])} in {lane} is not a recorded fold site"
                )
            sites[index] = calls[0]
        if not sites:
            return [loop]
        # A lane body with an ``if`` of its own (a lane's guarded packets)
        # takes the analysis written for that form: the forms
        # ``_lane_body_problem`` allows, the fixpoint and the carries
        # ``_lane_carries`` refuses below.  Every other lane body takes the
        # analysis this pass had before that form, which folds what it folded
        # then, less five forms it folded wrong (``refuse_plain_carries``).
        # An ``if`` behind the last reduction that stores to memory is no
        # such form: a packet store's guard over its element loop, which
        # runs in the trailing lane loop under the checks of the stores
        # behind the reductions (below).  Those checks read the names the
        # lane body binds, so they are of a body that holds nothing but
        # what the emitters write (``lane_statements.emitted_forms_only``):
        # in any other body a store is the effect of a lane it was before
        # the trailing loop took stores, which rejects the config.
        last_site = max(sites)
        storing = emitted_forms_only(body)
        guarded = any(
            isinstance(stmt, ast.If)
            and not (storing and index > last_site and _stores_to_memory(stmt))
            for index, stmt in enumerate(body)
        )
        if guarded:
            problem = _lane_body_problem(body)
            if problem is not None:
                raise _reject(
                    f"{lane} holds {problem}; the fold analyzes straight-line "
                    "lane bodies and their top-level ifs of straight-line blocks"
                )
            unlisted = sorted(
                {
                    node.id
                    for stmt in body
                    for node in ast.walk(stmt)
                    if isinstance(node, ast.Name) and node.id in self.unlisted
                }
            )
            if unlisted:
                raise _reject(
                    f"{lane} uses the register cache {unlisted[0]}, which the "
                    "kernel binds again or uses other than one element at a "
                    "time: another name may hold its registers"
                )

        # Lane dependence, in program order.  A statement's reads are its
        # exposed reads: a V-loop defines and reads its own temporaries, and
        # two V-loops of one body reuse those names.
        rw = [ReadWrites.from_ast(stmt) for stmt in body]
        if guarded:
            # What a statement writes, its loops' targets included: a loop's
            # target keeps its last value after the loop.
            writes = [
                set(facts.writes) | _loop_targets(stmt)
                for facts, stmt in zip(rw, body, strict=True)
            ]
            reads = [_exposed_reads(stmt) for stmt in body]
        else:
            writes = [set(facts.writes) for facts in rw]
            reads = [_plain_exposed_reads(stmt) for stmt in body]
        # The refusals below take a statement's reads from ``_exposed_reads``
        # in every lane body: a read in one block of an ``if`` that the other
        # block's assignment hides from ``_plain_exposed_reads`` is still a
        # read.  (They only refuse, so this changes no fold made right.)
        check_reads = reads if guarded else [_exposed_reads(stmt) for stmt in body]
        lane_dependent: set[str] = {lane}
        dependent = [False] * len(body)
        for index in range(len(body)):
            if index in sites:
                continue
            if reads[index] & lane_dependent:
                dependent[index] = True
                lane_dependent |= writes[index]
        # An accumulator initialization a lane-dependent statement overwrites
        # before the next reduction re-initializes per lane.
        next_site = len(body)
        for index in range(len(body) - 1, -1, -1):
            if index in sites:
                next_site = index
                continue
            if dependent[index]:
                continue
            if writes[index] and any(
                dependent[later] and writes[index] & writes[later]
                for later in range(index + 1, next_site)
            ):
                dependent[index] = True
                lane_dependent |= writes[index]
        # A statement the fold does not keep per lane runs once, out of the
        # lane loops.  One that reads (before assigning it) a name a statement
        # kept per lane writes, or writes such a name that a later statement
        # or the code after the lane loop reads, would take or leave another
        # value there than in the lane body's order: keep it per lane too,
        # until no statement left out touches such a name.
        read_later: list[set[str]] = [set() for _ in body]
        reads_after = set(outside_reads)
        for index in range(len(body) - 1, -1, -1):
            read_later[index] = set(reads_after)
            reads_after |= reads[index]
        changed = guarded
        while changed:
            changed = False
            kept_writes = {
                name
                for index in range(len(body))
                if dependent[index]
                for name in writes[index]
            }
            for index in range(len(body)):
                if index in sites or dependent[index]:
                    continue
                touched = reads[index] | (writes[index] & read_later[index])
                if touched & kept_writes:
                    dependent[index] = True
                    lane_dependent |= writes[index]
                    changed = True

        def refuse_reads_ahead(members: list[int], ahead: list[int]) -> None:
            # A statement the fold leaves out of the lane loops and emits ahead
            # of the lane loop that holds ``members``: one that assigns a name a
            # member before it reads would hand that member its new value on
            # every lane, where the lane body's order gives the earlier one.
            for member in members:
                for other in ahead:
                    late = (
                        writes[other] & check_reads[member] if other > member else set()
                    )
                    if late:
                        raise _reject(
                            f"{ast.unparse(body[member]).splitlines()[0]} depends on "
                            f"{lane} and reads {min(late)} before "
                            f"{ast.unparse(body[other]).splitlines()[0]}, which the "
                            "fold runs once, ahead of that read"
                        )

        def backward_slice(end: int, needs: set[str]) -> list[int]:
            chosen: list[int] = []
            for index in range(end - 1, -1, -1):
                if dependent[index] and writes[index] & needs:
                    chosen.append(index)
                    needs |= reads[index]
            chosen.reverse()
            return chosen

        # Per-site accumulator, op and dtype.  The accumulator must be a
        # per-lane fold: initialized to the op's identity inside the lane
        # body (its backward slice holds exactly one such initialization),
        # read by that slice and the reduce only.  A value carried across
        # the lanes (initialized before the loop, updated per lane) already
        # accumulates across them; folding its per-lane snapshots would
        # count every lane but the last several times.
        accumulators: dict[int, str] = {}
        operations: dict[int, tuple[str, str]] = {}
        slices: dict[int, list[int]] = {}
        for index, call in sites.items():
            op, identity = _site_operation(call)
            if op not in _FOLD_OPS:
                raise _reject(f"reduction {op!r} has no cross-lane combine")
            source = _unwrap_casts(call.args[0])
            if not isinstance(source, ast.Name) or source.id not in lane_dependent:
                raise _reject(f"reduction in {lane} does not reduce a per-lane fold")
            accumulator = source.id
            other_reads = reads[index] - {accumulator}
            if other_reads & lane_dependent:
                raise _reject(
                    f"reduction in {lane} reads a lane value besides its input"
                )
            member = backward_slice(index, {accumulator})
            inits = [
                init
                for position in member
                if (init := _identity_init(body[position], accumulator)) is not None
            ]
            if len(inits) != 1:
                raise _reject(
                    f"the accumulator {accumulator} of the reduction in {lane} is "
                    "not initialized to the identity once per lane"
                )
            dtype, literal = inits[0]
            # An accumulator held in a carrier starts from the identity of
            # the dtype it is converted to for the reduce.
            reduced = _reduced_dtype(op, dtype, call.args[0])
            if not _is_identity(op, reduced, literal):
                raise _reject(
                    f"{accumulator} starts from {literal}, not the identity of {op!r}"
                )
            if identity is not None and (
                not isinstance(identity, ast.Call)
                or ast.unparse(identity.func) != reduced
            ):
                raise _reject(
                    f"the identity of the reduction in {lane} is not a {reduced}"
                )
            if (
                any(
                    accumulator in reads[position]
                    for position in range(len(body))
                    if position != index and position not in member
                )
                or accumulator in outside_reads
            ):
                raise _reject(
                    f"{accumulator} is read outside the fold of its reduction in {lane}"
                )
            accumulators[index] = accumulator
            operations[index] = (op, dtype)
            slices[index] = member

        ordered_sites = sorted(sites)
        pair = (
            _online_pair_plan(
                body,
                ordered_sites,
                accumulators,
                operations,
                dependent,
                check_reads,
                rw,
                slices,
                outside_reads,
            )
            if len(ordered_sites) == 2
            else None
        )
        # What a lane value no reduction folds needs, recomputed per lane in a
        # trailing lane loop (below).
        all_reads: set[str] = set(outside_reads)
        for index in range(len(body)):
            all_reads |= reads[index]
        in_slices = {index for member in slices.values() for index in member}
        tail: set[int] = set()
        for index in range(len(body)):
            if (
                dependent[index]
                and index not in in_slices
                and writes[index] & all_reads
            ):
                tail.update(backward_slice(index + 1, set(writes[index])))
        # The lane loops the fold emits, in order: one per reduction (one for
        # the online pair), then the trailing one.
        lane_loops = (
            [sorted(set(slices[ordered_sites[0]]) | set(slices[ordered_sites[1]]))]
            if pair is not None
            else [slices[site] for site in ordered_sites]
        ) + [sorted(tail)]

        def line(index: int) -> str:
            return ast.unparse(body[index]).splitlines()[0]

        def assigned_by(index: int) -> set[str]:
            # The names a statement binds and the tensors it stores into.
            return _stored_names([body[index]]) | _stored_bases([body[index]])

        def refuse_plain_carries() -> None:
            # The five forms the analysis of a plain lane body folded wrong;
            # each takes or leaves another value than the lane body's order.
            first_loop: dict[int, int] = {}
            for position, members in enumerate(lane_loops):
                for member in members:
                    first_loop.setdefault(member, position)
            kept = [index for index in range(len(body)) if dependent[index]]
            for index in range(len(body)):
                if index in sites or dependent[index]:
                    continue
                for earlier in kept:
                    if earlier > index:
                        break
                    # A statement run once, ahead of the lane loop where an
                    # earlier per-lane statement assigns a name it reads (an
                    # initialization promoted per lane, a loop's target): it
                    # reads the value from before that statement on every
                    # lane.
                    late = check_reads[index] & (
                        writes[earlier] | _loop_targets(body[earlier])
                    )
                    if late and (
                        earlier in tail
                        or any(
                            earlier in slices[site]
                            for site in ordered_sites
                            if site > index
                        )
                    ):
                        raise _reject(
                            f"{line(index)} runs once, ahead of the lane loop in "
                            f"which {line(earlier)} assigns {min(late)}, and reads it"
                        )
                    # A statement run once that reassigns a name an earlier
                    # per-lane statement assigns, which a later per-lane
                    # statement reads: the lane loop of that read repeats the
                    # per-lane assignment after it.
                    for name in writes[index] & writes[earlier]:
                        for reader in kept:
                            if (
                                reader <= index
                                or reader not in first_loop
                                or name not in check_reads[reader]
                            ):
                                continue
                            if any(
                                name in _definite_writes([body[between]])
                                for between in kept
                                if index < between < reader
                            ):
                                continue
                            raise _reject(
                                f"{line(index)} runs once and reassigns {name} "
                                f"between {line(earlier)}, which assigns it per "
                                f"lane, and {line(reader)}, which reads it"
                            )
            # A name a per-lane statement assigns on some paths only (in one
            # block of an ``if``, in a loop that may not run), read in a lane
            # loop after one that ran a statement assigning it, before that
            # loop assigns it on every path: the loop's first lane reads the
            # value the earlier loop's last lane left.
            for position, members in enumerate(lane_loops):
                defined: set[str] = set()
                for reader in members:
                    for name in sorted(check_reads[reader] - defined):
                        maybe = [
                            writer
                            for writer in members
                            if writer < reader and name in _maybe_writes(body[writer])
                        ]
                        earlier_loop = any(
                            name in writes[writer]
                            for earlier_members in lane_loops[:position]
                            for writer in earlier_members
                        )
                        if maybe and earlier_loop:
                            raise _reject(
                                f"{line(reader)} reads {name}, which "
                                f"{line(maybe[0])} assigns on some paths only, in a "
                                "lane loop after one that assigned it"
                            )
                    defined |= _definite_writes([body[reader]])

            # A per-lane read of a name that only later per-lane statements of
            # the body assign, none before it: each lane reads the value the
            # previous lane left, which the fold hands it only where the last
            # of those statements runs in the reader's lane loop and no earlier
            # lane loop ran one.
            for position, members in enumerate(lane_loops):
                earlier_members = [
                    writer for previous in lane_loops[:position] for writer in previous
                ]
                for reader in members:
                    values = _value_facts(body[reader])[0]
                    for name in sorted(check_reads[reader] & values):
                        writers = [
                            index
                            for index in kept
                            if name in _stored_names([body[index]])
                        ]
                        if not writers or min(writers) < reader:
                            continue
                        if max(writers) not in members or any(
                            name in _stored_names([body[writer]])
                            for writer in earlier_members
                        ):
                            raise _reject(
                                f"{line(reader)} reads {name}, which only "
                                f"{line(max(writers))} after it assigns per lane: "
                                "each lane reads the value the previous lane left"
                            )

        if guarded:
            # A name a lane may take from an earlier lane (``_lane_carries``).
            carried = _lane_carries(body, dependent, outside_reads)
            if carried:
                raise _reject(
                    f"{lane} may read an earlier lane's value of "
                    f"{', '.join(sorted(carried))}: a read before every per-lane "
                    "assignment of it, or of an assignment on some paths only"
                )
        else:
            refuse_plain_carries()

        # Every lane-dependent statement is pure and feeds a reduction, but
        # for those behind the last reduction that store lane values to
        # tensors (``out[tile] = x`` behind the reductions over ``x``): the
        # tile program stores once per element after the tile's reductions,
        # so they run in the trailing lane loop.  A lane body with an ``if``
        # of its own has none: its analysis (the fixpoint, ``_lane_carries``)
        # is of register work alone and the checks of these stores are of a
        # plain lane body, so a store behind its reductions is refused below
        # as any other effect of a lane, and so is one in a body that holds
        # more than the emitters write (``storing``).
        caches = self.caches
        trailing_stores = (
            set()
            if guarded or not storing
            else {
                index
                for index in range(last_site + 1, len(body))
                if dependent[index]
                and _is_pure(body[index], caches, stores=True)
                and _stores_to_memory(body[index])
            }
        )
        # The trailing lane loop takes the stores apart from the reductions
        # and runs them, and what they read, lane by lane: only where
        # every tensor the kernel may store through is proven disjoint
        # from every other tensor the device function can reach
        # (``MemoryFacts.proven_apart``).
        for index in sorted(trailing_stores):
            if not self.memory.stores_proven_apart([body[index]]):
                raise _reject(
                    f"{ast.unparse(body[index]).splitlines()[0]} depends on "
                    f"{lane} and stores in a kernel with a stored tensor that "
                    "is not proven disjoint from every other tensor"
                )
        # With such a store, an assignment for all lanes ahead of it runs
        # once where the body runs it once a lane, ahead of every lane's
        # stores: register work and loads (one through a stored tensor is
        # refused at the end), with no call for an effect (an atomic's old
        # value, a call that is not known).  A reduction's statement is one
        # of them, its own call apart: what stands beside the call and
        # among its arguments runs once as well.
        for index in range(min(trailing_stores, default=0)):
            if (
                not dependent[index]
                and isinstance(body[index], ast.Assign)
                and not _is_pure(body[index], caches, apart=sites.get(index))
            ):
                raise _reject(
                    f"{ast.unparse(body[index]).splitlines()[0]} runs once a "
                    f"lane ahead of a store of {lane}'s values and is not a "
                    "register computation"
                )
        # The lane-invariant statements behind such a store run ahead of the
        # trailing lane loop, so none of them may read memory or be a
        # barrier: it would run before the stores it follows.
        for index in range(min(trailing_stores, default=len(body)), len(body)):
            if not dependent[index] and (
                not _is_pure(body[index], caches, loads=False)
                or self.memory.reads(body[index])
            ):
                raise _reject(
                    f"{ast.unparse(body[index]).splitlines()[0]} follows a store "
                    f"of {lane}'s values and is not a register computation"
                )
        # A packet store collects its lanes in a trace-time list that the
        # body starts empty (``affine_vector_io``): started once per lane
        # with the statements that fill and store it.
        # (A list that a statement starts itself is that statement's own.)
        appended = [
            _appended_lists(stmt) & reads[index] for index, stmt in enumerate(body)
        ]
        for name in sorted(
            set().union(*(appended[index] for index in trailing_stores))
        ):
            starts = [
                index
                for index, stmt in enumerate(body)
                if name in rw[index].writes or _empty_list_target(stmt) == name
            ]
            users = {
                index
                for index in range(len(body))
                if name in reads[index] or name in appended[index]
            }
            if (
                len(starts) != 1
                or _empty_list_target(body[starts[0]]) != name
                or starts[0] > min(users)
                or not users <= trailing_stores
                or name in outside_reads
            ):
                raise _reject(
                    f"the lanes of a store behind the reductions in {lane} are "
                    f"collected in {name}, which the body does not start empty "
                    "for them alone"
                )
            dependent[starts[0]] = True
            lane_dependent.add(name)
        for index, stmt in enumerate(body):
            if not dependent[index] or index in trailing_stores:
                continue
            if not _is_pure(stmt, caches):
                raise _reject(
                    f"{ast.unparse(stmt).splitlines()[0]} depends on {lane} "
                    "and is not a pure register computation"
                )
        for index, stmt in enumerate(body):
            if dependent[index] or index in sites:
                continue
            if isinstance(stmt, ast.Expr):
                call = stmt.value
                if not (
                    isinstance(call, ast.Call) and ast.unparse(call.func) == _BARRIER
                ):
                    raise _reject(f"{ast.unparse(stmt)} inside {lane} has effects")
            elif not isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                raise _reject(
                    f"{ast.unparse(stmt).splitlines()[0]} inside {lane} is not "
                    "a plain assignment"
                )
            elif any(
                isinstance(node, ast.Call)
                and node.func is not None
                and ast.unparse(node.func).endswith(".store")
                for node in ast.walk(stmt)
            ):
                raise _reject(f"{ast.unparse(stmt)} stores inside {lane}")

        def tree(parts: str, op: str, dtype: str, into: list[ast.stmt]) -> str:
            level = [f"{parts}[{index}]" for index in range(lanes)]
            while len(level) > 1:
                folded: list[str] = []
                for first in range(0, len(level) - 1, 2):
                    name = self.new_var(_TREE_PREFIX)
                    into.append(
                        statement_from_string(
                            f"{name} = {_combine(op, dtype, level[first], level[first + 1])}"
                        )
                    )
                    folded.append(name)
                if len(level) % 2:
                    folded.append(level[-1])
                level = folded
            return level[0]

        def lane_loop_of(statements: list[ast.stmt]) -> ast.For:
            loop = statement_from_string(
                f"for {lane} in cutlass.range_constexpr({lanes}):\n    pass"
            )
            assert isinstance(loop, ast.For)
            loop.body = statements
            return loop

        covered: set[int] = set()
        result: list[ast.stmt] = []
        if pair is not None:
            first, second = ordered_sites
            acc_a, acc_b = accumulators[first], accumulators[second]
            slice_a, slice_b = slices[first], slices[second]
            covered.update(slice_a)
            covered.update(slice_b)
            ahead = [index for index in range(first) if not dependent[index]]
            ahead.extend(pair.independent)
            refuse_reads_ahead([*slice_a, *slice_b], ahead)
            for index in range(first):
                if not dependent[index]:
                    result.append(body[index])
            for index in pair.independent:
                result.append(body[index])
            parts_m = self.new_var(_PARTS_PREFIX)
            parts_s = self.new_var(_PARTS_PREFIX)
            root = self.new_var("_pair_root")
            ident = f"{operations[first][1]}(float('-inf'))"
            lane_body: list[ast.stmt] = [body[index] for index in slice_a]
            lane_body.append(
                statement_from_string(
                    f"{root} = {operations[first][1]}(0) if {acc_a} == {ident} else {acc_a}"
                )
            )
            for index in slice_b:
                if index not in slice_a:
                    lane_body.append(_renamed(body[index], {pair.term.frame: root}))
            lane_body.extend(
                statement_from_string(text)
                for text in (
                    f"{parts_m}.append({acc_a})",
                    f"{parts_s}.append({acc_b})",
                )
            )
            result.extend(
                (
                    *(
                        statement_from_string(f"{name} = []")
                        for name in (parts_m, parts_s)
                    ),
                    lane_loop_of(lane_body),
                )
            )
            top = tree(parts_m, "max", operations[first][1], result)
            result.extend((statement_from_string(f"{acc_a} = {top}"), body[first]))
            for index in range(first + 1, second):
                if not dependent[index] and index not in pair.independent:
                    result.append(body[index])
            global_frame = self.new_var("_pair_frame")
            result.append(
                statement_from_string(
                    f"{global_frame} = cutlass.Float32({pair.term.frame})"
                )
            )
            # Rescale from the actual maximum, never its zero substitute
            # or the caller's floor. In particular, exp(-inf - -inf) must
            # poison an all--inf sum, while exp(-inf - finite) is zero.
            scaled = self.new_var(_PARTS_PREFIX)
            result.append(statement_from_string(f"{scaled} = []"))
            for index in range(lanes):
                factor = pair.term.factor(f"{parts_m}[{index}]", global_frame)
                result.append(
                    statement_from_string(
                        f"{scaled}.append({parts_s}[{index}] * {factor})"
                    )
                )
            total = tree(scaled, "sum", operations[second][1], result)
            result.extend((statement_from_string(f"{acc_b} = {total}"), body[second]))
            previous = second
        else:
            previous = -1
            for site_index in ordered_sites:
                accumulator = accumulators[site_index]
                op, dtype = operations[site_index]
                for index in range(previous + 1, site_index):
                    if not dependent[index]:
                        result.append(body[index])
                member = slices[site_index]
                if (
                    len(ordered_sites) == 1
                    and all(dependent[index] for index in range(site_index))
                    and not any(
                        dependent[index] for index in range(site_index + 1, len(body))
                    )
                    and any(
                        assigned_by(late) & check_reads[early]
                        for late in tail
                        for early in member
                        if early < late
                    )
                ):
                    # One reduction, every statement before it per lane and none
                    # after it: where a statement of the trailing loop assigns
                    # what a member before it reads, the reduction's lane loop
                    # runs every statement before the reduction, in the lane
                    # body's order (the lane body as written), so each lane
                    # reads what the previous lane left.
                    member = list(range(site_index))
                    tail = set()
                refuse_reads_ahead(
                    member,
                    [index for index in range(site_index) if not dependent[index]],
                )
                covered.update(member)
                parts = self.new_var(_PARTS_PREFIX)
                result.extend(
                    (
                        statement_from_string(f"{parts} = []"),
                        lane_loop_of(
                            [
                                *(body[index] for index in member),
                                statement_from_string(f"{parts}.append({accumulator})"),
                            ]
                        ),
                    )
                )
                top = tree(parts, op, dtype, result)
                result.extend(
                    (statement_from_string(f"{accumulator} = {top}"), body[site_index])
                )
                previous = site_index
        for index in range(previous + 1, len(body)):
            if not dependent[index]:
                result.append(body[index])
        # A lane value no reduction folds: dead (the lane base the load phase
        # kept its own copy of) is dropped.  One read anywhere else (a
        # register cache the next device loop reads, a lane base read after
        # the loop) is recomputed once per lane in a trailing lane loop with
        # its slice: pure register work (checked above) whose lane-invariant
        # inputs are all defined by then, provided none of them is redefined
        # by a later statement of the body (the per-lane form read the
        # earlier value).
        if trailing_stores:
            # The stores join the trailing lane loop with what they read
            # (below): they are no lane values kept for a reader, and the
            # list that collects a packet store's lanes is per lane by now.
            tail = set()
            for index in range(len(body)):
                if (
                    dependent[index]
                    and index not in in_slices
                    and index not in trailing_stores
                    and writes[index] & all_reads
                ):
                    tail.update(backward_slice(index + 1, set(writes[index])))
        # Names compare through the final rename: a carried value is written
        # under its loop-output name, which the rename folds into the name
        # its readers use.
        canonical = self.canonical
        written_as = [
            {canonical(name) for name in rw[i].writes} for i in range(len(body))
        ]
        # What a statement of the trailing loop may read before binding it,
        # on some path through it.
        path_reads: dict[int, set[str]] = {}

        def reads_on_a_path(index: int) -> set[str]:
            if index not in path_reads:
                path_reads[index] = {
                    canonical(name) for name in _exposed_reads(body[index])
                }
            return path_reads[index]

        if trailing_stores:
            # A ``for`` binds its target, which ``ReadWrites`` leaves out of
            # what the loop's statement writes: the checks below, which
            # compare the names statements write, do not follow it.  They
            # need not where a target stays inside its loop.  One that is
            # read outside the loop that binds it, by a statement of the
            # lane body or behind the lane loop, would be read ahead of the
            # trailing loop that binds it, or as another lane left it.
            targets = {canonical(name) for stmt in body for name in _loop_targets(stmt)}
            if canonical(lane) in targets.union(*written_as):
                # The folds' loops and the trailing loop bind the lane
                # variable lane by lane; in place the statements behind
                # such a statement run with what it left.
                raise _reject(
                    f"{lane} is bound again in its lane body beside a store "
                    "behind the reductions"
                )
            escaped = sorted(
                targets
                & {
                    *(canonical(name) for name in outside_reads),
                    *(
                        name
                        for index in range(len(body))
                        for name in reads_on_a_path(index)
                    ),
                }
            )
            if escaped:
                raise _reject(
                    f"{escaped[0]}, the target of a loop in {lane}, is read "
                    "outside that loop beside a store behind the reductions"
                )
        store_tail: set[int] = set()
        for index in sorted(trailing_stores):
            # The statements that define what the store reads: for each
            # name the nearest one before it that binds the name whenever
            # it runs (the V-folds of the reductions bind the same lane
            # temporaries and are not among them).  A lane-invariant one
            # runs ahead of the loop; the name then has no per-lane
            # definition the loops of the folds would leave behind.
            needs = set(reads_on_a_path(index))
            store_tail.add(index)
            for earlier in range(index - 1, -1, -1):
                written = written_as[earlier] & needs
                if not written:
                    continue
                if not written <= {
                    canonical(name) for name in _definite_writes([body[earlier]])
                }:
                    raise _reject(
                        f"{min(written)}, which a store behind the reductions "
                        f"in {lane} reads, is bound under a condition"
                    )
                needs -= written
                if dependent[earlier]:
                    store_tail.add(earlier)
                    needs |= reads_on_a_path(earlier)
                elif any(
                    dependent[other] and written & written_as[other]
                    for other in range(len(body))
                ):
                    raise _reject(
                        f"{min(written)}, which a store behind the reductions "
                        f"in {lane} reads, is bound per lane and once for all"
                    )
        if store_tail:
            # Which statements are per lane was decided on the names as
            # written: a name of the loop that the final rename folds
            # together with another name of the body may be neither.
            spellings: dict[str, set[str]] = {}
            for index in range(len(body)):
                for name in set(rw[index].reads) | set(rw[index].writes):
                    spellings.setdefault(canonical(name), set()).add(name)
            shared = sorted(
                {
                    name
                    for index in store_tail
                    for name in reads_on_a_path(index) | written_as[index]
                    if len(spellings.get(name, ())) > 1
                }
                | {
                    name
                    for name, spelled in spellings.items()
                    if len(spelled) > 1 and spelled & lane_dependent
                }
            )
            if shared:
                raise _reject(
                    f"{shared[0]}, a value of {lane} or one that a store behind "
                    "its reductions reads or binds, has another name in the "
                    "lane body"
                )
            # A name the loop binds that a lane-invariant statement binds
            # too: the invariant runs ahead of the loop, so the value that
            # survives would be the loop's.
            rebound = sorted(
                name
                for index in store_tail
                for other in range(len(body))
                if not dependent[other]
                for name in written_as[index] & written_as[other]
            )
            if rebound:
                raise _reject(
                    f"{rebound[0]}, which a store behind the reductions in "
                    f"{lane} binds, is bound once for all lanes too"
                )
            # The loop holds the stores and what they read, nothing else:
            # a lane value kept for a reader outside the loop (a register
            # cache's fill) would run beside the stores unchecked.
            if not tail <= store_tail:
                other = min(tail - store_tail)
                raise _reject(
                    f"{ast.unparse(body[other]).splitlines()[0]} depends on "
                    f"{lane} and is kept beside a store behind its reductions"
                )
            # A value carried from one lane to the next: the folds of the
            # reductions have run its updates already.
            for index in sorted(store_tail):
                carried = sorted(
                    name
                    for later in range(index, len(body))
                    for name in reads_on_a_path(index) & written_as[later]
                )
                if carried:
                    raise _reject(
                        f"{carried[0]}, which a store behind the reductions "
                        f"in {lane} reads, is carried across the lanes"
                    )
        tail |= store_tail
        # The trailing loop reads a lane's values after the lanes before it
        # stored: no read of the body, a reduction's alone too, may go
        # through a tensor the stores go through (one tensor in place; the
        # other tensors are proven apart above).
        if trailing_stores and self.memory.reads_a_stored_tensor(
            body, [body[index] for index in sorted(trailing_stores)]
        ):
            raise _reject(
                f"a store behind the reductions in {lane} may write memory "
                "that the lane body reads"
            )
        if tail:
            for index in sorted(tail):
                for later in range(index + 1, len(body)):
                    if dependent[later]:
                        redefined: set[str] = set()
                    elif index in store_tail:
                        redefined = written_as[later] & reads_on_a_path(index)
                    else:
                        redefined = writes[later] & reads[index]
                    if redefined:
                        raise _reject(
                            f"{ast.unparse(body[index]).splitlines()[0]} depends on "
                            f"{lane} and reads {min(redefined)}, which the lane "
                            "body redefines after it"
                        )
            result.append(lane_loop_of([body[index] for index in sorted(tail)]))
        for stmt in result:
            ast.fix_missing_locations(stmt)
        return result


def _online_pair_plan(
    body: list[ast.stmt],
    ordered_sites: list[int],
    accumulators: Mapping[int, str],
    operations: Mapping[int, tuple[str, str]],
    dependent: list[bool],
    reads: list[set[str]],
    rw: list[ReadWrites],
    slices: Mapping[int, list[int]],
    outside_reads: set[str],
) -> _PairPlan | None:
    """The online-pair shape of a max site followed by a sum site, or None.

    Each summand must exponentiate the very value the max fold reads,
    minus a lane-invariant frame. Its pure definition chain must bound
    the cross-thread maximum (``_bounds_maximum``). Only the frame may
    depend on that maximum in the sum fold. The other invariants it
    needs move above the fused lane loop.
    """
    first, second = ordered_sites
    if operations[first][0] != "max" or operations[second][0] != "sum":
        return None
    if (
        operations[first][1] != "cutlass.Float32"
        or operations[second][1] != "cutlass.Float32"
    ):
        return None
    acc_a, acc_b = accumulators[first], accumulators[second]
    slice_a, slice_b = slices[first], slices[second]
    # The fused loop substitutes the lane maximum throughout the sum
    # slice. Only the sum is rescaled. Keep the two folds if a reader
    # outside the lane loop could still see a local such as x - frame.
    if any(
        outside_reads.intersection(rw[i].writes) for i in slice_b if i not in slice_a
    ):
        return None
    loops_a = [
        i for i in slice_a if isinstance(body[i], ast.For) and acc_a in rw[i].writes
    ]
    loops_b = [i for i in slice_b if isinstance(body[i], ast.For)]
    if len(loops_a) != 1 or not loops_b:
        return None
    index_a, index_b = loops_a[0], loops_b[-1]
    loop_a, loop_b = body[index_a], body[index_b]
    assert isinstance(loop_a, ast.For) and isinstance(loop_b, ast.For)
    if not (
        isinstance(loop_a.target, ast.Name) and isinstance(loop_b.target, ast.Name)
    ):
        return None
    if index_b <= first or ast.dump(loop_a.iter) != ast.dump(loop_b.iter):
        return None
    # Fingerprints inline V-loop locals, but a packet, scalar or cache
    # coming from the lane body is identified by name. Its definition
    # must still reach the second loop. The backward slice includes old
    # as well as new definitions, so membership alone cannot prove this.
    # Keep the fingerprint's position marker distinct from source names.
    if _ELEMENT in rw[index_a].reads or _ELEMENT in rw[index_b].reads:
        return None
    shared = reads[index_a] & reads[index_b]
    if any(
        shared.intersection(rw[i].writes) or shared & _loop_targets(body[i])
        for i in range(index_a + 1, index_b)
    ):
        return None
    # Only the identity and the matched update may write each accumulator.
    # A second write can change the lane maximum or add a non-exponential
    # term that the rescale would multiply along with the sum.
    for index, acc, member in ((index_a, acc_a, slice_a), (index_b, acc_b, slice_b)):
        if (
            rw[index].writes.get(acc) != 1
            or rw[index].reads.get(acc) != 1
            or sum(rw[i].writes.get(acc, 0) for i in member) != 2
        ):
            return None
    definitions_a = _local_definitions(loop_a, acc_a)
    definitions_b = _local_definitions(loop_b, acc_b)
    if definitions_a is None or definitions_b is None:
        return None
    locals_a, fills_a = definitions_a
    locals_b, fills_b = definitions_b
    max_input = _max_fold_input(loop_a, acc_a)
    terms = _sum_fold_terms(loop_b, acc_b)
    if max_input is None or terms is None:
        return None
    caches_a = _cache_fingerprints(loop_a, locals_a, fills_a)
    wanted = _fingerprint(max_input, loop_a.target.id, locals_a, caches_a)
    maximum = body[first]
    assert isinstance(maximum, ast.Assign)
    reduced = _strip_maximum_casts(maximum.value, [wanted])
    if not (
        isinstance(reduced, ast.Call)
        and _reduce_helper(reduced) is not None
        and isinstance(
            source := _strip_maximum_casts(reduced.args[0], [wanted]), ast.Name
        )
        and source.id == acc_a
    ):
        # Arithmetic or a lossy cast around the reduce or its input can
        # already have lowered the frame.
        return None
    parsed = [_exp_term(term, locals_b) for term in terms]
    if any(term is None for term in parsed):
        return None
    exp_terms = [term for term in parsed if term is not None]
    head = exp_terms[0]
    caches = {**caches_a, **_cache_fingerprints(loop_b, locals_b, fills_b)}
    for term in exp_terms:
        if (term.func, term.keywords, term.scale, term.frame) != (
            head.func,
            head.keywords,
            head.scale,
            head.frame,
        ):
            return None
        if _fingerprint(term.minuend, loop_b.target.id, locals_b, caches) != wanted:
            return None
    frame = head.frame
    # The frame's chain among the invariant statements between the sites.
    between = [i for i in range(first + 1, second) if not dependent[i]]
    defined_by = {}
    for i in between:
        stmt = body[i]
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        if stmt.targets[0].id in defined_by:
            return None
        defined_by[stmt.targets[0].id] = i
    result_name = ast.unparse(maximum.targets[0])
    if frame not in defined_by:
        return None
    chain: list[int] = []
    pending = [frame]
    while pending:
        name = pending.pop()
        i = defined_by.get(name)
        if i is None or i in chain:
            continue
        chain.append(i)
        pending.extend(n for n in reads[i] if n in defined_by)
    chain.sort()
    if not any(result_name in reads[i] for i in chain):
        return None
    # Monotonicity alone is insufficient: top + top lies below a negative
    # top. Prove that the frame is at least the maximum, through copies,
    # fp32 casts and maxima such as max(running_max, top).
    bounded = {result_name}
    for i in chain:
        stmt = body[i]
        assert isinstance(stmt, ast.Assign)
        if not _is_pure(stmt) or not _bounds_maximum(stmt.value, bounded):
            return None
        bounded.add(ast.unparse(stmt.targets[0]))
    if frame not in bounded:
        return None
    # Invariants between the sites the sum fold reads but the chain does not
    # define move above the fused loop, with every between-statement they
    # read (transitively); none of them may depend on the max result, even
    # through another between-statement.
    tainted = set(bounded)
    for i in between:
        if reads[i] & tainted:
            tainted.add(ast.unparse(body[i].targets[0]))  # type: ignore[attr-defined]
    needed = set()
    for i in slice_b:
        needed |= reads[i]
    independent: set[int] = set()
    pending = [name for name in needed if name in defined_by]
    while pending:
        name = pending.pop()
        i = defined_by[name]
        if i in chain or i in independent:
            continue
        if name in tainted or not _is_pure(body[i]):
            return None
        independent.add(i)
        pending.extend(n for n in reads[i] if n in defined_by)
    # Only the frame is replaced in the sum fold. No other value that
    # depends on the cross-thread max is available in the fused loop.
    if needed & tainted != {frame}:
        return None
    return _PairPlan(head, sorted(independent))


def _bounds_maximum(node: ast.expr, bounded: set[str]) -> bool:
    node = _strip_float_casts(node)
    if isinstance(node, ast.Name):
        return node.id in bounded
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("cute.math.max", "cute.arch.fmax")
        and len(node.args) == 2
        and any(_bounds_maximum(arg, bounded) for arg in node.args)
    )


def folds_lane_loop(stmt: ast.stmt, sites: Mapping[str, Collection[str]]) -> bool:
    """Whether ``stmt`` is a lane loop whose reductions this pass folds
    across its lanes: a loop over a recorded lane variable (``sites``) that
    still holds a cross-thread reduce and is not a rolled loop over a single
    lane, which already reduces the whole tile.  The passes ahead of this
    one ask it of the rolled loops, to leave such a loop's body the
    straight-line statements the fold reads."""
    return (
        isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and bool(sites.get(stmt.target.id))
        and bool(_reduce_calls(stmt))
        and _rolled_extent(stmt) != 1
    )


def lanes_with_sites(
    body: list[ast.stmt], sites: Mapping[str, Collection[str]]
) -> frozenset[str]:
    """The recorded lane variables (``sites``: lane variable -> the
    ``fold_site_key`` of each reduce recorded in its loop) whose lane loop
    still holds a cross-thread reduce.

    A site is recorded when the reduce is emitted inside the lane loop; an
    earlier pass may since have moved the combine out of the loop (a
    single-trip tile whose lane loop already accumulates across its lanes
    and reduces once after it).  Such loops are the forms this pass does not
    model: they must keep their code, so neither the forced unroll nor the
    fold applies to them.  A loop that still holds a reduce is folded, and
    the fold rejects a reduce that is not one of its recorded sites.
    """
    found: set[str] = set()
    if not sites:
        return frozenset(found)
    for stmt in iter_statements(body):
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in sites
            and stmt.target.id not in found
            and _reduce_calls(stmt)
        ):
            found.add(stmt.target.id)
    return frozenset(found)


def fold_lane_reductions(
    body: list[ast.stmt],
    sites: Mapping[str, Collection[str]],
    new_var: Callable[[str], str],
    rename_groups: Mapping[str, str] | None = None,
    memory: MemoryFacts | None = None,
) -> list[ast.stmt]:
    """Fold the recorded per-lane reductions (lane variable -> the
    ``fold_site_key`` of each reduce recorded in its loop) across their
    trace-time lane loops; see the module docstring.  ``rename_groups``
    maps a name to the name the final rename gives it; ``memory`` holds the
    device function's tensor arguments and the pairs of them proven
    disjoint (without it no store is proven apart from the kernel's other
    tensors, and a store behind the reductions rejects the config)."""
    if not sites:
        return body
    caches = _register_caches(body)
    folder = _LaneFolder(
        {lane: frozenset(keys) for lane, keys in sites.items()},
        new_var,
        caches,
        rename_groups or {},
        memory or MemoryFacts.of(body),
        _unlisted_caches(body, caches),
    )
    return folder.visit_block(body)
