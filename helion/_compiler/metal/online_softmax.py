"""Fold a rolled max and the exp-sum that subtracts it into one loop.

A rolled softmax, log-softmax, logsumexp or cross-entropy row
(``reduction_loops``) reduces the row twice, each reduction in a loop of its
own, so the second loop reads the row again::

    m_acc = float(float("-inf"))
    for roffset in tl.range(0, V, BLOCK):
        row = tl.load(x + offset, mask, other=0)
        masked = row if mask else static_cast(float, float("-inf"))
        m_acc = c10.metal.max(m_acc, static_cast(float, masked))
    m = static_cast(float, helion_red.group_max(..., static_cast(float, m_acc), ...))
    s_acc = float(0)
    for roffset in tl.range(0, V, BLOCK):
        m_copy = m
        row_1 = tl.load(x + offset, mask, other=0)
        e = metal.fast.exp(row_1 - m_copy)
        term = e if mask else static_cast(float, 0)
        s_acc = s_acc + static_cast(float, term)
    s = static_cast(float, helion_red.group_sum(..., static_cast(float, s_acc), ...))

Each thread can instead keep its running max and its sum relative to that
max, rescaling the sum whenever the max grows (the online softmax of Milakov
and Gimelshein), and rescale its sum to the group's max before the sum
across threads, reading the row once::

    m_acc = float(float("-inf"))
    s_acc = float(0)
    for roffset in tl.range(0, V, BLOCK):
        row = tl.load(x + offset, mask, other=0)
        masked = row if mask else static_cast(float, float("-inf"))
        m_acc_next = c10.metal.max(m_acc, static_cast(float, masked))
        s_acc = rescale(s_acc, m_acc, m_acc_next) + static_cast(
            float, metal.fast.exp(row - m_acc_next) if mask else static_cast(float, 0)
        )
        m_acc = m_acc_next
    m = static_cast(float, helion_red.group_max(..., static_cast(float, m_acc), ...))
    s_acc = rescale(s_acc, m_acc, m)
    s = static_cast(float, helion_red.group_sum(..., static_cast(float, s_acc), ...))

with ``rescale(s, a, b) = s if a == b else (0 if a == -inf else s * exp(a -
b))``, written out inline with the exp the sum's terms use.  Each trip of the
folded loop takes, as lanes, the largest power of two up to
:data:`MAX_LANES` of the first loop's trips that divides its trip count (the
loop's bounds must give it), each lane a copy of the first body on names of
its own, so one rescale serves a lane's worth of elements per thread.  Its two
branches keep every special value the two loops give: a sum relative to a max
that has not moved, -inf included, keeps its terms (each a NaN for an
unmasked -inf under a -inf max, as ``exp(-inf - -inf)`` is in the second
loop); a sum from a -inf max to a larger one drops to 0, as each of those
terms is ``exp(-inf - larger)`` there; a NaN or +inf max carries through the
multiply as it does through each term.  For finite values the rewrite moves
the sum's rounding, not its order of magnitude: each term is ``exp`` of an
argument at most 0, against the running max instead of the final one, times
one rescale per growth of the thread's max, in lanes that change the order
of the adds.

The fold trades the second loop's reads of the row, which stay in the cache
only while the row does, for a rescale per trip, so on short rows it is the
config's choice: ``reduction_fusion``, which also folds independent
reductions over one operand (``ReductionRoller``), asks for it, and codegen
marks such a kernel (:data:`ONLINE_SOFTMAX_GLOBAL`).  A row longer than
:data:`ROW_BYTES` is folded whatever the config: there the second loop's
reads miss the cache in a share of launches that depends on the rows in
flight, so the two loops' time depends on the launch, the fold's does not.

The rewrite needs the loops to be ``tl.range`` loops, rolled or device loops
(a tile's passes over its lanes, ``range(lanes)``, stay), and the second to
be a copy of the first: the same target and range; a body of plain
assignments of loads, casts and Metal math, as the first's is (which assigns
each name once); its one use of the max (read through copies) the ``exp(t -
m)`` of a term ``exp(t - m) if c else 0`` (or ``exp(t - m)``) whose ``t``
and ``c`` are, inlined through the body's assignments, the value and the
condition of the first loop's ``t if c else -inf`` (or ``t``), on names
neither loop nor the statements between them assign.  The first loop's
value then stands for the second's, which is dropped.  Each accumulator is
read only by its update and its group reduction, the max's starts at -inf
and the sum's at 0, the second loop's names are read nowhere else, and the
statements between the loops are plain assignments that assign none of the
names the second loop reads, so its work can move up into the first.  The
match inlines values into trees of at most :data:`MAX_INLINED_NODES` nodes.
A first body that carries a name from one trip to the next, or whose names
are read after its loop, keeps one lane.
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import types
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

from .deferred_reduction import _ascending_range
from .deferred_reduction import _assigned
from .deferred_reduction import _loops
from .deferred_reduction import _ran
from .deferred_reduction import _reads
from .deferred_reduction import _target
from .fma_fusion import LANE_ARRAY
from .fma_fusion import LANE_GET
from .lane_fold import LANE_PUT
from .lane_fold import pointer_base
from .lane_fold import subscript_read
from .msl_expr import PHILOX_UNIFORM
from .msl_reduction import REDUCTION_NAMESPACE

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ..device_function import DeviceFunction

_N = TypeVar("_N", bound=ast.AST)

#: The module global that marks a kernel whose config asks for the fold.
ONLINE_SOFTMAX_GLOBAL = "_METAL_ONLINE_SOFTMAX"
GROUP_MAX = "group_max"
GROUP_SUM = "group_sum"
#: Most of the first loop's trips one trip of the folded loop takes.
MAX_LANES = 4
#: Rows longer than this, in bytes of the widest element the max loop loads,
#: are folded whatever the config.  On an M5 Max, cross_entropy over 16384
#: rows of 32768 fp32 (128 KiB) in two loops took 2-8% longer than a stream
#: of the logits at each launch tried (256 or 1024 threads, persistent), and
#: folded 0-2%; at 64 KiB rows and shorter the fastest launch of the two
#: loops was within 1% of the fastest folded one.
ROW_BYTES = 64 * 1024
#: Largest tree the match inlines a value into, in AST nodes.
MAX_INLINED_NODES = 1024

#: The longest chain of assignments :class:`_Spelling` follows.
MAX_SPELLED_LINKS = 32

#: The fewest trips a tile loop known to run that many keeps its online
#: softmax per thread for (:func:`defer_online_softmax`).
MIN_DEFERRED_TRIPS = 4
_NO_CONSTANTS: Mapping[str, int] = types.MappingProxyType({})
#: The exps a term may take; the rescale uses the term's own.
_EXPS = frozenset({"metal.fast.exp", "metal.precise.exp"})
#: The calls a loop body may make: reads, casts, Metal math and the uniform
#: Philox draw, none of which writes memory or synchronizes threads.
_PURE_CALLS = frozenset({"tl.load", "static_cast", "float", "int", PHILOX_UNIFORM})
_PURE_PREFIXES = ("metal.", "c10.metal.")


def request_online_softmax(device_fn: DeviceFunction) -> None:
    """Mark the kernel ``device_fn`` generates for the fold."""
    device_fn.codegen.ensure_module_statements(f"{ONLINE_SOFTMAX_GLOBAL} = True")


def fuse_online_softmax(
    stmts: list[ast.stmt],
    params: Iterable[str],
    constants: Mapping[str, int] = _NO_CONSTANTS,
    *,
    requested: bool = True,
    element_bytes: Mapping[str, int] = _NO_CONSTANTS,
) -> list[ast.stmt]:
    """``stmts`` with every rolled max and exp-sum pair folded into one loop.
    ``params`` are the kernel's parameter names, which a new name must not
    take, as it must not take any name of ``stmts``; ``constants`` the values
    of the ones the kernel bakes in, a loop's step among them.  Unless the
    config ``requested`` the fold, only pairs over rows longer than
    :data:`ROW_BYTES` fold, by the bounds of the max loop and the
    ``element_bytes`` of each tensor parameter it loads."""
    root = ast.Module(body=list(stmts), type_ignores=[])
    taken = {*params, *(n.id for n in ast.walk(root) if isinstance(n, ast.Name))}
    for block in list(_blocks(root.body)):
        i = 0
        while i < len(block):
            if not _fuse_at(block, i, root, taken, constants, requested, element_bytes):
                i += 1
    return root.body


def _blocks(block: list[ast.stmt]) -> Iterator[list[ast.stmt]]:
    """``block`` and every statement list under it."""
    yield block
    for stmt in block:
        for field in ("body", "orelse"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _blocks(inner)


def _fuse_at(
    block: list[ast.stmt],
    i: int,
    root: ast.Module,
    taken: set[str],
    constants: Mapping[str, int],
    requested: bool,
    element_bytes: Mapping[str, int],
) -> bool:
    """Fold the pair whose max loop is ``block[i]``, if it is one; return
    whether it was."""
    loop1 = block[i]
    if not (
        isinstance(loop1, ast.For)
        and not loop1.orelse
        and loop1.body
        and _ascending_range(loop1)
        # A rolled or device loop, not a tile's lane loop (``range(lanes)``),
        # whose passes stay as codegen wrote them.
        and ast.unparse(cast("ast.Call", loop1.iter).func) == "tl.range"
        and i + 1 < len(block)
    ):
        return False
    found_max = _max_update(loop1.body[-1])
    if found_max is None:
        return False
    acc_max, max_value = found_max
    reduced_max = _reduced(block[i + 1], acc_max, GROUP_MAX)
    if reduced_max is None:
        return False
    j = next(
        (k for k in range(i + 2, len(block)) if isinstance(block[k], ast.For)), None
    )
    if j is None or j + 1 >= len(block):
        return False
    loop2 = block[j]
    assert isinstance(loop2, ast.For)
    if (
        loop2.orelse
        or not loop2.body
        or ast.dump(loop2.target) != ast.dump(loop1.target)
        or ast.dump(loop2.iter) != ast.dump(loop1.iter)
    ):
        return False
    found_sum = _sum_update(loop2.body[-1])
    if found_sum is None:
        return False
    acc_sum, sum_value = found_sum
    if _reduced(block[j + 1], acc_sum, GROUP_SUM) is None:
        return False
    body1, body2 = loop1.body[:-1], loop2.body[:-1]
    between = block[i + 2 : j]
    if not all(map(_pure_assign, (*body1, *body2, *between))):
        return False
    # The first body assigns each name once, so after it its names hold the
    # values the match inlines (``_inline`` reads its assignments in order,
    # the rewrite its last ones, ``_shallow``).
    targets = [_target(stmt) for stmt in body1]
    if len(set(targets)) != len(targets):
        return False
    init_max = _init(block, i, acc_max, float("-inf"))
    init_sum = _init(block, j, acc_sum, 0.0)
    # The sum's init comes before the first loop or between the loops.
    if (
        init_max is None
        or init_sum is None
        or not (init_sum < i or i + 2 <= init_sum < j)
    ):
        return False
    reads = collections.Counter(_reads(root))
    stores = collections.Counter(
        n.id
        for n in ast.walk(root)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    # Each accumulator: assigned by its init and its update, read by its
    # update and its group reduction; the max assigned once.
    if (
        reads[acc_max] != 2
        or stores[acc_max] != 2
        or reads[acc_sum] != 2
        or stores[acc_sum] != 2
        or stores[reduced_max] != 1
    ):
        return False

    # The term, inlined through the second body (copies of the max read as
    # the max), must be exp(t - max) [if c else 0], and the first body's
    # value t [if c else -inf], with the same t and c.
    inlined_max = _inline(body1, max_value)
    inlined_term = _inline(body2, sum_value)
    if inlined_max is None or inlined_term is None:
        return False
    cond1, value1 = _select(_uncast(inlined_max), _is_neg_inf)
    cond2, term = _select(_uncast(inlined_term), _is_zero)
    exp_call = _uncast(term)
    if not (
        isinstance(exp_call, ast.Call)
        and ast.unparse(exp_call.func) in _EXPS
        and len(exp_call.args) == 1
        and not exp_call.keywords
    ):
        return False
    diff = _uncast(exp_call.args[0])
    if not (
        isinstance(diff, ast.BinOp)
        and isinstance(diff.op, ast.Sub)
        and isinstance(diff.right, ast.Name)
        and diff.right.id == reduced_max
    ):
        return False
    value2 = diff.left
    if ast.dump(_uncast(value1)) != ast.dump(_uncast(value2)) or (
        ast.dump(cond1) if cond1 is not None else None
    ) != (ast.dump(cond2) if cond2 is not None else None):
        return False
    # t and c are on names neither loop, nor the statements between them,
    # assign: then the first loop's value is the second's, iteration by
    # iteration.
    free = {*_reads(value2), *(_reads(cond2) if cond2 is not None else ())}
    moved = (
        _assigned(loop1.body)
        | _assigned(loop2.body)
        | _assigned(between)
        | _assigned([block[i + 1]])
        | {acc_max, acc_sum, reduced_max}
    ) - _target_names(loop1)
    if free & moved or reduced_max in _reads(
        ast.Module(body=loop1.body, type_ignores=[])
    ):
        return False
    # No code reads a value the second loop leaves in its names: each read
    # after it follows an assignment of its own.
    if _assigned(body2) & _read_after(block, j, root, reads):
        return False
    if not requested and not _long_rows(loop1, body1, constants, element_bytes):
        return False

    # The first body's own spelling of t and c, to build each term from.
    cond, value = _select(_uncast(_shallow(body1, max_value)), _is_neg_inf)
    exp_fn = exp_call.func
    nxt = _fresh(f"{acc_max}_next", taken)
    # Each trip takes ``lanes`` of the first loop's trips, which share one
    # rescale; each lane a copy of its body on names of its own.
    # Lane 0 keeps the first body's names, which would hold its last lane,
    # not its last trip, after the loop, and lanes would each carry their own
    # copy of a name the body carries from one trip to the next: either keeps
    # one lane.
    carried = _upward_exposed(body1) | _read_after(block, i, root, reads)
    lanes = 1 if _assigned(body1) & carried else _lanes(loop1, constants)
    copies = [_Lane(loop1, body1, lane, taken) for lane in range(lanes)]
    grown: ast.expr = ast.Name(acc_max, ast.Load())
    terms: list[ast.expr] = []
    for rename in copies:
        grown = _call("c10.metal.max", grown, rename(max_value))
        term = _sub(exp_fn, rename(value), ast.Name(nxt, ast.Load()))
        if cond is not None:
            term = ast.IfExp(
                test=rename(cond),
                body=term,
                orelse=_parse_expr("static_cast(float, 0)"),
            )
        terms.append(_call("static_cast", ast.Name("float", ast.Load()), term))
    total = terms[0]
    for term in terms[1:]:
        total = ast.BinOp(left=total, op=ast.Add(), right=term)
    update = ast.BinOp(
        left=_rescale(exp_fn, acc_sum, acc_max, nxt), op=ast.Add(), right=total
    )
    loop1.body = [
        *(stmt for rename in copies for stmt in map(rename, body1)),
        _assign(nxt, grown),
        _assign(acc_sum, update),
        _assign(acc_max, ast.Name(nxt, ast.Load())),
    ]
    if lanes > 1:
        assert isinstance(loop1.iter, ast.Call)
        begin, end, step = loop1.iter.args
        loop1.iter.args = [
            begin,
            end,
            ast.BinOp(left=step, op=ast.Mult(), right=ast.Constant(lanes)),
        ]
    sum_init = block[init_sum]
    rescale_final = _assign(acc_sum, _rescale(exp_fn, acc_sum, acc_max, reduced_max))
    rest = [s for s in between if s is not sum_init]
    head = [sum_init] if init_sum > i else []
    block[i : j + 1] = [*head, loop1, block[i + 1], *rest, rescale_final]
    return True


def _lanes(loop: ast.For, constants: Mapping[str, int]) -> int:
    """The trips of ``loop`` one trip of the folded loop takes: the largest
    power of two up to :data:`MAX_LANES` that divides its trip count, which
    its bounds must give (literals or ``constants``), so the lanes cover the
    same elements as the trips did, a partial last trip's bounds mask
    included."""
    assert isinstance(loop.iter, ast.Call)
    args = loop.iter.args
    if len(args) != 3:
        return 1
    values = [_int_value(arg, constants) for arg in args]
    if any(v is None for v in values):
        return 1
    begin, end, step = values
    assert begin is not None and end is not None and step is not None
    if step <= 0 or end <= begin:
        return 1
    trips = -(-(end - begin) // step)
    lanes = MAX_LANES
    while lanes > 1 and trips % lanes:
        lanes //= 2
    return lanes


def _long_rows(
    loop: ast.For,
    body: list[ast.stmt],
    constants: Mapping[str, int],
    element_bytes: Mapping[str, int],
) -> bool:
    """Whether the rows ``loop`` reduces are longer than :data:`ROW_BYTES`:
    its bounds (literals or ``constants``) times the widest element of the
    tensors ``body`` loads.  False where either is unknown."""
    assert isinstance(loop.iter, ast.Call)
    if len(loop.iter.args) < 2:
        return False
    begin, end = (_int_value(arg, constants) for arg in loop.iter.args[:2])
    widths = [
        element_bytes[n.id]
        for call in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(call, ast.Call)
        and ast.unparse(call.func) == "tl.load"
        and call.args
        for n in ast.walk(call.args[0])
        if isinstance(n, ast.Name) and n.id in element_bytes
    ]
    if begin is None or end is None or not widths:
        return False
    return (end - begin) * max(widths) > ROW_BYTES


def _int_value(node: ast.expr, constants: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


class _Lane(ast.NodeTransformer):
    """Rewrites a node of a loop body for one lane: the loop's target
    advanced by the lane's steps and each name the body assigns renamed;
    lane 0 keeps the body's own names."""

    def __init__(
        self, loop: ast.For, body: list[ast.stmt], lane: int, taken: set[str]
    ) -> None:
        assert isinstance(loop.iter, ast.Call)
        self.target = next(iter(_target_names(loop)))
        self.offset: ast.expr | None = None
        self.names: dict[str, str] = {}
        if lane:
            self.offset = ast.BinOp(
                left=ast.Name(self.target, ast.Load()),
                op=ast.Add(),
                right=ast.BinOp(
                    left=ast.Constant(lane), op=ast.Mult(), right=loop.iter.args[2]
                ),
            )
            self.names = {n: _fresh(f"{n}_{lane}", taken) for n in _assigned(body)}

    def __call__(self, node: _N) -> _N:
        return cast("_N", self.visit(copy.deepcopy(node)))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.names:
            return ast.Name(self.names[node.id], node.ctx)
        if (
            self.offset is not None
            and node.id == self.target
            and isinstance(node.ctx, ast.Load)
        ):
            return copy.deepcopy(self.offset)
        return node


def _max_update(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """(acc, value) of ``acc = c10.metal.max(acc, value)``."""
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    call = stmt.value
    if (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "c10.metal.max"
        and len(call.args) == 2
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == target
    ):
        return target, call.args[1]
    return None


def _sum_update(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """(acc, value) of ``acc = acc + value`` or ``acc = value + acc``."""
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    add = stmt.value
    if not (isinstance(add, ast.BinOp) and isinstance(add.op, ast.Add)):
        return None
    if isinstance(add.left, ast.Name) and add.left.id == target:
        return target, add.right
    if isinstance(add.right, ast.Name) and add.right.id == target:
        return target, add.left
    return None


def _reduced(stmt: ast.stmt, acc: str, collective: str) -> str | None:
    """The target of ``target = [cast] helion_red.<collective>(..., [cast]
    acc, ...)``, ``acc`` its third argument, or of ``target = [cast] acc``
    (a reduction one thread runs)."""
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    value = _uncast(stmt.value)
    if isinstance(value, ast.Name):
        return target if value.id == acc else None
    if (
        isinstance(value, ast.Call)
        and ast.unparse(value.func) == f"{REDUCTION_NAMESPACE}.{collective}"
        and len(value.args) >= 3
        and not value.keywords
    ):
        arg = _uncast(value.args[2])
        others = [a for k, a in enumerate(value.args) if k != 2]
        if (
            isinstance(arg, ast.Name)
            and arg.id == acc
            and acc not in {n for a in others for n in _reads(a)}
        ):
            return target
    return None


def _init(block: list[ast.stmt], before: int, name: str, value: float) -> int | None:
    """The index of the last statement of ``block`` before ``before`` that
    assigns ``name``, when it is ``name = value``, ``value`` a float
    literal."""
    for k in range(before - 1, -1, -1):
        stmt = block[k]
        if name in _assigned([stmt]):
            if isinstance(stmt, ast.Assign) and _target(stmt) == name:
                return k if _is_literal(stmt.value, value) else None
            return None
    return None


def _inline(body: list[ast.stmt], node: ast.expr) -> ast.expr | None:
    """``node`` with each name ``body`` assigns replaced by its value,
    recursively; None when a statement of ``body`` is not ``name = value``,
    or when the inlined tree would pass :data:`MAX_INLINED_NODES` (a body
    that reuses an intermediate doubles its tree at each reuse)."""
    env: dict[str, ast.expr] = {}
    sizes: dict[str, int] = {}

    def size(value: ast.expr) -> int:
        return sum(
            sizes.get(n.id, 1)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            else 1
            for n in ast.walk(value)
        )

    for stmt in body:
        target = _target(stmt)
        if target is None:
            return None
        assert isinstance(stmt, ast.Assign)
        sizes[target] = size(stmt.value)
        if sizes[target] > MAX_INLINED_NODES:
            return None
        env[target] = _substitute(stmt.value, env)
    if size(node) > MAX_INLINED_NODES:
        return None
    return _substitute(node, env)


def _shallow(body: list[ast.stmt], node: ast.expr) -> ast.expr:
    """``node`` with the names it is, through casts, replaced by their values
    in ``body`` while those are names or selects: the first body's own
    spelling of its select, or the name of its value."""
    defs = {}
    for stmt in body:
        target = _target(stmt)
        assert target is not None and isinstance(stmt, ast.Assign)
        defs[target] = stmt.value
    node = _uncast(node)
    while isinstance(node, ast.Name) and node.id in defs:
        value = _uncast(defs[node.id])
        if not isinstance(value, (ast.Name, ast.IfExp)):
            break
        node = value
    return node


def _substitute(node: ast.expr, env: dict[str, ast.expr]) -> ast.expr:
    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if isinstance(node.ctx, ast.Load) and node.id in env:
                return copy.deepcopy(env[node.id])
            return node

    return Sub().visit(copy.deepcopy(node))


def _select(
    node: ast.expr, is_other: Callable[[ast.expr], bool]
) -> tuple[ast.expr | None, ast.expr]:
    """(c, v) of ``v if c else other`` (``is_other(other)``), else (None,
    node)."""
    if isinstance(node, ast.IfExp) and is_other(node.orelse):
        return node.test, node.body
    return None, node


def _pure_assign(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` is ``name = value`` whose calls only read memory, cast
    or do Metal math."""
    if _target(stmt) is None:
        return False
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func not in _PURE_CALLS and not func.startswith(_PURE_PREFIXES):
                return False
        elif isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield)):
            return False
    return True


def _target_names(loop: ast.For) -> set[str]:
    return {n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name)}


def _rescale(
    exp_fn: ast.expr, s: str, a: str, b: str, *, guarded: bool = False
) -> ast.expr:
    """Keep a sum at the same maximum, otherwise rescale it to the new one.

    With a guarded center, -inf elements contributed zero already. Keep
    multiplying a NaN sum by the scale even when a fast max skipped a NaN.
    """
    return _parse_expr(
        "S if A == B else S * EXP(A - B)"
        if guarded
        else "S if A == B else (static_cast(float, 0) if A == float('-inf') "
        "else S * EXP(A - B))",
        S=ast.Name(s, ast.Load()),
        A=ast.Name(a, ast.Load()),
        B=ast.Name(b, ast.Load()),
        EXP=exp_fn,
    )


def _sub(exp_fn: ast.expr, value: ast.expr, ref: ast.expr) -> ast.expr:
    return ast.Call(
        func=copy.deepcopy(exp_fn),
        args=[ast.BinOp(left=copy.deepcopy(value), op=ast.Sub(), right=ref)],
        keywords=[],
    )


def _call(func: str, *args: ast.expr) -> ast.expr:
    return ast.Call(func=_parse_expr(func), args=list(args), keywords=[])


def _uncast(node: ast.expr) -> ast.expr:
    """``node`` without ``static_cast(float, ...)`` or ``float(...)``
    wrappers."""
    while isinstance(node, ast.Call) and not node.keywords:
        func = ast.unparse(node.func)
        if (
            func == "static_cast"
            and len(node.args) == 2
            and ast.unparse(node.args[0]) == "float"
        ):
            node = node.args[1]
        elif func == "float" and len(node.args) == 1 and not _is_inf_call(node):
            node = node.args[0]
        else:
            break
    return node


def _is_inf_call(node: ast.expr) -> bool:
    """Whether ``node`` is ``float('-inf')`` or ``float('inf')``."""
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value in ("-inf", "inf")
    )


def _is_literal(node: ast.expr, value: float) -> bool:
    """Whether ``node`` is a float literal of ``value`` (through casts)."""
    return _literal(_uncast(node)) == value


def _literal(node: ast.expr) -> float | None:
    """The number ``node`` spells: ``float('-inf')``, ``float('inf')``, or a
    numeric constant, negated or not; else None."""
    if isinstance(node, ast.Call) and _is_inf_call(node):
        arg = node.args[0]
        assert isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        return float(arg.value)
    sign = 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, -1.0
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return sign * node.value
    return None


def _is_neg_inf(node: ast.expr) -> bool:
    return _is_literal(node, float("-inf"))


def _is_zero(node: ast.expr) -> bool:
    return _is_literal(node, 0.0)


def _read_after(
    block: list[ast.stmt], k: int, root: ast.Module, reads: collections.Counter[str]
) -> set[str]:
    """Names some code may read after ``block[k]`` before assigning them.
    In an outer loop, the next trip runs the statements before ``block[k]``
    too, and the code after the outer loop reads what the last trip left;
    ``reads`` counts the names ``root`` reads."""
    after = _upward_exposed(block[k + 1 :])
    if block is not root.body:
        after |= _upward_exposed([*block[:k], *block[k + 1 :]])
        inside = collections.Counter(_reads(ast.Module(body=block, type_ignores=[])))
        after |= {n for n in reads if reads[n] != inside[n]}
    return after


def _upward_exposed(stmts: list[ast.stmt]) -> set[str]:
    """Names ``stmts`` may read before assigning them.  A loop's or an if's
    body reads what it reads before assigning it, and its assignments count
    for nothing after it, as it may not run."""
    seen: set[str] = set()
    exposed: set[str] = set()
    for s in stmts:
        if isinstance(s, (ast.For, ast.While, ast.If)):
            head = s.iter if isinstance(s, ast.For) else s.test
            exposed |= {*_reads(head)} - seen
            exposed |= (_upward_exposed(s.body) | _upward_exposed(s.orelse)) - seen
        else:
            exposed |= {*_reads(s)} - seen
            seen |= _assigned([s])
    return exposed


def _fresh(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    taken.add(name)
    return name


def _assign(name: str, value: ast.expr) -> ast.stmt:
    return ast.Assign(
        targets=[ast.Name(name, ast.Store())], value=copy.deepcopy(value), lineno=0
    )


def _parse_expr(src: str, **subs: ast.expr) -> ast.expr:
    tree = ast.parse(src, mode="eval").body

    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(subs[node.id]) if node.id in subs else node

    return Sub().visit(tree)


def defer_online_softmax(
    stmts: list[ast.stmt],
    params: Iterable[str],
    element_types: Mapping[str, str] = types.MappingProxyType({}),
    constants: Mapping[str, int] = _NO_CONSTANTS,
) -> list[ast.stmt]:
    """``stmts`` with each tile loop's online softmax kept per thread.

    A loop over tiles can run the online softmax itself: each trip reduces
    its tile's max across the threads, grows the running max ``m`` by it,
    rescales the running sum ``d`` and adds the tile's exp-sum against the
    new max, reduced across the threads too::

        for offset in tl.range(begin, end, step):
            m_copy = m
            d_copy = d
            part = float(float("-inf"))
            for lane in range(lanes):
                ...
                part = c10.metal.max(part, static_cast(float, masked))
            tile_max = helion_red.group_max(
                site, scratch, static_cast(float, part), ...
            )
            local = static_cast(half, tile_max)
            v_0 = static_cast(float, local)
            grown = c10.metal.max(m_copy, v_0)
            v_2 = m_copy - grown
            v_3 = metal.fast.exp(v_2)
            v_4 = d_copy * v_3
            sub = grown[:, None]
            m = grown
            sums = float(0)
            for lane in range(lanes):
                ...
                v_6 = value - sub
                v_7 = metal.fast.exp(v_6)
                term = v_7 if mask else static_cast(float, 0)
                sums = sums + static_cast(float, term)
            tile_sum = helion_red.group_sum(
                site_1, scratch_1, static_cast(float, sums), ...
            )
            s = static_cast(float, tile_sum)
            d = v_4 + s

    Every trip then pays two collectives (shuffles, and above a SIMD group
    barriers) whose results only feed the next trip.  Each thread can keep
    its own running max and sum instead, rescaling its sum when its max
    grows, and the threads combine them once after the loop, as the looped
    softmax kernels of MLX and of the rolled fold above do::

        m_thread = float(float("-inf"))
        d_thread = float(0)
        m_first = float(float("-inf"))
        for offset in tl.range(begin, end, step):
            part = ...  # as before
            m_part = static_cast(float, static_cast(half, static_cast(float, part)))
            m_first = m_part if offset == begin else m_first
            grown = c10.metal.max(m_thread, m_part)
            v_4 = rescale(d_thread, m_thread, grown)
            sub = grown[:, None]
            m_thread = grown
            sums = ...  # as before, against sub
            d_thread = v_4 + static_cast(float, static_cast(float, sums))
        tile_max = helion_red.group_max(
            site, scratch, static_cast(float, m_thread), ...
        )
        local = static_cast(half, tile_max)
        v_0 = static_cast(float, local)
        d_thread = rescale(d_thread, m_thread, v_0)
        tile_sum = helion_red.group_sum(
            site_1, scratch_1, static_cast(float, d_thread), ...
        )
        s = static_cast(float, tile_sum)
        first = helion_red.group_max(site, scratch, static_cast(float, m_first), ...)
        grown_all = c10.metal.max(m, v_0)
        d = (
            nan
            if m == -inf and first == -inf
            else (d * exp(m - grown_all) + rescale(s, v_0, grown_all))
        )
        m = grown_all

    with ``rescale`` as in the fold, written with the loop's own exp; the
    code after the loop runs only when the loop ran (``begin < end``, as
    for :func:`.deferred_reduction.defer_group_reductions`), and each of its
    collectives starts with a barrier, so the max's scratch serves both of
    its own.  Each cast the tile max takes is monotone, so it commutes with
    the max, and a half or bfloat one must be exact on the max's elements
    (each of that type): then the thread's max takes it per trip with no
    rounding, the group max once.  ``m``
    and ``d`` end as before up to rounding: the same max, and the sum of the
    same terms, each against a max no larger than the group's and rescaled
    once, in another order.

    And with the special values the trips give, under the strict max that
    propagates NaNs (under ``fast_math``, whose max drops them, a NaN a
    thread's max skipped can drop with its sum, as that setting allows).
    As in the fold, a thread's sum against a max that has not moved, -inf
    included, keeps its terms (a NaN for an unmasked -inf under a -inf max),
    and a sum from a -inf max to a larger one drops to 0, as each of those
    terms is ``exp(-inf - larger)`` per trip; a NaN or +inf max carries
    through.  What ``d`` held before the loop is multiplied by ``exp(m -
    grown_all)``, as the trips' rescales multiply it, in one factor where
    they took one per growth: an infinite ``d`` carried in (which no trip
    makes) can come out NaN where that factor underflows and theirs did
    not.  Per trip, one more
    case makes ``d`` NaN: a first tile all -inf (or masked) under a ``m`` of
    -inf, whose ``exp(-inf - -inf)`` the later trips' rescales multiply but
    never drop, while each thread's own rescale from -inf drops it.
    ``m_first``, each thread's first tile max, and its group max ``first``
    after the loop give that case back.

    A second form starts at (-inf, 0) and subtracts zero in both
    exponentials while the running maximum is -inf. Every -inf prefix
    then adds zero. Each thread uses the same guard, and its initial
    state already matches the loop's. The group sum and max are final
    without tracking the first tile or combining with an incoming pair.

    Kept per thread, the max takes its maxima in another order, and which of
    -0 and +0 c10's max returns for a tie depends on it: every read of ``m``
    after the loop must discard that sign (:func:`_max_sign_unobserved`).

    Per trip the rewrite trades two collectives for a rescale of each
    thread's sum (an exp and a few selects), and after the loop it adds
    three collectives and the combine: a loop known (from literal bounds
    and the block sizes in ``constants``) to run fewer than
    :data:`MIN_DEFERRED_TRIPS` trips keeps its collectives, which cost no
    more.  A loop whose trips are not known is rewritten.

    The rewrite needs the loop to be a ``tl.range`` loop that carries ``m``
    and ``d`` (read through plain copies, each assigned once in the body,
    by the updates shown); the tile max's result to reach only the grown
    max, through casts to float, half or bfloat; the grown max to be read
    only by ``m``'s update, the rescale of ``d`` (``exp(m - grown)`` times
    ``d``) and one broadcast; the tile sum to add one term ``exp(t - sub)``
    (or ``exp(t - sub) if c else 0``) of that broadcast per element of the
    tile max, on the thread that took the element: ``t`` the element the
    max takes and ``c`` its mask (:func:`_sums_terms`), as both are only
    then sure to be the thread's own; and the tile sum's result to reach
    ``d``'s update only, through float casts.  No other statement of the
    loop reads ``m``, ``d``, their copies or the names the rewrite drops,
    and nothing after the loop reads a name it drops.
    """
    root = ast.Module(body=list(stmts), type_ignores=[])
    parameters = set(params)
    taken = {*parameters, *(n.id for n in ast.walk(root) if isinstance(n, ast.Name))}
    for block, loop in list(_loops(root.body)):
        trips = _static_trips(loop, constants)
        if trips is not None and trips < MIN_DEFERRED_TRIPS:
            continue
        pair = _online_pair(loop, root, element_types)
        if pair is None or not _max_sign_unobserved(root, loop, pair.carried_max):
            continue
        at = next(i for i, s in enumerate(block) if s is loop)
        if pair.guarded and not (
            at >= 2
            and _target(block[at - 2]) == pair.carried_max
            and _is_neg_inf(_stmt_value(block, at - 2))
            and _target(block[at - 1]) == pair.carried_sum
            and _is_zero(_stmt_value(block, at - 1))
            and "HUGE_VALF" not in parameters
            and "HUGE_VALF" not in _assigned(root.body)
        ):
            continue
        before, after = _defer_pair(loop, pair, taken)
        block[at : at + 1] = [*before, loop, *after]
    return root.body


def _static_trips(loop: ast.For, constants: Mapping[str, int]) -> int | None:
    """The trips of the ``tl.range`` loop ``loop`` when its bounds are
    integer literals or ``constants``; else None."""
    if not (
        isinstance(loop.iter, ast.Call)
        and ast.unparse(loop.iter.func) == "tl.range"
        and not loop.iter.keywords
        and 1 <= len(loop.iter.args) <= 3
    ):
        return None
    found = [_int_value(arg, constants) for arg in loop.iter.args]
    values = [v for v in found if v is not None]
    if len(values) != len(found):
        return None
    begin, end, step = (
        (0, values[0], 1)
        if len(values) == 1
        else (values[0], values[1], values[2] if len(values) == 3 else 1)
    )
    if step <= 0:
        return None
    return max(0, -(-(end - begin) // step))


@dataclasses.dataclass(frozen=True)
class _OnlinePair:
    """What :func:`_online_pair` found in a loop body (indices into it)."""

    max_at: int
    max_call: ast.Call
    max_chain: list[int]
    max_value: str
    grow_at: int
    grown: str
    max_copy: str
    carried_max: str
    carry_at: int
    scale_at: tuple[int, int]
    exp_fn: ast.expr
    rescaled_at: int
    sum_at: int
    sum_call: ast.Call
    sum_chain: list[int]
    sum_value: str
    update_at: int
    carried_sum: str
    guarded: bool


#: The casts the tile max may take on its way to the grown max: monotone, so
#: they commute with a max.
_MAX_CASTS = frozenset({"float", "half", "bfloat"})


def _cast_of(node: ast.expr, types: frozenset[str]) -> ast.expr | None:
    """``x`` of ``static_cast(T, x)`` (``T`` in ``types``) or ``float(x)``."""
    if not isinstance(node, ast.Call) or node.keywords:
        return None
    func = ast.unparse(node.func)
    if func == "static_cast" and len(node.args) == 2:
        if ast.unparse(node.args[0]) in types:
            return node.args[1]
    elif func == "float" and len(node.args) == 1 and not _is_inf_call(node):
        return node.args[0]
    return None


def _casts_of(node: ast.expr, types: frozenset[str]) -> ast.expr | None:
    """``x`` of one or more nested :func:`_cast_of` casts of ``x`` (a bfloat
    max is written ``static_cast(bfloat, static_cast(float, m))``)."""
    inner = _cast_of(node, types)
    while inner is not None and (deeper := _cast_of(inner, types)) is not None:
        inner = deeper
    return inner


def _strip_same_type(node: ast.expr) -> ast.expr:
    """``node`` without ``static_cast(float, ...)``, ``float(...)`` and
    ``static_cast(decltype(...), ...)`` wrappers, which the walker puts on a
    ``c10.metal.max`` of floats."""
    while True:
        inner = _cast_of(node, frozenset({"float"}))
        if inner is None and (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "static_cast"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Call)
            and ast.unparse(node.args[0].func) == "decltype"
        ):
            inner = node.args[1]
        if inner is None:
            return node
        node = inner


def _group_call_of(node: ast.expr, collective: str) -> ast.Call | None:
    """The ``helion_red.<collective>(...)`` call ``node`` is, through float,
    half or bfloat casts."""
    while True:
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == f"{REDUCTION_NAMESPACE}.{collective}"
            and len(node.args) >= 3
            and not node.keywords
        ):
            return node
        inner = _cast_of(node, _MAX_CASTS)
        if inner is None:
            return None
        node = inner


def _online_pair(
    loop: ast.For, root: ast.Module, element_types: Mapping[str, str]
) -> _OnlinePair | None:
    """The online softmax :func:`defer_online_softmax` rewrites in ``loop``,
    if it has one."""
    if (
        loop.orelse
        or not _ascending_range(loop)
        or not isinstance(loop.iter, ast.Call)
        or ast.unparse(loop.iter.func) != "tl.range"
    ):
        return None
    body = loop.body
    everywhere = collections.Counter(_reads(root))
    inside = collections.Counter(n for s in body for n in _reads(s))

    def readers(name: str) -> list[int]:
        """The body statements reading ``name``, when nothing outside the
        loop reads it; else None (as an empty list never matches)."""
        if everywhere[name] != inside[name]:
            return []
        return [j for j, s in enumerate(body) if name in _reads(s)]

    def assigns(name: str) -> list[int]:
        return [j for j, s in enumerate(body) if name in _assigned([s])]

    def value(j: int) -> ast.expr | None:
        stmt = body[j]
        return stmt.value if _target(stmt) is not None else None  # type: ignore[union-attr]

    def resolve(name: str, at: int) -> str:
        """The name ``name`` holds at statement ``at``: followed back through
        the plain copies the body makes before it, to a name the body does
        not assign before it."""
        while True:
            earlier = [j for j in assigns(name) if j < at]
            if not earlier:
                return name
            j = earlier[-1]
            v = value(j)
            if not isinstance(v, ast.Name):
                return name
            name, at = v.id, j

    def chain(
        start: str, at: int, types: frozenset[str]
    ) -> tuple[list[int], str] | None:
        """The statements ``x = cast(start)``, ``y = cast(x)``, ... after
        ``at``, each name read only by the next: their indices and the last
        name (``start`` itself when no cast follows)."""
        links: list[int] = []
        name = start
        while True:
            uses = readers(name)
            if len(uses) != 1 or uses[0] <= at:
                return None
            j = uses[0]
            v = value(j)
            inner = _casts_of(v, types) if v is not None else None
            if inner is None or not (isinstance(inner, ast.Name) and inner.id == name):
                return links, name
            links.append(j)
            target = _target(body[j])
            assert target is not None
            name, at = target, j

    for max_at in range(len(body)):
        v = value(max_at)
        max_call = _group_call_of(v, GROUP_MAX) if v is not None else None
        if max_call is None:
            continue
        found = _match_pair(
            body,
            max_at,
            max_call,
            readers,
            assigns,
            value,
            resolve,
            chain,
            element_types,
        )
        if found is not None:
            return found
    return None


def _guarded_center(
    body: list[ast.stmt],
    grown: str,
    grow_at: int,
    readers: Callable[[str], list[int]],
    assigns: Callable[[str], list[int]],
    value: Callable[[int], ast.expr | None],
) -> str | None:
    """The two statements choosing zero for a -inf maximum, emitted for
    torch.where(grown == float("-inf"), 0.0, grown). The comparison and
    center stay in the thread loop. Neither may escape it.
    """

    def literal(node: ast.expr, at: int, spelling: str) -> bool:
        if not isinstance(node, ast.Name):
            return False
        defs = assigns(node.id)
        if len(defs) != 1 or defs[0] >= at:
            return False
        expr = value(defs[0])
        return expr is not None and ast.unparse(expr) == spelling

    for j in readers(grown):
        cond = value(j)
        pred = _target(body[j])
        if not (
            grow_at < j
            and pred is not None
            and assigns(pred) == [j]
            and isinstance(cond, ast.Compare)
            and isinstance(cond.left, ast.Name)
            and cond.left.id == grown
            and len(cond.ops) == 1
            and isinstance(cond.ops[0], ast.Eq)
            and literal(cond.comparators[0], j, "-HUGE_VALF")
        ):
            continue
        uses = readers(pred)
        if len(uses) != 1 or uses[0] <= j:
            return None
        k = uses[0]
        select = value(k)
        center = _target(body[k])
        if (
            center is not None
            and assigns(center) == [k]
            and isinstance(select, ast.IfExp)
            and isinstance(select.test, ast.Name)
            and select.test.id == pred
            and literal(select.body, k, "float(0.0)")
            and isinstance(select.orelse, ast.Name)
            and select.orelse.id == grown
            and all(r > k for r in readers(center))
        ):
            return center
    return None


def _match_pair(
    body: list[ast.stmt],
    max_at: int,
    max_call: ast.Call,
    readers: Callable[[str], list[int]],
    assigns: Callable[[str], list[int]],
    value: Callable[[int], ast.expr | None],
    resolve: Callable[[str, int], str],
    chain: Callable[[str, int, frozenset[str]], tuple[list[int], str] | None],
    element_types: Mapping[str, str],
) -> _OnlinePair | None:
    """:func:`_online_pair` for the tile max at ``body[max_at]``."""
    loop_names = _assigned(body)
    others = [a for k, a in enumerate(max_call.args) if k != 2]
    if {n for a in others for n in _reads(a)} & loop_names:
        return None
    result = _target(body[max_at])
    assert result is not None
    found = chain(result, max_at, _MAX_CASTS)
    if found is None:
        return None
    max_chain, max_value = found
    # The grown max: c10.metal.max of a copy of the carried max and the tile's.
    grow_uses = readers(max_value)
    if len(grow_uses) != 1:
        return None
    grow_at = grow_uses[0]
    grow = value(grow_at)
    if not (
        isinstance(grow, ast.Call)
        and ast.unparse(grow.func) == "c10.metal.max"
        and len(grow.args) == 2
        and not grow.keywords
    ):
        return None
    a, b = (_strip_same_type(arg) for arg in grow.args)
    if isinstance(b, ast.Name) and b.id == max_value and isinstance(a, ast.Name):
        copy_name = a.id
    elif isinstance(a, ast.Name) and a.id == max_value and isinstance(b, ast.Name):
        copy_name = b.id
    else:
        return None
    grown = _target(body[grow_at])
    assert grown is not None
    carried_max = resolve(copy_name, grow_at)
    if carried_max in {grown, max_value} or len(assigns(grown)) != 1:
        return None
    # The running max always carries the original value. Optionally both
    # exponentials subtract a center guarded against -inf.
    guard = _guarded_center(body, grown, grow_at, readers, assigns, value)
    center = grown if guard is None else guard
    carries = assigns(carried_max)
    if len(carries) != 1:
        return None
    carry_at = carries[0]
    carry = value(carry_at)
    if not isinstance(carry, ast.Name) or carry.id != grown:
        return None
    if guard is not None and len(readers(grown)) != 3:
        return None  # only the comparison, the select, and the carry
    scale_sub = None
    broadcasts: list[str] = []
    for j in readers(center):
        if j in (grow_at, carry_at):
            continue
        v = value(j)
        target = _target(body[j])
        if (
            isinstance(v, ast.BinOp)
            and isinstance(v.op, ast.Sub)
            and isinstance(v.right, ast.Name)
            and v.right.id == center
            and isinstance(v.left, ast.Name)
            and resolve(v.left.id, j) == carried_max
            and scale_sub is None
        ):
            scale_sub = j
        elif (
            isinstance(v, ast.Subscript)
            and isinstance(v.value, ast.Name)
            and v.value.id == center
            and all(
                isinstance(e, ast.Slice)
                or (isinstance(e, ast.Constant) and e.value is None)
                for e in (v.slice.elts if isinstance(v.slice, ast.Tuple) else [v.slice])
            )
        ) or isinstance(v, ast.Name):
            assert target is not None
            broadcasts.append(target)
        else:
            return None
    if scale_sub is None:
        return None
    # exp(m - center) times a copy of d.
    sub_target = _target(body[scale_sub])
    assert sub_target is not None
    uses = readers(sub_target)
    if len(uses) != 1:
        return None
    exp_at = uses[0]
    exp_call = value(exp_at)
    if not (
        isinstance(exp_call, ast.Call)
        and ast.unparse(exp_call.func) in _EXPS
        and len(exp_call.args) == 1
        and not exp_call.keywords
        and isinstance(exp_call.args[0], ast.Name)
        and exp_call.args[0].id == sub_target
    ):
        return None
    scale = _target(body[exp_at])
    assert scale is not None
    uses = readers(scale)
    if len(uses) != 1:
        return None
    rescaled_at = uses[0]
    product = value(rescaled_at)
    if not (isinstance(product, ast.BinOp) and isinstance(product.op, ast.Mult)):
        return None
    if isinstance(product.right, ast.Name) and product.right.id == scale:
        d_copy = product.left
    elif isinstance(product.left, ast.Name) and product.left.id == scale:
        d_copy = product.right
    else:
        return None
    if not isinstance(d_copy, ast.Name):
        return None
    carried_sum = resolve(d_copy.id, rescaled_at)
    rescaled = _target(body[rescaled_at])
    assert rescaled is not None
    # d = rescaled + tile sum, the tile sum through float casts.
    uses = readers(rescaled)
    if len(uses) != 1:
        return None
    update_at = uses[0]
    update = value(update_at)
    if not (
        _target(body[update_at]) == carried_sum
        and isinstance(update, ast.BinOp)
        and isinstance(update.op, ast.Add)
        and assigns(carried_sum) == [update_at]
        and carried_sum not in {carried_max, grown}
    ):
        return None
    if isinstance(update.left, ast.Name) and update.left.id == rescaled:
        sum_value_node = update.right
    elif isinstance(update.right, ast.Name) and update.right.id == rescaled:
        sum_value_node = update.left
    else:
        return None
    if not isinstance(sum_value_node, ast.Name):
        return None
    sum_value = sum_value_node.id
    sum_at = sum_call = None
    sum_chain: list[int] = []
    name = sum_value
    while True:
        defs = assigns(name)
        if len(defs) != 1 or defs[0] >= update_at:
            return None
        j = defs[0]
        v = value(j)
        if v is None:
            return None
        call = _group_call_of(v, GROUP_SUM)
        if call is not None:
            if _uncast(v) is not call:
                return None
            sum_at, sum_call = j, call
            break
        inner = _cast_of(v, frozenset({"float"}))
        if not isinstance(inner, ast.Name) or len(readers(name)) != 1:
            return None
        sum_chain.insert(0, j)
        name = inner.id
    if len(readers(_target(body[sum_at]))) != 1:  # type: ignore[arg-type]
        return None
    others = [a for k, a in enumerate(sum_call.args) if k != 2]
    if {n for a in others for n in _reads(a)} & _assigned(body):
        return None
    # The tile sum adds a term exp(t - b) [if c else 0] per element of the
    # tile max, for the one broadcast b, which nothing else reads.
    # Both collectives reduce over the same threads.
    if [ast.dump(a) for a in max_call.args[3:]] != [
        ast.dump(a) for a in sum_call.args[3:]
    ]:
        return None
    # The casts the tile max takes on the way to the grown max.
    narrowed = _cast_types(_stmt_value(body, max_at), max_call)
    for j in max_chain:
        narrowed |= _cast_types(cast("ast.Assign", body[j]).value, None)
    narrowed -= {"float"}
    if not _sums_terms(
        body,
        max_at,
        max_call,
        sum_at,
        sum_call,
        broadcasts,
        readers,
        narrowed,
        element_types,
    ):
        return None
    # No other statement reads m, d or their copies.
    copies = {carried_max, carried_sum}
    changed = True
    while changed:
        changed = False
        for j, stmt in enumerate(body):
            v = value(j)
            target = _target(stmt)
            if (
                isinstance(v, ast.Name)
                and v.id in copies
                and target is not None
                and target not in copies
                and j != carry_at
            ):
                copies.add(target)
                changed = True
    if any(not readers(c) and c not in {carried_max, carried_sum} for c in copies):
        # A copy read after the loop (or never): it would see other values.
        return None
    allowed = {grow_at, scale_sub, rescaled_at, carry_at, update_at}
    for j, stmt in enumerate(body):
        if j in allowed:
            continue
        v = value(j)
        if isinstance(v, ast.Name) and v.id in copies and _target(stmt) in copies:
            continue
        if copies & {*_reads(stmt)}:
            return None
    # Each value is assigned before it is read (codegen orders the rest).
    for chain_order in (
        [max_at, *max_chain, grow_at, scale_sub, exp_at, rescaled_at, update_at],
        [grow_at, sum_at, *sum_chain, update_at],
        [grow_at, carry_at],
    ):
        if chain_order != sorted(chain_order):
            return None
    assert isinstance(exp_call, ast.Call)
    return _OnlinePair(
        max_at=max_at,
        max_call=max_call,
        max_chain=max_chain,
        max_value=max_value,
        grow_at=grow_at,
        grown=grown,
        max_copy=copy_name,
        carried_max=carried_max,
        carry_at=carry_at,
        scale_at=(scale_sub, exp_at),
        exp_fn=exp_call.func,
        rescaled_at=rescaled_at,
        sum_at=sum_at,
        sum_call=sum_call,
        sum_chain=sum_chain,
        sum_value=sum_value,
        update_at=update_at,
        carried_sum=carried_sum,
        guarded=guard is not None,
    )


def _sums_terms(
    body: list[ast.stmt],
    max_at: int,
    max_call: ast.Call,
    sum_at: int,
    sum_call: ast.Call,
    broadcasts: list[str],
    readers: Callable[[str], list[int]],
    narrowed: set[str],
    element_types: Mapping[str, str],
) -> bool:
    """Whether the tile sum at ``body[sum_at]`` adds one term ``exp(t - b)``
    (or ``exp(t - b) if c else 0``) per element of the tile max at
    ``body[max_at]``, on the same thread: ``b`` the one broadcast of the
    grown max, ``t`` the element the max takes (through float casts) and
    ``c`` the mask it takes it under, as :class:`_Spelling` spells them.

    The max takes its elements directly (one per thread) or through a lane
    partial that starts at -inf and that a lane loop maxes them into; the
    sum takes its terms in the same kind of place, directly or through a
    lane partial that starts at 0, in a lane loop over the same lanes after
    the max's.  Each name of the term's chain (``x = t - b``, ``e =
    exp(x)``, the select) is read by the next alone, and nothing after the
    loop reads one.  A half or bfloat cast the tile max takes (``narrowed``)
    must be exact on its elements: each a load of a tensor of that type
    (``element_types``), so the thread's max of them takes it exactly too."""
    if len(broadcasts) != 1 or not readers(broadcasts[0]):
        return False
    sites = _read_sites(body, broadcasts[0])
    if sites is None or len(sites) != 1:
        return False
    ((lane, at),) = sites
    block = body if lane is None else cast("ast.For", body[lane]).body

    def next_reader(name: str, after: int) -> int | None:
        """The one statement of the term's block after ``after`` that reads
        ``name``, if nothing else does."""
        found = _read_sites(body, name)
        if (
            found is None
            or len(found) != 1
            or found[0][0] != lane
            or found[0][1] <= after
            or not readers(name)
        ):
            return None
        return found[0][1]

    def assign_value(k: int | None) -> ast.expr | None:
        if k is None or _target(block[k]) is None:
            return None
        return cast("ast.Assign", block[k]).value

    diff = assign_value(at)
    if not (
        isinstance(diff, ast.BinOp)
        and isinstance(diff.op, ast.Sub)
        and isinstance(diff.right, ast.Name)
        and diff.right.id == broadcasts[0]
        and broadcasts[0] not in _reads(diff.left)
    ):
        return False
    t = diff.left
    exp_at = next_reader(cast("str", _target(block[at])), at)
    exp_call = assign_value(exp_at)
    if not (
        exp_at is not None
        and isinstance(exp_call, ast.Call)
        and ast.unparse(exp_call.func) in _EXPS
        and len(exp_call.args) == 1
        and not exp_call.keywords
        and isinstance(exp_call.args[0], ast.Name)
        and exp_call.args[0].id == _target(block[at])
    ):
        return False
    term = cast("str", _target(block[exp_at]))
    sink_at = next_reader(term, exp_at)
    c: ast.expr | None = None
    c_at = sink_at
    select = assign_value(sink_at)
    if (
        sink_at is not None
        and isinstance(select, ast.IfExp)
        and _is_zero(select.orelse)
        and isinstance(chosen := _uncast(select.body), ast.Name)
        and chosen.id == term
        and term not in _reads(select.test)
    ):
        c = select.test
        term = cast("str", _target(block[sink_at]))
        sink_at = next_reader(term, sink_at)
    if sink_at is None:
        return False
    operand = _uncast(sum_call.args[2])
    if not isinstance(operand, ast.Name):
        return False
    if lane is None:
        # One term per thread: the sum's own operand.
        if sink_at != sum_at or operand.id != term:
            return False
    else:
        # A lane partial: ``p = float(0)``, then ``p = p + term`` in the
        # term's lane loop, read by nothing but its update and the sum.
        found = _sum_update(block[sink_at])
        partial = operand.id
        if (
            not readers(partial)
            or found is None
            or found[0] != partial
            or not (isinstance(v := _uncast(found[1]), ast.Name) and v.id == term)
            or not _lane_partial(body, partial, lane, sink_at, sum_at, _is_zero)
        ):
            return False
    # The max's element and where the max takes it.
    element: ast.expr = max_call.args[2]
    max_site: _Site = (None, max_at)
    partial_max = _uncast(element)
    if isinstance(partial_max, ast.Name):
        updates = [
            (j, k)
            for j, stmt in enumerate(body)
            if _is_lane_loop(stmt)
            for k, inner in enumerate(cast("ast.For", stmt).body)
            if _target(inner) == partial_max.id
        ]
        if updates:
            if len(updates) != 1:
                return False
            ((j1, k1),) = updates
            update = cast("ast.Assign", cast("ast.For", body[j1]).body[k1]).value
            if not (
                readers(partial_max.id)
                and isinstance(update, ast.Call)
                and ast.unparse(update.func) == "c10.metal.max"
                and len(update.args) == 2
                and not update.keywords
                and _lane_partial(body, partial_max.id, j1, k1, max_at, _is_neg_inf)
            ):
                return False
            a, b = update.args
            if isinstance(a, ast.Name) and a.id == partial_max.id:
                element = b
            elif isinstance(b, ast.Name) and b.id == partial_max.id:
                element = a
            else:
                return False
            if partial_max.id in _reads(element):
                return False
            max_site = (j1, k1)
    # Both in lanes of loops over the same lanes (the max's first), or
    # both one per thread.
    if (lane is None) != (max_site[0] is None):
        return False
    if lane is not None:
        j1 = cast("int", max_site[0])
        loop1 = cast("ast.For", body[j1])
        loop2 = cast("ast.For", body[lane])
        if not (
            j1 < lane
            and ast.dump(loop1.target) == ast.dump(loop2.target)
            and ast.dump(loop1.iter) == ast.dump(loop2.iter)
        ):
            return False
    spelling = _Spelling(body, frozenset(element_types))
    spelled = spelling.spell(element, max_site)
    t_spelled = spelling.spell(t, (lane, at))
    c_spelled = spelling.spell(c, (lane, cast("int", c_at))) if c is not None else None
    if spelled is None or t_spelled is None or (c is not None and c_spelled is None):
        return False
    max_cond, max_value = _select(_uncast(spelled), _is_neg_inf_cast)
    if narrowed:
        whole = _Spelling(body, frozenset(element_types), stable=True).spell(
            element, max_site
        )
        if whole is None:
            return False
        _, loaded = _select(_uncast(whole), _is_neg_inf_cast)
        if narrowed != {_element_type(loaded, element_types)}:
            return False
    return ast.dump(_uncast(max_value)) == ast.dump(_uncast(t_spelled)) and (
        ast.dump(max_cond) if max_cond is not None else None
    ) == (ast.dump(c_spelled) if c_spelled is not None else None)


def _element_type(node: ast.expr, element_types: Mapping[str, str]) -> str | None:
    """The type of the element ``node`` spells, through float casts: that of
    a cast to it, or of the tensor a load reads; None for anything else."""
    node = _uncast(node)
    if not isinstance(node, ast.Call):
        return None
    func = ast.unparse(node.func)
    if func == "static_cast" and len(node.args) == 2 and not node.keywords:
        return ast.unparse(node.args[0])
    if func == "tl.load" and node.args:
        return element_types.get(pointer_base(node.args[0]) or "")
    return None


def _stmt_value(body: list[ast.stmt], j: int) -> ast.expr:
    return cast("ast.Assign", body[j]).value


def _cast_types(node: ast.expr, until: ast.expr | None) -> set[str]:
    """The types of the casts wrapped around ``until`` (or, for None, around
    whatever the casts end at) in ``node``: ``static_cast(T, ...)`` and
    ``float(...)``."""
    found: set[str] = set()
    while node is not until:
        if not isinstance(node, ast.Call) or node.keywords:
            break
        func = ast.unparse(node.func)
        if func == "static_cast" and len(node.args) == 2:
            found.add(ast.unparse(node.args[0]))
            node = node.args[1]
        elif func == "float" and len(node.args) == 1 and not _is_inf_call(node):
            found.add("float")
            node = node.args[0]
        else:
            break
    return found


#: A statement of a tile body: (the index of its lane loop in the body, or
#: None for the body itself; its index in that block).
_Site = tuple[int | None, int]


def _is_lane_loop(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` is a lane loop ``for v in range(...)``."""
    return (
        isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and ast.unparse(stmt.iter.func) == "range"
        and not stmt.orelse
    )


def _read_sites(body: list[ast.stmt], name: str) -> list[_Site] | None:
    """The statements of the tile body ``body`` and of its lane loops that
    read ``name``; None when another statement reads it (a loop header, a
    nested block)."""
    sites: list[_Site] = []
    for j, stmt in enumerate(body):
        if _is_lane_loop(stmt):
            loop = cast("ast.For", stmt)
            if name in _reads(loop.iter):
                return None
            for k, inner in enumerate(loop.body):
                if name in _reads(inner):
                    if not isinstance(inner, (ast.Assign, ast.Expr)):
                        return None
                    sites.append((j, k))
        elif name in _reads(stmt):
            if not isinstance(stmt, (ast.Assign, ast.Expr)):
                return None
            sites.append((None, j))
    return sites


def _lane_partial(
    body: list[ast.stmt],
    name: str,
    lane: int,
    update_at: int,
    reduce_at: int,
    is_init: Callable[[ast.expr], bool],
) -> bool:
    """Whether ``name`` is a lane partial: set to its identity (``is_init``)
    in the tile body before the lane loop ``body[lane]``, updated at
    ``update_at`` of that loop alone, and read by nothing but its update and
    the collective at ``body[reduce_at]``."""
    defs = [j for j, stmt in enumerate(body) if name in _assigned([stmt])]
    if len(defs) != 2 or defs[1] != lane:
        return False
    init = body[defs[0]]
    loop = cast("ast.For", body[lane])
    return (
        _target(init) == name
        and is_init(cast("ast.Assign", init).value)
        and [k for k, s in enumerate(loop.body) if name in _assigned([s])]
        == [update_at]
        and _read_sites(body, name) == [(lane, update_at), (None, reduce_at)]
        and reduce_at > lane
    )


def _is_neg_inf_cast(node: ast.expr) -> bool:
    """Whether ``node`` is -inf through float, half or bfloat casts."""
    inner = _casts_of(node, _MAX_CASTS)
    return _is_neg_inf(inner if inner is not None else node)


class _Spelling:
    """Expressions of a tile body spelled through its assignments, to tell
    whether a term a tile sum adds is of the element its tile max takes.

    A name is replaced by its value where one statement assigns it before
    the use: in the use's lane body, or else in the tile body itself.  A
    lane array's element is the value its one put stored, in a lane loop
    over the same lanes, at the same lane.  A read of device memory (a load,
    or a scalar tensor's ``t[0]``) is spelled whole when no statement of the
    body can write memory (then two reads of one spelling read one value);
    otherwise each is a name of its own.  Names the
    tile body never assigns, and the lane variable, stay.  Anything else, a
    spelling past :data:`MAX_INLINED_NODES`, or one through more than
    :data:`MAX_SPELLED_LINKS` assignments, has none."""

    def __init__(
        self,
        body: list[ast.stmt],
        tensors: frozenset[str],
        *,
        stable: bool | None = None,
    ) -> None:
        self.body = body
        self.tensors = tensors
        self.stable = (
            all(
                _pure_call(node)
                for stmt in body
                for node in ast.walk(stmt)
                if isinstance(node, ast.Call)
            )
            if stable is None
            else stable
        )
        self.nodes = 0
        self.depth = 0

    def spell(self, node: ast.expr, site: _Site) -> ast.expr | None:
        self.nodes = 0
        self.depth = 0
        return self._spell(node, site)

    def _spell(self, node: ast.expr, site: _Site) -> ast.expr | None:
        # Each link of a chain of assignments nests a few frames: a chain
        # past :data:`MAX_SPELLED_LINKS` has no spelling.
        if self.depth >= MAX_SPELLED_LINKS:
            return None
        self.depth += 1
        try:
            return self._spell_links(node, site)
        finally:
            self.depth -= 1

    def _spell_links(self, node: ast.expr, site: _Site) -> ast.expr | None:
        spelling = self
        failed = False
        # Unless nothing writes memory, each read of device memory (a load,
        # or a scalar tensor's ``t[0]``) stays one name of its own.
        memo: dict[int, object] = (
            {}
            if self.stable
            else {
                id(n): ast.Name(f"__load_{id(n)}", ast.Load())
                for n in ast.walk(node)
                if (isinstance(n, ast.Call) and ast.unparse(n.func) == "tl.load")
                or subscript_read(n) in self.tensors
            }
        )

        class Sub(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.expr:
                nonlocal failed
                if failed or not isinstance(node.ctx, ast.Load):
                    return node
                found = spelling._name(node.id, site)
                if found is None:
                    failed = True
                    return node
                return found

        out = cast("ast.expr", Sub().visit(copy.deepcopy(node, memo)))
        self.nodes += sum(1 for _ in ast.walk(out))
        if failed or self.nodes > MAX_INLINED_NODES:
            return None
        return out

    def _name(self, name: str, site: _Site) -> ast.expr | None:
        lane, at = site
        if lane is not None:
            loop = cast("ast.For", self.body[lane])
            if name == cast("ast.Name", loop.target).id:
                return ast.Name(name, ast.Load())
            defs = [k for k, s in enumerate(loop.body) if name in _assigned([s])]
            if defs:
                if len(defs) != 1 or defs[0] >= at:
                    return None
                return self._value(loop.body[defs[0]], (lane, defs[0]))
        defs = [j for j, s in enumerate(self.body) if name in _assigned([s])]
        if not defs:
            return ast.Name(name, ast.Load())
        here = lane if lane is not None else at
        if len(defs) != 1 or defs[0] >= here:
            return None
        return self._value(self.body[defs[0]], (None, defs[0]))

    def _value(self, stmt: ast.stmt, site: _Site) -> ast.expr | None:
        if _target(stmt) is None:
            return None
        value = cast("ast.Assign", stmt).value
        if isinstance(value, ast.Call) and ast.unparse(value.func) == LANE_GET:
            return self._lane_element(value, site)
        return self._spell(value, site)

    def _lane_element(self, get: ast.Call, site: _Site) -> ast.expr | None:
        lane, _ = site
        if lane is None or len(get.args) != 2:
            return None
        loop = cast("ast.For", self.body[lane])
        array, index = get.args
        variable = cast("ast.Name", loop.target).id
        if not (
            isinstance(array, ast.Name)
            and isinstance(index, ast.Name)
            and index.id == variable
        ):
            return None
        puts = [
            (j, k)
            for j, stmt in enumerate(self.body)
            for k, inner in enumerate(
                cast("ast.For", stmt).body if _is_lane_loop(stmt) else []
            )
            if isinstance(inner, ast.Expr)
            and isinstance(inner.value, ast.Call)
            and ast.unparse(inner.value.func) == LANE_PUT
            and array.id in _reads(inner.value.args[0])
        ]
        made = [j for j, s in enumerate(self.body) if array.id in _assigned([s])]
        if len(puts) != 1 or len(made) != 1:
            return None
        ((j, k),) = puts
        put_loop = cast("ast.For", self.body[j])
        put = cast("ast.Call", cast("ast.Expr", put_loop.body[k]).value)
        if not (
            made[0] < j < lane
            and len(put.args) == 3
            and isinstance(put.args[0], ast.Name)
            and put.args[0].id == array.id
            and isinstance(put.args[1], ast.Name)
            and put.args[1].id == variable
            and ast.dump(put_loop.target) == ast.dump(loop.target)
            and ast.dump(put_loop.iter) == ast.dump(loop.iter)
        ):
            return None
        return self._spell(put.args[2], (j, k))


def _pure_call(node: ast.Call) -> bool:
    """Whether ``node`` writes no memory: a load, a cast, Metal math, a
    collective (which only writes its threadgroup scratch), a lane array
    access or a loop's range."""
    func = ast.unparse(node.func)
    return (
        func in _PURE_CALLS
        or func.startswith((*_PURE_PREFIXES, f"{REDUCTION_NAMESPACE}."))
        or func in {LANE_ARRAY, LANE_GET, LANE_PUT, "decltype", "range", "tl.range"}
    )


def _max_sign_unobserved(root: ast.Module, loop: ast.For, m: str) -> bool:
    """Whether every read of ``m`` after ``loop`` discards the sign of a
    zero: the argument of an exp, or one side of a subtraction an exp reads,
    through float casts, broadcasts and copies assigned once.  Kept per
    thread, the max takes its maxima in another order, and which of -0 and
    +0 c10's max returns for a tie depends on it."""
    parents = {
        child: node for node in ast.walk(root) for child in ast.iter_child_nodes(node)
    }
    inside = set(ast.walk(loop))
    loads: dict[str, list[ast.Name]] = collections.defaultdict(list)
    defs: collections.Counter[str] = collections.Counter()
    for node in parents:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loads[node.id].append(node)
            elif isinstance(node.ctx, ast.Store):
                defs[node.id] += 1
    pending: list[tuple[ast.expr, bool]] = [
        (read, True) for read in loads[m] if read not in inside
    ]
    seen: set[tuple[int, bool]] = set()
    while pending:
        use, may_subtract = pending.pop()
        if (id(use), may_subtract) in seen:
            continue
        seen.add((id(use), may_subtract))
        parent = parents.get(use)
        if (
            isinstance(parent, ast.Call)
            and ast.unparse(parent.func) in _EXPS
            and parent.args == [use]
        ):
            continue
        if (
            isinstance(parent, ast.Call)
            and _uncast(parent) is use
            or (
                isinstance(parent, ast.Subscript)
                and parent.value is use
                and all(
                    isinstance(e, ast.Slice)
                    or (isinstance(e, ast.Constant) and e.value is None)
                    for e in (
                        parent.slice.elts
                        if isinstance(parent.slice, ast.Tuple)
                        else [parent.slice]
                    )
                )
            )
        ):
            pending.append((parent, may_subtract))
        elif (
            may_subtract
            and isinstance(parent, ast.BinOp)
            and isinstance(parent.op, ast.Sub)
        ):
            pending.append((parent, False))
        elif isinstance(parent, ast.Assign) and parent.value is use:
            name = _target(parent)
            if name is None or defs[name] != 1:
                return False
            pending.extend((read, may_subtract) for read in loads[name])
        else:
            return False
    return True


def _with_operand(node: ast.expr, old: ast.expr, new: ast.expr) -> ast.expr:
    """A copy of ``node`` with its subtree ``old`` replaced by ``new``."""

    class Swap(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if node is old:
                return copy.deepcopy(new)
            return super().visit(node)

    return cast("ast.expr", Swap().visit(copy.deepcopy(node, memo={id(old): old})))


def _defer_pair(
    loop: ast.For, pair: _OnlinePair, taken: set[str]
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """Rewrite ``loop`` per :func:`defer_online_softmax`; return the
    statements to put before and after it."""
    body = loop.body
    m, d = pair.carried_max, pair.carried_sum
    m_thread = _fresh(f"{m}_thread", taken)
    d_thread = _fresh(f"{d}_thread", taken)
    part = _fresh(f"{m}_part", taken)
    first = None if pair.guarded else _fresh(f"{m}_first", taken)
    before = [
        _assign(m_thread, _parse_expr("float(float('-inf'))")),
        _assign(d_thread, _parse_expr("float(0)")),
    ]
    assert isinstance(loop.target, ast.Name) and isinstance(loop.iter, ast.Call)
    begin = loop.iter.args[0] if len(loop.iter.args) > 1 else ast.Constant(0)

    def stmt_value(j: int) -> ast.expr:
        return cast("ast.Assign", body[j]).value

    def through_chain(start: ast.expr, links: list[int], read: str) -> ast.expr:
        """``start`` taken through the cast statements ``links``, whose first
        reads ``read``."""
        expr, name = start, read
        for j in links:
            expr = _substitute(stmt_value(j), {name: expr})
            name = cast("str", _target(body[j]))
        return expr

    max_result = cast("str", _target(body[pair.max_at]))
    sum_result = cast("str", _target(body[pair.sum_at]))
    # Per trip, per thread: the tile max's own operand through its casts.
    thread_max = through_chain(
        _with_operand(stmt_value(pair.max_at), pair.max_call, pair.max_call.args[2]),
        pair.max_chain,
        max_result,
    )
    thread_sum = through_chain(
        _with_operand(stmt_value(pair.sum_at), pair.sum_call, pair.sum_call.args[2]),
        pair.sum_chain,
        sum_result,
    )
    grow = cast("ast.Assign", body[pair.grow_at])
    rescaled = cast("str", _target(body[pair.rescaled_at]))
    # The thread's sum is rescaled where its max grows, before the max's
    # update (which codegen may place before the rescale's own statement).
    # The first trip's tile max, per thread (see the module docstring's
    # special values), beside the grown max.
    replaced: dict[int, list[ast.stmt]] = {
        pair.grow_at: [
            _assign(part, thread_max),
            _assign(
                pair.grown,
                _call(
                    "c10.metal.max",
                    ast.Name(m_thread, ast.Load()),
                    ast.Name(part, ast.Load()),
                ),
            ),
            _assign(
                rescaled,
                _rescale(
                    pair.exp_fn, d_thread, m_thread, pair.grown, guarded=pair.guarded
                ),
            ),
        ],
        pair.carry_at: [_assign(m_thread, ast.Name(pair.grown, ast.Load()))],
        pair.update_at: [
            _assign(
                d_thread,
                ast.BinOp(
                    left=ast.Name(rescaled, ast.Load()), op=ast.Add(), right=thread_sum
                ),
            )
        ],
    }
    if first is not None:
        before.append(_assign(first, _parse_expr("float(float('-inf'))")))
        replaced[pair.grow_at].insert(
            1,
            _assign(
                first,
                _parse_expr(
                    "p if t == b else f",
                    p=ast.Name(part, ast.Load()),
                    t=ast.Name(loop.target.id, ast.Load()),
                    b=copy.deepcopy(begin),
                    f=ast.Name(first, ast.Load()),
                ),
            ),
        )
    dropped = {
        pair.max_at,
        *pair.max_chain,
        *pair.scale_at,
        pair.rescaled_at,
        pair.sum_at,
        *pair.sum_chain,
    }
    loop.body = [
        new
        for j, stmt in enumerate(body)
        if j not in dropped
        for new in replaced.get(j, [stmt])
    ]
    _drop_dead_copies(loop.body, {m, d})
    # After the loop: the group max of the threads' maxes, each thread's sum
    # against it, the group sum, combined with what m and d held.
    group_max = _with_operand(
        stmt_value(pair.max_at),
        pair.max_call,
        _with_operand(
            pair.max_call,
            pair.max_call.args[2],
            _parse_expr("static_cast(float, p)", p=ast.Name(m_thread, ast.Load())),
        ),
    )
    group_sum = _with_operand(
        stmt_value(pair.sum_at),
        pair.sum_call,
        _with_operand(
            pair.sum_call,
            pair.sum_call.args[2],
            _parse_expr("static_cast(float, p)", p=ast.Name(d_thread, ast.Load())),
        ),
    )
    after: list[ast.stmt] = [
        _assign(max_result, group_max),
        *(copy.deepcopy(body[j]) for j in pair.max_chain),
        _assign(
            d_thread,
            _rescale(
                pair.exp_fn, d_thread, m_thread, pair.max_value, guarded=pair.guarded
            ),
        ),
        _assign(sum_result, group_sum),
        *(copy.deepcopy(body[j]) for j in pair.sum_chain),
    ]
    if first is None:
        after.extend(
            [
                _assign(d, ast.Name(pair.sum_value, ast.Load())),
                _assign(m, ast.Name(pair.max_value, ast.Load())),
            ]
        )
    else:
        final = _fresh(f"{m}_final", taken)
        first_group = _fresh(f"{m}_first_group", taken)
        combined = _substitute(grow.value, {pair.max_copy: ast.Name(m, ast.Load())})
        # The first trip's tile max across the threads, through the max's casts:
        # the same collective, at the same site, after the others (each starts
        # with a barrier, so the scratch is free again).
        first_max = _with_operand(
            stmt_value(pair.max_at),
            pair.max_call,
            _with_operand(
                pair.max_call,
                pair.max_call.args[2],
                _parse_expr("static_cast(float, p)", p=ast.Name(first, ast.Load())),
            ),
        )
        after.extend(
            [
                _assign(first_group, first_max),
                _assign(final, combined),
                # The trips' special value: from a -inf max, a first tile of -inf
                # grows nothing, and its exp(-inf - -inf) makes the sum NaN for good;
                # every later rescale and term of the trips keeps it.  Each thread's
                # own rescale from -inf drops it instead, as in the fold.
                _assign(
                    d,
                    _parse_expr(
                        "static_cast(float, float('nan')) if m == float('-inf') and "
                        "g == float('-inf') else total",
                        m=ast.Name(m, ast.Load()),
                        g=ast.Name(first_group, ast.Load()),
                        # What d held, times exp(m - final), as the trips' rescales
                        # multiply it (a NaN or infinite d under a -inf m stays NaN).
                        total=ast.BinOp(
                            left=ast.BinOp(
                                left=ast.Name(d, ast.Load()),
                                op=ast.Mult(),
                                right=_sub(
                                    pair.exp_fn,
                                    ast.Name(m, ast.Load()),
                                    ast.Name(final, ast.Load()),
                                ),
                            ),
                            op=ast.Add(),
                            right=_rescale(
                                pair.exp_fn, pair.sum_value, pair.max_value, final
                            ),
                        ),
                    ),
                ),
                _assign(m, ast.Name(final, ast.Load())),
            ]
        )
    ran = _ran(loop)
    if ran is not None:
        after = [ast.If(test=ran, body=after, orelse=[])]
    return before, after


def _drop_dead_copies(body: list[ast.stmt], sources: set[str]) -> None:
    """Drop the plain copies of ``sources`` (and of such copies) that
    nothing reads any more."""
    while True:
        reads = collections.Counter(n for s in body for n in _reads(s))
        copied = sources | _copy_targets(body, sources)
        dead = [
            k
            for k, s in enumerate(body)
            if isinstance(s, ast.Assign)
            and isinstance(s.value, ast.Name)
            and (target := _target(s)) is not None
            and reads[target] == 0
            and target not in sources
            and s.value.id in copied
        ]
        if not dead:
            return
        for k in reversed(dead):
            del body[k]


def _copy_targets(body: list[ast.stmt], sources: set[str]) -> set[str]:
    """The names ``body`` assigns as plain copies of ``sources``, transitively."""
    found = set(sources)
    changed = True
    while changed:
        changed = False
        for s in body:
            if (
                isinstance(s, ast.Assign)
                and isinstance(s.value, ast.Name)
                and s.value.id in found
                and (target := _target(s)) is not None
                and target not in found
            ):
                found.add(target)
                changed = True
    return found - sources
