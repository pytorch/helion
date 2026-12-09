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
import types
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

from .deferred_reduction import _ascending_range
from .deferred_reduction import _assigned
from .deferred_reduction import _reads
from .deferred_reduction import _target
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


def _rescale(exp_fn: ast.expr, s: str, a: str, b: str) -> ast.expr:
    """``s if a == b else (0 if a == -inf else s * exp(a - b))``."""
    return _parse_expr(
        "S if A == B else (static_cast(float, 0) if A == float('-inf') "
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
