"""Keep a tile loop's loads in registers for a later loop over the same tiles
(``metal_tile_stash``).

A row kernel can walk the row's tiles twice: once to reduce the row, then
again to write each element from the reduction, as ``softmax_two_pass``
does (its running max and sum, then ``exp(x - max) / sum``)::

    for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):
        lane_max_part = float(float("-inf"))
        for lane_2 in range(4):
            indices_2 = offset_2 + tid[0] * 4 + lane_2
            values = tl.load(x + (indices_0 * 2176 + indices_2 * 1), None)
            ...
        ...
    for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1):
        for lane_2 in range(4):
            indices_2 = offset_2 + tid[0] * 4 + lane_2
            values_1 = tl.load(x + (indices_0 * 2176 + indices_2 * 1), None)
            ...
            tl.store(out + (indices_0 * 2176 + indices_2 * 1), v_13, None)

The second loop reads every element the first one did.  The first loop can
instead put each value into a per-thread array, at its trip's and lane's
index, and the second read it from there, so the row is read from memory
once::

    values_stash = _metal_lane_array("half", 68)
    for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1, unroll="full"):
        ...
        for lane_2 in range(4):
            ...
            values = tl.load(x + (indices_0 * 2176 + indices_2 * 1), None)
            _metal_lane_put(
                values_stash, offset_2 // _BLOCK_SIZE_1 * 4 + lane_2, values
            )
            ...
    for offset_2 in tl.range(0, 2176, _BLOCK_SIZE_1, unroll="full"):
        for lane_2 in range(4):
            ...
            values_1 = _metal_lane_get(
                values_stash, offset_2 // _BLOCK_SIZE_1 * 4 + lane_2
            )

Both loops are unrolled whole (``unroll='full'``: the walker writes
``#pragma clang loop unroll(full)`` before them and before every lane loop
inside them), so every index of the array is a constant: an array indexed at
run time is kept in memory, constant indices keep it in registers.  The
array holds each thread's share of the row, ``T`` trips of ``L`` lanes, at
most :data:`MAX_STASH_BYTES` over :data:`MAX_TRIPS` trips.  A stash's
loops, and the statements between them, hold no other stash.

The second loop runs over the same bounds as the first; their targets may
have other names (the loops may tile the row on blocks of their own, at one
size).  A load of the second loop takes the first loop's value when the two
read the same tensor at the same offset under the same mask and fill: the
same expressions of the loops' targets, of their lane loops' targets (over
as many lanes) and of names that neither loop nor the statements between
them assign, once each loop's own assignments before the load (its body's
and its lane loop's) are substituted.  Each of the two loads runs once per
trip and lane: a statement of the loop's body or of a lane loop
``for lane in range(L)`` in it.  The spelling reads no memory (no load, no
subscript but a thread position) and no name a lane loop assigns, so it
means the same element in both loops.  The tensor is used only by loads in
either loop and between them, and no other argument may share its memory
(``stashable``, the caller's proof from the call's arguments), so no store
changes what the second loop would read.  The loops' bounds are literals or
block sizes: a loop whose bounds a runtime size sets (an export's, at
another size) never stashes.

Whether the stash pays depends on the layout (registers against reloads),
so the config chooses it (``metal_tile_stash``) and the search measures it.
"""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING
from typing import Mapping

import torch

from .fma_fusion import LANE_ARRAY
from .fma_fusion import LANE_GET
from .lane_fold import LANE_PUT
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .online_softmax import MAX_INLINED_NODES
from .online_softmax import _substitute

if TYPE_CHECKING:
    from collections.abc import Iterable

#: The module global that marks a kernel whose config asks for the stash.
TILE_STASH_GLOBAL = "_METAL_TILE_STASH"
#: The keyword of a ``range``/``tl.range`` loop the walker unrolls whole.
UNROLL = "unroll"
#: The most bytes each thread's stash arrays take, over every stashed load
#: (:func:`element_bytes` an element): 64 of its 32-bit registers.  A
#: thread's share of a 4096-wide fp16 row at four lanes a trip fits.
MAX_STASH_BYTES = 256
#: The most trips a stashed loop takes, each a copy of its body once
#: unrolled.
MAX_TRIPS = 32
#: The thread-position arrays a load's spelling may subscript: the same in
#: both loops.
_POSITIONS = frozenset({"tid", "tgid"})


def element_bytes(dtype: torch.dtype) -> int:
    """The bytes a stash array's element of ``dtype`` takes: a bfloat lane
    array is kept as float (``lane_fold.widen_bfloat_lane_arrays``)."""
    return 4 if dtype == torch.bfloat16 else dtype.itemsize


def stash_tile_loads(
    stmts: list[ast.stmt],
    *,
    constants: Mapping[str, int],
    stashable: frozenset[str],
    element_types: Mapping[str, tuple[str, int]],
    taken: Iterable[str],
) -> tuple[list[ast.stmt], bool]:
    """``stmts`` with each later tile loop's loads read from the earlier
    loop's registers (module docstring); and whether any were.

    ``constants`` are the values of the names a loop's bounds may name (the
    block sizes); ``stashable`` the tensor parameters no other argument may
    share memory with; ``element_types`` each tensor parameter's MSL element
    type and :func:`element_bytes`; ``taken`` the names a new one must not
    take."""
    names = {
        *taken,
        *(n.id for s in stmts for n in ast.walk(s) if isinstance(n, ast.Name)),
    }
    body = list(stmts)
    changed = False

    def visit(block: list[ast.stmt]) -> None:
        nonlocal changed
        i = 0
        while i < len(block):
            end = _stash_at(block, i, constants, stashable, element_types, names)
            if end is not None:
                # Nothing from the first loop to the second takes another
                # stash: its array would be live beside this one.
                changed = True
                i = end + 1
                continue
            for field in ("body", "orelse"):
                inner = getattr(block[i], field, None)
                if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                    visit(inner)
            i += 1

    visit(body)
    return body, changed


def _tile_loop(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.For)
        and not stmt.orelse
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and ast.unparse(stmt.iter.func) == "tl.range"
        and len(stmt.iter.args) == 3
        and not stmt.iter.keywords
    )


def _lane_loop(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.For)
        and not stmt.orelse
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and ast.unparse(stmt.iter.func) == "range"
        and len(stmt.iter.args) == 1
        and isinstance(stmt.iter.args[0], ast.Constant)
        and type(stmt.iter.args[0].value) is int
        and not stmt.iter.keywords
    )


def _value(node: ast.expr, constants: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def _assigned(stmts: Iterable[ast.stmt]) -> set[str]:
    return {
        n.id
        for s in stmts
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _reads(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


#: The names a load's spelling takes for its trip loop's target and its lane
#: loop's, so that two loops' loads compare whatever their targets' names.
_TRIP = "__trip__"
_LANE = "__lane__"


class _Load:
    """A load a loop runs once per trip and lane: the statement list holding
    it, its index there, the lane loop around it (None at the trip loop's
    top level), and its address, mask and fill with the loop's own
    assignments before it substituted."""

    def __init__(
        self,
        holder: list[ast.stmt],
        index: int,
        lane: ast.For | None,
        tensor: str,
        spelling: tuple[str, ...],
    ) -> None:
        self.holder = holder
        self.index = index
        self.lane = lane
        self.tensor = tensor
        self.spelling = spelling

    @property
    def stmt(self) -> ast.Assign:
        stmt = self.holder[self.index]
        assert isinstance(stmt, ast.Assign)
        return stmt

    @property
    def name(self) -> str:
        target = self.stmt.targets[0]
        assert isinstance(target, ast.Name)
        return target.id

    def index_expr(self, trip: ast.expr, lanes: int) -> ast.expr:
        """The array index of this load's trip and lane."""
        if self.lane is None:
            return copy.deepcopy(trip)
        lane = self.lane.target
        assert isinstance(lane, ast.Name)
        return ast.BinOp(
            left=ast.BinOp(
                left=copy.deepcopy(trip), op=ast.Mult(), right=ast.Constant(lanes)
            ),
            op=ast.Add(),
            right=ast.Name(lane.id, ast.Load()),
        )


def _loads(loop: ast.For, varying: set[str]) -> list[_Load]:
    """The loads ``loop`` runs once per trip and lane: assignments of a
    ``tl.load`` in its body or in a lane loop of its body.  Each address,
    mask and fill is spelled with the loop's assignments before the load
    substituted, and its trip loop's and lane loop's targets renamed
    (:data:`_TRIP`, :data:`_LANE`).  A load is left out whose spelling still
    reads a name of ``varying`` (one the loops or the statements between
    them assign: its value may be another in the other loop), a name its
    lane loop assigns (its value at a lane is the last lane's), or memory
    (:func:`_reads_memory`), or would pass :data:`MAX_INLINED_NODES` nodes
    (a body that reuses an intermediate doubles its spelling at each
    reuse)."""
    found: list[_Load] = []
    assert isinstance(loop.target, ast.Name)
    env: dict[str, ast.expr] = {loop.target.id: ast.Name(_TRIP, ast.Load())}

    def visit(holder: list[ast.stmt], lane: ast.For | None) -> None:
        inner: dict[str, ast.expr] = {}
        outer = env
        if lane is not None:
            assert isinstance(lane.target, ast.Name)
            inner[lane.target.id] = ast.Name(_LANE, ast.Load())
            # A name the lane loop assigns holds, at a lane, what the lane
            # before it left: not its value before the lane loop.
            reassigned = _assigned(lane.body)
            outer = {k: v for k, v in env.items() if k not in reassigned}
        for k, stmt in enumerate(holder):
            scope = {**outer, **inner}
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                load = tl_load(stmt.value)
                if load is not None:
                    tensor = pointer_base(load.args[0])
                    masked = load_mask_other(load)
                    mask, other = masked if masked is not None else (None, None)
                    parts = [
                        ast.Constant(None) if e is None else _substitute(e, scope)
                        for e in (load.args[0], mask, other)
                    ]
                    reads = set().union(*(_reads(p) for p in parts))
                    if (
                        tensor is not None
                        and not reads & varying
                        and not any(_reads_memory(p) for p in parts)
                    ):
                        spelling = tuple(ast.dump(p) for p in parts)
                        found.append(_Load(holder, k, lane, tensor, spelling))
                scoped = inner if lane is not None else env
                value = _substitute(stmt.value, scope)
                if _nodes(value) <= MAX_INLINED_NODES:
                    scoped[stmt.targets[0].id] = value
                else:
                    # Later loads read the name itself, which ``varying``
                    # holds: none is paired.
                    scoped.pop(stmt.targets[0].id, None)
            elif lane is None and _lane_loop(stmt):
                assert isinstance(stmt, ast.For)
                visit(stmt.body, stmt)
                # After a lane loop its names hold its last lane's values:
                # nothing later is spelled with them.
                for name in _assigned(stmt.body):
                    env.pop(name, None)
            else:
                # Under control flow a load may not run once per trip, and
                # what the statement assigns is no longer known.
                for name in _assigned([stmt]):
                    env.pop(name, None)
                    inner.pop(name, None)

    visit(loop.body, None)
    return found


def _reads_memory(node: ast.expr) -> bool:
    """Whether ``node`` reads device memory or an array: a ``tl.load``, or a
    subscript of anything but a thread position."""
    return any(
        tl_load(n) is not None
        or (
            isinstance(n, ast.Subscript)
            and not (isinstance(n.value, ast.Name) and n.value.id in _POSITIONS)
        )
        or (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == LANE_GET
        )
        for n in ast.walk(node)
    )


def _nodes(node: ast.AST) -> int:
    return sum(1 for _ in ast.walk(node))


def _bounds(loop: ast.For, constants: Mapping[str, int]) -> tuple[int, int, int] | None:
    """``tl.range(begin, end, step)``'s bounds when they are known integers
    of a loop that runs, else None."""
    assert isinstance(loop.iter, ast.Call)
    begin, end, step = (_value(a, constants) for a in loop.iter.args)
    if begin is None or end is None or step is None or step <= 0 or end <= begin:
        return None
    return begin, end, step


def _only_loaded(tensor: str, stmts: list[ast.stmt]) -> bool:
    """Whether every use of ``tensor`` in ``stmts`` is the address of a
    ``tl.load``: nothing there stores it, or passes it on."""
    loads = {
        id(base)
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[]))
        if (load := tl_load(node)) is not None
        for base in [_base_name(load.args[0])]
        if base is not None
    }
    return all(
        id(node) in loads
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[]))
        if isinstance(node, ast.Name) and node.id == tensor
    )


def _base_name(ptr: ast.expr) -> ast.Name | None:
    while isinstance(ptr, ast.BinOp) and isinstance(ptr.op, ast.Add):
        ptr = ptr.left
    return ptr if isinstance(ptr, ast.Name) else None


def _trip(loop: ast.For, constants: Mapping[str, int]) -> ast.expr:
    """``(target - begin) // step``: the trip of ``loop``'s target."""
    assert isinstance(loop.target, ast.Name) and isinstance(loop.iter, ast.Call)
    begin, _, step = loop.iter.args
    offset: ast.expr = ast.Name(loop.target.id, ast.Load())
    if _value(begin, constants) != 0:
        offset = ast.BinOp(left=offset, op=ast.Sub(), right=copy.deepcopy(begin))
    return ast.BinOp(left=offset, op=ast.FloorDiv(), right=copy.deepcopy(step))


def _stash_at(
    block: list[ast.stmt],
    i: int,
    constants: Mapping[str, int],
    stashable: frozenset[str],
    element_types: Mapping[str, tuple[str, int]],
    taken: set[str],
) -> int | None:
    """Stash the loads ``block[i]`` shares with the next loop over its tiles
    in ``block``; return that loop's index in ``block`` after it, None when
    none were."""
    first = block[i]
    if not _tile_loop(first):
        return None
    assert isinstance(first, ast.For)
    bounds = _bounds(first, constants)
    if bounds is None:
        return None
    j = next(
        (
            k
            for k in range(i + 1, len(block))
            if _tile_loop(block[k]) and _bounds(block[k], constants) == bounds  # type: ignore[arg-type]
        ),
        None,
    )
    if j is None:
        return None
    second = block[j]
    assert isinstance(second, ast.For)
    begin, end, step = bounds
    trips = -(-(end - begin) // step)
    if trips > MAX_TRIPS:
        return None
    region = [first, *block[i + 1 : j], second]
    # The names whose value differs between the loops, or between trips: the
    # loops' and the statements' between them.  A load spelled with one reads
    # something else in the other loop.
    varying = _assigned(region)
    earlier: dict[tuple[str, ...], _Load] = {}
    for load in _loads(first, varying):
        earlier.setdefault(load.spelling, load)
    pairs: list[tuple[_Load, _Load]] = []
    for load in _loads(second, varying):
        match = earlier.get(load.spelling)
        if (
            match is not None
            and load.tensor in stashable
            and _lanes(match) == _lanes(load)
            and _only_loaded(load.tensor, region)
        ):
            pairs.append((match, load))
    if not pairs:
        return None
    # One array per load of the first loop, within the budget.
    stashed: dict[int, _Load] = {}
    for match, _ in pairs:
        stashed.setdefault(id(match), match)
    total = sum(
        trips * _lanes(match) * element_types[match.tensor][1]
        for match in stashed.values()
    )
    if total > MAX_STASH_BYTES:
        return None
    arrays: dict[int, str] = {}
    declarations: list[ast.stmt] = []
    for key, match in stashed.items():
        arrays[key] = name = _fresh(f"{match.name}_stash", taken)
        element, _ = element_types[match.tensor]
        declarations.append(
            ast.Assign(
                targets=[ast.Name(name, ast.Store())],
                value=ast.Call(
                    func=ast.Name(LANE_ARRAY, ast.Load()),
                    args=[ast.Constant(element), ast.Constant(trips * _lanes(match))],
                    keywords=[],
                ),
                lineno=0,
            )
        )
    trip_1, trip_2 = _trip(first, constants), _trip(second, constants)
    # The second loop's loads first, each replaced where it stands.
    for match, load in pairs:
        load.holder[load.index] = ast.Assign(
            targets=load.stmt.targets,
            value=ast.Call(
                func=ast.Name(LANE_GET, ast.Load()),
                args=[
                    ast.Name(arrays[id(match)], ast.Load()),
                    load.index_expr(trip_2, _lanes(load)),
                ],
                keywords=[],
            ),
            lineno=0,
        )
    # Then each put after its load, the later ones of a statement list first.
    for key, match in sorted(
        stashed.items(), key=lambda item: (id(item[1].holder), -item[1].index)
    ):
        match.holder.insert(
            match.index + 1,
            ast.Expr(
                value=ast.Call(
                    func=ast.Name(LANE_PUT, ast.Load()),
                    args=[
                        ast.Name(arrays[key], ast.Load()),
                        match.index_expr(trip_1, _lanes(match)),
                        ast.Name(match.name, ast.Load()),
                    ],
                    keywords=[],
                )
            ),
        )
    for loop in (first, second):
        assert isinstance(loop.iter, ast.Call)
        loop.iter.keywords = [ast.keyword(arg=UNROLL, value=ast.Constant("full"))]
    block[i:i] = declarations
    return j + len(declarations)


def _lanes(load: _Load) -> int:
    """The lanes of the lane loop around ``load``, 1 at the trip loop's top
    level."""
    if load.lane is None:
        return 1
    assert isinstance(load.lane.iter, ast.Call)
    count = load.lane.iter.args[0]
    assert isinstance(count, ast.Constant) and type(count.value) is int
    return count.value


def _fresh(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    taken.add(name)
    return name
