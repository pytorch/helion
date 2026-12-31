"""Unroll and jam lane loops whose lanes can't run one after another, or
whose lanes share a load.

A block wider than its threads is walked in a lane loop ``for L in range(E)``
around the statements over it.  That is valid while no statement needs
another lane's work of the same iteration.  Three kinds of statement do:

- a reduction over a persistent dimension wider than its threads
  (``MetalPersistentReductionStrategy.serialize_lanes``), marked
  ``t = _metal_lane_fold(op, v, L, T)``: before the cross-thread combine of
  ``t``, every thread must combine ``v`` over all of its lanes;
- a ``torch.topk`` over such a dimension (``topk``), marked
  ``s = _metal_lane_topk(push, s, *args, L)``: every lane's element enters
  the selection state ``s`` before its threads merge their selections;
- a cooperative MPP op (``mpp_matmul``), which reads every lane's staged
  elements and must run once.

:class:`LaneJam` replaces such a loop with its body jammed across the lanes:

- a statement that depends on the lane runs once per lane, with each
  lane-dependent name ``n`` renamed ``n__lane<l>`` (``n_<k>__lane<l>`` where the
  kernel already spells a name so, :class:`LaneJam`) and ``L`` replaced by
  ``l``;
- a fold becomes the combine of its ``E`` lane values, cast to ``T``;
- a top-k marker becomes ``E`` pushes, ``s = push(s, *args)`` with each
  lane's ``args``, in lane order;
- a statement the caller runs once (a cooperative MPP statement) and every
  other statement run once;
- ``for`` and ``if`` statements stay, with their bodies jammed, so the lanes
  move inside the tile loops and a loop-carried value becomes one scalar per
  lane;
- a fold or marker of another lane loop nested in this one is a statement
  like any other; that loop's own jam expands it.

A lane loop too long to jam that reads a top-k's results keeps its loop, and
the selection runs in its first lane only (``LANE_ONCE``).

This is the tile's own order.  A Helion statement acts on the whole tile, as
a Triton op acts on a whole block before the next op runs; the lane loop only
serialized the block, which is valid until a statement needs every lane.

:func:`jam_lanes_into_loops` also jams loops to restore statement order
across stores and possibly aliased accesses, or to share a lane-independent
load across the lanes.

Runs on the device body right before MSL emission, with no compile
environment, so the fold carries its MSL accumulator type.
"""

from __future__ import annotations

import ast
import copy
import itertools
import math
import re
from typing import TYPE_CHECKING
from typing import TypeGuard
from typing import TypeVar
from typing import cast

from ... import exc
from ._constants import MAX_THREADS_PER_THREADGROUP
from .msl_expr import cast_source
from .msl_expr import is_atomic_add
from .reduction import combine_expr

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    import torch

_Node = TypeVar("_Node", bound=ast.AST)

#: The marker ``MetalPersistentReductionStrategy.codegen_reduction`` emits.
LANE_FOLD = "_metal_lane_fold"

#: The marker ``topk`` emits for a selection over a persistent dimension's
#: lanes: ``s = _metal_lane_topk(push, s, *args, L)``.
LANE_TOPK = "_metal_lane_topk"

#: A statement ``_metal_lane_jam(L, s, init)`` asking for the lane loop of
#: ``L`` to be unrolled and jammed: ``topk`` reads its results in a lane loop
#: that the selection does not depend on, which the jam runs once instead of
#: once per lane.  The jam drops the statement.  A loop the jam can't take
#: (control flow on a lane-dependent value, a value carried between lanes)
#: and that carries no fold of its own reads ``s`` as ``LANE_ONCE`` does.
LANE_JAM = "_metal_lane_jam"

#: A statement ``_metal_lane_once(L, s, init)`` after a top-k's selection,
#: whose results are read in the lane loop of ``L``, too long to jam: the
#: statements from ``s = init(...)``, which starts the selection, to the
#: marker run in the loop's first lane only, under ``if L == 0``, and every
#: lane reads the results they publish.  The guard drops the statement.
LANE_ONCE = "_metal_lane_once"

#: Most copies of one statement a thread's jams make.  Each copy keeps its own
#: values, so code size and register pressure grow with the count.  The bound
#: is CuTe's for an unrolled per-thread register tile
#: (``CUTE_REGISTER_TILE_MAX_ELEMENTS``).
MAX_LANE_COPIES = 64

#: Most bytes of lane arrays one split keeps per thread.  Measured on Apple
#: GPUs: arrays of 16-bit loads up to 64 bytes were neutral or faster than
#: reloading, 128 bytes mixed and 256 bytes up to 2.3x slower; 32-bit arrays
#: were neutral to 5% slower at any size, so only narrower loads are kept,
#: but in a staging loop dealt in blocks (``LaneArrayBudget(wide=True)``),
#: whose lanes load adjacent words, within :data:`MAX_WIDE_LANE_ARRAY_BYTES`.
#: A bfloat array counts the bytes of its loads, though it holds them in
#: float (:func:`widen_bfloat_lane_arrays`).
MAX_LANE_ARRAY_BYTES = 64

#: Most bytes of lane arrays a staging loop dealt in blocks keeps per thread,
#: 32-bit loads included.  Measured on 4-bit KV attention (M5 Max): a block
#: of 4 words and their 8 scales (32 bytes) ran 1.07x; a block of 8 (64
#: bytes) spilled 432 bytes per thread where the kernel had spilled 192, and
#: ran 0.70x.
MAX_WIDE_LANE_ARRAY_BYTES = 32


#: The bytes of each MSL scalar type and the compensated reduction's scratch pair.
MSL_SCALAR_BYTES = {
    "bool": 1,
    "char": 1,
    "uchar": 1,
    "short": 2,
    "ushort": 2,
    "half": 2,
    "bfloat": 2,
    "int": 4,
    "uint": 4,
    "float": 4,
    "float2": 8,
    "long": 8,
    "ulong": 8,
}


class LaneArrayBudget:
    """The per-thread lane arrays of one split, ``lanes`` elements each;
    ``wide``: 32-bit and wider loads get arrays too, within
    :data:`MAX_WIDE_LANE_ARRAY_BYTES` (a staging loop dealt in blocks)."""

    def __init__(self, lanes: int, wide: bool = False) -> None:
        self.lanes = lanes
        self.wide = wide
        self.left = MAX_WIDE_LANE_ARRAY_BYTES if wide else MAX_LANE_ARRAY_BYTES

    def take(self, dtype: torch.dtype) -> bool:
        """Whether a load of ``dtype`` gets an array, charging it if so."""
        size = self.lanes * dtype.itemsize
        if (dtype.itemsize >= 4 and not self.wide) or size > self.left:
            return False
        self.left -= size
        return True


def unroll_lane_folds(
    body: list[ast.stmt],
    reads: Callable[[ast.stmt], set[str]],
    taken: set[str] | None = None,
) -> list[ast.stmt]:
    """Unroll and jam every lane loop that carries a fold or a top-k's
    ``_metal_lane_topk`` push, jam the loops a ``_metal_lane_jam`` marks, and
    put a ``_metal_lane_once`` selection under ``if L == 0``; *body* itself
    when it has no fold and no run-once marker.  *reads* gives the names a
    statement reads, which for an MPP element loop excludes the names it
    binds and defines itself; *taken*, the kernel's names, which a copy's
    name keeps apart from (:class:`LaneJam`)."""
    lanes = folded_lanes(body)
    if not lanes and not any(map(_is_once_marker, _all_stmts(body))):
        return body
    body = _once_where_jam_fails(body, lanes)
    lane_names: set[str] = set()
    result = _unroll(body, lanes, lane_names, taken)
    assert not folded_lanes(result), "a lane fold outside its lane loop"
    assert not any(map(_is_once_marker, _all_stmts(result))), (
        "a top-k's run-once marker outside its lane loop"
    )
    leaked = lane_names & set().union(*map(reads, result))
    assert not leaked, f"lane-dependent names used outside their lane loop: {leaked}"
    return result


#: Most copies of one statement the jams of :func:`jam_lanes_into_loops`
#: make, counting the earlier jams'.  A jam for speed copies every
#: lane-dependent statement to save the lane-independent ones; measured on
#: an M4 Pro, few-row GEMVs at 4-8 copies were 1.3-3x faster jammed, and
#: kernels with heavy per-lane work up to 1.4x slower at 64.
MAX_JAMMED_COPIES = 32

#: The suffix a jam gives a name it copies for lane ``l``: ``n__lane<l>``.
LANE_SUFFIX = "__lane"
_LANE_COPY = re.compile(rf"{LANE_SUFFIX}(\d+)")


def is_lane_loop(stmt: ast.stmt) -> TypeGuard[ast.For]:
    """A lane loop: ``lane_*`` walks a tile wider than its threads,
    ``slice_lane_*`` a persistent reduction's lanes over a ':' dim."""
    return (
        isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id.startswith(("lane_", "slice_lane_"))
        and isinstance(stmt.iter, ast.Call)
        and isinstance(stmt.iter.func, ast.Name)
        and stmt.iter.func.id == "range"
    )


def jam_lanes_into_loops(
    body: list[ast.stmt],
    read_after: frozenset[str] = frozenset(),
    selections: frozenset[str] = frozenset(),
    taken: set[str] | None = None,
    repeated: frozenset[frozenset[str]] = frozenset(),
    constants: Mapping[str, int] | None = None,
) -> list[ast.stmt]:
    """Unroll and jam each lane loop around a ``for`` loop whose body loads
    a value that doesn't depend on the lane.

    ``for L in range(E): ... for k ...: w = W[L, k]; x = X[k]; acc += w * x``
    loads ``X[k]`` (and computes whatever is derived from it) once per lane;
    jammed, the lanes move inside the ``for`` loop and that work runs once
    per iteration, with ``acc`` one scalar per lane.  A GEMV that folds rows
    into a thread, or one whose x side is computed on its loads (a gate, a
    dequantization), reads and computes x once instead of once per row.

    A jam reorders every loop in the lane loop's body, so each of them must
    have such a load: a norm's reduction loop, which loads only its row,
    runs slower with its lanes interleaved, whatever a later loop shares.
    An exception is a loop that stores beside an access the launch cannot
    prove disjoint (a pair in ``repeated``) or accesses the stored buffer at
    another address. Jamming runs each statement across all lanes before
    the next, preserving both the inputs and the last writer.

    A loop is jammed only where :class:`LaneJam` can (no control flow on a
    lane-dependent value), where no value carries from one lane to the next
    (lane-dependent or not: a jam runs a lane-independent statement once) or
    out of the loop (*read_after*: the names read after *body* runs), within
    :data:`MAX_JAMMED_COPIES` copies of a statement (:data:`MAX_LANE_COPIES`
    where restoring store order), where the lane arrays it
    copies fit :data:`MAX_LANE_ARRAY_BYTES`, and where the loop starts no
    top-k selection (a call of a function in *selections*, the sites' init
    helpers): copies of a selection would share its threadgroup scratch."""
    # The names a statement of *body* leaves live: read after it before being
    # assigned again.  Worked out only beside a lane loop: a body can run to
    # thousands of statements.
    tail = ast.Expr(
        ast.Tuple([ast.Name(n, ast.Load()) for n in sorted(read_after)], ast.Load())
    )
    out: list[ast.stmt] = []
    for i, stmt in enumerate(body):
        if not any(isinstance(n, ast.For) and is_lane_loop(n) for n in ast.walk(stmt)):
            out.append(stmt)
            continue
        after = frozenset(_exposed_reads([*body[i + 1 :], tail], set()))
        if (
            is_lane_loop(stmt)
            and not _calls(stmt, selections)
            and (jam := _loop_jam(stmt, after, taken, repeated, out, constants))
            is not None
        ):
            out.extend(
                jam_lanes_into_loops(
                    jam.jam(), after, selections, taken, repeated, constants
                )
            )
        elif isinstance(stmt, (ast.For, ast.If)):
            # A loop's next iteration reads what its body reads before
            # assigning it.
            inner = (
                after | _exposed_reads([stmt], set())
                if isinstance(stmt, ast.For)
                else after
            )
            jammed = copy.copy(stmt)
            jammed.body = jam_lanes_into_loops(
                stmt.body, inner, selections, taken, repeated, constants
            )
            jammed.orelse = jam_lanes_into_loops(
                stmt.orelse, after, selections, taken, repeated, constants
            )
            out.append(jammed)
        else:
            out.append(stmt)
    return out


def _calls(tree: ast.AST, functions: frozenset[str]) -> bool:
    """Whether *tree* calls a function named in *functions*."""
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in functions
        for node in ast.walk(tree)
    )


def _needs_store_order(
    loop: ast.For,
    repeated: frozenset[frozenset[str]],
    prefix: list[ast.stmt],
    constants: Mapping[str, int] | None,
) -> bool:
    """Keep pointwise updates rolled. Different addresses through the same
    name can meet across lanes, even when both accesses are writes. Two
    distinct names can also overlap at launch."""
    from .store_disjoint import StoreOffsets

    stores: dict[str, list[ast.Call]] = {}
    for node in ast.walk(loop):
        if is_store(node) and (base := pointer_base(node.args[0])) is not None:
            stores.setdefault(base, []).append(node)
    if not stores:
        return False
    if repeated:
        touched = names_in(loop.body)
        if any(pair <= touched and pair & stores.keys() for pair in repeated):
            return True
    for node in ast.walk(loop):
        if subscript_read(node) in stores:
            return True
        if (load := tl_load(node)) is None:
            continue
        reader = pointer_base(load.args[0])
        if reader is None or reader not in stores:
            continue
        address = ast.dump(load.args[0])
        if any(ast.dump(store.args[0]) != address for store in stores[reader]):
            return True
    # Only stores by different lanes of this thread change order. Include
    # the indices an earlier jam computed just before the lane loop.
    offsets: StoreOffsets | None = None
    nested = {
        child
        for node in ast.walk(loop)
        if node is not loop and isinstance(node, (ast.For, ast.While))
        for child in ast.walk(node)
        if is_store(child)
    }
    for group in stores.values():
        if len(group) < 2 and group[0] not in nested:
            continue
        if offsets is None:
            offsets = StoreOffsets(
                [*prefix, loop],
                {},
                (MAX_THREADS_PER_THREADGROUP,) * 3,
                within=loop,
                constants=constants,
            )
        if any(
            store in nested and not offsets.disjoint_lanes(store) for store in group
        ):
            return True
        addresses = {store: ast.dump(store.args[0]) for store in group}
        for first, second in itertools.combinations(group, 2):
            if addresses[first] == addresses[second]:
                continue
            if not offsets.disjoint(first, second):
                return True
    return False


def _loop_jam(
    loop: ast.For,
    read_after: frozenset[str],
    taken: set[str] | None,
    repeated: frozenset[frozenset[str]],
    prefix: list[ast.stmt],
    constants: Mapping[str, int] | None,
) -> LaneJam | None:
    """The jam of *loop* if :func:`jam_lanes_into_loops` takes it."""
    extent = lane_extent(loop)
    if extent is None or extent < 2:
        return None
    copies = extent * _copies_made(loop.body)
    if copies > MAX_LANE_COPIES:
        return None
    ordered = _needs_store_order(loop, repeated, prefix, constants) and not any(
        is_atomic_add(node) for node in ast.walk(loop)
    )
    if not ordered and copies > MAX_JAMMED_COPIES:
        return None
    jam = LaneJam(loop, taken=taken)
    if (
        jam.carried(_writes(loop) | jam.dependent)
        or jam.dependent & read_after
        or jam.lane_flow() is not None
        or not (ordered or _every_loop_shares_a_load(loop.body, jam.dependent))
        or extent * _lane_array_bytes(loop.body, jam.dependent) > MAX_LANE_ARRAY_BYTES
    ):
        return None
    return jam


def _lane_array_bytes(stmts: list[ast.stmt], dependent: set[str]) -> int:
    """The bytes of the lane arrays in *stmts* a jam copies per lane: those
    the lanes write.  Copies past :data:`MAX_LANE_ARRAY_BYTES` per thread
    cost more than the jam saves."""
    total = 0
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Assign)
                and isinstance(call := node.value, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "_metal_lane_array"
                and any(_writes(t) & dependent for t in node.targets)
            ):
                dtype, length = (cast("ast.Constant", a).value for a in call.args)
                assert isinstance(dtype, str) and isinstance(length, int)
                total += MSL_SCALAR_BYTES[dtype] * length
    return total


def _copies_made(stmts: list[ast.stmt]) -> int:
    """An estimate of the most copies of one statement the earlier jams of
    *stmts* made: one they renamed ``n__lane<l>`` has ``l + 1`` or more per
    jam (a copy that only took its lane as a constant has no such name)."""
    best = 1
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                copies = math.prod(int(i) + 1 for i in _LANE_COPY.findall(node.id))
                best = max(best, copies)
    return best


def _every_loop_shares_a_load(stmts: list[ast.stmt], dependent: set[str]) -> bool:
    """Whether *stmts* hold a ``for`` loop, and each outermost one loads
    something without touching a lane-dependent name.  An inner lane loop is
    no such loop: what it would share is an element already broadcast to its
    lanes."""
    loops: list[ast.For] = []

    def outermost(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For) and not is_lane_loop(stmt):
                loops.append(stmt)
            elif isinstance(stmt, (ast.For, ast.If)):
                outermost(stmt.body + stmt.orelse)

    def shares(stmt: ast.stmt) -> bool:
        if isinstance(stmt, (ast.For, ast.If)):
            return any(map(shares, stmt.body + stmt.orelse))
        return not (_reads(stmt) | _writes(stmt)) & dependent and any(
            tl_load(n) for n in ast.walk(stmt)
        )

    outermost(stmts)
    return bool(loops) and all(any(map(shares, loop.body)) for loop in loops)


#: The select a masked load becomes when it loads unconditionally
#: (``msl_ast_walker.select_masked_loads``): ``_helion_masked(load, mask,
#: other)``.
MASKED_LOAD = "_helion_masked"

#: The keyword of a masked ``tl.load`` that carries the same pointer with
#: each masked position moved inside its dim, so the load can run
#: unconditionally at an address that keeps a lane's consecutive elements
#: consecutive (``msl_ast_walker.select_masked_loads``).
INSIDE_LOAD = "_helion_inside"

#: The prefix of a module global holding ``(buffer, index)`` for a load's
#: full ``:`` slice of the buffer that no mask bounds (``memory_ops``):
#: its index walks positions 0 to the dim's size
#: (``msl_ast_walker.select_masked_loads``).
INSIDE_SLICE_GLOBAL = "_METAL_INSIDE_SLICE_"


def tl_load(node: ast.AST) -> ast.Call | None:
    """*node* if it is a ``tl.load`` call: a read of device memory."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == "load"
    ):
        return node
    return None


def tl_store(node: ast.AST) -> ast.Call | None:
    """*node* if it is a ``tl.store`` call: a write of device memory."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == "store"
    ):
        return node
    return None


def is_store(node: ast.AST) -> TypeGuard[ast.Call]:
    """Whether ``node`` is a ``tl.store(ptr, value, mask)`` (:func:`tl_store`).

    Codegen always passes all three arguments positionally. Atomic RMWs
    use their own marker (``msl_expr.ATOMIC_ADD``).
    """
    return tl_store(node) is not None


def pointer_base(ptr: ast.expr) -> str | None:
    """The tensor a ``tl.store`` or ``tl.load`` address points into: the
    base of ``base + offset``, as codegen writes every address."""
    while isinstance(ptr, ast.BinOp) and isinstance(ptr.op, ast.Add):
        ptr = ptr.left
    return ptr.id if isinstance(ptr, ast.Name) else None


#: The thread-position arrays a subscript reads without device memory.
_POSITIONS = frozenset({"tid", "tgid"})


def subscript_read(node: ast.AST) -> str | None:
    """The buffer *node* reads if it is a subscript load, ``idx[0]``: how a
    scalar tensor's element is read (``MetalBackend.scalar_tensor_index_expr``),
    a read of device memory like ``tl.load``."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Name)
        and node.value.id not in _POSITIONS
    ):
        return node.value.id
    return None


def names_in(stmts: list[ast.stmt]) -> set[str]:
    """Every name ``stmts`` mention, read or written."""
    return {
        node.id
        for stmt in stmts
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }


def load_mask_other(load: ast.Call) -> tuple[ast.expr, ast.expr | None] | None:
    """The mask and fill value (None if it has none) of
    ``tl.load(ptr, mask, other)``, or None for an unmasked load."""
    if len(load.args) < 2:
        return None
    mask = load.args[1]
    if isinstance(mask, ast.Constant) and mask.value is None:
        return None
    other = load.args[2] if len(load.args) > 2 else None
    return mask, next((k.value for k in load.keywords if k.arg == "other"), other)


def balanced_combine(reduction_type: str, parts: list[str]) -> str:
    """Combine *parts* pairwise, level by level, so nesting grows with the
    log of the lane count; an odd part is carried up to the next level."""
    while len(parts) > 1:
        pairs = [
            combine_expr(reduction_type, lhs, rhs)
            for lhs, rhs in zip(parts[::2], parts[1::2], strict=False)
        ]
        parts = pairs + parts[2 * len(pairs) :]
    return parts[0]


def _is_fold(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in (LANE_FOLD, LANE_TOPK)
    )


def _fold_lane(fold: ast.Call) -> ast.expr:
    """The lane a fold marker folds over."""
    assert isinstance(fold.func, ast.Name)
    return fold.args[2] if fold.func.id == LANE_FOLD else fold.args[-1]


def _fold_values(fold: ast.Call) -> list[ast.expr]:
    """What a fold marker reads: a fold its value, a top-k its state and
    its push's arguments."""
    assert isinstance(fold.func, ast.Name)
    return [fold.args[1]] if fold.func.id == LANE_FOLD else fold.args[1:-1]


def _is_fold_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Assign) and _is_fold(stmt.value)


def _marker(stmt: ast.AST, name: str) -> ast.Call | None:
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(call := stmt.value, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == name
    ):
        return call
    return None


def _is_once_marker(stmt: ast.AST) -> bool:
    return _marker(stmt, LANE_ONCE) is not None


def _marker_lane(call: ast.Call) -> str:
    """The lane a jam or run-once marker names, its first argument."""
    lane = call.args[0]
    assert isinstance(lane, ast.Name)
    return lane.id


def _all_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """*stmts* and every statement nested in them."""
    return [
        node for stmt in stmts for node in ast.walk(stmt) if isinstance(node, ast.stmt)
    ]


def folded_lanes(stmts: list[ast.stmt]) -> set[str]:
    """The lanes whose loops :func:`unroll_lane_folds` jams: those a fold or
    a ``LANE_JAM`` marker names."""
    return _fold_lanes(stmts) | {
        _marker_lane(call)
        for node in _all_stmts(stmts)
        if (call := _marker(node, LANE_JAM)) is not None
    }


def _fold_lanes(stmts: list[ast.stmt]) -> set[str]:
    """The lanes a fold in *stmts* names."""
    lanes: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if _is_fold(node):
                assert isinstance(node, ast.Call)
                lane = _fold_lane(node)
                assert isinstance(lane, ast.Name)
                lanes.add(lane.id)
    return lanes


def _once_where_jam_fails(body: list[ast.stmt], lanes: set[str]) -> list[ast.stmt]:
    """*body* with the ``LANE_JAM`` markers of each lane loop that only they
    ask to jam, and that :class:`LaneJam` can't jam, made ``LANE_ONCE``
    markers, and those lanes taken out of *lanes*: the loop branches on a
    lane-dependent value (a per-element ``if`` on a top-k's results),
    carries one from lane to lane, or has a statement the jam can't copy
    per lane (:meth:`LaneJam.blocked`).  The selection then runs in the loop's
    first lane, and every lane reads its results (:func:`_run_once`)."""
    marked_only = lanes - _fold_lanes(body)
    failing = set()
    for node in _all_stmts(body):
        if is_lane_loop(node) and (lane := cast("ast.Name", node.target).id) in (
            marked_only
        ):
            jam = LaneJam(node)
            if jam.blocked() is not None:
                failing.add(lane)
    if not failing:
        return body
    lanes -= failing

    class _ToOnce(ast.NodeTransformer):
        def visit_Expr(self, node: ast.Expr) -> ast.Expr:
            call = _marker(node, LANE_JAM)
            if call is None or _marker_lane(call) not in failing:
                return node
            once = ast.Call(ast.Name(LANE_ONCE, ast.Load()), call.args, [])
            return ast.copy_location(ast.Expr(once), node)

    return [_ToOnce().visit(stmt) for stmt in copy.deepcopy(body)]


def _reads(node: ast.AST) -> set[str]:
    """Names *node* reads.  A fold reads only its value (a top-k its state
    and its push's arguments): its result is the same for every lane."""
    found: set[str] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if _is_fold(current):
            assert isinstance(current, ast.Call)
            pending.extend(_fold_values(current))
        elif isinstance(current, ast.Name):
            if isinstance(current.ctx, ast.Load):
                found.add(current.id)
        else:
            pending.extend(ast.iter_child_nodes(current))
    return found


def _writes(tree: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


#: The element store into a lane array (``lane_reduction``'s kept loads,
#: ``mpp_matmul``'s staged loads): ``_metal_lane_put(array, index, value)``.
LANE_PUT = "_metal_lane_put"


def _array_writes(tree: ast.AST, lane: str) -> set[str]:
    """The lane arrays *tree* stores into at an index that doesn't read
    *lane*.  Such an array is one per lane once a stored value depends on
    the lane: every lane's copy of the store writes the same element.  An
    array indexed by *lane* itself has one element per lane and stays
    shared."""
    return {
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == LANE_PUT
        and isinstance(node.args[0], ast.Name)
        and lane not in _reads(node.args[1])
    }


#: The bfloat in the high half of a float, which a float widened from a
#: bfloat holds exactly: the read of a bfloat lane array's element
#: (:func:`widen_bfloat_lane_arrays`; ``metal_jit`` emits its definition
#: when it is referenced).
BF16_TRUNC = "helion_bf16_trunc"
BF16_TRUNC_PREAMBLE = f"""inline bfloat {BF16_TRUNC}(float v) {{
    return as_type<bfloat>(ushort(as_type<uint>(v) >> 16));
}}"""


def _is_call(node: ast.AST, name: str) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    )


class _NarrowBf16LaneReads(ast.NodeTransformer):
    def __init__(self, arrays: set[str]) -> None:
        self.arrays = arrays

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if not (
            _is_call(node, "_metal_lane_get")
            and isinstance(array := node.args[0], ast.Name)
            and array.id in self.arrays
        ):
            return node
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=BF16_TRUNC, ctx=ast.Load()), args=[node], keywords=[]
            ),
            node,
        )


def widen_bfloat_lane_arrays(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """*stmts* with each bfloat lane array kept in float: declared ``float``,
    so that its stores widen their values, and each read narrowed back
    through :data:`BF16_TRUNC`, both exact.

    Metal miscompiles per-thread bfloat arrays: with 512 bytes of them per
    thread (32 arrays of 8 elements, as the jam over a scalar contraction's
    32 head-dim lanes copies one array of 8 keys, or 16 of 16), some
    elements read back as signed zeros.  A bfloat value bit-cast into a
    ushort or half array reads back wrong too; float arrays of the same
    values read back exact, as do half and ushort arrays of values that
    never were bfloat.  The float elements take twice the bytes; the budgets
    (:class:`LaneArrayBudget`, :func:`_lane_array_bytes`) count them as the
    bfloat values they hold, which ran as fast as bfloat arrays (welford,
    softmax and a row norm at 8 to 32 lanes on an M5 Max).  The read takes
    the bits as they are: no rounding, and no float -> bfloat conversion,
    which Metal miscompiles in lane copies (:func:`_round_bf16_cast`)."""
    arrays: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Assign)
                and _is_call(node.value, "_metal_lane_array")
                and (element := cast("ast.Constant", node.value.args[0])).value
                == "bfloat"
            ):
                element.value = "float"
                arrays.update(t.id for t in node.targets if isinstance(t, ast.Name))
    if not arrays:
        return stmts
    return [_NarrowBf16LaneReads(arrays).visit(stmt) for stmt in stmts]


#: The integer-rounded float -> bfloat conversion every lane copy uses
#: (``metal_jit`` emits its definition when it is referenced).
BF16_CAST = "helion_bf16_cast"


def _round_bf16_cast(node: ast.Call) -> ast.AST:
    """``node``, or for a ``static_cast`` to bfloat the same conversion
    through :data:`BF16_CAST`: Metal miscompiles float -> bfloat conversions
    that lane copies multiply (exact in float16 and float32 at the same
    MSL), and its own cast flushes bfloat subnormals; BF16_CAST rounds in
    integer arithmetic, as the MPP path's float tiles do."""
    if (
        isinstance(node.func, ast.Name)
        and node.func.id == "static_cast"
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "bfloat"
    ):
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=BF16_CAST, ctx=ast.Load()),
                args=node.args[1:],
                keywords=[],
            ),
            node,
        )
    return node


class _RoundBf16(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        return _round_bf16_cast(node)


def round_bf16_casts(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """``stmts`` with each conversion to bfloat through :data:`BF16_CAST`
    (:func:`_round_bf16_cast`), as lane copies convert."""
    return [_RoundBf16().visit(copy.deepcopy(stmt)) for stmt in stmts]


def _converted_scalar(node: ast.Call, scalars: frozenset[str]) -> ast.expr | None:
    """The value ``node`` converts to bfloat when it is one of ``scalars``,
    as is or through float (``static_cast(bfloat, static_cast(float, s))``,
    ``bfloat(s)``), otherwise None."""
    if not isinstance(node.func, ast.Name):
        return None
    if (
        node.func.id == "static_cast"
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "bfloat"
    ):
        value = node.args[1]
    elif node.func.id == "bfloat" and len(node.args) == 1:
        value = node.args[0]
    else:
        return None
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "static_cast"
        and isinstance(value.args[0], ast.Name)
        and value.args[0].id == "float"
    ):
        value = value.args[1]
    if isinstance(value, ast.Name) and value.id in scalars:
        return value
    return None


class _RoundScalarBf16(ast.NodeTransformer):
    def __init__(self, scalars: frozenset[str]) -> None:
        self.scalars = scalars

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        value = _converted_scalar(node, self.scalars)
        if value is None:
            return node
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=BF16_CAST, ctx=ast.Load()), args=[value], keywords=[]
            ),
            node,
        )


def round_bf16_scalar_casts(
    stmts: list[ast.stmt],
    scalars: frozenset[str],
    zero_dim: frozenset[str] = frozenset(),
) -> list[ast.stmt]:
    """``stmts`` with each conversion to bfloat of a scalar bound by value
    (``scalars``), or of a value loaded from a 0-dim tensor (``zero_dim``),
    through :data:`BF16_CAST`.  Metal turns
    ``static_cast<bfloat>(s)`` of such a float into 0 when the kernel also
    reads ``s`` as a float (a compare ``x > s`` beside a product ``x * s``).
    The integer rounding rounds to nearest even as Metal's cast does, keeps
    the bfloat subnormals that cast flushes, as torch keeps them, and keeps
    a NaN's sign.  A sum, difference, product or negation of such scalars
    and literals binds as a scalar of its own (``-s`` as ``host_float``); a
    quotient, a power or a mix with an int argument stays a device value
    and keeps Metal's cast, which converts such a value right."""
    scalars = scalars | _zero_dim_loads(stmts, zero_dim)
    if not scalars:
        return stmts
    return [_RoundScalarBf16(scalars).visit(stmt) for stmt in stmts]


def _zero_dim_loads(stmts: list[ast.stmt], zero_dim: frozenset[str]) -> set[str]:
    """The names every assignment of which loads one of the 0-dim tensors
    ``zero_dim`` (``load = tl.load(s + 0, None)``)."""

    def zero_dim_pointer(node: ast.expr) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            if isinstance(node.right, ast.Constant):
                node = node.left
        return isinstance(node, ast.Name) and node.id in zero_dim

    loads: set[str] = set()
    others: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            value = node.value
            loaded = (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "load"
                and bool(value.args)
                and zero_dim_pointer(value.args[0])
            )
            (loads if loaded else others).add(node.targets[0].id)
    return loads - others


class _RenameLane(ast.NodeTransformer):
    def __init__(self, bases: Mapping[str, str], lane: str, index: int) -> None:
        self.bases = bases
        self.lane = lane
        self.index = index

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        return _round_bf16_cast(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.lane:
            return ast.copy_location(ast.Constant(value=self.index), node)
        if (base := self.bases.get(node.id)) is not None:
            return ast.copy_location(
                ast.Name(id=f"{base}{LANE_SUFFIX}{self.index}", ctx=node.ctx), node
            )
        return node


def _lane_copy(node: _Node, bases: Mapping[str, str], lane: str, index: int) -> _Node:
    return _RenameLane(bases, lane, index).visit(copy.deepcopy(node))


def _copy_base(name: str, taken: set[str]) -> str:
    """The base of *name*'s lane copies (:class:`LaneJam`): *name*, unless
    a taken name is spelled like one of its copies or like the vector
    ``msl_phases.vector_coherent_loads`` reads four of them into
    (``<base>__lane<l>``, ``<base>__vec<l>``, a later jam's copies of it
    included)."""

    def copied(base: str) -> bool:
        spelled = re.compile(rf"{re.escape(base)}(?:{LANE_SUFFIX}|__vec)\d")
        return any(spelled.match(t) for t in taken)

    if not copied(name):
        return name
    base = next(
        b
        for b in (f"{name}_{k}" for k in itertools.count())
        if b not in taken and not copied(b)
    )
    taken.add(base)
    return base


def lane_extent(loop: ast.For) -> int | None:
    """The constant trip count of the lane loop *loop*, if it has one."""
    loop_iter = loop.iter
    if (
        isinstance(loop_iter, ast.Call)
        and isinstance(loop_iter.func, ast.Name)
        and loop_iter.func.id == "range"
        and len(loop_iter.args) == 1
        and isinstance(loop_iter.args[0], ast.Constant)
        and isinstance(loop_iter.args[0].value, int)
    ):
        return loop_iter.args[0].value
    return None


def const_extent(loop: ast.For) -> int:
    """The constant trip count of the lane loop *loop*."""
    extent = lane_extent(loop)
    assert extent is not None, (
        f"lane loop without a constant extent: {ast.unparse(loop.iter)}"
    )
    return extent


def _never(stmt: ast.stmt) -> set[str] | None:
    return None


def _exposed_reads(
    stmts: list[ast.stmt],
    assigned: set[str],
    unit_reads: Callable[[ast.stmt], set[str] | None] = _never,
) -> set[str]:
    """The names *stmts* read where they haven't definitely assigned them
    (nor are they in *assigned*); *unit_reads* gives what a statement run
    whole reads, None for one to walk.  An ``if`` assigns what both
    branches assign, a ``for`` body nothing past the loop: MSL scopes a
    declaration to its block, so a value assigned only there is gone after
    it."""
    found: set[str] = set()

    def walk(stmts: list[ast.stmt], assigned: set[str]) -> set[str]:
        assigned = set(assigned)
        for stmt in stmts:
            reads = unit_reads(stmt)
            if isinstance(stmt, ast.For) and reads is None:
                found.update(_reads(stmt.iter) - assigned)
                walk(stmt.body, assigned | _writes(stmt.target))
            elif isinstance(stmt, ast.If) and reads is None:
                found.update(_reads(stmt.test) - assigned)
                assigned |= walk(stmt.body, assigned) & walk(stmt.orelse, assigned)
            else:
                found.update((_reads(stmt) if reads is None else reads) - assigned)
                assigned |= _writes(stmt)
        return assigned

    walk(stmts, assigned)
    return found


class LaneJam:
    """The body of the lane loop *loop*, jammed across its lanes.

    *run_once* returns the names a statement reads when the caller runs it
    once as a whole, and None for any other statement.  The jam neither
    looks inside such a statement nor copies it, and its targets are
    lane-independent; :meth:`lane_reading_units` lists the ones that read a
    lane-dependent name anyway, which the caller must reject.

    A lane-dependent name ``n``'s copy for lane ``l`` is ``n__lane<l>``,
    unless *taken*, the kernel's names, holds a name spelled like a copy of
    ``n`` (:func:`_copy_base`): its copies are then ``n_<k>__lane<l>`` for
    the first ``k`` no taken name is spelled like, and *taken* records the
    base so no other jam picks it.
    """

    def __init__(
        self,
        loop: ast.For,
        run_once: Callable[[ast.stmt], set[str] | None] = _never,
        taken: set[str] | None = None,
    ) -> None:
        assert isinstance(loop.target, ast.Name)
        self.loop = loop
        self.lane = loop.target.id
        self.extent = const_extent(loop)
        self.run_once = run_once
        self.dependent = self._lane_dependent()
        self.bases = {
            name: name if taken is None else _copy_base(name, taken)
            for name in sorted(self.dependent)
        }

    def _own_fold(self, stmt: ast.stmt) -> bool:
        """Whether *stmt* is a fold over this loop's lane (one over a lane
        loop nested in this one is that loop's to expand)."""
        if not _is_fold_stmt(stmt):
            return False
        assert isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
        lane = _fold_lane(stmt.value)
        return isinstance(lane, ast.Name) and lane.id == self.lane

    def _own_marker(self, stmt: ast.stmt) -> bool:
        call = _marker(stmt, LANE_JAM)
        return call is not None and _marker_lane(call) == self.lane

    def _unit_reads(self, stmt: ast.stmt) -> set[str] | None:
        if self._own_fold(stmt):
            return _reads(stmt)
        return self.run_once(stmt)

    def _simple(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.For, ast.If)) and self._unit_reads(stmt) is None:
                out.extend(self._simple(stmt.body))
                out.extend(self._simple(stmt.orelse))
            else:
                out.append(stmt)
        return out

    def _lane_dependent(self) -> set[str]:
        """The lane and, to a fixpoint, every name written by a statement
        that reads a lane-dependent name, a lane array stored into included
        (see ``_array_writes``).  A unit's targets are lane-independent."""
        dependent = {self.lane}
        simple = [
            stmt
            for stmt in self._simple(self.loop.body)
            if self._unit_reads(stmt) is None
        ]
        changed = True
        while changed:
            changed = False
            for stmt in simple:
                written = _writes(stmt) | _array_writes(stmt, self.lane)
                if written - dependent and _reads(stmt) & dependent:
                    dependent |= written
                    changed = True
        return dependent

    def carried(self, names: set[str] | None = None) -> set[str]:
        """The lane-dependent names (or *names*) read where the body hasn't
        definitely assigned them: each would carry from one lane to the
        next, which a copy per lane can't hold."""
        tracked = self.dependent if names is None else names
        return _exposed_reads(self.loop.body, {self.lane}, self._unit_reads) & tracked

    def lane_reading_units(self) -> list[ast.stmt]:
        """The caller's run-once statements that read a lane-dependent name."""
        found: list[ast.stmt] = []

        def walk(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                if self._own_fold(stmt):
                    continue
                reads = self.run_once(stmt)
                if reads is not None:
                    if reads & self.dependent:
                        found.append(stmt)
                elif isinstance(stmt, (ast.For, ast.If)):
                    walk(stmt.body)
                    walk(stmt.orelse)

        walk(self.loop.body)
        return found

    def blocked(self) -> str | None:
        """Why the jam can't take the loop, or None: it copies each
        lane-dependent assignment and expression per lane, so a
        lane-dependent name read before the body assigns it
        (:meth:`carried`), a ``for`` or ``if`` whose header reads one, and
        any other statement that touches one (an augmented assignment, a
        ``while``) can't be jammed."""
        if carried := self.carried():
            return f"carries {min(carried)} across lanes"
        return self.lane_flow()

    def lane_flow(self, stmts: list[ast.stmt] | None = None) -> str | None:
        """Why :meth:`_jam` can't copy a statement of *stmts* (the loop's
        body by default) per lane, or None: :meth:`blocked` without the
        carried check, for callers that have made a broader one."""
        if stmts is None:
            stmts = self.loop.body
        for stmt in stmts:
            if _is_fold_stmt(stmt) or self.run_once(stmt) is not None:
                continue
            if isinstance(stmt, (ast.For, ast.If)):
                header = stmt.iter if isinstance(stmt, ast.For) else stmt.test
                if _reads(header) & self.dependent:
                    return (
                        "has control flow on a lane-dependent value "
                        f"({ast.unparse(header)})"
                    )
                found = self.lane_flow(stmt.body) or self.lane_flow(stmt.orelse)
                if found is not None:
                    return found
            elif (_reads(stmt) | _writes(stmt)) & self.dependent and not isinstance(
                stmt, (ast.Assign, ast.Expr)
            ):
                line = ast.unparse(stmt).split("\n", 1)[0]
                return f"has a statement the jam can't copy per lane ({line})"
        return None

    def jam(self) -> list[ast.stmt]:
        """The jammed body; the names it renamed are ``dependent``."""
        return self._jam(self.loop.body)

    def _jam(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            if self._own_marker(stmt):
                continue
            if self._own_fold(stmt):
                assert isinstance(stmt, ast.Assign)
                out.extend(self._jam_fold(stmt))
            elif self.run_once(stmt) is not None:
                out.append(stmt)
            elif isinstance(stmt, (ast.For, ast.If)):
                header = stmt.iter if isinstance(stmt, ast.For) else stmt.test
                assert not _reads(header) & self.dependent, (
                    f"control flow on a lane-dependent value: {ast.unparse(header)}"
                )
                jammed = copy.copy(stmt)
                jammed.body = self._jam(stmt.body)
                jammed.orelse = self._jam(stmt.orelse)
                out.append(jammed)
            elif (_reads(stmt) | _writes(stmt)) & self.dependent:
                assert isinstance(stmt, (ast.Assign, ast.Expr)), ast.unparse(stmt)
                out.extend(
                    _lane_copy(stmt, self.bases, self.lane, index)
                    for index in range(self.extent)
                )
            else:
                out.append(stmt)
        return out

    def _jam_fold(self, stmt: ast.Assign) -> list[ast.stmt]:
        fold = stmt.value
        assert isinstance(fold, ast.Call) and isinstance(fold.func, ast.Name)
        (target,) = stmt.targets
        if fold.func.id == LANE_TOPK:
            return self._jam_topk(target, fold, stmt)
        op, value, fold_lane, acc_type = fold.args
        assert isinstance(target, ast.Name) and target.id not in self.dependent
        assert isinstance(fold_lane, ast.Name) and fold_lane.id == self.lane
        assert isinstance(op, ast.Constant) and isinstance(op.value, str)
        assert isinstance(acc_type, ast.Constant) and isinstance(acc_type.value, str)
        parts = []
        for index in range(self.extent):
            lane_value = ast.unparse(_lane_copy(value, self.bases, self.lane, index))
            parts.append(cast_source(acc_type.value, lane_value))
        jammed = ast.parse(f"{target.id} = {balanced_combine(op.value, parts)}").body[0]
        return [ast.copy_location(jammed, stmt)]

    def _jam_topk(
        self, target: ast.expr, fold: ast.Call, stmt: ast.Assign
    ) -> list[ast.stmt]:
        """``s = push(s, *args)`` for each lane's ``args``, in lane order."""
        push, state, *args, fold_lane = fold.args
        assert isinstance(target, ast.Name) and target.id not in self.dependent
        assert isinstance(state, ast.Name) and state.id == target.id
        assert isinstance(fold_lane, ast.Name) and fold_lane.id == self.lane
        return [
            ast.copy_location(
                ast.Assign(
                    targets=[ast.Name(id=target.id, ctx=ast.Store())],
                    value=ast.Call(
                        func=copy.deepcopy(push),
                        args=[
                            ast.Name(id=state.id, ctx=ast.Load()),
                            *(
                                _lane_copy(arg, self.bases, self.lane, index)
                                for arg in args
                            ),
                        ],
                        keywords=[],
                    ),
                ),
                stmt,
            )
            for index in range(self.extent)
        ]


def _unroll(
    stmts: list[ast.stmt],
    lanes: set[str],
    lane_names: set[str],
    taken: set[str] | None,
) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for stmt in stmts:
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in lanes
        ):
            jam = LaneJam(stmt, taken=taken)
            if (why := jam.blocked()) is not None:
                # The fold needs every lane's value at once, so the loop
                # can't stay rolled.
                raise exc.BackendUnsupported(
                    "metal",
                    f"a reduction over a dim walked in lanes whose lane loop {why}; "
                    "give the dim more threads (num_warps) or move the control "
                    "flow out of the tile",
                )
            lane_names |= jam.dependent
            # A lane loop nested in this one may carry a fold of its own (a
            # top-k over one dim read in the lane loop of its results' dim).
            out.extend(_unroll(jam.jam(), lanes, lane_names, taken))
        elif isinstance(stmt, (ast.For, ast.If)):
            unrolled = copy.copy(stmt)
            unrolled.body = _unroll(stmt.body, lanes, lane_names, taken)
            unrolled.orelse = _unroll(stmt.orelse, lanes, lane_names, taken)
            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                unrolled.body = _run_once(unrolled.body, stmt.target.id)
            out.append(unrolled)
        else:
            out.append(stmt)
    return out


#: Why a top-k's results' lane loop runs its selection in its first lane
#: (``LANE_ONCE``), for :func:`_guard_once`'s refusals.
_ONCE_CAUSE = (
    "torch.topk read in a lane loop no jam unrolls (more than "
    f"{MAX_LANE_COPIES} lanes, control flow on a lane-dependent value, a "
    "value carried between its lanes, or a statement it can't copy per lane)"
)
_ONCE_ADVICE = (
    "give the results' dim more threads (num_warps), or move the control "
    "flow out of the tile"
)


def _run_once(body: list[ast.stmt], lane: str) -> list[ast.stmt]:
    """*body*, the body of the loop over *lane*, with each top-k selection
    its ``LANE_ONCE`` markers name under ``if lane == 0``: the statements
    from the one initializing the state to the marker.  Nothing they assign
    but the state may be read after them, and they may store nothing: the
    other lanes skip them.  A marker may sit in an ``if`` whose test reads
    no name the loop assigns, which every lane takes alike; one in any other
    block (a loop's, an ``if`` the lanes may take apart) is refused, since
    the other lanes would read another iteration's results, or none."""
    if not _has_once(body, lane):
        return body
    varying = {lane}.union(*map(_writes, body))
    return _guard_once(body, lane, varying, set())


def _has_once(stmts: list[ast.stmt], lane: str) -> bool:
    """Whether *stmts* hold a ``LANE_ONCE`` marker of *lane*."""
    return any(
        (call := _marker(node, LANE_ONCE)) is not None and _marker_lane(call) == lane
        for node in _all_stmts(stmts)
    )


def _guard_once(
    body: list[ast.stmt], lane: str, varying: set[str], later: set[str]
) -> list[ast.stmt]:
    """:func:`_run_once` over one block of the loop's body, *varying* the
    names that can differ between its lanes and *later* the names read
    after the block in the same lane."""
    out: list[ast.stmt] = []
    for i, stmt in enumerate(body):
        call = _marker(stmt, LANE_ONCE)
        own = call is not None and _marker_lane(call) == lane
        if not own and not _has_once([stmt], lane):
            out.append(stmt)
            continue
        after = later.union(*map(_reads, body[i + 1 :]))
        if isinstance(stmt, ast.If) and not _reads(stmt.test) & varying:
            guarded = copy.copy(stmt)
            guarded.body = _guard_once(stmt.body, lane, varying, after)
            guarded.orelse = _guard_once(stmt.orelse, lane, varying, after)
            out.append(guarded)
            continue
        if not own:
            raise exc.BackendUnsupported(
                "metal",
                f"{_ONCE_CAUSE}, its selection in a loop or a lane-dependent if "
                "inside it: the selection runs in the loop's first lane only, "
                "and the other lanes would read another iteration's results, "
                f"or none; {_ONCE_ADVICE}",
            )
        assert call is not None
        _lane, state, init = call.args
        assert isinstance(state, ast.Name) and isinstance(init, ast.Name)
        starts = [
            j
            for j, earlier in enumerate(out)
            if isinstance(earlier, ast.Assign)
            and isinstance(target := earlier.targets[0], ast.Name)
            and target.id == state.id
            and isinstance(earlier.value, ast.Call)
            and isinstance(earlier.value.func, ast.Name)
            and earlier.value.func.id == init.id
        ]
        if not starts:
            raise exc.BackendUnsupported(
                "metal",
                f"{_ONCE_CAUSE}, its selection starting in another block than "
                "it ends in: the selection runs in the loop's first lane only; "
                f"{_ONCE_ADVICE}",
            )
        selection = out[starts[-1] :]
        leaked = set().union(set(), *map(_writes, selection)) - {state.id}
        stores = [
            node
            for node in _all_stmts(selection)
            if isinstance(node, ast.Expr) and tl_store(node.value) is not None
        ]
        if leaked & after or stores:
            raise exc.BackendUnsupported(
                "metal",
                f"{_ONCE_CAUSE}, beside other work between its selection's "
                "start and end: the selection runs in the loop's first lane "
                f"only; {_ONCE_ADVICE}",
            )
        guard = ast.If(
            test=ast.Compare(
                left=ast.Name(id=lane, ctx=ast.Load()),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=0)],
            ),
            body=selection,
            orelse=[],
        )
        out[starts[-1] :] = [ast.copy_location(guard, selection[0])]
    return out
