"""The roots of a Metal kernel with several top-level loops.

The root dispatch (``ForEachProgramID``) sends each threadgroup to one root,
and every root runs in the same threadgroup: the per-axis maximum of the
thread layouts the roots' tiles take (``MetalBackend.rewrite_lowered_root``
records each).  A phased launch can instead lay the threadgroup out anew in
each root (``ticketed_phases.relayout_roots``).

A root laid out in fewer threads than its threadgroup runs its body on the
surplus threads too.  Along an axis its stores don't depend on, they
address the same elements as its own threads, so they would repeat its
stores, and an in-place update could land twice.  Along an axis it lays its
tiles out on, the tiles' masks mostly keep them from addressing anything
(``MetalBackend.thread_in_tile_mask_expr``), but a free ``hl.arange``'s
index takes no such mask.  :func:`guard_surplus_stores` keeps them from
writing.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..program_id import ForEachProgramID
from .lane_fold import is_store
from .lane_fold import names_in
from .lane_fold import pointer_base
from .lane_fold import subscript_read
from .lane_fold import tl_load
from .mpp_matmul import MARKER_PREFIX
from .msl_expr import DEVICE_BARRIER
from .msl_phases import REPEATED_READS_GLOBAL
from .store_disjoint import StoreOffsets

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_function import DeviceFunction


def case_bodies(pid: ForEachProgramID, body: list[ast.stmt]) -> list[list[ast.stmt]]:
    """The statement list of each root's case in the ``if`` tree the root
    dispatch built (``ForEachProgramID.codegen_dispatch``).  The tree sits
    in ``body``, the device function's, or in a persistent loop there; its
    branch nodes survive codegen, the lists they hold may have been
    rebuilt."""
    found: list[list[ast.stmt]] = [[] for _ in pid.cases]

    def walk(begin: int, end: int, stmts: list[ast.stmt]) -> None:
        if end - begin == 1:
            found[begin] = stmts
            return
        middle = (begin + end) // 2
        branch = pid.case_branches[middle - 1]
        assert any(stmt is branch for stmt in stmts), "root dispatch not found"
        walk(begin, middle, branch.body)
        walk(middle, end, branch.orelse)

    # A kernel with one root has no dispatch (``GenerateAST.visit_For``).
    assert len(pid.cases) > 1, pid.cases
    top = pid.case_branches[len(pid.cases) // 2 - 1]
    module = ast.Module(body=body, type_ignores=[])
    assert any(node is top for node in ast.walk(module)), "root dispatch not found"
    walk(0, len(pid.cases), [top])
    return found


def emitted_names(
    device_function: DeviceFunction, stmts: list[ast.stmt]
) -> dict[str, str]:
    """Each name in ``stmts`` mapped to the one it takes in the kernel
    ``device_function`` emits: names that codegen merges
    (``DeviceFunction.merge_variable_names``) all take the first of their
    group.  A loop-carried value is a temporary inside its loop
    (``v_1 = acc_copy_0 + load_1``) and takes the name ``acc`` only when the
    function is emitted, after these passes run."""
    return {name: device_function.variable_aliases(name)[0] for name in names_in(stmts)}


def axis_max(layouts: Sequence[tuple[int, int, int]]) -> tuple[int, int, int]:
    """The per-axis maximum of thread layouts: the threadgroup that holds
    each of them."""
    x, y, z = (max(dims[axis] for dims in layouts) for axis in range(3))
    return x, y, z


@dataclasses.dataclass
class StoreReads:
    """What a device-memory write (a ``tl.store``, or what ``store_reads``'s
    ``find`` selects) depends on (:func:`store_reads`)."""

    node: ast.Call
    #: The axes of ``tid`` it reads.
    axes: set[int]
    #: The axes of ``tid`` its pointer reads as ``tid[a]``, outside any
    #: collective: those along which threads address different elements.
    #: Its value doesn't tell the threads' elements apart, and neither do
    #: its mask and the tests around it, which only pick the threads that
    #: write, nor a collective's result, which the threads it combines share
    #: (an argmax's, though its inputs read ``tid[a]``).  This errs toward
    #: too few axes: a mask that lets one thread write still leaves the
    #: store repeated along that axis.
    address_axes: set[int]
    #: Whether it reads an MPP or fragment matmul's marker.
    matmul: bool
    #: The tensor it stores to, the base of its pointer.
    target: str
    #: The tensors loaded by all it depends on: its pointer, value and mask,
    #: and the tests and loop ranges it runs under.
    loaded: set[str]
    #: The axes of ``tid`` the tests and loop ranges it runs under read
    #: outside collectives: where the threads may take them differently (a
    #: collective's result is the same on the threads it combines).
    control_axes: set[int]
    #: The tensors the tests and loop ranges it runs under load.
    control_loads: set[str]
    #: The axes of ``tid`` its mask reads outside collectives: where the
    #: threads that write may differ.
    mask_axes: set[int]
    #: The axes of ``tid`` its value varies on, excluding collective replicas.
    #: All axes if the proof was not requested.
    value_axes: set[int]


def store_reads(
    body: list[ast.stmt],
    context: list[ast.stmt],
    renames: Mapping[str, str],
    *,
    prove_values: bool = False,
    find: Callable[[ast.AST], bool] = is_store,
) -> list[StoreReads]:
    """Memory writes selected by ``find`` and their transitive dependencies.

    By default this inspects each ``tl.store`` of ``body``. The writes
    provide pointer, value and mask in their first three positional slots.
    The tests and loop ranges they run under are counted too. A write depends on
    ``tid[a]`` for each axis ``a`` read, and on every axis for any other
    read of ``tid``.  Outside MPP and fragment matmuls, a thread learns its
    position only from ``tid``, and a collective takes all of it
    (``helion_red``), so a value computed from a reduction's result depends
    on every axis, though every thread gets the same result.  Its address
    axes count only the ``tid[a]`` its pointer reads outside collectives
    (``StoreReads.address_axes``).  The definitions come from ``context``,
    the whole device function, preamble included, so a name bound outside
    ``body`` counts; a name nothing binds is a kernel parameter, a launch
    constant, ``tgid``, a threadgroup buffer or a helper, the same on every
    thread of the threadgroup (as for ``mpp_matmul._Replicas``).  Each store
    counts only what it reads: every root runs every strategy's setup, so a
    root can hold another root's reduction index that none of its stores
    reads.  Names are taken as the emitted kernel has them (``renames``,
    :func:`emitted_names`), so a value carried through a loop depends on
    what the loop computes it from.

    A collective's result is the same on the threads it combines: along its
    axis, whose whole launched extent a group reduction combines (positions
    past its span enter as the identity); along its inputs' other axes it
    varies as they do, which its address axes count."""
    defs: dict[str, list[ast.AST]] = {}
    stores: list[tuple[ast.Call, tuple[ast.expr, ...]]] = []

    def name(written: str) -> str:
        return renames.get(written, written)

    def collect(
        stmts: list[ast.stmt],
        control: tuple[ast.expr, ...],
        found: list[tuple[ast.Call, tuple[ast.expr, ...]]] | None,
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.If, ast.While)):
                inner = (*control, stmt.test)
                collect([*stmt.body, *stmt.orelse], inner, found)
                continue
            if isinstance(stmt, ast.For):
                inner = (*control, stmt.iter)
                if found is None:
                    for node in ast.walk(stmt.target):
                        if isinstance(node, ast.Name):
                            defs.setdefault(name(node.id), []).extend(inner)
                collect([*stmt.body, *stmt.orelse], inner, found)
                continue
            for node in ast.walk(stmt):
                if found is not None:
                    if isinstance(node, ast.Call) and find(node):
                        found.append((node, control))
                    continue
                # A name, or the base of a subscript, the statement writes.
                if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(
                    node.ctx, ast.Store
                ):
                    base = node.value
                    while isinstance(base, (ast.Subscript, ast.Attribute)):
                        base = base.value
                    if isinstance(base, ast.Name):
                        defs.setdefault(name(base.id), []).extend((stmt, *control))
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    defs.setdefault(name(node.id), []).extend((stmt, *control))

    def nodes(expr: ast.AST, collectives: bool) -> Iterator[ast.AST]:
        """The nodes of ``expr``, without a collective's arguments unless
        ``collectives``: a call handed ``tid`` whole returns what the threads
        it combines share, whatever positions its inputs read."""
        stack = [expr]
        while stack:
            node = stack.pop()
            yield node
            if not collectives and isinstance(node, ast.Call):
                if any(isinstance(a, ast.Name) and a.id == "tid" for a in node.args):
                    continue
            stack.extend(ast.iter_child_nodes(node))

    def reads(
        exprs: Sequence[ast.AST],
        collectives: bool = True,
        seen: set[str] | None = None,
        collective_loads: bool = True,
    ) -> tuple[set[int], bool, bool, set[str]]:
        """What ``exprs`` read, through the definitions of the names in them,
        transitively: the axes of ``tid`` read as ``tid[a]``, whether
        ``tid`` is read whole (handed to a collective), whether a matmul's
        marker is read, and the tensors loaded.  Without ``collectives``, a
        collective counts as reading its inputs' axes but not its own.
        ``seen`` holds the names whose definitions an enclosing walk already
        follows, so a value a loop carries into a collective, which reaches
        its own definition, ends the walk.  Without
        ``collective_loads``, the tensors loaded leave out those only a
        collective's inputs load."""
        needed = list(exprs)
        seen = set() if seen is None else seen
        positions: set[int] = set()
        whole = matmul = False
        loaded: set[str] = set()
        while needed:
            expr = needed.pop()
            indexed: set[int] = set()
            for node in nodes(expr, collectives):
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "tid"
                    and isinstance(node.slice, ast.Constant)
                ):
                    positions.add(ast.literal_eval(node.slice))
                    indexed.add(id(node.value))
                elif (load := tl_load(node)) and (base := pointer_base(load.args[0])):
                    loaded.add(base)
                elif not collectives and (axis := _collective_axis(node)) is not None:
                    inputs = [
                        a
                        for a in cast("ast.Call", node).args
                        if not (isinstance(a, ast.Name) and a.id == "tid")
                    ]
                    # A copy: the names its walk reaches stay unseen by this
                    # walk, which reads their thread positions itself.
                    inner, inner_whole, _, inner_loaded = reads(
                        inputs, False, set(seen), collective_loads
                    )
                    varying = {0, 1, 2} if inner_whole else inner
                    # Every thread along the axis takes the result: a group
                    # reduction combines the whole launched axis, positions
                    # past its span entering as the identity, so a wider
                    # root beside it leaves the result the same.
                    positions |= varying - {axis}
                    if collective_loads:
                        loaded |= inner_loaded
            for node in nodes(expr, collectives):
                matmul = matmul or is_marker_call(node)
                if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                    continue
                if node.id == "tid" and id(node) not in indexed:
                    whole = True
                if name(node.id) not in seen:
                    seen.add(name(node.id))
                    needed.extend(defs.get(name(node.id), ()))
        return positions, whole, matmul, loaded

    collect(context, (), None)
    collect(body, (), stores)
    out: list[StoreReads] = []
    for node, control in stores:
        positions, whole, matmul, loaded = reads([*node.args, *control])
        address_axes, _, _, _ = reads([node.args[0]], collectives=False)
        control_positions, control_whole, _, _ = reads(control, collectives=False)
        mask_positions, mask_whole, _, _ = reads(node.args[2:], collectives=False)
        value_positions, value_whole, _, _ = (
            reads(node.args[1:2], collectives=False)
            if prove_values
            else (set(), True, False, set())
        )
        # What the tests load where each thread reads its own value: a
        # collective's result is the same on all of them whatever its inputs.
        _, _, _, control_loads = reads(
            control, collectives=False, collective_loads=False
        )
        axes = {0, 1, 2} if whole else positions
        target = pointer_base(node.args[0])
        assert target is not None, ast.unparse(node)
        out.append(
            StoreReads(
                node,
                axes,
                address_axes,
                matmul,
                target,
                loaded,
                {0, 1, 2} if control_whole else control_positions,
                control_loads,
                {0, 1, 2} if mask_whole else mask_positions,
                {0, 1, 2} if value_whole else value_positions,
            )
        )
    return out


def _collective_axis(node: ast.AST) -> int | None:
    """The axis a collective ``helion_red.group_*(..., tid, axis, ...)``
    combines its threads along, or None for another node."""
    if not isinstance(node, ast.Call):
        return None
    for i, arg in enumerate(node.args[:-1]):
        if isinstance(arg, ast.Name) and arg.id == "tid":
            axis = node.args[i + 1]
            if isinstance(axis, ast.Constant) and isinstance(axis.value, int):
                return axis.value
    return None


def contains_return(stmts: list[ast.stmt]) -> bool:
    return any(
        isinstance(node, ast.Return) for stmt in stmts for node in ast.walk(stmt)
    )


def is_marker_call(node: ast.AST) -> bool:
    """Whether ``node`` calls one of mpp_matmul's markers (``MARKER_PREFIX``):
    a matmul's call, not a name an argument or local may also take."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id.startswith(MARKER_PREFIX)
    )


def _and_into_mask(store: ast.Call, guard: str) -> None:
    """AND ``guard`` into the mask of ``store`` (``tl.store(ptr, value, mask)``)."""
    mask = store.args[2]
    store.args[2] = cast(
        "ast.expr",
        expr_from_string(guard)
        if isinstance(mask, ast.Constant) and mask.value is None
        else expr_from_string(f"({guard}) and {{mask}}", mask=mask),
    )


@dataclasses.dataclass
class GuardResult:
    """What :func:`guard_surplus_stores` couldn't make safe."""

    #: Roots whose repeated stores load a tensor that one of them writes: an
    #: in-place update that several of their threads apply.
    repeated_updates: list[int]
    #: Each tensor the repeated stores of a root write but don't load by
    #: name, mapped to the tensors that root's repeated stores load.  An
    #: argument that shares memory with one they write makes them such an
    #: update after all (``metal_jit._reject_aliased_updates``).
    repeated_reads: dict[str, set[str]]
    #: The repeated stores of those updates, each with the axes along which
    #: its threads write the same element, and the root they are in.
    update_stores: list[tuple[int, StoreReads, list[int]]] = dataclasses.field(
        default_factory=list
    )
    #: Each elected writer's target with a tensor the call must prove apart
    #: from it (``prove_store_owners``; ``lane_reduction.record_alias_checks``).
    apart: set[tuple[str, str]] = dataclasses.field(default_factory=set)


def guard_roots(
    device_function: DeviceFunction,
    root_dims: list[tuple[int, int, int]],
    frames: list[tuple[int, int, int]],
) -> tuple[list[list[ast.stmt]], GuardResult]:
    """The case body of each root in ``device_function``'s dispatch
    (:func:`case_bodies`), with its surplus threads' stores guarded in
    ``frames`` (:func:`guard_surplus_stores`), and what that left unsafe."""
    pid = device_function.pid
    assert isinstance(pid, ForEachProgramID)
    body = cast("list[ast.stmt]", device_function.body)
    bodies = case_bodies(pid, body)
    assert len(bodies) == len(root_dims), (bodies, root_dims)
    context = cast("list[ast.stmt]", [*device_function.preamble, *body])
    guarded = guard_surplus_stores(
        bodies, root_dims, frames, context, emitted_names(device_function, context)
    )
    return bodies, guarded


def guard_surplus_stores(
    bodies: list[list[ast.stmt]],
    root_dims: list[tuple[int, int, int]],
    frames: list[tuple[int, int, int]],
    context: list[ast.stmt],
    renames: Mapping[str, str],
    *,
    prove_store_owners: bool = False,
) -> GuardResult:
    """Keep the surplus threads of each root from writing, and return what
    this leaves unsafe.  A root runs on the threads of its frame: the
    launch's, or its own layout's when the phases lay the threadgroup out per
    root; ``context`` is the device function (:func:`store_reads`).

    A root lays out its recorded threads along each axis some store of it
    depends on, else one, whatever was recorded: a reduction elsewhere in
    the kernel can widen the axes recorded for every root.  Each
    ``tl.store`` of a root laid out in fewer threads than its frame takes
    ``tid < size`` on each axis where the frame is wider: on an axis the root
    lays tiles out on, that repeats their masks, and covers a free
    ``hl.arange``'s index, which has none.  The guard covers every store of
    the root alike, so a thread it leaves out writes nothing, and one it
    keeps reads back what it wrote.  The threads still run the whole body
    together, so threadgroup collectives stay whole, as the stores of a
    split fragment K loop's SIMD groups past the first do
    (``msl_ast_walker._emit_tl_store``).

    MPP and fragment matmuls take their threads implicitly: an MPP op's
    scope is every SIMD group of the launch, and a fragment tile takes the
    launch's 32 threads, of which only the first of the SIMD groups that
    split its K loop writes (``mpp_matmul.check_mpp_launch``,
    ``msl_ast_walker._emit_tl_store``).  So a matmul's result spreads over
    the launch's threads however few its root records, and each thread
    writes the elements it holds through the matmul's element loops, which
    no store guard reaches.  A root with a matmul keeps its
    stores as they are; its other stores count as run by every thread of its
    frame.

    A store still runs on ``size`` threads along each axis, and those threads
    write the same elements along each axis its pointer doesn't read as
    ``tid[a]`` (``StoreReads.address_axes``): the threads of a root's other
    tiles, of a reduction whose result it stores, tests or indexes with, or
    of a matmul beside it.  Writing a value again is harmless, but nothing
    orders one thread's store before another's load: once a root's repeated
    stores load a tensor one of them writes (``StoreReads.loaded``, through
    a value, a mask, a test or loop range around it, or an index, directly
    or by way of another repeated store), each thread may apply the update
    again.  Those roots are returned; for the others, what their repeated
    stores write and load is returned too, since an argument that shares a
    storage with one they write is another name for it.  Stores that read a
    matmul's marker take their threads from the matmul and are left out.
    A pointer that reads ``tid[a]`` counts as one element per thread along
    that axis.  Other stores' accesses to what a repeated store writes race
    as they would with a single writer; ordering threads' accesses across
    statements is left to the kernel."""
    result = GuardResult([], {})
    kernel_written = written_tensors(bodies)
    for root, (body, dims, frame) in enumerate(
        zip(bodies, root_dims, frames, strict=True)
    ):
        has_matmul = any(is_marker_call(n) for stmt in body for n in ast.walk(stmt))
        # A collective is shared over its group where the group spans the
        # root's own threads: the surplus threads of a frame wider than the
        # root write nothing.
        stores = store_reads(body, context, renames, prove_values=prove_store_owners)
        if has_matmul:
            sizes = list(frame)
        else:
            read = {axis for store in stores for axis in store.axes}
            sizes = [
                recorded if axis in read else 1 for axis, recorded in enumerate(dims)
            ]
        repeated = [
            store
            for store in stores
            if not store.matmul
            and any(
                axis not in store.address_axes and size > 1
                for axis, size in enumerate(sizes)
            )
        ]
        written = {store.target for store in repeated}
        loaded = {name for store in repeated for name in store.loaded}
        if written & loaded:
            result.repeated_updates.append(root)
            result.update_stores.extend(
                (
                    root,
                    # Its tests can differ between threads only along an
                    # axis the frame gives more than one thread: tid[a] is 0
                    # on every thread of an axis of one.
                    dataclasses.replace(
                        store,
                        control_axes={a for a in store.control_axes if frame[a] > 1},
                    ),
                    [
                        axis
                        for axis, size in enumerate(sizes)
                        if size > 1 and axis not in store.address_axes
                    ],
                )
                for store in repeated
                if store.target in loaded
            )
            # A guarded update's barriers sit under its tests, which every
            # thread must take alike: an argument passed as a tensor the
            # kernel writes (in any root) and as one a test loads would let
            # another threadgroup's store change what the threads read,
            # which metal_jit refuses at the call.
            for store in repeated:
                if store.target not in loaded or not store.control_loads:
                    continue
                for tensor in kernel_written:
                    if tested := store.control_loads - {tensor}:
                        result.repeated_reads.setdefault(tensor, set()).update(tested)
        if loaded:
            # The others repeat their writes: an argument passed as one of
            # their targets and as a tensor they load makes an update only
            # at the call, which metal_jit refuses there.  A guarded update
            # needs no record: its one writer stores between barriers.
            for target in written - loaded:
                result.repeated_reads.setdefault(target, set()).update(loaded)
        if prove_store_owners and repeated:
            # The mixed fold/slice path must elect a unique writer without
            # changing which values later loads observe. Keep alias checks
            # at launch for inputs that could share storage with a target.
            # A scalar tensor's element (``idx[0]``) is read too.
            root_reads = {name for store in stores for name in store.loaded} | {
                base
                for stmt in body
                for node in ast.walk(stmt)
                if (base := subscript_read(node)) is not None
            }
            early_exit = contains_return(body)
            active_axes = {axis for axis, size in enumerate(sizes) if size > 1}
            offsets: StoreOffsets | None = None
            for store in repeated:
                replicas = active_axes - store.address_axes
                varies = store.value_axes | store.mask_axes | store.control_axes
                if replicas & varies or store.target in root_reads or early_exit:
                    raise exc.BackendUnsupported(
                        "metal",
                        "a folded reduction beside slices whose replicated store "
                        "has no provable owner",
                    )
                for other in stores:
                    if other.node is store.node or other.target != store.target:
                        continue
                    if offsets is None:
                        offsets = StoreOffsets(context, renames, frame)
                    if not offsets.disjoint(store.node, other.node):
                        raise exc.BackendUnsupported(
                            "metal",
                            f"a folded reduction beside slices with potentially "
                            f"overlapping stores to {store.target}; electing one "
                            "writer could change their order across threads",
                        )
                _and_into_mask(
                    store.node, " and ".join(f"tid[{a}] == 0" for a in sorted(replicas))
                )
                # Distinct names are no disjointness proof: the launch refuses
                # a call that cannot prove the target apart from what the
                # root reads and the kernel writes.
                result.apart.update(
                    (store.target, other)
                    for other in (root_reads | kernel_written) - {store.target}
                )
        terms = [
            f"tid[{axis}] < {size}"
            for axis, (size, wide) in enumerate(zip(sizes, frame, strict=True))
            if size < wide
        ]
        if has_matmul or not terms:
            continue
        guard = " and ".join(terms)
        for store in stores:
            _and_into_mask(store.node, guard)
    return result


def record_repeated_reads(
    device_function: DeviceFunction, guarded: GuardResult
) -> None:
    """Record what the repeated stores of each root write and load
    (``GuardResult.repeated_reads``) for the call: arguments that share a
    storage show only there, and metal_jit refuses those that make one of
    these stores an in-place update (``metal_jit._reject_aliased_updates``)."""
    repeated_reads = {
        target: tuple(sorted(loaded))
        for target, loaded in sorted(guarded.repeated_reads.items())
    }
    if repeated_reads:
        device_function.codegen.module_statements.append(
            statement_from_string(f"{REPEATED_READS_GLOBAL} = {repeated_reads!r}")
        )


def guard_root(
    device_function: DeviceFunction,
    dims: tuple[int, int, int],
    *,
    prove_store_owners: bool = False,
) -> GuardResult:
    """What :func:`guard_surplus_stores` finds in the body of a kernel with one
    root, laid out in ``dims``, the launch's threads.  It guards the stores as
    it guards a narrower root's: the root lays out one thread along each axis
    none of its stores reads, so a store there takes ``tid[a] < 1`` and the
    threads that would write its elements again write nothing (``out[tm] =
    x[tm, 0]`` from an [8, 8] tile); and it reports the stores its own threads
    repeat."""
    body = cast("list[ast.stmt]", device_function.body)
    context = cast("list[ast.stmt]", [*device_function.preamble, *body])
    return guard_surplus_stores(
        [body],
        [dims],
        [dims],
        context,
        emitted_names(device_function, context),
        prove_store_owners=prove_store_owners,
    )


def written_tensors(bodies: list[list[ast.stmt]]) -> set[str]:
    """The tensors the stores of every root write."""
    return {
        tensor
        for body in bodies
        for stmt in body
        for node in ast.walk(stmt)
        if is_store(node) and (tensor := pointer_base(node.args[0])) is not None
    }


def write_updates_once(bodies: list[list[ast.stmt]], guarded: GuardResult) -> None:
    """Make each in-place update that several threads of a root repeat
    (``GuardResult.update_stores``) land once per element: only the thread
    at position 0 of each axis along which they write the same element
    stores it, between two device barriers.  The first keeps the store from
    landing before another thread has read the old value (its own copy of
    the update's loads, or another read of the tensor), the second makes
    the stored value visible to the threadgroup's later reads.  Every thread
    of the threadgroup runs the barriers, so the store must run on all of
    them: under no test or loop range the threads take differently
    (``StoreReads.control_axes``), nor one that loads what the kernel stores
    (``StoreReads.control_loads``), which another threadgroup may change
    between the threads' loads, and after no early return.  Its mask must
    not read those axes either (``StoreReads.mask_axes``): it may leave out
    the thread at position 0.  Other threadgroups' accesses race as they
    would with one writer."""
    written = written_tensors(bodies)
    for root, store, axes in guarded.update_stores:
        body = bodies[root]
        if (
            store.control_axes
            or store.mask_axes & set(axes)
            or store.control_loads & written
            or contains_return(body)
        ):
            raise exc.BackendUnsupported(
                "metal",
                f"an in-place update of {store.target} that several threads "
                "repeat, under a test, loop range or mask the threads take "
                "differently (or that loads what the kernel stores) or beside "
                "an early return: one of them can't apply it for all",
            )
        _and_into_mask(store.node, " and ".join(f"tid[{axis}] == 0" for axis in axes))
        stmts, index = _statement_of(body, store.node)
        barrier = f"{DEVICE_BARRIER}()"
        if not _is_barrier(stmts[index + 1] if index + 1 < len(stmts) else None):
            stmts.insert(index + 1, statement_from_string(barrier))
        if not _is_barrier(stmts[index - 1] if index > 0 else None):
            stmts.insert(index, statement_from_string(barrier))


def _is_barrier(stmt: ast.stmt | None) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == DEVICE_BARRIER
    )


def _statement_of(stmts: list[ast.stmt], call: ast.Call) -> tuple[list[ast.stmt], int]:
    """The statement list holding the expression statement of ``call``, and
    its index there."""
    for index, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Expr) and stmt.value is call:
            return stmts, index
        if not isinstance(stmt, (ast.If, ast.For, ast.While)):
            continue
        for inner in (stmt.body, stmt.orelse):
            if any(node is call for item in inner for node in ast.walk(item)):
                return _statement_of(inner, call)
    raise AssertionError(f"store not found: {ast.unparse(call)}")
