"""End the threads that a root loop has no use for, where they could race.

All root loops of a kernel share one launch, and it has the thread axes of each::

    block = hl.register_block_size(n)
    for i in hl.tile(n, block_size=block):  # axis 0
        p[i] = p[i] + g[i]
    for i, j in hl.tile([m, n], block_size=[None, block]):  # axes 0 and 1
        x[i, j] = x[i, j] + 1

With ``block=(32, 32, 1)``, 32 threads run each element of the first loop.  One that
loads ``p[i]`` after another one has stored it adds ``g[i]`` twice.

``add_thread_barriers`` orders such threads.  It runs when a loop is complete, and by
the axes that codegen knows then.  Codegen learns of an axis only when it reaches the
loop that claims it: a later grid as above, or a free ``hl.arange``.  If the first loop
has no use for the threads along such an axis, they end there::

    if pid_shared < 128:
        ...
        v = (p.iterator + ...).load() + (g.iterator + ...).load()
        if cute.arch.thread_idx()[1] > 0:
            _cute_end_block()
        (p.iterator + ...).store(v)

Unlike a barrier, this also works in a branch that some threads skip, and between the
lanes of a reduction.  A block of a persistent launch goes on with its next tile, so
there the threads stay and skip the loop::

    if cute.arch.thread_idx()[1] == 0:
        pid_0 = pid_shared
        ...

A barrier waits for all threads of the block.  In a loop that holds one, the threads run
along and only store nothing::

    if cute.arch.thread_idx()[1] == 0:
        (p.iterator + ...).store(...)

They have to fill whole warps.  Where a warp has first threads as well, it makes each
store all the same, and the test comes on top.  For a loop of three stores in a launch
with ``block=(2, 16, 1)`` that was 53.4 us instead of 41.1 (B200).  Nor may the loop take
an address or a branch from a tensor that it writes (``_follows_its_stores``): these
threads may load it before the first one stores it.  An access that this module does not
read counts as one (``_has_other_accesses``).

A loop whose barriers know one axis that it has no use for stays as it is: a barrier
waits for the whole block, so they order the threads along every such axis.  So does a
loop where the barriers for the axes that it does use happen to order the others too
(``_can_race``).

Threads that neither end, nor skip the loop, nor go without their stores get barriers:
``generate_ast`` generates the kernel again with their axis known from the start
(``LaterThreadAxes``), and the barriers for it only add to the others
(``barrier_rounds``).  A kernel that is refused with them, also by an
``InvalidConfig``, is generated without them (``LaterBarriersRefused``), and a loop that
one can hang gets none (``another_barrier_can_hang``).  Its other threads store nothing in
the loop, if a barrier parts what they follow from its store.
Else, or if the loop needs them further down, they may race (``KNOWN_GAPS.md``,
``cute-later-thread-axis-without-a-place-for-a-barrier``).
"""

from __future__ import annotations

import ast
import contextlib
from typing import TYPE_CHECKING
from typing import NamedTuple

from ... import exc
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import DeviceFunction
from ..device_function import TensorArg
from ..host_function import NoCurrentFunction
from ..loop_dependency_checker import _THROUGH_POINTERS
from ..loop_dependency_checker import _reaches
from ..loop_dependency_checker import _storage_id
from ..loop_dependency_checker import graph_accesses
from ..program_id import ForEachProgramID
from ..source_location import SyntheticLocation
from ._ast_pass_utils import EXACT_DIVISION_HELPERS
from ._ast_pass_utils import _is_proven_relocatable_assignment
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_written
from .argreduce import ORDERED_KEY_PREFIX
from .atomic_ops import _cute_leader_predicate
from .cache_policy_loads import PACKET_LOAD_HELPERS
from .idle_blocks import END_BLOCK
from .idle_blocks import _is_pdl
from .lane_loops.barriers import LaterBarriersRefused
from .loop_lengths import another_barrier_can_hang
from .packet_access import is_store_call
from .packet_access import store_pointer
from .packet_flush_names import PACKET_FLUSH_HELPER_NAMES
from .packet_flush_names import SCALAR_STORE_BY_POLICY
from .pair_lane_math import PACKED_LANE_CALLS
from .reduce_call import CTA_REDUCES
from .reduce_call import GROUPED_SHARED_REDUCES
from .reduce_call import ReduceScope
from .reduce_call import int_keyword
from .scalar_recipe import PURE_HELPERS
from .state import cute_codegen_state
from .state import cute_env_state
from .thread_block_projection import literal_launch_block
from .thread_budget import is_leader_test
from .thread_budget import thread_idx_axis

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..generate_ast import GenerateAST

    # Whether a call is of a kind.
    _Kind = Callable[[ast.Call], bool]

# Reductions over groups of consecutive threads, their size as a keyword: those within a
# warp, and those that go through shared memory, with barriers.
_WARP_REDUCTION = "cute.arch.warp_reduction"
_WARP_REDUCES = {
    ReduceScope.WARP.helper,
    "_cute_warp_reduce_max_redux",
    "_cute_warp_reduce_min_redux",
    "_cute_warp_reduce_or_redux",
}
_GROUP_REDUCES = CTA_REDUCES | GROUPED_SHARED_REDUCES | _WARP_REDUCES
# What a thread calls by its bare name and does on its own, beside
# ``backend._CUTE_PER_THREAD_HELPERS``.
_PER_THREAD_CALLS = (
    {helper.name for helper in PACKET_LOAD_HELPERS}
    | PURE_HELPERS
    | EXACT_DIVISION_HELPERS
    | {
        "_cute_nan_max",
        "_cute_nan_min",
        "abs",
        "bool",
        "float",
        "int",
        "max",
        "min",
        "range",
        # The tests of ``insert_idle_tests``: all threads of a block pass one, or none.
        END_BLOCK,
    }
    | PACKED_LANE_CALLS
    | PACKET_FLUSH_HELPER_NAMES
    | set(SCALAR_STORE_BY_POLICY.values())
)


class LaterThreadAxes(exc.Base):
    """Root loops need barriers for threads that a later loop claimed.  ``generate_ast``
    generates the kernel again with ``axes`` known from the start: the threads along
    each axis, for each such loop by its place in the kernel."""

    def __init__(self, axes: Mapping[int, Mapping[int, int]]) -> None:
        super().__init__(axes)
        self.axes = axes


def _current_root(codegen: GenerateAST) -> int:
    """The place in the kernel of the root loop that is being generated, or the number
    of root loops behind the last one."""
    pid = codegen.device_function.pid
    return len(pid.case_bodies) if isinstance(pid, ForEachProgramID) else 0


def note_mask_beside_dims(codegen: GenerateAST, masks: Iterable[str]) -> bool:
    """Keep that a node of the current root loop has ``masks`` of
    ``loop_lengths.elements_beside_dims``, unless the loop goes without them (False)."""
    state = cute_env_state(CompileEnvironment.current())
    root = _current_root(codegen)
    if root in state.masks_beside_dims_refused:
        return False
    state.masks_beside_dims.setdefault(root, set()).update(masks)
    return True


def current_masks_beside_dims() -> frozenset[str]:
    """The masks that nodes of the current root loop have beside their dims."""
    try:
        codegen = DeviceFunction.current().codegen
    except NoCurrentFunction:
        return frozenset()
    state = cute_env_state(CompileEnvironment.current())
    return frozenset(state.masks_beside_dims.get(_current_root(codegen), ()))


def note_refused_root(codegen: GenerateAST) -> None:
    """The kernel is refused: if that is in a root loop, only this loop goes without its
    masks beside dims.  Behind the last one nothing says which loop it is for, so each does."""
    state = cute_env_state(CompileEnvironment.current())
    if not state.masks_beside_dims:
        return
    root = _current_root(codegen)
    if root < len(codegen.host_function.device_ir.root_ids):
        state.masks_beside_dims = {
            masked: masks
            for masked, masks in state.masks_beside_dims.items()
            if masked == root
        }


def refuse_later_barriers(codegen: GenerateAST, error: exc.BackendUnsupported) -> None:
    """Raise ``LaterBarriersRefused`` for the refusal ``error`` if the barriers for later
    axes may be the reason: those in the root loop that is refused, or in any one where
    the kernel is refused behind the last."""
    if later := cute_env_state(CompileEnvironment.current()).later_thread_axes:
        root = _current_root(codegen)
        raise LaterBarriersRefused(str(error), {root} if root in later else later)


@contextlib.contextmanager
def later_barriers(root: int | None) -> Iterator[None]:
    """Barriers for later axes are placed in here, in the root loop ``root`` (None: other
    ones).  A refusal is theirs."""
    try:
        yield
    except exc.BackendUnsupported as error:
        if root is None:
            raise
        raise LaterBarriersRefused(str(error), {root}) from error


def barrier_rounds(
    codegen: GenerateAST, sizes: dict[int, int | None]
) -> list[tuple[dict[int, int | None], int | None]]:
    """The threads along each axis that a body of the current root loop gets barriers
    for, round by round: as codegen knows them (``sizes``; None: only the launch does),
    and then, with the place of the root loop, with those along the axes that a later
    loop claims (``LaterThreadAxes``).

    In one round a barrier for a later axis can do for one that codegen places anyway::

        c[i, :] = c[i, :].relu()  # the later axis: a barrier ahead of the store
        c[i, 0] = a[i, 0]  # the row's axis: one ahead of this store
        b[i, 0] = d[i, :].sum(-1)

    The first one orders both pairs of accesses to ``c``.  But if ``c`` and ``d`` share a
    column, the second one happens to order that, which no rule asks for (KNOWN_GAPS.md,
    cute-static-shapes-leave-overlapping-arguments-unordered).

    An axis that codegen knows keeps the size it has so far, also if a later loop has
    more threads on it: a loop masks those that it has no elements for."""
    root = _current_root(codegen)
    later = cute_env_state(CompileEnvironment.current()).later_thread_axes
    more = {
        axis: size
        for axis, size in later.get(root, {}).items()
        if sizes.get(axis, 1) == 1
    }
    return [(sizes, None), ({**sizes, **more}, root)] if more else [(sizes, None)]


def note_barriers(
    codegen: GenerateAST, sizes: Mapping[int, int | None], *, of_root: bool
) -> None:
    """Keep for ``end_idle_threads`` that a body has its barriers for the axes in
    ``sizes``: the one of the current root loop, or of a loop in it."""
    root = _current_root(codegen)
    known = frozenset(axis for axis, size in sizes.items() if size is None or size > 1)
    state = cute_codegen_state(codegen)
    state.barrier_axes[root] = state.barrier_axes.get(root, known) & known
    if of_root:
        state.barrier_roots.add(root)


def end_idle_threads(fn: DeviceFunction, body: list[ast.stmt]) -> None:
    """In ``body``, the finished kernel, end the threads that could race along an axis
    that the barriers of their root loop do not know, or keep them out of the loop."""
    codegen = fn.codegen
    block = literal_launch_block(codegen.host_statements, fn.name)
    if block is None:
        sizes = codegen.launch_thread_axis_sizes()
    else:
        sizes = dict(enumerate(block))
    # (Lanes serve an axis behind the third.)
    threads = {axis: size for axis, size in sizes.items() if size > 1 and axis < 3}
    if not threads:
        return
    roots = {} if block is None else _roots(fn, body)
    state = cute_codegen_state(codegen)
    refused = cute_env_state(CompileEnvironment.current()).later_barriers_refused
    needed: dict[int, dict[int, int]] = {}
    for index in range(len(codegen.host_function.device_ir.root_ids)):
        if index not in roots and index not in state.barrier_axes:
            continue
        known = state.barrier_axes.get(index, frozenset())
        # (The body of a register tile can have none: ``barrier_roots``.)
        own = known if index in state.barrier_roots else frozenset()
        if threads.keys() <= own:
            continue
        storages = _accessed_storages(codegen, index)
        if not _updates_a_tensor(storages):
            continue
        can_wait = index not in refused and not another_barrier_can_hang(codegen, index)
        gets_more = index in state.barrier_roots and can_wait
        idle: frozenset[int] = frozenset()
        if block is not None and (root := roots.get(index)) is not None:
            idle = _idle_axes(root.body, block, root.ahead)
            # (Barriers along one idle axis order the threads along all.)
            if idle and not idle & own and _can_race(fn, root.body, idle):
                if root.last:
                    _end_other_threads(fn, root.body, idle, storages)
                elif not _waits_for_others(root.body, block, idle):
                    _keep_other_threads_out(root.body, idle)
                elif (
                    not gets_more or _are_whole_warps(block, idle)
                ) and not _follows_its_stores(
                    fn, root.body, storages, behind_a_barrier=gets_more
                ):
                    _keep_other_threads_from_storing(root.body, idle)
                else:
                    idle = frozenset()
        axes = threads.keys() - known - idle
        if axes and index in state.barrier_axes and can_wait:
            needed[index] = {axis: threads[axis] for axis in axes}
    if needed:
        raise LaterThreadAxes(needed)


def _end_other_threads(
    fn: DeviceFunction,
    body: list[ast.stmt],
    axes: frozenset[int],
    storages: Mapping[str, set[int]],
) -> None:
    """End all threads but the first ones along ``axes`` ahead of the first loop in
    ``body``, or of the last statement that stores.  Up to there they store nothing::

        if cute.arch.thread_idx()[1] == 0:
            (p.iterator + ...).store(v_0)
        v_1 = v_0 * 2
        if cute.arch.thread_idx()[1] > 0:
            _cute_end_block()
        (q.iterator + ...).store(v_1)

    At the start of ``body`` the end is right as well, but a launch in which most warps
    end at once can take longer: 14.3 us instead of 8.2 (B200, 2,048 blocks of 4 x 32
    threads that each update a row of four elements).  With 16 times as many blocks both
    take the same time.

    It stands at the start if an element that the loop stores decides where it loads::

        v = (n.iterator + ...).load() + 1
        (n.iterator + ...).store(v)
        w = (p.iterator + v).load()

    A thread that runs along may load what the first one has stored, and ``v`` is one too
    many then."""
    ahead: list[ast.stmt] = []
    if not _follows_its_stores(fn, body, storages, behind_a_barrier=True):
        loops = [i for i, statement in enumerate(body) if _holds(statement, _is_loop)]
        stores = [i for i, statement in enumerate(body) if _holds(statement, _is_store)]
        place = min(loops[:1] + stores[-1:])
        ahead, body[:place] = body[:place], []
        _keep_other_threads_from_storing(ahead, axes)
    others = " or ".join(f"cute.arch.thread_idx()[{axis}] > 0" for axis in sorted(axes))
    with SyntheticLocation():
        end = statement_from_string(f"if {others}:\n    {END_BLOCK}()")
    body[:0] = [*ahead, end]


def _holds(node: ast.AST, kind: Callable[[ast.AST], bool]) -> bool:
    return any(map(kind, ast.walk(node)))


def _is_loop(node: ast.AST) -> bool:
    return isinstance(node, (ast.For, ast.While))


def _is_store(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and is_store_call(node)


def _keep_other_threads_out(body: list[ast.stmt], axes: frozenset[int]) -> None:
    """Let only the first threads along ``axes`` run ``body``."""
    with SyntheticLocation():
        body[:] = [_under_a_test(_cute_leader_predicate(set(axes)), body.copy())]


def _keep_other_threads_from_storing(
    body: list[ast.stmt], axes: frozenset[int]
) -> None:
    """Let only the first threads along ``axes`` store anything in ``body``."""
    guard = _GuardStores(_cute_leader_predicate(set(axes)))
    with SyntheticLocation():
        body[:] = [guard.visit(statement) for statement in body]


def _under_a_test(test: str | None, body: list[ast.stmt]) -> ast.stmt:
    guarded = statement_from_string(f"if {test}:\n    pass")
    assert isinstance(guarded, ast.If)
    guarded.body = body
    return guarded


def _waits_for_others(
    body: Sequence[ast.stmt], block: tuple[int, int, int], axes: frozenset[int]
) -> bool:
    """Whether a thread in ``body`` waits for one that is not a first one along
    ``axes``.  A barrier waits for all threads of the ``block``, and so does the one in
    a reduction in shared memory.  A shuffle waits for its whole warp, also where the
    reduction is over a part of it: ``shuffle_sync_bfly(..., mask=-1)``."""
    whole_warps = _are_whole_warps(block, axes)
    return any(
        _is_between_threads(node) and not (whole_warps and _is_in_a_warp(node))
        for statement in body
        for node in ast.walk(statement)
    )


def _are_whole_warps(block: tuple[int, int, int], axes: frozenset[int]) -> bool:
    """Whether no warp holds first threads along ``axes`` and others."""
    strides = (1, block[0], block[0] * block[1])
    return all(strides[axis] % 32 == 0 for axis in axes)


class _GuardStores(ast.NodeTransformer):
    """Put every store under a test."""

    def __init__(self, test: str | None) -> None:
        self.test = test

    def visit_Expr(self, node: ast.Expr) -> ast.stmt:
        # (Also ``p.__setitem__(i, v) if mask else None``.)
        return _under_a_test(self.test, [node]) if _holds(node, _is_store) else node


def _accessed_storages(codegen: GenerateAST, root: int) -> dict[str, set[int]]:
    """The storages that the root loop reads, writes, and updates in atomics."""
    root_id = codegen.host_function.device_ir.root_ids[root]
    storages: dict[str, set[int]] = {"read": set(), "write": set(), "atomic": set()}
    for access in graph_accesses(codegen.codegen_graphs, root_id).accesses:
        storages[access.kind].add(access.storage)
    return storages


def _updates_a_tensor(storages: Mapping[str, set[int]]) -> bool:
    """Whether the loop may write an element that it also reads (atomics alone
    commute)."""
    read, updated = storages["read"], storages["atomic"]
    return any(_reaches(s, read | updated) for s in storages["write"]) or any(
        _reaches(s, read) for s in updated
    )


# An access that names no tensor argument.
_ANY = ""


def _may_meet(tensor: str, other: str, apart: Collection[frozenset[str]]) -> bool:
    """Whether accesses to two tensor arguments may reach one element.  A caller can pass
    one tensor under two names, which have storages of their own with ``static_shapes``
    (``KNOWN_GAPS.md``, ``cute-static-shapes-leave-overlapping-arguments-unordered``).  So
    two tensors share memory unless their names are in ``apart``.  Other indices are no
    proof within a tensor: ``p[i, 0]`` and ``p[i, 1]`` are one element where a stride is
    0."""
    return (
        _ANY in (tensor, other)
        or tensor == other
        or frozenset((tensor, other)) not in apart
    )


def _tensors_of_names(fn: DeviceFunction, body: Sequence[ast.stmt]) -> dict[str, str]:
    """The tensor arguments, each by its own name and by the variables in ``body`` that
    hold an address in it, as ``_vsink_ptr = p.iterator + ...``
    (``sink_vector_loops.py``)."""
    tensors = {arg.name: arg.name for arg in fn.arguments if isinstance(arg, TensorArg)}
    addresses = {f"{name}.iterator": name for name in tensors}
    assigned = [
        (name, node)
        for statement in body
        for node in ast.walk(statement)
        if (name := assigned_name(node)) is not None and not _holds(node, _is_load)
    ]
    size = -1
    while size < (size := len(addresses)):
        for name, node in assigned:
            for inner in ast.walk(node):
                if (tensor := addresses.get(call_path_str(inner) or "")) is not None:
                    addresses[name] = tensor
    return tensors | {
        name: tensor
        for name, tensor in addresses.items()
        if not name.endswith(".iterator")
    }


def _has_other_accesses(fn: DeviceFunction, body: Sequence[ast.stmt]) -> bool:
    """Whether ``body`` accesses a tensor argument in a form that this module does not
    read: as ``p[i]``, in an atomic whose result it keeps, or in a call that is no load
    or store and takes the argument or an address in it."""
    names = _tensors_of_names(fn, body)
    nodes = [node for statement in body for node in ast.walk(statement)]
    # What loads and stores address, and what gives no more than a layout.
    places: list[ast.AST | None] = []
    for node in nodes:
        if isinstance(node, ast.Expr):
            calls = [inner for inner in ast.walk(node) if isinstance(inner, ast.Call)]
            places += [store_pointer(call) for call in calls if is_store_call(call)]
        elif isinstance(node, ast.Call) and _is_load(node):
            places.append(_load_pointer(node))
        elif (isinstance(node, ast.Assign) and assigned_name(node) in names) or (
            isinstance(node, ast.Attribute) and node.attr in ("layout", "shape")
        ):
            places.append(node.value)
    read: set[int] = set()
    while places:
        place = places.pop()
        # (An address can hold ``n[i]`` or a call that takes ``n`` in turn.)
        if place is not None and not isinstance(place, (ast.Call, ast.Subscript)):
            read.add(id(place))
            places += ast.iter_child_nodes(place)
    return any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in names
        and id(node) not in read
        for node in nodes
    )


def _reached_without_a_barrier(
    body: Sequence[ast.stmt],
    names: Mapping[str, str],
    apart: Collection[frozenset[str]],
    first: _Kind,
    second: _Kind,
) -> list[ast.Call]:
    """The calls of kind ``second`` that a thread in ``body`` can come to from one of
    kind ``first`` without a barrier between, where both may reach one element: tensors by
    their ``names`` (``_tensors_of_names``) that are not ``apart`` (``_may_meet``)."""
    reached: list[ast.Call] = []
    # The tensors accessed when a thread leaves an iteration of each loop around.
    left: list[set[str]] = [set()]

    def accesses(call: ast.Call) -> set[str]:
        """The tensors that ``call`` may access."""
        pointer = _load_pointer(call) if _is_load(call) else store_pointer(call) or call
        return {names[name] for name in names_read(pointer) & names.keys()} or {_ANY}

    def visit(statement: ast.AST, since: set[str]) -> set[str]:
        """``since`` behind the calls in ``statement``, which loads before it stores."""
        calls = [node for node in ast.walk(statement) if isinstance(node, ast.Call)]
        for call in sorted(calls, key=lambda call: not _is_load(call)):
            if call_path_str(call.func) == "cute.arch.sync_threads":
                since = set()
            if second(call) and any(
                _may_meet(x, y, apart) for x in since for y in accesses(call)
            ):
                reached.append(call)
            if first(call):
                since = since | accesses(call)
        return since

    def run(statements: Sequence[ast.stmt], since: set[str]) -> set[str]:
        """The tensors of the ``first`` accesses since the last barrier at the end of
        ``statements``, with those of ``since`` ahead of them."""
        for statement in statements:
            test = _tested(statement)
            if isinstance(statement, (ast.Break, ast.Continue)):
                left[-1] |= since
            if test is None:
                since = visit(statement, since)
                continue
            since = visit(test, since)
            if isinstance(statement, ast.If):
                since = run(statement.body, since) | run(statement.orelse, since)
            elif isinstance(statement, (ast.For, ast.While)):
                for _ in range(2):  # from one iteration into the next
                    left.append(set())
                    end = run(statement.body, since) | left.pop()
                    since = since | visit(test, end)
        return since

    run(body, set())
    return reached


def _can_race(
    fn: DeviceFunction, body: Sequence[ast.stmt], axes: frozenset[int]
) -> bool:
    """Whether threads can race that differ along ``axes`` only.  ``body`` has no use
    for these axes, so all of them do the same.  One may come from a load to a store of
    the same element without a barrier between::

        vec = cute.arch.load(<packet of p[i, :]>, ...)
        _cute_store_u32_vec(<packet of p[i, :]>, <vec minus the sum of the row>)

    Another one then loads what this one has stored.  Behind two such stores, one may
    load the first value, which a slower thread has just stored again.  And what only
    the first thread stores or updates needs a barrier to what the others do."""
    if _has_other_accesses(fn, body):
        return True
    alone = {
        id(node)
        for statement in body
        for branch in ast.walk(statement)
        if isinstance(branch, ast.If) and _is_for_first_threads(branch.test, axes)
        for inner in branch.body
        for node in ast.walk(inner)
    }

    def is_made_once(call: ast.Call) -> bool:
        atomics = ("atomic_", "_cute_atomic_", "_cute_red_")
        return is_store_call(call) and (
            _called_name(call).startswith(atomics) or id(call) in alone
        )

    def is_made_by_all(call: ast.Call) -> bool:
        return (_is_load(call) or is_store_call(call)) and not is_made_once(call)

    names, apart = _tensors_of_names(fn, body), fn.proven_disjoint_tensor_pairs()

    def meet(first: _Kind, second: _Kind) -> list[ast.Call]:
        return _reached_without_a_barrier(body, names, apart, first, second)

    again = {id(call) for call in meet(is_store_call, is_store_call)}
    return bool(
        meet(_is_load, is_store_call)
        or meet(lambda call: id(call) in again, _is_load)
        or meet(is_made_once, is_made_by_all)
        or meet(is_made_by_all, is_made_once)
    )


def _is_for_first_threads(test: ast.expr, axes: frozenset[int]) -> bool:
    return any(
        is_leader_test(node) and thread_idx_axis(node.left) in axes
        for node in ast.walk(test)
    )


def _follows_its_stores(
    fn: DeviceFunction,
    body: Sequence[ast.stmt],
    storages: Mapping[str, set[int]],
    *,
    behind_a_barrier: bool,
) -> bool:
    """Whether an element that the loop may have stored decides where it loads, or
    whether a thread comes to a load, a barrier or a reduction::

        n[i] = index[i]
        q[i] = q[i] + p[n[i], 0]

    A thread that stores nothing may load the old ``n[i]``, which can lie outside
    ``p``.  It cannot if a barrier stands between, and with ``behind_a_barrier`` False
    such a load does not count.  Nor does one ahead of the store then, though a thread may
    find there what another one has stored.  An access that this module does not read
    may be such a load."""
    written = storages["write"] | storages["atomic"]
    if _THROUGH_POINTERS in written | storages["read"] or _has_other_accesses(fn, body):
        return True
    nodes = [node for statement in body for node in ast.walk(statement)]
    loads = [node for node in nodes if isinstance(node, ast.Call) and _is_load(node)]
    names = _tensors_of_names(fn, body)
    apart = fn.proven_disjoint_tensor_pairs()
    unknown = [load for load in loads if names.keys().isdisjoint(names_read(load))]
    if behind_a_barrier:
        stores = [
            arg.name
            for arg in fn.arguments
            if isinstance(arg, TensorArg) and _storage_id(arg.fake_value) in written
        ]
        stored = {
            name
            for name, tensor in names.items()
            if any(_may_meet(store, tensor, apart) for store in stores)
        }
        loads = [load for load in loads if not stored.isdisjoint(names_read(load))]
    else:
        loads = _reached_without_a_barrier(body, names, apart, is_store_call, _is_load)
    of_stored = {id(load) for load in [*loads, *unknown]}

    def is_of_stored(node: ast.AST) -> bool:
        return id(node) in of_stored

    dependent = _names_from(nodes, is_of_stored)
    return any(
        (
            _is_load(node)
            and any(_depends(x, dependent, is_of_stored) for x in _address(node))
        )
        or (
            (test := _tested(node)) is not None
            and _depends(test, dependent, is_of_stored)
            and _steers(node)
        )
        for node in nodes
    )


def _names_from(
    nodes: Sequence[ast.AST], source: Callable[[ast.AST], bool]
) -> set[str]:
    """The variables that depend on a node that ``source`` holds for."""
    names: set[str] = set()
    size = -1
    while size < (size := len(names)):
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.For, ast.If)):
                # (What a branch assigns depends on its test too.)
                assigns = isinstance(node, (ast.Assign, ast.AugAssign))
                value = node.value if assigns else _tested(node)
                if value is not None and _depends(value, names, source):
                    names |= names_written(node) | _filled_registers(node)
            elif (
                isinstance(node, ast.Call)
                and _is_append(node)
                and any(_depends(value, names, source) for value in node.args)
            ):
                names |= names_read(node.func)
    return names


def _depends(
    value: ast.AST, names: set[str], source: Callable[[ast.AST], bool]
) -> bool:
    return any(
        source(node) or (isinstance(node, ast.Name) and node.id in names)
        for node in ast.walk(value)
    )


def _tested(node: ast.AST) -> ast.expr | None:
    """What decides whether, or how often, a thread runs a part of ``node``."""
    if isinstance(node, (ast.If, ast.IfExp, ast.While)):
        return node.test
    return node.iter if isinstance(node, ast.For) else None


def _steers(node: ast.AST) -> bool:
    """Whether the test of ``node`` decides how long a loop runs, or whether a thread
    comes to a load, a barrier or a reduction."""
    ways = (ast.For, ast.While, ast.Break, ast.Continue, ast.Return)
    return any(
        isinstance(inner, ways) or _is_load(inner) or _is_between_threads(inner)
        for inner in ast.walk(node)
    )


def _called_name(call: ast.Call) -> str:
    """What ``call`` calls: ``load`` for ``(p.iterator + i).load()``."""
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call_path_str(call.func) or ""


def _is_load(node: ast.AST) -> bool:
    name = _called_name(node) if isinstance(node, ast.Call) else ""
    return "load" in name or "_ldg_" in name


def _address(load: ast.AST) -> list[ast.expr]:
    assert isinstance(load, ast.Call)
    pointer = [load.func.value] if isinstance(load.func, ast.Attribute) else []
    return [*pointer, *load.args, *(keyword.value for keyword in load.keywords)]


def _load_pointer(load: ast.Call) -> ast.expr:
    # ``cute.arch.load(ptr, type)`` is a function, ``ptr.load()`` a method.
    if isinstance(load.func, ast.Name) or call_path_str(load.func) == "cute.arch.load":
        return load.args[0]
    assert isinstance(load.func, ast.Attribute)
    return load.func.value


def _is_append(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr == "append"


def _filled_registers(node: ast.AST) -> set[str]:
    """The register arrays that ``node`` assigns elements of."""
    return {
        inner.value.id
        for inner in ast.walk(node)
        if isinstance(inner, ast.Subscript)
        and isinstance(inner.ctx, ast.Store)
        and isinstance(inner.value, ast.Name)
    }


def _is_between_threads(node: ast.AST) -> bool:
    """Whether ``node`` is a barrier or a reduction over several threads."""
    name = (call_path_str(node.func) or "") if isinstance(node, ast.Call) else ""
    barriers = {"cute.arch.sync_threads", "_cute_grid_barrier"}
    return name in _GROUP_REDUCES | barriers or _is_in_a_warp(node)


def _is_in_a_warp(node: ast.AST) -> bool:
    """Whether ``node`` is a reduction over threads of one warp."""
    name = (call_path_str(node.func) or "") if isinstance(node, ast.Call) else ""
    return name in _WARP_REDUCES or name.startswith(_WARP_REDUCTION)


def _idle_axes(
    statements: Sequence[ast.stmt],
    block: tuple[int, int, int],
    ahead: Sequence[ast.stmt] = (),
) -> frozenset[int]:
    """The axes of the launch ``block`` along which ``statements`` need only the first
    threads: none of them reads the thread's index there (beside the test for the
    first), and these take nothing from the others.

    A barrier does not wait for threads that have ended.  A reduction over consecutive
    threads works if their number divides the stride of the axis: then all threads of a
    group are first ones, or none is.

    An assignment that no statement here reads does not count: codegen can give a loop
    the index of a row that only another loop has.  All threads have run what stands
    ``ahead``, so it counts where it assigns a variable that is read here."""
    from .backend import _CUTE_PER_THREAD_HELPERS
    from .backend import _cross_thread_constructs

    known = _PER_THREAD_CALLS | _CUTE_PER_THREAD_HELPERS
    # What else the statements call without effects (assembly, by its arguments).
    proven: set[str] = set()
    read: set[int] = set()
    groups: set[int] = set()
    # The variables read so far, and what assigns others.
    used: set[str] = set()
    unused: dict[str, list[ast.AST]] = {}
    for statement in ahead:
        for name in names_written(statement) | _filled_registers(statement):
            unused.setdefault(name, []).append(statement)
    counted: list[ast.AST] = list(statements)
    todo = list(counted)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)
            assignments = unused.pop(node.id, [])
            counted += assignments
            todo += assignments
            continue
        if (
            (name := assigned_name(node)) is not None
            and name not in used
            and _is_proven_relocatable_assignment(node, allow_load=True)
        ):
            unused.setdefault(name, []).append(node)
            proven |= names_read(node)
            continue
        if (axis := thread_idx_axis(node)) is not None:
            read.add(axis)
            continue
        if isinstance(node, ast.Attribute) and node.attr == "thread_idx":
            return frozenset()  # The index as a whole.
        if is_leader_test(node):
            continue
        if isinstance(node, ast.Call):
            name = call_path_str(node.func) or ""
            if name in _GROUP_REDUCES or name.startswith(_WARP_REDUCTION):
                size = int_keyword(node, "threads_in_group") or int_keyword(
                    node, "group_span"
                )
                if size is None:
                    return frozenset()
                # (Beside its operand it takes the thread's place in the group.)
                groups.add(size)
                todo.append(node.args[0])
                continue
            if isinstance(node.func, ast.Name) and name not in known:
                if not name.startswith(
                    ORDERED_KEY_PREFIX
                ) and not _is_proven_relocatable_call(node, allow_load=True):
                    return frozenset()
                proven.add(name)
            # (``is_store_call`` does not know the stores of the copy kernels.)
            if "_stg_" in name:
                return frozenset()
        todo.extend(ast.iter_child_nodes(node))
    if any(
        name not in known | proven | _GROUP_REDUCES | {"cute.arch.sync_threads"}
        and not name.startswith(_WARP_REDUCTION)
        for name in _cross_thread_constructs(counted)
    ):
        return frozenset()
    strides = (1, block[0], block[0] * block[1])
    return frozenset(
        axis
        for axis, (size, stride) in enumerate(zip(block, strides, strict=True))
        if size > 1 and axis not in read and all(stride % n == 0 for n in groups)
    )


class _Root(NamedTuple):
    """A root loop in the finished kernel."""

    # What a block computes on its way there.
    ahead: list[ast.stmt]
    body: list[ast.stmt]
    # Whether the block ends behind it.
    last: bool


def _roots(fn: DeviceFunction, body: list[ast.stmt]) -> dict[int, _Root]:
    """The root loops in ``body`` by their place in the kernel: none if there is one
    alone, or where their tests do not stand as ``codegen_dispatch`` made them."""
    pid = fn.pid
    if not isinstance(pid, ForEachProgramID):
        return {}
    phases = pid.case_phases
    starts = [i for i in range(1, len(phases)) if phases[i] != phases[i - 1]]
    if starts and not pid.uses_phase_loops:
        return {}
    dispatches: list[_Root] = []

    def enter(statements: list[ast.stmt], ahead: list[ast.stmt], last: bool) -> bool:
        """Find where a block takes its next tile: the tests follow, for each phase of
        a persistent launch in a loop of its own."""
        found = False
        for statement in statements:
            if (
                isinstance(statement, ast.Assign)
                and ast.unparse(statement.targets[0]) == pid.shared_pid_var
            ):
                dispatches.append(_Root(ahead, statements, last))
                return True
            if isinstance(statement, (ast.For, ast.If)) and enter(
                statement.body, ahead, False
            ):
                found = True
            else:
                ahead = [*ahead, statement]
        return found

    enter(body, [], True)
    roots: dict[int, _Root] = {}

    def split(begin: int, end: int, phase: range, at: _Root) -> None:
        """Find the root loops ``begin`` to ``end`` of a phase in ``at``."""
        if end - begin == 1:
            if begin in phase:
                roots[begin] = at
            return
        middle = (begin + end) // 2
        test = ast.unparse(pid.case_branches[middle - 1].test)
        for index, branch in enumerate(at.body):
            if isinstance(branch, ast.If) and ast.unparse(branch.test) == test:
                ahead = [*at.ahead, *at.body[:index]]
                last = at.last and all(map(_is_pdl, at.body[index + 1 :]))
                split(begin, middle, phase, _Root(ahead, branch.body, last))
                split(middle, end, phase, _Root(ahead, branch.orelse, last))
                return
        # (A phase has no test for the loops of the others.)
        if phase.stop <= middle:
            split(begin, middle, phase, at)
        elif phase.start >= middle:
            split(middle, end, phase, at)

    limits = [0, *starts, len(phases)]
    if len(dispatches) != len(limits) - 1:
        return {}
    for at, start, stop in zip(dispatches, limits[:-1], limits[1:], strict=True):
        split(0, len(phases), range(start, stop), at)
    return roots
