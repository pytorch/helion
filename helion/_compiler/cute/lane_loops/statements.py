"""Per-statement analysis shared by the lane-loop placement and the barrier pass.

``_analyze`` reads one statement of a lane-loop nest into a ``_Statement``:
the names it reads and writes, the tensors it loads, stores or updates
atomically with their recorded regions, the lane coordinates it depends on,
and whether running it once outside a lane loop is the tile program's
meaning.  ``placement.py`` distributes the statements over the lane loops
from these facts and ``barriers.py`` separates the accesses threads could
reorder; ``LaneScope`` and ``LanePlacement`` are the nest they both work
on.  The three modules log under one name (``LOGGER_NAME``).

Memory dependences key on the generated tensor names, as the rest of the
lane-loop lowering does.  The rename groups map a kernel argument viewing
another's storage (a host-side ``x.view(...)``) to that argument's name.
Arguments that alias only at runtime generally keep distinct names.
A scan's row copy also names the arguments that could overwrite its input.
A tensor the body builds itself (the shared-memory view of the epilogue
subtile's staging, the register array
carrying a scan's prefix) is accessed by subscript: ``smem[i] = v`` is a
plain store of it and ``smem[i] += v`` a read-modify-write.  The name also
carries the stored values to the later loads of the tensor, as ``ReadWrites``
counts an in-place write (a scan's prefix loaded back in the next lane
iteration depends on that iteration through the array); only the register
self-dependence check leaves it aside.

Names are read through the device function's rename groups.  A value carried
by a nested loop is still written under its loop-output name here (``v_3``)
and only a later pass renames it to the accumulator (``acc``); reading both
as one name keeps the accumulator's initialization in the loops its updates
depend on, once per lane.
"""

from __future__ import annotations

import ast
import collections
from collections.abc import Mapping
import dataclasses
from typing import TYPE_CHECKING
from typing import TypeVar

import sympy

from ...ast_read_writes import HELION_ACCESS_REGIONS_ATTR
from ...ast_read_writes import HELION_ATOMIC_UNIFORM_LANES_ATTR
from ...ast_read_writes import HELION_FENCE_BARRIER_ATTR
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import HELION_LANE_ORDERED_ATTR
from ...ast_read_writes import ReadWrites
from ...compile_environment import CompileEnvironment
from ...device_function import DeviceFunction
from ...host_function import NoCurrentFunction
from .._ast_pass_utils import HELION_ROW_COPY_ALIASES_ATTR
from .._ast_pass_utils import _is_proven_relocatable_call
from .._ast_pass_utils import _rw_reads
from .._ast_pass_utils import call_path_str
from .._ast_pass_utils import callee_name
from .._ast_pass_utils import exposed_reads
from .._ast_pass_utils import is_cta_reduce_call
from .._ast_pass_utils import is_vloop
from .._ast_pass_utils import names_read
from ..access_regions import access_address
from ..address_maps import Load
from ..cache_policy_loads import _CUTE_CACHE_LOAD_HELPER_NAMES
from ..lane_memory_order import device_ir_stores_stand_alone
from ..packet_access import match_packet_access
from ..reduce_call import CLUSTER_REDUCES
from ..state import cute_codegen_state
from .markers import _HELION_LANE_REDUCE_MARKER
from .markers import _find_lane_reduce_call
from .markers import _is_lane_reduce_marker_assign
from .markers import _LaneReduceMarker
from .owner_guards import _VECTOR_ATOMIC_HELPERS
from .owner_guards import _is_atomic_helper
from .owner_guards import _memory_write_calls

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence


LOGGER_NAME = "helion._compiler.cute.lane_loop_distribution"

_T = TypeVar("_T")


@dataclasses.dataclass(frozen=True)
class LaneScope:
    """A lane loop (outer to inner order) and the names defined only inside it.

    ``requires`` names the loops this loop's own setup reads (an inner lane's
    index built from an outer lane coordinate): its instance must nest inside
    them.
    """

    lane_var: str
    names: frozenset[str]
    requires: frozenset[str] = frozenset()
    # Statements the loop structure itself emits inside the outer lane loop
    # but outside the constexpr V-loop (see the module docstring).  They are
    # materialized with the loop, never placed; their definitions count as the
    # loop's names and their accesses order the statements moved past them.
    attached: tuple[ast.AST, ...] = ()
    # The loop's own coordinates (its lane variable, its constexpr V-loop
    # variable, its per-thread lane base).  Every attached statement reads
    # them, so unlike the other names the loop defines they do not relate an
    # attached statement to the sites it belongs to.
    coordinates: frozenset[str] = frozenset()
    # The per-lane index and mask definitions materialized at the top of the
    # loop's body.  Like the attached statements they are never placed; the
    # lanes their reads carry flow into the statements reading their results
    # (``_propagate_dataflow_lanes``).
    setup: tuple[ast.AST, ...] = ()
    # The predicate selecting the loop's first iteration (its lane variable
    # and constexpr V-loop variable both zero, or its lane variable at the
    # last lane for a loop that a reverse scan runs backwards), which pins
    # an atomic that is uniform along the loop's tile axis
    # (``_pin_repeated_atomics``).
    first_lane: str = ""
    # The tile masks among the setup's definitions.  Reading one places a
    # statement inside the loop without making its values depend on it.
    masks: frozenset[str] = frozenset()
    # Where the constexpr V-loop sits among the vec wrapper's statements: the
    # first ``vloop_index`` attached statements precede it (the lane base, the
    # hoisted packet loads), the rest follow it (the store flushes).  Zero
    # for a plain loop, which attaches nothing.
    vloop_index: int = 0
    # The trip count of the loop and of its constexpr V-loop, by variable
    # (``address_maps.AddressMaps``: the range of a lane variable bounds the
    # elements a thread's lanes cover).
    counts: Mapping[str, int] = dataclasses.field(default_factory=dict)
    # A backend can prove that a structurally pinned peer has only its
    # recorded tensor effects, guarding any distinct arguments at launch.
    repeat_read_proof: (
        Callable[[ast.AST, frozenset[str], frozenset[str], frozenset[str]], bool] | None
    ) = None


@dataclasses.dataclass
class LanePlacement:
    """One lane loop instance: its statements and nested loops in order."""

    lane_var: str
    items: list[ast.AST | LanePlacement]
    # The block-wide barriers that ``add_thread_barriers`` puts before the loop's
    # vec wrapper statements (its attached statements and V-loop in emission
    # order), by position.
    barriers: dict[int, ast.stmt] = dataclasses.field(default_factory=dict)


_PLAIN_STORE_HELPERS = frozenset(
    {
        "_cute_store_u8_vec",
        "_cute_store_u16_vec",
        "_cute_store_u32_vec",
        "_cute_store_u64_vec",
        "_cute_store_fp8e4m3fn_vec",
        "_cute_store_fp8e5m2_vec",
    }
)
# Inline-PTX cache-hinted loads (16-, 8- and 4-byte variants).
_PLAIN_LOAD_HELPERS = _CUTE_CACHE_LOAD_HELPER_NAMES
# The persistent-reduction markers (``cute/persistent_branch_vec.py``) a later
# pass expands into vector accesses: a load through the pointer in its fifth
# argument and a store through the pointer in its fourth.  Bodies holding
# them never reach ``distribute_lane_loops``; the lane split's tail ordering
# (``tile_strategy._lane_invariant_tail_after_consume``) analyzes them here.
_PERSISTENT_VEC_LOAD = "_helion_persistent_branch_vec_load"
_PERSISTENT_VEC_STORE = "_helion_persistent_branch_vec_store"
_PERSISTENT_VEC_STORE_ADDRESS = 3
_RANGE_CALLS = frozenset({"range", "cutlass.range", "cutlass.range_constexpr"})
# The vector type argument of a 16-byte ``cute.arch.load``, the store
# protocol's register-only conversion of a whole byte packet and the layout
# arithmetic of an atomic's address.
_PURE_CALLS = frozenset(
    {"ir.VectorType.get", "_cute_signed_bitfield_to_bf16_packed", "cute.crd2idx"}
)
# Attributes querying a tensor's metadata: ``t[...].shape``, ``t[...].layout``
# and ``t.iterator.alignment`` read no element of ``t`` (an epilogue sizing
# its register fragment after a slice of the output partition).
_METADATA_ATTRS = frozenset({"shape", "layout", "stride", "element_type", "alignment"})


def _compiler_markers(body: list[ast.AST]) -> set[str]:
    """The ``_helion_*`` placeholders a later pass still has to expand."""
    return {
        node.func.id
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id.startswith("_helion_")
    }


# The persistent-reduction vector markers wrap one scalar access each (the
# load's original expression, the store's pointer and value); the pass
# expanding them (``cute/persistent_branch_vec.py``) walks whatever nest it is
# given and places each packet beside the constexpr lane loop holding its
# site, so a body holding only these markers is placed like a scalar body.
_PLACED_MARKERS = frozenset({_PERSISTENT_VEC_LOAD, _PERSISTENT_VEC_STORE})


def _structural_markers(body: list[ast.AST]) -> set[str]:
    """The placeholders whose expanding pass needs the full lane nest."""
    return _compiler_markers(body) - _PLACED_MARKERS


def read_placeholders(
    body: list[ast.AST], uniform_comparison: str | None = None
) -> frozenset[int] | None:
    """The placeholder calls of ``body`` (their ``id``) that the lane-loop
    distribution reads as register computations of their operands, when it
    can read every placeholder of ``body`` that way: the reductions of
    nested loops and the uniform comparisons.  None for a body holding any
    other placeholder.

    A reduction of a device loop nested in ``body`` over that loop's own
    tile (``marker.owner_lane`` names a lane loop inside the statement,
    around the call) is lowered inside that lane loop, whatever lane loops
    are built around ``body``: the lane split rewrites the owner's loop
    where it stands.  A marker a lane loop around ``body`` owns, or an
    unowned one, is rewritten together with that loop's whole nest, and is
    not read.  A call of ``uniform_comparison`` (the device function's
    marker for the comparison of an ``hl.rand`` draw with a probability,
    as its backend names it, ``Backend.uniform_comparison_placeholder``:
    ``marker(word, uniform, probability)``) computes ``uniform >
    probability`` from its operands and nothing else, and the pass resolving
    it rewrites the call where it stands, in whatever nest.
    """
    calls: set[int] = set()
    structural = _structural_markers(body)

    def visit(node: ast.AST, lanes: frozenset[str]) -> bool:
        if isinstance(node, ast.For):
            lane = getattr(node, HELION_LANE_LOOP_VAR_ATTR, None)
            if lane is not None:
                lanes = lanes | {lane}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == _HELION_LANE_REDUCE_MARKER:
                owner = _LaneReduceMarker.from_call(
                    node, result_var="", wrap_template=""
                ).owner_lane
                if owner is None or owner not in lanes:
                    return False
                calls.add(id(node))
            elif node.func.id == uniform_comparison:
                calls.add(id(node))
            elif node.func.id in structural:
                return False
        return all(visit(child, lanes) for child in ast.iter_child_nodes(node))

    if not all(visit(statement, frozenset()) for statement in body):
        return None
    return frozenset(calls)


def contains_compiler_marker(body: list[ast.AST]) -> bool:
    """Whether a later pass still has to expand a ``_helion_*`` placeholder."""
    return bool(_compiler_markers(body))


def _is_persistent_vec_access(call: ast.Call, marker: str) -> bool:
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == marker
        and len(call.args) == 6
        and not call.keywords
    )


def _is_plain_store(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr in ("store", "__setitem__")
    return (
        isinstance(call.func, ast.Name) and call.func.id in _PLAIN_STORE_HELPERS
    ) or _is_persistent_vec_access(call, _PERSISTENT_VEC_STORE)


def _is_plain_load(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Name) and call.func.id in _PLAIN_LOAD_HELPERS
    ) or _is_persistent_vec_access(call, _PERSISTENT_VEC_LOAD)


def _is_list_append(call: ast.Call) -> bool:
    """``buffer.append(value)``: a store protocol collecting a lane's value.

    The list is a name the loop defines, read by the append and by the flush
    after the V-loop, so the append is register work ordered like any other
    statement through the names it reads.
    """
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "append"
        and isinstance(call.func.value, ast.Name)
        and len(call.args) == 1
        and not call.keywords
    )


def _is_atomic_call(call: ast.Call) -> bool:
    """``cute.arch.atomic_*(ptr, ...)`` or an atomic called by bare name: a
    generated atomic helper or an ``atomic_*`` function
    (``owner_guards._is_atomic_helper``).  A pointer's ``atomic_*`` method is
    not one, unlike in ``owner_guards._is_atomic_call``."""
    if isinstance(call.func, ast.Attribute):
        return call.func.attr.startswith("atomic_") and (
            ast.unparse(call.func.value) == "cute.arch"
        )
    return isinstance(call.func, ast.Name) and _is_atomic_helper(call.func.id)


def _uniform_lanes_of(call: ast.Call) -> frozenset[str]:
    """The lane loops the atomic call is recorded as uniform along.

    ``cute/atomic_ops.py`` records them on the calls it guards; an atomic
    another lowering emits carries no record and is uniform along no loop.
    """
    return frozenset(getattr(call, HELION_ATOMIC_UNIFORM_LANES_ATTR, ()))


def _is_relaxed_atomic(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id in _VECTOR_ATOMIC_HELPERS:
        return True
    return any(
        keyword.arg == "sem"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value == "relaxed"
        for keyword in call.keywords
    )


def _atomic_addresses_a_tensor(call: ast.Call) -> bool:
    """Whether the atomic's pointer operand (its first argument) names its tensor."""
    return bool(call.args) and bool(_addressed_tensors(call.args[0]))


def _calls_are_movable(
    node: ast.AST, *, also: Callable[[ast.Call], bool] | None = None
) -> bool:
    return all(
        _is_plain_store(call)
        or _is_plain_load(call)
        or _is_list_append(call)
        or (also is not None and also(call))
        or ast.unparse(call.func) in _PURE_CALLS
        or _is_proven_relocatable_call(call, allow_load=True)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    )


def _is_collective_reduce(call: ast.Call) -> bool:
    """A combine across the threads of one CTA (``is_cta_reduce_call``: a
    reduce helper or the DSL's warp reduction) or cluster
    (``reduce_call.CLUSTER_REDUCES``)."""
    return call_path_str(call.func) in CLUSTER_REDUCES or is_cta_reduce_call(call)


def _assigns_a_collective_reduce(node: ast.AST) -> bool:
    """``name = <reduce>(operands)``: a statement of the list binding a
    cross-thread combine of one CTA or cluster (``_is_collective_reduce``)
    whose operands the pass sees whole: register computations and plain
    loads, which stay ordered against the other accesses of their tensor.

    Every thread calls it and receives its group's combined value; its
    shuffles, shared memory and barriers are its own, and the barrier pass
    never relies on them (``barriers.py`` adds barriers of its own).  Every
    statement list of the nest runs on every thread with the same trip
    counts, so wherever the statement is placed every thread reaches it
    equally often, and outside a loop its operands ignore it combines once
    what each iteration would combine again (a cluster exchange must run
    once: its mbarrier has a single phase).  A loop or branch holding one
    stays pinned.
    """
    return (
        isinstance(node, ast.Assign)
        and any(
            isinstance(call, ast.Call) and _is_collective_reduce(call)
            for call in ast.walk(node.value)
        )
        and _calls_are_movable(node, also=_is_collective_reduce)
    )


_BARRIER_CALL = "cute.arch.sync_threads"
# On a barrier, and on a statement that needs one ahead of it: the round of the barrier
# pass that asks for it (``barriers._Round``), unless that is the first one.
HELION_BARRIER_ROUND_ATTR = "_helion_barrier_round"
# On such a statement: the place of its root loop in the kernel, if the round is the one for
# the axes that a later loop claims.
HELION_LATER_ROOT_ATTR = "_helion_later_root"


def is_barrier(node: ast.AST) -> bool:
    """Whether ``node`` is a ``cute.arch.sync_threads()`` statement."""
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == _BARRIER_CALL
    )


def _added_barrier(node: ast.AST) -> bool:
    """Whether ``node`` is a barrier that the first round (``barriers._Round``) does not ask for.

    The loop around it stays the statement that it is without the barrier::

        for k in range(2):
            cute.arch.atomic_add(n_ptr, val=1, sem="relaxed")
            cute.arch.sync_threads()
            cute.arch.atomic_max(n_ptr, val=1, sem="relaxed")

    As a statement of unknown effects this loop would go into every lane loop, and the
    older rules would place other barriers around it.
    """
    return getattr(node, HELION_BARRIER_ROUND_ATTR, 0) > 0 and is_barrier(node)


def _is_movable_iterator(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and (
            ast.unparse(node.func) in _RANGE_CALLS
            or ast.unparse(node.func) in _backend_range_calls()
        )
        and all(_calls_are_movable(arg) for arg in [*node.args, *node.keywords])
    )


def _iterates_device_range(node: ast.AST) -> bool:
    """Whether ``node`` is a loop over a backend device-loop iterator
    (``device_range_calls``): a loop of the tile program that runs whole,
    whatever lane loop it is placed in.  False for every loop on a backend
    that names no such iterator."""
    return (
        isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter.func) in _backend_range_calls()
    )


def _backend_range_calls() -> frozenset[str]:
    """The current backend's device-loop iterators (``device_range_calls``);
    none outside a compile (the passes' own unit tests)."""
    if not CompileEnvironment.has_current():
        return frozenset()
    return CompileEnvironment.current().backend.device_range_calls


def _is_movable(
    node: ast.AST, *, also: Callable[[ast.Call], bool] | None = None
) -> bool:
    """Whether running ``node`` once instead of once per lane preserves it.

    Assignments and expression statements made of proven pure calls (loads
    included), ordinary stores and store buffer appends qualify, as do
    ``range`` loops and branches built only from them.  Anything else pins
    the statement.  The calls ``also`` accepts qualify too: with
    ``_is_atomic_call`` such a statement is placed by its reads and its
    tensor and never repeated.  A barrier among the statements of a loop or
    branch does not count if the first round does not ask for it (``_added_barrier``).
    """

    def moves(statements: Iterable[ast.stmt]) -> bool:
        return all(
            _added_barrier(child) or _is_movable(child, also=also)
            for child in statements
        )

    if isinstance(node, ast.For):
        return not node.orelse and _is_movable_iterator(node.iter) and moves(node.body)
    if isinstance(node, ast.If):
        return _calls_are_movable(node.test) and moves([*node.body, *node.orelse])
    if isinstance(node, ast.Pass):
        return True
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
        return _calls_are_movable(node, also=also)
    return False


def runs_once_outside_lane(node: ast.AST, lane_var: str) -> bool:
    """Whether ``node`` keeps its effect run once instead of once per lane of ``lane_var``.

    For a statement that reads none of the loop's coordinates
    (``_sink_lane_loop_into_branches``): the statements ``_is_movable``
    accepts, where an atomic recorded uniform along the loop and the
    reduction marker of another lane loop qualify too.  An atomic that is
    not uniform along it adds once per lane, and the loop's own marker
    reduces over its lanes.
    """
    foreign_markers: set[int] = set()
    for child in ast.walk(node):
        marker = _is_lane_reduce_marker_assign(child)
        if marker is None:
            continue
        if marker.owner_lane in (None, lane_var):
            return False
        assert isinstance(child, ast.Assign)
        foreign_markers.add(id(_find_lane_reduce_call(child.value)))

    def also(call: ast.Call) -> bool:
        if _is_atomic_call(call):
            return lane_var in _uniform_lanes_of(call)
        return id(call) in foreign_markers

    return _is_movable(node, also=also)


def _pointer_strategy_tensor(node: ast.AST) -> str | None:
    """The tensor an access of the shared pointer indexing strategy
    (``indexing_strategy.py``) addresses: ``tl.load(x + offset, mask, ...)``,
    ``tl.store(x + offset, value, mask)`` and ``tl.atomic_add(x + offset,
    value, ...)`` address ``x``, the base of the sum in their first argument.
    None for any other node."""
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and (
            node.func.attr in ("load", "store") or node.func.attr.startswith("atomic_")
        )
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.args
    ):
        return None
    base = node.args[0]
    while isinstance(base, ast.BinOp) and isinstance(base.op, ast.Add):
        base = base.left
    return base.id if isinstance(base, ast.Name) else None


def _mentions(
    node: ast.AST, skip: Callable[[ast.AST], bool] | None = None
) -> Iterator[str]:
    """Generated tensor names addressed in ``node``, one per mention.

    ``t.iterator``, ``t.__setitem__``, ``t[...]`` and the pointer indexing
    strategy's accesses (``tl.load(t + offset, ...)``,
    ``_pointer_strategy_tensor``) address ``t``.  A metadata query of the
    tensor or of a slice of it (``t[...].shape``, ``t[...].layout``,
    ``t.iterator.alignment``: ``_METADATA_ATTRS``) reads no element and
    addresses nothing, though an index inside the slice may (a load).
    ``skip`` excludes subtrees. A scan's row copy also reads the names of
    the stores that can overwrite the row. There is no address in their
    coordinates, so the barrier pass cannot assume equal subscripts.
    """
    pending = [node]
    while pending:
        child = pending.pop()
        if skip is not None and skip(child):
            continue
        if isinstance(child, ast.Attribute) and child.attr in _METADATA_ATTRS:
            queried = child.value
            if isinstance(queried, ast.Attribute) and queried.attr == "iterator":
                queried = queried.value
            if isinstance(queried, ast.Name):
                continue
            if isinstance(queried, ast.Subscript) and isinstance(
                queried.value, ast.Name
            ):
                pending.append(queried.slice)
                continue
        if isinstance(child, ast.Attribute):
            if child.attr in ("iterator", "__setitem__") and isinstance(
                child.value, ast.Name
            ):
                yield child.value.id
        elif isinstance(child, ast.For):
            if aliases := getattr(child, HELION_ROW_COPY_ALIASES_ATTR, None):
                yield from aliases[1]
        elif isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            yield child.value.id
        elif (tensor := _pointer_strategy_tensor(child)) is not None:
            yield tensor
        pending.extend(ast.iter_child_nodes(child))


def _tensor_mentions(node: ast.AST) -> collections.Counter[str]:
    """Generated tensor names addressed in ``node``, counted per mention (``_mentions``)."""
    return collections.Counter(_mentions(node))


def _tensor_names_outside(node: ast.AST, calls: Iterable[ast.Call]) -> set[str]:
    """Generated tensor names addressed in ``node`` outside the subtrees of ``calls``."""
    skipped = {id(call) for call in calls}
    return set(_mentions(node, lambda child: id(child) in skipped))


def _tensor_names(node: ast.AST) -> set[str]:
    """Generated tensor names addressed in ``node``."""
    return set(_tensor_mentions(node))


def _store_address(call: ast.Call) -> ast.AST | None:
    """The addressed operand of a plain store; None for a read-modify-write."""
    if isinstance(call.func, ast.Attribute):
        if call.func.attr == "store":
            # ``cute.arch.store(ptr, value, ...)`` is a free function, while
            # ``ptr.store(value)`` carries its destination on ``func.value``
            # (``packet_access.store_pointer``).
            if call_path_str(call.func) == "cute.arch.store":
                return call.args[0] if call.args else None
            return call.func.value
        if call.func.attr == "__setitem__":
            return call.func
        return None
    if (
        isinstance(call.func, ast.Name)
        and call.func.id in _PLAIN_STORE_HELPERS
        and call.args
    ):
        return call.args[0]
    if _is_persistent_vec_access(call, _PERSISTENT_VEC_STORE):
        return call.args[_PERSISTENT_VEC_STORE_ADDRESS]
    return None


def _addressed_tensors(address: ast.AST) -> collections.Counter[str]:
    """The tensor mentions forming ``address`` itself, not those of calls in it."""
    return collections.Counter(
        _mentions(address, lambda node: isinstance(node, ast.Call))
    )


def _subscript_assignments(
    node: ast.AST,
) -> tuple[collections.Counter[str], set[str]]:
    """The tensors whose elements ``node`` assigns by subscript.

    A tensor the body builds itself (a shared-memory view of
    ``cute.make_tensor``) is accessed by subscript rather than through a
    store call: ``smem[i] = v`` is a plain store of it, counted per target so
    ``_tensor_accesses`` can discount the mention, and ``smem[i] += v`` a
    read-modify-write, returned in the second set.
    """
    plain: collections.Counter[str] = collections.Counter()
    updated: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.AugAssign):
            targets: list[ast.expr] = [child.target]
        elif isinstance(child, ast.Assign):
            targets = child.targets
        elif isinstance(child, ast.AnnAssign):
            targets = [child.target]
        else:
            continue
        for target in targets:
            for element in ast.walk(target):
                if (
                    isinstance(element, ast.Subscript)
                    and isinstance(element.ctx, ast.Store)
                    and isinstance(element.value, ast.Name)
                ):
                    if isinstance(child, ast.AugAssign):
                        updated.add(element.value.id)
                    else:
                        plain[element.value.id] += 1
    return plain, updated


def _address_base(address: ast.AST) -> ast.AST:
    """The left operand of ``base + offset`` (or ``- offset``), to any depth."""
    while isinstance(address, ast.BinOp) and isinstance(address.op, (ast.Add, ast.Sub)):
        address = address.left
    return address


def _plain_accesses(node: ast.AST) -> Iterator[tuple[ast.Call, ast.AST]]:
    """The loads and the plain stores in ``node``, each with its address."""
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            access = match_packet_access(call)
            address = _store_address(call) if access is None else access.pointer
            if address is not None:
                yield call, address


_STATEMENT_LISTS = ("body", "handlers", "orelse", "finalbody", "cases")


def _held_pointer_tensors(
    statements: list[ast.AST],
    writes: Callable[[ast.AST], Collection[str]] | None = None,
    renames: Mapping[str, str] | None = None,
) -> dict[int, frozenset[str]]:
    """The tensors of the loads and stores in ``statements`` through a pointer
    held in a name that an assignment ahead of the access in ``statements``, on
    every path to it, binds directly from a tensor's iterator
    (``ptr = buf.iterator + offset`` names ``buf``), by the id of the
    call.  A pointer of any other origin (``cute.make_ptr`` of an address,
    a name bound outside ``statements``) is not followed.  ``writes`` gives
    a statement's ``ReadWrites`` writes where the caller has them.  Names that
    ``renames`` merges later are one."""
    result: dict[int, frozenset[str]] = {}
    renames = renames or {}

    def walk(statements: list[ast.AST], bound: dict[str, frozenset[str]]) -> None:
        bound = dict(bound)
        for statement in statements:
            written = (
                ReadWrites.from_ast(statement).writes
                if writes is None
                else writes(statement)
            )
            written = {renames.get(name, name) for name in written}
            lists = [
                children
                for field in _STATEMENT_LISTS
                if isinstance(children := getattr(statement, field, None), list)
            ]
            if lists:
                # A name the compound statement writes anywhere may hold
                # another pointer in its lists (a later iteration's, a
                # handler's): only a binding inside the list counts there.
                inner = {k: v for k, v in bound.items() if k not in written}
                for children in lists:
                    walk(children, inner)
            else:
                for call, address in _plain_accesses(statement):
                    base = _address_base(address)
                    if isinstance(base, ast.Name):
                        pointer = renames.get(base.id, base.id)
                        if pointer in bound:
                            result[id(call)] = bound[pointer]
            for name in written:
                bound.pop(name, None)
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                base = _address_base(statement.value)
                if isinstance(base, ast.Attribute) and base.attr == "iterator":
                    tensors = frozenset(_addressed_tensors(base))
                    pointer = statement.targets[0].id
                    if tensors:
                        bound[renames.get(pointer, pointer)] = tensors

    walk(statements, {})
    return result


def _tensor_accesses(
    node: ast.AST,
    *,
    skip: Callable[[ast.Call], bool] | None = None,
    unnamed_writes: frozenset[str] | None = None,
    held: Mapping[int, frozenset[str]] | None = None,
    mentions: collections.Counter[str] | None = None,
    subscripts: tuple[collections.Counter[str], set[str]] | None = None,
) -> tuple[set[str], set[str]]:
    """The tensor names ``node`` reads and the ones it writes.

    A plain store writes the tensor its address names, a subscript assignment
    the tensor it subscripts; every other mention (a load, a store's value, a
    read-modify-write, an augmented subscript assignment, an unknown call's
    argument) reads it.  A memory write that ``skip`` accepts is left out
    of the writes.  A store through a pointer held in a name writes the
    tensor of the iterator the name is bound from (``_held_pointer_tensors``
    of the body, ``held``, or else of ``node``).  A write whose tensor no name tells
    (``_writes_an_unnamed_tensor``) writes ``unnamed_writes`` where the
    caller gives them (every tensor of the body), else none but the tensors
    its address's offset names.  ``mentions`` and ``subscripts`` are
    ``node``'s ``_tensor_mentions`` and ``_subscript_assignments`` where the
    caller has them.
    """
    read = _tensor_mentions(node) if mentions is None else collections.Counter(mentions)
    written: set[str] = set()
    if held is None:
        held = _held_pointer_tensors([node])
    for call in _memory_write_calls(node):
        if skip is not None and skip(call):
            continue
        tensor = _pointer_strategy_tensor(call)
        if tensor is not None and ast.unparse(call.func) == "tl.store":
            written.add(tensor)
            read[tensor] -= 1
            continue
        address = _store_address(call)
        if address is None:
            names = _tensor_names(call)
            written |= names
            if not names and unnamed_writes is not None:
                written |= unnamed_writes
        else:
            addressed = _addressed_tensors(address)
            written |= set(addressed) | held.get(id(call), frozenset())
            read.subtract(addressed)
            if (
                unnamed_writes is not None
                and id(call) not in held
                and not _addressed_tensors(_address_base(address))
            ):
                written |= unnamed_writes
    plain, updated = _subscript_assignments(node) if subscripts is None else subscripts
    written |= set(plain) | updated
    read.subtract(plain)
    return {name for name, count in read.items() if count > 0}, written


def _writes_an_unnamed_tensor(
    node: ast.AST, *, skip: Callable[[ast.Call], bool] | None = None
) -> bool:
    """Whether ``node`` holds a memory write (``_memory_write_calls``, those
    ``skip`` accepts aside) whose tensor no name tells: a plain store whose
    address's base (the left operand of ``base + offset``, to any depth)
    names no tensor (``ptr.store(v)``, ``(ptr + offsets[0]).store(v)``, a
    store into a register fragment), unless the base is a name ``node``
    binds from a tensor's iterator ahead of it (``_held_pointer_tensors``),
    and a read-modify-write whose call mentions no tensor.  Such a write may
    reach any tensor, and a caller that relies on what a statement does not
    write counts it as a write of every tensor; ``_tensor_accesses`` reports
    it so where its caller gives every tensor, else none but the tensor of
    an offset."""
    held = _held_pointer_tensors([node])
    for call in _memory_write_calls(node):
        if skip is not None and skip(call):
            continue
        if (
            _pointer_strategy_tensor(call) is not None
            and ast.unparse(call.func) == "tl.store"
        ):
            continue
        address = _store_address(call)
        if address is None:
            if not _tensor_names(call):
                return True
            continue
        if id(call) not in held and not _addressed_tensors(_address_base(address)):
            return True
    return False


def _is_register_only(
    node: ast.AST, *, also: Callable[[ast.Call], bool] | None = None
) -> bool:
    """Whether ``node`` computes registers from registers, without memory
    (a call ``also`` accepts is such a computation: a placeholder read as
    the register computation of its operands)."""
    return isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and all(
        ast.unparse(call.func) in _PURE_CALLS
        or (also is not None and also(call))
        or _is_proven_relocatable_call(call, allow_load=False)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    )


_Region = tuple[tuple[sympy.Expr, sympy.Expr] | None, ...]


@dataclasses.dataclass(frozen=True)
class _Access:
    """One mention of a tensor: its address and the elements it covers.

    ``element`` for one element at the address: a plain ``.load()`` /
    ``.store(v)`` through the pointer, a subscript, an atomic.  Otherwise a
    packet of consecutive elements (a vector load, a store flush) or an
    operand of a call the pass does not know: ``vector`` and ``base`` name
    the V-loop whose iterations index the packet's elements and the
    per-thread base its address reads along them, when the wrapper around
    the packet is in view (``_packets``); None when it is not.
    """

    address: ast.AST
    element: bool
    vector: str | None = None
    base: str | None = None


def _is_device_loop(node: ast.AST) -> bool:
    """A loop of the tile program (a ``hl.tile`` / ``hl.range`` nest's ``for``): not a lane loop, not a V-loop."""
    return (
        isinstance(node, ast.For)
        and getattr(node, HELION_LANE_LOOP_VAR_ATTR, None) is None
        and not is_vloop(node)
    )


# What several elements of one byte load as (``emitters/lane_packets.py``).
_PACKED_INTEGERS = frozenset({"cutlass.Uint16", "cutlass.Uint32", "cutlass.Uint64"})


def _is_packet_call(call: ast.Call) -> bool:
    """A vector load or store of consecutive elements through its pointer operand.

    Two, four or eight elements of one byte load as an integer::

        packet = cute.arch.load(x.iterator + base, cutlass.Uint16)
        for v in cutlass.range_constexpr(2):
            load = cutlass.Uint8(packet >> 8 * v & 255)
    """
    if isinstance(call.func, ast.Name):
        return (
            call.func.id in _PLAIN_STORE_HELPERS
            or call.func.id in _PLAIN_LOAD_HELPERS
            or call.func.id in _VECTOR_ATOMIC_HELPERS
        )
    return ast.unparse(call.func) in ("cute.arch.load", "cute.arch.store") and any(
        ast.unparse(argument) in _PACKED_INTEGERS
        or (
            isinstance(argument, ast.Call)
            and ast.unparse(argument.func) == "ir.VectorType.get"
        )
        for argument in call.args
    )


def _packets(node: ast.AST) -> dict[int, tuple[str, str]]:
    """The packets of the vec wrappers inside ``node``: ``(V-loop variable, per-thread base)`` by call id.

    A vec wrapper is a loop whose body holds one V-loop (``is_vloop``)
    beside the per-thread base of its lanes, the packet loads hoisted above
    the V-loop and the store flushes after it.  A packet's address indexes
    the vectorized dimension by the base, which the wrapper's body defines
    and the V-loop's body advances by its variable.  The body can define the
    index of another dimension, too, which does not depend on the loop:
    ``indices_2 = tile_offset_2 + lane_2`` beside ``lane_base_4 =
    tile_offset_4 + lane_4 * 8`` in the loop of ``lane_4``.  A packet that
    reads no such base, or more than one, is left out (its extent unknown).
    """
    packets: dict[int, tuple[str, str]] = {}
    for loop in ast.walk(node):
        if not isinstance(loop, ast.For):
            continue
        vloops = [statement for statement in loop.body if is_vloop(statement)]
        if len(vloops) != 1:
            continue
        (vloop,) = vloops
        assert isinstance(vloop, ast.For) and isinstance(vloop.target, ast.Name)
        around = [statement for statement in loop.body if statement is not vloop]
        defined: set[str] = set()
        moving = _names_mentioned(loop.target, {})
        for statement in around:
            if isinstance(statement, ast.Assign):
                names = {
                    target.id
                    for target in statement.targets
                    if isinstance(target, ast.Name)
                }
                defined |= names
                if _names_mentioned(statement.value, {}) & moving:
                    moving |= names
        for statement in around:
            for call in ast.walk(statement):
                if not (isinstance(call, ast.Call) and _is_packet_call(call)):
                    continue
                address = access_address(call)
                if address is None:
                    continue
                bases = _names_mentioned(address, {}) & defined
                if len(bases) > 1:
                    bases &= moving
                if len(bases) == 1:
                    packets[id(call)] = (vloop.target.id, bases.pop())
    return packets


def _scope_packet(scope: LaneScope) -> tuple[str, str] | None:
    """A vectorized scope's ``(V-loop variable, per-thread base)``, the coordinates beside its lane variable."""
    vectors = [name for name in scope.counts if name != scope.lane_var]
    bases = [
        name
        for name in scope.coordinates
        if name != scope.lane_var and name not in scope.counts
    ]
    if len(vectors) == 1 and len(bases) == 1:
        return vectors[0], bases[0]
    return None


def tensors_apart() -> frozenset[str]:
    """The tensor arguments of a kernel each of whose stored elements has one index
    and one name, else none.

    The proofs over two accesses compare indices of one tensor.  An element that
    another index or another tensor reaches as well looks like two:

        x = memory.as_strided((128, 100), (98, 1))  # x[0, 98] is x[1, 0]
        above, below = x[:-1], x[1:]                # above[1, 0] is below[0, 0]

    One such tensor is enough for none, also where the other ones have no such
    element: a config that is refused for ``x`` can have the accesses of ``below``
    and ``above`` in the wrong order as well.
    """
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        return frozenset()  # The passes' own unit tests.
    known = cute_codegen_state(function.codegen)
    if known.stored_elements_lie_apart is None:
        known.stored_elements_lie_apart = device_ir_stores_stand_alone(
            function.codegen.codegen_graphs, one_index=True
        )
    if not known.stored_elements_lie_apart:
        return frozenset()
    # (One that a lowering added is a workspace that the host wrapper allocates.)
    return frozenset(argument.name for argument in function._tensor_args.values())


def _hinted_scalar_loads(node: ast.AST) -> frozenset[int]:
    """Cache-hinted loads of a single element.

    The emitter spells a scalar pointer load with a hint as cute.arch.load.
    Unsigned carriers can hold several packed elements.
    """
    scalar = {"cutlass.Int32", "cutlass.Int64", "cutlass.Float32", "cutlass.Float64"}
    return frozenset(
        id(call)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and call.keywords
        and (access := match_packet_access(call)) is not None
        and access.kind == "arch_load"
        and access.carrier in scalar
        and access.cache_policy() is not None
    )


def _access_addresses(
    node: ast.AST,
    packets: Mapping[int, tuple[str, str]] | None = None,
    *,
    scalar_loads: Collection[int] = (),
) -> dict[str, list[_Access]]:
    """The address of every tensor mention of ``node``, per tensor name.

    A ``t.iterator`` mention's address is the pointer arithmetic around it
    (``t.iterator + Int32(i) * Int32(t.layout.stride[0])``), a
    ``t.__setitem__(index, value)`` mention's the index, a ``t[index]``
    mention's the index and a pointer indexing strategy access's
    (``tl.load(t + offset, ...)``) the pointer ``t + offset``. Each address
    includes the elements it covers (``_Access``, with the wrappers'
    packets in ``packets``). A row copy also counts as a read of its
    aliases in ``_tensor_mentions``. Those extra names have no known
    address here.
    """
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(node):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    addresses: dict[str, list[_Access]] = collections.defaultdict(list)
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.attr == "iterator":
                address: ast.AST = child
                while isinstance(parents.get(address), (ast.BinOp, ast.UnaryOp)):
                    address = parents[address]
                owner = parents.get(address)
                if isinstance(owner, ast.IfExp):
                    if owner.orelse is address and child.value.id in (
                        _addressed_tensors(owner.body)
                    ):
                        # The fallback pointer of a masked load (``p if mask
                        # else p0``): a valid address of the tensor whose
                        # loaded value the select discards, not an access of
                        # its own.
                        continue
                    owner = parents.get(owner)
                addresses[child.value.id].append(
                    _pointer_access(
                        address, owner, parents, packets or {}, scalar_loads
                    )
                )
            elif child.attr == "__setitem__":
                call = parents.get(child)
                if isinstance(call, ast.Call) and call.func is child and call.args:
                    addresses[child.value.id].append(_Access(call.args[0], True))
                else:
                    addresses[child.value.id].append(_Access(child, True))
        elif isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            addresses[child.value.id].append(_Access(child.slice, True))
        elif (tensor := _pointer_strategy_tensor(child)) is not None:
            assert isinstance(child, ast.Call)
            addresses[tensor].append(_Access(child.args[0], True))
    return addresses


def _pointer_access(
    address: ast.AST,
    owner: ast.AST | None,
    parents: Mapping[ast.AST, ast.AST],
    packets: Mapping[int, tuple[str, str]],
    scalar_loads: Collection[int],
) -> _Access:
    """The access through the pointer ``address``, whose consumer is ``owner``."""
    if isinstance(owner, ast.Attribute):
        call = parents.get(owner)
        if (
            isinstance(call, ast.Call)
            and call.func is owner
            and owner.attr in ("load", "store")
        ):
            return _Access(address, True)
        if isinstance(call, ast.Call) and _is_packet_call(call):
            # A vector atomic flush through ``p.llvm_ptr``: its packet.
            vector, base = packets.get(id(call), (None, None))
            return _Access(address, False, vector, base)
        if isinstance(call, ast.Call) and _is_atomic_call(call):
            # ``cute.arch.atomic_add(p.llvm_ptr, ...)``: one element.
            return _Access(address, True)
        return _Access(address, False)
    if isinstance(owner, ast.Call):
        if _is_atomic_call(owner):
            return _Access(address, True)
        if id(owner) in scalar_loads and owner.args[0] is address:
            return _Access(address, True)
        if _is_persistent_vec_access(
            owner, _PERSISTENT_VEC_LOAD
        ) or _is_persistent_vec_access(owner, _PERSISTENT_VEC_STORE):
            # A persistent-reduction marker stands for its lane's scalar
            # access; the later pass makes the lanes' exact fragment one
            # vector transaction of the same thread.
            return _Access(address, True)
        if _is_packet_call(owner):
            vector, base = packets.get(id(owner), (None, None))
            return _Access(address, False, vector, base)
    return _Access(address, False)


def _names_mentioned(node: ast.AST, renames: Mapping[str, str]) -> set[str]:
    """Canonical names ``node`` mentions in any context (reads AND stores).

    The wrapper-placement caller relies on stores counting (an attached lane
    base definition must hide its coordinate); the expression callers only
    ever see Load-context names.  Not the shared Load-only ``names_read``.
    """
    return {
        renames.get(child.id, child.id)
        for child in ast.walk(node)
        if isinstance(child, ast.Name)
    }


def _summands(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_summands(node.left), *_summands(node.right)]
    return [node]


def _address_terms(address: ast.AST, tensor: str) -> list[ast.AST]:
    """The per-dimension index terms of an address of ``tensor``.

    The pointer arithmetic ``t.iterator + Int32(i) * Int32(t.layout.stride[0])
    + ...`` yields one term per dimension, as does
    ``t.iterator + cute.crd2idx((i, j), t.layout)`` (an atomic's address) and
    a subscript's tuple; any other shape is one term, the address itself.
    """
    if isinstance(address, ast.Tuple):
        return list(address.elts)
    summands = _summands(address)
    if not (
        len(summands) >= 2
        and isinstance(summands[0], ast.Attribute)
        and summands[0].attr == "iterator"
    ):
        return [address]
    if (
        len(summands) == 2
        and isinstance(summands[1], ast.Call)
        and ast.unparse(summands[1].func) == "cute.crd2idx"
        and len(summands[1].args) == 2
        and ast.unparse(summands[1].args[1]) == f"{tensor}.layout"
    ):
        coordinates = summands[1].args[0]
        return (
            list(coordinates.elts)
            if isinstance(coordinates, ast.Tuple)
            else [coordinates]
        )
    terms: list[ast.AST] = []
    for summand in summands[1:]:
        if not (
            isinstance(summand, ast.BinOp)
            and isinstance(summand.op, ast.Mult)
            and isinstance(summand.left, ast.Call)
            and len(summand.left.args) == 1
            and isinstance(summand.right, ast.Call)
            and len(summand.right.args) == 1
            and isinstance(summand.right.args[0], ast.Subscript)
            and ast.unparse(summand.right.args[0].value) == f"{tensor}.layout.stride"
        ):
            return [address]
        terms.append(summand.left.args[0])
    return terms


def _defining_load(
    statement: ast.AST, renames: Mapping[str, str]
) -> tuple[str, Load] | None:
    """``(name, load)`` when ``statement`` defines ``name`` by one plain load, masked or not.

    ``name = (t.iterator + ...).load()``, or that load selected by a mask
    (``... if mask else fill``), of one tensor mentioned nowhere else in
    the statement (``AddressMaps.uniform_load``).
    """
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    ):
        return None
    value = statement.value
    load = value.body if isinstance(value, ast.IfExp) else value
    guards = (value.test, value.orelse) if isinstance(value, ast.IfExp) else ()
    if not (
        isinstance(load, ast.Call)
        and isinstance(load.func, ast.Attribute)
        and load.func.attr == "load"
        and not load.args
        and not load.keywords
    ):
        return None
    accesses = _access_addresses(statement)
    if len(accesses) != 1:
        return None
    ((tensor, mentions),) = accesses.items()
    if len(mentions) != 1 or not mentions[0].element:
        return None
    name = statement.targets[0].id
    return renames.get(name, name), Load(
        renames.get(tensor, tensor),
        tuple(_address_terms(mentions[0].address, tensor)),
        guards,
        value,
        statement,
    )


def _access_regions(
    node: ast.AST, mentions: collections.Counter[str] | None = None
) -> dict[str, tuple[_Region, ...]]:
    """The regions the memory-op codegen recorded on ``node``'s accesses, per tensor.

    ``language/memory_ops.py`` tags a load or store call with the elements the
    tile program's access covers, per tensor dimension
    (``HELION_ACCESS_REGIONS_ATTR``).  A tensor is reported only when every
    mention of it carries a region.
    """
    tagged: dict[str, list[_Region]] = collections.defaultdict(list)
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        regions = getattr(call, HELION_ACCESS_REGIONS_ATTR, None)
        address = access_address(call)
        if regions is None or address is None:
            continue
        for tensor in _addressed_tensors(address):
            tagged[tensor].append(regions)
    if mentions is None:
        mentions = _tensor_mentions(node)
    return {
        tensor: tuple(regions)
        for tensor, regions in tagged.items()
        if len(regions) == mentions[tensor]
    }


def _precedes(end: sympy.Expr, begin: sympy.Expr) -> bool:
    """Whether ``end <= begin``: an interval ending at ``end`` lies before one beginning at ``begin``.

    Decided when the difference is a number or its sign follows from the
    symbols' assumptions (a block size is a positive integer).
    """
    difference = sympy.expand(sympy.Add(begin, sympy.Mul(-1, end)))
    return difference.is_nonnegative is True


_Shifts = Mapping[sympy.Symbol, sympy.Expr | None]


def _disjoint(
    first: tuple[_Region, ...],
    second: tuple[_Region, ...],
    *,
    shifts: _Shifts | None,
) -> bool:
    """Whether no region of ``first`` meets one of ``second``.

    Two regions are apart when, along some dimension, both are known
    intervals and one ends before the other begins.  Bounds may share a
    symbol (a tile's begin, a block size) standing for one value on every
    thread of the block.  ``shifts`` puts ``second`` in a later iteration
    of a loop: its keys are the begin symbols of the loop's blocks, each
    value the step of one iteration (None when several blocks step in turn,
    so the next begin is unrelated).  Advanced by one step, ``second`` may
    lie past ``first`` -- then it does in every later iteration when the
    step moves it no closer, its begin not decreasing in the loop's begin
    (a begin of ``c - begin`` comes back towards ``first`` by a block per
    iteration, and one step proves nothing about the next) -- or, when it
    does not read the loop's begin, before it.  ``shifts`` None knows no
    loop: no symbol cancels then.
    """
    if shifts is None:
        substitution: dict[sympy.Symbol, sympy.Expr] = {}
    else:
        substitution = {
            symbol: sympy.Dummy() if step is None else sympy.Add(symbol, step)
            for symbol, step in shifts.items()
        }

    def apart(
        a: tuple[sympy.Expr, sympy.Expr], b: tuple[sympy.Expr, sympy.Expr]
    ) -> bool:
        if shifts is None:
            if any(bound.free_symbols for bound in (*a, *b)):
                return False
            return _precedes(a[1], b[0]) or _precedes(b[1], a[0])
        advanced = b[0].xreplace(substitution)
        if _precedes(a[1], advanced) and _precedes(b[0], advanced):
            return True
        depends = bool((b[0].free_symbols | b[1].free_symbols) & set(shifts))
        return not depends and _precedes(b[1], a[0])

    return all(
        any(
            a is not None and b is not None and apart(a, b)
            for a, b in zip(region, other, strict=False)
        )
        for region in first
        for other in second
    )


@dataclasses.dataclass
class _Statement:
    index: int
    node: ast.AST
    reads: frozenset[str]
    writes: frozenset[str]
    tensors: frozenset[str]
    tensors_read: frozenset[str]
    tensors_written: frozenset[str]
    pinned: bool
    register_only: bool
    # An atomic read-modify-write of the tensors its calls address: placed
    # like a store, never repeated.  A ``fence`` (an atomic that is not
    # relaxed) keeps every memory access on its side of it.
    atomic: bool
    fence: bool
    # The tensors that the statement accesses through atomics alone, each with the
    # update that they make if it commutes (``_Update``), else None.  A device loop
    # with an atomic in it is ``atomic``, but its other tensors are not here.
    updated: Mapping[str, _Update | None] = dataclasses.field(default_factory=dict)
    # The lane loops the statement is placed in (``_propagate_lanes``): the
    # loops whose values it reads, the loops those loops nest inside and, for
    # a name it writes, the loops of every other definition of that name; for
    # a release / acquire atomic's barrier, the atomic's loops.
    lanes: set[str] = dataclasses.field(default_factory=set)
    # The lane loops whose iteration changes the statement's values
    # (``_propagate_dataflow_lanes``): the coordinates it reads, transitively
    # through the names it reads, the loops' masks excepted.  A subset of
    # ``lanes``; the loops in the difference repeat the statement once per
    # iteration.
    dataflow_lanes: set[str] = dataclasses.field(default_factory=set)
    # For an atomic statement: the lane loops along whose tile axes every
    # atomic call in it is uniform (``cute/atomic_ops.py``; a loop repeats
    # the statement unless it is here or in ``dataflow_lanes``), the loops
    # any of its calls is uniform along (run inside such a loop without
    # varying with it, the statement is pinned to the loop's first lane),
    # and the loops it has been pinned to.
    uniform_lanes: frozenset[str] = frozenset()
    partly_uniform_lanes: frozenset[str] = frozenset()
    pinned_lanes: set[str] = dataclasses.field(default_factory=set)
    # The launch thread axes whose coordinate changes the statement's values
    # (``add_thread_barriers``): ``cute.arch.thread_idx()[axis]`` read by
    # the statement or by the definition of a name it reads, the masks
    # excepted.  Along any other axis the statement is the same access on
    # every thread.
    thread_axes: set[int] = dataclasses.field(default_factory=set)
    # For a pinned statement: the locally defined names it reads or writes,
    # any of which its unknown effects may mutate in place (a list passed to
    # a helper).
    touched: frozenset[str] = frozenset()
    # The tensors the statement assigns elements of by subscript.  They are
    # among ``writes`` (the name carries the stored values to later loads)
    # without the statement depending on its own result.
    subscripted: frozenset[str] = frozenset()
    # The names among ``reads`` the statement may read before it assigns
    # them itself (``_exposed_reads``): a temporary a branch of an ``if``
    # assigns and then reads carries nothing from an earlier run.
    exposed_reads: frozenset[str] = frozenset()
    # The tensors mentioned inside a call the pass cannot see through (a
    # helper of unknown purity), which may read or write them however it
    # likes; a pinned statement without such a call (one of a form the pass
    # does not know) has every tensor here.  The other accesses of a pinned
    # statement (the loads and stores of a device loop) are visible.
    opaque: frozenset[str] = frozenset()
    # The tensors mentioned outside those calls: by a plain load or store, a
    # subscript, a pointer built in the open.
    visible: frozenset[str] = frozenset()
    # The regions of the statement's accesses, per tensor, when the memory-op
    # codegen recorded one for every mention of the tensor
    # (``_access_regions``).
    regions: Mapping[str, tuple[_Region, ...]] = dataclasses.field(default_factory=dict)
    # The tensors whose accesses across the lanes of one lane loop the
    # emitter proved ordered as the program reads them
    # (``HELION_LANE_ORDERED_ATTR``: the staging buffer of an ``hl.split``
    # exchange, checked numerically over the thread block and every lane
    # iteration).  Two statements both ordered on a tensor are not paired on
    # it at the lane level; the thread-axis and device-loop pairs still are.
    lane_ordered: frozenset[str] = frozenset()
    # For an attached statement (``index`` is -1): the indices of the body
    # statements it belongs to, which give it its place in program order.
    sites: tuple[int, ...] = ()
    # The names whose value from before the body the statement reads (a
    # later statement assigns them: the entry copy ``run_copy = run`` of a
    # value the loop carries), each with the lane loops in every iteration
    # of which the body assigns it the same value (``_propagate_dataflow_
    # lanes``).  Such a read does not place the statement in those loops:
    # the value from before the tile is read once per tile, ahead of its
    # lanes, whatever loops the assignment stands in.
    entry_lanes: Mapping[str, frozenset[str]] = dataclasses.field(default_factory=dict)

    def positions(self) -> tuple[int, ...]:
        return (self.index,) if self.index >= 0 else self.sites


def _exposed_reads(
    statements: Sequence[ast.AST],
    defined: frozenset[str],
    renames: Mapping[str, str],
    *,
    loop_bodies: bool = False,
    reads: Callable[[ast.AST], Collection[str]] = _rw_reads,
) -> frozenset[str]:
    """Canonical names ``statements`` may read before assigning them.

    Only a plain assignment of a whole name defines it, and an ``if`` defines
    what both of its branches do; any other compound statement (a loop) is
    treated as reading everything it reads first, or with ``loop_bodies``
    what its header and its body do (a body reading a name it assigned
    before reads that iteration's value; what it assigns may never run).
    ``reads`` gives a node's ``ReadWrites`` reads.
    """
    return exposed_reads(
        statements,
        defined=defined,
        renames=renames,
        reads=reads,
        loops="may_skip" if loop_bodies else "opaque",
    )


def _carried_writes(
    statements: Sequence[ast.AST], renames: Mapping[str, str]
) -> list[frozenset[str]]:
    """Per statement of one loop iteration, the canonical names it assigns
    that the iteration may have read before assigning them.

    The next iteration reads the value such a statement leaves, so repeating
    it once per lane updates a loop-carried variable once per lane: with the
    phi's names merged (``DeviceLoopState.carried_names``), ``c_copy = c``
    ... ``c = c_copy + 1.0``.  A plain copy back of the variable's own value
    from before the iteration (``c = c_copy``) changes nothing and is left
    out, and so is a value a later statement reassigns before anything
    reads it: the default an if-join assigns before an ``if`` whose two
    branches both assign the variable never reaches the next iteration.
    """

    def canonical(name: str) -> str:
        return renames.get(name, name)

    # The names each statement's successors reassign before reading them.
    overwritten: list[frozenset[str]] = []
    dead: frozenset[str] = frozenset()
    for statement in reversed(statements):
        overwritten.append(dead)
        reads = _exposed_reads([statement], frozenset(), renames, loop_bodies=True)
        dead = (dead - reads) | _assigned_by(statement, renames)
    overwritten.reverse()

    result: list[frozenset[str]] = []
    exposed: set[str] = set()
    written: set[str] = set()
    # Locals holding a variable's value from before the iteration.
    entry_values: dict[str, str] = {}
    for statement, defined in zip(
        statements, _assigned_before(statements, renames), strict=True
    ):
        # ``_exposed_reads`` of the statements so far, one at a time.
        exposed |= _exposed_reads([statement], defined, renames, loop_bodies=True)
        writes = {canonical(name) for name in ReadWrites.from_ast(statement).writes}
        target = source = None
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and isinstance(statement.value, ast.Name)
        ):
            target = canonical(statement.targets[0].id)
            value = canonical(statement.value.id)
            source = entry_values.get(value, None if value in written else value)
        carried = (writes & exposed) - overwritten[len(result)]
        if target is not None and source == target:
            carried.discard(target)
        result.append(frozenset(carried))
        written |= writes
        for name in writes:
            entry_values.pop(name, None)
        if target is not None and source is not None:
            entry_values[target] = source
    return result


def _assigned_by(statement: ast.AST, renames: Mapping[str, str]) -> frozenset[str]:
    """The canonical names ``statement`` assigns whenever it runs: the
    targets of a plain assignment, or what both branches of an ``if``
    assign."""
    if isinstance(statement, ast.Assign):
        return _assigned_names([statement], renames)
    if isinstance(statement, ast.If):
        return _assigned_names(statement.body, renames) & _assigned_names(
            statement.orelse, renames
        )
    return frozenset()


def _assigned_before(
    statements: Sequence[ast.AST], renames: Mapping[str, str]
) -> list[frozenset[str]]:
    """Per statement of one loop iteration, the canonical names the
    statements ahead of it have assigned in that iteration
    (``_assigned_by``)."""
    result: list[frozenset[str]] = []
    defined: frozenset[str] = frozenset()
    for statement in statements:
        result.append(defined)
        defined |= _assigned_by(statement, renames)
    return result


def _assigned_names(
    statements: Sequence[ast.AST], renames: Mapping[str, str]
) -> frozenset[str]:
    """Canonical names a plain top-level assignment in ``statements`` binds."""
    return frozenset(
        renames.get(target.id, target.id)
        for statement in statements
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    )


_COMMUTING_ATOMICS = frozenset({"add", "and", "max", "min", "or", "xor"})


def _commuting_update(call: ast.Call) -> str | None:
    """The update of the atomic ``call``, if two of it leave the same value in either order.

    Two adds do, as do two exchanges, or two compare-and-swaps, with the same
    constants.  What they return can still tell the order.
    """
    callee = callee_name(call.func) or ""
    commuting = [word for word in callee.split("_") if word in _COMMUTING_ATOMICS]
    if len(commuting) == 1:
        return commuting[0]
    operands = [("", value) for value in call.args[1:]] + [
        (f"{keyword.arg}=", keyword.value)
        for keyword in call.keywords
        if keyword.arg != "sem"
    ]
    if any(names_read(value) - {"cutlass"} for _name, value in operands):
        return None
    return (
        f"{callee}({', '.join(name + ast.unparse(value) for name, value in operands)})"
    )


@dataclasses.dataclass(frozen=True)
class _Update:
    """The one update that a statement's atomics make to a tensor, if it commutes (``_commuting_update``)."""

    operation: str
    # The name that the atomics use for the tensor, which may be a view of another
    # dtype.
    name: str
    # The atomic, unparsed, or None if there are several.
    call: str | None
    # Whether something may read what an atomic returns.
    returned: bool


def _updates(
    node: ast.AST,
    atomics: Sequence[ast.Call],
    tensors: Iterable[str],
    renames: Mapping[str, str],
) -> dict[str, _Update | None]:
    """``_Statement.updated`` for ``node``, which accesses ``tensors`` through ``atomics`` alone."""
    if not atomics:
        return {}
    alone = {id(child.value) for child in ast.walk(node) if isinstance(child, ast.Expr)}
    result: dict[str, _Update | None] = {}
    for tensor in tensors:
        calls = [
            (call, name)
            for call in atomics
            for name in _addressed_tensors(call.args[0])
            if renames.get(name, name) == tensor
        ]
        kinds = {(_commuting_update(call), name) for call, name in calls}
        texts = {ast.unparse(call) for call, _name in calls}
        update, name = kinds.pop() if len(kinds) == 1 else (None, "")
        result[tensor] = None
        if update is not None:
            result[tensor] = _Update(
                update,
                name,
                texts.pop() if len(texts) == 1 else None,
                any(id(call) not in alone for call, _name in calls),
            )
    return result


def _analyze(
    index: int,
    node: ast.AST,
    renames: Mapping[str, str],
    *,
    reduces: frozenset[int] = frozenset(),
    unnamed_writes: frozenset[str] | None = None,
    held: Mapping[int, frozenset[str]] | None = None,
) -> _Statement:
    """``reduces`` holds the placeholder calls to read as register
    computations of their operands (``read_placeholders``): the reductions
    over lane loops nested in ``node``, complete wherever ``node`` runs, and
    the comparisons of ``hl.rand`` draws.  Any other placeholder is a call
    of unknown effects.  ``unnamed_writes``: the tensors a write whose
    tensor no name tells writes; ``held``: the tensors of stores through
    pointers the body binds (``_tensor_accesses``)."""

    def canonical(names: Iterable[str]) -> frozenset[str]:
        return frozenset(renames.get(name, name) for name in names)

    def reduced(call: ast.Call) -> bool:
        return id(call) in reduces

    if getattr(node, HELION_FENCE_BARRIER_ATTR, False):
        # A release / acquire atomic's barrier: a fence touching no tensor and
        # reading no lane, placed in its atomic's lane loops
        # (``_propagate_lanes``) on the atomic's side of every memory access
        # instead of repeating inside every lane loop.
        empty: frozenset[str] = frozenset()
        return _Statement(
            index,
            node,
            empty,
            empty,
            empty,
            empty,
            empty,
            pinned=False,
            register_only=False,
            atomic=False,
            fence=True,
        )

    # Each walk of ``node`` below runs once: its reads and writes, its tensor
    # mentions, its subscript assignments and its calls serve every fact
    # that needs them.
    rw = ReadWrites.from_ast(node)

    def node_reads(child: ast.AST) -> Collection[str]:
        return rw.reads if child is node else _rw_reads(child)

    def node_writes(child: ast.AST) -> Collection[str]:
        return rw.writes if child is node else ReadWrites.from_ast(child).writes

    mentions = _tensor_mentions(node)
    subscripts = _subscript_assignments(node)
    if held is None:
        held = _held_pointer_tensors([node], node_writes)
    read, written = _tensor_accesses(
        node,
        unnamed_writes=unnamed_writes,
        held=held,
        mentions=mentions,
        subscripts=subscripts,
    )
    names = set(mentions)
    # A store through a held pointer or of unknown origin accesses the
    # tensors ``_tensor_accesses`` gives it, which it does not name.
    tensors = canonical(names | written)
    plain, augmented = subscripts
    added = {
        id(child.value)
        for child in ast.walk(node)
        if isinstance(child, ast.Expr) and child is not node and _added_barrier(child)
    }
    calls = [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and id(call) not in added
    ]
    atomics = [call for call in calls if _is_atomic_call(call)]
    atomic = (
        bool(atomics)
        and _is_movable(node, also=lambda call: _is_atomic_call(call) or reduced(call))
        and all(_atomic_addresses_a_tensor(call) for call in atomics)
    )
    uniform_lanes: frozenset[str] = frozenset()
    partly_uniform_lanes: frozenset[str] = frozenset()
    atomic_only: set[str] = set()
    if atomic:
        # The tensors that only the atomics address, and no other store writes.
        addressed = collections.Counter(
            name
            for call in atomics
            for name in _addressed_tensors(call.args[0]).elements()
        )
        _read, stored = _tensor_accesses(
            node,
            skip=_is_atomic_call,
            unnamed_writes=unnamed_writes,
            held=held,
            mentions=mentions,
            subscripts=subscripts,
        )
        atomic_only = {
            name for name in addressed if addressed[name] == mentions[name]
        } - stored
        per_call = [_uniform_lanes_of(call) for call in atomics]
        uniform_lanes = frozenset.intersection(*per_call)
        partly_uniform_lanes = frozenset().union(*per_call)
    # A collective reduce is placed by its operands like a register
    # computation, but stays ordered against the effects the pass cannot see
    # (``register_only`` is False for it).
    pinned = not atomic and not (
        _is_movable(node, also=reduced) or _assigns_a_collective_reduce(node)
    )
    unknown = [
        call
        for call in calls
        if not (
            _is_plain_store(call)
            or _is_plain_load(call)
            or _is_list_append(call)
            or _is_atomic_call(call)
            or reduced(call)
            or ast.unparse(call.func) in _PURE_CALLS
            or _is_proven_relocatable_call(call, allow_load=True)
        )
    ]
    opaque = frozenset().union(*(_tensor_names(call) for call in unknown))
    visible = _tensor_names_outside(node, unknown)
    if pinned and not unknown:
        opaque = set(names)
    return _Statement(
        index,
        node,
        canonical(rw.reads),
        canonical(rw.writes),
        tensors,
        canonical(read),
        canonical(written),
        pinned=pinned,
        register_only=not tensors and _is_register_only(node, also=reduced),
        atomic=atomic,
        fence=atomic and not all(_is_relaxed_atomic(call) for call in atomics),
        updated=_updates(
            node,
            atomics,
            canonical(atomic_only) - canonical(names - atomic_only),
            renames,
        ),
        uniform_lanes=uniform_lanes,
        partly_uniform_lanes=partly_uniform_lanes,
        subscripted=canonical(set(plain) | augmented),
        exposed_reads=_exposed_reads([node], frozenset(), renames, reads=node_reads),
        opaque=canonical(opaque),
        visible=canonical(visible),
        regions={
            renames.get(tensor, tensor): regions
            for tensor, regions in _access_regions(node, mentions).items()
        },
        lane_ordered=canonical(getattr(node, HELION_LANE_ORDERED_ATTR, ())),
    )


def _depends(earlier: _Statement, later: _Statement) -> bool:
    """Whether ``later`` must stay after ``earlier`` (registers, tensor names)."""
    if earlier.pinned or later.pinned:
        if not (earlier.register_only or later.register_only):
            return True
        # A register-only statement crosses an effectful one unless they
        # share a local name the effects may reach.
        pinned, pure = (earlier, later) if earlier.pinned else (later, earlier)
        return bool((pure.reads | pure.writes) & pinned.touched)
    if (earlier.fence or later.fence) and not (
        earlier.register_only or later.register_only
    ):
        return True
    if earlier.writes & (later.reads | later.writes) or earlier.reads & later.writes:
        return True
    return bool(
        earlier.tensors_written & later.tensors
        or later.tensors_written & earlier.tensors
    )


def _conflicts(outside: _Statement, attached: _Statement) -> bool:
    """Whether moving ``outside`` past a loop's ``attached`` statement is observable."""
    if attached.pinned or (outside.fence and attached.tensors):
        return True
    return bool(
        outside.writes & (attached.reads | attached.writes)
        or outside.reads & attached.writes
        or outside.tensors_written & attached.tensors
        or attached.tensors_written & outside.tensors
    )


def _propagate_lanes(
    statements: list[_Statement],
    scopes: list[LaneScope],
    attached: dict[str, list[_Statement]],
) -> bool:
    """Assign every statement the lane loops it must run inside.

    A statement runs inside the loops whose values it reads, inside every
    loop when its effects are unknown, inside the loops of every other
    definition of a name it writes (a release / acquire atomic's barrier
    inside the atomic's loops), and inside the loops that the loops it
    runs in nest inside (``LaneScope.requires``, the loops whose values a
    loop's attached statements read, and the outer loops of any loop a
    statement shares with them, since each loop is materialized once).
    A read of a name's value from before the body is no reason to run
    inside a loop in whose every iteration the body assigns that name the
    same value (``_Statement.entry_lanes``): the entry copy of a value the
    tile loop carries is taken once per tile, ahead of the tile's lanes,
    and an update that cannot leave the loop (it reads what the loop
    computes) then assigns the tile's value in every lane instead of
    advancing once per lane.
    Returns ``False`` when a loop would have to nest inside a loop that the
    original nest places inside it (its own attached statements read a value
    only an inner loop defines).
    """
    every = {scope.lane_var for scope in scopes}
    order = {scope.lane_var: index for index, scope in enumerate(scopes)}
    requires = {scope.lane_var: set(scope.requires) for scope in scopes}

    def close(lanes: set[str]) -> None:
        pending = list(lanes)
        while pending:
            for lane_var in requires[pending.pop()]:
                if lane_var not in lanes:
                    lanes.add(lane_var)
                    pending.append(lane_var)

    def require(lane_var: str, outer: str) -> bool:
        if outer == lane_var or outer in requires[lane_var]:
            return False
        requires[lane_var].add(outer)
        return True

    for scope in scopes:
        for statement in attached[scope.lane_var]:
            for other in scopes:
                if statement.reads & other.names:
                    require(scope.lane_var, other.lane_var)
    for statement in statements:
        if statement.pinned:
            statement.lanes |= every
        for scope in scopes:
            if statement.reads & scope.names:
                statement.lanes.add(scope.lane_var)
        close(statement.lanes)
    fence_partners = _fence_barrier_partners(statements)
    changed = True
    while changed:
        changed = False
        # A release / acquire atomic's barrier runs in the atomic's loops,
        # every thread the same number of times: once per atomic, between
        # the accesses the atomic orders and the atomic itself.
        for barrier, atomic in fence_partners:
            size = len(barrier.lanes)
            barrier.lanes |= atomic.lanes
            changed = changed or len(barrier.lanes) != size
        name_lanes: dict[str, set[str]] = {}
        for statement in statements:
            for name in statement.writes:
                name_lanes.setdefault(name, set()).update(statement.lanes)
        # A loop whose hoisted loads read a value defined inside another loop
        # (a relocated row index built from an outer lane coordinate) nests
        # inside that loop.
        for scope in scopes:
            for statement in attached[scope.lane_var]:
                for name in statement.reads:
                    for lane_var in name_lanes.get(name, ()):
                        changed = require(scope.lane_var, lane_var) or changed
        for statement in statements:
            size = len(statement.lanes)
            for name in statement.reads | statement.writes:
                statement.lanes |= name_lanes.get(name, set()) - (
                    statement.entry_lanes.get(name, frozenset())
                )
            close(statement.lanes)
            changed = changed or len(statement.lanes) != size
        # Each loop is materialized once, so a statement inside two loops
        # needs the inner loop's instance inside the outer one, and with it
        # every statement of the inner loop (the emitted nest is checked for
        # the repetition this adds; the alternative, the whole body in every
        # loop, repeats more).
        for statement in statements:
            nested = sorted(statement.lanes, key=order.__getitem__)
            for depth, inner in enumerate(nested):
                for outer in nested[:depth]:
                    changed = require(inner, outer) or changed
    return all(
        order[outer] < order[lane_var]
        for lane_var, outers in requires.items()
        for outer in outers
    )


def _fence_barrier_partners(
    statements: list[_Statement],
) -> list[tuple[_Statement, _Statement]]:
    """Each release / acquire barrier with the atomic statement it orders.

    The atomic codegen emits a release barrier right before the atomic's
    statements and an acquire barrier right after them
    (``HELION_FENCE_BARRIER_ATTR``), with nothing but its register
    computations in between: the nearest atomic, fence or statement of
    unknown effects after or before the barrier, when that is an atomic.
    """
    partners: list[tuple[_Statement, _Statement]] = []
    for position, statement in enumerate(statements):
        role = getattr(statement.node, HELION_FENCE_BARRIER_ATTR, None)
        if role == "release":
            following = statements[position + 1 :]
        elif role == "acquire":
            following = statements[:position][::-1]
        else:
            continue
        partner = next(
            (
                other
                for other in following
                if other.atomic or other.fence or other.pinned
            ),
            None,
        )
        if partner is not None and partner.atomic:
            partners.append((statement, partner))
    return partners


def _dependence_pieces(
    node: ast.AST, renames: Mapping[str, str], control: frozenset[str] = frozenset()
) -> Iterator[tuple[frozenset[str], frozenset[str]]]:
    """The names each simple statement of ``node`` reads and writes.

    ``node`` itself, or the simple statements of a loop's or branch's bodies
    (``_simple_statements``).  Each also reads what decides whether and how
    often it runs: the tests of the branches and the headers of the loops
    around it inside ``node`` (``control``); a ``for`` loop's header writes
    its target.  A loop or branch read as one statement would give every
    name it assigns the dependences of everything it reads.
    """

    def canonical(names: Iterable[str]) -> frozenset[str]:
        return frozenset(renames.get(name, name) for name in names)

    if isinstance(node, ast.If):
        inner = control | canonical(ReadWrites.from_ast(node.test).reads)
        for child in [*node.body, *node.orelse]:
            yield from _dependence_pieces(child, renames, inner)
    elif isinstance(node, (ast.For, ast.While)):
        header = node.iter if isinstance(node, ast.For) else node.test
        inner = control | canonical(ReadWrites.from_ast(header).reads)
        if isinstance(node, ast.For):
            yield (
                inner,
                canonical(
                    child.id
                    for child in ast.walk(node.target)
                    if isinstance(child, ast.Name)
                ),
            )
        for child in [*node.body, *node.orelse]:
            yield from _dependence_pieces(child, renames, inner)
    else:
        rw = ReadWrites.from_ast(node)
        yield canonical(rw.reads) | control, canonical(rw.writes)


def _propagate_dataflow_lanes(
    statements: list[_Statement],
    scopes: list[LaneScope],
    loop_statements: dict[str, list[_Statement]],
    renames: Mapping[str, str],
) -> None:
    """Assign every statement the lane loops whose iteration changes its values.

    A statement depends on a loop when it reads one of the loop's coordinates
    or a name whose definition does, transitively through the loop's setup
    (an index built from the lane variable), the statements attached to a
    vectorized loop (a packet whose load address reads an outer loop's index)
    and the body statements.  A loop's tile mask (``LaneScope.masks``) carries
    no dependence: it skips a statement in the iterations past the tile's end
    and leaves the address and value of the other iterations alone, so a
    statement reading nothing else of the loop is the same access in every
    iteration.  Unlike ``_propagate_lanes`` nothing is added for the nesting
    the structure forces or for the other definitions of a name a statement
    writes.

    The dependences are closed over simple statements
    (``_dependence_pieces``): a name that a device loop or a branch of the
    body assigns depends on what its own assignment reads and on what
    decides whether that assignment runs, not on everything the loop or
    branch reads.  A loop that adds up a value per element and a value per
    tile assigns one name that changes with the lane and one that does not,
    and an update of a carried value by the second is the same in every
    lane: read as one statement, the loop made both names per-lane, and the
    nest repeating that update once per lane counted as the tile program.
    A compound statement depends on the loops any of its statements does.

    Each statement also gets its ``entry_lanes``: for a name it reads ahead
    of the body's first assignment of it, the loops in whose every iteration
    that name is assigned the same value, the masks counted this time (a
    value selected by a mask differs in the iterations past the tile's end).
    """
    coordinate_lanes = {
        name: scope.lane_var for scope in scopes for name in scope.coordinates
    }
    masks = frozenset().union(*(scope.masks for scope in scopes))
    everything = [
        *statements,
        *(s for scope in scopes for s in loop_statements[scope.lane_var]),
    ]
    positions, pieces = _statement_pieces(everything, renames)
    seeds = [
        {coordinate_lanes[name] for name in reads if name in coordinate_lanes}
        for reads, _ in pieces
    ]
    result, _ = _close_dependences(pieces, seeds, masks)
    for statement in everything:
        statement.dataflow_lanes = set()
    for position, dependences in zip(positions, result, strict=True):
        everything[position].dataflow_lanes |= dependences
    # The loops each name's value changes with, the masks' selections included.
    _, value_lanes = _close_dependences(pieces, seeds, frozenset())
    every = frozenset(scope.lane_var for scope in scopes)
    first_write: dict[str, int] = {}
    for statement in statements:
        for name in statement.writes:
            first_write.setdefault(name, statement.index)
    for statement in statements:
        statement.entry_lanes = {
            name: every - value_lanes.get(name, set())
            for name in statement.reads - statement.writes
            if first_write.get(name, -1) > statement.index
        }


def _statement_pieces(
    everything: list[_Statement], renames: Mapping[str, str]
) -> tuple[list[int], list[tuple[frozenset[str], frozenset[str]]]]:
    """The names each simple statement of ``everything`` reads and writes, and the position of the statement it belongs to.

    A loop or a branch is taken apart (``_dependence_pieces``); any other
    statement is one piece with its own reads and writes.  A tensor that a
    loop or branch stores into by subscript (a shared-memory view,
    ``smem[i] = v``) depends on everything the statement reads, as the
    statement does: the nest check reads the statement's accesses whole, a
    per-lane store of each tensor it writes, so a later load of one follows
    the lanes of the whole statement.  Taken apart, a branch that stores a
    per-lane value into one view and a value per tile into another (the
    totals of a scan's two streams) gave the second view's load no lane, and
    the check found it repeated around the branch's per-lane store.
    """
    positions: list[int] = []
    pieces: list[tuple[frozenset[str], frozenset[str]]] = []
    for position, statement in enumerate(everything):
        if isinstance(statement.node, (ast.For, ast.While, ast.If)):
            parts = list(_dependence_pieces(statement.node, renames))
            stored = ReadWrites.from_ast(statement.node).inplace_writes
            if stored:
                parts.append(
                    (
                        statement.reads,
                        frozenset(renames.get(name, name) for name in stored),
                    )
                )
        else:
            parts = [(statement.reads, statement.writes)]
        positions.extend([position] * len(parts))
        pieces.extend(parts)
    return positions, pieces


def _propagate_lane_dependence(
    everything: list[_Statement],
    scope: LaneScope,
    renames: Mapping[str, str],
) -> list[bool]:
    """Whether each statement of ``everything`` changes with ``scope``'s lane.

    The one-loop form of ``_propagate_dataflow_lanes``, for a check that
    builds its own statement list: the dependences start at the lane's
    coordinates and are closed over simple statements
    (``_statement_pieces``), the tile masks carrying nothing.  A loop or
    branch changes when one of its statements does; a name it assigns
    changes only when that assignment does.
    """
    positions, pieces = _statement_pieces(everything, renames)
    seeds = [
        {scope.lane_var} if reads & scope.coordinates else set() for reads, _ in pieces
    ]
    closed, _ = _close_dependences(pieces, seeds, scope.masks)
    varying = [False] * len(everything)
    for position, dependences in zip(positions, closed, strict=True):
        varying[position] = varying[position] or scope.lane_var in dependences
    return varying


def _propagate_dependence(
    everything: list[_Statement], seeds: list[set[_T]], masks: frozenset[str]
) -> list[set[_T]]:
    """Close one dependence set per statement over the names they define and read.

    A statement depends on its seeds and, transitively, on the dependences of
    every statement defining a name it reads.  A tile mask (``masks``)
    carries nothing: it skips a statement in the iterations past the tile's
    end and leaves the address and value of the other iterations alone.
    """
    pieces = [(statement.reads, statement.writes) for statement in everything]
    return _close_dependences(pieces, seeds, masks)[0]


def _close_dependences(
    pieces: Sequence[tuple[frozenset[str], frozenset[str]]],
    seeds: list[set[_T]],
    masks: frozenset[str],
) -> tuple[list[set[_T]], dict[str, set[_T]]]:
    """``_propagate_dependence`` over ``pieces``, the names each one reads
    and writes (a statement, or one simple statement of a loop or branch),
    and the dependences of every name a piece writes."""
    result = [set(seed) for seed in seeds]
    name_dependences: dict[str, set[_T]] = {}
    changed = True
    while changed:
        changed = False
        name_dependences = {}
        for (_, writes), dependences in zip(pieces, result, strict=True):
            for name in writes - masks:
                name_dependences.setdefault(name, set()).update(dependences)
        for (reads, _), dependences in zip(pieces, result, strict=True):
            size = len(dependences)
            for name in reads:
                dependences |= name_dependences.get(name, set())
            changed = changed or len(dependences) != size
    return result, name_dependences


def _simple_statements(node: ast.AST) -> list[ast.AST]:
    """``node`` itself, or the simple statements of a loop's or branch's bodies.

    The name closures (thread axes, loaded values, a loop's iteration) run
    over these: a device loop already emitted defines its per-iteration
    index from the loop variable and loads its tensor in separate
    statements, and the next loop over the same block reuses the index
    name, so the loop as a whole must not carry the load's taint into it.
    """
    return [statement for statement, _guards in _guarded_statements(node)]


def _guarded_statements(node: ast.AST) -> list[tuple[ast.AST, frozenset[str]]]:
    """The simple statements of ``node`` (``_simple_statements``), each with the conjuncts of the branches around it inside ``node``."""
    return [(statement, guards) for statement, guards, _ in _nested_statements(node)]


_Compound = ast.For | ast.While | ast.If


def _nested_statements(
    node: ast.AST,
    guards: frozenset[str] = frozenset(),
    around: tuple[_Compound, ...] = (),
) -> list[tuple[ast.AST, frozenset[str], tuple[_Compound, ...]]]:
    """The simple statements of ``node``, each with the conjuncts of the branches around it and with the loops and branches themselves, outermost first.

    A branch's body runs under the conjuncts of its test (``_conjuncts``);
    its else branch and a loop's body under those around the branch or
    loop.  ``guards`` and ``around`` are those around ``node``.
    """
    if not isinstance(node, (ast.For, ast.While, ast.If)):
        return [(node, guards, around)]
    around = (*around, node)
    inside = guards | _conjuncts(node.test) if isinstance(node, ast.If) else guards
    return [
        *(s for child in node.body for s in _nested_statements(child, inside, around)),
        *(
            s
            for child in node.orelse
            for s in _nested_statements(child, guards, around)
        ),
    ]


def _dependent_names(
    everything: list[_Statement], roots: Iterable[bool], masks: frozenset[str]
) -> set[str]:
    """The names the statements flagged in ``roots`` define, transitively.

    A name defined from one of them (through the names its definition reads)
    is among them too; a tile mask carries nothing (``_propagate_dependence``).
    """
    seeds: list[set[bool]] = [{True} if root else set() for root in roots]
    names: set[str] = set()
    for statement, dependences in zip(
        everything, _propagate_dependence(everything, seeds, masks), strict=True
    ):
        if dependences:
            names |= statement.writes - masks
    return names


def _thread_axis_reads(node: ast.AST) -> set[int]:
    """The launch thread axes ``node`` reads as ``cute.arch.thread_idx()[axis]``."""
    return {
        child.slice.value
        for child in ast.walk(node)
        if isinstance(child, ast.Subscript)
        and isinstance(child.value, ast.Call)
        and ast.unparse(child.value.func) == "cute.arch.thread_idx"
        and isinstance(child.slice, ast.Constant)
        and isinstance(child.slice.value, int)
    }


def _conjuncts(test: ast.expr) -> frozenset[str]:
    """The conjuncts of ``test`` (itself, or the operands of its ``and``), unparsed."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return frozenset().union(*(_conjuncts(value) for value in test.values))
    return frozenset({ast.unparse(test)})
