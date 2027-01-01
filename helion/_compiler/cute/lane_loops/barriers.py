"""Thread barriers between the accesses of one tensor in a lane-loop nest.

The placement and the exactness checks reason about one thread's program
order.  The threads of the block run the same nest unsynchronized, and a
statement whose address ignores a tile axis that several threads share (a
``tile.begin`` row read beside a per-lane update of the same tensor) touches
an element another thread owns: the owner's store and the reader's load are
in the program's order only if a block-wide barrier separates them.
``add_thread_barriers`` runs on whichever nest is emitted, for the grid body
and for a device loop's, and puts ``cute.arch.sync_threads()`` between two
accesses of one tensor that threads differing along a shared axis could
reorder, at their nearest common statement list (or between a vectorized
loop's hoisted packet loads, its V-loop and its store flushes).  Every
statement list of the nest runs on every thread with the same trip counts
(the tile masks and the atomics' leader predicates guard single accesses,
never the structure), so every thread reaches the barrier.  In a branch or a
loop that some threads may skip (``divergent_control_flow_depth``) none is
placed, and accesses that need one are refused, but for two atomics
(``without_atomics``), for a packet of a rolled row beside any access
(``packet_body``) and for a pair that only the index of an outer dim of a tile,
or the place where a loop begins on each thread, tells apart (``outer_dims``).
A store whose
address and value ignore the shared axes needs none against a later load
or an identical store, if every thread that makes the one makes the other:
each thread's own copy of it precedes its read, and identical stores win in
any order.

That analysis reads the address mappings (``cute/address_maps.py``): two
accesses of a tensor can only meet on one thread along an axis when the
equations between their per-dimension terms, translated over the thread
coordinates, the loop variables and the uniform values by inlining the
body's definitions, force the coordinate equal (a mixed-radix argument over
the coordinates' ranges, with ``a % m`` and ``a // m`` together determining
``a``).  Reading the thread's coordinate is not owning the element:
``x[t0, t1.index + 1]`` beside ``x[t0, t1]``, ``x[n - 1 - t]`` or
``x[(t + 1) % n]`` beside ``x[t]`` name another thread's element, and so does
an address computed from a value loaded from memory (a gathered row
``x[t0, perm[t1]]`` is any thread's): such accesses count as touching every
thread's elements.  Two accesses whose
tile-program regions the memory-op codegen recorded
(``HELION_ACCESS_REGIONS_ATTR``: the slices ``out[t, :n1]`` and
``out[t, n1:]``) are apart when their intervals along some dimension do not
meet, and need no barrier.  A device loop runs its body once per iteration
on every thread with nothing between the iterations, while the program
orders all of iteration j before iteration j + 1: an access whose address
ignores the loop variable (``x[t0, 0]`` inside a loop over ``tk``) meets the
previous iteration's per-thread stores of its tensor, so every pair is
checked in that order as well and, unless a barrier of the body already
separates the two within an iteration, one closes the body.  A lane loop's
iterations are one tile statement's lanes, which the program runs together
before the next statement's: an access conflicting with a store of its
tensor across the lanes of one loop (the gather of lane i + 1 and the store
of lane i touch one element; so do the shifted read ``x[t + 1]`` of one lane
and the store ``x[t]`` of the next) cannot be ordered by any barrier and is
rejected, as the loop would have to be split; only a pair whose equal terms
force the loop's own variable equal is confined to its lane (the V-loop's
variable forced equal confines a pair to a vector lane, not to a lane of the
loop around it).  A looped reduction's lane loop and V-loop around a device
loop's body, which the nest does not hold, run such lanes too, one chunk at
a time: a pair that may meet in two lanes of one chunk is rejected the same
way (``lane_variables``).  A device loop inside a lane loop runs whole once
per lane, so its body's accesses of one tensor are paired the same way, with
the device loop's iteration free on both sides: the previous row's element
read per lane beside the row's store (``x[t0.index - 1, tk]`` and
``x[t0, tk]``), or an address every lane shares beside a per-lane one, is
rejected; two accesses confined to a lane, two that never meet (only the
literal bounds of their recorded regions count there: the loop's own tile
begins differ between the iterations the passes pair), or two stores whose
addresses ignore the lane (re-applied in program order) are not.  A
statement's own stores meet each other, across the lanes' passes as across
the device loop's iterations, when the map from the instance to the element
folds (the lane or thread and the iteration summed into one index); the
terms show the fold when they know every value in them, and a map through a
value that they do not know, such as a loaded one, counts as folding where
the program orders the loop's stores (``own_pairs``).  A packet (a vector
load hoisted above a V-loop, the flush of its stores) is every one of its
elements: its term along the vectorized dimension is the per-thread base's
plus the V-loop's variable, so the packet's later elements are compared as
much as its first.

Design note: the ownership model and its proofs
-----------------------------------------------
Every check above asks one question of two accesses to one tensor with a
write among them: can two instances of them (two threads, two lanes of one
thread, two iterations of a device loop) touch one element?  Three proofs
answer it, each failing closed, and the answer decides a barrier (between
threads), a rejection (between lanes) or a barrier closing the loop's body
(between iterations).

* Ownership, from the address mappings (``cute/address_maps.py``).  Each
  address term is translated over the thread coordinates, the lane and
  V-loop variables, the device loops' iterations (``start + step *
  iteration`` from their headers) and the uniform values (a kernel
  argument, a tile offset, a shape query) by inlining the definitions
  reaching the body; a value the translation cannot follow (a loaded
  index, a name a call defines or the body defines twice) is an unknown
  integer of its own, unless a definition around the body loads it at a
  uniform address from a kernel argument nothing in view writes (not from
  a tensor made in view: a thread's register array is the thread's own):
  every thread and lane then reads that element alike before the body
  runs (a segment's start by the block's index) and it is a uniform value
  (``AddressMaps.uniform_load``).  The equations "a term of the first
  access equals the same term of the second" are solved by a mixed-radix
  argument over the variables' ranges (the thread counts, the trip counts,
  the literal loop bounds, the conjuncts ``tid < c`` and ``index < end``
  of the branches around both accesses, the latter keeping the index one
  bounded quantity when the end is a literal and making the end a radix
  of the argument when it is a uniform value (``K * row + column`` under
  ``column < K`` is one row's, whatever ``K``), each read where its branch
  stands: one around a device loop knows nothing of the loop's own
  index, one inside it around every access of a tensor bounds that
  tensor's indices for the loop as a whole; a conjunct's names are read
  as the definitions they came from left them, so a mask the nest
  defines over an index the loop redefines bounds the outer index, not
  the loop's), and the variables the
  equations force equal say what the two instances share: a thread
  coordinate (one thread's, in program order), the lane variable (one
  lane's), the iteration (one iteration's).  A packet is every element of
  its V-loop.  Whatever is not forced equal counts as another instance's.
* Regions, from the tile program (``cute/access_regions.py``).  The
  memory-op codegen records the interval each access covers per dimension
  (``HELION_ACCESS_REGIONS_ATTR``: the slices ``out[t, :n1]`` and
  ``out[t, n1:]``); two accesses apart along some dimension never meet.
  ``_disjoint`` cancels the tile begins two statements of one body share
  (``{}``), shifts a device loop's begins by its step for a later
  iteration (``loop_shifts``), and counts literal bounds only inside a
  loop the lanes repeat whole (None), whose own begins differ between the
  iterations two passes pair.
* Order, from the accesses themselves (``_races``): two loads, two
  atomics that commute, or a store whose address and value ignore every
  shared axis before a load or another such store of the same threads need
  no ordering whatever the instances.  A metadata query of a tensor or of a
  slice of it (``t[...].shape``, ``t[...].layout``, ``t.iterator.alignment``)
  is no access at all, whatever call it feeds (``_METADATA_ATTRS``).

Known conservative cases (right programs rejected or barriered): an index
bounded by an end that is an expression (``column < ends - starts``) or
offset by a grid coordinate (a row tile ``tile_offset + tid < m`` whose
block exceeds ``m``) is not a bounded quantity, and one bounded by a
uniform value ``K`` is a radix for ``K * row + column`` alone (not for a
stride ``K - 8`` or a scaled column), so a flattened store of either
kind, or a column-major one over such a padded row tile, is rejected
under the row lanes and closes the body under row threads; a
masked load's condition (``p.load() if mask else 0``) is no branch, so a
mask bounds a store, not the load beside it; a load in a branch's test, a
while's test or a loop's header of a device loop the lanes repeat whole,
beside a store to its tensor, is rejected rather than paired across the
lanes; a packet the pass does not
recognize (a scalar ``cute.arch.load``, a load inside the V-loop, a
reduction's flush) is an access of unknown elements; regions with
symbolic bounds exempt no pair inside a repeated device loop;
``tile.end``, ``tile.count`` and tensor indices record no region; a pair
already ordered by a barrier closing an inner loop's body may get another
at the enclosing loop; a branch on a literal condition (an emitter's
``if True:`` scope) is divergent like any other, so a pair racing inside
it is rejected rather than barriered (only an ``hl.if`` whose condition
``cute/block_uniform.py`` proves the same for the whole CTA is not); the
chunks of a looped reduction tell which of two accesses meeting in two
chunks runs first only through terms affine in variables of known ranges
(``AddressMaps.apart_in_later_iterations``), so a load meeting only a
later chunk's store through other terms is rejected.
Known gaps (a program accepted whose nest is not the program): a negative
literal index, which the CuTe codegen emits as the element before the row, is
modelled as emitted (a frontend issue outside this pass); two accesses of one
element that different lanes make under masks of their own (KNOWN_GAPS.md,
cute-lane-loop-runs-masked-accesses-lane-by-lane); two iterations of a loop
that threads run a different number of times, or of a ``while`` loop that the lanes of
a thread run one after the other, and that stores to one element
(cute-store-in-a-loop-of-a-length-per-thread); a device loop that uses two names of a
tensor (cute-barrier-pass-keeps-the-addresses-of-one-name); races in a kernel that one
more barrier can hang (cute-races-where-one-more-barrier-can-hang); two atomics where
no barrier can stand (cute-two-updates-where-no-barrier-can-stand); a packet of a
rolled row and another access where none can stand
(cute-packets-of-a-row-in-a-loop-that-threads-may-leave); two accesses that an outer
dim of a tile, or the place where a loop begins on each thread, tells apart where none
can stand (cute-races-on-an-outer-dim-where-no-barrier-can-stand).
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import functools
import itertools
import logging
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from .... import exc
from ...ast_extension import expr_from_string
from ...ast_extension import statement_from_string
from ...ast_read_writes import HELION_BLOCK_UNIFORM_ATTR
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from ...ast_read_writes import HELION_UNORDERED_STORES_ATTR
from ...ast_read_writes import ReadWrites
from ...program_id import PersistentPhase
from ...program_id import selects_a_root_loop
from .._ast_pass_utils import HELION_ROW_COPY_ALIASES_ATTR
from .._ast_pass_utils import HELION_STORE_SLICE_LOOP_ATTR
from .._ast_pass_utils import _backward_slice
from .._ast_pass_utils import call_path_str
from .._ast_pass_utils import is_vloop
from ..address_maps import AddressMaps
from ..address_maps import Load
from ..address_maps import _tighter
from ..address_maps import flat_terms
from ..address_maps import iteration_symbol
from ..address_maps import loop_symbol
from ..address_maps import thread_symbol
from ..address_maps import uniform_symbol
from ..address_maps import whole_quantities
from ..persistent_branch_vec import _memory_load_calls
from ..thread_budget import MAX_THREAD_BLOCK_DIMS
from .markers import _HELION_LANE_REDUCE_MARKER
from .markers import HELION_BARRIER_ROUND_ATTR
from .markers import _find_lane_reduce_call
from .markers import _is_lane_reduce_marker_assign
from .markers import _Round
from .markers import is_outer_barrier
from .owner_guards import _lane_reduce_axis
from .owner_guards import _lane_reduce_owner_expr
from .owner_guards import _lane_reduction_owner_exprs_for_statement
from .owner_guards import _statement_provenance_before
from .statements import _BARRIER_CALL
from .statements import HELION_LATER_ROOT_ATTR
from .statements import LOGGER_NAME
from .statements import LanePlacement
from .statements import LaneScope
from .statements import _Access
from .statements import _access_addresses
from .statements import _address_terms
from .statements import _analyze
from .statements import _close_dependences
from .statements import _conjuncts
from .statements import _defining_load
from .statements import _dependent_names
from .statements import _disjoint
from .statements import _guarded_statements
from .statements import _is_device_loop
from .statements import _names_mentioned
from .statements import _nested_statements
from .statements import _packets
from .statements import _propagate_dependence
from .statements import _scope_packet
from .statements import _Shifts
from .statements import _simple_statements
from .statements import _Statement
from .statements import _structural_markers
from .statements import _tensor_mentions
from .statements import _thread_axis_reads
from .statements import _Update
from .statements import is_barrier
from .statements import runs_once_outside_lane

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    import sympy
    import torch

    from ..address_maps import Bound
    from .markers import _LaneReduceMarker

log = logging.getLogger(LOGGER_NAME)


# On a statement of a persistent lane nest that must run after a CTA barrier
# the lane reduction's expansion leaves no place for in the nest
# (``_defer_past_lane_reduces``): ``insert_deferred_barriers`` puts the barrier
# before it once the nest is expanded.
HELION_BARRIER_BEFORE_ATTR = "_helion_barrier_before"
# On such a statement that starts another pair: the barrier ahead of it does not do for the
# second statement of that one.
HELION_STARTS_A_PAIR_ATTR = "_helion_starts_a_pair"
# On a load's barrier whose tag (``HELION_RAW_BARRIER_TENSORS_ATTR``) the last round has
# taken, as it relies on it: the tag.
_TAKEN_TAG_ATTR = "_helion_taken_raw_barrier_tensors"


def _rely(block: _Block, positions: Sequence[int], *, keep_tag: bool = False) -> bool:
    """Whether a barrier at one of ``positions`` in ``block`` orders a pair.

    When every one of them is a load's read-after-write barrier, tagged with
    the tensors whose stores it orders (``HELION_RAW_BARRIER_TENSORS_ATTR``),
    the first loses its tag: it orders this pair too, so no later pass may
    treat it as ordering only those stores.  ``keep_tag`` keeps the tag for
    ``take_back_outer_barriers`` (``_TAKEN_TAG_ATTR``).
    """
    if not positions:
        return False
    if block.items is None:
        return True  # A loop's wrapper has barriers of this pass alone.
    items = cast("list[ast.AST]", block.items)
    tagged = [
        position
        for position in positions
        if position in block.existing
        and getattr(items[position], HELION_RAW_BARRIER_TENSORS_ATTR, None) is not None
    ]
    if len(tagged) == len(positions):
        barrier = items[tagged[0]]
        if keep_tag:
            tag = getattr(barrier, HELION_RAW_BARRIER_TENSORS_ATTR)
            setattr(barrier, _TAKEN_TAG_ATTR, tag)
        delattr(barrier, HELION_RAW_BARRIER_TENSORS_ATTR)
    return True


def _stayed(block: _Block, positions: Iterable[int]) -> bool:
    """Whether a barrier at one of ``positions`` in ``block`` stood there before this round
    and would stay there without it.  One of a load would not, as
    ``hoist_reload_barriers`` can take it out of a loop."""
    return any(
        position in block.existing
        and (
            block.items is None
            or not hasattr(block.items[position], _TAKEN_TAG_ATTR)
            and getattr(block.items[position], HELION_RAW_BARRIER_TENSORS_ATTR, None)
            is None
        )
        for position in positions
    )


_REGISTER_ARRAYS = (
    "cute.make_rmem_tensor",
    "cute.make_rmem_tensor_like",
    "cute.make_fragment_like",
)


def _register_arrays(
    nodes: Iterable[ast.AST], makers: Collection[str] = _REGISTER_ARRAYS
) -> set[str]:
    """The names ``nodes`` bind to thread-private register arrays.

    ``cute.make_rmem_tensor`` allocates a thread's own storage (a scan's
    carried prefix): no other thread reads or writes it, so two accesses of
    it never race.  The same holds for its forms that take the shape of another
    tensor (the operands of an MMA).
    """
    names: set[str] = set()
    for node in nodes:
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Assign)
                and len(child.targets) == 1
                and isinstance(child.targets[0], ast.Name)
                and isinstance(child.value, ast.Call)
                and call_path_str(child.value.func) in makers
            ):
                names.add(child.targets[0].id)
    return names


def _iteration_buffers(nodes: Iterable[ast.AST]) -> set[str]:
    """The names ``nodes`` bind to shared memory they also allocate
    (``cute.make_tensor`` of a ``cute.arch.alloc_smem`` pointer bound among
    them, as a rebinding's exchange buffer is): storage of one iteration of
    the loop whose body they are, which holds nothing from one iteration to
    the next."""
    pointers: set[str] = set()
    names: set[str] = set()
    for node in nodes:
        for child in ast.walk(node):
            if not (
                isinstance(child, ast.Assign)
                and len(child.targets) == 1
                and isinstance(child.targets[0], ast.Name)
                and isinstance(child.value, ast.Call)
            ):
                continue
            call = child.value
            if ast.unparse(call.func) == "cute.arch.alloc_smem":
                pointers.add(child.targets[0].id)
            elif ast.unparse(call.func) == "cute.make_tensor" and (
                call.args
                and isinstance(pointer := call.args[0], ast.Name)
                and pointer.id in pointers
            ):
                names.add(child.targets[0].id)
    return names


def _one_update(
    first: _Statement,
    second: _Statement,
    tensor: str,
    dtypes: Mapping[str, torch.dtype],
) -> tuple[_Update, _Update] | None:
    """The updates of ``tensor`` by the statements if they are one that commutes, such as two adds.

    An add to the bits of a float, through a view of integers, does not commute with
    one to the float.  ``dtypes`` has the dtypes of the tensors by name.
    """
    mine, theirs = first.updated.get(tensor), second.updated.get(tensor)
    if mine is None or theirs is None or mine.operation != theirs.operation:
        return None
    if mine.name != theirs.name and (
        mine.name not in dtypes or dtypes[mine.name] != dtypes.get(theirs.name)
    ):
        return None
    return mine, theirs


def _commute(
    first: _Statement,
    second: _Statement,
    tensor: str,
    dtypes: Mapping[str, torch.dtype],
) -> bool:
    """Whether the statements make one atomic update to ``tensor`` that commutes, and nothing reads what they return."""
    updates = _one_update(first, second, tensor, dtypes)
    return updates is not None and not any(update.returned for update in updates)


def _races(
    first: _Statement,
    second: _Statement,
    axes: AbstractSet[int],
    tensors: Iterable[str],
    *,
    first_alone: AbstractSet[int] = frozenset(),
    second_alone: AbstractSet[int] = frozenset(),
    stored_between: Callable[[], bool] = lambda: False,
    older: bool = False,
    dtypes: Mapping[str, torch.dtype],
) -> bool:
    """Whether threads differing along ``axes`` may race on a tensor of both statements.

    ``first`` is emitted before ``second``.  A thread's own accesses stay in
    program order, so the pair is safe when ``second`` is a store whose
    address and value ignore ``axes`` and ``first`` does not read the tensor
    (every thread ends with the same store), or when ``first`` is such a
    store and ``second`` reads the tensor or is such a store itself (the
    reader's own store precedes its read; identical stores win in any
    order).  Two adds whose old values nothing reads commute (``_commute``).
    Anything else can be observed in an order the program forbids: a read on
    either side of another thread's write, a per-lane write on either side of a
    uniform one, an atomic (issued by the leader thread only) beside a load, a
    tensor a call of unknown effects may touch (``_Statement.opaque``).
    ``tensors`` are the tensors
    of both statements to consider (the shared ones; a thread-private
    register array is not among them).

    Both safe cases need the thread's own second access.  ``first_alone``
    are the axes along which some threads may reach only ``first``, as in
    ``x[0] = 1; if thread < 32: x[0] = 2``, and ``second_alone`` those
    along which some may reach only ``second``.  A reader's own store is no
    help if it stores again before it reads (``stored_between``), as in
    ``x[0] = 1; x[0] = 2; y[thread] = x[0]``: another thread's one can still
    come after its two.

    By the ``older`` rules (``_Race``) a statement that holds an atomic takes part in
    what orders the threads: two of them need no order, and one of them is no plain store
    to any of its tensors.
    """
    if older and first.atomic and second.atomic:
        return False
    for tensor in tensors:
        opaque = tensor in first.opaque
        other_opaque = tensor in second.opaque
        writes = opaque or tensor in first.tensors_written
        reads = opaque or tensor in first.tensors_read
        other_writes = other_opaque or tensor in second.tensors_written
        other_reads = other_opaque or tensor in second.tensors_read
        if not (writes or other_writes) or _commute(first, second, tensor, dtypes):
            continue
        uniform_store = (
            writes
            and not reads
            and not (tensor in first.updated or opaque or (older and first.atomic))
            and not axes & (first.thread_axes | second_alone)
        )
        other_uniform_store = (
            other_writes
            and not other_reads
            and not (
                tensor in second.updated or other_opaque or (older and second.atomic)
            )
            and not axes & (second.thread_axes | first_alone)
        )
        if other_uniform_store and not reads:
            continue
        if uniform_store and not other_writes and not stored_between():
            continue
        return True
    return False


class _Race(enum.Flag):
    """The rules by which two accesses race.

    The older ones know neither the tests around an access nor the order of two atomics,
    and they leave out the packets of a rolled row.
    A kernel that one more barrier can hang gets its barriers by them alone (``waits``).
    In any other kernel theirs are placed first, and those of the newer rules on top.
    """

    NO = 0
    OLDER = enum.auto()
    NEWER = enum.auto()


@dataclasses.dataclass
class _Block:
    """One statement list of the emitted nest.

    A list of placement items, the statements of a vectorized loop's wrapper
    (its attached statements and V-loop in emission order, into which
    ``placement.barriers`` positions are applied when the loop is
    materialized), or the body of a branch or while loop among the items.
    The last is ``divergent``: its condition may vary per thread, so no
    barrier can be placed in it (nor in anything nested in it), unless the
    branch is marked uniform across the CTA (``HELION_BLOCK_UNIFORM_ATTR``).
    """

    divergent: bool
    items: list[ast.AST | LanePlacement] | None = None
    placement: LanePlacement | None = None
    # The number of children (a wrapper's: its attached statements and V-loop).
    count: int = 0
    # For the body of a branch: the conjuncts of its condition, unparsed.
    conjuncts: frozenset[str] = frozenset()
    # For the body of a branch or while loop: what a thread that runs it has
    # found true, unparsed (``_tests``).
    tests: frozenset[str] = frozenset()
    # For the statement list one iteration of a lane loop or V-loop runs: the
    # names the loop redefines per iteration, the loop's own variable among
    # them (the lane variable, or the V-loop's) and the conjuncts of the
    # predicate selecting its first iteration (``LaneScope.first_lane``).
    iteration: frozenset[str] = frozenset()
    variables: frozenset[str] = frozenset()
    first: frozenset[str] = frozenset()
    # Positions of the barriers already among the children, and the
    # (after, before) child pairs a barrier has to separate.
    existing: set[int] = dataclasses.field(default_factory=set)
    requests: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    # The requests of the older rules (``_Race``).
    older_requests: set[tuple[int, int]] = dataclasses.field(default_factory=set)

    @functools.cached_property
    def ends_in_reducing_branch(self) -> bool:
        """Whether the last child is a branch with a lane reduction in it.

        Kept, as each statement of the branch asks for it: a walk through a branch of
        1,000 statements for each of them took minutes.
        """
        last = self.items[-1] if self.items else None
        return isinstance(last, ast.If) and _find_lane_reduce_call(last) is not None

    def insert(
        self, positions: Iterable[int], older: Collection[int], asked: _Round
    ) -> None:
        """Put a barrier at each of ``positions``; those not in ``older`` are of the round ``asked``."""
        for position in sorted(positions, reverse=True):
            barrier = statement_from_string(f"{_BARRIER_CALL}()")
            if position not in older:
                setattr(barrier, HELION_BARRIER_ROUND_ATTR, asked)
            if self.placement is not None:
                self.placement.barriers[position] = barrier
            else:
                assert self.items is not None
                self.items.insert(position, barrier)


@dataclasses.dataclass
class _Leaf:
    statement: _Statement
    # The blocks from the root down and the child position in each.
    path: tuple[tuple[_Block, int], ...]
    # For an attached statement of a vectorized loop's wrapper: its scope.
    scope: LaneScope | None = None

    @functools.cached_property
    def sides(self) -> dict[tuple[int, int], int]:
        """By the branches around the leaf, each a statement list and a position in it, the side that the leaf is on."""
        return {
            (id(block), index): id(side)
            for (block, index), (side, _index) in itertools.pairwise(self.path)
            if block.items is not None and isinstance(block.items[index], ast.If)
        }


def _first_conjuncts(scope: LaneScope, iteration: frozenset[str]) -> frozenset[str]:
    """The conjuncts of the scope's first-iteration predicate reading ``iteration``."""
    if not scope.first_lane:
        return frozenset()
    test = expr_from_string(scope.first_lane)
    assert isinstance(test, ast.expr)
    return frozenset(
        conjunct
        for conjunct in _conjuncts(test)
        if _names_mentioned(expr_from_string(conjunct), {}) & iteration
    )


def _leaves(
    items: list[ast.AST | LanePlacement],
    scopes: Mapping[str, LaneScope],
    renames: Mapping[str, str],
    path: tuple[tuple[_Block, int], ...],
    blocks: list[_Block],
    leaves: list[_Leaf],
    *,
    divergent: bool,
    conjuncts: frozenset[str] = frozenset(),
    tests: frozenset[str] = frozenset(),
    iteration: frozenset[str] = frozenset(),
    variables: frozenset[str] = frozenset(),
    first: frozenset[str] = frozenset(),
) -> None:
    """Enumerate the statements of ``items`` in emission order with their paths.

    A branch or while loop among the items is not a statement of its own but
    the divergent block of its body statements (a ``hl.if`` body is emitted
    inside the lane nest without passing through it), unless the branch's
    condition is proven the same for every thread of the CTA
    (``HELION_BLOCK_UNIFORM_ATTR``): its sides then take the divergence of
    the enclosing list, and a barrier placed in one is inserted into the
    branch itself.  Inside a lane loop the sides stay in one iteration of
    it, like the loop's own list: the exactness check reads their
    lane-invariant statements (``_inexact_repeated_branch``) and the pairs
    across the lanes are paired below as anywhere in the loop.  A device
    loop, a guard or any other statement is one leaf.  A vectorized
    loop's wrapper block is the body of its lane loop, whose iteration
    changes every coordinate of the scope and whose variable is the lane
    variable; the placement's items are the body of its V-loop, whose
    iteration changes the coordinates its attached statements do not
    read (the V-loop variable, its variable), or of the plain lane loop.
    """
    block = _Block(
        divergent,
        items=items,
        count=len(items),
        conjuncts=conjuncts,
        tests=tests,
        iteration=iteration,
        variables=variables,
        first=first,
    )
    blocks.append(block)
    for index, item in enumerate(items):
        here = (*path, (block, index))
        if isinstance(item, (ast.If, ast.While)):
            uniform = _uniform_branch(item)
            branches = [
                (
                    item.body,
                    _conjuncts(item.test) if isinstance(item, ast.If) else frozenset(),
                    _tests(item, item.body),
                ),
                *(
                    [(item.orelse, frozenset(), _tests(item, item.orelse))]
                    if item.orelse
                    else []
                ),
            ]
            for branch, test, found in branches:
                _leaves(
                    cast("list[ast.AST | LanePlacement]", branch)
                    if uniform
                    else list(branch),
                    scopes,
                    renames,
                    here,
                    blocks,
                    leaves,
                    divergent=divergent or not uniform,
                    conjuncts=test,
                    tests=found,
                )
            continue
        if not isinstance(item, LanePlacement):
            if is_barrier(item):
                block.existing.add(index)
            leaves.append(_Leaf(_analyze(-1, item, renames), here))
            continue
        scope = scopes[item.lane_var]
        attached_reads: set[str] = set()
        for node in scope.attached:
            attached_reads |= _names_mentioned(node, renames)
        inner = frozenset(scope.coordinates - attached_reads) or scope.coordinates
        outer = scope.coordinates if scope.attached else frozenset()
        wrapper = _Block(
            divergent,
            placement=item,
            existing=set(item.barriers),
            count=len(scope.attached) + 1,
            iteration=outer,
            variables=frozenset({item.lane_var}) if outer else frozenset(),
            first=_first_conjuncts(scope, outer),
        )
        blocks.append(wrapper)
        for position, node in enumerate(scope.attached[: scope.vloop_index]):
            leaves.append(
                _Leaf(_analyze(-1, node, renames), (*here, (wrapper, position)), scope)
            )
        _leaves(
            item.items,
            scopes,
            renames,
            (*here, (wrapper, scope.vloop_index)),
            blocks,
            leaves,
            divergent=divergent,
            iteration=inner,
            variables=frozenset(name for name in inner if name in scope.counts),
            first=_first_conjuncts(scope, inner),
        )
        for position, node in enumerate(
            scope.attached[scope.vloop_index :], start=scope.vloop_index + 1
        ):
            leaves.append(
                _Leaf(_analyze(-1, node, renames), (*here, (wrapper, position)), scope)
            )


def _tests(item: ast.AST, body: list[ast.stmt]) -> frozenset[str]:
    """What a thread that runs ``body``, a side of the branch or loop ``item``, has found true, unparsed.

    For a loop that is what gives its iterations, of which there may be none.
    """
    if isinstance(item, ast.If):
        if body is item.body:
            return _conjuncts(item.test)
        return frozenset({f"not ({ast.unparse(item.test)})"})
    assert isinstance(item, (ast.For, ast.While))
    assert body is item.body, "a loop with an else branch"
    if isinstance(item, ast.While):
        return frozenset({ast.unparse(item.test)})
    return frozenset({ast.unparse(item.iter)})


def _tested(
    node: ast.AST, found: frozenset[str] = frozenset()
) -> Iterator[tuple[ast.AST, frozenset[str]]]:
    """The tests, loop headers and simple statements of ``node``, each with what a thread that runs it has found true inside ``node`` (``_tests``)."""
    if not isinstance(node, (ast.If, ast.While, ast.For)):
        yield node, found
        return
    yield node.iter if isinstance(node, ast.For) else node.test, found
    for body in (node.body, node.orelse):
        for child in body:
            yield from _tested(child, found | _tests(node, body))


def _tested_accesses(node: ast.AST) -> Iterator[tuple[ast.AST, frozenset[str]]]:
    """``_tested`` with the parts of a masked load apart: ``pointer.load() if mask else 0`` loads under its mask."""
    for part, found in _tested(node):
        masked = [choice for choice in ast.walk(part) if isinstance(choice, ast.IfExp)]
        if len(masked) != 1:
            yield part, found
            continue
        (choice,) = masked
        yield choice.test, found
        yield choice.body, found | _conjuncts(choice.test)
        yield choice.orelse, found
        if isinstance(part, ast.Assign) and part.value is choice:
            for target in part.targets:
                yield target, found
        else:
            yield part, found


def _uniform_branch(item: object) -> bool:
    """Whether ``item`` is a branch every thread of the CTA takes alike."""
    return isinstance(item, ast.If) and getattr(item, HELION_BLOCK_UNIFORM_ATTR, False)


def _split_statement(leaf: _Leaf) -> ast.AST:
    """What the reduction split takes for one statement: ``leaf``, or the branch that holds it.

    The split looks into a branch that ends the lane loop with a reduction in it: it
    moves the loop into each side of ``if flag: total = x[r, c].sum(-1)``
    (``sink_lane_loops_into_uniform_branches``), or refuses the nest.
    """
    for block, index in leaf.path:
        if block.items is not None:
            item = block.items[index]
            if isinstance(item, ast.AST) and not (
                index == len(block.items) - 1 and block.ends_in_reducing_branch
            ):
                return item
    return leaf.statement.node


def _lane_reductions(leaf: _Leaf) -> list[_LaneReduceMarker]:
    """The placeholders of lane reductions in ``leaf``."""
    markers = map(
        _is_lane_reduce_marker_assign, _simple_statements(leaf.statement.node)
    )
    return [marker for marker in markers if marker is not None]


def _rebuilt_loop(leaf: _Leaf, marker: _LaneReduceMarker) -> list[_Block]:
    """The statement lists from the lane loop that the reduction split rebuilds for ``marker`` down to ``leaf``, which holds it.

    Empty if there is no such loop in the nest: a device loop can have it inside.
    """
    loops = [
        (block.placement.lane_var, position)
        for position, (block, _index) in enumerate(leaf.path)
        if block.placement is not None
    ]
    if not loops or _lane_reduces_confined(leaf.statement.node):
        return []
    owners = [loop for loop in loops if loop[0] == marker.owner_lane]
    _lane, position = (owners or loops)[-1]
    return [block for block, _index in leaf.path[position:]]


def _leaders(
    leaves: Sequence[_Leaf],
    definitions: Sequence[ast.AST],
    rename_groups: Mapping[str, str],
) -> dict[int, set[tuple[str, int | None]]]:
    """Per statement (by ``id``), the predicates that the reduction split guards its stores with, each with the axis along which it tells threads apart, None if that is not known.

    The split gives every thread the result of a reduction, and lets the leader
    of the reduced threads alone store what depends on it, unless each thread has
    an element or a test of its own.  It does so in the lane loop of the
    reduction (``_lane_reduction_owner_exprs_for_statement``).  For a device loop
    with such a lane loop of its own, some of its stores may be the leader's.
    """
    from .split import _forward_live_names

    whole = {id(leaf): _split_statement(leaf) for leaf in leaves}
    axes_before, definitions_before = _statement_provenance_before(
        [*definitions, *{id(node): node for node in whole.values()}.values()],
        {},
        {},
        rename_groups,
    )

    def beside(leaf: _Leaf, marker: _LaneReduceMarker) -> list[_Leaf]:
        """The leaves in the lane loop of ``marker``, which is in ``leaf``."""
        if _lane_reduces_confined(leaf.statement.node):
            return [leaf]
        loop = _rebuilt_loop(leaf, marker)
        return [
            other
            for other in leaves
            if not loop or any(block is loop[0] for block, _index in other.path)
        ]

    led: dict[int, set[tuple[str, int | None]]] = collections.defaultdict(set)
    for leaf in leaves:
        for marker in _lane_reductions(leaf):
            leader = _lane_reduce_owner_expr(marker)
            members = beside(leaf, marker)
            names = _forward_live_names(
                [whole[id(member)] for member in members], {marker.result_var}
            )
            for member in members:
                if not member.statement.tensors_written:
                    continue
                node = whole[id(member)]
                try:
                    guards = _lane_reduction_owner_exprs_for_statement(
                        node,
                        [(0, marker)],
                        [(marker, names)],
                        axes_before[id(node)],
                        definitions_before[id(node)],
                    )
                except exc.BackendUnsupported:
                    # The split refuses the store as it stands here.
                    reads = names & set(ReadWrites.from_ast(node).reads)
                    guards = [leader] if leader is not None and reads else []
                for guard in guards:
                    axes = _thread_axis_reads(expr_from_string(guard))
                    axis = _lane_reduce_axis(marker) if guard == leader else min(axes)
                    led[id(member.statement)].add((guard, axis))
    return led


def _rebuilt_loops_of(leaf: _Leaf) -> bool:
    """Whether the reduction split rebuilds a lane loop around ``leaf`` for a reduction in it."""
    return any(_rebuilt_loop(leaf, marker) for marker in _lane_reductions(leaf))


def _reduced_loads(
    leaves: Sequence[_Leaf],
    leaf: _Leaf,
    marker: _LaneReduceMarker,
    loop: Sequence[_Block],
    rename_groups: Mapping[str, str],
) -> set[int]:
    """The leaves (by ``id``) that ``marker``, a reduction of ``leaf`` over the lanes of ``loop``, takes its input from, and all of whose accesses are loads that the split looks at.

    What a gather reads by subscript is none: ``picked = x[row, column]``.  Nor does
    the other side of a branch give the reduction its input: ``if flag: v = near + 1``
    with ``else: total = v.sum(-1)``.
    """
    before = [
        other
        for other in leaves[: next(i for i, one in enumerate(leaves) if one is leaf)]
        if any(block is loop[0] for block, _index in other.path)
        and not _on_two_sides(other, leaf)
    ]
    nodes = {id(node): node for node in map(_split_statement, before)}
    body = [*nodes.values()]
    indices, _written = _backward_slice(body, {marker.input_name}, rename_groups)
    needed = {id(body[index]) for index in indices}
    return {
        id(other)
        for other in before
        if id(_split_statement(other)) in needed
        and not other.statement.tensors_written
        and sum(_tensor_mentions(other.statement.node).values())
        == len(_memory_load_calls(other.statement.node))
    }


def _exclusive_sides(first: _Leaf, second: _Leaf) -> bool:
    """Whether the leaves sit on the two (non-divergent) sides of a uniform branch.

    The whole CTA takes one side of such a branch, so the two never run in
    one pass of the statements around it.
    """
    parent: tuple[_Block, int] | None = None
    for (block, index), (other, other_index) in zip(
        first.path, second.path, strict=False
    ):
        if block is not other:
            assert parent is not None
            items = parent[0].items
            return (
                not block.divergent
                and items is not None
                and _uniform_branch(items[parent[1]])
            )
        if index != other_index:
            return False
        parent = (block, index)
    return False


def _on_two_sides(first: _Leaf, second: _Leaf) -> bool:
    """Whether the leaves are on the two sides of a branch."""
    return any(
        second.sides.get(branch, side) != side for branch, side in first.sides.items()
    )


def _lane_by_lane(
    first: _Leaf,
    second: _Leaf,
    per_lane: AbstractSet[int],
    ahead: Iterable[tuple[AbstractSet[int], AbstractSet[int]]],
) -> bool:
    """Whether the reduction split runs the two leaves of a lane loop for one lane before it goes to the next one.

    ``per_lane`` are the leaves (by ``id``) that it runs once per lane.  ``ahead`` has,
    for each reduction over the lanes, the sides of branches that it is on and the
    loads that it needs, which run in all lanes first.  For a reduction on one side of
    a branch the split moves the lane loop into both, and nothing runs ahead on the
    other one: ``near = y[r, 63 - c]`` with ``if flag: total = near.sum(-1)`` and
    ``else: y[r, c] = near``.
    """
    pair = {id(first), id(second)}
    if not pair <= per_lane or _exclusive_sides(first, second):
        return False
    sides = {*first.sides.values(), *second.sides.values()}
    return not any(pair & loads and on <= sides for on, loads in ahead)


def _common_block(first: _Leaf, second: _Leaf) -> tuple[_Block, int, int]:
    """The nearest statement list holding both leaves and their child positions in it.

    Leaves in the two branches of one ``if`` share their path down to the
    branch statement and part in blocks that are not one list: they are
    reported at the branch statement with equal positions, which no barrier
    can separate (threads taking different branches race unordered).
    """
    parent: tuple[_Block, int] | None = None
    for (block, index), (other, other_index) in zip(
        first.path, second.path, strict=False
    ):
        if block is not other:
            assert parent is not None
            return parent[0], parent[1], parent[1]
        if index != other_index:
            return block, index, other_index
        parent = (block, index)
    raise AssertionError("two leaves share a path")


def _below(
    path: tuple[tuple[_Block, int], ...], level: _Block
) -> tuple[tuple[_Block, int], ...]:
    """The part of ``path`` from ``level`` down."""
    return path[
        next(index for index, (block, _) in enumerate(path) if block is level) :
    ]


def loop_starts(nodes: Iterable[ast.AST]) -> list[ast.AST]:
    """An assignment ``variable = start`` for each loop in ``nodes`` that begins at no literal, as for ``hl.grid(c.index, c.index + 2)``::

    for tile_offset_2 in range(cutlass.Int32(indices_1), cutlass.Int32(v_0)):
    """
    return [
        statement_from_string(f"{loop.target.id} = {ast.unparse(loop.iter.args[0])}")
        for node in nodes
        for loop in ast.walk(node)
        if isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and isinstance(loop.iter, ast.Call)
        and len(loop.iter.args) > 1
        and any(isinstance(sub, ast.Name) for sub in _operands(loop.iter.args[0]))
    ]


def _operands(node: ast.AST) -> list[ast.AST]:
    """What ``node`` computes with: its nodes, but for the functions of its calls."""
    found: list[ast.AST] = []
    pending = [node]
    while pending:
        node = pending.pop()
        found.append(node)
        pending += (
            node.args if isinstance(node, ast.Call) else ast.iter_child_nodes(node)
        )
        if isinstance(node, ast.Call) and not isinstance(
            node.func, (ast.Name, ast.Attribute)
        ):
            pending.append(node.func)
    return found


def add_thread_barriers(
    items: list[ast.AST | LanePlacement],
    scopes: Sequence[LaneScope],
    *,
    rename_groups: Mapping[str, str],
    axis_sizes: Mapping[int, int | None],
    definitions: Iterable[ast.AST],
    masks: frozenset[str],
    allow_barriers: bool = True,
    loop_variables: frozenset[str] = frozenset(),
    loop_body: list[ast.AST | LanePlacement] | None = None,
    loop_shifts: _Shifts | None = None,
    constants: Mapping[str, int] | None = None,
    loop_headers: Sequence[ast.For] = (),
    lane_variables: frozenset[str] = frozenset(),
    packets_before: Sequence[ast.AST] = (),
    packets_after: Sequence[ast.AST] = (),
    packet_calls: Mapping[int, tuple[str, str]] | None = None,
    packet_body: list[ast.stmt] | None = None,
    scalar_loads: Collection[int] = (),
    chunk_shifts: _Shifts | None = None,
    carries: Sequence[ast.AST] = (),
    waits: bool = False,
    tensor_dtypes: Mapping[str, torch.dtype] | None = None,
    grid: Mapping[int, int] | None = None,
    later_root: int | None = None,
    outer_dims: bool = False,
    tile_masks: Collection[str] = (),
    masks_beside_dims: Collection[str] = (),
) -> None:
    """Separate with block-wide barriers the tensor accesses threads could race on.

    ``items`` is the nest about to be emitted (placement items and
    ``LanePlacement`` loops, or the body statements themselves when no lane
    loop is live); ``scopes`` describes the live loops with their attached
    statements and trip counts; ``axis_sizes`` gives the launch thread count
    along each thread axis the body may address, None if only the launch knows
    it (the older rules take it for one thread, the newer ones for the most that
    the axis can have); ``grid`` the launch's CTA count along each axis
    where it is known; ``definitions`` are the
    per-thread index and mask definitions around the body (the lane setup,
    the thread axes without a lane loop, the vec wrappers' lane bases, the
    statements the per-thread loops among ``loop_headers`` run before the
    body) and ``masks`` the tile masks among them; ``constants`` the values
    of the block-size constants the loop bounds inside the body name;
    ``loop_headers`` the ``for`` statements of the device loop whose body
    the nest is and of the per-thread loops between it and the nest that
    the nest does not hold (a looped reduction's lane loop and V-loop,
    whose targets are ``lane_variables``), whose bounds model their
    variables across iterations, and of the loops around them (the
    enclosing device loops and lane loops: their variables are one value
    each throughout the body, within the bounds of their headers,
    ``AddressMaps``). ``scalar_loads`` gives the call ids of hinted loads
    known to access one element in a scalar register tile.
    Two statements accessing one tensor, at least one
    writing it, whose threads may differ along an axis shared by several
    threads (the address mappings of the two accesses do not force the
    coordinate equal, ``AddressMaps.same_thread``, the indices the tile
    masks around each access bound counting as bounded,
    ``AddressMaps.bounds``: a uniform address, a gathered one, a
    neighbour's or a permuted element) get a barrier between them at their
    nearest common statement list unless ``_races`` proves the order
    immaterial or the recorded regions of their accesses are apart
    (``_disjoint``); a barrier
    already there counts, and a load's read-after-write barrier counted on
    loses its tag (``HELION_RAW_BARRIER_TENSORS_ATTR``), since it then
    orders more than its load's stores.  Modifies ``items`` in
    place: barrier statements
    are inserted among placement items, and positions among a vectorized
    loop's wrapper statements are recorded on its ``LanePlacement.barriers``.
    A pair whose barrier would sit in control flow a thread may skip, where
    a block-wide barrier deadlocks (the body of a branch or while loop among
    the items, or the whole nest without ``allow_barriers``), is rejected
    with ``BackendUnsupported`` instead, but for two atomics, which the
    threads make in any order (``without_atomics``), and for the packets beside
    ``packet_body``'s V-loop; a branch marked uniform across the
    CTA is no such control flow, and a pair on its two sides never meets.
    So is any pair needing a barrier in a body holding a ``_helion_*``
    placeholder (``_compiler_markers``) whose expansion may move the body's
    statements: every placeholder but a dropout's ``_helion_uniform_gt``,
    replaced where it stands, and a ``_helion_lane_reduce`` that a lane loop
    inside a device loop of the nest owns, whose split rewrites that lane
    loop alone (``_lane_reduces_confined``).  A persistent nest's own lane
    reductions are the one exception that moves statements: a pair the
    split keeps in order defers its barrier past them
    (``_defer_past_lane_reduces``), and ``insert_deferred_barriers`` places
    it once the nest is expanded.

    Every loop of the nest runs its body once per iteration on every thread
    with nothing between the iterations.  The device loop whose body the
    nest is (``loop_variables`` names what it redefines per iteration: its
    ``for`` targets and those of the per-thread loops between it and the
    nest, whose iterations count as its own, run in program order inside
    each of its iterations; ``loop_body`` is the statement list one
    iteration runs: ``items``, or the innermost loop's) runs its iterations
    one after the other in the program: two statements of its body, in
    either emission order and a statement with itself included on a tensor
    it both reads and writes (a device loop nested in the body holds a
    uniform read and a per-thread store of its own; its unknown effects,
    the tensors inside calls the pass cannot see through, are not ordered
    against its own next instance) or only stores to through a map that
    folds between the iterations (the thread and the iteration sum into one
    index, or the map reads a value that the terms do not know, in a loop
    that orders its stores: ``own_pairs``), racing as one iteration's and a
    later one's, need a barrier after the first within its iteration or
    before the second within its own; when none of the placed ones does,
    one is added at the end of the body (or right after the first
    statement, when that sits among a vectorized loop's wrapper statements
    past the body).  Only the recorded regions of the accesses exempt such
    a pair, when they cannot meet in any later iteration (``loop_shifts``
    maps the loop's begin symbols to their step, or to None when the next
    iteration's begins are unrelated, as when per-thread loops make the
    next iteration another lane of the same tile: ``_disjoint``), or the
    address mappings, when they force the thread equal with the loop's
    variables taken as differing between the two iterations; a uniform
    access whose address moves with the iteration may still meet the
    previous iteration's per-thread stores.  The per-thread loops'
    iterations are lanes of the tile statements, though: a pair that may
    meet in two of them within one iteration of the device loop (their
    equal terms do not force every variable of ``lane_variables`` equal),
    one side writing, is rejected with ``BackendUnsupported``, since no
    barrier orders a thread's own lanes (a statement meets itself there on
    a tensor it both reads and writes; two stores whose addresses ignore
    the lanes are not paired).  Their packets are accesses of every element
    of a lane's vector, paired by that rule too: those they load before the
    body (``packets_before``) and flush after it (``packets_after``), with
    ``packet_calls`` giving each packet call's V-loop variable and
    per-thread base (``_packets``).  With ``chunk_shifts`` (the step of each
    tile begin per chunk) the device loop walks the chunks of a looped
    reduction, whose tile statements the program runs over every chunk
    before the next one (a load of every element before a store of any): a
    pair that may meet in two chunks (its regions are not apart and its
    equal terms do not force the chunk equal), one side writing, is
    rejected with ``BackendUnsupported`` too, unless the loop runs one
    chunk (a cluster split's slice) or the program's earlier statement,
    run in a later chunk, never reaches an element the later one reached
    in an earlier chunk (``AddressMaps.apart_in_later_iterations``: a load
    of ``out[t, 64:]`` beside a store of ``out[t, :n]``).  A barrier orders
    threads, not chunks, whatever the addresses: ``out[t, 64:] = out[t,
    :n] + 1`` stores in one chunk what the next one loads.
    A lane
    loop's or V-loop's iterations are one tile statement's lanes, run
    together before the next statement's, on one thread whatever the thread
    count along its axis: such a pair, when one side writes and a gathered
    address is involved or both addresses vary with the lane without their
    equal terms forcing the loop's own variable equal, is rejected with
    ``BackendUnsupported`` instead; so is a device loop among the items,
    which each lane runs whole, whose body accesses one tensor twice (one
    statement's own load and store included, and its stores alone as
    between iterations) with a write, unless the pair is confined
    to a lane by its terms, never meets (regions count by their literal
    bounds only there), is two stores whose addresses ignore the lane, or
    is one statement's stores confined to an iteration.  A packet (a vector
    load, a store flush) is
    every one of its elements, one per iteration of its wrapper's V-loop
    (``_packets``, or the scope of the wrapper it is attached to); a packet
    outside any wrapper the pass recognizes is an access of unknown
    elements, which forces nothing.  A statement guarded by a loop's
    first-iteration predicate (a pinned atomic) has no instance in the next
    iteration and, separated by a barrier from a later one, is ordered
    before all of its lanes.

    ``packet_body`` is the statement list that holds the packets beside the V-loop.
    Threads that run one row together get a barrier in it, by the newer rules alone,
    unless none can stand there.

    With ``waits`` one more barrier can hang the kernel
    (``loop_lengths.another_barrier_can_hang``), as where threads wait for one another
    in a ``while`` loop, as for a lock.  There they may order their accesses themselves,
    and only the older rules ask for barriers (``_Race``).  So two atomics get none, nor
    do two stores or a load behind them for the threads or lanes that make only one of
    the two.

    ``later_root``: a run without it has given the nest its barriers for fewer axes, and
    these stay where they are (``_Round.LATER``).  This one adds those for the axes that a
    later loop claims, in the root loop at this place in the kernel.

    ``outer_dims``: runs without the index of an outer dim of a tile among the
    ``definitions`` have given the nest its barriers, which stay, too (``_Round.OUTER``).
    They take the variable of a loop for one value on all threads, and this one knows that
    it depends on where the loop begins.
    The kernel compiles without this one, so it refuses nothing: it leaves out a pair that
    no barrier can order.  And it leaves the nest as the earlier rounds have it where a
    barrier would show what a thread without an element stores (``stored_past_the_end``,
    ``tile_masks`` are the masks of all tiles).
    ``masks_beside_dims`` are those that a store or load has for the elements that decide on
    it (``loop_lengths.elements_beside_dims``).  Where such a mask needs a barrier that this
    run leaves out, it raises ``MasksBesideDimsRefused``.
    """
    asked = _Round.NEWER if later_root is None else _Round.LATER
    if outer_dims:
        asked = _Round.OUTER
    unsized = {axis for axis, size in axis_sizes.items() if size is None}
    # With ``waits`` as the older rules take it, so that no nest is refused for it either.
    sizes = {
        axis: size or (1 if waits else MAX_THREAD_BLOCK_DIMS[axis])
        for axis, size in axis_sizes.items()
    }
    shared = {axis for axis, size in sizes.items() if size > 1}
    dtypes = tensor_dtypes or {}
    definitions = list(definitions)
    if not items:
        return
    by_lane = {scope.lane_var: scope for scope in scopes}
    blocks: list[_Block] = []
    leaves: list[_Leaf] = []
    _leaves(
        items, by_lane, rename_groups, (), blocks, leaves, divergent=not allow_barriers
    )
    # A later pass rewrites a body holding a placeholder (a reduction's
    # ``_helion_lane_reduce``, a collective matmul's
    # ``_helion_pending_collective_mma``), moving its statements between the
    # passes it builds and refusing a barrier among the ones it stages: the
    # accesses are checked as for any body, but a barrier they need rejects
    # it, unless every placeholder of the nest moves none of its statements,
    # or the placeholders are the nest's own lane reductions and every such
    # barrier defers past them (``_defer_past_lane_reduces``; see below).
    placeholders = _structural_markers([leaf.statement.node for leaf in leaves])
    statements = [leaf.statement for leaf in leaves]
    # The closures run over simple statements: a compound leaf (a device
    # loop) is represented by the statements of its body and takes their
    # thread axes together.
    seen: set[int] = set()
    everything: list[_Statement] = []
    parts: list[tuple[_Statement, list[_Statement]]] = []
    for statement in statements:
        pieces = _simple_statements(statement.node)
        if pieces == [statement.node]:
            analyzed = [statement]
        else:
            analyzed = [_analyze(-1, piece, rename_groups) for piece in pieces]
            parts.append((statement, analyzed))
        for piece_statement in analyzed:
            if id(piece_statement.node) not in seen:
                seen.add(id(piece_statement.node))
                everything.append(piece_statement)
    for node in definitions:
        for piece in _simple_statements(node):
            if id(piece) not in seen:
                seen.add(id(piece))
                everything.append(_analyze(-1, piece, rename_groups))
    # What the loops around the body carry depends on what the output does.
    carry_links = [_analyze(-1, node, rename_groups) for node in carries]
    everything.extend(carry_links)
    carried_values = frozenset().union(*(link.writes for link in carry_links))
    # (Two loops can have one variable: these links are no second assignment of it.)
    assignments = [*everything]
    if outer_dims:
        everything.extend(
            _analyze(-1, link, rename_groups)
            for link in loop_starts(
                (*loop_headers, *definitions, *(leaf.statement.node for leaf in leaves))
            )
        )
    # A thread takes and releases a lock in one lane after the other, so where a
    # ``while`` loop may take one, two statements that hold atomics may run in the order
    # of the lanes.
    lanes_take_turns = waits and any(
        isinstance(node, ast.While)
        for root in (
            *definitions,
            *(item for block in blocks for item in block.items or ()),
        )
        if isinstance(root, ast.AST)
        for node in ast.walk(root)
    )

    def canonical(name: str) -> str:
        return rename_groups.get(name, name)

    # The tensors that anything in view writes or may write (a call of unknown
    # effects, an atomic).
    written_tensors = frozenset().union(
        *(
            statement.tensors_written
            | statement.opaque
            | (statement.tensors if statement.atomic else frozenset())
            for statement in everything
        )
    )
    counted = collections.Counter(name for part in assignments for name in part.writes)
    reassigned = {name for name, count in counted.items() if count > 1}
    reassigned |= carried_values

    def names_of(test: str) -> AbstractSet[str]:
        return _names_mentioned(expr_from_string(test), rename_groups)

    def open_tests(
        mine: Sequence[frozenset[str]],
        theirs: Sequence[frozenset[str]],
        differing: AbstractSet[str],
    ) -> set[str]:
        """The tests around the places ``theirs`` that one who runs one of ``mine`` may not pass.

        It passes a test that it has found true around its own place, too, unless
        the test has another value there: one that reads a name in ``differing`` or
        an element that the nest writes.
        """
        known = frozenset.intersection(*mine) if mine else frozenset()
        return {
            test
            for test in frozenset().union(*theirs)
            if test not in known
            or names_of(test) & differing
            or set(map(canonical, _tensor_mentions(expr_from_string(test))))
            & written_tensors
        }

    # What a thread has found true around each statement.
    found_around = {
        id(piece): found.union(*(block.tests for block, _index in path))
        for node, path in [
            *((leaf.statement.node, leaf.path) for leaf in leaves),
            *((node, ()) for node in definitions),
        ]
        for piece, found in _tested(node)
    }
    # ``m = False; if thread < 32: m = True``: which of its values a name has is up
    # to the tests that not all of its assignments are under.
    assigned_under: dict[str, list[frozenset[str]]] = collections.defaultdict(list)
    for part in everything:
        for name in part.writes & reassigned:
            assigned_under[name].append(found_around.get(id(part.node), frozenset()))
    deciding = [
        set[str]().union(
            *(
                open_tests(assigned_under[name], assigned_under[name], reassigned)
                for name in part.writes & reassigned
            )
        )
        for part in everything
    ]
    # Each statement with the names of the tests that decide its value among its reads,
    # and the thread axes that it and they read.
    guided = [
        dataclasses.replace(part, reads=part.reads.union(*map(names_of, tests)))
        for part, tests in zip(everything, deciding, strict=True)
    ]
    axis_reads = [
        _thread_axis_reads(part.node).union(
            *(_thread_axis_reads(expr_from_string(test)) for test in tests)
        )
        for part, tests in zip(everything, deciding, strict=True)
    ]
    # The threads that read one slot of a buffer in shared memory get one value, also
    # where a single one has written it::
    #
    #     if cute.arch.thread_idx()[0] == 0:
    #         _atomic_prev_smem[cutlass.Int32(0)] = _atomic_prev
    #     cute.arch.sync_threads()
    #     _atomic_prev_0 = _atomic_prev_smem[cutlass.Int32(0)]
    #
    # So that value has the axes of its slot.  From lane to lane and from iteration to
    # iteration it can still change.
    buffers = {
        name
        for part in everything
        if any(
            isinstance(call, ast.Call)
            and call_path_str(call.func) == "cute.arch.alloc_smem"
            for call in ast.walk(part.node)
        )
        for name in part.writes
    }

    beside_buffers = [
        dataclasses.replace(part, reads=part.reads - buffers) for part in guided
    ]

    def thread_axes_of(
        read: list[_Statement], own: list[set[int]]
    ) -> tuple[dict[int, set[int]], dict[str, set[int]]]:
        """Per statement (by ``id``) and per name the thread axes that its values vary along, if ``everything`` reads what ``read`` does and the axes ``own``."""
        found, of_names = _close_dependences(
            [(part.reads, part.writes) for part in read], own, masks
        )
        axes = {id(part): along for part, along in zip(everything, found, strict=True)}
        for statement, analyzed in parts:
            axes[id(statement)] = set().union(*(axes[id(piece)] for piece in analyzed))
        return axes, of_names

    # The packets of a rolled row, which stand around the V-loop of ``items``.
    packets = {
        id(node): _analyze(-1, node, rename_groups)
        for node in (*packets_before, *packets_after)
    }
    # The older rules know neither the tests nor the buffers (``_Race``).
    own_axis_reads = [_thread_axis_reads(part.node) for part in everything]
    older_axes, _ = thread_axes_of(everything, own_axis_reads)
    older_view = {
        id(statement): dataclasses.replace(
            statement, thread_axes=older_axes.get(id(statement), set())
        )
        for statement in statements
    }
    newer_axes, axes_of_names = thread_axes_of(beside_buffers, axis_reads)
    for statement in [*everything, *statements]:
        statement.thread_axes = newer_axes.get(id(statement), set())
    for packet in packets.values():
        packet.thread_axes = _thread_axis_reads(packet.node).union(
            *(axes_of_names.get(name, set()) for name in packet.reads - masks)
        )
    # The split combines a reduction over its threads and gives every one of
    # them the result (``_reduced_thread_axes``): two stores of one tensor
    # whose addresses and values do not vary along the axes their threads
    # differ on write the same sequence on each thread, ending with the
    # program's value whatever the threads' order.
    reduced_axes = older_reduced_axes = None
    if _HELION_LANE_REDUCE_MARKER in placeholders:
        reduced_axes = _reduced_thread_axes(
            statements, parts, everything, beside_buffers, axis_reads
        )
        older_reduced_axes = _reduced_thread_axes(
            statements, parts, everything, everything, own_axis_reads
        )
        # (No packet holds a reduction.)
        reduced_axes |= {id(packet): packet.thread_axes for packet in packets.values()}
    whole_nodes = [statement.node for statement in everything]
    private = set(map(canonical, _register_arrays(whole_nodes)))
    # The older rules (``_Race``) know the first of the makers only.
    older_private = set(
        map(canonical, _register_arrays(whole_nodes, _REGISTER_ARRAYS[:1]))
    )
    # A value loaded from memory (by a load, an atomic, or a call handed a
    # tensor) may be any thread's index: an address term reading it, or a
    # name defined from it, is not the thread's own element (nor confined to
    # a loop iteration).  A shape query or a thread coordinate is no load.
    # The address maps translate a name defined from a loaded value through
    # its definition, down to the loaded names themselves (unknown integers
    # of their own): the part of a term computed from the thread's
    # coordinate is still the thread's.
    roots = [
        bool(statement.tensors_read) or statement.atomic for statement in everything
    ]
    loaded = _dependent_names(everything, roots, masks)
    loaded_names = {
        name
        for statement, root in zip(everything, roots, strict=True)
        if root
        for name in statement.writes - masks
    }
    # The loads among the definitions by the name each defines, and the
    # tensors anything in view writes or may (a call of unknown effects, an
    # atomic): a load of any other kernel argument at a uniform address is
    # one value on every thread and lane (``AddressMaps.uniform_load``).
    loads: dict[str, Load] = {}
    for node in definitions:
        for piece in _simple_statements(node):
            defining = _defining_load(piece, rename_groups)
            if defining is not None:
                loads[defining[0]] = defining[1]
    # The accesses of each statement and packet map (``_access_addresses``),
    # which the guards, the outside accesses, the terms and the packets ask
    # for again: nothing changes the statements until the barriers go in at
    # the end.  An entry holds its node and its packet map, so their ids
    # stay theirs.
    addresses: dict[
        tuple[int, int],
        tuple[ast.AST, Mapping[int, tuple[str, str]], dict[str, list[_Access]]],
    ] = {}

    def access_addresses(
        node: ast.AST, packets: Mapping[int, tuple[str, str]] | None = None
    ) -> dict[str, list[_Access]]:
        packets = packets or {}
        key = (id(node), id(packets) if packets else 0)
        if key not in addresses:
            addresses[key] = (
                node,
                packets,
                _access_addresses(node, packets, scalar_loads=scalar_loads),
            )
        return addresses[key][2]

    # Per statement and tensor, the names read by each term of each address,
    # and the terms themselves over the thread coordinates, the loop
    # variables and the uniform values (``AddressMaps``).
    maps = AddressMaps(
        axis_sizes=sizes,
        loop_counts={
            name: count for scope in scopes for name, count in scope.counts.items()
        },
        leaves=[leaf.statement.node for leaf in leaves],
        # The flushes after the body read its definitions and define nothing.
        definitions=[*definitions, *packets_after],
        renames=rename_groups,
        loaded=loaded_names,
        constants=constants or {},
        outer_loops=loop_headers,
        starts_differ=outer_dims,
        loads=loads,
        carried=carried_values,
        written=written_tensors,
        grid=grid,
    )

    def modelled(
        node: ast.AST,
        owner: ast.AST,
        packets: Mapping[int, tuple[str, str]],
        scope: LaneScope | None,
        bounded: Mapping[str, frozenset[sympy.Expr]] | frozenset[sympy.Expr],
    ) -> dict[str, list[list[sympy.Expr | None]] | None]:
        """Per tensor of ``node``, the terms of each access over the coordinates; None for a tensor with an access of unknown elements.

        ``owner`` is the leaf whose definitions the terms read (``node`` or
        the compound statement holding it), ``packets`` the wrappers'
        packets in view, ``scope`` the vectorized loop whose wrapper
        ``node`` is a statement of, if any: a packet of theirs covers one
        element per iteration of the V-loop along the dimension the
        per-thread base indexes (``AddressMaps.packet``); ``bounded`` the
        indices the branches around ``node`` bound, kept whole in the terms
        (``AddressMaps.bounds``), for every tensor or per tensor (the
        branches inside a compound statement around every access of a
        tensor, ``inner_guards``).
        """

        def terms_of(tensor: str, access: _Access) -> list[sympy.Expr | None] | None:
            terms = flat_terms(_address_terms(access.address, tensor))
            quantities = (
                bounded
                if isinstance(bounded, frozenset)
                else bounded.get(canonical(tensor), frozenset())
            )
            values = [maps.translate(term, owner, quantities) for term in terms]
            if access.element:
                return values
            if access.vector is not None and access.base is not None:
                packet: tuple[str, str] | None = (access.vector, access.base)
            else:
                packet = _scope_packet(scope) if scope is not None else None
            if packet is None:
                return None
            vector, base = (canonical(name) for name in packet)
            along = [
                index
                for index, term in enumerate(terms)
                if base in _names_mentioned(term, rename_groups)
            ]
            if len(along) != 1:
                return None
            (index,) = along
            values[index] = maps.packet(values[index], vector)
            return None if values[index] is None else values

        result: dict[str, list[list[sympy.Expr | None]] | None] = {}
        for tensor, accesses in access_addresses(node, packets).items():
            values = [terms_of(tensor, access) for access in accesses]
            result[canonical(tensor)] = (
                None
                if any(value is None for value in values)
                else [value for value in values if value is not None]
            )
        # An overlapping row can have a different logical coordinate at
        # the same address, even when the two names canonicalize to one.
        if aliases := getattr(node, HELION_ROW_COPY_ALIASES_ATTR, None):
            for alias in aliases[1]:
                result[canonical(alias)] = None
        return result

    address_terms: dict[int, dict[str, list[list[set[str]]]]] = {}
    # Per statement and tensor: each access's terms over the coordinates,
    # every element of it modelled (``modelled``).
    address_maps: dict[int, dict[str, list[list[sympy.Expr | None]] | None]] = {}
    # The packets of the wrappers inside each compound leaf.
    packets_inside = {
        id(leaf.statement): _packets(leaf.statement.node) for leaf in leaves
    }

    def outside_accesses(statement: _Statement) -> set[str]:
        """The tensors ``statement`` accesses outside its simple statements.

        An access in a branch's test, a while's test or a loop's header
        (``_guarded_statements`` yields the bodies' statements alone) counts
        for the statement as a whole but belongs to none of its parts, so
        the pairs over the parts never see it.
        """
        packets = packets_inside[id(statement)]
        counted: collections.Counter[str] = collections.Counter()
        for inner, _guards in _guarded_statements(statement.node):
            for tensor, accesses in access_addresses(inner, packets).items():
                counted[canonical(tensor)] += len(accesses)
        total: collections.Counter[str] = collections.Counter()
        for tensor, accesses in access_addresses(statement.node, packets).items():
            total[canonical(tensor)] += len(accesses)
        return {name for name, count in total.items() if count != counted[name]}

    def inner_guards(statement: _Statement) -> dict[str, frozenset[str]]:
        """Per tensor ``statement`` accesses, the conjuncts of the branches inside it around every access of the tensor.

        A compound statement's accesses run under its own branches (the
        column tile's mask around a device loop's store): a conjunct
        around each access of a tensor bounds the tensor's indices for
        the statement as a whole (``AddressMaps.bounds``), as it does for
        each access.  A tensor with an access outside the statement's
        simple statements (in a branch's test, a loop's header) shares
        nothing; nor does any tensor of a simple statement.
        """
        packets = packets_inside[id(statement)]
        common: dict[str, frozenset[str]] = {}
        counted: collections.Counter[str] = collections.Counter()
        for inner, guards in _guarded_statements(statement.node):
            for tensor, accesses in access_addresses(inner, packets).items():
                name = canonical(tensor)
                counted[name] += len(accesses)
                common[name] = common[name] & guards if name in common else guards
        total: collections.Counter[str] = collections.Counter()
        for tensor, accesses in access_addresses(statement.node, packets).items():
            total[canonical(tensor)] += len(accesses)
        return {
            name: common[name] if counted[name] == count else frozenset()
            for name, count in total.items()
        }

    # The thread coordinates and the indices the branches around each
    # statement bound, per tensor it accesses (``AddressMaps.bounds``): the
    # branches around the statement, and those inside a compound statement
    # around every access of the tensor (``inner_guards``).  An index
    # bounded by a literal is one quantity of the statement's terms
    # (``whole_quantities``).
    bounds: dict[int, dict[str, dict[sympy.Expr, Bound]]] = {}
    for leaf in leaves:
        around = [
            conjunct for block, _index in leaf.path for conjunct in block.conjuncts
        ]
        bounds[id(leaf.statement)] = {
            name: maps.bounds(leaf.statement.node, around, guards)
            for name, guards in inner_guards(leaf.statement).items()
        }
    for leaf in leaves:
        statement = leaf.statement
        per_tensor = address_terms[id(statement)] = {}
        for tensor, accesses in access_addresses(statement.node).items():
            name = canonical(tensor)
            per_tensor[name] = [
                [
                    _names_mentioned(term, rename_groups) - {name}
                    for term in _address_terms(access.address, tensor)
                ]
                for access in accesses
            ]
        address_maps[id(statement)] = modelled(
            statement.node,
            statement.node,
            packets_inside[id(statement)],
            leaf.scope,
            {
                name: whole_quantities(quantities)
                for name, quantities in bounds[id(statement)].items()
            },
        )

    def forced_equal(
        mine: list[list[sympy.Expr | None]] | None,
        theirs: list[list[sympy.Expr | None]] | None,
        ranges: Mapping[sympy.Expr, Bound | None],
        varying: Iterable[str] = (),
        maps: AddressMaps = maps,
    ) -> frozenset[sympy.Symbol]:
        """The variables every pair of accesses, one of ``mine`` and one of ``theirs``, forces equal (``AddressMaps.same_threads``)."""
        if mine is None or theirs is None:
            return frozenset()
        if len({len(access) for access in (*mine, *theirs)}) > 1:
            return frozenset()
        return maps.same_threads(mine, theirs, ranges=ranges, varying=varying)

    def same_thread(
        first: _Statement,
        second: _Statement,
        tensor: str,
        varying: Iterable[str],
        *,
        among: tuple[list[int], list[int]] | None = None,
        maps: AddressMaps = maps,
    ) -> frozenset[sympy.Symbol]:
        """The variables every pair of accesses of ``tensor``, one from each statement, forces equal.

        A coordinate among them: along its axis the two statements meet on
        one thread only.  A lane variable: the two statements meet on one
        lane only.  Empty when an access is unknown (a tensor inside a call
        the pass cannot see through, a packet outside any wrapper the pass
        recognizes) or any pair of accesses may meet on different threads
        and lanes.  ``varying`` names the uniform values that differ between
        the two statements' instances (the device loop's variables, between
        two iterations).  ``among`` has the positions of the accesses of each
        statement to compare (``lane_dependent_accesses``), all by default.
        """
        if tensor in first.opaque or tensor in second.opaque:
            return frozenset()
        mine = address_maps.get(id(first), {}).get(tensor)
        theirs = address_maps.get(id(second), {}).get(tensor)
        if mine is None or theirs is None:
            return frozenset()
        if among is not None:
            mine = [mine[position] for position in among[0]]
            theirs = [theirs[position] for position in among[1]]
        return forced_equal(
            mine,
            theirs,
            maps.pair_ranges(bounds[id(first)][tensor], bounds[id(second)][tensor]),
            varying,
            maps,
        )

    def iterations_of(variables: set[str]) -> set[sympy.Symbol]:
        """The iterations of ``variables``, all of them modelled, or none."""
        iterations = {
            iteration_symbol(name)
            for name in variables
            if uniform_symbol(name) in maps.iteration_values
        }
        return iterations if len(iterations) == len(variables) else set()

    # The older rules take an axis whose size only the launch knows for one thread.
    older_maps = maps.with_one_thread(unsized)
    # The iterations of the device loop's variables, when their headers model
    # them: two accesses whose equal terms force them equal meet within one
    # iteration only.
    iterations = iterations_of(set(loop_variables))

    def apart(
        first: _Statement, second: _Statement, tensor: str, shifts: _Shifts | None
    ) -> bool:
        """Whether the recorded regions prove the two accesses of ``tensor`` never meet."""
        regions = first.regions.get(tensor)
        other = second.regions.get(tensor)
        return (
            regions is not None
            and other is not None
            and _disjoint(regions, other, shifts=shifts)
        )

    # The thread axes that each name depends on, the tile masks included: a
    # thread past the tile's end skips the statement.  An atomic and a call that
    # the pass does not know may give every thread another value.
    name_axes = _close_dependences(
        [(part.reads, part.writes) for part in beside_buffers],
        [
            shared if part.pinned or part.atomic else axes
            for part, axes in zip(everything, axis_reads, strict=True)
        ],
        frozenset(),
    )[1]
    # The names that another iteration may give another value although they do not
    # read its variable.
    unsettled = reassigned | _dependent_names(
        guided,
        (
            part.pinned
            or part.atomic
            or bool(part.reads & reassigned or part.tensors_read & written_tensors)
            for part in guided
        ),
        frozenset(),
    )

    @functools.cache
    def axes_of(test: str) -> AbstractSet[int]:
        """The thread axes that ``test`` depends on."""
        return _thread_axis_reads(expr_from_string(test)).union(
            *(name_axes.get(name, set()) for name in names_of(test))
        )

    # The leaders that make each store once the reductions are split.
    led = (
        _leaders(leaves, definitions, rename_groups)
        if _HELION_LANE_REDUCE_MARKER in placeholders
        else {}
    )

    leaf_of = {id(leaf.statement): leaf for leaf in leaves}
    inner_parts = {id(statement): analyzed for statement, analyzed in parts}
    # The leaves that may store each tensor, by their positions.
    storing: dict[str, list[tuple[int, _Statement]]] = collections.defaultdict(list)
    for position, leaf in enumerate(leaves):
        for tensor in leaf.statement.tensors_written | leaf.statement.opaque:
            storing[tensor].append((position, leaf.statement))

    around_accesses: dict[tuple[int, str], list[tuple[ast.AST, frozenset[str]]]] = {}

    def accesses_around(
        statement: _Statement, tensor: str
    ) -> list[tuple[ast.AST, frozenset[str]]]:
        """The parts of ``statement`` that access ``tensor``, each with what a thread that runs it has found true."""
        key = (id(statement), tensor)
        if key not in around_accesses:
            leaf = leaf_of.get(id(statement))
            path = () if leaf is None else leaf.path
            outside = frozenset().union(*(block.tests for block, _index in path))
            own = maps.locals[id(statement.node)].definitions
            # A name of the statement's own is another variable elsewhere.
            around_accesses[key] = [
                (
                    node,
                    outside.union(
                        f"({test})" if names_of(test) & own.keys() else test
                        for test in inside
                    ),
                )
                for node, inside in _tested_accesses(statement.node)
                if tensor in map(canonical, _tensor_mentions(node))
            ] or [(statement.node, outside)]
        return around_accesses[key]

    def tests_around(statement: _Statement, tensor: str) -> list[frozenset[str]]:
        """What a thread that makes each access of ``tensor`` in ``statement`` has found true."""
        return [found for _node, found in accesses_around(statement, tensor)]

    def tests_inside(
        statement: _Statement, part: ast.AST, tensor: str
    ) -> list[frozenset[str]]:
        """What a thread that makes each access of ``tensor`` in ``part`` of ``statement`` has found true inside ``statement``."""
        inside = {id(node) for node in ast.walk(part)}
        return [
            found
            for node, found in _tested_accesses(statement.node)
            if id(node) in inside and tensor in map(canonical, _tensor_mentions(node))
        ]

    # By the mask of each tile that may end ahead of its threads, the names on which its
    # elements decide.  (A loop that begins at an element, and has a mask, too, has no
    # threads of its own: its index does not come from ``thread_idx()`` itself.)
    ending: dict[str, AbstractSet[str]] = {}
    of_tiles = frozenset(map(canonical, tile_masks)) if outer_dims else frozenset[str]()
    of_threads = (
        frozenset[str]().union(
            *(
                part.writes
                for part, axes in zip(everything, own_axis_reads, strict=True)
                if axes
            )
        )
        if of_tiles
        else frozenset[str]()
    )
    for part in everything if of_tiles else ():
        for mask in part.writes & of_tiles:
            index = part.reads & of_threads
            reading = [bool(other.reads & index) for other in guided]
            decided = index | _dependent_names(guided, reading, masks)
            ending[mask] = ending.get(mask, frozenset()) | decided
    past_the_end: dict[tuple[int, str], bool] = {}
    # The pairs that this round orders, each with the tensors: those with no barrier between
    # them that ``_stayed``.  It also orders a pair by a barrier that it places for another
    # one, and by one of a load, which it holds in its place (``_rely``).
    to_order: list[tuple[_Statement, _Statement, AbstractSet[str]]] = []
    rely = functools.partial(_rely, keep_tag=outer_dims)

    def stored_past_the_end(statement: _Statement, tensor: str) -> bool:
        """Whether a thread without an element may store ``tensor`` in ``statement``, which an element decides on and which lacks the mask of the tile::

        for c in hl.tile(13):  # a tile of 16 threads
            a[i] = 6
            if ids[c] < 1:  # the threads 13 to 15 load a zero
                a[i] = 9

        In a loop around the two stores no element decides on the 6, and each store counts
        by itself: with the mask on the 9 the loop has no such store.
        """
        if tensor not in statement.tensors_written | statement.opaque:
            return False
        key = (id(statement), tensor)
        if key not in past_the_end:
            past_the_end[key] = any(
                mask not in {canonical(test.strip("()")) for test in found}
                and any(
                    names & decided
                    for names in (
                        _names_mentioned(node, rename_groups),
                        *map(names_of, found),
                    )
                )
                for mask, decided in ending.items()
                for node, found in accesses_around(statement, tensor)
            )
        return past_the_end[key]

    def shows_such_a_store(
        first: _Statement, second: _Statement, tensors: Iterable[str]
    ) -> bool:
        """Whether a barrier between the two would make a store of ``stored_past_the_end`` the last one in each launch, or the one that is read."""
        return any(
            stored_past_the_end(second, tensor)
            or (
                tensor in second.tensors_read | second.opaque
                and stored_past_the_end(first, tensor)
            )
            for tensor in tensors
        )

    def skipped_along(
        one: _Statement, other: _Statement, tensor: str, varying: Iterable[str]
    ) -> set[int]:
        """The thread axes along which a test of the program lets a thread that makes an access of ``tensor`` in ``one`` skip those in ``other`` (``open_tests``)."""
        differing = reassigned | (unsettled.union(varying) if varying else set())
        tests = open_tests(
            tests_around(one, tensor), tests_around(other, tensor), differing
        )
        return set().union(*map(axes_of, tests))

    def alone(
        one: _Statement, other: _Statement, tensor: str, varying: Iterable[str]
    ) -> set[int]:
        """The thread axes along which a thread that makes an access of ``tensor`` in ``one`` may make none in ``other``: ``skipped_along``, or as no leader of a reduction (``led``)."""
        leaders = led.get(id(other), set())
        if id(one) not in inner_parts:
            leaders = leaders - led.get(id(one), set())
        return skipped_along(one, other, tensor, varying).union(
            *(shared if axis is None else {axis} for _leads, axis in leaders)
        )

    def none_repeats(
        mine: Sequence[frozenset[str]],
        theirs: Sequence[frozenset[str]],
        lane_names: AbstractSet[str],
        differing: AbstractSet[str],
        address: list[list[sympy.Expr | None]] | None,
        equal: AbstractSet[sympy.Symbol],
    ) -> bool:
        """Whether a lane that runs a place under ``mine``, behind another lane that ran one under ``theirs``, may have no thread that stores the element of the latter again.

        The test of one lane can have another value in the next one if it reads a
        name in ``lane_names``.  The thread under ``mine`` passes those that it has
        found true (``open_tests``).  The thread under ``theirs`` passes the others,
        and its ``address`` gives the element.  One thread has to do both.  It can
        take the coordinates along some axes from the one and along the others from
        the other, unless a test or the address ties the axes.  Along an axis that
        the two addresses force ``equal`` the two are one thread.
        """
        missing = open_tests(mine, theirs, differing)
        found = frozenset().union(*theirs) - missing
        if any(names_of(test) & lane_names for test in missing):
            return True
        apart_along = {axis for axis in shared if thread_symbol(axis) not in equal}
        element = {
            axis
            for terms in address or ()
            for term in terms
            if term is not None
            for axis in apart_along
            if thread_symbol(axis) in term.free_symbols
        }
        theirs_only = [element, *(axes_of(test) & apart_along for test in missing)]
        tied = [*theirs_only, *(axes_of(test) & apart_along for test in found)]
        reached = {
            axis
            for test in found
            if names_of(test) & lane_names
            for axis in axes_of(test) & apart_along
        }
        for _axis in apart_along:
            reached = reached.union(*(axes for axes in tied if axes & reached))
        return any(axes & reached for axes in theirs_only)

    def dependents_of_loops() -> set[str]:
        """What is computed from the variable of a loop around the nest that may run more than once."""
        return dependents(
            {
                canonical(loop.target.id)
                for loop in loop_headers
                if isinstance(loop.target, ast.Name)
                and ((count := maps.trip_count(loop)) is None or count > 1)
            }
        )

    def dependents(names: AbstractSet[str]) -> set[str]:
        """``names`` and the names computed from them, the tile masks included."""
        return set(names) | _dependent_names(
            guided,
            (bool(statement.reads & names) for statement in guided),
            frozenset(),
        )

    of_elements = frozenset(map(canonical, masks_beside_dims))
    # Those among them that another iteration may give another value: it has another tile.
    changing = of_elements & dependents_of_loops() if of_elements else of_elements
    # The pairs that this round leaves in any order, and whether the later one is in
    # another iteration.
    left_out: list[tuple[_Statement, _Statement, AbstractSet[str], bool]] = []

    def refuse_parted(
        pairs: Iterable[tuple[_Statement, _Statement, AbstractSet[str], bool]],
    ) -> None:
        """Raise ``MasksBesideDimsRefused`` if an unordered pair is right only without a mask that one of the two has beside its dims.

        A thread without an element makes the 6 and not the 9, and its 6 can be the last
        one.  Without the mask each thread ends with the 9::

            a[i] = 6
            if ids[c] < 50:  # which all elements pass, and a zero
                if mask_1:
                    a[i] = 9

        Or it loads what no thread has stored yet, where each has stored the 9 itself::

            if ids[c] < 50:
                if mask_1:
                    a[i] = 9
            last = a[i]
        """
        for first, second, tensors, later in pairs if of_elements else ():
            for tensor in tensors & (first.tensors_written | first.opaque):
                mine, theirs = (
                    [
                        {canonical(test.strip("()")) for test in found} & of_elements
                        for found in tests_around(statement, tensor)
                    ]
                    for statement in (first, second)
                )
                stores = tensor in second.tensors_written | second.opaque
                loads = tensor in second.tensors_read | second.opaque
                for here, there in itertools.product(mine, theirs):
                    passed = changing if later else frozenset[str]()
                    if (stores and there - (here - passed)) or (
                        loads and here - (there - passed)
                    ):
                        raise MasksBesideDimsRefused

    def repeats(
        statement: _Statement, tensor: str, varying: Iterable[str], axes: set[int]
    ) -> bool:
        """Whether two runs of ``statement`` store one value to one element of ``tensor``, so that their order does not matter.

        ``varying`` names what differs between the runs, which may be on threads
        apart along ``axes``.  A test around the store decides only which runs
        make it: ``if c == step: found[r] = 1``.
        """
        return (
            id(statement) not in inner_parts
            and not (statement.pinned or statement.atomic)
            and not statement.tensors_read & written_tensors
            and stores_only(statement, tensor)
            and not statement.thread_axes & axes
            and not statement.reads & (unsettled | dependents(set(varying)))
        )

    @functools.cache
    def met_by(first: int, tensor: str, varying: frozenset[str]) -> frozenset[int]:
        """The leaves that may store an element of ``tensor`` that the leaf at ``first`` has stored on another thread.

        They do not depend on a load behind them, and ``reaching`` not on the first
        store.  So a body of 32 stores and 32 loads that can read all of them compares
        2,500 pairs, not each of its 1,000 pairs of a store and a load with 16 stores.
        """
        shifts: _Shifts | None = None if varying else {}
        threads = {thread_symbol(axis) for axis in shared}
        store = leaves[first].statement
        result = set()
        for position, other in storing[tensor]:
            # A store comes behind itself in a later iteration only.
            if other is store and (
                not varying
                or repeats(store, tensor, varying, shared)
                or (
                    iterations
                    and iterations <= same_thread(store, store, tensor, varying)
                )
            ):
                continue
            if not (
                apart(store, other, tensor, shifts)
                or threads <= same_thread(store, other, tensor, varying)
            ):
                result.add(position)
        return frozenset(result)

    @functools.cache
    def reaching(second: int, tensor: str, later: bool) -> frozenset[int]:
        """The leaves that may store an element of ``tensor`` that the leaf at ``second`` loads, in a ``later`` iteration or in the same one."""
        load = leaves[second].statement
        return frozenset(
            position
            for position, store in storing[tensor]
            if not apart(store, load, tensor, None if later else {})
        )

    def stored_between(
        first: int, second: int, tensor: str, varying: Iterable[str]
    ) -> bool:
        """Whether a thread may store the element of ``tensor`` that the leaf at ``second`` loads again after the store of the leaf at ``first``.

        With ``varying`` the load is in a later iteration of the device loop.  A
        store that meets the first one on one thread only does not count: then no
        other thread's first store can come behind it.
        """
        if id(leaves[first].statement) in inner_parts:
            return True
        varying = frozenset(varying)
        return any(
            (
                position > first or position < second
                if varying
                else first < position < second
            )
            and position in reaching(second, tensor, bool(varying))
            for position in met_by(first, tensor, varying)
        )

    def racing(
        first: _Statement,
        second: _Statement,
        tensor: str,
        *,
        shifts: _Shifts | None,
        varying: frozenset[str] = frozenset(),
        older_varying: frozenset[str] = frozenset(),
        ordering: AbstractSet[sympy.Symbol] = frozenset(),
        between: tuple[int, int] | None = None,
    ) -> _Race:
        """The rules by which ``first``, run before ``second`` (in a later iteration under ``shifts``), may race with it on ``tensor``.

        ``varying`` names the values differing between the two statements'
        instances (the device loop's variables, across iterations),
        ``older_varying`` those that the older rules know of, and
        ``ordering`` the iterations in which the program orders the two, if
        not in all (``own_pairs``).  ``between`` gives the positions of the two
        among the leaves, for the stores between them.
        """
        if not any(
            tensor in statement.tensors_written | statement.opaque
            for statement in (first, second)
        ):
            return _Race.NO
        # Ahead of ``stored_between`` below: most pairs in a long body never meet.
        if apart(first, second, tensor, shifts):
            return _Race.NO

        @functools.cache
        def differing(varying: frozenset[str], maps: AddressMaps) -> AbstractSet[int]:
            """The axes along which the two may meet on threads apart."""
            equal = same_thread(first, second, tensor, varying, maps=maps)
            if varying and any(
                loops and loops <= equal for loops in (iterations, ordering)
            ):
                # The accesses meet within one iteration only, whose pairs the
                # thread level orders, or where the program does not order them.
                return frozenset()
            return {axis for axis in shared if thread_symbol(axis) not in equal}

        result = _Race.NO
        if older_view.keys() >= {id(first), id(second)} and race_by_older_rules(
            first, second, tensor, differing, older_varying
        ):
            result |= _Race.OLDER
        if not waits and race_by_newer_rules(
            first, second, tensor, differing, varying, between
        ):
            result |= _Race.NEWER
        return result

    def race_by_older_rules(
        first: _Statement,
        second: _Statement,
        tensor: str,
        differing: Callable[[frozenset[str], AddressMaps], AbstractSet[int]],
        varying: frozenset[str],
    ) -> bool:
        """``racing`` by the older rules, which take an axis whose size only the launch knows for one thread."""
        races = functools.partial(
            _races,
            older_view[id(first)],
            older_view[id(second)],
            tensors=[tensor],
            older=True,
            dtypes=dtypes,
        )
        if not races(axes=shared - unsized):
            # No write, or an order the program allows whatever the threads.
            return False
        axes = differing(varying, older_maps) - unsized
        if (
            older_reduced_axes is not None
            and tensor not in first.tensors_read | second.tensors_read
            and not older_reduced_axes[id(second)] & axes
            and (
                not older_reduced_axes[id(first)] & axes
                or leader_writes_after(first, second, tensor, axes, varying, older_maps)
            )
        ):
            return False
        return bool(axes) and races(axes=axes)

    def race_by_newer_rules(
        first: _Statement,
        second: _Statement,
        tensor: str,
        differing: Callable[[frozenset[str], AddressMaps], AbstractSet[int]],
        varying: frozenset[str],
        between: tuple[int, int] | None,
    ) -> bool:
        """``racing`` by the newer rules."""
        if tensor in private or (
            second is first and repeats(first, tensor, varying, shared)
        ):
            return False
        first_alone = alone(first, second, tensor, varying)
        races = functools.partial(
            _races,
            first,
            second,
            tensors=[tensor],
            first_alone=first_alone,
            second_alone=alone(second, first, tensor, varying),
            dtypes=dtypes,
            # Asked where the answer counts only: it reads all stores of the tensor.
            stored_between=lambda: (
                between is not None and stored_between(*between, tensor, varying)
            ),
        )
        if not races(axes=shared):
            return False
        axes = differing(varying, maps)
        if (
            reduced_axes is not None
            and tensor not in first.tensors_read | second.tensors_read
            and not reduced_axes[id(second)] & axes
            and (
                not (reduced_axes[id(first)] | first_alone) & axes
                or (
                    not skipped_along(first, second, tensor, varying) & axes
                    and leader_writes_after(first, second, tensor, axes, varying)
                )
            )
        ):
            return False
        return bool(axes) and races(axes=axes)

    def leader_writes_after(
        first: _Statement,
        second: _Statement,
        tensor: str,
        axes: AbstractSet[int],
        varying: Iterable[str],
        maps: AddressMaps = maps,
    ) -> bool:
        """Whether ``first``'s write of each element ``second`` writes is the leader's, along ``axes``.

        ``second`` stores one value along ``axes``; the reduction split either
        has every thread store it, each thread's last write, or guards it to
        the leader of the axes (coordinate 0), which then follows its own
        write of the element in ``first``.
        """
        mine = address_maps.get(id(first), {}).get(tensor)
        theirs = address_maps.get(id(second), {}).get(tensor)
        if mine is None or theirs is None or tensor in first.opaque | second.opaque:
            return False
        leader = maps.bounds(
            second.node,
            [f"cute.arch.thread_idx()[{axis}] == 0" for axis in sorted(axes)],
        )
        second_bounds = dict(bounds[id(second)][tensor])
        for symbol, bound in leader.items():
            second_bounds[symbol] = _tighter(second_bounds.get(symbol, bound), bound)
        # The leader's coordinates, zero by their bounds, join the address
        # where ``first``'s does, so the proof relates them to its thread.
        theirs = [list(access) for access in theirs]
        for axis in axes:
            symbol = thread_symbol(axis)
            positions = {
                index
                for access in mine
                for index, term in enumerate(access)
                if term is not None and symbol in term.free_symbols
            }
            if len(positions) != 1:
                return False
            (position,) = positions
            for access in theirs:
                term = access[position] if position < len(access) else None
                if term is None:
                    return False
                access[position] = maps.moved(term, symbol)
        equal = forced_equal(
            mine,
            theirs,
            maps.pair_ranges(bounds[id(first)][tensor], second_bounds),
            varying,
            maps,
        )
        return all(thread_symbol(axis) in equal for axis in axes)

    def same_ticket(
        first: _Statement, second: _Statement, tensor: str, differing: AbstractSet[str]
    ) -> bool:
        """Whether a lane takes two tickets from one counter: ``a = hl.atomic_add(n, [k], v)``, then ``b`` by the same call.

        It takes both before the next lane its first one, where the program takes the
        first ones of all lanes first.  So the lanes get other tickets, still in order
        within each, and a lane whose ``v`` is zero reads a count without the later
        lanes (KNOWN_GAPS.md, cute-lane-loop-runs-masked-accesses-lane-by-lane).
        ``differing`` are names that may have another value in ``second``.
        """
        updates = _one_update(first, second, tensor, dtypes)
        if updates is None:
            return False
        mine, theirs = updates
        if mine.call is None or mine.call != theirs.call:
            return False
        call = expr_from_string(mine.call)
        return (
            mine.operation == "add"
            and mine.returned
            and theirs.returned
            # A load in the call may give another value the second time.
            and not _memory_load_calls(call)
            and _tensor_mentions(call).keys() == {mine.name}
            and not _names_mentioned(call, rename_groups) & (reassigned | differing)
        )

    def conflicting(
        first: _Statement, second: _Statement, tensor: str, shifts: _Shifts | None
    ) -> bool:
        """Whether lanes of one thread, ``first``'s then ``second``'s, may touch one element of ``tensor`` with a write.

        Threads play no part: the lanes run on one thread in loop order,
        while the program runs every lane of ``first`` before any of
        ``second``, so a write on either side (two atomics that commute
        excepted) can be observed out of program order.  ``shifts`` is for
        the recorded regions (``_disjoint``): two statements of the lane
        loop's body share every tile begin (``{}``); the statements of a
        device loop the lanes repeat whole share the literal bounds only
        (None), as the loop's own tile begins differ between the iterations
        the two passes pair and the pass does not tell them from the
        enclosing tiles'.
        """
        if apart(first, second, tensor, shifts):
            return False
        if lanes_take_turns and first.atomic and second.atomic:
            return False
        writes = tensor in first.opaque or tensor in first.tensors_written
        other_writes = tensor in second.opaque or tensor in second.tensors_written
        return (writes or other_writes) and not _commute(first, second, tensor, dtypes)

    def reject(tensors: Iterable[str]) -> None:
        raise exc.BackendUnsupported(
            "cute",
            f"threads sharing a tile axis race on {', '.join(sorted(tensors))} "
            "inside a branch or loop that some threads may skip, where the barrier "
            "ordering them cannot be placed",
        )

    def without_atomics(
        first: _Statement, second: _Statement, tensors: set[str]
    ) -> set[str]:
        """``tensors`` without those that both statements only update, for a place where no barrier can stand: in a branch or loop that threads may skip, or between the two sides of a branch.

        ``if c.index == 1: hl.atomic_max(n, [k], v[c]); hl.atomic_add(n, [k], v[c])`` is
        right as one thread takes the branch, which nothing here can tell.  Elsewhere the
        threads make the two in any order (KNOWN_GAPS.md,
        cute-two-updates-where-no-barrier-can-stand).
        """
        return {
            tensor
            for tensor in tensors
            if not (tensor in first.updated and tensor in second.updated)
        }

    for position, first in enumerate(leaves):
        if not first.statement.tensors - older_private:
            continue
        for later, second in enumerate(leaves[position + 1 :], position + 1):
            shared_tensors = (
                first.statement.tensors & second.statement.tensors
            ) - older_private
            races = {
                tensor: racing(
                    first.statement,
                    second.statement,
                    tensor,
                    shifts={},
                    between=(position, later),
                )
                for tensor in shared_tensors
            }
            tensors = {tensor for tensor, race in races.items() if race}
            if tensors and not _exclusive_sides(first, second):
                block, after, before = _common_block(first, second)
                between = [
                    barrier for barrier in block.existing if after < barrier <= before
                ]
                if rely(block, between):
                    # Ordered already, by a barrier the lowering emitted
                    # itself (a scan's, between its shared-memory phases, or
                    # a load's read-after-write barrier).
                    if not _stayed(block, between):
                        to_order.append((first.statement, second.statement, tensors))
                    continue
                if block.divergent or after == before:
                    tensors = without_atomics(
                        first.statement, second.statement, tensors
                    )
                    if tensors and not outer_dims:
                        reject(tensors)
                    left_out.append((first.statement, second.statement, tensors, False))
                    continue
                to_order.append((first.statement, second.statement, tensors))
                block.requests.append((after, before))
                if any(_Race.OLDER in race for race in races.values()):
                    block.older_requests.add((after, before))

    # The loops of the nest: (the block whose subtree one iteration runs,
    # the names changing per iteration, the first-iteration conjuncts, the
    # block whose end closes an iteration, whether only literal region bounds
    # count).  The device loop's tail is the innermost body: the lane nest
    # around it runs whole inside each iteration, and its top-level list may
    # be a stand-in for the body.
    # The lane loops and V-loops of the nest, innermost first (a barrier
    # closing an inner loop's body closes the enclosing loops' iterations
    # too), then the device loop.  The device loop's iterations follow each
    # other in the program: a barrier closing its body orders them.  A lane
    # loop emulates one tile-level statement per iteration, whose lanes the
    # program runs together before the next statement's: two lanes of it
    # cannot be ordered by a barrier, so a pair conflicting across lanes is
    # rejected -- on one thread, whatever the thread count along the axis.
    # Two accesses whose equal terms force the lane equal are confined to
    # their lane and never conflict, and an access invariant along the loop
    # is the exactness check's business (``_inexact_nest``); the pairs left
    # are those a gathered address makes conflict, and those of two
    # addresses varying with the lane through different mappings (the
    # shifted read beside the plain store).  The device loop's tail is
    # the innermost body: the lane nest around it runs whole inside each
    # iteration, and its top-level list may be a stand-in for the body.
    levels: list[tuple[_Block, frozenset[str], frozenset[str], _Block, bool]] = [
        (block, block.iteration, block.variables, block, False)
        for block in reversed(blocks)
        if block.iteration
    ]
    if loop_variables:
        body = (
            blocks[0]
            if loop_body is None
            else next(block for block in blocks if block.items is loop_body)
        )
        levels.append((blocks[0], loop_variables, frozenset(), body, True))

    def gathered(statement: _Statement, tensor: str) -> bool:
        """Whether a term of an address of ``tensor`` reads a value loaded from memory."""
        accesses = address_terms.get(id(statement), {}).get(tensor)
        return accesses is not None and any(
            names & loaded for terms in accesses for names in terms
        )

    def lane_dependent_accesses(
        statement: _Statement, tensor: str, varying: AbstractSet[str]
    ) -> list[int]:
        """The positions of the accesses of ``tensor`` whose address depends on the lane.

        The others of a device loop, such as ``x[0]`` beside ``x[7 - i]``, are the same
        element in each lane.
        """
        if tensor in statement.opaque:
            return []
        accesses = address_terms.get(id(statement), {}).get(tensor, ())
        return [
            position
            for position, terms in enumerate(accesses)
            if any(not (names & loaded) and names & varying for names in terms)
        ]

    def meets_in_two_lanes(
        first: _Statement,
        second: _Statement,
        tensor: str,
        varying: AbstractSet[str],
        level_symbols: set[sympy.Symbol],
        every: bool,
    ) -> bool:
        """Whether two lanes may touch one element of ``tensor``, one by an access of ``first``, one by an access of ``second``.

        With ``every``, an element that all lanes share counts, too.  Without it, such
        an element is a known gap (KNOWN_GAPS.md,
        cute-lane-loop-runs-masked-accesses-lane-by-lane).
        """
        among = None
        if not every:
            among = (
                lane_dependent_accesses(first, tensor, varying),
                lane_dependent_accesses(second, tensor, varying),
            )
            if not all(among):
                return False
        return not (
            level_symbols
            and level_symbols <= same_thread(first, second, tensor, (), among=among)
        )

    def first_only(leaf: _Leaf, level: _Block) -> bool:
        return bool(level.first) and any(
            block.conjuncts & level.first for block, _index in _below(leaf.path, level)
        )

    def invariant(
        accesses: list[list[sympy.Expr | None]] | None, symbols: set[sympy.Symbol]
    ) -> bool:
        """Whether every access is known and reads none of ``symbols``, nor any unknown value, in any term."""
        return accesses is not None and all(
            term is not None and not term.free_symbols & (symbols | maps.unknowns)
            for terms in accesses
            for term in terms
        )

    def stores_only(statement: _Statement, tensor: str) -> bool:
        return (
            tensor in statement.tensors_written
            and tensor not in statement.tensors_read
            and tensor not in statement.opaque
            and tensor not in statement.updated
        )

    lanes = {canonical(name) for name in lane_variables}
    chunks = {canonical(name) for name in loop_variables - lane_variables}

    def orders(variable: str, loop: ast.For | None, tensor: str) -> bool:
        """Whether the program orders the stores of ``tensor`` in two iterations of ``loop`` (``cute/store_order.py``)."""
        if variable in lanes:
            # The lanes of a looped reduction are one tile statement's.
            return False
        if loop is None:
            return True
        count = maps.trip_count(loop)
        if count is not None and count <= 1:
            return False
        unordered = getattr(loop, HELION_UNORDERED_STORES_ATTR, None)
        return unordered is None or tensor not in map(canonical, unordered())

    def own_pairs(
        statement: _Statement,
        model: Mapping[str, list[list[sympy.Expr | None]] | None],
        around: Mapping[str, ast.For | None],
        *,
        in_while: bool = False,
    ) -> dict[str, AbstractSet[str]]:
        """The tensors ``statement`` is paired with itself on in two iterations of the loops ``around`` it, each with the loops that order the two.

        A read on one side of the statement's own write is what the order
        of two instances decides; two of its stores land in program order
        within one instance and meet across instances (two lanes' passes,
        two threads' iterations) only when the map from the instance to the
        element folds.

        The terms show that when they know every value in them.  A value that
        they do not know, such as a loaded one, can be any integer in each
        instance: ``x[rows[j], 32 * i + j] = v[i, j]`` stores one element in
        two iterations where two of the rows are equal.  That counts for the
        loops that order the two (``orders``), around the statement and around
        its stores.  So a jagged tile, ``x[starts[r] + j]``, keeps its lanes.
        An atomic counts like a store: ``hl.atomic_xchg(x, [rows[c]], v[c])`` in a
        tile loop that runs once needs no barrier at the end of the loop.
        A tensor that the kernel makes, such as the shared memory of an MMA, is
        filled by the lowering, which orders its own stores.

        ``around`` gives the loops by their variables, None for one whose
        header is not known.  A ``while`` loop has none: with ``in_while`` one
        around the statement may run it again, whatever ``around`` says.
        """
        pairs: dict[str, AbstractSet[str]] = {}
        for tensor in statement.tensors & statement.visible:
            if (
                (in_while or tensor not in statement.updated)
                and tensor in statement.tensors_read | statement.opaque
                and tensor in statement.tensors_written | statement.opaque
            ) or (
                stores_only(statement, tensor) and invariant(model.get(tensor), set())
            ):
                pairs[tensor] = around.keys()
            elif (
                stores_only(statement, tensor) or tensor in statement.updated
            ) and tensor not in maps.nest:
                loops = dict(around)
                for node, _guards, inside in _nested_statements(statement.node):
                    if tensor in map(canonical, access_addresses(node)):
                        loops |= by_variable(inside)
                ordering = {
                    variable
                    for variable, loop in loops.items()
                    if orders(variable, loop, tensor)
                }
                if ordering:
                    pairs[tensor] = ordering
        return pairs

    def by_variable(nodes: Iterable[ast.AST]) -> dict[str, ast.For | None]:
        """The device loops among ``nodes`` by their variables."""
        return {
            canonical(node.target.id): node
            for node in nodes
            if isinstance(node, ast.For)
            and _is_device_loop(node)
            and isinstance(node.target, ast.Name)
        }

    def shared_pairs(
        statements: Sequence[_Statement],
        models: Sequence[Mapping[str, list[list[sympy.Expr | None]] | None]],
        own: Sequence[Collection[str]],
        symbols: set[sympy.Symbol],
        skips: Callable[[int, int, str], bool],
        *,
        lane_level: bool = False,
    ) -> Iterator[tuple[int, int, str]]:
        """``(earlier, later, tensor)``: the positions of two of ``statements``, or of one twice, and a tensor outside ``private`` they both access, which two of their instances may meet on.

        A statement meets itself on the tensors ``own`` gives at its
        position.  Two stores whose addresses (``models``) read none of
        ``symbols`` (what tells the instances apart) nor an unknown value
        re-apply the same values in program order whichever instance runs
        first, and are not paired, unless an instance may make the earlier
        one alone (``skips``).  ``lane_level`` leaves out the tensors
        whose accesses across a lane loop's lanes the emitter ordered
        (``lane_ordered``).
        """
        for earlier, first in enumerate(statements):
            for later in range(earlier, len(statements)):
                second = statements[later]
                tensors = (first.tensors & second.tensors) - private
                if lane_level:
                    tensors -= first.lane_ordered & second.lane_ordered
                if later == earlier:
                    tensors = tensors.intersection(own[earlier])
                for tensor in sorted(tensors):
                    if not (
                        stores_only(first, tensor)
                        and stores_only(second, tensor)
                        and invariant(models[earlier].get(tensor), symbols)
                        and invariant(models[later].get(tensor), symbols)
                        and not skips(earlier, later, tensor)
                    ):
                        yield earlier, later, tensor

    def in_while_loop(leaf: _Leaf, level: _Block) -> bool:
        """Whether a ``while`` loop inside an iteration of ``level`` runs ``leaf``."""
        return any(
            block.items is not None and isinstance(block.items[index], ast.While)
            for block, index in _below(leaf.path, level)
        )

    def repeated_whole(
        leaf: _Leaf,
        variables: frozenset[str],
        level_symbols: set[sympy.Symbol],
        *,
        in_while: bool,
    ) -> None:
        """Reject a compound leaf whose body's accesses two lanes of the loop of ``variables`` interleave.

        A device loop under a lane loop runs whole once per lane: the second
        lane's pass runs every iteration of it after the first lane's did.
        Two accesses of one tensor inside it, one writing, are one lane's
        business when their equal terms force the lane equal, or never meet
        (terms that are never equal; regions apart by their literal bounds,
        the loop's own tile begins differing between the iterations the
        passes pair), and two stores whose addresses ignore the lane
        re-apply the same values in program order if no lane makes the earlier
        one alone (under a mask of its own); any other pair (another
        lane's element read or written through a different mapping, an
        address every lane shares beside a per-lane one, a call the pass
        cannot see through) is observed in an order the program forbids,
        which no barrier restores.  A statement meets itself on a tensor it
        both loads and stores (a read-modify-write through the lanes'
        mappings), and on one it only stores to when the lane-to-element
        map folds between the loop's iterations (the lane and the iteration
        summed into one index: the second pass's earlier iteration lands
        on the first pass's later one, which the program ordered the other
        way); its stores confined to a lane, or to one iteration of the
        loop (a collision within one tile statement is the program's own),
        are not (``own_pairs``).  The tile masks guarding a statement bound
        the indices they name (``AddressMaps.bounds``): the flattened
        ``n * row + column`` under ``column < n`` is one row's whatever
        the column tile's padding, with ``n`` a literal or a kernel
        argument (a dynamic shape's size).  A tensor the loop reads in a
        branch's test, a while's test or a loop's header beside a store to
        it is accessed where the pairs over the body's statements do not
        reach (``outside_accesses``), and the loop is rejected.
        """
        inner = inner_parts.get(id(leaf.statement))
        if inner is None or not isinstance(leaf.statement.node, ast.For):
            # A guarded statement (a masked flush) runs once per lane like
            # a simple one; only a loop repeats its body's accesses whole.
            return
        packets = packets_inside[id(leaf.statement)]
        exposed = sorted(
            (outside_accesses(leaf.statement) & leaf.statement.tensors_written)
            - private
        )
        if exposed:
            raise exc.BackendUnsupported(
                "cute",
                f"a loop repeated whole once per {', '.join(sorted(variables))} "
                f"accesses {exposed[0]} in a branch test or a loop header beside "
                "a store to it, which the lanes' passes interleave in an order "
                "the pass cannot pair (the loop would have to be split)",
            )
        # Each statement of the body runs under the branches around the
        # leaf (read before the leaf runs, over the definitions reaching
        # it) and under those inside it around the statement (over the
        # leaf's own definitions).
        around = [
            conjunct for block, _index in leaf.path for conjunct in block.conjuncts
        ]
        inner_bounds = [
            maps.bounds(leaf.statement.node, around, guards)
            for _statement, guards in _guarded_statements(leaf.statement.node)
        ]
        models = [
            modelled(
                statement.node,
                leaf.statement.node,
                packets,
                leaf.scope,
                whole_quantities(bounded),
            )
            for statement, bounded in zip(inner, inner_bounds, strict=True)
        ]
        own = [
            own_pairs(
                statement,
                model,
                by_variable(around),
                in_while=in_while or any(isinstance(n, ast.While) for n in around),
            )
            for statement, model, (_node, _guards, around) in zip(
                inner, models, _nested_statements(leaf.statement.node), strict=True
            )
        ]
        # The names that another lane, and another iteration of the loops here, may
        # give another value.
        lane_names = dependents(variables)
        iteration_names = dependents(by_variable(ast.walk(leaf.statement.node)).keys())

        nodes = [statement.node for statement in inner]

        loops_around = [
            by_variable(inside)
            for _node, _guards, inside in _nested_statements(leaf.statement.node)
        ]

        def equal_in(position: int, later: int, tensor: str) -> frozenset[sympy.Symbol]:
            return forced_equal(
                models[position].get(tensor),
                models[later].get(tensor),
                maps.pair_ranges(inner_bounds[position], inner_bounds[later]),
            )

        def skips(earlier: int, later: int, tensor: str) -> bool:
            mine, theirs = (
                tests_inside(leaf.statement, nodes[position], tensor)
                for position in (earlier, later)
            )
            address, other = (models[p].get(tensor) for p in (earlier, later))
            differing = unsettled | iteration_names
            equal = equal_in(earlier, later, tensor)
            if none_repeats(mine, theirs, lane_names, differing, other, equal):
                return True
            # In the next iteration the statements come the other way round.  That
            # does not matter if whoever runs the later one stores the same element in
            # each iteration.
            loops = {loop_symbol(variable) for variable in loops_around[later]}
            return (
                earlier != later
                and (
                    not invariant(other, loops)
                    or bool(open_tests(theirs, theirs, differing))
                )
                and any(
                    orders(variable, loop, tensor)
                    for variable, loop in loops_around[earlier].items()
                    if variable in loops_around[later]
                )
                and none_repeats(theirs, mine, lane_names, differing, address, equal)
            )

        for position, later, tensor in shared_pairs(
            inner, models, own, level_symbols, skips
        ):
            first, second = inner[position], inner[later]
            if not conflicting(first, second, tensor, None) or same_ticket(
                first,
                second,
                tensor,
                (unsettled & leaf.statement.writes) | iteration_names,
            ):
                continue
            if second is first and repeats(
                first, tensor, lane_names | iteration_names, shared
            ):
                continue
            if tensor in first.opaque or tensor in second.opaque:
                equal: frozenset[sympy.Symbol] = frozenset()
            else:
                equal = equal_in(position, later, tensor)
            if level_symbols and level_symbols <= equal:
                continue
            if second is first and stores_only(first, tensor):
                iterations = {loop_symbol(name) for name in own[position][tensor]}
                if iterations and iterations <= equal:
                    continue
            raise exc.BackendUnsupported(
                "cute",
                f"a loop repeated whole once per {', '.join(sorted(variables))} "
                f"accesses {tensor} in an order the lanes' passes interleave: "
                f"{ast.unparse(first.node).splitlines()[0][:80]!r} and "
                f"{ast.unparse(second.node).splitlines()[0][:80]!r} are not "
                "confined to one lane, which no barrier orders as the program "
                "does (the loop would have to be split)",
            )

    # The per-thread loops among the device loop's (``lane_variables``: a
    # looped reduction's lane loop and V-loop) run the lanes of the tile
    # statements one after another on each thread, inside one iteration of
    # the device loop, while the program runs every lane of a statement
    # before any of the next one.  Two accesses of one tensor, one writing,
    # that may meet in two of those lanes (their equal terms do not force
    # every lane variable equal, with the device loop's own variables one
    # value) are observed out of program order on whichever threads run
    # them: a later lane's gather of an element an earlier lane stored reads
    # the new value, and no barrier orders a thread's own lanes.  Such a
    # pair is rejected, as across the lanes of a lane loop of the nest; a
    # statement meets itself on a tensor it both reads and writes, and two
    # stores whose addresses ignore the lanes (and every value loaded per
    # lane) re-apply their values in program order.  The packets these loops
    # load before the body and flush after it are accesses of every element
    # of a lane's vector, in program order around the body's statements.
    # A looped reduction's chunks (``chunked``) are the device loop's
    # iterations, but of one tile statement too: the program runs a
    # statement over every chunk before the next statement, so a pair that
    # may meet in two chunks, one writing, is observed out of program order
    # whatever the barriers (a later chunk's load of an element an earlier
    # chunk stored, gathered or at a shifted address), and is rejected as
    # well.
    sequence = [
        *(packets[id(node)] for node in packets_before),
        *(leaf.statement for leaf in leaves),
        *(packets[id(node)] for node in packets_after),
    ]
    for statement in sequence:
        if id(statement) in address_maps:
            continue
        address_maps[id(statement)] = modelled(
            statement.node, statement.node, packet_calls or {}, None, frozenset()
        )
        bounds[id(statement)] = {
            canonical(tensor): maps.bounds(statement.node, ())
            for tensor in access_addresses(statement.node, packet_calls)
        }

    def candidates(
        variables: set[str],
    ) -> Iterator[tuple[_Statement, _Statement, str, set[str]]]:
        """The ``shared_pairs`` of ``sequence`` the instances of ``variables``
        (lanes, chunks) may order wrongly, the later statement first, with
        the names varying with the variables.  A statement meets itself on a
        tensor it reads and writes (its stores in two lanes are one tile
        statement's), and two stores pass only when their addresses ignore
        every value the variables define too (a value loaded per lane is
        another value in another lane)."""
        varying = variables | _dependent_names(
            guided,
            (bool(statement.reads & variables) for statement in guided),
            masks,
        )
        names = dependents(variables)

        def skips(earlier: int, later: int, tensor: str) -> bool:
            first, second = sequence[earlier], sequence[later]
            return none_repeats(
                tests_around(first, tensor),
                tests_around(second, tensor),
                names,
                reassigned,
                address_maps[id(second)].get(tensor),
                same_thread(first, second, tensor, varying),
            )

        for earlier, later, tensor in shared_pairs(
            sequence,
            [address_maps[id(statement)] for statement in sequence],
            [
                (statement.tensors_read | statement.opaque)
                & (statement.tensors_written | statement.opaque)
                for statement in sequence
            ],
            {uniform_symbol(name) for name in varying},
            skips,
            lane_level=True,
        ):
            yield sequence[later], sequence[earlier], tensor, varying

    def out_of_order(tensor: str, where: str) -> exc.BackendUnsupported:
        return exc.BackendUnsupported(
            "cute",
            f"an access of {tensor} (gathered, or another lane's or chunk's "
            f"element) may meet another access of it in {where} of a looped "
            "reduction, which no barrier orders as the program does (its load "
            "and store would have to run in separate sweeps)",
        )

    def later_chunks_apart(
        first: _Statement, second: _Statement, tensor: str, varying: set[str]
    ) -> bool:
        """Whether ``second``'s accesses of ``tensor`` in a later chunk never
        reach an element ``first``'s reach in an earlier one
        (``AddressMaps.apart_in_later_iterations``)."""
        if tensor in first.opaque or tensor in second.opaque:
            return False
        mine = address_maps.get(id(first), {}).get(tensor)
        theirs = address_maps.get(id(second), {}).get(tensor)
        if mine is None or theirs is None:
            return False
        ranges = maps.pair_ranges(bounds[id(first)][tensor], bounds[id(second)][tensor])
        return all(
            maps.apart_in_later_iterations(
                access, other, loops=chunks, ranges=ranges, varying=varying
            )
            for access in mine
            for other in theirs
        )

    if lanes and not outer_dims:
        lane_iterations = iterations_of(lanes)
        for first, second, tensor, varying in candidates(lanes):
            if not conflicting(first, second, tensor, {}) or same_ticket(
                first, second, tensor, frozenset()
            ):
                continue
            if lane_iterations and lane_iterations <= same_thread(
                first, second, tensor, varying
            ):
                continue
            raise out_of_order(
                tensor, f"two lanes ({', '.join(sorted(lanes))}) of one chunk"
            )
    walks = [
        maps.trip_count(loop)
        for loop in loop_headers
        if isinstance(loop.target, ast.Name) and canonical(loop.target.id) in chunks
    ]
    one_chunk = bool(walks) and all(count is not None and count <= 1 for count in walks)
    if chunk_shifts is not None and not one_chunk and not outer_dims:
        chunk_iterations = iterations_of(chunks)
        # A buffer each chunk allocates for itself (a rebinding's exchange
        # through shared memory) holds nothing from one chunk to the next:
        # the program's order over the chunks says nothing about it, and the
        # barriers order its uses within and between them.
        buffers = {
            canonical(name)
            for name in _iteration_buffers(statement.node for statement in sequence)
        }
        for first, second, tensor, varying in candidates(chunks):
            if (
                tensor in buffers
                or not conflicting(first, second, tensor, chunk_shifts)
                or same_ticket(first, second, tensor, frozenset())
            ):
                continue
            # The two chunks' instances may be any of their lanes.
            varying = varying | lanes
            if chunk_iterations and chunk_iterations <= same_thread(
                first, second, tensor, varying
            ):
                continue
            # The earlier chunk runs the program's later statement first.
            if later_chunks_apart(first, second, tensor, varying):
                continue
            raise out_of_order(tensor, "two chunks")

    # (first in iteration j, second in a later iteration, the loop, its tail,
    # whether the iterations follow each other, the tensors).  A statement
    # meets itself across the device loop's iterations too, on a tensor it
    # both reads and writes (a nested loop's uniform read and per-thread
    # store): a read on one side of another thread's write is what a barrier
    # orders, while two stores of one statement land in program order on
    # each thread and meet across threads only when the thread-to-element
    # map moves between iterations (a persistent loop's tile-granular
    # offsets do not; a row index summed with the iteration does), which
    # the terms show when they know every value in them, and which a value
    # that they do not know can do (``own_pairs``).  A tensor the
    # statement touches only inside calls the pass cannot see through is
    # that call's own business against its next instance (a TMA copy or an
    # MMA issue loop of an emitter runs every iteration and synchronizes its
    # own pipeline); beside a visible load or store of the tensor such a
    # call counts as a read and a write of it, like any unknown access.
    # Across the lanes of one lane loop a statement's own accesses are one
    # tile statement's.
    #
    # The reduction split rebuilds the lane loop of a reduction into passes.  The
    # first ones run the loads that the reduction needs in all lanes (``ahead``),
    # and the split proves that no store comes in between
    # (``_lane_split_reorders_aliasing_memory``).  What does not depend on the lane
    # runs once, except on the side of a branch that has no reduction (KNOWN_GAPS.md,
    # cute-lane-loop-runs-masked-accesses-lane-by-lane).  The rest runs in the last
    # pass, lane by lane as in any lane loop.
    # In a sum of sums the two loops do so one after the other, and what follows the
    # inner sum is in the outer loop (``cute/nested_lane_reductions.py``).
    whole = {id(leaf): _split_statement(leaf) for leaf in leaves}
    rebuilt: set[int] = set()
    # By the blocks of a lane loop: the sides that each reduction over its lanes is on
    # with the loads that it needs, and the results of these reductions.
    ahead: dict[int, list[tuple[set[int], set[int]]]] = collections.defaultdict(list)
    reduced_in: dict[int, set[str]] = collections.defaultdict(set)
    for leaf in leaves:
        for marker in _lane_reductions(leaf):
            loop = _rebuilt_loop(leaf, marker)
            rebuilt |= {id(block) for block in loop}
            if not loop:
                continue
            needed = _reduced_loads(leaves, leaf, marker, loop, rename_groups)
            # The wrapper of the lane loop, and the body of its V-loop.
            for block in loop[:2]:
                ahead[id(block)].append(({*leaf.sides.values()}, needed))
                reduced_in[id(block)].add(marker.result_var)
    wraps: list[tuple[_Leaf, _Leaf, _Block, _Block, bool, set[str]]] = []
    # Those pairs that race by the older rules (``_Race``).
    older_wraps: list[tuple[_Leaf, _Leaf, _Block, _Block]] = []
    for level, seeds, variables, tail, sequential in levels:
        if outer_dims and sequential and one_chunk:
            continue  # The loop has one iteration.
        varying, older_varying = (
            seeds
            | _dependent_names(
                read, (bool(statement.reads & seeds) for statement in read), masks
            )
            for read in (guided, everything)
        )
        # The loop's own variable, as the proof knows it: a pair is confined
        # to an iteration of the loop when its equal terms force it equal
        # (the V-loop's variable forced equal confines a pair to a vector
        # lane, not to a lane of the loop around it).
        level_symbols = {
            loop_symbol(name) for name in variables if loop_symbol(name) in maps.ranges
        }
        under = [
            leaf for leaf in leaves if any(block is level for block, _ in leaf.path)
        ]
        split = not sequential and id(level) in rebuilt
        by_lane_of_split: set[int] = set()
        if split:
            nodes = {id(whole[id(leaf)]): whole[id(leaf)] for leaf in under}.values()
            beside = [
                node
                for node in nodes
                if (marker := _is_lane_reduce_marker_assign(node)) is None
                or marker.result_var not in reduced_in[id(level)]
            ]
            runs_per_lane = _runs_per_lane(
                [*definitions, *beside], seeds, rename_groups
            )
            by_lane_of_split = {
                id(leaf) for leaf in under if runs_per_lane(whole[id(leaf)])
            }
        for position, first in enumerate(under):
            if not first.statement.tensors - older_private:
                continue
            for later, second in enumerate(under):
                if first_only(second, level):
                    continue
                if second is first and not sequential:
                    # A device loop with a part of the reduction is the split's.
                    if not outer_dims and (not split or not _rebuilt_loops_of(first)):
                        repeated_whole(
                            first,
                            variables,
                            level_symbols,
                            in_while=in_while_loop(first, level),
                        )
                    continue
                if split and not _lane_by_lane(
                    first, second, by_lane_of_split, ahead[id(level)]
                ):
                    continue
                shared_tensors = (
                    first.statement.tensors & second.statement.tensors
                ) - (older_private if sequential else private)
                own: dict[str, AbstractSet[str]] = {}
                if second is first:
                    headers = by_variable(loop_headers)
                    own = own_pairs(
                        first.statement,
                        address_maps[id(first.statement)],
                        {name: headers.get(name) for name in lanes | chunks},
                    )
                    shared_tensors &= own.keys()
                if sequential:
                    races = {
                        tensor: racing(
                            first.statement,
                            second.statement,
                            tensor,
                            shifts=loop_shifts,
                            varying=varying,
                            older_varying=older_varying,
                            ordering={
                                iteration_symbol(name)
                                if name in lanes | chunks
                                else loop_symbol(name)
                                for name in own.get(tensor, ())
                            },
                            # Every leaf is in the device loop.
                            between=(position, later),
                        )
                        for tensor in shared_tensors
                    }
                    tensors = {tensor for tensor, race in races.items() if race}
                    if any(_Race.OLDER in race for race in races.values()):
                        older_wraps.append((first, second, level, tail))
                else:
                    ordered = (
                        first.statement.lane_ordered & second.statement.lane_ordered
                    )
                    tensors = {
                        tensor
                        for tensor in shared_tensors - ordered
                        if conflicting(first.statement, second.statement, tensor, {})
                        and not same_ticket(
                            first.statement, second.statement, tensor, frozenset()
                        )
                        and meets_in_two_lanes(
                            first.statement,
                            second.statement,
                            tensor,
                            varying,
                            level_symbols,
                            gathered(first.statement, tensor)
                            or gathered(second.statement, tensor)
                            # An atomic runs once per lane or in the first one.
                            or (
                                tensor in first.statement.updated
                                and tensor in second.statement.updated
                                and not (first_only(first, level) and position < later)
                            ),
                        )
                    }
                # (No barrier orders two lanes of a thread.)
                if tensors and (sequential or not outer_dims):
                    wraps.append((first, second, level, tail, sequential, tensors))
            if sequential or split or waits:
                continue
            # ``x[r] = 1; x[r] = 2; y[r, c] = x[r]``: a thread in its next lane
            # stores the one again, which another thread may load in the lane
            # before.  A barrier between two lanes orders that.  With one store the
            # next lane stores what is there, and with a row for each lane it stores
            # no element of this one's.
            for tensor in sorted(first.statement.tensors_read - private):
                writers = [
                    second
                    for second in under
                    if stores_only(second.statement, tensor)
                    and not first_only(second, level)
                    and meets_in_two_lanes(
                        first.statement,
                        second.statement,
                        tensor,
                        varying,
                        level_symbols,
                        True,
                    )
                    and _Race.NEWER
                    in racing(
                        first.statement,
                        second.statement,
                        tensor,
                        shifts={},
                        varying=varying,
                    )
                ]
                if len(writers) > 1 or any(
                    id(writer.statement) in inner_parts for writer in writers
                ):
                    wraps.extend(
                        (first, writer, level, tail, True, {tensor})
                        for writer in writers
                    )

    placed: dict[int, list[int]] = {id(block): [] for block in blocks}

    def place(requests: Iterable[tuple[int, int]], block: _Block) -> None:
        for after, before in sorted(requests, key=operator.itemgetter(1)):
            if not any(after < barrier <= before for barrier in barriers_of(block)):
                placed[id(block)].append(before)

    def barriers_of(block: _Block) -> list[int]:
        return [*block.existing, *placed[id(block)]]

    def between_the_two(
        first: _Leaf, second: _Leaf, level: _Block
    ) -> Iterator[tuple[_Block, list[int]]]:
        # The barriers after ``first``'s subtree and those before ``second``'s in each
        # statement list of the loop every thread runs, within one iteration.
        for block, index in _below(first.path, level):
            if block.divergent:
                break
            yield block, [barrier for barrier in barriers_of(block) if barrier > index]
        for block, index in _below(second.path, level):
            if block.divergent:
                break
            yield block, [barrier for barrier in barriers_of(block) if barrier <= index]

    def separated(first: _Leaf, second: _Leaf, level: _Block) -> bool:
        return any(itertools.starmap(rely, between_the_two(first, second, level)))

    def close_iteration(first: _Leaf, level: _Block, tail: _Block) -> None:
        """Place a barrier behind ``first`` at the end of an iteration of ``level``."""
        if any(block is tail for block, _index in first.path):
            placed[id(tail)].append(tail.count)
            return
        block, index = next(
            (block, index)
            for block, index in reversed(_below(first.path, level))
            if not block.divergent
        )
        placed[id(block)].append(index + 1)

    # Whether a pair across the iterations of a device loop got a barrier:
    # one placed between its iterations, which no deferral past a lane
    # loop's reductions orders.
    wrap_placed = False
    # The barriers of the older rules come first, and the newer ones only add to them.
    # In one order, a barrier ahead of the branch would do for both pairs here, and none
    # would stand ahead of the atomic, which updates what the branch stores if ``a`` and
    # ``b`` are one tensor (KNOWN_GAPS.md,
    # cute-static-shapes-leave-overlapping-arguments-unordered)::
    #
    #     a[i, c] = 3
    #     b[i, c] = 1
    #     if row > 4:
    #         b[i, c] = 5
    #     hl.atomic_add(a, [i, c], 1)
    to_order += [
        (first.statement, second.statement, tensors)
        for first, second, level, _tail, _sequential, tensors in wraps
        if not any(itertools.starmap(_stayed, between_the_two(first, second, level)))
    ]
    for block in blocks:
        place(block.older_requests, block)
    for first, second, level, tail in older_wraps:
        if not tail.divergent and not separated(first, second, level):
            close_iteration(first, level, tail)
            wrap_placed = True
    older_placed = {
        block: frozenset(positions) if asked is _Round.NEWER else frozenset[int]()
        for block, positions in placed.items()
    }
    for block in blocks:
        place(block.requests, block)
    for first, second, level, tail, sequential, tensors in wraps:
        if separated(first, second, level) and (sequential or first_only(first, level)):
            continue
        if not sequential:
            # A broadcast row and a broadcast column of the same square
            # can meet across lanes. Identify the store and its slice dims.
            context = next(
                (
                    f"{marker[1]}: "
                    for leaf in (first, second)
                    for item in ast.walk(leaf.statement.node)
                    if (marker := getattr(item, HELION_STORE_SLICE_LOOP_ATTR, None))
                    and marker[0] in tensors
                ),
                "",
            )
            raise exc.BackendUnsupported(
                "cute",
                f"{context}an access of {', '.join(sorted(tensors))} (gathered, or another "
                "lane's element) conflicts with another access of it across the "
                "lanes of one lane loop, which no barrier orders as the program "
                "does (the loop would have to be split)",
            )
        if tail.divergent:
            tensors = without_atomics(first.statement, second.statement, tensors)
            if tensors and not outer_dims:
                reject(tensors)
            left_out.append((first.statement, second.statement, tensors, True))
            continue
        close_iteration(first, level, tail)
        wrap_placed = True
    if packets and packet_body is not None and allow_barriers:
        # The threads of another axis run a rolled row together, here two of them::
        #
        #     for lane in range(8):
        #         base = offset + thread_idx()[0] * 2 + lane * 32
        #         packet = cute.arch.load(x.iterator + row * stride + base, ...)
        #         for v in cutlass.range_constexpr(2):
        #             values.append(packet[v] - 1)
        #         cute.arch.sync_threads()  # placed: without it one thread can load
        #         _cute_store_u32_vec(x.iterator + row * stride + base, values)  # this
        #
        # The older rules leave the packets out (``_Race``).  Where no barrier can stand,
        # a pair with a packet in it is neither ordered nor refused (KNOWN_GAPS.md,
        # cute-packets-of-a-row-in-a-loop-that-threads-may-leave).
        around = _Block(
            False,
            items=cast("list[ast.AST | LanePlacement]", packet_body),
            count=len(packet_body),
            existing={at for at, node in enumerate(packet_body) if is_barrier(node)},
        )
        blocks.append(around)
        placed[id(around)], older_placed[id(around)] = [], frozenset()
        vloop = next(at for at, node in enumerate(packet_body) if is_vloop(node))

        def beside_or_in_the_vloop(
            first: _Statement, at: int, second: _Statement, behind: int
        ) -> list[tuple[_Block, list[int]]]:
            """The barriers beside the V-loop and in its body that stand between the two::

            for v in cutlass.range_constexpr(2):
                load = (x.iterator + ...).load()
                cute.arch.sync_threads()  # for y, which this loop has stored
                values.append(load - (y.iterator + ...).load())
            _cute_store_u32_vec(x.iterator + ..., values)
            """
            between = [(around, at, behind)]
            if behind == vloop:
                path = leaf_of[id(second)].path
                between += [(block, -1, index) for block, index in path]
            elif at == vloop:
                path = leaf_of[id(first)].path
                between += [(block, index, block.count) for block, index in path]
            elif at < vloop < behind:
                between.append((blocks[0], -1, blocks[0].count))
            return [
                (
                    block,
                    [
                        barrier
                        for barrier in barriers_of(block)
                        if after < barrier <= before
                    ],
                )
                for block, after, before in itertools.takewhile(
                    lambda part: not part[0].divergent, between
                )
            ]

        beside = [
            (packets[id(node)], at)
            for at, node in enumerate(packet_body)
            if id(node) in packets
        ]
        in_vloop = [(leaf.statement, vloop) for leaf in leaves]
        for pair in itertools.chain(
            itertools.combinations(beside, 2), itertools.product(beside, in_vloop)
        ):
            (first, at), (second, behind) = sorted(pair, key=operator.itemgetter(1))
            tensors = {
                tensor
                for tensor in (first.tensors & second.tensors) - private
                if _Race.NEWER in racing(first, second, tensor, shifts={})
            }
            if not tensors:
                continue
            barriers = beside_or_in_the_vloop(first, at, second, behind)
            if not any(itertools.starmap(_stayed, barriers)):
                to_order.append((first, second, tensors))
            if not any(itertools.starmap(rely, barriers)):
                around.requests.append((at, behind))
        place(around.requests, around)

    def asked_for() -> Iterator[tuple[_Statement, _Statement, AbstractSet[str], bool]]:
        """The pairs of ``to_order``, as in ``left_out``."""
        across = {(id(pair[0].statement), id(pair[1].statement)) for pair in wraps}
        for first, second, tensors in to_order:
            yield first, second, tensors, (id(first), id(second)) in across

    refuse_parted(left_out)
    if ending and any(itertools.starmap(shows_such_a_store, to_order)):
        refuse_parted(asked_for())
        taken = [take_back_outer_barriers(block.items or []) for block in blocks]
        if of_elements and any(taken):
            # One of them can have kept such a pair in order, in a loop inside this nest.
            raise MasksBesideDimsRefused
        return
    # The pass expanding a placeholder rewrites the lane loop holding it.  A
    # placeholder inside a device loop of this nest (a leaf of its own, whose
    # lane loops were emitted and given their barriers with its body) leaves
    # this nest's statement lists as they are, so a barrier among them stays
    # where it is placed.  A BatchNorm in training whose one-channel tiles
    # loop over N * H * W (the statistics loop holds the reduction's
    # placeholder) reads its running statistics after that loop and writes
    # them back before the normalize loop, threads sharing a channel apart:
    #
    #     for tile_offset_1 in range(0, 3136, _BLOCK_SIZE_1):   # holds _helion_lane_reduce
    #         ...
    #     tmp72 = (in1.iterator + indices_0 * in1.layout.stride[0]).load()
    #     ...
    #     cute.arch.sync_threads()   # placed: no thread writes in1 before all read it
    #     (in1.iterator + indices_0 * in1.layout.stride[0]).store(cutlass.Float32(v_74))
    #
    # A dropout's ``_helion_uniform_gt(word, uniform, p)`` is replaced where it
    # stands, an expression (``lower_uniform_comparisons``): it moves no
    # statement either.
    rewritten = set().union(
        *(
            _structural_markers([leaf.statement.node])
            - (
                {_HELION_LANE_REDUCE_MARKER}
                if _lane_reduces_confined(leaf.statement.node)
                else set()
            )
            for leaf in leaves
        )
    )
    rewritten = {
        marker for marker in rewritten if not marker.startswith(_UNIFORM_GT_MARKER)
    }
    if rewritten:
        if not any(placed[id(block)] for block in blocks):
            return
        deferred = (outer_dims or not wrap_placed) and _defer_past_lane_reduces(
            items,
            scopes,
            blocks,
            rewritten,
            rename_groups,
            asked,
            later_root=later_root,
        )
        if not (deferred or outer_dims):
            raise _unplaced_barrier(rewritten)
        # (A barrier of this round that finds no place behind the reduction is left out.)
        refuse_parted(asked_for())
        return
    for block in blocks:
        for position in sorted(placed[id(block)]):
            log.debug("thread barrier placed %s", _describe(block, position))
        block.insert(placed[id(block)], older_placed[id(block)], asked)


_UNIFORM_GT_MARKER = "_helion_uniform_gt"


class MasksBesideDimsRefused(exc.Base):
    """The current root loop needs a barrier where none can stand, for a mask of
    ``loop_lengths.elements_beside_dims``.  ``generate_ast`` generates the kernel again
    without these masks in this loop."""


class LaterBarriersRefused(exc.Base):
    """The kernel is refused with the barriers of ``idle_threads.LaterThreadAxes`` in the
    root loops ``roots``.  ``generate_ast`` generates it again without those.

    No ``BackendUnsupported``: a caller of the barrier pass could go on without any
    barrier in the loop, as ``DeviceGridState.wrap_body`` does for a register tile."""

    def __init__(self, detail: str, roots: Collection[int]) -> None:
        super().__init__(detail)
        self.roots = frozenset(roots)


def _unplaced_barrier(markers: Iterable[str]) -> exc.BackendUnsupported:
    """The refusal of a race the barrier ordering it cannot be placed for, in
    a body whose ``markers`` a later pass rewrites."""
    return exc.BackendUnsupported(
        "cute",
        "threads sharing a tile axis race on a tensor in a body a later pass "
        f"rewrites ({', '.join(sorted(markers))}), where the barrier ordering "
        "them cannot be placed",
    )


def insert_deferred_barriers(body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` with a CTA barrier before each statement that holds a
    statement ``_defer_past_lane_reduces`` marked, once the persistent nest is
    expanded: the marked statement itself, or the guard around it (an owner
    guard, ``if thread_idx % 32 < 1: <store>``), in a statement list every
    thread of the CTA runs (the kernel's body, a device loop's or a
    CTA-uniform branch's).  A barrier there orders every access of the
    statement after every thread's earlier accesses, a marked device loop's
    or CTA-uniform branch's included.  A guard holds marked statements with
    no mark below them and no loop, beside register arithmetic only (an
    owner guard holds its store alone), so the pair's first access is never
    inside it.  Marks below a device loop or a CTA-uniform branch are
    visited in its body, after the barrier before the statement when it is
    marked too.  Marked statements in a row share one barrier when nothing
    between them may touch memory and none of them starts a pair of its own
    (``HELION_STARTS_A_PAIR_ATTR``).  A statement that one round (``_Round``) has marked
    gets its own behind one that only a later round has.  A
    mark anywhere else (inside a lane loop, under a branch a thread may skip
    other than in such a guard) is refused, as the barrier pass would have
    refused it before, or, if only the round for later axes has set it, as
    ``LaterBarriersRefused`` for its root loop.  One of the round for the outer dims
    of a tile (``_Round.OUTER``) is left out.

    All threads take the branches alike that pick a root loop or guard a phase, too::

        if pid_shared < 32:
            ...  # the first root loop

    But only marks of the two last rounds are visited there.  One of an older round is
    refused, as it was before there were such rounds."""

    def marked(node: ast.AST) -> bool:
        return any(
            getattr(sub, HELION_BARRIER_BEFORE_ATTR, False) for sub in ast.walk(node)
        )

    def own(stmt: ast.stmt) -> bool:
        return getattr(stmt, HELION_BARRIER_BEFORE_ATTR, False)

    def below(stmt: ast.stmt) -> list[ast.stmt]:
        return [
            child
            for child in ast.walk(stmt)
            if isinstance(child, ast.stmt) and child is not stmt
        ]

    def held(stmt: ast.stmt) -> bool:
        # A marked statement a guard may hold: no mark below it, no loop.
        return (
            own(stmt)
            and not any(marked(child) for child in below(stmt))
            and not any(
                isinstance(child, (ast.For, ast.While))
                for child in [stmt, *below(stmt)]
            )
        )

    def holder(stmt: ast.stmt) -> bool:
        return (
            isinstance(stmt, ast.If)
            and not getattr(stmt, HELION_BLOCK_UNIFORM_ATTR, False)
            and all(isinstance(child, ast.Pass) for child in stmt.orelse)
            and any(own(child) for child in stmt.body)
            and all(
                held(child) if marked(child) else _registers_only(child)
                for child in stmt.body
            )
        )

    phase_guards = {
        id(phase.guard)
        for stmt in body
        if isinstance(stmt, ast.For) and (phase := PersistentPhase.match(stmt))
    }

    def first_round(stmt: ast.stmt) -> int:
        """The first round that has marked something in ``stmt``."""
        return min(
            getattr(sub, HELION_BARRIER_ROUND_ATTR, _Round.OLDER)
            for sub in ast.walk(stmt)
            if getattr(sub, HELION_BARRIER_BEFORE_ATTR, False)
        )

    def visit(stmts: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        # The first round for whose statements a barrier fences what follows, if one does.
        fence: int | None = None
        for stmt in stmts:
            if not marked(stmt):
                # A barrier fences what follows until a statement that may
                # touch memory (arithmetic on registers does not).
                if is_barrier(stmt):
                    asked = getattr(stmt, HELION_BARRIER_ROUND_ATTR, _Round.OLDER)
                    fence = asked if asked >= _Round.LATER else _Round.OLDER
                elif not _registers_only(stmt):
                    fence = None
                result.append(stmt)
                continue
            # The barrier of a statement that a round has marked stays, also behind one
            # that only a later round has (``_Round``).
            asked = first_round(stmt)
            deeper = any(marked(child) for child in below(stmt))
            if own(stmt) or holder(stmt):
                if fence is None or fence > asked:
                    result.append(statement_from_string(f"{_BARRIER_CALL}()"))
                # The fence holds past a marked simple statement that starts
                # no pair of its own, and past a guard of such statements and
                # register arithmetic; not past a marked compound statement.
                fenced = (
                    holder(stmt)
                    or (
                        own(stmt)
                        and not isinstance(stmt, (ast.For, ast.While, ast.If, ast.With))
                    )
                ) and not any(
                    getattr(sub, HELION_STARTS_A_PAIR_ATTR, False)
                    for sub in ast.walk(stmt)
                )
                fence = asked if fenced else None
                if holder(stmt) or not deeper:
                    result.append(stmt)
                    continue
            # Marks below the statement: a device loop's body and a
            # CTA-uniform branch's run on every thread.
            fence = None
            if isinstance(stmt, ast.For) and not getattr(
                stmt, HELION_LANE_LOOP_VAR_ATTR, None
            ):
                stmt.body = visit(stmt.body)
            elif isinstance(stmt, ast.If) and (
                getattr(stmt, HELION_BLOCK_UNIFORM_ATTR, False)
                or (
                    asked >= _Round.LATER
                    and (selects_a_root_loop(stmt) or id(stmt) in phase_guards)
                )
            ):
                stmt.body = visit(stmt.body)
                stmt.orelse = visit(stmt.orelse)
            else:
                refusal = _unplaced_barrier({_HELION_LANE_REDUCE_MARKER})
                if asked < _Round.LATER:
                    raise refusal
                roots = {
                    getattr(sub, HELION_LATER_ROOT_ATTR)
                    for sub in ast.walk(stmt)
                    if getattr(sub, HELION_BARRIER_BEFORE_ATTR, False)
                    and getattr(sub, HELION_BARRIER_ROUND_ATTR) == _Round.LATER
                }
                if roots:
                    raise LaterBarriersRefused(str(refusal), roots) from refusal
            result.append(stmt)
        return result

    return visit(body)


def _registers_only(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` computes on registers alone: an assignment of names,
    constants and arithmetic, with no call but the scalar casts and
    ``cute.math`` functions (no load, store, subscript or other call)."""
    if not isinstance(stmt, ast.Assign):
        return False
    for node in ast.walk(stmt):
        if isinstance(node, ast.Subscript):
            return False
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if not (
                func.startswith("cute.math.")
                or (func.startswith("cutlass.") and func.count(".") == 1)
            ):
                return False
    return True


def take_back_outer_barriers(
    items: list[ast.AST] | list[ast.AST | LanePlacement],
) -> bool:
    """Take out of ``items`` what the round for the outer dims of a tile (``_Round.OUTER``) has placed or marked, and give the barriers of loads their tags back.  That round refuses nothing, so its barriers can go where one is not wanted.

    Returns whether there was any."""
    found = False
    bodies: list[list[Any]] = [items]
    for root in items:
        for node in ast.walk(root) if isinstance(root, ast.AST) else ():
            bodies += [
                body
                for name in ("body", "orelse")
                if isinstance(body := getattr(node, name, None), list)
            ]
    for body in bodies:
        kept = [
            item
            for item in body
            if not (isinstance(item, ast.AST) and is_outer_barrier(item))
        ]
        found = found or len(kept) < len(body)
        body[:] = kept
    for root in items:
        for node in ast.walk(root) if isinstance(root, ast.AST) else ():
            # (Only this round sets the first mark, also on what an earlier one has marked.)
            if hasattr(node, HELION_STARTS_A_PAIR_ATTR):
                delattr(node, HELION_STARTS_A_PAIR_ATTR)
            if getattr(node, HELION_BARRIER_ROUND_ATTR, None) is _Round.OUTER:
                found = True
                delattr(node, HELION_BARRIER_ROUND_ATTR)
                delattr(node, HELION_BARRIER_BEFORE_ATTR)
            if hasattr(node, _TAKEN_TAG_ATTR):
                found = True
                tag = getattr(node, _TAKEN_TAG_ATTR)
                setattr(node, HELION_RAW_BARRIER_TENSORS_ATTR, tag)
                delattr(node, _TAKEN_TAG_ATTR)
    return found


def _defer_past_lane_reduces(
    items: list[ast.AST | LanePlacement],
    scopes: Sequence[LaneScope],
    blocks: list[_Block],
    rewritten: set[str],
    rename_groups: Mapping[str, str],
    asked: _Round = _Round.NEWER,
    *,
    later_root: int | None = None,
) -> bool:
    """Defer the barriers a persistent lane nest needs past its reductions.

    A persistent nest's lane loop holds its own ``_helion_lane_reduce``
    placeholders, so ``split_lane_loop_reductions`` rewrites the loop a
    barrier would sit in (``_split_one_lane_loop``): the accumulate passes
    before the last reduction run the backward slice of the reductions'
    inputs (with the loop's carries and early stores); every statement it
    keeps runs again after the reductions, the lane-invariant ones once in
    the nest (the tail) in their order, the lane-dependent ones in a consume
    pass after the tail (a producer the accumulate pass holds is re-run
    there, ``_rerun_copy``).  A tail statement that must follow a consumed
    statement (``_depends``: a register it reads, a tensor one writes and
    the other touches) is emitted after the consume pass instead, with every
    later tail statement that must follow it
    (``_lane_invariant_tail_after_consume``).  A BatchNorm in training reads
    its running statistics and writes them back in place, threads sharing a
    channel apart:

        for synthetic_lane_1 in range(49):
            ...
            tmp17 = in1[indices_0].load()      # every thread reads
            tmp3 = _helion_lane_reduce(v_10, 'sum', ...)
            ...
            in1[indices_0].store(v_26)         # and writes back

    which the expansion emits as the reductions, then the tail:

        tmp3 = warp_reduction_sum(tmp3_lane_acc, ...)
        ...
        tmp17 = in1[indices_0].load()
        ...
        if thread_idx % 32 < 1:                # one writer per group
            in1[indices_0].store(v_26)

    Each pair a barrier must separate (``_Block.requests``) is deferred when
    its second statement is lane-invariant and follows the last placeholder
    of the lane loop, so it runs after the reductions, in the tail or after
    the consume pass, and its first statement precedes the last placeholder
    or is lane-invariant.  The first then runs before the second after the
    expansion, as before it: in an accumulate pass, before the reductions;
    in the tail, before the second (the tail keeps its order, and a first
    emitted after the consume pass takes the second with it); or in the consume
    pass (a lane-dependent first, or a re-run copy of it), which the second
    follows since the pair touches one tensor and one of them writes it.
    Any other pair (a lane-dependent first after the last placeholder, a
    lane-dependent second) keeps the refusal.  A statement is
    lane-invariant as the split decides it: it reads or binds none of
    the loop's coordinates (its lane, the names its scope defines and every
    name the nest computes from them, ``_runs_per_lane``) and keeps
    its effect run once (``runs_once_outside_lane``).  The second statement
    is marked (``HELION_BARRIER_BEFORE_ATTR``), and
    ``insert_deferred_barriers`` puts a CTA barrier before the statement of
    the expanded nest holding it, in a list every thread runs: every
    thread's first access then precedes every thread's second.  A pair whose
    first is itself the second of a pair is not deferred (a leader's atomic
    that the other threads then read).  False,
    and nothing marked, unless every barrier the nest needs defers so, in a
    lane loop of the nest whose only placeholders are lane reductions; a
    barrier between the iterations of a device loop (a wrap) is the
    caller's to refuse.  The last round (``_Round.OUTER``) defers those that it can,
    and leaves out the others.  It takes a first that is a second, too, and
    marks it (``HELION_STARTS_A_PAIR_ATTR``), so that its pair gets a barrier of
    its own."""
    if rewritten != {_HELION_LANE_REDUCE_MARKER}:
        return False
    lane_vars = {
        id(item.items): item.lane_var
        for item in items
        if isinstance(item, LanePlacement)
    }
    scope_names = {scope.lane_var: scope.names for scope in scopes}
    all_or_none = asked is not _Round.OUTER
    marks: dict[int, tuple[ast.AST, _Round]] = {}
    starts: list[ast.AST] = []
    for block in blocks:
        separated = [*block.existing]
        pending = [
            (after, before)
            for after, before in block.requests
            if not any(after < barrier <= before for barrier in separated)
        ]
        if not pending:
            continue
        stmts = block.items or []
        lane_var = None if block.items is None else lane_vars.get(id(block.items))
        markers = [
            index
            for index, item in enumerate(stmts)
            if isinstance(item, ast.AST)
            and _HELION_LANE_REDUCE_MARKER in _structural_markers([item])
        ]
        if lane_var is None or block.divergent or not markers:
            if all_or_none:
                return False
            continue
        last = markers[-1]
        runs_per_lane = _runs_per_lane(
            (
                item
                for item in stmts
                if isinstance(item, ast.AST)
                and _is_lane_reduce_marker_assign(item) is None
            ),
            {lane_var, *scope_names.get(lane_var, ())},
            rename_groups,
        )

        def invariant(
            item: ast.AST | LanePlacement,
            lane: str = lane_var,
            runs_per_lane: Callable[[ast.AST], bool] = runs_per_lane,
        ) -> bool:
            return (
                isinstance(item, ast.stmt)
                and not runs_per_lane(item)
                and runs_once_outside_lane(item, lane)
            )

        # (A run that knows an outer dim can miss the pair for which an earlier one has
        # marked a statement.)
        seconds = {before for _after, before in pending} | {
            index
            for index, item in enumerate(stmts)
            if getattr(item, HELION_BARRIER_BEFORE_ATTR, False)
        }
        for after, before in pending:
            first, second = stmts[after], stmts[before]
            if (
                before <= last
                or not invariant(second)
                or not (after < last or invariant(first))
                or (all_or_none and after in seconds)
            ):
                if all_or_none:
                    return False
                continue
            assert isinstance(second, ast.AST)
            if after in seconds:
                assert isinstance(first, ast.AST)
                starts.append(first)
            older = asked is _Round.NEWER and (after, before) in block.older_requests
            first_asked = _Round.OLDER if older else asked
            _, earlier = marks.get(id(second), (second, first_asked))
            marks[id(second)] = second, min(first_asked, earlier)
    # (What an earlier run has marked keeps its round.)
    new = [
        (node, first_asked)
        for node, first_asked in marks.values()
        if not getattr(node, HELION_BARRIER_BEFORE_ATTR, False)
    ]
    for node in starts:
        setattr(node, HELION_STARTS_A_PAIR_ATTR, True)
    for node, first_asked in new:
        setattr(node, HELION_BARRIER_BEFORE_ATTR, True)
        setattr(node, HELION_BARRIER_ROUND_ATTR, first_asked)
        setattr(node, HELION_LATER_ROOT_ATTR, later_root)
    return True


def _runs_per_lane(
    statements: Iterable[ast.AST],
    seeds: Iterable[str],
    rename_groups: Mapping[str, str],
) -> Callable[[ast.AST], bool]:
    """Whether the reduction split runs one of ``statements`` once per lane of the loop that gives ``seeds`` another value in each lane.

    ``statements`` leaves out the reductions over that loop, whose results are one
    value for all of its lanes.
    """
    from .split import _is_lane_varying_statement
    from .split import _lane_varying_names

    body = [*statements]
    varying = {
        seed: _lane_varying_names(body, seed, rename_groups, beside=True)
        for seed in seeds
    }
    return lambda statement: any(
        _is_lane_varying_statement(statement, seed, names, rename_groups)
        for seed, names in varying.items()
    )


def _lane_reduces_confined(node: ast.AST) -> bool:
    """Whether ``node``, a compound leaf of the nest (a device loop), holds
    each of its ``_helion_lane_reduce`` placeholders as a marker owned by a
    lane loop of its own: the pass expanding one
    (``split_lane_loop_reductions``) rewrites that owner and nothing around
    the leaf.  An unowned marker, or one whose owner is a lane loop of the
    nest outside the leaf, does not count."""
    if not isinstance(node, (ast.For, ast.While, ast.With)):
        return False

    def marker_calls(parent: ast.AST) -> int:
        return sum(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == _HELION_LANE_REDUCE_MARKER
            for sub in ast.walk(parent)
        )

    def confined(parent: ast.AST, lanes: tuple[str, ...]) -> bool:
        lane_var = getattr(parent, HELION_LANE_LOOP_VAR_ATTR, None)
        if (
            isinstance(parent, ast.For)
            and isinstance(parent.target, ast.Name)
            and parent.target.id == lane_var
        ):
            lanes = (*lanes, parent.target.id)
        if marker_calls(parent) == 0:
            return True
        marker = _is_lane_reduce_marker_assign(parent)
        if marker is not None:
            return (
                marker_calls(parent) == 1
                and marker.owner_lane is not None
                and marker.owner_lane in lanes
            )
        if not isinstance(parent, (ast.stmt, ast.mod)) or isinstance(
            parent, (ast.Assign, ast.Expr, ast.AugAssign, ast.AnnAssign, ast.Return)
        ):
            # A marker call that is no marker assignment.
            return False
        return all(confined(child, lanes) for child in ast.iter_child_nodes(parent))

    return confined(node, ())


_THREAD_REDUCTION_HELPERS = ("_cute_grouped_reduce", "warp_reduction")


def _combined_reduction(node: ast.AST) -> bool:
    """Whether ``node`` assigns a reduction combined over its threads, and nothing else.

    A ``_helion_lane_reduce`` marker, or a grouped or warp reduction helper,
    either possibly under a cast: each gives every thread of its group the
    group's result.
    """
    if _is_lane_reduce_marker_assign(node) is not None:
        return True
    if not isinstance(node, ast.Assign):
        return False
    value = node.value
    if (
        isinstance(value, ast.Call)
        and ast.unparse(value.func).startswith("cutlass.")
        and len(value.args) == 1
        and not value.keywords
    ):
        value = value.args[0]
    return isinstance(value, ast.Call) and (
        ast.unparse(value.func).rsplit(".", 1)[-1].startswith(_THREAD_REDUCTION_HELPERS)
    )


def _reduced_thread_axes(
    statements: Sequence[_Statement],
    parts: Sequence[tuple[_Statement, list[_Statement]]],
    everything: Sequence[_Statement],
    guided: Sequence[_Statement],
    axis_reads: Sequence[set[int]],
) -> dict[int, set[int]]:
    """Per statement (by ``id``), the thread axes its values vary along once its reductions are combined.

    For ``add_thread_barriers`` in a body the reduction split rewrites: the
    result of a reduction combined over its threads (``_combined_reduction``)
    is one value on every thread of the reduction's group, and a store's
    index covers every axis its value still varies along, so the result is
    taken to read no thread coordinate.  Unlike the statements' ``thread_axes``
    the masks count: a thread a mask skips writes nothing.  A compound
    statement takes its simple statements' axes.  ``guided`` and ``axis_reads``
    are ``everything`` and its thread axes with the tests that decide the values.
    """
    cut = [
        dataclasses.replace(statement, reads=frozenset())
        if _combined_reduction(statement.node)
        else statement
        for statement in guided
    ]
    axes = {
        id(statement): dependence
        for statement, dependence in zip(
            everything,
            _propagate_dependence(cut, [*map(set, axis_reads)], frozenset()),
            strict=True,
        )
    }
    for statement, analyzed in parts:
        axes[id(statement)] = set().union(*(axes[id(piece)] for piece in analyzed))
    for statement in statements:
        axes.setdefault(id(statement), set())
    return axes


def _describe(block: _Block, position: int) -> str:
    """Where a barrier at child ``position`` of ``block`` goes, for the log."""
    if block.placement is not None:
        return f"in the wrapper of {block.placement.lane_var} before child {position}"
    assert block.items is not None
    if position >= len(block.items):
        return "closing the statement list"
    item = block.items[position]
    if isinstance(item, LanePlacement):
        return f"before the lane loop of {item.lane_var}"
    return f"before {ast.unparse(item).splitlines()[0][:80]!r}"
