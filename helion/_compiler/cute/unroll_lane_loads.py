"""Trace-time lane unrolling with every unrolled lane's loads issued first.

A synthetic lane loop (``DeviceGridState.wrap_body`` for a grid axis, the
device-loop body for a ``hl.tile`` axis inside the kernel, and the lanes of
a looped reduction's chunk or of a persistent reduction row) walks a
thread's elements of one axis one at a time, and the CuTe DSL lowers its
``range(N)`` to an ``scf.for``::

    for lane_0 in range(N):
        indices_0 = tile_offset_0 + cutlass.Int32(lane_0)
        idxs = (indices.iterator + ...).load()
        for lane_1 in range(1):                       # vector partition of another axis
            lane_base_1 = ...
            _tile_unroll_vec_1_0 = cute.arch.load(..., V)
            for vec_lane_1 in cutlass.range_constexpr(V):
                ...compute...
                cute.arch.atomic_add(...)

Lane ``n + 1``'s loads issue after lane ``n``'s compute and memory effects,
so a memory-bound body serializes one DRAM round trip per lane with a single
load in flight per thread.  With ``cute_lane_unroll = U`` this pass unrolls
``U`` consecutive lanes at trace time and issues all of their loads before
the first of them computes::

    _lane_unroll_loads_0_0 = []
    _lane_unroll_loads_0_1 = []
    for lane_0 in cutlass.range_constexpr(N):  # U == N here
        indices_0 = tile_offset_0 + cutlass.Int32(lane_0)
        idxs = (indices.iterator + ...).load()
        _lane_unroll_loads_0_0.append(idxs)
        for lane_1 in cutlass.range_constexpr(1):
            lane_base_1 = ...
            _tile_unroll_vec_1_0 = cute.arch.load(..., V)
            _lane_unroll_loads_0_1.append(_tile_unroll_vec_1_0)
    for lane_0 in cutlass.range_constexpr(N):
        indices_0 = tile_offset_0 + cutlass.Int32(lane_0)
        idxs = _lane_unroll_loads_0_0[lane_0]
        for lane_1 in cutlass.range_constexpr(1):
            lane_base_1 = ...
            _tile_unroll_vec_1_0 = _lane_unroll_loads_0_1[lane_0 * 1 + lane_1]
            for vec_lane_1 in cutlass.range_constexpr(V):
                ...

When ``U < N`` the two constexpr loops sit inside a rolled ``range(N // U)``
loop and the lane index is ``outer * U + inner``.  The trace-time Python
lists only name SSA values; the DSL sees ``U`` independent loads followed by
the compute, which is the order the tile program gives them (a tile load
precedes everything after it for the whole tile, so lane ``n + 1``'s load
moving above lane ``n``'s atomic is the program's order, not a reordering).

A looped reduction's lane computes its vector in a constexpr V-loop
(``HELION_REDUCTION_VLOOP_ATTR``) whose loads before its first memory effect
are tile loads of the chunk, which the program issues before the chunk's
stores: that V-loop is one more level, its element loads moving one copy
per element.

Only loads that precede the body's first memory effect in program order
move (a load after a store or atomic keeps its place, since the tile program
issues it after that effect for every element), together with the pure index
arithmetic they need, which is re-derived in the compute phase.  A V-loop
nested in the body is one more level: its trips are trace-time copies
already, but a scalar load in it (a vector axis that is not the loaded
tensor's contiguous dim, such as a transposed tile's rows) issues after the
previous trip's stores, so its leading loads move into the load phase like a
nested lane loop's.  A nest whose V-loop stores or atomically updates after
such a load takes the split even when its lane loop has a single trip or
cannot be unrolled further (a factor of 1: the lane loop stays rolled around
the two phases).  When the V-loop's copies break the unroll's bounds, the
V-loop stays in place, a statement with memory effects, and the loads ahead
of it still move.  A statement moves only when every name it reads is
defined outside the loop, is a lane variable, or is defined exactly once in
the loop by a statement that moved before it, and when its own name is not
read earlier in the lane body: a loop-carried value or a name defined twice by
then (also in a branch: ``if k > 0: at = at + 3``, ahead of the load ``x[at]``)
pins its readers, and a loop-carried name's assignment keeps its place (in
the load phase it would leave the last lane's value where the lane reads
the carried one).
A lane whose loads are packets under a guard (the arm that
``affine_vector_io`` gives the complete fragments of a lane, beside the
element loop of the others) issues them inside the branch, after the lane
before it stored::

    for lane_1 in range(2):
        lane_base_1 = ...
        if lane_base_1 < 25088 and ...:
            _helion_affine_load = cute.arch.load(x.iterator + ..., V)
            ...compute...
            _cute_store_u16_vec(out.iterator + ..., values)
        else:
            ...element loop...

The packets that lead such a branch move into the load phase too, each as
the predicated load of its guard (``masked_packet_load``: zeros and no
memory access where the guard is false), and the branch reads them back
from their lists (``_Planner._guarded_packets``).  The load phase then
evaluates the guard and the packets' addresses for every lane, whatever the
guard says, so both must be defined for any values of their names
(``_defined_everywhere``): register arithmetic without a load, whose
integer conversions convert integers and whose divisors are positive
constants.  A guard or an address that is not keeps its packet where it
is, and so do: a packet that is no load of one tensor argument of the
kernel (a predicated packet loads global memory); one without a predicated
form (a hinted helper's, a cache keyword that is no hint, a carrier the
emitters do not predicate) or with fp16 lanes (ptxas misreads an fp16 lane
of a predicated packet); one behind another statement of its branch; and
one whose guard or address reads, itself or through the statements that
move with it, a name the final rename merges with another (such a name may
be carried from lane to lane), or whose own name the rename merges with
another; and one whose guard or address reads, through the statements that
move with it, a value that is not defined for every lane as they are (an
element of a list or of a register tensor, which another name may write:
``_Planner._moves_an_undefined_read``).  A loop's counter counts as written
by its loop, so a guard, an address or a load that reads one outside the
loop keeps its place.  The load phase binds a packet it moves to a name of
its own, so
the packet's name is bound under its branch alone, as in the kernel, and a
statement behind the branch that reads it keeps its place.  A caller names
the tensor arguments and the rename (``GuardedPackets``); without them (a
binding whose code an unversioned AOT bundle may hold, whose standalone
export takes no predicated-load helper; a kernel whose stored tensors are
not proven apart for every call, or whose name is a packet helper's:
``passes.pipeline._guarded_packets_lead``), and in a lane loop that holds a
loop a cross-lane fold must unroll, every packet stays.  The knob declines
a nest in which its unroll would leave such a loop rolled (one behind a
memory effect of the lane body, which is no level of the plan): the
rewritten nest is not visited again, and the fold would reject the config.
A one-thread tile's rows that run as a serial loop under a vector row
(``lane_loops/tile_trips.py``) are such a lane loop too: the packets of the
vector row's lanes sit in its body ahead of the row's reductions, so the
unroll issues the loads of ``U`` rows before the first of them reduces.
Bodies still holding ``_helion_*`` compiler markers, reversed lane loops and
already-constexpr lane loops are left alone, and so is a body holding any loop
the trace keeps rolled other than a lane loop and a loop of one trip (a looped
reduction's sweep, a serial scan's fallback loop, an inner ``hl.tile`` loop
of several tiles), which every copy would repeat; the copies the knob asks
for trace at most ``_MAX_UNROLLED_STATEMENTS`` statements (``_trace_size``).
A lane loop that a vectorized reduction's cross-lane fold must fully unroll
skips the rolled-loop check: a body holding a rolled loop has no statement
bound then, only the lane bound (loads first when that form applies, in
place otherwise, ``_force_constexpr``).
The pass reports whether it fired so the caller can regenerate with the knob
off when it did not (``LaneUnrollNotApplied`` in ``generate_ast``): the knob
alone never changes the code.
"""

from __future__ import annotations

import ast
from collections import Counter
import dataclasses
from typing import TYPE_CHECKING

from ... import exc
from ...autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from ...runtime.config import Config
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ..ast_read_writes import HELION_VEC_LANE_OF_ATTR
from ..ast_read_writes import ReadWrites
from ..ast_read_writes import binding_names
from ..ast_read_writes import binding_targets
from ._ast_pass_utils import COMPARISON_CALLS
from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import is_constexpr_range
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import merged_names
from .affine_vector_io import AFFINE_PACKET_NAME
from .affine_vector_io import _nonzero_constant
from .cache_policy_loads import _CUTE_CACHE_LOAD_HELPER_NAMES
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPER_NAMES
from .cache_policy_loads import MASKED_PACKET_LOAD_HELPERS
from .fuse_two_pass_loads import _range_bounds
from .fuse_two_pass_loads import _tensor_arg_roots
from .fuse_two_pass_loads import _trip_count_for
from .lane_loops.markers import HELION_REDUCTION_VLOOP_ATTR
from .lane_loops.markers import _literal_range_trips
from .lane_loops.owner_guards import _memory_write_calls
from .lane_loops.statements import contains_compiler_marker
from .lane_loops.tile_trips import HELION_TILE_TRIP_ATTR
from .packet_access import match_packet_access
from .packet_access import render_masked_packet_load
from .scalar_integer import _INTEGER_CASTS
from .scalar_integer import _integer_expression
from .scalar_policy_loads import is_extended_scalar_load
from .scalar_policy_loads import scalar_load_policy
from .smem_footprint import _CUTLASS_TYPE_BYTES

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping

_LIST_PREFIX = "_lane_unroll_loads_"


class LaneUnrollNotApplied(exc.Base):
    """``cute_lane_unroll`` named a lane unroll but no lane loop took it.

    The knob must not change the code by itself, so ``generate_ast`` generates
    the kernel again with the knob off (``lane_unroll_off_config``).  An
    ``exc.Base`` so the statement visitor propagates it unwrapped.
    """


def lane_unroll_off_config(config: Config) -> Config:
    """``config`` with the lane unroll off."""
    return Config.from_dict({**config.config, "cute_lane_unroll": 1})


# Trace-time copies of one lane body (unroll factor times the extents of the
# nested lane loops it hoists from) beyond which the pass declines; the
# loads-first split of ``cute/split_lane_loads.py`` shares the bound.
_MAX_UNROLLED_LANES = 64
# Vector packets a thread holds live across the load phase: the unroll
# factor times the packets one lane body loads, each trip of a nested lane
# loop it hoists from included.  Every hoisted packet stays in
# registers until its lane computes: rope's 16-head lane with two 16-byte
# packets per head unrolled 16 ways held 32 packets and cost 206 registers
# per thread (12% of the SM's warps active, 8-10% slower than Triton under a
# cold L2), while 8 ways (16 packets) was the fastest layout measured.
# Larger knob values saturate here instead of spilling; scalar loads (a
# gathered row index) do not count.  Nor do the packets the affine vectorizer
# loads in place of a V-loop's element loads (``AFFINE_PACKET_NAME``): they
# hold the registers of the element loads they replace, which never counted,
# so vectorizing an operand leaves the unroll where its element loads had it
# (the packets that lead a guarded branch are such packets: the V-loop of
# element loads they replace was a level whose loads moved uncounted).
# A channels-last BatchNorm normalize (four per-channel operands read at
# ``flat % C``: 8 such packets per lane beside the input's one) unrolled 8
# ways ran as fast as its element loads at 8 ways (6.4 us), while counting
# them cut the unroll to 4 ways (7.2 us) or, at 4 lanes per thread, declined
# it (25.4 -> 34.8 us).
_MAX_LIVE_PACKETS = 16
# Statements the trace-time copies of a lane body emit (the copies times the
# ``_trace_size`` of one); the loads-first split and the forced full unroll
# of a cross-lane fold (``_force_constexpr``) share the bound.  What an
# element costs varies far more than the element count: the split of a
# 15-input BatchNorm-inference body (12 gathered per-channel loads and 3 rsqrt
# per element, 429 statements per 8-element lane) compiled for 7 s at 16
# lanes, 38 s at 32 and 253 s (8 GB) at 64, a 1-input scale at 64 lanes (2752
# statements) for 0.3 s.  The split measures a lane body without its lane base
# and hoisted ``_tile_unroll_vec_*`` loads, which its two phases trace again
# (``split_lane_loads``); the knob measures the whole body, so a body near the
# bound can pass the split's count and fail the knob's.
_MAX_UNROLLED_STATEMENTS = 8192


def _trace_size(
    statements: Iterable[ast.AST], constexpr_values: Mapping[str, int] | None = None
) -> int | None:
    """The statements one trace of ``statements`` emits, each once per trip
    of the ``cutlass.range_constexpr`` loops around it.  A lane loop counts
    its trips too, whether the trace unrolls it or not: one left rolled is
    counted as unrolled, an overcount on the safe side, and its body is the
    per-element work of another tile axis, not a loop with traffic of its own.
    So does a rolled loop of one trip (or none), its static bounds resolved
    through ``constexpr_values``: an inner ``hl.tile`` loop whose block covers
    its extent runs once, as straight-line code would.  A ``range_constexpr``
    whose bound the trace reads (``cute.size(frag)``) counts once, an
    undercount: the trace unrolls it, but its trips are not known here.

    ``None`` when any other loop sits among them: a ``while`` or a ``for`` the
    trace keeps rolled (a looped reduction's sweep, a serial scan's fallback
    loop, an inner ``hl.tile`` loop of several tiles).  Every copy of a lane
    body repeats such a loop as an ``scf.for`` of its own at a cost its
    statements do not show (two sweeps per row over 8-wide chunks with
    register-prefetched reloads compiled for 15 s at 64 copies and 106 s at
    256), while the loads a copy issues first are a few per-lane operands next
    to the loop's own traffic, so neither pass copies it.  Declining a loop
    of a few trips the same way is a compile-time safeguard; its speed was
    not measured.  A loop's trips are counted one way for every kind
    (``_loop_trips``).
    """
    size = 0
    for statement in statements:
        trips = 1
        if isinstance(statement, ast.While):
            return None
        if isinstance(statement, ast.For):
            loop_trips = _loop_trips(statement, constexpr_values)
            if is_constexpr_range(statement):
                # A bound read at trace time (``cute.size(...)``) counts once.
                trips = 1 if loop_trips is None else loop_trips
            elif _is_lane_loop(statement) and loop_trips is not None:
                trips = loop_trips
            elif not _runs_once(statement, loop_trips):
                return None
        nested = [
            node
            for node in ast.iter_child_nodes(statement)
            if isinstance(node, ast.stmt)
        ]
        inner = _trace_size(nested, constexpr_values)
        if inner is None:
            return None
        size += 1 + trips * inner
    return size


def _loop_trips(
    loop: ast.For, constexpr_values: Mapping[str, int] | None
) -> int | None:
    """The trips of a ``for`` over ``range`` or ``cutlass.range_constexpr``:
    by its literal bounds, any step (``range(N - 1, -1, -1)`` included), else
    by bounds resolved through ``constexpr_values`` (names, through
    ``cutlass.Int32`` casts, and a positive step); ``None`` otherwise."""
    literal = _literal_range_trips(loop)
    if literal is not None:
        return literal
    bounds = _range_bounds(loop.iter)
    if bounds is None:
        return None
    return _trip_count_for(*bounds, dict(constexpr_values or {}))


def _runs_once(loop: ast.For, trips: int | None) -> bool:
    """Whether a ``for`` of ``trips`` trips (``_loop_trips``) runs at most
    once: an ``else`` clause or an unknown count says no."""
    return not loop.orelse and trips is not None and trips <= 1


def _vloop_extent(stmt: ast.AST) -> int | None:
    """The extent of a tile V-loop (a ``cutlass.range_constexpr(V)``,
    ``V >= 2``, that a ``VecLaneWrapper`` tags with the lane loop around it,
    ``HELION_VEC_LANE_OF_ATTR``), else ``None``.  A persistent reduction's
    V-loop is its own lane loop (the tag names its own variable) and is no
    such level, nor is a V-loop an earlier pass rebuilt without the tag (the
    per-lane fold of ``hoist_warp_reduce``)."""
    extent = loop_extent(stmt, kinds=("constexpr",), minimum=2)
    if extent is None:
        return None
    lane = getattr(stmt, HELION_VEC_LANE_OF_ATTR, None)
    target = stmt.target  # type: ignore[attr-defined]
    return extent if lane is not None and lane != target.id else None


def _ascending_range_extent(loop: ast.AST) -> int | None:
    """``for <name> in range(<int>)`` -> the extent; ``None`` for anything else."""
    return loop_extent(loop, kinds=("range",), minimum=1)


def _lane_loop_var(stmt: ast.AST) -> str | None:
    """The lane variable of a lane loop, or of a one-thread tile's rows that
    run as a serial loop under a vector row (``lane_loops/tile_trips.py``):
    a thread walks them one after another just the same."""
    if not isinstance(stmt, ast.For):
        return None
    return getattr(stmt, HELION_LANE_LOOP_VAR_ATTR, None) or getattr(
        stmt, HELION_TILE_TRIP_ATTR, None
    )


def _is_lane_loop(stmt: ast.AST) -> bool:
    return bool(_lane_loop_var(stmt))


def _calls(node: ast.AST) -> list[ast.Call]:
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def _is_load_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "load":
        return True
    name = ast.unparse(func)
    return (
        name == "cute.arch.load"
        or name in _CUTE_CACHE_LOAD_HELPER_NAMES
        or name in MASKED_PACKET_LOAD_HELPER_NAMES
    )


def _is_packet_load(stmt: ast.AST) -> bool:
    """Whether the hoisted statement loads a vector packet (not a scalar):
    a plain, L2-hinted or predicated packet form."""
    return any(
        (access := match_packet_access(call)) is not None
        and access.kind in ("packet", "hinted_packet", "masked_packet")
        for call in _calls(stmt)
    )


def _has_extended_scalar_load(loop: ast.For) -> bool:
    """Whether the body loads a scalar through a hinted ``cute.arch.load``
    that reaches NVVM as an extended load (``is_extended_scalar_load``).

    The CuTe DSL's compiler aborts (a native abort, no diagnostic) on the
    trace-time unrolled form of a body holding such loads: the SDK's
    load/store vectorizer groups the extended loads with ordinary ones.  The
    unroll declines such a body and keeps the knob-off code.  The 4- and
    8-byte scalar hints are no such loads: ``lower_scalar_policy_loads``
    spells them as exact-policy PTX, which the vectorizer leaves alone.
    """
    return any(is_extended_scalar_load(call) for call in _calls(loop))


def _has_lowered_scalar_load(loop: ast.For) -> bool:
    """Whether the body holds a hinted 4- or 8-byte scalar load, one that
    ``lower_scalar_policy_loads`` spells as exact-policy PTX
    (``scalar_load_policy``)."""
    return any(scalar_load_policy(call) is not None for call in _calls(loop))


def _is_effect_free(node: ast.AST) -> bool:
    """Whether every call in ``node`` is a proven pure computation or a load."""
    return all(
        _is_proven_relocatable_call(call, allow_load=True) for call in _calls(node)
    )


def _candidate_target(stmt: ast.AST) -> str | None:
    """The name a plain single-target assignment binds, when its right-hand
    side is register arithmetic and loads only."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and _is_effect_free(stmt.value)
    ):
        return stmt.targets[0].id
    return None


def _nested_level(stmt: ast.AST, vloops: bool) -> tuple[int, bool] | None:
    """``(extent, tile V-loop)`` of a statement the planner takes as one
    more level, else ``None``: a nested lane loop; a tile V-loop
    (``_vloop_extent``, when ``vloops``), whose scalar loads issue after the
    previous trip's stores; or a looped reduction's V-loop
    (``HELION_REDUCTION_VLOOP_ATTR``), whose loads before its first memory
    effect are tile loads of the chunk too.  A V-loop's loads move one copy
    per element."""
    if getattr(stmt, HELION_REDUCTION_VLOOP_ATTR, False):
        extent = loop_extent(stmt, kinds=("constexpr",))
        return None if extent is None else (extent, False)
    if vloops and (extent := _vloop_extent(stmt)) is not None:
        return extent, True
    if _is_lane_loop(stmt) and (extent := _ascending_range_extent(stmt)) is not None:
        return extent, False
    return None


# The carriers of the packets whose lanes load predicated: 16-bit words of
# bf16 lanes (``_reads_bf16_lanes``; not fp16) and 32-bit words, the dtypes
# the emitters predicate (``emitters.lane_packets.PREDICATED_LANE_DTYPES``).
_PREDICATED_CARRIERS = frozenset(("cutlass.Uint16", "cutlass.Uint32"))
_LAUNCH_COORDINATES = frozenset(("cute.arch.thread_idx", "cute.arch.block_idx"))
# The loops whose counter is an integer whatever their bounds.
_COUNTED_LOOPS = frozenset(("range", "cutlass.range_constexpr"))


def _integer_names(body: list[ast.stmt]) -> frozenset[str]:
    """The names of ``body`` that hold an integer wherever it binds them: the
    counter of a ``range`` or ``cutlass.range_constexpr`` loop, and a name
    whose every binding is a plain assignment of integer arithmetic over such
    names (``scalar_integer._integer_expression``).  A name bound any other
    way (a tuple target, a loop over another iterator) is none."""
    bindings: dict[str, list[ast.expr | None]] = {}
    counters: set[str] = set()
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) in _COUNTED_LOOPS
        ):
            counters.add(node.target.id)
            continue
        plain = (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        )
        # ``binding_targets``: a generated target may lack Store context.
        for target in binding_targets(node):
            if isinstance(target, ast.Name):
                value = node.value if plain else None  # type: ignore[attr-defined]
                bindings.setdefault(target.id, []).append(value)
        if isinstance(node, (ast.With, ast.Try)):
            for name in binding_names(node):
                bindings.setdefault(name, []).append(None)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = (alias.asname or alias.name).split(".")[0]
                bindings.setdefault(bound, []).append(None)
        if isinstance(node, ast.ExceptHandler) and node.name is not None:
            bindings.setdefault(node.name, []).append(None)
    known = {name for name in counters if name not in bindings}
    grew = True
    while grew:
        grew = False
        for name, values in bindings.items():
            if name in known or name in counters:
                continue
            if all(
                value is not None and _integer_expression(value, "", known)
                for value in values
            ):
                known.add(name)
                grew = True
    return frozenset(known)


def _defined_everywhere(node: ast.expr, integers: frozenset[str]) -> bool:
    """Whether ``node`` (a guard, or the address of a packet under it) can be
    evaluated whatever its names hold, as the load phase evaluates it for a
    lane whose guard is false: names, numbers, sums, differences and
    products; comparisons and their conjunctions; a quotient or a remainder
    by a positive constant (``affine_vector_io._nonzero_constant``: one the
    conversion around it holds); an integer conversion of integer arithmetic over
    names that hold integers (``integers``: the conversion of a float that
    the guard keeps finite is none); a tensor's iterator and strides and the
    coordinates of the thread and the block.  No load, and no other call."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, bool)
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.BoolOp):
        return all(_defined_everywhere(value, integers) for value in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.Not, ast.UAdd, ast.USub)
    ):
        return _defined_everywhere(node.operand, integers)
    if isinstance(node, ast.Compare):
        return all(
            _defined_everywhere(value, integers)
            for value in (node.left, *node.comparators)
        )
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            return _defined_everywhere(node.left, integers) and _defined_everywhere(
                node.right, integers
            )
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            return _defined_everywhere(node.left, integers) and _nonzero_constant(
                node.right
            )
        return False
    if isinstance(node, ast.Attribute):
        return node.attr == "iterator" and isinstance(node.value, ast.Name)
    if isinstance(node, ast.Subscript):
        index = node.slice
        if not (isinstance(index, ast.Constant) and type(index.value) is int):
            return False
        value = node.value
        if isinstance(value, ast.Call):
            return (
                ast.unparse(value.func) in _LAUNCH_COORDINATES
                and not value.args
                and not value.keywords
                and 0 <= index.value < 3
            )
        return (
            isinstance(value, ast.Attribute)
            and value.attr == "stride"
            and isinstance(value.value, ast.Attribute)
            and value.value.attr == "layout"
            and isinstance(value.value.value, ast.Name)
        )
    if isinstance(node, ast.Call) and not node.keywords:
        path = ast.unparse(node.func)
        if path in _INTEGER_CASTS and len(node.args) == 1:
            return _integer_expression(
                node.args[0], "", integers
            ) and _defined_everywhere(node.args[0], integers)
        if path == "_cute_python_mod" and len(node.args) == 2:
            return _defined_everywhere(node.args[0], integers) and _nonzero_constant(
                node.args[1]
            )
        if path in COMPARISON_CALLS:
            return all(_defined_everywhere(value, integers) for value in node.args)
    return False


def _predicated_packet(stmt: ast.Assign, guard: ast.expr) -> str | None:
    """The load of the packet of ``stmt`` under ``guard`` instead
    (``_cute_load_vNb_if(pointer, guard, type[, hint])``: zeros, and no
    memory access, where the guard is false), or None when the
    packet has no such form: a load that is no plain ``cute.arch.load`` of a
    vector type, a carrier the emitters do not predicate
    (``_PREDICATED_CARRIERS``), a keyword that is no cache hint, or a size
    without a predicated helper."""
    access = match_packet_access(stmt.value)
    if access is None or access.kind != "packet":
        return None
    width, carrier = access.width, access.carrier
    if width is None or carrier is None or carrier not in _PREDICATED_CARRIERS:
        return None
    helper = MASKED_PACKET_LOAD_HELPERS.get(width * _CUTLASS_TYPE_BYTES[carrier])
    policy = access.cache_policy()
    if helper is None or policy is None:
        return None
    return render_masked_packet_load(
        helper,
        ast.unparse(access.pointer),
        ast.unparse(guard),
        width,
        carrier,
        policy.masked_priority,
    )


def _reads_bf16_lanes(body: list[ast.stmt], packet: str) -> bool:
    """Whether every read of ``packet`` in ``body`` is a bf16 lane of it,
    ``cutlass.Uint16(packet[i]).bitcast(cutlass.BFloat16)``.  A packet of
    16-bit words has bf16 or fp16 lanes, and ptxas widens an fp16 lane of a
    predicated packet from the wrong half of its word
    (``emitters.lane_packets.PREDICATED_LANE_DTYPES``): a packet read any
    other way keeps its plain load."""
    reads = lanes = 0
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Name) and node.id == packet:
            reads += isinstance(node.ctx, ast.Load)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "bitcast"
            and len(node.args) == 1
            and not node.keywords
            and ast.unparse(node.args[0]) == "cutlass.BFloat16"
            and isinstance(carrier := node.func.value, ast.Call)
            and ast.unparse(carrier.func) == "cutlass.Uint16"
            and len(carrier.args) == 1
            and isinstance(lane := carrier.args[0], ast.Subscript)
            and isinstance(lane.value, ast.Name)
            and lane.value.id == packet
        ):
            lanes += 1
    return reads == lanes


@dataclasses.dataclass(frozen=True)
class GuardedPackets:
    """What ``unroll_lane_loads`` needs to move the packets that lead a
    guarded branch: the kernel's tensor arguments (a predicated packet is a
    load of global memory, so its address has to be one of theirs) and the
    final rename (``ast_rename``'s map to shared names: a name it merges
    with another may be carried from lane to lane once renamed, so a guard
    or an address that reads one, directly or through the statements it
    moves, stays).  A caller that gives none keeps those packets where they
    are."""

    tensor_names: frozenset[str]
    rename_groups: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _Guarded:
    """``GuardedPackets`` as the planner reads it: the tensor arguments the
    kernel's body does not bind again, the names the final rename merges
    with another, the names that hold integers (``_integer_names``) and the
    kernel's body, for the reads of a packet's lanes anywhere in it."""

    tensors: frozenset[str]
    renamed: frozenset[str]
    integers: frozenset[str]
    body: list[ast.stmt]


@dataclasses.dataclass
class _Hoisted:
    """One statement of a lane body that moves into the load phase."""

    stmt: ast.Assign
    name: str
    # Index of the trace-time list forwarding this value into the compute
    # phase; ``None`` for pure index arithmetic, which is re-derived there.
    list_index: int | None
    # A packet that led a guarded branch of the lane body
    # (``_Planner._guarded_packets``): its load in the load phase,
    # predicated on the branch's guard (an expression: the phase binds it
    # to a name of its own, so the packet's name is bound where the kernel
    # binds it, under the branch, and nowhere else).
    predicated: str | None = None


@dataclasses.dataclass
class _LevelPlan:
    """The load-phase content of one lane loop level."""

    loop: ast.For
    extent: int
    # Original statements in order, with hoisted ones and nested levels.
    items: list[_Hoisted | _LevelPlan]
    # A V-loop level (``_vloop_extent``) rather than a lane loop.
    vloop: bool = False

    def load_count(self) -> int:
        return sum(
            (1 if item.list_index is not None else 0)
            if isinstance(item, _Hoisted)
            else item.load_count()
            for item in self.items
        )

    def packet_count(self) -> int:
        """Hoisted vector loads (``cute.arch.load(..., VectorType)`` and the
        cache-hinted packet helpers) of one trip of this level: a nested
        level's once per trip of it, as the load phase appends every one.
        The affine vectorizer's packets of element loads do not count
        (``_MAX_LIVE_PACKETS``)."""
        return sum(
            (
                1
                if item.list_index is not None
                and _is_packet_load(item.stmt)
                and not item.name.startswith(AFFINE_PACKET_NAME)
                else 0
            )
            if isinstance(item, _Hoisted)
            else item.extent * item.packet_count()
            for item in self.items
        )

    def vloop_split(self) -> bool:
        """Whether a nested V-loop level hoists a load that a memory write of
        that V-loop follows: the split then moves the load ahead of the
        write, which pays off without any copies of the lane body.  A V-loop
        that only collects values (a packet's flush comes after it) already
        issues its loads back to back."""
        return any(
            isinstance(item, _LevelPlan)
            and ((item.vloop and item.writes_after_load()) or item.vloop_split())
            for item in self.items
        )

    def writes_after_load(self) -> bool:
        """Whether a store or atomic of this level's loop body follows one of
        the loads the level hoists."""
        hoisted = {
            id(item.stmt)
            for item in self.items
            if isinstance(item, _Hoisted) and item.list_index is not None
        }
        load_seen = False
        for stmt in self.loop.body:
            if load_seen and _memory_write_calls(stmt):
                return True
            load_seen = load_seen or id(stmt) in hoisted
        return False

    def nested_product(self) -> int:
        """Trace-time copies of the nested levels of one trip of this level:
        a nested level's trips times its own copies, added over sibling
        levels, which the load phase runs one after another; 1 without any."""
        return (
            sum(
                item.extent * item.nested_product()
                for item in self.items
                if isinstance(item, _LevelPlan)
            )
            or 1
        )


class _Planner:
    """Decide which statements of one lane loop nest move into the load phase."""

    def __init__(
        self,
        loop: ast.For,
        *,
        vloops: bool = True,
        rename_groups: Mapping[str, str] | None = None,
        guarded: _Guarded | None = None,
    ) -> None:
        # Whether tile V-loops are nested levels (``_vloop_extent``).
        self.vloops = vloops
        self.renames = rename_groups or {}
        # Where the packets that lead a guarded branch may move
        # (``_guarded_packets``); None where they stay.
        self.guarded = guarded
        # Every pure candidate of the nest by its name, for the names a
        # guard or an address reads through the statements it moves.
        self.definitions: dict[str, ast.Assign] = {}
        self.loop = loop
        # Names written anywhere in the nest (``visit_For`` skips loop
        # targets, so lane variables are not counted here).
        self.write_counts: dict[str, int] = dict(ReadWrites.from_ast(loop).writes)
        self.next_list = 0
        # For each statement of the nest, the names it reads or an earlier
        # statement of its body reads, or one ahead of its loop in an
        # enclosing body: a lane reads them before it assigns them.  And how
        # often the lane has written each name that the statement reads when it
        # comes to it, and how often in all.  Both by the final name: until the
        # last rename, the index that a branch updates (``if k > 0: at = at +
        # 3``) has a second name there.
        self.read_before: dict[int, set[str]] = {}
        self.written_before: dict[int, dict[str, int]] = {}
        self.written: Counter[str] = Counter()
        # For each statement of the nest, the counters of the loops around
        # it: what a trip of those loops gives it, whatever the lane wrote.
        self.enclosing: dict[int, frozenset[str]] = {}
        self._record(loop.body, set(), self.written, self._counters(loop))

    def _final(self, name: str) -> str:
        return self.renames.get(name, name)

    def _counters(self, loop: ast.For) -> frozenset[str]:
        return frozenset(
            self._final(name.id)
            for name in ast.walk(loop.target)
            if isinstance(name, ast.Name)
        )

    def _record(
        self,
        body: list[ast.stmt],
        read: set[str],
        written: Counter[str],
        enclosing: frozenset[str],
    ) -> None:
        """Note what ``body`` reads and what is written by then: ``written`` is
        the count at its start, and at its end when this returns."""
        for stmt in body:
            self.enclosing[id(stmt)] = enclosing
            rw = ReadWrites.from_ast(stmt)
            reads = set(map(self._final, rw.reads))
            self.read_before[id(stmt)] = {*read, *reads}
            self.written_before[id(stmt)] = {name: written[name] for name in reads}
            writes: Counter[str] = Counter()
            for name, count in rw.writes.items():
                writes[self._final(name)] += count
            # A loop writes its counter, which ``ReadWrites`` does not count:
            # a statement behind the loop, or ahead of it in the next lane,
            # reads the value that the last trip left.
            for name in loop_target_names(stmt):
                writes[self._final(name.id)] += 1
            if isinstance(stmt, ast.For):
                inner = written.copy()
                if not _runs_once(stmt, _loop_trips(stmt, None)):
                    # What a trip writes, the next one may read in place of a
                    # value from ahead of the loop.
                    for name in writes.keys() & written.keys():
                        inner[name] += writes[name]
                counters = enclosing | self._counters(stmt)
                self._record(stmt.body, read, inner, counters)
            elif isinstance(stmt, ast.If):
                # The statements of a guarded branch read behind its test.
                tested = {
                    *read,
                    *map(self._final, ReadWrites.from_ast(stmt.test).reads),
                }
                self._record(stmt.body, tested, written.copy(), enclosing)
            read = self.read_before[id(stmt)]
            written.update(writes)

    def _guarded_packets(self, branch: ast.If) -> list[tuple[ast.Assign, str]]:
        """The packets that lead ``branch`` (a statement of a lane body whose
        other arm, if any, runs the lanes the guard turns away), each with
        its load predicated on the guard: what the load phase can issue for
        every lane, whatever its guard.  Empty when the guard cannot be
        evaluated for any values (``_defined_everywhere``); the list ends at
        the first statement that is no such packet:

        * one whose address cannot be evaluated for any values, or is not an
          address of one tensor argument of the kernel (a predicated packet
          loads global memory; an argument the body binds again is none);
        * one without a predicated form (``_predicated_packet``);
        * one of 16-bit words that the kernel reads other than as bf16
          lanes, anywhere (``_reads_bf16_lanes``);
        * one whose name the final rename merges with another, of any
          carrier: the reads of that name are not known here."""
        guarded = self.guarded
        if guarded is None or not _defined_everywhere(branch.test, guarded.integers):
            return []
        found: list[tuple[ast.Assign, str]] = []
        for stmt in branch.body:
            if _candidate_target(stmt) is None:
                break
            assert isinstance(stmt, ast.Assign)
            access = match_packet_access(stmt.value)
            load = _predicated_packet(stmt, branch.test)
            (target,) = stmt.targets
            assert isinstance(target, ast.Name)
            if load is None or access is None:
                break
            roots = _tensor_arg_roots(access.pointer, set(guarded.tensors))
            if (
                roots is None
                or len(roots) != 1
                or not _defined_everywhere(access.pointer, guarded.integers)
                or target.id in guarded.renamed
                or (
                    access.carrier == "cutlass.Uint16"
                    and not _reads_bf16_lanes(guarded.body, target.id)
                )
            ):
                break
            found.append((stmt, load))
        return found

    def _moves_an_undefined_read(self, names: Iterable[str]) -> bool:
        """Whether a guard or the address of a packet under it reads, through
        the pure statements that would move with it (``definitions``), a
        value that is not defined for every lane as the guard and the
        address themselves have to be (``_defined_everywhere``): an element
        of a list or of a register tensor, which another name may write, or
        a call that ``_defined_everywhere`` does not accept.  The load phase
        would read another value than the branch."""
        if self.guarded is None:
            # (no packet moves)
            return False
        integers = self.guarded.integers
        return any(
            not _defined_everywhere(self.definitions[name].value, integers)
            for name in self._moved_reads(names) & self.definitions.keys()
        )

    def _moved_reads(self, names: Iterable[str]) -> set[str]:
        """``names`` and every name the pure statements that would move with
        them read (``definitions``: the candidates of the nest)."""
        seen: set[str] = set()
        todo = list(names)
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            definition = self.definitions.get(name)
            if definition is not None:
                todo.extend(ReadWrites.from_ast(definition).reads)
        return seen

    def plan(
        self,
        loop: ast.For,
        extent: int,
        available: set[str],
        outer_pending: list[dict[str, ast.Assign]],
    ) -> tuple[_LevelPlan, list[str]]:
        """Plan one level.

        ``available``: names the load phase has defined when this level runs
        (outer lane variables and outer statements already hoisted).
        ``outer_pending``: the enclosing levels' pure candidates that could
        still move, innermost last.  Returns the plan and the names of outer
        pending candidates this level's hoists read, in first-read order, so
        the caller hoists them deterministically before this level's load
        loop.
        """
        lane_var = loop.target.id  # type: ignore[union-attr]
        available = {*available, lane_var}
        items: list[_Hoisted | _LevelPlan] = []
        effect_seen = False
        # Pure candidates of this level seen so far that could move if a
        # load needs them, in order; a load pulls its backward slice.
        pending: dict[str, ast.Assign] = {}
        hoisted: set[str] = set()
        # Ordered: the caller hoists these in this order, which must not
        # depend on string hashing.
        outer_deps: dict[str, None] = {}

        def reachable(name: str, stmt: ast.AST) -> bool:
            # The one value that the lane gave the name by then, or one that no
            # lane changes; not the one that the lane before it left.
            final = self._final(name)
            if final in self.enclosing[id(stmt)] and not self.write_counts.get(name):
                # The counter of a loop around the statement.
                return True
            before = self.written_before[id(stmt)][final]
            if not before:
                return not self.written[final]
            return before == 1 and (
                name in available
                or name in hoisted
                or name in pending
                or any(name in level for level in outer_pending)
            )

        def hoistable(stmt: ast.AST, target: str) -> bool:
            # A name the lane reads before it assigns it (``acc = acc + 1``,
            # or ``w = idx * 2`` ahead of ``idx = ...``) carries the value the
            # previous lane left: assigned in the load phase, it would hold
            # the last lane's value when the compute phase reads it.
            if (
                self.write_counts.get(target, 0) != 1
                or self._final(target) in self.read_before[id(stmt)]
            ):
                return False
            reads = ReadWrites.from_ast(stmt).reads
            return all(reachable(name, stmt) for name in reads)

        def pull(names: Iterable[str]) -> None:
            """Move the pending pure dependencies (transitively) first."""
            for name in names:
                if name in hoisted or name in available:
                    continue
                dependency = pending.pop(name, None)
                if dependency is not None:
                    pull(ReadWrites.from_ast(dependency).reads)
                    items.append(_Hoisted(dependency, name, None))
                    hoisted.add(name)
                elif any(name in level for level in outer_pending):
                    outer_deps[name] = None

        for stmt in loop.body:
            level = None if effect_seen else _nested_level(stmt, self.vloops)
            if level is not None:
                nested_extent, is_vloop = level
                nested, nested_deps = self.plan(
                    stmt,  # type: ignore[arg-type]
                    nested_extent,
                    {*available, *hoisted},
                    [*outer_pending, pending],
                )
                nested.vloop = is_vloop
                if nested.load_count():
                    pull(nested_deps)
                    items.append(nested)
                if not _is_effect_free(stmt):
                    effect_seen = True
                continue
            if isinstance(stmt, ast.If) and not effect_seen:
                guard_reads = ReadWrites.from_ast(stmt.test).reads
                if all(
                    reachable(name, stmt) for name in guard_reads
                ) and not self._moves_an_undefined_read(guard_reads):
                    for packet, predicated in self._guarded_packets(stmt):
                        (name,) = packet.targets
                        assert isinstance(name, ast.Name)
                        reads = {*guard_reads, *ReadWrites.from_ast(packet).reads}
                        assert self.guarded is not None
                        if (
                            not hoistable(packet, name.id)
                            or self._moved_reads(reads) & self.guarded.renamed
                            or self._moves_an_undefined_read(reads)
                        ):
                            break
                        pull(guard_reads)
                        pull(ReadWrites.from_ast(packet).reads)
                        # The packet's name is not one the load phase has
                        # defined (it binds the predicated load to a name
                        # of its own): outside the branch its value depends
                        # on the guard, so a statement that reads it keeps
                        # its place.
                        items.append(
                            _Hoisted(packet, name.id, self.next_list, predicated)
                        )
                        self.next_list += 1
            target = _candidate_target(stmt)
            if target is not None:
                assert isinstance(stmt, ast.Assign)
                has_load = any(_is_load_call(call) for call in _calls(stmt.value))
                if not has_load:
                    if hoistable(stmt, target):
                        pending[target] = stmt
                        self.definitions[target] = stmt
                    continue
                if effect_seen or not hoistable(stmt, target):
                    continue
                pull(ReadWrites.from_ast(stmt).reads)
                items.append(_Hoisted(stmt, target, self.next_list))
                self.next_list += 1
                hoisted.add(target)
                continue
            if not _is_effect_free(stmt):
                effect_seen = True
        return _LevelPlan(loop, extent, items), list(outer_deps)


def _index_text(index_vars: list[tuple[str, int]]) -> str:
    """Trace-time list index of the current lane copy from ``(var, extent)``
    pairs, outermost first: ``(outer * K1 + inner1) * K2 + inner2``."""
    text = ""
    for var, extent in index_vars:
        text = var if not text else f"({text}) * {extent} + {var}"
    return text


def _clone_setup(stmt: ast.AST) -> ast.stmt:
    """Duplicate a pure statement (ExtendedAST nodes cannot be deep-copied)."""
    return statement_from_string(ast.unparse(stmt))


def _emit_load_phase(
    plan: _LevelPlan,
    lists: list[str],
    index_vars: list[tuple[str, int]],
    lane_var: str | None,
    new_var: Callable[[str], str],
) -> ast.For:
    """The load-phase loop of one level: hoisted statements in order, loads
    bound under their own names and appended to their lists.  The packet of
    a guarded branch is bound to a fresh name: its own is bound under the
    branch alone, in the compute phase as in the kernel, so no read of it
    outside the branch, in the lane loop or behind it, sees a lane's
    predicated load."""
    loop_var = lane_var or plan.loop.target.id  # type: ignore[union-attr]
    body: list[ast.stmt] = []
    for item in plan.items:
        if isinstance(item, _Hoisted):
            name = item.name
            if item.predicated is None:
                body.append(_clone_setup(item.stmt))
            else:
                assert item.list_index is not None
                name = new_var(f"{lists[item.list_index]}_lane")
                body.append(statement_from_string(f"{name} = {item.predicated}"))
            if item.list_index is not None:
                body.append(
                    statement_from_string(f"{lists[item.list_index]}.append({name})")
                )
        else:
            nested_var = item.loop.target.id  # type: ignore[union-attr]
            body.append(
                _emit_load_phase(
                    item,
                    lists,
                    [*index_vars, (nested_var, item.extent)],
                    None,
                    new_var,
                )
            )
    loop = statement_from_string(
        f"for {loop_var} in cutlass.range_constexpr({plan.extent}):\n    pass"
    )
    assert isinstance(loop, ast.For)
    loop.body = body
    return loop


def _rewrite_compute_phase(
    plan: _LevelPlan, lists: list[str], index_vars: list[tuple[str, int]]
) -> None:
    """Rewrite the original loop in place: constexpr iterator, hoisted loads
    read back from their lists (pure setup stays as it was)."""
    replacements: dict[int, str] = {}
    nested: dict[int, _LevelPlan] = {}
    for item in plan.items:
        if isinstance(item, _Hoisted):
            if item.list_index is not None:
                replacements[id(item.stmt)] = (
                    f"{item.name} = {lists[item.list_index]}[{_index_text(index_vars)}]"
                )
        else:
            nested[id(item.loop)] = item
    new_body: list[ast.stmt] = []
    for stmt in plan.loop.body:
        text = replacements.get(id(stmt))
        if text is not None:
            new_body.append(statement_from_string(text))
            continue
        level = nested.get(id(stmt))
        if level is not None:
            nested_var = level.loop.target.id  # type: ignore[union-attr]
            _rewrite_compute_phase(
                level, lists, [*index_vars, (nested_var, level.extent)]
            )
        elif isinstance(stmt, ast.If):
            # The packets that led a guarded branch: read back under it.
            stmt.body = [
                statement_from_string(replacements[id(inner)])
                if id(inner) in replacements
                else inner
                for inner in stmt.body
            ]
        new_body.append(stmt)  # type: ignore[arg-type]
    plan.loop.body = new_body
    iterator = expr_from_string(f"cutlass.range_constexpr({plan.extent})")
    assert isinstance(iterator, ast.expr)
    plan.loop.iter = iterator


def _unroll_factor(
    extent: int,
    unroll: int,
    nested_product: int,
    packet_count: int,
    statements: int,
) -> int:
    """The largest unroll choice within ``unroll`` and the bounds, 0 when
    not even a single lane body fits them."""
    factor = 0
    for choice in _CUTE_LANE_UNROLL_CHOICES:
        if (
            choice <= unroll
            and extent % choice == 0
            and choice * nested_product <= _MAX_UNROLLED_LANES
            and choice * packet_count <= _MAX_LIVE_PACKETS
            and choice * statements <= _MAX_UNROLLED_STATEMENTS
        ):
            factor = choice
    return factor


def _plan_unroll(
    loop: ast.For,
    extent: int,
    unroll: int,
    statements: int,
    *,
    require_full: bool,
    vloops: bool,
    rename_groups: Mapping[str, str] | None,
    guarded: _Guarded | None = None,
) -> tuple[_Planner, _LevelPlan, int] | None:
    """A plan of ``loop``'s loads-first unroll and its factor, or ``None``
    when it hoists no load or no factor within ``unroll`` keeps its copies,
    packets and traced statements within the bounds.  A forced unroll needs
    every lane (``require_full``).  A factor of 1 (the lane loop stays rolled
    around the two phases) applies only when a V-loop's loads split from
    the writes that follow them (``_LevelPlan.vloop_split``), which needs
    V-loop levels (``vloops``), never planned for a forced unroll."""
    planner = _Planner(
        loop, vloops=vloops, rename_groups=rename_groups, guarded=guarded
    )
    plan, _deps = planner.plan(loop, extent, set(), [])
    smallest = 1 if plan.vloop_split() else 2
    factor = _unroll_factor(
        extent, unroll, plan.nested_product(), plan.packet_count(), statements
    )
    if (
        not plan.load_count()
        or factor < smallest
        or (require_full and factor != extent)
    ):
        return None
    return planner, plan, factor


def _unroll_one(
    loop: ast.For,
    unroll: int,
    new_var: Callable[[str], str],
    *,
    require_full: bool = False,
    constexpr_values: Mapping[str, int] | None = None,
    rename_groups: Mapping[str, str] | None = None,
    guarded: _Guarded | None = None,
    forced: frozenset[str] = frozenset(),
) -> list[ast.stmt] | None:
    extent = _ascending_range_extent(loop)
    if (
        extent is None
        or contains_compiler_marker(list(loop.body))
        or _has_extended_scalar_load(loop)
        # A forced unroll (the cross-lane fold's) runs whatever the knob
        # says, so it copies a body holding a hinted scalar load in place:
        # moving those loads first would change the code without the knob.
        or (require_full and _has_lowered_scalar_load(loop))
    ):
        return None
    statements = _trace_size(loop.body, constexpr_values)
    if statements is None:
        if not require_full:
            return None
        # A forced unroll of a body holding a rolled loop has no statements
        # to bound: only the lane bound applies (loads first when that form
        # applies, in place otherwise, ``_force_constexpr``).
        statements = 0
    # V-loops are nested levels unless their copies break the bounds; the
    # plan without them, which keeps a V-loop in place, stands then.  A
    # forced unroll (the cross-lane fold's) runs whatever the knob says, so
    # it keeps its V-loops in place: moving their loads first would change
    # the code without the knob.
    planned = None
    if not require_full:
        planned = _plan_unroll(
            loop,
            extent,
            unroll,
            statements,
            require_full=False,
            vloops=True,
            rename_groups=rename_groups,
            guarded=guarded,
        )
    planned = planned or _plan_unroll(
        loop,
        extent,
        unroll,
        statements,
        require_full=require_full,
        vloops=False,
        rename_groups=rename_groups,
        # A forced unroll runs whatever the knob says: it leaves the packets
        # of a guarded branch where they are, as it leaves the V-loops.
        guarded=None if require_full else guarded,
    )
    if planned is None:
        return None
    planner, plan, factor = planned
    if not require_full and _leaves_forced_loop(loop, plan, forced):
        return None
    lists = [new_var(f"{_LIST_PREFIX}{i}") for i in range(planner.next_list)]
    lane_var = loop.target.id  # type: ignore[union-attr]
    list_inits = [statement_from_string(f"{name} = []") for name in lists]
    if factor == extent:
        load_loop = _emit_load_phase(plan, lists, [(lane_var, extent)], None, new_var)
        _rewrite_compute_phase(plan, lists, [(lane_var, extent)])
        _drop_lane_attr(loop)
        return [*list_inits, load_loop, loop]
    # Partial unroll: ``factor`` lanes per trip of a rolled outer loop; the
    # lane variable becomes ``outer * factor + inner`` in both phases.
    outer_var = new_var(f"{lane_var}_blk")
    inner_var = new_var(f"{lane_var}_u")
    plan.extent = factor
    load_loop = _emit_load_phase(plan, lists, [(inner_var, factor)], inner_var, new_var)
    load_loop.body.insert(
        0, statement_from_string(f"{lane_var} = {outer_var} * {factor} + {inner_var}")
    )
    _rewrite_compute_phase(plan, lists, [(inner_var, factor)])
    loop.target = ast.Name(id=inner_var, ctx=ast.Store())
    loop.body.insert(
        0, statement_from_string(f"{lane_var} = {outer_var} * {factor} + {inner_var}")
    )
    ast.fix_missing_locations(loop)
    outer = statement_from_string(
        f"for {outer_var} in range({extent // factor}):\n    pass"
    )
    assert isinstance(outer, ast.For)
    outer.body = [*list_inits, load_loop, loop]
    _drop_lane_attr(loop)
    return [outer]


def _is_forced(node: ast.AST, forced: frozenset[str]) -> bool:
    """Whether ``node`` is a lane loop that a cross-lane fold must unroll: a
    recorded one (``forced``) of more than one trip.  A loop of one trip
    stays rolled without the knob too, and the fold leaves it
    (``fold_lane_reductions.folds_lane_loop``)."""
    return (
        _is_lane_loop(node)
        and _lane_loop_var(node) in forced
        and _ascending_range_extent(node) != 1
    )


def _leaves_forced_loop(
    loop: ast.For, plan: _LevelPlan, forced: frozenset[str]
) -> bool:
    """Whether the unroll of ``loop`` by ``plan`` would leave rolled a lane
    loop nested in it that a cross-lane fold must unroll (``forced``): one
    that is no level of the plan (it stands behind a memory effect of the
    lane body).  The rewritten nest is not visited again and loses its lane
    markers, so the fold would find that loop rolled and reject the config;
    the knob declines the nest instead, and the forced loop is unrolled as
    without the knob."""
    if not forced:
        return False
    levels: set[int] = set()

    def collect(level: _LevelPlan) -> None:
        levels.add(id(level.loop))
        for item in level.items:
            if isinstance(item, _LevelPlan):
                collect(item)

    collect(plan)
    return any(
        _is_forced(node, forced) and id(node) not in levels for node in ast.walk(loop)
    )


def _drop_lane_attr(loop: ast.For) -> None:
    """The rewritten nest is no longer a canonical lane loop (its trips are
    trace-time copies); later lane-loop passes must not pick it up."""
    for node in ast.walk(loop):
        if isinstance(node, ast.For):
            for attr in (HELION_LANE_LOOP_VAR_ATTR, HELION_TILE_TRIP_ATTR):
                if hasattr(node, attr):
                    delattr(node, attr)


def _force_constexpr(
    loop: ast.For, constexpr_values: Mapping[str, int] | None
) -> list[ast.stmt]:
    """Unroll a lane loop at trace time in place, loads where they are.

    The fallback of a forced unroll (``forced_full``) when the loads-first
    form declines: a body without hoistable loads, or more packets than
    ``_MAX_LIVE_PACKETS`` (each fold then re-reads the packets its slice
    needs rather than holding the whole slice live across the folds).  A
    body holding compiler markers is rejected: the passes expanding them
    match the rolled nest.  So is an extent beyond ``_MAX_UNROLLED_LANES``
    or copies tracing more than ``_MAX_UNROLLED_STATEMENTS`` statements: the
    statements track the trace's (and ptxas's) time, which the elements a
    body computes do not (the bound's comment has the measurements), and the
    loads-first forms are bounded the same way.  A body holding a rolled
    loop has no statement count (``_trace_size``); only the lane bound
    applies to it.  The count is the body's before ``fold_lane_reductions``
    splits it into each reduction's slice, which repeats the statements the
    slices share, so a folded body can trace somewhat past the bound.
    """
    extent = _ascending_range_extent(loop)
    if extent is None or contains_compiler_marker(list(loop.body)):
        raise exc.BackendUnsupported(
            "cute",
            f"lane loop {loop.target.id} over a vectorized reduction axis "  # type: ignore[union-attr]
            "cannot be unrolled for its cross-lane fold",
        )
    if extent > _MAX_UNROLLED_LANES:
        raise exc.BackendUnsupported(
            "cute",
            f"lane loop {loop.target.id} walks {extent} packets per thread; "  # type: ignore[union-attr]
            f"the cross-lane fold unrolls at most {_MAX_UNROLLED_LANES}",
        )
    size = _trace_size(loop.body, constexpr_values)
    if size is not None and extent * size > _MAX_UNROLLED_STATEMENTS:
        raise exc.BackendUnsupported(
            "cute",
            f"lane loop {loop.target.id} traces {extent * size} statements "  # type: ignore[union-attr]
            "unrolled; the cross-lane fold unrolls at most "
            f"{_MAX_UNROLLED_STATEMENTS}",
        )
    iterator = expr_from_string(f"cutlass.range_constexpr({extent})")
    assert isinstance(iterator, ast.expr)
    loop.iter = iterator
    _drop_lane_attr(loop)
    return [loop]


def unroll_lane_loads(
    body: list[ast.stmt],
    unroll: int,
    new_var: Callable[[str], str],
    *,
    forced_full: Collection[str] = (),
    constexpr_values: Mapping[str, int] | None = None,
    rename_groups: Mapping[str, str] | None = None,
    guarded_packets: GuardedPackets | None = None,
) -> tuple[list[ast.stmt], bool]:
    """Apply the loads-first lane unroll to every lane loop reachable from
    ``body``; returns the new body and whether the knob transformed any loop.
    ``constexpr_values`` resolves the bounds of rolled loops (``_trace_size``).
    ``rename_groups`` maps the names that the final rename merges to one.

    ``forced_full`` names lane variables whose loops are unrolled completely
    whatever the knob says (the vectorized lane loops of a reduced block,
    whose per-lane reductions ``cute/fold_lane_reductions.py`` folds across
    trace-time lanes): loads first when that form applies, in place
    otherwise.  Those unrolls do not count as the knob firing.

    ``guarded_packets`` lets the knob move the packets that lead a guarded
    branch of a lane body, as predicated loads (``GuardedPackets``); without
    it they stay where they are.  So they do in a lane loop that holds a
    forced loop, and the knob declines a nest in which its unroll would
    leave a forced loop rolled (``_leaves_forced_loop``).
    """
    fired = False
    forced = frozenset(forced_full)
    guarded = None
    if guarded_packets is not None and unroll > 1:
        bound = binding_names(ast.Module(body=body, type_ignores=[]))
        guarded = _Guarded(
            guarded_packets.tensor_names - bound,
            frozenset(merged_names(guarded_packets.rename_groups)),
            _integer_names(body),
            body,
        )

    def holds_forced_loop(loop: ast.AST) -> bool:
        return bool(forced) and any(
            node is not loop and _is_forced(node, forced) for node in ast.walk(loop)
        )

    def visit(statements: list[ast.stmt], knob: int) -> list[ast.stmt]:
        nonlocal fired
        result: list[ast.stmt] = []
        for stmt in statements:
            if _is_lane_loop(stmt):
                lane_var = _lane_loop_var(stmt)
                extent = _ascending_range_extent(stmt)
                if lane_var in forced and extent is not None and extent >= 2:
                    replacement = _unroll_one(
                        stmt,  # type: ignore[arg-type]
                        extent,
                        new_var,
                        require_full=True,
                        constexpr_values=constexpr_values,
                        rename_groups=rename_groups,
                    )
                    if replacement is None:
                        replacement = _force_constexpr(
                            stmt,  # type: ignore[arg-type]
                            constexpr_values,
                        )
                    result.extend(replacement)
                    continue
                if knob > 1:
                    replacement = _unroll_one(
                        stmt,  # type: ignore[arg-type]
                        knob,
                        new_var,
                        constexpr_values=constexpr_values,
                        rename_groups=rename_groups,
                        guarded=None if holds_forced_loop(stmt) else guarded,
                        forced=forced,
                    )
                    if replacement is not None:
                        fired = True
                        result.extend(replacement)
                        continue
                # A lane loop kept rolled: the knob unrolls a nest from its
                # outermost loop only, but a forced loop nested in it (the
                # vectorized reduction axis under a row lane loop) still
                # unrolls.
                if forced:
                    stmt.body = visit(stmt.body, 1)  # type: ignore[assignment]
                    stmt.orelse = visit(stmt.orelse, 1)  # type: ignore[assignment]
            elif isinstance(stmt, (ast.For, ast.If, ast.While)):
                stmt.body = visit(stmt.body, knob)  # type: ignore[assignment]
                stmt.orelse = visit(stmt.orelse, knob)  # type: ignore[assignment]
            result.append(stmt)
        return result

    if unroll <= 1 and not forced:
        return body, False
    return visit(body, unroll), fired
