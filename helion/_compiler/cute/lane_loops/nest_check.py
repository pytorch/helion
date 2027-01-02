"""The lane loop nest of a device loop and the barrier pass of a root body (CuTe).

Role: device-body pass (run by the per-thread strategies, not from the
pipeline tables).  A per-thread strategy builds a device loop's lane loops
around the body before the body exists (``PerThreadNDTileStrategy.
codegen_device_loop``); once the body is complete, ``check_lane_loop_nest``
makes the nest the tile program (``CuteBackend.check_lane_loop_nest``): the
full-nest exactness check and the redistribution of ``placement.py``, then the
block-wide barriers of ``barriers.py``.  A root body is placed around its lane
loops by the shared ``DeviceGridState.wrap_body``; ``add_lane_nest_barriers``
is the CuTe pass it finishes with (``CuteBackend.add_lane_nest_barriers``).
``_thread_barrier_context`` gathers what the barrier pass needs to know about
the threads running a body from the device function being generated.
"""

from __future__ import annotations

import ast
import functools
import itertools
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from ...ast_extension import statement_from_string
from ...ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ...ast_read_writes import ReadWrites
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ...device_function import DeviceFunction
from ...device_function import TensorArg
from ...host_function import NoCurrentFunction
from ...program_id import FlatProgramIDs
from ...program_id import L2GroupingProgramIDs
from ...program_id import XYZProgramIDs
from ...reduction_strategy import LoopedReductionStrategy
from ...tile_strategy import DeviceGridState
from ...tile_strategy import DeviceLoopState
from ...tile_strategy import _apply_wrapper_barriers
from ...tile_strategy import _assign_lane_setup
from ...tile_strategy import _current_rename_groups
from ...tile_strategy import _current_uniform_comparison
from ...tile_strategy import _cute_lane_coordinates
from ...tile_strategy import _cute_lane_scopes
from ...tile_strategy import _lane_loop_is_live
from ...tile_strategy import _live_lane_setup
from ...tile_strategy import _merge_carried_names
from ...tile_strategy import _vec_wrapper_statements
from .._ast_pass_utils import is_vloop
from ..access_regions import block_size_constants
from ..access_regions import block_size_symbol
from ..access_regions import tile_begin_symbol
from ..idle_threads import barrier_rounds
from ..idle_threads import current_masks_beside_dims
from ..idle_threads import later_barriers
from ..idle_threads import note_barriers
from ..idle_threads import note_refused_root
from ..loop_lengths import another_barrier_can_hang
from ..state import cute_codegen_state
from ..thread_budget import MAX_THREAD_BLOCK_DIMS
from .barriers import MasksBesideDimsRefused
from .barriers import add_thread_barriers
from .barriers import loop_starts
from .markers import _encloses
from .markers import _lane_loop_runs_backwards
from .markers import required_lane_reduce_owners
from .placement import distribute_lane_loops
from .statements import LanePlacement
from .statements import _packets

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    import sympy
    import torch

    from ...tile_strategy import DeviceLoopOrGridState
    from .statements import LaneScope


def tile_begin_shifts(
    state: DeviceLoopState, *, per_thread_loops: bool
) -> dict[sympy.Symbol, sympy.Expr | None]:
    """The begin symbol of each block this loop iterates and its step per iteration.

    The symbols the access regions of the body use for this loop's tiles
    (``tile_begin_symbol``, keyed on this loop instance).  A loop over one
    block advances its begin by the block size each iteration; a nest
    over several blocks steps them in turn, so the next iteration's
    begins are unrelated to the current ones (None).  With
    ``per_thread_loops`` the barrier pass also counts the per-thread loops
    around the body as iterations (``DeviceLoopState.per_thread_loops``):
    the next iteration may then be the next lane or vector element of the
    same tile, whose begins have not moved, so they are None too.
    """
    single = len(state.block_ids) == 1 and not per_thread_loops
    return {
        tile_begin_symbol(block_id, state): (
            block_size_symbol(state.strategy.fn.block_size_var(block_id))
            if single
            else None
        )
        for block_id in state.block_ids
    }


def check_lane_loop_nest(state: DeviceLoopState) -> None:
    """Make the lane loop nest around the body the tile program, or reject it.

    Every statement of the body runs inside every lane loop, so one whose
    values ignore a loop repeats once per iteration.  The full-nest check
    of the lane-loop distribution accepts the nest when every repetition
    is idempotent and pins an atomic that is uniform along a loop's tile
    axis to the loop's first lane (``cute/lane_loops/placement.py``);
    the body's carries count as the variables the phis after the loop
    make them (``carried_names``).  An inexact nest (a carry beside the
    per-K-lane products of the scalar matmul fallback updated once per
    lane) is redistributed like a grid body, each statement inside only
    the loops it depends on, or rejected.  Only the live loops are
    checked: a loop none of whose names the body reads (a tile indexed
    only by its ``begin``) is spliced away by the dead-code elimination
    and repeats nothing, as in ``DeviceGridState.wrap_body``, and a pin
    reading its lane variable would keep it alive.  Then, as for a grid
    body, block-wide barriers separate the accesses of one tensor that
    threads differing along a shared thread axis (this loop's or an
    enclosing loop's) could reorder (``add_thread_barriers``), and the
    body's accesses are checked across the loop's iterations too, a
    per-thread store of one iteration against a loop-invariant access of
    the next.
    """
    setup = {id(statement) for statement in state.lane_setup_statements}
    body = [
        statement for statement in state.inner_statements if id(statement) not in setup
    ]
    needed, kept_setup, spliced_wrappers = _live_lane_setup(
        body,
        state.lane_setup_statements,
        state.vec_lane_wrappers,
        semantic_reads=required_lane_reduce_owners(body),
    )
    live_loops = [
        (lane_var, extent)
        for lane_var, extent in state.lane_loops
        if _lane_loop_is_live(
            lane_var, state.vec_lane_wrappers.get(lane_var), needed, spliced_wrappers
        )
    ]
    coordinates = {
        lane_var: _cute_lane_coordinates(
            lane_var, state.vec_lane_wrappers.get(lane_var)
        )
        for lane_var, _extent in live_loops
    }
    setup_by_lane, _ = _assign_lane_setup(live_loops, coordinates, kept_setup)
    scopes = _cute_lane_scopes(
        live_loops,
        setup_by_lane,
        coordinates,
        {
            lane_var: _vec_wrapper_statements(state.vec_lane_wrappers.get(lane_var))
            for lane_var, _extent in live_loops
        },
        state.vec_lane_wrappers,
        state.tile_masks,
        _reversed_lanes(state),
    )
    rename_groups = _current_rename_groups()
    # The repetition checks read a carry as the one variable the phi
    # after the loop makes of it.
    carried_groups = _merge_carried_names(rename_groups, state.carried_names)
    placement: list[ast.AST | LanePlacement] | None = None
    if live_loops:
        # A statement whose values ignore a loop repeats once per iteration
        # of the nest built around the body (a carry beside the per-K-lane
        # products of the scalar matmul fallback).  The nest stays while it
        # is the tile program; otherwise each statement is placed inside
        # only the loops it depends on, as for a grid body
        # (``DeviceGridState.wrap_body``), or the body is rejected.
        placement = distribute_lane_loops(
            body,
            scopes,
            rename_groups=carried_groups,
            keep_exact=True,
            uniform_comparison=_current_uniform_comparison(),
        )
    # The nest as emitted: the body inside every live loop, or the placement.
    items: list[ast.AST | LanePlacement] = list(body)
    loops = [LanePlacement(lane_var, items) for lane_var, _extent in live_loops]
    for outer, inner in itertools.pairwise(loops):
        outer.items = [inner]
    nest: list[ast.AST | LanePlacement] = [loops[0]] if loops else items
    loop_body = items
    if placement is not None:
        nest = loop_body = placement
    context = _thread_barrier_context(state)
    # The per-thread loops between this loop and its body that the lane
    # nest does not hold (a looped reduction's lane loop and V-loop) run
    # inside each of its iterations: the pass takes them as further
    # iterations, in program order, and the statements they run before the
    # body (a lane's base index) as definitions reaching it.  Without them
    # the base index is a value of unknown origin, the same on every thread,
    # and a store through it looks like one element every thread writes.
    # Their iterations are lanes of the tile statements, not iterations of
    # the program: a pair that may meet in two of them is rejected
    # (``lane_variables``), where a barrier would order only other threads.
    # Their packets, loaded before the body and flushed after it, are
    # accesses of every element of a lane's vector (``packets_before``,
    # ``packets_after``).
    inner_loops, inner_variables, inner_definitions, inner_tails = (
        state.per_thread_loops()
    )
    packet_calls: dict[int, tuple[str, str]] = {}
    for loop in inner_loops:
        packet_calls.update(_packets(loop))

    def with_packets(statements: list[ast.AST]) -> list[ast.AST]:
        return [
            statement
            for statement in statements
            if any(id(call) in packet_calls for call in ast.walk(statement))
        ]

    packet_body = next(
        (loop.body for loop in inner_loops if any(map(is_vloop, loop.body))), None
    )
    _add_barriers(
        nest,
        scopes,
        rename_groups,
        context,
        of_root=False,
        inner_definitions=inner_definitions,
        # A branch condition may vary per thread; a block-wide barrier in
        # a branch some threads skip would deadlock.
        allow_barriers=not _in_divergent_control_flow(),
        loop_variables=state.loop_variables() | inner_variables,
        loop_body=loop_body,
        loop_shifts=tile_begin_shifts(state, per_thread_loops=bool(inner_loops)),
        # The loops around the body: those around this loop, then its own
        # (the per-thread loops among them iterate inside its iterations).
        loop_headers=[*context.enclosing, *state.loop_headers(), *inner_loops],
        lane_variables=inner_variables,
        packets_before=with_packets(inner_definitions),
        packets_after=with_packets(inner_tails),
        packet_calls=packet_calls,
        packet_body=packet_body,
        # A looped reduction's iterations are chunks of one tile statement,
        # which the program runs over every chunk before the next statement;
        # its tile begins move by a block per chunk.
        chunk_shifts=(
            tile_begin_shifts(state, per_thread_loops=False)
            if isinstance(state.strategy, LoopedReductionStrategy)
            else None
        ),
    )
    if placement is not None:
        _emit_lane_placement(state, placement, setup_by_lane)
        return
    for loop in loops:
        _apply_wrapper_barriers(
            state.vec_lane_wrappers.get(loop.lane_var), loop.barriers
        )
    # The innermost list holds the body statements and the barriers added
    # among them, never a loop.
    statements = [item for item in items if isinstance(item, ast.AST)]
    assert len(statements) == len(items)
    # The dead loops' coordinates and the setup computed from them leave
    # the body with the loops (``_splice_lane_loops``).
    live = dict(live_loops)
    dead = {lane_var for lane_var, _extent in state.lane_loops if lane_var not in live}
    dead_names: set[str] = set()
    for lane_var in dead:
        dead_names |= _cute_lane_coordinates(
            lane_var, state.vec_lane_wrappers.get(lane_var)
        )
    kept: list[ast.AST] = []
    for statement in state.lane_setup_statements:
        rw = ReadWrites.from_ast(statement)
        if set(rw.reads) & dead_names:
            dead_names |= set(rw.writes)
        else:
            kept.append(statement)
    kept_ids = {id(statement) for statement in kept}
    state.inner_statements[:] = [
        *(
            statement
            for statement in state.inner_statements
            if id(statement) in kept_ids
        ),
        *statements,
    ]
    _splice_lane_loops(state, dead)


def _emit_lane_placement(
    state: DeviceLoopState,
    placement: list[ast.AST | LanePlacement],
    setup_by_lane: dict[str, list[ast.AST]],
) -> None:
    """Replace the lane loop nest around the body with ``placement``.

    Each loop instance reuses its loop of the nest (for a vec wrapper, the
    outer loop with its attached statements, the instance in its V-loop)
    with the loop's setup at the top.  The dead loops leave with the
    nest, and the statements outside every loop join the body of the
    innermost device loop, which becomes ``inner_statements``.
    """

    def enclosing_child(loop: ast.For) -> ast.For:
        return next(
            child
            for child in loop.body
            if isinstance(child, ast.For) and _encloses(child, state.inner_statements)
        )

    parent = state.for_node
    nest = enclosing_child(parent)
    while getattr(nest, HELION_LANE_LOOP_VAR_ATTR, None) is None:
        parent, nest = nest, enclosing_child(nest)
    lane_loops: dict[str, ast.For] = {}
    loop = nest
    while True:
        if (lane_var := getattr(loop, HELION_LANE_LOOP_VAR_ATTR, None)) is not None:
            lane_loops[lane_var] = loop
        if loop.body is state.inner_statements:
            break
        loop = enclosing_child(loop)

    def materialize(items: list[ast.AST | LanePlacement]) -> list[ast.AST]:
        result: list[ast.AST] = []
        for item in items:
            if not isinstance(item, LanePlacement):
                result.append(item)
                continue
            wrapper = state.vec_lane_wrappers.get(item.lane_var)
            _apply_wrapper_barriers(wrapper, item.barriers)
            inner = [*setup_by_lane[item.lane_var], *materialize(item.items)]
            if wrapper is None:
                lane_loops[item.lane_var].body = inner  # type: ignore[assignment]
            else:
                wrapper.vloop.body = inner  # type: ignore[assignment]
            result.append(lane_loops[item.lane_var])
        return result

    position = parent.body.index(nest)
    parent.body[position : position + 1] = materialize(placement)  # type: ignore[assignment]
    state.inner_statements = cast("list[ast.AST]", parent.body)


def _splice_lane_loops(state: DeviceLoopState, lane_vars: set[str]) -> None:
    """Take the lane loops of ``lane_vars`` out of the nest around the body, their bodies in their place.

    The nest is built around the body before the body exists
    (``codegen_device_loop``): a loop none of whose coordinates the body
    reads repeats the body for nothing, or wrongly (a read-modify-write
    nested in it runs once per lane), while ``check_lane_loop_nest``
    described the nest without it; the emitted nest is the checked one.
    A vectorized loop goes with its per-thread base and V-loop.  The
    setup computed from the loops' coordinates is out of the body
    already.
    """
    loop = state.for_node
    while loop.body is not state.inner_statements:
        child = next(
            child
            for child in loop.body
            if isinstance(child, ast.For) and _encloses(child, state.inner_statements)
        )
        lane_var = getattr(child, HELION_LANE_LOOP_VAR_ATTR, None)
        if lane_var is None or lane_var not in lane_vars:
            loop = child
            continue
        wrapper = state.vec_lane_wrappers.get(lane_var)
        inner = child.body if wrapper is None else wrapper.vloop.body
        position = loop.body.index(child)
        loop.body[position : position + 1] = inner
        if inner is state.inner_statements:
            state.inner_statements = cast("list[ast.AST]", loop.body)


def _reversed_lanes(state: DeviceLoopState) -> frozenset[str]:
    """The lane loops around the body that run from their last lane down.

    A reverse scan reverses a device loop's lane loops in place when it is
    lowered (``scan_ops._cute_scan_prepare_lane_direction``), so the nest
    says which way each loop runs; the first iteration of a reversed one is
    its last lane (``_cute_lane_scopes``).  The loops are read, not a lane
    variable's name: a later loop over the same block has the same lane
    variable and loops of its own, which may run the other way.
    """
    lanes: set[str] = set()
    loop = state.for_node
    while loop.body is not state.inner_statements:
        loop = next(
            child
            for child in loop.body
            if isinstance(child, ast.For) and _encloses(child, state.inner_statements)
        )
        lane_var = getattr(loop, HELION_LANE_LOOP_VAR_ATTR, None)
        if lane_var is not None and _lane_loop_runs_backwards(loop):
            lanes.add(lane_var)
    return frozenset(lanes)


def _carries(
    state: DeviceLoopOrGridState,
    axis_sizes: Mapping[int, int | None],
    around: Sequence[frozenset[str]],
) -> list[ast.AST]:
    """An assignment ``initial = output`` for each value that a loop around ``state``'s body carries.

    ``around`` holds the names that the values have ahead of each loop
    (``GenerateAST.carrying``).  The phi after the loop makes the two names one
    variable, so an iteration reads the output of the one before through the
    initial name.  An output that is no name, or that a loop around ``state`` has
    still to compute, can be another value on every thread.
    """
    outputs: dict[str, str] = {}
    if isinstance(state, DeviceLoopState):
        outputs = {initial: output for output, initial in state.carried_names.items()}
    other = " + ".join(f"cute.arch.thread_idx()[{axis}]" for axis in sorted(axis_sizes))
    return [
        statement_from_string(f"{initial} = {outputs.get(initial, other or '0')}")
        for initial in sorted(outputs.keys() | frozenset().union(*around))
    ]


class _BarrierContext(NamedTuple):
    """What ``add_thread_barriers`` needs to know about the threads running a body."""

    # For each round of barriers (``idle_threads.barrier_rounds``): the thread count along
    # every launch axis (the body runs on every thread of the launch, those a loop nested
    # in it addresses included), what the loops carry (``_carries``), and the place of the
    # root loop if the round is for later axes.
    rounds: list[tuple[dict[int, int | None], list[ast.AST], int | None]]
    # The per-thread index definitions of this loop and of every enclosing one (a device
    # loop's body addresses the grid's axes too), those of the outer dims of a tile apart
    # from the others, and the tile masks.
    definitions: list[ast.AST]
    outer_dims: list[ast.AST]
    masks: frozenset[str]
    # The values of the block-size constants (the bounds of the loops inside the body name
    # them).
    constants: dict[str, int]
    # The loops around this loop: the enclosing device loops, their per-thread loops and
    # the enclosing loops' lane loops (a lane nest is materialized after its body, so a
    # loop nested in the body sees the lane variables as names), whose variables are one
    # value each throughout the body, within the bounds of their headers (``AddressMaps``
    # models the loops around a body).
    enclosing: list[ast.For]


def _thread_barrier_context(state: DeviceLoopOrGridState) -> _BarrierContext:
    """What ``add_thread_barriers`` needs to know about the threads running ``state``'s body."""
    own, masks = state.lane_index_definitions()
    outer_dims: list[ast.AST] = []
    if isinstance(state, DeviceLoopState):
        outer_dims += state.outer_dim_definitions()
    constants: dict[str, int] = {}
    enclosing_loops: list[ast.For] = []
    try:
        fn = DeviceFunction.current()
    except NoCurrentFunction:
        # Unit tests build the loop states outside a device function.
        axis_sizes: dict[int, int | None] = dict(state.thread_axis_sizes)
        only = (axis_sizes, _carries(state, axis_sizes, ()), None)
        return _BarrierContext(
            [only], own, outer_dims, masks, constants, enclosing_loops
        )
    constants.update(block_size_constants(fn))
    codegen = fn.codegen
    # In program order, for the address maps to resolve each name to the
    # definition reaching the body: whatever the enclosing scopes defined so
    # far (a flattened tile's per-thread base, a coordinate a strategy
    # emitted straight into the kernel, an earlier loop over the same block
    # with its own index) may carry a thread coordinate into the body too,
    # then the enclosing loops' index definitions, then this loop's own.
    # The list at the bottom of the stack is the host wrapper's: what it
    # defines (a dynamic size unpacked from a shape) reaches the kernel as
    # an argument, one uniform value, not as a definition the body reads.
    definitions: list[ast.AST] = []
    for statements in codegen.statements_stack[1:]:
        for statement in statements:
            # The loops enclosing the body (this one among them, already in
            # its parent's list) are the body's structure, not definitions
            # reaching it.
            if (
                isinstance(state, DeviceLoopState)
                and isinstance(statement, ast.For)
                and _encloses(statement, state.inner_statements)
            ):
                continue
            definitions.append(statement)
    seen = {id(state)}
    for loops in codegen.active_device_loops.values():
        for enclosing in loops:
            if id(enclosing) not in seen:
                seen.add(id(enclosing))
                enclosing_definitions, enclosing_masks = (
                    enclosing.lane_index_definitions()
                )
                definitions.extend(enclosing_definitions)
                masks |= enclosing_masks
                # An enclosing loop's ``for`` statements join their parent's
                # list once its body is complete, so the loops around this
                # one are read from their states: the device loop's own
                # headers, its per-thread loops (a looped reduction's lane
                # loop and V-loop, with what they run before its body: the
                # lane's base index) and the lane loops it nests around its
                # body.
                if isinstance(enclosing, DeviceLoopState):
                    outer_dims += enclosing.outer_dim_definitions()
                    enclosing_loops.extend(enclosing.loop_headers())
                    inner_loops, _variables, inner_definitions, _tails = (
                        enclosing.per_thread_loops()
                    )
                    enclosing_loops.extend(inner_loops)
                    definitions.extend(inner_definitions)
                enclosing_loops.extend(enclosing.lane_loop_headers())
    definitions.extend(own)
    rounds = [
        (sizes, _carries(state, sizes, codegen.carried_initials), later_root)
        for sizes, later_root in barrier_rounds(
            codegen, thread_axis_sizes(fn, state.thread_axis_sizes)
        )
    ]
    return _BarrierContext(
        rounds, definitions, outer_dims, masks, constants, enclosing_loops
    )


def _add_barriers(
    items: list[ast.AST | LanePlacement],
    scopes: Sequence[LaneScope],
    rename_groups: Mapping[str, str],
    context: _BarrierContext,
    *,
    of_root: bool,
    inner_definitions: Sequence[ast.AST] = (),
    loop_headers: Sequence[ast.For],
    **nest: object,
) -> None:
    """``add_thread_barriers`` for each round of ``context``, and once more for the outer dims of a tile and for loops that begin at another place on each thread.

    The rounds take the index of an outer dim for one value on all threads.  The last run
    knows its definition, and adds a barrier ahead of the 9 here::

        for c, d in hl.tile([64, 4]):
            a[i, 0] = 6
            if ids[c] > 0:
                a[i, 0] = 9

    So they do for the variable of a loop.  The last run knows where it begins, and orders
    the two stores in ``for k in hl.grid(c.index, c.index + 2)`` with ``if ids[k] > 0``.

    It leaves out a pair where none can stand, as in a branch on ``ids[d]`` around both
    stores.  That is right if all threads make the same stores, which nothing here can tell
    (KNOWN_GAPS.md, cute-races-on-an-outer-dim-where-no-barrier-can-stand).  And it places
    none if the tile over ``c`` may end ahead of its threads and the 9 has no mask: a thread
    without an element loads a zero, and where that passes the test, its 9 would be the last
    one in each launch.  A kernel that one more barrier can hang gets none.
    """
    definitions = [*context.definitions, *inner_definitions]
    add = functools.partial(
        add_thread_barriers,
        items,
        scopes,
        rename_groups=rename_groups,
        masks=context.masks,
        constants=context.constants,
        loop_headers=loop_headers,
        tensor_dtypes=_tensor_dtypes(),
        grid=launch_grid(),
        **nest,
    )
    can_hang = waits_for_threads()
    for axis_sizes, carries, later_root in context.rounds:
        with later_barriers(later_root):
            add(
                axis_sizes=axis_sizes,
                definitions=definitions,
                carries=carries,
                # (``end_idle_threads`` asks for no later round where one can hang.)
                waits=later_root is None and can_hang,
                later_root=later_root,
            )
    loops = [*loop_headers, *definitions, *_statements(items)]
    if not can_hang and (context.outer_dims or loop_starts(loops)):
        try:
            add(
                axis_sizes=axis_sizes,
                definitions=[*definitions, *context.outer_dims],
                carries=carries,
                outer_dims=True,
                tile_masks=_tile_masks(),
                masks_beside_dims=current_masks_beside_dims(),
            )
        except MasksBesideDimsRefused:
            note_refused_root(DeviceFunction.current().codegen)
            raise
    _note_barriers(axis_sizes, of_root=of_root)


def _tile_masks() -> frozenset[str]:
    """The names of the masks of all tiles."""
    try:
        strategies = DeviceFunction.current().tile_strategy.strategies
    except NoCurrentFunction:
        # Unit tests build the loop states outside a device function.
        return frozenset()
    return frozenset().union(*(strategy.tile_mask_names() for strategy in strategies))


def _statements(items: Sequence[ast.AST | LanePlacement]) -> list[ast.AST]:
    return [
        statement
        for item in items
        for statement in (
            _statements(item.items) if isinstance(item, LanePlacement) else [item]
        )
    ]


def thread_axis_sizes(
    function: DeviceFunction, sizes: Mapping[int, int] | None = None
) -> dict[int, int | None]:
    """The threads of the launch along each axis, at least as many as ``sizes`` says.

    None for an axis whose size only the launch knows, such as ``block_size=SIZE`` with a
    module constant: ``launch_thread_axis_sizes`` has no size for it.
    """
    known = dict(sizes or {})
    for axis, size in function.codegen.launch_thread_axis_sizes().items():
        known[axis] = max(known.get(axis, 1), size)
    result: dict[int, int | None] = dict(known)
    env = CompileEnvironment.current()
    for axis, block, _extent in function.tile_strategy.symbolic_thread_blocks():
        source = env.block_sizes[block].block_size_source
        # The block of a grid holds its step, and one thread runs the loop.
        if isinstance(source, FixedBlockSizeSource) and source.grid_step:
            continue
        # A size that another loop gives the axis is the one of the launch.
        if axis < len(MAX_THREAD_BLOCK_DIMS) and known.get(axis, 1) == 1:
            result[axis] = None
    return result


def launch_grid() -> dict[int, int]:
    """The CTAs of the launch along each axis: ``block_idx()[axis]`` is below that number.

    Empty where only the launch knows them, or where the grid is not that of one root
    loop (several of them, or a grid that the host's wrapper chooses).  A cluster has an
    axis of its own behind the grid's."""
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        return {}
    pid = function.pid
    if isinstance(pid, L2GroupingProgramIDs):
        pid = pid.parent_strategy
    if (
        pid is None
        or type(pid) not in (FlatProgramIDs, XYZProgramIDs)
        or pid.shared_pid_var is not None
        or function.cute_state.lanes.launch_grid_multiplier != 1
        or cute_codegen_state(function.codegen).wrapper_plans
    ):
        return {}
    counts = (
        [axis.static_num_pids() for axis in pid.pid_info]
        if isinstance(pid, XYZProgramIDs)
        else [pid.static_grid_size()]
    )
    return {axis: count for axis, count in enumerate(counts) if count is not None}


def _tensor_dtypes() -> dict[str, torch.dtype]:
    """The dtypes of the kernel's tensor arguments by name.  Two of them can be views of one storage."""
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        # Unit tests build the loop states outside a device function.
        return {}
    return {
        argument.name: argument.fake_value.dtype
        for argument in function.arguments
        if isinstance(argument, TensorArg)
    }


def waits_for_threads() -> bool:
    """Whether the kernel gets no barrier beyond those of the older rules: it might hang (``another_barrier_can_hang``)."""
    try:
        function = DeviceFunction.current()
    except NoCurrentFunction:
        return False
    return another_barrier_can_hang(function.codegen)


def _in_divergent_control_flow() -> bool:
    """Whether the statements being generated sit in a branch or loop
    (``GenerateAST.divergent_control_flow``), whose condition or length a CuTe
    SIMT thread may evaluate differently from its neighbours."""
    try:
        return DeviceFunction.current().codegen.divergent_control_flow_depth > 0
    except NoCurrentFunction:
        return False


def add_lane_nest_barriers(
    state: DeviceGridState,
    placement: list[ast.AST | LanePlacement],
    scopes: Sequence[LaneScope],
    rename_groups: Mapping[str, str],
) -> None:
    """Order across threads the accesses of a root body placed around its lane loops.

    The barriers separate the accesses of one tensor that threads differing
    along a shared thread axis could reorder (``add_thread_barriers``, in
    place on ``placement``).
    """
    context = _thread_barrier_context(state)
    _add_barriers(
        placement,
        scopes,
        rename_groups,
        context,
        of_root=True,
        loop_headers=context.enclosing,
    )


def _note_barriers(sizes: Mapping[int, int | None], *, of_root: bool) -> None:
    """``idle_threads.note_barriers`` for the kernel being generated."""
    try:
        codegen = DeviceFunction.current().codegen
    except NoCurrentFunction:
        return
    note_barriers(codegen, sizes, of_root=of_root)
