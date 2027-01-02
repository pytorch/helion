"""Which threads a reduction combines, and whether the launch has them there (CuTe).

Role: analysis, and a device-body pass (``size_shared_reductions``).

Codegen gives a sum its threads when it reaches it, but only the launch settles the thread
block: a later loop can claim one more axis, or make one wider.  A reduction can then
combine threads that hold other elements, and be wrong without an error.
``refuse_parted_reductions`` refuses such a launch.  Or there are more groups of threads
than codegen knew, for which ``size_shared_reductions`` makes room.

The threads of axis 2 hold the elements of a sum here, and those of axis 0 four rows::

    _cute_grouped_reduce_warp(
        v, "sum", ..., thread_idx()[0] + thread_idx()[2] * 4, pre=4, group_span=16
    )

It adds up every fourth of 16 threads that follow one another.  Under ``block=(4, 1, 4)``
these hold the four elements.  But another loop can claim axis 1, as for a free
``hl.arange(64)``, and under ``(4, 64, 4)`` all 16 hold the first element.

There are four ways to combine threads:

- A plain ``cute.arch.warp_reduction_sum(v, threads_in_group=4)`` adds up four threads that
  follow one another, whichever axis the elements are on.  The call does not name the axis,
  so its emitter keeps it in ``CuteLaneState.warp_reductions``.
- The grouped helpers take the thread's lane, as above.  Most let the threads of a warp
  shuffle, which pairs them by their place in the warp (``_shuffled_threads``).
- In shared memory a thread writes to the place of its lane.  The lane leaves out an axis
  that its emitter did not know, and threads along it write to one place.  That is right if
  they hold the same value, as those of an axis that only another phase uses do.  Else
  ``size_shared_reductions`` adds the axis to the lane.  But if an axis that the lane knows
  got wider, its threads run into the next group's places.
- The sums over a whole block or a cluster of blocks need a launch of just their threads,
  on the axis that the elements are on.

A launch can also be wider along a sum's own axis than the sum needs, by whole groups.  They
can be the warps of a longer sum, whose parts another stage adds up
(``resident_sequence.py``).  Else the first group has all elements, and its sum is right.  The
threads past it add up other elements, also past the end of the row.  Where the row's mask
keeps them from storing, the kernel is right, so such a launch is not refused here.  Where
nothing does, they store a wrong sum, too (``KNOWN_GAPS.md``,
``cute-row-of-a-loop-between-two-over-one-registered-block``).

If all threads hold one value, a warp's shuffles may join any of them.  ``hl.zeros([k])`` and
``x[i].expand(k)`` are such values, and so is what an earlier sum gives all its threads.

``hl.reduce`` with a function of the user's own proves its launch where it is written
(``reduce_ops.py``, ``carried_fold_lowering.py``).
"""

from __future__ import annotations

import ast
import itertools
import math
from typing import TYPE_CHECKING
from typing import NoReturn
from typing import TypeGuard

from ... import exc
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import comparison_is_always_true
from ._ast_pass_utils import is_name_assign
from .lane_loops.markers import _is_lane_reduce_marker_assign
from .lane_loops.owner_guards import _linear_thread_axis_strides
from .lane_loops.owner_guards import _resolve_scalar_definition
from .lane_loops.owner_guards import thread_axes_behind_inputs
from .reduce_call import CLUSTER_REDUCES
from .reduce_call import GROUPED_SHARED_REDUCES
from .reduce_call import ReduceScope
from .reduce_call import fits_a_warp_butterfly
from .reduce_call import int_keyword
from .reduce_call import runtime_lane_type
from .reduce_routing import cooperative_column_share
from .reduce_routing import use_interleaved_shared_reduce
from .simplify_proven_bounds import _INT32_MAX
from .simplify_proven_bounds import _integer_interval

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..device_function import DeviceFunction
    from .state import CuteLaneState
    from .state import WarpReduction

_GROUPED = GROUPED_SHARED_REDUCES | {
    ReduceScope.SHARED_TREE.value,
    ReduceScope.WARP.value,
}
_FRAGMENT = ReduceScope.SHARED_TWO_STAGE_FRAGMENT.value
_OF_A_WHOLE_BLOCK = CLUSTER_REDUCES | {ReduceScope.BLOCK.value}
# The place of the lane among a helper's arguments, where it is not the fourth.
_LANE_ARGUMENT = {
    _FRAGMENT: 4,
    ReduceScope.CLUSTER_ONLINE_PAIR.value: 2,
    ReduceScope.CLUSTER_WARP_ONLINE_PAIR.value: 2,
}


def grouped_reductions(
    statements: Sequence[ast.AST], helpers: Collection[str] = _GROUPED
) -> Iterator[tuple[ast.Call, str, int]]:
    """The calls of ``helpers``, each with its name and the threads of a group.  By default
    those that combine groups of threads of one block."""
    for statement in statements:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in helpers
                and (span := int_keyword(node, "group_span")) is not None
                and span > 0
            ):
                yield node, node.func.id, span


def _is_plain_warp_reduction(call: ast.Call) -> bool:
    return (call_path_str(call.func) or "").startswith("cute.arch.warp_reduction")


def note_warp_reductions(statements: Sequence[ast.AST], state: CuteLaneState) -> None:
    """Note the markers in ``statements`` that end as a plain ``cute.arch.warp_reduction_*``
    and say on which axes their threads are, as for tiles that a reshape merges::

        total = _helion_lane_reduce(
            v, "sum", ..., threads_in_group=32, group_span=32, group_lane_expr=...
        )

    Ahead of here ``resolve_pruned_lane_owners`` can have made a grouped helper of one, which
    has the lane.  A note would count for another sum over 32 threads then."""
    for statement in statements:
        for node in ast.walk(statement):
            marker = _is_lane_reduce_marker_assign(node)
            if marker is not None and marker.group_pre == 1 and marker.group_lane_expr:
                strides = _linear_thread_axis_strides(marker.group_lane_expr)
                if marker.group_span <= 32 and strides is not None:
                    state.record_warp_reduction(marker.group_span, strides)


def _warp_reductions_left(
    statements: Sequence[ast.AST], recorded: Collection[WarpReduction]
) -> set[WarpReduction]:
    """Those of the ``recorded`` plain warp reductions that dead code elimination has left
    in ``statements``, by their number of threads."""
    if not recorded:
        return set()
    left = {
        int_keyword(node, "threads_in_group")
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and _is_plain_warp_reduction(node)
    }
    return {reduction for reduction in recorded if reduction.threads in left}


def size_shared_reductions(
    device_function: DeviceFunction, dims: Sequence[int], block_sizes: Mapping[str, int]
) -> None:
    """Give each group of threads in the launch block ``dims`` its places in shared memory.
    ``block_sizes`` are the values of the names ``_BLOCK_SIZE_0``, ..."""
    _size_shared_reductions(
        [*device_function.preamble, *device_function.body],
        dims,
        device_function.variable_renames(),
        block_sizes,
        device_function.cute_state.lanes.warp_reductions,
    )


def _size_shared_reductions(
    statements: Sequence[ast.AST],
    dims: Sequence[int],
    renames: Mapping[str, str] | None = None,
    block_sizes: Mapping[str, int] | None = None,
    warp_reductions: Collection[WarpReduction] = (),
) -> None:
    """Codegen counts the groups of a reduction when it reaches it, and a later loop can add
    more.  All 128 threads of this sum are one group until the range claims axis 2::

        for i in hl.tile(x.size(0)):
            out[i] = hl.zeros([i, 512]).sum(-1) + x[i]
        hl.barrier()
        for i in hl.tile(y.size(0)):
            c = hl.arange(8)
            y[i, c] = y[i, c] + 1

        _cute_grouped_reduce_shared_two_stage(..., pre=8, group_span=128, group_count=1)

    Under ``block=(8, 16, 8)`` seven more groups store behind the places of the first, which
    stops the kernel with an illegal address or changes other values in shared memory.

    Nor does codegen know the threads of a range above a reduction.  Here each of the eight
    adds up a column of its own, and as one group they would write to the same places::

        columns = hl.arange(8)
        for k in hl.tile(w.size(1)):
            total = total + w[i, k, columns].sum(0)

        lane = cute.arch.thread_idx()[0]  # codegen
        lane = cute.arch.thread_idx()[0] + cute.arch.thread_idx()[1] * 64  # now"""
    calls = list(grouped_reductions(statements, _GROUPED - {ReduceScope.WARP.value}))
    definitions = _definitions(statements) if calls else {}
    shared: dict[int, set[int]] = {}
    for call, name, _ in calls:
        strides = _linear_thread_axis_strides(_lane_of(call, name, definitions))
        axes = {axis for axis, size in enumerate(dims) if size > 1}
        if strides is not None and (axes := axes - strides.keys()):
            shared[id(call)] = axes
    if shared:
        other_values = {
            id(call): axes & shared[id(call)]
            for call, axes in thread_axes_behind_inputs(
                statements,
                renames or {},
                lambda call: id(call) in shared,
                _passed_by_all(dims, block_sizes or {}),
                _joined_by(definitions, warp_reductions, dims),
            )
        }
        for call, name, span in calls:
            for axis in sorted(other_values.get(id(call), ())):
                _add_axis_to_lane(statements, call, name, span, axis, dims)
        definitions = _definitions(statements)
    for call, name, span in calls:
        groups = int_keyword(call, "group_count")
        strides = _linear_thread_axis_strides(_lane_of(call, name, definitions))
        if groups is None or strides is None:
            continue
        there = max(_lanes(strides, dims)) // span + 1
        sizes = {"group_count": there, "num_threads": there * span}
        for keyword in call.keywords if there > groups else ():
            if keyword.arg in sizes:
                keyword.value = ast.Constant(value=sizes[keyword.arg])


def _add_axis_to_lane(
    statements: Sequence[ast.AST],
    call: ast.Call,
    name: str,
    span: int,
    axis: int,
    dims: Sequence[int],
) -> None:
    """Let the threads along ``axis`` take places behind those of the groups that the lane of
    ``call`` has: a multiple of ``span`` further on, so each keeps its place in its group."""
    lane = _lane_of(call, name, _definitions(statements))
    strides = _linear_thread_axis_strides(lane)
    assert strides is not None
    if axis in strides:
        return  # A reduction with the same lane needed it, too (``argmax``).
    casts = (ast.unparse(n.func) for n in ast.walk(lane) if _casts_an_index(n))
    cast = next(casts, "")
    step = (max(_lanes(strides, dims)) // span + 1) * span
    wider = f"{ast.unparse(lane)} + {cast}(cute.arch.thread_idx()[{axis}]) * {step}"
    number = _LANE_ARGUMENT.get(name, 3)
    lane_name = call.args[number]
    if not isinstance(lane_name, ast.Name):
        call.args[number] = ast.parse(wider, mode="eval").body
        return
    # Only reductions read a lane's name.  A split body can hold it more than once.
    for root in statements:
        for statement in ast.walk(root):
            if is_name_assign(statement) and assigned_name(statement) == lane_name.id:
                statement.value = ast.parse(wider, mode="eval").body


def _casts_an_index(node: ast.AST) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and "thread_idx" in ast.unparse(node.args[0])
    )


def _definitions(statements: Sequence[ast.AST]) -> dict[str, ast.AST]:
    return {
        statement.targets[0].id: statement.value
        for root in statements
        for statement in ast.walk(root)
        if is_name_assign(statement) and isinstance(statement.targets[0], ast.Name)
    }


def _lane_of(call: ast.Call, name: str, definitions: dict[str, ast.AST]) -> ast.expr:
    """The lane that the helper ``name`` gets for each thread."""
    lane = _resolve_scalar_definition(
        call.args[_LANE_ARGUMENT.get(name, 3)], definitions
    )
    assert isinstance(lane, ast.expr)
    return lane


def refuse_parted_reductions(
    device_function: DeviceFunction, dims: Sequence[int], block_sizes: Mapping[str, int]
) -> None:
    """Refuse the launch block ``dims`` if a reduction combines threads in it that hold
    other elements.  ``size_shared_reductions`` has run, with the same ``block_sizes``."""
    _refuse_parted_reductions(
        [*device_function.preamble, *device_function.body],
        device_function.cute_state.lanes.warp_reductions,
        dims,
        device_function.variable_renames(),
        block_sizes,
    )


def _refuse_parted_reductions(
    statements: Sequence[ast.AST],
    warp_reductions: Collection[WarpReduction],
    dims: Sequence[int],
    renames: Mapping[str, str] | None = None,
    block_sizes: Mapping[str, int] | None = None,
) -> None:
    def joins_one_value(span: int, wanted: Callable[[ast.Call], bool]) -> bool:
        """Whether all threads hold one value in each call that is ``wanted``, which any
        ``span`` of them may join then: ``(hl.zeros([k]) + y[i]).sum(-1)``."""
        if math.prod(dims) % span or not fits_a_warp_butterfly(span):
            return False
        found = thread_axes_behind_inputs(
            statements,
            renames or {},
            wanted,
            _passed_by_all(dims, block_sizes or {}),
            _joined_by(_definitions(statements), warp_reductions, dims),
        )
        return not any(axes for _, axes in found)

    for threads, strides in _warp_reductions_left(statements, warp_reductions):

        def joins_them(call: ast.Call, threads: int = threads) -> bool:
            joined = int_keyword(call, "threads_in_group")
            return _is_plain_warp_reduction(call) and joined == threads

        lanes = _lanes(dict(strides), dims)
        short = _axis_that_lacks_threads(dict(strides), 1, threads, dims)
        if (
            short is not None or _parts_a_group(lanes, threads, threads)
        ) and not joins_one_value(threads, joins_them):
            _refuse_a_parted_group(threads, dims, short)
    calls = list(grouped_reductions(statements))
    of_a_block = list(grouped_reductions(statements, _OF_A_WHOLE_BLOCK))
    definitions = _definitions(statements) if calls or of_a_block else {}
    for call, name, span in of_a_block:
        strides = _linear_thread_axis_strides(_lane_of(call, name, definitions))
        if strides and (short := _axis_that_lacks_threads(strides, 1, span, dims)):
            _refuse_a_parted_group(span, dims, short)
        if (
            math.prod(dims) != span
            or strides is None
            or _lanes(strides, dims) != list(range(span))
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"a reduction over a whole block of {span} threads, but not in the launch "
                f"block {tuple(dims)}, which another loop can have made wider",
            )
    for call, name, span in calls:
        lane = _lane_of(call, name, definitions)
        strides = _linear_thread_axis_strides(lane)
        if strides is None:
            # The lane is the thread's number in the launch, and the elements are on axis 0
            # (``_cute_runtime_lane_group_params``).  Under (32, 2, 1) a group of 64 has the
            # first 32 elements twice.
            if runtime_lane_type(lane) is None:  # (No emitter is known to write one.)
                raise exc.BackendUnsupported(
                    "cute",
                    f"a reduction over {span} threads by the lane {ast.unparse(lane)}, "
                    "which is no sum of thread indices",
                )
            if dims[0] % span:
                _refuse_a_parted_group(span, dims, (0, span))
            continue
        lanes = _lanes(strides, dims)
        if name != ReduceScope.WARP.value and len(set(lanes)) < math.prod(
            dims[axis] for axis in strides
        ):
            raise exc.BackendUnsupported(
                "cute",
                "threads that hold other values share places in shared memory: a reduction "
                f"has {int_keyword(call, 'group_count')} groups of {span} threads, but not "
                f"in the launch block {tuple(dims)}",
            )
        pre = int_keyword(call, "pre") or 1
        values = _resolve_scalar_definition(call.args[0], definitions)
        joined = _shuffled_threads(call, name, pre, span, values)
        short = _axis_that_lacks_threads(strides, pre, span, dims)
        if (short is not None or _parts_a_group(lanes, joined, span)) and not (
            name == ReduceScope.WARP.value
            and pre < span  # (Else the helper goes by the lanes, not by the threads.)
            and joins_one_value(span, lambda other, call=call: other is call)
        ):
            _refuse_a_parted_group(span, dims, short)


def _joined_by(
    definitions: dict[str, ast.AST],
    warp_reductions: Collection[WarpReduction],
    dims: Sequence[int],
) -> Callable[[ast.Call], set[int] | None]:
    """For a reduction in the launch block ``dims``: along which axes all threads get one
    result.  None for any other call, and for a reduction whose groups are not alike."""

    def along(strides: Mapping[int, int], span: int, pre: int) -> set[int] | None:
        axes = [axis for axis, stride in strides.items() if stride]
        threads = itertools.product(*(range(size) for size in reversed(dims)))
        groups: dict[tuple[int, int], dict[int, tuple[int, ...]]] = {}
        for lane, thread in zip(_lanes(strides, dims), threads, strict=True):
            place = tuple(thread[-1 - axis] for axis in axes)
            group = groups.setdefault((lane // span, lane % span % pre), {})
            if group.setdefault(lane, place) != place:
                return None
        # Each group has to be a block of threads, and the blocks have to cut each axis into
        # equal parts.  Under (96, 2, 1) the second group of 64 lanes x + 96 * y has 32 threads
        # of each row, and the first one 64 of one row.  Then the result depends on the row,
        # even if the value that goes in does not.
        parts: list[dict[int, set[int]]] = [{} for _ in axes]
        for group in groups.values():
            sides = [set(side) for side in zip(*group.values(), strict=True)]
            if math.prod(map(len, sides)) != len(group):
                return None
            for part, side in zip(parts, sides, strict=True):
                if any(part.setdefault(at, side) != side for at in side):
                    return None
        if any(len(set(map(len, part.values()))) > 1 for part in parts):
            return None
        return {
            axis
            for axis, part in zip(axes, parts, strict=True)
            if len(part[0]) == dims[axis]
        }

    def joined(call: ast.Call) -> set[int] | None:
        if _is_plain_warp_reduction(call):
            threads = int_keyword(call, "threads_in_group")
            found = [
                along(dict(strides), own, 1)
                for own, strides in warp_reductions
                if own == threads
            ]
            known = [axes for axes in found if axes is not None]
            # (None leaves the axes of the value that goes in, as the call names no lane.  That
            # is right: a launch in which these groups are no blocks of threads is refused,
            # or all threads hold one value, and then they have one result.)
            return set.intersection(*known) if found and known == found else None
        name = call_path_str(call.func)
        span = int_keyword(call, "group_span")
        # (The helper for a fragment returns nothing.  It fills its second argument.)
        if name is None or name not in _GROUPED - {_FRAGMENT}:
            return None
        if span is None or span <= 0:
            return None
        lane = _lane_of(call, name, definitions)
        strides = _linear_thread_axis_strides(lane)
        if runtime_lane_type(lane) is not None:
            # The number that a thread has in the launch.
            strides = {0: 1, 1: dims[0], 2: dims[0] * dims[1]}
        pre = int_keyword(call, "pre") or 1
        return None if strides is None else along(strides, span, pre)

    return joined


def _passed_by_all(
    dims: Sequence[int], block_sizes: Mapping[str, int]
) -> Callable[[ast.Compare], bool]:
    """Whether all threads of the launch block ``dims`` pass a test, as they do
    ``cute.arch.thread_idx()[2] < 4`` under ``(8, 32, 4)``."""
    x, y, z = dims
    bounds = {name: (size, size, 0) for name, size in block_sizes.items()}

    def interval(node: ast.expr) -> tuple[int, int] | None:
        found = _integer_interval(
            node,
            bounds=bounds,
            thread_block_dims=(x, y, z),
            block_grid_dims=(_INT32_MAX, _INT32_MAX, _INT32_MAX),
        )
        return None if found is None else found[:2]

    return lambda test: comparison_is_always_true(test, interval)


def _shuffled_threads(
    call: ast.Call, name: str, pre: int, span: int, values: ast.AST
) -> int:
    """How many threads that follow one another in a warp a grouped reduction of ``values``
    joins by shuffles, or 1.  All other threads read a value from the place of its lane,
    wherever the thread is that has it."""
    in_a_warp = min(span, 32)
    if name == ReduceScope.SHARED_TREE.value:
        return 1
    if name == ReduceScope.SHARED_COLUMNS.value and pre > 1:
        fold = next((k.value for k in call.keywords if k.arg == "fold"), None)
        how = fold.value if isinstance(fold, ast.Constant) else "serial"
        if how == "cooperative":
            # (A list that is filled later is empty here.  One column takes the most shuffles.)
            width = len(values.elts) if isinstance(values, ast.List) else 1
            return cooperative_column_share(pre, max(width, 1), span)
        return in_a_warp if how == "warp" and pre < 32 else 1
    if pre >= 32 and (
        name == _FRAGMENT
        or (
            name == ReduceScope.SHARED_TWO_STAGE.value
            and use_interleaved_shared_reduce(pre, span)
        )
    ):
        # (A warp holds no two threads of a sum.)
        return 1
    return in_a_warp


def _lanes(strides: Mapping[int, int], dims: Sequence[int]) -> list[int]:
    """The lane of each thread of the launch block ``dims``, in the order in which the
    threads follow one another."""
    lanes = [0]
    for axis, size in enumerate(dims):
        step = strides.get(axis, 0)
        lanes = [lane + index * step for index in range(size) for lane in lanes]
    return lanes


def _parts_a_group(lanes: Sequence[int], joined: int, span: int) -> bool:
    """Whether ``joined`` threads that follow one another do not have ``joined`` lanes that
    do, or a group of ``span`` lanes has no thread for one.

    More than 32 threads are joined warp by warp, and each warp is found by its lane.  So
    another axis may stand between whole warps."""
    first = [lanes[number - number % joined] for number in range(len(lanes))]
    parted = any(
        lane != start + number % joined or start % joined
        for number, (lane, start) in enumerate(zip(lanes, first, strict=True))
    )
    there = set(lanes)
    return (
        parted
        or not fits_a_warp_butterfly(joined)
        or len(there) != span * len({lane // span for lane in there})
    )


def _axis_that_lacks_threads(
    strides: Mapping[int, int], pre: int, span: int, dims: Sequence[int]
) -> tuple[int, int] | None:
    """An axis of a sum along which the launch block ``dims`` has fewer threads than the
    sum's lane counts, and that number.

    With the lane ``thread_idx()[1] + thread_idx()[2] * 32`` a sum of 128 threads adds up
    four elements along axis 2, in 32 rows along axis 1.  Under (1, 128, 1) there are 128
    threads with 128 lanes that follow one another, too.  But all of them hold the first
    element."""
    # (Axes that had one thread for codegen have the stride of the next one.  A sum of one
    # thread can have a lane without an axis, 0.)
    order = sorted((stride, axis) for axis, stride in strides.items())
    for (stride, axis), (end, _) in itertools.pairwise([*order, (span, 0)]):
        if pre <= stride < span and stride * dims[axis] < min(end, span):
            return axis, min(end, span) // stride
    return None


def _refuse_a_parted_group(
    span: int, dims: Sequence[int], short: tuple[int, int] | None = None
) -> NoReturn:
    if short is not None:
        axis, threads = short
        raise exc.BackendUnsupported(
            "cute",
            f"a reduction over {span} threads counts on {threads} along axis {axis}, but "
            f"the launch block {tuple(dims)} has {dims[axis]} there",
        )
    raise exc.BackendUnsupported(
        "cute",
        f"a reduction combines groups of {span} threads that follow one another, but not "
        f"in the launch block {tuple(dims)}, whose axes another loop can have made wider",
    )
