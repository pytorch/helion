"""Views that split or merge literal dims, which Triton holds in more lanes than elements."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.utils._sympy.functions import FloorDiv

from ..language._tracing_ops import _mask_to
from ..language.creation_ops import full
from ..language.distributed_ops import remote_barrier
from ..language.distributed_ops import wait_async_remote_copy
from ..language.distributed_ops import wait_recv_async_remote_copy
from ..language.view_ops import subscript
from .compile_environment import CompileEnvironment
from .compile_environment import _to_sympy
from .inductor_lowering import PointwiseLowering
from .inductor_lowering import ReductionLowering
from .literal_dims import IDENTITY_TARGETS
from .node_masking import METADATA_TARGETS
from .node_masking import LaneReads
from .rebound_dims import VIEW_TARGETS
from .roll_reduction import rebuilt_per_chunk

if TYPE_CHECKING:
    from .device_ir import GraphInfo

_SQUEEZES = {
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
}

# In a loop over the chunks of a literal dim, they print it with the lanes of a chunk.
_PRINT_THEIR_SHAPE = (
    VIEW_TARGETS
    | _SQUEEZES
    | {
        full,
        torch.ops.aten.cat.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.full.default,
    }
)

# As ``reshape(2, -1)`` behind a transpose
_READ_A_SIZE = {*METADATA_TARGETS, torch.ops.aten.sym_numel.default}

# A program with one of them waits for others, as those of several root loops may
# (``CompileEnvironment.has_barrier``).
_WAITS = {remote_barrier, wait_async_remote_copy, wait_recv_async_remote_copy}

# Each lane is a value of its own for a moment, so that the generated code grows with them.
MOST_REGROUPED_LANES = 128

# Partial sums of other rows than in eager may not become much larger: the sums 1 and 1 times
# 1e39 are inf and inf in fp32, but 2 and -1 are inf and -inf, which add up to NaN.
MOST_GROWTH = 2**32

# Copies of them along a tile or a slice, whose length is not known here, are no more.
MOST_COPIES = 2**31


class Regrouped(NamedTuple):
    """Literal dims of a view, for which the order of the lanes is not that of the
    elements: the 6 of ``[t, 6]`` as ``[2 * t, 3]``."""

    # The dims of the source, and those of the result that hold the same elements
    dims: range
    new_dims: range
    # The tile or slice ahead of the literal sizes, those sizes, and the tile behind them:
    # here ``[t]``, ``[6]`` and ``[2, 3]``, and ``[]``
    ahead: list[sympy.Expr]
    source: list[int]
    result: list[int]
    behind: list[sympy.Expr]

    def held(self) -> tuple[int, int]:
        """The numbers of the lanes of the source and of the result."""
        return math.prod(map(_lanes, self.source)), math.prod(map(_lanes, self.result))

    def lanes(self) -> list[int]:
        """The lane of the source that holds the element of each lane of the result.  A lane
        without an element takes the last one, which has none either."""
        old, new = self.held()
        order = []
        for lane in range(new):
            at = _places(lane, [*map(_lanes, self.result)])
            if all(place < size for place, size in zip(at, self.result, strict=True)):
                places = _places(_number(at, self.result), self.source)
                order.append(_number(places, [*map(_lanes, self.source)]))
            else:
                order.append(old - 1)
        return order


def _lanes(size: int) -> int:
    return CompileEnvironment.current().backend.static_rdim_size(size)


def _places(number: int, sizes: Sequence[int]) -> list[int]:
    """The place along each of the dims ``sizes`` of the element ``number``."""
    found = []
    for size in reversed(sizes):
        number, place = divmod(number, size)
        found.append(place)
    return found[::-1]


def _number(places: Sequence[int], sizes: Sequence[int]) -> int:
    found = 0
    for place, size in zip(places, sizes, strict=True):
        found = found * size + place
    return found


def regrouped_literals(
    source: Sequence[int | torch.SymInt], result: Sequence[int | torch.SymInt]
) -> list[Regrouped] | None:
    """The literal dims of a view of ``source`` as ``result`` for which the order of the
    lanes is not that of the elements, or None where that holds for others.

    Triton holds a literal dim in a power of two of lanes, 6 elements in 8.  As ``[2, 3]``
    they are held in 2 x 4 lanes, and element 3 is in lane 4, not in lane 3.  As ``[3, 2]``,
    in 4 x 2 lanes, every element stays in its lane: only a dim behind the first one of its
    group moves others.
    """
    found = []
    for dims, new_dims in view_groups(source, result):
        shapes = [
            [size for size in map(_to_sympy, shape) if size != 1]
            for shape in (
                source[dims.start : dims.stop],
                result[new_dims.start : new_dims.stop],
            )
        ]
        ahead, behind = _take_tile(shapes, 0), _take_tile(shapes, -1)
        old, new = ([size for size in sizes if size != 1] for sizes in shapes)
        if not any(map(_may_have_spare_lanes, [*old[1:], *new[1:]])):
            continue
        if not all(size.is_Integer for size in [*old, *new]):
            return None
        group = Regrouped(
            dims, new_dims, ahead, [*map(int, old)], [*map(int, new)], behind
        )
        if (
            math.prod(group.source) != math.prod(group.result)
            or max(group.held()) > MOST_REGROUPED_LANES
        ):
            return None
        found.append(group)
    return found


def _take_tile(shapes: list[list[sympy.Expr]], end: int) -> list[sympy.Expr]:
    """The tile that the first dims (``end`` 0) or the last ones (-1) of both shapes hold,
    whose lanes stay where they are, taken out of them: of ``[t, 6]`` as ``[t // 2, 3, 4]``
    the ``t // 2``, which leaves ``[2, 6]`` as ``[3, 4]``.  The first dims may hold a
    slice instead, as spare lanes behind all of its elements move none of them."""
    if not all(shapes):
        return []
    (count, tile, parts), (new_count, new_tile, new_parts) = (
        _share(sizes[end]) for sizes in shapes
    )
    if (
        tile != new_tile
        or not tile.free_symbols
        or not (end == 0 or _has_only_tiles(tile))
    ):
        return []
    most = math.lcm(parts, new_parts)
    if parts != new_parts and most.bit_count() != 1:
        # A tile is a power of two: it is four times its quarter, but not six times
        # ``t // 6``, which leaves some of it out.
        return []
    shapes[0][end] = sympy.Integer(count * most // parts)
    shapes[1][end] = sympy.Integer(new_count * most // new_parts)
    return [tile if most == 1 else cast("sympy.Expr", FloorDiv(tile, most))]


def _share(size: sympy.Expr) -> tuple[int, sympy.Expr, int]:
    """``size`` as a number of the parts of a tile: ``3 * (t // 2)`` is 3 of 2.  And
    ``2 * (t // 6)`` is 2 of 6, not 1 of 3: with a tile of 16 it is 4, and ``t // 3`` 5."""
    factor, tile = size.as_coeff_Mul()
    # (Where a guard says that 2 divides ``t``, torch writes ``t / 2``.)
    share = cast("sympy.Rational", factor)
    parts = share.q
    if isinstance(tile, FloorDiv) and isinstance(tile.args[1], sympy.Integer):
        parts *= int(tile.args[1])
        tile = cast("sympy.Expr", tile.args[0])
    return share.p, tile, parts


def _has_only_tiles(size: sympy.Expr) -> bool:
    env = CompileEnvironment.current()
    blocks = [env.get_block_id(symbol) for symbol in size.free_symbols]
    return all(
        block is not None and not env.block_sizes[block].reduction for block in blocks
    )


def _may_have_spare_lanes(size: sympy.Expr) -> bool:
    """Whether a dim may have lanes without an element: a literal 6 has two, and a full
    slice, held in a power of two of lanes or in chunks, has some at most lengths."""
    count, tile, _ = _share(size)
    return _lanes(count) != count or not _has_only_tiles(tile)


def _is_only_added_up(
    node: torch.fx.Node,
    origin: Sequence[int | torch.SymInt],
    group: Regrouped,
    origins: dict[torch.fx.Node, Sequence[int | torch.SymInt]],
) -> bool:
    """Whether ``node`` leaves the dims of ``group`` in as many lanes, and its readers only
    add all of those up: rows ``[2, 3]`` as ``[6]``, summed, or six as ``[2, 3]``:

        sum_1 = tl.sum(view, 2)
        sum_2 = tl.sum(sum_1, 1)

    The first sum is right in any order, as every lane without an element holds a 0, or a
    ``_mask_to`` would stand ahead of it.  The masks of the others must leave out no lane
    that has an element.  With ``.sum(1)`` first, that of the 3 drops the lanes 3 and 7.

    ``origin`` is the shape whose elements the lanes hold.  Another view among the readers
    gets it in ``origins``."""
    held, new_held = group.held()
    value = node.meta["val"]
    dims = [
        dim
        for dim in group.new_dims
        if isinstance(value.shape[dim], int) and value.shape[dim] != 1
    ]
    # (The 2 of [2 * t, 3] is no dim that a sum could take.)
    if held != new_held or [value.shape[dim] for dim in dims] != group.result:
        return False

    # Each value made of ``node``, with the dims of the view that its own are, and how many
    # times the sums along one of ``dims`` it can be, which are of other rows than in
    # eager: 0 for a value without such sums.
    # (A dim of one element may hold copies later, by ``expand`` or an operand that is
    # longer, and is none of the view's.)
    long = _longer_than_one(range(value.ndim), value.shape)
    every = [dim if dim in long else None for dim in range(value.ndim)]
    made = {node: (every, 0.0)}
    user, users = node, {*node.users}
    while users:
        # In the order of the graph
        user = user.next
        if user not in users:
            continue
        users.remove(user)
        if user.target in _READ_A_SIZE:
            continue
        sources = [arg for arg in user.all_input_nodes if arg in made]
        axes, growth = made[sources[0]][0], max(made[arg][1] for arg in sources)
        val = user.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or growth > MOST_GROWTH
            or any(made[arg][0] != axes for arg in sources)
        ):
            return False
        if growth and not all(
            _holds_partial_sums(arg.meta["val"].dtype, val.dtype) for arg in sources
        ):
            return False
        if isinstance(lowering := user.meta.get("lowering"), ReductionLowering):
            reduced = lowering.reduced_dims(user, sources[0].meta["val"])
            if lowering.reduction_type != "sum" or len(reduced) != 1:
                return False
            kept = [*axes]
            axis = kept[reduced[0]]
            if val.ndim == len(axes):
                kept[reduced[0]] = None
            else:
                del kept[reduced[0]]
            if growth:
                # Several partial sums, or copies of them.  (Along a slice of the view,
                # they are as many as the sums of eager.  The other dims of the view are
                # literal, so another length comes from a merge with copies.)
                size = sources[0].meta["val"].shape[reduced[0]]
                if isinstance(size, int):
                    growth *= size
                elif axis is None or axis in dims:
                    growth *= MOST_COPIES
            elif axis is not None and axis in dims:
                if not _keeps_all_elements(group, dims.index(axis)):
                    return False
                growth = 1.0
            if any(axis in dims for axis in kept):
                made[user] = kept, growth
                users.update(user.users)
            continue
        # The dims of its sources that hold the elements of ``dims``
        along = [dim for dim, axis in enumerate(axes) if axis in dims]
        if not growth and not all(
            arg in made or _is_the_same_along(arg, len(axes), along)
            for arg in user.all_input_nodes
        ):
            # ``rows * weights``, or a stack of rows and of others: in other lanes
            return False
        moved = _moved(user, sources[0], axes, dims if growth else [])
        if moved is None and user.target in VIEW_TARGETS:
            shape = sources[0].meta["val"].shape
            held = [axes[dim] for dim in _longer_than_one(range(len(axes)), shape)]
            if held != _longer_than_one(range(value.ndim), value.shape):
                return False
            # Its lanes hold the elements of ``origin``, too, and it is judged by that:
            # in ``(rows.reshape(2, 3) * 2).reshape(6)`` all are back in their lanes.
            origins[user] = origin
            continue
        if moved is not None:
            axes = moved
        elif growth:
            growth *= _growth(user, sources[0], along)
        # A mask of the compiler would leave out lanes that have an element, and
        # ``torch.tril`` depends on the row.
        elif user.target is _mask_to or not (
            user.target in IDENTITY_TARGETS
            or torch.Tag.pointwise in getattr(user.target, "tags", ())
        ):
            return False
        axes = [None] * (val.ndim - len(axes)) + axes
        made[user] = axes, growth
        users.update(user.users)
    return True


def _holds_partial_sums(dtype: torch.dtype, result: torch.dtype) -> bool:
    """Whether partial sums of type ``dtype`` can be of other rows than in eager for a
    result of type ``result``.  As integers, 0.75 and 0.75 add up to 0, and 1.5 and 0 to 1.
    And 40000, 40000 and -40000 add up to 40000, but 80000 is inf in fp16.  (That a sum of
    bf16 rounds 256 and 1 to 256 is just another order of the adds.)"""
    return dtype is not torch.float16 and (
        dtype == result
        or (
            dtype.is_floating_point
            and result.is_floating_point
            and result.itemsize > dtype.itemsize
        )
    )


def _moved(
    user: torch.fx.Node,
    source: torch.fx.Node,
    axes: list[int | None],
    summed: list[int],
) -> list[int | None] | None:
    """Which dims of a view those of ``user`` are, if all that it does with ``source``, whose
    dims are ``axes``, is to reorder them, to take out one of one element, or to add some: a
    transpose, ``source[:, None]``, ``expand``, ``torch.stack``.  Else None.

    It may also split and merge the dims ``summed`` of partial sums, or put them in a row
    with others.  Each dim that holds some of them counts as theirs then, as all have to be
    added up."""
    args, shape = user.args, user.meta["val"].shape
    sizes = viewed_shape(user) or source.meta["val"].shape
    if user.target in VIEW_TARGETS | _SQUEEZES | {torch.ops.aten.cat.default}:
        if user.target is torch.ops.aten.cat.default:
            place = _dim_of(user)
            axes = [*axes[:place], None, *axes[place:]]
        moved = []
        for dims, new_dims in view_groups(sizes, shape):
            held = [axes[dim] for dim in _longer_than_one(dims, sizes)]
            new = _longer_than_one(new_dims, shape)
            if not summed and max(len(held), len(new)) > 1:
                return None
            of = next((axis for axis in held if axis in summed), None)
            if of is None and len(held) == len(new) == 1:
                of = held[0]
            # (Any other dim may hold copies, too, and counts as some.)
            moved += [of if dim in new else None for dim in new_dims]
        return moved
    if user.target is torch.ops.aten.permute.default:
        return [axes[dim] for dim in cast("Sequence[int]", args[1])]
    if user.target is torch.ops.aten.expand.default:
        # Only a dim of one element gets longer, which is none of the view's.
        return axes
    if user.target in (torch.ops.aten.unsqueeze.default, torch.ops.aten.stack.default):
        place = _dim_of(user)
        return [*axes[:place], None, *axes[place:]]
    if user.target is subscript:
        rest = iter(axes)
        items = cast("Sequence[object]", args[1])
        return [None if item is None else next(rest) for item in items]
    if (
        user.target in (torch.ops.aten.sum.dim_IntList, torch.ops.aten.mean.dim)
        and args[0] is source
        and isinstance(user.meta.get("lowering"), PointwiseLowering)
    ):
        # Over dims of one element
        gone = {dim % len(axes) for dim in cast("Sequence[int]", args[1])}
        if len(shape) == len(axes):
            gone = set[int]()
        return [axis for dim, axis in enumerate(axes) if dim not in gone]
    return None


def _longer_than_one(dims: range, shape: Sequence[int | torch.SymInt]) -> list[int]:
    """Those of ``dims`` that ``shape`` gives more than one element."""
    return [dim for dim in dims if _to_sympy(shape[dim]) != 1]


def _dim_of(node: torch.fx.Node) -> int:
    """The new dim of a ``torch.stack`` or an ``unsqueeze``, or the dim of a ``torch.cat``."""
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    return cast("int", dim) % node.meta["val"].ndim


def _is_the_same_along(value: torch.fx.Node, ndim: int, dims: list[int]) -> bool:
    """Whether ``value`` has one element along ``dims`` of a tensor of ``ndim`` dims that it
    is broadcast with, as a number has: a scalar argument, or ``x.size(0)``."""
    if not isinstance(value.meta.get("val"), torch.Tensor):
        return True
    # From the last dim, as PyTorch aligns them
    sizes = ([1] * ndim + [*value.meta["val"].shape])[-ndim:]
    return all(isinstance(sizes[dim], int) and sizes[dim] == 1 for dim in dims)


def _growth(user: torch.fx.Node, value: torch.fx.Node, summed: list[int]) -> float:
    """How many times the partial sums in ``value`` those that ``user`` makes of them can be:
    3 for ``value * 3``, 2 for ``value + bias`` or ``value / 0.5``, and 1 for a cast, a mask
    of the compiler, or the division that makes a mean of a sum.  Infinite where the sum of
    the results along the dims ``summed`` depends on the rows that they are of, as for
    ``torch.relu(value)``.  A tensor counts as 1 if it is the same along those dims,
    ``value * weights[tile][:, None]``, and so does a scalar argument; what they hold is
    not known here (KNOWN_GAPS.md, sums-of-a-split-row-times-an-infinite-factor).  So does
    the condition of a ``torch.where``."""
    if user.target in IDENTITY_TARGETS or user.target in (
        torch.ops.aten.mean.dim,
        torch.ops.aten.neg.default,
    ):
        return 1.0
    ndim = value.meta["val"].ndim
    if user.target is torch.ops.aten.where.self:
        condition = cast("torch.fx.Node", user.args[0])
        return 1.0 if _is_the_same_along(condition, ndim, summed) else math.inf
    times: object
    if user.target in (torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor):
        times = user.kwargs.get("alpha", 1)
    elif user.target is torch.ops.aten.mul.Tensor:
        times = user.args[1] if user.args[0] is value else user.args[0]
    elif user.target is torch.ops.aten.div.Tensor:
        times = user.args[1]
    else:
        return math.inf
    if isinstance(times, torch.fx.Node):
        if not _is_the_same_along(times, ndim, summed):
            return math.inf
        times = 1
    if not isinstance(times, (int, float)):
        return math.inf
    if user.target is torch.ops.aten.mul.Tensor:
        return max(1.0, abs(times))
    if user.target is torch.ops.aten.div.Tensor:
        return max(1.0, 1 / abs(times)) if times else math.inf
    return 1.0 + abs(times)


def _keeps_all_elements(group: Regrouped, first: int) -> bool:
    """Whether every element of ``group``, whose lanes a view leaves in their order, is in a
    lane of the result that the masks of all its dims but ``first`` keep."""
    lanes, new_lanes = [*map(_lanes, group.source)], [*map(_lanes, group.result)]
    return all(
        place < size
        for element in range(math.prod(group.source))
        for dim, (place, size) in enumerate(
            zip(
                _places(_number(_places(element, group.source), lanes), new_lanes),
                group.result,
                strict=True,
            )
        )
        if dim != first
    )


def view_groups(
    source: Sequence[int | torch.SymInt], result: Sequence[int | torch.SymInt]
) -> list[tuple[range, range]]:
    """The dims of ``source`` with the dims of ``result``, a view of it, that hold the
    same elements: of ``[t, 6]`` as ``[t, 2, 3]``, ``[t]`` with ``[t]`` and ``[6]`` with
    ``[2, 3]``."""
    start, stop, new_start, new_stop = 0, len(source), 0, len(result)
    groups: list[tuple[range, range]] = []
    while found := _shortest_runs(source[start:stop], result[new_start:new_stop]):
        end, new_end = start + found[0], new_start + found[1]
        groups.append((range(start, end), range(new_start, new_end)))
        start, new_start = end, new_end
    # No more are known to, as with ``[t, 6]`` as ``[t // 4, 4, 2, 3]``: from the last on.
    while found := _shortest_runs(
        source[start:stop][::-1], result[new_start:new_stop][::-1]
    ):
        begin, new_begin = stop - found[0], new_stop - found[1]
        groups.append((range(begin, stop), range(new_begin, new_stop)))
        stop, new_stop = begin, new_begin
    # The rest: here ``[t]`` with ``[t // 4, 4]``, or dims of one element
    groups.append((range(start, stop), range(new_start, new_stop)))
    return sorted(groups, key=lambda group: (group[0].start, group[1].start))


def _shortest_runs(
    source: Sequence[int | torch.SymInt], result: Sequence[int | torch.SymInt]
) -> tuple[int, int] | None:
    """The numbers of the first dims of either shape that have as many elements."""
    equal = CompileEnvironment.current().known_equal
    for at in range(1, len(source) + 1):
        for new_at in range(1, len(result) + 1):
            if equal(math.prod(source[:at]), math.prod(result[:new_at])):
                return at, new_at
    return None


def viewed_shape(node: torch.fx.Node) -> tuple[int | torch.SymInt, ...] | None:
    """What a view is a view of, or None for another node.  A ``torch.cat`` is one of the
    ``torch.stack`` of its inputs: two rows of three, ``[2, 3]``, as ``[6]``."""
    if node.target in VIEW_TARGETS:
        source = cast("torch.fx.Node", node.args[0])
        return tuple(source.meta["val"].shape)
    if node.target is not torch.ops.aten.cat.default:
        return None
    tensors, dim = node.args[0], _dim_of(node)
    assert isinstance(tensors, (list, tuple))
    first = tuple(cast("torch.fx.Node", tensors[0]).meta["val"].shape)
    return (*first[:dim], len(tensors), *first[dim:])


def _has_all_lanes(value: torch.fx.Node, size: int, reads: LaneReads) -> bool:
    """Whether ``value`` has all lanes of its literal dims of ``size`` elements in a loop over
    chunks of such a dim as well.  ``torch.stack`` has, but the 6 of
    ``y[:, None].expand(-1, 6)`` is printed with the lanes of a chunk."""
    env = CompileEnvironment.current()
    pending, seen = [value], set[torch.fx.Node]()
    while pending:
        node = pending.pop()
        val = node.meta.get("val")
        # (A sort or a top-k has two values.)
        if node in seen or not (
            isinstance(val, (list, tuple))
            or (
                isinstance(val, torch.Tensor)
                and any(isinstance(dim, int) and dim == size for dim in val.shape)
            )
        ):
            continue
        seen.add(node)
        if node.target in _PRINT_THEIR_SHAPE:
            return False
        lowering = node.meta.get("lowering")
        if isinstance(val, torch.Tensor) and isinstance(
            lowering, (ReductionLowering, PointwiseLowering)
        ):
            dims = max(
                (arg.ndim for arg in lowering.input_fake_tensors(node)), default=0
            )
            if isinstance(lowering, PointwiseLowering):
                # A reduction over a dim of one element is a ``tl.reshape``.
                own_shape = val.ndim < dims
            else:
                block = env.block_sizes[lowering.block_index]
                own_shape = (
                    # ``keepdim``: a ``tl.reshape`` behind the reduction
                    val.ndim == dims
                    # ``tl.broadcast_to`` gives the positions the operand's shape.
                    or lowering.reduction_type in ("argmax", "argmin")
                    # Of no elements: a fill.  (No tile is empty, and ``hl.tile(end[0])``
                    # has no length to ask for.)
                    or (block.reduction and block.numel == 0)
                )
            if own_shape:
                return False
        pending += reads.read_inputs(node)
    return True


def order_of_views(graphs: Sequence[GraphInfo]) -> tuple[bool, set[int]]:
    """Whether the views in ``graphs`` put the elements of literal dims in order, and the
    reduction dims whose loops they rule out.

    All of them do or none, as two views in a row can bring the elements back to their
    places.  None does if one cannot, or if the lanes of all are only added up: main is
    right there.

    No symbol says that a chunk of a literal dim is one.  In a loop over the chunks of the 6
    that ``[2, 3]`` are merged to, the view has all elements, but would be printed with the
    lanes of a chunk:

        for roffset_1 in tl.range(0, 6, _REDUCTION_BLOCK_1):
            cat = tl.reshape(rows, [_REDUCTION_BLOCK_1, _BLOCK_SIZE_0])

    The 6 that is split keeps the loop of a slice of six or of another stack, whose rows
    each chunk takes anew, if the view finds all of its lanes there."""
    env = CompileEnvironment.current()
    nodes = [node for info in graphs for node in info.graph.nodes]
    views = [(node, shape) for node in nodes if (shape := viewed_shape(node))]
    # TileIR shares this lowering, but nothing has shown yet that its compiler takes the
    # splits (KNOWN_GAPS.md, view-of-a-slice-in-the-order-of-its-lanes).
    if (
        not views
        or env.codegen_name != "triton"
        or env.backend.name == "tileir"
        or any(node.target in _WAITS for node in nodes)
    ):
        return False, set()
    in_order = False
    # For a view of a view, the shape whose elements its lanes hold if neither moves any
    # (``_is_only_added_up``)
    origins = dict[torch.fx.Node, Sequence[int | torch.SymInt]]()
    printed, split = set[int | None](), dict[int, set[torch.fx.Node]]()
    for node, source in views:
        result = node.meta["val"].shape
        if (groups := regrouped_literals(source, result)) is None:
            return False, set()
        if not in_order:
            origin = origins.get(node, source)
            moved = groups if origin is source else regrouped_literals(origin, result)
            in_order = moved is None or not all(
                _is_only_added_up(node, origin, group, origins) for group in moved
            )
        for group in groups:
            dims, new_dims = group.dims, group.new_dims
            printed.update(
                map(env.resolve_block_id, result[new_dims.start : new_dims.stop])
            )
            for size in source[dims.start : dims.stop]:
                if isinstance(size, int):
                    split.setdefault(size, set()).update(node.all_input_nodes)
    reads = LaneReads(graphs)
    for size, sources in split.items():
        if (block := env.resolve_block_id(size)) is None:
            continue
        if not all(_has_all_lanes(value, size, reads) for value in sources) or any(
            isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
            and lowering.block_index == block
            and any(
                isinstance(value := operand.meta.get("val"), torch.Tensor)
                and any(
                    isinstance(value.shape[dim], int)
                    for dim in lowering.reduced_dims(node, value)
                )
                and rebuilt_per_chunk(operand, size) is None
                for operand in node.all_input_nodes
            )
            for node in nodes
        ):
            printed.add(block)
    return in_order, {block for block in printed if block is not None}
