"""Loads whose masked-off lanes no store writes.

A masked load renders ``value if mask else zero``.  The zero matters to
consumers that see every lane of a tile: a reduction relies on it for its
padded lanes (``remove_unnecessary_masking`` drops the reduction's own
``_mask_to`` when the load's fill already is its identity), and so do dots,
scans and loop carries.  A load whose value reaches nothing but stores,
through the ops lowered as ``PointwiseLowering`` (inductor's pointwise ops:
arithmetic, comparisons, casts, math functions) and ``None``/``:`` views,
gives the zero to no one: each element a store writes is guarded by the
masks of the tiles its subscript indexes, and when that subscript indexes
every tile of the load at the element's own position, a lane whose load is
masked off is a lane no store writes.  A packet load -- one vector
transaction above the V-loop whose masked-off threads read an in-bounds
anchor -- then needs no per-lane select: whatever a masked-off lane holds is
never observed.

``load_fill_is_dead`` decides this on the device FX graph, position by
position (``out[tile_n, tile_m] = x[tile_m, tile_n]`` with equal block
sizes stores lane ``(i, j)`` of the load under the masks of ``(j, i)``, so
it is rejected), and fails closed on every other consumer, subscript form
or ``extra_mask``.  A limitation: that includes ``torch.where``, lowered as
an ``AtenLowering`` the analysis does not follow, although it reads its
inputs only at its own position as a pointwise op does; a masked fill such
as ``out = torch.where(m, x, y)`` keeps the select of each of its loads.

``reduction_lane_fill_is_dead`` asks the same of a load in a reduction's
lanes, whose value also reaches the reduction.  The reduction does not see a
masked-off lane when its input is a ``_mask_to`` (which
``remove_unnecessary_masking`` keeps wherever the input's fill is not the
reduction's identity): that select replaces every lane the masks of the
input's tiles turn off.  So a ``_mask_to`` over the load's tiles at their
positions is a consumer that observes no masked-off lane, as a store over
them is, and the analysis also follows ``torch.where`` as the pointwise op it
is, the full slices of a reduction dim (each bound to the block of its dim
in the load's value) and a load's ``extra_mask`` where the value goes on only
through the ``x`` of a ``torch.where`` whose condition is that mask: the
``where`` replaces the lanes the mask turns off.  That is the form inductor's
``cat`` and ``constant_pad_nd`` take (``where(m, load(..., extra_mask=m),
other)``).  The load's subscript is not modeled: the caller checks that each
term of the mask the load renders is the mask of a block of the load's value,
the ``extra_mask`` or a gathered coordinate's ``index < size`` that the masks
of its tiles imply (``gathered_bounds``).
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language._tracing_ops import _for_loop
from ...language._tracing_ops import _get_symnode
from ...language._tracing_ops import _host_tensor
from ...language._tracing_ops import _mask_to
from ...language.memory_ops import load
from ...language.memory_ops import store
from ...language.tile_ops import tile_index
from ...language.view_ops import subscript
from ..compile_environment import CompileEnvironment
from ..inductor_lowering import PointwiseLowering
from .emitters.memory_access import _cute_is_tile_scalar
from .emitters.memory_access import _matching_block_ids
from .gathered_bounds import outer_value

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo

# Per position of a value on the path: the load dim whose coordinate it is,
# or None (a broadcast position).
_Dims = list[int | None]


def _tile_blocks(index: object) -> list[int] | None:
    """The block id of each dim a subscript keeps, or None for any entry
    other than a tile index, a scalar of a block or an integer.  A scalar
    without a mask keeps no dim: an integer, or a symbol of a block other
    than its tile (``tile.begin``, ``tile.end``, ``tile.id``, an ``hl.grid``
    index), as the subscript's mask leaves it (``_cute_is_tile_scalar``).
    The ids are the masks' own (``env.get_block_id``).  The tiles of one
    ``hl.register_block_size`` share one id whatever their extents, so no id
    tells their subscripts apart; ``_shared_blocks`` rejects them."""
    if not isinstance(index, (list, tuple)):
        return None
    env = CompileEnvironment.current()
    blocks: list[int] = []
    for entry in index:
        if isinstance(entry, int):
            continue
        if not (isinstance(entry, torch.fx.Node) and entry.target is _get_symnode):
            return None
        value = entry.meta.get("val")
        if not isinstance(value, torch.SymInt):
            return None
        block_id = env.get_block_id(value)
        if block_id is None:
            return None
        if _cute_is_tile_scalar(env, value, block_id):
            continue
        blocks.append(block_id)
    return blocks


def _shared_blocks(graphs: Sequence[GraphInfo] | None = None) -> set[int]:
    """The blocks more than one tile walks: a block size registered once and
    handed to two loops, or to two dimensions of one, gives their tiles one
    index symbol, so a subscript cannot tell them apart.  Given ``graphs``
    (the graphs being lowered), the loops of the rolled reductions count
    once per block: the passes of one walk its block one after another, each
    in a graph of its own, and the analyses here follow a value only inside
    its own graph, so the rolled loops of a block tell no subscript apart
    from another."""
    # The device IR imports this module's importers (memory_ops): bind at
    # call time.
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo
    from ..host_function import HostFunction

    device_ir = HostFunction.current().device_ir
    loops = [
        info
        for info in (device_ir.graphs if graphs is None else graphs)
        if isinstance(info, ForLoopGraphInfo)
    ]
    walked = [
        *device_ir.grid_block_ids,
        *(
            info.block_ids
            for info in loops
            if graphs is None or not isinstance(info, ReductionLoopGraphInfo)
        ),
    ]
    if graphs is not None:
        walked.extend(
            [block_id]
            for block_id in dict.fromkeys(
                block_id
                for info in loops
                if isinstance(info, ReductionLoopGraphInfo)
                for block_id in info.block_ids
            )
        )
    counts = Counter(block_id for block_ids in walked for block_id in block_ids)
    return {block_id for block_id, count in counts.items() if count > 1}


def _rank(node: torch.fx.Node) -> int | None:
    value = node.meta.get("val")
    return value.ndim if isinstance(value, torch.Tensor) else None


def _aligned(dims: _Dims, rank: int) -> _Dims | None:
    """``dims`` broadcast to ``rank`` (trailing alignment)."""
    if len(dims) > rank:
        return None
    return [None] * (rank - len(dims)) + dims


def _viewed(dims: _Dims, index: Sequence[object]) -> _Dims | None:
    """``dims`` through ``subscript(value, index)`` with ``None`` and ``:``
    entries only."""
    out: _Dims = []
    rest = list(dims)
    for entry in index:
        if entry is None:
            out.append(None)
        elif entry == slice(None) and rest:
            out.append(rest.pop(0))
        else:
            return None
    return out + rest


def load_fill_is_dead(node: object) -> bool:
    """Whether ``node``, a ``load`` without ``extra_mask``, reaches only
    stores (as their value, through ``PointwiseLowering`` ops and
    ``None``/``:`` views) that index each of its tiles at the position its
    value has there, so no store writes a lane the load masks off (module
    docstring)."""
    if not (
        isinstance(node, torch.fx.Node)
        and node.target is load
        and len(node.args) >= 3
        and node.args[2] is None
    ):
        return False
    load_blocks = _tile_blocks(node.args[1])
    if (
        load_blocks is None
        or _rank(node) != len(load_blocks)
        or not _shared_blocks().isdisjoint(load_blocks)
    ):
        return False
    # A store's index entry other than a tile index is refused by
    # ``_tile_blocks``.
    return _consumers_mask_fill(
        node, load_blocks, lambda user: _tile_blocks(user.args[1]), None
    )


# The views whose result is a function of their operands alone, so two of
# them over the same operands are one value (``_same_value``).
_VALUE_VIEWS = frozenset(
    {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        subscript,
    }
)


def _same_value(a: object, b: object, graphs: Sequence[GraphInfo]) -> bool:
    """Whether ``a`` and ``b`` are one value: one node, once the inputs of
    rolled reductions' loop graphs are followed out (``outer_value``), or
    the same view, pointwise op or tile index of the same operands (two
    ``mask.reshape([tile, 1])`` of one ``mask``, two ``tile.index >= 1``)."""
    a = outer_value(a, graphs)
    b = outer_value(b, graphs)
    if a is b:
        return True
    # Two nodes of one value: ``hl.load(..., extra_mask=(tile_t.index >=
    # 1)[:, None])`` under ``torch.where((tile_t.index >= 1)[:, None], ...)``
    # (another ``ge`` of another ``tile_index``) loses its zero fill too.
    if isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node):
        return (
            a.op == "call_function"
            and b.op == "call_function"
            and a.target is b.target
            and (
                a.target in _VALUE_VIEWS
                or a.target in (_get_symnode, tile_index)
                or isinstance(a.meta.get("lowering"), PointwiseLowering)
            )
            and a.kwargs == b.kwargs
            and _same_value(list(a.args), list(b.args), graphs)
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _same_value(x, y, graphs) for x, y in zip(a, b, strict=True)
        )
    # A node beside a constant is of another type.
    return type(a) is type(b) and a == b


def _value_blocks(node: torch.fx.Node) -> list[int | None] | None:
    """The canonical block of each dim of ``node``'s value (None for a dim
    no block sizes), or None when it has no tensor value."""
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    env = CompileEnvironment.current()
    blocks: list[int | None] = []
    for size in value.shape:
        block_id = env.get_block_id(size)
        blocks.append(None if block_id is None else env.canonical_block_id(block_id))
    return blocks


def _store_blocks(node: torch.fx.Node) -> list[int] | None:
    """The canonical block that masks each dim a store's subscript keeps:
    a tile index's own (``_tile_blocks``) and, for a full slice, the one
    block whose extent the target's dim has; None for any other entry or a
    slice whose extent several blocks share."""
    env = CompileEnvironment.current()
    target = node.args[0]
    target_value = target.meta.get("val") if isinstance(target, torch.fx.Node) else None
    index = node.args[1]
    if not isinstance(target_value, torch.Tensor) or not isinstance(
        index, (list, tuple)
    ):
        return None
    blocks: list[int] = []
    for tensor_dim, entry in enumerate(index):
        if tensor_dim >= target_value.ndim:
            return None
        if isinstance(entry, slice):
            # ``out[tile_m, 0:n]`` names no block; in 48 rows of 48, ``:``
            # names the row's and the tile's.
            if entry != slice(None):
                return None
            candidates = {
                env.canonical_block_id(block_id)
                for block_id in _matching_block_ids(env, target_value.shape[tensor_dim])
            }
            if len(candidates) != 1:
                return None
            blocks.extend(candidates)
        else:
            kept = _tile_blocks([entry])
            if kept is None:
                return None
            blocks.extend(env.canonical_block_id(block_id) for block_id in kept)
    return blocks


def _covers(
    blocks: Sequence[int | None], dims: _Dims, load_blocks: Sequence[int | None]
) -> bool:
    """Whether a consumer whose dims are masked by ``blocks`` masks every
    blocked dim of the load at the position the load's dim has there."""
    region = _aligned(dims, len(blocks))
    return region is not None and all(
        dim is None or load_blocks[dim] is None or blocks[position] == load_blocks[dim]
        for position, dim in enumerate(region)
    )


def reduction_lane_fill_is_dead(node: object, graphs: Sequence[GraphInfo]) -> bool:
    """Whether every consumer of ``node``, a ``load``, masks the lanes the
    load masks off (module docstring): its value reaches only stores and
    ``_mask_to`` selects over the blocks of its dims at their positions,
    through ``PointwiseLowering`` ops, ``torch.where`` and ``None``/``:``
    views, and its ``extra_mask``, if any, first meets the condition of a
    ``torch.where`` that takes the value as its ``x``.  ``graphs`` are the
    graphs being lowered (``GenerateAST.codegen_graphs``).  The caller still
    checks the terms of the mask the load renders."""
    if not (
        isinstance(node, torch.fx.Node) and node.target is load and len(node.args) >= 3
    ):
        return False
    load_blocks = _value_blocks(node)
    if load_blocks is None:
        return False
    blocked = [block for block in load_blocks if block is not None]
    env = CompileEnvironment.current()
    if len(set(blocked)) != len(blocked) or not {
        env.canonical_block_id(block_id) for block_id in _shared_blocks(graphs)
    }.isdisjoint(blocked):
        return False
    return _consumers_mask_fill(node, load_blocks, _store_blocks, graphs)


def _consumers_mask_fill(
    node: torch.fx.Node,
    load_blocks: Sequence[int | None],
    store_blocks: Callable[[torch.fx.Node], Sequence[int | None] | None],
    graphs: Sequence[GraphInfo] | None,
) -> bool:
    """The walk of ``load_fill_is_dead`` and, given the ``graphs`` being
    lowered, ``reduction_lane_fill_is_dead``: whether ``node``'s value,
    through ``PointwiseLowering`` ops and ``None``/``:`` views, reaches
    only stores (as their value) whose subscript's blocks (``store_blocks``)
    mask each blocked dim of the load (``load_blocks``) at the position the
    load's dim has there (``_covers``).  With ``graphs``, the value may also
    reach ``_mask_to`` selects over those blocks and pass ``torch.where``,
    and the lanes the load's ``extra_mask`` turns off may reach nothing but
    the ``x`` of a ``where`` whose condition is that mask."""
    extra_mask = node.args[2]
    identity: _Dims = list(range(len(load_blocks)))
    # Per node on the path: the load dim of each of its dims, and whether
    # the lanes the ``extra_mask`` turns off still hold the load's fill.
    pending: list[tuple[torch.fx.Node, _Dims, bool]] = [
        (node, identity, extra_mask is not None)
    ]
    seen: dict[torch.fx.Node, tuple[_Dims, bool]] = {}
    while pending:
        current, dims, extra_open = pending.pop()
        if current in seen:
            if seen[current] != (dims, extra_open):
                return False
            continue
        seen[current] = (dims, extra_open)
        for user in current.users:
            if user.op != "call_function":
                return False
            if user.target is store:
                if (
                    extra_open
                    or len(user.args) < 3
                    or user.args[2] is not current
                    or user.args[0] is current
                    or (len(user.args) > 3 and user.args[3] is current)
                    or user.kwargs
                    or (blocks := store_blocks(user)) is None
                    or not _covers(blocks, dims, load_blocks)
                ):
                    return False
                continue
            if graphs is not None and user.target is _mask_to:
                mask_blocks = _value_blocks(user)
                if (
                    extra_open
                    or user.args[0] is not current
                    or mask_blocks is None
                    or not _covers(mask_blocks, dims, load_blocks)
                ):
                    return False
                continue
            rank = _rank(user)
            if rank is None:
                return False
            if user.target is subscript:
                if user.args[0] is not current:
                    return False
                index = user.args[1]
                viewed = (
                    _viewed(dims, index) if isinstance(index, (list, tuple)) else None
                )
                if viewed is None or len(viewed) != rank:
                    return False
                pending.append((user, viewed, extra_open))
                continue
            where = graphs is not None and user.target is torch.ops.aten.where.self
            if not (where or isinstance(user.meta.get("lowering"), PointwiseLowering)):
                return False
            aligned = _aligned(dims, rank)
            if aligned is None:
                return False
            # ``where(mask, x, other)`` over the load's own dims replaces
            # the lanes ``mask`` turns off: the load reaches it as ``x``
            # alone and ``mask`` is the load's ``extra_mask``.
            masked_off = (
                extra_open
                and where
                and len(user.args) == 3
                and not user.kwargs
                and user.args[1] is current
                and user.args[0] is not current
                and user.args[2] is not current
                and dims == identity
                and rank == len(identity)
                and _same_value(
                    user.args[0], extra_mask, cast("Sequence[GraphInfo]", graphs)
                )
            )
            pending.append((user, aligned, extra_open and not masked_off))
    return True


def _invoking_graph(
    graph: torch.fx.Graph, graphs: Sequence[GraphInfo]
) -> torch.fx.Graph | None:
    """The graph among ``graphs`` whose ``_for_loop`` runs the loop graph
    ``graph``, or None when not exactly one does.  A graph is one object
    under every descriptor that holds it (rolling a reduction gives its
    caller's descriptor the rolled graph and adds a descriptor of the same
    graph, ``DeviceIR._apply_rolling``): the ids of all of them name it, and
    each caller counts once."""
    ids = {info.graph_id for info in graphs if info.graph is graph}
    callers = {
        id(other.graph): other.graph
        for other in graphs
        for loop in other.graph.find_nodes(op="call_function", target=_for_loop)
        if loop.args and loop.args[0] in ids
    }
    return next(iter(callers.values())) if len(callers) == 1 else None


def _same_tensor(a: object, b: object) -> bool:
    """Whether ``a`` and ``b`` are ``_host_tensor`` nodes of one tensor."""
    return (
        isinstance(a, torch.fx.Node)
        and isinstance(b, torch.fx.Node)
        and a.target is _host_tensor
        and b.target is _host_tensor
        and a.args == b.args
    )


def rolled_reduction_copies(
    node: torch.fx.Node, graphs: Sequence[GraphInfo]
) -> list[torch.fx.Node]:
    """``node`` and its copies in the other sweeps of the rolled reduction
    whose loop graph holds it.  The sweeps of one reduction re-read its loads
    in loop graphs of their own over the reduction's block, all run
    (``_for_loop``) by one graph, one copy per sweep under the original
    node's name (``roll_reduction``).  So the copies are the loads of
    ``node``'s name in the loop graphs of its block that the graph running
    ``node``'s loop graph runs, and, where ``node`` reads a
    ``_host_tensor``, of that tensor.  Where that graph is not known, every
    loop graph of the block counts (a superset).  ``node`` itself is always
    among them, first; outside a rolled reduction's loop graph it is the
    only one."""
    # The device IR imports this module's importers (memory_ops): bind at
    # call time.
    from ..device_ir import ReductionLoopGraphInfo

    rolled = [info for info in graphs if isinstance(info, ReductionLoopGraphInfo)]
    owners = [info for info in rolled if info.graph is node.graph]
    if not owners:
        return [node]
    blocks = {tuple(info.block_ids) for info in owners}
    caller = _invoking_graph(node.graph, graphs)
    passes = {
        id(info.graph): info.graph
        for info in rolled
        if tuple(info.block_ids) in blocks
        and (caller is None or _invoking_graph(info.graph, graphs) is caller)
    }
    tensor = node.args[0]
    by_tensor = isinstance(tensor, torch.fx.Node) and tensor.target is _host_tensor
    return [
        node,
        *(
            copy
            for graph in passes.values()
            for copy in graph.find_nodes(op="call_function", target=load)
            if copy is not node
            and copy.name == node.name
            and (not by_tensor or _same_tensor(copy.args[0], tensor))
        ),
    ]
