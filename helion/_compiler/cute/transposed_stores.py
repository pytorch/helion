"""Find the tile stores that transpose a tile another access reads.

Role: analysis.

``out_t[tile_v, tile_r] = x.permute(1, 0)`` beside ``x = hl.load(src, [tile_r,
tile_v])`` coalesces only one side: ``src`` wants consecutive threads along
``tile_v``, ``out_t`` along ``tile_r``.  ``transposed_stores`` is the
condition the seeds of ``autotune/heuristics/cute_transposed_store_seeds.py``
key on, read from ``ConfigSpec.memory_op_facts``: a rank-2 store indexed by
two tiles, one on its contiguous dim, beside another rank-2 access of the same
graph indexed by the same two tiles the other way round.  A tile stored both
ways (``out[tile_r, tile_v]`` beside ``out_t``) makes each store the other's
witness; the store a load disagrees with comes first.  ``transposed_accesses``
names those loads and the stores of the tile the other way round, with their
tensors.

``batched_layout_stores`` is the same disagreement with batch tiles around
it, a layout change such as NCHW to channels-last: ``out[tile_n, tile_s,
tile_c] = x[tile_n, tile_c, tile_s].permute(0, 2, 1)`` stores ``tile_c``
contiguously and loads ``tile_s`` contiguously.  ``gathered_transposed_stores``
extends that to gathered/windowed loads (such as channels-last max-pool
writing channels-first) whose non-contiguous outer dimensions carry index
expressions rather than bare tiles, and ``permuted_inner_stores`` matches 4D+
copies that share their innermost unit-stride tile while swapping their next-
smallest-stride tiles beneath outer batch dimensions.  All three read facts
from the graph nodes (``MEMORY_OP_FACT_META``) to hand the seeds the two
tensors, whose packets they prove; ``root_tile_begins_at_multiple`` is the part
of that proof the root loop's iterator answers.

``transposed_accesses``, ``rank2_staged_load_stores``,
``batched_layout_stores``, ``gathered_transposed_stores`` and
``permuted_inner_stores`` serve seeds planted on a packet proof and read only
the graphs in which the lowering takes a tile's lanes as packets
(``_packet_graph_ids``): a root loop's, and a branch's that codegen folds away.
``rank2_staged_load_stores`` mirrors ``batched_layout_stores`` for rank-2
pure-tile transposes with no competing opposite-orientation store so the seed
heuristic can plant 256-thread strided SMEM-staged transpose seeds.

``rolled_transposed_stores`` is the disagreement of a looped row reduction:
``out_t[:, tile_r] = rows.permute(1, 0)`` beside ``x[tile_r, :]``.  The row
tile is the store's contiguous dim; its other dim is the full slice the
reduction's loop walks, which the rows it loads have contiguous.  No tile
indexes that dim, so ``transposed_stores`` does not see the pair.
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language._tracing_ops import _if
from ..compile_environment import _to_sympy
from ..utils import dim_subscripts
from ..variable_origin import BlockSizeOrigin
from ..variable_origin import GridOrigin
from .analysis.match_common import node_tensor
from .indexing import _tile_index_block_id
from .indexing import match_cute_flat_row_tile_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...autotuner.config_spec import MemoryOpFact
    from ..ast_extension import ExtendedAST
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..type_info import TileIndexType


class TransposedStore(NamedTuple):
    """A store ``transposed_stores`` found: the block of its other dim, the
    block indexing its contiguous dim, and its element size."""

    other: int
    contiguous: int
    itemsize: int


class TransposedAccess(NamedTuple):
    """An access ``transposed_accesses`` found, a load or (``stored``) a
    store: the tensor, its contiguous dim, whether the access has an
    ``extra_mask`` (of a load, only a mask computed from the tile on its
    contiguous dim counts, ``_mask_reads_tile``) and whether a subscript is
    a tile's index plus a scalar (``_shifted``; of a load, only the
    subscript of its contiguous dim counts)."""

    tensor: torch.Tensor
    lane_dim: int
    masked: bool
    shifted: bool
    stored: bool


class BatchedLayoutStore(NamedTuple):
    """A store ``batched_layout_stores`` found, with the first load that
    disagrees with it: the block the load has on its contiguous dim, the
    block on the store's own contiguous dim, the remaining batch tiles (in
    subscript order of the store, or of the load for a 1-D flat-row store),
    then the stored tensor, its contiguous dim, whether the store has an
    ``extra_mask`` and whether one of its subscripts is a tile's index plus a
    scalar (``_shifted``), the same four of the load (of which only the
    subscript of its contiguous dim counts as shifted and, for an N-D store,
    only a mask computed from the tile on that dim counts,
    ``_mask_reads_tile``), ``blocks`` and ``load_blocks`` (the block IDs
    indexing each dim of the stored tensor and of ``load_tensor``), and
    ``flat_row_shift_gcd`` (for a 1-D flat-row store, the GCD of all non-lane
    integer shift factors across flat stores matching this pair, constraining
    packet width; None for N-D direct stores)."""

    other: int
    contiguous: int
    batch: tuple[int, ...]
    tensor: torch.Tensor
    lane_dim: int
    masked: bool
    shifted: bool
    load_tensor: torch.Tensor
    load_lane_dim: int
    load_masked: bool
    load_shifted: bool
    blocks: tuple[int, ...]
    load_blocks: tuple[int, ...]
    flat_row_shift_gcd: int | None = None


class GatheredTransposedStore(NamedTuple):
    """A pure-tile N-D store whose contiguous tile differs from the contiguous
    tile of a gathered/windowed N-D load in the same packet graph (e.g.
    channels-last max-pool writing channels-first: ``in0[window_expr, tile_x]``
    feeding ``out0[tile_z, tile_y, tile_x]`` with ``out0`` stride-1 along
    ``tile_y``)."""

    other: int
    contiguous: int
    batch: tuple[int, ...]
    tensor: torch.Tensor
    lane_dim: int
    load_tensor: torch.Tensor
    load_lane_dim: int
    load_masked: bool
    load_shifted: bool
    blocks: tuple[int, ...]


class RolledTransposedStore(NamedTuple):
    """A store ``rolled_transposed_stores`` found: the block of the root
    tile on its contiguous dim and the block of the looped reduction whose
    full slice its other dim is, then the stored tensor, its contiguous dim,
    whether the store has an ``extra_mask`` and whether one of its
    subscripts is a tile's index plus a scalar (``_shifted``)."""

    contiguous: int
    reduced: int
    tensor: torch.Tensor
    lane_dim: int
    masked: bool
    shifted: bool


def stride_one_dims(tensor: torch.Tensor) -> list[int]:
    """The dimensions that may be ``tensor``'s stride-1 dimension at every
    extent: its one dimension of stride 1 or, where a size-1 dimension has
    stride 1 too, each such size-1 dimension, which PyTorch gives stride 1
    only innermost (a ``[q, k, heads]`` view of one head has stride 1 on both
    the heads and the keys).  Which of several size-1 dimensions is the
    innermost at other extents depends on the layout (the keys of contiguous
    ``[b, h, 1, 1]`` scores, the heads of a heads-innermost ``[b, 1, q, 1]``
    bias view), so each is a candidate: a seed that picked one would find its
    operands at some extents only (``autotune_multi`` needs one search
    space)."""
    units = [
        dim
        for dim in range(tensor.ndim)
        if isinstance(stride := tensor.stride(dim), int) and stride == 1
    ]
    if len(units) > 1:
        units = [
            dim
            for dim in units
            if isinstance(size := tensor.shape[dim], int) and size == 1
        ]
    return units


def _tile_dims(fact: MemoryOpFact) -> tuple[int, int] | None:
    """``(contiguous, other)``: the blocks of a rank-2 access indexed by two
    tiles, the first on its stride-1 dim, else ``None``.  A scalar of a tile
    (``y[tile_n, tile_m.begin]``: one column per tile) has the tile's block
    in the fact and is no tile (``subscript_is_scalar``)."""
    blocks = fact.subscript_block_ids
    if (
        fact.ndim != 2
        or len(blocks) != 2
        or blocks[0] == blocks[1]
        or any(fact.subscript_is_scalar)
    ):
        return None
    first, second = blocks
    if first is None or second is None or 0 in fact.subscript_strides:
        # A broadcast dim (stride 0) reads one element for its whole tile:
        # nothing along it is laid out, let alone transposed.
        return None
    unit = [
        block
        for block, stride in zip(blocks, fact.subscript_strides, strict=True)
        if stride == 1
    ]
    if unit == [first]:
        return first, second
    if unit == [second]:
        return second, first
    return None


def transposed_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[TransposedStore]:
    """The rank-2 stores indexed by two tiles that another rank-2 access of
    their graph indexes the other way round (the store's other tile on its
    contiguous dim).  Stores whose other tile a load reads contiguously come
    first, so a tile also stored untransposed (``out[tile_r, tile_v]`` beside
    ``out_t[tile_v, tile_r]``, each the other's witness) does not steer the
    seeds against the loads."""
    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1:
        return []
    graphs: dict[int, list[tuple[MemoryOpFact, tuple[int, int] | None]]] = {}
    for fact in spec.memory_op_facts:
        graphs.setdefault(fact.graph_id, []).append((fact, _tile_dims(fact)))
    against_loads: list[TransposedStore] = []
    against_stores: list[TransposedStore] = []
    for accesses in graphs.values():
        for fact, dims in accesses:
            if fact.kind != "store" or dims is None:
                continue
            # A rank-2 access has a fake value, hence a dtype.
            assert fact.dtype is not None
            contiguous, other = dims
            witnesses = {
                candidate.kind
                for candidate, candidate_dims in accesses
                if candidate is not fact and candidate_dims == (other, contiguous)
            }
            if witnesses:
                found = TransposedStore(other, contiguous, fact.dtype.itemsize)
                (against_loads if "load" in witnesses else against_stores).append(found)
    return [*against_loads, *against_stores]


def _packet_graph_ids(device_ir: DeviceIR) -> list[int]:
    """The graphs in which the lowering takes a tile's lanes as packets: the
    root loops', and those of the branches in them that codegen folds away
    (``if tile.block_size > 32:``).  A branch is folded when its test is one
    ``DeviceFunction.evaluate_constexpr_condition`` resolves from a config:
    symbolic, every free symbol a block size.  Under a test that is a
    tensor's value or that reads a tile's begin, and in a nested loop,
    graphs of their own too, the lowering loads and stores the lanes one by
    one."""
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import control_flow_child_graph_ids

    host_function = device_ir.host_function
    assert host_function is not None
    origins = host_function.expr_to_origin
    found: list[int] = []
    pending = list(device_ir.root_ids)
    while pending:
        graph_id = pending.pop(0)
        found.append(graph_id)
        for node in device_ir.graphs[graph_id].graph.nodes:
            if node.op != "call_function" or node.target is not _if:
                continue
            # ``_if(test, if_graph_id, else_graph_id, ...)``.
            test = node.args[0]
            value = test.meta["val"] if isinstance(test, torch.fx.Node) else test
            if isinstance(value, torch.SymBool) and all(
                (origin := origins.get(symbol)) is not None
                and isinstance(origin.origin, BlockSizeOrigin)
                for symbol in value.node.expr.free_symbols
            ):
                pending.extend(control_flow_child_graph_ids(node))
    return found


def transposed_accesses(
    env: CompileEnvironment, device_ir: DeviceIR, store: TransposedStore
) -> list[TransposedAccess]:
    """The rank-2 accesses that have ``store``'s other tile on their
    contiguous dim, where the lowering can take them as packets: the loads
    it transposes and the stores of the tile the other way round.  Empty
    when one of them, the store or another rank-2 access of the two tiles
    sits outside the packet graphs (``_packet_graph_ids``).  Read from the
    graph nodes (``MEMORY_OP_FACT_META``), as ``batched_layout_stores``
    reads its accesses, to hand the seeds the tensors, whose packets they
    prove.

    A load's ``extra_mask`` counts as one only when it is computed from the
    tile on the load's contiguous dim (``_mask_reads_tile``).  A mask over
    the other tile (the padded columns of ``hl.load(x, [tile_h, tile_v],
    extra_mask=(tile_v.index < n)[None, :])``, ``x`` contiguous along
    ``tile_h``) holds one value over each packet of the load, and the
    lowering keeps such a packet (``memory_ops._cute_lane_uniform_mask``
    leaves a term that does not read the lane's index as it is).  A store's
    mask always counts: a masked store stays scalar."""
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import MEMORY_OP_FACT_META

    packet_graphs = set(_packet_graph_ids(device_ir))
    transposed = (store.other, store.contiguous)
    accesses: list[TransposedAccess] = []
    for graph_id, graph_info in enumerate(device_ir.graphs):
        for node in graph_info.graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                dims = _tile_dims(fact)
                if dims is None or set(dims) != set(transposed):
                    continue
                if graph_id not in packet_graphs:
                    return []
                if dims != transposed:
                    continue
                stored = fact.kind == "store"
                lane_dim = fact.subscript_block_ids.index(store.other)
                accesses.append(
                    TransposedAccess(
                        # A fact with a rank is the fact of a traced tensor.
                        cast("torch.fx.Node", node.args[0]).meta["val"],
                        lane_dim,
                        # ``store(tensor, index, value, extra_mask)``.
                        (node.args[3] is not None)
                        if stored
                        else _load_masked(env, device_ir, node, store.other),
                        _shifted(node) if stored else _shifted(node, lane_dim),
                        stored,
                    )
                )
    return accesses


def _load_masked(
    env: CompileEnvironment, device_ir: DeviceIR, load: torch.fx.Node, block_id: int
) -> bool:
    """Whether the load node ``load`` counts as masked for a seed of its
    packets along the tile ``block_id``, the tile on its contiguous dim: it
    has an ``extra_mask``, and one computed from that tile
    (``_mask_reads_tile``).  A literal mask (``extra_mask=True``) is no node
    to follow: it stays the Python value among the load's arguments.  It
    counts as a mask, as every ``extra_mask`` did before the seeds read what
    a mask is computed from: the load's lowering takes a mask tensor only,
    so no config of such a kernel renders, and a seed would prove nothing
    about it."""
    # ``load(tensor, index, extra_mask, eviction_policy)``.
    mask = load.args[2]
    if mask is None:
        return False
    if not isinstance(mask, torch.fx.Node):
        return True
    return _mask_reads_tile(env, device_ir, mask, block_id)


def _mask_reads_tile(
    env: CompileEnvironment, device_ir: DeviceIR, mask: torch.fx.Node, block_id: int
) -> bool:
    """Whether the ``extra_mask`` node of a load is computed from the tile
    ``block_id``: the value of a node it depends on names a symbol of the
    tile.  That is the tile's size, which whatever reads the tile's
    elements takes as an input (its index, a subscript of a load, the size
    of a creation op), or one of the tile's scalars (its begin, end,
    extent, count or id), which are symbols of their own: a graph that did
    not compute such a scalar reads it without an input (``_get_symnode``).
    The dependencies are followed out of the load's graph.  A value a branch
    captures (a mask computed before ``if tile.block_size > 32:``, the load
    under the ``if``) is a placeholder of the branch's graph and stands for
    the node the ``_if`` passes in.  A value a branch or a loop computes (a
    mask rebound under an ``if``, the load after it) is a result of the
    control-flow call and stands for every node of the graphs the call
    runs: more than the result reads, so a mask may count as reading a tile
    that only its branch's other statements read, never the other way
    round.  The mask is a node of a packet graph (``_packet_graph_ids``),
    whose placeholders are captures; a loop's graph is entered through its
    call, with the nodes that compute what it carries.  The symbols' origins
    are read from the host function, as ``_packet_graph_ids`` reads them:
    the seed hooks have none current."""
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import NodeArgsGraphInfo
    from ..device_ir import control_flow_child_graph_ids

    host_function = device_ir.host_function
    assert host_function is not None
    origins = host_function.expr_to_origin
    graph_infos = {info.graph: info for info in device_ir.graphs}
    tile = env.canonical_block_id(block_id)
    pending = [mask]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        value = node.meta.get("val")
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            for symbol in value.node.expr.free_symbols:
                origin = origins.get(symbol)
                if (
                    origin is not None
                    and isinstance(origin.origin, (BlockSizeOrigin, GridOrigin))
                    and env.canonical_block_id(origin.origin.block_id) == tile
                ):
                    return True
        pending.extend(node.all_input_nodes)
        info = graph_infos[node.graph]
        if node.op == "placeholder" and isinstance(info, NodeArgsGraphInfo):
            pending.append(info.placeholder_to_outer_arg(node))
        for child_id in control_flow_child_graph_ids(node):
            pending.extend(device_ir.graphs[child_id].graph.nodes)
    return False


def _batched_blocks(fact: MemoryOpFact) -> tuple[int, ...] | None:
    """The tiles of an access of rank 3 or more whose every dim a distinct
    tile indexes, else ``None``.  The subscripts are then the tensor's dims
    in order.  This reads the subscripts alone, no stride and no extent: it
    holds at every shape of a kernel or at none."""
    blocks = fact.subscript_block_ids
    if (
        fact.ndim < 3
        or len(blocks) != fact.ndim
        or len(set(blocks)) != fact.ndim
        # A scalar of a tile is no tile, as in ``_tile_dims``.
        or any(fact.subscript_is_scalar)
    ):
        return None
    if None in blocks:
        return None
    return cast("tuple[int, ...]", blocks)


def _batched_tile_dims(fact: MemoryOpFact) -> tuple[int, tuple[int, ...]] | None:
    """``(contiguous dim, blocks)`` of an access of ``_batched_blocks`` that
    is laid out along every dim, exactly one of them the stride-1 dim, else
    ``None``."""
    blocks = _batched_blocks(fact)
    if blocks is None or 0 in fact.subscript_strides:
        # A broadcast dim (stride 0) is not laid out, as in ``_tile_dims``.
        return None
    unit = [dim for dim, stride in enumerate(fact.subscript_strides) if stride == 1]
    if len(unit) != 1:
        return None
    return unit[0], blocks


def _shifted(node: torch.fx.Node, dim: int | None = None) -> bool:
    """Whether a subscript of the load or store ``node``, the one that
    indexes dim ``dim`` of its tensor or any, is a tile's index plus a
    scalar (``out[tile_n, tile_s, tile_c.index + 3]``), which the access's
    fact reads as the tile (``add_tile_with_offset_metadata``).  A new axis
    in the subscript indexes no dim (``dim_subscripts``)."""
    subscripts = cast("list[object]", node.args[1])
    if dim is not None:
        # A fact with a rank is the fact of a traced tensor.
        rank = cast("torch.fx.Node", node.args[0]).meta["val"].ndim
        subscripts = [
            subscript
            for indexed, subscript in dim_subscripts(rank, subscripts)
            if indexed == dim
        ]
    return any(
        isinstance(subscript, torch.fx.Node) and "tile_with_offset" in subscript.meta
        for subscript in subscripts
    )


def rank2_staged_load_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[BatchedLayoutStore]:
    """Rank-2 pure-tile stores in packet graphs whose contiguous tile differs
    from a rank-2 load over the same two tiles, with no competing rank-2 store
    in the opposite orientation.  Returned as ``BatchedLayoutStore`` with empty
    ``batch`` so ``_rank2_staged_load_seeds`` can seed SMEM-staged transposes
    for rank-2 kernels too."""
    from ..device_ir import MEMORY_OP_FACT_META

    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1:
        return []
    found: list[BatchedLayoutStore] = []
    for graph_id in _packet_graph_ids(device_ir):
        accesses: list[tuple[MemoryOpFact, tuple[int, int], torch.fx.Node]] = []
        for node in device_ir.graphs[graph_id].graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                dims = _tile_dims(fact)
                if dims is not None:
                    accesses.append((fact, dims, node))
        store_orientations = {
            dims for fact, dims, _ in accesses if fact.kind == "store"
        }
        for fact, (contiguous, other), node in accesses:
            if fact.kind != "store" or (other, contiguous) in store_orientations:
                continue
            store_lane_dim = fact.subscript_block_ids.index(contiguous)
            for load, load_dims, load_node in accesses:
                if load.kind != "load" or load_dims != (other, contiguous):
                    continue
                load_lane_dim = load.subscript_block_ids.index(other)
                found.append(
                    BatchedLayoutStore(
                        other,
                        contiguous,
                        (),
                        cast("torch.fx.Node", node.args[0]).meta["val"],
                        store_lane_dim,
                        node.args[3] is not None,
                        _shifted(node),
                        cast("torch.fx.Node", load_node.args[0]).meta["val"],
                        load_lane_dim,
                        _load_masked(env, device_ir, load_node, other),
                        _shifted(load_node, load_lane_dim),
                        cast("tuple[int, ...]", fact.subscript_block_ids),
                        cast("tuple[int, ...]", load.subscript_block_ids),
                        None,
                    )
                )
                break
    return found


def flat_row_store(
    env: CompileEnvironment, node: torch.fx.Node
) -> tuple[torch.Tensor, int, int] | None:
    """Of a store into a 1-D tensor at a flat index,
    ``out[tile_x.index + 96 * tile_y.index[:, None] + ...]``: the tensor, the block that
    is contiguous there (that of ``tile_x``) and the greatest common divisor of the
    other factors."""
    if (
        node.op != "call_function"
        or node.target is not memory_ops.store
        or not isinstance(node.args[0], torch.fx.Node)
        or not isinstance(node.args[1], (list, tuple))
    ):
        return None
    tensor = node.args[0].meta.get("val")
    items = [item for item in node.args[1] if item is not None]
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 1
        or len(items) != 1
        or tensor.stride(0) != 1
    ):
        return None
    flat_match = match_cute_flat_row_tile_index(env, items[0])
    if flat_match is None:
        return None
    tile_node, factors = flat_match
    block_id = _tile_index_block_id(env, tile_node)
    if (
        block_id is None
        or not factors
        or not all(type(factor) is int and factor != 0 for factor in factors)
    ):
        return None
    return tensor, block_id, math.gcd(*(abs(cast("int", f)) for f in factors))


def batched_layout_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[BatchedLayoutStore]:
    """The stores of the packet graphs (``_packet_graph_ids``) — either N-D
    stores of rank 3 or more with every dim indexed by a tile of its own, or
    1-D flat-row shifted stores whose unit-stride tile matches a non-contiguous
    dim of a rank-3+ load — whose contiguous dim's tile is not the one a load
    of the same graph over the same tiles has on its contiguous dim: a batched
    layout change (NCHW to channels-last and back), once per tile a load has
    contiguous instead."""
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import MEMORY_OP_FACT_META

    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1:
        return []
    found: list[BatchedLayoutStore] = []
    for graph_id in _packet_graph_ids(device_ir):
        accesses: list[
            tuple[MemoryOpFact, tuple[int, tuple[int, ...]], torch.fx.Node]
        ] = []
        flat_stores: list[tuple[torch.fx.Node, torch.Tensor, int, int]] = []
        for node in device_ir.graphs[graph_id].graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                dims = _batched_tile_dims(fact)
                if dims is not None:
                    accesses.append((fact, dims, node))
            flat = flat_row_store(env, node)
            if flat is not None:
                flat_stores.append((node, *flat))
        for fact, (lane_dim, blocks), node in accesses:
            if fact.kind != "store":
                continue
            others: set[int] = set()
            for load, (load_dim, load_blocks), load_node in accesses:
                other = load_blocks[load_dim]
                if (
                    load.kind != "load"
                    or set(load_blocks) != set(blocks)
                    or other == blocks[lane_dim]
                    or other in others
                ):
                    continue
                others.add(other)
                found.append(
                    BatchedLayoutStore(
                        other,
                        blocks[lane_dim],
                        tuple(b for b in blocks if b not in (other, blocks[lane_dim])),
                        # A fact with a rank is the fact of a traced tensor.
                        cast("torch.fx.Node", node.args[0]).meta["val"],
                        lane_dim,
                        # ``store(tensor, index, value, extra_mask)``.
                        node.args[3] is not None,
                        _shifted(node),
                        cast("torch.fx.Node", load_node.args[0]).meta["val"],
                        load_dim,
                        _load_masked(env, device_ir, load_node, other),
                        _shifted(load_node, load_dim),
                        blocks,
                        load_blocks,
                        None,
                    )
                )
        flat_by_pair: dict[tuple[int, int], int] = {}
        for store_node, store_tensor, store_bid, shift_gcd in flat_stores:
            for load, (load_dim, load_blocks), load_node in accesses:
                other = load_blocks[load_dim]
                if (
                    load.kind != "load"
                    or store_bid not in load_blocks
                    or other == store_bid
                ):
                    continue
                pair = (other, store_bid)
                if pair in flat_by_pair:
                    prev = found[flat_by_pair[pair]]
                    prev_gcd = prev.flat_row_shift_gcd
                    assert prev_gcd is not None
                    found[flat_by_pair[pair]] = prev._replace(
                        flat_row_shift_gcd=math.gcd(prev_gcd, shift_gcd)
                    )
                    continue
                flat_by_pair[pair] = len(found)
                found.append(
                    BatchedLayoutStore(
                        other,
                        store_bid,
                        tuple(b for b in load_blocks if b not in (other, store_bid)),
                        store_tensor,
                        0,
                        store_node.args[3] is not None,
                        False,
                        cast("torch.fx.Node", load_node.args[0]).meta["val"],
                        load_dim,
                        load_node.args[2] is not None,
                        _shifted(load_node, load_dim),
                        (store_bid,),
                        load_blocks,
                        shift_gcd,
                    )
                )
    return found


def gathered_transposed_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[GatheredTransposedStore]:
    """Pure-tile N-D stores (rank >= 2, unmasked, unshifted) in a packet graph
    whose contiguous tile differs from the contiguous tile of a gathered or
    windowed N-D load (at least one non-tile subscript) in the same graph."""
    from ..device_ir import MEMORY_OP_FACT_META

    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1:
        return []
    found: list[GatheredTransposedStore] = []
    for graph_id in _packet_graph_ids(device_ir):
        stores: list[tuple[int, tuple[int, ...], torch.fx.Node, torch.Tensor]] = []
        gathered_loads: list[tuple[int, int, torch.fx.Node, torch.Tensor]] = []
        for node in device_ir.graphs[graph_id].graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                blocks = fact.subscript_block_ids
                if (
                    fact.ndim < 2
                    or len(blocks) != fact.ndim
                    or 0 in fact.subscript_strides
                ):
                    continue
                unit = [
                    dim
                    for dim, stride in enumerate(fact.subscript_strides)
                    if stride == 1
                ]
                if len(unit) != 1:
                    continue
                lane_dim = unit[0]
                if fact.kind == "store":
                    if (
                        None in blocks
                        or len(set(blocks)) != fact.ndim
                        or node.args[3] is not None
                        or _shifted(node)
                    ):
                        continue
                    stores.append(
                        (
                            lane_dim,
                            cast("tuple[int, ...]", blocks),
                            node,
                            cast("torch.fx.Node", node.args[0]).meta["val"],
                        )
                    )
                elif fact.kind == "load" and None in blocks:
                    other = blocks[lane_dim]
                    non_none = [b for b in blocks if b is not None]
                    if other is not None and len(set(non_none)) == len(non_none):
                        gathered_loads.append(
                            (
                                lane_dim,
                                other,
                                node,
                                cast("torch.fx.Node", node.args[0]).meta["val"],
                            )
                        )
        for lane_dim, blocks, _store_node, store_tensor in stores:
            store_contig = blocks[lane_dim]
            store_contig_sym = env.block_sizes[store_contig].symbol()
            others: set[int] = set()
            for load_dim, other, load_node, load_tensor in gathered_loads:
                if other not in blocks or other == store_contig or other in others:
                    continue
                load_val = load_node.meta.get("val")
                if not isinstance(load_val, torch.Tensor) or not any(
                    isinstance(d, torch.SymInt)
                    and store_contig_sym in d._sympy_().free_symbols
                    for d in load_val.shape
                ):
                    continue
                others.add(other)
                found.append(
                    GatheredTransposedStore(
                        other,
                        store_contig,
                        tuple(b for b in blocks if b not in (other, store_contig)),
                        store_tensor,
                        lane_dim,
                        load_tensor,
                        load_dim,
                        _load_masked(env, device_ir, load_node, other),
                        _shifted(load_node, load_dim),
                        blocks,
                    )
                )
    return found


class PermutedInnerStore(NamedTuple):
    """A store and a load that share the same unit-stride innermost tile
    (``inner``) while swapping their next-innermost contiguous tiles
    (``store_mid`` vs ``load_mid``) beneath one or more outer batch tiles
    (e.g. ``[B, H, S, D] <-> [B, S, H, D]`` head permutes)."""

    inner: int
    store_mid: int
    load_mid: int
    batch: tuple[int, ...]
    tensor: torch.Tensor
    lane_dim: int
    load_tensor: torch.Tensor
    load_lane_dim: int
    load_masked: bool
    load_shifted: bool


def permuted_inner_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[PermutedInnerStore]:
    """Pointwise static-shape N-D (>= 4) kernels whose load and store share
    the same unit-stride tile ``inner`` while swapping their next-smallest-
    stride tiles beneath at least one outer batch tile."""
    from ..device_ir import MEMORY_OP_FACT_META

    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1:
        return []
    found: list[PermutedInnerStore] = []
    for graph_id in _packet_graph_ids(device_ir):
        stores: list[tuple[int, tuple[int, ...], torch.Tensor]] = []
        loads: list[tuple[int, tuple[int, ...], torch.fx.Node, torch.Tensor]] = []
        for node in device_ir.graphs[graph_id].graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                blocks = fact.subscript_block_ids
                if (
                    fact.ndim < 4
                    or len(blocks) != fact.ndim
                    or None in blocks
                    or len(set(blocks)) != fact.ndim
                    or 0 in fact.subscript_strides
                ):
                    continue
                unit = [
                    dim
                    for dim, stride in enumerate(fact.subscript_strides)
                    if stride == 1
                ]
                if len(unit) != 1:
                    continue
                lane_dim = unit[0]
                typed_blocks = cast("tuple[int, ...]", blocks)
                tensor = cast("torch.fx.Node", node.args[0]).meta["val"]
                if not all(
                    type(value) is int for value in (*tensor.stride(), *tensor.size())
                ):
                    continue
                if fact.kind == "store":
                    if node.args[3] is not None or _shifted(node):
                        continue
                    stores.append((lane_dim, typed_blocks, tensor))
                elif fact.kind == "load":
                    loads.append((lane_dim, typed_blocks, node, tensor))
        seen: set[tuple[int, int, int, tuple[int, ...]]] = set()
        for s_lane, s_blocks, s_tensor in stores:
            inner = s_blocks[s_lane]
            s_other_dims = sorted(
                (d for d in range(len(s_blocks)) if d != s_lane),
                key=lambda d: s_tensor.stride(d),
            )
            store_mid = s_blocks[s_other_dims[0]]
            s_set = set(s_blocks)
            for l_lane, l_blocks, l_node, l_tensor in loads:
                if l_blocks[l_lane] != inner or set(l_blocks) != s_set:
                    continue
                l_other_dims = sorted(
                    (d for d in range(len(l_blocks)) if d != l_lane),
                    key=lambda d: l_tensor.stride(d),
                )
                load_mid = l_blocks[l_other_dims[0]]
                if load_mid == store_mid:
                    continue
                batch = tuple(
                    b for b in s_blocks if b not in (inner, store_mid, load_mid)
                )
                if not batch:
                    continue
                key = (inner, store_mid, load_mid, batch)
                if key in seen:
                    continue
                seen.add(key)
                found.append(
                    PermutedInnerStore(
                        inner=inner,
                        store_mid=store_mid,
                        load_mid=load_mid,
                        batch=batch,
                        tensor=s_tensor,
                        lane_dim=s_lane,
                        load_tensor=l_tensor,
                        load_lane_dim=l_lane,
                        load_masked=_load_masked(env, device_ir, l_node, inner),
                        load_shifted=_shifted(l_node, l_lane),
                    )
                )
    return found


def _row_dims(
    fact: MemoryOpFact, subscripts: Sequence[object], reduced: int
) -> tuple[int, int] | None:
    """``(tile position, slice position)`` of a rank-2 access with the
    ``subscripts`` of a tile and of a full slice of the looped reduction's
    dim ``reduced`` (``x[tile_r, :]``, ``out_t[:, tile_r]``), else ``None``.
    A slice has no subscript block; its block is read off the tensor's shape
    (``MemoryOpFact.indexed_block_ids``).  Neither has an index tensor in
    its place (``out_t[idx[:], tile_r]``, a scatter along the reduced dim),
    which is no slice."""
    blocks = fact.subscript_block_ids
    if (
        fact.ndim != 2
        or len(blocks) != 2
        or len(subscripts) != 2
        or len(fact.indexed_block_ids) != 2
        # A broadcast dim (stride 0) is not laid out, as in ``_tile_dims``.
        or 0 in fact.subscript_strides
    ):
        return None
    for tile, sliced in ((0, 1), (1, 0)):
        if (
            blocks[tile] is not None
            and blocks[sliced] is None
            and subscripts[sliced] == slice(None)
            and fact.indexed_block_ids[sliced] == reduced
        ):
            return tile, sliced
    return None


def rolled_transposed_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[RolledTransposedStore]:
    """The rank-2 stores that transpose the rows of a looped reduction: a
    root tile on the store's contiguous dim and a full slice of the
    reduction's dim on the other (``out_t[:, tile_r]``), in a kernel that
    loads rows of that tile with the slice on their contiguous dim
    (``x[tile_r, :]``, the rows the reduction walks).  One per stored
    tensor and row tile, in the order of the kernel's stores.  A kernel with
    a matmul, several phases, or no single reduction loop has none; neither
    has a column kernel, whose loads all have the tile contiguous (its
    stores along the reduced dim transpose nothing it loads that way)."""
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import MEMORY_OP_FACT_META

    spec = env.config_spec
    if spec.matmul_facts or len(device_ir.phases) > 1 or len(spec.reduction_loops) != 1:
        return []
    reduced = spec.reduction_loops[0].block_id
    grid = {block_id for level in device_ir.grid_block_ids for block_id in level}
    rows: set[int] = set()
    found: dict[tuple[int, int], RolledTransposedStore] = {}
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                # ``load(tensor, index, ...)`` and ``store(tensor, index,
                # ...)``.
                subscripts = cast("Sequence[object]", node.args[1])
                dims = _row_dims(fact, subscripts, reduced)
                if dims is None:
                    continue
                tile, sliced = dims
                block = cast("int", fact.subscript_block_ids[tile])
                if block not in grid:
                    continue
                # A fact with a rank is the fact of a traced tensor.  Its
                # stride-1 dim as it is at every extent: a tile or a slice
                # of one element has stride 1 too (``stride_one_dims``).
                tensor = cast("torch.fx.Node", node.args[0]).meta["val"]
                contiguous = stride_one_dims(tensor)
                if fact.kind == "load" and sliced in contiguous:
                    rows.add(block)
                if fact.kind == "store" and tile in contiguous:
                    found.setdefault(
                        (id(tensor), block),
                        RolledTransposedStore(
                            block,
                            reduced,
                            tensor,
                            tile,
                            # ``store(tensor, index, value, extra_mask)``.
                            node.args[3] is not None,
                            _shifted(node),
                        ),
                    )
    return [store for store in found.values() if store.contiguous in rows]


# What a kernel that moves values may do (``moves_values``): load and store,
# read a tile's index and compare it with a number (a mask), select between
# a value and a constant, convert a dtype, permute dims.
_VALUE_MOVES = frozenset(
    {
        memory_ops.load,
        memory_ops.store,
        _tracing_ops._get_symnode,
        _tracing_ops._host_tensor,
        tile_ops.tile_index,
        view_ops.subscript,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.permute.default,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten.where.self,
        torch.ops.prims.convert_element_type.default,
    }
)


def moves_values(device_ir: DeviceIR) -> bool:
    """Whether every operation of the kernel's graphs is one of
    ``_VALUE_MOVES``: a layout change, padded, selected or converted, that
    computes nothing else.

    The generated body of such a kernel holds loads, stores, operators,
    type conversions and selections, which is what the staged store's proof
    takes of a body besides its stores (its effects premise,
    ``_is_proven_relocatable_call``).  Any other operation may render as a
    call the proof does not know (``torch.nn.functional.gelu`` does), and
    whether it does is known only once a config is rendered: a seed that
    relies on the staged store asks this instead, before any body exists.
    """
    return all(
        node.op in ("placeholder", "output")
        or (node.op == "call_function" and node.target in _VALUE_MOVES)
        for graph_info in device_ir.graphs
        for node in graph_info.graph.nodes
    )


def staged_batched_store_sites(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel has the structure ``cute_staged_store`` is offered
    on: a pointwise kernel with static shapes and one phase, stored
    tensors that no access loads and, in one graph whose lanes the lowering
    takes as packets, for each of them a store of rank 3 or more with a tile
    of its own on every dim (``_batched_blocks``), of a dtype the staged
    flush moves in packets (bf16, fp16, fp32, int16, int32), beside a load
    over the same tiles.

    The knob is for the layout changes among these kernels
    (``batched_layout_stores``: the load contiguous along one tile, the
    store along another).  The threads that read whole cache lines there
    (side by side along the load's tile) scatter the stores unless the
    block stages them, and a thread takes several packets of the load's
    tile only with the V-loop sunk under the lanes of the store's tile: the
    search surface opens ``cute_staged_store`` and ``cute_vloop_sink``.

    Which tile a tensor is contiguous along is in its strides, and a search
    space has to be the same at every shape (``autotune_multi`` shares
    one).  Strides cannot give that: where the dims inside the batch dims
    all have extent 1 every stride is 1, for a permuted view as for a
    tensor laid out in the order of its dims, so a layout change and a copy
    in one layout bind to the same strides; and an expanded input's stride
    is 0 along a dim of several elements and a plain tensor's along a dim
    of one.  The admission therefore reads no stride and no extent, and
    the kernels of this structure that change no layout or load a
    broadcast input are sites too; the layout decides only what the seeds plant
    (``CuteTransposedStoreSeedsHeuristic``, at the bound shape, outside
    the search space).  The rank-2 transposed stores
    (``transposed_stores``) are not sites: their rows are as long as a tile
    is wide, more than a block can stage.
    """
    # The heuristics are imported while ``device_ir`` still is.
    from ..device_ir import MEMORY_OP_FACT_META
    from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER

    spec = env.config_spec
    if not env.settings.static_shapes or not spec.pointwise_facts:
        return False
    if len(device_ir.phases) > 1:
        return False
    stored: set[tuple[str | None, int]] = set()
    loaded: set[str | None] = set()
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                if fact.kind == "load":
                    loaded.add(fact.tensor_name)
                else:
                    stored.add((fact.tensor_name, id(node_tensor(node.args[0]))))
    names = {name for name, _ in stored}
    # (Nothing tells two tensors of one argument apart, such as ``ys[0]`` and ``ys[1]``.)
    if not stored or len(names) < len(stored) or names & loaded:
        return False
    for graph_id in _packet_graph_ids(device_ir):
        stores: set[tuple[str | None, frozenset[int]]] = set()
        loads: set[frozenset[int]] = set()
        for node in device_ir.graphs[graph_id].graph.nodes:
            for fact in node.meta.get(MEMORY_OP_FACT_META, ()):
                blocks = _batched_blocks(fact)
                if blocks is None:
                    continue
                if fact.kind == "load":
                    loads.add(frozenset(blocks))
                elif fact.dtype in _CUTE_VECTOR_UNROLL_CARRIER:
                    stores.add((fact.tensor_name, frozenset(blocks)))
        if {name for name, blocks in stores if blocks in loads} == names:
            return True
    return False


def root_tile_begin(device_ir: DeviceIR, block_id: int) -> sympy.Expr | None:
    """The traced begin of ``block_id``'s tiles, read from the iterator of
    the root loop they tile: 0 for ``hl.tile(end)``, the ``begin`` of
    ``hl.tile(begin, end)`` (its entry for ``block_id`` where the begins are
    a list).  None where it is not known: a begin read from a tensor, one of
    a call that does not spell its ranges out (``hl.tile(*ranges)``), and
    the tile of a nested loop, which is not a root's."""
    # The heuristics are imported while ``type_info`` still is.
    from ..type_info import IterType
    from ..type_info import SequenceType

    for root in device_ir.root_nodes:
        iterator = root.iter
        assert isinstance(iterator, ast.Call)
        iter_type = cast("ExtendedAST", iterator)._type_info
        assert isinstance(iter_type, IterType)
        inner = iter_type.inner
        tiles = inner.unpack() if isinstance(inner, SequenceType) else [inner]
        block_ids = [cast("TileIndexType", tile).block_id for tile in tiles]
        if block_id not in block_ids:
            continue
        # ``hl.tile(*ranges)`` spells no begin: the starred argument has no
        # type to read one from.
        if any(isinstance(arg, ast.Starred) for arg in iterator.args):
            return None
        # ``hl.tile(begin_or_end, end_or_none=None, /, block_size=None)``.
        bounds = []
        for arg in iterator.args[:2]:
            type_info = cast("ExtendedAST", arg)._type_info
            assert type_info is not None
            bounds.append(type_info.proxy())
        if len(bounds) < 2 or bounds[1] is None:
            return sympy.Integer(0)
        begins = bounds[0]
        if isinstance(begins, (list, tuple, torch.Size)):
            begins = begins[block_ids.index(block_id)]
        if not isinstance(begins, (int, torch.SymInt)):
            return None
        return _to_sympy(begins)
    return None


def root_tile_begins_at_multiple(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int, multiple: int
) -> bool:
    """Whether ``block_id`` is a tile of a root loop that begins at a known
    multiple of ``multiple``: what ``memory_ops._cute_tile_begins_at_multiple``
    answers from the grid state during codegen, read from the root loop's
    iterator for a seed (``root_tile_begin``).  A tile's packets start at
    its begin plus multiples of their width, so those of ``hl.tile(3, n)``
    all sit off their alignment and the lowering stores scalars.  The begin
    counts when it is zero or a static multiple."""
    begin = root_tile_begin(device_ir, block_id)
    return begin is not None and (begin == 0 or env.known_multiple(begin, multiple))
