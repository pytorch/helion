"""Row and column reductions of a tcgen05 accumulator stored once per output tile.

A row reduction (``axis=1``, over columns) or column reduction (``axis=0``,
over rows) of the accumulator tile, written once per tile::

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(chain(acc), -1)  # axis=1 (or amax)
        c1[tile_m.id, tile_n] = torch.sum(chain(acc), 0)  # axis=0 (or amax)

is a *sink* of the tcgen05 epilogue: the epilogue warps reduce the tile along
its columns (``axis=1``, storing one value per row) or along its rows
(``axis=0``, combining across the 128 epilogue threads of one CTA and storing
one value per column, with an optional scalar leading index for rank-3
batched partial buffers ``c1[leading, tile_m.id, tile_n]``), beside or instead
of the tile stores. ``chain`` is any epilogue chain the tile stores accept
(``analyze_tcgen05_unary_epilogue_chain``), so ``torch.sum(vf * vf, 1)`` is
a sum of squares. A sink joins the accumulator's epilogue sites (the
accumulator wait and release, the TMEM free) but owns no C ring, TMA store
or output tile: the traced tile stores (``cute_mma._trace_mma_to_stores``)
and the store-chain analysis leave it out.

The FX form of a sink, which the store lowering then owns whole
(``owned``: the masked input and the reduction lower nowhere else)::

    _mask_to = _mask_to(chain_value, 0)  # -inf for amax
    sum_1 = aten.sum.dim_IntList(_mask_to, [1])  # or aten.amax.default
    tile_id = tile_id(block_size_1)
    store(part, [block_size_0, tile_id], sum_1, None)

``_mask_to`` fills the columns past N with the reduction's identity; the
epilogue does that with the tile's column coordinates.

A sink of a stored value *rides* the tile store that writes it
(``Tcgen05RowReductionRide``): ``torch.sum(v.to(torch.float32), 1)`` beside
``h[...] = v`` folds each subtile of the store's rounded value as the store
computes it, whatever auxiliary loads produced it (the sinks' own walk
renders none).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import torch

from ....language import _tracing_ops
from ....language import memory_ops
from ....language import tile_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import _symint_expr
from ...host_function import HostFunction
from ...host_function import NoCurrentFunction
from ..cute_epilogue import Tcgen05UnaryEpilogueChain
from ..cute_epilogue import analyze_tcgen05_unary_epilogue_chain
from ..cute_fx_walk import build_inner_outputs_index_from_graphs
from ..register_loads import has_opaque_inline_asm
from ..register_loads import host_load_is_readonly
from ..register_loads import host_storage_is_exclusive

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx import Node

    from ...device_ir import GraphInfo

# The reductions a sink lowers: (reduction type, identity).
_ROW_REDUCTIONS: dict[object, tuple[str, float]] = {
    torch.ops.aten.sum.dim_IntList: ("sum", 0.0),
    torch.ops.aten.amax.default: ("max", -math.inf),
}
_SINK_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@dataclasses.dataclass(frozen=True, eq=False)
class Tcgen05RowReductionSink:
    """``store`` writes ``reduction`` (``reduction_type`` over ``axis`` of
    ``chain`` applied to ``anchor``'s accumulator) at ``[tile_m, tile_n.id]``
    (``axis=1``) or ``[[leading,] tile_m.id, tile_n]`` (``axis=0``)."""

    store: Node
    reduction: Node
    reduction_type: str
    identity: float
    # The reduced tile: ``chain`` applied to ``anchor``'s accumulator.
    value: Node
    chain: Tcgen05UnaryEpilogueChain
    anchor: Node
    # The accumulator tile's (rows, columns) block sizes.
    tile_shape: tuple[torch.SymInt, torch.SymInt]
    # The nodes only the store lowering emits: the reduction, the
    # ``_mask_to`` of its input and the store's cast of its result.
    owned: frozenset[Node]
    # Reduced axis of the 2-D tile: 1 = row reduction (over columns, stored at
    # ``[tile_m, tile_n.id]``), 0 = column reduction (over rows, stored at
    # ``[tile_m.id, tile_n]`` or ``[leading, tile_m.id, tile_n]``).
    axis: int = 1
    # Optional scalar leading index (e.g. ``tile_h.begin``) for rank-3
    # column-reduction partial destinations.
    leading_index: Node | int | None = None


@dataclasses.dataclass(frozen=True)
class Tcgen05RowReductionRide:
    """``store``'s subtile walk folds the sink: ``suffix`` (casts to a
    dtype, ``"square"`` for ``x * x``, in application order) applied to the
    stored value, of dtype ``stored_dtype``."""

    store: Node
    suffix: tuple[torch.dtype | str, ...]
    stored_dtype: torch.dtype


def _ride_of(source: Node, stored: dict[Node, Node]) -> Tcgen05RowReductionRide | None:
    """The ride of ``source`` when it is casts and squares of the value a
    store in ``stored`` (value -> store) writes."""
    suffix: list[torch.dtype | str] = []
    node = source
    while node not in stored:
        if (
            node.target is torch.ops.prims.convert_element_type.default
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[1] in _SINK_DTYPES
        ):
            suffix.append(node.args[1])  # pyrefly: ignore [bad-argument-type]
        elif (
            node.target is torch.ops.aten.mul.Tensor
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0] is node.args[1]
        ):
            suffix.append("square")
        else:
            return None
        node = node.args[0]  # pyrefly: ignore [bad-assignment]
    return Tcgen05RowReductionRide(
        stored[node], tuple(reversed(suffix)), node.meta["val"].dtype
    )


def tcgen05_row_reduction_rides(
    sinks: Sequence[Tcgen05RowReductionSink], tile_stores: Sequence[Node]
) -> dict[Node, Tcgen05RowReductionRide]:
    """The ride of each sink (by its store) on one of ``tile_stores``, the
    traced tile stores of the sinks' accumulator."""
    stored = {
        store.args[2]: store
        for store in tile_stores
        if isinstance(store.args[2], torch.fx.Node)
    }
    rides = {}
    for sink in sinks:
        # A sink of the stored value rides its store (bf16 8192x1024x1024
        # row sums of the rounded output on the 256x256 CTA pair, GB300:
        # 19.8 us riding, 21.1 walking, 19.0 without the sums); one of
        # another chain of the accumulator walks: folding the store's
        # accumulator load cost more (bf16 4096x4096x512 relu + row sums of
        # the accumulator: 25.0 us riding, 19.0 walking, 18.8 without).
        ride = _ride_of(sink.value, stored)
        if ride is not None and ride.store.graph is sink.store.graph:
            rides[sink.store] = ride
    return rides


def _row_reduction(node: Node) -> tuple[str, float, Node, int] | None:
    """``(type, identity, input, axis)`` of a reduction over the columns
    (``axis=1``) or rows (``axis=0``) of a 2-D FP32 tile that keeps no dim."""
    spec = _ROW_REDUCTIONS.get(node.target)
    if spec is None or len(node.args) not in (2, 3) or set(node.kwargs) - {"keepdim"}:
        return None
    source, dims = node.args[0], node.args[1]
    keepdim = node.args[2] if len(node.args) == 3 else node.kwargs.get("keepdim")
    fake = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
    if (
        keepdim
        or not isinstance(source, torch.fx.Node)
        or not isinstance(fake, torch.Tensor)
        or fake.ndim != 2
        or fake.dtype is not torch.float32
        or not isinstance(dims, (list, tuple))
    ):
        return None
    dims_list = list(dims)
    if dims_list in ([1], [-1]):
        axis = 1
    elif dims_list in ([0], [-2]):
        axis = 0
    else:
        return None
    return spec[0], spec[1], source, axis


def _is_block_size(node: object, size: object) -> bool:
    """Whether ``node`` is the block size ``size`` of a tile."""
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return (
        isinstance(value, torch.SymInt)
        and isinstance(size, torch.SymInt)
        and _symint_expr(value) == _symint_expr(size)
    )


def analyze_tcgen05_row_reduction_store(
    store: Node,
    *,
    target_fx_nodes: set[Node],
    inner_outputs_by_graph_id: dict[int, tuple[Node | None, ...]],
) -> Tcgen05RowReductionSink | None:
    """The sink ``store`` is, or ``None`` when it is no sink of a matmul in
    ``target_fx_nodes``."""
    if (
        store.op != "call_function"
        or store.target is not memory_ops.store
        or len(store.args) != 4
        or store.args[3] is not None
    ):
        return None
    dest_node, index, value = store.args[:3]
    dest = dest_node.meta.get("val") if isinstance(dest_node, torch.fx.Node) else None
    if (
        not isinstance(dest, torch.Tensor)
        or dest.ndim not in (2, 3)
        or dest.dtype not in _SINK_DTYPES
        or not isinstance(index, (list, tuple))
        or len(index) != dest.ndim
        or not isinstance(value, torch.fx.Node)
    ):
        return None
    reduction = value
    owned = {value}
    if (
        value.op == "call_function"
        and value.target is torch.ops.prims.convert_element_type.default
        and isinstance(value.args[0], torch.fx.Node)
        and len(value.users) == 1
    ):
        reduction = value.args[0]
        owned.add(reduction)
    reduced = _row_reduction(reduction)
    if reduced is None or len(reduction.users) != 1:
        return None
    reduction_type, identity, source, axis = reduced
    if source.target is _tracing_ops._mask_to:
        # ``_mask_to(x, other)``: the padded elements read the identity.
        if len(source.users) != 1 or source.args[1] != identity:
            return None
        owned.add(source)
        source = source.args[0]
        if not isinstance(source, torch.fx.Node):
            return None
    masked = reduction.args[0]
    assert isinstance(masked, torch.fx.Node)
    tile_rows, tile_cols = masked.meta["val"].shape
    leading_index: Node | int | None = None
    if axis == 1:
        if dest.ndim != 2:
            return None
        rows, column = index
        # ``part[tile_m, tile_n.id]``: the tile's rows from their first, and its
        # column tile's index.
        if not (
            _is_block_size(rows, tile_rows)
            and "tile_with_offset" not in rows.meta  # pyrefly: ignore [missing-attribute]
            and isinstance(column, torch.fx.Node)
            and column.target is tile_ops.tile_id
            and _is_block_size(column.args[0], tile_cols)
        ):
            return None
    else:
        if dest.ndim == 3:
            lead, row_tile_id, cols = index
            if (isinstance(lead, int) and lead >= 0) or (
                isinstance(lead, torch.fx.Node)
                and lead.target is tile_ops.tile_begin
                and len(lead.args) == 1
                and isinstance(lead.args[0], torch.fx.Node)
                and isinstance(lead.meta.get("val"), (int, torch.SymInt))
            ):
                leading_index = lead
            else:
                return None
        else:
            row_tile_id, cols = index
        # ``part[[leading,] tile_m.id, tile_n]``: the row tile's index and the
        # tile's columns from their first.
        if not (
            isinstance(row_tile_id, torch.fx.Node)
            and row_tile_id.target is tile_ops.tile_id
            and _is_block_size(row_tile_id.args[0], tile_rows)
            and _is_block_size(cols, tile_cols)
            and "tile_with_offset" not in cols.meta  # pyrefly: ignore [missing-attribute]
        ):
            return None
    analyzed = analyze_tcgen05_unary_epilogue_chain(
        None,
        source,
        target_fx_nodes=target_fx_nodes,
        inner_outputs_by_graph_id=inner_outputs_by_graph_id,
    )
    if analyzed is None:
        return None
    chain, anchor = analyzed
    return Tcgen05RowReductionSink(
        store=store,
        reduction=reduction,
        reduction_type=reduction_type,
        identity=identity,
        value=source,
        chain=chain,
        anchor=anchor,
        tile_shape=(tile_rows, tile_cols),
        owned=frozenset(owned),
        axis=axis,
        leading_index=leading_index,
    )


def row_reduction_sink_partials(
    sinks: Sequence[Tcgen05RowReductionSink],
) -> tuple[int | None, ...]:
    """Each sink's count of partial columns, its destination's second
    extent: the count where it is fixed (a kernel argument of static shape,
    or a buffer of a constant width); ``None`` where the kernel allocates the
    buffer as ``cdiv(n, block_n)`` of the sink's own N extent and N tile
    block size, a host helper call the type pass recorded
    (``CompileEnvironment.host_helper_calls``) and the launch evaluates under
    the block sizes codegen projects, so it counts the N tiles at whatever
    width they run; ``None`` as well for ``axis=0`` column-reduction sinks,
    whose partial count is over M tiles and independent of the N tile width;
    and -1 for any other extent (another helper, another block size, a dynamic
    extent), which no aligned-N tile takes
    (``pipeline_smem.row_reduction_partials_take``)."""
    partials: list[int | None] = []
    for sink in sinks:
        if sink.axis == 0:
            partials.append(None)
            continue
        destination = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        columns = destination.shape[1]
        if isinstance(columns, int):
            partials.append(columns)
            continue
        env = CompileEnvironment.current()
        expr = _symint_expr(columns)
        block = _symint_expr(sink.tile_shape[1])
        # the N extent the sink's tile walks, by its block size's symbol
        n = next(
            (info.size for info in env.block_sizes if _symint_expr(info.var) == block),
            None,
        )
        if isinstance(n, torch.SymInt):
            n = _symint_expr(n)
        call = None if expr is None else env.host_helper_calls.get(expr)
        partials.append(None if n is not None and call == ("cdiv", (n, block)) else -1)
    return tuple(partials)


def _reorderable(graphs: Sequence[GraphInfo], sink: Tcgen05RowReductionSink) -> bool:
    """Whether the epilogue may store the sink out of program order, with
    the accumulator's other sites: no other load, store or atomic touches
    its destination's storage, and its chain reads only storage nothing
    writes. The proofs read the host function's arguments; planning outside
    it admits the sink, and codegen, inside it, decides."""
    if has_opaque_inline_asm(graphs):
        # Inline assembly could hide a store that no proof below sees.
        return False
    try:
        HostFunction.current()
    except NoCurrentFunction:
        return True
    env = CompileEnvironment.current()
    destination = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    return host_storage_is_exclusive(
        destination, {sink.store}, env, graphs, allow_unbound=True
    ) and all(
        host_load_is_readonly(load, env, graphs, allow_unbound=True)
        for load in (
            *(leaf.load_node for leaf in sink.chain.auxiliary_tensor_loads),
            *(
                scalar.source
                for scalar in sink.chain.runtime_scalars
                if isinstance(scalar.source, torch.fx.Node)
            ),
        )
    )


def _reduction_store_candidates(graphs: Sequence[GraphInfo]) -> list[Node]:
    """The stores whose value is a reduction of the kind a sink lowers,
    possibly behind a cast: the only ones worth analyzing."""
    candidates = []
    for graph_info in graphs:
        for node in graph_info.graph.find_nodes(
            op="call_function", target=memory_ops.store
        ):
            value = node.args[2] if len(node.args) > 2 else None
            if (
                isinstance(value, torch.fx.Node)
                and value.target is torch.ops.prims.convert_element_type.default
            ):
                value = value.args[0]
            if isinstance(value, torch.fx.Node) and value.target in _ROW_REDUCTIONS:
                candidates.append(node)
    return candidates


def tcgen05_row_reduction_sinks(
    graphs: Sequence[GraphInfo], matmul_fx_node: Node
) -> tuple[Tcgen05RowReductionSink, ...]:
    """The sinks of ``matmul_fx_node``'s epilogue, in graph order."""
    candidates = _reduction_store_candidates(graphs)
    if not candidates:
        return ()
    inner_outputs = build_inner_outputs_index_from_graphs(list(graphs))
    sinks = []
    for node in candidates:
        sink = analyze_tcgen05_row_reduction_store(
            node,
            target_fx_nodes={matmul_fx_node},
            inner_outputs_by_graph_id=inner_outputs,
        )
        if sink is not None and _reorderable(graphs, sink):
            sinks.append(sink)
    return tuple(sinks)
