"""Row, column, and 2-D tile reductions of a tcgen05 accumulator stored once per output tile.

A row reduction (``axis=1``, over columns), column reduction (``axis=0``,
over rows), or 2-D tile reduction (``axis=2``, over both rows and columns)
of the accumulator tile, written once per tile::

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(chain(acc), -1)  # axis=1 (or amax)
        c1[tile_m.id, tile_n] = torch.sum(chain(acc), 0)  # axis=0 (or amax)
        p2[tile_m.id, tile_n.id] = torch.amax(chain(acc), [0, 1])  # axis=2

is a *sink* of the tcgen05 epilogue: the epilogue warps reduce the tile along
its columns (``axis=1``, storing one value per row at ``[[leading,] tile_m,
tile_n.id]``), along its rows (``axis=0``, combining across the 128 epilogue
threads of each CTA — and across CTA 0 / CTA 1 via DSMEM on 2-CTA schedules —
and storing one value per column at ``[[leading,] tile_m.id, tile_n]``), or
across the whole tile (``axis=2``, storing one scalar per tile at
``[[leading,] tile_m.id, tile_n.id]``), beside or instead of the tile stores.
``chain`` is any epilogue chain the tile stores accept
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

``_mask_to`` fills the padded elements past M/N with the reduction's identity;
the epilogue does that with the tile's row/column coordinates.

A sink *rides* a tile store (``Tcgen05RowReductionRide``) either as a fast
cast/square suffix of the stored value (``from_stored=True``) or as a general
epilogue-DAG rider (``from_stored=False``) evaluated against the store's
already-loaded accumulator and deduplicated shared auxiliary subtile loads.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import TYPE_CHECKING

import torch

from ....language import _tracing_ops
from ....language import atomic_ops
from ....language import memory_ops
from ....language import tile_ops
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ...compile_environment import _symint_expr
from ...host_function import HostFunction
from ...host_function import NoCurrentFunction
from ..cute_epilogue import Tcgen05UnaryEpilogueChain
from ..cute_epilogue import _AuxiliaryTensorLoadExpr
from ..cute_epilogue import _static_nonneg_int
from ..cute_epilogue import analyze_tcgen05_unary_epilogue_chain
from ..cute_fx_walk import build_inner_outputs_index_from_graphs
from ..register_loads import has_opaque_inline_asm
from ..register_loads import host_load_is_readonly
from ..register_loads import host_storage_is_exclusive
from .pointwise_epilogue import LoweredFxDag
from .pointwise_epilogue import PointwiseInputSpec
from .pointwise_epilogue import is_tensorssa_dtype
from .pointwise_epilogue import lower_fx_dag_to_tensorssa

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
TCGEN05_2D_SINK_OWNER_KEY = "helion_cute_tcgen05_2d_sink_owner"


def sink_uses_col_exchange(sink: Tcgen05RowReductionSink) -> bool:
    """Whether ``sink`` requires the 128-row-per-CTA column/tile exchange path
    (``axis=0`` column reduction or ``axis=2`` 2-D tile reduction)."""
    return sink.axis in (0, 2)


def canonical_store_and_rider_aux_leaves(
    store_chain: Tcgen05UnaryEpilogueChain | None,
    rider_chains: Sequence[Tcgen05UnaryEpilogueChain],
) -> tuple[
    tuple[_AuxiliaryTensorLoadExpr, ...],
    dict[_AuxiliaryTensorLoadExpr, _AuxiliaryTensorLoadExpr],
]:
    """Deduplicate auxiliary load leaves across ``store_chain`` and ``rider_chains``
    by semantic key ``(load_node, broadcast_axis, template)``.

    ``_AuxiliaryTensorLoadExpr`` uses identity equality (``eq=False``), and each
    chain is analyzed in its own memo pass; keying by ``(load_node,
    broadcast_axis, template)`` guarantees each physical auxiliary load and SMEM
    row stage is allocated once per subtile and priced identically by the SMEM
    model and codegen.
    """
    canonical_by_key: dict[
        tuple[object, int | None, str], _AuxiliaryTensorLoadExpr
    ] = {}
    leaf_to_canon: dict[_AuxiliaryTensorLoadExpr, _AuxiliaryTensorLoadExpr] = {}
    for leaf in (
        *(store_chain.auxiliary_tensor_loads if store_chain is not None else ()),
        *(leaf for chain in rider_chains for leaf in chain.auxiliary_tensor_loads),
    ):
        key = (leaf.load_node, leaf.broadcast_axis, leaf.template)
        canon = canonical_by_key.setdefault(key, leaf)
        leaf_to_canon[leaf] = canon
    return tuple(canonical_by_key.values()), leaf_to_canon


@dataclasses.dataclass(frozen=True, eq=False)
class Tcgen05RowReductionSink:
    """``store`` writes ``reduction`` (``reduction_type`` over ``axis`` of
    ``chain`` applied to ``anchor``'s accumulator) at ``[[leading,] tile_m,
    tile_n.id]`` (``axis=1``), ``[[leading,] tile_m.id, tile_n]`` (``axis=0``),
    or ``[[leading,] tile_m.id, tile_n.id]`` (``axis=2``)."""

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
    # The store lowering emits these nodes. Two sinks may share a mask
    # but each owns its reduction and the store's cast of its result.
    owned: frozenset[Node]
    # Reduced axis of the 2-D tile: 1 = row reduction (over columns, stored at
    # ``[[leading,] tile_m, tile_n.id]``), 0 = column reduction (over rows,
    # stored at ``[[leading,] tile_m.id, tile_n]``), 2 = 2-D tile reduction
    # (over both rows and columns, stored at ``[[leading,] tile_m.id,
    # tile_n.id]``).
    axis: int = 1
    # Optional scalar leading index (e.g. ``tile_h.begin``) for rank-3
    # partial destinations.
    leading_index: Node | int | None = None
    # True when ``store`` is a relaxed ``hl.atomic_add`` sink (one atomic per
    # output row per N tile, no ``tile_n.id`` partial column dimension).
    is_atomic: bool = False
    # Static non-negative leading coordinates before ``tile_m`` for an atomic
    # sink (e.g. ``(0,)`` for ``stats[0, tile_m]``, ``()`` for ``ss[tile_m]``).
    leading_indices: tuple[int, ...] = ()
    sem: str = "relaxed"
    # True when a column reduction operates on ``[bm // 128, 128, bn]`` strips
    # and writes one partial row per 128-row CTA slice directly without DSMEM
    # combine (``c[tile_m.begin // 128 + arange(0, bm // 128), tile_n]``).
    per_cta_128: bool = False
    # True when a row reduction operates on ``[bm, bn // 128, 128]`` strips
    # and writes one partial column per 128-column strip directly
    # (``p[[l,] tile_m, tile_n.begin // 128 + arange(0, bn // 128)]``).
    per_strip_128: bool = False


@dataclasses.dataclass(frozen=True)
class Tcgen05RowReductionRide:
    """``store``'s subtile walk folds the sink: when ``from_stored`` is True,
    ``suffix`` (casts to a dtype, ``"square"`` for ``x * x``, in application
    order) is applied to the stored value of dtype ``stored_dtype``; when
    ``from_stored`` is False, ``sink.chain`` is evaluated directly on the
    subtile's raw FP32 accumulator using the store's shared auxiliary locals."""

    store: Node
    suffix: tuple[torch.dtype | str, ...]
    stored_dtype: torch.dtype
    from_stored: bool = True
    from_pre_cast: bool = False
    # General post-store pointwise DAG evaluated directly over the stored tile
    # fragment via ``PointwiseLowering`` (e.g. ``where(s > -inf, 1.0, 0.0)`` or
    # any elementwise transform of the stored output).
    post_store_dag: LoweredFxDag | None = None
    post_store_input: Node | None = None
    vector_partial: bool = False


def _node_reaches(root: Node, target: Node) -> bool:
    """Whether ``target`` is a strict ancestor of ``root`` within the same graph."""
    if root is target:
        return False
    visited: set[Node] = set()
    stack: list[Node] = list(root.all_input_nodes)
    while stack:
        cur = stack.pop()
        if cur is target:
            return True
        if cur in visited or cur.graph is not root.graph:
            continue
        visited.add(cur)
        stack.extend(cur.all_input_nodes)
    return False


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


def _post_store_pointwise_ride(
    sink: Tcgen05RowReductionSink,
    stored: dict[Node, Node],
) -> Tcgen05RowReductionRide | None:
    """General post-store riding: if ``sink.value`` is a pure pointwise FX DAG
    over one stored tile value (``stored_val``) with no additional tensor reads,
    lower it directly via ``lower_fx_dag_to_tensorssa`` so the reduction rides
    the tile store without recomputing from TMEM."""
    for stored_val, store_node in stored.items():
        if store_node.graph is not sink.store.graph or not _node_reaches(
            sink.value, stored_val
        ):
            continue
        sv_fake = stored_val.meta.get("val")
        if not isinstance(sv_fake, torch.Tensor) or not is_tensorssa_dtype(
            sv_fake.dtype
        ):
            continue
        actual_dt = (
            torch.float32
            if sv_fake.dtype in (torch.float16, torch.bfloat16)
            else sv_fake.dtype
        )
        leaf_spec = PointwiseInputSpec(
            name=stored_val.name,
            fx_dtype=sv_fake.dtype,
            actual_dtype=actual_dt,
            is_tensor=True,
            operand_index=0,
        )
        dag = lower_fx_dag_to_tensorssa((sink.value,), {stored_val: leaf_spec})
        if dag is not None:
            out_spec = dag.output_specs[sink.value]
            if out_spec.is_tensor and out_spec.actual_dtype is torch.float32:
                return Tcgen05RowReductionRide(
                    store_node,
                    (),
                    sv_fake.dtype,
                    from_stored=True,
                    post_store_dag=dag,
                    post_store_input=stored_val,
                )
    return None


def tcgen05_row_reduction_rides(
    sinks: Sequence[Tcgen05RowReductionSink], tile_stores: Sequence[Node]
) -> dict[Node, Tcgen05RowReductionRide]:
    """The ride of each sink (by its store) on one of ``tile_stores``, the
    traced tile stores of the sinks' accumulator."""
    stores_by_graph: dict[torch.fx.Graph, tuple[Node, ...]] = {}
    for graph in dict.fromkeys(store.graph for store in tile_stores):
        in_graph = {s for s in tile_stores if s.graph is graph}
        stores_by_graph[graph] = tuple(n for n in graph.nodes if n in in_graph)
    ordered_stores = [s for group in stores_by_graph.values() for s in group]
    stored = {
        store.args[2]: store
        for store in ordered_stores
        if isinstance(store.args[2], torch.fx.Node)
    }
    pre_cast_stored: dict[Node, Node] = {}
    for store in ordered_stores:
        val = store.args[2]
        if (
            isinstance(val, torch.fx.Node)
            and val.target is torch.ops.prims.convert_element_type.default
            and isinstance(val.args[0], torch.fx.Node)
            and isinstance(val.args[0].target, torch._ops.OpOverload)
            and isinstance(pre_val := val.args[0].meta.get("val"), torch.Tensor)
            and pre_val.dtype is torch.float32
            and val.args[0] not in stored
            and val.args[0] not in pre_cast_stored
        ):
            pre_cast_stored[val.args[0]] = store
    rides: dict[Node, Tcgen05RowReductionRide] = {}
    for sink in sinks:
        # A sink of the stored value rides its store (bf16 8192x1024x1024
        # row sums of the rounded output on the 256x256 CTA pair, GB300:
        # 19.8 us riding, 21.1 walking, 19.0 without the sums). Independent
        # chains generally walk. Folding the store's accumulator load
        # cost more for bf16 4096x4096x512 relu + row sums of
        # the accumulator: 25.0 us riding, 19.0 walking, 18.8 without.
        ride = _ride_of(sink.value, stored)
        if ride is not None and ride.store.graph is sink.store.graph:
            rides[sink.store] = ride
            continue
        pw_ride = _post_store_pointwise_ride(sink, stored)
        if pw_ride is not None:
            rides[sink.store] = pw_ride
            continue
        # A sink that reduces the store's pre-cast FP32 epilogue result (e.g.
        # ``d = vf.to(bf16); c1 = sum(vf, 0)`` or ``c2 = sum(vf * vf, 0)``)
        # reuses the already-computed pre-cast FP32 value directly instead of
        # re-evaluating the epilogue chain (e.g. GELU backward erf/exp) twice.
        # Skip the bare accumulator (empty chain) where the standalone walk is
        # preferred over folding into the store.
        pre_ride = _ride_of(sink.value, pre_cast_stored)
        if (
            pre_ride is not None
            and pre_ride.store.graph is sink.store.graph
            and bool(sink.chain.steps)
        ):
            rides[sink.store] = Tcgen05RowReductionRide(
                pre_ride.store,
                pre_ride.suffix,
                pre_ride.stored_dtype,
                from_stored=False,
                from_pre_cast=True,
            )
            continue
        # General multi-sink DAG riding: a sink whose chain reads auxiliary
        # tensors (which the standalone walk cannot load) or a 2-D
        # tile-reduction sink rides one deterministic accumulator-reading tile
        # store in FX graph order (callers pass only accumulator-reading tile
        # stores, excluding adopted aux-only stores that omit TMEM loads; prefer
        # the first store whose epilogue DAG shares an ancestor/descendant with
        # ``sink.value``, else the first store in the graph). This guarantees
        # identical assignment in codegen and SMEM pricing.
        same_graph = stores_by_graph.get(sink.store.graph, ())
        if not same_graph:
            continue
        primary = next(
            (
                s
                for s in same_graph
                if len(s.args) >= 3
                and isinstance(s.args[2], torch.fx.Node)
                and (
                    _node_reaches(s.args[2], sink.value)
                    or _node_reaches(sink.value, s.args[2])
                )
            ),
            same_graph[0],
        )
        # For an independent sum of acc.to(dtype).float(), share the
        # store's TMEM load but round the original accumulator, e.g.
        # out = (acc * acc).to(dtype)
        # partial += acc.to(dtype).float()
        # Keep one vector of partials until the end of the store loop.
        # Folding each subtile to a scalar serializes the store behind
        # its reduction tree. Multiple sums would keep more vectors live.
        # Only use this with one store, where we measured the register
        # tradeoff. A bf16 4096x4096x512 GEMM on the 256x256 CTA pair
        # (GB300) with a rounded sum took 15.30 us with the vector,
        # 15.44 us with scalar partials and 15.46 us with a second walk.
        rounded_sum = (
            len(sinks) == len(tile_stores) == 1
            and sink.axis == 1
            and sink.reduction_type == "sum"
            and not sink.per_strip_128
            and not sink.is_atomic
            and len(sink.chain.steps) == 1
            and sink.value.target is torch.ops.prims.convert_element_type.default
            and sink.value.args[1] is torch.float32
            and isinstance(narrow := sink.value.args[0], torch.fx.Node)
            and narrow.target is torch.ops.prims.convert_element_type.default
            and narrow.args[1] in (torch.float16, torch.bfloat16)
        )
        if sink.chain.auxiliary_tensor_loads or sink.axis == 2 or rounded_sum:
            rides[sink.store] = Tcgen05RowReductionRide(
                store=primary,
                suffix=(),
                stored_dtype=torch.float32,
                from_stored=False,
                vector_partial=rounded_sum,
            )
    stores_with_rides = {ride.store for ride in rides.values()}
    for sink in sinks:
        if sink.store in rides:
            continue
        same_graph = stores_by_graph.get(sink.store.graph, ())
        primary = next((s for s in same_graph if s in stores_with_rides), None)
        if primary is None:
            continue
        primary_val = primary.args[2] if len(primary.args) >= 3 else None
        if (
            bool(sink.chain.steps)
            and isinstance(primary_val, torch.fx.Node)
            and (
                _node_reaches(primary_val, sink.value)
                or _node_reaches(sink.value, primary_val)
            )
        ):
            rides[sink.store] = Tcgen05RowReductionRide(
                store=primary,
                suffix=(),
                stored_dtype=torch.float32,
                from_stored=False,
            )
    return rides


def _valid_leading_index(lead: object) -> bool:
    return (type(lead) is int and lead >= 0) or (
        isinstance(lead, torch.fx.Node)
        and lead.target is tile_ops.tile_begin
        and len(lead.args) == 1
        and isinstance(lead.args[0], torch.fx.Node)
        and isinstance(lead.meta.get("val"), (int, torch.SymInt))
    )


def defer_2d_tile_reduction_sink(
    result: Node, source: Node, dims: tuple[int, ...]
) -> bool:
    """Whether ``merge_reduction_dims`` should keep a 2-D ``sum``/``amax``
    over ``(0, 1)`` decomposed for a proved tcgen05 matmul epilogue sink.

    Enforces the ``Backend.defer_unmerged_reduction_chain`` contract: only
    defers when ``result`` (non-``keepdim``) feeds a ``[[leading,] tile_m.id,
    tile_n.id]`` store that :func:`analyze_tcgen05_row_reduction_store` and
    :func:`_reorderable` prove as a 2-D sink of a tcgen05 matmul in the current
    ``DeviceIR``, and tags ``result.meta[TCGEN05_2D_SINK_OWNER_KEY]`` so
    codegen refuses the node if the tcgen05 sink does not claim it (e.g. on a
    non-tcgen05 MMA fallback config).
    """
    from ...device_ir import DeviceIR
    from ..aux_tensor import _tcgen05_aux_detector_mma_nodes

    if dims != (0, 1) or result.target not in _ROW_REDUCTIONS:
        return False
    keepdim = (
        result.args[2] if len(result.args) == 3 else result.kwargs.get("keepdim", False)
    )
    if keepdim:
        return False
    src_val = source.meta.get("val")
    if (
        not isinstance(src_val, torch.Tensor)
        or src_val.ndim != 2
        or src_val.dtype is not torch.float32
    ):
        return False
    if len(result.users) != 1:
        return False
    user = next(iter(result.users))
    if (
        user.op == "call_function"
        and user.target is torch.ops.prims.convert_element_type.default
        and len(user.users) == 1
    ):
        user = next(iter(user.users))
    if (
        user.op != "call_function"
        or user.target is not memory_ops.store
        or len(user.args) != 4
        or user.args[3] is not None
    ):
        return False
    ir = DeviceIR.current()
    mma_nodes = _tcgen05_aux_detector_mma_nodes(ir.graphs)
    if not mma_nodes:
        return False
    inner_outputs = build_inner_outputs_index_from_graphs(list(ir.graphs))
    sink = analyze_tcgen05_row_reduction_store(
        user,
        target_fx_nodes=mma_nodes,
        inner_outputs_by_graph_id=inner_outputs,
    )
    if sink is None or sink.axis != 2 or not _reorderable(ir.graphs, sink):
        return False
    result.meta[TCGEN05_2D_SINK_OWNER_KEY] = user
    return True


_VIEW_TARGETS = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)
_ADD_TARGETS = (
    operator.add,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.add.Scalar,
)
_FLOORDIV_TARGETS = (
    operator.floordiv,
    torch.ops.aten.floor_divide.default,
)


def _match_per_cta_128_row_index(
    idx: object,
    tile_rows: torch.SymInt,
    expected_strips: object,
) -> Node | None:
    """Match ``tile_m.begin // 128 + hl.arange(0, bm // 128)`` (either operand
    order) and return the ``tile_m`` block-size node."""
    if not isinstance(idx, torch.fx.Node):
        return None
    idx_val = idx.meta.get("val")
    if (
        not isinstance(idx_val, torch.Tensor)
        or idx_val.ndim != 1
        or _symint_expr(idx_val.shape[0]) != _symint_expr(expected_strips)  # pyrefly: ignore [bad-argument-type]
    ):
        return None
    if idx.op != "call_function" or idx.target not in _ADD_TARGETS or len(idx.args) < 2:
        return None
    a, b = idx.args[0], idx.args[1]

    def _is_tile_begin_div_128(n: object) -> Node | None:
        if not isinstance(n, torch.fx.Node) or n.op != "call_function":
            return None
        if n.target not in _FLOORDIV_TARGETS and not (
            n.target is torch.ops.aten.div.Tensor_mode
            and n.kwargs.get("rounding_mode") == "floor"
        ):
            return None
        if len(n.args) < 2 or n.args[1] != 128:
            return None
        lhs = n.args[0]
        if (
            isinstance(lhs, torch.fx.Node)
            and lhs.target is tile_ops.tile_begin
            and len(lhs.args) == 1
            and isinstance(lhs.args[0], torch.fx.Node)
            and _is_block_size(lhs.args[0], tile_rows)
        ):
            return lhs.args[0]
        return None

    def _is_zero_arange(n: object) -> bool:
        if not isinstance(n, torch.fx.Node):
            return False
        nv = n.meta.get("val")
        if (
            not isinstance(nv, torch.Tensor)
            or nv.ndim != 1
            or _symint_expr(nv.shape[0]) != _symint_expr(expected_strips)  # pyrefly: ignore [bad-argument-type]
        ):
            return False
        return bool(
            (
                n.op == "call_function"
                and n.target is torch.ops.prims.iota.default
                and len(n.args) >= 1
                and n.kwargs.get("start", 0) == 0
                and n.kwargs.get("step", 1) == 1
            )
            or (
                n.op == "call_function"
                and n.target is torch.ops.aten.arange.start_step
                and len(n.args) >= 2
                and n.args[0] == 0
                and (len(n.args) < 3 or n.args[2] == 1)
            )
        )

    m_node = _is_tile_begin_div_128(a)
    if m_node is not None and _is_zero_arange(b):
        return m_node
    m_node = _is_tile_begin_div_128(b)
    if m_node is not None and _is_zero_arange(a):
        return m_node
    return None


def _row_reduction(
    node: Node,
) -> (
    tuple[
        str,
        float,
        Node,
        int,
        tuple[Node, ...],
        tuple[torch.SymInt, torch.SymInt],
        object | None,
    ]
    | None
):
    """``(type, identity, input, axis, extra_owned, tile_shape, per_cta_strips)``
    of a reduction over columns (``axis=1``), rows (``axis=0``), 128-row CTA
    strips (``axis=0`` with ``per_cta_strips != None``), or both axes
    (``axis=2``, decomposed as two nested single-axis reductions) of a 2-D
    FP32 tile."""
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
        or fake.dtype is not torch.float32
        or not isinstance(dims, (list, tuple))
    ):
        return None
    dims_list = list(dims)
    if fake.ndim == 2:
        if dims_list in ([1], [-1]):
            axis = 1
        elif dims_list in ([0], [-2]):
            axis = 0
        else:
            return None
        tile_rows, tile_cols = fake.shape
        if not (
            isinstance(tile_rows, torch.SymInt) and isinstance(tile_cols, torch.SymInt)
        ):
            return None
        return spec[0], spec[1], source, axis, (), (tile_rows, tile_cols), None
    if fake.ndim == 3 and dims_list in ([1], [-2]):
        extra_3d: list[Node] = []
        inner = source
        if inner.target is _tracing_ops._mask_to:
            if len(inner.users) != 1 or inner.args[1] != spec[1]:
                return None
            extra_3d.append(inner)
            if not isinstance(inner.args[0], torch.fx.Node):
                return None
            inner = inner.args[0]
        if (
            inner.op == "call_function"
            and inner.target in _VIEW_TARGETS
            and len(inner.users) == 1
            and len(inner.args) >= 2
            and isinstance(inner.args[0], torch.fx.Node)
            and isinstance(inner.args[1], (list, tuple))
            and len(inner.args[1]) == 3
            and inner.args[1][1] == 128
        ):
            src_2d = inner.args[0]
            src_2d_fake = src_2d.meta.get("val")
            strips = fake.shape[0]
            strip_cols = fake.shape[2]
            strips_arg = inner.args[1][0]
            strips_is_m_div_128 = (
                isinstance(strips_arg, torch.fx.Node)
                and strips_arg.op == "call_function"
                and strips_arg.target in _FLOORDIV_TARGETS
                and len(strips_arg.args) >= 2
                and strips_arg.args[1] == 128
                and isinstance(src_2d_fake, torch.Tensor)
                and src_2d_fake.ndim == 2
                and _is_block_size(strips_arg.args[0], src_2d_fake.shape[0])
            )
            if (
                isinstance(src_2d_fake, torch.Tensor)
                and src_2d_fake.ndim == 2
                and src_2d_fake.dtype is torch.float32
                and strips_is_m_div_128
                and isinstance(strip_cols, torch.SymInt)
                and isinstance(src_2d_fake.shape[1], torch.SymInt)
                and _symint_expr(strip_cols) == _symint_expr(src_2d_fake.shape[1])
            ):
                extra_3d.append(inner)
                tile_rows, tile_cols = src_2d_fake.shape
                if not (
                    isinstance(tile_rows, torch.SymInt)
                    and isinstance(tile_cols, torch.SymInt)
                ):
                    return None
                return (
                    spec[0],
                    spec[1],
                    src_2d,
                    0,
                    tuple(extra_3d),
                    (tile_rows, tile_cols),
                    strips,
                )
        return None
    if fake.ndim == 3 and dims_list in ([2], [-1]):
        extra_3d_n: list[Node] = []
        inner_n = source
        if inner_n.target is _tracing_ops._mask_to:
            if len(inner_n.users) != 1 or inner_n.args[1] != spec[1]:
                return None
            extra_3d_n.append(inner_n)
            if not isinstance(inner_n.args[0], torch.fx.Node):
                return None
            inner_n = inner_n.args[0]
        if (
            inner_n.op == "call_function"
            and inner_n.target in _VIEW_TARGETS
            and len(inner_n.users) == 1
            and len(inner_n.args) >= 2
            and isinstance(inner_n.args[0], torch.fx.Node)
            and isinstance(inner_n.args[1], (list, tuple))
            and len(inner_n.args[1]) == 3
            and inner_n.args[1][2] == 128
        ):
            src_2d = inner_n.args[0]
            src_2d_fake = src_2d.meta.get("val")
            strip_rows = fake.shape[0]
            strips = fake.shape[1]
            strips_arg = inner_n.args[1][1]
            strips_is_n_div_128 = (
                isinstance(strips_arg, torch.fx.Node)
                and strips_arg.op == "call_function"
                and strips_arg.target in _FLOORDIV_TARGETS
                and len(strips_arg.args) >= 2
                and strips_arg.args[1] == 128
                and isinstance(src_2d_fake, torch.Tensor)
                and src_2d_fake.ndim == 2
                and _is_block_size(strips_arg.args[0], src_2d_fake.shape[1])
            )
            if (
                isinstance(src_2d_fake, torch.Tensor)
                and src_2d_fake.ndim == 2
                and src_2d_fake.dtype is torch.float32
                and strips_is_n_div_128
                and isinstance(strip_rows, torch.SymInt)
                and isinstance(src_2d_fake.shape[0], torch.SymInt)
                and _symint_expr(strip_rows) == _symint_expr(src_2d_fake.shape[0])
            ):
                extra_3d_n.append(inner_n)
                tile_rows, tile_cols = src_2d_fake.shape
                if not (
                    isinstance(tile_rows, torch.SymInt)
                    and isinstance(tile_cols, torch.SymInt)
                ):
                    return None
                return (
                    spec[0],
                    spec[1],
                    src_2d,
                    1,
                    tuple(extra_3d_n),
                    (tile_rows, tile_cols),
                    strips,
                )
        return None
    if fake.ndim == 1 and dims_list in ([0], [-1]):
        extra: list[Node] = []
        inner = source
        if inner.target is _tracing_ops._mask_to:
            if len(inner.users) != 1 or inner.args[1] != spec[1]:
                return None
            extra.append(inner)
            inner_arg = inner.args[0]
            if not isinstance(inner_arg, torch.fx.Node):
                return None
            inner = inner_arg
        inner_spec = _ROW_REDUCTIONS.get(inner.target)
        if (
            inner_spec is None
            or inner_spec[0] != spec[0]
            or len(inner.users) != 1
            or len(inner.args) not in (2, 3)
            or set(inner.kwargs) - {"keepdim"}
        ):
            return None
        inner_src, inner_dims = inner.args[0], inner.args[1]
        inner_keepdim = (
            inner.args[2] if len(inner.args) == 3 else inner.kwargs.get("keepdim")
        )
        inner_fake = (
            inner_src.meta.get("val") if isinstance(inner_src, torch.fx.Node) else None
        )
        if (
            inner_keepdim
            or not isinstance(inner_src, torch.fx.Node)
            or not isinstance(inner_fake, torch.Tensor)
            or inner_fake.ndim != 2
            or inner_fake.dtype is not torch.float32
            or not isinstance(inner_dims, (list, tuple))
            or list(inner_dims) not in ([1], [-1], [0], [-2])
        ):
            return None
        extra.append(inner)
        tile_rows, tile_cols = inner_fake.shape
        if not (
            isinstance(tile_rows, torch.SymInt) and isinstance(tile_cols, torch.SymInt)
        ):
            return None
        return (
            spec[0],
            spec[1],
            inner_src,
            2,
            tuple(extra),
            (tile_rows, tile_cols),
            None,
        )
    return None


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
    check_mask_users_later: bool = False,
) -> Tcgen05RowReductionSink | None:
    """The sink ``store`` is, or ``None`` when it is no sink of a matmul in
    ``target_fx_nodes``. With ``check_mask_users_later``, the caller must
    check that every reader of a shared mask is an accepted sink."""
    if store.op != "call_function":
        return None
    is_atomic = store.target is atomic_ops.atomic_add
    if is_atomic:
        if store.users or not atomic_ops.plain_relaxed_atomic_add(store):
            # ``hl.atomic_add`` returns the previous value; row-reduction sinks
            # discard the return value and cannot satisfy downstream readers.
            return None
    elif store.target is memory_ops.store:
        if store.args[3] is not None:
            return None
    else:
        return None
    dest_node, index, value = store.args[:3]
    dest = dest_node.meta.get("val") if isinstance(dest_node, torch.fx.Node) else None
    if (
        not isinstance(dest, torch.Tensor)
        or not isinstance(index, (list, tuple))
        or not isinstance(value, torch.fx.Node)
    ):
        return None
    if is_atomic:
        if dest.dtype is not torch.float32 or dest.ndim < 1 or len(index) != dest.ndim:
            return None
    elif (
        dest.ndim not in (2, 3)
        or dest.dtype not in _SINK_DTYPES
        or len(index) != dest.ndim
    ):
        return None
    reduction = value
    owned = {value}
    if (
        value.op == "call_function"
        and value.target is torch.ops.prims.convert_element_type.default
        and isinstance(value.args[0], torch.fx.Node)
        and len(value.users) == 1
        # For plain stores, Helion inserts the destination cast in FX and the
        # emitter re-applies ``dest.dtype(...)``. ``hl.atomic_add`` inserts no
        # cast, so only strip a no-op cast to ``dest.dtype`` (never a user
        # narrowing cast such as ``.to(torch.bfloat16)``).
        and (not is_atomic or value.args[1] is dest.dtype)
    ):
        reduction = value.args[0]
        owned.add(reduction)
    reduced = _row_reduction(reduction)
    if reduced is None or len(reduction.users) != 1:
        return None
    (
        reduction_type,
        identity,
        source,
        axis,
        extra_owned,
        (tile_rows, tile_cols),
        per_cta_strips,
    ) = reduced
    per_cta_128 = axis == 0 and per_cta_strips is not None
    per_strip_128 = axis == 1 and per_cta_strips is not None
    owned.update(extra_owned)
    if is_atomic and (reduction_type != "sum" or axis != 1):
        return None
    if source.target is _tracing_ops._mask_to:
        # ``_mask_to(x, other)``: the padded elements read the identity.
        if source.args[1] != identity:
            return None
        # sum(x, 0) and sum(x, 1) can share a zero mask, as can two
        # maxima with a -inf mask. Accept only a direct reduction input,
        # not the inner mask of a nested reduction over both axes.
        if len(source.users) != 1 and not (
            check_mask_users_later and source is reduction.args[0]
        ):
            return None
        owned.add(source)
        source = source.args[0]
        if not isinstance(source, torch.fx.Node):
            return None
    leading_index: Node | int | None = None
    leading_indices: tuple[int, ...] = ()
    m_idx_node: Node | None = None
    n_idx_node: Node | None = None
    chain_output_global_shape: tuple[object, ...] | None = None
    chain_store_index_nodes: tuple[Node, ...] | None = None
    if is_atomic:
        rows = index[-1]
        if not (
            _is_block_size(rows, tile_rows) and "tile_with_offset" not in rows.meta  # pyrefly: ignore [missing-attribute]
        ):
            return None
        leads: list[int] = []
        for dim, sub in enumerate(index[:-1]):
            idx = _static_nonneg_int(sub)
            extent = dest.shape[dim]
            if idx is None or not isinstance(extent, int) or idx >= extent:
                return None
            leads.append(idx)
        env = CompileEnvironment.current()
        row_block = _symint_expr(tile_rows)
        m_extent = next(
            (
                info.size
                for info in env.block_sizes
                if _symint_expr(info.var) == row_block
            ),
            None,
        )
        if m_extent is None or dest.shape[-1] != m_extent:
            return None
        leading_indices = tuple(leads)
    else:
        if dest.ndim == 3:
            lead, idx_a, idx_b = index
            if not _valid_leading_index(lead) or not isinstance(
                lead, (torch.fx.Node, int)
            ):
                return None
            leading_index = lead
        else:
            idx_a, idx_b = index
        if axis == 1 and per_strip_128:
            # ``part[[leading,] tile_m, tile_n.begin // 128 + arange(0, bn // 128)]``:
            # one 128-column partial per strip.
            matched_n = _match_per_cta_128_row_index(idx_b, tile_cols, per_cta_strips)
            if not (
                isinstance(idx_a, torch.fx.Node)
                and _is_block_size(idx_a, tile_rows)
                and "tile_with_offset" not in idx_a.meta
                and matched_n is not None
            ):
                return None
            m_idx_node = idx_a
            n_idx_node = matched_n
        elif axis == 1:
            # ``part[[leading,] tile_m, tile_n.id]``: the tile's rows from their
            # first, and its column tile's index.
            if not (
                isinstance(idx_a, torch.fx.Node)
                and _is_block_size(idx_a, tile_rows)
                and "tile_with_offset" not in idx_a.meta
                and isinstance(idx_b, torch.fx.Node)
                and idx_b.target is tile_ops.tile_id
                and _is_block_size(idx_b.args[0], tile_cols)
            ):
                return None
            m_idx_node = idx_a
            n_idx_node = idx_b.args[0]  # pyrefly: ignore [bad-assignment]
        elif axis == 0 and per_cta_128:
            # ``part[[leading,] tile_m.begin // 128 + arange(0, bm // 128), tile_n]``:
            # one 128-row partial per CTA slice.
            matched_m = _match_per_cta_128_row_index(idx_a, tile_rows, per_cta_strips)
            if not (
                matched_m is not None
                and isinstance(idx_b, torch.fx.Node)
                and _is_block_size(idx_b, tile_cols)
                and "tile_with_offset" not in idx_b.meta
            ):
                return None
            m_idx_node = matched_m
            n_idx_node = idx_b
        elif axis == 0:
            # ``part[[leading,] tile_m.id, tile_n]``: the row tile's index and the
            # tile's columns from their first.
            if not (
                isinstance(idx_a, torch.fx.Node)
                and idx_a.target is tile_ops.tile_id
                and _is_block_size(idx_a.args[0], tile_rows)
                and isinstance(idx_b, torch.fx.Node)
                and _is_block_size(idx_b, tile_cols)
                and "tile_with_offset" not in idx_b.meta
            ):
                return None
            m_idx_node = idx_a.args[0]  # pyrefly: ignore [bad-assignment]
            n_idx_node = idx_b
        else:
            # ``axis == 2``: ``part[[leading,] tile_m.id, tile_n.id]``: one reduced
            # scalar per (M, N) tile.
            if not (
                isinstance(idx_a, torch.fx.Node)
                and idx_a.target is tile_ops.tile_id
                and _is_block_size(idx_a.args[0], tile_rows)
                and isinstance(idx_b, torch.fx.Node)
                and idx_b.target is tile_ops.tile_id
                and _is_block_size(idx_b.args[0], tile_cols)
            ):
                return None
            m_idx_node = idx_a.args[0]  # pyrefly: ignore [bad-assignment]
            n_idx_node = idx_b.args[0]  # pyrefly: ignore [bad-assignment]
        if (
            isinstance(leading_index, torch.fx.Node)
            and isinstance(m_idx_node, torch.fx.Node)
            and isinstance(n_idx_node, torch.fx.Node)
        ):
            env = CompileEnvironment.current()
            m_expr = _symint_expr(tile_rows)
            n_expr = _symint_expr(tile_cols)
            m_size = next(
                (
                    info.size
                    for info in env.block_sizes
                    if _symint_expr(info.var) == m_expr
                ),
                None,
            )
            n_size = next(
                (
                    info.size
                    for info in env.block_sizes
                    if _symint_expr(info.var) == n_expr
                ),
                None,
            )
            if m_size is not None and n_size is not None:
                chain_output_global_shape = (dest.shape[0], m_size, n_size)
                chain_store_index_nodes = (leading_index, m_idx_node, n_idx_node)
    analyzed = analyze_tcgen05_unary_epilogue_chain(
        None,
        source,
        target_fx_nodes=target_fx_nodes,
        inner_outputs_by_graph_id=inner_outputs_by_graph_id,
        output_global_shape=chain_output_global_shape,
        store_index_nodes=chain_store_index_nodes,
    )
    if analyzed is None:
        return None
    chain, anchor = analyzed
    # When IR-level TileFactor widens a fixed 128-row or 128-col logical axis
    # via ``factor_config_key``, mark the sink ``per_cta_128`` / ``per_strip_128``
    # so ``row_reduction_epilogue.py`` writes at the user's 128-granularity!
    if not per_cta_128 and axis == 0 and CompileEnvironment.has_current():
        env = CompileEnvironment.current()
        m_expr = _symint_expr(tile_rows)
        m_info = next(
            (info for info in env.block_sizes if _symint_expr(info.var) == m_expr),
            None,
        )
        if (
            m_info is not None
            and isinstance(m_src := m_info.block_size_source, FixedBlockSizeSource)
            and m_src.value == 128
            and m_src.factor_config_key is not None
        ):
            per_cta_128 = True
    if not per_strip_128 and axis == 1 and CompileEnvironment.has_current():
        env = CompileEnvironment.current()
        n_expr = _symint_expr(tile_cols)
        n_info = next(
            (info for info in env.block_sizes if _symint_expr(info.var) == n_expr),
            None,
        )
        if (
            n_info is not None
            and isinstance(n_src := n_info.block_size_source, FixedBlockSizeSource)
            and n_src.value == 128
            and n_src.factor_config_key is not None
        ):
            per_strip_128 = True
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
        is_atomic=is_atomic,
        leading_indices=leading_indices,
        per_cta_128=per_cta_128,
        per_strip_128=per_strip_128,
    )


def row_reduction_sink_partials(
    sinks: Sequence[Tcgen05RowReductionSink],
) -> tuple[int | None, ...]:
    """Each sink's count of partial columns, its destination's second
    extent: the count where it is fixed (a kernel argument of static shape,
    or a buffer of a constant width); ``None`` where the sink is an atomic
    row-reduction (no partial column axis) or the kernel allocates the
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
        if sink.axis == 0 or sink.is_atomic:
            partials.append(None)
            continue
        destination = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        columns = destination.shape[-1]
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


def _reorderable(
    graphs: Sequence[GraphInfo],
    sink: Tcgen05RowReductionSink,
    *,
    allowed_writes: set[Node] | None = None,
) -> bool:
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
    allowed = allowed_writes if allowed_writes is not None else {sink.store}
    return host_storage_is_exclusive(
        destination, allowed, env, graphs, allow_unbound=True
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
    """The stores and relaxed ``atomic_add``s whose value is a reduction of
    the kind a sink lowers, possibly behind a cast: the only ones worth
    analyzing."""
    candidates = []
    for graph_info in graphs:
        for target in (memory_ops.store, atomic_ops.atomic_add):
            for node in graph_info.graph.find_nodes(op="call_function", target=target):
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
    analyzed: list[Tcgen05RowReductionSink] = []
    for node in candidates:
        sink = analyze_tcgen05_row_reduction_store(
            node,
            target_fx_nodes={matmul_fx_node},
            inner_outputs_by_graph_id=inner_outputs,
            check_mask_users_later=True,
        )
        if sink is not None:
            analyzed.append(sink)
    if not analyzed:
        return ()
    # Multiple relaxed atomic_add sinks targeting the same buffer (e.g.
    # ``stats[0, tile_m]`` and ``stats[1, tile_m]``) commute with one another;
    # check destination exclusivity against all atomic sinks sharing that buffer
    # (keyed by underlying fake tensor identity, even across distinct host_tensor nodes).
    atomic_by_dest: dict[int, set[Node]] = {}
    for sink in analyzed:
        if sink.is_atomic:
            dest_val = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
            atomic_by_dest.setdefault(id(dest_val), set()).add(sink.store)
    sinks = []
    for sink in analyzed:
        allowed = (
            atomic_by_dest[id(sink.store.args[0].meta["val"])]  # pyrefly: ignore [missing-attribute]
            if sink.is_atomic
            else {sink.store}
        )
        if _reorderable(graphs, sink, allowed_writes=allowed):
            sinks.append(sink)
    # Reject the entire group if a mask also feeds an unsupported reduction,
    # a non-reduction user or a store that cannot move into the epilogue.
    # Each shared mask admitted above is the direct input of its reduction.
    readers = {s.reduction for s in sinks}
    return tuple(
        sink
        for sink in sinks
        if all(
            node.users.keys() <= readers
            for node in sink.owned
            if node.target is _tracing_ops._mask_to and len(node.users) > 1
        )
    )


def tcgen05_row_reduction_atomic_nodes(
    graphs: Sequence[GraphInfo],
    matmul_fx_nodes: Sequence[Node] | None = None,
) -> frozenset[Node]:
    """All relaxed ``hl.atomic_add`` nodes owned by admissible tcgen05
    row-reduction sinks.

    A sink whose chain reads auxiliary tensors can only lower when riding a
    compatible row-major tile store (``tcgen05_row_reduction_rides`` +
    ``tcgen05_rides_embeddable``'s destination-layout requirement), because the
    standalone row-reduction walk declines chains with auxiliary loads.
    """
    from ..aux_tensor import _tcgen05_aux_detector_mma_nodes
    from ..aux_tensor import analyze_tcgen05_matmul_store_chains
    from ..cute_mma import _tcgen05_tma_matrix_major

    if matmul_fx_nodes is None:
        matmul_fx_nodes = list(_tcgen05_aux_detector_mma_nodes(graphs))
    owned: set[Node] = set()
    for mma_node in matmul_fx_nodes:
        atomic_sinks = [
            sink
            for sink in tcgen05_row_reduction_sinks(graphs, mma_node)
            if sink.is_atomic
        ]
        if not atomic_sinks:
            continue
        rides: dict[Node, Tcgen05RowReductionRide] = {}
        if any(sink.chain.auxiliary_tensor_loads for sink in atomic_sinks):
            store_chains = analyze_tcgen05_matmul_store_chains(graphs, mma_node)
            if store_chains:
                row_major_stores = [
                    store
                    for store, _ in store_chains
                    if isinstance(store.args[0], torch.fx.Node)
                    and isinstance(
                        (dest := store.args[0].meta.get("val")), torch.Tensor
                    )
                    and _tcgen05_tma_matrix_major(dest) == "row"
                ]
                rides = tcgen05_row_reduction_rides(atomic_sinks, row_major_stores)
        for sink in atomic_sinks:
            if not sink.chain.auxiliary_tensor_loads or sink.store in rides:
                owned.add(sink.store)
    return frozenset(owned)
