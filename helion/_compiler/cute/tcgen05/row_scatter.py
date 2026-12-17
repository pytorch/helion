"""Row-scatter sinks of a tcgen05 matmul epilogue.

A row scatter of the accumulator tile writes each row of the tile to an indexed
destination row, either by a relaxed atomic add (``index_add``)::

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        hl.atomic_add(out, [idx[tile_m], tile_n], chain(acc))

or by an indirect row store (KV-cache append / ``index_copy_``)::

    cache[pos[tile_m], tile_n] = chain(acc)

Such a site is a *sink* of the tcgen05 epilogue (like
``tcgen05.row_reduction``): the epilogue warps read the tile from TMEM,
evaluate ``chain`` in registers, look up each thread's destination row once per
tile, and scatter directly to global memory using vectorized ``red.global.add``
or 16-byte stores (with a scalar fallback for odd/unaligned widths). It owns no
C ring, TMA store, or output tile, so the AB pipeline keeps the full SMEM
budget.

Only D-less matmuls (no sibling tile stores outside row-scatter and
row-reduction sinks) are adopted as row-scatter sinks.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Literal

import torch

from ....language import atomic_ops
from ....language import memory_ops
from ...compile_environment import CompileEnvironment
from ...host_function import HostFunction
from ...host_function import NoCurrentFunction
from ..cute_epilogue import Tcgen05UnaryEpilogueChain
from ..cute_epilogue import analyze_tcgen05_unary_epilogue_chain
from ..cute_fx_walk import build_inner_outputs_index_from_graphs
from ..register_loads import has_opaque_inline_asm
from ..register_loads import host_load_is_readonly
from ..register_loads import host_storage_is_exclusive
from .row_reduction import _is_block_size
from .row_reduction import tcgen05_row_reduction_sinks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx import Node

    from ...device_ir import GraphInfo

_SCATTER_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
_INDEX_DTYPES = frozenset({torch.int32, torch.int64})


@dataclasses.dataclass(frozen=True, eq=False)
class Tcgen05RowScatterSink:
    """One row-scatter sink of a tcgen05 matmul accumulator."""

    # The ``atomic_ops.atomic_add`` or ``memory_ops.store`` FX node.
    store: Node
    # ``"add"`` for relaxed ``hl.atomic_add``; ``"store"`` for indirect store.
    mode: Literal["add", "store"]
    # The 1D ``memory_ops.load(idx, [tile_m], None, None)`` FX node.
    index_load: Node
    # The value node fed to ``store`` (root of ``chain``).
    value: Node
    # Dtype of ``value`` before conversion to the destination dtype. Retained so
    # ``atomic_add`` preserves explicit root casts (e.g. ``acc.to(bf16)`` added
    # into an fp32 destination) that ``analyze_tcgen05_unary_epilogue_chain``
    # strips from its root step.
    value_dtype: torch.dtype
    # The unary epilogue chain from the matmul accumulator to ``value``.
    chain: Tcgen05UnaryEpilogueChain
    # The matmul FX node whose accumulator this sink reads.
    anchor: Node
    # ``(tile_rows, tile_cols)`` SymInt shape of the accumulator tile.
    tile_shape: tuple[object, object]
    # Nodes emitted by the sink itself and suppressed during scalar codegen
    # (``index_load`` when all its users are sinks of this matmul).
    owned: frozenset[Node]


def _match_row_index_load(node: object, tile_rows: object) -> Node | None:
    """Return ``node`` when it is an unmasked 1D integer load ``idx[tile_m]``."""
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target is not memory_ops.load
        or len(node.args) != 4
        or node.args[2] is not None
        or node.args[3] is not None
    ):
        return None
    idx_tensor_node, idx_subscript = node.args[0], node.args[1]
    idx_tensor = (
        idx_tensor_node.meta.get("val")
        if isinstance(idx_tensor_node, torch.fx.Node)
        else None
    )
    if (
        not isinstance(idx_tensor, torch.Tensor)
        or idx_tensor.ndim != 1
        or idx_tensor.dtype not in _INDEX_DTYPES
        or not isinstance(idx_subscript, (list, tuple))
        or len(idx_subscript) != 1
    ):
        return None
    row_tile = idx_subscript[0]
    if not (
        _is_block_size(row_tile, tile_rows) and "tile_with_offset" not in row_tile.meta  # pyrefly: ignore [missing-attribute]
    ):
        return None
    return node


def analyze_tcgen05_row_scatter_store(
    store: Node,
    *,
    target_fx_nodes: set[Node],
    inner_outputs_by_graph_id: dict[int, tuple[Node | None, ...]],
) -> Tcgen05RowScatterSink | None:
    """The row-scatter sink ``store`` is, or ``None``."""
    mode: Literal["add", "store"]
    if store.op != "call_function" or len(store.args) != 4:
        return None
    if store.target is atomic_ops.atomic_add:
        # Vector ``red.global.add`` has no return value and relaxed semantics.
        if store.args[3] != "relaxed" or len(store.users) != 0:
            return None
        mode = "add"
    elif store.target is memory_ops.store:
        if store.args[3] is not None:
            return None
        mode = "store"
    else:
        return None

    dest_node, index, value = store.args[:3]
    dest = dest_node.meta.get("val") if isinstance(dest_node, torch.fx.Node) else None
    val_fake = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    if (
        not isinstance(dest, torch.Tensor)
        or dest.ndim != 2
        or dest.dtype not in _SCATTER_DTYPES
        or type(dest.stride(1)) is not int
        or dest.stride(1) != 1
        or not isinstance(index, (list, tuple))
        or len(index) != 2
        or not isinstance(value, torch.fx.Node)
        or not isinstance(val_fake, torch.Tensor)
        or val_fake.ndim != 2
        or val_fake.dtype not in _SCATTER_DTYPES
    ):
        return None

    tile_rows, tile_cols = val_fake.shape
    row_idx_arg, col_arg = index
    index_load = _match_row_index_load(row_idx_arg, tile_rows)
    if index_load is None:
        return None
    if not (
        _is_block_size(col_arg, tile_cols) and "tile_with_offset" not in col_arg.meta  # pyrefly: ignore [missing-attribute]
    ):
        return None

    analyzed = analyze_tcgen05_unary_epilogue_chain(
        None,
        value,
        target_fx_nodes=target_fx_nodes,
        inner_outputs_by_graph_id=inner_outputs_by_graph_id,
    )
    if analyzed is None:
        return None
    chain, anchor = analyzed
    if chain.auxiliary_tensor_loads:
        return None

    return Tcgen05RowScatterSink(
        store=store,
        mode=mode,
        index_load=index_load,
        value=value,
        value_dtype=val_fake.dtype,
        chain=chain,
        anchor=anchor,
        tile_shape=(tile_rows, tile_cols),
        owned=frozenset(),
    )


def _reorderable(graphs: Sequence[GraphInfo], sink: Tcgen05RowScatterSink) -> bool:
    """Whether the epilogue may execute the scatter sink inside the warp role:
    no other load, store, or atomic touches ``dest``'s storage, and ``idx``
    (plus any runtime scalars in ``chain``) are read-only."""
    if has_opaque_inline_asm(graphs):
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
            sink.index_load,
            *(
                scalar.source
                for scalar in sink.chain.runtime_scalars
                if isinstance(scalar.source, torch.fx.Node)
            ),
        )
    )


def _scatter_candidates(graphs: Sequence[GraphInfo]) -> list[Node]:
    """Candidate ``atomic_add`` and indirect ``store`` nodes across ``graphs``."""
    candidates: list[Node] = []
    for graph_info in graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or len(node.args) != 4:
                continue
            if node.target is atomic_ops.atomic_add:
                if node.args[3] == "relaxed" and len(node.users) == 0:
                    candidates.append(node)
            elif node.target is memory_ops.store and node.args[3] is None:
                index = node.args[1]
                if (
                    isinstance(index, (list, tuple))
                    and len(index) == 2
                    and isinstance(index[0], torch.fx.Node)
                    and index[0].op == "call_function"
                    and index[0].target is memory_ops.load
                ):
                    candidates.append(node)
    return candidates


def _has_sibling_tile_store(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: Node,
    scatter_stores: set[Node],
) -> bool:
    """Whether ``graphs`` contains a non-sink ``memory_ops.store``."""
    reduction_stores = {
        sink.store for sink in tcgen05_row_reduction_sinks(graphs, matmul_fx_node)
    }
    ignored = scatter_stores | reduction_stores
    return any(
        node.op == "call_function"
        and node.target is memory_ops.store
        and node not in ignored
        for graph_info in graphs
        for node in graph_info.graph.nodes
    )


def tcgen05_row_scatter_sinks(
    graphs: Sequence[GraphInfo], matmul_fx_node: Node
) -> tuple[Tcgen05RowScatterSink, ...]:
    """The row-scatter sinks of ``matmul_fx_node``'s epilogue, in graph order.

    Returns an empty tuple if the kernel also contains a regular tile store:
    row-scatter sinks currently handle D-less matmuls without a TMA store ring.
    """
    candidates = _scatter_candidates(graphs)
    if not candidates:
        return ()
    inner_outputs = build_inner_outputs_index_from_graphs(list(graphs))
    sinks: list[Tcgen05RowScatterSink] = []
    for node in candidates:
        sink = analyze_tcgen05_row_scatter_store(
            node,
            target_fx_nodes={matmul_fx_node},
            inner_outputs_by_graph_id=inner_outputs,
        )
        if sink is not None and _reorderable(graphs, sink):
            sinks.append(sink)
    if not sinks:
        return ()
    scatter_stores = {s.store for s in sinks}
    if _has_sibling_tile_store(graphs, matmul_fx_node, scatter_stores):
        return ()
    # Own an index load whenever every user of that load is a scatter sink of
    # this matmul (including a shared ``rows = idx[tile_m]`` across two sinks).
    return tuple(
        dataclasses.replace(
            s,
            owned=(
                frozenset({s.index_load})
                if s.index_load.users and set(s.index_load.users) <= scatter_stores
                else frozenset()
            ),
        )
        for s in sinks
    )


def tcgen05_row_scatter_owned_atomics(graphs: Sequence[GraphInfo]) -> frozenset[Node]:
    """All ``atomic_add`` nodes in ``graphs`` owned by a proved tcgen05
    row-scatter sink (so they run inside the epilogue warp role, not beside it)."""
    from ..aux_tensor import _tcgen05_aux_detector_mma_nodes

    owned: set[Node] = set()
    for mma_node in _tcgen05_aux_detector_mma_nodes(graphs):
        for sink in tcgen05_row_scatter_sinks(graphs, mma_node):
            if sink.mode == "add":
                owned.add(sink.store)
    return frozenset(owned)
