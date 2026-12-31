"""Forward FX walker that discovers auxiliary-tensor descriptors for
a tcgen05 matmul anchor.

The existing :func:`reach_tcgen05_matmul_anchors` walker in
:mod:`cute_fx_walk` walks *backward* from a store value to the set of
matmul anchors that reach it. That direction is what the store-codegen
splice needs (it has a store value, wants to know whether a tcgen05
matmul anchor exists upstream).

The productive C-input warp (``cute_plan.md`` §7.5.3.2) needs the
*opposite* direction: at MMA-codegen time, given a freshly-registered
matmul anchor, identify the auxiliary tensors that will be consumed by
downstream stores' epilogue chains. Those identities (shape, dtype, FX
node, broadcast axis) are required to allocate the SMEM ring + TMA atom
that the producer body writes into — at the same point where the
matmul plan is constructed, well before the store splice runs and
discovers the same chains backward.

This module implements that forward walk. Each descriptor records the
fields the productive-body codegen will need; multiple descriptors per
matmul are supported (chains with several aux ops, e.g.
``relu(acc + residual) + bias``).
"""

from __future__ import annotations

from collections import Counter
import dataclasses
import operator
from typing import TYPE_CHECKING

import torch
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensor

from ...language import _tracing_ops
from ...language import matmul_ops
from ...language import memory_ops
from ..compile_environment import CompileEnvironment
from ..fx_load_trace import trace_to_load
from ..inductor_lowering import PointwiseLowering
from .cute_epilogue import Tcgen05UnaryEpilogueChain
from .cute_epilogue import _AuxiliaryTensorLoadExpr
from .cute_epilogue import analyze_tcgen05_aux_only_store_chain
from .cute_epilogue import analyze_tcgen05_unary_epilogue_chain
from .cute_epilogue import aux_leaf_takes_promoted_f32_stage
from .cute_epilogue import epilogue_chain_prefers_rolled_subtile_loop
from .cute_epilogue import hoistable_rowvec_exclusive_leaves
from .cute_epilogue import hoistable_rowvec_subexprs
from .cute_epilogue import hoisted_transcendental_op_count
from .cute_epilogue import store_tile_index_nodes
from .cute_epilogue import tcgen05_rowvec_aux_row
from .cute_fx_walk import build_inner_outputs_index_from_graphs
from .cute_fx_walk import reach_matmul_anchors
from .overwritten_inputs import loads_of
from .overwritten_inputs import one_store_loop
from .overwritten_inputs import writes_between
from .register_loads import has_opaque_inline_asm
from .register_loads import host_load_is_readonly
from .register_loads import host_storage_is_exclusive
from .tcgen05.row_reduction import canonical_store_and_rider_aux_leaves
from .tcgen05.row_reduction import sink_uses_col_exchange
from .tcgen05.row_reduction import tcgen05_row_reduction_rides
from .tcgen05.row_reduction import tcgen05_row_reduction_sinks
from .tcgen05.row_scatter import tcgen05_row_scatter_sinks
from .tcgen05_constants import Tcgen05RowvecAuxFacts
from .tcgen05_constants import Tcgen05RowvecAuxRow

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from .tcgen05.row_reduction import Tcgen05RowReductionRide
    from .tcgen05.row_reduction import Tcgen05RowReductionSink


# Include ``matmul_ops.dot`` because Helion's public ``hl.dot`` API lowers to
# the same tcgen05 MMA path as the aten matmul-family calls.
_TCGEN05_AUX_DETECTOR_MMA_TARGETS = (
    torch.ops.aten.addmm.default,
    torch.ops.aten.mm.default,
    torch.ops.aten.bmm.default,
    torch.ops.aten.baddbmm.default,
    matmul_ops.dot,
)
# Dtypes the tcgen05 SMEM-staged MMA can TMA-load directly as operands. An
# operand whose backing load is some other dtype (e.g. int16 cast to bf16 in
# ``w.to(bfloat16)``) is converted in registers and cannot be staged for
# tcgen05, so the dot falls back to the non-tcgen05 path.
_TCGEN05_NATIVE_MMA_OPERAND_DTYPES = (torch.bfloat16, torch.float16)


def stages_through_smem_ring(
    broadcast_axis: int | None, host_tensor: torch.Tensor
) -> bool:
    """Whether the C-input producer warp's staged aux modes (SMEM ring /
    producer-warp aux TMA) carry an operand: an exact-shape rank-2 tensor.
    Broadcast rows, rank-3 residuals, and boolean masks stay off the
    producer-warp path (``cutlass.Boolean`` is one bit wide against one byte
    of storage, so a ring or copy atom of that type is too narrow)."""
    return (
        broadcast_axis is None
        and host_tensor.ndim == 2
        and host_tensor.dtype is not torch.bool
    )


def _rank2_bool_row_aligned(host_tensor: torch.Tensor) -> bool:
    """Whether a rank-2 boolean mask has contiguous, 16-byte-aligned rows
    (``stride(1) == 1``, ``shape[1] % 16 == 0``, ``stride(0) % 16 == 0``).
    Base-address 16-byte alignment is checked at bind time by
    ``host_function_exact_aux_tma_proof_status`` under the TMA proof scope."""
    return (
        host_tensor.ndim == 2
        and host_tensor.dtype is torch.bool
        and host_tensor.stride(1) == 1
        and host_tensor.shape[1] % 16 == 0
        and host_tensor.stride(0) % 16 == 0
    )


def _rank3_bool_row_aligned(host_tensor: torch.Tensor) -> bool:
    """Whether a rank-3 boolean mask has contiguous, 16-byte-aligned rows,
    batch slices, storage offset, and base address (``stride(2) == 1``,
    ``shape[2] % 16 == 0``, ``stride(1) % 16 == 0``, ``stride(0) % 16 == 0``,
    ``storage_offset() % 16 == 0``, and 16-byte-aligned base pointer when
    known from the concrete tensor, active runtime argument, or bound
    alignment signature)."""
    offset = host_tensor.storage_offset()
    if not (
        host_tensor.ndim == 3
        and host_tensor.dtype is torch.bool
        and host_tensor.stride(2) == 1
        and host_tensor.shape[2] % 16 == 0
        and host_tensor.stride(1) % 16 == 0
        and host_tensor.stride(0) % 16 == 0
        and isinstance(offset, int)
        and offset % 16 == 0
    ):
        return False
    if not host_tensor.is_meta and not isinstance(host_tensor, FakeTensor):
        return host_tensor.data_ptr() % 16 == 0
    if CompileEnvironment.has_current():
        env = CompileEnvironment.current()
        source = env.tensor_input_source(host_tensor)
        if source is not None:
            from .memory_ops import _bound_vec_alignment_signature

            sig = _bound_vec_alignment_signature(env, source)
            if sig is not None:
                return sig[0] % 16 == 0
            if isinstance(source, LocalSource):
                rt = env.runtime_arg_values_by_name.get(source.local_name)
                if (
                    isinstance(rt, torch.Tensor)
                    and not rt.is_meta
                    and not isinstance(rt, FakeTensor)
                ):
                    return rt.data_ptr() % 16 == 0
    return True


def allow_rank2_bool_epi_tma_for_operands(
    operands: Iterable[tuple[int | None, torch.Tensor]],
) -> bool:
    """Whether a matmul's exact-shape auxiliary operands may stage a row-aligned
    rank-2 boolean mask through the ``epi_tma`` ring: True iff every
    exact-shape operand (rank 2 or rank 3) of that matmul is a rank-2 boolean
    mask (so any rank-3 operand — boolean or non-boolean — or any rank-2
    non-boolean operand keeps rank-2 masks on direct reads). Computed once per
    matmul across all analyzed stores so codegen, allocation facts, rowvec
    facts, and the bind-time TMA proof always agree."""
    return not any(
        broadcast_axis is None
        and tensor.ndim in (2, 3)
        and not (tensor.ndim == 2 and tensor.dtype is torch.bool)
        for broadcast_axis, tensor in operands
    )


def _matmul_canonical_store_aux_leaves(
    analyzed_stores: Sequence[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain]],
    sinks: Sequence[Tcgen05RowReductionSink],
    rides: dict[torch.fx.Node, Tcgen05RowReductionRide],
) -> list[tuple[_AuxiliaryTensorLoadExpr, ...]]:
    """Collect canonical store + rider auxiliary leaves once per store."""
    out: list[tuple[_AuxiliaryTensorLoadExpr, ...]] = []
    for store_node, chain in analyzed_stores:
        rider_chains = tuple(
            sink.chain
            for sink in sinks
            if (ride := rides.get(sink.store)) is not None
            and ride.store is store_node
            and not ride.from_stored
        )
        canonical_leaves, _ = canonical_store_and_rider_aux_leaves(chain, rider_chains)
        out.append(canonical_leaves)
    return out


def stages_through_epi_tma_ring(
    broadcast_axis: int | None,
    host_tensor: torch.Tensor,
    *,
    allow_rank2_bool: bool = True,
) -> bool:
    """Whether the epilogue-issued ``epi_tma`` aux ring carries an operand:
    an exact-shape rank-2 or rank-3 non-boolean tensor, a row- and base-aligned
    rank-3 boolean mask (staged as 1-byte ``cutlass.Uint8``), or a row-aligned
    rank-2 boolean mask when ``allow_rank2_bool`` is True (i.e. every
    exact-shape operand of that matmul is a rank-2 boolean mask). Unaligned
    rank-3 boolean masks stay on direct reads so they never fail the bind-time
    TMA proof for sibling non-boolean operands. A row-aligned rank-2 mask whose
    base address is not 16-byte aligned still enters the ring facts and is
    turned off for ``epi_tma`` by ``host_function_exact_aux_tma_proof_status``
    while preserving ``fallback_cluster_search_enabled``."""
    if broadcast_axis is not None:
        return False
    if host_tensor.ndim == 3:
        return host_tensor.dtype is not torch.bool or _rank3_bool_row_aligned(
            host_tensor
        )
    if host_tensor.ndim != 2:
        return False
    if host_tensor.dtype is not torch.bool:
        return True
    return allow_rank2_bool and _rank2_bool_row_aligned(host_tensor)


@dataclasses.dataclass(frozen=True)
class Tcgen05AuxTensorDescriptor:
    """One auxiliary tensor reachable from a tcgen05 matmul anchor.

    A matmul anchor's epilogue chain (as classified by
    :func:`analyze_tcgen05_unary_epilogue_chain`) can fuse multiple
    aux loads — e.g. ``(acc + residual) * bias`` produces two
    descriptors per accepted store. Each descriptor identifies one
    aux operand by:

    - ``load_node``: the FX node for the ``helion.language.load``
      call that reads the aux tensor inside the chain. Same node
      :class:`_AuxiliaryTensorLoadExpr` already carries; preserved here
      verbatim so the productive-body splice can recover the
      per-thread index expression.
    - ``host_tensor_fx_node``: the FX node for the aux tensor itself
      (``load_node.args[0]``). The host wrapper looks this up to
      build a TMA atom keyed on the runtime tensor's stride layout.
    - ``host_tensor_val``: the ``torch.Tensor`` ``meta['val']`` on
      the host tensor's FX node — the concrete shape / dtype / device
      the producer-body codegen needs at MMA-codegen time (the TMA
      atom and SMEM ring are sized from these).
    - ``broadcast_axis``: ``None`` for the exact-shape rank-2 form
      (``residual[tile_m, tile_n]``); ``1`` for the trailing-axis
      rowvec broadcast form (``bias[tile_n]``). Matches the field on
      :class:`_AuxiliaryTensorLoadExpr` so the productive body uses the
      same axis convention as the existing per-thread splice.
    - ``store_value_node``: the FX node of the store value whose
      chain produced this descriptor. One matmul may be consumed by
      several stores (a kernel that writes the same fused result to
      multiple tensors), so the descriptor is keyed both by the aux
      operand and by which store-chain it appears in. The
      productive-body codegen can use this to pair the aux SMEM
      ring with the right store-splice consumer if a future kernel
      shape produces fan-out.

    The descriptor is intentionally minimal — just the fields the
    productive body needs. Per-aux-step splice locals (var names,
    TMEM partition state, etc.) are still owned by the store-codegen
    splice (``store_epilogue._codegen_cute_store_tcgen05_tile``); the
    descriptor only carries the *identity* of the aux tensor so the
    producer-side TMA atom / SMEM ring can be allocated at MMA
    codegen time. Cross-graph FX node identity (the same load node
    visible from both the matmul-codegen pre-pass and the later
    store-codegen splice) is the link between the two sides.
    """

    load_node: torch.fx.Node
    host_tensor_fx_node: torch.fx.Node
    host_tensor_val: torch.Tensor
    broadcast_axis: int | None
    store_value_node: torch.fx.Node
    allow_rank2_bool_epi_tma: bool = True
    # How many stores write that value. Each has an epilogue loop of its own.
    store_count: int = 1

    @property
    def stages_through_smem_ring(self) -> bool:
        """``stages_through_smem_ring`` of this operand."""
        return stages_through_smem_ring(self.broadcast_axis, self.host_tensor_val)

    @property
    def stages_through_epi_tma_ring(self) -> bool:
        """``stages_through_epi_tma_ring`` of this operand."""
        return stages_through_epi_tma_ring(
            self.broadcast_axis,
            self.host_tensor_val,
            allow_rank2_bool=self.allow_rank2_bool_epi_tma,
        )


def _output_global_shape_from_store(
    store_node: torch.fx.Node,
) -> tuple[object, ...] | None:
    """Return the store's output-tensor full shape, or ``None`` when
    it is not recoverable from the FX graph.

    Reads ``args[0].meta['val']`` (the destination tensor's
    ``torch.Tensor`` val) and returns its ``shape`` as a tuple.
    Used to thread per-store global shape into the chain analyzer
    so the rowvec-broadcast classifier can reject auxes whose
    extent matches the tile but not the global axis.
    """
    tensor_val = _output_tensor_from_store_node(store_node)
    return tuple(tensor_val.shape) if tensor_val is not None else None


def unwrap_terminal_transpose_2d(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, bool]:
    """If ``node`` is a 2-D transpose (``aten.permute([1, 0])`` or 2-D
    ``aten.t``), return ``(inner, True)``; otherwise ``(node, False)``."""
    if node.op != "call_function":
        return node, False
    if (
        node.target is torch.ops.aten.permute.default
        and len(node.args) == 2
        and isinstance(node.args[0], torch.fx.Node)
        and isinstance(node.args[1], (list, tuple))
        and list(node.args[1]) == [1, 0]
    ):
        return node.args[0], True
    if (
        node.target is torch.ops.aten.t.default
        and len(node.args) == 1
        and isinstance(node.args[0], torch.fx.Node)
        and isinstance(node.args[0].meta.get("val"), torch.Tensor)
        and node.args[0].meta["val"].ndim == 2
    ):
        return node.args[0], True
    return node, False


def _colvec_row_reduce_stores_valid(
    graphs: Sequence[GraphInfo],
    mma_node: torch.fx.Node,
    analyzed_stores: Sequence[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain]],
) -> bool:
    """Verify every ``colvec_row_reduce`` leaf in ``analyzed_stores`` is
    read-only, exclusively consumed by the fused store chains, and positioned
    after the matmul K-loop in its owning root graph.

    Requiring post-loop position ensures ``_emit_mma_pipeline`` can suppress
    the load and reduction nodes at the exact moment the owning matmul commits
    to tcgen05 (never prematurely before a quiet decline).
    """
    rr_leaves = [
        leaf
        for _sn, chain in analyzed_stores
        for leaf in chain.auxiliary_tensor_loads
        if leaf.colvec_row_reduce_node is not None
    ]
    if not rr_leaves:
        return True

    mma_graph_id = next(
        (gi.graph_id for gi in graphs if gi.graph is mma_node.graph), None
    )
    if mma_graph_id is None:
        return False

    env = CompileEnvironment.current()
    store_nodes = {sn for sn, _ in analyzed_stores}
    # Collect every node on a backwards path from the fused store nodes inside
    # the store graph(s); any user of a colvec_row_reduce node outside this set
    # (or an output node) escapes the fused epilogue.
    chain_ancestors: set[torch.fx.Node] = set()
    work = list(store_nodes)
    while work:
        cur = work.pop()
        if cur in chain_ancestors:
            continue
        chain_ancestors.add(cur)
        for inp in cur.all_input_nodes:
            if inp.graph is cur.graph and inp not in chain_ancestors:
                work.append(inp)

    pos_by_graph: dict[torch.fx.Graph, tuple[int, dict[torch.fx.Node, int]]] = {}
    for leaf in rr_leaves:
        rr_node = leaf.colvec_row_reduce_node
        assert rr_node is not None
        rr_graph = rr_node.graph
        if rr_graph not in pos_by_graph:
            g_nodes = list(rr_graph.nodes)
            loop_pos = next(
                (
                    idx
                    for idx, gn in enumerate(g_nodes)
                    if gn.op == "call_function"
                    and _tracing_ops.is_for_loop_target(gn.target)
                    and gn.args
                    and gn.args[0] == mma_graph_id
                ),
                -1,
            )
            pos_by_graph[rr_graph] = (
                loop_pos,
                {gn: idx for idx, gn in enumerate(g_nodes)},
            )
        loop_pos, node_pos = pos_by_graph[rr_graph]
        if (
            loop_pos < 0
            or leaf.load_node.graph is not rr_graph
            or node_pos.get(leaf.load_node, -1) <= loop_pos
            or node_pos.get(rr_node, -1) <= loop_pos
        ):
            return False
        if not host_load_is_readonly(leaf.load_node, env, graphs, allow_unbound=True):
            return False
        seen: set[torch.fx.Node] = set()
        stack = list(rr_node.users)
        if not stack:
            return False
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            if u in store_nodes:
                continue
            if u not in chain_ancestors or u.op == "output":
                return False
            if not u.users:
                return False
            stack.extend(u.users)
        cur_arg: object = rr_node.args[0] if rr_node.args else None
        allowed_chain = {rr_node}
        while (
            isinstance(cur_arg, torch.fx.Node)
            and cur_arg is not leaf.load_node
            and cur_arg.graph is rr_node.graph
            and len(cur_arg.users) == 1
        ):
            allowed_chain.add(cur_arg)
            cur_arg = cur_arg.args[0] if cur_arg.args else None
        if cur_arg is not leaf.load_node or not all(
            u in allowed_chain for u in leaf.load_node.users
        ):
            return False
    return True


def analyze_tcgen05_matmul_store_chains(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: torch.fx.Node,
    *,
    adopt_aux_only: bool = True,
    prove_aux_only_reorder: bool = True,
) -> tuple[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain], ...] | None:
    """Analyze every store of ``matmul_fx_node``'s epilogue: each store that
    transitively consumes it, then (``adopt_aux_only``) the stores of
    epilogue inputs alone that the epilogue adopts
    (``tcgen05_aux_only_epilogue_stores``), whose chains do not read the
    accumulator (``Tcgen05UnaryEpilogueChain.reads_accumulator``). Their
    alias proof reads the host function's arguments, so with adoption on this
    runs inside the host function; without ``prove_aux_only_reorder`` the
    stores that structurally qualify join ahead of that proof, which the
    structural facts recorded outside it use to price their C rings.

    Returns ``None`` when there is no consuming store, when any reachable
    store is outside the tcgen05 epilogue whitelist or when a store may
    overwrite what another one has yet to load (``overwritten_inputs``). Each
    successful entry pairs the store node with the same chain representation
    used by store codegen.
    Only the tcgen05 store epilogue lowers an adopted store; the other
    lowerings decline it, and a family priced for one output sees a second.
    """
    from .tcgen05.side_k_reduction import matched_side_k_reduction_post_terminals

    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    target_fx_nodes = {matmul_fx_node}
    allowed_device_colvecs = matched_side_k_reduction_post_terminals(
        graphs, matmul_fx_node
    )
    # Row-reduction and row-scatter sinks store no tile.
    sink_stores = {
        sink.store for sink in tcgen05_row_reduction_sinks(graphs, matmul_fx_node)
    } | {sink.store for sink in tcgen05_row_scatter_sinks(graphs, matmul_fx_node)}
    analyzed_stores: list[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain]] = []
    for graph_info in graphs:
        for store_node, store_value in _store_value_pairs_from_graph(graph_info.graph):
            if store_node in sink_stores:
                continue
            if matmul_fx_node not in reach_matmul_anchors(
                store_value,
                target_fx_nodes=target_fx_nodes,
                inner_outputs_by_graph_id=inner_outputs,
            ):
                continue
            unwrapped_store_value, is_store_transposed = unwrap_terminal_transpose_2d(
                store_value
            )
            analyzed = analyze_tcgen05_unary_epilogue_chain(
                None,
                unwrapped_store_value,
                output_global_shape=_output_global_shape_from_store(store_node),
                store_index_nodes=store_tile_index_nodes(store_node),
                target_fx_nodes=target_fx_nodes,
                inner_outputs_by_graph_id=inner_outputs,
                allowed_device_colvec_nodes=allowed_device_colvecs,
            )
            if analyzed is None:
                return None
            chain, anchor = analyzed
            if anchor is not matmul_fx_node:
                return None
            if is_store_transposed:
                if chain.auxiliary_tensor_loads:
                    return None
                chain = dataclasses.replace(chain, store_transposed=True)
            analyzed_stores.append((store_node, chain))
    if not analyzed_stores:
        return None
    result: tuple[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain], ...] = (
        tuple(analyzed_stores)
        if not adopt_aux_only
        else (
            *analyzed_stores,
            *tcgen05_aux_only_epilogue_stores(
                graphs,
                matmul_fx_node,
                [store for store, _chain in analyzed_stores],
                prove_reorder=prove_aux_only_reorder,
            ),
        )
    )
    if one_tcgen05_store_loop(
        result, graphs
    ) is None or not _colvec_row_reduce_stores_valid(graphs, matmul_fx_node, result):
        return None
    return result


def one_tcgen05_store_loop(
    stores: Sequence[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain]],
    graphs: Sequence[GraphInfo],
) -> bool | None:
    """Whether all of the epilogue's stores need one loop, None if they cannot have
    it (``overwritten_inputs.one_store_loop``)."""
    loop = one_store_loop(
        [(store, _loads_of_chain(chain)) for store, chain in stores], graphs
    )
    # The loop takes the place of its last store. A sum of the accumulator between
    # two of them would read it before the loop has waited for it.
    if loop and writes_between([store for store, _ in stores], graphs):
        return None
    return loop


def _loads_of_chain(chain: Tcgen05UnaryEpilogueChain) -> tuple[torch.fx.Node, ...]:
    """The host loads that the epilogue reads again for ``chain``."""
    return (
        *(leaf.load_node for leaf in chain.auxiliary_tensor_loads),
        *(
            scalar.source
            for scalar in chain.runtime_scalars
            if isinstance(scalar.source, torch.fx.Node)
        ),
    )


def tcgen05_aux_only_epilogue_stores(
    graphs: Sequence[GraphInfo],
    matmul_fx_node: torch.fx.Node,
    output_stores: Sequence[torch.fx.Node],
    *,
    prove_reorder: bool = True,
) -> tuple[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain], ...]:
    """The stores of epilogue inputs alone that join ``matmul_fx_node``'s
    epilogue, with their one-step chains, in graph order.

    ``output_stores`` are the stores that consume the accumulator. A
    collective matmul runs the rest of its tile body once per thread, so a
    store such as ``out1[tile] = in2[tile].to(torch.float32)`` next to them
    reads a placeholder (``cutlass.BFloat16(0)``) instead of ``in2``
    (``memory_ops._cute_load_has_placeholder_value``) and is refused; the
    epilogue stores it instead, walking the output tile's subtiles with its
    own C ring and reading ``in2`` through the accumulator's partition. A
    store joins when it is a plain store in the accumulator stores' graph
    (their execution scope) of the same exact output tile, it and its loads
    come after the loop that produces the accumulator (one ahead of it
    lowers before the matmul registers its epilogue and reads a
    placeholder), its value reaches no matmul and is an auxiliary expression
    of exact-shape loads (``analyze_tcgen05_aux_only_store_chain``), and no
    other matmul stores in that graph (the store would have no unique
    epilogue).

    The epilogue's reads and writes run as asynchronous TMA stores and
    per-subtile loads. Only a store of the epilogue may overwrite what the store
    loads, its device scalars included, and only after that
    (``register_loads.host_load_is_readonly``,
    ``overwritten_inputs.one_store_loop``), and nothing else may write a
    storage that may alias its destination
    (``register_loads.host_storage_is_exclusive``): adopting
    ``copy_out[tile] = acc_out[tile]`` after ``acc_out[tile] = acc`` reads
    ``acc_out`` while its TMA stores are in flight, and a persistent 128x128
    tile with four C stages hangs on it. The loops that run first may read the
    destination. In

        old = h[tile]
        out[tile] = acc + old
        h[tile] = old * 0.5

    the loop of ``out`` is done with ``h`` before the next one stores it.
    Inline assembly that could hide a store
    (``register_loads.has_opaque_inline_asm``) defeats these proofs.
    ``prove_reorder=False`` skips them (see
    ``analyze_tcgen05_matmul_store_chains``).
    """
    if not output_stores:
        return ()
    graph = output_stores[0].graph
    if not any(
        node.target is memory_ops.store and node not in output_stores
        for node in graph.nodes
    ):
        return ()
    # The output tile's index nodes, which every accumulator store shares.
    tiles = {store_tile_index_nodes(store) for store in output_stores}
    if any(store.graph is not graph for store in output_stores) or len(tiles) != 1:
        return ()
    (tile,) = tiles
    if tile is None:
        return ()
    inner_outputs = build_inner_outputs_index_from_graphs(graphs)
    mma_nodes = _tcgen05_aux_detector_mma_nodes(graphs)
    order = {node: index for index, node in enumerate(graph.nodes)}
    accumulator_ready = _accumulator_ready_position(
        graph, matmul_fx_node, inner_outputs, order
    )
    if accumulator_ready is None:
        return ()
    candidates: list[tuple[torch.fx.Node, Tcgen05UnaryEpilogueChain]] = []
    for store_node, store_value in _store_value_pairs_from_graph(graph):
        if store_node in output_stores:
            continue
        if reached := reach_matmul_anchors(
            store_value,
            target_fx_nodes=mma_nodes,
            inner_outputs_by_graph_id=inner_outputs,
        ):
            if reached - {matmul_fx_node}:
                return ()  # another matmul's epilogue shares the graph
            continue
        if (
            order[store_node] < accumulator_ready
            or store_tile_index_nodes(store_node) != tile
        ):
            continue
        chain = analyze_tcgen05_aux_only_store_chain(store_node)
        if chain is not None and all(
            leaf.load_node.graph is graph and order[leaf.load_node] > accumulator_ready
            for leaf in chain.auxiliary_tensor_loads
        ):
            candidates.append((store_node, chain))
    if not candidates or not prove_reorder:
        return tuple(candidates)
    if has_opaque_inline_asm(graphs):
        return ()
    env = CompileEnvironment.current()
    # The matmul's operand loads read their tiles in other CTAs' main loops
    # whatever the epilogue does: a destination aliasing an operand is a race
    # in the source program already, not one the epilogue's order creates.
    operand_loads = _matmul_operand_loads(matmul_fx_node)
    stores = [*output_stores, *(store_node for store_node, _chain in candidates)]
    adopted = []
    epilogue = [(store, loads_of(store.args[2])) for store in output_stores]
    for store_node, chain in candidates:
        loads = _loads_of_chain(chain)
        earlier = {store for store in stores if order[store] <= order[store_node]}
        old_values = {
            node
            for node in graph.nodes
            if node.target is memory_ops.load and _feeds_only(node, earlier)
        }
        destination = _output_tensor_from_store_node(store_node)
        if (
            destination is not None
            and all(
                host_load_is_readonly(
                    load, env, graphs, exempt=stores, allow_unbound=True
                )
                for load in loads
            )
            and one_store_loop([*epilogue, (store_node, loads)], graphs) is not None
            and host_storage_is_exclusive(
                destination,
                {store_node, *operand_loads, *old_values},
                env,
                graphs,
                allow_unbound=True,
            )
        ):
            adopted.append((store_node, chain))
            epilogue.append((store_node, loads))
    return tuple(adopted)


def _feeds_only(load: torch.fx.Node, stores: Collection[torch.fx.Node]) -> bool:
    """Whether ``load`` reaches ``stores`` through pointwise operations and
    nothing else, so that only their epilogue loops read it."""
    pending = list(load.users)
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen or node in stores:
            continue
        seen.add(node)
        if not isinstance(node.meta.get("lowering"), PointwiseLowering):
            return False
        pending.extend(node.users)
    return True


def _accumulator_ready_position(
    graph: torch.fx.Graph,
    matmul_fx_node: torch.fx.Node,
    inner_outputs: dict[int, tuple[torch.fx.Node | None, ...]],
    order: dict[torch.fx.Node, int],
) -> int | None:
    """Where ``matmul_fx_node``'s accumulator becomes available in ``graph``:
    the matmul itself, or the first result of the loop around it."""
    if matmul_fx_node.graph is graph:
        return order[matmul_fx_node]
    return min(
        (
            order[node]
            for node in graph.nodes
            if node.op == "call_function"
            and node.target is operator.getitem
            and isinstance(base := node.args[0], torch.fx.Node)
            and _tracing_ops.is_for_loop_target(base.target)
            and matmul_fx_node
            in reach_matmul_anchors(
                node,
                target_fx_nodes={matmul_fx_node},
                inner_outputs_by_graph_id=inner_outputs,
            )
        ),
        default=None,
    )


def _matmul_operand_loads(matmul_fx_node: torch.fx.Node) -> set[torch.fx.Node]:
    """The loads in ``matmul_fx_node``'s graph that feed its operands."""
    loads: set[torch.fx.Node] = set()
    seen: set[torch.fx.Node] = set()
    stack = list(matmul_fx_node.all_input_nodes)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target is memory_ops.load:
            loads.add(node)
        stack.extend(node.all_input_nodes)
    return loads


def _step_host_tensor(
    step: _AuxiliaryTensorLoadExpr,
) -> tuple[torch.fx.Node, torch.Tensor]:
    """Return ``(host_tensor_fx_node, host_tensor_val)`` for an aux step.

    Asserts rather than returning ``None``: the chain analyzer that
    produced ``step`` has already classified the load against the same
    FX shape we read here (rank-1 / rank-2 aux operand with a
    recoverable ``meta['val']``), so any mismatch is an internal
    invariant break — silent drops would mask it and surface as a
    confusing downstream codegen error.
    """
    load_node = step.load_node
    assert load_node.args, "_AuxiliaryTensorLoadExpr.load_node missing args"
    host_tensor_fx_node = load_node.args[0]
    assert isinstance(host_tensor_fx_node, torch.fx.Node), (
        "_AuxiliaryTensorLoadExpr.load_node.args[0] is not an FX node"
    )
    host_tensor_val = host_tensor_fx_node.meta.get("val")
    assert isinstance(host_tensor_val, torch.Tensor), (
        "_AuxiliaryTensorLoadExpr host-tensor FX node has no torch.Tensor meta"
    )
    return host_tensor_fx_node, host_tensor_val


def one_store_reads(descriptors: Collection[Tcgen05AuxTensorDescriptor]) -> bool:
    """Whether at most one epilogue loop reads these operands.

    A warp of its own can stage them in a ring. It fills the ring once per
    output tile, but every store has a loop that takes them out. For

        t = acc * c[tile_m, tile_n]
        out[tile_m, tile_n] = t
        c[tile_m, tile_n] = t

    the third loop waits forever:

        warp 7:     for subtile: copy c into the ring;  producer_commit()
        warps 0-3:  for subtile: consumer_wait();  store acc * c  -> out
                    for subtile: consumer_wait();  store acc * c  -> c

    Without the ring both loops load c from global memory.
    """
    return len({d.store_value_node for d in descriptors}) <= 1 and all(
        d.store_count == 1 for d in descriptors
    )


def _aux_descriptor_from_step(
    step: _AuxiliaryTensorLoadExpr, store_value_node: torch.fx.Node, store_count: int
) -> Tcgen05AuxTensorDescriptor:
    """Build a :class:`Tcgen05AuxTensorDescriptor` from one
    :class:`_AuxiliaryTensorLoadExpr` plus the store-value node whose
    chain produced it.
    """
    host_tensor_fx_node, host_tensor_val = _step_host_tensor(step)
    return Tcgen05AuxTensorDescriptor(
        load_node=step.load_node,
        host_tensor_fx_node=host_tensor_fx_node,
        host_tensor_val=host_tensor_val,
        broadcast_axis=step.broadcast_axis,
        store_value_node=store_value_node,
        store_count=store_count,
    )


def discover_tcgen05_aux_tensor_descriptors(
    cg: GenerateAST,
    matmul_fx_node: torch.fx.Node,
) -> tuple[Tcgen05AuxTensorDescriptor, ...]:
    """Forward walk from a tcgen05 matmul anchor to its downstream
    stores; return the auxiliary-tensor descriptors visible in those
    stores' epilogue chains.

    Implementation: enumerate every ``store`` call across the live
    codegen graphs as ``(store_node, value_node)`` pairs, dedup on
    the value node (so a value fed to multiple stores is analyzed
    once and contributes its descriptors once), run the existing
    chain analyzer on each unique value, keep the chains whose
    anchor is the matmul we were asked about, and extract a
    descriptor per accepted aux step.

    The walker is intentionally not a node-by-node forward DFS
    through ``node.users``. The analyzer is the source of truth for
    "what shapes are accepted as epilogue chains rooted at this
    matmul"; reimplementing its acceptance rules forward would
    duplicate the whitelist semantics and risk drift. Iterating
    candidate stores and running the analyzer per-value keeps the
    walker thin and correct: the only forward fact we need is the
    enumeration of stores, which is trivial across the live graphs.

    The matmul fx_node *must* be registered in
    ``DeviceFunction.cute_state.matmul_fx_nodes`` before the
    walker is called — the analyzer's carrier walker
    (:func:`walk_carrier_to_tcgen05_matmul`) reads that set to know
    where to stop. The MMA-codegen call site registers the fx_node
    first, then invokes this walker, then constructs the matmul
    plan with the descriptors.

    Returns an empty tuple when:

    - The kernel has no store invocations (unusual but possible —
      a kernel that returns its output via a path the walker does
      not see).
    - No store's chain reaches this matmul (pure matmul kernels and
      unary-only chains contribute zero descriptors).
    - The chain analyzer rejects every store's chain (loud-failure
      shapes like 3-D collapse aux, unsupported broadcast,
      reductions). The store-codegen splice will surface the same
      rejection at codegen time; the walker stays silent so an
      unrelated matmul in the same kernel still gets its
      descriptors.

    Multiple descriptors are returned in iteration order over the
    unique value nodes then iteration order within each chain's
    aux steps. The productive-body codegen consumes the tuple as
    an ordered list keyed by aux index (mirroring the existing
    ``_AuxStepRecord``-per-aux-step indexing in
    ``store_epilogue._codegen_cute_store_tcgen05_tile``).
    """
    if matmul_fx_node not in cg.device_function.cute_state.tcgen05.matmul_fx_nodes:
        return ()

    analyzed_stores = analyze_tcgen05_matmul_store_chains(
        cg.codegen_graphs, matmul_fx_node
    )
    if analyzed_stores is None:
        return ()

    sinks = tcgen05_row_reduction_sinks(cg.codegen_graphs, matmul_fx_node)
    rides = tcgen05_row_reduction_rides(
        sinks,
        [
            store_node
            for store_node, chain in analyzed_stores
            if chain.reads_accumulator
        ],
    )
    descriptors: list[Tcgen05AuxTensorDescriptor] = []
    store_counts = Counter(store_node.args[2] for store_node, _ in analyzed_stores)
    seen_values: set[torch.fx.Node] = set()
    for store_node, chain in analyzed_stores:
        store_value = store_node.args[2]
        assert isinstance(store_value, torch.fx.Node)
        # Dedup: a value fed to multiple stores must contribute its
        # descriptors once. Walking the same chain N times would
        # emit N copies and the productive-body SMEM ring (keyed
        # by descriptor position) would silently double-allocate.
        if store_value in seen_values:
            continue
        seen_values.add(store_value)
        rider_chains = tuple(
            sink.chain
            for sink in sinks
            if (ride := rides.get(sink.store)) is not None
            and ride.store is store_node
            and not ride.from_stored
        )
        canonical_leaves, _ = canonical_store_and_rider_aux_leaves(chain, rider_chains)
        for step in canonical_leaves:
            descriptors.append(
                _aux_descriptor_from_step(step, store_value, store_counts[store_value])
            )
    if not allow_rank2_bool_epi_tma_for_operands(
        (d.broadcast_axis, d.host_tensor_val) for d in descriptors
    ):
        descriptors = [
            dataclasses.replace(d, allow_rank2_bool_epi_tma=False) for d in descriptors
        ]
    return tuple(descriptors)


def batched_rowvec_stride_aligned(tensor: torch.Tensor) -> bool:
    """Whether a rowvec auxiliary tensor's trailing N axis is contiguous and
    any leading batch stride (rank > 1) is statically 16-byte aligned so native
    CuTe slicing preserves vectorized copy alignment during SMEM staging.

    The uniform 16-byte threshold satisfies the 128-bit per-warp copy width
    as well as narrower shared-stage copies, keeping the SMEM model, matmul
    plan, and store lowering in exact agreement without depending on ``bn``."""
    if tensor.ndim <= 1:
        return True
    return (
        tensor.stride(-1) == 1
        and isinstance(tensor.stride(0), int)
        and (tensor.stride(0) * tensor.dtype.itemsize) % 16 == 0
    )


def tcgen05_promoted_rowvec_epilogue(
    cg: GenerateAST,
    matmul_fx_node: torch.fx.Node,
    *,
    epi_warp_count: int,
    bn: int,
    output_column_major: bool,
    partial_output_tma_store: bool,
) -> bool:
    """Whether every store of this matmul is a 16-bit row-vector epilogue whose
    rows the store lowering stages as FP32 (``memory_ops``
    ``rowvec_stage_promotes_to_f32``, i.e. the shared
    :func:`aux_leaf_takes_promoted_f32_stage`): one store value, one or more
    N-broadcast 16-bit aux leaves always read as FP32 by the chain, each wide
    enough for the cooperative stage copy, on a full-tile TMA-store epilogue
    into a row-major output.

    The matmul plan uses this to pick the epilogue subtile ahead of the store
    lowering, so the plan, the store body and the wrapper-side TMA store box
    agree, and so the (128, 32) subtile is only chosen when the stage is taken.
    """
    if output_column_major or partial_output_tma_store:
        return False
    if matmul_fx_node not in cg.device_function.cute_state.tcgen05.matmul_fx_nodes:
        return False
    analyzed_stores = analyze_tcgen05_matmul_store_chains(
        cg.codegen_graphs, matmul_fx_node
    )
    if not analyzed_stores:
        return False
    store_values = {store_node.args[2] for store_node, _chain in analyzed_stores}
    if len(store_values) != 1:
        return False
    _store_node, chain = analyzed_stores[0]
    leaves = chain.auxiliary_tensor_loads
    if not leaves:
        return False
    for leaf in leaves:
        host_tensor = leaf.load_node.args[0]
        assert isinstance(host_tensor, torch.fx.Node)
        host_val = host_tensor.meta.get("val")
        if not isinstance(host_val, torch.Tensor):
            return False
        if not batched_rowvec_stride_aligned(host_val):
            return False
        extent = host_val.shape[-1] if leaf.broadcast_axis == 1 else None
        if not aux_leaf_takes_promoted_f32_stage(
            chain,
            leaf,
            aux_dtype_bits=host_val.dtype.itemsize * 8,
            epi_warp_count=epi_warp_count,
            bn=bn,
            aux_extent=extent if isinstance(extent, int) else None,
        ):
            return False
    return True


def host_function_has_tcgen05_aux_kernel_pattern(
    host_function: HostFunction,
) -> bool:
    """Pre-codegen detector for kernels whose tcgen05 matmul is followed
    by an aux-fused store
    (``out[tile] = (acc + residual[tile]).to(...)`` and the
    bias / rowvec variants — see :class:`_AuxiliaryTensorLoadExpr`
    for the accepted forms).

    This runs after the FX graphs are built but before an autotune sample has
    registered its MMA nodes in ``DeviceFunction.cute_state``. Use the MMA
    anchors already present in the host graphs and the same store-chain
    analyzer as codegen so only loads in an accepted per-subtile epilogue widen
    the search surface. Unrelated loads used for scheduler metadata, indirect
    indices, or masks must not expose aux-only knobs such as
    ``tcgen05_aux_load_placement``.

    Caught patterns include:

    - exact-shape residual: ``out[tile] = (acc + residual[tile]).to(...)``
    - rowvec broadcast: ``out[tile] = (acc + bias[tile_n]).to(...)``
    - chained: ``(acc + residual)*bias``, ``relu(acc + residual)``, etc.
    - any of the above using ``hl.dot(...)`` instead of
      ``torch.addmm`` / ``torch.matmul``.
    """
    device_ir = host_function.device_ir
    graphs = device_ir.graphs
    if not graphs:
        return False

    mma_nodes = _tcgen05_aux_detector_mma_nodes(graphs)
    if not mma_nodes:
        return False
    for mma_node in mma_nodes:
        # A store of epilogue inputs alone the epilogue may adopt reads its
        # operand through the same guarded per-subtile loads (ahead of the
        # alias proof the structural facts cannot run).
        analyzed_stores = analyze_tcgen05_matmul_store_chains(
            graphs, mma_node, prove_aux_only_reorder=False
        )
        if analyzed_stores is not None and any(
            chain.auxiliary_tensor_loads for _, chain in analyzed_stores
        ):
            return True
    return False


def host_function_tcgen05_exact_shape_aux_tensors(
    host_function: HostFunction,
) -> tuple[torch.Tensor, ...]:
    """The auxiliary host tensors the staged aux modes bulk-load.

    The operands ``stages_through_epi_tma_ring`` admits (a non-broadcast
    rank-2 or rank-3 leaf of a tcgen05 store chain, plus a row-aligned rank-2
    boolean mask when every exact-shape operand of that matmul is a rank-2 boolean mask), each host tensor once; the bind-time aux TMA
    proof
    (``cute_mma.host_function_exact_aux_tma_proof_status``) runs over them.
    """
    return tcgen05_exact_shape_aux_tensors(host_function.device_ir.graphs)


def tcgen05_exact_shape_aux_tensors(
    graphs: Sequence[GraphInfo],
) -> tuple[torch.Tensor, ...]:
    """``host_function_tcgen05_exact_shape_aux_tensors`` over the device
    graphs, for the trace's own passes (the host function does not hold its
    device IR yet)."""
    tensors: dict[int, torch.Tensor] = {}
    for mma_node in _tcgen05_aux_detector_mma_nodes(graphs):
        # The stores of epilogue inputs alone the epilogue may adopt included
        # (ahead of their alias proof): a superset of the operands the codegen
        # descriptors (``discover_tcgen05_aux_tensor_descriptors``) stage.
        analyzed_stores = analyze_tcgen05_matmul_store_chains(
            graphs, mma_node, prove_aux_only_reorder=False
        )
        if analyzed_stores is None:
            continue
        sinks = tcgen05_row_reduction_sinks(graphs, mma_node)
        rides = tcgen05_row_reduction_rides(
            sinks,
            [
                store_node
                for store_node, chain in analyzed_stores
                if chain.reads_accumulator
            ],
        )
        matmul_store_leaves = _matmul_canonical_store_aux_leaves(
            analyzed_stores, sinks, rides
        )
        allow_r2_bool = allow_rank2_bool_epi_tma_for_operands(
            (leaf.broadcast_axis, _step_host_tensor(leaf)[1])
            for leaves in matmul_store_leaves
            for leaf in leaves
        )
        for canonical_leaves in matmul_store_leaves:
            for leaf in canonical_leaves:
                host_tensor = _step_host_tensor(leaf)[1]
                if stages_through_epi_tma_ring(
                    leaf.broadcast_axis,
                    host_tensor,
                    allow_rank2_bool=allow_r2_bool,
                ):
                    tensors.setdefault(id(host_tensor), host_tensor)
    return tuple(tensors.values())


def host_function_has_tcgen05_col_reduction_sink(
    host_function: HostFunction,
) -> bool:
    """Whether any tcgen05 matmul in ``host_function`` carries a column- or
    2-D tile-reduction sink (``axis in (0, 2)``) requiring the 128-row-per-CTA
    column/tile exchange buffer."""
    graphs = host_function.device_ir.graphs
    return any(
        sink_uses_col_exchange(sink)
        for mma_node in _tcgen05_aux_detector_mma_nodes(graphs)
        for sink in tcgen05_row_reduction_sinks(graphs, mma_node)
    )


def host_function_tcgen05_col_reduction_sink_count(
    host_function: HostFunction,
) -> int:
    """Maximum number of ``axis == 0`` column-reduction sinks on any tcgen05
    matmul in ``host_function`` (used to size the per-tile batched exchange
    buffer in SMEM)."""
    graphs = host_function.device_ir.graphs
    return max(
        (
            sum(
                1
                for sink in tcgen05_row_reduction_sinks(graphs, mma_node)
                if sink.axis == 0
            )
            for mma_node in _tcgen05_aux_detector_mma_nodes(graphs)
        ),
        default=0,
    )


def host_function_tcgen05_rowvec_aux_facts(
    host_function: HostFunction,
) -> Tcgen05RowvecAuxFacts | None:
    """Row-vector aux rows of the kernel's tcgen05 epilogue chains.

    Pre-codegen companion of :func:`host_function_has_tcgen05_aux_kernel_pattern`
    for the autotune seeds: the N-broadcast rows the analyzed stores load, their
    element sizes and whether the store lowering stages them promoted to FP32
    (:func:`aux_leaf_promoted_by_f32_root`), plus the widest stored output's
    element size, which sizes every store's epilogue subtile
    (``cute_mma._tcgen05_epilogue_tile_dtype``) and so prices each C ring.
    Rows are counted per store, as the store lowering allocates them.
    ``None`` when no store chain was analyzed, or when two matmuls' widest
    outputs differ (their plans size their subtiles apart).
    """
    graphs = host_function.device_ir.graphs
    if not graphs:
        return None
    output_itemsize: int | None = None
    rows: list[Tcgen05RowvecAuxRow] = []
    hoisted_remaining_rows: list[Tcgen05RowvecAuxRow] = []
    output_count = 0
    hoisted_rowvec_expr_count = 0
    # (the most transcendental ops a store's subtile loop computes: a
    # chain's count without the ones its hoisted row vectors hold)
    loop_transcendental_ops = 0
    exact_aux_itemsizes: tuple[int, ...] = ()
    ring_aux_itemsizes: tuple[int, ...] = ()
    min_aux_operand_count: int | None = None
    any_output_col_major = False
    producer_ring_aux_itemsizes: tuple[int, ...] = ()
    transcendental_ops = 0
    chain_rolls_subtile_loop = False
    for mma_node in _tcgen05_aux_detector_mma_nodes(graphs):
        # Every store that owns a C ring, the stores of epilogue inputs alone
        # the epilogue may adopt included: the structural facts run without the
        # host function their alias proof reads, and pricing every candidate's
        # ring only overestimates.
        analyzed_stores = analyze_tcgen05_matmul_store_chains(
            graphs, mma_node, prove_aux_only_reorder=False
        )
        if analyzed_stores is None:
            continue
        sinks = tcgen05_row_reduction_sinks(graphs, mma_node)
        rides = tcgen05_row_reduction_rides(
            sinks,
            [
                store_node
                for store_node, chain in analyzed_stores
                if chain.reads_accumulator
            ],
        )
        output_count = max(output_count, len(analyzed_stores))
        matmul_itemsize = 0
        store_counts = Counter(store_node.args[2] for store_node, _ in analyzed_stores)
        seen_store_values: set[torch.fx.Node] = set()
        matmul_aux_operand_count = 0
        matmul_store_leaves = _matmul_canonical_store_aux_leaves(
            analyzed_stores, sinks, rides
        )
        allow_r2_bool = allow_rank2_bool_epi_tma_for_operands(
            (leaf.broadcast_axis, _step_host_tensor(leaf)[1])
            for leaves in matmul_store_leaves
            for leaf in leaves
        )
        for (store_node, chain), store_aux_leaves in zip(
            analyzed_stores, matmul_store_leaves, strict=True
        ):
            store_value = store_node.args[2]
            if (
                isinstance(store_value, torch.fx.Node)
                and store_value not in seen_store_values
            ):
                seen_store_values.add(store_value)
                matmul_aux_operand_count += len(chain.auxiliary_tensor_loads)
            output = _output_tensor_from_store_node(store_node)
            if output is None:
                return None
            matmul_itemsize = max(matmul_itemsize, output.dtype.itemsize)
            transcendental_ops = max(transcendental_ops, chain.transcendental_op_count)
            chain_rolls_subtile_loop = (
                chain_rolls_subtile_loop
                or epilogue_chain_prefers_rolled_subtile_loop(chain)
            )

            store_chain_leaf_set = frozenset(chain.auxiliary_tensor_loads)
            store_itemsizes = tuple(
                _step_host_tensor(leaf)[1].dtype.itemsize
                for leaf in store_aux_leaves
                if leaf.broadcast_axis is None
                and _step_host_tensor(leaf)[1].ndim in (2, 3)
            )
            if sum(store_itemsizes) > sum(exact_aux_itemsizes):
                exact_aux_itemsizes = store_itemsizes
            store_ring_itemsizes = tuple(
                host.dtype.itemsize
                for leaf in store_aux_leaves
                for host in (_step_host_tensor(leaf)[1],)
                if stages_through_epi_tma_ring(
                    leaf.broadcast_axis,
                    host,
                    allow_rank2_bool=allow_r2_bool,
                )
            )
            if sum(store_ring_itemsizes) > sum(ring_aux_itemsizes):
                ring_aux_itemsizes = store_ring_itemsizes
            store_producer_ring_itemsizes = tuple(
                host.dtype.itemsize
                for leaf in store_aux_leaves
                for host in (_step_host_tensor(leaf)[1],)
                # Codegen stages nothing if two stores write one value
                # (``one_store_reads``).
                if store_counts[store_value] == 1
                and stages_through_smem_ring(leaf.broadcast_axis, host)
            )
            if sum(store_producer_ring_itemsizes) > sum(producer_ring_aux_itemsizes):
                producer_ring_aux_itemsizes = store_producer_ring_itemsizes
            output_is_col_major = (
                output.ndim >= 2
                and type(output.stride(-2)) is int
                and type(output.stride(-1)) is int
                and output.stride(-2) == 1
                and output.stride(-1) != 1
            )
            any_output_col_major = any_output_col_major or output_is_col_major
            hoist_eligible = len(analyzed_stores) == 1 and not output_is_col_major
            hoisted_exprs = hoistable_rowvec_subexprs(chain) if hoist_eligible else ()
            hoisted_exclusive = (
                hoistable_rowvec_exclusive_leaves(chain, hoisted=hoisted_exprs)
                if hoist_eligible
                else frozenset()
            )
            hoisted_rowvec_expr_count += len(hoisted_exprs)
            loop_transcendental_ops = max(
                loop_transcendental_ops,
                chain.transcendental_op_count
                - hoisted_transcendental_op_count(chain, hoisted_exprs),
            )
            for leaf in store_aux_leaves:
                if leaf.broadcast_axis != 1:
                    continue
                host_tensor = leaf.load_node.args[0]
                assert isinstance(host_tensor, torch.fx.Node)
                host_val = host_tensor.meta.get("val")
                if not isinstance(host_val, torch.Tensor):
                    return None
                row = (
                    tcgen05_rowvec_aux_row(chain, leaf, host_val.dtype.itemsize)
                    if leaf in store_chain_leaf_set
                    else Tcgen05RowvecAuxRow(
                        itemsize=host_val.dtype.itemsize, promoted=False
                    )
                )
                if not batched_rowvec_stride_aligned(host_val):
                    row = Tcgen05RowvecAuxRow(
                        itemsize=row.itemsize, promoted=False, stageable=False
                    )
                rows.append(row)
                if leaf not in hoisted_exclusive:
                    hoisted_remaining_rows.append(row)
        if output_itemsize not in (None, matmul_itemsize):
            return None
        output_itemsize = matmul_itemsize
        min_aux_operand_count = (
            matmul_aux_operand_count
            if min_aux_operand_count is None
            else min(min_aux_operand_count, matmul_aux_operand_count)
        )
    if output_itemsize is None:
        return None
    return Tcgen05RowvecAuxFacts(
        output_itemsize=output_itemsize,
        rows=tuple(rows),
        output_count=max(output_count, 1),
        exact_aux_itemsizes=exact_aux_itemsizes,
        ring_aux_itemsizes=ring_aux_itemsizes,
        hoisted_rowvec_expr_count=hoisted_rowvec_expr_count,
        hoisted_rowvec_remaining_rows=tuple(hoisted_remaining_rows),
        multi_aux_operands=(min_aux_operand_count or 0) >= 2,
        output_column_major=any_output_col_major,
        producer_ring_aux_itemsizes=producer_ring_aux_itemsizes,
        transcendental_ops=transcendental_ops,
        hoisted_transcendental_ops=transcendental_ops - loop_transcendental_ops,
        chain_rolls_subtile_loop=chain_rolls_subtile_loop,
    )


def host_function_has_tcgen05_non_broadcast_aux_load(
    host_function: HostFunction,
) -> bool:
    """Whether any analyzed tcgen05 matmul store chain (adopted aux-only
    stores included) loads a non-broadcast auxiliary tensor
    (``broadcast_axis is None``), matching ``cute_mma._fallback_cluster_refusal``."""
    graphs = host_function.device_ir.graphs
    if not graphs:
        return False
    for mma_node in _tcgen05_aux_detector_mma_nodes(graphs):
        analyzed_stores = analyze_tcgen05_matmul_store_chains(
            graphs, mma_node, prove_aux_only_reorder=False
        )
        if analyzed_stores is None:
            continue
        for _store_node, chain in analyzed_stores:
            if any(
                leaf.broadcast_axis is None for leaf in chain.auxiliary_tensor_loads
            ):
                return True
    return False


def host_function_tcgen05_aux_loads_on_every_store(
    host_function: HostFunction,
) -> bool:
    """Whether every analyzed tcgen05 store chain carries an auxiliary load.

    ``tcgen05_aux_load_placement="pre_acc_wait"`` places *per-subtile*
    auxiliary loads; the store lowering refuses the placement at a store whose
    epilogue chain has none (``memory_ops``: "no per-subtile auxiliary loads
    to place") unless the shared fanout epilogue merges that chain with one
    that has. :func:`host_function_has_tcgen05_aux_kernel_pattern` is True as
    soon as *some* store loads an auxiliary operand (two fresh outputs of one
    accumulator where only the second reads a residual), which is the surface
    for the aux-fused knobs but not a proof that the placement renders. This
    is that proof for the plain (non-fanout) epilogue: every store that
    consumes a detected matmul loads an auxiliary operand. False without an
    analyzed matmul store.
    """
    graphs = host_function.device_ir.graphs
    if not graphs:
        return False
    found = False
    for mma_node in _tcgen05_aux_detector_mma_nodes(graphs):
        # An adopted store of epilogue inputs always loads one.
        analyzed_stores = analyze_tcgen05_matmul_store_chains(
            graphs, mma_node, adopt_aux_only=False
        )
        if analyzed_stores is None:
            continue
        found = True
        if not all(chain.auxiliary_tensor_loads for _, chain in analyzed_stores):
            return False
    return found


def host_function_has_tcgen05_exact_shape_aux_kernel_pattern(
    host_function: HostFunction,
) -> bool:
    """Return True when a tcgen05 aux pattern has an exact-shape input.

    The aux-TMA paths stage each such operand in its own dtype (a bf16
    residual of an FP32 output included), so this detector requires the exact
    output shape (or the trailing ``(M, N)`` matrix for a batch-broadcast
    rank-2 mask on a rank-3 batched output). Row-vector broadcast aux inputs
    intentionally stay on the direct SIMT path. The producer-warp ``tma``
    mode remains rank-2 only, while ``epi_tma`` stages both rank-2 and rank-3
    exact-shape operands.

    This is still a pre-codegen detector. It reuses the epilogue-chain
    analyzer so exact-shape aux loads must pass the same whitelist and index
    checks as codegen. It then requires exactly one compatible store value,
    and every exact-shape aux descriptor on that store must match the output
    shape. Any exact-shape aux shape mismatch in an analyzed store disables
    the detector for the whole kernel rather than trying to partially admit
    aux-TMA.
    """

    device_ir = host_function.device_ir
    graphs = device_ir.graphs
    if not graphs:
        return False

    mma_nodes = _tcgen05_aux_detector_mma_nodes(graphs)
    if not mma_nodes:
        return False

    store_outputs: list[tuple[torch.fx.Node, torch.fx.Node, torch.Tensor]] = []
    for graph_info in graphs:
        for store_node, store_value in _store_value_pairs_from_graph(graph_info.graph):
            tensor_val = _output_tensor_from_store_node(store_node)
            if tensor_val is not None:
                store_outputs.append((store_node, store_value, tensor_val))
    if not store_outputs:
        return False

    return _has_tma_compatible_analyzed_aux_store(
        store_outputs,
        graphs=graphs,
        inner_outputs_by_graph_id=build_inner_outputs_index_from_graphs(graphs),
        target_fx_nodes=mma_nodes,
    )


def _tcgen05_aux_detector_mma_nodes(
    graphs: Sequence[GraphInfo],
) -> set[torch.fx.Node]:
    """Return aten and ``hl.dot`` MMA anchors from the host FX graphs."""
    mma_nodes: set[torch.fx.Node] = set()
    for graph_info in graphs:
        for node in graph_info.graph.nodes:
            if (
                node.op != "call_function"
                or node.target not in _TCGEN05_AUX_DETECTOR_MMA_TARGETS
            ):
                continue
            mma_nodes.add(node)
    return mma_nodes


def host_function_matmul_has_non_tcgen05_operand(
    host_function: HostFunction,
) -> bool:
    """Return True when a matmul operand sources from a load whose dtype is not
    a tcgen05-native MMA dtype (bf16/fp16).

    The canonical case is the ``bf16 x int16`` GEMM, where one operand is
    ``w[tile].to(bfloat16)``: the matmul facts only see the post-cast bf16
    dtype, so the shape-structural FFI/flat-role direct-entry seed would treat
    it as a plain bf16 GEMM. But the backing load is int16, which the
    SMEM-staged tcgen05 MMA cannot TMA-load, so the dot lowers through the
    non-tcgen05 fallback that rejects the flat-role seed config. Detect the
    real operand-source dtype here (tracing through the same
    ``convert_element_type`` wrappers MMA codegen accepts) so the seed stays
    ineligible for such kernels.
    """
    graphs = host_function.device_ir.graphs
    if not graphs:
        return False
    for graph_info in graphs:
        for node in graph_info.graph.nodes:
            if (
                node.op != "call_function"
                or node.target not in _TCGEN05_AUX_DETECTOR_MMA_TARGETS
            ):
                continue
            for arg in node.args:
                if not isinstance(arg, torch.fx.Node):
                    continue
                load_node = trace_to_load(arg)
                if load_node is None:
                    continue
                val = load_node.meta.get("val")
                if (
                    isinstance(val, torch.Tensor)
                    and val.dtype not in _TCGEN05_NATIVE_MMA_OPERAND_DTYPES
                ):
                    return True
    return False


def _store_value_pairs_from_graph(
    graph: torch.fx.Graph,
) -> list[tuple[torch.fx.Node, torch.fx.Node]]:
    pairs: list[tuple[torch.fx.Node, torch.fx.Node]] = []
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not memory_ops.store:
            continue
        if len(node.args) < 3:
            continue
        value = node.args[2]
        if isinstance(value, torch.fx.Node):
            pairs.append((node, value))
    return pairs


def _output_tensor_from_store_node(store_node: torch.fx.Node) -> torch.Tensor | None:
    if not store_node.args:
        return None
    tensor_arg = store_node.args[0]
    if not isinstance(tensor_arg, torch.fx.Node):
        return None
    tensor_val = tensor_arg.meta.get("val")
    return tensor_val if isinstance(tensor_val, torch.Tensor) else None


def _same_static_shape(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if lhs.ndim != rhs.ndim:
        return False
    # Use the active compile environment so unbacked symbolic dimensions
    # conservatively return false instead of raising during bind.
    env = CompileEnvironment.current()
    for lhs_size, rhs_size in zip(lhs.shape, rhs.shape, strict=True):
        if not env.known_equal(lhs_size, rhs_size):
            return False
    return True


def _tma_compatible_exact_aux_shape(
    aux_tensor: torch.Tensor, output: torch.Tensor
) -> bool:
    """Whether ``aux_tensor`` matches ``output`` (or its trailing 2-D matrix
    for a batch-broadcast rank-2 mask on a rank-3 batched output)."""
    if _same_static_shape(aux_tensor, output):
        return True
    if aux_tensor.ndim == 2 and output.ndim == 3:
        env = CompileEnvironment.current()
        return env.known_equal(
            aux_tensor.shape[0], output.shape[1]
        ) and env.known_equal(aux_tensor.shape[1], output.shape[2])
    return False


def _has_tma_compatible_analyzed_aux_store(
    store_outputs: list[tuple[torch.fx.Node, torch.fx.Node, torch.Tensor]],
    *,
    graphs: Sequence[GraphInfo],
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
    target_fx_nodes: set[torch.fx.Node],
) -> bool:
    # Dedup by store value so repeated stores of the same computed chain are
    # treated as one aux-TMA candidate at detector time.
    sinks_by_mma = {
        mma_node: tcgen05_row_reduction_sinks(graphs, mma_node)
        for mma_node in target_fx_nodes
    }
    analyzed_by_store: list[
        tuple[
            torch.fx.Node,
            torch.fx.Node,
            torch.Tensor,
            Tcgen05UnaryEpilogueChain,
            torch.fx.Node,
        ]
    ] = []
    for store_node, store_value, output in store_outputs:
        raw_index = store_node.args[1] if len(store_node.args) >= 2 else None
        store_index_nodes = (
            tuple(x for x in raw_index if isinstance(x, torch.fx.Node))
            if isinstance(raw_index, (list, tuple))
            and all(isinstance(x, torch.fx.Node) for x in raw_index)
            else None
        )
        analyzed = analyze_tcgen05_unary_epilogue_chain(
            None,
            store_value,
            output_global_shape=tuple(output.shape),
            target_fx_nodes=target_fx_nodes,
            inner_outputs_by_graph_id=inner_outputs_by_graph_id,
            store_index_nodes=store_index_nodes,
        )
        if analyzed is None:
            continue
        chain, anchor = analyzed
        analyzed_by_store.append((store_node, store_value, output, chain, anchor))
    rides_by_mma = {
        mma_node: tcgen05_row_reduction_rides(
            sinks,
            [
                store_node
                for store_node, _sv, _out, chain, anchor in analyzed_by_store
                if anchor is mma_node and chain.reads_accumulator
            ],
        )
        for mma_node, sinks in sinks_by_mma.items()
        if sinks
    }
    compatible_store_values: set[torch.fx.Node] = set()
    for store_node, store_value, output, chain, anchor in analyzed_by_store:
        sinks = sinks_by_mma.get(anchor, ())
        rides = rides_by_mma.get(anchor, {})
        rider_chains = tuple(
            sink.chain
            for sink in sinks
            if (ride := rides.get(sink.store)) is not None
            and ride.store is store_node
            and not ride.from_stored
        )
        all_leaves, _ = canonical_store_and_rider_aux_leaves(chain, rider_chains)
        exact_steps = [step for step in all_leaves if step.broadcast_axis is None]
        if not exact_steps:
            continue
        for step in exact_steps:
            _, aux_tensor = _step_host_tensor(step)
            if not _tma_compatible_exact_aux_shape(aux_tensor, output):
                return False
        compatible_store_values.add(store_value)
        if len(compatible_store_values) > 1:
            return False
    return len(compatible_store_values) == 1
