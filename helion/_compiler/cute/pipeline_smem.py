"""Shared-memory accounting of one native tcgen05 GEMM launch.

Two byte models price the per-CTA arena -- ``pipeline_smem_bytes`` for the
static CtaGroup.TWO schedule and ``one_cta_pipeline_smem_bytes`` for the
role-local CtaGroup.ONE schedule -- and ``SmemArena`` is the one object the
stage searches reach them through (``max_pipeline_ab_stages`` and its
one-CTA alias).  Every budget here is ``Tcgen05PipelineSmemFacts.capacity_bytes``,
the device's opt-in capacity read once at bind.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

from .tcgen05_constants import TCGEN05_AUX_LOAD_MODES_STAGED
from .tcgen05_constants import TCGEN05_AUX_STAGE_COUNT_DEFAULT
from .tcgen05_constants import TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES
from .tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
from .tcgen05_constants import TCGEN05_TMEM_A_STAGES
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from .tcgen05_constants import Tcgen05RowvecAuxRow
from .tcgen05_constants import tcgen05_ab_smem_bytes_per_cta
from .tcgen05_constants import tcgen05_aux_ring_smem_bytes_per_cta
from .tcgen05_constants import tcgen05_c_smem_bytes_per_cta
from .tcgen05_constants import tcgen05_col_reduction_exchange_bytes
from .tcgen05_constants import tcgen05_default_epilogue_tile_size
from .tcgen05_constants import tcgen05_fixed_smem_overhead_bytes
from .tcgen05_constants import tcgen05_round_up_smem_bytes
from .tcgen05_constants import tcgen05_rowvec_stage_smem_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch.fx import Node

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .cute_epilogue import _AuxiliaryTensorLoadExpr
    from .cute_mma import _CuteMmaNode


TCGEN05_CTA_GROUP_CONFIG_KEY = "tcgen05_cta_group"
TCGEN05_CTA_GROUP_CHOICES = ("auto", "two")
TCGEN05_SMEM_AWARE_MAX_AB_STAGES = 16
# A CTA pair's ring may go one stage deeper, to 17: the 128x64 bf16 pair (12 KB
# per stage, 64 A rows and 32 B rows per CTA) then fills shared memory beside
# its two 8 KB C stages (17 * 12 + 16 KB of 227), as CUTLASS's own stage count
# (shared memory left after the epilogue, divided by the stage) does.  Its
# one-wave K loop is bound by bytes in flight per CTA (~12 stages in flight at
# ~900 ns from issue to data), so the extra stage streams faster.  GB300, bf16,
# in one process against cuBLAS, the same config at 16 and 17 stages:
# 1500x384x1536 0.990-0.993 -> 0.995-0.998, 1000x512x2880 1.000-1.006 ->
# 1.013-1.020, 768x768x8192 CR 0.947-0.956 -> 0.954-0.966, 768x768x2048 CR
# 0.958-0.968 -> 0.964-0.974, 1024x512x4096 CR 0.970-0.971 -> 0.973-0.976,
# 512x1000x1280 (transposed) 0.975 -> 0.976-0.978.  The cap applies to the
# dense pair's own ring (``paired_pipeline_max_ab_stages``) with 16-bit
# operands and a plain epilogue, where it was measured; fp8 pairs, epilogues
# with staged rows or auxiliary loads, the one-CTA family, the ordered region
# chains and the split-K workspace keep 16.  Smaller pairs than 128x64
# would fit deeper rings, unmeasured, so the cap is that tile's fill.
TCGEN05_PAIRED_MAX_AB_STAGES = 17


def paired_pipeline_max_ab_stages(facts: Tcgen05PipelineSmemFacts) -> int:
    """The ring cap of a dense CTA pair's AB pipeline:
    ``TCGEN05_PAIRED_MAX_AB_STAGES`` for 16-bit operands under a plain
    epilogue (no staged rows, no auxiliary loads: the measured case), else
    ``TCGEN05_SMEM_AWARE_MAX_AB_STAGES``."""
    return (
        TCGEN05_PAIRED_MAX_AB_STAGES
        if facts.input_dtype_bytes == 2
        and not facts.rows
        and not facts.has_auxiliary_loads
        else TCGEN05_SMEM_AWARE_MAX_AB_STAGES
    )


def tcgen05_bookkeeping_smem_bytes(*, ab_stages: int, acc_stages: int) -> int:
    """Fixed and per-stage allocations besides the AB and output rings.

    The plain static schedule has a TMEM pointer/deallocation cell, aligned
    A/B allocations (128B), one D ring (1024B), and CuTe launch scratch.
    2KiB covers their fixed bytes and alignment gaps. AB completion uses
    a full and an empty 8B barrier per stage, as does the accumulator ring.
    CLC, extra output rings and auxiliary TMA allocations are excluded by
    the caller rather than charged this smaller reservation.
    """
    return 2 * 1024 + 16 * ab_stages + 16 * acc_stages


def deepest_fitting_ab_stages(
    smem_bytes: Callable[[int], int],
    capacity_bytes: int,
    *,
    max_stages: int = TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
) -> int:
    """Return the deepest AB ring in ``1..max_stages`` that fits, else 0."""
    return next(
        (
            stages
            for stages in range(max_stages, 0, -1)
            if smem_bytes(stages) <= capacity_bytes
        ),
        0,
    )


class Tcgen05PipelineSmemFacts(NamedTuple):
    """One or more store rings (``output_count``) and their proved broadcast rows; no other scratch.

    ``rows`` lists the N-broadcast rows (FP8 FP32 scale rows, 16-bit or FP32
    bias rows) a ``pre_acc_wait`` epilogue stages in shared memory.
    ``has_auxiliary_loads`` records the auxiliary operands of the epilogue
    chain (exact-shape tiles, broadcast rows; FP8 columns): register-resident
    SIMT loads under ``post_acc_wait`` that offer the aux-placement seeds.
    ``exact_aux_itemsizes`` holds the element size of each exact-shape rank-2
    or rank-3 auxiliary operand: the staged aux load modes (``tcgen05_aux_load_mode``
    in ``TCGEN05_AUX_LOAD_MODES_STAGED``) keep one ``tcgen05_aux_stages``-deep
    ring of epilogue subtiles per operand in its own dtype, which the AB ring
    must leave room for; ``ring_aux_itemsizes`` lists the operands those rings
    carry (``stages_through_epi_tma_ring``: exact-shape rank-2/rank-3 operands,
    plus row-aligned rank-2 boolean masks staged as 1-byte ``cutlass.Uint8``
    when no non-boolean exact-shape operand of rank 2 or 3 rides the ring for
    that matmul). ``rank2_bool_ring_aux_count`` counts only those ring-staged
    rank-2 boolean masks so default heuristics keep treating them as direct-read
    masks (leaving rank-3 batched masks and companion-residual defaults
    unchanged).
    ``epilogue_transcendental_ops`` counts the distinct transcendental unary
    ops the chain applies (``Tcgen05UnaryEpilogueChain.transcendental_op_count``);
    ``epilogue_erf`` records an error function of the carrier among them
    (``Tcgen05UnaryEpilogueChain.applies_erf``), for the chain of a stored
    tile: facts without an output ring (``no_output_ring``, the row-scatter
    sinks, whose chains' ops the count sums) record none.
    ``hoisted_transcendental_ops`` of them are computed once per column of a
    tile by the row-vector hoist (``hoisted_rowvec_expr_count``), not by the
    store's subtile loop (``epilogue_loop_transcendental``), on the tiles
    where the store lowering hoists (``store_epilogue``'s
    ``can_hoist_rowvec_subexprs``: 128 rows or more per CTA).
    ``exchange_bytes`` are the row-reduction sinks' hand-off between the
    warps that share a row (``TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES`` per
    sink), which only the bm=128 CTA pair allocates (``"warp_pair"``
    ownership in ``tcgen05.row_reduction_epilogue``).
    """

    input_dtype_bytes: int
    output_dtype_bytes: int
    capacity_bytes: int
    rows: tuple[Tcgen05RowvecAuxRow, ...] = ()
    has_auxiliary_loads: bool = False
    output_column_major: bool = False
    exact_aux_itemsizes: tuple[int, ...] = ()
    ring_aux_itemsizes: tuple[int, ...] = ()
    rank2_bool_ring_aux_count: int = 0
    epilogue_transcendental_ops: int = 0
    exchange_bytes: int = 0
    hoisted_rowvec_expr_count: int = 0
    hoisted_rowvec_remaining_rows: tuple[Tcgen05RowvecAuxRow, ...] = ()
    output_count: int = 1
    no_output_ring: bool = False
    has_col_exchange: bool = False
    col_reduction_sink_count: int = 0
    # Unified operand-A / operand-B prologue SMEM pricing facts.
    prologue_active: bool = False
    prologue_side: str | None = None
    prologue_raw_mode: str = "inplace"
    prologue_raw_itemsize: int = 2
    prologue_is_packed_int4: bool = False
    prologue_can_coop_n2: bool = False
    prologue_fixed_k: bool = False
    prologue_side_2d_modes: tuple[str, ...] = ()
    prologue_side_2d_itemsizes: tuple[int, ...] = ()
    prologue_side_2d_sides: tuple[str, ...] = ()
    a_prologue_k_vec_count: int = 0
    # Side K-reduction SMEM pricing facts (``tcgen05/side_k_reduction.py``).
    a_side_k_reduction: bool = False
    a_side_k_reduction_with_prologue: bool = False
    a_side_k_reduction_term_count: int = 0
    a_side_k_reduction_post_count: int = 0
    epilogue_erf: bool = False
    # On a clipped aligned-N tile, can the epilogue use one bounded
    # TensorMap store for the interior and the edge?
    epi_tma_can_clip: bool = False
    hoisted_transcendental_ops: int = 0

    @property
    def epilogue_transcendental(self) -> bool:
        """Whether the chain applies a transcendental unary op."""
        return self.epilogue_transcendental_ops > 0

    @property
    def epilogue_loop_transcendental(self) -> bool:
        """Whether an op that every element computes, in the store's subtile
        loop, is transcendental on every tile, the ones where the row-vector
        hoist runs among them: the body a seed's
        ``tcgen05_epi_subtile_loop`` rolls
        (``repair.epi_subtile_loop_math_bound``)."""
        return self.epilogue_transcendental_ops > self.hoisted_transcendental_ops


def pipeline_region_graphs(
    device_ir: DeviceIR, node: Node, *, separately_launched: bool
) -> tuple[GraphInfo, ...] | None:
    """Charge only allocations in the candidate's proven device function."""
    if len(device_ir.root_ids) == 1:
        return tuple(device_ir.graphs)
    if not separately_launched:
        return None
    from .materialized_fission_codegen import _region_graph_ids

    graph_id = next(
        info.graph_id for info in device_ir.graphs if info.graph is node.graph
    )
    owners = [
        region
        for root in device_ir.root_ids
        if graph_id in (region := _region_graph_ids(device_ir.graphs, root))
    ]
    if len(owners) != 1:
        return None
    return tuple(info for info in device_ir.graphs if info.graph_id in owners[0])


def row_reduction_exchange_bytes(
    graphs: Sequence[GraphInfo], matmul: torch.fx.Node
) -> int:
    """The shared memory ``matmul``'s row-reduction sinks hand rows off
    through on the bm=128 CTA pair (``Tcgen05PipelineSmemFacts``)."""
    from .tcgen05.epilogue_dag import analyze_tcgen05_staged_epilogue
    from .tcgen05.row_reduction import tcgen05_row_reduction_sinks

    if (staged := analyze_tcgen05_staged_epilogue(graphs, matmul)) is not None:
        if staged.is_subgroup_only:
            return 0
        return TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES * max(1, len(staged.reductions))
    return TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES * sum(
        1 for sink in tcgen05_row_reduction_sinks(graphs, matmul) if sink.axis == 1
    )


def row_reduction_partials_take(
    partials: tuple[int | None, ...], n: int, width: int
) -> bool:
    """Whether every sink's partial buffer
    (``tcgen05.row_reduction.row_reduction_sink_partials``) holds one column
    per N tile when the N tile runs ``width`` columns wide over ``n``. A sink
    stores each row's partial at its N tile's index
    (``part[tile_m, tile_n.id]``), and an aligned-N tile (``tcgen05_tile_n``)
    runs a physical width narrower than the N block the config names: a
    buffer sized from that block (four columns of 256 at N = 1024) would take
    six 192-wide tiles' partials, the last two past its columns. A buffer the
    kernel allocates from its block sizes takes any width; a fixed count
    must equal the tile count."""
    tiles = -(-n // width)
    return all(columns is None or columns == tiles for columns in partials)


def has_other_store(
    graphs: Sequence[GraphInfo],
    store: torch.fx.Node,
    matmul: torch.fx.Node,
    *,
    ring_sharing: frozenset[torch.fx.Node] = frozenset(),
) -> bool:
    """Whether any graph stores to memory other than through ``store`` or the
    row-reduction / row-scatter sinks of ``matmul`` (``tcgen05.row_reduction``,
    ``tcgen05.row_scatter``), which own no C ring; their hand-off is the
    facts' ``exchange_bytes``.
    ``ring_sharing``: stores that drain through ``store``'s C ring (a
    members loop's other members, ``cute_mma._mma_member_chains``)."""
    from ...language import memory_ops
    from .tcgen05.epilogue_dag import analyze_tcgen05_staged_epilogue
    from .tcgen05.row_reduction import tcgen05_row_reduction_sinks
    from .tcgen05.row_scatter import tcgen05_row_scatter_sinks
    from .tcgen05.side_k_reduction import matched_side_k_reduction_row_store_nodes

    sinks = (
        {sink.store for sink in tcgen05_row_reduction_sinks(graphs, matmul)}
        | {sink.store for sink in tcgen05_row_scatter_sinks(graphs, matmul)}
        | matched_side_k_reduction_row_store_nodes(graphs, matmul)
    )
    if (staged := analyze_tcgen05_staged_epilogue(graphs, matmul)) is not None:
        sinks |= set(staged.all_store_nodes)
    return any(
        other.op == "call_function"
        and other.target is memory_ops.store
        and other is not store
        and other not in sinks
        and other not in ring_sharing
        for graph in graphs
        for other in graph.graph.nodes
    )


def analyze_pipeline_smem_facts(
    candidate: _CuteMmaNode,
    node: Node,
    graphs: Sequence[GraphInfo],
    *,
    capacity_bytes: int,
    allow_leading_passthrough: bool = False,
    allow_broadcasts: bool = False,
    allow_columns: bool = False,
) -> Tcgen05PipelineSmemFacts | None:
    """The allocation facts of ``candidate``'s paired pipeline, or ``None``.

    ``allow_broadcasts`` admits broadcast epilogue operands (FP8 scale rows
    and columns, 16-bit bias rows and broadcast columns), and with them the
    whole FP8 family, where
    the caller's launch charges their stages: the single-root, unfissioned
    kernel, whose ``pre_acc_wait`` row stage the stage limit prices, and the
    16-bit GEMM launches of a materialized chain, whose stage limits price
    each launch's placement (``smem._materialized_paired_stage_limits``).
    ``allow_columns`` also admits the 16- and 32-bit broadcast columns of a
    16-bit epilogue, which take no shared memory: the GEMM launches of an
    ordered chain (barrier phases, independent roots), whose region
    schedules need these facts (single-root kernels with bare 16- or 32-bit
    columns keep the defaults they were measured with, which these facts would
    deepen; single-root FP32 1-D colvec subgraphs — static-leading-index slices
    such as ``stats[k, tile_m]`` or compound per-row transforms such as
    ``rsqrt(ss[tile_m] / d + eps)[:, None]`` — are admitted directly).
    """
    from .aux_tensor import allow_rank2_bool_epi_tma_for_operands
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .aux_tensor import batched_rowvec_stride_aligned
    from .aux_tensor import stages_through_epi_tma_ring
    from .cute_epilogue import TCGEN05_STORE_DTYPES
    from .cute_epilogue import hoistable_rowvec_exclusive_leaves
    from .cute_epilogue import hoistable_rowvec_subexprs
    from .cute_epilogue import hoisted_transcendental_op_count
    from .cute_epilogue import tcgen05_rowvec_aux_row
    from .cute_mma import _tcgen05_tma_matrix_major
    from .radix_store import proven_radix_store_layout
    from .tcgen05.row_reduction import canonical_store_and_rider_aux_leaves
    from .tcgen05.row_reduction import sink_uses_col_exchange
    from .tcgen05.row_reduction import tcgen05_row_reduction_rides
    from .tcgen05.row_reduction import tcgen05_row_reduction_sinks
    from .tcgen05.row_scatter import tcgen05_row_scatter_sinks

    operands = candidate.operands
    lhs_smem_fake = (
        operands.lhs.logical_fake
        if operands.lhs.hier_k is not None
        else operands.lhs.source_fake
    )
    rhs_smem_fake = (
        operands.rhs.logical_fake
        if operands.rhs.hier_k is not None
        else operands.rhs.source_fake
    )
    rank = 2 + operands.leading_passthrough_count
    allowed_operand_ranks = (2, rank) if operands.has_leading_passthrough else (2,)
    if (
        capacity_bytes <= 0
        or (operands.has_leading_passthrough and not allow_leading_passthrough)
        or lhs_smem_fake.ndim not in allowed_operand_ranks
        or (
            operands.rhs.rhs_fixed_n is None
            and rhs_smem_fake.ndim not in allowed_operand_ranks
        )
        or (
            operands.has_leading_passthrough
            and lhs_smem_fake.ndim != rank
            and rhs_smem_fake.ndim != rank
        )
        or operands.lhs.source_fake.dtype
        not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
        or operands.rhs.source_fake.dtype != operands.lhs.source_fake.dtype
        or not operands.lhs_tma_major_supported
        or operands.rhs.matrix_major not in ("row", "col")
        or candidate.output_store_analysis is None
        or (
            candidate.requires_accumulator_seed
            and not (
                candidate.k_parts is not None and node is candidate.k_parts.anchor_dot
            )
        )
    ):
        return None
    stores = analyze_tcgen05_matmul_store_chains(graphs, node)
    if stores is None:
        if (
            staged := candidate.staged_epilogue
        ) is not None and not operands.has_leading_passthrough:
            tile_st = next(
                (
                    s
                    for s in staged.stores
                    if s.kind in ("tile_tma", "tile_tma_nibble_pack", "paired_tile_tma")
                ),
                None,
            )
            out_bytes = tile_st.tensor.dtype.itemsize if tile_st is not None else 4
            return Tcgen05PipelineSmemFacts(
                operands.lhs.source_fake.dtype.itemsize,
                out_bytes,
                capacity_bytes,
                exchange_bytes=row_reduction_exchange_bytes(graphs, node),
                epilogue_transcendental_ops=staged.transcendental_count,
                no_output_ring=not staged.has_tile_store,
            )
        # Row-reduction sinks alone store no tile; price the FP32 store ring
        # of one anyway (``tcgen05.row_reduction``).
        sinks = tcgen05_row_reduction_sinks(graphs, node)
        if (
            sinks
            and not any(sink.chain.auxiliary_tensor_loads for sink in sinks)
            and not has_other_store(graphs, sinks[0].store, node)
            and not operands.has_leading_passthrough
            and operands.lhs.source_fake.dtype != torch.float8_e4m3fn
        ):
            return Tcgen05PipelineSmemFacts(
                operands.lhs.source_fake.dtype.itemsize,
                4,
                capacity_bytes,
                exchange_bytes=row_reduction_exchange_bytes(graphs, node),
                has_col_exchange=any(sink_uses_col_exchange(s) for s in sinks),
                col_reduction_sink_count=sum(1 for s in sinks if s.axis == 0),
            )
        scatter_sinks = tcgen05_row_scatter_sinks(graphs, node)
        if (
            scatter_sinks
            and not operands.has_leading_passthrough
            and operands.lhs.source_fake.dtype != torch.float8_e4m3fn
        ):
            # Row-scatter sinks write directly from registers to global memory
            # without allocating a C SMEM ring, freeing the full arena for AB.
            return Tcgen05PipelineSmemFacts(
                operands.lhs.source_fake.dtype.itemsize,
                4,
                capacity_bytes,
                epilogue_transcendental_ops=sum(
                    sink.chain.transcendental_op_count for sink in scatter_sinks
                ),
                no_output_ring=True,
            )
        return None
    if len(stores) != 1:
        return None
    store, chain = stores[0]
    sinks = tcgen05_row_reduction_sinks(graphs, node)
    rides = tcgen05_row_reduction_rides(
        sinks, [store] if chain.reads_accumulator else []
    )
    rider_chains = tuple(
        sink.chain
        for sink in sinks
        if (ride := rides.get(sink.store)) is not None
        and ride.store is store
        and not ride.from_stored
    )
    all_aux_leaves, _ = canonical_store_and_rider_aux_leaves(chain, rider_chains)
    store_chain_leaf_set = frozenset(chain.auxiliary_tensor_loads)
    member_stores: set[torch.fx.Node] = set()
    all_chains = [chain]
    for chain_node in candidate.member_chains[1:]:
        member_chain_stores = analyze_tcgen05_matmul_store_chains(graphs, chain_node)
        if member_chain_stores is None or len(member_chain_stores) != 1:
            return None
        member_stores.add(member_chain_stores[0][0])
        all_chains.append(member_chain_stores[0][1])
    rows: list[Tcgen05RowvecAuxRow] = []
    fp8 = operands.lhs.source_fake.dtype == torch.float8_e4m3fn
    if fp8 and (
        not allow_broadcasts
        or operands.has_leading_passthrough
        or operands.lhs.source_to_logical_order is not None
        or operands.rhs.source_to_logical_order is not None
        or operands.rhs.rhs_is_grouped
    ):
        return None
    # FP8: every auxiliary leaf is an FP32 scale row (axis 0/1) or column
    # (axis 2), or a 16-bit additive row-vector bias (axis 1, consumed by
    # ``aten.add``; non-FP32 multiplicative scales stay rejected).
    # 16-bit: exact-shape tiles (a residual, a mask of the output's shape),
    # which the SIMT aux path loads per subtile into registers with no shared
    # memory, plus 16- or 32-bit bias rows: ``bias[tile_n]`` (axis 1) stages
    # through shared memory under ``pre_acc_wait``, a row stage the model
    # charges, and the explicit (1, N) row (axis 0) is read in place.
    # Broadcast columns of a 16-bit epilogue are not modeled.
    axes = (0, 1, 2)

    def _is_additive_bias_leaf(load_node: Node) -> bool:
        cur = load_node
        for _ in range(6):
            if len(cur.users) != 1:
                return False
            user = next(iter(cur.users))
            if user.op != "call_function":
                return False
            if user.target is torch.ops.aten.add.Tensor:
                return True
            if user.target in (
                torch.ops.prims.convert_element_type.default,
                torch.ops.aten.unsqueeze.default,
                torch.ops.aten.expand.default,
                torch.ops.aten.view.default,
                torch.ops.aten.reshape.default,
            ):
                cur = user
                continue
            return False
        return False

    hoist_eligible = not candidate.output_column_major
    hoisted_exprs = hoistable_rowvec_subexprs(chain) if hoist_eligible else ()
    hoisted_exclusive = (
        hoistable_rowvec_exclusive_leaves(chain, hoisted=hoisted_exprs)
        if hoist_eligible
        else frozenset()
    )
    hoisted_remaining_rows: list[Tcgen05RowvecAuxRow] = []
    is_members = len(candidate.member_chains) > 1
    chain_leaf_pairs: list[
        tuple[Tcgen05UnaryEpilogueChain | None, _AuxiliaryTensorLoadExpr]
    ] = [
        (chain if lf in store_chain_leaf_set else None, lf) for lf in all_aux_leaves
    ] + [
        (cur_chain, lf)
        for cur_chain in all_chains[1:]
        for lf in cur_chain.auxiliary_tensor_loads
    ]
    for cur_chain, leaf in chain_leaf_pairs:
        if leaf.broadcast_axis is None and not fp8:
            continue
        if leaf.colvec_row_reduce is not None:
            # Small 2-D [M, P] FP32 auxiliary row reductions read directly in
            # registers with zero SMEM staging.
            if not allow_broadcasts:
                return None
            continue
        allowed_dtypes = (
            (torch.float16, torch.bfloat16, torch.float32)
            if (
                not fp8
                or (leaf.broadcast_axis == 1 and _is_additive_bias_leaf(leaf.load_node))
            )
            else (torch.float32,)
        )
        source = leaf.load_node.args[0]
        tensor = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        is_batched_rowvec = (
            isinstance(tensor, torch.Tensor)
            and leaf.broadcast_axis == 1
            and operands.has_leading_passthrough
            and tensor.ndim in (2, 3)
        )
        # Per-batch rowvec auxiliaries (``b3[tile_h.begin, tile_d]`` of shape
        # ``(H, D)`` or ``alibi[tile_l, 0, tile_n]`` of shape ``(L, 1, N)``)
        # carry a batch stride on dim 0; those satisfying
        # ``batched_rowvec_stride_aligned`` stage their sliced 1-D row in SMEM
        # under ``pre_acc_wait``, while unaligned rows stay unstaged
        # (``stageable=False``).
        if isinstance(tensor, torch.Tensor):
            stride_pairs = (
                tuple(zip(tensor.shape[1:], tensor.stride()[1:], strict=True))
                if is_batched_rowvec
                else tuple(zip(tensor.shape, tensor.stride(), strict=True))
            )
        else:
            stride_pairs = ()
        # Single-root FP32 1-D colvec subgraphs (static-leading-index slices
        # such as ``stats[0, tile_m]`` or compound per-row transforms such as
        # ``rsqrt(ss[tile_m] / k + eps)``) take no shared memory (hoisted once
        # per row in ``store_epilogue``) and are admitted without moving the
        # defaults of existing bare 16- or 32-bit column-bias kernels.
        # A boolean or integer column is read in place too.
        if (
            not allow_broadcasts
            or not isinstance(tensor, torch.Tensor)
            or (
                tensor.dtype not in allowed_dtypes
                and (fp8 or leaf.broadcast_axis != 2 or tensor.dtype.is_floating_point)
            )
        ):
            return None
        owner_chain = cur_chain if cur_chain is not None else chain
        admitted_axis = leaf.broadcast_axis in axes or (
            not fp8
            and leaf.broadcast_axis == 2
            and tensor.dtype == torch.float32
            and (
                bool(leaf.colvec_leading_indices)
                or owner_chain.leaf_is_in_compound_colvec_subtree(leaf)
            )
        )
        stride_ok = (
            tensor.stride(-1) == 1
            if leaf.colvec_leading_indices
            else (
                leaf.broadcast_axis == 2
                or not any(
                    extent != 1 and stride not in (0, 1)
                    for extent, stride in stride_pairs
                )
            )
        )
        if not admitted_axis or not stride_ok:
            return None
        if leaf.broadcast_axis == 1 and not candidate.operands.swapped:
            row = (
                tcgen05_rowvec_aux_row(cur_chain, leaf, tensor.dtype.itemsize)
                if cur_chain is not None
                else Tcgen05RowvecAuxRow(itemsize=tensor.dtype.itemsize, promoted=False)
            )
            if is_batched_rowvec and not batched_rowvec_stride_aligned(tensor):
                row = Tcgen05RowvecAuxRow(
                    itemsize=row.itemsize, promoted=False, stageable=False
                )
            rows.append(row)
            if leaf not in hoisted_exclusive:
                hoisted_remaining_rows.append(row)
    if fp8:
        for cur_chain in all_chains:
            for scalar in cur_chain.runtime_scalars:
                if scalar.is_host_scalar:
                    continue
                assert isinstance(scalar.source, torch.fx.Node)
                source = scalar.source.args[0]
                if not isinstance(source, torch.fx.Node):
                    return None
                tensor = source.meta.get("val")
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.dtype != torch.float32
                    or tensor.ndim != 0
                ):
                    return None
    # A second output can introduce another store ring, even when it does not
    # consume this MMA. Do not borrow its memory for the AB pipeline. A
    # members loop's other members store through this store's ring.
    if has_other_store(graphs, store, node, ring_sharing=frozenset(member_stores)):
        return None
    output_node = store.args[0]
    if not isinstance(output_node, torch.fx.Node):
        return None
    output = output_node.meta["val"]
    radix_layout = proven_radix_store_layout(store)
    radix_store = radix_layout is not None
    if radix_layout is not None:
        # A hierarchical (radix) destination stages the row-major [M, N] tile,
        # or the column-major one when its rows hold the contiguous run.
        output_major = "col" if radix_layout.column_major else "row"
    elif isinstance(output, torch.Tensor):
        # (a swapped GEMM or terminal-transpose store stages its tile through
        # the destination's transposed view, ``CuteTcgen05StoreValue.transposed_output``)
        is_transposed_out = candidate.operands.swapped or (
            candidate.output_store_analysis is not None
            and candidate.output_store_analysis.store_transposed
        )
        output_major = _tcgen05_tma_matrix_major(
            output.mT if is_transposed_out else output
        )
    else:
        output_major = None
    if (
        not isinstance(output, torch.Tensor)
        or (output.ndim != rank and not radix_store)
        or output.dtype not in TCGEN05_STORE_DTYPES
        or output_major not in ("row", "col")
        or (output_major == "col") != candidate.output_column_major
    ):
        return None
    exact_aux_itemsizes: list[int] = []
    ring_aux_itemsizes: list[int] = []
    rank2_bool_ring_aux_count = 0
    leaf_operands: list[tuple[int | None, torch.Tensor]] = []
    for _, leaf in chain_leaf_pairs:
        source = leaf.load_node.args[0]
        tensor = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        if isinstance(tensor, torch.Tensor):
            leaf_operands.append((leaf.broadcast_axis, tensor))
    allow_r2_bool = allow_rank2_bool_epi_tma_for_operands(leaf_operands)
    for broadcast_axis, tensor in leaf_operands:
        if broadcast_axis is None and tensor.ndim in (2, 3):
            exact_aux_itemsizes.append(tensor.dtype.itemsize)
            if (
                not is_members
                and not candidate.operands.swapped
                and stages_through_epi_tma_ring(
                    broadcast_axis,
                    tensor,
                    allow_rank2_bool=allow_r2_bool,
                )
            ):
                ring_aux_itemsizes.append(tensor.dtype.itemsize)
                if tensor.ndim == 2 and tensor.dtype is torch.bool:
                    rank2_bool_ring_aux_count += 1

    prologue = operands.prologue
    sec_prologue = operands.secondary_prologue
    all_side_2d = (
        tuple((prologue.side, s) for s in prologue.side_2d)
        if prologue is not None
        else ()
    ) + (
        tuple((sec_prologue.side, s) for s in sec_prologue.side_2d)
        if sec_prologue is not None
        else ()
    )
    from ..compile_environment import CompileEnvironment
    from .tcgen05.tmem_a_xform import tmem_a_kvec_tma_eligible_count

    return Tcgen05PipelineSmemFacts(
        operands.lhs.mma_dtype.itemsize,
        output.dtype.itemsize,
        capacity_bytes,
        rows=tuple(rows),
        has_auxiliary_loads=bool(chain_leaf_pairs),
        output_column_major=candidate.output_column_major,
        exact_aux_itemsizes=tuple(exact_aux_itemsizes),
        ring_aux_itemsizes=tuple(ring_aux_itemsizes),
        # Mirror tcgen05_partial_output_tma_store on a single output. A
        # clipped aligned-N tile covers whole M tiles, so both broadcast
        # axes 1 and 2 are safe. A direct mask or an axis-0 load needs a
        # separate edge body and must keep its placement choices.
        epi_tma_can_clip=(
            len(all_chains) == 1
            and bool(ring_aux_itemsizes)
            and len(ring_aux_itemsizes)
            + sum(axis in (1, 2) for axis, _ in leaf_operands)
            == len(chain_leaf_pairs)
        ),
        rank2_bool_ring_aux_count=rank2_bool_ring_aux_count,
        epilogue_transcendental_ops=max(
            cur_chain.transcendental_op_count for cur_chain in all_chains
        ),
        # (what the fullest subtile loop computes less: the hoisted
        # expressions are ``chain``'s nodes, so another member's chain keeps
        # all of its ops in its loop)
        hoisted_transcendental_ops=max(
            cur_chain.transcendental_op_count for cur_chain in all_chains
        )
        - max(
            cur_chain.transcendental_op_count
            - hoisted_transcendental_op_count(cur_chain, hoisted_exprs)
            for cur_chain in all_chains
        ),
        exchange_bytes=row_reduction_exchange_bytes(graphs, node),
        hoisted_rowvec_expr_count=len(hoisted_exprs),
        hoisted_rowvec_remaining_rows=tuple(hoisted_remaining_rows),
        has_col_exchange=any(sink_uses_col_exchange(s) for s in sinks),
        col_reduction_sink_count=sum(1 for s in sinks if s.axis == 0),
        prologue_active=prologue is not None or candidate.side_k_reduction is not None,
        prologue_side=(
            "AB"
            if sec_prologue is not None
            else (
                prologue.side
                if prologue is not None
                else ("A" if candidate.side_k_reduction is not None else None)
            )
        ),
        prologue_raw_mode=prologue.raw_mode if prologue is not None else "inplace",
        prologue_raw_itemsize=(
            prologue.raw_dtype.itemsize if prologue is not None else 2
        ),
        prologue_is_packed_int4=(
            prologue.is_packed_int4 if prologue is not None else False
        ),
        prologue_can_coop_n2=(
            prologue.can_coop_n2()
            if (
                prologue is not None
                and sec_prologue is None
                and candidate.side_k_reduction is None
            )
            else False
        ),
        prologue_fixed_k=(
            prologue.fixed_k_block_size is not None if prologue is not None else False
        ),
        prologue_side_2d_modes=tuple(s.mode for _sd, s in all_side_2d),
        prologue_side_2d_itemsizes=tuple(
            s.raw_dtype.itemsize for _sd, s in all_side_2d
        ),
        a_prologue_k_vec_count=(
            tmem_a_kvec_tma_eligible_count(
                CompileEnvironment.current(),
                prologue,
                input_dtype=operands.lhs.mma_dtype,
                k_total_size=(
                    operands.rhs.matrix_rows
                    if isinstance(operands.rhs.matrix_rows, int)
                    else None
                ),
            )
            if prologue is not None
            else 0
        ),
        prologue_side_2d_sides=tuple(sd for sd, _s in all_side_2d),
        a_side_k_reduction=candidate.side_k_reduction is not None,
        a_side_k_reduction_with_prologue=(
            candidate.side_k_reduction is not None and prologue is not None
        ),
        a_side_k_reduction_term_count=(
            len(candidate.side_k_reduction.terms)
            if candidate.side_k_reduction is not None
            else 0
        ),
        a_side_k_reduction_post_count=(
            len(candidate.side_k_reduction.post_terminals)
            if candidate.side_k_reduction is not None
            else 0
        ),
        epilogue_erf=chain.applies_erf,
    )


def tcgen05_priced_epilogue_tile(
    *, bm: int, bn: int, output_dtype_bytes: int, output_column_major: bool
) -> tuple[int, int]:
    """The epilogue subtile ``pipeline_smem_bytes`` prices a staged aux ring
    stage at: CuTe's with-source tile of the paired pipeline (the 128-row
    instruction's 64-row, N-permuted per-CTA tile, else the 256-row pair's
    128 rows), in the destination's own row- or column-major layout. The
    epilogue-issued ring (``cute_mma``) splits each priced stage into the
    plan's narrower subtile (``tcgen05_epi_tma_ring_split``)."""
    from cutlass.utils.blackwell_helpers import compute_epilogue_tile_size

    two_cta_m128 = bm == 128
    output_width = output_dtype_bytes * 8
    epi_m, epi_n = compute_epilogue_tile_size(
        bm // 2 if two_cta_m128 else min(bm, 256),
        bn,
        two_cta_m128,
        output_width,
        None if two_cta_m128 else output_width,
        d_is_m_major=output_column_major,
        c_is_m_major=output_column_major,
    )
    return epi_m, epi_n


def tcgen05_epi_tma_ring_split(
    priced_tile: tuple[int, int], plan_tile: tuple[int, int] | None
) -> int:
    """Stages of the plan's epilogue subtile per priced aux ring stage.

    ``pipeline_smem_bytes`` prices a staged ring of ``tcgen05_aux_stages``
    stages at the with-source tile (``tcgen05_priced_epilogue_tile``). A plan
    that takes a narrower explicit subtile of the same rows (the
    ``(128, 32)`` subtile of a 16-bit epilogue with two or more auxiliary
    operands, ``cute_mma``'s ``tcgen05_multi_aux_subtile``) keeps those bytes
    in flight by splitting each priced stage into ``priced_n // plan_n``
    stages of its own subtile: bf16 16384x768x768 + bias + residual on the
    256x256 pair, two priced (128, 64) stages, a four-stage (128, 32) ring::

        tcgen05_aux_smem_layout_0 = (
            cutlass.utils.blackwell_helpers.make_smem_layout_epi(
                cutlass.BFloat16,
                cutlass.utils.layout.LayoutEnum.ROW_MAJOR,
                tcgen05_epi_tile,
                4,
            )
        )

    Its two-stage ring holds half the bytes, and each of the tile's eight
    subtiles then waits for its own refill (22.80 against 22.19 us burst on
    a GB300). The split adds one full/empty barrier pair (16 B) per extra
    stage beyond the priced ones; the same plan's C ring, priced at the
    with-source tile too, is at least one narrow subtile per C stage
    (8 KiB at bf16) larger than what it allocates, which covers them. One
    where the plan keeps the priced tile, or a tile of other rows.
    """
    if plan_tile is None:
        return 1
    priced_m, priced_n = priced_tile
    plan_m, plan_n = plan_tile
    if plan_m != priced_m or plan_n >= priced_n or priced_n % plan_n:
        return 1
    return priced_n // plan_n


def tcgen05_prologue_w2c2_admitted(
    *,
    can_coop_n2: bool,
    side: str | None,
    has_secondary: bool,
    is_two_cta: bool,
    cluster_m: int,
    cluster_n: int,
    bm: object,
    bn: object,
    eff_bk: object,
    m_size: object,
    n_size: object,
    k_size: object,
) -> bool:
    """Single source of truth for cooperative 2x2 N-paired side-A prologues
    (``w2c2_256x512``: ``block_n=512`` with ``cluster=(2, 2)`` and ``coop_n=2``
    over whole 1024-column N clusters at ``eff_bk=64``)."""
    return (
        can_coop_n2
        and side == "A"
        and not has_secondary
        and is_two_cta
        and cluster_m == 2
        and cluster_n == 2
        and bm == TCGEN05_TWO_CTA_BLOCK_M
        and bn == 2 * TCGEN05_TWO_CTA_BLOCK_N
        and eff_bk == 64
        and isinstance(m_size, int)
        and isinstance(n_size, int)
        and isinstance(k_size, int)
        and m_size % TCGEN05_TWO_CTA_BLOCK_M == 0
        and n_size >= 4 * TCGEN05_TWO_CTA_BLOCK_N
        and n_size % (4 * TCGEN05_TWO_CTA_BLOCK_N) == 0
        and k_size % 64 == 0
    )


def prologue_coop_n_for_shape(
    *,
    can_coop_n2: bool,
    is_two_cta: bool,
    cluster_m: int,
    cluster_n: int,
    bm: int,
    bk: int,
    bn: int,
    fixed_k: bool = False,
) -> int:
    """Shared cooperative N-cluster factor (``2`` or ``1``) used identically by
    codegen (``plan_tcgen05_pipeline``) and every SMEM pricer (restricted to
    ``bm=256`` 2-CTA pairs with 64-row slices and 8,192-byte DSMEM halves)."""
    eff_bk = 64 if fixed_k else bk
    return (
        2
        if (
            can_coop_n2
            and is_two_cta
            and bm == 256
            and cluster_m == 2
            and cluster_n == 2
            and eff_bk == 64
            and bn <= 512
        )
        else 1
    )


def prologue_stage_and_align_smem_bytes(
    *,
    prologue_active: bool,
    prologue_side: str | None,
    prologue_raw_mode: str,
    prologue_raw_itemsize: int,
    prologue_is_packed_int4: bool,
    prologue_side_2d_modes: Sequence[str],
    prologue_side_2d_itemsizes: Sequence[int],
    input_dtype_bytes: int,
    bm: int,
    bn: int,
    bk: int,
    cluster_m: int,
    coop_n: int = 1,
    prologue_side_2d_sides: Sequence[str] = (),
    a_source_tmem: bool = False,
    a_prologue_k_vec_count: int = 0,
) -> tuple[int, int]:
    """Return ``(extra_bytes_per_stage, sw128_align_slack_bytes)`` per CTA for
    a unified operand-A, operand-B, or dual A+B prologue."""
    if not prologue_active:
        return 0, 0
    cta_m = bm // 2 if cluster_m == 2 else bm
    cta_n = bn // 2 if cluster_m == 2 else bn
    cta_mn = cta_m if prologue_side == "A" else cta_n
    eff_side_mn = (
        cta_mn // coop_n
        if (prologue_side == "A" and coop_n > 1 and not a_source_tmem)
        else cta_mn
    )
    stage_bytes = 0
    if (
        a_source_tmem
        and prologue_raw_mode in ("ldg", "compact_tma")
        and prologue_side == "A"
    ):
        # TMA raw -> SMEM -> TMEM-A stages raw A (4B fp32, 1B int8/fp8, or
        # 0.5B packed int4) directly in sA instead of 2B MMA A (no separate
        # compact_tma buffer).
        raw_stage_bytes = (
            cta_m * (bk // 2)
            if prologue_is_packed_int4
            else cta_m * bk * prologue_raw_itemsize
        )
        stage_bytes += raw_stage_bytes - cta_m * bk * input_dtype_bytes
    elif prologue_raw_mode == "compact_tma":
        if prologue_is_packed_int4:
            stage_bytes += cta_mn * (bk // 2)
        else:
            stage_bytes += cta_mn * bk * prologue_raw_itemsize
    sw128_align_slack = 1024
    if prologue_side_2d_sides:
        sides: Sequence[str] = prologue_side_2d_sides
    else:
        assert not prologue_side_2d_modes or prologue_side in ("A", "B")
        sides = tuple(prologue_side or "A" for _ in prologue_side_2d_modes)
    for sside, smode, sbytes in zip(
        sides,
        prologue_side_2d_modes,
        prologue_side_2d_itemsizes,
        strict=True,
    ):
        side_cta = cta_m if sside == "A" else cta_n
        eff_side_mn = side_cta // coop_n if (sside == "A" and coop_n > 1) else side_cta
        if smode == "sw128":
            stage_bytes += eff_side_mn * bk * input_dtype_bytes
            sw128_align_slack += 1024
        elif smode == "compact_tma":
            stage_bytes += eff_side_mn * bk * sbytes
    if a_source_tmem and a_prologue_k_vec_count > 0:
        stage_bytes += a_prologue_k_vec_count * bk * input_dtype_bytes
        sw128_align_slack += 128 * a_prologue_k_vec_count
    return stage_bytes, sw128_align_slack


def prologue_mbar_smem_bytes(
    ab_stages: int,
    *,
    coop_n: int = 1,
    a_source_tmem: bool = False,
) -> int:
    """128-byte aligned SMEM size of prologue mbarriers (2 per stage, or 3 with
    ``coop_n == 2``, plus ``t_pipe`` barriers on TMEM-A)."""
    mbars_per_stage = 3 if (coop_n > 1 and not a_source_tmem) else 2
    tmem_t_pipe_bytes = 16 * TCGEN05_TMEM_A_STAGES if a_source_tmem else 0
    return ((ab_stages * mbars_per_stage * 8) + tmem_t_pipe_bytes + 127) // 128 * 128


def side_k_extra_smem_bytes(
    *,
    a_side_k_reduction: bool,
    a_side_k_reduction_with_prologue: bool,
    term_count: int,
    post_count: int,
    bm: int,
    cluster_m: int,
    acc_stages: int,
    a_source_tmem: bool = False,
) -> int:
    """Per-CTA SMEM bytes for side K-reduction ``sStats`` handoff columns plus
    ``stats_ready`` / ``stats_empty`` mbarriers."""
    if not a_side_k_reduction:
        return 0
    cta_m = bm // 2 if cluster_m == 2 else bm
    n_posts = max(1, post_count)
    n_terms = max(1, term_count)
    sstats_cols = n_posts * acc_stages + (
        n_terms if a_side_k_reduction_with_prologue and not a_source_tmem else 0
    )
    # Round up to 1024 B because ``tcgen05_sD_ptr`` (alignment=1024) follows
    # ``sStats``, ``stats_{ready,empty}`` mbarriers, and the 4 B stats-cache
    # broadcast flag in SMEM.
    return tcgen05_round_up_smem_bytes(
        cta_m * 4 * sstats_cols + 16 * acc_stages + 16, 1024
    )


def prologue_extra_smem_bytes(
    facts: Tcgen05PipelineSmemFacts,
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    cluster_m: int,
    coop_n: int = 1,
    a_source_tmem: bool = False,
    acc_stages: int = 2,
) -> int:
    """Extra SMEM bytes per CTA for a unified operand-A/B prologue and/or
    side K-reduction (raw compact-TMA ring + side-2D rings + TMEM-A staged
    ``k_vec`` rings + ``sStats`` + mbarriers + SW128 slack)."""
    stage_bytes, align_slack = prologue_stage_and_align_smem_bytes(
        prologue_active=facts.prologue_active,
        prologue_side=facts.prologue_side,
        prologue_raw_mode=facts.prologue_raw_mode,
        prologue_raw_itemsize=facts.prologue_raw_itemsize,
        prologue_is_packed_int4=facts.prologue_is_packed_int4,
        prologue_side_2d_modes=facts.prologue_side_2d_modes,
        prologue_side_2d_itemsizes=facts.prologue_side_2d_itemsizes,
        prologue_side_2d_sides=facts.prologue_side_2d_sides,
        input_dtype_bytes=facts.input_dtype_bytes,
        bm=bm,
        bn=bn,
        bk=bk,
        cluster_m=cluster_m,
        coop_n=coop_n,
        a_source_tmem=a_source_tmem,
        a_prologue_k_vec_count=facts.a_prologue_k_vec_count,
    )
    if not facts.prologue_active and not facts.a_side_k_reduction:
        return 0
    return (
        stage_bytes * ab_stages
        + prologue_mbar_smem_bytes(
            ab_stages, coop_n=coop_n, a_source_tmem=a_source_tmem
        )
        + align_slack
        + side_k_extra_smem_bytes(
            a_side_k_reduction=facts.a_side_k_reduction,
            a_side_k_reduction_with_prologue=facts.a_side_k_reduction_with_prologue,
            term_count=facts.a_side_k_reduction_term_count,
            post_count=facts.a_side_k_reduction_post_count,
            bm=bm,
            cluster_m=cluster_m,
            acc_stages=acc_stages,
            a_source_tmem=a_source_tmem,
        )
    )


def pipeline_smem_bytes(
    facts: Tcgen05PipelineSmemFacts,
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
    acc_stages: int,
    aux_load_placement: str = "post_acc_wait",
    store_mode: str = "normal",
    epi_warps: int = 4,
    aux_load_mode: str = "simt",
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_warp_groups: int = 1,
    epi_subtile_n: int | None = None,
    plain_layout: bool = False,
    epilogue_layout: str = "normal",
    cluster_n: int = 1,
    a_source_tmem: bool = False,
) -> int:
    """Upper-bound the allocations for the static CtaGroup.TWO schedule.

    The 128-row MMA uses a 64-row per-CTA, N-permuted epilogue. Its logical
    element count is the compact store-ring allocation size; the same CuTe
    sizing routine chooses the tile used by device and descriptor codegen.
    The 256-row family takes CuTe's with-source tile unless ``epi_subtile_n``
    pins it (below), and both families use the destination's actual row- or
    column-major layout.
    A staged aux load mode adds one ``aux_stages``-deep ring of epilogue
    subtiles per operand a staged ring carries (``facts.ring_aux_itemsizes``)
    plus its full/empty barriers.  ``epi_warp_groups`` multiplies the C
    stages (each epilogue warp group owns ``c_stages`` stages of the ring,
    ``tcgen05_epi_warp_groups``) and ``epi_subtile_n`` pins the 256-row
    pair's C subtile to ``(128, epi_subtile_n)``: a configured
    ``tcgen05_epi_subtile_n`` (the explicit-tile path), or the plan's own
    (128, 32) subtile of a plain 16-bit store on static full tiles (or the
    aligned-N physical tile with a partial last M tile), which the paired
    caller resolves (the staged aux rings keep the plan's
    with-source subtile, as ``cute_mma`` sizes them). ``plain_layout``: the
    caller proved the plain schedule (a 16-bit 256-row pair storing its
    accumulator alone, nothing beside the AB and C rings), whose arena is
    priced as ptxas lays its allocations out
    (``tcgen05_fixed_smem_overhead_bytes``, measured from the cubins)
    rather than with the flat reserve; callers pricing an aux row stage
    beside it (``dense_aligned_n_plan``'s odd-width check) add that stage's
    1024-byte-aligned footprint explicitly. ``bm=512`` is the M-paired tile: two
    256-row subtiles, each CTA staging an A ring per subtile beside the one
    B ring, its epilogue draining both subtiles through the 256-row pair's
    C ring:

        tcgen05_msub_smem_a = cute.arch.alloc_smem(cutlass.BFloat16, cute.cosize(sA_layout.outer), alignment=128)
    """
    # Non-power-of-two N widths are the aligned-N family's physical tiles;
    # bn > 256 (512 or N-paired aligned-N 288..480) splits into two equal
    # UMMA subtiles sharing each A stage and draining through one subtile's C
    # ring at a time.
    assert (
        bn in (64, 128, 256, 512)
        or (bn % 16 == 0 and 64 < bn < 256)
        or (bn % 32 == 0 and 256 < bn < 512)
    )
    assert bm in (128, 256, 512) and bk in (64, 128, 256)
    assert facts.input_dtype_bytes in (1, 2)
    assert facts.output_dtype_bytes in (1, 2, 4, 8)
    assert ab_stages > 0 and c_stages in (1, 2, 4) and acc_stages in (1, 2)
    assert epi_warp_groups >= 1
    two_cta_m128 = bm == 128
    epi_bn = bn // 2 if bn > 256 else bn
    epi_m, epi_n = tcgen05_priced_epilogue_tile(
        bm=bm,
        bn=epi_bn,
        output_dtype_bytes=facts.output_dtype_bytes,
        output_column_major=facts.output_column_major,
    )
    c_tile_m, c_tile_n = epi_m, epi_n
    if epi_subtile_n is not None and not two_cta_m128:
        # The configured subtile of the 256-row pair: one CTA walks whole
        # 128-lane TMEM datapath tiles of its 128-row half
        # (``strategies.tcgen05_epilogue_subtile_m``).
        c_tile_m, c_tile_n = 128, epi_subtile_n
    ab_bytes = tcgen05_ab_smem_bytes_per_cta(
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_bytes=facts.input_dtype_bytes,
        ab_stages=ab_stages,
        cluster_m=2,
    )
    c_bytes = (
        0
        if facts.no_output_ring
        else tcgen05_c_smem_bytes_per_cta(
            epi_tile_m=c_tile_m,
            epi_tile_n=c_tile_n,
            dtype_bytes=facts.output_dtype_bytes,
            c_stages=c_stages * epi_warp_groups,
        )
        * max(1, facts.output_count)
    )
    # Only the M256+ normal epilogue stages FP32 N-broadcasts and hoisted
    # row-vector subexpressions. The M128 instruction has a 64-row per-CTA
    # epilogue, below the staging and hoisting gate.
    # Direct stores allocate neither rows nor D; retaining D here is a
    # conservative bound and deliberately does not admit deeper direct rings.
    hoist_active = (
        bool(facts.hoisted_rowvec_expr_count)
        and bm >= 256
        and store_mode == "normal"
        and epilogue_layout == "normal"
        and not facts.output_column_major
        and epi_warp_groups == 1
    )
    effective_rows = facts.hoisted_rowvec_remaining_rows if hoist_active else facts.rows
    row_bytes = (
        tcgen05_rowvec_stage_smem_bytes(rows=effective_rows, bn=bn, epi_warps=epi_warps)
        if bm >= 256 and store_mode == "normal" and aux_load_placement == "pre_acc_wait"
        else 0
    )
    hoisted_bytes = (
        facts.hoisted_rowvec_expr_count * tcgen05_round_up_smem_bytes(bn * 4, 128)
        if hoist_active
        else 0
    )
    aux_ring_m, aux_ring_n = (
        (c_tile_m, c_tile_n)
        if aux_load_mode == "epi_tma" and epi_subtile_n is not None
        else (epi_m, epi_n)
    )
    aux_ring_bytes = (
        tcgen05_aux_ring_smem_bytes_per_cta(
            epi_tile_m=aux_ring_m,
            epi_tile_n=aux_ring_n,
            aux_stages=aux_stages,
            ring_itemsizes=facts.ring_aux_itemsizes,
        )
        if aux_load_mode in TCGEN05_AUX_LOAD_MODES_STAGED
        else 0
    )
    # the bm=128 pair's row-reduction hand-off (``exchange_bytes``) plus any
    # column/tile-reduction exchange buffer and 2-CTA sync barriers
    exchange_bytes = facts.exchange_bytes if bm == 128 else 0
    col_exchange_bytes = (
        tcgen05_col_reduction_exchange_bytes(bn, facts.col_reduction_sink_count)
        + TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES
        if facts.has_col_exchange
        else 0
    )
    coop_n = prologue_coop_n_for_shape(
        can_coop_n2=(facts.prologue_can_coop_n2 and not a_source_tmem),
        is_two_cta=True,
        cluster_m=2,
        cluster_n=cluster_n,
        bm=bm,
        bk=bk,
        bn=bn,
        fixed_k=facts.prologue_fixed_k,
    )
    prologue_bytes = prologue_extra_smem_bytes(
        facts,
        bm=bm,
        bn=bn,
        bk=bk,
        ab_stages=ab_stages,
        cluster_m=2,
        coop_n=coop_n,
        a_source_tmem=a_source_tmem,
        acc_stages=acc_stages,
    )
    if plain_layout and not prologue_bytes:
        # bf16 256x224x64 pair, seven AB stages, two (128, 32) C stages:
        # 16 384 (C ring) + 128 (AB barriers) + 215 040 (AB ring) + 44
        # (acc barriers, TMEM cells) = 231 596 B of the 232 448 opt-in,
        # where the flat reserve prices 233 616 and refuses the stage.
        return (
            ab_bytes
            + c_bytes
            + exchange_bytes
            + col_exchange_bytes
            + tcgen05_fixed_smem_overhead_bytes(
                ab_stages=ab_stages, acc_stages=acc_stages, cluster_m=2
            )
        )
    return (
        ab_bytes
        + c_bytes
        + row_bytes
        + hoisted_bytes
        + aux_ring_bytes
        + exchange_bytes
        + col_exchange_bytes
        + prologue_bytes
        + tcgen05_bookkeeping_smem_bytes(ab_stages=ab_stages, acc_stages=acc_stages)
    )


def paired_pipeline_tile_modeled(
    *, bm: int, bn: int, bk: int, c_stages: int, acc_stages: int
) -> bool:
    """The tiles and ring counts ``pipeline_smem_bytes`` prices.

    Non-power-of-two N widths are proved only for the M128 instruction.
    """
    return (
        (bn in (64, 128, 256) or (bm == 128 and bn % 16 == 0 and 64 < bn < 256))
        and bm in (128, 256)
        and bk in (64, 128, 256)
        and c_stages in (2, 4)
        and acc_stages in (1, 2)
    )


def one_cta_pipeline_tile_modeled(
    *, bm: int, bn: int, bk: int, c_stages: int, acc_stages: int
) -> bool:
    """The tiles and ring counts ``one_cta_pipeline_smem_bytes`` prices
    (``c_stages=0`` models direct-store schedules with no C staging ring)."""
    return (
        bm in (64, 128)
        and bn in (16, 32, 64, 128, 256)
        and bk in (32, 64, 128, 256)
        and c_stages in (0, 2, 4)
        and acc_stages in (1, 2)
    )


def one_cta_pipeline_smem_bytes(
    facts: Tcgen05PipelineSmemFacts,
    *,
    bm: int,
    bn: int,
    bk: int,
    ab_stages: int,
    c_stages: int,
    acc_stages: int,
    aux_load_mode: str = "simt",
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_warp_groups: int = 1,
    epi_subtile_n: int | None = None,
    epilogue_layout: str = "normal",
    a_source_tmem: bool = False,
) -> int:
    """Conservative AB + actual-width DEFAULT D + bookkeeping bound.

    SIMT auxiliary loads (post-wait, plus pre-wait register-hoisted rowvec
    loads at bm=64, width<=128) are admitted, so scales need no SMEM.
    Normal callers retain the D-ring charge; passing ``c_stages=0`` omits the
    D ring for direct-store schedules that allocate no C staging buffer
    (``tcgen05_one_cta_cluster_split_k_thread_owned``). The shared DEFAULT
    sizing helper follows the same with-source convention as the
    device/descriptor resolver.
    The model prices one- and two-byte operands (the FP8 persistent pipeline
    and the flat 16-bit launches of an ordered barrier chain run the same
    role-local CtaGroup.ONE schedule).  A staged aux load mode adds one
    ``aux_stages``-deep ring of the DEFAULT epilogue subtile per exact-shape
    auxiliary operand the ring carries (``facts.ring_aux_itemsizes``),
    ``epi_warp_groups`` multiplies the C stages and ``epi_subtile_n`` pins
    the C subtile to ``(min(bm, 128), epi_subtile_n)``
    (``tcgen05_epi_subtile_n``), as the paired model does.  This function
    does not change any legacy one- or two-CTA allocation model.
    """
    # Non-power-of-two N widths are the single-CTA aligned-N family's
    # physical tiles (``dense_aligned_n.one_cta_aligned_n_plan``).
    assert one_cta_pipeline_tile_modeled(
        bm=bm, bn=bn, bk=bk, c_stages=c_stages, acc_stages=acc_stages
    ) or (
        bm in (64, 128)
        and bn % 16 == 0
        and 32 < bn < 256
        and bk in (64, 128)
        and c_stages in (0, 2, 4)
        and acc_stages in (1, 2)
    )
    assert facts.input_dtype_bytes in (1, 2) and facts.output_dtype_bytes in (
        1,
        2,
        4,
        8,
    )
    assert ab_stages > 0 and epi_warp_groups >= 1
    width = facts.output_dtype_bytes * 8
    epi_m, epi_n = tcgen05_default_epilogue_tile_size(
        bm, bn, elem_width_d=width, elem_width_c=width
    )
    c_tile_m, c_tile_n = epi_m, epi_n
    if epi_subtile_n is not None:
        c_tile_m, c_tile_n = min(bm, 128), epi_subtile_n
    aux_ring_m, aux_ring_n = (
        (c_tile_m, c_tile_n)
        if aux_load_mode == "epi_tma" and epi_subtile_n is not None
        else (epi_m, epi_n)
    )
    aux_ring_bytes = (
        tcgen05_aux_ring_smem_bytes_per_cta(
            epi_tile_m=aux_ring_m,
            epi_tile_n=aux_ring_n,
            aux_stages=aux_stages,
            ring_itemsizes=facts.ring_aux_itemsizes,
        )
        if aux_load_mode in TCGEN05_AUX_LOAD_MODES_STAGED
        else 0
    )
    c_bytes = (
        tcgen05_c_smem_bytes_per_cta(
            epi_tile_m=c_tile_m,
            epi_tile_n=c_tile_n,
            dtype_bytes=facts.output_dtype_bytes,
            c_stages=c_stages * epi_warp_groups,
        )
        * max(1, facts.output_count)
        if c_stages
        else 0
    )
    hoisted_bytes = (
        facts.hoisted_rowvec_expr_count * tcgen05_round_up_smem_bytes(bn * 4, 128)
        if facts.hoisted_rowvec_expr_count
        and bm >= 128
        and epilogue_layout == "normal"
        and not facts.output_column_major
        and epi_warp_groups == 1
        else 0
    )
    col_exchange_bytes = (
        tcgen05_col_reduction_exchange_bytes(bn, facts.col_reduction_sink_count)
        if facts.has_col_exchange
        else 0
    )
    prologue_bytes = prologue_extra_smem_bytes(
        facts,
        bm=bm,
        bn=bn,
        bk=bk,
        ab_stages=ab_stages,
        cluster_m=1,
        a_source_tmem=a_source_tmem,
        acc_stages=acc_stages,
    )
    return (
        tcgen05_ab_smem_bytes_per_cta(
            bm=bm,
            bn=bn,
            bk=bk,
            dtype_bytes=facts.input_dtype_bytes,
            ab_stages=ab_stages,
            cluster_m=1,
        )
        + prologue_bytes
        + (0 if facts.no_output_ring else c_bytes)
        + hoisted_bytes
        + aux_ring_bytes
        + col_exchange_bytes
        + tcgen05_bookkeeping_smem_bytes(ab_stages=ab_stages, acc_stages=acc_stages)
    )


@dataclasses.dataclass(frozen=True)
class SmemArena:
    """The per-CTA shared-memory arena of one tcgen05 GEMM launch, one pricer.

    ``cluster_m`` selects the byte model: ``2`` is the static CtaGroup.TWO
    schedule (``pipeline_smem_bytes``: the 128-row MMA's 64-row per-CTA
    epilogue, the 256-row family's FP32 row stages under ``pre_acc_wait``),
    ``1`` the role-local CtaGroup.ONE schedule (``one_cta_pipeline_smem_bytes``:
    the DEFAULT epilogue tile, no row stages, so ``aux_load_placement`` /
    ``store_mode`` / ``epi_warps`` do not change its bytes).  Every ring must
    fit ``facts.capacity_bytes``; ``deepest_ab_stages`` is the one search over
    AB depth the seeds, the repair chain and the validators share.
    """

    facts: Tcgen05PipelineSmemFacts
    cluster_m: int = 2

    def __post_init__(self) -> None:
        assert self.cluster_m in (1, 2), self.cluster_m

    def bytes(
        self,
        *,
        bm: int,
        bn: int,
        bk: int,
        ab_stages: int,
        c_stages: int,
        acc_stages: int,
        aux_load_placement: str = "post_acc_wait",
        store_mode: str = "normal",
        epi_warps: int = 4,
        aux_load_mode: str = "simt",
        aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
        epi_warp_groups: int = 1,
        epi_subtile_n: int | None = None,
        exchange_bytes: int = 0,
        epilogue_layout: str = "normal",
        cluster_n: int = 1,
        a_source_tmem: bool = False,
    ) -> int:
        """Bytes of the launch's rings under this arena's byte model, plus
        ``exchange_bytes`` of allocations beside them (a K-split cluster's
        partial exchange, ``tcgen05_cluster_split_k_exchange_smem_bytes``)."""
        if self.cluster_m == 1:
            return exchange_bytes + one_cta_pipeline_smem_bytes(
                self.facts,
                bm=bm,
                bn=bn,
                bk=bk,
                ab_stages=ab_stages,
                c_stages=c_stages,
                acc_stages=acc_stages,
                aux_load_mode=aux_load_mode,
                aux_stages=aux_stages,
                epi_warp_groups=epi_warp_groups,
                epi_subtile_n=epi_subtile_n,
                epilogue_layout=epilogue_layout,
                a_source_tmem=a_source_tmem,
            )
        return exchange_bytes + pipeline_smem_bytes(
            self.facts,
            bm=bm,
            bn=bn,
            bk=bk,
            ab_stages=ab_stages,
            c_stages=c_stages,
            acc_stages=acc_stages,
            aux_load_placement=aux_load_placement,
            store_mode=store_mode,
            epi_warps=epi_warps,
            aux_load_mode=aux_load_mode,
            aux_stages=aux_stages,
            epi_warp_groups=epi_warp_groups,
            epi_subtile_n=epi_subtile_n,
            epilogue_layout=epilogue_layout,
            cluster_n=cluster_n,
            a_source_tmem=a_source_tmem,
        )

    def deepest_ab_stages(
        self,
        *,
        bm: int,
        bn: int,
        bk: int,
        c_stages: int,
        acc_stages: int,
        max_stages: int = TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
        aux_load_placement: str = "post_acc_wait",
        store_mode: str = "normal",
        epi_warps: int = 4,
        aux_load_mode: str = "simt",
        aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
        epi_warp_groups: int = 1,
        epi_subtile_n: int | None = None,
        exchange_bytes: int = 0,
        epilogue_layout: str = "normal",
        cluster_n: int = 1,
        a_source_tmem: bool = False,
    ) -> int:
        """Deepest AB ring in ``1..max_stages`` that fits the capacity, else 0.

        The epilogue and accumulator rings are the caller's; only the AB
        depth is searched.
        """
        return deepest_fitting_ab_stages(
            lambda stages: self.bytes(
                bm=bm,
                bn=bn,
                bk=bk,
                ab_stages=stages,
                c_stages=c_stages,
                acc_stages=acc_stages,
                aux_load_placement=aux_load_placement,
                store_mode=store_mode,
                epi_warps=epi_warps,
                aux_load_mode=aux_load_mode,
                aux_stages=aux_stages,
                epi_warp_groups=epi_warp_groups,
                epi_subtile_n=epi_subtile_n,
                exchange_bytes=exchange_bytes,
                epilogue_layout=epilogue_layout,
                cluster_n=cluster_n,
                a_source_tmem=a_source_tmem,
            ),
            self.facts.capacity_bytes,
            max_stages=max_stages,
        )


def max_pipeline_ab_stages(
    facts: Tcgen05PipelineSmemFacts,
    *,
    bm: int,
    bn: int,
    bk: int,
    c_stages: int,
    acc_stages: int,
    cluster_m: int = 2,
    cluster_n: int = 1,
    max_stages: int = TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
    aux_load_placement: str = "post_acc_wait",
    store_mode: str = "normal",
    epi_warps: int = 4,
    aux_load_mode: str = "simt",
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_warp_groups: int = 1,
    epi_subtile_n: int | None = None,
    exchange_bytes: int = 0,
    epilogue_layout: str = "normal",
    a_source_tmem: bool = False,
) -> int:
    """Fill shared memory without changing the epilogue or accumulator ring.

    ``SmemArena(facts, cluster_m).deepest_ab_stages`` by another name: the
    paired byte model unless ``cluster_m=1`` selects the one-CTA model.
    """
    return SmemArena(facts, cluster_m).deepest_ab_stages(
        bm=bm,
        bn=bn,
        bk=bk,
        c_stages=c_stages,
        acc_stages=acc_stages,
        max_stages=max_stages,
        aux_load_placement=aux_load_placement,
        store_mode=store_mode,
        epi_warps=epi_warps,
        aux_load_mode=aux_load_mode,
        aux_stages=aux_stages,
        epi_warp_groups=epi_warp_groups,
        epi_subtile_n=epi_subtile_n,
        exchange_bytes=exchange_bytes,
        epilogue_layout=epilogue_layout,
        cluster_n=cluster_n,
        a_source_tmem=a_source_tmem,
    )


def max_one_cta_pipeline_ab_stages(
    facts: Tcgen05PipelineSmemFacts,
    *,
    bm: int,
    bn: int,
    bk: int,
    c_stages: int,
    acc_stages: int,
    max_stages: int = TCGEN05_SMEM_AWARE_MAX_AB_STAGES,
    aux_load_mode: str = "simt",
    aux_stages: int = TCGEN05_AUX_STAGE_COUNT_DEFAULT,
    epi_warp_groups: int = 1,
    epi_subtile_n: int | None = None,
    epilogue_layout: str = "normal",
) -> int:
    """Deepest AB ring in ``1..max_stages`` the one-CTA launch fits, else 0.

    The one-CTA model's historical name for ``max_pipeline_ab_stages(...,
    cluster_m=1)``.
    """
    return max_pipeline_ab_stages(
        facts,
        bm=bm,
        bn=bn,
        bk=bk,
        c_stages=c_stages,
        acc_stages=acc_stages,
        cluster_m=1,
        max_stages=max_stages,
        aux_load_mode=aux_load_mode,
        aux_stages=aux_stages,
        epi_warp_groups=epi_warp_groups,
        epi_subtile_n=epi_subtile_n,
        epilogue_layout=epilogue_layout,
    )
