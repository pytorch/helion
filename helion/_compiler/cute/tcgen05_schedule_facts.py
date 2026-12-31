"""Prove additional dense schedules after native MMA analysis finishes."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

import torch

from .epilogue_fanout import prove_paired_fanout
from .pipeline_smem import has_other_store
from .state import cute_env_state
from .tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from .tcgen05_constants import TCGEN05_TWO_CTA_MAX_K_TILES
from .tcgen05_constants import TCGEN05_WHOLE_K_TILE_MIN
from .tcgen05_constants import tcgen05_role_local_schedule

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .cute_mma import _CuteMmaNode


@dataclass(frozen=True)
class Tcgen05FullTileScheduleFacts:
    """One native, aligned, rank-two MMA with a supported single epilogue.

    Shape order is M, N, K. These are compile-time extents, not runtime hints.
    The proof excludes extra stores, reductions, grouped operands, and source-C
    rings. Broadcast and scalar epilogues use the existing direct load protocol.
    """

    block_ids: tuple[int, int, int]
    shape: tuple[int, int, int]
    dtype: torch.dtype
    rhs_k_major: bool = False
    # False for an M-major (column-major) A, e.g. ``x.T @ grad`` in a matmul
    # backward: the UMMA smem descriptor takes it directly
    # (``make_smem_layout_a(is_k_major=False)``), so the full-tile and
    # paired families apply; the proofs that read A through the K-major
    # partial-tile TMA protocol (N-edge clusters, fp8 K tails) stay K-major.
    lhs_k_major: bool = True


def n_edge_cluster_schedule_defaults() -> dict[str, object]:
    """The unsplit, direct-aux protocol for the additional N-edge family.

    The AB-load and MMA warp counts are left to the strategy's defaults.
    """
    return {
        **tcgen05_role_local_schedule(
            without=("tcgen05_warp_spec_ab_load_warps", "tcgen05_warp_spec_mma_warps")
        ),
        "tcgen05_cta_group": "auto",
        "tcgen05_l2_swizzle_size": 1,
        "l2_groupings": [1],
        "tcgen05_aux_load_mode": "simt",
    }


def n_edge_cluster_geometry_supported(
    facts: Tcgen05FullTileScheduleFacts, tile: tuple[int, int, int]
) -> bool:
    """Prove real tile origins for every peer in a partial-N 2x2 cluster.

    K-major B is required by the existing role-local partial-N TMA proof.
    Padded, entirely invalid peers need a different participation protocol.
    """
    if facts.dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        return False
    if (
        not facts.rhs_k_major
        or not facts.lhs_k_major
        or any(type(value) is not int or value <= 0 for value in (*facts.shape, *tile))
    ):
        return False
    m, n, k = facts.shape
    bm, bn, bk = tile
    return (
        bm == 256
        and bn in (128, 256)
        and bk in (64, 128)
        and m % bm == 0
        and k % bk == 0
        and k // bk <= TCGEN05_TWO_CTA_MAX_K_TILES
        and n % bn != 0
        and ((n + bn - 1) // bn) % 2 == 0
    )


def n_edge_cluster_schedule_supported(
    facts: Tcgen05FullTileScheduleFacts,
    tile: tuple[int, int, int],
    config: Mapping[str, object],
) -> bool:
    """Shared codegen/search admission; never permit a per-CTA phase split."""
    return (
        n_edge_cluster_geometry_supported(facts, tile)
        and type(config.get("tcgen05_cluster_m")) is int
        and type(config.get("tcgen05_cluster_n")) is int
        and config.get("tcgen05_cluster_m") == config.get("tcgen05_cluster_n") == 2
        and config.get("pid_type") in ("persistent_blocked", "persistent_interleaved")
        and all(
            config.get(key, value) == value
            for key, value in n_edge_cluster_schedule_defaults().items()
        )
    )


def full_tile_schedule_supported(
    facts: Tcgen05FullTileScheduleFacts,
    tile: tuple[int, int, int],
    *,
    cluster_m: int,
    cluster_n: int,
) -> bool:
    """Shared legality predicate for registration, seeds and normalization.

    Admit only exact tiles and the existing automatic instruction families.
    In particular this proof does not admit padded clusters or any K/M/N tail.
    """
    if facts.dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        return False
    if type(cluster_m) is not int or type(cluster_n) is not int or cluster_n != 1:
        return False
    bm, bn, bk = tile
    k_atom = 32 if facts.dtype == torch.float8_e4m3fn else 16
    if (
        any(type(value) is not int or value <= 0 for value in (*facts.shape, *tile))
        or bn not in (16, 32, 64, 128, 256)
        or bk not in (k_atom, 32, 64, 128, 256)
        or any(extent % value for extent, value in zip(facts.shape, tile, strict=True))
        or facts.shape[2] // bk > TCGEN05_TWO_CTA_MAX_K_TILES
    ):
        return False
    if cluster_m == 1:
        return bm in (64, 128)
    if cluster_m == 2:
        return (
            bn in (128, 256)
            and (bm == 256 or (bm == 128 and facts.dtype == torch.float8_e4m3fn))
        ) or (
            facts.dtype == torch.float8_e4m3fn
            and (bm, bn, bk) in ((128, 64, 256), (256, 64, 128))
        )
    return False


def paired_k_tail_schedule_supported(
    facts: Tcgen05FullTileScheduleFacts,
    tile: tuple[int, int, int],
    *,
    cluster_m: int,
    cluster_n: int,
) -> bool:
    """Admit the existing paired TMA zero-fill protocol with full M/N tiles.

    Every issued K tile starts inside the allocation; the descriptor zero-fills
    only its final partial box. Keep a partial first tile, output fringes and
    multicast clusters outside this proof.
    """
    if (
        facts.dtype != torch.float8_e4m3fn
        or not facts.rhs_k_major
        or not facts.lhs_k_major
        or type(cluster_m) is not int
        or type(cluster_n) is not int
        or (cluster_m, cluster_n) != (2, 1)
        or any(type(value) is not int or value <= 0 for value in (*facts.shape, *tile))
    ):
        return False
    m, n, k = facts.shape
    bm, bn, bk = tile
    return (
        bm in (128, 256)
        and bn in (128, 256)
        and bk in (64, 128, 256)
        and m % bm == 0
        and n % bn == 0
        and k > bk
        and k % bk != 0
        and (k + bk - 1) // bk <= TCGEN05_TWO_CTA_MAX_K_TILES
    )


def native_tma_schedule_supported(
    facts: Tcgen05FullTileScheduleFacts,
    tile: tuple[int, int, int],
    *,
    cluster_m: int,
    cluster_n: int,
) -> bool:
    """Shared search admission for exact tiles and proved paired K tails."""
    return full_tile_schedule_supported(
        facts, tile, cluster_m=cluster_m, cluster_n=cluster_n
    ) or paired_k_tail_schedule_supported(
        facts, tile, cluster_m=cluster_m, cluster_n=cluster_n
    )


@dataclass(frozen=True)
class NativeGemm:
    """The kernel's only native MMA, analyzed once for every schedule proof.

    The MMA is the single tcgen05 candidate of one device function, with
    compile-time M, N, K extents and exactly one store, fed by its analyzed
    epilogue chain.
    """

    axes: tuple[int, int, int]
    shape: tuple[int, int, int]
    candidate: _CuteMmaNode
    chain: Tcgen05UnaryEpilogueChain
    output: torch.Tensor
    # A store ring the allocation proofs can price completely: one unfissioned
    # function without atomics, and a TMA-legal destination -- fresh, or a
    # kernel argument the kernel never reads -- written by the plain
    # (non-fragment) epilogue.
    owns_output_ring: bool
    # The row-reduction sinks' hand-off on the bm=128 CTA pair
    # (``TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES`` per sink).
    exchange_bytes: int = 0
    # Each row-reduction sink's partial columns
    # (``tcgen05.row_reduction.row_reduction_sink_partials``).
    row_reduction_partials: tuple[int | None, ...] = ()
    node: torch.fx.Node | None = None
    # Whether the destination also passes TMA-store legality transposed
    # (for the optional ``tcgen05_swap_ab`` aligned-N pair orientation).
    transposed_output_ring: bool = False
    # Additional output store chains of a proved shared-C-ring fanout
    # (``epilogue_fanout.prove_paired_fanout``); empty for single-output GEMMs.
    extra_chains: tuple[Tcgen05UnaryEpilogueChain, ...] = ()
    # Number of TMA outputs sharing the single C ring (1 for single-output GEMMs).
    output_count: int = 1
    # Widest stored element size across all outputs sharing the C ring (0 =>
    # ``output.dtype.itemsize``).
    max_output_itemsize: int = 0


def _tensor_base(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor._base is None else tensor._base


def _tensor_is_loaded(graphs: Sequence[GraphInfo], tensor: torch.Tensor) -> bool:
    """Whether any device graph loads from ``tensor`` or a view sharing its base."""
    from ...language import memory_ops

    base = _tensor_base(tensor)
    return any(
        node.op == "call_function"
        and node.target is memory_ops.load
        and isinstance(node.args[0], torch.fx.Node)
        and isinstance(source := node.args[0].meta.get("val"), torch.Tensor)
        and _tensor_base(source) is base
        for graph in graphs
        for node in graph.graph.nodes
    )


def _sm107_dense_pair(gemm: NativeGemm) -> bool:
    """The plain BF16 pair whose search can also tile the transposed product.

    On SM107 a physical width of 224 can fill the last wave better than 256.
    Require whole tiles in the original orientation. The aligned-N planner
    separately proves the clipped edge of each physical tile it proposes.
    """
    facts = prove_full_tile_schedule_facts(gemm, output_dtypes=(torch.bfloat16,))
    return (
        facts is not None
        and facts.dtype == torch.bfloat16
        and gemm.owns_output_ring
        and not gemm.chain.steps
        and not gemm.row_reduction_partials
        and gemm.candidate.k_parts is None
        and facts.lhs_k_major
        and not facts.rhs_k_major
        and not gemm.candidate.output_column_major
        and tuple(gemm.output.shape) == facts.shape[:2]
        and full_tile_schedule_supported(
            facts,
            (
                TCGEN05_TWO_CTA_BLOCK_M,
                TCGEN05_TWO_CTA_BLOCK_N,
                TCGEN05_WHOLE_K_TILE_MIN,
            ),
            cluster_m=2,
            cluster_n=1,
        )
    )


def analyze_native_gemm(
    env: CompileEnvironment, device_ir: DeviceIR
) -> NativeGemm | None:
    """Use the same native operand and epilogue proofs as generated code."""
    state = env.config_spec._cute_tcgen05_config
    shape = state.matmul_compile_time_static_extents
    axes = state.matmul_block_ids
    # Local imports avoid a circular import through
    # tcgen05_config -> one_cta_pipeline -> tcgen05_schedule_facts -> device_ir.
    from .materialized_fission import MaterializedFissionPlan
    from .materialized_fission_codegen import stage1_graphs_and_reduction_block_ids

    fission = cute_env_state(env).fission_plan
    is_row_stats_fission = isinstance(fission, MaterializedFissionPlan) and bool(
        fission.row_stats_region_indices
    )
    capability = env.config_spec.target_device_capability
    if (
        not state.search_enabled
        or device_ir.host_function is None
        or capability not in ((10, 0), (10, 3), (10, 7))
        or (
            capability == (10, 7)
            and (
                fission is not None
                or not env.settings.static_shapes
                or state.matmul_input_dtype != torch.bfloat16
            )
        )
        or shape is None
        or any(type(value) is not int or value <= 0 for value in shape)
        or axes is None
        or not state.matmul_operands_tma_provable
        or state.materialized_matmul_block_ids
    ):
        return None
    if is_row_stats_fission:
        assert fission is not None
        stage1 = stage1_graphs_and_reduction_block_ids(device_ir, fission)
        if stage1 is None:
            return None
        target_graphs, stage1_red_bids = stage1
        if stage1_red_bids - {axes[2]}:
            return None
        owns_output_ring = True
    else:
        if len(device_ir.root_ids) != 1 or env.config_spec.reduction_block_ids - {
            axes[2]
        }:
            return None
        target_graphs = device_ir.graphs
        owns_output_ring = fission is None
    gemm = _analyze_native_gemm_in(
        env,
        device_ir,
        target_graphs,
        cast("tuple[int, int, int]", shape),
        axes,
        owns_output_ring=owns_output_ring,
        allow_swapped_grid=is_row_stats_fission,
    )
    if capability == (10, 7) and gemm is not None and not _sm107_dense_pair(gemm):
        return None
    return gemm


def analyze_region_native_gemm(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    shape: tuple[int, int, int],
    axes: tuple[int, int, int],
) -> NativeGemm | None:
    """``analyze_native_gemm`` for one GEMM launch of a materialized chain of
    independent roots (``materialized_matmul_block_ids``): the proofs over
    the launch's own ``graphs``, its ``shape`` and ``axes``.  Its output is
    the launch's own (an independent root's output is stored by that root
    alone and read by no other, ``_tensor_is_loaded``), so the C ring is
    its own as in a standalone GEMM."""
    if (
        device_ir.host_function is None
        or env.config_spec.target_device_capability not in ((10, 0), (10, 3))
        or any(type(value) is not int or value <= 0 for value in shape)
    ):
        return None
    return _analyze_native_gemm_in(
        env, device_ir, graphs, shape, axes, owns_output_ring=True
    )


def _analyze_native_gemm_in(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    shape: tuple[int, int, int],
    axes: tuple[int, int, int],
    *,
    owns_output_ring: bool,
    allow_swapped_grid: bool = False,
) -> NativeGemm | None:
    """The native GEMM of ``graphs`` (its one MMA node), ``owns_output_ring``
    false where the launch shares a materialized chain's outputs."""
    from ..compile_environment import CompileEnvironment
    from .aux_tensor import _output_tensor_from_store_node
    from .aux_tensor import _tcgen05_aux_detector_mma_nodes
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .cute_mma import _host_function_tma_proof_scope
    from .cute_mma import _tcgen05_tma_destination_is_legal
    from .cute_mma import analyze_cute_mma_node
    from .promote_output_axis import _fresh_tensors
    from .tcgen05.row_reduction import row_reduction_sink_partials
    from .tcgen05.row_reduction import tcgen05_row_reduction_sinks

    host = device_ir.host_function
    assert host is not None
    nodes = _tcgen05_aux_detector_mma_nodes(graphs)
    k_parts_anchor: torch.fx.Node | None = None
    if len(nodes) > 1:
        with ExitStack() as kstack:
            if CompileEnvironment.has_current():
                assert CompileEnvironment.current() is env
            else:
                kstack.enter_context(env)
            kstack.enter_context(host)
            node_set = set(nodes)
            for n in nodes:
                cand_k = analyze_cute_mma_node(n, device_ir=device_ir)
                if (
                    cand_k is not None
                    and cand_k.k_parts is not None
                    and cand_k.k_parts.anchor_dot is n
                    and ({n} | set(cand_k.k_parts.absorbed_dots)) == node_set
                ):
                    k_parts_anchor = n
                    break
        if k_parts_anchor is not None:
            nodes = [k_parts_anchor]
    if len(nodes) != 1:
        return None
    (node,) = nodes
    with ExitStack() as stack:
        if CompileEnvironment.has_current():
            assert CompileEnvironment.current() is env
        else:
            stack.enter_context(env)
        stack.enter_context(host)
        candidate = analyze_cute_mma_node(node, device_ir=device_ir)
        if candidate is None or (
            candidate.requires_accumulator_seed
            and not (
                k_parts_anchor is not None
                and candidate.k_parts is not None
                and candidate.k_parts.anchor_dot is node
            )
        ):
            return None
        grid_key = (
            candidate.operands.grid_block_ids
            if allow_swapped_grid
            else candidate.operands.output_block_ids
        )
        if grid_key not in {tuple(ids) for ids in device_ir.grid_block_ids}:
            return None
        if (
            k_parts_anchor is not None
            and candidate.k_parts is not None
            and candidate.k_parts.anchor_dot is node
        ):
            shape = (
                shape[0],
                shape[1],
                sum(part.k_size for part in candidate.k_parts.parts),
            )
        stores = analyze_tcgen05_matmul_store_chains(graphs, node)
        if not stores:
            return None
        extra_chains: tuple[Tcgen05UnaryEpilogueChain, ...] = ()
        output_count = 1
        max_output_itemsize = 0
        ring_sharing: frozenset[torch.fx.Node] = frozenset()
        fresh = _fresh_tensors(host, integer_metadata_calls=True)
        if len(stores) > 1:
            store_nodes = tuple(s for s, _ in stores)
            fanout_plan = prove_paired_fanout(env, host, graphs, store_nodes, {node})
            if fanout_plan is None or candidate.output_column_major:
                return None
            # Secondary outputs that introduce their own 1-D row-vector loads
            # are rejected by partial-N SMEM row staging in ``store_epilogue``;
            # keep those outside dense aligned-N admission.
            for idx in range(1, len(stores)):
                live_suffix = {
                    leaf.load_node
                    for step in fanout_plan.chains[idx].steps[
                        fanout_plan.prefix_steps :
                    ]
                    for leaf in step.operands
                }
                if any(
                    leaf.broadcast_axis == 1 and leaf.load_node in live_suffix
                    for leaf in stores[idx][1].auxiliary_tensor_loads
                ):
                    return None
            # Verify every output of the shared fanout is a valid fresh or
            # read-never argument tensor matching the primary output shape.
            extra_outputs: list[torch.Tensor] = []
            for extra_store in store_nodes[1:]:
                extra_out = _output_tensor_from_store_node(extra_store)
                if extra_out is None:
                    return None
                extra_outputs.append(extra_out)
            extra_chains = tuple(c for _, c in stores[1:])
            output_count = len(stores)
            max_output_itemsize = max(out.element_size() for out in extra_outputs)
            ring_sharing = frozenset(store_nodes[1:])
        else:
            extra_outputs = []
        store, chain = stores[0]
        output = _output_tensor_from_store_node(store)
        # Another output outside the proved shared C ring would add a store
        # ring that no allocation proof prices.
        if output is None or has_other_store(
            graphs, store, node, ring_sharing=ring_sharing
        ):
            return None
        all_outputs = (output, *extra_outputs)
        if any(tuple(out.shape) != tuple(output.shape) for out in extra_outputs):
            return None
        owns_output_ring = (
            owns_output_ring
            and not device_ir.has_atomic_ops()
            and not candidate.requires_fragment_epilogue
            and all(
                out in fresh
                or (
                    env.tensor_input_source(out) is not None
                    and not _tensor_is_loaded(device_ir.graphs, out)
                )
                for out in all_outputs
            )
        )
        transposed_output_ring = False
        if owns_output_ring:
            # An argument destination's alignment is the bound kernel's
            # specialization, recorded after seed registration: prove it as
            # the direct-entry seed gate does, over the active runtime
            # arguments.
            is_store_transposed = (
                candidate.output_store_analysis is not None
                and candidate.output_store_analysis.store_transposed
            )
            with _host_function_tma_proof_scope(env, host):
                owns_output_ring = all(
                    _tcgen05_tma_destination_is_legal(
                        env,
                        s,
                        output_column_major=candidate.output_column_major,
                        transposed=candidate.operands.swapped or is_store_transposed,
                    )
                    for s, _ in stores
                )
                if (
                    owns_output_ring
                    and output_count == 1
                    and not candidate.operands.swapped
                    and not is_store_transposed
                ):
                    transposed_output_ring = _tcgen05_tma_destination_is_legal(
                        env,
                        store,
                        output_column_major=not candidate.output_column_major,
                        transposed=True,
                    )
        # The sinks as codegen finds them: inside the host function, whose
        # storage proofs decide them, and the environment, whose recorded
        # helper calls give their partial columns.
        sinks = tcgen05_row_reduction_sinks(graphs, node)
        partials = row_reduction_sink_partials(sinks)
    return NativeGemm(
        axes,
        shape,
        candidate,
        chain,
        output,
        owns_output_ring,
        exchange_bytes=TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
        * sum(1 for sink in sinks if sink.axis == 1),
        row_reduction_partials=partials,
        node=node,
        transposed_output_ring=transposed_output_ring,
        extra_chains=extra_chains,
        output_count=output_count,
        max_output_itemsize=max(max_output_itemsize, output.dtype.itemsize),
    )


def prove_full_tile_schedule_facts(
    gemm: NativeGemm | None,
    *,
    output_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16),
    leading_batch: bool = False,
    exact_shape_aux: bool = False,
    allow_shared_fanout: bool = False,
) -> Tcgen05FullTileScheduleFacts | None:
    """Admit one aligned rank-two MMA with a supported single epilogue
    storing one of ``output_dtypes``. ``leading_batch`` admits instead one
    leading batch axis in front of each operand and of the output (the
    split-K workspace producer's partition axis: its ``[P, M, chunk]`` and
    ``[P, chunk, N]`` views into ``[P, M, N]`` partials), each matrix of the
    batch the rank-two MMA the facts describe. ``exact_shape_aux`` also
    admits auxiliary loads of the output's own shape (``broadcast_axis``
    None: a residual), which the dense facts read
    (``dense_gemm.prove_dense_gemm_facts``); the full-tile schedule families
    take broadcast operands only. ``allow_shared_fanout`` also admits a proved
    multi-output epilogue sharing one C ring."""
    if gemm is None or (gemm.output_count > 1 and not allow_shared_fanout):
        return None
    operands = gemm.candidate.operands
    rank = 3 if leading_batch else 2
    all_chains = (gemm.chain, *gemm.extra_chains)
    if (
        operands.has_leading_passthrough is not leading_batch
        or (operands.m_block_id, operands.n_block_id, operands.k_block_id) != gemm.axes
        or operands.lhs.source_fake.ndim != rank
        or operands.rhs.source_fake.ndim != rank
        or operands.lhs.source_fake.dtype
        not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
        or operands.rhs.source_fake.dtype != operands.lhs.source_fake.dtype
        or operands.lhs.matrix_major not in ("row", "col")
        or operands.rhs.matrix_major not in ("row", "col")
        # A 16-bit operand may be read transposed in the kernel (nn.Linear's
        # ``w[tile_n, tile_k].T``: source order (1, 0), the only permutation
        # ``_analyze_mma_operand`` admits, and only of a rank-2 operand). Its
        # logical majors (``matrix_major``) are the facts', as for the
        # host-transposed view ``w.T``. An FP8 one stays out: its pipeline
        # SMEM facts (``analyze_pipeline_smem_facts``) refuse a source order,
        # so it would take the schedules without the one-CTA pipeline's
        # accounting its twin has.
        or (
            (
                operands.lhs.source_to_logical_order is not None
                or operands.rhs.source_to_logical_order is not None
            )
            and operands.lhs.source_fake.dtype not in (torch.float16, torch.bfloat16)
        )
        or operands.rhs.rhs_is_grouped
        or any(
            leaf.broadcast_axis
            not in ((None, 0, 1, 2) if exact_shape_aux else (0, 1, 2))
            for c in all_chains
            for leaf in c.auxiliary_tensor_loads
        )
        # (the batch's epilogue reads nothing beside its accumulator)
        or (leading_batch and any(bool(c.auxiliary_tensor_loads) for c in all_chains))
        or gemm.output.ndim != rank
        or gemm.output.dtype not in output_dtypes
    ):
        return None
    return Tcgen05FullTileScheduleFacts(
        gemm.axes,
        gemm.shape,
        operands.lhs.source_fake.dtype,
        rhs_k_major=operands.rhs.matrix_major == "col",
        lhs_k_major=operands.lhs.matrix_major == "row",
    )
