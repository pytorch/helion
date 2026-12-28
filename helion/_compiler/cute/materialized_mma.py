"""Native MMA search for independently launched materialized regions."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ..active_blocks import active_block_ids
from . import target_facts
from .materialized_fission_codegen import _region_graph_ids
from .pipeline_smem import Tcgen05PipelineSmemFacts
from .register_loads import host_storages_may_alias
from .state import cute_env_state
from .tcgen05_config import smem
from .tcgen05_config import surface
from .tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypeAlias

    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from .cute_mma import _CuteMmaNode
    from .tcgen05.search_plan import CuteTcgen05SearchPlan
    from .tcgen05.search_plan import _CuteTcgen05SearchPlanningResult

    _Placed: TypeAlias = dict[int, tuple[_CuteMmaNode, CuteTcgen05SearchPlan]]


def _mma_operand_cone(node: torch.fx.Node) -> frozenset[torch.fx.Node]:
    """The nodes ``node`` consumes, transitively, within its graph."""
    cone: set[torch.fx.Node] = set()
    stack = [node]
    while stack:
        for operand in stack.pop().all_input_nodes:
            if operand not in cone:
                cone.add(operand)
                stack.append(operand)
    return frozenset(cone)


def _rank1_broadcast_view(node: torch.fx.Node) -> bool:
    """Whether ``node`` makes a rank-1 vector a column or a row of the tile
    through a subscript, unsqueeze or reshape with a singleton axis,
    such as ``b[tile_m].reshape([tile_m, 1])``. The epilogue chain reads
    this view as its broadcast leaf
    (the swap-AB linear's bias column, ``cute_epilogue``'s colvec form)."""
    from .cute_epilogue import _mask_base_from_broadcast

    for axis in (0, 1):
        base = _mask_base_from_broadcast(node, data_axis=axis)
        if base is not None:
            value = base.meta.get("val")
            return isinstance(value, torch.Tensor) and value.ndim == 1
    return False


def _plain_gemm_region_loops(
    graphs: Sequence[GraphInfo],
    node: torch.fx.Node,
    stores: set[torch.fx.Node],
    *,
    admitted: frozenset[torch.fx.Node] = frozenset(),
    extra_matmuls: frozenset[torch.fx.Node] = frozenset(),
) -> int | None:
    """Count the loops of a region holding nothing beside one GEMM's work.

    Admits the matmul ``node``, the stores in ``stores`` (its proved epilogue
    chains), the ``admitted`` nodes (the matmul's operand cone, whose layout
    ops the candidate analysis proved), tile and loop plumbing, loads, pure
    pointwise math and rank-1 broadcast views (``_rank1_broadcast_view``);
    any other op -- a store the matmul does not reach,
    an atomic, a reduction, a collective, an unknown lowering -- returns
    ``None``.  The tcgen05 region codegen runs only the matmul's fused
    epilogue per element, so anything else in the region would fail there
    (or borrow the pipeline's budget).
    """
    from ...language import _tracing_ops
    from ...language import creation_ops
    from ...language import memory_ops
    from ...language import tile_ops

    scalar_ops = {
        _tracing_ops._host_tensor,
        _tracing_ops._get_symnode,
        _tracing_ops._new_var,
        _tracing_ops._phi,
        _tracing_ops._for_loop,
        creation_ops.full,
        tile_ops.tile_index,
        tile_ops.tile_begin,
        tile_ops.tile_end,
        tile_ops.tile_id,
        operator.getitem,
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.mod,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        torch.ops.aten.sym_size.int,
        memory_ops.load,
    }
    loops = 0
    for info in graphs:
        for other in info.graph.nodes:
            if (
                other.op in ("placeholder", "output")
                or other is node
                or other in extra_matmuls
            ):
                continue
            if other.op != "call_function":
                return None
            if other.target is memory_ops.store:
                if other not in stores:
                    return None
            elif other.target in scalar_ops:
                loops += other.target is _tracing_ops._for_loop
            elif other in admitted or _rank1_broadcast_view(other):
                continue
            elif not (
                isinstance(other.target, torch._ops.OpOverload)
                and torch.Tag.pointwise in other.target.tags
                and not other.target._schema.is_mutable
                and torch.Tag.nondeterministic_seeded not in other.target.tags
                and not other.is_impure()
            ):
                return None
    return loops


def _paired_region_smem_facts(
    candidate: _CuteMmaNode,
    node: torch.fx.Node,
    graphs: Sequence[GraphInfo],
    *,
    capacity_bytes: int,
) -> Tcgen05PipelineSmemFacts | None:
    """Prove the complete region has only AB, ACC and two output rings.

    The later typed fanout proof establishes shared arithmetic and ownership.
    This separate whole-region check excludes allocations unrelated to that
    pair: an extra store, reduction, collective or unknown lowering cannot
    borrow the pair's shared-memory budget.
    """
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .cute_mma import _tcgen05_tma_matrix_major

    operands = candidate.operands
    if (
        capacity_bytes <= 0
        or operands.has_leading_passthrough
        or operands.lhs.source_fake.ndim != 2
        or operands.rhs.source_fake.ndim != 2
        or operands.lhs.source_fake.dtype not in (torch.float16, torch.bfloat16)
        or operands.rhs.source_fake.dtype != operands.lhs.source_fake.dtype
        or operands.lhs.matrix_major != "row"
        or operands.rhs.matrix_major not in ("row", "col")
        or candidate.requires_accumulator_seed
    ):
        return None
    # The accumulator's two stores; a store of epilogue inputs alone is not
    # the family's.
    chains = analyze_tcgen05_matmul_store_chains(graphs, node, adopt_aux_only=False)
    if chains is None or len(chains) != 2:
        return None
    stores = {store for store, _chain in chains}
    if _plain_gemm_region_loops(graphs, node, stores) != 1:
        return None
    for store in stores:
        output_node = store.args[0]
        if not isinstance(output_node, torch.fx.Node):
            return None
        output = output_node.meta["val"]
        if (
            not isinstance(output, torch.Tensor)
            or output.ndim != 2
            or output.dtype not in (torch.float16, torch.bfloat16)
            or _tcgen05_tma_matrix_major(output) != "row"
        ):
            return None
    return Tcgen05PipelineSmemFacts(
        operands.lhs.source_fake.dtype.itemsize, 2, capacity_bytes
    )


def _region_output_tma_legal(
    env: CompileEnvironment,
    node: torch.fx.Node,
    graphs: Sequence[GraphInfo],
    *,
    output_column_major: bool = False,
    transposed: bool = False,
) -> bool:
    """Whether every store of the launch's accumulator may take the TMA store:
    a TensorMap over each destination matching the launch's output major
    (``cute_mma._tcgen05_tma_destination_is_legal``, which the launch's
    render checks again). A root 91 elements wide into ``torch.empty``
    (182-byte rows) has none."""
    from .cute_mma import _tcgen05_tma_destination_is_legal
    from .cute_mma import _trace_mma_to_stores

    stores = _trace_mma_to_stores(node, list(graphs))
    return stores is not None and all(
        _tcgen05_tma_destination_is_legal(
            env,
            store,
            output_column_major=output_column_major,
            transposed=transposed,
        )
        for store in stores
    )


def _region_row_operands(
    node: torch.fx.Node, graphs: Sequence[GraphInfo]
) -> tuple[tuple[torch.dtype, int | None], ...]:
    """The dtype and extent of each N-broadcast row the launch's store chains
    load, in chain order, boolean masks (which never stage) left out.
    The extent is the one the store lowering reads (the host row's length):
    the partial-output body stages a row in shared memory only where it is
    whole 128-bit copies (``cute_epilogue.rowvec_aux_stage_copy_elems``)."""
    from .aux_tensor import _step_host_tensor
    from .aux_tensor import analyze_tcgen05_matmul_store_chains

    rows: list[tuple[torch.dtype, int | None]] = []
    chains = analyze_tcgen05_matmul_store_chains(graphs, node, adopt_aux_only=False)
    for _store, chain in chains or ():
        for leaf in chain.auxiliary_tensor_loads:
            host = _step_host_tensor(leaf)[1]
            if leaf.broadcast_axis != 1 or host.dtype == torch.bool:
                continue
            extent = host.shape[-1]
            rows.append((host.dtype, extent if isinstance(extent, int) else None))
    return tuple(rows)


def _place_region_candidates(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    regions: Sequence[frozenset[int]],
    candidates: Sequence[tuple[_CuteMmaNode, torch.Tensor, CuteTcgen05SearchPlan]],
    *,
    allow_batched: bool = False,
    allow_k_parts: bool = False,
) -> tuple[_Placed, set[int]] | None:
    """Assign each proved candidate to the one separately launched root it lives in.

    Every admitted contraction is a plain, static fp16/bf16 GEMM whose output
    tile is exactly its root's grid and whose three axes are its own; two
    candidates in one root, a shared axis, or a small-N operand declines the
    whole surface, as does a batched operand unless ``allow_batched`` (an
    ordered chain's launches: one batch per tile on the leading axis).  A
    matrix GEMM's operand tiles are rank 2; a batched GEMM's A tile is rank 2
    where a scalar index takes the batch (``x[tile_b.begin, tile_m, tile_k]``)
    and rank 3 in helion.inductor's form (``x[tile_b, tile_m, tile_k]`` under
    ``torch.baddbmm``), the batch tile leading, against a B tile of the same
    form or a matrix every batch entry shares.
    """
    graph_ids = {id(info.graph): info.graph_id for info in device_ir.graphs}
    placed: _Placed = {}
    occupied: set[int] = set()
    for candidate, lhs, plan in candidates:
        operands = candidate.operands
        k_parts = candidate.k_parts
        k_block_id = (
            k_parts.primary_k_block_id if k_parts is not None else operands.k_block_id
        )
        all_k_ids = (
            tuple(part.k_block_id for part in k_parts.parts)
            if k_parts is not None
            else (k_block_id,)
        )
        axes = (operands.m_block_id, operands.n_block_id, *all_k_ids)
        graph_id = graph_ids.get(id(candidate.lhs.graph))
        owners = [i for i, region in enumerate(regions) if graph_id in region]
        # A batched GEMM's leading batch axis (one batch per tile, its block
        # pinned to 1) is the third axis of its launch's scheduler.
        batch = (
            operands.leading_passthrough_block_id
            if operands.has_leading_passthrough
            else None
        )
        expected_grid = (
            (*operands.output_block_ids[:-2], operands.n_block_id, operands.m_block_id)
            if operands.swapped
            else operands.output_block_ids
        )
        if (
            len(owners) != 1
            or owners[0] in placed
            or lhs.ndim not in ((2, 3) if batch is not None else (2,))
            or (
                operands.has_leading_passthrough
                and (batch is None or not allow_batched)
            )
            or (k_parts is not None and (not allow_k_parts or batch is not None))
            or operands.lhs.source_fake.dtype not in (torch.float16, torch.bfloat16)
            or operands.rhs.source_fake.dtype != operands.lhs.source_fake.dtype
            or tuple(device_ir.grid_block_ids[owners[0]]) != expected_grid
            or len(set(axes)) != len(axes)
            or occupied.intersection(axes)
            or plan.is_small_n
            or any(
                value is None for value in (plan.static_m, plan.static_n, plan.static_k)
            )
        ):
            return None
        placed[owners[0]] = (candidate, plan)
        occupied.update(axes)
        if batch is not None and batch in env.config_spec.block_sizes.valid_block_ids():
            occupied.add(batch)
    return placed, occupied


def _register_region_dense_facts(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    regions: Sequence[frozenset[int]],
    placed: _Placed,
) -> None:
    """Each independent root's dense-GEMM facts, as its own launch would
    prove them (``analyze_region_native_gemm``): the aligned-N family of
    that root in their merged launch (``_dense_aligned_n_plan``'s
    ``region``)."""
    from .dense_gemm import prove_dense_gemm_facts
    from .tcgen05_schedule_facts import analyze_region_native_gemm

    state = env.config_spec._cute_tcgen05_config
    state.materialized_dense_gemm_facts = tuple(
        None
        if placed[index][0].k_parts is not None
        else prove_dense_gemm_facts(
            analyze_region_native_gemm(
                env,
                device_ir,
                [info for info in device_ir.graphs if info.graph_id in regions[index]],
                shape,
                (
                    placed[index][0].operands.m_block_id,
                    placed[index][0].operands.n_block_id,
                    placed[index][0].operands.k_block_id,
                ),
            )
        )
        for index, shape in zip(
            sorted(placed), state.materialized_matmul_shapes, strict=True
        )
    )


def _static_batch(env: CompileEnvironment, candidate: _CuteMmaNode) -> int:
    """The batch of a GEMM launch: 1 for a matrix, 0 when it is not static."""
    block_id = candidate.operands.leading_passthrough_block_id
    if block_id is None:
        return 1
    size = env.block_sizes[block_id].size
    return size if isinstance(size, int) and not isinstance(size, bool) else 0


def _register_region_mma_search(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    regions: Sequence[frozenset[int]],
    placed: _Placed,
    *,
    mma_nodes: dict[int, torch.fx.Node],
    allow_persistent: bool,
    reason: str,
    region_pid_types: bool = False,
) -> None:
    """Publish one tile triple, shape and pipeline budget per GEMM launch.

    ``region_pid_types`` marks an ordered chain (barrier phases, or
    independent GEMM roots launched once per root): its launches are flat,
    and ``tcgen05_region_pid_types`` may run the GEMM launches as static
    persistent pipelines, two-CTA or one-CTA (``CuteTcgen05Config``).
    """
    from .pipeline_smem import analyze_pipeline_smem_facts
    from .tcgen05.search_plan import _cuda_num_sms_or_zero

    spec = env.config_spec
    state = spec._cute_tcgen05_config
    state.region_pid_type_search_enabled = region_pid_types
    state.device_sm_count = _cuda_num_sms_or_zero(
        placed[min(placed)][0].operands.lhs.source_fake.device
    )
    indices = sorted(placed)
    state.materialized_matmul_shapes = tuple(
        (
            cast("int", plan.static_m),
            cast("int", plan.static_n),
            cast("int", plan.static_k),
        )
        for _candidate, plan in (placed[index] for index in indices)
    )
    # The batch of a batched launch (its leading axis, one batch per tile),
    # 1 for a matrix, 0 when the batch is not static.
    state.materialized_matmul_batches = tuple(
        _static_batch(env, candidate)
        for candidate, _plan in (placed[i] for i in indices)
    )
    state.materialized_matmul_has_leading_passthrough = tuple(
        candidate.operands.leading_passthrough_block_id is not None
        for candidate, _plan in (placed[i] for i in indices)
    )
    state.materialized_matmul_k_parts = tuple(
        len(candidate.k_parts.parts) if candidate.k_parts is not None else 1
        for candidate, _plan in (placed[i] for i in indices)
    )
    state.materialized_matmul_k_part_sizes = tuple(
        tuple(part.k_size for part in candidate.k_parts.parts)
        if candidate.k_parts is not None
        else (cast("int", plan.static_k),)
        for candidate, plan in (placed[i] for i in indices)
    )
    state.materialized_matmul_k_totals = tuple(
        sum(sizes) for sizes in state.materialized_matmul_k_part_sizes
    )
    # Preserve ordinary single-output facts; complete shared-fanout validation
    # later accounts for its second ring from the typed paired-store proof.
    facts = []
    pair_budget_facts = []
    output_tma_legal = []
    row_operands = []
    for index in indices:
        candidate, _plan = placed[index]
        capacity = target_facts.per_cta_smem_capacity_bytes(
            candidate.operands.lhs.source_fake.device
        )
        region_graphs = [
            info for info in device_ir.graphs if info.graph_id in regions[index]
        ]
        sixteen_bit_chain = region_pid_types and (
            candidate.operands.lhs.source_fake.dtype in (torch.float16, torch.bfloat16)
        )
        fact = analyze_pipeline_smem_facts(
            candidate,
            mma_nodes[id(candidate)],
            region_graphs,
            capacity_bytes=capacity,
            allow_leading_passthrough=region_pid_types,
            # 16-bit bias rows of an ordered chain's launches: the region's
            # stage limit prices their ``pre_acc_wait`` row stage
            # (``_materialized_paired_stage_limits``) ...
            allow_broadcasts=sixteen_bit_chain,
            # ... and bias columns, read in place (``b[tile_n][:, None]``,
            # the swap-AB linear's)
            allow_columns=sixteen_bit_chain,
        )
        facts.append(fact)
        pair_budget_facts.append(
            _paired_region_smem_facts(
                candidate,
                mma_nodes[id(candidate)],
                region_graphs,
                capacity_bytes=capacity,
            )
        )
        output_tma_legal.append(
            _region_output_tma_legal(
                env,
                mma_nodes[id(candidate)],
                region_graphs,
                output_column_major=candidate.output_column_major,
                transposed=(
                    candidate.operands.swapped
                    or (
                        candidate.output_store_analysis is not None
                        and candidate.output_store_analysis.store_transposed
                    )
                ),
            )
        )
        row_operands.append(
            _region_row_operands(mma_nodes[id(candidate)], region_graphs)
        )
    state.materialized_pipeline_facts = tuple(facts)
    state.materialized_pair_budget_facts = tuple(pair_budget_facts)
    state.materialized_output_tma_legal = tuple(output_tma_legal)
    state.materialized_row_operands = tuple(row_operands)

    spec.tcgen05.search_enabled = True
    state.materialized_matmul_block_ids = tuple(
        (
            candidate.operands.m_block_id,
            candidate.operands.n_block_id,
            candidate.k_parts.primary_k_block_id
            if candidate.k_parts is not None
            else candidate.operands.k_block_id,
        )
        for candidate, _plan in (placed[index] for index in indices)
    )
    state.materialized_matmul_region_indices = tuple(indices)
    # Existing one-CTA seeds remain unchanged. Optional paired fanout schedules
    # use the complete independent region budgets and strict full-tile guards.
    surface.narrow_autotune_to_validated_configs(
        spec.tcgen05,
        allow_persistent_pid_types=allow_persistent,
        reason=reason,
    )
    for candidate, plan in placed.values():
        operands = candidate.operands
        primary_k_id = (
            candidate.k_parts.primary_k_block_id
            if candidate.k_parts is not None
            else operands.k_block_id
        )
        for block_id, minimum, maximum in (
            (operands.m_block_id, plan.min_search_m, min(plan.max_search_m, 256)),
            (operands.n_block_id, plan.min_search_n, plan.max_search_n),
            (primary_k_id, plan.mma_k, plan.max_search_k),
        ):
            env.block_sizes[block_id].update_min_block(minimum, allow_flattened=True)
            env.block_sizes[block_id].update_max_block(maximum)


def enable_materialized_mma_search(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    planning_results: Sequence[_CuteTcgen05SearchPlanningResult],
    candidates: Sequence[tuple[_CuteMmaNode, torch.Tensor, CuteTcgen05SearchPlan]],
    *,
    mma_nodes: dict[int, torch.fx.Node],
) -> bool:
    """Admit independent tile axes and proven pipeline budgets per launch.

    The ordinary native-MMA planner has already proved each candidate. A
    fission plan additionally proves that these roots execute as separate
    device functions, so their distinct matrix axes do not need to agree.
    Single-matrix projection rules stay disabled: no one region's shape may
    silently determine another region's cluster or shared-memory layout.
    """
    fission = cute_env_state(env).fission_plan
    if (
        fission is None
        or len(candidates) != fission.region_count
        or fission.region_count < 2
        or not all(result.guards_complete for result in planning_results)
    ):
        return False
    regions = [
        _region_graph_ids(device_ir.graphs, root_id) for root_id in device_ir.root_ids
    ]
    placement = _place_region_candidates(env, device_ir, regions, candidates)
    if placement is None:
        return False
    placed, occupied = placement
    if len(placed) != len(regions):
        return False
    spec = env.config_spec
    if set(spec.block_sizes.valid_block_ids()) != occupied:
        return False
    allow_persistent = all(
        plan.static_m is not None
        and plan.static_n is not None
        and plan.static_k is not None
        and plan.static_m % min(plan.max_search_m, 128) == 0
        and plan.static_n % plan.max_search_n == 0
        and plan.static_k % plan.max_search_k == 0
        for _candidate, plan in placed.values()
    )
    _register_region_mma_search(
        env,
        device_ir,
        regions,
        placed,
        mma_nodes=mma_nodes,
        allow_persistent=allow_persistent,
        reason="independent materialized CuTe MMA regions",
    )
    return True


def _region_store_and_load_tensors(
    region_graphs: Sequence[GraphInfo],
    *,
    mma_load_part_by_node: dict[torch.fx.Node, int],
    num_parts: int,
) -> (
    tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[list[torch.Tensor]],
        list[torch.Tensor],
    ]
    | None
):
    """Collect host tensors written and read by one GEMM region.

    Returns ``(writes, reads_all, reads_by_part, reads_non_mma)``, or ``None``
    if any memory effect cannot be attributed to a host tensor via the
    allowlisted ``memory_ops.load`` / ``memory_ops.store`` ops (for example
    atomics, distributed/inline-asm/PDL/quantized ops, prefetch, mutable aten
    ops, or dynamic indirect targets).
    """
    disallowed_modules = frozenset(
        {
            "helion.language.atomic_ops",
            "helion.language.distributed_ops",
            "helion.language.inline_asm_ops",
            "helion.language.inline_triton_ops",
            "helion.language.pdl_ops",
        }
    )
    writes: list[torch.Tensor] = []
    reads_all: list[torch.Tensor] = []
    reads_by_part: list[list[torch.Tensor]] = [[] for _ in range(num_parts)]
    reads_non_mma: list[torch.Tensor] = []

    def _tensor_of(node: torch.fx.Node) -> torch.Tensor | None:
        target = node.args[0] if node.args else None
        val = target.meta.get("val") if isinstance(target, torch.fx.Node) else None
        return val if isinstance(val, torch.Tensor) else None

    for info in region_graphs:
        host_tensor_nodes = {
            node
            for node in info.graph.nodes
            if node.op == "call_function" and node.target is _tracing_ops._host_tensor
        }
        for node in info.graph.nodes:
            if node.op != "call_function" or node in host_tensor_nodes:
                continue
            target_mod = getattr(node.target, "__module__", "")
            if target_mod in disallowed_modules or (
                isinstance(node.target, torch._ops.OpOverload)
                and node.target._schema.is_mutable
            ):
                return None
            if node.target is memory_ops.store:
                tensor = _tensor_of(node)
                if tensor is None:
                    return None
                writes.append(tensor)
            elif node.target is memory_ops.load:
                tensor = _tensor_of(node)
                if tensor is None:
                    return None
                reads_all.append(tensor)
                part_idx = mma_load_part_by_node.get(node)
                if part_idx is not None:
                    reads_by_part[part_idx].append(tensor)
                else:
                    reads_non_mma.append(tensor)
            elif any(inp in host_tensor_nodes for inp in node.all_input_nodes):
                # Allowlist: any other call directly consuming a host tensor
                # (e.g. memory_ops.prefetch, quantized_ops, custom memory ops)
                # has unmodeled memory effects — decline merging.
                return None
    return writes, reads_all, reads_by_part, reads_non_mma


def _analyze_region_phase_deps(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    regions: Sequence[frozenset[int]],
    placed: _Placed,
) -> tuple[tuple[int, int, int], ...] | None:
    """Prove exact ``(producer, consumer, dep_part)`` edges across an all-GEMM
    ``hl.barrier()`` chain via ``host_storages_may_alias``.

    Declines if any phase has unproved memory effects, multi-member or batched
    leading-passthrough GEMMs, or a consumer load outside the TMA-polled MMA
    A/B operand loads (such as an epilogue aux load) that may alias a producer.
    """
    if len(placed) != len(regions) or len(regions) < 2:
        return None
    writes: list[list[torch.Tensor]] = []
    reads_all: list[list[torch.Tensor]] = []
    reads_by_part: list[list[list[torch.Tensor]]] = []
    reads_non_mma: list[list[torch.Tensor]] = []
    for index, region in enumerate(regions):
        candidate, _plan = placed[index]
        if candidate.member_chains or candidate.operands.has_leading_passthrough:
            return None
        region_graphs = [info for info in device_ir.graphs if info.graph_id in region]
        mma_load_part: dict[torch.fx.Node, int] = {}
        if candidate.k_parts is not None:
            for p, part in enumerate(candidate.k_parts.parts):
                mma_load_part[part.operands.lhs.load] = p
                mma_load_part[part.operands.rhs.load] = p
            num_parts = len(candidate.k_parts.parts)
        else:
            mma_load_part[candidate.operands.lhs.load] = 0
            mma_load_part[candidate.operands.rhs.load] = 0
            num_parts = 1
        effects = _region_store_and_load_tensors(
            region_graphs,
            mma_load_part_by_node=mma_load_part,
            num_parts=num_parts,
        )
        if effects is None:
            return None
        w, r_all, r_parts, r_non_mma = effects
        writes.append(w)
        reads_all.append(r_all)
        reads_by_part.append(r_parts)
        reads_non_mma.append(r_non_mma)

    def _may_overlap(
        left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]
    ) -> bool:
        return any(host_storages_may_alias(env, a, b) for a in left for b in right)

    deps: list[tuple[int, int, int]] = []
    for d in range(len(regions)):
        for s in range(d + 1, len(regions)):
            if _may_overlap(writes[d], reads_non_mma[s]):
                return None
            if _may_overlap(writes[s], reads_all[d]) or _may_overlap(
                writes[s], writes[d]
            ):
                deps.append((d, s, 0))
                continue
            if _may_overlap(writes[d], reads_all[s]):
                dep_part = 0
                for p, part_reads in enumerate(reads_by_part[s]):
                    if _may_overlap(writes[d], part_reads):
                        dep_part = p
                        break
                deps.append((d, s, dep_part))
    return tuple(deps)


def enable_phase_mma_search(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    planning_results: Sequence[_CuteTcgen05SearchPlanningResult],
    candidates: Sequence[tuple[_CuteMmaNode, torch.Tensor, CuteTcgen05SearchPlan]],
    *,
    mma_nodes: dict[int, torch.fx.Node],
) -> bool:
    """Admit one native contraction per ``hl.barrier()`` phase launched in
    order, or per root of a kernel whose roots are independent GEMMs.

    Explicit barrier phases lower to ordered per-phase launches under
    ``pid_type="flat"`` (``generate_ordered_phases``): the same separate
    device functions a materialized fission plan produces, so every GEMM phase
    may own its own tile triple, pipeline budget and seeds.  Phases without a
    matmul keep the ordinary SIMT lowering and its layout knobs
    (``cute_pointwise_region_block_ids``).  The single persistent launch
    cannot host the tcgen05 pipeline; enabling this surface makes the
    multi-root planning veto the persistent pid types, leaving the ordered
    launches.  Within the flat chain, ``tcgen05_region_pid_types`` may run
    individual GEMM launches as a static persistent pipeline of the
    standalone single-GEMM surface, two-CTA or, on the narrow tiles no CTA
    pair runs, one-CTA (``CuteTcgen05Config``), each with
    its own complete allocation proof and ring depth, and the flat launches
    keep the one-CTA pipeline at the depth their tile fits.  One GEMM phase
    beside plain phases is a chain of this kind as well: planned per phase
    it gets the per-launch pid types and the plain phases their layout
    knobs, which the standalone single-GEMM surface (a flat-only, cluster-
    less launch of a multi-root kernel) cannot offer.  Independent roots
    (``ordered_phases.independent_roots``: no barrier, every cross-root access
    pair involving a write either on distinct storage or on provably disjoint
    static slices of one storage) lower the same way, one launch per root,
    when every root is a GEMM; beside a matmul-free root they keep the one
    shared launch of the root dispatch.  Anything unproven declines (the
    caller falls back to that standalone surface) and the SIMT lowering
    stays.
    """
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .ordered_phases import independent_roots
    from .ordered_phases import independent_roots_supported
    from .ordered_phases import ordered_phases_supported

    host = device_ir.host_function
    spec = env.config_spec
    if (
        cute_env_state(env).fission_plan is not None
        or host is None
        or len(device_ir.root_ids) < 2
        or "flat" not in spec.allowed_pid_types
        or not candidates
        or not all(result.guards_complete for result in planning_results)
        or any(
            candidate.operands.prologue is not None
            for candidate, _lhs, _plan in candidates
        )
    ):
        return False
    independent = independent_roots(device_ir)
    if independent:
        if not independent_roots_supported(host, device_ir):
            return False
    elif (
        not env.has_barrier
        or len(device_ir.phases) != len(device_ir.root_ids)
        or not ordered_phases_supported(host, device_ir)
    ):
        return False
    regions = [
        _region_graph_ids(device_ir.graphs, root_id) for root_id in device_ir.root_ids
    ]
    placement = _place_region_candidates(
        env, device_ir, regions, candidates, allow_batched=True, allow_k_parts=True
    )
    if placement is None:
        return False
    placed, occupied = placement
    if not placed:
        return False
    if independent and len(placed) != len(regions):
        # Independent roots beside a matmul-free root keep their one shared
        # launch (the root dispatch): planned per root they would take a
        # launch each, and only GEMM launches merge back into one.
        return False
    # A GEMM phase holds exactly its admitted matmul and its three axes, every
    # store its result reaches is a chain the tcgen05 epilogue splices, and
    # nothing else runs beside the matmul (the single-GEMM surface fails
    # loudly at codegen instead; here the SIMT lowering is the live
    # alternative, so an unsupported epilogue or side store declines).
    # A plain phase holds no matmul at all (an unadmitted one would take the
    # SIMT fallback whose lane-loop suppression the pointwise layout knobs
    # cannot see) and none of the GEMM axes.
    matmul_targets = _matmul_targets()
    plain_block_ids: set[int] = set()
    plain_grids: list[tuple[int, ...]] = []
    for index, region in enumerate(regions):
        region_graphs = [info for info in device_ir.graphs if info.graph_id in region]
        matmuls = _matmul_nodes(region_graphs, matmul_targets)
        active = active_block_ids(region_graphs, device_ir.grid_block_ids[index], env)
        if index in placed:
            candidate, _plan = placed[index]
            operands = candidate.operands
            mma_node = mma_nodes[id(candidate)]
            k_parts = candidate.k_parts
            if k_parts is not None:
                axes = {
                    operands.m_block_id,
                    operands.n_block_id,
                    *(part.k_block_id for part in k_parts.parts),
                }
                expected_matmuls = [part.dot_node for part in k_parts.parts]
                matmuls_ok = len(matmuls) == len(expected_matmuls) and set(
                    matmuls
                ) == set(expected_matmuls)
                admitted_nodes: frozenset[torch.fx.Node] = frozenset().union(
                    *(_mma_operand_cone(part.dot_node) for part in k_parts.parts)
                )
                extra_matmuls = k_parts.absorbed_dots
            else:
                axes = {operands.m_block_id, operands.n_block_id, operands.k_block_id}
                if operands.leading_passthrough_block_id is not None:
                    axes.add(operands.leading_passthrough_block_id)
                matmuls_ok = matmuls == [mma_node]
                admitted_nodes = _mma_operand_cone(mma_node)
                extra_matmuls = frozenset()
            if not matmuls_ok or active not in (
                axes,
                axes - {operands.leading_passthrough_block_id},
            ):
                return False
            chains = analyze_tcgen05_matmul_store_chains(
                region_graphs, mma_node, adopt_aux_only=False
            )
            # Every store the matmul reaches is a spliceable chain, and the
            # phase holds nothing else: an independent store (or any other
            # op) beside a collective matmul has no tcgen05 lowering in a
            # phase (only a single-region epilogue adopts a store of
            # epilogue inputs alone).
            if chains is None or (
                _plain_gemm_region_loops(
                    region_graphs,
                    mma_node,
                    {store for store, _chain in chains},
                    admitted=admitted_nodes,
                    extra_matmuls=extra_matmuls,
                )
                is None
            ):
                return False
        else:
            if matmuls or active & occupied:
                return False
            plain_block_ids.update(active)
            plain_grids.append(tuple(device_ir.grid_block_ids[index]))
    if set(spec.block_sizes.valid_block_ids()) != occupied | plain_block_ids:
        return False
    _register_region_mma_search(
        env,
        device_ir,
        regions,
        placed,
        mma_nodes=mma_nodes,
        allow_persistent=False,
        reason="independent CuTe MMA barrier phases",
        region_pid_types=True,
    )
    state = spec._cute_tcgen05_config
    phase_deps: tuple[tuple[int, int, int], ...] | None = None
    if not independent and len(placed) == len(regions) >= 2:
        phase_deps = _analyze_region_phase_deps(env, device_ir, regions, placed)
    mergeable = independent or phase_deps is not None
    state.region_merge_search_enabled = mergeable
    state.region_phase_deps = phase_deps or ()
    if independent:
        _register_region_dense_facts(env, device_ir, regions, placed)
    if mergeable and surface.region_pid_type_choices(state) is not None:
        # A merged launch runs every root on one tile, so a root narrower or
        # shorter than that tile computes padding on the persistent region
        # pipeline: its loads zero-fill and its last tile's stores clip, on
        # the TMA store or predicated copies
        # (``smem._materialized_paired_stage_limits``).  For M, a plain 16-bit
        # unbatched root over whole 512-row M tiles (``plan.max_search_m ==
        # 512``, ``smem.region_m_pair_root_eligible``) may also reach the
        # 512-row M-paired tile.  A block size the user bounded keeps its
        # range, and ``region_overshoot_ceilings`` records the pre-raise
        # ceiling (at most 256) so flat launches stay capped
        # (``repair._clamp_flat_region_overshoot``).
        for region, index in enumerate(state.materialized_matmul_region_indices):
            candidate, plan = placed[index]
            m_ceiling = (
                2 * TCGEN05_TWO_CTA_BLOCK_M
                if (
                    plan.max_search_m == 2 * TCGEN05_TWO_CTA_BLOCK_M
                    and smem.region_m_pair_root_eligible(state, region)
                )
                else TCGEN05_TWO_CTA_BLOCK_M
            )
            for block_id, ceiling in (
                (candidate.operands.m_block_id, m_ceiling),
                (candidate.operands.n_block_id, TCGEN05_TWO_CTA_BLOCK_M),
            ):
                block = spec.block_sizes.block_id_lookup(block_id)
                if block.registered_bounds is not None or (
                    block.structural_pin is not None
                ):
                    continue
                state.region_overshoot_ceilings[block_id] = block.max_size
                block.allow_overshoot(ceiling)
    _publish_plain_phases(env, device_ir, plain_block_ids, plain_grids)
    return True


def _matmul_targets() -> tuple[object, ...]:
    from .aux_tensor import _TCGEN05_AUX_DETECTOR_MMA_TARGETS

    return (
        *_TCGEN05_AUX_DETECTOR_MMA_TARGETS,
        torch.ops.aten.mm.dtype,
        torch.ops.aten.addmm.dtype,
        torch.ops.aten.bmm.dtype,
        torch.ops.aten.baddbmm.dtype,
    )


def _matmul_nodes(
    region_graphs: Sequence[GraphInfo], matmul_targets: tuple[object, ...]
) -> list[torch.fx.Node]:
    return [
        node
        for info in region_graphs
        for node in info.graph.nodes
        if node.op == "call_function" and node.target in matmul_targets
    ]


def _publish_plain_phases(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    plain_block_ids: set[int],
    plain_grids: Sequence[tuple[int, ...]],
) -> None:
    """Keep the SIMT layout knobs of separately launched matmul-free phases."""
    spec = env.config_spec
    spec.cute_pointwise_region_block_ids = frozenset(plain_block_ids)
    # An axis reused by another phase keeps the shared search floor.
    spec.cute_pointwise_region_grid_groups = tuple(
        grid
        for grid in plain_grids
        if all(
            sum(block_id in other for other in device_ir.grid_block_ids) == 1
            for block_id in grid
        )
    )


def register_plain_barrier_phases(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Publish the matmul-free phases of a native-GEMM barrier chain.

    The single-GEMM tcgen05 surface (``enable_cute_tcgen05_search``) narrows an
    ``hl.barrier()`` kernel to ``pid_type="flat"``, whose ordered per-phase
    launches (``generate_ordered_phases``) give every phase its own device
    function.  A phase without any matmul then runs the ordinary SIMT lowering
    alone, so its ``num_threads`` / ``cute_vector_widths`` /
    ``cute_lane_layouts`` knobs apply exactly as they do to a materialized
    fission plan's pointwise region: the grid vectorizer admits the phase's
    axes (``cute_pointwise_region_block_ids``) and the knobs join the tcgen05
    search surface.  Phases that hold a matmul, or share an axis with one,
    stay as they are.  Returns whether any phase was published.
    """
    from .ordered_phases import ordered_phases_supported

    host = device_ir.host_function
    spec = env.config_spec
    if (
        cute_env_state(env).fission_plan is not None
        or host is None
        or not env.has_barrier
        or len(device_ir.root_ids) < 2
        or len(device_ir.phases) != len(device_ir.root_ids)
        or spec.cute_pointwise_region_block_ids
        or tuple(spec.allowed_pid_types) != ("flat",)
        or not ordered_phases_supported(host, device_ir)
    ):
        return False
    regions = [
        _region_graph_ids(device_ir.graphs, root_id) for root_id in device_ir.root_ids
    ]
    matmul_targets = _matmul_targets()
    phases: list[tuple[frozenset[int], bool]] = []
    for index, region in enumerate(regions):
        region_graphs = [info for info in device_ir.graphs if info.graph_id in region]
        active = active_block_ids(region_graphs, device_ir.grid_block_ids[index], env)
        phases.append((active, bool(_matmul_nodes(region_graphs, matmul_targets))))
    occupied = {
        block_id for active, has_matmul in phases if has_matmul for block_id in active
    }
    plain_block_ids: set[int] = set()
    plain_grids: list[tuple[int, ...]] = []
    for index, (active, has_matmul) in enumerate(phases):
        if has_matmul or active & occupied:
            continue
        plain_block_ids.update(active)
        plain_grids.append(tuple(device_ir.grid_block_ids[index]))
    if not plain_block_ids:
        return False
    _publish_plain_phases(env, device_ir, plain_block_ids, plain_grids)
    return True
