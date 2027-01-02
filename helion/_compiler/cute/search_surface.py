"""CuTe autotune search-surface registration during device-IR lowering.

Role: analysis (knob registration at device-IR time).  Nothing here rewrites a graph; every
function reads the lowered ``DeviceIR`` and widens or narrows the
``ConfigSpec`` (knob families, pid types, block-id slots) or records the
runtime specializations the CuTe emitters key their caches on.

``CuteBackend.register_search_surface`` runs :func:`register_search_surface`
once after reduction rolling; it detects the flash, gated-flash and tcgen05
GEMM shapes (through the attention matchers and the MMA analyzer) and enables
their knob families.  The smaller per-position registrations below are
dispatched from ``ir_passes.rewrite_device_ir`` at the stage each held when
it was inlined in ``helion/_compiler/device_ir.py`` (``lower_to_device_ir``
and ``DeviceIR.register_rollable_reductions``); their relative order against
the core steps is part of the search-surface identity and must not move.
"""

from __future__ import annotations

from collections import defaultdict
import dataclasses
import logging
import operator
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import sympy
import torch

from ... import exc
from ...autotuner.config_fragment import EnumFragment
from ...autotuner.config_spec import CuteLaneLayoutSpec
from ...autotuner.config_spec import CuteReductionReloadSpec
from ...autotuner.config_spec import CuteVectorWidthSpec
from ...autotuner.config_spec import NumThreadsSpec
from ...language import memory_ops
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..fx_side_effects import is_impure_node
from ..inductor_lowering import ReductionLowering
from . import target_facts
from .analysis.elementwise_kernel import computes_each_element
from .analysis.elementwise_kernel import slices_in_packets
from .autotune.flash_surface import enable_cute_flash_gated_search
from .autotune.flash_surface import enable_cute_flash_search
from .cute_simt_gemv import simt_gemv_prologue_b_cast_facts
from .packet_scans import packet_scan_blocks
from .reduction_lanes import WARP_THREADS
from .state import CuteSearchFacts
from .state import cute_env_state
from .tcgen05.row_reduction import sink_uses_col_exchange
from .tcgen05.row_reduction import tcgen05_row_reduction_sinks
from .tcgen05.search_plan import _tensor_tma_aligned
from .tcgen05.tile_factor import analyze_tcgen05_tile_factor
from .tcgen05.tile_factor import bind_tile_factor_to_block_source
from .tcgen05.tmem_a_xform import tmem_a_kvec_tma_eligible_count
from .tcgen05_config import facts
from .tcgen05_config import seeds
from .tcgen05_constants import TCGEN05_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION
from .tcgen05_constants import TCGEN05_SPLIT_K_DEFAULT_MIN_K_TILES
from .tcgen05_constants import TCGEN05_SPLIT_K_DEFAULT_TILE

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Sequence

    from ...autotuner.config_spec import BlockSizeSpec
    from ...autotuner.config_spec import ConfigSpec
    from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..device_ir_analysis import DeviceIRAnalysis
    from ..host_function import HostFunction
    from .carried_fold import CarriedFold
    from .cute_mma import _CuteMmaNode
    from .radix_store import RadixStoreLayout
    from .tcgen05.search_plan import CuteTcgen05SearchPlan
    from .tcgen05.search_plan import _CuteTcgen05SearchPlanningResult


def _cute_tcgen05_operands_tma_aligned(
    device_ir: DeviceIR,
    node: torch.fx.Node,
    candidate: _CuteMmaNode,
    *,
    outputs: bool = True,
) -> bool:
    """Whether the host A/B operand tensors and, with ``outputs``, every output tensor
    traced from ``node`` have 16-byte-aligned strides and storage offsets (base
    pointer alignment is verified by ``host_function_matmul_operands_tma_provable``
    once bound facts are registered)."""
    from .cute_mma import _trace_mma_to_stores
    from .tcgen05.search_plan import _tensor_tma_aligned

    stores = _trace_mma_to_stores(node, device_ir.graphs)
    if not stores:
        return False
    operands = candidate.operands
    prologue = operands.prologue
    a_no_tma = (
        prologue is not None
        and prologue.side == "A"
        and prologue.skips_standard_tma_proof
    )
    b_no_tma = (
        prologue is not None
        and prologue.side == "B"
        and prologue.skips_standard_tma_proof
    )
    tensors: list[torch.Tensor] = []
    for skip, source_fake in (
        (a_no_tma, operands.lhs.source_fake),
        (b_no_tma, operands.rhs.source_fake),
    ):
        if skip:
            continue
        if not isinstance(source_fake, torch.Tensor):
            return False
        tensors.append(source_fake)
    for store in stores if outputs else ():
        source = store.args[0] if store.args else None
        value = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        if not isinstance(value, torch.Tensor):
            return False
        tensors.append(value)
    return all(_tensor_tma_aligned(t) for t in tensors)


def _cute_tcgen05_output_store_facts(
    device_ir: DeviceIR, node: torch.fx.Node
) -> tuple[int | None, int]:
    """``(output dtype width, store count)`` of one MMA, for the SMEM fit estimate."""
    from .cute_mma import _trace_mma_to_stores

    # The adopted stores of epilogue inputs alone own C rings too.
    stores = _trace_mma_to_stores(node, device_ir.graphs)
    if not stores:
        return None, 1
    widths: list[int] = []
    for store in stores:
        source = store.args[0] if store.args else None
        value = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        if isinstance(value, torch.Tensor):
            widths.append(value.dtype.itemsize)
    if not widths:
        return None, 1
    return max(widths), len(stores)


def _side_effect_reads_a_tile(
    device_ir: DeviceIR,
    matmul: torch.fx.Node,
    *,
    ignored_if_nodes: frozenset[torch.fx.Node] = frozenset(),
) -> bool:
    """Whether a retained effect needs tile coordinates across branch choices.

    A runtime branch can take either arm. For a configured branch, all its
    joined operands need to agree on which side executes. Check the two
    sides together when their independent per-value proof is insufficient.
    """
    # The language and DeviceIR finish registering their lowerings after
    # this search module is imported.
    from ...language import _tracing_ops
    from ...language.atomic_ops import ATOMIC_OPS
    from ..device_ir import IfGraphInfo
    from ..device_ir import control_flow_child_graph_ids
    from ..node_masking import METADATA_TARGETS
    from ..node_masking import LaneReads
    from .cute_mma import _config_picks_the_side
    from .memory_ops import _CUTE_MATMUL_TARGETS
    from .row_reduction_carry import phase_region

    def reaches_root(
        root: int,
        edges: dict[
            object, tuple[set[object], torch.fx.Node | None, tuple[object, ...]]
        ],
        loads: list[object],
        chosen: torch.fx.Node | None = None,
        side: int = 0,
    ) -> bool:
        users: dict[object, list[object]] = defaultdict(list)
        remaining: dict[object, int] = {}
        for result, (sources, owner, arms) in edges.items():
            if owner is not None and owner is chosen and arms:
                sources = {arms[side]}
            remaining[result] = len(sources) if owner is not None else 1
            for source in sources:
                users[source].append(result)
        pending = loads.copy()
        while pending:
            source = pending.pop()
            if source == root:
                return True
            for user in users[source]:
                remaining[user] -= 1
                if remaining[user] == 0:
                    pending.append(user)
        return False

    for root in device_ir.root_ids:
        region = phase_region(device_ir.graphs, root)
        if not any(info.graph is matmul.graph for info in region):
            continue
        effects = [
            n
            for info in region
            for n in info.graph.nodes
            if n.op == "call_function"
            and n.target
            not in (
                memory_ops.store,
                memory_ops.prefetch,
                _tracing_ops._phi,
                *ATOMIC_OPS,
            )
            and not control_flow_child_graph_ids(n)
            and is_impure_node(n, impure_random=False)
        ]
        if not effects:
            continue
        edges: dict[
            object, tuple[set[object], torch.fx.Node | None, tuple[object, ...]]
        ] = {}
        choices: set[torch.fx.Node] = set()
        reached: list[object] = []
        for info in region:
            actions: set[object] = set()
            for node in info.graph.nodes:
                if node in ignored_if_nodes:
                    continue
                if children := control_flow_child_graph_ids(node):
                    selectable = (
                        node.target is _tracing_ops._if and _config_picks_the_side(node)
                    )
                    if selectable:
                        choices.add(node)
                    edges[node] = set(children), node if selectable else None, children
                    actions.add(node)
                elif node in effects:
                    edges[node] = set(node.all_input_nodes), None, ()
                    actions.add(node)
            edges[info.graph_id] = actions, None, ()

        values = LaneReads(device_ir.graphs)
        pending = [arg for effect in effects for arg in effect.all_input_nodes]
        visited: set[torch.fx.Node] = set()
        while pending:
            arg = pending.pop()
            if (
                arg in visited
                or arg.target in _CUTE_MATMUL_TARGETS
                or arg.target in METADATA_TARGETS
            ):
                continue
            visited.add(arg)
            value = arg.meta.get("val")
            if (
                arg.target is memory_ops.load
                and isinstance(value, torch.Tensor)
                and value.ndim
            ):
                reached.append(arg)
                continue
            inputs = values.read_inputs(arg, while_condition_updates=True)
            if arg not in edges:
                owners = [
                    (part, source, cast("int", part.args[1]))
                    for part in inputs
                    if arg.target is _tracing_ops._phi
                    and part.target is operator.getitem
                    and isinstance(source := part.args[0], torch.fx.Node)
                    and source in choices
                ]
                owner = owners[0][1] if owners else None
                arms: tuple[object, ...] = ()
                if owner is not None:
                    branch = device_ir.graphs[cast("int", owner.args[1])]
                    assert isinstance(branch, IfGraphInfo) and branch.branches_outputs
                    count = len(branch.branches_outputs)
                    result = {
                        index // count: part
                        for part, source, index in owners
                        if source is owner
                    }
                    if set(result) == {0, 1}:
                        arms = result[0], result[1]
                    elif len(inputs) == 2 and len(owners) == 1:
                        part, _, index = owners[0]
                        opposite = (index + count) % (2 * count)
                        outer = branch.result_source(owner, opposite)
                        other = next(p for p in inputs if p is not part)
                        if outer is other:
                            arms = (part, other) if index < count else (other, part)
                edges[arg] = set(inputs), owner, arms
            pending.extend(inputs)

        if reaches_root(root, edges, reached):
            return True
        # Some effects always need a row even though the configured branch
        # swaps which operand holds it. Evaluate all uses under the same arm
        # of one branch at a time. Other branches keep their two-arm proof.
        if any(
            all(reaches_root(root, edges, reached, choice, side) for side in (0, 1))
            for choice in choices
        ):
            return True
    return False


def _stores_beside_the_epilogue(
    device_ir: DeviceIR, matmul: torch.fx.Node, candidate: _CuteMmaNode
) -> list[torch.fx.Node]:
    """The stores and atomics of a matmul's tile loop that its tcgen05 epilogue
    does not take. They run once per CTA, outside the loops of the warps."""
    from ...language.atomic_ops import ATOMIC_OPS
    from ..device_ir import find_calls
    from .cute_mma import _trace_mma_to_stores
    from .row_reduction_carry import phase_region
    from .tcgen05.epilogue_dag import analyze_tcgen05_staged_epilogue
    from .tcgen05.row_scatter import tcgen05_row_scatter_sinks
    from .tcgen05.side_k_reduction import matched_side_k_reduction_row_store_nodes

    region = next(
        region
        for region in (
            phase_region(device_ir.graphs, root) for root in device_ir.root_ids
        )
        if any(info.graph is matmul.graph for info in region)
    )
    # A launch of its own stores what it computes before the next one starts: what
    # the other loops of the kernel write then is no concern of this epilogue.
    in_turn = _phases_launch_in_turn(CompileEnvironment.current(), device_ir)
    graphs = region if in_turn else device_ir.graphs
    staged = analyze_tcgen05_staged_epilogue(graphs, matmul)
    owned = {
        *(_trace_mma_to_stores(matmul, graphs) or ()),
        *(sink.store for sink in tcgen05_row_reduction_sinks(graphs, matmul)),
        *(sink.store for sink in tcgen05_row_scatter_sinks(graphs, matmul)),
        *matched_side_k_reduction_row_store_nodes(graphs, matmul),
        *(staged.all_store_nodes if staged is not None else ()),
    }
    prologue = candidate.operands.prologue
    side = prologue.side_store if prologue is not None else None
    return [
        node
        for info in region
        # The transform of an operand stores its result for another kernel.
        if side is None or info.graph_id != side.if_graph_id
        for node in find_calls(info.graph, (memory_ops.store, *ATOMIC_OPS))
        if node not in owned
    ]


def _reads_a_product(device_ir: DeviceIR) -> Callable[[torch.fx.Node], bool]:
    """Whether a node is computed from a matmul of the kernel."""
    from .aux_tensor import _tcgen05_aux_detector_mma_nodes
    from .cute_fx_walk import build_inner_outputs_index_from_graphs
    from .cute_fx_walk import reach_matmul_anchors

    products = _tcgen05_aux_detector_mma_nodes(device_ir.graphs)
    inner_outputs = build_inner_outputs_index_from_graphs(device_ir.graphs)

    def of_product(node: torch.fx.Node) -> bool:
        return bool(
            reach_matmul_anchors(
                node, target_fx_nodes=products, inner_outputs_by_graph_id=inner_outputs
            )
        )

    return of_product


def _needs_an_element_of_a_tile(
    device_ir: DeviceIR,
    stores: Sequence[torch.fx.Node],
    of_product: Callable[[torch.fx.Node], bool],
) -> bool:
    """Whether one of the ``stores`` next to a matmul's epilogue needs elements
    of a tile.

    The tcgen05 epilogue stores what is computed from the product, and it takes
    along other stores of whole tiles. A store that reads a vector is neither::

        for tile_y, tile_x in hl.tile([2320, 504]):
            ...
            tmp3 = in2[tile_y, tile_x]
            tmp4 = in3[tile_x]
            out0[tile_y, tile_x] = tmp3 + acc
            out1[tile_y, tile_x] = tmp3 - tmp4

    Nor is an atomic of the product, unless the epilogue takes it (relaxed sums
    of rows, and scatters by row)::

            tmp5 = in4[tile_y, tile_x]
            hl.atomic_add(out2, [tile_y, tmp5], acc)

    The code around the pipeline runs once per thread and has no element of the
    tile. Code generation refuses out1 and out2 under every tcgen05 config. It
    also refuses out1 if a loop computes its value or if it is a constant
    (``memory_ops._cute_load_has_placeholder_value``,
    ``root_passes.reject_lane_reads_without_lane_loops``).
    """
    from ...language.atomic_ops import ATOMIC_OPS
    from ..node_masking import METADATA_TARGETS
    from ..node_masking import LaneReads
    from .emitters.memory_access import _cute_is_tile_scalar

    env = CompileEnvironment.current()
    values = LaneReads(device_ir.graphs)
    for store in stores:
        # The epilogue loads what it adds to the product.
        alone = not of_product(store)
        if not alone and store.target in ATOMIC_OPS:
            return True
        pending = [arg for arg in store.all_input_nodes if not of_product(arg)]
        seen: set[torch.fx.Node] = set()
        stored = store.args[2]
        if (
            isinstance(stored, torch.fx.Node)
            and isinstance(stored.meta.get("val"), torch.SymInt)
            and stored not in cast("Sequence[object]", store.args[1])
        ):
            # In side[tile_m.begin] = tile_m.block_size the value is a number.
            seen.add(stored)
        while pending:
            node = pending.pop()
            if node in seen or node.target in METADATA_TARGETS:
                continue
            seen.add(node)
            value = node.meta.get("val")
            if (
                isinstance(value, torch.SymInt)
                and (block := env.get_block_id(value)) is not None
            ):
                # (tile_m.begin is one value for every thread)
                if alone and not _cute_is_tile_scalar(env, value, block):
                    return True
            elif (
                node.target is memory_ops.load
                and isinstance(value, torch.Tensor)
                and value.ndim
            ):
                return True
            else:
                pending.extend(values.read_inputs(node))
    return False


def _adds_the_only_row(device_ir: DeviceIR, node: torch.fx.Node) -> bool:
    """Whether the epilogue of this matmul reads the row ``bias[0, tile_n]`` of a
    ``(1, N)`` tensor. (``stats[0, tile_m][:, None]`` is a column.)"""
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .cute_fx_walk import reads_the_only_row

    stores = analyze_tcgen05_matmul_store_chains(
        device_ir.graphs, node, prove_aux_only_reorder=False
    )
    return any(
        load.broadcast_axis == 0 and reads_the_only_row(load.load_node)
        for _, chain in stores or ()
        for load in chain.auxiliary_tensor_loads
    )


def _cute_tcgen05_epilogue_operands(
    device_ir: DeviceIR, node: torch.fx.Node
) -> Literal["none", "vectors", "other"]:
    """What else one MMA's epilogue reads that stores its tile once: ``"none"``, or
    ``"vectors"``, tensors with one value for each row or each column (a bias, scales).
    ``"other"`` for any other epilogue.  From the store-chain analysis of
    ``aux_tensor.host_function_has_tcgen05_aux_kernel_pattern``, which runs
    after planning (``tcgen05.aux_kernel_detected``)."""
    from .aux_tensor import analyze_tcgen05_matmul_store_chains

    stores = analyze_tcgen05_matmul_store_chains(
        device_ir.graphs, node, prove_aux_only_reorder=False
    )
    if stores is None or len(stores) != 1:
        return "other"
    loads = stores[0][1].auxiliary_tensor_loads
    if any(load.broadcast_axis is None for load in loads):
        return "other"
    return "vectors" if loads else "none"


def _cute_tcgen05_radix_store(
    device_ir: DeviceIR, node: torch.fx.Node
) -> tuple[RadixStoreLayout, int] | None:
    """The hierarchical (view/permute) destination layout through which one
    MMA's epilogue stores, with the destination's element size, where the MMA
    store analysis admitted one (``radix_store``: a head split fused into a
    matmul's store, or a head merge into a bmm's)."""
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .radix_store import proven_radix_store_layout

    stores = analyze_tcgen05_matmul_store_chains(
        device_ir.graphs, node, prove_aux_only_reorder=False
    )
    for store, _chain in stores or ():
        layout = proven_radix_store_layout(store)
        if layout is not None:
            tensor = cast("torch.fx.Node", store.args[0]).meta["val"]
            return layout, tensor.element_size()
    return None


# The longest K of a short-M GEMM over K-contiguous weights that stays plain
# for the register-MMA family beyond that family's latency-bound regime
# (``_config_swap_default_serves``).
_PLAIN_SHORT_M_MAX_K = 4096


def _config_swap_default_serves(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    candidate: _CuteMmaNode,
    plan: CuteTcgen05SearchPlan | None,
) -> bool:
    """Whether a plain bind of ``plan``'s GEMM has the swapped one-CTA tile
    as a config's ``tcgen05_swap_ab`` to stand in for the default a
    bind-time swap gives it: the kernel is eligible for the config-level
    swap, the tile exists for whole 64-column N tiles and 64-deep K blocks
    (``seeds._dense_swap_ab_seed_configs``), both operands pass the
    TensorMap proof that swap is searched and seeded under
    (``surface.dense_swap_ab_search_enabled``), and K is no longer than the
    longest one timed at parity.  The bind-time swap's default does not
    split K, which the config-level tile cannot: a GEMM whose K loop is as
    long as the split-K default takes
    (``TCGEN05_SPLIT_K_DEFAULT_MIN_K_TILES`` blocks of 64) and whose
    swapped tile's grid is below the fraction of the SMs from which the
    default heuristic runs a persistent one-CTA tile instead
    (``TCGEN05_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION``; the device's SM count
    is known) binds swapped (bf16 16x1024x4096: 64 k-blocks and 32 CTAs
    on 148 modelled SMs, where origin/main's default runs 16 K slices).
    So does a GEMM whose columns fill the machine (``tiling_fills_machine``): the
    bind-time default is mostly another tile there, and a search finds nothing
    faster among the register MMA's tiles (GB300, 6 products of 8 to 32 rows over
    K-contiguous weights: 0.99x, and 0.91x at worst).
    The seeds are built once the surface is registered, behind gates this
    bind has to pass now, or its default
    would be the zero-filled base tile where ``origin/main`` swapped: the
    kernel is one launch (a root beside a fission plan, dependent phases or
    ordered barrier phases has no config-level swap,
    ``dense_swap_ab_plain_kernel``), and the bounds the kernel registers for
    its block sizes (``hl.register_block_size``) hold the first seed's tile
    (``seeds.dense_swap_ab_one_cta_tiles``), the one that was timed.

    GB300, bf16 over K-contiguous weights, autotune off, the plain bind's
    swapped tile against the bind-time swap's default: 8x256x256 2.79 us
    against 2.90, 40x256x256 3.05 against 3.05, 8x512x1024 3.95 against
    5.67, 16x4096x4096 10.24 against 10.20 (there both are the persistent
    [8, 64, 128] tile); 16x1024x8192 10.78 against 10.11 and 32x8192x8192
    33.66 against 30.09.  The config-level tile does not split K.  The
    bind-time swap's default splits it from 32 k-blocks on wherever the
    swapped grid has too few tiles for its persistent one-CTA tile, as at
    16x1024x8192 (16 slices); every timed kernel inside the bound has an
    unsplit bind-time default.  Not timed: the kernels inside the bound
    whose bind-time default is another unsplit tile (for example a flat
    [M, 64, 64] one at K = 512 and on a small grid with a K loop under 32
    k-blocks, as at 32x2048x1024, or a persistent tile of twice the rows
    or columns from N = 8192 on)."""
    from .cute_mma import operands_tma_provable
    from .cute_warp_mma_gemm import tiling_fills_machine

    # (imported at the call: the CPU targets patch the planner's SM count on
    # its module, and the guard has to read the count the planner reads)
    from .tcgen05.search_plan import _cuda_num_sms_or_zero

    if plan is None or not plan.dense_swap_ab_eligible:
        return False
    m, n, k = plan.static_m, plan.static_n, plan.static_k
    if (
        m is None
        or n is None
        or k is None
        or n % 64
        or k % 64
        or k > _PLAIN_SHORT_M_MAX_K
        or _roots_launch_separately(env, device_ir)
    ):
        return False
    tiles = seeds.dense_swap_ab_one_cta_tiles(m, n, k, is_fp8=plan.is_fp8)
    # The tile cannot split K (``repair._normalize_skinny_swap_ab``).  Where
    # the bind-time swap's default splits it, a K loop as long as the
    # split-K default takes on a grid too small for the default heuristic
    # to run a persistent one-CTA tile instead, the GEMM keeps that default.
    tile_m, tile_n, _tile_k = tiles[0]
    num_sms = _cuda_num_sms_or_zero(env.device)
    grid = -(-m // tile_m) * (n // tile_n)
    k_tiles = -(-k // TCGEN05_SPLIT_K_DEFAULT_TILE)
    if (
        num_sms <= 0
        or tiling_fills_machine(m, n, num_sms=num_sms)
        or (
            k_tiles >= TCGEN05_SPLIT_K_DEFAULT_MIN_K_TILES
            and grid < TCGEN05_SMALL_GRID_ONE_CTA_MIN_SM_FRACTION * num_sms
        )
    ):
        return False
    specs = env.config_spec.block_sizes
    for shape, size in zip((plan.m, plan.n, plan.k), tiles[0], strict=True):
        block_id = env.get_block_id(shape)
        if block_id is None or block_id not in specs.valid_block_ids():
            return False
        spec = specs.block_id_lookup(block_id)
        if not spec.min_size <= size <= spec.max_size:
            return False
    # An operand that starts off a 16-byte boundary (a view one element into
    # its storage) has no config-level swapped tile: its plain default would
    # be the zero-filled base tile.  ``matmul_inputs_tma_provable`` says so
    # once the surface is registered
    # (``CuteTcgen05ClusterM2FfiHeuristic.register_facts``); the same proof
    # is asked here, under the registration that hook reads the operands
    # with.  A compile without the bound arguments (the materialization
    # planner's) has their layout alone to go by.
    operands = candidate.operands
    if not all(
        isinstance(operand.source_fake, torch.Tensor)
        and _tensor_tma_aligned(operand.source_fake)
        for operand in (operands.lhs, operands.rhs)
    ):
        return False
    if not (
        env.runtime_arg_values_by_name or env.bound_runtime_input_specialization_results
    ):
        return True
    facts: frozenset[CompilerHeuristicSpecializationFact] = (
        frozenset({"input_tensor_metadata"})
        if env.settings.static_shapes
        else frozenset()
    )
    saved = env.compiler_fact_specialization_facts
    env.compiler_fact_specialization_facts = saved | facts
    try:
        return operands_tma_provable(env, operands)
    finally:
        env.compiler_fact_specialization_facts = saved


def _finalize_cute_tcgen05_search_planning(
    env: CompileEnvironment,
    planning_results: Sequence[_CuteTcgen05SearchPlanningResult],
    analysis_keys: Collection[object],
) -> bool:
    """Publish every guard and report whether one cache-safe analysis remains."""
    env.specialized_vars.update(
        symbol
        for result in planning_results
        for symbol in result.required_specialized_vars
    )
    return (
        all(result.guards_complete for result in planning_results)
        and len(analysis_keys) == 1
    )


def _enable_cute_phase_mma_search(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    planning_results: Sequence[_CuteTcgen05SearchPlanningResult],
    search_candidates: Sequence[
        tuple[_CuteMmaNode, torch.Tensor, CuteTcgen05SearchPlan]
    ],
    mma_candidates: Sequence[
        tuple[_CuteMmaNode, torch.Tensor, torch.Tensor, torch.fx.Node]
    ],
) -> bool:
    """Plan an ordered ``hl.barrier()`` chain per phase; False where it declines."""
    from .materialized_mma import enable_phase_mma_search

    return enable_phase_mma_search(
        env,
        device_ir,
        planning_results,
        search_candidates,
        mma_nodes={
            id(candidate): node for candidate, _lhs, _rhs, node in mma_candidates
        },
    )


def register_lane_vector_width_specs(config_spec: ConfigSpec) -> None:
    """Pre-register CuTe vector-width slots for every lane-loop-eligible block.

    On the CuTe backend a tile block whose configured ``block_size`` exceeds
    its ``num_threads`` is traversed by a synthetic lane loop, and the tile
    strategy lazily registers a ``cute_vector_widths`` slot for it during
    codegen. That lazy append happens *per config* and is config dependent
    (whether a lane loop appears depends on the config's block sizes and
    num_threads), so the shared ``config_spec`` would grow after
    ``ConfigGeneration`` has already captured its ``flat_spec`` — leaving the
    flat layout stale and causing ``unflatten`` to over-walk the spec.

    Registering the slots once here (config independently) keeps the lazy
    append idempotent: any block that *could* be lane-looped under some config
    already owns its slot, so the per-config append is a no-op and the spec
    stays a fixed size for the lifetime of autotuning. Blocks that never end up
    lane-looped simply keep ``V=1`` (the slot's default), which the tile
    strategy ignores.
    """
    num_thread_block_ids = set(config_spec.num_threads.valid_block_ids())
    existing = set(config_spec.cute_vector_widths.valid_block_ids())
    existing_layouts = set(config_spec.cute_lane_layouts.valid_block_ids())
    for spec in config_spec.block_sizes:
        block_id = spec.block_id
        # ``max_size`` bounds the largest block_size the autotuner may pick;
        # only blocks that can exceed a single thread can ever be lane-looped.
        if block_id not in num_thread_block_ids or spec.max_size <= 1:
            continue
        if block_id not in existing:
            config_spec.cute_vector_widths.append(
                CuteVectorWidthSpec(block_id=block_id, size_hint=spec.size_hint)
            )
            existing.add(block_id)
        if block_id not in existing_layouts:
            config_spec.cute_lane_layouts.append(CuteLaneLayoutSpec(block_id=block_id))
            existing_layouts.add(block_id)


def register_tile_vector_slots(env: CompileEnvironment) -> None:
    """Eagerly register cute_vector_widths slots for non-reduction tile blocks.

    Eager (not lazy in codegen) keeps the config-spec width fixed before the
    autotuner snapshots it; callers register reduction-dim slots first so
    those keep index 0.
    """
    already_registered = set(env.config_spec.cute_vector_widths.valid_block_ids())
    for tile_bs in env.block_sizes:
        if not tile_bs.is_tile or tile_bs.block_id in already_registered:
            continue
        # Non-static size (jagged / AutoSize) never forms a lane loop.
        if not isinstance(tile_bs.size, (int, torch.SymInt)):
            continue
        try:
            size_hint_val = int(tile_bs.size_hint())
        except (TypeError, ValueError, AttributeError, AssertionError):
            continue
        env.config_spec.cute_vector_widths.append(
            CuteVectorWidthSpec(
                block_id=tile_bs.block_id,
                size_hint=size_hint_val,
            )
        )
        env.config_spec.cute_lane_layouts.append(
            CuteLaneLayoutSpec(block_id=tile_bs.block_id)
        )


def _roots_launch_separately(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether every root of the kernel can be a launch of its own: a fission
    plan, dependent phases (``dependent_phase_plan``), or ordered
    ``hl.barrier()`` phases, which ``pid_type="flat"`` launches one after
    another."""
    state = cute_env_state(env)
    return (
        state.fission_plan is not None
        or state.dependent_phase_plan is not None
        or _phases_launch_in_turn(env, device_ir)
    )


def _phases_launch_in_turn(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether the kernel has ``hl.barrier()`` phases that each get a flat launch."""
    if (
        not env.has_barrier
        or len(device_ir.phases) < 2
        or "flat" not in env.config_spec.allowed_pid_types
    ):
        return False
    from ..host_function import HostFunction
    from .ordered_phases import ordered_phases_supported

    return ordered_phases_supported(HostFunction.current(), device_ir)


def _roots_depend_on_one_another(device_ir: DeviceIR) -> bool:
    """Whether a root loop reads or writes memory that an earlier one writes."""
    from ..loop_dependency_checker import graph_memory_access_storage_ids

    written: set[int] = set()
    for root in device_ir.root_ids:
        reads, writes = graph_memory_access_storage_ids(device_ir.graphs, root)
        if written & (reads | writes):
            return True
        written |= writes
    return False


def register_search_surface(device_ir: DeviceIR, config_spec: ConfigSpec) -> None:
    """Enable the CuTe knob families this kernel can use (``CuteBackend.
    register_search_surface``, after ``register_rollable_reductions``):
    lane vector widths, tile packing, exact division, signed bitfields and
    the flash / gated-flash / tcgen05 GEMM search surfaces."""
    from .scalar_fragment_assertion import validate_assertion_graphs

    config_spec.backend_facts = CuteSearchFacts(
        has_scalar_fragment_assertion=device_ir.has_assertions
    )
    if config_spec.backend_facts.has_scalar_fragment_assertion:
        validate_assertion_graphs(device_ir)
    env = CompileEnvironment.current()
    env_state = cute_env_state(env)
    register_lane_vector_width_specs(config_spec)
    from ..device_ir import IfGraphInfo

    config_spec.tcgen05.plain_loops = (
        not device_ir.noncanonical_task_origin_block_ids
        and not any(isinstance(graph, IfGraphInfo) for graph in device_ir.graphs)
    )
    from .analysis.indexed_row_phases import indexed_row_phases
    from .analysis.routed_row_schema import register_row_schema
    from .cached_gathers import has_loaded_index_gathers
    from .compensated_sums import has_compensated_sum_sites
    from .early_sweep_loads import has_late_read_operands
    from .fixed_point_sums import has_fixed_point_fold_sites
    from .fixed_point_sums import has_fixed_point_sum_sites
    from .guarded_lanes import has_gathered_store_sites
    from .guarded_lanes import has_guarded_lane_sites
    from .half_extremum_folds import has_half_extremum_reduction
    from .handler_ops import has_fp32_extrema
    from .hoist_loop_invariant_recip import has_hoistable_fp32_divisions
    from .idle_blocks import has_idle_blocks
    from .lane_quotients import has_lane_quotient_sites
    from .materialized_fission_codegen import is_single_consumer_row_stats_fission
    from .owner_epilogue import has_owner_epilogue_sites
    from .pair_lane_math import has_fp32_arithmetic
    from .pair_lane_math import has_pairable_calls
    from .pipeline_inner_loads import has_row_packet_pairs
    from .predicated_element_loads import has_masked_gather_sites
    from .predicated_element_loads import has_window_taps
    from .reduction_coordinates import loads_rows_by_index
    from .share_row_invariant_operands import has_row_invariant_operands
    from .signed_bitfield import has_signed_byte_field
    from .tile_packing import tile_pack_counts
    from .unrolled_lane_packets import has_unrolled_lane_packet_sites
    from .unswitch_selects import has_invariant_select_sites

    config_spec.tcgen05.multi_root_kernel = len(
        device_ir.root_ids
    ) > 1 and not is_single_consumer_row_stats_fission(
        device_ir, cute_env_state(env).fission_plan
    )
    register_row_schema(env, device_ir)
    indexed_sites = indexed_row_phases(env, device_ir)
    # Dependency phases are installed after static IR registration. Their real
    # joins and installed device schedules are checked on the selected render.
    if len(device_ir.root_ids) > 1 and not env.settings.persistent_reserved_sms:
        config_spec.cute_staged_row_domains = tuple(
            (site.row_axis, site.instances, site.rows) for site in indexed_sites
        )
    config_spec.cute_staged_indexed_row_axes = tuple(
        (site.row_axis, site.k_axis, site.rows, site.k, site.paired)
        for site in indexed_sites
    )
    config_spec.cute_tile_pack_counts = tile_pack_counts(env, device_ir)

    # Under ``Settings.cute_exact_division``, an fp32 quotient by a scalar or
    # a broadcast row value: the exact division hoist can apply, so its form
    # is tunable.
    config_spec.cute_exact_division_sites = (
        env.settings.cute_exact_division
        and has_hoistable_fp32_divisions(info.graph for info in device_ir.graphs)
    )
    # A load whose mask is more than its tiles' own (a computed or gathered
    # coordinate, an ``extra_mask``): running the lanes under their stores'
    # guard is tunable at every extent (on kernels without a matmul,
    # ``guarded_lanes_offered``).
    config_spec.cute_guarded_lane_sites = has_guarded_lane_sites(device_ir)
    # A store through such a coordinate: beside a reduction, the sweep that
    # stores takes its lanes as packets under a guard, which the lane unroll
    # issues first (``reducing_gathered_store_sites``).
    config_spec.cute_gathered_store_sites = has_gathered_store_sites(device_ir)
    # A load along a row through an index tensor, or along one that can roll under
    # a mask: whether it takes packets where they are proven is tunable.
    config_spec.cute_indexed_row_sites = loads_rows_by_index(device_ir)
    # An fp32 maximum or minimum of two computed values: its one-instruction
    # form is tunable (it can lose on a memory-bound gather; on pointwise
    # kernels, ``fmnmx_extrema_offered``).
    config_spec.cute_fmnmx_extrema_sites = has_fp32_extrema(device_ir)
    # A load under an ``extra_mask`` that gathers along its tensor's last
    # dim and takes no packets there: its lanes are single elements under a
    # mask at every config, so their predicated form is tunable (on
    # pointwise kernels, ``predicated_element_loads_offered``).
    config_spec.cute_masked_gather_sites = has_masked_gather_sites(env, device_ir)
    # One tensor loaded at subscripts a constant apart, the taps of a window:
    # a thread's run of masked taps issues together in the predicated form,
    # which is tunable at every extent of a reduction kernel
    # (``predicated_element_loads_offered``).
    config_spec.cute_window_tap_sites = has_window_taps(env, device_ir)
    # A row reduction that loads an operand none of its reductions reads (a
    # BatchNorm's residual): loading it in the first sweep, beside the
    # reductions' loads, is tunable at every extent
    # (``early_sweep_loads_offered``).
    config_spec.cute_late_read_sites = has_late_read_operands(env, device_ir)
    config_spec.cute_loaded_index_gather_sites = has_loaded_index_gathers(device_ir)
    # A row reduction that loads an operand indexed by the reduction dimension
    # alone (a LayerNorm's weight and bias, ``w[:]``) beside the rows it
    # tiles: staging it once per CTA of several row groups is tunable at
    # every extent (the pass proves the rest per config).
    config_spec.cute_share_invariant_operand_sites = bool(
        config_spec.reduction_loops
    ) and has_row_invariant_operands(device_ir)
    # A looped sweep reading two or more tensors: its other row packets can
    # ride the load pipeline beside the first (``cute_pipeline_row_packets``),
    # under a register cap that keeps the CTAs an SM holds.
    config_spec.cute_pipeline_row_packet_sites = bool(
        config_spec.reduction_loops
    ) and has_row_packet_pairs(device_ir)
    # Exps (sigmoids lower through one), erfs, log1ps, tanhs, exact divisions or
    # fp32 products, sums and differences to pair over vector lanes in
    # Blackwell's packed fp32 instructions, or half-precision maxima to fold as
    # half2 words; not in a kernel with a matmul (its facts are recorded by now).
    config_spec.cute_pair_lane_math_sites = (
        config_spec.target_device_capability is not None
        and config_spec.target_device_capability >= (10, 0)
        and not env.settings.fast_math
        and not config_spec.matmul_facts
        and (
            has_pairable_calls(
                device_ir, exact_division=env.settings.cute_exact_division
            )
            or has_fp32_arithmetic(device_ir)
            or has_half_extremum_reduction(device_ir)
        )
    )

    # A loop over lists of unequal length whose blocks can tell that they lie
    # past the end of theirs: ending them at once is tunable.
    config_spec.cute_idle_block_sites = has_idle_blocks(device_ir)

    # An fp64 sum in a kernel that holds a bf16, fp16 or fp32 tensor value:
    # taking the sums of such elements' deviations in integers is tunable.
    config_spec.cute_fixed_point_sum_sites = has_fixed_point_sum_sites(device_ir)
    # With an fp32 tensor value among them: the fold of a cell's limb sums in
    # integers is tunable.
    config_spec.cute_fixed_point_fold_sites = has_fixed_point_fold_sites(device_ir)

    # An fp64 sum of widened fp32 or 16-bit terms: taking such sums in three
    # fp32 registers is tunable.
    config_spec.cute_compensated_sum_sites = has_compensated_sum_sites(device_ir)

    # A select, inside a loop, on a condition from around the loop: running
    # the loop once per value of the condition is tunable.
    config_spec.cute_invariant_select_sites = has_invariant_select_sites(device_ir)

    # Two fp64 divisions: taking a pair of them behind a reduction's fold by
    # one division is tunable.
    config_spec.cute_lane_quotient_sites = has_lane_quotient_sites(device_ir)

    # An fp64 sum or mean: running what follows a cross-warp fold on the
    # fold's owner lanes is tunable.
    config_spec.cute_owner_epilogue_sites = has_owner_epilogue_sites(device_ir)

    # A load of a bf16 or 32-bit tensor through a computed or gathered
    # coordinate or under an extra mask: packets for the lanes that the lane
    # unroll issues first are tunable.
    config_spec.cute_unrolled_lane_packet_sites = has_unrolled_lane_packet_sites(
        device_ir
    )

    # A reduction over a strided full slice beside a contiguous grid tile:
    # sinking its V-loop and unrolling its lanes are tunable at every extent,
    # though the seeds that sink it fit only some.
    from .autotune.heuristics.cute import CuteStridedReductionHeuristic
    from .autotune.heuristics.cute import lane_rows_stay_in_registers

    match = CuteStridedReductionHeuristic.strided_reduction(env, device_ir)
    floats = match is not None and match[2].dtype.is_floating_point
    config_spec.cute_strided_reduction_sites = floats
    config_spec.cute_strided_integer_sites = match is not None and not floats
    # Whether a row of this kernel may stay in registers on vector lanes: no
    # two of its memory accesses can need a thread barrier, which that
    # layout has no place for.
    config_spec.cute_accesses_need_no_order = lane_rows_stay_in_registers(
        env, device_ir, views=False
    )
    config_spec.cute_accesses_of_views_need_no_order = (
        config_spec.cute_accesses_need_no_order
        or lane_rows_stay_in_registers(env, device_ir, views=True)
    )
    config_spec.cute_local_grid_init_available = env.process_group_name is None
    config_spec.cute_signed_bitfield_bf16_available = (
        config_spec.target_device_capability in ((10, 0), (10, 7))
        and any(has_signed_byte_field(info.graph) for info in device_ir.graphs)
    )
    # The reductions that may roll along a bool row a load reads, and the
    # persistent rows without a ``reduction_loops`` slot that read one: their
    # byte packets are tunable (``cute_bool_byte_packets``), not in a kernel
    # with a matmul (its facts are recorded by now).
    from .memory_ops import bool_reduction_row_blocks

    config_spec.cute_bool_byte_packet_blocks = (
        frozenset()
        if config_spec.matmul_facts
        else bool_reduction_row_blocks(env, device_ir, config_spec)
    )
    # The reductions that may roll along the rows of a tensor of several
    # dims: their row loop on the packets' grid of its row is tunable
    # (``cute_realign_reduction_rows``), not in a kernel with a matmul; and
    # those whose rows can start off a packet boundary in this layout, where
    # the knob is not read as off.
    from .memory_ops import rolled_reduction_row_blocks

    (
        config_spec.cute_rolled_reduction_row_blocks,
        config_spec.cute_off_grid_reduction_row_blocks,
    ) = (
        (frozenset(), frozenset())
        if config_spec.matmul_facts
        else rolled_reduction_row_blocks(env, device_ir, config_spec)
    )
    # A device loop over a static extent that loads a float tensor along its
    # tile: running its complete tiles apart, their lanes in packets, is
    # tunable (``cute_tail_peel``).
    from .peel_vector_tails import tail_peel_blocks

    config_spec.cute_tail_peel_blocks = (
        frozenset()
        if config_spec.matmul_facts
        else tail_peel_blocks(device_ir, config_spec)
    )
    # A device loop that stores along its tile into the last dimension of a
    # packet-dtype tensor of two or more dimensions: narrower store packets
    # where a row's alignment fails at run time are tunable
    # (``cute_store_packet_tiers``).  The packets the stored tensors' layout
    # leaves, and the lanes it aligns every row to, are recorded beside the
    # blocks, for the config normalization.
    from .store_packet_layout import aligned_row_multiples
    from .store_packet_layout import sliced_store_dims
    from .store_packet_layout import store_packet_lane_limits
    from .store_packet_layout import unaligned_store_tensors
    from .store_tier_blocks import store_tier_blocks

    config_spec.cute_store_tier_blocks = (
        frozenset()
        if config_spec.matmul_facts
        else store_tier_blocks(device_ir, config_spec)
    )
    config_spec.cute_store_tier_packet_lanes = (
        {}
        if config_spec.matmul_facts
        else store_packet_lane_limits(device_ir, config_spec)
    )
    config_spec.cute_store_tier_row_multiples = (
        {}
        if config_spec.matmul_facts
        else aligned_row_multiples(device_ir, config_spec)
    )
    # The stored tensors whose base no 16-byte packet lands on: the store
    # policy (``cute_store_policy``) renames no flush into them.  And the
    # store subscripts that are slices, whose lanes are no tile's.
    config_spec.cute_unaligned_store_tensors = (
        frozenset() if config_spec.matmul_facts else unaligned_store_tensors(device_ir)
    )
    config_spec.cute_sliced_store_dims = (
        frozenset() if config_spec.matmul_facts else sliced_store_dims(device_ir)
    )
    # A load or store through a stack tensor (an address read on the device):
    # its lanes take packets under ``cute_pointer_packets``, which the search
    # sets on the configs it decodes.  Only with static shapes and
    # ``index_dtype=torch.int32`` (the index type the kernel is bound with,
    # ``env.index_dtype``; a 64-bit one has no site, and neither has a
    # narrower one, which the backend widens to 32 bits in generated code):
    # elsewhere the knob is read as off (``_vectorize_affine_tile_lanes``),
    # so the configs and the code of such a kernel are the ones it had
    # before the knob.
    from .pointer_packets import device_pointer_accesses

    itemsize, masked = (
        device_pointer_accesses(device_ir)
        if env.settings.static_shapes and not config_spec.matmul_facts
        else (0, False)
    )
    packets = env.index_dtype == torch.int32
    config_spec.cute_pointer_packet_sites = packets and itemsize > 0
    config_spec.cute_pointer_packet_itemsize = itemsize if packets else 0
    # ... one of them under an ``extra_mask``: ``cute_masked_packets`` is then
    # a field of the search, under every index type.  A kernel that leaves
    # its index type automatic takes it from the shapes it is bound with, and
    # the bindings of one ``autotune_multi`` call must have one flat layout
    # (``ConfigSpec.structural_fingerprint``), so the field cannot follow
    # the index type as the sites above do.  Where those are off the search
    # leaves the field at its default (``close_masked_packets``).
    config_spec.cute_masked_packet_sites = masked
    # Inline assembly that is proven scalar arithmetic and that the lane
    # passes take (not the stream of ``hl.rand``): a lane loop with it keeps
    # its packets under ``cute_asm_packets``, which the search sets on the
    # configs it decodes.
    from .asm_packets import has_scalar_arithmetic_assembly

    config_spec.cute_asm_packet_sites = (
        not config_spec.matmul_facts and has_scalar_arithmetic_assembly(device_ir)
    )
    # A scan over a tile axis: how it carries between its warps is
    # ``cute_scan_warp_totals``, which the search sets on the configs it
    # decodes.  Not under dynamic shapes: there every scan folds its warp
    # totals (``scan_ops.emit_cross_warp``), so the configs and the code of
    # such a kernel are the ones it had before the knob.
    from .scan_ops import has_associative_scan

    config_spec.cute_scan_sites = (
        env.settings.static_shapes
        and not config_spec.matmul_facts
        and has_associative_scan(device_ir)
    )
    # A device loop whose reductions over its own tile are all sums added to
    # a value it carries: combining the sums' threads once after the loop is
    # tunable (``cute_defer_tile_reduce``), not in a kernel with a matmul.
    from .lane_loops.defer_tile_reductions import carried_tile_sum_blocks

    config_spec.cute_carried_tile_sum_blocks = (
        frozenset() if config_spec.matmul_facts else carried_tile_sum_blocks(device_ir)
    )
    # An hl.tile loop body that reduces and stores a value that reads none of
    # its reductions: running the store in the lane split's accumulate pass
    # is tunable (``cute_accumulate_stores``), not in a kernel with a matmul.
    from .lane_loops.split import accumulate_store_sites

    config_spec.cute_accumulate_store_sites = (
        not config_spec.matmul_facts and accumulate_store_sites(device_ir)
    )
    # A flattened gather along one tile stored along another, in dtypes that
    # have packets: staging the stores in shared memory is tunable
    # (``cute_staged_store``), and so are the gather's packet loads
    # (``cute_vloop_sink``, ``cute_lane_unroll``).  Not in a kernel with a
    # matmul, and not under dynamic shapes: the staged store needs a static
    # launch grid, and packet loads without it are the layout's slowest
    # form.  The setting decides, not an extent, so the search space is the
    # same at every shape.
    from .flat_gather_lane import lane_gather_stores

    config_spec.cute_lane_gather_store_sites = (
        env.settings.static_shapes
        and not config_spec.matmul_facts
        and bool(lane_gather_stores(env, device_ir))
    )
    # A load contiguous along another tile than a store of the same graph (a
    # transposing copy): ``cute_staged_load`` is tunable, at static shapes.
    from .staged_loads import transposed_load_sites

    config_spec.cute_staged_load_accepted = (
        env.settings.static_shapes and not config_spec.matmul_facts
    )
    config_spec.cute_transposed_load_sites = (
        config_spec.cute_staged_load_accepted and transposed_load_sites(env, device_ir)
    )
    # The same beside a sum over a slice: its tensors are contiguous along
    # different axes. A kernel that has the sites above keeps them alone.
    from .staged_loads import transposed_sum_sites

    slices = {
        block_id
        for block_id in _reduced_blocks(env, device_ir)
        if env.block_sizes[block_id].reduction
    }
    config_spec.cute_transposed_sum_sites = (
        config_spec.cute_staged_load_accepted
        and not config_spec.cute_transposed_load_sites
        and transposed_sum_sites(env, device_ir, slices)
    )
    # A max, a min or an ``any`` whose warp reduction ``redux.sync`` takes on
    # this target: ``cute_warp_fp32_redux`` is tunable.
    from .native_warp_reduction import has_native_redux_reduction

    config_spec.cute_native_redux_sites = has_native_redux_reduction(
        device_ir, config_spec.target_device_capability
    )
    # Enable the flash-attention autotune surface when
    # the dense flash dataflow is detected, analogous to how a matmul
    # detection sets ``tcgen05.search_enabled``. Default-off
    # otherwise so the flash knobs never widen the search surface for
    # ordinary cute kernels.
    from .analysis.attention_match import detect_flash_search_surface
    from .cute_flash_bwd import detect_flash_bwd_search_surface
    from .cute_flash_gated import detect_flash_gated_search_surface
    from .scalar_fragment_assertion import requires_assertion_owner

    detect_flash_bwd_search_surface(device_ir)
    if requires_assertion_owner(config_spec):
        # Forward flash, gated attention and tcgen05 would fix the tile
        # sizes for a native root that cannot issue the fragment assertion.
        return
    flash_shape = detect_flash_search_surface(device_ir)
    gated_surface = (
        None
        if flash_shape is not None
        else detect_flash_gated_search_surface(device_ir)
    )
    if flash_shape is not None:
        from .flash_facts import FlashEnv
        from .flash_facts import FlashSurfaceFacts
        from .tcgen05.search_plan import _cuda_num_sms_or_zero

        flash_facts = FlashSurfaceFacts.from_surface(
            flash_shape,
            device_sm_count=_cuda_num_sms_or_zero(env.device),
            fast_math=env.settings.fast_math,
            env=FlashEnv.capture(env.settings.cute_flash_env_overrides),
        )
        enable_cute_flash_search(config_spec, **flash_facts.as_kwargs())
    elif gated_surface is not None:
        # The fused gated body owns the whole root; tcgen05 matmul
        # planning would add search fields that hide the gated knob.
        enable_cute_flash_gated_search(
            config_spec,
            block_size_targets=gated_surface.block_size_targets,
            kv_block_id=gated_surface.kv_block_id,
            q_block_id=gated_surface.q_block_id,
            q_tile_choices=gated_surface.q_tile_choices,
            kv_tile_choices=gated_surface.kv_tile_choices,
            kv_stage_choices=gated_surface.kv_stage_choices,
            kv_stage_default=gated_surface.kv_stage_default,
            gate_warpgroup_choices=gated_surface.gate_warpgroup_choices,
            gate_warpgroup_default=gated_surface.gate_warpgroup_default,
            kv_stage_choices_by_tile=dict(gated_surface.kv_stage_choices_by_tile),
            row_warp_choices_by_tile=dict(gated_surface.row_warp_choices_by_tile),
            row_stage_choices=dict(gated_surface.row_stage_choices),
            row_seed_programs=gated_surface.row_programs,
        )
    else:
        from .aux_tensor import analyze_tcgen05_matmul_store_chains
        from .cute_mma import _rank3_grouped_root_axes
        from .cute_mma import _tcgen05_swap_ab_skinny_admissible
        from .cute_mma import analyze_cute_mma_node
        from .cute_mma import batched_ab_tma_provable
        from .cute_mma import dual_b_base_aligned_provable
        from .cute_mma import hier_k_max_bk
        from .cute_mma import operands_tma_provable
        from .cute_mma import tcgen05_fragment_epilogue_search_plan
        from .cute_mma import tcgen05_member_major
        from .cute_mma import tcgen05_member_major_offered
        from .cute_mma import tcgen05_swap_ab_multi_phase_admissible
        from .cute_mma import tcgen05_swap_ab_preferred
        from .cute_warp_mma_gemm import _static_int as _warp_mma_static_int
        from .loop_nesting import k_loop_in_a_loop
        from .mma_support import cute_fp32_dot_uses_tf32
        from .tcgen05.search_plan import _plan_cute_tcgen05_search_candidate
        from .tcgen05.search_plan import enable_cute_tcgen05_search
        from .tcgen05.search_plan import tcgen05_tf32_layout_supported
        from .tcgen05_config.knobs import _mma_impl_unforced

        # The same structural analyzer gates tcgen05 search and codegen
        # for every matrix rank. This prevents transformed loads from
        # receiving a tcgen05-only search space that codegen later rejects.
        root_grid_block_ids = {
            tuple(block_ids) for block_ids in device_ir.grid_block_ids
        }
        mma_candidates = []

        def runs_again(candidate: _CuteMmaNode, node: torch.fx.Node) -> bool:
            """Whether a loop of the tile loop runs the product, K loop and all."""
            return not candidate.operands.has_hier_k and k_loop_in_a_loop(
                device_ir.graphs, node.graph
            )

        # Candidates whose operand is an in-register integer cast
        # (``_MmaOperandInfo.cast_dtype``): only the register-MMA
        # family lowers them, and it replaces the whole body of ONE
        # plain GEMM, so such a candidate enters the search only when
        # it is the kernel's single matmul and its stores are the
        # epilogue chains the family renders.
        cast_candidates: list[object] = []
        # For out0[...] = acc0, out1[...] = acc1 + r[...] the members
        # loop needs r disjoint from both outputs. The storage guard is
        # registered but its matrix is not recorded yet. Without its live
        # answer no members config enters the search.
        for graph_info in device_ir.graphs:
            for node in graph_info.graph.nodes:
                candidate = analyze_cute_mma_node(
                    node,
                    device_ir=device_ir,
                    allow_integer_casts=True,
                    allow_unbound=True,
                )
                if candidate is None:
                    continue
                if candidate.operands.prologue is not None and runs_again(
                    candidate, node
                ):
                    # Only a persistent pipeline has an operand prologue.
                    continue
                is_k_parts_anchor = (
                    candidate.k_parts is not None
                    and node is candidate.k_parts.anchor_dot
                )
                if candidate.requires_accumulator_seed and not is_k_parts_anchor:
                    continue
                if candidate.has_later_seeded_mma_loop:
                    continue
                if (
                    candidate.k_parts is not None
                    and node in candidate.k_parts.absorbed_dots
                ):
                    continue
                side_store_ignored_ifs = (
                    frozenset({candidate.operands.prologue.side_store.if_node})
                    if (
                        candidate.operands.prologue is not None
                        and candidate.operands.prologue.side_store is not None
                    )
                    else frozenset()
                )
                if (
                    not candidate.operands.rhs.rhs_is_grouped
                    and _side_effect_reads_a_tile(
                        device_ir, node, ignored_if_nodes=side_store_ignored_ifs
                    )
                    # A fragment program outside the ordinary store chains
                    # has its own ownership checks and diagnostics.
                    and analyze_tcgen05_matmul_store_chains(
                        device_ir.graphs, node, prove_aux_only_reorder=False
                    )
                    is not None
                ):
                    continue
                fixed_n = candidate.operands.rhs.rhs_fixed_n
                fixed_n_grid_ok = fixed_n is not None and (
                    (
                        fixed_n.tiled_n_block_id is not None
                        and (candidate.operands.m_block_id, fixed_n.tiled_n_block_id)
                        in root_grid_block_ids
                    )
                    or (
                        fixed_n.head_block_id is not None
                        and any(
                            set(g)
                            == {candidate.operands.m_block_id, fixed_n.head_block_id}
                            for g in root_grid_block_ids
                        )
                    )
                    or (
                        fixed_n.tiled_n_block_id is None
                        and fixed_n.head_block_id is None
                        and (candidate.operands.m_block_id,) in root_grid_block_ids
                    )
                )
                if (
                    not fixed_n_grid_ok
                    and candidate.operands.grid_block_ids not in root_grid_block_ids
                ):
                    if not candidate.operands.rhs.rhs_is_grouped:
                        continue
                    grouped_axes = _rank3_grouped_root_axes(
                        env,
                        device_ir,
                        m_block_id=candidate.operands.m_block_id,
                        n_block_id=candidate.operands.n_block_id,
                        k_block_id=candidate.operands.k_block_id,
                    )
                    leading_block_id = candidate.operands.leading_passthrough_block_id
                    if (
                        grouped_axes is None
                        or grouped_axes.segment_block_id is None
                        or leading_block_id is None
                        or env.canonical_block_id(grouped_axes.segment_block_id)
                        != env.canonical_block_id(leading_block_id)
                    ):
                        continue
                if candidate.k_parts is not None:
                    primary_part = candidate.k_parts.parts[
                        candidate.k_parts.primary_k_index
                    ]
                    lhs = primary_part.operands.lhs.terminal.meta.get("val")
                    rhs = primary_part.operands.rhs.terminal.meta.get("val")
                    if not candidate.operands.swapped:
                        candidate = dataclasses.replace(
                            candidate,
                            operands=candidate.k_parts.primary_operands_view(
                                candidate.operands
                            ),
                        )
                else:
                    lhs = candidate.lhs.meta.get("val")
                    rhs = candidate.rhs.meta.get("val")
                if not (
                    isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor)
                ):
                    continue
                if candidate.dual_b is not None and candidate.dual_b.shared_rhs:
                    lhs, rhs = rhs.mT, lhs.mT
                # Operand analysis may prove an FP32 upcast lossless.
                # Search must use the same source dtype as MMA codegen;
                # these are fake values, not changes to the FX inputs.
                # (A cast operand plans with the dtype the tensor core
                # multiplies, which is what the program casts to.)
                lhs = lhs.to(dtype=candidate.operands.lhs.mma_dtype)
                rhs = rhs.to(dtype=candidate.operands.rhs.mma_dtype)
                if candidate.operands.prologue is None and (
                    candidate.operands.lhs.cast_dtype is not None
                    or candidate.operands.rhs.cast_dtype is not None
                ):
                    from .cute_warp_mma_gemm import warp_mma_store_matches

                    try:
                        warp_mma_store_matches(
                            device_ir.graphs,
                            node,
                            candidate.operands,
                            allow_unbound=True,
                        )
                    except exc.BackendUnsupported:
                        continue
                    cast_candidates.append(candidate)
                mma_candidates.append((candidate, lhs, rhs, node))
        from .cute_warp_mma_gemm import warp_mma_body_reason

        def one_gemm_body() -> bool:
            """Whether the kernel is one GEMM body the register-MMA family
            may lower under some config."""
            return (
                len(mma_candidates) == 1
                and warp_mma_body_reason(
                    device_ir,
                    mma_candidates[0][3],
                    separate_launches=_roots_launch_separately(env, device_ir),
                )
                is None
            )

        # Drop slot-1 partner addmm nodes owned by a fused interleaved fixed-N
        # anchor so pipeline_smem_facts sees the fused single-GEMM candidate.
        interleaved_partners = {
            c.operands.rhs.rhs_fixed_n.interleaved_partner_addmm
            for c, _lhs, _rhs, _node in mma_candidates
            if c.operands.rhs.rhs_fixed_n is not None
            and c.operands.rhs.rhs_fixed_n.interleaved_partner_addmm is not None
        }
        if interleaved_partners:
            mma_candidates = [
                item for item in mma_candidates if item[3] not in interleaved_partners
            ]
        # A tcgen05 launch drops the lane indices for the whole kernel. In
        #     out[tile_y, tile_x] = a @ b
        #     scaled[tile_y, tile_x] = (c @ d) * tile_x.index
        # dropping only the second candidate would leave one product, whose
        # tcgen05 default the second store refuses. Drop both. Check the
        # products left after merging interleaved partners.
        # A product next to a store that no epilogue takes keeps the loops over
        # single elements. Loops that share a launch have rules of their own, and
        # a fragment epilogue plans every store of its kernel.
        #
        # Of the other stores that read no product, such as
        #     side[tile_y.begin, tile_x.begin] = 1.0
        # a flat launch runs each once per tile. A persistent one refuses them,
        # since its warps walk the tiles in loops of their own, and only such a
        # launch transforms an operand. Atomics have a rule of their own
        # (``atomic_ops.reject_atomics_beside_warp_roles``).
        beside = {
            node: _stores_beside_the_epilogue(device_ir, node, candidate)
            for candidate, _, _, node in mma_candidates
            if (
                candidate.operands.has_leading_passthrough
                or len(device_ir.root_ids) == 1
                or _phases_launch_in_turn(env, device_ir)
            )
            and not candidate.requires_fragment_epilogue
            and not candidate.operands.rhs.rhs_is_grouped
            and candidate.operands.rhs.rhs_segment_group is None
            and candidate.operands.rhs.rhs_packed_group is None
        }
        of_product = _reads_a_product(device_ir)
        flat_only = any(
            store.target is memory_ops.store and not of_product(store)
            for stores in beside.values()
            for store in stores
        )
        # Code generation takes an FP32 product to tcgen05 only if its epilogue stores
        # what the kernel computes from it (``_tcgen05_fp32_lowering_blocked``). Of
        #     out[tile_y, tile_x] = acc - acc.sum(-1, keepdim=True)
        # only the epilogue of 16-bit operands is one that does.
        fp32_without_a_store = any(
            candidate.operands.lhs.mma_dtype == torch.float32
            and analyze_tcgen05_matmul_store_chains(device_ir.graphs, node) is None
            for candidate, _, _, node in mma_candidates
        )
        if (
            fp32_without_a_store
            or any(
                candidate.output_store_analysis is None
                and not candidate.direct_stores_only
                and candidate.dual_b is None
                for candidate, _, _, _ in mma_candidates
            )
            or any(
                (flat_only and candidate.operands.prologue is not None)
                or _needs_an_element_of_a_tile(
                    device_ir, beside.get(node, ()), of_product
                )
                for candidate, _, _, node in mma_candidates
            )
        ):
            config_spec.tcgen05.fp32_product_without_tcgen05_store = (
                fp32_without_a_store and len(mma_candidates) == 1
            )
            mma_candidates.clear()
        # Loops that share one launch cannot take the tcgen05 pipeline, which
        # gives each warp a role. In
        #     for y, x in hl.tile([136, 200]):
        #         ...
        #         out[y, x] = acc    # a @ b
        #     for i in hl.tile(100):
        #         rows[i] = torch.amax(c[i, :], -1)
        # a search for it would hold the first tile at 64x8 or more, and the
        # default would leave no threads to the reduction of the second loop.
        # Loops that depend on one another wait at barriers. Such a kernel
        # keeps its search.
        one_launch = (
            len(device_ir.grid_block_ids) > 1
            and not _roots_launch_separately(env, device_ir)
            and not _roots_depend_on_one_another(device_ir)
        )
        if one_launch and len(mma_candidates) == 1:
            mma_candidates.clear()
        # Nor does a product under an ``if`` of the device that adds the bias
        # b[0, tile_n]. Its default tile would be one of a persistent CTA, which does
        # not compile there (KNOWN_GAPS.md,
        # cute-persistent-tcgen05-contraction-under-an-if).
        from .cute_mma import _config_picks_the_side
        from .loop_nesting import k_loop_branches

        if any(
            any(
                not _config_picks_the_side(branch)
                for branch in k_loop_branches(device_ir.graphs, node.graph)
            )
            and _adds_the_only_row(device_ir, node)
            for _, _, _, node in mma_candidates
        ):
            mma_candidates.clear()
        gemm_body = one_gemm_body()
        if cast_candidates and not gemm_body:
            # Only the register-MMA family lowers a cast operand, and only
            # for a kernel of one GEMM body.
            mma_candidates = [
                item for item in mma_candidates if item[0] not in cast_candidates
            ]
            cast_candidates = []
            gemm_body = one_gemm_body()
        config_spec.tcgen05.product_in_a_loop = any(
            runs_again(candidate, node)
            for candidate, _lhs, _rhs, node in mma_candidates
        )
        # A contraction under an ``if`` the device decides compiles on the
        # flat one-CTA tile alone (KNOWN_GAPS.md,
        # cute-persistent-tcgen05-contraction-under-an-if): the planner's
        # newer persistent-only admissions skip it.
        side_store_if_gids = {
            gid
            for candidate, _lhs, _rhs, _node in mma_candidates
            if candidate.operands.prologue is not None
            and candidate.operands.prologue.side_store is not None
            for gid in (
                candidate.operands.prologue.side_store.if_graph_id,
                candidate.operands.prologue.side_store.else_graph_id,
            )
        }
        device_if = any(
            isinstance(graph, IfGraphInfo) and graph.graph_id not in side_store_if_gids
            for graph in device_ir.graphs
        )
        # A GEMM of one row runs the tcgen05 family's zero-filled tile
        # (``tcgen05_shape_rejected``), and the register-MMA family, which
        # runs the row as one partial 16-row tile, is offered beside it
        # (``CuteTcgen05SearchPlan.single_row``). The planner offers that
        # family for one row only where it can run the kernel: one GEMM
        # body its detector takes (``gemm_body``, the kernel's single
        # matmul among its conditions as for a cast operand) that meets
        # the conditions of ``warp_mma_sole_family_reason``, where
        # ``HELION_CUTE_MMA_IMPL`` names no implementation (one that does,
        # ``tcgen05`` too, asked for another lowering than this family's),
        # and where the family's grid is allowed: it runs the flat pid type
        # alone, which ``autotune_force_persistent`` takes away. Any other
        # one-row GEMM keeps the plan it has without this family.
        # The question is asked of a static, unbatched M of one alone, on
        # the program's operands as written (no such GEMM binds swapped
        # below: ``tcgen05_swap_ab_preferred`` takes eight rows or more):
        # no other GEMM's plan reads the answer.
        single_row_family = False
        if (
            gemm_body
            and _mma_impl_unforced()
            and "flat" in config_spec.allowed_pid_types
            and not mma_candidates[0][0].operands.has_leading_passthrough
            and _warp_mma_static_int(env, mma_candidates[0][0].operands.lhs.matrix_rows)
            == 1
        ):
            from .cute_warp_mma_gemm import warp_mma_sole_family_reason

            single_row_family = (
                warp_mma_sole_family_reason(
                    device_ir, mma_candidates[0][3], mma_candidates[0][0]
                )
                is None
            )
        # (``CuteTcgen05SearchPlan.host_layouts_bound``)
        # A binding made for an unversioned AOT bundle
        # (``ConfigSpec.unversioned_aot_bundle``) is planned like one whose
        # host code is not proven: the register-MMA family keeps the whole
        # M tiles it ran there before it took a partial one. The family's
        # module imports its runtime helpers, which the bundle's standalone
        # export does not take, and a GEMM of a ragged M or of one row ran
        # the tcgen05 family's code there, which a bundle can export. The
        # plan reads what the binding knew when it was made; a cache that
        # takes the binding afterwards is each config's to answer for
        # (``facts._warp_mma_whole_m``).
        from .promote_output_axis import host_changes_no_tensor_in_place

        host_layouts_bound = (
            not config_spec.unversioned_aot_bundle
            and device_ir.host_function is not None
            and host_changes_no_tensor_in_place(device_ir.host_function)
        )

        def small_n_flags(
            candidates: list[tuple[_CuteMmaNode, torch.Tensor, torch.Tensor, object]],
        ) -> tuple[bool, bool]:
            return (
                bool(candidates)
                and all(
                    candidate.supports_small_n_role_local_tma
                    for candidate, _lhs, _rhs, _node in candidates
                ),
                bool(candidates)
                and all(
                    candidate.supports_small_n_scalar_fallback
                    for candidate, _lhs, _rhs, _node in candidates
                ),
            )

        def plan_candidate(
            candidate: _CuteMmaNode,
            lhs: torch.Tensor,
            rhs: torch.Tensor,
            node: torch.fx.Node,
            flags: tuple[bool, bool],
        ) -> _CuteTcgen05SearchPlanningResult:
            alone = (
                len(mma_candidates) == 1
                and candidate.staged_epilogue is None
                and not device_ir.noncanonical_task_origin_block_ids
            )
            copied = bool(config_spec.tcgen05.precopies)
            stored_as_it_is = (
                alone
                and not flat_only
                and not device_if
                and not candidate.member_chains
                and candidate.dual_b is None
                and candidate.operands.prologue is None
                and _cute_tcgen05_epilogue_operands(device_ir, node) == "none"
                and _cute_tcgen05_radix_store(device_ir, node) is None
            )
            return _plan_cute_tcgen05_search_candidate(
                lhs,
                rhs,
                has_leading_passthrough=(candidate.operands.has_leading_passthrough),
                leading_passthrough_block_ids=(
                    candidate.operands.leading_passthrough_block_ids
                ),
                contraction_under_device_if=device_if or flat_only,
                supports_small_n_role_local_tma=flags[0],
                supports_small_n_scalar_fallback=flags[1],
                allow_dynamic_hints=(
                    candidate.operands.rhs.rhs_segment_group is not None
                    or candidate.operands.rhs.rhs_packed_group is not None
                ),
                lhs_source=(
                    candidate.operands.lhs.logical_fake
                    if candidate.operands.lhs.hier_k is not None
                    or candidate.operands.lhs.singleton_zero_view is not None
                    else candidate.operands.lhs.source_fake
                ),
                rhs_source=(
                    candidate.operands.rhs.logical_fake
                    if candidate.operands.rhs.rhs_fixed_n is not None
                    or candidate.operands.rhs.hier_k is not None
                    or candidate.operands.rhs.singleton_zero_view is not None
                    else candidate.operands.rhs.source_fake
                ),
                rhs_is_grouped=(
                    candidate.operands.rhs.rhs_is_grouped
                    or candidate.operands.rhs.rhs_segment_group is not None
                ),
                operands_permuted=(
                    candidate.operands.lhs.source_to_logical_order is not None
                    or candidate.operands.rhs.source_to_logical_order is not None
                ),
                lhs_permuted=(
                    candidate.operands.lhs.source_to_logical_order is not None
                ),
                rhs_permuted=(
                    candidate.operands.rhs.source_to_logical_order is not None
                ),
                operand_casts=candidate in cast_candidates,
                batched_ab_tma=(
                    candidate.operands.has_leading_passthrough
                    and batched_ab_tma_provable(env, candidate.operands)
                ),
                dual_b_count=2 if candidate.dual_b is not None else 1,
                override_static_n=(
                    candidate.operands.rhs.rhs_fixed_n.total_n
                    if candidate.operands.rhs.rhs_fixed_n is not None
                    else None
                ),
                override_static_k=candidate.operands.hier_k_total,
                prologue_static_k=(
                    candidate.operands.prologue.k_size
                    if candidate.operands.prologue is not None
                    and candidate.operands.prologue.k_stride_factor > 1
                    else None
                ),
                swapped_prologue=(
                    candidate.operands.swapped
                    and candidate.operands.prologue is not None
                ),
                has_prologue=candidate.operands.prologue is not None,
                simt_gemv_b_cast=simt_gemv_prologue_b_cast_facts(candidate.operands),
                single_row_family=single_row_family,
                host_layouts_bound=host_layouts_bound,
                alone=alone,
                operands_copied=copied,
                tma_loads=stored_as_it_is
                and (copied or operands_tma_provable(env, candidate.operands)),
                stored_as_it_is=stored_as_it_is,
                allow_small_m_sibling=multi_phase_swapped,
            )

        one_swap_group = (
            bool(mma_candidates)
            and not cast_candidates
            and len(mma_candidates) == max(1, len(mma_candidates[0][0].member_chains))
            and all(
                item[0].member_chains == mma_candidates[0][0].member_chains
                for item in mma_candidates
            )
        )
        should_swap = False
        multi_phase_swapped = False
        if one_swap_group and tcgen05_swap_ab_preferred(
            mma_candidates[0][0], mma_candidates[0][3], device_ir.graphs
        ):
            plain_plan = (
                plan_candidate(*mma_candidates[0], small_n_flags(mma_candidates)).plan
                if gemm_body
                else None
            )
            # A plain GEMM the register-MMA family lowers keeps that family
            # (whose detector takes the program's operands unpermuted, in
            # the root's (M, N) order; ``enable_cute_tcgen05_search`` offers
            # it for an admitted plan of one GEMM body): it stays plain.
            # The orientation is every config's and the swapped view has no
            # register-MMA lowering, so a bind-time swap would take the
            # family's seeds from the search: bf16 16x4096x4096 over
            # K-contiguous weights on GB300, cold full-effort searches, 9.19
            # us on the family's 16x16 K ring (0.75 of cuBLAS) against 10.04
            # on the swapped tile (0.85). Beyond the family's latency-bound
            # regime (``CuteTcgen05SearchPlan.warp_mma_latency_bound``) the
            # GEMM stays plain only where a config's ``tcgen05_swap_ab`` can
            # run the swapped tile as the autotune-off default
            # (``_config_swap_default_serves``,
            # ``CuteTcgen05Config.swap_ab_default_preferred``); elsewhere it
            # binds swapped.
            stays_plain = (
                plain_plan is not None
                and plain_plan.warp_mma_admitted
                and gemm_body
                and mma_candidates[0][0].operands.prologue is None
            )
            swapped_default = (
                stays_plain
                and plain_plan is not None
                and not plain_plan.warp_mma_latency_bound
            )
            if swapped_default and not _config_swap_default_serves(
                env, device_ir, mma_candidates[0][0], plain_plan
            ):
                stays_plain = swapped_default = False
            should_swap = not stays_plain
            config_spec.tcgen05.swap_ab_default_preferred = swapped_default
        elif (
            not one_swap_group
            and len(device_ir.root_ids) >= 2
            and len(mma_candidates) == len(device_ir.root_ids)
            and not cast_candidates
            and all(
                tcgen05_swap_ab_multi_phase_admissible(cand, node, device_ir.graphs)
                for cand, _lhs, _rhs, node in mma_candidates
            )
            and any(
                tcgen05_swap_ab_preferred(cand, node, device_ir.graphs)
                for cand, _lhs, _rhs, node in mma_candidates
            )
        ):
            # Multi-phase skinny-M GEMM kernel (e.g. decode LoRA one-launch):
            # swap every phase into the same transposed orientation so a narrow
            # sibling (r=16) shares the one-CTA tile (bm'=64/128, bn'=M) with
            # its wide partner (N=4096).
            should_swap = True
            multi_phase_swapped = True
        if should_swap:
            # The kernel's admitted GEMM(s) over few rows run swapped
            # (``CuteTcgen05Config.swap_ab_nodes``): from here on the analysis
            # hands every caller its swapped view, whose operands are the
            # program's B and A transposed.
            config_spec.tcgen05.swap_ab_nodes = frozenset(
                swap_node.name for _plain, _lhs, _rhs, swap_node in mma_candidates
            )
            swapped_candidates = []
            for _plain, lhs, rhs, swap_node in mma_candidates:
                swapped = analyze_cute_mma_node(
                    swap_node,
                    device_ir=device_ir,
                    allow_integer_casts=True,
                    allow_unbound=True,
                )
                assert swapped is not None and swapped.operands.swapped
                swapped_candidates.append((swapped, rhs.mT, lhs.mT, swap_node))
            mma_candidates = swapped_candidates
        flags = small_n_flags(mma_candidates)
        search_candidates = []
        planning_results = []
        for candidate, lhs, rhs, node in mma_candidates:
            if candidate.dual_b is not None and not dual_b_base_aligned_provable(
                env,
                candidate.dual_b,
                lhs_tensor=candidate.operands.lhs.source_fake,
                rhs0_tensor=candidate.operands.rhs.source_fake,
            ):
                continue
            planning_result = plan_candidate(candidate, lhs, rhs, node, flags)
            planning_results.append(planning_result)
            search_plan = planning_result.plan
            if (
                candidate.operands.rhs.rhs_fixed_n is not None
                and search_plan is not None
            ):
                fn = candidate.operands.rhs.rhs_fixed_n
                max_m = (
                    256
                    if search_plan.static_m is None or search_plan.static_m >= 256
                    else search_plan.max_search_m
                )
                search_plan = dataclasses.replace(
                    search_plan,
                    static_n=fn.total_n,
                    min_search_n=fn.width,
                    max_search_n=fn.width,
                    max_search_m=max(search_plan.max_search_m, max_m),
                )
            if candidate.operands.has_hier_k and search_plan is not None:
                k_in = candidate.operands.hier_k_inner_size
                assert k_in is not None
                max_hier_bk = hier_k_max_bk(
                    k_in,
                    candidate.operands.lhs.mma_dtype,
                    mma_k=search_plan.mma_k,
                    max_search_k=search_plan.max_search_k,
                )
                if max_hier_bk < search_plan.mma_k:
                    search_plan = None
                else:
                    search_plan = dataclasses.replace(
                        search_plan,
                        max_search_k=min(search_plan.max_search_k, max_hier_bk),
                    )
            if search_plan is None or not candidate.supports_tcgen05_search_plan(
                search_plan
            ):
                continue
            search_plan = tcgen05_fragment_epilogue_search_plan(
                candidate, search_plan, config_spec
            )
            if search_plan is None:
                continue
            if candidate.member_chains and not tcgen05_member_major(candidate):
                # A members loop stacks its members' B tiles into one MMA
                # (``cute_mma._mma_member_chains``): its N is members x bn,
                # at most one MMA's 256 columns. (Member-major tiles are one
                # member's: a plain GEMM's N range.)
                members = len(candidate.member_chains)
                member_cap = 1 << ((256 // members).bit_length() - 1)
                # an N-major member share is whole 64-column swizzle atoms
                member_floor = (
                    32 if candidate.operands.rhs.matrix_major == "col" else 64
                )
                member_max_n = min(search_plan.max_search_n, member_cap)
                member_min_n = max(search_plan.min_search_n, member_floor)
                if member_max_n < member_min_n:
                    continue
                search_plan = dataclasses.replace(
                    search_plan,
                    max_search_n=member_max_n,
                    min_search_n=member_min_n,
                )
            search_candidates.append((candidate, lhs, search_plan))
        analysis_keys = {
            (
                candidate.operands.output_block_ids,
                candidate.operands.k_block_id,
                candidate.operands.lhs.mma_dtype,
            )
            for candidate, _lhs, _plan in search_candidates
        }
        # Every dynamic candidate can change the accepted analysis-key
        # set on a later binding. Publish all source-backed guards only
        # after every candidate has observed the same compile state.
        single_analysis = _finalize_cute_tcgen05_search_planning(
            env,
            planning_results,
            analysis_keys,
        )
        from .ordered_phases import independent_roots

        if env_state.fission_plan is None and (
            (env.has_barrier or independent_roots(device_ir))
            and len(device_ir.root_ids) > 1
            and _enable_cute_phase_mma_search(
                env,
                device_ir,
                planning_results,
                search_candidates,
                mma_candidates,
            )
        ):
            # An ordered ``hl.barrier()`` chain plans per phase
            # whenever its phases prove out, with one GEMM phase as
            # with several: each GEMM launch owns its tile triple,
            # budget and per-launch pid type, and the plain phases
            # their layout knobs.  A chain the per-phase planner
            # declines takes the standalone surface below.
            pass
        # On a shared grid, e.g. a members loop followed by
        # for t in hl.tile(m): other[t] = x[t, 0], the members producer
        # requires a persistent pid but restrict_tcgen05_multi_root_search
        # rules those out. Planning it here leaves no valid pid type.
        # Of several products in one launch, planning may keep one.
        #
        # out[i, j] = x @ w and other[i, j] = y[:, ::2] @ v in TF32, which both sum over a
        # loop of their own, are one launch. TMA cannot load y[:, ::2], so only the first
        # product has a plan. Code generation refused its default for the second: "load
        # reads per-element tile coordinates beside a collective matmul".
        elif (
            single_analysis
            and not (
                config_spec.tcgen05.multi_root_kernel
                and env_state.fission_plan is None
                and (one_launch or search_candidates[0][0].member_chains)
            )
            and not (
                cute_fp32_dot_uses_tf32()
                and any(
                    candidate.operands.lhs.mma_dtype == torch.float32
                    and not tcgen05_tf32_layout_supported(
                        candidate.operands.lhs.matrix_major,
                        candidate.operands.rhs.matrix_major,
                    )
                    for candidate, _lhs, _rhs, _node in mma_candidates
                )
            )
        ):
            candidate, lhs, search_plan = search_candidates[0]
            mma_node = next(
                node for item, _lhs, _rhs, node in mma_candidates if item is candidate
            )
            dual_b = candidate.dual_b
            is_dual_b = dual_b is not None
            dual_b_has_preact = dual_b is not None and dual_b.has_preact
            dual_b_preact_dtype_bytes = (
                dual_b.interleaved_store.tensor.element_size()
                if (dual_b is not None and dual_b.interleaved_store is not None)
                else 0
            )
            dual_b_interleaved_only = (
                dual_b is not None and dual_b.combined_store is None
            )
            output_store_facts = (
                (
                    dual_b.primary_output_tensor.element_size(),
                    2 if (dual_b_has_preact and not dual_b_interleaved_only) else 1,
                )
                if dual_b is not None
                else _cute_tcgen05_output_store_facts(device_ir, mma_node)
            )
            is_k_parts = candidate.k_parts is not None
            # Epilogue 2-D auxiliary row reductions (e.g. ``sum(part[tm, :],
            # dim=-1)``) lower as an in-register per-row loop inside the
            # tcgen05 epilogue (``_AuxiliaryTensorLoadExpr.colvec_row_reduce``),
            # so mark their exclusively-owned reduction block_ids inactive
            # before ``normalize_reduction_threads``.
            epilogue_rr_nodes = (
                {
                    leaf.colvec_row_reduce_node
                    for _store_node, chain in (
                        analyze_tcgen05_matmul_store_chains(device_ir.graphs, mma_node)
                        or ()
                    )
                    for leaf in chain.auxiliary_tensor_loads
                    if leaf.colvec_row_reduce_node is not None
                }
                if not candidate.operands.rhs.rhs_is_grouped
                and candidate.operands.rhs.rhs_segment_group is None
                and candidate.operands.rhs.rhs_packed_group is None
                else set()
            )
            if epilogue_rr_nodes:
                from ..device_ir import ReductionLoopGraphInfo

                owned_rr_bids = {
                    lw.block_index
                    for n in epilogue_rr_nodes
                    if isinstance((lw := n.meta.get("lowering")), ReductionLowering)
                    and lw.block_index is not None
                }
                external_rr_bids = {
                    lw.block_index
                    for gi in device_ir.graphs
                    if not isinstance(gi, ReductionLoopGraphInfo)
                    for n in gi.graph.nodes
                    if n not in epilogue_rr_nodes
                    and isinstance((lw := n.meta.get("lowering")), ReductionLowering)
                    and lw.block_index is not None
                }
                rr_inactive = owned_rr_bids - external_rr_bids
                config_spec.reduction_block_ids.difference_update(rr_inactive)
                config_spec.cute_inactive_tile_block_ids.update(rr_inactive)
                for red_spec in config_spec.reduction_loops:
                    if red_spec.block_id in rr_inactive:
                        red_spec.persistent_reason = "tcgen05 epilogue row reduction"
            config_spec._cute_tcgen05_config.fission_bundle = (
                env_state.fission_plan is not None
            )
            stage1_info = None
            if (
                env_state.fission_plan is not None
                and env_state.fission_plan.row_stats_region_indices
            ):
                from .materialized_fission_codegen import (
                    stage1_graphs_and_reduction_block_ids,
                )

                stage1_info = stage1_graphs_and_reduction_block_ids(
                    device_ir, env_state.fission_plan
                )
            if (
                env_state.fission_plan is not None
                and env_state.fission_plan.row_stats_region_indices
            ):
                gemm_bids = {
                    candidate.operands.m_block_id,
                    candidate.operands.n_block_id,
                    candidate.operands.k_block_id,
                }
                stage1_red_bids = stage1_info[1] if stage1_info is not None else set()
                stats_specs = [
                    (idx, sp)
                    for idx, sp in enumerate(config_spec.block_sizes)
                    if sp.block_id not in gemm_bids
                ]
                if len(stats_specs) == 2:
                    (sm_i, _sm_sp), (sk_i, sk_sp) = stats_specs
                    sk_hint = (
                        sk_sp.size_hint if isinstance(sk_sp.size_hint, int) else 512
                    )
                    sk_pow2 = 1 << (max(32, sk_hint).bit_length() - 1)
                    config_spec._cute_tcgen05_config.row_stats_stage_block_sizes = (
                        (sm_i, 1),
                        (sk_i, min(512, sk_pow2)),
                    )
                elif len(stats_specs) == 1 and config_spec.reduction_loops:
                    sm_i, _sm_sp = stats_specs[0]
                    config_spec._cute_tcgen05_config.row_stats_stage_block_sizes = (
                        (sm_i, 1),
                    )
                    # Identify Stage 0's own reduction loop slot (excluding any
                    # reduction block owned by Stage 1, e.g. epilogue row reduce).
                    rl_specs = config_spec.reduction_loops
                    rl_match = next(
                        (
                            (idx, sp)
                            for idx, sp in enumerate(rl_specs)
                            if sp.block_id not in stage1_red_bids
                            and sp.block_id
                            not in config_spec.cute_inactive_tile_block_ids
                        ),
                        None,
                    )
                    if rl_match is not None:
                        rl_idx, red_spec = rl_match
                        red_bid = red_spec.block_id
                        k_hint = (
                            red_spec.size_hint
                            if isinstance(red_spec.size_hint, int)
                            else 1024
                        )
                        vec = 8 if k_hint % 8 == 0 else (4 if k_hint % 4 == 0 else 1)
                        # Keep exact divisibility by ``threads * vec`` on wide
                        # non-pow2 widths (e.g. K=3072 -> 128*8=1024) so Stage 0
                        # keeps 128-bit vectorized loads without tail masks. For
                        # short non-pow2 widths <= 2048 (e.g. K=768, 1536) where
                        # the low-bit divisor leaves too few threads (32 or 64)
                        # in a rolled loop, prefer a single unrolled pass across
                        # next_pow2 threads (128 for K=768, 256 for K=1536).
                        unroll_short_non_pow2 = False
                        if k_hint % (32 * vec) == 0:
                            k_vecs = k_hint // vec
                            pow2_div = min(256, k_vecs & -k_vecs)
                            next_pow2 = min(
                                256, max(32, 1 << (k_vecs - 1).bit_length())
                            )
                            if k_hint <= 2048 and pow2_div < next_pow2:
                                threads = next_pow2
                                unroll_short_non_pow2 = True
                            else:
                                threads = pow2_div
                        else:
                            threads_target = max(32, k_hint // vec)
                            threads_pow2 = 1 << (threads_target.bit_length() - 1)
                            threads = min(256, max(32, threads_pow2))
                        nt_specs = config_spec.num_threads
                        nt_idx = next(
                            (
                                idx
                                for idx, sp in enumerate(nt_specs)
                                if sp.block_id == red_bid
                            ),
                            -1,
                        )
                        vw_specs = config_spec.cute_vector_widths
                        vw_idx = next(
                            (
                                idx
                                for idx, sp in enumerate(vw_specs)
                                if sp.block_id == red_bid
                            ),
                            -1,
                        )
                        chunk = threads * vec
                        red_loop: int | None = (
                            None
                            if unroll_short_non_pow2
                            else (
                                chunk
                                if (k_hint >= chunk and k_hint % chunk == 0)
                                else (None if k_hint <= 4096 else 1024)
                            )
                        )
                        if red_loop is not None and red_loop < threads * vec:
                            threads = max(32, red_loop // vec)
                        config_spec._cute_tcgen05_config.row_stats_reduction_seed = (
                            len(rl_specs),
                            rl_idx,
                            len(nt_specs),
                            nt_idx,
                            threads,
                            len(vw_specs),
                            vw_idx,
                            vec,
                            red_loop,
                        )
            if (
                env_state.fission_plan is not None
                and env_state.fission_plan.row_stats_region_indices
            ):
                has_extra_reduction = stage1_info is None or bool(
                    stage1_info[1] - {candidate.operands.k_block_id}
                )
            else:
                has_extra_reduction = bool(
                    config_spec.reduction_block_ids - {candidate.operands.k_block_id}
                )
            dense_swap_ab_plain_kernel = (
                len(mma_candidates) == 1
                and not cast_candidates
                and not config_spec.tcgen05.swap_ab_nodes
                and (
                    env_state.fission_plan is None
                    or bool(env_state.fission_plan.row_stats_region_indices)
                )
                and not device_ir.has_atomic_ops()
                and not has_extra_reduction
                and _tcgen05_swap_ab_skinny_admissible(
                    candidate, mma_node, device_ir.graphs
                )
            )
            config_spec._cute_tcgen05_config.dual_b_allowed_stores = (
                dual_b.all_stores if dual_b is not None else None
            )
            config_spec._cute_tcgen05_config.staged_epilogue = (
                candidate.staged_epilogue is not None
            )
            config_spec._cute_tcgen05_config.k_parts_count = (
                len(candidate.k_parts.parts) if candidate.k_parts is not None else 1
            )
            pending_tile_factor = None
            if config_spec.tcgen05.tile_factor is None:
                pending_tile_factor = analyze_tcgen05_tile_factor(
                    device_ir,
                    mma_node,
                    m_block_id=candidate.operands.m_block_id,
                    n_block_id=candidate.operands.n_block_id,
                )
                if pending_tile_factor is not None:
                    config_spec.tcgen05.tile_factor = pending_tile_factor
                    max_widened = (
                        pending_tile_factor.logical_size
                        * pending_tile_factor.paired_scale
                        * max(pending_tile_factor.allowed_factors)
                    )
                    if pending_tile_factor.axis == "m":
                        max_n = search_plan.max_search_n
                        if pending_tile_factor.secondary_block_id is not None:
                            max_n = max(
                                max_n,
                                pending_tile_factor.secondary_logical_size
                                * max(pending_tile_factor.allowed_factors),
                            )
                        search_plan = dataclasses.replace(
                            search_plan,
                            max_search_m=max(search_plan.max_search_m, max_widened),
                            max_search_n=max_n,
                        )
                    else:
                        search_plan = dataclasses.replace(
                            search_plan,
                            max_search_n=max(search_plan.max_search_n, max_widened),
                        )
            prologue = candidate.operands.prologue
            side_k = candidate.side_k_reduction
            is_prologue = prologue is not None or side_k is not None
            prologue_tma_store_available = True
            if is_prologue:
                from .cute_mma import tcgen05_sinks_only

                prologue_tma_store_available = not tcgen05_sinks_only(
                    device_ir.graphs, mma_node
                )
            if side_k is not None:
                from ..device_ir import ReductionLoopGraphInfo

                owned_sk_bids = set(side_k.reduce_loop_graph.block_ids)
                external_sk_bids = {
                    lw.block_index
                    for gi in device_ir.graphs
                    if not isinstance(gi, ReductionLoopGraphInfo)
                    and gi is not side_k.reduce_loop_graph
                    for n in gi.graph.nodes
                    if isinstance((lw := n.meta.get("lowering")), ReductionLowering)
                    and lw.block_index is not None
                }
                sk_inactive = (
                    owned_sk_bids - external_sk_bids - {candidate.operands.k_block_id}
                )
                config_spec.reduction_block_ids.difference_update(sk_inactive)
                config_spec.cute_inactive_tile_block_ids.update(sk_inactive)
            col_sinks_for_mma = tcgen05_row_reduction_sinks(device_ir.graphs, mma_node)
            # A staged reduction consumes one accumulator per work tile.
            # A paired M tile emits two producer_commit() calls but just
            # one consumer_release(), even when it also stores the matrix.
            config_spec.tcgen05.has_reduction_sink = (
                bool(col_sinks_for_mma) or candidate.staged_epilogue is not None
            )
            enable_cute_tcgen05_search(
                lhs,
                plan=search_plan,
                m_block_id=candidate.operands.m_block_id,
                n_block_id=candidate.operands.n_block_id,
                k_block_id=(
                    candidate.k_parts.primary_k_block_id
                    if candidate.k_parts is not None
                    else candidate.operands.k_block_id
                ),
                input_dtype=candidate.operands.lhs.mma_dtype,
                has_leading_passthrough=(candidate.operands.has_leading_passthrough),
                explicit_epi_tile_compatible=all(
                    item.explicit_epi_tile_compatible
                    for item, _lhs, _plan in search_candidates
                ),
                leading_block_id=(candidate.operands.leading_passthrough_block_id),
                # The register-MMA family replaces the whole device
                # body of ONE GEMM (its root tile loop around its K
                # loop); kernels with several matmuls keep tcgen05.
                warp_mma_plain_kernel=(
                    gemm_body
                    and not is_dual_b
                    and not is_k_parts
                    and (
                        not is_prologue
                        or (
                            candidate.operands.prologue is not None
                            and candidate.operands.prologue.raw_mode == "tma_shifted"
                        )
                    )
                ),
                dense_swap_ab_plain_kernel=(
                    dense_swap_ab_plain_kernel
                    and not is_dual_b
                    and not is_k_parts
                    and not is_prologue
                ),
                simt_gemv_plain_kernel=(
                    not is_dual_b
                    and not is_k_parts
                    and (
                        (dense_swap_ab_plain_kernel and not is_prologue)
                        or (
                            is_prologue
                            and len(mma_candidates) == 1
                            and not cast_candidates
                            and not (
                                config_spec.reduction_block_ids
                                - {candidate.operands.k_block_id}
                            )
                            and not device_ir.has_atomic_ops()
                            and env_state.fission_plan is None
                            and simt_gemv_prologue_b_cast_facts(candidate.operands)
                            is not None
                        )
                    )
                ),
                flat_only=flat_only,
                output_dtype_bytes=output_store_facts[0],
                output_stores=output_store_facts[1],
                epilogue_operands=(
                    "other"
                    if is_dual_b
                    else _cute_tcgen05_epilogue_operands(device_ir, mma_node)
                ),
                radix_store=(
                    None
                    if is_dual_b
                    else _cute_tcgen05_radix_store(device_ir, mma_node)
                ),
                operands_tma_aligned=_cute_tcgen05_operands_tma_aligned(
                    device_ir, mma_node, candidate
                ),
                inputs_tma_aligned=_cute_tcgen05_operands_tma_aligned(
                    device_ir, mma_node, candidate, outputs=False
                ),
                member_count=len(candidate.member_chains) or 1,
                member_b_k_major=candidate.operands.rhs.matrix_major == "col",
                member_major=tcgen05_member_major(candidate),
                member_major_offered=tcgen05_member_major_offered(candidate),
                dual_b_count=2 if is_dual_b else 1,
                dual_b_shared_rhs=dual_b is not None and dual_b.shared_rhs,
                dual_b_has_preact=dual_b_has_preact,
                dual_b_preact_dtype_bytes=dual_b_preact_dtype_bytes,
                dual_b_interleaved_only=dual_b_interleaved_only,
                has_col_reduction_sink=any(
                    sink_uses_col_exchange(sink) for sink in col_sinks_for_mma
                ),
                fixed_n_width=(
                    candidate.operands.rhs.rhs_fixed_n.width
                    if candidate.operands.rhs.rhs_fixed_n is not None
                    else None
                ),
                prologue_side=(
                    "AB"
                    if candidate.operands.secondary_prologue is not None
                    else (
                        prologue.side
                        if prologue is not None
                        else ("A" if side_k is not None else None)
                    )
                ),
                prologue_fixed_k=(
                    prologue.fixed_k_block_size is not None
                    if prologue is not None
                    else False
                ),
                prologue_fixed_bk=(
                    prologue.effective_fixed_bk if prologue is not None else 64
                ),
                prologue_paired_k=(
                    prologue.paired_k is not None if prologue is not None else False
                ),
                prologue_paired_half_k=(
                    prologue.paired_k.half_k
                    if prologue is not None and prologue.paired_k is not None
                    else 0
                ),
                prologue_raw_mode=(
                    prologue.raw_mode if prologue is not None else "inplace"
                ),
                prologue_raw_itemsize=(
                    prologue.raw_dtype.itemsize if prologue is not None else 2
                ),
                prologue_is_packed_int4=(
                    prologue.is_packed_int4 if prologue is not None else False
                ),
                prologue_is_mn_major=(
                    prologue.is_mn_major if prologue is not None else False
                ),
                prologue_is_batched=(
                    prologue.is_batched if prologue is not None else False
                ),
                prologue_can_coop_n2=(
                    prologue.can_coop_n2()
                    if (
                        prologue is not None
                        and candidate.operands.secondary_prologue is None
                        and side_k is None
                    )
                    else False
                ),
                prologue_min_bn=(
                    16
                    if (
                        prologue is not None
                        and prologue.side == "B"
                        and prologue.raw_mode == "compact_tma"
                        and prologue.is_mn_major
                        and prologue.raw_dtype.itemsize == 1
                    )
                    else 8
                ),
                prologue_side_2d_modes=tuple(
                    s.mode for p in candidate.operands.all_prologues for s in p.side_2d
                ),
                prologue_side_2d_itemsizes=tuple(
                    s.raw_dtype.itemsize
                    for p in candidate.operands.all_prologues
                    for s in p.side_2d
                ),
                prologue_side_2d_sides=tuple(
                    p.side for p in candidate.operands.all_prologues for _s in p.side_2d
                ),
                prologue_has_k_vecs=(
                    bool(prologue.k_vecs) if prologue is not None else False
                ),
                a_prologue_k_vec_count=(
                    tmem_a_kvec_tma_eligible_count(
                        env,
                        prologue,
                        input_dtype=candidate.operands.lhs.mma_dtype,
                        k_total_size=(
                            candidate.operands.rhs.matrix_rows
                            if isinstance(candidate.operands.rhs.matrix_rows, int)
                            else None
                        ),
                    )
                    if prologue is not None
                    else 0
                ),
                prologue_has_group_vecs=(
                    bool(prologue.group_vecs) if prologue is not None else False
                ),
                prologue_has_side_store=(
                    prologue.side_store is not None if prologue is not None else False
                ),
                prologue_primary_tma_aligned=(
                    prologue.primary_tma_aligned if prologue is not None else True
                ),
                prologue_tma_store_available=prologue_tma_store_available,
                a_side_k_reduction=side_k is not None,
                a_side_k_reduction_with_prologue=(
                    side_k is not None and prologue is not None
                ),
                a_side_k_reduction_term_count=(
                    len(side_k.terms) if side_k is not None else 0
                ),
                a_side_k_reduction_post_count=(
                    len(side_k.post_terminals) if side_k is not None else 0
                ),
            )
            if config_spec.tcgen05.dense_swap_ab_eligible:
                config_spec.tcgen05.swap_ab_option_node = mma_node.name
            if pending_tile_factor is not None:
                bind_tile_factor_to_block_source(env, pending_tile_factor)
            # The tile factor marks the sinks that store per CTA or per strip.
            col_sinks_for_mma = tcgen05_row_reduction_sinks(device_ir.graphs, mma_node)
            if config_spec.tcgen05.tile_factor is not None:
                tf = config_spec.tcgen05.tile_factor
                m_f, n_f, k_f = config_spec.tcgen05.matmul_fixed_block_sizes
                if tf.axis == "m" and m_f is None:
                    m_f = tf.logical_size
                elif tf.axis == "n" and n_f is None:
                    n_f = tf.logical_size
                config_spec.tcgen05.matmul_fixed_block_sizes = (m_f, n_f, k_f)
            config_spec.tcgen05.matmul_rhs_k_major_tma_b = (
                candidate.operands.rhs.matrix_major == "col"
                and (
                    bool(config_spec.tcgen05.precopies)
                    or (
                        _tensor_tma_aligned(candidate.operands.rhs.source_fake)
                        and (
                            _tensor_tma_aligned(candidate.operands.lhs.source_fake)
                            or candidate.operands.lhs.matrix_major == "col"
                        )
                    )
                )
            )
            config_spec.tcgen05.row_reduction_aux_rides_required = any(
                bool(sink.chain.auxiliary_tensor_loads) for sink in col_sinks_for_mma
            )
            per_cta_col_red_block_ids: set[int] = set()
            if candidate.staged_epilogue is not None or any(
                sink.per_cta_128 or sink.per_strip_128 for sink in col_sinks_for_mma
            ):
                from ..device_ir import ReductionLoopGraphInfo

                per_cta_owned: set[torch.fx.Node] = set()
                if candidate.staged_epilogue is not None:
                    per_cta_owned.update(candidate.staged_epilogue.owned_nodes)
                for sink in col_sinks_for_mma:
                    if sink.per_cta_128 or sink.per_strip_128:
                        per_cta_owned.update(sink.owned)
                owned_col_red = {
                    lw.block_index
                    for n in per_cta_owned
                    if isinstance((lw := n.meta.get("lowering")), ReductionLowering)
                    and lw.block_index is not None
                    and lw.block_index != candidate.operands.k_block_id
                }
                external_col_red = {
                    lw.block_index
                    for gi in device_ir.graphs
                    if not isinstance(gi, ReductionLoopGraphInfo)
                    for n in gi.graph.nodes
                    if n not in per_cta_owned
                    and isinstance((lw := n.meta.get("lowering")), ReductionLowering)
                    and lw.block_index is not None
                }
                per_cta_col_red_block_ids = owned_col_red - external_col_red
                config_spec.reduction_block_ids.difference_update(
                    per_cta_col_red_block_ids
                )
                config_spec.cute_inactive_tile_block_ids.update(
                    per_cta_col_red_block_ids
                )
                m_bid = candidate.operands.m_block_id
                n_bid = candidate.operands.n_block_id
                has_per_cta = any(sink.per_cta_128 for sink in col_sinks_for_mma)
                has_per_strip = any(sink.per_strip_128 for sink in col_sinks_for_mma)
                for frag in config_spec.block_sizes:
                    if (
                        has_per_cta and frag.block_id == m_bid and frag.max_size >= 128
                    ) or (
                        has_per_strip
                        and frag.block_id == n_bid
                        and frag.max_size >= 128
                    ):
                        frag.update_min(128)
            if (
                # one GEMM, or the chains of one members loop
                len(mma_candidates) == max(1, len(candidate.member_chains))
                and not cast_candidates
                and not (
                    stage1_info is None
                    or bool(
                        stage1_info[1]
                        - {candidate.operands.k_block_id}
                        - per_cta_col_red_block_ids
                    )
                    if (
                        env_state.fission_plan is not None
                        and env_state.fission_plan.row_stats_region_indices
                    )
                    else bool(
                        config_spec.reduction_block_ids
                        - {candidate.operands.k_block_id}
                        - per_cta_col_red_block_ids
                    )
                )
            ):
                from .pipeline_smem import analyze_pipeline_smem_facts
                from .pipeline_smem import pipeline_region_graphs

                tcgen05_config = config_spec._cute_tcgen05_config
                allocation_graphs = pipeline_region_graphs(
                    device_ir,
                    mma_candidates[0][3],
                    separately_launched=env_state.fission_plan is not None,
                )
                is_row_stats_fission = env_state.fission_plan is not None and bool(
                    env_state.fission_plan.row_stats_region_indices
                )
                smem_facts = (
                    analyze_pipeline_smem_facts(
                        candidate,
                        mma_candidates[0][3],
                        allocation_graphs,
                        # A leading batch axis (bmm) rides the same
                        # static persistent two-CTA schedule: the
                        # batch coordinate only selects the TMA
                        # tensors' leading mode and the scheduler's
                        # extra axis.
                        allow_leading_passthrough=(
                            candidate.operands.has_leading_passthrough
                        ),
                        allow_broadcasts=(
                            (
                                len(device_ir.root_ids) == 1
                                and env_state.fission_plan is None
                            )
                            or is_row_stats_fission
                        ),
                        capacity_bytes=(
                            target_facts.per_cta_smem_capacity_bytes(lhs.device)
                        ),
                    )
                    if allocation_graphs is not None
                    else None
                )
                if smem_facts is not None:
                    facts.register_pipeline_smem_facts(tcgen05_config, smem_facts)
                    from .materialized_pdl import prove_materialized_operand_pdl

                    tcgen05_config.materialized_operand_pdl_roots = (
                        prove_materialized_operand_pdl(env, device_ir, candidate)
                    )
        elif env_state.fission_plan is not None:
            from .materialized_mma import enable_materialized_mma_search

            enable_materialized_mma_search(
                env,
                device_ir,
                planning_results,
                search_candidates,
                mma_nodes={
                    id(candidate): node
                    for candidate, _lhs, _rhs, node in mma_candidates
                },
            )
        if (
            env_state.pending_row_view_hold
            and config_spec.tcgen05.search_enabled
            and any(
                item.operands.rhs.rhs_row_view is not None
                for item, _, _ in search_candidates
            )
        ):
            env_state.pending_row_view_hold = False
    # The tcgen05 search is planned (on, or off as under a flash surface):
    # from here on a batched fp32 dot the search did not take gets no operand
    # analysis (``cute_mma._batched_tf32_tma_operands``), so the lowering
    # that took it before keeps it.
    config_spec.tcgen05.search_planned = True


def detect_collective_knobs(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Keep the collective-matmul knobs and the epilogue store split only
    where a contraction can act on them."""
    from .collective_matmul import collective_knobs_apply
    from .collective_matmul import has_k_loop_less_matmul

    env = CompileEnvironment.current()
    config_spec = env.config_spec
    # Knobs no contraction can act on leave the search surface: the
    # collective marker needs an addmm/dot site with a tiled or a
    # short full-slice K, and the epilogue store split does not
    # survive a matmul on the direct/serial path.  Without a contraction
    # the split has no accumulator to take apart: it would stage every
    # computed tile it splits through shared memory (``hl.split`` of a
    # non-load tile), which most tiles refuse, and the search offers it
    # to any kernel two of whose arguments share an extent the way matmul
    # operands share K (``ConfigSpec._infer_epilogue_subtile_k_hint``: a
    # ``[rows, n]`` input beside a transposed ``[n, rows]`` output).  A
    # config that names the knob is still accepted and split as before.
    config_spec.cute_collective_knobs_enabled = collective_knobs_apply(env, device_ir)
    if not config_spec.matmul_facts or has_k_loop_less_matmul(env, device_ir):
        config_spec.epilogue_subtile_candidate_enabled = False


def register_reduction_specializations(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Runtime specializations and tile constraints read before the roller
    runs: vector-alignment and flat-gather factor guards, alias facts for
    reduction kernels and the jagged tile overshoot."""
    env = CompileEnvironment.current()
    rdims = [bs for bs in env.block_sizes if bs.reduction]
    from ..runtime_tensor_guards import register_tensor_alias_specializations
    from .flat_gather_lane import register_flat_gather_factor_specializations
    from .memory_ops import key_masked_load_zero_extents
    from .memory_ops import register_persistent_vec_alignment_specializations

    # Explicit tile loops can also use vector memory transactions,
    # even when no persistent reduction block or contraction exists.
    register_persistent_vec_alignment_specializations(env)
    # A packet of a load under an ``extra_mask`` reads an element of its
    # tensor where the mask fails, so the binding has to say which of
    # those tensors are empty.
    key_masked_load_zero_extents(env, device_ir)
    # A flat gather scaled by an ``int`` argument packs its lanes
    # only when the argument is a multiple of the packet width.
    register_flat_gather_factor_specializations(env, device_ir)
    if rdims:
        # Reduction kernels reorder input reads across warps. Grid
        # kernels add these storage-dependent dispatch guards below
        # only when a scan needs them.
        register_tensor_alias_specializations(env)
    for tile_spec in env.config_spec.block_sizes:
        if len(tile_spec.block_ids) == 1 and env.is_jagged_tile(tile_spec.block_id):
            # A device-resident length's generic size hint is not an
            # upper bound. Let the tuner explore up to 64 values per
            # thread across the hardware's 1024-thread CTA limit.
            # Fixed tiles and tiles bounded by an outer tile keep
            # their existing constraints.
            tile_spec.allow_overshoot(1024 * 64)


def register_grid_tile_slots(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Grid (reduction-free) kernels: eager tile vector slots and the alias
    facts scans, collective matmuls and input-storage stores need."""
    env = CompileEnvironment.current()
    rdims = [bs for bs in env.block_sizes if bs.reduction]
    # Eager tile-slot registration (see register_tile_vector_slots).
    # A present reduction must keep its slot at index 0, so reduction
    # kernels register their tile slots after the reduction-loop pass below.
    if not rdims:
        from ...language.scan_ops import _associative_scan
        from ..runtime_tensor_guards import register_tensor_alias_specializations
        from .collective_matmul import has_collective_matmul_candidate
        from .memory_ops import stores_into_input_storage

        register_tile_vector_slots(env)
        # Grid scans also reorder input reads across warps and need the
        # same cache-specialized alias facts as reduction kernels.
        # Collective MMA schedules prove operand loads disjoint from
        # row-loop stores only through them, and vector memory passes
        # likewise move input loads across a store into an external
        # tensor only under a disjointness proof. Do not add
        # storage-dependent dispatch guards to unrelated grid kernels,
        # whose stores land in fresh host allocations.
        if (
            any(
                node.op == "call_function" and node.target is _associative_scan
                for graph_info in device_ir.graphs
                for node in graph_info.graph.nodes
            )
            or has_collective_matmul_candidate(device_ir.graphs)
            or stores_into_input_storage(device_ir.graphs, env)
        ):
            register_tensor_alias_specializations(env)


def row_itemsizes(env: CompileEnvironment, device_ir: DeviceIR) -> dict[int, int]:
    """Per block, the widest element of a value a load or a store moves
    along it: the block is one of the value's dims (a full slice
    ``x[row, :]`` included), and a stored value has the tensor's dtype
    (``store`` converts it while tracing).  A persistent row holds several
    packets per thread only where they fit (``fits_row_packets``)."""
    from ...language.memory_ops import load
    from ...language.memory_ops import store

    widest: dict[int, int] = {}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in (load, store):
                continue
            moved = node if node.target is load else node.args[2]
            value = moved.meta.get("val") if isinstance(moved, torch.fx.Node) else None
            if not isinstance(value, torch.Tensor):
                continue
            for size in value.shape:
                if (
                    isinstance(size, torch.SymInt)
                    and (block_id := env.get_block_id(size)) is not None
                ):
                    block_id = env.canonical_block_id(block_id)
                    widest[block_id] = max(
                        widest.get(block_id, 0), value.dtype.itemsize
                    )
    return widest


def block_size_independent_graph_ids(
    graphs: Sequence[GraphInfo], root_ids: Sequence[int]
) -> frozenset[int]:
    """The graphs of ``graphs`` that every config runs, as far as block
    sizes go: those the roots reach without entering a side of an ``if``
    whose test some config may decide, because it reads nothing but block
    sizes that configs set.

    A config that decides such a test emits one side of the branch and none
    of the other (``DeviceFunction.evaluate_constexpr_condition``), so what
    a kernel does on such a side says nothing about the configs that leave
    it out: an ``hl.reduce`` with a custom combine there neither pins its
    tile nor marks its reduction block (``pin_custom_reduce_tiles``,
    ``register_reduction_layout_slots``).  Leaving a side out of the
    planning costs a config that emits it a refusal at most, where planning
    for it would change the code of the configs that leave it out.

    A test on a fixed block size that is a run-time value alone
    (``block_size=x.size(0) // 2`` under dynamic shapes) is no such branch:
    no config decides it, and both of its sides are always emitted.  The
    copies that reduction rolling's analysis appends are reached by no root
    and stand for nothing here: the graphs they copy do.
    """
    from ...language import _tracing_ops
    from ..device_ir import control_flow_child_graph_ids
    from ..host_function import HostFunction
    from ..variable_origin import BlockSizeOrigin

    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin

    def set_by_config(symbol: sympy.Basic) -> bool:
        """Whether ``symbol`` is a block size that a config may give a
        number: any but a fixed one that is a run-time value alone.  A fixed
        size that reads a tunable written inline may be a number at the
        configs whose tunables make it one
        (``FixedBlockSizeSource.from_config``), also where it reads a
        run-time size beside it; whether any config does is not solved for
        here."""
        info = origins.get(symbol)
        if info is None or not isinstance(info.origin, BlockSizeOrigin):
            return False
        source = env.block_sizes[info.origin.block_id].block_size_source
        return not (
            isinstance(source, FixedBlockSizeSource)
            and isinstance(source.value, torch.SymInt)
            and not source.varies_with_config
        )

    def reads_block_sizes_alone(test: object) -> bool:
        value = test.meta.get("val") if isinstance(test, torch.fx.Node) else test
        if not isinstance(value, torch.SymBool):
            return False
        expr = value._sympy_()
        return (
            isinstance(expr, sympy.Basic)
            and bool(expr.free_symbols)
            and all(set_by_config(symbol) for symbol in expr.free_symbols)
        )

    pending = list(root_ids)
    found: set[int] = set()
    while pending:
        graph_id = pending.pop()
        if graph_id in found:
            continue
        found.add(graph_id)
        for node in graphs[graph_id].graph.nodes:
            if (
                node.op == "call_function"
                and node.target is _tracing_ops._if
                and reads_block_sizes_alone(node.args[0])
            ):
                continue
            pending.extend(control_flow_child_graph_ids(node))
    return frozenset(found)


def pin_custom_reduce_tiles(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Pin the block size of every tile that an ``hl.reduce`` with a combine
    function of the user's own reduces to one element, unless the tile's
    loop is a carried fold.

    A tile's elements spread over its threads and their lanes, and a combine
    without a warp primitive would have to fold a thread's lanes before the
    statements that read the result, which only the lane split's two passes
    place.  A loop that does nothing but fold its tiles' reductions into
    carried values with the same combine has no such statement: it is one
    reduction over the loop's whole extent (``carried_fold.prove``), which
    ``carried_fold_lowering`` folds at any block size, so its tile is
    searched like any other (``ConfigSpec.cute_carried_fold_block_ids``).

    Any other tile holds one element a trip: its reduction is the element
    (``reduce_ops._fold_custom_reduce``), and the tile loop folds the trips
    in order through the statements around the call.  The reason is logged.

    A reduction on a side of a branch that the block sizes decide pins
    nothing: a config whose block sizes leave that side out emits none of
    it (``DeviceFunction.evaluate_constexpr_condition``) and keeps the sizes
    it names, and one that takes the side with several elements a trip is
    folded where its loop is a carried fold and refused by the lowering
    otherwise, as a tile of a fixed block size is.  Nor does a tile whose
    registered block size starts above one
    (``hl.register_block_size(8, 32)``): one element is no size it admits,
    so its spec stays as registered and the lowering refuses the tile.
    """
    from ...language.reduce_ops import _reduce
    from . import carried_fold
    from .reduce_ops import has_custom_combine
    from .reduction_emitter import _custom_reduced_block_id

    env = CompileEnvironment.current()
    block_sizes = env.config_spec.block_sizes
    always = block_size_independent_graph_ids(device_ir.graphs, device_ir.root_ids)
    folded: dict[int, bool] = {}
    pinned: dict[int, str] = {}
    for graph_id, graph_info in enumerate(device_ir.graphs):
        if graph_id not in always:
            continue
        for node in graph_info.graph.nodes:
            if node.target is not _reduce or not has_custom_combine(
                node, device_ir.graphs[node.args[0]]
            ):
                continue
            block_id = _custom_reduced_block_id(node)
            if block_id is None:
                continue
            block_id = env.canonical_block_id(block_id)
            if (
                env.block_sizes[block_id].reduction
                or block_id not in block_sizes.valid_block_ids()
            ):
                continue
            proof = carried_fold.prove(graph_info, device_ir.graphs)
            if (
                isinstance(proof, carried_fold.CarriedFold)
                and proof.reduction is node
                and proof.block_id == block_id
            ):
                folded[block_id] = _carried_fold_may_join_threads(
                    env, device_ir, graph_info, proof
                )
            else:
                pinned[block_id] = (
                    proof.reason
                    if isinstance(proof, carried_fold.Refusal)
                    else "the reduction is no statement of the tile's own loop"
                )
    for block_id, why in pinned.items():
        spec = block_sizes.block_id_lookup(block_id)
        if spec.min_size > 1:
            # (a pin below the minimum would normalize back and forth)
            continue
        log.info(
            "tile block %d holds one element a trip: its hl.reduce with a "
            "custom combine function is not folded over the loop (%s)",
            block_id,
            why,
        )
        # The compiler's seeds size this tile like any other: quietly.
        spec.pin_structurally(
            1,
            reason="an hl.reduce with a custom combine function over "
            f"the tile's dim that its loop does not fold as one reduction ({why})",
            warn=False,
        )
        spec.default_size = 1
    env.config_spec.cute_carried_fold_block_ids = frozenset(
        block_id for block_id in folded if block_id not in pinned
    )
    env.config_spec.cute_carried_fold_joining_block_ids = frozenset(
        block_id
        for block_id, joins in folded.items()
        if joins and block_id not in pinned
    )


def _carried_fold_may_join_threads(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graph_info: GraphInfo,
    proof: CarriedFold,
) -> bool:
    """Whether the tile of the carried fold ``proof`` may hold several
    threads: they join behind the loop, in a collective that every thread of
    the cell has to reach, with the launch's other threads below them.

    That is the case where the kernel is one root whose only loop or branch
    is the fold's loop, and whose only blocks are the root's grid tiles and
    the fold's tile, each of them a block that a config sizes: no other
    strategy then claims a thread axis, and the threads below the tile's
    are the ones a config names (a grid tile of a fixed block size takes
    threads that no config sequence holds, so the normalizer could not
    count them).  The lowering proves the thread group again from the launch
    (``carried_fold_lowering.lower_reduction``); any other tile folds on one
    thread, which needs no collective.

    Nor may the root hold an inline assembly that the kernel declares
    impure: every thread of the tile runs the root's statements, and such a
    statement has no guard that keeps it to one thread of an axis it does
    not index (KNOWN_GAPS.md,
    cute-impure-asm-repeats-on-threads-of-an-axis-it-does-not-index).  With
    one thread on the tile it runs as often as it did while the tile held
    one element a trip.
    """
    from ...language.inline_asm_ops import inline_asm_elementwise
    from ..device_ir import control_flow_child_graph_ids
    from . import carried_fold

    if len(device_ir.root_ids) != 1:
        return False
    root = device_ir.graphs[device_ir.root_ids[0]]
    sites = carried_fold.loop_call_sites(graph_info, device_ir.graphs)
    if len(sites) != 1 or sites[0].graph is not root.graph:
        return False
    if any(
        node is not sites[0] and control_flow_child_graph_ids(node)
        for node in root.graph.nodes
    ):
        return False
    if any(
        node.target is inline_asm_elementwise and node.args[4] is not True
        for node in root.graph.nodes
    ):
        return False
    blocks = {
        env.canonical_block_id(block_id)
        for grid in device_ir.grid_block_ids
        for block_id in grid
    }
    blocks.add(proof.block_id)
    sized = set(env.config_spec.block_sizes.valid_block_ids())
    return all(
        env.canonical_block_id(info.block_id) in blocks
        and (info.block_id in sized or env.canonical_block_id(info.block_id) in sized)
        for info in env.block_sizes
    )


def register_reduction_layout_slots(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Per static reduction block: ``num_threads``, vector width, lane layout
    and reload slots, whether or not the block rolls into a loop; and the
    widest element moved along each block (``cute_row_itemsizes``)."""
    env = CompileEnvironment.current()
    # Every reduction dim has exactly one roller result, in ``rdims`` order;
    # only the dim itself is read here.
    rdims = [bs for bs in env.block_sizes if bs.reduction]
    # CuTe's persistent reduction strategy can also split a static
    # reduction over fewer live threads plus synthetic per-thread lanes.
    # Those layout choices are independent of whether ReductionRoller can
    # turn the reduction into an outer ``reduction_loop``.  In particular,
    # an ``hl.arange``-indexed reduction is deliberately non-rollable but
    # is still a profitable persistent subwarp reduction.  Register the
    # orthogonal CuTe knobs for every static reduction block; only the
    # ``ReductionLoopSpec`` below remains conditional on rollability.
    num_thread_blocks = set(env.config_spec.num_threads.valid_block_ids())
    vector_blocks = set(env.config_spec.cute_vector_widths.valid_block_ids())
    lane_layout_blocks = set(env.config_spec.cute_lane_layouts.valid_block_ids())
    reload_blocks = set(env.config_spec.cute_reduction_reloads.valid_block_ids())
    # The blocks the ``hl.reduce`` calls reduce, None for a call that reduces
    # every dim or a dim of no block (``_block_has_user_reduce``).
    from ...language.reduce_ops import _reduce
    from ...language.scan_ops import _associative_scan
    from .reduce_ops import has_custom_combine
    from .reduction_emitter import _custom_reduced_block_id
    from .reduction_emitter import _reduced_block_id
    from .reduction_emitter import _scanned_block_id

    user_reduced = [
        _custom_reduced_block_id(node)
        if has_custom_combine(node, device_ir.graphs[node.args[0]])
        else _reduced_block_id(node)
        for graph_info in device_ir.graphs
        for node in graph_info.graph.nodes
        if node.target is _reduce
    ]
    # Those with a combine function of the user's own (``has_custom_combine``)
    # that no branch on block sizes can leave out
    # (``block_size_independent_graph_ids``); None, a dim of no block,
    # stands for every block here too.
    always = block_size_independent_graph_ids(device_ir.graphs, device_ir.root_ids)
    custom_reduced = [
        _custom_reduced_block_id(node)
        for graph_id, graph_info in enumerate(device_ir.graphs)
        if graph_id in always
        for node in graph_info.graph.nodes
        if node.target is _reduce
        and has_custom_combine(node, device_ir.graphs[node.args[0]])
    ]
    # Likewise the blocks the scans run along (``_block_is_scanned``).
    scanned = [
        _scanned_block_id(node)
        for graph_info in device_ir.graphs
        for node in graph_info.graph.nodes
        if node.target is _associative_scan
    ]
    # The packets a persistent row may hold (``fits_row_packets``).
    env.config_spec.cute_row_itemsizes = row_itemsizes(env, device_ir)
    if computes_each_element(device_ir):
        env.config_spec.cute_packed_slices = slices_in_packets(env, device_ir)
    elif scanned:
        env.config_spec.cute_packet_scan_block_ids = packet_scan_blocks(env, device_ir)
    for rdim in rdims:
        # Reduction lowering materializes output-range blocks even
        # when the range is exactly an already-active tile symbol.
        # CuTe reuses that tile's execution strategy, so separate
        # reduction tuning slots would be dead dimensions in the
        # search space.
        if env.canonical_block_id(rdim.block_id) != rdim.block_id:
            continue
        if not isinstance(rdim.size, (int, torch.SymInt)):
            continue
        size_hint = rdim.size_hint()
        # The extent ``PersistentReductionStrategy`` plans from: only a
        # static one may run unpadded (``plan_unpadded_extent``).
        numel = env.specialize_expr(rdim.numel)
        if isinstance(numel, (int, sympy.Integer)):
            env.config_spec.cute_static_reduction_extents[rdim.block_id] = int(numel)
        if any(
            block_id is None or env.canonical_block_id(block_id) == rdim.block_id
            for block_id in user_reduced
        ):
            env.config_spec.cute_user_reduce_block_ids.add(rdim.block_id)
        if any(
            block_id is None or env.canonical_block_id(block_id) == rdim.block_id
            for block_id in custom_reduced
        ):
            env.config_spec.cute_custom_reduce_block_ids.add(rdim.block_id)
        if any(
            block_id is None or env.canonical_block_id(block_id) == rdim.block_id
            for block_id in scanned
        ):
            env.config_spec.cute_scanned_block_ids.add(rdim.block_id)
        if rdim.block_id not in num_thread_blocks:
            env.config_spec.num_threads.append(
                NumThreadsSpec(
                    block_id=rdim.block_id,
                    size_hint=size_hint,
                )
            )
            num_thread_blocks.add(rdim.block_id)
        if rdim.block_id not in vector_blocks:
            env.config_spec.cute_vector_widths.append(
                CuteVectorWidthSpec(
                    block_id=rdim.block_id,
                    size_hint=size_hint,
                )
            )
            vector_blocks.add(rdim.block_id)
        if rdim.block_id not in lane_layout_blocks:
            env.config_spec.cute_lane_layouts.append(
                CuteLaneLayoutSpec(block_id=rdim.block_id)
            )
            lane_layout_blocks.add(rdim.block_id)
        if rdim.block_id not in reload_blocks:
            env.config_spec.cute_reduction_reloads.append(
                CuteReductionReloadSpec(block_id=rdim.block_id)
            )
            reload_blocks.add(rdim.block_id)
    if rdims:
        register_run_thread_slots(env, device_ir, num_thread_blocks)


class RegisterRunThreadsSpec(NumThreadsSpec):
    """The ``num_threads`` slot of a register run axis
    (``register_run_thread_slots``): 0, a thread per element (what the axis
    ran on before it had a slot, and what a config without the slot means),
    or 1, one thread holding every run of its elements
    (``lane_loops/run_lanes.py``), which only an axis of
    ``ConfigSpec.cute_register_run_blocks`` takes (``holds_runs``): on any
    other the value 1 normalizes to 0.  The choices are the same on every
    axis, so the search space does not depend on the extents."""

    def __init__(self, *, block_id: int, size_hint: int, holds_runs: bool) -> None:
        super().__init__(block_id=block_id, size_hint=size_hint)
        self.holds_runs = holds_runs

    def _normalize(self, name: str, value: object) -> int | None:
        # ``num_threads=[1, 32, 2]``: no choice of the slot.
        if type(value) is not int or value not in (0, 1):
            raise exc.InvalidConfig(f"{name} must be 0 or 1, got {value!r}")
        return value if self.holds_runs else 0

    def _fragment(self, base: ConfigSpec) -> EnumFragment:
        if base.search_surface.pins_thread_knobs(base, self.block_id):
            return EnumFragment((0,))
        return EnumFragment((0, 1))

    def _omitted_from_legacy_configs(self) -> bool:
        return True


def _reduced_blocks(env: CompileEnvironment, device_ir: DeviceIR) -> set[int]:
    """The blocks that a reduction of the kernel runs over, a tile's or a slice's.
    The slice of ``out[tile_x, :] = x[tile_x, :]``, which nothing reduces, has a
    block marked as a reduction's, too. That block is not one of them."""
    from ..inductor_lowering import ReductionLowering

    return {
        env.canonical_block_id(lowering.block_index)
        for graph_info in device_ir.graphs
        for node in graph_info.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    }


def register_run_thread_slots(
    env: CompileEnvironment, device_ir: DeviceIR, num_thread_blocks: set[int]
) -> None:
    """A ``num_threads`` slot (``RegisterRunThreadsSpec``), appended after
    the others, for each tile axis of a root loop that the kernel reduces
    over and whose block is a fixed size: a BatchNorm's runs
    ``x[tile_x, tile_q, :]``, ``Q`` images of ``W`` pixels, summed over the
    row and then over ``tile_q``.  A thread per run walks the runs' rows
    apart and combines the run sums across threads; one thread holds every
    run (``ConfigSpec.cute_register_run_blocks``, ``holds_runs``) where the
    block covers the whole axis, of static extent, the axis begins at 0 and
    holds 2 to half the lanes a thread holds (``MAX_VECTOR_ROW_LANES``).
    The run unroll writes each run's index from the tile's begin taken as 0
    and runs the block's one tile, so an axis that begins elsewhere
    (``hl.tile([0, 2], [8, 6], block_size=[None, 4])``), at a begin the
    iterator does not show, or that its block does not cover keeps a thread
    per run.  Only the kernel's structure decides whether an axis has the
    slot, never its extents or bounds: the search space
    (``structural_fingerprint``) is then the same across shapes, which
    ``autotune_multi`` requires, and on an axis that cannot hold its runs
    the slot normalizes to a thread per run."""
    from .reduction_lanes import MAX_VECTOR_ROW_LANES
    from .transposed_stores import root_tile_begin

    grid_ids = {
        env.canonical_block_id(block_id)
        for block_ids in device_ir.grid_block_ids
        for block_id in block_ids
    }
    reduced = _reduced_blocks(env, device_ir)
    for block_id in sorted((reduced & grid_ids) - num_thread_blocks):
        info = env.block_sizes[block_id]
        # A grid block is no reduction dim, and every one without a
        # num_threads slot of its own (num_thread_blocks), registered block
        # sizes included, has a fixed size.
        source = cast("FixedBlockSizeSource", info.block_size_source)
        size = _static_int(env, source.value)
        begin = root_tile_begin(device_ir, block_id)
        runs = (
            size
            if size is not None
            and size == _static_int(env, info.numel)
            and begin is not None
            and begin == 0
            and 2 <= size <= MAX_VECTOR_ROW_LANES // 2
            else None
        )
        env.config_spec.num_threads.append(
            RegisterRunThreadsSpec(
                block_id=block_id, size_hint=size or 1, holds_runs=runs is not None
            )
        )
        if runs is not None:
            env.config_spec.cute_register_run_blocks[block_id] = runs


def _static_int(env: CompileEnvironment, value: object) -> int | None:
    """``value`` (an int, a SymInt or a sympy expression: its callers pass
    nothing else) as an int, when the specialization fixes it."""
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        value = value._sympy_()
    value = env.specialize_expr(cast("sympy.Expr", value))
    return int(value) if isinstance(value, (int, sympy.Integer)) else None


def admit_register_tile_reduction(
    env: CompileEnvironment, device_ir: DeviceIR, block_id: int
) -> None:
    """Offer a rolled reduction block to the register-tile family
    (``cute_register_tile_reduction_blocks``).  Called once per rollable
    reduction dim, right after its ``ReductionLoopSpec`` is appended
    (``CuteBackend.register_reduction_loop_config_slots``)."""
    # Resolved through the module at call time: tests patch the admission.
    from .register_tile_admission import register_tile_body_admitted

    if not register_tile_body_admitted(device_ir.graphs):
        return
    rdim = env.block_sizes[block_id]
    # A persistent reduction lane may nest outside one-vector tile
    # wrappers as a register tile only over a static, unmasked
    # extent (the lane count is a trace-time constant) and a body
    # the two-pass schedule can lower.  A CuTe-only decision: no
    # other backend reads the extent here.
    numel = rdim.numel
    if (
        isinstance(numel, (int, sympy.Integer))
        and int(numel) > 0
        and env.backend.static_rdim_size(int(numel)) == int(numel)
    ):
        env.config_spec.cute_register_tile_reduction_blocks.add(block_id)


def register_indexed_reduction_blocks(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After the reduction loops are registered: the argmin/argmax reduction
    blocks (single-warp combine) and the remaining tile vector slots."""
    env = CompileEnvironment.current()
    # The graphs that existed before rolling: the roller only ever appends
    # ``ReductionLoopGraphInfo`` sweeps (``DeviceIR.add_reduction_loop_graph``).
    from ..device_ir import ReductionLoopGraphInfo

    original_graphs = [
        graph_info
        for graph_info in device_ir.graphs
        if not isinstance(graph_info, ReductionLoopGraphInfo)
    ]
    # Track which rdims appear as the reduction axis of an indexed
    # reduction (argmin/argmax). On CuTe these can only be combined
    # via cute.arch.warp_reduction (32 threads max), so the autotuner
    # must keep their persistent thread count and looped chunk size
    # within a single warp.
    indexed_blocks: set[int] = set()
    indexed_targets = {
        torch.ops.aten.argmin.default,
        torch.ops.aten.argmax.default,
    }
    for graph_info in original_graphs:
        for node in graph_info.graph.nodes:
            if getattr(node, "target", None) not in indexed_targets:
                continue
            args = node.args or ()
            if not args:
                continue
            val = getattr(args[0], "meta", {}).get("val")
            if val is None:
                continue
            dim_arg = args[1] if len(args) >= 2 else -1
            dim_indices = (
                [int(cast("int", d)) for d in dim_arg]
                if isinstance(dim_arg, list)
                else [int(cast("int", dim_arg))]
            )
            for dim_idx in dim_indices:
                if dim_idx < 0:
                    dim_idx += val.ndim
                if 0 <= dim_idx < val.ndim:
                    reduce_dim = val.size(dim_idx)
                    block_id = env.resolve_block_id(reduce_dim)
                    if block_id is not None:
                        indexed_blocks.add(block_id)
    env.config_spec.cute_indexed_reduction_block_ids = indexed_blocks

    # Reduction-dim slots are registered above; add the remaining
    # non-reduction tile slots after them (keeps the rdim slot at index 0).
    register_tile_vector_slots(env)


def restrict_tcgen05_multi_root_search(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Multi-root kernels after the shared-pid ``xyz`` disallow: tcgen05
    search keeps persistent pid types out, and an ``hl.barrier()`` chain
    publishes the plain phases' layout knobs. A kernel with a product in a loop
    of the tile loop has no persistent pid types either."""
    env = CompileEnvironment.current()
    config_spec = env.config_spec
    if len(device_ir.root_ids) > 1 and cute_env_state(env).fission_plan is None:
        # The tcgen05 persistent launch grid is derived from a single
        # root's PID space today. Keep persistent pid types out of
        # multi-root autotune until the scheduler/grid spans all cases.
        _keep_persistent_pid_types_out(
            config_spec,
            "multi-root kernels",
            why="single-root launch grid",
            instead="use a single root loop",
        )
        if config_spec.tcgen05.search_enabled and env.has_barrier:
            # The flat chain launches every ``hl.barrier()`` phase on its
            # own; a phase without a matmul keeps the SIMT layout knobs
            # a fission plan's pointwise region has (``enable_phase_
            # mma_search`` publishes them itself for multi-GEMM chains).
            from .materialized_mma import register_plain_barrier_phases

            register_plain_barrier_phases(env, device_ir)
    if config_spec.tcgen05.product_in_a_loop:
        # The warps of a persistent launch each walk the tiles on their own,
        # and the K loop has to be a statement of the tile loop there.
        _keep_persistent_pid_types_out(
            config_spec,
            "kernels with a product in a loop of the tile loop",
            why="each warp walks the tiles",
            instead="take the product out of the loop",
        )


def _keep_persistent_pid_types_out(
    config_spec: ConfigSpec, kernels: str, *, why: str, instead: str
) -> None:
    if not config_spec.tcgen05.search_enabled:
        return
    non_persistent_pid_types = tuple(
        pid_type
        for pid_type in config_spec.allowed_pid_types
        if pid_type not in ("persistent_blocked", "persistent_interleaved")
    )
    if not non_persistent_pid_types:
        raise exc.InvalidConfig(
            f"CuTe tcgen05 {kernels} do not support "
            "persistent pid types yet, and no non-persistent "
            "pid type is available. Disable forced/distributed "
            f"persistent-only mode or {instead}."
        )
    reason = f"CuTe tcgen05 {kernels} do not support persistent pid types yet ({why})"
    for pid_type in ("persistent_blocked", "persistent_interleaved"):
        # Another restriction may have taken it out before, and be lifted later.
        config_spec.disallowed_pid_type_causes.setdefault(pid_type, set()).add(reason)
        config_spec.disallowed_pid_type_reasons.setdefault(pid_type, reason)
    config_spec.allowed_pid_types = non_persistent_pid_types


def record_tile_loop_facts(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After the structural analysis: tile loop paths, the reduction blocks
    on each, the blocks reduced inside their innermost loops and the path of
    each tile strategy, boundary-only grid blocks,
    the sizes of the paths' fixed blocks, the loops the planner never
    flattens and whether an fp32 dot is exact on this target."""
    env = CompileEnvironment.current()
    config_spec = env.config_spec
    from ..per_thread_planning import tile_loop_keeps_nd_layout
    from .loop_nesting import boundary_only_grid_blocks
    from .loop_nesting import innermost_loop_reduction_blocks
    from .loop_nesting import tile_loop_facts
    from .nested_reductions import nested_reductions

    path_reductions, strategy_paths = tile_loop_facts(
        env, device_ir, device_ir.graphs, config_spec.reduction_block_ids
    )
    config_spec.cute_tile_loop_path_reductions = path_reductions
    config_spec.cute_innermost_loop_reduction_blocks = innermost_loop_reduction_blocks(
        device_ir, device_ir.graphs
    )
    config_spec.cute_tile_strategy_paths = strategy_paths
    config_spec.cute_nested_reductions = nested_reductions(env, device_ir.graphs)
    fixed = {
        block_id: source.value
        for path in config_spec.cute_tile_loop_paths
        for level in path
        for block_id in level
        if isinstance(
            source := env.block_sizes[block_id].block_size_source,
            FixedBlockSizeSource,
        )
    }
    config_spec.cute_tile_fixed_block_sizes = {
        block_id: value for block_id, value in fixed.items() if type(value) is int
    }
    config_spec.cute_tile_symbolic_fixed_blocks = frozenset(
        block_id for block_id, value in fixed.items() if type(value) is not int
    )
    config_spec.cute_inactive_tile_block_ids |= boundary_only_grid_blocks(
        env, device_ir, device_ir.graphs
    )
    config_spec.cute_nd_tile_loops = frozenset(
        level
        for path in config_spec.cute_tile_loop_paths
        for level in path
        if tile_loop_keeps_nd_layout(
            device_ir,
            device_ir.graphs,
            level,
            config_spec.cute_inactive_tile_block_ids,
        )
    )
    from .mma_support import cute_fp32_dot_uses_tf32

    config_spec.cute_fp32_dot_exact = not cute_fp32_dot_uses_tf32()


def record_scratch_forwarding_sites(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After the tile loop facts the lane jam's eligibility reads: whether
    the kernel's structure takes ``cute_scratch_forwarding``
    (``ConfigSpec.cute_scratch_forwarding_sites``)."""
    from .autotune.heuristics.cute import CuteReductionLaneJamForwardingHeuristic

    env = CompileEnvironment.current()
    env.config_spec.cute_scratch_forwarding_sites = (
        CuteReductionLaneJamForwardingHeuristic.is_eligible(env, device_ir)
    )


def record_staged_batched_store_sites(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After the pointwise facts, which with the memory-op facts say it:
    whether the kernel's structure takes ``cute_staged_store`` and
    ``cute_vloop_sink``
    (``ConfigSpec.cute_staged_batched_store_sites``).  A store of rank 3 or
    more with a tile on every dim, into each stored tensor (none is loaded),
    beside a load over the same tiles: the kernel's structure and the
    dtypes decide, never a stride or an extent."""
    from .transposed_stores import staged_batched_store_sites

    env = CompileEnvironment.current()
    env.config_spec.cute_staged_batched_store_sites = staged_batched_store_sites(
        env, device_ir
    )


def register_matmul_alias_specializations(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After the kernel matmul fact: alias facts for contractions and for
    stores that can overwrite an input."""
    env = CompileEnvironment.current()
    config_spec = env.config_spec
    assert analysis is not None
    if config_spec.kernel_matmul_fact is not None or analysis.writes_input_storage(env):
        from ..runtime_tensor_guards import register_tensor_alias_specializations

        # Vectorized writes to inputs and collective matmuls need the same
        # guarded disjoint-input facts as reductions. Fresh grid outputs
        # cannot alias inputs and must not add storage-dependent cache keys.
        register_tensor_alias_specializations(env)


def register_captured_tma_operand_specializations(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Key the exact-shape auxiliary operands of a tcgen05 store chain that
    a callable argument captures on their pointer and stride residues
    (``memory_ops.register_captured_tma_alignment_specialization``), so the
    bind-time aux TMA proof reads them as it reads an argument's.

    In the trace, as the argument key is: the binding compares its runtime
    input specializations with the published ones right after the trace
    (``Kernel._runtime_specialization_extensions``).  A key that only the
    facts hook added later was missing there, and every call with a capture
    at a second pointer residue got a fresh, uncached binding.
    """
    env = CompileEnvironment.current()
    if not env.config_spec.tcgen05.search_enabled:
        return
    from .aux_tensor import tcgen05_exact_shape_aux_tensors
    from .memory_ops import register_captured_tma_alignment_specialization

    register_captured_tma_alignment_specialization(
        env, tcgen05_exact_shape_aux_tensors(device_ir.graphs)
    )


def restore_pointwise_flatten_choices(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """A proven pure-pointwise kernel gets its ``flatten_loops`` choices back."""
    # Re-register flatten_loops choices dropped by the
    # vector-model partial-access gate now that the kernel is proven
    # PURE pointwise (see ``update_allow_flattened``).  Flat V-chunks
    # are the only way to vectorize odd-row-length pointwise kernels.
    # Only when NO flatten spec survived: appending next to survivors
    # would scramble the positional ``flatten_loops`` config semantics
    # for multi-loop kernels.  Sorted by block id == declaration order.
    # Not for a kernel that may re-bind a tile dim to another block (a
    # blockwise transpose, a right-aligned lower-rank operand): its
    # exchange pairs elements within the unflattened per-block tile.  Nor
    # for a loop whose block size sizes an ``hl.arange``, nor, deferred by
    # tile.index, one whose tile.index an ``hl.split``, ``hl.join`` or
    # element-moving reshape takes: they count or exchange positions in a
    # rectangular tile (rectangular_tile_block_ids).  A loop that reads
    # tile.block_size as a value comes back pinned (pin_unflattened_loops
    # pinned its candidate), so a config saved with its slot still loads.
    from .cute_reshape import kernel_may_rebind_block_ids
    from .cute_reshape import rectangular_tile_block_ids

    env = CompileEnvironment.current()
    spec = env.config_spec
    if (
        spec.pointwise_facts
        and not len(spec.flatten_loops)
        and spec.cute_reflatten_candidates
    ):
        if not kernel_may_rebind_block_ids(device_ir.graphs):
            # The choices that tile.index deferred also keep off its
            # exchanges (rectangular_tile_block_ids).
            rectangular: dict[bool, set[int]] = {}
            for fspec in sorted(
                spec.cute_reflatten_candidates, key=lambda f: f.block_ids[0]
            ):
                exchanges = spec.reads_tile_index(fspec)
                if exchanges not in rectangular:
                    rectangular[exchanges] = rectangular_tile_block_ids(
                        device_ir.graphs, exchanges=exchanges
                    )
                if not any(
                    env.canonical_block_id(block_id) in rectangular[exchanges]
                    for block_id in fspec.block_ids
                ):
                    spec.flatten_loops.append(fspec)


def single_axis_pure_pointwise_warp_block(
    config_spec: ConfigSpec,
) -> BlockSizeSpec | None:
    """Return the lone grid tile block of a pure 1-D pointwise kernel whose
    extent exceeds one 32-thread warp (so a whole-warp floor still leaves
    multi-CTA schedules instead of collapsing ``N == 32`` to a single CTA), or
    ``None`` otherwise."""
    if (
        not config_spec.pointwise_facts
        or len(config_spec.block_sizes) != 1
        or config_spec.cute_tile_fixed_block_sizes
        or config_spec.cute_tile_symbolic_fixed_blocks
        or config_spec.reduction_block_ids
        or config_spec.reduction_loops
        or config_spec.cute_pointwise_region_grid_groups
        or config_spec.cute_topk_search_enabled
    ):
        return None
    block = config_spec.block_sizes[0]
    if (
        block.block_id not in config_spec.grid_block_ids
        or block.block_id in config_spec.cute_inactive_tile_block_ids
        or block.structural_pin is not None
        or block.size_hint <= WARP_THREADS
        or block.max_size < WARP_THREADS
    ):
        return None
    if block.declared_max_size is not None and block.declared_max_size < WARP_THREADS:
        return None
    if block.default_size is not None and block.default_size < WARP_THREADS:
        return None
    return block


def floor_single_axis_pointwise_warp_search(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Keep 1-D pure pointwise CuTe searches at whole-warp CTAs.

    Hardware schedules threads in 32-thread warps.  Without this floor (and the
    matching ``CuteSearchSurface.min_search_threads`` floor), a small 1-D pure
    pointwise kernel such as ``N=216`` ``fp32 -> bf16`` cast explores sub-warp
    tiles and emits launches like::

        _launcher(_helion_kernel, (54,), in0, out0, block=(4, 1, 1))

    which leave 28/32 warp lanes inactive, inflate CTA count, and run slower
    under CUDA graph replay than full-warp launches such as::

        _launcher(_helion_kernel, (1,), in0, out0, block=(64, 1, 1))

    Extents at or under one warp (``N <= 32``) stay untouched: flooring
    ``N == 32`` to ``block_size >= 32`` collapses the search to a single CTA::

        _launcher(_helion_kernel, (1,), in0, out0, block=(32, 1, 1))

    which regresses latency compared to multi-CTA sub-warp launches such as
    ``block=(8, 1, 1)`` / ``grid=(4,)``.  Explicit user configs remain valid
    because ``min_size`` is untouched.
    """
    env = CompileEnvironment.current()
    block = single_axis_pure_pointwise_warp_block(env.config_spec)
    if block is not None and block.autotuner_min < WARP_THREADS:
        block.autotuner_min = WARP_THREADS
