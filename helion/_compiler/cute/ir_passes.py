"""CuTe device-IR rewrite passes.

Role: device-IR pass.  ``CuteBackend.rewrite_device_ir`` dispatches here once per
:class:`~helion._compiler.backend.DeviceIRStage`; the core
``lower_to_device_ir`` and ``DeviceIR.register_rollable_reductions`` call
every stage at a fixed position between their own order-dependent steps, so
each pass below runs exactly where it ran when it was inlined in
``helion/_compiler/device_ir.py``.  The stages that only register knobs or
specializations are implemented in ``search_surface.py`` and dispatched from
the same table.  Pass bodies import their leaf modules at call time: the
``_codegen_modules`` reload and the tests' ``mock.patch`` seams both rely on
that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..backend import DeviceIRStage
from ..compile_environment import CompileEnvironment
from . import search_surface
from .atomic_output_promotions import collect_cute_half_atomic_output_promotions
from .atomic_output_promotions import promote_cute_root_graph_host_tensors
from .atomic_output_promotions import rewrite_cute_half_atomic_output_allocations
from .host_values import ARGUMENT_NOT_AS_CALLED
from .host_values import CALLER_NOT_KEYED
from .host_values import key_the_caller
from .host_values import unheld_host_value
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    import torch

    from ..device_ir import DeviceIR
    from ..device_ir_analysis import DeviceIRAnalysis
    from ..host_function import HostFunction

    StagePass = Callable[[HostFunction | None, DeviceIR, DeviceIRAnalysis | None], None]


def judge_host_values_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Ask once whether the host code is written in the constructs that the
    bind's key holds (``host_values.unheld_host_value``) and keep the answer
    on the bind, for the index reach proof
    (``cute_mma._index_reach_proven``), which ``key_host_values_pass``
    settles once the graphs are lowered. It runs ahead of every other pass:
    the list is about the code that the user wrote as the trace typed it,
    and a pass may rewrite that code in place. The half-precision atomic
    output promotion below turns an allocation's ``dtype=`` into a
    ``torch.float32`` that the trace never typed, which is no construct of
    the list."""
    cute_env_state(
        CompileEnvironment.current()
    ).unlisted_host_code = unheld_host_value()


def key_host_values_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Settle whether the index reach proof
    (``cute_mma._index_reach_proven``) may rest on the bind's host code.

    The proof rests on the caller of the bind's call too: the classes of
    its tensors and its torch modes, which the trace does not show
    (``host_values.key_the_caller``). That is asked here, of every bind
    that a planner can hand the proof to: a kernel of the kind that
    ``index_reach_is_asked`` names, with static shapes and row indices with
    a limit, without either of which the proof does not rest on host code,
    and with host code of the list (``judge_host_values_pass``). Whether
    its tensors lie within reach is not asked here, nor whether the kernel
    is a tcgen05 candidate: the search gate makes a kernel one by proofs
    that ask this answer. Any other bind has no proof
    (``host_values.CALLER_NOT_KEYED``). Under 64-bit row indices with static
    shapes, ``unheld_host_value`` stays ``CALLER_NOT_KEYED`` for ordinary
    grouped binds while ``caller_held_without_host_code`` separately records
    ``key_the_caller() is None`` so grouped A-producer admission
    (``_grouped_prologue_view_only_held``) can verify the caller. When a view
    of the grouped weights is the only potential consumer,
    ``CuteBackend.register_search_surface`` releases the provisional hold
    unless the search selects such a view.

    It runs where the device IR is complete, ahead of everything that plans
    by it; asked before it, the proof holds nothing."""
    from .cute_mma import _index_reach_limit

    env = CompileEnvironment.current()
    state = cute_env_state(env)
    state.unheld_host_value = state.unlisted_host_code
    state.pending_row_view_hold = False
    state.caller_held_without_host_code = False
    kind = (
        _grouped_reach_kind(device_ir)
        if env.settings.static_shapes and _index_reach_limit(env) is not None
        else None
    )
    if state.unheld_host_value is None:
        state.unheld_host_value = (
            key_the_caller() if kind is not None else CALLER_NOT_KEYED
        )
        state.caller_held_without_host_code = state.unheld_host_value is None or (
            env.settings.static_shapes
            and _index_reach_limit(env) is None
            and _grouped_reach_kind(device_ir) is not None
            and key_the_caller() is None
        )
        # The row-view gate itself needs the provisional reach proof. The
        # completed search surface decides whether any view actually used it.
        state.pending_row_view_hold = (
            kind == "row view" and state.unheld_host_value is None
        )
    elif (
        kind is not None
        or (
            env.settings.static_shapes
            and _index_reach_limit(env) is None
            and _grouped_reach_kind(device_ir) is not None
        )
    ) and ".view(" in state.unheld_host_value:
        # Record caller holding while the live bind is active so the narrow
        # pointwise-prologue 3-D argument-view check can still verify the caller.
        state.caller_held_without_host_code = key_the_caller() is None
    if state.unheld_host_value is None and state.keyed_plain_ints:
        # Keep the general reach proof and its default launch treatment.
        # Only an ordinary grouped worklist may opt into these extra facts.
        state.scalar_worklist_eligible = True
        state.unheld_host_value = (
            f"{ARGUMENT_NOT_AS_CALLED}: {state.keyed_plain_ints[0][1]}"
        )
    if state.keyed_plain_ints:
        # Never allow the view-only / 64-bit prologue hold (which emits an
        # empty integer list in ``check_held_grouped_call``) to bypass
        # specialized-int launch guards on any branch.
        state.caller_held_without_host_code = False


def index_reach_is_asked(device_ir: DeviceIR) -> bool:
    """Whether this kernel is of the kind whose plans are to ask if its
    tensors lie within the reach of its row indices
    (``cute_mma._index_reach_proven``): the kernels whose binds
    ``key_host_values_pass`` asks about their caller. No kernel's key
    changes by it.

    The kind is read ahead of the first plan that asks for the proof. It is a
    kernel with a grouped layout: a contraction whose right operand is
    grouped, the weights of a segment group of a host worklist or of a
    packed group of a device layout, or a matrix that the groups share. It
    is read from the graphs as the search gate reads it
    (``analyze_cute_mma_node``: the grouped reading,
    ``_analyze_rank3_rhs_grouped_search_operands``, of operands that the
    plain reading does not take), ahead of every proof and of no answer of
    one. Whoever asks the proof for another kind of kernel names that kind
    here."""
    return _grouped_reach_kind(device_ir) is not None


def _grouped_reach_kind(device_ir: DeviceIR) -> Literal["grouped", "row view"] | None:
    """Distinguish holds needed solely by potential grouped weight row views."""
    from .cute_mma import _analyze_mma_operands
    from .cute_mma import _analyze_rank3_rhs_grouped_search_operands
    from .cute_mma import _decode_cute_mma_target

    env = CompileEnvironment.current()
    saw_view = False
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            target = _decode_cute_mma_target(node, device_ir=device_ir)
            if (
                target is None
                or _analyze_mma_operands(target.lhs, target.rhs, env) is not None
            ):
                continue
            operands = _analyze_rank3_rhs_grouped_search_operands(
                target.lhs, target.rhs, env, device_ir
            )
            if operands is None:
                continue
            if operands.rhs.rhs_row_view is None:
                return "grouped"
            saw_view = True
    return "row view" if saw_view else None


def select_random_stream_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Route ``hl.rand`` through the Philox4 stream (``cute_rng_stream``)
    before the implicit random ops are rewritten."""
    if CompileEnvironment.current().settings.cute_rng_stream in ("auto", "philox4"):
        from .philox_stream import rewrite_random_stream

        for graph in device_ir.graphs:
            rewrite_random_stream(graph.graph)


def _remap_node_args(
    device_ir: DeviceIR, replaced: dict[torch.fx.Node, torch.fx.Node]
) -> None:
    """Point each nested graph's arguments at what replaced them.

    ``replace_all_uses_with`` reaches the uses in a node's own graph, the
    captured arguments of a nested loop's or branch's call among them, but
    not the nested graph's ``NodeArgsGraphInfo.node_args``, a list of its
    own: the analyses that follow the nested graph's placeholders would
    reach the erased node (as ``graph_cse.cse_device_ir`` remaps after its
    merges).  One rewrite's replacement may be replaced by a later one (the
    sum ``canonicalize_reductions`` makes of an ``hl.reduce``, which
    ``fold_one_hot_reductions`` folds): an argument follows the chain."""
    from ..device_ir import NodeArgsGraphInfo

    def final(node: torch.fx.Node) -> torch.fx.Node:
        while node in replaced:
            node = replaced[node]
        return node

    for graph_info in device_ir.graphs:
        if isinstance(graph_info, NodeArgsGraphInfo):
            graph_info.node_args = [final(node) for node in graph_info.node_args]


def canonicalize_traced_graphs_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Graph rewrites that must precede ``prepare_graph_lowerings``:
    reduction canonicalization, the one-hot sum fold, scaled-contraction
    exposure, the no-op store / accumulation / u32-multiply peepholes, the
    flat gather lane's place in its index's add chain, the whole-root plan
    exposures (the first that matches stops the rest, in this order: SM120
    NVFP4-KV attention, SM120 BF16-KV attention, MXFP8, batched whole-K MXFP8,
    SM120 NVFP4, SM120 W4A8), affine-reduction factoring under ``fast_math`` and
    the half-precision atomic output promotion (a host-AST rewrite as well as a
    graph one).  The nested graphs' arguments follow the values the rewrites
    replace (``_remap_node_args``)."""
    from .bf16_kv_attention_sm120 import expose_bf16_kv_attention_sm120
    from .block_scaled_dot import expose_scaled_dot
    from .canonicalize_reductions import canonicalize_reductions
    from .elide_split_join import elide_split_join_roundtrips
    from .flat_gather_lane import reassociate_flat_gather_lanes
    from .fold_noop_stores import fold_noop_stores
    from .fold_one_hot_reductions import fold_one_hot_reductions
    from .fuse_mm_accumulation import fuse_mm_accumulation
    from .fuse_native_s2f6 import fuse_native_s2f6
    from .fuse_u32_multiply import fuse_u32_multiply
    from .mxfp8_mma import expose_mxfp8
    from .nvfp4_attention_sm120 import expose_nvfp4_attention_sm120
    from .nvfp4_sm120 import expose_nvfp4_sm120
    from .scaled_contraction import expose_scaled_contractions
    from .w4a8_sm120 import expose_w4a8_sm120

    # Each value a rewrite replaced, with what replaced it.
    replaced: dict[torch.fx.Node, torch.fx.Node] = {}
    replaced.update(canonicalize_reductions(device_ir))
    replaced.update(fold_one_hot_reductions(device_ir))
    scaled_contractions = expose_scaled_contractions(device_ir)
    for graph_info in device_ir.graphs:
        replaced.update(elide_split_join_roundtrips(graph_info.graph))
        fold_noop_stores(graph_info.graph)
        replaced.update(reassociate_flat_gather_lanes(graph_info.graph, device_ir))
        fuse_mm_accumulation(graph_info)
        replaced.update(fuse_u32_multiply(graph_info.graph))
        fuse_native_s2f6(
            graph_info.graph,
            CompileEnvironment.current().config_spec.target_device_capability,
        )
    if (
        not expose_nvfp4_attention_sm120(device_ir)
        and not expose_bf16_kv_attention_sm120(device_ir)
        and not expose_mxfp8(device_ir)
        and not expose_scaled_dot(device_ir)
        and not expose_nvfp4_sm120(device_ir)
    ):
        expose_w4a8_sm120(device_ir)
    # ``refresh_active_blocks_pass`` needs the count after the core's
    # ``prepare_graph_lowerings``; it crosses that step on the env.
    cute_env_state(
        CompileEnvironment.current()
    ).scaled_contraction_count = scaled_contractions
    if CompileEnvironment.current().settings.fast_math:
        from .factor_affine_reductions import factor_affine_reductions

        for graph_info in device_ir.graphs:
            replaced.update(factor_affine_reductions(graph_info.graph, fast_math=True))
    if replaced:
        _remap_node_args(device_ir, replaced)
    promotions = (
        collect_cute_half_atomic_output_promotions(device_ir.graphs)
        if CompileEnvironment.current().settings.cute_promote_half_atomic_outputs
        else {}
    )
    if promotions:
        assert func is not None
        env = CompileEnvironment.current()
        cute_env_state(env).half_atomic_output_promotions = promotions
        rewrite_cute_half_atomic_output_allocations(func, promotions)
        promote_cute_root_graph_host_tensors(device_ir.graphs, promotions)


def promote_partitioned_outputs_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """After ``validate_host_tensor_usage`` and warp-specialize pinning:
    expose dot-scaled scales, promote a partitioned output axis to the
    grid, publish a fission plan's pointwise regions and settle the
    ``hl.barrier()`` pid types."""
    from .dot_scaled_scales import expose_dot_scaled_scales
    from .promote_output_axis import promote_partitioned_output_axis

    assert func is not None
    env = CompileEnvironment.current()
    env_state = cute_env_state(env)
    # After validate_host_tensor_usage: the rewired scale is a host tensor.
    env_state.dot_scaled_scales_exposed = any(
        [expose_dot_scaled_scales(graph.graph) for graph in device_ir.graphs]
    )
    promote_partitioned_output_axis(func, device_ir, device_ir.root_nodes)

    if env_state.fission_plan is not None:
        from .materialized_fission import forward_materialized_self_loads
        from .scalar_recipe_rounding import FP32_MULTIPLY_ROUNDING_META_KEY

        forward_materialized_self_loads(func, device_ir)
        plan = env_state.fission_plan
        assert plan is not None
        env.config_spec.cute_pointwise_region_block_ids = frozenset(
            block_id
            for index in plan.pointwise_region_indices
            for block_id in device_ir.grid_block_ids[index]
        )
        # The fission proof gives these roots separate launches. An
        # axis reused by another root must retain the shared search
        # floor, even if one of its owners is pointwise.
        env.config_spec.cute_pointwise_region_grid_groups = tuple(
            tuple(device_ir.grid_block_ids[index])
            for index in plan.pointwise_region_indices
            if all(
                sum(block_id in grid for grid in device_ir.grid_block_ids) == 1
                for block_id in device_ir.grid_block_ids[index]
            )
        )
        for index in plan.pointwise_region_indices:
            graph = device_ir.graphs[device_ir.root_ids[index]].graph
            for node in graph.nodes:
                node.meta[FP32_MULTIPLY_ROUNDING_META_KEY] = True

    env = CompileEnvironment.current()
    # Without materialized fission, only the flat ordered-phase generator
    # gives these roots separate blocks. A persistent launch shares its CTA.
    env.config_spec.cute_fragment_cta_requires_flat = (
        len(device_ir.phases) > 1 and env_state.fission_plan is None
    )
    env.config_spec.cute_explicit_local_barrier = (
        env.has_barrier and len(device_ir.phases) > 1 and env.process_group_name is None
    )
    if env.has_barrier and "flat" in env.config_spec.allowed_pid_types:
        from ...language.barrier import BARRIER_PID_TYPE_REASON
        from .ordered_phases import ordered_phases_supported

        spec = env.config_spec
        if len(device_ir.phases) > 1 and ordered_phases_supported(func, device_ir):
            from .local_atomic import local_atomic_allocations
            from .reduction_coordinates import captured_reduction_coordinates

            # The single persistent launch shares one thread block
            # across phases (and cannot host the tcgen05 pipeline).
            # Ordered per-phase launches tune each phase alone.
            # Give captured reductions and local atomics whole-root ownership
            # in the conservative reference (see physical_capture_axes).
            # Alternative PID owners remain searchable subject to codegen's
            # coordinate proofs. Free iota ownership is config-dependent
            # (owned_iota_reduction_axes), so it cannot select a bind-time default.
            persistent = tuple(p for p in spec.allowed_pid_types if p != "flat")
            spec.cute_ordered_phase_pid_search = True
            spec.allowed_pid_types = (
                ("flat", *persistent)
                if (
                    captured_reduction_coordinates(env, device_ir.graphs)
                    or local_atomic_allocations(device_ir.graphs)
                )
                else (*persistent, "flat")
            )
        else:
            spec.disallow_pid_type("flat", reason=BARRIER_PID_TYPE_REASON)


def cse_device_graphs_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Merge duplicate pure nodes before the roller sweeps them."""
    env = CompileEnvironment.current()
    if env.settings.cute_graph_cse:
        # Duplicate pure nodes (the second amax/exp/sum of a softmax and
        # log_softmax over one operand) would each roll into their own
        # sweep and exchange below; merge them while every graph is still
        # the traced one.  ``cute_graph_cse=False`` (HELION_CUTE_GRAPH_CSE=0)
        # keeps the traced graph, to bisect a structural matcher against it.
        from .graph_cse import cse_device_ir

        cse_device_ir(device_ir)


def refresh_active_blocks_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Recompute the codegen-active block set once the graphs are final
    (after CSE), when ``expose_scaled_contractions`` rewrote a loop or
    ``expose_dot_scaled_scales`` rewired a scale."""
    env = CompileEnvironment.current()
    env_state = cute_env_state(env)
    if env_state.scaled_contraction_count or env_state.dot_scaled_scales_exposed:
        from ..active_blocks import active_block_ids

        device_ir.codegen_active_block_ids = active_block_ids(
            device_ir.graphs,
            (block_id for ids in device_ir.grid_block_ids for block_id in ids),
            env,
        )


def mark_rolled_graph_nodes_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Pre-roll node marks the roller's ``node_copy`` carries into the
    rolled sweeps."""
    # Mark provably-FTZ-safe exp2 sites and explicitly rounded FP32
    # products on the pre-roll graphs so the roller's node_copy
    # carries the marks into the rolled sweeps (consumed by the cute
    # op overrides; inert for other backends).
    from .exp2_fastmath import mark_ftz_safe_exp2_nodes
    from .scalar_recipe_rounding import mark_narrowed_fp32_multiplies

    for graph_info in device_ir.graphs:
        mark_ftz_safe_exp2_nodes(graph_info.graph)
        mark_narrowed_fp32_multiplies(graph_info.graph)


# One entry per stage, in pipeline order; a stage runs its passes in order.
_STAGE_PASSES: dict[DeviceIRStage, tuple[StagePass, ...]] = {
    DeviceIRStage.BEFORE_RANDOM_OPS: (
        judge_host_values_pass,
        select_random_stream_pass,
    ),
    DeviceIRStage.BEFORE_GRAPH_LOWERINGS: (canonicalize_traced_graphs_pass,),
    DeviceIRStage.AFTER_GRAPH_LOWERINGS: (),
    DeviceIRStage.AFTER_WARP_SPECIALIZE_PINNING: (
        key_host_values_pass,
        promote_partitioned_outputs_pass,
    ),
    DeviceIRStage.AFTER_EPILOGUE_SUBTILE_DETECTION: (
        search_surface.detect_collective_knobs,
        cse_device_graphs_pass,
        refresh_active_blocks_pass,
    ),
    DeviceIRStage.REDUCTION_ROLLING_BEGIN: (mark_rolled_graph_nodes_pass,),
    DeviceIRStage.REDUCTION_DIMS_COLLECTED: (
        search_surface.register_reduction_specializations,
    ),
    DeviceIRStage.REDUCTION_BLOCK_IDS_REGISTERED: (
        search_surface.register_grid_tile_slots,
    ),
    DeviceIRStage.REDUCTION_ROLLING_ANALYZED: (
        search_surface.register_reduction_layout_slots,
    ),
    DeviceIRStage.REDUCTION_LOOPS_REGISTERED: (
        search_surface.register_indexed_reduction_blocks,
    ),
    DeviceIRStage.AFTER_MULTI_ROOT_PID_RESTRICTION: (
        search_surface.restrict_tcgen05_multi_root_search,
    ),
    DeviceIRStage.AFTER_ANALYSIS: (
        search_surface.record_tile_loop_facts,
        search_surface.record_scratch_forwarding_sites,
    ),
    DeviceIRStage.AFTER_KERNEL_MATMUL_FACT: (
        search_surface.register_matmul_alias_specializations,
    ),
    DeviceIRStage.AFTER_POINTWISE_FACTS: (
        search_surface.restore_pointwise_flatten_choices,
        search_surface.record_staged_batched_store_sites,
        search_surface.floor_single_axis_pointwise_warp_search,
    ),
}
assert set(_STAGE_PASSES) == set(DeviceIRStage)


def rewrite_device_ir(
    stage: DeviceIRStage,
    func: HostFunction | None,
    device_ir: DeviceIR,
    analysis: DeviceIRAnalysis | None,
) -> None:
    """Run the CuTe passes registered for ``stage`` (``CuteBackend.rewrite_device_ir``)."""
    for run in _STAGE_PASSES[stage]:
        run(func, device_ir, analysis)
