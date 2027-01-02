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

import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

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
    from .input_view_layout import record_view_placements

    record_view_placements()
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
    reduction canonicalization, the shifted-extremum and one-hot sum folds,
    scaled-contraction exposure, the no-op store / accumulation / u32-multiply
    peepholes, the flat gather lane's place in its index's add chain, the
    whole-root plan exposures (the first that matches stops the rest, in this
    order: SM120 NVFP4-KV attention, BF16-KV attention, MXFP8, batched whole-K
    MXFP8, SM120 NVFP4, SM120 W4A8), affine-reduction factoring under
    ``fast_math`` and the half-precision atomic output promotion (a host-AST
    rewrite as well as a graph one).  The nested graphs' arguments follow the
    values the rewrites replace (``_remap_node_args``); behind that, and ahead
    of the atomic output promotion, a gather runs ahead of the stores that
    change what it has loaded, and the conversions between fp32 and int64 go
    through int32 where the values fit it."""
    from .bf16_kv_attention import expose_bf16_kv_attention
    from .block_scaled_dot import expose_scaled_dot
    from .canonicalize_reductions import canonicalize_reductions
    from .elide_split_join import elide_split_join_roundtrips
    from .flat_gather_lane import reassociate_flat_gather_lanes
    from .fold_noop_stores import fold_noop_stores
    from .fold_one_hot_reductions import fold_one_hot_reductions
    from .fold_shifted_extrema import fold_shifted_extrema
    from .fuse_mm_accumulation import fuse_mm_accumulation
    from .fuse_native_s2f6 import fuse_native_s2f6
    from .fuse_u32_multiply import fuse_u32_multiply
    from .mxfp8_mma import expose_mxfp8
    from .narrow_int64_casts import narrow_int64_casts
    from .nvfp4_attention_sm120 import expose_nvfp4_attention_sm120
    from .nvfp4_sm120 import expose_nvfp4_sm120
    from .order_gathers import order_gathers
    from .scaled_contraction import expose_scaled_contractions
    from .w4a8_sm120 import expose_w4a8_sm120

    # Each value a rewrite replaced, with what replaced it.
    replaced: dict[torch.fx.Node, torch.fx.Node] = {}
    replaced.update(canonicalize_reductions(device_ir))
    replaced.update(fold_shifted_extrema(device_ir))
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
        and not expose_bf16_kv_attention(device_ir)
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
    order_gathers(device_ir)
    narrow_int64_casts(device_ir)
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


def keep_invariant_row_masks_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Require a lane bound before inferring zeros past a static row.

    A load from a replicated address can precede the reduction loop.
    Keep the reduction's mask unless the index has its own range along
    that dim. This covers a fill even across a branch or loop, where
    local inspection of the load cannot prove that it is uniform.
    """
    from ...language.memory_ops import load
    from ..node_masking import LaneReads
    from ..node_masking import skip_copies
    from .aten_lowering import _cute_ranges_along

    env = CompileEnvironment.current()
    reads: LaneReads | None = None

    def has_range(entry: torch.fx.Node, dim: int) -> bool:
        # A loop-invariant index can be computed outside the loop that
        # loads through it. A carry, in contrast, may hold a fill on the
        # next iteration even when its initial value contains a range.
        nonlocal reads
        source = skip_copies(entry)
        while isinstance(source, torch.fx.Node) and source.op == "placeholder":
            if reads is None:
                reads = LaneReads(device_ir.graphs)
            inputs = reads.read_inputs(source, while_condition_updates=True)
            if len(inputs) != 1:
                return False
            source = skip_copies(inputs[0])
        return isinstance(source, torch.fx.Node) and bool(
            _cute_ranges_along(source, dim)
        )

    for info in device_ir.graphs:
        for node in info.graph.find_nodes(op="call_function", target=load):
            index = node.args[1]
            assert isinstance(index, (list, tuple))
            if any(
                isinstance(size, int)
                and size > 1
                and env.resolve_block_id(size) is not None
                and not has_range(entry, dim)
                for entry in index
                if isinstance(entry, torch.fx.Node)
                and isinstance(value := entry.meta.get("val"), torch.Tensor)
                for dim, size in enumerate(value.shape)
            ):
                node.meta["masked_value"] = None


def multiply_int8_exactly_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Sum int8 products on the BF16 tensor cores where fp32 holds every sum."""
    from .exact_int8_products import multiply_int8_in_bf16

    assert func is not None
    if replaced := multiply_int8_in_bf16(func, device_ir):
        _remap_node_args(device_ir, replaced)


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
            # The two roots of a dependent sweep fission are worth their own
            # loops as launches with tiles of their own: that is the form the
            # rewrite is for, so it is the reference of their search as well.
            spec.allowed_pid_types = (
                ("flat", *persistent)
                if (
                    env_state.dependent_sweep_fission is not None
                    or captured_reduction_coordinates(env, device_ir.graphs)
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


def order_overwriting_stores_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Store over an input after the epilogue stores that still read it."""
    from ..literal_dims import MATMUL_TARGETS
    from ..runtime_tensor_guards import register_tensor_alias_specializations
    from .overwritten_inputs import order_overwriting_stores
    from .overwritten_inputs import stores_beside_loads
    from .register_loads import has_opaque_inline_asm

    graphs = [
        info.graph for info in device_ir.graphs if stores_beside_loads(info.graph)
    ]
    if (
        not graphs
        or not any(
            info.graph.find_nodes(op="call_function", target=target)
            for info in device_ir.graphs
            for target in MATMUL_TARGETS
        )
        or has_opaque_inline_asm(device_ir.graphs)
    ):
        return
    assert func is not None
    # The order holds for arguments that do not overlap, so keep that fact in
    # the key of the bound kernel.
    register_tensor_alias_specializations(CompileEnvironment.current())
    with func:
        for graph in graphs:
            order_overwriting_stores(graph)


def collapse_unit_m_shared_weight_batch_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Collapse a unit-extent M tile paired with a ``block_size=1`` batch axis
    when a contraction shares its RHS weight across the batch.

    Rewrites ``for tb, ts, tn in hl.tile([B, 1, N], block_size=[1, None, None]):``
    (where ``S == 1`` and the contraction's RHS does not depend on ``tb`` or
    ``ts``) into a 2-D ``[B, N]`` grid by swapping every ``(tb.begin, ts)``
    subscript pair on rank->=2 tensors into ``(ts, 0)`` and promoting ``ts``'s
    extent from ``1`` to ``B``.  All B batch rows then share one pass over the
    weight tensor via ordinary 2-D tcgen05 (including ``swap_ab`` and
    ``split_k``) or any fallback lowering.
    """
    from ... import language as hl
    from ...autotuner.config_spec import FlattenLoopSpec
    from ...autotuner.config_spec import L2GroupingSpec
    from ...autotuner.config_spec import LoopOrderSpec
    from ...autotuner.config_spec import next_power_of_2
    from ...language import _tracing_ops
    from ...language import creation_ops
    from ...language import memory_ops
    from ...language import tile_ops
    from ...language.atomic_ops import ATOMIC_OPS
    from ..active_blocks import active_block_ids
    from ..compile_environment import FixedBlockSizeSource
    from ..variable_origin import GridOrigin
    from ..variable_origin import TileBeginOrigin
    from .cute_mma import _decode_cute_mma_target

    assert func is not None
    env = CompileEnvironment.current()
    if not env.settings.static_shapes or env._is_distributed:
        return
    if len(device_ir.grid_block_ids) != 1 or len(device_ir.root_ids) != 1:
        return
    root_bids = list(device_ir.grid_block_ids[0])
    if len(root_bids) != 3:
        return
    noncanonical = device_ir.noncanonical_task_origin_block_ids
    if any(env.canonical_block_id(b) in noncanonical for b in root_bids):
        return
    if any(
        env.block_sizes[b].retired or env.block_sizes[b].reduction for b in root_bids
    ):
        return
    b_candidates: list[int] = []
    m_candidates: list[int] = []
    n_candidates: list[int] = []
    for pos, bid in enumerate(root_bids):
        info = env.block_sizes[bid]
        size = info.size
        if type(size) is not int:
            return
        src = info.block_size_source
        if isinstance(src, FixedBlockSizeSource):
            if type(src.value) is int and src.value == 1 and size >= 2:
                b_candidates.append(pos)
            else:
                return
        elif size == 1:
            m_candidates.append(pos)
        elif size >= 16:
            n_candidates.append(pos)
        else:
            return
    if len(b_candidates) != 1 or len(m_candidates) != 1 or len(n_candidates) != 1:
        return
    b_pos = b_candidates[0]
    m_pos = m_candidates[0]
    b_bid = root_bids[b_pos]
    m_bid = root_bids[m_pos]
    b_size = env.block_sizes[b_bid].size
    assert type(b_size) is int
    # Do not override explicit user register_block_size bounds on m_bid.
    m_spec = next(
        (bs for bs in env.config_spec.block_sizes if bs.block_id == m_bid), None
    )
    if (
        m_spec is None
        or m_spec.registered_bounds is not None
        or m_spec.declared_max_size is not None
    ):
        return

    canon = env.canonical_block_id
    c_b = canon(b_bid)
    c_m = canon(m_bid)

    def _node_block_id(n: object) -> int | None:
        if not isinstance(n, torch.fx.Node):
            return None
        val = n.meta.get("val")
        if isinstance(val, torch.SymInt):
            return env.get_block_id(val)
        return None

    def _is_b_sym(n: object) -> bool:
        return (
            isinstance(n, torch.fx.Node)
            and n.op == "call_function"
            and n.target is _tracing_ops._get_symnode
            and (bid := _node_block_id(n)) is not None
            and canon(bid) == c_b
        )

    def _is_b_begin(n: object) -> bool:
        return (
            isinstance(n, torch.fx.Node)
            and n.op == "call_function"
            and n.target is tile_ops.tile_begin
            and len(n.args) == 1
            and _is_b_sym(n.args[0])
        )

    def _is_m_sym_node(n: object) -> bool:
        return (
            isinstance(n, torch.fx.Node)
            and n.op == "call_function"
            and n.target in (_tracing_ops._get_symnode, torch.ops.aten.sym_size.int)
            and (bid := _node_block_id(n)) is not None
            and canon(bid) == c_m
        )

    # Reject CTA-count-dependent / side-effecting ops and non-root stores.
    rejected_ops: set[object] = {
        *ATOMIC_OPS,
        hl.barrier,
        hl.remote_barrier,
        hl.make_async_remote_copy,
        hl.inline_asm_elementwise,
        hl.inline_triton,
        hl.triton_kernel,
        hl.device_print,
        hl.breakpoint,
        hl.pdl_wait,
        hl.pdl_launch_dependents,
    }
    root_graph = device_ir.graphs[device_ir.root_ids[0]].graph
    for gi in device_ir.graphs:
        for n in gi.graph.nodes:
            if n.op != "call_function":
                continue
            if n.target in rejected_ops:
                return
            if n.target is memory_ops.store and gi.graph is not root_graph:
                return

    # Verify whole-IR soundness for every use of b_bid, m_bid, and every load/store.
    rewritable_mem_ops: list[tuple[torch.fx.Node, int, int]] = []
    b_nodes_to_erase: list[torch.fx.Node] = []
    for gi in device_ir.graphs:
        for n in gi.graph.nodes:
            if _is_b_sym(n):
                for u in n.users:
                    if not (
                        _is_b_begin(u)
                        or (
                            u.op == "call_function"
                            and u.target in (memory_ops.load, memory_ops.store)
                            and len(u.args) >= 2
                            and isinstance(u.args[1], (list, tuple))
                            and n in u.args[1]
                        )
                    ):
                        return
                b_nodes_to_erase.append(n)
            elif _is_b_begin(n):
                for u in n.users:
                    if not (
                        u.op == "call_function"
                        and u.target in (memory_ops.load, memory_ops.store)
                        and len(u.args) >= 2
                        and isinstance(u.args[1], (list, tuple))
                        and n in u.args[1]
                    ):
                        return
                b_nodes_to_erase.append(n)
            elif _is_m_sym_node(n):
                for u in n.users:
                    if u.op != "call_function":
                        return
                    if u.target is creation_ops.full:
                        if not (
                            u.args
                            and isinstance(u.args[0], (list, tuple))
                            and n in u.args[0]
                            and n not in u.args[1:]
                            and n not in u.kwargs.values()
                        ):
                            return
                    elif u.target in (memory_ops.load, memory_ops.store):
                        if not (
                            len(u.args) >= 2
                            and isinstance(u.args[1], (list, tuple))
                            and n in u.args[1]
                            and u.args[0] is not n
                            and n not in u.args[2:]
                            and n not in u.kwargs.values()
                        ):
                            return
                    else:
                        return
            if (
                n.op == "call_function"
                and n.target in (memory_ops.load, memory_ops.store)
                and len(n.args) >= 2
                and isinstance(n.args[1], (list, tuple))
            ):
                subs = n.args[1]
                b_dims = [
                    d for d, s in enumerate(subs) if _is_b_begin(s) or _is_b_sym(s)
                ]
                m_dims = [d for d, s in enumerate(subs) if _is_m_sym_node(s)]
                if not b_dims and not m_dims:
                    continue
                if len(b_dims) != 1 or len(m_dims) != 1 or b_dims[0] == m_dims[0]:
                    return
                # Reject masked loads/stores.
                extra_mask = (
                    n.args[2]
                    if n.target is memory_ops.load and len(n.args) > 2
                    else n.args[3]
                    if n.target is memory_ops.store and len(n.args) > 3
                    else None
                )
                if extra_mask is not None:
                    return
                t_node = n.args[0]
                t_val = (
                    t_node.meta.get("val")
                    if isinstance(t_node, torch.fx.Node)
                    else None
                )
                if not isinstance(t_val, torch.Tensor):
                    return
                d_b, d_m = b_dims[0], m_dims[0]
                if (
                    d_b >= t_val.ndim
                    or d_m >= t_val.ndim
                    or t_val.size(d_b) != b_size
                    or t_val.size(d_m) != 1
                    or any(type(st) is not int for st in t_val.stride())
                ):
                    return
                # Swapping subs[d_b] and subs[d_m] preserves the loaded/stored
                # tile's axis order only when every subscript strictly between
                # d_b and d_m is scalar (produces no output dim — an int,
                # tile_begin, or GridOrigin symbol from ``hl.grid``; never a
                # dim-producing tile such as ``hl.tile(k, block_size=1)``).
                expr_to_origin = func.expr_to_origin
                lo, hi = (d_b, d_m) if d_b < d_m else (d_m, d_b)
                for between in subs[lo + 1 : hi]:
                    if type(between) is int:
                        continue
                    if (
                        isinstance(between, torch.fx.Node)
                        and between.op == "call_function"
                        and between.target is tile_ops.tile_begin
                    ):
                        continue
                    if (
                        isinstance(between, torch.fx.Node)
                        and between.op == "call_function"
                        and between.target is _tracing_ops._get_symnode
                        and isinstance((bval := between.meta.get("val")), torch.SymInt)
                        and (orig := expr_to_origin.get(bval._sympy_())) is not None
                        and isinstance(orig.origin, (GridOrigin, TileBeginOrigin))
                    ):
                        continue
                    return
                rewritable_mem_ops.append((n, d_b, d_m))

    if not rewritable_mem_ops:
        return

    # Verify every op consuming a tensor shaped by m_bid is per-row independent
    # along m_bid (no cross-row reductions, views/reshapes, scans, or softmax
    # that would combine distinct batch elements after collapse).
    safe_m_ops: set[object] = {
        _tracing_ops._new_var,
        _tracing_ops._phi,
        _tracing_ops._for_loop,
        operator.getitem,
        creation_ops.full,
        memory_ops.load,
        memory_ops.store,
        torch.ops.aten.sym_size.int,
        torch.ops.aten.permute.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.t.default,
        torch.ops.prims.convert_element_type.default,
        torch.ops.aten.to.dtype,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.neg.default,
        torch.ops.aten.abs.default,
        torch.ops.aten.relu.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.gelu.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.tanh.default,
        torch.ops.aten.exp.default,
        torch.ops.aten.log.default,
        torch.ops.aten.sqrt.default,
        torch.ops.aten.rsqrt.default,
        torch.ops.aten.clamp.default,
        torch.ops.aten.where.self,
        torch.ops.aten.maximum.default,
        torch.ops.aten.minimum.default,
    }

    def _m_axis_positions(val: object) -> tuple[int, ...] | None:
        if not isinstance(val, torch.Tensor):
            return None
        return tuple(
            idx
            for idx, dim in enumerate(val.shape)
            if isinstance(dim, torch.SymInt)
            and (db := env.get_block_id(dim)) is not None
            and canon(db) == c_m
        )

    for gi in device_ir.graphs:
        for n in gi.graph.nodes:
            if n.op != "call_function":
                continue
            in_m_axes = [
                ax
                for arg in n.all_input_nodes
                if (ax := _m_axis_positions(arg.meta.get("val")))
            ]
            if not in_m_axes:
                continue
            target = _decode_cute_mma_target(n, device_ir=device_ir)
            if target is not None:
                # Contraction is row-independent along m_bid only when m_bid
                # sits on lhs dim 0 (and acc dim 0) and NEVER on K or rhs.
                lhs_axes = _m_axis_positions(target.lhs.meta.get("val"))
                rhs_axes = _m_axis_positions(target.rhs.meta.get("val"))
                acc_axes = (
                    _m_axis_positions(target.acc.meta.get("val"))
                    if target.acc is not None
                    else ()
                )
                if (
                    lhs_axes != (0,)
                    or bool(rhs_axes)
                    or (target.acc is not None and acc_axes != (0,))
                ):
                    return
                continue
            if n.target not in safe_m_ops:
                return
            # Elementwise ops must preserve m_bid at the exact same axis.
            if n.target not in (
                _tracing_ops._new_var,
                _tracing_ops._phi,
                _tracing_ops._for_loop,
                operator.getitem,
                creation_ops.full,
                memory_ops.load,
                memory_ops.store,
                torch.ops.aten.sym_size.int,
                torch.ops.aten.permute.default,
                torch.ops.aten.transpose.int,
                torch.ops.aten.t.default,
            ):
                out_axes = _m_axis_positions(n.meta.get("val"))
                if not out_axes or any(ax != out_axes for ax in in_m_axes):
                    return

    # Require at least one contraction whose LHS uses (b_bid, m_bid) on row dim
    # m_bid and whose RHS is shared (does not reference b_bid or m_bid), AND
    # require every rewritable load to feed such a contraction's LHS (so
    # batched epilogue auxiliary loads like ``prev[tb.begin, ts, tn]`` decline
    # cleanly instead of leaving an unsupported rank-3 aux load).
    rewritable_set = {op for op, _, _ in rewritable_mem_ops}
    rewritable_loads = {
        op for op, _, _ in rewritable_mem_ops if op.target is memory_ops.load
    }

    def _collect_deps(root_n: torch.fx.Node) -> set[torch.fx.Node]:
        seen: set[torch.fx.Node] = set()
        stack = [root_n]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            # ``sym_size.int(acc, 1)`` extracts only one dimension's block-size
            # symbol (e.g. tile_n); do not follow its tensor operand ``acc``.
            if cur.op == "call_function" and cur.target is torch.ops.aten.sym_size.int:
                continue
            stack.extend(cur.all_input_nodes)
        return seen

    matched_lhs_loads: set[torch.fx.Node] = set()
    for gi in device_ir.graphs:
        for n in gi.graph.nodes:
            target = _decode_cute_mma_target(n, device_ir=device_ir)
            if target is None:
                continue
            lhs_val = target.lhs.meta.get("val")
            if not (
                isinstance(lhs_val, torch.Tensor)
                and lhs_val.ndim == 2
                and isinstance(lhs_val.shape[0], torch.SymInt)
                and (lhs_r0 := env.get_block_id(lhs_val.shape[0])) is not None
                and canon(lhs_r0) == c_m
            ):
                continue
            lhs_deps = _collect_deps(target.lhs)
            rhs_deps = _collect_deps(target.rhs)
            lhs_rewritable = lhs_deps & rewritable_loads
            if not lhs_rewritable:
                continue
            if any(
                d in rewritable_set
                or _is_b_sym(d)
                or _is_b_begin(d)
                or _is_m_sym_node(d)
                for d in rhs_deps
            ):
                continue
            # Also confirm rhs does not capture a tile shaped by b_bid or m_bid.
            if any(
                isinstance((v := d.meta.get("val")), torch.Tensor)
                and any(
                    isinstance(dim, torch.SymInt)
                    and (db := env.get_block_id(dim)) is not None
                    and canon(db) in (c_b, c_m)
                    for dim in v.shape
                )
                for d in rhs_deps
            ):
                continue
            matched_lhs_loads |= lhs_rewritable
    if not matched_lhs_loads or matched_lhs_loads != rewritable_loads:
        return

    # Apply atomic FX DeviceIR rewrite: swap (b_bid, m_bid) -> (m_bid, 0).
    for op_node, d_b, d_m in rewritable_mem_ops:
        raw_subs = op_node.args[1]
        assert isinstance(raw_subs, (list, tuple))
        new_subs: list[Any] = list(raw_subs)
        new_subs[d_b] = new_subs[d_m]
        new_subs[d_m] = 0
        args_list: list[Any] = list(op_node.args)
        args_list[1] = new_subs
        op_node.args = tuple(args_list)
    for dead in reversed(b_nodes_to_erase):
        if not dead.users:
            dead.graph.erase_node(dead)

    # Promote m_bid's extent from 1 to B and drop b_bid from the root grid.
    new_root = [bid for bid in root_bids if bid != b_bid]
    env.block_sizes[m_bid].size = b_size
    m_spec.size_hint = b_size
    m_spec.dim_max_size = next_power_of_2(b_size)
    m_spec.max_size = m_spec.dim_max_size
    m_spec.pads_unit_extent = False
    spec = env.config_spec
    had_flatten = [
        item
        for item in spec.flatten_loops
        if set(item.block_ids).intersection(root_bids)
    ]
    was_flatten_pinned = any(item.pinned for item in had_flatten)
    for sequence in (spec.loop_orders, spec.flatten_loops, spec.l2_groupings):
        for block_id in root_bids:
            sequence.disable_block_id(block_id)
    spec.loop_orders.append(LoopOrderSpec(new_root))
    if had_flatten:
        new_flatten = FlattenLoopSpec(new_root)
        new_flatten.pinned = was_flatten_pinned
        spec.flatten_loops.append(new_flatten)
    spec.l2_groupings.append(L2GroupingSpec(new_root))
    for sequence in (
        spec.range_unroll_factors,
        spec.range_warp_specialize,
        spec.range_num_stages,
        spec.range_multi_buffers,
        spec.range_flattens,
        spec.static_ranges,
    ):
        for index, item in enumerate(sequence):
            if b_bid in item.block_ids:
                item.block_ids = new_root.copy()
                cast("list[object]", sequence)[index] = item
                break
    spec.cute_reflatten_candidates = [
        candidate
        for candidate in spec.cute_reflatten_candidates
        if not set(candidate.block_ids).intersection(root_bids)
    ]
    spec.grid_block_ids = [bid for bid in spec.grid_block_ids if bid != b_bid]
    device_ir.grid_block_ids[0] = new_root
    if device_ir.task_families:
        from ..tile_dependency import TaskAxis

        family = device_ir.task_families[0]
        b_canon = env.canonical_block_id(b_bid)
        m_canon = env.canonical_block_id(m_bid)
        new_axes = tuple(
            TaskAxis(ax.block_id, env.block_sizes[m_bid].numel, ax.canonical_origin)
            if env.canonical_block_id(ax.block_id) == m_canon
            else ax
            for ax in family.axes
            if env.canonical_block_id(ax.block_id) != b_canon
        )
        device_ir.task_families[0] = dataclasses.replace(family, axes=new_axes)
    device_ir.codegen_active_block_ids = active_block_ids(
        device_ir.graphs,
        (block_id for ids in device_ir.grid_block_ids for block_id in ids),
        env,
    )
    cute_env_state(env).unit_m_batch_collapse[tuple(root_bids)] = (b_pos, m_pos)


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


def reduce_over_tile_threads_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Leave a reduction over a tile's elements to the threads of the tile.

    ``torch.sum(t.view(parts, 16, tile_n), 1)`` combines the threads that hold
    the rows of ``t`` (``literal_dims.reduced_tile_block``). Threads of the
    reduction block of 16 would each repeat that sum, so it gets none. The
    combine takes every row of the tile, which can then only be 16 rows tall.
    The tcgen05 epilogue alone sums two parts, of 128 rows each.
    """
    from ..active_blocks import _memory_slice_extents
    from ..inductor_lowering import ReductionLowering
    from ..literal_dims import tile_reductions
    from .aux_tensor import _tcgen05_aux_detector_mma_nodes
    from .tcgen05.row_reduction import tcgen05_row_reduction_sinks

    held = tile_reductions(device_ir.graphs)
    if not held:
        return
    env = CompileEnvironment.current()
    used: set[int | None] = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            lowering = node.meta.get("lowering")
            if isinstance(lowering, ReductionLowering) and node not in held:
                used.add(lowering.block_index)
            elif node.target is torch.ops.prims.iota.default:
                used.update(map(env.resolve_block_id, node.meta["val"].shape))
            used.update(map(env.resolve_block_id, _memory_slice_extents(node)))
    active = device_ir.codegen_active_block_ids
    if active is None:
        active = frozenset(block.block_id for block in env.block_sizes)
    device_ir.codegen_active_block_ids = active - (
        {node.meta["lowering"].block_index for node in held} - used
    )
    sinks = {
        sink.reduction
        for matmul in _tcgen05_aux_detector_mma_nodes(device_ir.graphs)
        for sink in tcgen05_row_reduction_sinks(device_ir.graphs, matmul)
    }
    sizes = env.config_spec.block_sizes
    for node, (tile, extent) in held.items():
        if node not in sinks and tile in sizes.valid_block_ids():
            spec = sizes.block_id_lookup(tile)
            if spec.min_size <= extent and extent.bit_count() == 1:
                spec.update_min(extent)
                spec.update_max(extent)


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
        mark_narrowed_fp32_multiplies(graph_info.graph, device_ir.graphs.__getitem__)


def keep_rebound_values_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Behind the last pass that lets a node read another value, which may stand ahead
    of a loop or a branch that assigns its variable."""
    device_ir.keep_rebound_values()
    device_ir.rebind_control_flow_captures()


def key_runtime_owner_pass(
    func: HostFunction | None, device_ir: DeviceIR, analysis: DeviceIRAnalysis | None
) -> None:
    """Decide, before the binding's key is read, whether the whole kernel is
    an MMA dataflow program over a runtime extent that only its owner lowers
    (``CuteEnvState.runtime_owner_only``), and key such a binding by what
    that owner reads.

    The bound kernel reads its runtime input specializations as soon as the
    device IR is lowered, ahead of the heuristic that matches the program
    (``CuteMmaDagHeuristic``), so this pass runs the same matcher on trial.
    The trial installs no guard (they are the heuristic's match's to
    install) and leaves the keyed strides and sizes as it found them; the
    heuristic's match checks its answer.  A program the owner lowers no
    config of (``mma_dag_lowers_some_config``: a folded tile it cannot
    stage at the inputs' bound bases, a query or cache whose base is not
    16-byte aligned, a pass over a head group's folded query or padded rows
    read through int64 indices (``declined_folded_tile_reason``), or an
    admission that refuses every tile of both modes) is no such program:
    the binding keeps the ordinary keys and ``off``, as without the owner.
    A runtime-owner binding keys its inputs' base residues and not their
    size residues (``memory_ops.key_vec_alignment_by_bases``) and no fact
    of the ordinary lowering (``CuteEnvState.owner_replaces_fragments``),
    and its mode domain has no ``off`` (``enable_cute_mma_dag_search``):
    one binding serves every size of its bucket."""
    env = CompileEnvironment.current()
    state = cute_env_state(env)
    state.runtime_owner_only = func is not None and _runtime_owner_program(
        env, func, device_ir
    )
    if state.runtime_owner_only:
        from .memory_ops import key_vec_alignment_by_bases

        key_vec_alignment_by_bases(env)


def _runtime_owner_program(
    env: CompileEnvironment, func: HostFunction, device_ir: DeviceIR
) -> bool:
    """The trial match of ``key_runtime_owner_pass``: whether
    ``match_mma_dag`` takes the whole kernel as a program with a row-mapped
    access (``CuteMmaDagFacts.owner_only``) and a root axis of runtime
    extent (``Axis.dynamic``) that the owner lowers some config of
    (``mma_dag_lowers_some_config``, which the heuristic's cross-check asks
    of its own facts: not where the binding keys an input base at a residue
    that is no multiple of 16 bytes, or no tile passes the admission; the
    binding then keeps the ordinary lowering's keys and ``off``)."""
    from .cute_mma_dag import match_mma_dag
    from .cute_mma_dag import mma_dag_facts
    from .cute_mma_dag import mma_dag_lowers_some_config

    if env.settings.static_shapes:
        return False
    shape_facts = env.codegen_facts()
    residues = env.bound_runtime_input_specialization_results
    try:
        # (The matcher reads the host function's IR, which
        # ``lower_to_device_ir`` has not returned yet.)
        with func, func.lent_device_ir(device_ir), env.shape_env.suppress_guards():
            program = match_mma_dag(device_ir.graphs)
            if (
                program is None
                or not any(access.row_map is not None for access in program.accesses)
                or not any(axis.dynamic for axis in program.axes)
            ):
                return False
            # The bases are read from the residues the binding will key,
            # which the runtime records after the lowering: evaluate the
            # registered classifiers here, as the heuristic's facts do.
            if env.runtime_arg_values_by_name:
                env.snapshot_runtime_input_specialization_results(
                    env.runtime_arg_values_by_name
                )
            return mma_dag_lowers_some_config(mma_dag_facts(program))
    finally:
        env.bound_runtime_input_specialization_results = residues
        # A match keys the strides and sizes its program bakes in
        # (``_Matcher.key_baked_metadata``): the heuristic's match does.
        env.restore_codegen_facts(shape_facts)


def record_held_tiles_pass(
    func: HostFunction | None,
    device_ir: DeviceIR,
    analysis: DeviceIRAnalysis | None,
) -> None:
    """Record ``CuteEnvState.tiles_held_by_tracing``, ahead of the search for epilogues to
    split, which asks whether each tile is even and so leaves a guard like the kernel's
    own ones.  A trace that the PyTorch profiler watches leaves none at all
    (``HostFunction._suppress_guards_if_profiler_enabled``), and may hold any tile."""
    env = CompileEnvironment.current()
    no_guards = torch.autograd.profiler._is_profiler_enabled
    cute_env_state(env).tiles_held_by_tracing = frozenset(
        block.block_id
        for block in env.block_sizes
        if block.is_tile
        and (no_guards or env.block_size_constrained_by_tracing(block.block_id))
    )


# One entry per stage, in pipeline order; a stage runs its passes in order.
_STAGE_PASSES: dict[DeviceIRStage, tuple[StagePass, ...]] = {
    DeviceIRStage.BEFORE_RANDOM_OPS: (
        judge_host_values_pass,
        select_random_stream_pass,
    ),
    DeviceIRStage.BEFORE_GRAPH_LOWERINGS: (canonicalize_traced_graphs_pass,),
    DeviceIRStage.AFTER_GRAPH_LOWERINGS: (
        multiply_int8_exactly_pass,
        keep_invariant_row_masks_pass,
    ),
    DeviceIRStage.AFTER_WARP_SPECIALIZE_PINNING: (
        key_host_values_pass,
        promote_partitioned_outputs_pass,
        record_held_tiles_pass,
    ),
    DeviceIRStage.AFTER_EPILOGUE_SUBTILE_DETECTION: (
        search_surface.detect_collective_knobs,
        cse_device_graphs_pass,
        order_overwriting_stores_pass,
        collapse_unit_m_shared_weight_batch_pass,
        refresh_active_blocks_pass,
    ),
    DeviceIRStage.REDUCTION_ROLLING_BEGIN: (
        mark_rolled_graph_nodes_pass,
        keep_rebound_values_pass,
    ),
    DeviceIRStage.REDUCTION_DIMS_COLLECTED: (
        search_surface.register_reduction_specializations,
    ),
    DeviceIRStage.REDUCTION_BLOCK_IDS_REGISTERED: (
        search_surface.register_grid_tile_slots,
        search_surface.pin_custom_reduce_tiles,
    ),
    DeviceIRStage.REDUCTION_ROLLING_ANALYZED: (
        search_surface.register_reduction_layout_slots,
    ),
    DeviceIRStage.REDUCTION_LOOPS_REGISTERED: (
        search_surface.register_indexed_reduction_blocks,
        reduce_over_tile_threads_pass,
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
        search_surface.register_captured_tma_operand_specializations,
    ),
    DeviceIRStage.AFTER_POINTWISE_FACTS: (
        key_runtime_owner_pass,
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
