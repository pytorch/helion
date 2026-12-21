"""Dot subtiling for dependent ``hl.dot`` pairs with large 2D intermediates.

When a producer ``hl.dot`` produces a large 2D tile ``S`` (shared dimension
``D >= 128``) that feeds a consumer ``hl.dot`` directly, keeping the full intermediate tile live across accumulator
to operand layout conversion consumes substantial register and shared-memory
footprint.

Built on Triton's static slicing primitives, this pass
runs in two phases across all Triton targets without mutating bind-time
``DeviceIR`` graphs:

1. **Bind-time read-only analysis** (:func:`analyze_dot_pairs`):
   Discovers eligible direct dot pairs, pre-allocates
   private non-rollable subtile reduction dimensions, and records
   :class:`DotPairFact` metadata.
2. **Per-config codegen rewrite** (:func:`apply_dot_subtiling`):
   Triggered from :meth:`TritonBackend.rewrite_codegen_graphs` when
   ``config.dot_subtile_size`` is set, rewriting the per-config copied graphs
   while pinning pre-rewrite memory-op config list slots.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import matmul_ops
from ...language import memory_ops
from ..compile_environment import CompileEnvironment
from ..device_ir import snapshot_memory_op_slots
from ..fx_side_effects import is_impure_node
from ._fx_slicing import allocate_private_subtile_rdim
from ._fx_slicing import attach_untouched_memory_op_slots
from ._fx_slicing import call_fx_function
from ._fx_slicing import can_slice_elementwise_step
from ._fx_slicing import can_slice_node
from ._fx_slicing import can_slice_store
from ._fx_slicing import clone_sliced_node
from ._fx_slicing import collect_cloned_loads
from ._fx_slicing import concrete_int
from ._fx_slicing import consumer_dot_supports_subtile_accum
from ._fx_slicing import copy_node_meta
from ._fx_slicing import dim_hint
from ._fx_slicing import emit_dot
from ._fx_slicing import emit_sliced_store
from ._fx_slicing import emit_subtiled_consumer_dot
from ._fx_slicing import finalize_rewritten_graphs
from ._fx_slicing import has_intervening_impure_ops
from ._fx_slicing import is_fresh_non_aliasing_host_tensor
from ._fx_slicing import loads_safe_to_relocate_to
from ._fx_slicing import node_tensor_val
from ._fx_slicing import reachable_graph_infos
from ._fx_slicing import replace_shape_dim
from ._fx_slicing import store_operands_dominate
from .state import triton_env_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..compile_environment import BlockSizeInfo
    from ..device_function import MemoryOpSlotOverride
    from ..device_ir import DeviceIR
    from ..host_function import HostFunction

log: logging.Logger = logging.getLogger(__name__)

# Minimum concrete shared dimension D to trigger dot subtiling.
_MIN_SPLIT_EXTENT = 128
# Minimum orthogonal dimension size / hint so tiny tiles are left alone.
_MIN_ORTHOGONAL_DIM = 64
# Each piece is statically unrolled into the graph.
_MAX_SUBTILE_PIECES = 16
_MIN_SUBTILE_WIDTH = 16


@dataclasses.dataclass(frozen=True)
class DotPairFact:
    """Bind-time summary of one eligible producer-consumer dot pair."""

    split_extent: int
    split_axis: int
    is_loop_carried: bool


def legal_subtile_sizes(full_d: int) -> tuple[int, ...]:
    """Return all legal widths, including those available only by explicit config."""
    if full_d < _MIN_SPLIT_EXTENT:
        return ()
    widths: list[int] = []
    w = _MIN_SUBTILE_WIDTH
    while w < full_d:
        if full_d % w == 0 and full_d // w <= _MAX_SUBTILE_PIECES:
            widths.append(w)
        w <<= 1
    return tuple(widths)


def _split_extent(
    env: CompileEnvironment, tensor: torch.Tensor, axis: int, requested: int | None
) -> int | None:
    full_d = concrete_int(env, tensor.size(axis))
    if full_d is None:
        return None
    widths = legal_subtile_sizes(full_d)
    if requested is None:
        if not widths:
            return None
    elif requested not in widths:
        return None
    other = dim_hint(env, tensor.size(1 - axis))
    return full_d if other is not None and other >= _MIN_ORTHOGONAL_DIM else None


def _collect_dim_rdim_id(env: CompileEnvironment, dim: object, out: set[int]) -> None:
    if isinstance(dim, torch.SymInt):
        bid = env.get_block_id(dim)
        if bid is not None and env.block_sizes[bid].reduction:
            out.add(bid)


def _is_low_precision_2d_dot(dot_node: torch.fx.Node) -> bool:
    if len(dot_node.args) < 2:
        return False
    lhs, rhs = dot_node.args[0], dot_node.args[1]
    lv = node_tensor_val(lhs)
    rv = node_tensor_val(rhs)
    if lv is None or rv is None or lv.ndim != 2 or rv.ndim != 2:
        return False
    if len(dot_node.args) > 3 and dot_node.args[2] is not None:
        # An explicit product dtype can require rounding before adding the
        # accumulator. Subtiled dots infer their dtype from the accumulator.
        out_dtype = dot_node.args[3]
        acc = node_tensor_val(dot_node.args[2])
        if out_dtype is not None and (acc is None or out_dtype != acc.dtype):
            return False
    return (
        lv.dtype.is_floating_point
        and rv.dtype.is_floating_point
        and lv.dtype.itemsize <= 2
        and rv.dtype.itemsize <= 2
    )


# ---------------------------------------------------------------------------
# Topology 1: Direct dot pair
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _DirectDotPairMatch:
    prod_dot: torch.fx.Node
    split_axis: int
    full_d: int
    consumer_dot: torch.fx.Node
    consumer_s_op: torch.fx.Node
    store_node: torch.fx.Node | None
    prod_sliced_op: torch.fx.Node
    prod_other_op: torch.fx.Node
    prod_acc: torch.fx.Node | None
    cons_other_op: torch.fx.Node


def _trace_producer_uses(
    env: CompileEnvironment,
    prod_dot: torch.fx.Node,
    split_axis: int,
    full_d: int,
) -> (
    tuple[
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node | None,
        set[torch.fx.Node],
    ]
    | None
):
    """Verify all transitive users of ``prod_dot`` terminate exclusively in one
    ``consumer_dot`` and at most one sliceable ``memory_ops.store``.
    """
    consumer_dot: torch.fx.Node | None = None
    consumer_s_operand: torch.fx.Node | None = None
    store_node: torch.fx.Node | None = None
    chain_nodes: set[torch.fx.Node] = set()

    worklist: list[torch.fx.Node] = [prod_dot]
    visited: set[torch.fx.Node] = {prod_dot}
    expected_arg_idx = 1 if split_axis == 0 else 0

    while worklist:
        cur = worklist.pop()
        if not cur.users:
            return None
        for user in cur.users:
            if user.op != "call_function":
                return None
            if user.target is matmul_ops.dot:
                if (
                    len(user.args) < 2
                    or user.args[expected_arg_idx] is not cur
                    or user.args[1 - expected_arg_idx] is cur
                    or (len(user.args) > 2 and user.args[2] is cur)
                    or consumer_dot is not None
                ):
                    return None
                consumer_dot = user
                consumer_s_operand = cur
            elif user.target is memory_ops.store:
                if (
                    len(user.args) < 3
                    or user.args[2] is not cur
                    or store_node is not None
                    or can_slice_store(env, user, split_axis, full_d) is None
                ):
                    return None
                store_node = user
            elif can_slice_elementwise_step(env, user, split_axis, full_d, visited):
                if user not in visited:
                    visited.add(user)
                    chain_nodes.add(user)
                    worklist.append(user)
            else:
                return None

    if consumer_dot is None or consumer_s_operand is None:
        return None
    return consumer_dot, consumer_s_operand, store_node, chain_nodes


def _match_direct_dot_pair(
    env: CompileEnvironment,
    func: HostFunction | None,
    device_ir: DeviceIR,
    graph: torch.fx.Graph,
    prod_dot: torch.fx.Node,
    excluded: set[torch.fx.Node],
    requested_subtile: int | None,
) -> _DirectDotPairMatch | None:
    if prod_dot in excluded or prod_dot.graph is not graph:
        return None
    if not _is_low_precision_2d_dot(prod_dot):
        return None
    prod_val = node_tensor_val(prod_dot)
    if prod_val is None or prod_val.ndim != 2:
        return None

    for split_axis in (0, 1):
        full_d = _split_extent(env, prod_val, split_axis, requested_subtile)
        if full_d is None:
            continue
        traced = _trace_producer_uses(env, prod_dot, split_axis, full_d)
        if traced is None:
            continue
        consumer_dot, consumer_s_op, store_node, chain_nodes = traced
        if (
            consumer_dot in excluded
            or not _is_low_precision_2d_dot(consumer_dot)
            or not consumer_dot_supports_subtile_accum(consumer_dot)
        ):
            continue

        allowed = {store_node} if store_node is not None else set()
        if has_intervening_impure_ops(graph, prod_dot, consumer_dot, allowed):
            continue

        node_pos = {n: i for i, n in enumerate(graph.nodes)}
        p_idx = node_pos[prod_dot]
        c_idx = node_pos[consumer_dot]
        if store_node is not None:
            h_base = store_node.args[0]
            if not (
                isinstance(h_base, torch.fx.Node)
                and h_base.op == "call_function"
                and h_base.target is _tracing_ops._host_tensor
                and h_base.args
                and isinstance(h_base.args[0], str)
                and is_fresh_non_aliasing_host_tensor(
                    env, func, device_ir, h_base.args[0], store_node
                )
            ):
                continue
            s_idx = node_pos[store_node]
            if s_idx < p_idx:
                continue
            if s_idx > c_idx:
                allowed_after_consumer = {
                    n
                    for n in graph.nodes
                    if n.op == "call_function" and n.target is memory_ops.store
                }
                if has_intervening_impure_ops(
                    graph, consumer_dot, store_node, allowed_after_consumer
                ) or not store_operands_dominate(
                    node_pos, store_node, consumer_dot, chain_nodes | {prod_dot}
                ):
                    continue

        prod_sliced_op = prod_dot.args[0 if split_axis == 0 else 1]
        prod_other_op = prod_dot.args[1 if split_axis == 0 else 0]
        prod_acc = prod_dot.args[2] if len(prod_dot.args) > 2 else None
        cons_other_op = consumer_dot.args[0 if split_axis == 0 else 1]

        if not (
            isinstance(prod_sliced_op, torch.fx.Node)
            and isinstance(prod_other_op, torch.fx.Node)
            and isinstance(cons_other_op, torch.fx.Node)
        ):
            continue
        if not can_slice_node(env, prod_sliced_op, split_axis, full_d, set()):
            continue
        if prod_acc is not None and (
            not isinstance(prod_acc, torch.fx.Node)
            or not can_slice_node(env, prod_acc, split_axis, full_d, set())
        ):
            continue
        if not can_slice_node(env, cons_other_op, 1 - split_axis, full_d, set()):
            continue

        cone_loads = [
            *collect_cloned_loads(env, prod_sliced_op, split_axis, set()),
            *collect_cloned_loads(env, cons_other_op, 1 - split_axis, set()),
            *(
                collect_cloned_loads(env, prod_acc, split_axis, set())
                if prod_acc is not None
                else []
            ),
            *collect_cloned_loads(env, consumer_s_op, split_axis, {prod_dot}),
            *(
                collect_cloned_loads(
                    env,
                    cast("torch.fx.Node", store_node.args[2]),
                    split_axis,
                    {prod_dot},
                )
                if store_node is not None
                else []
            ),
        ]
        if not loads_safe_to_relocate_to(graph, cone_loads, consumer_dot, allowed):
            continue

        return _DirectDotPairMatch(
            prod_dot=prod_dot,
            split_axis=split_axis,
            full_d=full_d,
            consumer_dot=consumer_dot,
            consumer_s_op=consumer_s_op,
            store_node=store_node,
            prod_sliced_op=prod_sliced_op,
            prod_other_op=prod_other_op,
            prod_acc=prod_acc,
            cons_other_op=cons_other_op,
        )

    return None


def _rewrite_direct_dot_pairs(
    env: CompileEnvironment,
    func: HostFunction | None,
    device_ir: DeviceIR,
    graph: torch.fx.Graph,
    requested_subtile: int,
    rdim: BlockSizeInfo,
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]],
) -> bool:
    changed = False
    candidates = [
        n for n in graph.nodes if n.op == "call_function" and n.target is matmul_ops.dot
    ]
    erased: set[torch.fx.Node] = set()

    for prod_dot in candidates:
        m = _match_direct_dot_pair(
            env,
            func,
            device_ir,
            graph,
            prod_dot,
            erased,
            requested_subtile,
        )
        if m is None:
            continue

        prod_val = node_tensor_val(m.prod_dot)
        assert prod_val is not None
        store_slice_info = (
            can_slice_store(env, m.store_node, m.split_axis, m.full_d)
            if m.store_node is not None
            else None
        )
        prod_out_dtype = m.prod_dot.args[3] if len(m.prod_dot.args) > 3 else None
        sub_prod_val = replace_shape_dim(env, prod_val, m.split_axis, rdim.var)

        node_pos = {n: i for i, n in enumerate(graph.nodes)}
        store_tensor_override: torch.fx.Node | None = None
        with graph.inserting_before(m.consumer_dot):
            if m.store_node is not None:
                orig_h = cast("torch.fx.Node", m.store_node.args[0])
                if node_pos[orig_h] >= node_pos[m.consumer_dot]:
                    store_tensor_override = call_fx_function(
                        graph, _tracing_ops._host_tensor, (orig_h.args[0],)
                    )
                    store_tensor_override.meta = copy_node_meta(
                        orig_h, node_tensor_val(orig_h)
                    )

            def _stream_direct_subtiles(
                match: _DirectDotPairMatch = m,
                sub_rdim: BlockSizeInfo = rdim,
                p_out_dtype: object = prod_out_dtype,
                p_sub_val: torch.Tensor = sub_prod_val,
                s_info: tuple[int, int] | None = store_slice_info,
                s_tensor_ov: torch.fx.Node | None = store_tensor_override,
            ) -> Iterator[tuple[torch.fx.Node, torch.fx.Node]]:
                for start in range(0, match.full_d, requested_subtile):
                    stop = start + requested_subtile
                    cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                    op_p_j = clone_sliced_node(
                        env,
                        graph,
                        match.prod_sliced_op,
                        match.split_axis,
                        match.full_d,
                        start,
                        stop,
                        sub_rdim,
                        {},
                        cache,
                        slot_overrides,
                    )
                    acc_p_j = (
                        clone_sliced_node(
                            env,
                            graph,
                            match.prod_acc,
                            match.split_axis,
                            match.full_d,
                            start,
                            stop,
                            sub_rdim,
                            {},
                            cache,
                            slot_overrides,
                        )
                        if match.prod_acc is not None
                        else None
                    )
                    lhs_p_j, rhs_p_j = (
                        (op_p_j, match.prod_other_op)
                        if match.split_axis == 0
                        else (match.prod_other_op, op_p_j)
                    )
                    s_j = emit_dot(
                        graph,
                        match.prod_dot,
                        lhs_p_j,
                        rhs_p_j,
                        acc_p_j,
                        p_out_dtype,
                        p_sub_val,
                    )
                    s_map = {match.prod_dot: s_j}
                    phi_j = clone_sliced_node(
                        env,
                        graph,
                        match.consumer_s_op,
                        match.split_axis,
                        match.full_d,
                        start,
                        stop,
                        sub_rdim,
                        s_map,
                        cache,
                        slot_overrides,
                    )
                    if match.store_node is not None:
                        assert s_info is not None
                        s_pos, s_base = s_info
                        store_val_node = cast("torch.fx.Node", match.store_node.args[2])
                        psi_j = clone_sliced_node(
                            env,
                            graph,
                            store_val_node,
                            match.split_axis,
                            match.full_d,
                            start,
                            stop,
                            sub_rdim,
                            s_map,
                            cache,
                            slot_overrides,
                        )
                        emit_sliced_store(
                            graph,
                            match.store_node,
                            s_pos,
                            s_base,
                            start,
                            stop,
                            psi_j,
                            sub_rdim,
                            tensor_override=s_tensor_ov,
                            slot_overrides=slot_overrides,
                        )
                    op_c_j = clone_sliced_node(
                        env,
                        graph,
                        match.cons_other_op,
                        1 - match.split_axis,
                        match.full_d,
                        start,
                        stop,
                        sub_rdim,
                        {},
                        cache,
                        slot_overrides,
                    )
                    yield op_c_j, phi_j

            acc = emit_subtiled_consumer_dot(
                env,
                graph,
                m.consumer_dot,
                m.split_axis,
                _stream_direct_subtiles(),
            )

        m.consumer_dot.replace_all_uses_with(acc)
        if m.store_node is not None:
            graph.erase_node(m.store_node)
            erased.add(m.store_node)
        graph.erase_node(m.consumer_dot)
        erased.add(m.consumer_dot)
        erased.add(m.prod_dot)
        changed = True

    if changed:
        graph.eliminate_dead_code(is_impure_node=is_impure_node)
    return changed


# ---------------------------------------------------------------------------
# Public Entry Points: Bind-Time Analysis & Per-Config Codegen Rewrite
# ---------------------------------------------------------------------------


def analyze_dot_pairs(func: HostFunction | None, device_ir: DeviceIR) -> None:
    """Read-only bind-time discovery of eligible dot pairs on Triton.

    Pre-allocates private non-rollable subtile reduction dimensions and records
    ``DotPairFact`` metadata without mutating ``device_ir.graphs``.
    """

    env = CompileEnvironment.current()
    if env.backend_name != "triton":
        return None
    # Cross-loop synchronization refers to the original accesses. A set of
    # sliced loads/stores cannot reuse their polling and publication sites.
    dependencies = device_ir.tile_dependency_graph
    if dependencies is not None and dependencies.edges:
        return None

    claimed_dots: set[torch.fx.Node] = set()
    reserved_rdim_ids: set[int] = set()
    state = triton_env_state(env)
    reachable = reachable_graph_infos(device_ir)

    def _register_candidate(
        full_d: int,
        split_axis: int,
        is_loop_carried: bool,
        orig_dims: Sequence[object],
    ) -> None:
        widths = legal_subtile_sizes(full_d)
        for dim in orig_dims:
            _collect_dim_rdim_id(env, dim, reserved_rdim_ids)
        for width in widths:
            rdim = state.dot_subtile_rdims.get(width)
            if rdim is None:
                rdim = allocate_private_subtile_rdim(env, width)
                state.dot_subtile_rdims[width] = rdim
            reserved_rdim_ids.add(rdim.block_id)
        state.dot_pair_facts.append(DotPairFact(full_d, split_axis, is_loop_carried))

    for ginfo in reachable:
        graph = ginfo.graph
        for node in graph.nodes:
            if node.op != "call_function" or node.target is not matmul_ops.dot:
                continue
            m_dir = _match_direct_dot_pair(
                env, func, device_ir, graph, node, claimed_dots, None
            )
            if m_dir is None:
                continue
            claimed_dots.add(m_dir.prod_dot)
            claimed_dots.add(m_dir.consumer_dot)
            prod_val = node_tensor_val(m_dir.prod_dot)
            assert prod_val is not None
            orig_dims_dir: list[object] = [prod_val.size(m_dir.split_axis)]
            if (psv := node_tensor_val(m_dir.prod_sliced_op)) is not None:
                orig_dims_dir.append(psv.size(m_dir.split_axis))
            if (cov := node_tensor_val(m_dir.cons_other_op)) is not None:
                orig_dims_dir.append(cov.size(1 - m_dir.split_axis))
            _register_candidate(
                full_d=m_dir.full_d,
                split_axis=m_dir.split_axis,
                is_loop_carried=False,
                orig_dims=orig_dims_dir,
            )

    state.dot_subtile_reserved_rdim_ids.update(reserved_rdim_ids)
    log.debug("Found Triton dot pair candidates: %s", state.dot_pair_facts)


def apply_dot_subtiling(
    func: HostFunction | None, device_ir: DeviceIR, config: Config
) -> bool:
    """Apply dot subtiling to per-config codegen graphs."""
    env = CompileEnvironment.current()
    if env.backend_name != "triton":
        return False
    requested_subtile = config.dot_subtile_size
    if requested_subtile is None:
        return False
    state = triton_env_state(env)
    rdim = state.dot_subtile_rdims.get(requested_subtile)
    if rdim is None:
        return False

    slot_overrides = snapshot_memory_op_slots(device_ir)
    modified_graph_ids: set[int] = set()
    changed = False

    for ginfo in reachable_graph_infos(device_ir):
        if _rewrite_direct_dot_pairs(
            env,
            func,
            device_ir,
            ginfo.graph,
            requested_subtile,
            rdim,
            slot_overrides,
        ):
            modified_graph_ids.add(ginfo.graph_id)
            changed = True

    if changed:
        attach_untouched_memory_op_slots(device_ir, slot_overrides)
        by_id = {g.graph_id: g for g in device_ir.graphs}
        modified_graphs = [
            by_id[gid] for gid in sorted(modified_graph_ids) if gid in by_id
        ]
        finalize_rewritten_graphs(device_ir, modified_graphs)
        log.debug(
            "Applied Triton dot subtiling (subtile=%d) to %d graph(s)",
            requested_subtile,
            len(modified_graphs),
        )
    return changed
