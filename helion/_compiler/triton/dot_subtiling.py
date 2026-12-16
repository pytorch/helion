"""Dot subtiling for dependent ``hl.dot`` pairs with large 2D intermediates.

When a producer ``hl.dot`` produces a large 2D tile ``S`` (shared dimension
``D >= 128``) that feeds a consumer ``hl.dot`` directly or across a
``_for_loop`` carry, keeping the full intermediate tile live across accumulator
to operand layout conversion consumes substantial register and shared-memory
footprint.

Built on Triton's static slicing and carry-splitting primitives, this pass
runs in two phases across all Triton targets without mutating bind-time
``DeviceIR`` graphs:

1. **Bind-time read-only analysis** (:func:`analyze_dot_pairs`):
   Discovers eligible direct and loop-carried dot pairs, pre-allocates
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
from ..fx_side_effects import is_impure_node
from ._fx_slicing import ELEMENTWISE_SLICE_TARGETS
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
from ._fx_slicing import dim_hint_and_block_id
from ._fx_slicing import emit_dot
from ._fx_slicing import emit_sliced_store
from ._fx_slicing import emit_subtiled_consumer_dot
from ._fx_slicing import finalize_rewritten_graphs
from ._fx_slicing import has_intervening_impure_ops
from ._fx_slicing import is_broadcast_invariant_along
from ._fx_slicing import is_fresh_non_aliasing_host_tensor
from ._fx_slicing import loads_safe_to_relocate_to
from ._fx_slicing import node_tensor_val
from ._fx_slicing import reachable_graph_infos
from ._fx_slicing import replace_shape_dim
from ._fx_slicing import snapshot_memory_op_slots
from ._fx_slicing import store_operands_dominate
from ._loop_partition import ForLoopCarrySlotInterface
from ._loop_partition import analyze_for_loop_carry_slot
from ._loop_partition import iter_for_loop_carry_slots
from ._loop_partition import split_for_loop_carry_slot
from .state import triton_env_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..compile_environment import BlockSizeInfo
    from ..device_function import MemoryOpSlotOverride
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo
    from ..host_function import HostFunction

log: logging.Logger = logging.getLogger(__name__)

# Minimum concrete shared dimension D to trigger dot subtiling.
_MIN_SPLIT_EXTENT = 128
# Minimum orthogonal dimension size / hint so tiny tiles are left alone.
_MIN_ORTHOGONAL_DIM = 64
# Maximum number of unrolled subtile slices for standard candidate widths.
_MAX_SUBTILE_PIECES = 8
# Maximum number of unrolled subtile slices allowed for explicit user configs.
_MAX_EXPLICIT_SUBTILE_PIECES = 16
# Minimum standard vs explicit power-of-two subtile width.
_MIN_DEFAULT_SUBTILE_WIDTH = 32
_MIN_EXPLICIT_SUBTILE_WIDTH = 16


@dataclasses.dataclass(frozen=True)
class DotPairFact:
    """Bind-time summary of one eligible producer-consumer dot pair."""

    split_extent: int
    subtile_size: int
    valid_subtile_sizes: tuple[int, ...]
    split_axis: int
    is_loop_carried: bool
    other_dim_block_id: int | None
    other_dim_hint: int
    producer_fact_index: int | None = None
    consumer_fact_index: int | None = None


def valid_subtile_sizes(full_d: int) -> tuple[int, ...]:
    """Return power-of-two subtile widths dividing ``full_d`` in 2..8 pieces."""
    if full_d < _MIN_SPLIT_EXTENT:
        return ()
    widths: list[int] = []
    w = _MIN_DEFAULT_SUBTILE_WIDTH
    while w < full_d:
        if full_d % w == 0 and 2 <= (full_d // w) <= _MAX_SUBTILE_PIECES:
            widths.append(w)
        w <<= 1
    return tuple(widths)


def is_allocatable_subtile_size(full_d: int, width: int) -> bool:
    """Return True if explicit ``width`` is a valid subtile split of ``full_d``."""
    return (
        full_d >= _MIN_SPLIT_EXTENT
        and width >= _MIN_EXPLICIT_SUBTILE_WIDTH
        and (width & (width - 1)) == 0
        and full_d % width == 0
        and 2 <= (full_d // width) <= _MAX_EXPLICIT_SUBTILE_PIECES
    )


def _all_allocatable_subtile_sizes(full_d: int) -> tuple[int, ...]:
    if full_d < _MIN_SPLIT_EXTENT:
        return ()
    widths: list[int] = []
    w = _MIN_EXPLICIT_SUBTILE_WIDTH
    while w < full_d:
        if is_allocatable_subtile_size(full_d, w):
            widths.append(w)
        w <<= 1
    return tuple(widths)


def _resolve_subtile_size(
    full_d: int,
    requested_subtile: int | None,
    available_rdims: Mapping[int, BlockSizeInfo] | None = None,
) -> int | None:
    if requested_subtile is None:
        valid = valid_subtile_sizes(full_d)
        return valid[0] if valid else None
    if not is_allocatable_subtile_size(full_d, requested_subtile):
        return None
    if available_rdims is not None and requested_subtile not in available_rdims:
        return None
    return requested_subtile


def _matmul_fact_index(env: CompileEnvironment, dot_node: torch.fx.Node) -> int | None:
    fact_id = dot_node.meta.get(matmul_ops.MATMUL_FACT_ID_META)
    if isinstance(fact_id, int) and 0 <= fact_id < len(env.config_spec.matmul_facts):
        return fact_id
    return None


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
    subtile_d: int
    other_hint: int
    other_bid: int | None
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
    available_rdims: Mapping[int, BlockSizeInfo] | None = None,
) -> _DirectDotPairMatch | None:
    if prod_dot in excluded or prod_dot.graph is not graph:
        return None
    if not _is_low_precision_2d_dot(prod_dot):
        return None
    prod_val = node_tensor_val(prod_dot)
    if prod_val is None or prod_val.ndim != 2:
        return None

    for split_axis in (0, 1):
        full_d = concrete_int(env, prod_val.size(split_axis))
        if full_d is None:
            continue
        subtile_d = _resolve_subtile_size(full_d, requested_subtile, available_rdims)
        if subtile_d is None:
            continue
        other_hint, other_bid = dim_hint_and_block_id(
            env, prod_val.size(1 - split_axis)
        )
        if other_hint is None or other_hint < _MIN_ORTHOGONAL_DIM:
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
                    func, device_ir, h_base.args[0], store_node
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
            subtile_d=subtile_d,
            other_hint=other_hint,
            other_bid=other_bid,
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
    available_rdims: Mapping[int, BlockSizeInfo],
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
            available_rdims,
        )
        if m is None:
            continue

        rdim = available_rdims[m.subtile_d]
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
                for start in range(0, match.full_d, match.subtile_d):
                    stop = start + match.subtile_d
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
# Topology 2: Loop-carried dot pair (Mode A)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _LoopCarryMatch:
    interface: ForLoopCarrySlotInterface
    split_axis: int
    full_d: int
    subtile_d: int
    other_hint: int
    other_bid: int | None
    consumer_dot: torch.fx.Node
    consumer_s_op: torch.fx.Node
    consumer_other_op: torch.fx.Node
    producer_dot: torch.fx.Node
    producer_sliced_op: torch.fx.Node
    producer_other_op: torch.fx.Node
    producer_acc: torch.fx.Node | None
    store_node: torch.fx.Node | None
    store_slice_info: tuple[int, int] | None


def _find_unique_producer_dot_in_update(
    env: CompileEnvironment,
    ret_node: torch.fx.Node,
    s_roots: frozenset[torch.fx.Node],
    split_axis: int,
    full_d: int,
) -> torch.fx.Node | None:
    """Walk backward from ``ret_node`` through pure sliceable elementwise ops
    and return the unique ``ProducerDot`` producing the updated carry state.
    """
    found_dot: torch.fx.Node | None = None
    visited: set[torch.fx.Node] = set()

    def walk(node: torch.fx.Node) -> bool:
        nonlocal found_dot
        if node in s_roots or node in visited:
            return True
        visited.add(node)
        if node.op != "call_function":
            return False
        if node.target is matmul_ops.dot:
            if found_dot is not None and found_dot is not node:
                return False
            found_dot = node
            return True
        if node.target in ELEMENTWISE_SLICE_TARGETS:
            val = node_tensor_val(node)
            if (
                val is None
                or val.ndim != 2
                or concrete_int(env, val.size(split_axis)) != full_d
            ):
                return False
            if any(
                isinstance(v, torch.fx.Node)
                and (
                    v in s_roots or not is_broadcast_invariant_along(env, v, split_axis)
                )
                for v in node.kwargs.values()
            ):
                return False
            for arg in node.args:
                if arg in s_roots:
                    continue
                if is_broadcast_invariant_along(env, arg, split_axis):
                    continue
                if not isinstance(arg, torch.fx.Node) or not walk(arg):
                    return False
            return True
        return False

    if not walk(ret_node) or found_dot is None:
        return None
    return found_dot


def _match_loop_carry_slot(
    env: CompileEnvironment,
    parent_graph: torch.fx.Graph,
    loop_node: torch.fx.Node,
    body_info: ForLoopGraphInfo,
    arg_idx: int,
    slot_idx: int,
    init_node: torch.fx.Node,
    ph: torch.fx.Node,
    ret_node: torch.fx.Node,
    requested_subtile: int | None = None,
    available_rdims: Mapping[int, BlockSizeInfo] | None = None,
) -> _LoopCarryMatch | None:
    ph_val = node_tensor_val(ph)
    if ph_val is None or ph_val.ndim != 2:
        return None

    body_graph = body_info.graph
    for split_axis in (0, 1):
        full_d = concrete_int(env, ph_val.size(split_axis))
        if full_d is None:
            continue
        subtile_d = _resolve_subtile_size(full_d, requested_subtile, available_rdims)
        if subtile_d is None:
            continue
        other_hint, other_bid = dim_hint_and_block_id(env, ph_val.size(1 - split_axis))
        if other_hint is None or other_hint < _MIN_ORTHOGONAL_DIM:
            continue

        iface = analyze_for_loop_carry_slot(
            env,
            parent_graph,
            loop_node,
            body_info,
            slot_idx,
            init_node,
            ph,
            ret_node,
            split_axis,
            full_d,
            arg_idx=arg_idx,
        )
        if iface is None:
            continue
        s_var = iface.s_var
        s_roots = iface.s_roots

        prod_dot = _find_unique_producer_dot_in_update(
            env, ret_node, s_roots, split_axis, full_d
        )
        if prod_dot is None or not _is_low_precision_2d_dot(prod_dot):
            continue
        prod_val = node_tensor_val(prod_dot)
        if (
            prod_val is None
            or prod_val.ndim != 2
            or concrete_int(env, prod_val.size(split_axis)) != full_d
        ):
            continue

        # Collect nodes belonging to the carry-update expression (ret_node &
        # prod_dot.acc) so they are separated from consumer uses of s_var.
        update_nodes: set[torch.fx.Node] = set()
        prod_acc = (
            cast("torch.fx.Node | None", prod_dot.args[2])
            if len(prod_dot.args) > 2
            else None
        )
        if prod_acc is not None:
            if not can_slice_node(env, prod_acc, split_axis, full_d, s_roots):
                continue
            stack = [prod_acc]
            while stack:
                cur = stack.pop()
                if cur in update_nodes or cur in s_roots:
                    continue
                update_nodes.add(cur)
                if (
                    cur.op == "call_function"
                    and cur.target in ELEMENTWISE_SLICE_TARGETS
                ):
                    for a in cur.args:
                        if isinstance(a, torch.fx.Node) and (
                            a in s_roots
                            or not is_broadcast_invariant_along(env, a, split_axis)
                        ):
                            stack.append(a)
        if ret_node is not prod_dot:
            stack = [ret_node]
            while stack:
                cur = stack.pop()
                if cur in update_nodes or cur is prod_dot or cur in s_roots:
                    continue
                update_nodes.add(cur)
                for a in cur.args:
                    if isinstance(a, torch.fx.Node) and (
                        a in s_roots
                        or not is_broadcast_invariant_along(env, a, split_axis)
                    ):
                        stack.append(a)

        # Trace non-update transitive uses of s_var: must terminate exclusively
        # in one ConsumerDot and at most one sliceable Store(H).
        expected_arg_idx = 1 if split_axis == 0 else 0
        consumer_dot: torch.fx.Node | None = None
        consumer_s_op: torch.fx.Node | None = None
        store_node: torch.fx.Node | None = None
        store_slice_info: tuple[int, int] | None = None
        visited: set[torch.fx.Node] = set(s_roots)
        worklist: list[torch.fx.Node] = [s_var]
        trace_ok = True

        while worklist and trace_ok:
            cur = worklist.pop()
            for user in cur.users:
                if user in update_nodes:
                    continue
                if user is prod_dot:
                    if (
                        cur is prod_acc
                        and cur is not prod_dot.args[0]
                        and cur is not prod_dot.args[1]
                    ):
                        continue
                    trace_ok = False
                    break
                if user.op != "call_function":
                    trace_ok = False
                    break
                if user.target is matmul_ops.dot:
                    if (
                        len(user.args) < 2
                        or user.args[expected_arg_idx] is not cur
                        or user.args[1 - expected_arg_idx] is cur
                        or (len(user.args) > 2 and user.args[2] is cur)
                        or consumer_dot is not None
                    ):
                        trace_ok = False
                        break
                    consumer_dot = user
                    consumer_s_op = cur
                elif user.target is memory_ops.store:
                    if (
                        len(user.args) < 3
                        or user.args[2] is not cur
                        or store_node is not None
                    ):
                        trace_ok = False
                        break
                    sinfo = can_slice_store(env, user, split_axis, full_d)
                    if sinfo is None:
                        trace_ok = False
                        break
                    store_node = user
                    store_slice_info = sinfo
                elif can_slice_elementwise_step(env, user, split_axis, full_d, visited):
                    if user not in visited:
                        visited.add(user)
                        worklist.append(user)
                else:
                    trace_ok = False
                    break

        if (
            not trace_ok
            or consumer_dot is None
            or consumer_s_op is None
            or not _is_low_precision_2d_dot(consumer_dot)
            or not consumer_dot_supports_subtile_accum(consumer_dot)
        ):
            continue

        # Verify ProducerDot and update_nodes have no external side-uses.
        allowed_update_users = update_nodes | {prod_dot}
        if any(
            u not in allowed_update_users
            and not (prod_dot is ret_node and u.op == "output")
            for u in prod_dot.users
        ):
            continue
        if any(
            u not in allowed_update_users
            and not (unode is ret_node and u.op == "output")
            for unode in update_nodes
            for u in unode.users
        ):
            continue

        prod_sliced_op = prod_dot.args[0 if split_axis == 0 else 1]
        prod_other_op = prod_dot.args[1 if split_axis == 0 else 0]
        cons_other_op = consumer_dot.args[0 if split_axis == 0 else 1]
        if not (
            isinstance(prod_sliced_op, torch.fx.Node)
            and isinstance(prod_other_op, torch.fx.Node)
            and isinstance(cons_other_op, torch.fx.Node)
        ):
            continue
        if (
            prod_sliced_op in update_nodes
            or prod_sliced_op in s_roots
            or prod_other_op in update_nodes
            or prod_other_op in s_roots
        ):
            continue
        if not can_slice_node(env, prod_sliced_op, split_axis, full_d, set()):
            continue
        if not can_slice_node(env, cons_other_op, 1 - split_axis, full_d, set()):
            continue

        # Verify relocated loads in body_graph do not cross impure ops.
        if store_node is not None:
            store_val_loads = collect_cloned_loads(
                env, cast("torch.fx.Node", store_node.args[2]), split_axis, s_roots
            )
            if not loads_safe_to_relocate_to(
                body_graph, store_val_loads, store_node, set()
            ):
                continue
        cons_loads = [
            *collect_cloned_loads(env, cons_other_op, 1 - split_axis, set()),
            *collect_cloned_loads(env, consumer_s_op, split_axis, s_roots),
        ]
        if not loads_safe_to_relocate_to(body_graph, cons_loads, consumer_dot, set()):
            continue
        prod_loads = [
            *collect_cloned_loads(env, prod_sliced_op, split_axis, set()),
            *(
                collect_cloned_loads(env, prod_acc, split_axis, s_roots)
                if prod_acc is not None
                else []
            ),
            *(
                collect_cloned_loads(env, ret_node, split_axis, s_roots | {prod_dot})
                if ret_node is not prod_dot
                else []
            ),
        ]
        if not loads_safe_to_relocate_to(body_graph, prod_loads, ret_node, set()):
            continue

        return _LoopCarryMatch(
            interface=iface,
            split_axis=split_axis,
            full_d=full_d,
            subtile_d=subtile_d,
            other_hint=other_hint,
            other_bid=other_bid,
            consumer_dot=consumer_dot,
            consumer_s_op=consumer_s_op,
            consumer_other_op=cons_other_op,
            producer_dot=prod_dot,
            producer_sliced_op=prod_sliced_op,
            producer_other_op=prod_other_op,
            producer_acc=prod_acc,
            store_node=store_node,
            store_slice_info=store_slice_info,
        )

    return None


def _apply_loop_carry_rewrite(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    parent_graph: torch.fx.Graph,
    loop_node: torch.fx.Node,
    body_info: ForLoopGraphInfo,
    slot_idx: int,
    init_node: torch.fx.Node,
    ph: torch.fx.Node,
    ret_node: torch.fx.Node,
    m: _LoopCarryMatch,
    rdim: BlockSizeInfo,
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]],
) -> None:
    body_graph = body_info.graph
    s_var = m.interface.s_var

    def _rewrite_body(
        sliced_phs: list[torch.fx.Node], sliced_svars: list[torch.fx.Node]
    ) -> list[torch.fx.Node]:
        if m.store_node is not None:
            assert m.store_slice_info is not None
            s_pos, s_base = m.store_slice_info
            store_val_node = cast("torch.fx.Node", m.store_node.args[2])
            with body_graph.inserting_before(m.store_node):
                for piece_idx, start in enumerate(range(0, m.full_d, m.subtile_d)):
                    stop = start + m.subtile_d
                    s_map = {s_var: sliced_svars[piece_idx], ph: sliced_phs[piece_idx]}
                    psi_j = clone_sliced_node(
                        env,
                        body_graph,
                        store_val_node,
                        m.split_axis,
                        m.full_d,
                        start,
                        stop,
                        rdim,
                        s_map,
                        {},
                        slot_overrides,
                    )
                    emit_sliced_store(
                        body_graph,
                        m.store_node,
                        s_pos,
                        s_base,
                        start,
                        stop,
                        psi_j,
                        rdim,
                        slot_overrides=slot_overrides,
                    )

        with body_graph.inserting_before(m.consumer_dot):

            def _iter_consumer_subtiles() -> Iterator[
                tuple[torch.fx.Node, torch.fx.Node]
            ]:
                for piece_idx, start in enumerate(range(0, m.full_d, m.subtile_d)):
                    stop = start + m.subtile_d
                    cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                    op_c_j = clone_sliced_node(
                        env,
                        body_graph,
                        m.consumer_other_op,
                        1 - m.split_axis,
                        m.full_d,
                        start,
                        stop,
                        rdim,
                        {},
                        cache,
                        slot_overrides,
                    )
                    s_map = {s_var: sliced_svars[piece_idx], ph: sliced_phs[piece_idx]}
                    phi_j = clone_sliced_node(
                        env,
                        body_graph,
                        m.consumer_s_op,
                        m.split_axis,
                        m.full_d,
                        start,
                        stop,
                        rdim,
                        s_map,
                        cache,
                        slot_overrides,
                    )
                    yield op_c_j, phi_j

            acc = emit_subtiled_consumer_dot(
                env,
                body_graph,
                m.consumer_dot,
                m.split_axis,
                _iter_consumer_subtiles(),
            )
        prod_out_dtype = (
            m.producer_dot.args[3] if len(m.producer_dot.args) > 3 else None
        )
        prod_val = node_tensor_val(m.producer_dot)
        assert prod_val is not None
        sub_prod_val = replace_shape_dim(env, prod_val, m.split_axis, rdim.var)

        sliced_rets: list[torch.fx.Node] = []
        with body_graph.inserting_before(ret_node):
            for piece_idx, start in enumerate(range(0, m.full_d, m.subtile_d)):
                stop = start + m.subtile_d
                s_map = {s_var: sliced_svars[piece_idx], ph: sliced_phs[piece_idx]}
                cache_p: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                op_p_j = clone_sliced_node(
                    env,
                    body_graph,
                    m.producer_sliced_op,
                    m.split_axis,
                    m.full_d,
                    start,
                    stop,
                    rdim,
                    {},
                    cache_p,
                    slot_overrides,
                )
                acc_p_j = (
                    clone_sliced_node(
                        env,
                        body_graph,
                        m.producer_acc,
                        m.split_axis,
                        m.full_d,
                        start,
                        stop,
                        rdim,
                        s_map,
                        cache_p,
                        slot_overrides,
                    )
                    if m.producer_acc is not None
                    else None
                )
                lhs_p_j, rhs_p_j = (
                    (op_p_j, m.producer_other_op)
                    if m.split_axis == 0
                    else (m.producer_other_op, op_p_j)
                )
                prod_j = emit_dot(
                    body_graph,
                    m.producer_dot,
                    lhs_p_j,
                    rhs_p_j,
                    acc_p_j,
                    prod_out_dtype,
                    sub_prod_val,
                )
                ret_j = (
                    prod_j
                    if ret_node is m.producer_dot
                    else clone_sliced_node(
                        env,
                        body_graph,
                        ret_node,
                        m.split_axis,
                        m.full_d,
                        start,
                        stop,
                        rdim,
                        {**s_map, m.producer_dot: prod_j},
                        cache_p,
                        slot_overrides,
                    )
                )
                sliced_rets.append(ret_j)

        if m.store_node is not None:
            body_graph.erase_node(m.store_node)
        # The new producer tiles may also use the original consumer directly.
        m.consumer_dot.replace_all_uses_with(acc)
        body_graph.erase_node(m.consumer_dot)
        return sliced_rets

    split_for_loop_carry_slot(
        env,
        device_ir,
        parent_graph,
        loop_node,
        body_info,
        slot_idx,
        init_node,
        ph,
        m.interface,
        m.subtile_d,
        rdim,
        _rewrite_body,
        slot_overrides,
    )


def _rewrite_loop_carried_dot_pairs(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    requested_subtile: int,
    available_rdims: Mapping[int, BlockSizeInfo],
    slot_overrides: Mapping[torch.fx.Node, tuple[MemoryOpSlotOverride, ...]],
    modified_graphs: set[int],
) -> bool:
    from ..device_ir import ForLoopGraphInfo

    changed = False
    for parent_info in reachable_graph_infos(device_ir):
        parent_graph = parent_info.graph
        loop_nodes = [
            n
            for n in parent_graph.nodes
            if n.op == "call_function" and _tracing_ops.is_for_loop_target(n.target)
        ]
        for loop_node in loop_nodes:
            body_id = cast("int", loop_node.args[0])
            body_info = device_ir.graphs[body_id]
            if not isinstance(body_info, ForLoopGraphInfo):
                continue

            while True:
                rewrote_slot = False
                for (
                    arg_idx,
                    slot_idx,
                    init_node,
                    ph,
                    ret_node,
                ) in iter_for_loop_carry_slots(loop_node, body_info):
                    candidate = _match_loop_carry_slot(
                        env,
                        parent_graph,
                        loop_node,
                        body_info,
                        arg_idx,
                        slot_idx,
                        init_node,
                        ph,
                        ret_node,
                        requested_subtile,
                        available_rdims,
                    )
                    if candidate is None:
                        continue
                    _apply_loop_carry_rewrite(
                        env,
                        device_ir,
                        parent_graph,
                        loop_node,
                        body_info,
                        slot_idx,
                        init_node,
                        ph,
                        ret_node,
                        candidate,
                        available_rdims[candidate.subtile_d],
                        slot_overrides,
                    )
                    modified_graphs.add(parent_info.graph_id)
                    modified_graphs.add(body_info.graph_id)
                    changed = True
                    rewrote_slot = True
                    break
                if not rewrote_slot:
                    break

    return changed


# ---------------------------------------------------------------------------
# Public Entry Points: Bind-Time Analysis & Per-Config Codegen Rewrite
# ---------------------------------------------------------------------------


def analyze_dot_pairs(
    func: HostFunction | None, device_ir: DeviceIR
) -> list[DotPairFact]:
    """Read-only bind-time discovery of eligible dot pairs on Triton.

    Pre-allocates private non-rollable subtile reduction dimensions and records
    ``DotPairFact`` metadata without mutating ``device_ir.graphs``.
    """
    from ..device_ir import ForLoopGraphInfo

    env = CompileEnvironment.current()
    if env.backend_name != "triton":
        return []
    # Cross-loop synchronization refers to the original accesses. A set of
    # sliced loads/stores cannot reuse their polling and publication sites.
    dependencies = device_ir.tile_dependency_graph
    if dependencies is not None and dependencies.edges:
        return []

    facts: list[DotPairFact] = []
    claimed_dots: set[torch.fx.Node] = set()
    reserved_rdim_ids: set[int] = set()
    state = triton_env_state(env)
    reachable = reachable_graph_infos(device_ir)

    def _register_candidate(
        full_d: int,
        subtile_d: int,
        split_axis: int,
        is_loop_carried: bool,
        other_bid: int | None,
        other_hint: int,
        prod_dot: torch.fx.Node,
        consumer_dot: torch.fx.Node,
        orig_dims: Sequence[object],
    ) -> None:
        v_sizes = valid_subtile_sizes(full_d)
        if not v_sizes:
            return
        for dim in orig_dims:
            _collect_dim_rdim_id(env, dim, reserved_rdim_ids)
        for width in _all_allocatable_subtile_sizes(full_d):
            rdim = state.dot_subtile_rdims.get(width)
            if rdim is None:
                rdim = allocate_private_subtile_rdim(env, width)
                state.dot_subtile_rdims[width] = rdim
            reserved_rdim_ids.add(rdim.block_id)
        prod_idx = _matmul_fact_index(env, prod_dot)
        cons_idx = _matmul_fact_index(env, consumer_dot)
        facts.append(
            DotPairFact(
                split_extent=full_d,
                subtile_size=subtile_d,
                valid_subtile_sizes=v_sizes,
                split_axis=split_axis,
                is_loop_carried=is_loop_carried,
                other_dim_block_id=other_bid,
                other_dim_hint=other_hint,
                producer_fact_index=prod_idx,
                consumer_fact_index=cons_idx,
            )
        )

    # 1. Scan loop-carried dot pairs first (same precedence as apply).
    for parent_info in reachable:
        parent_graph = parent_info.graph
        for loop_node in parent_graph.nodes:
            if loop_node.op != "call_function" or not _tracing_ops.is_for_loop_target(
                loop_node.target
            ):
                continue
            body_id = cast("int", loop_node.args[0])
            body_info = device_ir.graphs[body_id]
            if not isinstance(body_info, ForLoopGraphInfo):
                continue
            for (
                arg_idx,
                slot_idx,
                init_node,
                ph,
                ret_node,
            ) in iter_for_loop_carry_slots(loop_node, body_info):
                m = _match_loop_carry_slot(
                    env,
                    parent_graph,
                    loop_node,
                    body_info,
                    arg_idx,
                    slot_idx,
                    init_node,
                    ph,
                    ret_node,
                )
                if m is None:
                    continue
                claimed_dots.add(m.producer_dot)
                claimed_dots.add(m.consumer_dot)
                ph_val = node_tensor_val(ph)
                assert ph_val is not None
                orig_dims: list[object] = [ph_val.size(m.split_axis)]
                if (psv := node_tensor_val(m.producer_sliced_op)) is not None:
                    orig_dims.append(psv.size(m.split_axis))
                if (cov := node_tensor_val(m.consumer_other_op)) is not None:
                    orig_dims.append(cov.size(1 - m.split_axis))
                _register_candidate(
                    full_d=m.full_d,
                    subtile_d=m.subtile_d,
                    split_axis=m.split_axis,
                    is_loop_carried=True,
                    other_bid=m.other_bid,
                    other_hint=m.other_hint,
                    prod_dot=m.producer_dot,
                    consumer_dot=m.consumer_dot,
                    orig_dims=orig_dims,
                )

    # 2. Scan direct dot pairs among the remaining unclaimed dots.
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
                subtile_d=m_dir.subtile_d,
                split_axis=m_dir.split_axis,
                is_loop_carried=False,
                other_bid=m_dir.other_bid,
                other_hint=m_dir.other_hint,
                prod_dot=m_dir.prod_dot,
                consumer_dot=m_dir.consumer_dot,
                orig_dims=orig_dims_dir,
            )

    if facts:
        state.dot_pair_facts.extend(facts)
        state.dot_subtile_reserved_rdim_ids.update(reserved_rdim_ids)
        log.debug("Found %d Triton dot pair candidate(s): %s", len(facts), facts)
    return facts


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
    available_rdims = state.dot_subtile_rdims
    if not state.dot_pair_facts or requested_subtile not in available_rdims:
        return False

    slot_overrides = snapshot_memory_op_slots(device_ir)
    modified_graph_ids: set[int] = set()

    changed = _rewrite_loop_carried_dot_pairs(
        env,
        device_ir,
        requested_subtile,
        available_rdims,
        slot_overrides,
        modified_graph_ids,
    )
    for ginfo in reachable_graph_infos(device_ir):
        if _rewrite_direct_dot_pairs(
            env,
            func,
            device_ir,
            ginfo.graph,
            requested_subtile,
            available_rdims,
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
