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
   while preserving pre-rewrite memory-op config list slots.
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
from ..device_ir import annotate_memory_op_slots
from ..device_ir import clear_memory_op_slot_annotations
from ..fx_side_effects import is_impure_node
from ._fx_slicing import allocate_private_subtile_rdim
from ._fx_slicing import analyze_slice
from ._fx_slicing import analyze_store
from ._fx_slicing import call_fx_function
from ._fx_slicing import can_slice_elementwise_step
from ._fx_slicing import concrete_int
from ._fx_slicing import consumer_dot_supports_subtile_accum
from ._fx_slicing import copy_node_meta
from ._fx_slicing import dim_hint
from ._fx_slicing import emit_dot
from ._fx_slicing import emit_subtiled_consumer_dot
from ._fx_slicing import finalize_rewritten_graphs
from ._fx_slicing import has_intervening_impure_ops
from ._fx_slicing import is_fresh_non_aliasing_host_tensor
from ._fx_slicing import loads_safe_to_relocate_to
from ._fx_slicing import node_tensor_val
from ._fx_slicing import reachable_graph_infos
from ._fx_slicing import replace_shape_dim
from ._fx_slicing import store_operands_dominate
from ._loop_partition import ForLoopCarrySlotInterface
from ._loop_partition import analyze_for_loop_carry_slot
from ._loop_partition import iter_for_loop_carries
from ._loop_partition import iter_for_loops
from ._loop_partition import split_for_loop_carry_slot
from .search_surface import search_subtile_sizes
from .state import triton_env_state

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping

    from ...runtime.config import Config
    from ..compile_environment import BlockSizeInfo
    from ..device_ir import DeviceIR
    from ..host_function import HostFunction
    from ._fx_slicing import SlicePlan
    from ._fx_slicing import StorePlan
    from ._loop_partition import ForLoopCarry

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
        # Bind only candidates with a searchable width. An explicit config
        # can then select any legal width for the pair.
        if not search_subtile_sizes(full_d, widths):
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


@dataclasses.dataclass(frozen=True)
class ProducerPlan:
    dot: torch.fx.Node
    sliced_input: SlicePlan
    other_input: torch.fx.Node
    accumulator: SlicePlan | None

    @property
    def loads(self) -> tuple[torch.fx.Node, ...]:
        return self.sliced_input.loads + (
            self.accumulator.loads if self.accumulator is not None else ()
        )

    def emit(
        self,
        env: CompileEnvironment,
        start: int,
        stop: int,
        rdim: BlockSizeInfo,
        state: Mapping[torch.fx.Node, torch.fx.Node],
        cache: dict[tuple[torch.fx.Node, int], torch.fx.Node],
        output: torch.Tensor,
    ) -> torch.fx.Node:
        sliced = self.sliced_input.emit(env, start, stop, rdim, {}, cache)
        acc = (
            self.accumulator.emit(env, start, stop, rdim, state, cache)
            if self.accumulator is not None
            else None
        )
        lhs, rhs = (
            (sliced, self.other_input)
            if self.sliced_input.axis == 0
            else (self.other_input, sliced)
        )
        dtype = self.dot.args[3] if len(self.dot.args) > 3 else None
        return emit_dot(self.dot.graph, self.dot, lhs, rhs, acc, dtype, output)


@dataclasses.dataclass(frozen=True)
class ConsumerPlan:
    dot: torch.fx.Node
    state: SlicePlan
    other_input: SlicePlan

    @property
    def loads(self) -> tuple[torch.fx.Node, ...]:
        return self.state.loads + self.other_input.loads

    def emit(
        self,
        env: CompileEnvironment,
        pieces: Iterator[tuple[torch.fx.Node, torch.fx.Node]],
    ) -> torch.fx.Node:
        return emit_subtiled_consumer_dot(
            env, self.dot.graph, self.dot, self.state.axis, pieces
        )


@dataclasses.dataclass(frozen=True)
class DotPairPlan:
    full_d: int
    producer: ProducerPlan
    consumer: ConsumerPlan
    store: StorePlan | None

    @property
    def split_axis(self) -> int:
        return self.producer.sliced_input.axis

    def piece_value(self, env: CompileEnvironment, rdim: BlockSizeInfo) -> torch.Tensor:
        val = node_tensor_val(self.producer.dot)
        assert val is not None
        return replace_shape_dim(env, val, self.split_axis, rdim.var)


def _plan_producer(
    env: CompileEnvironment,
    dot: torch.fx.Node,
    axis: int,
    full_d: int,
    roots: frozenset[torch.fx.Node] = frozenset(),
) -> ProducerPlan | None:
    sliced, other = dot.args[axis], dot.args[1 - axis]
    if not isinstance(sliced, torch.fx.Node) or not isinstance(other, torch.fx.Node):
        return None
    operand = analyze_slice(env, sliced, axis, full_d)
    if operand is None:
        return None
    acc = dot.args[2] if len(dot.args) > 2 else None
    accumulator = None
    if acc is not None:
        if not isinstance(acc, torch.fx.Node):
            return None
        accumulator = analyze_slice(env, acc, axis, full_d, roots)
        if accumulator is None:
            return None
    return ProducerPlan(dot, operand, other, accumulator)


def _trace_state_uses(
    env: CompileEnvironment,
    producer: ProducerPlan,
    full_d: int,
    root: torch.fx.Node,
    roots: frozenset[torch.fx.Node],
    update_nodes: frozenset[torch.fx.Node] = frozenset(),
) -> tuple[DotPairPlan, set[torch.fx.Node]] | None:
    """Trace the state to one consumer and at most one store, excluding carry updates."""
    axis = producer.sliced_input.axis
    consumer = None
    store = None
    visited = set(roots)
    worklist = [root]
    while worklist:
        cur = worklist.pop()
        if root is producer.dot and not cur.users:
            return None
        for user in cur.users:
            if user in update_nodes:
                continue
            if user is producer.dot:
                if (
                    producer.accumulator is None
                    or cur is not producer.accumulator.root
                    or cur is producer.sliced_input.root
                    or cur is producer.other_input
                ):
                    return None
                continue
            if user.op != "call_function":
                return None
            if user.target is matmul_ops.dot:
                if (
                    consumer is not None
                    or not _is_low_precision_2d_dot(user)
                    or not consumer_dot_supports_subtile_accum(user)
                    or user.args[1 - axis] is not cur
                    or user.args[axis] is cur
                    or (len(user.args) > 2 and user.args[2] is cur)
                ):
                    return None
                other = user.args[axis]
                if not isinstance(other, torch.fx.Node):
                    return None
                operand = analyze_slice(env, other, 1 - axis, full_d)
                state = analyze_slice(env, cur, axis, full_d, roots)
                if operand is None or state is None:
                    return None
                consumer = ConsumerPlan(user, state, operand)
            elif user.target is memory_ops.store:
                if store is not None or len(user.args) < 3 or user.args[2] is not cur:
                    return None
                store = analyze_store(env, user, axis, full_d, roots)
                if store is None:
                    return None
            elif can_slice_elementwise_step(env, user, axis, full_d, visited):
                if user not in visited:
                    visited.add(user)
                    worklist.append(user)
            else:
                return None
    if consumer is None:
        return None
    return DotPairPlan(full_d, producer, consumer, store), visited


def _match_direct_dot_pair(
    env: CompileEnvironment,
    func: HostFunction | None,
    device_ir: DeviceIR,
    graph: torch.fx.Graph,
    prod_dot: torch.fx.Node,
    excluded: set[torch.fx.Node],
    requested_subtile: int | None,
) -> DotPairPlan | None:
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
        producer = _plan_producer(env, prod_dot, split_axis, full_d)
        if producer is None:
            continue
        traced = _trace_state_uses(
            env, producer, full_d, prod_dot, frozenset({prod_dot})
        )
        if traced is None:
            continue
        pair, chain_nodes = traced
        consumer_dot = pair.consumer.dot
        if consumer_dot in excluded:
            continue

        store_node = pair.store.node if pair.store is not None else None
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
                    node_pos, store_node, consumer_dot, chain_nodes
                ):
                    continue

        loads = producer.loads + pair.consumer.loads
        if pair.store is not None:
            loads += pair.store.value.loads
        if loads_safe_to_relocate_to(graph, loads, consumer_dot, allowed):
            return pair
    return None


def _direct_pieces(
    env: CompileEnvironment,
    pair: DotPairPlan,
    width: int,
    rdim: BlockSizeInfo,
) -> Iterator[tuple[torch.fx.Node, torch.fx.Node]]:
    output = pair.piece_value(env, rdim)
    consumer = pair.consumer
    graph = consumer.dot.graph
    tensor_override = None
    if pair.store is not None:
        tensor = cast("torch.fx.Node", pair.store.node.args[0])
        if tensor >= consumer.dot:
            tensor_override = call_fx_function(
                graph, _tracing_ops._host_tensor, (tensor.args[0],)
            )
            tensor_override.meta = copy_node_meta(tensor, node_tensor_val(tensor))

    for start in range(0, pair.full_d, width):
        stop = start + width
        cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
        piece = pair.producer.emit(env, start, stop, rdim, {}, cache, output)
        state = {pair.producer.dot: piece}
        intermediate = consumer.state.emit(env, start, stop, rdim, state, cache)
        if pair.store is not None:
            value = pair.store.value.emit(env, start, stop, rdim, state, cache)
            pair.store.emit(start, stop, rdim, value, tensor_override=tensor_override)
        yield consumer.other_input.emit(env, start, stop, rdim, {}, cache), intermediate


def _rewrite_direct_dot_pairs(
    env: CompileEnvironment,
    func: HostFunction | None,
    device_ir: DeviceIR,
    graph: torch.fx.Graph,
    requested_subtile: int,
    rdim: BlockSizeInfo,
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

        consumer = m.consumer.dot
        with graph.inserting_before(consumer):
            acc = m.consumer.emit(env, _direct_pieces(env, m, requested_subtile, rdim))
        consumer.replace_all_uses_with(acc)
        if m.store is not None:
            graph.erase_node(m.store.node)
            erased.add(m.store.node)
        graph.erase_node(consumer)
        erased.update((consumer, prod_dot))
        changed = True

    if changed:
        graph.eliminate_dead_code(is_impure_node=is_impure_node)
    return changed


# ---------------------------------------------------------------------------
# Topology 2: Loop-carried dot pair (Mode A)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _LoopCarryMatch:
    interface: ForLoopCarrySlotInterface
    pair: DotPairPlan
    update: SlicePlan


def _match_loop_carry_slot(
    env: CompileEnvironment,
    carry: ForLoopCarry,
    requested_subtile: int | None = None,
) -> _LoopCarryMatch | None:
    ph_val = node_tensor_val(carry.placeholder)
    if ph_val is None or ph_val.ndim != 2:
        return None

    body_graph = carry.body.graph
    ret_node = carry.update
    for split_axis in (0, 1):
        full_d = _split_extent(env, ph_val, split_axis, requested_subtile)
        if full_d is None:
            continue

        iface = analyze_for_loop_carry_slot(env, carry, split_axis, full_d)
        if iface is None:
            continue
        roots = iface.s_roots
        update = analyze_slice(
            env, ret_node, split_axis, full_d, roots, pointwise_until=matmul_ops.dot
        )
        if update is None:
            continue
        dots = update.substitutions - roots
        if len(dots) != 1:
            continue
        (dot,) = dots
        val = node_tensor_val(dot)
        if (
            not _is_low_precision_2d_dot(dot)
            or val is None
            or val.ndim != 2
            or concrete_int(env, val.size(split_axis)) != full_d
        ):
            continue
        producer = _plan_producer(env, dot, split_axis, full_d, roots)
        if producer is None:
            continue

        # Only the pointwise update and its immediate inputs must be private.
        # Loads behind a transpose still participate in relocation checks.
        update_nodes = update.elementwise_region
        if producer.accumulator is not None:
            update_nodes.update(producer.accumulator.elementwise_region)
        if any(
            operand in update_nodes or operand in roots
            for operand in (producer.sliced_input.root, producer.other_input)
        ):
            continue
        private = update_nodes | {dot}
        if any(
            user not in private and not (node is ret_node and user.op == "output")
            for node in private
            for user in node.users
        ):
            continue

        traced = _trace_state_uses(
            env, producer, full_d, iface.s_var, roots, frozenset(update_nodes)
        )
        if traced is None:
            continue
        pair, _ = traced
        if pair.store is not None and not loads_safe_to_relocate_to(
            body_graph, pair.store.value.loads, pair.store.node, set()
        ):
            continue
        if not loads_safe_to_relocate_to(
            body_graph, pair.consumer.loads, pair.consumer.dot, set()
        ):
            continue
        if not loads_safe_to_relocate_to(
            body_graph, producer.loads + update.loads, ret_node, set()
        ):
            continue
        return _LoopCarryMatch(iface, pair, update)
    return None


def _apply_loop_carry_rewrite(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    m: _LoopCarryMatch,
    width: int,
    rdim: BlockSizeInfo,
) -> None:
    carry = m.interface.carry
    body_graph = carry.body.graph
    ph = carry.placeholder
    ret_node = carry.update
    s_var = m.interface.s_var
    pair = m.pair
    consumer = pair.consumer
    output = pair.piece_value(env, rdim)

    def _rewrite_body(
        sliced_phs: list[torch.fx.Node], sliced_svars: list[torch.fx.Node]
    ) -> list[torch.fx.Node]:
        def pieces() -> Iterator[tuple[int, int, dict[torch.fx.Node, torch.fx.Node]]]:
            for i, start in enumerate(range(0, pair.full_d, width)):
                yield start, start + width, {s_var: sliced_svars[i], ph: sliced_phs[i]}

        if pair.store is not None:
            with body_graph.inserting_before(pair.store.node):
                pair.store.emit_pieces(env, rdim, pieces())

        def consumer_pieces() -> Iterator[tuple[torch.fx.Node, torch.fx.Node]]:
            for start, stop, state in pieces():
                cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                other = consumer.other_input.emit(env, start, stop, rdim, {}, cache)
                yield other, consumer.state.emit(env, start, stop, rdim, state, cache)

        with body_graph.inserting_before(consumer.dot):
            acc = consumer.emit(env, consumer_pieces())
        sliced_rets: list[torch.fx.Node] = []
        with body_graph.inserting_before(ret_node):
            for start, stop, state in pieces():
                cache: dict[tuple[torch.fx.Node, int], torch.fx.Node] = {}
                state[pair.producer.dot] = pair.producer.emit(
                    env, start, stop, rdim, state, cache, output
                )
                sliced_rets.append(m.update.emit(env, start, stop, rdim, state, cache))

        if pair.store is not None:
            body_graph.erase_node(pair.store.node)
        # Producer tiles can also reference the original consumer directly.
        consumer.dot.replace_all_uses_with(acc)
        body_graph.erase_node(consumer.dot)
        return sliced_rets

    split_for_loop_carry_slot(
        env,
        device_ir,
        m.interface,
        width,
        rdim,
        _rewrite_body,
    )


def _rewrite_loop_carried_dot_pairs(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    requested_subtile: int,
    rdim: BlockSizeInfo,
    modified_graphs: set[int],
) -> bool:
    changed = False
    for parent_info in reachable_graph_infos(device_ir):
        for loop_node, body_info in list(iter_for_loops(device_ir, parent_info.graph)):
            # Each split shifts both the input and output positions of later carries.
            while True:
                for carry in iter_for_loop_carries(loop_node, body_info):
                    candidate = _match_loop_carry_slot(env, carry, requested_subtile)
                    if candidate is None:
                        continue
                    _apply_loop_carry_rewrite(
                        env, device_ir, candidate, requested_subtile, rdim
                    )
                    modified_graphs.add(parent_info.graph_id)
                    modified_graphs.add(body_info.graph_id)
                    changed = True
                    break
                else:
                    break

    return changed


# ---------------------------------------------------------------------------
# Public Entry Points: Bind-Time Analysis & Per-Config Codegen Rewrite
# ---------------------------------------------------------------------------


def analyze_dot_pairs(
    func: HostFunction | None, device_ir: DeviceIR
) -> tuple[int, ...] | None:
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

    search_sizes: set[int] = set()
    claimed_dots: set[torch.fx.Node] = set()
    reserved_rdim_ids: set[int] = set()
    state = triton_env_state(env)
    reachable = reachable_graph_infos(device_ir)

    def _register_candidate(
        pair: DotPairPlan, carry: ForLoopCarry | None = None
    ) -> None:
        claimed_dots.update((pair.producer.dot, pair.consumer.dot))
        full_d = pair.full_d
        split_axis = pair.split_axis
        widths = legal_subtile_sizes(full_d)
        search_sizes.update(search_subtile_sizes(full_d, widths))
        for node, axis in (
            (carry.placeholder if carry is not None else pair.producer.dot, split_axis),
            (pair.producer.sliced_input.root, split_axis),
            (pair.consumer.other_input.root, 1 - split_axis),
        ):
            val = node_tensor_val(node)
            assert val is not None
            _collect_dim_rdim_id(env, val.size(axis), reserved_rdim_ids)
        for width in widths:
            rdim = state.dot_subtile_rdims.get(width)
            if rdim is None:
                rdim = allocate_private_subtile_rdim(env, width)
                state.dot_subtile_rdims[width] = rdim
            reserved_rdim_ids.add(rdim.block_id)
        state.dot_pair_facts.append(DotPairFact(full_d, split_axis, carry is not None))

    # 1. Scan loop-carried dot pairs first (same precedence as apply).
    for parent_info in reachable:
        for loop_node, body_info in iter_for_loops(device_ir, parent_info.graph):
            for carry in iter_for_loop_carries(loop_node, body_info):
                m = _match_loop_carry_slot(env, carry)
                if m is not None:
                    _register_candidate(m.pair, carry)

    # 2. Scan direct dot pairs among the remaining unclaimed dots.
    for ginfo in reachable:
        graph = ginfo.graph
        for node in graph.nodes:
            if node.op != "call_function" or node.target is not matmul_ops.dot:
                continue
            m_dir = _match_direct_dot_pair(
                env, func, device_ir, graph, node, claimed_dots, None
            )
            if m_dir is not None:
                _register_candidate(m_dir)

    if not search_sizes:
        return None
    state.dot_subtile_reserved_rdim_ids.update(reserved_rdim_ids)
    log.debug("Found Triton dot pair candidates: %s", state.dot_pair_facts)
    return tuple(sorted(search_sizes))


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

    annotated = annotate_memory_op_slots(device_ir)
    modified_graph_ids: set[int] = set()

    changed = _rewrite_loop_carried_dot_pairs(
        env,
        device_ir,
        requested_subtile,
        rdim,
        modified_graph_ids,
    )
    for ginfo in reachable_graph_infos(device_ir):
        if _rewrite_direct_dot_pairs(
            env,
            func,
            device_ir,
            ginfo.graph,
            requested_subtile,
            rdim,
        ):
            modified_graph_ids.add(ginfo.graph_id)
            changed = True

    if changed:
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
    else:
        clear_memory_op_slot_annotations(annotated)
    return changed
