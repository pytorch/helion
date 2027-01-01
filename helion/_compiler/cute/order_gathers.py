"""A gather runs ahead of the stores that change what its operand has loaded.

CuTe lowers ``torch.gather`` to code that reads the tile from memory again
(``aten_lowering.codegen_gather_cute``). In

    saved = x[row, :]
    x[row, :] = 0.0
    out[row, :] = torch.gather(saved, 1, index[row, :])

the gather read the zeros. Its result depends on nothing but its operands, so it can
run ahead of the store, and so can the load of ``index``, which the store does not
write:

    saved = x[row, :]
    columns = index[row, :]
    tmp = torch.gather(saved, 1, columns)
    x[row, :] = 0.0
    out[row, :] = tmp

``torch.gather(saved, 1, x[row, :])`` behind that store has no such place: it needs the
row from before the store and an index from behind it. Keep the gather
where it is and save that row at the load (``codegen_gather_cute``).
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch

from ...language._tracing_ops import _if
from ...language._tracing_ops import _phi
from ...language.atomic_ops import ATOMIC_OPS
from ...language.memory_ops import load
from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from ..device_ir import IfGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..fx_side_effects import is_impure_node
from ._ast_pass_utils import HELION_BARRIER_CONTROL_ATTR
from .fold_noop_stores import _is_read_only
from .indexing import CUTE_GATHER_INDEX_BARRIER
from .view_ops import _may_write_loaded_tensor
from .view_ops import launch_storage_proof
from .view_ops import nodes_run_by

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState


def order_gathers(cg: GenerateAST, gathers: Sequence[torch.fx.Node]) -> None:
    """Move a gather on the codegen copy only. An unchecked launcher can
    receive the stored tensor as the index, even for a disjoint binding.
    The load of that index must then stay after the store. Config
    slots follow the projected graphs before any such scheduling.
    """
    from ..loop_dependency_checker import mark_intra_loop_raw_barriers
    from .cute_reshape import _resolve_dim_block_id
    from .memory_ops import reserve_load_eviction_slots
    from .scan_ops import _cute_lane_blocks

    proof = launch_storage_proof()

    def may_write(node: torch.fx.Node, loaded: torch.fx.Node) -> bool:
        for inner in nodes_run_by(cg, (node,)):
            if inner.target is store or inner.target in ATOMIC_OPS:
                if _may_write_loaded_tensor(inner, loaded, proof):
                    return True
            elif _unknown_write(inner):
                return True
        return False

    moved_load = False
    for node in gathers:
        source, dim = node.args[:2]
        assert isinstance(source, torch.fx.Node) and isinstance(dim, int)
        if source.target is not load:
            continue
        place, moved = _where_loads_hold(node, may_write)
        if not moved:
            continue
        # Moving the read before the store within one iteration cannot
        # protect a later lane of this row. Keep the snapshot in that case.
        axis = _resolve_dim_block_id(cg, source.meta["val"], dim)
        if axis is not None and CompileEnvironment.current().canonical_block_id(
            axis
        ) in _cute_lane_blocks(cg):
            continue
        if not moved_load and any(other.target is load for other in moved):
            reserve_load_eviction_slots(cg)
            moved_load = True
        for other in moved:
            place.prepend(other)
    for node in gathers:
        _mark_index_barriers(cg, node, proof)
    if moved_load:
        # An earlier write to the index might have been ordered by a
        # barrier on the store that the load just crossed.
        backend = CompileEnvironment.current().backend
        mark_intra_loop_raw_barriers(
            cg.codegen_graphs,
            cg.host_function.device_ir.root_ids,
            backend,
            divergent_loops=backend.divergent_loops(cg),
        )


def _unknown_write(node: torch.fx.Node) -> bool:
    return (
        node.target is not _phi
        and not control_flow_child_graph_ids(node)
        and _has_an_effect(node)
    )


def _has_an_effect(node: torch.fx.Node) -> bool:
    # (FX calls the inputs and the output of a graph impure, too.)
    return node.op == "call_function" and is_impure_node(node)


def _where_loads_hold(
    gather: torch.fx.Node, may_write: Callable[[torch.fx.Node, torch.fx.Node], bool]
) -> tuple[torch.fx.Node, list[torch.fx.Node]]:
    """The last place where memory holds everything that ``gather`` loads there, and
    what has to move ahead of it: ``gather``, and what it is computed from. Its own place
    and nothing if there is no other one."""
    source = gather.args[0]
    assert isinstance(source, torch.fx.Node)
    order = {node: index for index, node in enumerate(gather.graph.nodes)}
    computed = {gather}
    fixed = set()
    pending = [gather]
    while pending:
        for operand in pending.pop().all_input_nodes:
            if not _is_read_only(operand):
                fixed.add(operand)
            elif operand not in computed:
                computed.add(operand)
                pending.append(operand)
    effects = [
        node for node in order if order[node] < order[gather] and _has_an_effect(node)
    ]

    def holds(loaded: torch.fx.Node, place: torch.fx.Node) -> bool:
        first, last = sorted((order[loaded], order[place]))
        return not any(
            may_write(effect, loaded)
            for effect in effects
            if first <= order[effect] < last
        )

    for place in (gather, *reversed(effects)):
        moved = [
            node for node in order if node in computed and order[node] >= order[place]
        ]
        # The gather reads again what its source has loaded.
        loads = {node for node in (*moved, source) if node.target is load}
        if all(order[node] < order[place] for node in fixed) and all(
            holds(loaded, place) for loaded in loads
        ):
            return place, moved if place is not gather else []
    return gather, []


def _index_dependencies(
    cg: GenerateAST, between: Sequence[torch.fx.Node], index: torch.fx.Node
) -> set[torch.fx.Node]:
    """Follow just the branch results used by the index, including captures.

    An _if takes inputs for all of its outputs. Its getitems, joined by
    _phi, name the individual results. A folded branch returns the live
    arm's values for both halves of that tuple.
    """
    needed = {index}

    def visit(nodes: Sequence[torch.fx.Node]) -> None:
        for node in reversed(nodes):
            if node not in needed:
                continue
            if node.target is not _if:
                needed.update(node.all_input_nodes)
                continue
            test, then, otherwise, *captures = node.args
            assert isinstance(then, int) and isinstance(otherwise, int)
            info = cg.get_graph(then)
            assert isinstance(info, IfGraphInfo)
            results = info.result_nodes(node, cg.get_graph)
            width = len(results) // 2
            taken = cg.device_function.constexpr_taken_graph_id(node)
            if taken is None and isinstance(test, torch.fx.Node):
                needed.add(test)
            for user in node.users:
                if user.target is operator.getitem and user in needed:
                    slot = user.args[1]
                    assert isinstance(slot, int)
                    if taken is not None:
                        slot = slot % width + (width if taken == otherwise else 0)
                    if isinstance(result := results[slot], torch.fx.Node):
                        needed.add(result)
            for child, args in zip((then, otherwise), captures, strict=True):
                if taken is not None and child != taken:
                    continue
                graph = cg.get_graph(child).graph
                visit(list(graph.nodes))
                assert isinstance(args, (list, tuple))
                for param, arg in zip(
                    graph.find_nodes(op="placeholder"), args, strict=True
                ):
                    if param in needed and isinstance(arg, torch.fx.Node):
                        needed.add(arg)

    visit(between)
    return needed


def _mark_index_barriers(
    cg: GenerateAST,
    gather: torch.fx.Node,
    proof: Callable[[torch.Tensor, torch.Tensor], bool] | None,
) -> None:
    """An index view may start one element or a whole row into a tile just written.

    Keep the index after every lane and thread's store. Only the loads
    feeding the index can need this wait. A store through the same name
    is already covered by the ordinary dependency analysis.
    """
    from ..tile_strategy import DeviceLoopState
    from .block_uniform import block_uniform
    from .lane_loops.nest_check import waits_for_threads
    from .loop_lengths import barrier_control
    from .loop_lengths import divergent_branches

    source, _, index = gather.args
    assert isinstance(source, torch.fx.Node)
    assert isinstance(index, torch.fx.Node)
    if source.target is not load or index < source or cg.divergent_control_flow_depth:
        return
    nodes = list(gather.graph.nodes)
    between = nodes[nodes.index(source) + 1 : nodes.index(gather)]
    needed = _index_dependencies(cg, between, index)

    def visit(
        statements: Iterable[torch.fx.Node], writes: list[torch.fx.Node]
    ) -> list[torch.fx.Node]:
        for node in statements:
            if node.target is _if and node in needed:
                taken = cg.device_function.constexpr_taken_graph_id(node)
                if taken is not None:
                    writes = visit(cg.get_graph(taken).graph.nodes, writes)
                    continue
                if block_uniform(node.args[0]) and node not in divergent_branches(cg):
                    # A wait on one path does not order the other path.
                    left, right = control_flow_child_graph_ids(node)
                    first = visit(cg.get_graph(left).graph.nodes, writes.copy())
                    other = visit(cg.get_graph(right).graph.nodes, writes)
                    writes = list(dict.fromkeys((*first, *other)))
                    continue
            if node.target is store or node.target in ATOMIC_OPS:
                writes.append(node)
            elif control_flow_child_graph_ids(node):
                # Other control flow can write, but a barrier inside
                # a loop or branch some threads skip would not be safe.
                for inner in nodes_run_by(cg, (node,)):
                    if inner.target is store or inner.target in ATOMIC_OPS:
                        writes.append(inner)
            if (
                node.target is not load
                or node not in needed
                or not any(
                    write.args[0] is not node.args[0]
                    and _may_write_loaded_tensor(write, node, proof)
                    for write in writes
                )
            ):
                continue
            # The binding's control-flow facts need not hold on a standalone
            # call. Check the load's graph, including both a branch supplying
            # the index and any branches or loops around the gather itself.
            control = barrier_control(cg)
            if control.holding or waits_for_threads():
                return writes
            if node.graph in control.conditional:
                continue
            grid = cg.current_grid_state
            assert grid is not None
            # The index may start in another row of the tile. The row
            # loop can belong to the grid or to a nested hl.tile.
            lanes = frozenset(grid.lane_loop_block_ids).union(
                lane
                for loops in cg.active_device_loops.values()
                for loop in loops
                if isinstance(loop, DeviceLoopState)
                for lane in loop.lane_loop_block_ids
            )
            node.meta[CUTE_GATHER_INDEX_BARRIER] = (
                node.meta.get(CUTE_GATHER_INDEX_BARRIER, frozenset()) | lanes
            )
            writes.clear()
        return writes

    visit(between, [])


def guard_barrier_inputs(
    cg: GenerateAST, controls: dict[int, frozenset[torch.fx.Node]]
) -> None:
    """Protect the inputs deciding which threads reach a barrier.

    This covers waits introduced by lane placement as well as those
    around row copies, release atomics and result broadcasts.
    """
    from ..ast_extension import iter_statements
    from ..loop_dependency_checker import memory_effects
    from ..loop_dependency_checker import target_tensor
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage
    from .lane_loops.nest_check import thread_axis_sizes
    from .lane_loops.statements import is_barrier
    from .state import cute_codegen_state
    from .view_ops import _kernel_accesses

    # Only after lane placement are the launch axes and waits known.
    # Only a barrier under the loaded test needs its guard. A persistent
    # grid loop can contain both an unconditional fence and the branch.
    fn = cg.device_function
    if all(n == 1 for n in thread_axis_sizes(fn).values()):
        return
    reads: set[torch.fx.Node] = set()
    for stmt in iter_statements(fn.body):
        call = getattr(stmt, HELION_BARRIER_CONTROL_ATTR, None)
        if call is not None and any(map(is_barrier, iter_statements([stmt]))):
            reads.update(controls[call])
    if not reads:
        return
    env = CompileEnvironment.current()
    proof = launch_storage_proof()
    writers = cute_codegen_state(cg).reread_writers
    targets = {
        target_tensor(node.args[0])
        for node in _kernel_accesses(cg)
        if node.target is store or node.target in ATOMIC_OPS
    }
    for read in reads:
        if read.target in ATOMIC_OPS:
            continue
        for effect in memory_effects(read):
            source = target_tensor(effect.target)
            if source is None:
                continue
            for target in targets:
                if (
                    target is not None
                    and not tensors_have_proven_disjoint_storage(
                        env, source, target, runtime_proof=proof
                    )
                    and tensors_have_proven_disjoint_storage(env, source, target)
                ):
                    writers.setdefault(source, set()).add(target)


def gather_snapshot_writes(
    state: CodegenState, gather: torch.fx.Node
) -> set[str] | None:
    """None if the row can be read again, otherwise the other names
    through which the kernel may have changed the row since its load.

    Use the final graph order. Two slices of one tensor that stopped the
    graph pass may have no common element in the selected configuration.
    """
    from .lane_cluster_split import _overlaps_itself
    from .lane_loops.nest_check import waits_for_threads
    from .loop_lengths import barrier_control
    from .scan_ops import _lie_apart
    from .scan_ops import _storage
    from .view_ops import record_reread_writer

    cg = state.codegen
    source = state.fx_node
    assert source is not None
    proof = launch_storage_proof()
    changed = False
    aliases: set[str] = set()
    nodes = list(gather.graph.nodes)
    between = nodes[nodes.index(source) + 1 : nodes.index(gather)]
    for node in nodes_run_by(cg, between):
        if node.target is store or node.target in ATOMIC_OPS:
            if not _may_write_loaded_tensor(node, source, proof):
                continue
            target = node.args[0]
            if isinstance(target, torch.fx.Node):
                # No CTA wait can protect the copy in divergent control
                # flow. A loop of uncertain length can also repeat the
                # entire copy for each enclosing lane. When only the
                # standalone call can introduce this alias, keep the
                # original read and check the pair at launch instead.
                if (
                    proof is not None
                    and (
                        cg.divergent_control_flow_depth
                        or waits_for_threads()
                        or (
                            gather.graph in barrier_control(cg).conditional
                            and cg.current_grid_state is not None
                            and cg.current_grid_state.lane_loop_block_ids
                            and cg._active_loop_stack()
                        )
                    )
                    and not _may_write_loaded_tensor(node, source)
                ):
                    record_reread_writer(cg, source, node)
                    continue
                # Different logical rows can name the same element of
                # an unfold. _lie_apart assumes an unknown layout has
                # distinct coordinates when both accesses use one view.
                tensor = target.meta["val"]
                layout_known = all(
                    isinstance(s, int) for s in (*tensor.shape, *tensor.stride())
                )
                if (
                    layout_known
                    and _storage(node) is _storage(source)
                    and _lie_apart(
                        state.device_function._config_evaluator(), source, node
                    )
                ):
                    continue
                if target is not source.args[0] or (
                    node.args[1] != source.args[1]
                    and (not layout_known or _overlaps_itself(tensor))
                ):
                    aliases.add(
                        state.device_function.tensor_arg(target.meta["val"]).name
                    )
            changed = True
        elif _unknown_write(node):
            changed = True
    return aliases if changed else None
