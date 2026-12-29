"""Keep the serial scan from reading an element that the kernel has replaced."""

from __future__ import annotations

import ast
from itertools import starmap
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ...language import _tracing_ops
from ...language import memory_ops
from ...runtime.config import Config
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..device_ir import control_flow_parent_entries
from ..device_ir import control_flow_parent_ids
from ..inductor_lowering import ReductionLowering
from ..tile_strategy import DeviceLoopState
from .analysis.match_common import host_tensor_name
from .analysis.match_common import input_closure
from .analysis.match_common import node_tensor
from .block_uniform import block_uniform
from .emitters.memory_access import _cute_access_regions
from .emitters.memory_access import _cute_remap_block_id
from .lane_loops.barriers import is_barrier
from .lane_loops.statements import _disjoint
from .loop_nesting import constexpr_live_graph_ids
from .scan_analysis import pure
from .state import cute_codegen_state
from .view_ops import _may_write_loaded_tensor
from .view_ops import _no_call_is_asked
from .view_ops import _tensor_written_until

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..inductor_lowering import CodegenState


def _scan_scope(state: CodegenState, block_id: int) -> Iterator[torch.fx.Node]:
    """The operations sharing the scanned tile, including conditional writes.

    A store in a separate root or a sibling loop over the same registered
    block does not run between lanes of this scan. A full slice has its
    lane loop on the grid.
    """
    cg = state.codegen
    graphs = cg.codegen_graphs
    scan = state.fx_node
    assert scan is not None
    owner = next(g for g in graphs if g.graph is scan.graph)
    parents = control_flow_parent_ids(graphs)
    while owner.graph_id in parents:
        if isinstance(owner, ForLoopGraphInfo) and block_id in owner.block_ids:
            break
        owner = graphs[parents[owner.graph_id]]
    live = constexpr_live_graph_ids(cg.host_function.device_ir, graphs, state.config)
    branches = dict(cute_codegen_state(cg).branch_path)
    pending = [owner.graph_id]
    seen: set[int] = set()
    while pending:
        graph_id = pending.pop()
        if graph_id in seen:
            continue
        seen.add(graph_id)
        for node in graphs[graph_id].graph.nodes:
            yield node
            # Only the side containing the scan can run in this CTA. A
            # divergent test gives no such guarantee across the lanes.
            if (side := branches.get(id(node))) is not None and block_uniform(
                node.args[0]
            ):
                pending.append(cast("int", node.args[1 + side]))
                continue
            pending.extend(
                child
                for child in control_flow_child_graph_ids(node)
                if live is None or child in live
            )


def _separate_slices(
    state: CodegenState, load: torch.fx.Node, store: torch.fx.Node
) -> bool:
    """The lane barrier pass's proof for two regions of one tensor."""
    if (
        store.target is not memory_ops.store
        or load.args[0] is not store.args[0]
        or (tensor := node_tensor(load.args[0])) is None
        or not CompileEnvironment.current().layout_is_non_overlapping(tensor)
    ):
        return False
    regions = []
    for node in (load, store):
        index = torch.fx.map_arg(node.args[1], lambda arg: arg.meta["val"])
        assert isinstance(index, (list, tuple))
        region = _cute_access_regions(
            state._replace(fx_node=node), tuple(index), tensor
        )
        if region is None:
            return False
        regions.append(region)
    return _disjoint((regions[0],), (regions[1],), shifts={})


def _reduced_before_store(
    scan: torch.fx.Node, load: torch.fx.Node, store: torch.fx.Node, block_id: int
) -> bool:
    """Whether the reduction's passes finish reading the row before the store."""
    if store.graph is not scan.graph or store < scan:
        return False
    env = CompileEnvironment.current()
    axis = env.canonical_block_id(block_id)

    def reduces_axis(node: object) -> bool:
        lowering = (
            node.meta.get("lowering") if isinstance(node, torch.fx.Node) else None
        )
        return (
            isinstance(lowering, ReductionLowering)
            and env.canonical_block_id(lowering.block_index) == axis
        )

    def other_coordinate(index: object) -> bool:
        if isinstance(index, int):
            return True
        return (
            isinstance(index, torch.fx.Node)
            and index.target is _tracing_ops._get_symnode
            and (block := env.get_block_id(index.meta["val"])) is not None
            and env.canonical_block_id(block) != axis
        )

    # A lane-independent store of the final reduction into the same
    # tensor (x[row, 0] = prefix.sum(1)) follows the consume pass too:
    # _lane_invariant_tail_order keeps it behind any rereads of x.
    if (
        store.target is memory_ops.store
        and store.args[0] is load.args[0]
        and isinstance(store.args[1], (list, tuple))
        and all(other_coordinate(i) for i in store.args[1])
        and reduces_axis(store.args[2])
        and all(arg is None for arg in store.args[3:])
    ):
        return True
    # Otherwise every use must end in a reduction the write waits for.
    # All live reads then belong to the accumulate pass.
    required = input_closure(store)
    pending = list(scan.users)
    seen: set[torch.fx.Node] = set()
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if reduces_axis(user):
            if user not in required:
                return False
        elif user.target is operator.getitem or pure(user):
            pending.extend(user.users)
        else:
            return False
    return True


def one_step(state: CodegenState, block_id: int) -> bool:
    """Does the tile give a thread at most one element along the scan axis?"""
    block_id = _cute_remap_block_id(state, block_id)
    loops = state.codegen.active_device_loops.get(block_id)
    grid = state.codegen.current_grid_state
    if not loops or grid is None:
        return False
    owner = loops[-1]
    return block_id not in grid.lane_loop_blocks and (
        not isinstance(owner, DeviceLoopState) or block_id not in owner.lane_loop_blocks
    )


def conflicting_stores(
    state: CodegenState, block_id: int, loads: list[torch.fx.Node]
) -> Iterator[tuple[torch.fx.Node, torch.fx.Node]]:
    """The load and write pairs that can meet before the last read of a prefix."""
    scan = state.fx_node
    assert scan is not None
    single = one_step(state, block_id)
    block_id = _cute_remap_block_id(state, block_id)
    env = CompileEnvironment.current()
    proof = None if env.storage_facts_enforced else _no_call_is_asked
    for node in _scan_scope(state, block_id):
        for load in loads:
            if not _may_write_loaded_tensor(node, load, proof):
                continue
            # With a single step, the ordinary thread barriers order a
            # read and a store of the same tensor. A write between the
            # load and the scan still replaces the loaded value.
            if (
                single
                and load.args[0] is node.args[0]
                and node.graph is scan.graph
                and (node < load or scan < node)
            ):
                continue
            if not _separate_slices(state, load, node) and not _reduced_before_store(
                scan, load, node, block_id
            ):
                yield load, node


def different_mapping(load: torch.fx.Node, write: torch.fx.Node) -> bool:
    """A view or a different subscript can write a later lane's element."""
    return load.args[:2] != write.args[:2]


def follows_load(
    state: CodegenState, load: torch.fx.Node, write: torch.fx.Node
) -> bool:
    """Whether the write, possibly in a nested branch, follows the load."""
    if write.graph is not load.graph:
        parents = control_flow_parent_entries(state.codegen.codegen_graphs)
        graphs = {g.graph: g.graph_id for g in state.codegen.codegen_graphs}
        while write.graph is not load.graph:
            entry = parents.get(graphs[write.graph])
            if entry is None:
                return False
            write = entry[0]
    return load < write


def uniform_walk(state: CodegenState) -> bool:
    """The whole block reaches a barrier placed at the scan's loads."""
    cg = state.codegen
    scan = state.fx_node
    root = cg.current_root_graph_info
    assert scan is not None and root is not None
    parents = control_flow_parent_entries(cg.codegen_graphs)
    graph_ids = {info.graph: info.graph_id for info in cg.codegen_graphs}
    graph = scan.graph
    while graph is not root.graph:
        entry = parents.get(graph_ids[graph])
        if entry is None:
            return False
        call = entry[0]
        if call.target is _tracing_ops._if:
            if not block_uniform(call.args[0]):
                return False
        elif call.target is not _tracing_ops._for_loop or not all(
            isinstance(bounds, (list, tuple)) and all(map(block_uniform, bounds))
            for bounds in call.args[1:3]
        ):
            return False
        graph = call.graph
    return True


def single_step_site(
    state: CodegenState,
    block_id: int,
    sources: list[torch.fx.Node],
    conflicts: list[tuple[torch.fx.Node, torch.fx.Node]],
) -> int | None:
    """Place a rescan immediately after the last load, ahead of any store.

    With one element per thread this ends every read of the row before
    a thread can overwrite it. The ordinary barrier pass orders accesses
    of the same tensor. For a second name, place a barrier explicitly
    where the whole CTA executes the walk.
    """
    cg = state.codegen
    if not one_step(state, block_id):
        return None
    last = max(sources)
    entries = [
        entry for entry in cg.statements_owned_by_node(last) if not is_barrier(entry[1])
    ]
    if not entries or entries[-1][0] is not cg.statements_stack[-1]:
        return None
    if any(
        load is not last and _tensor_written_until(cg, load, last, store_counts=False)
        for load in sources
    ):
        return None
    body, stmt = entries[-1]
    if not isinstance(stmt, ast.Assign) or stmt not in body:
        return None
    if any(starmap(different_mapping, conflicts)):
        if not uniform_walk(state):
            return None
        # Finish earlier stores through other names before the original
        # loads as well. An exclusive scan, for instance, also uses them.
        prior = {
            load
            for load, write in conflicts
            if different_mapping(load, write) and not follows_load(state, load, write)
        }
        barriers = set()
        for load in prior:
            owned = cg.statements_owned_by_node(load)
            if not owned or owned[0][0] is not body or owned[0][1] not in body:
                return None
            index = body.index(owned[0][1])
            if not is_barrier(body[index]) and (
                not index or not is_barrier(body[index - 1])
            ):
                barriers.add(index)
        for index in sorted(barriers, reverse=True):
            body.insert(index, statement_from_string("cute.arch.sync_threads()"))
    return body.index(stmt) + 1


class ScanNeedsLanes(exc.BackendUnsupported):
    """Try the register scan, keeping the logical tile and its boundaries."""

    def __init__(
        self,
        block_id: int,
        load: torch.fx.Node,
        store: torch.fx.Node,
        *,
        one_step: bool = False,
        descending: bool = False,
    ) -> None:
        src = host_tensor_name(load.args[0]) or load.name
        dst = host_tensor_name(store.args[0]) or store.name
        super().__init__(
            "cute",
            f"hl.associative_scan / hl.cumsum on axis {block_id} where "
            f"the load of {src} can race with the store to {dst} ({store.name})",
        )
        self.block_id = block_id
        self.one_step = one_step
        self.descending = descending

    def repair(self, config: Config) -> Config | None:
        """Give one thread all the elements of the scan axis. Where the
        load itself follows a store through a view, ask for a thread per
        element instead: a single thread could read an element that a
        later lane has yet to write. Leave the tile and other axes alone.
        """
        spec = CompileEnvironment.current().config_spec
        axis = self.block_id
        values = dict(config.config)
        if axis in spec.num_threads.valid_block_ids():
            threads = list(config.num_threads)
            threads.extend([0] * (len(spec.num_threads) - len(threads)))
            threads[spec.num_threads.block_id_to_index(axis)] = (
                0 if self.one_step else 1
            )
            values["num_threads"] = threads
        if axis in spec.cute_vector_widths.valid_block_ids():
            widths = list(cast("list[int]", values.get("cute_vector_widths") or []))
            index = spec.cute_vector_widths.block_id_to_index(axis)
            if index < len(widths):
                widths[index] = 1
                values["cute_vector_widths"] = widths
        return Config.from_dict(values) if values != config.config else None
