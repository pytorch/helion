"""The tile loops that need CUDA thread axes at the same time."""

from __future__ import annotations

from itertools import starmap
from typing import TYPE_CHECKING
from typing import TypeGuard
from typing import cast

import torch
from torch.utils._pytree import tree_leaves

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    import sympy

    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import GraphInfo

TileLoopPath = tuple[tuple[int, ...], ...]


def boundary_only_grid_blocks(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
) -> set[int]:
    """Prove 1-D grid tiles whose elements are never observed by the body.

    A coarse outer tile may only provide begin/end/id for an inner tile. Its
    logical width still determines the grid and loop bounds, but distributing
    that width across threads or scalar lanes merely duplicates the body.
    Require direct inner-loop bounds and inspect nested graphs as well. Any
    other width use or device tensor dimension keeps the axis active. Bounds
    used to construct an arange may borrow the grid's element coordinates,
    so they deliberately keep the existing distribution.
    """
    from ...language import _tracing_ops
    from ...language import tile_ops

    candidates = {ids[0] for ids in device_ir.grid_block_ids if len(ids) == 1}
    boundary_uses: set[int] = set()
    other_uses: set[int] = set()
    tensor_values: list[torch.Tensor] = []

    def block_ids_in_size(
        size: int | torch.SymInt, *, include_bounds: bool = False
    ) -> set[int]:
        if not isinstance(size, torch.SymInt):
            return set()
        return {
            block_id
            for symbol in size._sympy_().free_symbols
            if (block_id := env.get_block_id(cast("sympy.Expr", symbol))) is not None
            and block_id in candidates
            # begin/end/id also carry a GridOrigin for this block, but their
            # scalar symbols do not denote the tile's element dimension.
            and (include_bounds or symbol == env.block_sizes[block_id].symbol())
        }

    boundary_ops = {tile_ops.tile_begin, tile_ops.tile_end, tile_ops.tile_id}
    for info in graphs:
        for node in info.graph.nodes:
            # Host allocation shapes can depend on the number of coarse tiles
            # without distributing any device value over the coarse tile.
            if node.target is _tracing_ops._host_tensor:
                continue
            if node.target in {tile_ops.tile_begin, tile_ops.tile_end}:
                size_node = node.args[0]
                assert isinstance(size_node, torch.fx.Node)
                size = size_node.meta["val"]
                if any(
                    not _tracing_ops.is_for_loop_target(user.target)
                    for user in node.users
                ):
                    other_uses.update(block_ids_in_size(size))
            for value in tree_leaves(node.meta.get("val")):
                if isinstance(value, torch.Tensor):
                    tensor_values.append(value)
                elif isinstance(value, torch.SymInt):
                    block_ids = block_ids_in_size(value)
                    if not block_ids or not node.users:
                        continue
                    if all(user.target in boundary_ops for user in node.users):
                        boundary_uses.update(block_ids)
                    else:
                        other_uses.update(block_ids)
    inactive = boundary_uses - other_uses
    if not inactive:
        return set()
    for value in tensor_values:
        for size in value.shape:
            inactive.difference_update(block_ids_in_size(size, include_bounds=True))
    return inactive


def constexpr_live_graph_ids(
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    fn: DeviceFunction,
) -> frozenset[int] | None:
    """The graphs reachable from the roots without entering the untaken side
    of a branch whose test is a constant for this config
    (``DeviceFunction.evaluate_constexpr_condition``), or ``None`` when no
    branch test is such a constant.

    CuTe emits only the taken side of such a branch, so the graphs left out
    need no tile strategies and must not claim thread axes.  That includes
    the rolled copies of a dead graph, which nothing references until rolling
    is applied.
    """
    from ...language import _tracing_ops
    from ..device_ir import control_flow_child_graph_ids

    taken_sides: dict[torch.fx.Node, int] = {}
    for info in graphs:
        for node in info.graph.find_nodes(op="call_function", target=_tracing_ops._if):
            taken = fn.constexpr_taken_graph_id(node)
            if taken is not None:
                taken_sides[node] = taken
    if not taken_sides:
        return None
    pending = list(device_ir.root_ids)
    live: set[int] = set()
    while pending:
        graph_id = pending.pop()
        if graph_id in live:
            continue
        live.add(graph_id)
        for node in graphs[graph_id].graph.nodes:
            if node in taken_sides:
                pending.append(taken_sides[node])
            else:
                pending.extend(control_flow_child_graph_ids(node))
    return frozenset(live)


def _k_loop_callers(
    graphs: Sequence[GraphInfo], k_loop: torch.fx.Graph
) -> list[tuple[GraphInfo, torch.fx.Node]]:
    """The bodies of the loops and branches around the K loop with body
    ``k_loop``, innermost first, up to the tile loop's own body, each with
    the node that runs it. The tile loop's own body, which nothing calls,
    ends the walk and is left out: a K loop that is a statement of it has no
    such body around it. The walk starts at the body that holds the loop, so
    ``k_loop`` has to be a loop's body: a dense product written without a K
    loop has one when it is planned, written by the full-slice rewrite as a
    statement of the tile loop (``stripmine_full_slice_matmuls``)."""
    from ..device_ir import control_flow_child_graph_ids

    callers: dict[int, tuple[GraphInfo, torch.fx.Node]] = {}
    for info in graphs:
        for node in info.graph.nodes:
            for child in control_flow_child_graph_ids(node):
                # Rolling appends graph aliases: the first caller owns it.
                callers.setdefault(child, (info, node))
    around: list[tuple[GraphInfo, torch.fx.Node]] = []
    entry = callers.get(next(info.graph_id for info in graphs if info.graph is k_loop))
    while entry is not None:
        holder = entry[0]
        entry = callers.get(holder.graph_id)
        if entry is not None:
            around.append((holder, entry[1]))
    return around


def k_loop_in_a_loop(graphs: Sequence[GraphInfo], k_loop: torch.fx.Graph) -> bool:
    """Whether a ``for`` or a ``while`` of the tile loop runs the K loop with
    body ``k_loop`` (a ``while``'s condition runs on every pass like its
    body). A branch on the way is walked through and decides nothing, so the
    graphs alone answer: the same at bind time, which has no config, and
    under every config."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import WhileConditionGraphInfo
    from ..device_ir import WhileLoopGraphInfo

    loops = (ForLoopGraphInfo, WhileLoopGraphInfo, WhileConditionGraphInfo)
    return any(
        isinstance(holder, loops) for holder, _call in _k_loop_callers(graphs, k_loop)
    )


def k_loop_branches(
    graphs: Sequence[GraphInfo], k_loop: torch.fx.Graph
) -> list[torch.fx.Node]:
    """The ``_if`` nodes of the tile loop under whose sides the K loop with
    body ``k_loop`` stands, innermost first."""
    from ..device_ir import ElseGraphInfo
    from ..device_ir import IfGraphInfo

    return [
        call
        for holder, call in _k_loop_callers(graphs, k_loop)
        if isinstance(holder, (IfGraphInfo, ElseGraphInfo))
    ]


def graph_tile_loop_paths(
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
) -> list[tuple[GraphInfo, TileLoopPath]]:
    """:func:`_root_graph_tile_loop_paths` without the root indices."""
    return [
        (info, path) for _, info, path in _root_graph_tile_loop_paths(device_ir, graphs)
    ]


def _root_graph_tile_loop_paths(
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
) -> list[tuple[int, GraphInfo, TileLoopPath]]:
    """Each graph reachable from a root, with the index of that root and the
    stack of tiles active in the graph: the root's grid tile, then every
    enclosing non-reduction tile loop.  Roots whose grids share a block size
    give the same paths."""
    from ..device_ir import control_flow_child_graph_ids

    result: list[tuple[int, GraphInfo, TileLoopPath]] = []

    def visit(root: int, graph_id: int, path: TileLoopPath) -> None:
        info = graphs[graph_id]
        if _is_tile_loop(info):
            path = (*path, tuple(info.block_ids))
        result.append((root, info, path))
        for node in info.graph.nodes:
            for child in control_flow_child_graph_ids(node):
                visit(root, child, path)

    for root, (root_id, block_ids) in enumerate(
        zip(device_ir.root_ids, device_ir.grid_block_ids, strict=True)
    ):
        visit(root, root_id, (tuple(block_ids),))
    return result


def tile_loop_paths(
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
) -> tuple[TileLoopPath, ...]:
    """Return maximal stacks of simultaneously active non-reduction tiles.

    Sibling loops, branches, and separate grid roots share thread axes. A
    nested tile needs additional axes. Rolled reductions are deliberately
    excluded: their strategies reserve axes independently of tile nesting.
    Read the codegen graphs so reduction rolling and epilogue subtiling are
    reflected in the result, and ignore unreachable graph copies.
    """
    return _maximal_paths(
        path for _, _, path in _root_graph_tile_loop_paths(device_ir, graphs)
    )


def _maximal_paths(paths: Iterable[TileLoopPath]) -> tuple[TileLoopPath, ...]:
    """The distinct ``paths`` that no other path extends, in order."""
    unique = dict.fromkeys(paths)
    return tuple(
        path
        for path in unique
        if not any(
            len(other) > len(path) and other[: len(path)] == path for other in unique
        )
    )


def _is_tile_loop(info: GraphInfo) -> TypeGuard[ForLoopGraphInfo]:
    """Whether ``info`` is the body of a tile loop: a ``for`` over blocks that
    is not a rolled reduction's."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo

    return (
        isinstance(info, ForLoopGraphInfo)
        and not isinstance(info, ReductionLoopGraphInfo)
        and bool(info.block_ids)
    )


def tile_loop_facts(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    block_ids: set[int],
) -> tuple[dict[TileLoopPath, frozenset[int]], tuple[TileLoopPath, ...]]:
    """Two facts of one walk over the graphs reachable from the roots.

    The first maps the paths of :func:`tile_loop_paths`, in its order, each
    to the ``block_ids`` it runs beside: the ones a graph uses between the
    path's root and its innermost loop, or inside that loop.  A sibling
    loop's graph is on its own path, not on this one, and only the graphs of
    a root the path belongs to count: another root whose grid shares a block
    size with this one has the same root level, a prefix of this path, but
    its graphs run on its own grid for other rows.

    The second is the path of each tile strategy a launch builds, ending at
    the strategy's blocks: each root's grid, then each tile loop.  Loops
    sharing their blocks (``hl.register_block_size``) share a strategy, but
    ``TileStrategyDispatch.strategies`` lists it once per loop, and
    ``CuteBackend.adjust_reduction_thread_count`` divides a reduction's
    threads by every entry.
    """
    from ..active_blocks import active_block_ids

    graph_paths = _root_graph_tile_loop_paths(device_ir, graphs)
    used: dict[tuple[int, TileLoopPath], set[int]] = {}
    for root, info, path in graph_paths:
        found = block_ids & active_block_ids([info], (), env)
        if found:
            used.setdefault((root, path), set()).update(found)
    owned = {(root, path) for root, _, path in graph_paths}
    path_blocks = {
        path: frozenset(
            block_id
            for (root, prefix), found in used.items()
            if (root, path) in owned and path[: len(prefix)] == prefix
            for block_id in found
        )
        for path in _maximal_paths(path for _, _, path in graph_paths)
    }
    loops = {
        info.graph_id: path for _, info, path in graph_paths if _is_tile_loop(info)
    }
    strategy_paths = (
        *((tuple(grid),) for grid in device_ir.grid_block_ids),
        *loops.values(),
    )
    return path_blocks, strategy_paths


def innermost_loop_reduction_blocks(
    device_ir: DeviceIR, graphs: Sequence[GraphInfo]
) -> frozenset[int]:
    """The blocks reduced inside the innermost loop of a tile loop path: the
    block of every reduction (``ReductionLowering``) in a graph whose stack
    of tiles is one of :func:`tile_loop_paths` and holds a tile loop, which
    is that loop's own graph or a branch's under it.  A reduction in a
    root's graph, or in the graph of a loop around another tile loop, runs
    behind or around the innermost loop and does not count.  Structure
    only: no extent is read."""
    from ..inductor_lowering import ReductionLowering

    graph_paths = _root_graph_tile_loop_paths(device_ir, graphs)
    innermost = {
        path
        for path in _maximal_paths(path for _, _, path in graph_paths)
        if len(path) > 1
    }
    return frozenset(
        lowering.block_index
        for _, info, path in graph_paths
        if path in innermost
        for node in info.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    )


def sibling_row_loop_blocks(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
) -> tuple[int, tuple[int, ...]] | None:
    """Prove a row grid with sibling, equally bounded 1-D tile passes.

    Tile IDs can differ between passes even though their logical iteration
    space is the same. This proof allows their layouts and autotuner seeds
    to agree without conflating genuinely nested dimensions.
    """
    from ...language import _tracing_ops
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_parent_entries
    from ..device_ir import device_loop_bounds

    if len(device_ir.grid_block_ids) != 1 or len(device_ir.grid_block_ids[0]) != 1:
        return None
    paths = tile_loop_paths(device_ir, graphs)
    if not paths or any(len(path) != 2 or len(path[1]) != 1 for path in paths):
        return None
    (row_block_id,) = device_ir.grid_block_ids[0]
    inner_block_ids = tuple(dict.fromkeys(path[1][0] for path in paths))
    if row_block_id in inner_block_ids:
        return None
    parents = {
        graph_id: entry[0]
        for graph_id, entry in control_flow_parent_entries(graphs).items()
    }
    reference: tuple[int | torch.SymInt, int | torch.SymInt] | None = None
    for info in graphs:
        if not isinstance(info, ForLoopGraphInfo):
            continue
        if len(info.block_ids) != 1 or info.block_ids[0] not in inner_block_ids:
            continue
        parent = parents.get(info.graph_id)
        if parent is None or parent.target is not _tracing_ops._for_loop:
            return None
        bounds = device_loop_bounds(info, parents, info.block_ids[0])
        if bounds is None or not all(
            isinstance(value, (int, torch.SymInt)) for value in bounds
        ):
            return None
        typed_bounds = cast("tuple[int | torch.SymInt, int | torch.SymInt]", bounds)
        if reference is None:
            reference = typed_bounds
        elif not all(
            starmap(env.known_equal, zip(reference, typed_bounds, strict=True))
        ):
            return None
    if reference is None:
        return None
    return row_block_id, inner_block_ids
