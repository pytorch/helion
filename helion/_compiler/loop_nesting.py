"""Which tile loops run inside which: the traversal the per-thread backends
share."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import TypeGuard

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from .device_ir import DeviceIR
    from .device_ir import ForLoopGraphInfo
    from .device_ir import GraphInfo

TileLoopPath = tuple[tuple[int, ...], ...]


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
    from .device_ir import control_flow_child_graph_ids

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
    from .device_ir import ForLoopGraphInfo
    from .device_ir import ReductionLoopGraphInfo

    return (
        isinstance(info, ForLoopGraphInfo)
        and not isinstance(info, ReductionLoopGraphInfo)
        and bool(info.block_ids)
    )
