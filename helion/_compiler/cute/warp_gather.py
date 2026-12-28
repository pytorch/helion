"""Gather a computed local tile from the registers of one complete CUDA warp."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import sympy
import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import memory_ops
from ...language import tile_ops
from ..compile_environment import CompileEnvironment
from ..device_ir import RootGraphInfo
from ..tile_strategy import PerThreadNDTileStrategy
from .fragment_vector_io import static_int
from .fragment_vector_io import static_strides
from .lane_functions import LANE
from .lane_functions import ROW
from .lane_functions import LaneGrid
from .lane_functions import owned_writes
from .lane_functions import reads_tile
from .lane_functions import row_values
from .register_loads import has_opaque_inline_asm

if TYPE_CHECKING:
    from ..generate_ast import GenerateAST


def _lane_index(
    cg: GenerateAST, index: Node, block: int, row: int, axis: int, ndim: int
) -> bool:
    """Whether every lane of every row reads a lane in [0,32) that eager
    PyTorch's gather reads too.

    ``index`` is an integer expression of the lane's tile index, the row's
    and constants (``lane_functions``), evaluated at all 32 lanes, and at
    every row of the row tile's constant range when it reads the row.  Its
    gathered dim follows the lane or does not vary (one element, or a
    constant's dim): such an index selects one value per row, the same at
    every lane.  Its other dim follows the row or does not vary.
    """
    env = CompileEnvironment.current()
    rows = None
    if reads_tile(index, env, row):
        grid = cg.current_grid_state
        assert grid is not None
        info = grid.block_id_to_info[row]
        rows = row_values(env, info.begin_expr, info.end_expr)
        if rows is None:
            return False
    lanes = LaneGrid(env, block, row, rows)
    found = lanes.value(index)
    if (
        found is None
        or found.value.dtype == np.bool_
        or len(found.dims) != ndim
        or np.any(found.value < 0)
        or np.any(found.value >= 32)
    ):
        return False
    selected = np.broadcast_to(found.value, lanes.shape)
    for i, dim in enumerate(found.dims):
        if dim not in ((LANE if i == axis else ROW), None):
            return False
    return found.dims[axis] == LANE or bool(np.all(selected == selected[:, :1]))


def _tile_block(node: object, env: CompileEnvironment) -> int | None:
    if isinstance(node, Node) and node.target is tile_ops.tile_index:
        node = node.args[0]
    if isinstance(node, Node) and node.target is _tracing_ops._get_symnode:
        return env.resolve_block_id(node.meta.get("val"))
    return None


def _lane_store_column(node: object, block: int, env: CompileEnvironment) -> bool:
    """An injective vector of matrix columns: lane, stride*lane + offset."""
    offset = 0
    if isinstance(node, Node) and node.target in (
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
    ):
        if len(node.args) != 2 or node.kwargs:
            return False
        value, operand = node.args
        if type(operand) is not int:
            return False
        offset = operand if node.target is torch.ops.aten.add.Tensor else -operand
        node = value
    stride = 1
    if isinstance(node, Node) and node.target is torch.ops.aten.mul.Tensor:
        if len(node.args) != 2 or node.kwargs:
            return False
        node, multiplier = node.args
        if type(multiplier) is not int:
            return False
        stride = multiplier
    return (
        _tile_block(node, env) == block
        and stride > 0
        and offset >= 0
        and stride * 31 + offset <= 2**31 - 1
    )


def _matrix_store(store: Node, block: int, row: int, env: CompileEnvironment) -> bool:
    """A store into a matrix with static strides, contiguous columns and rows
    that do not overlap, at the row tile and an injective column of the
    lane."""
    target, indexes = store.args[:2]
    if (
        not isinstance(target, Node)
        or not isinstance(indexes, (list, tuple))
        or len(indexes) != 2
    ):
        return False
    tensor = target.meta.get("val")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        return False
    strides = static_strides(env, tensor)
    columns = static_int(tensor.size(1))
    return not (
        strides is None
        or columns is None
        or strides[1] != 1
        or strides[0] < columns
        or _tile_block(indexes[0], env) != row
        or not _lane_store_column(indexes[1], block, env)
    )


def _owned_matrix_writes(cg: GenerateAST, block: int, row: int) -> bool:
    """The all-lane phase must not multiply scalar writes or atomics.

    Each store is a matrix store (``_matrix_store``), or every storage that
    the other stores write is written by one thread per element and read by
    none (``lane_functions.owned_writes``), proved over the row tile's
    constant range: such a store's subscript may choose the row and column
    by the lane, as ``[row.index[:, None] + (lane.index // 8 * n)[None, :],
    (lane.index % 8)[None, :]]`` does.
    """
    cached = cg.device_function.cute_state.lanes.warp_gather_writes
    if (block, row) not in cached:
        cached[block, row] = _find_owned_writes(cg, block, row)
    return cached[block, row]


def _find_owned_writes(cg: GenerateAST, block: int, row: int) -> bool:
    env = CompileEnvironment.current()
    if has_opaque_inline_asm(cg.codegen_graphs):
        return False
    nodes: list[Node] = []
    stores = 0
    lane_chosen: list[Node] = []
    for graph in cg.codegen_graphs:
        for effect in graph.graph.nodes:
            nodes.append(effect)
            if effect.target in atomic_ops.ATOMIC_OPS or (
                isinstance(effect.target, torch._ops.OpOverload)
                and effect.target._schema.is_mutable
            ):
                return False
            if effect.target is not memory_ops.store:
                continue
            if not isinstance(graph, RootGraphInfo):
                return False
            stores += 1
            if not _matrix_store(effect, block, row, env):
                lane_chosen.append(effect)
    if not lane_chosen:
        return stores > 0
    grid = cg.current_grid_state
    assert grid is not None
    info = grid.block_id_to_info[row]
    rows = row_values(env, info.begin_expr, info.end_expr)
    if rows is None:
        return False
    return owned_writes(LaneGrid(env, block, row, rows), lane_chosen, nodes)


def can_gather_warp_registers(cg: GenerateAST, node: Node) -> bool:
    """The warp holds one scalar per logical source coordinate of the gather axis.

    A kernel that may take a signed-integer extremum is not refused, as it is
    for the bounded gathers that a tile's index makes provable
    (``fragment_context._fragment_logical_shape``): ported kernels combine
    Int32 maxima across lanes with this gather.  A gather of a chain of such
    extrema that the backend does not key reads the chain's wrong elements
    (KNOWN_GAPS.md, ptxas-signed-extrema-chains).

    A kernel whose coordinates are unsigned (``index_dtype`` ``torch.uint32``
    or ``torch.uint64``) is refused: the gather was not validated for
    ``Uint32`` and ``Uint64`` coordinates.  An 8- or 16-bit index type gives
    the coordinates ``Int32`` (``CuteBackend.tile_index_dtype``), as
    ``torch.int32`` does, and the gather compiles as it does there.
    """
    value, dim, index = node.args
    assert isinstance(value, Node) and isinstance(index, Node) and isinstance(dim, int)
    grid = cg.current_grid_state
    roots = [graph for graph in cg.codegen_graphs if isinstance(graph, RootGraphInfo)]
    if (
        grid is None
        or not isinstance(grid.strategy, PerThreadNDTileStrategy)
        or len(grid.block_ids) != 2
        or grid.lane_loops
        or len(roots) != 1
        or roots[0].graph is not node.graph
        or any(
            v is not grid for loops in cg.active_device_loops.values() for v in loops
        )
    ):
        return False
    tensor = value.meta.get("val")
    indices = index.meta.get("val")
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in (torch.float32, torch.int32)
        or not isinstance(indices, torch.Tensor)
        or indices.dtype != torch.int64
        or tensor.ndim not in (1, 2)
        or indices.ndim != tensor.ndim
        or not -tensor.ndim <= dim < tensor.ndim
        or not isinstance(value.target, torch._ops.OpOverload)
        or torch.Tag.pointwise not in value.target.tags
    ):
        return False
    env = CompileEnvironment.current()
    if env.backend.tile_index_dtype(env.index_dtype) not in (torch.int32, torch.int64):
        return False
    axis = dim % tensor.ndim
    block = env.resolve_block_id(tensor.shape[axis])
    if (
        block is None
        or grid.block_thread_axes.get(block) != 0
        or grid.thread_axis_sizes.get(0) != 32
    ):
        return False
    partition = grid.strategy.cute_lane_axis(block)
    if (
        partition is None
        or partition.threads != 32
        or partition.extent != 32
        or partition.lane_var is not None
        or not env.known_equal(tensor.shape[axis], env.block_sizes[block].var)
    ):
        return False
    row = next(i for i in grid.block_ids if i != block)
    if not _owned_matrix_writes(cg, block, row):
        return False
    info = grid.block_id_to_info[block]
    if not (
        isinstance(info.begin_expr, (int, sympy.Integer))
        and info.begin_expr == 0
        and isinstance(info.end_expr, (int, sympy.Integer))
        and info.end_expr == 32
    ):
        return False
    # Other logical dimensions must be warp-uniform tile coordinates. A
    # size-one gathered result is valid only for an index uniform over lanes.
    for i, size in enumerate(tensor.shape):
        if i != axis:
            other = env.resolve_block_id(size)
            if not env.known_equal(size, indices.shape[i]):
                return False
            if env.known_equal(size, 1):
                continue
            if other is None or other not in grid.block_ids:
                return False
            if (
                grid.block_thread_axes.get(other) not in (1, 2)
                and cg.device_function.resolved_block_size(other) != 1
            ):
                return False
    if not _lane_index(cg, index, block, row, axis, tensor.ndim):
        return False
    return env.known_equal(tensor.shape[axis], indices.shape[axis]) or env.known_equal(
        indices.shape[axis], 1
    )
