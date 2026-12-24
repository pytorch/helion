"""Gather a computed local tile from the registers of one complete CUDA warp."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy
import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..compile_environment import CompileEnvironment
from ..device_ir import RootGraphInfo
from ..tile_strategy import PerThreadNDTileStrategy
from .fragment_vector_io import static_int
from .fragment_vector_io import static_strides
from .register_loads import has_opaque_inline_asm

if TYPE_CHECKING:
    from ..generate_ast import GenerateAST


def _bounded_index(
    node: Node, block: int, env: CompileEnvironment
) -> tuple[bool, int | None]:
    """Whether every index is in [0,32), and the dim that follows the lane.

    The dim is ``None`` when every lane selects the same constant.  Otherwise
    the index varies along that dim alone, which has the lane tile's size.
    """
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype not in (torch.int32, torch.int64):
        return False, None
    if node.target in (creation_ops.full, torch.ops.aten.full.default):
        fill = node.args[1]
        return type(fill) is int and 0 <= fill < 32, None
    first = node.args[0] if node.args else None
    if not isinstance(first, Node):
        return False, None
    if node.target is tile_ops.tile_index:
        return env.resolve_block_id(first.meta.get("val")) == block, 0
    source = first.meta.get("val")
    if not isinstance(source, torch.Tensor):
        return False, None
    entries: list[object] = []
    unit_dim = 0
    if node.target is view_ops.subscript:
        # Inserting unit axes or taking full slices preserves every bit of
        # the relative index, including its constancy across lanes.
        axes = node.args[1]
        if not isinstance(axes, (list, tuple)) or any(
            axis is not None and axis != slice(None) for axis in axes
        ):
            return False, None
        entries = list(axes)
    elif node.target is torch.ops.aten.unsqueeze.default:
        new = node.args[1]
        if type(new) is not int:
            return False, None
        unit_dim = new % val.ndim
    elif node.target is torch.ops.aten.bitwise_xor.Scalar:
        offset = node.args[1]
        if type(offset) is not int or not 0 <= offset < 32:
            return False, None
    elif node.target not in (
        torch.ops.aten.expand.default,
        torch.ops.prims.convert_element_type.default,
    ):
        return False, None
    bounded, dim = _bounded_index(first, block, env)
    if not bounded or dim is None:
        return bounded, None
    # Follow the lane's dim through the views: each subscript entry makes
    # one dim, and the k-th full slice keeps input dim k.
    if node.target is view_ops.subscript:
        kept = [i for i, axis in enumerate(entries) if axis is not None]
        dim = kept[dim] if dim < len(kept) else len(entries) + dim - len(kept)
    elif node.target is torch.ops.aten.unsqueeze.default:
        if unit_dim <= dim:
            dim += 1
    elif node.target is torch.ops.aten.expand.default:
        dim += val.ndim - source.ndim
    # An expand can stretch the lane's dim to another tile of the same size;
    # the index would then follow the lane along a dim that tile owns.
    if not 0 <= dim < val.ndim or env.resolve_block_id(val.shape[dim]) != block:
        return False, None
    return True, dim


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


def _owned_matrix_writes(cg: GenerateAST, block: int, row: int) -> bool:
    """The all-lane phase must not multiply scalar writes or atomics."""
    env = CompileEnvironment.current()
    if has_opaque_inline_asm(cg.codegen_graphs):
        return False
    used = False
    for graph in cg.codegen_graphs:
        for effect in graph.graph.nodes:
            if effect.target in atomic_ops.ATOMIC_OPS or (
                isinstance(effect.target, torch._ops.OpOverload)
                and effect.target._schema.is_mutable
            ):
                return False
            if effect.target is not memory_ops.store:
                continue
            if not isinstance(graph, RootGraphInfo):
                return False
            target, indexes = effect.args[:2]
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
            if (
                strides is None
                or columns is None
                or strides[1] != 1
                or strides[0] < columns
                or _tile_block(indexes[0], env) != row
                or not _lane_store_column(indexes[1], block, env)
            ):
                return False
            used = True
    return used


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
    bounded, lane_dim = _bounded_index(index, block, env)
    if not bounded:
        return False
    if lane_dim is None:
        return env.known_equal(
            tensor.shape[axis], indices.shape[axis]
        ) or env.known_equal(indices.shape[axis], 1)
    # The lane's own position must index the gathered axis, not another dim.
    return lane_dim == axis and env.known_equal(tensor.shape[axis], indices.shape[axis])
