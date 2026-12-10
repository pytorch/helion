"""Proof pieces shared by CuTe's native whole-root block-scaled GEMM matchers, which prove a root graph node by node
before a native plan replaces it with one GEMM.  The backend-neutral recipes they build on are in
``helion/_compiler/mxfp8.py``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import creation_ops
from ...language import memory_ops
from ...language import view_ops
from ...language.matmul_ops import dot_scaled
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import subscript_tile_info
from ..mxfp8 import host_tensor
from ..mxfp8 import tile_load
from ..mxfp8 import unmask_zero_operand
from .fx_matcher import _ancestors
from .fx_matcher import call_node

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo


def is_zero_float32_carry(acc: object) -> bool:
    """A ``dot_scaled`` carry that adds nothing: absent, or an FP32 ``hl.zeros`` (``full`` of +0.0)."""
    return acc is None or (
        isinstance(acc, torch.fx.Node)
        and acc.target is creation_ops.full
        and isinstance(acc.args[1], (int, float))
        and acc.args[1] == 0
        and math.copysign(1, acc.args[1]) > 0
        and acc.meta["val"].dtype == torch.float32
    )


def store_only_root_axes(
    root: GraphInfo,
    store: torch.fx.Node,
    rows: Sequence[object],
    ir: DeviceIR,
    *,
    any_order: bool = False,
) -> tuple[int, ...] | None:
    """The canonical block ids of the ``rows`` tile indices when the root computes nothing but ``store`` and its
    grid is exactly those tiles, unoffset and not of a fixed block size; else None.  The grid lists the tiles in
    ``rows`` order, or, with ``any_order``, in any order (the result stays in ``rows`` order)."""
    env = CompileEnvironment.current()
    allowed = _ancestors(store)
    if any(node.op != "output" and node not in allowed for node in root.graph.nodes):
        return None
    axes = []
    for row in rows:
        tile = subscript_tile_info(env, row)
        if (
            tile is None
            or not env.known_equal(tile.offset, 0)
            or tile.block_size is not None
        ):
            return None
        axes.append(env.canonical_block_id(tile.block_id))
    grid = tuple(ir.grid_block_ids[0])
    if grid != tuple(axes) and not (
        any_order and len(set(axes)) == len(axes) and sorted(grid) == sorted(axes)
    ):
        return None
    return tuple(axes)


def sm120_single_store_root(
    graphs: Sequence[GraphInfo], ir: DeviceIR
) -> tuple[GraphInfo, list[torch.fx.Node], torch.fx.Node] | None:
    """``(root, dots, store)`` of a kernel an SM120 whole-root GEMM plan may replace: an SM120 target, one root
    graph and one phase, and exactly one ``hl.store`` in the root (``dots`` are the root's ``dot_scaled`` nodes);
    else None."""
    capability = CompileEnvironment.current().config_spec.target_device_capability
    if (
        capability is None
        or capability[0] != 12
        or len(ir.root_ids) != 1
        or len(ir.phases) != 1
    ):
        return None
    root = graphs[ir.root_ids[0]]
    stores = list(root.graph.find_nodes(op="call_function", target=memory_ops.store))
    if len(stores) != 1:
        return None
    return (
        root,
        list(root.graph.find_nodes(op="call_function", target=dot_scaled)),
        stores[0],
    )


def covers_output(
    output: torch.Tensor,
    axes: Sequence[int],
    extents: Sequence[int],
    resolve: Callable[[object], int | None],
) -> bool:
    """``output`` has shape ``extents`` and the root tiles ``axes`` (``store_only_root_axes``) iterate over exactly
    those extents, so the plan's GEMM writes the output the root's tiles do; ``resolve`` maps a size to its keyed
    integer."""
    env = CompileEnvironment.current()
    # ``size``, not ``numel``: a grid bound that is a device value has none.
    return tuple(resolve(x) for x in output.shape) == tuple(extents) and all(
        resolve(env.block_sizes[axis].size) == extent
        for axis, extent in zip(axes, extents, strict=True)
    )


def k_contiguous_rows(strides: Sequence[int | None], row_extent: int) -> bool:
    """A TMA-loadable operand: (row, K) element ``strides`` with unit K stride and 16-byte aligned rows of at
    least ``row_extent`` bytes (one-byte elements)."""
    row_stride, k_stride = strides
    return (
        k_stride == 1
        and row_stride is not None
        and row_stride >= row_extent
        and row_stride % 16 == 0
    )


def mn_major_scale_words(strides: Sequence[int | None], rows: int) -> bool:
    """Packed int32 scale words a native plan reads in place: (row, word) element ``strides`` with a unit row
    stride (M/N-major) and a word stride of at least ``rows`` elements that is a multiple of 4 (16-byte aligned
    word columns)."""
    row_stride, word_stride = strides
    return (
        row_stride == 1
        and word_stride is not None
        and word_stride >= rows
        and word_stride % 4 == 0
    )


def both_orders(node: torch.fx.Node) -> tuple[tuple[object, object], ...]:
    """Both orders of a binary node's operands, for matching an op whose operands commute exactly (IEEE ``+``,
    ``*``)."""
    return ((node.args[0], node.args[1]), (node.args[1], node.args[0]))


def rounding(node: object) -> tuple[object, torch.dtype] | None:
    """``(x, dtype)`` of ``x.to(dtype)``, or None."""
    convert = call_node(node, torch.ops.prims.convert_element_type.default, 2)
    if convert is None or not isinstance(convert.args[1], torch.dtype):
        return None
    return convert.args[0], convert.args[1]


def strip_round(node: object, dtype: torch.dtype) -> object:
    """``x.to(dtype)`` -> ``x``; None for anything else."""
    found = rounding(node)
    return found[0] if found is not None and found[1] == dtype else None


def is_fp32_scaled_dot(dot: torch.fx.Node, fmt: str) -> bool:
    """``dot`` is ``hl.dot_scaled(a, sa, fmt, b, sb, fmt)`` (positional, both operands in ``fmt``) with an FP32
    result and a zero FP32 carry: the whole product a native GEMM's accumulator holds."""
    return (
        len(dot.args) == 8
        and fmt == dot.args[2]
        and fmt == dot.args[5]
        and dot.args[7] in (None, torch.float32)
        and not dot.kwargs
        and dot.meta["val"].dtype == torch.float32
        and is_zero_float32_carry(dot.args[6])
    )


def full_k_dot(
    dot: torch.fx.Node, fmt: str
) -> (
    tuple[tuple[torch.Tensor, list[object]], tuple[torch.Tensor, list[object]], bool]
    | None
):
    """``(lhs, rhs, permuted)`` of a full-K ``hl.dot_scaled(a[row, :], sa, fmt, b, sb, fmt)`` with an FP32 result
    and a zero FP32 carry, or None.  ``lhs`` / ``rhs`` are the ``tile_load`` of each operand (zero masking
    stripped); ``b`` is ``w[col, :].T`` (``permuted``) or ``w[:, col]``, and each operand's K index is a full
    slice."""
    if not is_fp32_scaled_dot(dot, fmt):
        return None
    lhs = tile_load(unmask_zero_operand(dot.args[0]))
    rhs_node = unmask_zero_operand(dot.args[3])
    permute = call_node(rhs_node, torch.ops.aten.permute.default, 2)
    permuted = False
    if permute is not None and permute.args[1] == [1, 0]:
        permuted = True
        rhs_node = unmask_zero_operand(permute.args[0])
    rhs = tile_load(rhs_node)
    if (
        lhs is None
        or rhs is None
        or lhs[1][1] != slice(None)
        or rhs[1][1 if permuted else 0] != slice(None)
    ):
        return None
    return lhs, rhs, permuted


def full_k_scale(
    node: object, row: object, dtypes: Sequence[torch.dtype]
) -> torch.Tensor | None:
    """The scale tensor (one of ``dtypes``) of an operand indexed by ``row``: the whole tensor, as
    ``expose_dot_scaled_scales`` substitutes it, or its full-K load ``s[row, :]``; else None."""
    host = host_tensor(node)
    if host is not None:
        return host if host.dtype in dtypes else None
    loaded = tile_load(node)
    if (
        loaded is not None
        and loaded[1] == [row, slice(None)]
        and loaded[0].dtype in dtypes
    ):
        return loaded[0]
    return None


def node_shape(node: object) -> tuple[int | torch.SymInt, ...] | None:
    """The shape of a tensor-valued FX node, or None."""
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return tuple(value.shape) if isinstance(value, torch.Tensor) else None


def store_target(store: torch.fx.Node, rows: Sequence[object]) -> torch.Tensor | None:
    """The output tensor of an unmasked ``out[rows...] = value`` store with exactly these indices, or None."""
    output = host_tensor(store.args[0])
    if (
        output is None
        or len(store.args) != 4
        or store.args[3] is not None
        or store.kwargs
        or list(cast("Sequence[object]", store.args[1])) != list(rows)
    ):
        return None
    return output


def vector_load(node: object) -> tuple[torch.Tensor, list[object]] | None:
    """A 1-D unmasked ``hl.load`` of an FP32 host tensor, as ``(tensor, indices)`` (``mxfp8.tile_load`` at rank 1)."""
    loaded = tile_load(node, ndim=1)
    if loaded is None or loaded[0].dtype != torch.float32:
        return None
    return loaded


def broadcast_vector(node: object, index: object, axis: int) -> torch.Tensor | None:
    """The FP32 vector ``v`` of ``v[index]`` broadcast over a 2-D tile with the loaded tile on ``axis``, or None.

    ``axis=0`` (one value per row): an [index tile, 1] view (``v[index][:, None]``, ``.unsqueeze(1)``,
    ``.view(-1, 1)``).  ``axis=1`` (one value per column): the 1-D load itself or a [1, index tile] view
    (``v[index][None, :]``, ``.unsqueeze(0)``, ``.view(1, -1)``).  Either optionally expanded.  The view's shape
    must put the loaded tile on ``axis`` and a static unit on the other axis: a view the other way round (or, for
    ``axis=0``, the bare 1-D load) broadcasts along the other axis and is refused.
    """
    env = CompileEnvironment.current()
    node = unmask_zero_operand(node)
    expand = call_node(node, torch.ops.aten.expand.default, 2)
    if expand is not None:
        node = unmask_zero_operand(expand.args[0])
    loaded = vector_load(node)
    if loaded is not None:
        # A 1-D tile broadcasts as a [1, tile] row.
        return loaded[0] if axis == 1 and loaded[1] == [index] else None
    if not isinstance(node, torch.fx.Node) or node.kwargs or not node.args:
        return None
    source = unmask_zero_operand(node.args[0])
    loaded, loaded_shape, shape = (
        vector_load(source),
        node_shape(source),
        node_shape(node),
    )
    if (
        loaded is None
        or loaded[1] != [index]
        or loaded_shape is None
        or len(loaded_shape) != 1
        or shape is None
        or len(shape) != 2
    ):
        return None
    if node.target is view_ops.subscript:
        viewed = list(cast("Sequence[object]", node.args[1])) == (
            [slice(None), None] if axis == 0 else [None, slice(None)]
        )
    elif node.target is torch.ops.aten.unsqueeze.default:
        viewed = len(node.args) == 2 and node.args[1] in (
            (1, -1) if axis == 0 else (0, -2)
        )
    else:
        viewed = node.target in (
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
        )
    unit = shape[1 - axis]
    if (
        not viewed
        or type(unit) is not int
        or unit != 1
        or not env.known_equal(shape[axis], loaded_shape[0])
    ):
        return None
    return loaded[0]
