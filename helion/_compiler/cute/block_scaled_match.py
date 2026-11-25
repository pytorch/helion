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
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import subscript_tile_info
from ..mxfp8 import host_tensor
from ..mxfp8 import tile_load
from ..mxfp8 import unmask_zero_operand
from .fx_matcher import _ancestors
from .fx_matcher import call_node

if TYPE_CHECKING:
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
    root: GraphInfo, store: torch.fx.Node, rows: Sequence[object], ir: DeviceIR
) -> tuple[int, ...] | None:
    """The canonical block ids of the ``rows`` tile indices when the root computes nothing but ``store`` and its
    grid is exactly those tiles, unoffset and not of a fixed block size; else None."""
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
    if tuple(ir.grid_block_ids[0]) != tuple(axes):
        return None
    return tuple(axes)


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


def rounding(node: object) -> tuple[object, torch.dtype] | None:
    """``(x, dtype)`` of ``x.to(dtype)``, or None."""
    convert = call_node(node, torch.ops.prims.convert_element_type.default, 2)
    if convert is None or not isinstance(convert.args[1], torch.dtype):
        return None
    return convert.args[0], convert.args[1]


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
