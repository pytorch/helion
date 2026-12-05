from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops

if TYPE_CHECKING:
    from collections.abc import Callable

# Capability markers. Kernels outside this repository read them by module and
# name before they write a body in the form this module recognizes, and take
# another path when a marker is missing or is not the value they were written
# for (1). Keep each name in this module; a form or operand contract that
# stops serving such a body needs a new value, not a silent change
# (test_capability_markers_keep_their_module_name_and_value).
BLOCK_SCALED_ROW_PREFIX_ABI = 1
BLOCK_SCALED_LIVE_OUTPUT_SCALES_ABI = 1
BLOCK_SCALED_BATCHED_ROW_PREFIX_ABI = 1


@dataclass(frozen=True)
class RowPrefix:
    """Start/end are absolute in 2D, relative to the batch entry when batched."""

    bounds: torch.Tensor
    end: int
    start: int | None
    comparison_is_int32: bool


def _is_op(node: object, fn: object, nargs: int) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.target is fn
        and len(node.args) == nargs
        and not node.kwargs
    )


def holds_literal(operand: object, literal: int) -> bool:
    """Whether the integer type of ``operand`` holds ``literal``."""
    value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
    return (
        isinstance(value, torch.Tensor)
        and value.dtype in (torch.int32, torch.int64)
        and literal <= torch.iinfo(value.dtype).max
    )


def bound_load(
    node: object,
    resolve: Callable[[object], int | None],
    batch: torch.fx.Node | None,
    batches: int,
) -> tuple[torch.Tensor, int] | None:
    """An unmasked load of one entry of a uniform 1-D integer device tensor:
    the tensor and its index, 0 or 1 relative to ``batch`` when batched."""
    if not isinstance(node, torch.fx.Node) or not _is_op(node, memory_ops.load, 4):
        return None
    origin, indices, predicate, fill = node.args
    if (
        not isinstance(origin, torch.fx.Node)
        or not _is_op(origin, _tracing_ops._host_tensor, 1)
        or not isinstance(indices, (list, tuple))
        or len(indices) != 1
        or predicate is not None
        or fill is not None
    ):
        return None
    t = origin.meta.get("val")
    if (
        not isinstance(t, torch.Tensor)
        or t.ndim != 1
        or t.dtype not in (torch.int32, torch.int64)
    ):
        return None
    length = resolve(t.shape[0])
    index = indices[0]
    if batch is not None:
        if length != batches + 1 or resolve(t.stride(0)) != 1:
            return None
        if index is batch:
            return t, 0
        if (
            isinstance(index, torch.fx.Node)
            and _is_op(index, operator.add, 2)
            and index.args == (batch, 1)
        ):
            return t, 1
        return None
    return (
        (t, index)
        if length is not None and type(index) is int and 0 <= index < length
        else None
    )


def bound_span(
    limit: object,
    resolve: Callable[[object], int | None],
    batch: torch.fx.Node | None,
    batches: int,
) -> tuple[torch.Tensor, int, int] | None:
    """``bounds[end] - bounds[start]`` of one tensor: its ``(bounds, end,
    start)``, the indices ``(1, 0)`` relative to ``batch`` when batched."""
    if not isinstance(limit, torch.fx.Node) or not _is_op(
        limit, torch.ops.aten.sub.Tensor, 2
    ):
        return None
    end, start = (bound_load(arg, resolve, batch, batches) for arg in limit.args)
    if end is None or start is None or end[0] is not start[0]:
        return None
    if batch is not None and (end[1], start[1]) != (1, 0):
        return None
    return end[0], end[1], start[1]


def match_row_prefix(
    mask: object,
    row: object,
    resolve: Callable[[object], int | None],
    *,
    batch: torch.fx.Node | None = None,
    batches: int = 1,
) -> RowPrefix | None:
    """Match a broadcast row guard whose limit comes from a uniform device tensor."""
    if (
        not isinstance(mask, torch.fx.Node)
        or not _is_op(mask, view_ops.subscript, 2)
        or mask.args[1] != [slice(None), None]
    ):
        return None
    test = mask.args[0]
    if not isinstance(test, torch.fx.Node) or not _is_op(
        test, torch.ops.aten.lt.Tensor, 2
    ):
        return None
    axis, limit = test.args
    if (
        not isinstance(axis, torch.fx.Node)
        or not _is_op(axis, tile_ops.tile_index, 1)
        or axis.args[0] is not row
    ):
        return None
    row_value = axis.meta.get("val")
    limit_value = limit.meta.get("val") if isinstance(limit, torch.fx.Node) else None
    if not isinstance(row_value, torch.Tensor) or not isinstance(
        limit_value, torch.Tensor
    ):
        return None
    # A zero-dimensional int64 compared to an int32 tile is narrowed by
    # PyTorch's scalar promotion rule before comparison, even for large values.
    compare = torch.result_type(row_value, limit_value)
    if compare not in (torch.int32, torch.int64):
        return None
    if (
        batch is None
        and (end := bound_load(limit, resolve, batch, batches)) is not None
    ):
        return RowPrefix(*end, None, compare == torch.int32)
    span = bound_span(limit, resolve, batch, batches)
    if span is None:
        return None
    return RowPrefix(*span, compare == torch.int32)
