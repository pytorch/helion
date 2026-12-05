"""Rows of a batched whole-K MXFP8 contraction stored compactly in a flat
buffer, behind a device offset.

The store of ``block_scaled_dot``'s form may name its elements in a
one-dimensional destination,

    live = bounds[e + 1] - bounds[e]
    first = base[c].to(torch.int64) // unit + bounds[e].to(torch.int64) * N
    index = first + m.index[:, None].to(torch.int64) * N + n.index[None, :]
    hl.store(flat, [index], acc.to(flat.dtype), extra_mask=(m.index < live)[:, None])

which puts the live rows of batch ``e`` behind those of the batches in front
of it (``bounds`` is the tensor of the row bound, so the rows of one batch
end where the next batch's begin) from element ``base[c] // unit`` of
``flat``: ``N`` is the row length, ``c`` an integer and ``unit`` a power of
two (a byte offset of a buffer of two-byte elements is divided by two). The
consumer reads the two entries once a batch and adds the element they name
to every address of its epilogue; nothing else of the contraction changes,
and a batch without live rows stores nothing.

The sum may be written in any order, but every term that holds a device
value is computed in 64 bits, as the consumer computes it: a zero-dimensional
int64 added to an int32 tile index is an int32 sum in PyTorch, which wraps
where the consumer does not, so that form is declined. The tile terms alone
may be 32-bit (a row of a batch times ``N`` is below 2**31).

This is the store of a result another kernel keeps for a later call, in an
arena whose fields a device planner places: the rows go where they are kept,
and no pass copies them there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ...language import memory_ops
from ...language import tile_ops
from .block_scaled_row_prefix import _is_op
from .block_scaled_row_prefix import bound_load
from .block_scaled_row_prefix import holds_literal

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node

# Capability marker. Kernels outside this repository read it by module and
# name before they write a body in the form this module recognizes, and take
# another path when it is missing or is not the value they were written for
# (1). A form or operand contract that stops serving such a body needs a new
# value, not a silent change
# (test_capability_marker_keeps_its_module_name_and_value of
# test/test_cute_batched_mxfp8.py).
BLOCK_SCALED_ROW_BASE_ABI = 1


@dataclass(frozen=True)
class RowBase:
    """Element ``(base[index] >> shift) + bounds[batch] * columns`` of a flat
    destination holds the first row of ``batch``."""

    base: torch.Tensor
    index: int
    shift: int
    # The store's batch (its ``tile_begin``), row tile and column tile.
    batch: Node
    row: Node
    column: Node
    columns: int
    # The load of the rows in front of the batch: ``bounds[batch]``.
    front: Node


def _tile_axis(node: object, entries: list[object]) -> Node | None:
    """The tile whose index tensor ``node`` broadcasts along ``entries``
    (``tile.index[:, None]`` or ``tile.index[None, :]``)."""
    if not isinstance(node, torch.fx.Node) or not _is_op(node, memory_ops.load, 4):
        return None
    source, indices, predicate, fill = node.args
    if (
        not isinstance(source, torch.fx.Node)
        or not _is_op(source, tile_ops.tile_index, 1)
        or indices != entries
        or predicate is not None
        or fill is not None
        or not isinstance(source.args[0], torch.fx.Node)
    ):
        return None
    return source.args[0]


# The terms of the form's index: the offset, the rows in front of the batch,
# the row and the column.
_TERMS = 4


def _terms(
    node: object, scale: int, wide: bool, out: list[tuple[object, int, bool]]
) -> bool:
    """Flatten an integer sum into ``(leaf, multiplier, wide)`` terms:
    ``wide`` while every sum, product and cast above the leaf is int64. The
    form has ``_TERMS`` of them: the walk ends at the next one, so a sum
    that shares its operands (``x + x``, over and over) is not walked along
    each of its paths."""
    if len(out) > _TERMS:
        return False
    if type(node) is int:
        out.append((node, scale, wide))
        return True
    if not isinstance(node, torch.fx.Node):
        return False
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return False
    below = wide and value.dtype == torch.int64
    binary = len(node.args) == 2 and not node.kwargs
    if binary and node.target is torch.ops.aten.add.Tensor:
        return all(_terms(arg, scale, below, out) for arg in node.args)
    if binary and node.target is torch.ops.aten.mul.Tensor:
        inner, factor = node.args
        if type(inner) is int:
            inner, factor = factor, inner
        if type(factor) is int and factor > 0 and holds_literal(node, factor):
            return _terms(inner, scale * factor, below, out)
        return False
    if (
        binary
        and node.target is torch.ops.prims.convert_element_type.default
        and node.args[1] == torch.int64
    ):
        return _terms(node.args[0], scale, below, out)
    out.append((node, scale, wide))
    return True


def _base_entry(
    node: Node, resolve: Callable[[object], int | None]
) -> tuple[torch.Tensor, int, int] | None:
    """``base[c]`` or ``base[c] // unit`` of a one-dimensional integer
    device tensor of unit stride, ``unit`` a power of two below 2**32: the
    tensor, ``c`` and the shift. The division rounds down, as an arithmetic
    shift does. (The stride and the shift's bound are the host wrapper's
    contract for the offsets: a plan it would refuse is declined here, where
    the decline has a reason.)"""
    shift = 0
    if (
        node.target is torch.ops.aten.div.Tensor_mode
        and len(node.args) == 2
        and node.kwargs == {"rounding_mode": "floor"}
    ):
        source, unit = node.args
        if (
            type(unit) is not int
            or unit <= 0
            or unit & (unit - 1)
            or not isinstance(source, torch.fx.Node)
            # The source divides in the type of the offset it loaded: a unit
            # that type does not hold wraps there (2**31 on an int32 offset
            # divides by -2**31), where the consumer shifts in 64 bits.
            or not holds_literal(source, unit)
        ):
            return None
        node = source
        shift = unit.bit_length() - 1
    if (
        node.target is torch.ops.prims.convert_element_type.default
        and len(node.args) == 2
        and node.args[1] == torch.int64
        and not node.kwargs
        and isinstance(node.args[0], torch.fx.Node)
    ):
        node = node.args[0]
    entry = bound_load(node, resolve, None, 1)
    if entry is None or shift >= 32 or resolve(entry[0].stride(0)) != 1:
        return None
    return (*entry, shift)


def match_row_base(
    store: Node, resolve: Callable[[object], int | None]
) -> RowBase | None:
    """Match the one index of a store into a flat destination (module
    docstring). The caller checks ``front`` against the row bound's tensor
    and ``columns`` against the row length."""
    indices = store.args[1]
    if not isinstance(indices, (list, tuple)) or len(indices) != 1:
        return None
    index = indices[0]
    if (
        not isinstance(index, torch.fx.Node)
        or not isinstance(value := index.meta.get("val"), torch.Tensor)
        or value.dtype != torch.int64
    ):
        return None
    terms: list[tuple[object, int, bool]] = []
    if not _terms(index, 1, True, terms) or len(terms) != _TERMS:
        return None
    row = column = front = batch = base = None
    columns = scaled = None
    for leaf, scale, wide in terms:
        if not isinstance(leaf, torch.fx.Node):
            return None
        if (tile := _tile_axis(leaf, [slice(None), None])) is not None:
            if row is not None:
                return None
            row, columns = tile, scale
        elif (tile := _tile_axis(leaf, [None, slice(None)])) is not None:
            if column is not None or scale != 1:
                return None
            column = tile
        elif not wide:
            # A device value in a 32-bit sum wraps where the consumer does not.
            return None
        elif (
            _is_op(leaf, memory_ops.load, 4)
            and isinstance(leaf.args[1], (list, tuple))
            and len(leaf.args[1]) == 1
            and isinstance(begin := leaf.args[1][0], torch.fx.Node)
            and _is_op(begin, tile_ops.tile_begin, 1)
        ):
            if front is not None:
                return None
            front, batch, scaled = leaf, begin, scale
        else:
            if base is not None or scale != 1:
                return None
            base = _base_entry(leaf, resolve)
            if base is None:
                return None
    if (
        row is None
        or column is None
        or front is None
        or batch is None
        or base is None
        or columns is None
        or scaled != columns
    ):
        return None
    return RowBase(*base, batch, row, column, columns, front)
