"""A contraction-axis prefix of the batched whole-K MXFP8 contraction.

The four operands of ``block_scaled_dot``'s form may be loaded under one
mask of the K axis,

    span = bounds[e + 1] - bounds[e]
    keep = hl.arange(K) // block * block < span
    kept = hl.arange(K // 32) // (block // 32) * block < span
    left = hl.load(sa, [e, atoms(m, g)], extra_mask=kept[None, :])
    right = hl.load(sw, [e, atoms(n, g)], extra_mask=kept[None, :])
    lhs = hl.load(a, [e, m, slice(None)], extra_mask=keep[None, :])
    rhs = hl.load(w, [e, n, slice(None)], extra_mask=keep[None, :])
    acc = hl.dot_scaled(lhs, left, "e4m3", rhs.T, right, "e4m3")

which keeps every whole ``block``-element K block that begins before the
batch's device bound: ``keep`` names the block of every K element and
``kept`` that of every 32-element scale group. A masked element is zero and
a masked scale the smallest one, whatever bytes the tensors hold there, so
a block past the bound adds nothing to any sum: the consumer neither loads
nor multiplies it, and a batch that keeps no block stores the epilogue of a
zero sum. The mask is in whole blocks so that this is exact for every
bound: the consumer's K tiles divide ``block``, and no tile is partly
masked. A scale left unmasked could make a masked product a NaN (a zero
times an infinite scale), which skipping the block would hide: that form is
declined.

This is the contraction of a weight gradient over the routed rows of each
batch: its K axis is the row slab, of which a call fills a device-known
prefix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .block_scaled_provenance import _full_range
from .block_scaled_row_prefix import bound_span
from .block_scaled_row_prefix import holds_literal

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node

# Capability marker. Kernels outside this repository read it by module and
# name before they write a body in the form this module recognizes, and take
# another path when it is missing or is not the value they were written for
# (1). A form or operand contract that stops serving such a body needs a new
# value, not a silent change
# (test_capability_marker_keeps_its_module_name_and_value).
BLOCK_SCALED_K_PREFIX_ABI = 1


@dataclass(frozen=True)
class KPrefix:
    """The K blocks of ``block`` elements that begin before
    ``bounds[batch + 1] - bounds[batch]``."""

    bounds: torch.Tensor
    block: int
    comparison_is_int32: bool


def k_prefix_block(test: object, unit: int = 1) -> tuple[int, int] | None:
    """``(block, extent)`` of ``arange(extent) // (block // unit) * block <
    limit``: the K block of every position, positions ``unit`` elements
    apart (1 for the data, 32 for its scale groups)."""
    if (
        not isinstance(test, torch.fx.Node)
        or test.target is not torch.ops.aten.lt.Tensor
        or len(test.args) != 2
        or test.kwargs
    ):
        return None
    position = test.args[0]
    if (
        not isinstance(position, torch.fx.Node)
        or position.target is not torch.ops.aten.mul.Tensor
        or len(position.args) != 2
        or position.kwargs
    ):
        return None
    quotient, block = position.args
    if (
        type(block) is not int
        or block <= 0
        or block % unit
        or not isinstance(quotient, torch.fx.Node)
        or quotient.target is not torch.ops.aten.div.Tensor_mode
        or len(quotient.args) != 2
        or quotient.kwargs != {"rounding_mode": "floor"}
        or type(quotient.args[1]) is not int
        or quotient.args[1] != block // unit
    ):
        return None
    index = quotient.args[0]
    # The source divides and multiplies in the type of its positions: a
    # literal that type does not hold wraps there (a block of 2**32 + 128 on
    # 32-bit positions multiplies by 128), where the plan takes it whole.
    if not holds_literal(index, block // unit) or not holds_literal(quotient, block):
        return None
    extent = _full_range(index) if isinstance(index, torch.fx.Node) else None
    return None if extent is None else (block, extent)


def _comparison(test: Node) -> torch.dtype | None:
    """The integer type ``position < limit`` is compared in. As for a row
    prefix: a zero-dimensional int64 limit is narrowed to the int32 of the
    positions before the comparison."""
    position, limit = test.args
    if not isinstance(position, torch.fx.Node) or not isinstance(limit, torch.fx.Node):
        return None
    position_value = position.meta.get("val")
    limit_value = limit.meta.get("val")
    if not isinstance(position_value, torch.Tensor) or not isinstance(
        limit_value, torch.Tensor
    ):
        return None
    compare = torch.result_type(position_value, limit_value)
    return compare if compare in (torch.int32, torch.int64) else None


def same_k_prefix(test: object, scale_test: object) -> bool:
    """Whether ``scale_test`` masks the 32-element scale groups of exactly
    the K blocks ``test`` masks: the same block, extent and limit, compared
    at the same width. (A limit of 2**31 or more wraps in a 32-bit
    comparison and not in a 64-bit one: masks of two widths keep different
    blocks, and the consumer has one count of K tiles for data and scales.)"""
    data, groups = k_prefix_block(test), k_prefix_block(scale_test, 32)
    if (
        data is None
        or groups is None
        or not isinstance(test, torch.fx.Node)
        or not isinstance(scale_test, torch.fx.Node)
    ):
        return False
    width = _comparison(test)
    return (
        data[0] == groups[0]
        and data[1] == 32 * groups[1]
        and test.args[1] is scale_test.args[1]
        and width is not None
        and width == _comparison(scale_test)
    )


def match_k_prefix(
    test: Node,
    depth: int,
    resolve: Callable[[object], int | None],
    *,
    batch: Node,
    batches: int,
) -> KPrefix | None:
    """Match the K test of a batch's operand mask over the whole ``depth``."""
    parsed = k_prefix_block(test)
    if parsed is None or parsed[1] != depth:
        return None
    span = bound_span(test.args[1], resolve, batch, batches)
    compare = _comparison(test)
    if span is None or compare is None:
        return None
    return KPrefix(span[0], parsed[0], compare == torch.int32)
