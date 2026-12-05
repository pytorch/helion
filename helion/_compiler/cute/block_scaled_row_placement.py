"""Prove finite, unique row destinations from a source-expressed forward/inverse map."""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from .block_scaled_provenance import subscript_tile

# Capability marker: see the note in block_scaled_row_prefix.
BLOCK_SCALED_OWNED_ROW_PLACEMENT_ABI = 1

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


@dataclass(frozen=True)
class RowPlacement:
    routes: torch.Tensor
    owners: torch.Tensor
    other: torch.Tensor
    slots: int
    m: int
    batch: Node
    row: Node
    column: Node
    live: Node


def _op(value: object, f: object, n: int) -> tuple | None:
    if (
        not isinstance(value, Node)
        or value.target is not f
        or len(value.args) != n
        or value.kwargs
    ):
        return None
    return value.args


def _host(node: object, dtype: torch.dtype) -> torch.Tensor | None:
    if _op(node, _tracing_ops._host_tensor, 1) is None or not isinstance(node, Node):
        return None
    val = node.meta.get("val")
    return val if isinstance(val, torch.Tensor) and val.dtype == dtype else None


def _load(node: object) -> tuple | None:
    args = _op(node, memory_ops.load, 4)
    return args[:2] if args and args[2:] == (None, None) else None


def match_row_placement(
    stores: Sequence[Node], resolve: Callable[[object], int | None]
) -> RowPlacement | None:
    """Accept exactly two independent matrices, sharing value and one inverse table.

    If two computations both write a given (peer, slot), its unique owner value
    must equal both e*M+m tags. Tag injectivity follows from the proved extents.
    No value from a device table is used as a raw address.
    """
    if len(stores) != 2:
        return None
    op = torch.ops.aten
    first = None
    for peer, store in enumerate(stores):
        args = _op(store, memory_ops.store, 4)
        if not args or not isinstance(args[1], (list, tuple)) or len(args[1]) != 2:
            return None
        dest = _host(args[0], torch.bfloat16)
        offset, col = args[1]
        # A store at ``[slot, n.index]`` writes the columns of the tile ``n``.
        col = subscript_tile(col)
        rem = _op(offset, op.remainder.Scalar, 2)
        guard = _op(args[3], op.bitwise_and.Tensor, 2)
        if dest is None or not rem or not guard or not isinstance(col, Node):
            return None
        code, slots = rem
        live, mask = guard
        broadcast = _op(mask, view_ops.subscript, 2)
        loaded = _load(code)
        if (
            type(slots) is not int
            or not 0 < slots < (1 << 30)
            or not broadcast
            or broadcast[1] != [slice(None), None]
            or not loaded
            or not isinstance(loaded[1], (tuple, list))
            or len(loaded[1]) != 2
            or not isinstance(live, Node)
        ):
            return None
        route = _host(loaded[0], torch.int32)
        batch, row = loaded[1]
        # ``routes[e, m.index]`` reads the rows of the tile ``m``.
        row = subscript_tile(row)
        both = _op(broadcast[0], op.bitwise_and.Tensor, 2)
        if (
            route is None
            or not isinstance(row, Node)
            or not isinstance(batch, Node)
            or not both
        ):
            return None
        which = _op(both[0], op.eq.Scalar, 2)
        owner = _op(both[1], op.eq.Tensor, 2)
        if not which or type(which[1]) is not int or which[1] != peer or not owner:
            return None
        div = which[0]
        if (
            not isinstance(div, Node)
            or div.target is not op.div.Tensor_mode
            or len(div.args) != 2
            or type(div.args[1]) is not int
            or div.args != (code, slots)
            or div.kwargs != {"rounding_mode": "floor"}
        ):
            return None
        reverse = _load(owner[0])
        tag = _op(owner[1], op.add.Tensor, 2)
        if (
            not reverse
            or not isinstance(reverse[1], (tuple, list))
            or len(reverse[1]) != 2
            or type(reverse[1][0]) is not int
            or reverse[1] != [peer, offset]
            or not tag
        ):
            return None
        inv = _host(reverse[0], torch.int32)
        mul = _op(tag[1], operator.mul, 2)
        if (
            inv is None
            or not mul
            or mul[0] is not batch
            or type(mul[1]) is not int
            or _op(tag[0], tile_ops.tile_index, 1) != (row,)
        ):
            return None
        m = mul[1]
        # All metadata is read-only, bounded and keyed. Check uniform row pitch
        # before the native tensor layout becomes part of the cache key.
        if (
            route.ndim != 2
            or inv.ndim != 2
            or dest.ndim != 2
            or not route.is_contiguous()
            or not inv.is_contiguous()
            or not dest.is_contiguous()
            or tuple(map(resolve, inv.shape)) != (2, slots)
            or resolve(route.shape[1]) != m
            or resolve(dest.shape[0]) != slots
            or not 1 < m < (1 << 31)
        ):
            return None
        match = RowPlacement(route, inv, dest, slots, m, batch, row, col, live)
        if first is not None and not (
            match.routes is first.routes
            and match.owners is first.owners
            and match.other is not first.other
            and match.slots == first.slots
            and match.m == first.m
            and match.batch is first.batch
            and match.row is first.row
            and match.column is first.column
            and match.live is first.live
            and args[2] is stores[0].args[2]
        ):
            return None
        first = match
    return first
