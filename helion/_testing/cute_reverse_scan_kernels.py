"""Reverse scans whose lane loop also wraps a device loop reducing over the scan.

Shared by the CuTe scan codegen tests (``test/test_cute_scan_lowering.py``)
and their GPU twins (``test/test_cute_scan_numerics.py``).  Under a config
where one thread walks the scanned row, the scan's descending lane loop
also wraps the device loop, whose reduction over the same lanes
``interchange_lane_outside_serial_reductions`` reruns in a second nest.

The last four scan the rows of a two-dimensional tile beside an atomic per
column: where one thread walks the tile, the atomic is the same in every
row and stays in the descending row lane loop, around the column loop.
"""

from __future__ import annotations

import torch

import helion.language as hl


def reverse_scan_then_row_sums(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    totals = x.new_empty([x.size(0), y.size(1)])
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        for tile_k in hl.tile(y.size(1)):
            totals[i, tile_k] = y[i, tile_k, :].sum(-1)
    return out, totals


def reverse_scan_then_column_sums(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros([x.size(1)], dtype=torch.float32, device=x.device)
    suffix = torch.empty_like(w)
    for tile_b in hl.tile(x.size(0)):
        suffix[tile_b] = hl.cumsum(w[tile_b], dim=0, reverse=True)
        for tile_m in hl.tile(x.size(1)):
            hl.atomic_add(sums, [tile_m], x[tile_b, tile_m].sum(dim=0))
    return sums, suffix


def reverse_scan_then_centering(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centers each ``y[i, k, :]`` in place."""
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        for tile_k in hl.tile(y.size(1)):
            row = y[i, tile_k, :]
            y[i, tile_k, :] = row - row.sum(-1, keepdim=True)
    return out, y


def reverse_scan_then_centering_with_totals(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centers each ``y[i, k, :]`` in place and adds up, per column, the
    rows the loop over ``k`` read: the first nest keeps that load of ``y``
    ahead of the update, each iteration reading only its own row."""
    out = torch.empty_like(x)
    totals = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        acc = hl.zeros([i, y.size(2)], dtype=torch.float32)
        for k in hl.grid(y.size(1)):
            row = y[i, k, :]
            acc = acc + row
            y[i, k, :] = row - row.sum(-1, keepdim=True)
        totals[i, :] = acc
    return out, y, totals


def reverse_scans_in_two_loops_over_one_block(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A reverse scan of ``x`` in one loop over the columns and one of ``y``
    in a second loop over the same registered block size, whose lane loop
    has the first one's lane variable."""
    first = torch.empty_like(x)
    second = torch.empty_like(y)
    block = hl.register_block_size(x.size(1))
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1), block_size=block):
            first[i, j] = hl.cumsum(x[i, j], dim=1, reverse=True)
        for k in hl.tile(y.size(1), block_size=block):
            second[i, k] = hl.cumsum(y[i, k], dim=1, reverse=True)
    return first, second


def reverse_then_forward_scans_in_two_loops_over_one_block(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """As above, the second scan forwards."""
    first = torch.empty_like(x)
    second = torch.empty_like(y)
    block = hl.register_block_size(x.size(1))
    for i in hl.tile(x.size(0)):
        for j in hl.tile(x.size(1), block_size=block):
            first[i, j] = hl.cumsum(x[i, j], dim=1, reverse=True)
        for k in hl.tile(y.size(1), block_size=block):
            second[i, k] = hl.cumsum(y[i, k], dim=1)
    return first, second


def reverse_row_scan_with_column_counts(
    x: torch.Tensor, hits: torch.Tensor
) -> torch.Tensor:
    """Counts every column of ``x[b]`` once in ``hits[b]``."""
    out = torch.empty_like(x)
    for b in hl.tile(x.size(0)):
        for r, c in hl.tile([x.size(1), x.size(2)]):
            hl.atomic_add(hits, [b, c], 1.0)
            out[b, r, c] = hl.cumsum(x[b, r, c], dim=1, reverse=True)
    return out


def root_reverse_row_scan_with_column_counts(
    x: torch.Tensor, hits: torch.Tensor
) -> torch.Tensor:
    """Counts every column of ``x`` once in ``hits``."""
    out = torch.empty_like(x)
    for r, c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(hits, [c], 1.0)
        out[r, c] = hl.cumsum(x[r, c], dim=0, reverse=True)
    return out


def reverse_row_scan_after_column_bumps(x: torch.Tensor) -> torch.Tensor:
    """Adds one to the fourth row of each row tile of ``x[b]`` in place,
    which the scan of that tile then reads."""
    out = torch.empty_like(x)
    for b in hl.tile(x.size(0)):
        for r, c in hl.tile([x.size(1), x.size(2)]):
            hl.atomic_add(x, [b, r.begin + 3, c], 1.0)
            out[b, r, c] = hl.cumsum(x[b, r, c], dim=1, reverse=True)
    return out


def root_reverse_row_scan_after_column_bumps(x: torch.Tensor) -> torch.Tensor:
    """Adds one to the fourth row of each row tile of ``x`` in place, which
    the scan of that tile then reads."""
    out = torch.empty_like(x)
    for r, c in hl.tile([x.size(0), x.size(1)]):
        hl.atomic_add(x, [r.begin + 3, c], 1.0)
        out[r, c] = hl.cumsum(x[r, c], dim=0, reverse=True)
    return out
