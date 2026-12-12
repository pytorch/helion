"""Kernel bodies with new axes (``None``) in their subscripts, each beside
the same kernel without them, and what they compute in eager PyTorch: the
CPU tests of the memory-op facts and the GPU result tests share them.

A new axis takes a position of a subscript and indexes no dim of the
tensor, so every other entry indexes the dim it indexes without it."""

from __future__ import annotations

import torch

import helion.language as hl


def tiles(
    x: torch.Tensor, bias: torch.Tensor, col: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = (
            x[tile_m, tile_n]
            + bias[tile_n]
            + col[tile_m][:, None]
            + table[1, tile_n]
            + table[2, tile_n]
            + bias[tile_n]
        )
    return out


def tiles_new_axes(
    x: torch.Tensor, bias: torch.Tensor, col: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = (
            x[tile_m, tile_n]
            # A new axis first, last, ahead of an integer and behind one,
            # and beside an ellipsis.
            + bias[None, tile_n]
            + col[tile_m, None]
            + table[None, 1, tile_n]
            + table[2, None, tile_n]
            + bias[None, ..., tile_n]
        )
    return out


def tiles_reference(
    x: torch.Tensor, bias: torch.Tensor, col: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """``tiles`` and ``tiles_new_axes`` in eager PyTorch."""
    return x + bias + col[:, None] + table[1] + table[2] + bias


def indices(x: torch.Tensor, wide: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        out[tile_m, tile_n] = (
            x[tile_m, tile_n]
            + wide[tile_m, tile_n.index * 2]
            + wide[tile_m, tile_n.index + 3]
            + x[rows[tile_m], tile_n]
        )
    return out


def indices_new_axes(
    x: torch.Tensor, wide: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.shape):
        # Two new axes around the row subscript of a store and of its
        # loads: a tile, a scaled and a shifted index, an index tensor.
        out[None, tile_m, None, tile_n] = (
            x[None, tile_m, None, tile_n]
            + wide[None, tile_m, None, tile_n.index * 2]
            + wide[None, tile_m, None, tile_n.index + 3]
            + x[None, rows[tile_m], None, tile_n]
        )
    return out


def mask_row_counts(mask: torch.Tensor) -> torch.Tensor:
    """The set elements of each row of a bool mask."""
    out = torch.empty([mask.size(0)], dtype=torch.float32, device=mask.device)
    for tile in hl.tile(mask.size(0)):
        out[tile] = mask[tile, :].to(torch.float32).sum(-1)
    return out


def mask_row_counts_new_axis(mask: torch.Tensor) -> torch.Tensor:
    """``mask_row_counts`` with the rows loaded behind a trailing new axis:
    the counts are ``[rows, 1]``."""
    out = torch.empty([mask.size(0), 1], dtype=torch.float32, device=mask.device)
    for tile in hl.tile(mask.size(0)):
        out[tile, :] = mask[tile, :, None].to(torch.float32).sum(1)
    return out


def indices_reference(
    x: torch.Tensor, wide: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """``indices`` and ``indices_new_axes`` in eager PyTorch (``wide`` has
    twice the columns of ``x``)."""
    columns = x.size(1)
    return x + wide[:, ::2] + wide[:, 3 : 3 + columns] + x[rows]
