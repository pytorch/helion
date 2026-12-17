"""Shared kernel fixtures for Metal bool reduction codegen and numerics."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="metal", static_shapes=True)
def row_flags(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.size(0)
    any_out = x.new_empty([m], dtype=torch.bool)
    all_out = torch.empty_like(any_out)
    for row in hl.tile(m):
        # The zero-filled input load makes the predicate true in padding;
        # the reduction still has to mask those lanes to false.
        pred = x[row, :] < 0.5
        any_out[row] = torch.any(pred, -1)
        all_out[row] = torch.all(pred, -1)
    return any_out, all_out


@helion.kernel(backend="metal", static_shapes=True)
def tile_flags(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    block_n = hl.register_block_size(n)
    any_out = x.new_empty([m, helion.cdiv(n, block_n)], dtype=torch.bool)
    all_out = torch.empty_like(any_out)
    for row in hl.tile(m):
        for col in hl.tile(n, block_size=block_n):
            pred = x[row, col]
            any_out[row, col.id] = torch.any(pred, -1)
            all_out[row, col.id] = torch.all(pred, -1)
    return any_out, all_out
