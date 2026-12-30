"""A row loop whose host code places the rows where only the call knows."""

from __future__ import annotations

import torch

import helion.language as hl


def placed_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The sum of the squares of each row, and the rows of each split summed.  The rows
    are those of a copy that the host code places by the offset of the argument, which the
    trace takes for 0."""
    splits, rows, hidden = x.shape
    copy = x.clone().as_strided((splits, rows, hidden), x.stride(), x.storage_offset())
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = copy[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial
