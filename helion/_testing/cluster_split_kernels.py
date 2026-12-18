"""Kernels for the ``cute_cluster_n`` split of a lane loop.

Shared by the CuTe codegen checks (``test/test_cute_lane_cluster_split.py``)
and their GPU numerics (``test/test_cute_lane_fold_reductions.py``,
``test/test_cute_lane_merged_carries.py``,
``test/test_cute_scan_numerics.py``): a reduction over the tile of the
loop that takes the split, and a copy loop over a registered block size
``bn`` that takes it beside a loop over ``bn`` and ``bk``, which is another
strategy's and stays whole in every CTA of the cluster, and a scan along the
split axis, which reads the whole tile from memory again.
"""

from __future__ import annotations

import torch

import helion.language as hl


def squared_tile_sums(x: torch.Tensor) -> torch.Tensor:
    """``acc += sum(tile) ** 2``: squares per-lane partials unless the tile
    is reduced whole."""
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            s = torch.sum(x[tile_m, tile_n].to(torch.float32), dim=-1)
            acc = acc + s * s
        out[tile_m] = acc
    return out


def copy_then_carry_sum(
    x: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A copy of ``x`` in a loop over ``bn``, then the row sums of ``x``
    through a carry over ``bn`` folded in a loop over ``bn`` and ``bk``
    (which also copies ``z``) and summed after it.  The sums are the rows'
    with one tile of ``bk``: the carry adds ``x`` once per tile of it."""
    m, n = x.shape
    k = z.shape[1]
    bn = hl.register_block_size(n)
    bk = hl.register_block_size(k)
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    x_copy = torch.zeros_like(x)
    z_copy = torch.zeros_like(z)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            x_copy[tile_m, tile_n] = x[tile_m, tile_n]
        acc = hl.zeros([tile_m, bn], dtype=x.dtype)
        for tile_n, tile_k in hl.tile([n, k], block_size=[bn, bk]):
            acc = acc + x[tile_m, tile_n]
            z_copy[tile_m, tile_k] = z[tile_m, tile_k]
        out[tile_m] = acc.sum(-1)
    return out, x_copy, z_copy


def copy_then_tile_sums(
    x: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``copy_then_carry_sum`` with the tile of ``bn`` summed inside the
    loop over ``bn`` and ``bk``."""
    m, n = x.shape
    k = z.shape[1]
    bn = hl.register_block_size(n)
    bk = hl.register_block_size(k)
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    x_copy = torch.zeros_like(x)
    z_copy = torch.zeros_like(z)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            x_copy[tile_m, tile_n] = x[tile_m, tile_n]
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n, tile_k in hl.tile([n, k], block_size=[bn, bk]):
            acc = acc + x[tile_m, tile_n].sum(-1)
            z_copy[tile_m, tile_k] = z[tile_m, tile_k]
        out[tile_m] = acc
    return out, x_copy, z_copy


def row_cumsum(x: torch.Tensor) -> torch.Tensor:
    """The running sums of each row, into a new tensor."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1)
    return out


def row_cumsum_in_place(x: torch.Tensor) -> torch.Tensor:
    """The running sums of each row, stored over the row."""
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            x[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1)
    return x
