"""Kernels whose host code picks the layout of an output."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def product_of_products(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, columns: bool
) -> torch.Tensor:
    """``(x @ w0.T) * (x @ w1.T)``, stored by rows or by columns."""
    m, k = x.size()
    n = w0.size(0)
    if columns:
        out = torch.empty([n, m], dtype=x.dtype, device=x.device).T
    else:
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, a, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, a, w1[tile_n, tile_k].T)
        out[tile_m, tile_n] = (acc0 * acc1).to(x.dtype)
    return out
