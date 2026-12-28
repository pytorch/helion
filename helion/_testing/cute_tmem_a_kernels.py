"""Kernels whose operand-A prologue the TMEM-A ring
(``tcgen05_a_source='tmem'``) stages, shared by the test modules that bind
them."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def tmem_kvec_scale_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    """``(x * g[k]) @ wt``: operand A scaled by a vector along K."""
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xf = x[tm, tk].to(torch.float32)
            xg = (xf * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xg, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out
