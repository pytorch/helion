"""A softmax with a bias gathered through a loaded index, the structure
``cute_cached_gathers`` is offered for (Swin's relative-position bias).
Shared by the GPU-free and the GPU tests of the knob.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def gathered_softmax(
    x: torch.Tensor, idx: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    """A softmax over rows of x plus a bias gathered from ``table`` through
    the indices in ``idx``, as Swin's relative-position bias."""
    for tile_m in hl.tile(x.size(0)):
        i = idx[tile_m, :]
        row = x[tile_m, :].to(torch.float32) + table[i].to(torch.float32)
        top = torch.amax(row, -1, keepdim=True)
        e = torch.exp(row - top)
        out[tile_m, :] = (e / torch.sum(e, -1, keepdim=True)).to(out.dtype)


def gathered_softmax_args(device: str | torch.device) -> tuple[torch.Tensor, ...]:
    """``gathered_softmax``'s arguments: bf16 rows of 100 (no power of two
    divides them), 50-entry table, on ``device``."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 100, generator=g).to(torch.bfloat16)
    idx = torch.randint(0, 50, (64, 100), generator=g)
    table = torch.randn(50, generator=g).to(torch.bfloat16)
    out = torch.empty(64, 100, dtype=torch.bfloat16)
    return tuple(t.to(device) for t in (x, idx, table, out))


def gathered_softmax_config(reloads: str, *, cached: bool = True) -> helion.Config:
    """One row per tile, the rows of 100 rolled in chunks of 32 with the
    reload mode ``reloads``; ``cached`` as ``cute_cached_gathers``."""
    return helion.Config(
        block_sizes=[1],
        reduction_loops=[32],
        cute_reduction_reloads=[reloads],
        cute_cached_gathers=cached,
    )
