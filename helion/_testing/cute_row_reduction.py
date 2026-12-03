"""Matmuls whose epilogue stores row reductions of the accumulator per tile.

``mm_relu_rowsum`` stores ``relu(acc)`` and the row sums of each output
tile; ``mm_row_stats`` stores the rounded output and the sum, sum of squares
and maximum of its rows (LayerNorm statistics and a log-softmax maximum);
``mm_rowsum`` stores the row sums alone, over a tunable N tile whose width
also sizes the partials; ``mm_rowsum_then_relu`` stores the row sums before
the pointwise output. Each partial is ``part[tile_m, tile_n.id]``: one value
per row and N tile, which the caller folds over the N tiles
(``reference_partials`` computes them in torch).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_relu_rowsum(
    x: torch.Tensor, w: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_row_stats(
    x: torch.Tensor,
    w: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    mx: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        v = acc.to(x.dtype)
        out[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        s1[tile_m, tile_n.id] = torch.sum(vf, 1)
        s2[tile_m, tile_n.id] = torch.sum(vf * vf, 1)
        mx[tile_m, tile_n.id] = torch.amax(vf, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum_then_relu(
    x: torch.Tensor, w: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
        out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    block_n = hl.register_block_size(n)
    part = torch.empty(
        [m, helion.cdiv(n, block_n)], dtype=torch.float32, device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
    return part


def matmul_args(
    m: int, n: int, k: int, *, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 ``x`` [M, K] and ``w`` [K, N] scaled to keep the sums O(sqrt(N))."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    w = (torch.randn(k, n, generator=generator) / k**0.5).to(torch.bfloat16)
    return x.to(device), w.to(device)


def partials(
    m: int, n: int, block_n: int, count: int, *, device: torch.device | str
) -> list[torch.Tensor]:
    """``count`` FP32 [M, cdiv(N, block_n)] partial buffers, filled with NaN so
    a partial the kernel never writes shows."""
    return [
        torch.full((m, -(-n // block_n)), float("nan"), device=device)
        for _ in range(count)
    ]


def reference_partials(y: torch.Tensor, block_n: int, reduction: str) -> torch.Tensor:
    """The per-(row, N tile) ``"sum"`` or ``"max"`` of ``y``'s rows, the
    columns past N reading the reduction's identity."""
    m, n = y.shape
    tiles = -(-n // block_n)
    identity = 0.0 if reduction == "sum" else -math.inf
    padded = torch.nn.functional.pad(y, (0, tiles * block_n - n), value=identity)
    blocks = padded.view(m, tiles, block_n)
    return blocks.sum(-1) if reduction == "sum" else blocks.amax(-1)


def configured(bound: BoundKernel, overrides: dict[str, object]) -> helion.Config:
    """``bound``'s default config with ``overrides``: an explicit tile and
    schedule replace the default's own persistence model and CTA group."""
    config = bound.config_spec.default_config().config
    if overrides:
        config = {
            key: value
            for key, value in config.items()
            if key not in ("tcgen05_persistence_model", "tcgen05_cta_group")
        }
    return helion.Config.from_dict({**config, **overrides})
