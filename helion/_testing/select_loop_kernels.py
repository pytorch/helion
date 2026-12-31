"""Kernels shared by the tests of ``cute_unswitch_selects``: a row loop that
selects between two computations by a condition of the row's tile."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# A row a CTA of 128 threads, the row walked in chunks of 1024 elements.
ROW_CONFIG = {
    "block_sizes": [1, 1],
    "num_threads": [1, 1, 128],
    "reduction_loops": [1024],
    "cute_vector_widths": [1, 1, 8],
}


@helion.kernel(backend="cute", static_shapes=True)
def gated_halves_row_sums(
    x: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x``: ``[N, 2C, L]``, ``g``: ``[N, C, L]``.  A row of the first
    ``C`` channels stores ``sigmoid(x[c + C]) * g[c]``, a row of the others
    ``x[c - C] * g[c - C]`` (the shape of a gated unit's backward); the rows'
    fp32 sums are returned beside them.  Each side's loads are masked to its
    half and a ``where`` on the channel joins the sides."""
    batch, half, length = g.shape
    channels = 2 * half
    out = torch.empty([batch, channels, length], dtype=x.dtype, device=x.device)
    row_sums = torch.empty([batch, channels], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        c = tile_c.index
        first = (c < half)[None, :, None]
        second = (c >= half)[None, :, None]
        gate = torch.sigmoid(
            hl.load(x, [tile_n, c + half, slice(None)], extra_mask=first).to(
                torch.float32
            )
        )
        a = gate * hl.load(g, [tile_n, tile_c, slice(None)], extra_mask=first).to(
            torch.float32
        )
        b = hl.load(x, [tile_n, c - half, slice(None)], extra_mask=second).to(
            torch.float32
        ) * hl.load(g, [tile_n, c - half, slice(None)], extra_mask=second).to(
            torch.float32
        )
        value = torch.where(first, a, b)
        out[tile_n, tile_c, :] = value.to(out.dtype)
        row_sums[tile_n, tile_c] = torch.sum(value, dim=-1)
    return out, row_sums


def gated_halves_reference(
    x: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``gated_halves_row_sums`` in eager fp32 arithmetic."""
    half = g.shape[1]
    xf, gf = x.to(torch.float32), g.to(torch.float32)
    value = torch.cat([torch.sigmoid(xf[:, half:]) * gf, xf[:, :half] * gf], dim=1)
    return value.to(x.dtype), value.sum(dim=-1)


@helion.kernel(backend="cute", static_shapes=True)
def scaled_rows(x: torch.Tensor) -> torch.Tensor:
    """``out = 2 * x`` row by row: no select at all."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    return out
