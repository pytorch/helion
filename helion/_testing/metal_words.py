"""Kernels the Metal tests of ``:`` slices over packed 4-bit codes share: the
CPU-only ``test/test_metal_words.py`` renders them and the GPU module
``test/test_metal_words_mps.py`` runs them.  A 32-bit word holds 8 codes,
element ``8 w + j`` of a row in nibble ``j`` of word ``w``, as a split-layout
4-bit KV cache stores them."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32
S = {"backend": "metal", "static_shapes": True}


@helion.kernel(**S)
def dequant_rows(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """words [M, 16] int32, scales [M, 4] fp16: element ``e`` of a row is its
    code times its 32-element group's scale.  ``hl.arange(128)`` over the
    ``:`` dim of the stored row gathers each element's word and scale."""
    m = words.size(0)
    out = torch.empty([m, 128], dtype=F32, device=words.device)
    for tile_m in hl.tile(m):
        e = hl.arange(128)
        codes = (words[tile_m, e // 8] >> ((e % 8) * 4)) & 15
        out[tile_m, :] = codes.to(F32) * scales[tile_m, e // 32].to(F32)
    return out


@helion.kernel(**S)
def word_scales(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """words [M, 16] int32, scales [M, 4] fp16: each word times its group's
    scale, gathered by ``hl.arange(16)`` over the words' ``:`` dim."""
    m = words.size(0)
    out = torch.empty([m, 16], dtype=F32, device=words.device)
    for tile_m in hl.tile(m):
        wi = hl.arange(16)
        out[tile_m, :] = words[tile_m, :].to(F32) * scales[tile_m, wi // 4].to(F32)
    return out


@helion.kernel(**S)
def table_columns(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """x [M, D], table [D]: each column times its table entry, gathered by
    ``hl.arange(d)``.  A ``:`` dim of 100 walks 104 or 128 positions, so the
    gather's positions past the extent are masked."""
    m, d = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(d)
        out[tile_m, :] = x[tile_m, :] * table[e][None, :]
    return out


@helion.kernel(**S)
def strided_positions(x: torch.Tensor) -> torch.Tensor:
    """x [M, D] + (16 + 2 * column): ``hl.arange(16, 16 + 2 * d, 2)``, a
    range of the ``:`` dim's extent with a start and a step."""
    m, d = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(16, 16 + 2 * d, 2)
        out[tile_m, :] = x[tile_m, :] + e[None, :].to(x.dtype)
    return out
