"""A Q6_K matmul kernel for the Metal tests of folded lane-loop index
arithmetic: the CPU-only ``test/test_metal_lane_index_fold.py`` renders it at
one row.  It decodes llama.cpp's Q6_K bytes over a tunable K tile, whose
positions divide by the super-block, the half and the quarter as a packed
format's decode does: the benchmark's ``q6k_qmm`` before it took a mat-vec
form at one row, whose matmul form past 16 rows it repeats for fp16 x (the
GPU module ``test/test_metal_lane_index_fold_mps.py`` runs ``q6k_qmm``'s
float32 matmul form, at two rows)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def q6k_dequant_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ W.T for W held as raw GGUF Q6_K bytes, weight [N, K / 256 * 210]
    (uint8), each weight dequantized in float32 and rounded to x's dtype
    before the product.  Weight k of row n lies in super-block k // 256 at
    position p = k % 256: half h = p // 128, quarter g = (p % 128) // 32,
    lane l = p % 32.  Its 6-bit code is nibble g // 2 of
    ql[64 h + 32 (g % 2) + l] below bits 2 g of qh[32 h + l], and its value
    d * scales[8 h + 2 g + l // 16] * (code - 32)."""
    m, k = x.size()
    n = weight.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            base = (kk // 256) * 210
            p = kk % 256
            h = p // 128
            g = (p % 128) // 32
            lane = p % 32
            ql = weight[tile_n, base + 64 * h + 32 * (g % 2) + lane].to(torch.int32)
            qh = weight[tile_n, base + 128 + 32 * h + lane].to(torch.int32)
            sc = weight[tile_n, base + 192 + 8 * h + 2 * g + lane // 16]
            d_lo = weight[tile_n, base + 208].to(torch.int32)
            d_hi = weight[tile_n, base + 209].to(torch.int32)
            code = ((ql >> (4 * (g // 2))[None, :]) & 0xF) | (
                ((qh >> (2 * g)[None, :]) & 3) << 4
            )
            d = (d_lo | (d_hi << 8)).to(torch.int16).view(torch.float16).to(F32)
            deq = d * sc.view(torch.int8).to(F32) * (code - 32).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T.to(x.dtype))
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out
