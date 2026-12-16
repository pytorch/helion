"""Helion kernels of the Track 2 patterns, copied verbatim from the Nov 30
2026 popular-operator audit's conv and gated-norm benchmarks, so the
campaign compiles the same kernel sources."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

EPS = 1e-6


@helion.kernel(static_shapes=True)
def short_conv_silu(x: torch.Tensor, state: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``silu(depthwise_conv1d(concat(state, x), w))`` over time, no padding:
    x [B, L, C], state [B, K-1, C] (the previous K-1 inputs), w [C, K]."""
    b, l, c = x.shape
    k = hl.specialize(w.size(1))
    out = torch.empty_like(x)
    for tile_b, tile_l, tile_c in hl.tile([b, l, c]):
        acc = hl.zeros([tile_b, tile_l, tile_c], dtype=torch.float32)
        for j in hl.static_range(k):
            # Tap j of output l reads concat(state, x)[l + j]: x[l + j - (K-1)]
            # when that is >= 0, else state[l + j].
            t = tile_l.index + (j - (k - 1))
            in_x = (t >= 0)[None, :, None]
            xv = hl.load(x, [tile_b, t, tile_c], extra_mask=in_x)
            sv = hl.load(state, [tile_b, tile_l.index + j, tile_c], extra_mask=~in_x)
            v = torch.where(in_x, xv, sv).to(torch.float32)
            acc = acc + v * w[tile_c, j].to(torch.float32)[None, None, :]
        out[tile_b, tile_l, tile_c] = (acc * torch.sigmoid(acc)).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def norm_then_gate(h: torch.Tensor, gate: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``rms_norm(h) * w * silu(gate)`` per row (Qwen3-Next's gated norm)."""
    n, d = h.shape
    out = torch.empty_like(h)
    for tile_n in hl.tile(n):
        x = h[tile_n, :].to(torch.float32)
        inv = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + EPS)
        g = gate[tile_n, :].to(torch.float32)
        out[tile_n, :] = (x * inv * w[None, :].to(torch.float32) * (g * torch.sigmoid(g))).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def gate_then_group_norm(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``rms_norm_groups(silu(gate) * x) * w``; x, gate [N, G, group], w [G, group]
    (Mamba2 / Nemotron-H's gated norm)."""
    n, g, s = x.shape
    out = torch.empty_like(x)
    for tile_n, tile_g in hl.tile([n, g]):
        gt = gate[tile_n, tile_g, :].to(torch.float32)
        y = gt * torch.sigmoid(gt) * x[tile_n, tile_g, :].to(torch.float32)
        inv = torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + EPS)
        out[tile_n, tile_g, :] = (y * inv * w[None, tile_g, :].to(torch.float32)).to(out.dtype)
    return out
