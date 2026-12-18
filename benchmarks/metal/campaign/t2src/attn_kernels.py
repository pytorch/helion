"""Causal GQA attention for prefill in one Helion kernel, with an optional
logit softcap (Gemma 2), an optional sliding window whose KV loop visits only
the blocks inside the window (Gemma 3 local layers, gpt-oss), and optional
attention sinks (gpt-oss).

Layout (mlx-lm's): q [B, H, L, D], k/v [B, Hkv, S, D], out [B, H, L, D];
query row i sits at key position i + (S - L), as in mlx-lm's
``create_causal_mask(N=L, offset=S-L, window_size=W)``: key j is visible
from query i iff  i + off - W < j <= i + off.

GQA: H = Hkv * rep and q is contiguous, so ``q.reshape(B*Hkv, rep*L, D)`` puts
the rep query heads of one KV head one after the other along the row axis.
The kernel is then plain attention over B*Hkv groups of rep*L rows; a row r's
head is r // L and its position r % L.  A row tile never straddles two heads
because the row block divides L (the shapes used here are multiples of 128),
so the tile's position range is contiguous and the KV bounds follow from it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

LOG2E = 1.4426950408889634


@helion.kernel(static_shapes=True, fast_math=True)
def gqa_attention(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    sinks: torch.Tensor,
    scale: hl.constexpr,
    softcap: hl.constexpr,
    window: hl.constexpr,
    has_sinks: hl.constexpr,
) -> torch.Tensor:
    """softmax(mask(softcap(scale * q k^T)) [+ sink]) v.

    softcap > 0: scores = softcap * tanh(scores / softcap).
    window > 0: key j is visible from query i iff i+off-window < j <= i+off,
    and the KV loop starts at the first block holding a visible key.
    has_sinks: sinks[h] (one logit per query head) joins each row's softmax
    denominator only.
    """
    b, h, l, d = q_in.shape
    hkv = k_in.size(1)
    s = k_in.size(2)
    head_dim = hl.specialize(d)
    rep = h // hkv
    off = s - l
    q_view = q_in.reshape([b * hkv, rep * l, head_dim])
    k_view = k_in.reshape([b * hkv, s, head_dim])
    v_view = v_in.reshape([b * hkv, s, head_dim])
    out = torch.empty_like(q_view)
    block_m = hl.register_block_size(rep * l)
    assert l % block_m == 0
    for tile_b, tile_m in hl.tile([b * hkv, rep * l], block_size=[1, block_m]):
        # This tile's rows all belong to one query head; their key positions:
        row0 = tile_m.begin % l
        qpos = tile_m.index % l + off
        hi = row0 + block_m + off
        if window > 0:
            lo = max(0, row0 + off - window + 1)
        else:
            lo = 0
        if has_sinks:
            head = (tile_b.begin % hkv) * rep + tile_m.begin // l
            sink = hl.load(sinks, [head + tile_m.index * 0]).to(torch.float32)
            m_i = hl.zeros([tile_b, tile_m], dtype=torch.float32) + (sink * LOG2E)[None, :]
            l_i = torch.full_like(m_i, 1.0)
        else:
            # Finite: a window's first KV block can hide every key from a
            # row, and -inf - -inf would make that row NaN.
            m_i = hl.full([tile_b, tile_m], -1.0e30, dtype=torch.float32)
            l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(lo, hi):
            k = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q, k.transpose(1, 2), torch.float32)
            if softcap > 0:
                qk = torch.tanh(qk * (scale / softcap)) * (softcap * LOG2E)
            else:
                qk = qk * (scale * LOG2E)
            kpos = tile_n.index
            visible = kpos[None, None, :] <= qpos[None, :, None]
            if window > 0:
                visible = visible & (kpos[None, None, :] > qpos[None, :, None] - window)
            qk = torch.where(visible, qk, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v = v_view[tile_b, tile_n, :]
            p = p.to(v.dtype)
            acc = torch.baddbmm(acc, p, v)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


def reference_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    softcap: float = 0.0,
    window: int = 0,
    sinks: torch.Tensor | None = None,
    q_chunk: int = 512,
) -> torch.Tensor:
    """fp32 attention on the CPU from the same (bf16) inputs, in query chunks;
    for a window only the keys a chunk can see are read."""
    b, h, l, d = q.shape
    hkv, s = k.size(1), k.size(2)
    rep = h // hkv
    off = s - l
    qf = q.float().cpu().reshape(b, hkv, rep, l, d)
    kf = k.float().cpu()
    vf = v.float().cpu()
    out = torch.empty(b, hkv, rep, l, d, dtype=torch.float32)
    for i0 in range(0, l, q_chunk):
        i1 = min(l, i0 + q_chunk)
        j0 = max(0, i0 + off - window + 1) if window > 0 else 0
        j1 = i1 + off
        sc = torch.einsum("bgrid,bgjd->bgrij", qf[:, :, :, i0:i1], kf[:, :, j0:j1]) * scale
        if softcap > 0:
            sc = torch.tanh(sc / softcap) * softcap
        qi = torch.arange(i0, i1)[:, None] + off
        kj = torch.arange(j0, j1)[None, :]
        vis = kj <= qi
        if window > 0:
            vis = vis & (kj > qi - window)
        sc = sc.masked_fill(~vis, float("-inf"))
        if sinks is not None:
            sk = sinks.float().cpu().reshape(hkv, rep)[None, :, :, None, None]
            sk = sk.expand(b, hkv, rep, i1 - i0, 1)
            p = torch.softmax(torch.cat([sk, sc], dim=-1), dim=-1)[..., 1:]
        else:
            p = torch.softmax(sc, dim=-1)
        out[:, :, :, i0:i1] = torch.einsum("bgrij,bgjd->bgrid", p, vf[:, :, j0:j1])
    return out.reshape(b, h, l, d)
