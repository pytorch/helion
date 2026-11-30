"""``gqa_attention_onelaunch``: ``_llm_kernels``' split-key attention
partial and combine as one kernel whose phases ``hl.barrier()`` splits, for
decode_attention_onelaunch."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def gqa_attention_onelaunch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    chunks: int,
) -> torch.Tensor:
    """``gqa_attention_partial`` and ``gqa_attention_combine`` in one
    kernel, split by ``hl.barrier()``: out [G, R, D] in q's dtype.  The
    combine's (g, r) tiles take the partial's block sizes, so each reads only
    the partials of its own tile; under the per-tile barrier
    (``metal_barrier``'s default) the last of them to finish combines it in
    the same launch.  The combine's D is one tile (``bd`` spans it, padded
    to a power of two), on threads of its own.  The two bodies are
    ``_llm_kernels``' partial and combine; keep them in step."""
    g, r, d = q.size()
    n = k.size(1)
    t = mask.size(0)
    hl.specialize(d)
    hl.specialize(t)
    bg = hl.register_block_size(g)
    br = hl.register_block_size(r)
    dp = helion.next_power_of_2(d)
    bd = hl.register_block_size(dp, dp)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    out = torch.empty_like(q)
    qk_scale = scale * 1.44269504  # exp2
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, bg, br]):
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32)
            allowed = mask[tile_r.index % t, tile_n]
            qk = torch.where(allowed[None, :, :], qk * qk_scale, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            # While every key so far is masked the max is -inf; subtract 0
            # then, so exp2 gives 0 rather than exp2(-inf - -inf) = NaN.
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    hl.barrier()
    for cd, cg, cr in hl.tile([d, g, r], block_size=[bd, bg, br]):
        m = hl.full([cg, cr], float("-inf"), dtype=F32)
        wsum = hl.zeros([cg, cr], dtype=F32)
        acc = hl.zeros([cg, cr, cd], dtype=F32)
        for cc in hl.tile(chunks, block_size=1):
            ls = lse[cc.begin, cg, cr]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = acc * keep[:, :, None] + w[:, :, None] * o[cc.begin, cg, cr, cd]
            wsum = wsum * keep + w
            m = m_new
        out[cg, cr, cd] = (acc / torch.where(wsum > 0, wsum, 1.0)[:, :, None]).to(
            out.dtype
        )
    return out
