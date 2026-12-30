# ruff: noqa: ANN001, ANN202  # Helion DSL helpers operate on tile values.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# See linear_kernels.py for the BSD license and notices.

"""M5 Metal partials and combines. See README.md for source and license."""

from __future__ import annotations

import torch

import helion.language as hl

F32 = torch.float32
LOG2E = 1.44269504
BF16 = torch.bfloat16


def attention_combine(
    o: torch.Tensor, lse: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Merge the partials' chunks into out [G, hpg, T, D] (SDPA's
    [1, heads, T, D]), in its dtype: head g * hpg + j, partial row r = j * T + t."""
    chunks, g, r, d = o.size()
    _, hpg, b, _ = out.size()
    hl.specialize(chunks)
    hl.specialize(g)
    hl.specialize(d)
    hl.specialize(hpg)
    hl.specialize(o.stride(2))
    hl.specialize(o.stride(3))
    hl.specialize(lse.stride(2))
    hl.specialize(out.stride(2))
    hl.specialize(out.stride(3))
    o5 = o.view(chunks, g, hpg, b, d)
    lse4 = lse.view(chunks, g, hpg, b)
    for tile_g, tile_j, tile_t in hl.tile([g, hpg, b]):
        m = hl.full([tile_g, tile_j, tile_t], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_j, tile_t], dtype=F32)
        acc = hl.zeros([tile_g, tile_j, tile_t, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse4[tile_c.begin, tile_g, tile_j, tile_t]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, :, None]
                + w[:, :, :, None] * o5[tile_c.begin, tile_g, tile_j, tile_t, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_j, tile_t, :] = (
            acc / torch.where(wsum > 0, wsum, 1.0)[:, :, :, None]
        ).to(out.dtype)
    return out


def cache_flat_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a full-attention layer's staged buffer of
    the off-graph cache, where slot ``s`` holds position ``s``: q [G, R, D]
    (row r = j * T + t of head g * R / T + j), k, v [G, slots, D], pos [T] the
    queries' positions. The chunks split ``[0, pos[0] + T)``, so slots past it
    (capacity, or the suffix a rewind or overwrite leaves) are never read."""
    g, r, d = q.size()
    t = pos.size(0)
    # Every size and inner stride but q's rows and the cache's slots.
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(k.size(0))
    hl.specialize(k.size(2))
    hl.specialize(v.size(0))
    hl.specialize(v.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32) * qk_scale
            qk = torch.where(
                tile_n.index[None, None, :] <= last[None, :, None], qk, float("-inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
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
    return o, lse


def cache_ring_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a sliding-window layer's staged ring of
    the off-graph cache, ``n`` slots with position ``p`` in slot ``p % n``.
    Row r (position ``pos[0] + r % T``) sees the keys at or before its
    position and after its position minus ``window``. The positions ``[begin,
    end)`` split into ``chunks - 1`` equal spans; a span that crosses the
    ring's end stops there and the last chunk takes the rest, so each chunk
    reads one run of slots inside the interval, and stale slots never enter a
    sum; ``chunks`` is at least 2.
    """
    g, r, d = q.size()
    n = k.size(1)
    t = pos.size(0)
    # Every size and inner stride but q's rows and the cache's slots.
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(k.size(0))
    hl.specialize(k.size(2))
    hl.specialize(v.size(0))
    hl.specialize(v.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    hl.specialize(window)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    spans = chunks - 1
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        start = pos[0]
        stop = start + t
        first = torch.where(start - window + 1 > 0, start - window + 1, 0)
        span = (stop - first + spans - 1) // spans
        wrap = (first // n + 1) * n  # the ring's end, as a position
        rest = tile_c.begin // spans  # 1 for the last chunk
        index = tile_c.begin + rest * ((wrap - first) // span - tile_c.begin)
        p = first + index * span
        q_end = torch.minimum(p + span, stop)
        crosses = (p < wrap) & (q_end > wrap)
        lo = p + rest * (wrap - p)
        hi_span = torch.where(crosses, wrap, q_end)
        hi = hi_span + rest * (torch.where(crosses, q_end, wrap) - hi_span)
        count = torch.where(hi > lo, hi - lo, 0)
        s0 = lo % n
        qpos = start + tile_r.index % t
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(s0, s0 + count):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32) * qk_scale
            kpos = tile_n.index + (lo - s0)
            seen = (kpos[None, :] <= qpos[:, None]) & (
                kpos[None, :] > qpos[:, None] - window
            )
            qk = torch.where(seen[None, :, :], qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            w = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(w, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, w.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse


def _decoded(words, params, gi, tile_n, transposed: bool):
    """A tile's BF16 values from its words ``[n, D / 8]`` of a codes plane,
    each word's 8 nibbles as parts merged into the head dim (128), with its
    group's scale and zero point (group w // 4): ``[n, D]``, or ``[D, n]``
    with ``transposed`` (QK's K operand, head dim first)."""
    wi = hl.arange(16)
    scale = params[gi, tile_n, (wi // 4) * 2].to(F32)
    zero = params[gi, tile_n, (wi // 4) * 2 + 1].to(F32)
    if transposed:
        words, scale, zero = words.T, scale.T, zero.T
    parts = []
    for j in range(8):
        c = ((words >> (4 * j)) & 15).to(F32)
        parts.append(((c + zero) * scale).to(BF16))
    if transposed:
        return torch.stack(parts, dim=1).reshape([128, words.size(1)])
    return torch.stack(parts, dim=2).reshape([words.size(0), 128])


def q4kv_partial(
    q: torch.Tensor,
    kc: torch.Tensor,
    kp: torch.Tensor,
    vc: torch.Tensor,
    vp: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash-decoding partials over a compressed full-attention layer, where
    slot ``s`` holds position ``s``: q ``[G, R, D]`` (row r = j * T + t of
    head g * R / T + j), kc / vc ``[G, slots, D / 8]`` int32, kp / vp ``[G,
    slots, D / 16]`` float16 (each group's scale and zero point), pos ``[T]``
    the queries' positions. The chunks
    split ``[0, pos[0] + T)``; each writes its normalized output ``o``
    ``[chunks, G, R, D]`` and log2-sum-exp ``lse`` ``[chunks, G, R]`` in
    float32. QK and P.V are BF16 matrix products with float32 accumulation;
    the online softmax runs in float32."""
    g, r, d = q.size()
    t = pos.size(0)
    hl.specialize(q.size(0))
    hl.specialize(q.size(2))
    hl.specialize(kc.size(0))
    hl.specialize(kc.size(2))
    hl.specialize(kp.size(0))
    hl.specialize(kp.size(2))
    hl.specialize(vc.size(0))
    hl.specialize(vc.size(2))
    hl.specialize(vp.size(0))
    hl.specialize(vp.size(2))
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(kc.stride(1))
    hl.specialize(kc.stride(2))
    hl.specialize(kp.stride(1))
    hl.specialize(kp.stride(2))
    hl.specialize(vc.stride(1))
    hl.specialize(vc.stride(2))
    hl.specialize(vp.stride(1))
    hl.specialize(vp.stride(2))
    hl.specialize(pos.stride(0))
    hl.specialize(chunks)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * LOG2E
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, 1, None]):
        gi = tile_g.begin
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t
        m_i = hl.full([tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_r], dtype=F32)
        acc = hl.zeros([tile_r, d], dtype=F32)
        qt = q[gi, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kdt = _decoded(kc[gi, tile_n, :], kp, gi, tile_n, True)
            qk = hl.dot(qt, kdt, out_dtype=F32)
            qk = torch.where(
                tile_n.index[None, :] <= last[:, None], qk * qk_scale, float("-inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            vd = _decoded(vc[gi, tile_n, :], vp, gi, tile_n, False)
            acc = torch.addmm(acc * alpha[:, None], p.to(BF16), vd)
            m_i = m_ij
        o[tile_c.begin, gi, tile_r, :] = acc / torch.where(l_i > 0, l_i, 1.0)[:, None]
        lse[tile_c.begin, gi, tile_r] = m_i + torch.log2(l_i)
    return o, lse


def gqa_attention_combine(
    o: torch.Tensor, lse: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """Merge gqa_attention_partial's chunks in one pass over them: out =
    sum_c w_c o_c / sum_c w_c, w_c = 2^(lse_c - running max); a chunk whose
    keys are all masked has lse -inf and weight 0."""
    chunks, g, r, d = o.size()
    hl.specialize(d)
    hl.specialize((chunks, g, r))
    hl.specialize(
        (
            o.stride(0),
            o.stride(1),
            o.stride(2),
            lse.stride(0),
            lse.stride(1),
            like.stride(0),
            like.stride(1),
            like.stride(2),
        )
    )
    out = torch.empty_like(like)
    for tile_g, tile_r in hl.tile([g, r]):
        m = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse[tile_c.begin, tile_g, tile_r]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, None]
                + w[:, :, None] * o[tile_c.begin, tile_g, tile_r, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_r, :] = (
            acc / torch.where(wsum > 0, wsum, 1.0)[:, :, None]
        ).to(out.dtype)
    return out
