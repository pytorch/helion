"""Inkling-2-Mini verify attention core on one GPU (batch 1, T = 8 query rows) as one Helion megakernel: paged
attention with the compact relative bias over SGLang's KV cache, then gate-sink.

Stock (SGLang FA4 backend, rel_bias_compact_decode): paged_rel_bias_decode (split-KV partials; scores qk * scale +
bias[t, h, q_pos - k_pos] for 0 <= q_pos - k_pos < rel_extent; bottom-right causal over the T new rows; local layers
mask keys more than window_left behind the query) and combine_gate_sink (the splits merged, out * sigmoid(gate) *
sigmoid(lse - sink)). The new rows' K / V are in the cache already (the backend stores them first).

Roots (Hk = 8 KV heads, G = 3 query heads a KV head, D = 128; rows of a KV head's tile: (token, head of its group),
24 used of 32; SPLITS key splits):
    A   (KV head, split) -> online-softmax partials (o, max, sum) of the split's key pages, newest first: page   [Hk x SPLITS]
        last - split, last - split - SPLITS, ... (a local layer stops past its window)
    M   (token, query head) -> the splits merged, gate-sink -> out                                              [T x Hq]
"""

from __future__ import annotations

import torch

import helion.language as hl

LOG2E = 1.4426950408889634


def _sig(x: torch.Tensor) -> torch.Tensor:
    """inkling2_attn._sigmoid: rcp.approx(1 + ex2.approx(-x * log2e))."""
    return hl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.f32 $0, t; }",
        "=f,f",
        [x],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )


def _ink_mini_attn_core(
    q: torch.Tensor,  # [T, Hq, D] bf16: the clipped queries
    k_cache: torch.Tensor,  # [P, BS, Hk, D] bf16: the layer's K cache (pages of BS keys)
    v_cache: torch.Tensor,  # [P, BS, Hk, D] bf16
    page_table: torch.Tensor,  # [MP] int32: the request's pages
    seq_len: torch.Tensor,  # [1] int32: keys in the cache, the T new rows included
    rel_bias: torch.Tensor,  # [T, Hq, E] bf16: the compact relative bias
    gate: torch.Tensor,  # [T, Hq * D] bf16 (a strided view of the qkvr output)
    sinks: torch.Tensor,  # [T, Hq] (a strided view of the qkvr output)
    o_ws: torch.Tensor,  # [Hk, SPLITS, 32, D] fp32 workspace: unnormalized partial outputs
    m_ws: torch.Tensor,  # [Hk, SPLITS, 32] fp32 workspace: partial max of the scaled scores (-inf: no key)
    l_ws: torch.Tensor,  # [Hk, SPLITS, 32] fp32 workspace: partial exp sums
    out: torch.Tensor,  # [T, Hq * D] bf16 out
    scale: hl.constexpr,
    window_left: hl.constexpr,  # keys more than this behind a query are masked (a large value: global)
) -> torch.Tensor:
    hl.specialize(q.size())
    hl.specialize(q.stride())
    hl.specialize(k_cache.size())
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.size())
    hl.specialize(v_cache.stride())
    hl.specialize(page_table.size())
    hl.specialize(page_table.stride())
    hl.specialize(seq_len.size())
    hl.specialize(seq_len.stride())
    hl.specialize(rel_bias.size())
    hl.specialize(rel_bias.stride())
    hl.specialize(gate.size())
    hl.specialize(gate.stride())
    hl.specialize(sinks.size())
    hl.specialize(sinks.stride())
    hl.specialize(o_ws.size())
    hl.specialize(o_ws.stride())
    hl.specialize(m_ws.size())
    hl.specialize(m_ws.stride())
    hl.specialize(l_ws.size())
    hl.specialize(l_ws.stride())
    hl.specialize(out.size())
    hl.specialize(out.stride())
    tokens = rel_bias.size(0)
    heads_q = rel_bias.size(1)
    extent = rel_bias.size(2)
    heads_k = k_cache.size(2)
    group = heads_q // heads_k
    page = k_cache.size(1)
    head_dim = k_cache.size(3)
    splits = o_ws.size(1)
    rows = 32  # (token, group head) rows of a KV head, T * G = 24 used

    hl.prefetch_code()
    hl.pdl_wait()

    # A. Stock: paged_rel_bias_decode's split partials (scores qk * scale + bias, causal, window).
    for a_g, a_s in hl.tile([heads_k, splits], block_size=[1, 1]):
        n_keys = seq_len[0]
        last = (n_keys - 1) // page
        # row r = token * G + head: its query position and bias row
        r = hl.arange(rows)
        r_live = r < tokens * group
        r_tok = torch.where(r_live, r // group, 0)
        r_head = a_g.begin * group + r % group
        q_pos = n_keys - tokens + r_tok
        qt = hl.load(
            q,
            [r_tok[:, None], r_head[:, None], hl.arange(head_dim)[None, :]],
            extra_mask=r_live[:, None],
        )
        m_i = hl.full([rows], -1e30, dtype=torch.float32)
        l_i = hl.zeros([rows], dtype=torch.float32)
        acc = hl.zeros([head_dim, rows], dtype=torch.float32)
        # the live pages: from the newest back to the first a row can see (a local layer's window)
        first = torch.clamp_min(n_keys - tokens - window_left, 0) // page
        n_iter = torch.clamp_min(last - first - a_s.begin + splits, 0) // splits
        for a_k in hl.tile(n_iter, block_size=1):
            p_idx = last - a_s.begin - a_k.begin * splits
            blk = page_table[p_idx]
            kt = k_cache[blk, :, a_g.begin, :]
            vt = v_cache[blk, :, a_g.begin, :]
            s_t = hl.dot(kt, qt.permute(1, 0), out_dtype=torch.float32)  # [keys, rows]
            k_pos = p_idx * page + hl.arange(page)
            rel = q_pos[None, :] - k_pos[:, None]
            visible = (rel >= 0) & (rel <= window_left) & r_live[None, :]
            in_bias = visible & (rel < extent)
            bias = hl.load(
                rel_bias,
                [r_tok[None, :], r_head[None, :], torch.clamp(rel, 0, extent - 1)],
                extra_mask=in_bias,
            ).to(torch.float32)
            sc = torch.where(visible, s_t * scale + bias, -1e30)
            m_new = torch.maximum(m_i, torch.amax(sc, dim=0))
            alpha = torch.exp2((m_i - m_new) * LOG2E)
            p = torch.where(visible, torch.exp2((sc - m_new[None, :]) * LOG2E), 0.0)
            l_i = l_i * alpha + torch.sum(p, dim=0)
            acc = acc * alpha[None, :] + hl.dot(
                vt.permute(1, 0), p.to(torch.bfloat16), out_dtype=torch.float32
            )
            m_i = m_new
        o_ws[a_g.begin, a_s.begin, :, :] = acc.permute(1, 0)
        m_ws[a_g.begin, a_s.begin, :] = torch.where(l_i > 0.0, m_i, float("-inf"))
        l_ws[a_g.begin, a_s.begin, :] = l_i

    # The next kernel's launch overlaps M (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

    # M. Stock: combine_gate_sink (the splits merged by their maxima, out * sigmoid(gate) * sigmoid(lse - sink)).
    for m_t, m_h in hl.tile([tokens, heads_q], block_size=[1, 1]):
        g = m_h.begin // group
        row = m_t.begin * group + m_h.begin % group
        sp = hl.arange(splits)
        maxes = m_ws[g, sp, row]
        sums = l_ws[g, sp, row]
        mx = torch.amax(maxes, dim=0)
        active = maxes > float("-inf")
        corr = torch.where(active, torch.exp2((maxes - mx) * LOG2E), 0.0)
        total = torch.sum(corr * sums, dim=0)
        o = torch.sum(o_ws[g, sp, row, :] * corr[:, None], dim=0)
        o = o / total
        lse = mx + torch.log(total)
        cols = m_h.begin * head_dim + hl.arange(head_dim)
        gt = gate[m_t.begin, cols].to(torch.float32)
        sk = sinks[m_t.begin, m_h.begin].to(torch.float32)
        res = o * _sig(gt) * _sig(lse - sk + hl.zeros([head_dim], dtype=torch.float32))
        out[m_t.begin, cols] = res.to(torch.bfloat16)
    return out
