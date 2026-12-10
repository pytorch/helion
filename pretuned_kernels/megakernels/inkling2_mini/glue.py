"""Inkling-2-Mini verify layer inputs on one GPU (T = 8 rows) as Helion megakernels: the block attn_res mix of a
sublayer's input streams, on the looped core's later passes the message controllers, and the input RMSNorms.

Stock (SGLang Inkling2DecoderLayer, verify): Inkling2AttnResState.attention_input / mlp_input (attn_res with
normalize_values: softmax over the sources n of (q . x_n) * rstd(x_n), sum of softmax_n * rstd(x_n) * x_n, fp32; the
MLP input's last source partial + attention added in fp32), on passes 2 and 3 LoopMessageBank.mix (attn_res over the
previous pass's blocks with the message queries, then message_controllers: (1 - tanh(h @ forget.T)) * dest +
tanh(h @ gain.T) * message, h the bf16 down projection of the bf16 RMS-normalized (dest, message)), then the input
RMSNorms (bf16 out).

A kernel serves O outputs (the attention side's q / k / v streams: 3; the MLP input: 1) from Q destination queries
(Q = O, or 1 for a local layer's single stream feeding all three). H = 2304 = 9 chunks of 256.

_ink_mini_glue (no messages):
    R   (token, output) -> attn_res of the sources, the output's RMSNorm -> out                                     [T x O]
_ink_mini_glue_loop (R = 16 MMA rows, T used):
    Rd  (token, query) -> dest (attn_res of the sources) and its normalized row                                     [T x Q]
    Rm  (token, output) -> the message (attn_res of the bank) and its normalized row                                [T x O]
    Dd  (256 columns, output) -> the down projection's partials over the normalized dest                            [9 x O]
    Dm  (256 columns, output) -> the down projection's partials over the normalized message                         [9 x O]
    X   (256 columns, output) -> the controller mix of every token (fp32) and its square sums                       [9 x O]
    N   (token, output) -> RMSNorm -> out                                                                           [T x O]
"""

from __future__ import annotations

import torch

import helion.language as hl


def _first(
    x: torch.Tensor, q: torch.Tensor, inv_h: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """attn_res's first source: (logit, exp sum, accumulator) of an online softmax."""
    rs = torch.rsqrt(torch.sum(torch.sum(x * x, dim=1), dim=0) * inv_h + 1e-6)
    lg = torch.sum(torch.sum(q * x, dim=1), dim=0) * rs
    return lg, lg * 0.0 + 1.0, rs * x


def _next(
    x: torch.Tensor,
    q: torch.Tensor,
    inv_h: float,
    mx: torch.Tensor,
    total: torch.Tensor,
    acc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rs = torch.rsqrt(torch.sum(torch.sum(x * x, dim=1), dim=0) * inv_h + 1e-6)
    lg = torch.sum(torch.sum(q * x, dim=1), dim=0) * rs
    m_new = torch.maximum(mx, lg)
    a = torch.exp(mx - m_new)
    e = torch.exp(lg - m_new)
    return m_new, total * a + e, acc * a + (e * rs) * x


def _tanh(x: torch.Tensor) -> torch.Tensor:
    """tanh as 1 - 2 / (e^2x + 1) (one exp2 and a divide; absolute error ~1e-7, far below the bf16 output's rounding):
    libdevice's tanh is most of the controller mix's work."""
    return 1.0 - 2.0 / (torch.exp2(x * 2.8853900817779268) + 1.0)


def _ink_mini_glue(
    s0: torch.Tensor,  # [T, H] bf16: attn_res block sources (n_src of s0 .. s3 used)
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
    last: torch.Tensor,  # [T, H] bf16: the newest source (the partial, or the attention output at a boundary)
    addend: torch.Tensor,  # [T, H] bf16: added to last in fp32 (the MLP input's attention output; else zeros)
    query: torch.Tensor,  # [O, H] fp32: the attn_res queries, scaled by H^-0.5
    norm_w: torch.Tensor,  # [O, H]: the RMSNorm weights (a broadcast view for one shared norm)
    out: torch.Tensor,  # [O, T, H] bf16 out
    n_src: hl.constexpr,
    eps: hl.constexpr,
) -> torch.Tensor:
    hl.specialize(s0.size())
    hl.specialize(s0.stride())
    hl.specialize(s1.size())
    hl.specialize(s1.stride())
    hl.specialize(s2.size())
    hl.specialize(s2.stride())
    hl.specialize(s3.size())
    hl.specialize(s3.stride())
    hl.specialize(last.size())
    hl.specialize(last.stride())
    hl.specialize(addend.size())
    hl.specialize(addend.stride())
    hl.specialize(query.size())
    hl.specialize(query.stride())
    hl.specialize(norm_w.size())
    hl.specialize(norm_w.stride())
    hl.specialize(out.size())
    hl.specialize(out.stride())
    outputs = out.size(0)
    tokens = last.size(0)
    hidden = last.size(1)
    inv_h = 1.0 / hidden

    hl.prefetch_code()
    hl.pdl_wait()
    # The next kernel's launch and pre-wait prologue overlap this kernel (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

    # R. Stock: attn_res, the input RMSNorm.
    for r_t, r_o in hl.tile([tokens, outputs], block_size=[1, 1]):
        cc = (
            hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]
        )  # [16, 256]: the 9 chunks of the row
        live = cc < hidden
        q = hl.load(query, [r_o.begin, cc], extra_mask=live)
        # sources in order: s0 .. s{n_src-1}, last + addend (an online softmax over them); every load first, so
        # their latencies overlap
        x0 = hl.load(s0, [r_t.begin, cc], extra_mask=live)
        if n_src > 1:
            x1 = hl.load(s1, [r_t.begin, cc], extra_mask=live)
        if n_src > 2:
            x2 = hl.load(s2, [r_t.begin, cc], extra_mask=live)
        if n_src > 3:
            x3 = hl.load(s3, [r_t.begin, cc], extra_mask=live)
        xl = hl.load(last, [r_t.begin, cc], extra_mask=live)
        xa = hl.load(addend, [r_t.begin, cc], extra_mask=live)
        w = hl.load(norm_w, [r_o.begin, cc], extra_mask=live).to(torch.float32)
        mx, total, acc = _first(x0.to(torch.float32), q, inv_h)
        if n_src > 1:
            mx, total, acc = _next(x1.to(torch.float32), q, inv_h, mx, total, acc)
        if n_src > 2:
            mx, total, acc = _next(x2.to(torch.float32), q, inv_h, mx, total, acc)
        if n_src > 3:
            mx, total, acc = _next(x3.to(torch.float32), q, inv_h, mx, total, acc)
        mx, total, acc = _next(
            xl.to(torch.float32) + xa.to(torch.float32), q, inv_h, mx, total, acc
        )
        d = acc * (1.0 / total)
        ss = torch.sum(torch.sum(d * d, dim=1), dim=0)
        y = d * torch.rsqrt(ss * inv_h + eps) * w
        hl.store(out, [r_o.begin, r_t.begin, cc], y.to(torch.bfloat16), extra_mask=live)
    return out


def _ink_mini_glue_loop(
    s0: torch.Tensor,  # [T, H] bf16: attn_res block sources (n_src of s0 .. s3 used)
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
    last: torch.Tensor,  # [T, H] bf16: the newest source (the partial, or the attention output at a boundary)
    addend: torch.Tensor,  # [T, H] bf16: added to last in fp32 (the MLP input's attention output; else zeros)
    query: torch.Tensor,  # [Q, H] fp32: the destination attn_res queries, scaled by H^-0.5
    m0: torch.Tensor,  # [T, H] bf16: the message bank (the previous pass's last block and partial)
    m1: torch.Tensor,
    mquery: torch.Tensor,  # [O, H] fp32: the message queries, scaled
    down: torch.Tensor,  # [O, 64, 2H] bf16: the controllers' down weights
    gain_forget: torch.Tensor,  # [O, 2H, 64] bf16: the gain and forget weights' rows interleaved (gain c at 2c)
    norm_w: torch.Tensor,  # [O, H]: the RMSNorm weights (a broadcast view for one shared norm)
    dest: torch.Tensor,  # [Q, T, H] fp32 workspace
    msg: torch.Tensor,  # [O, T, H] fp32 workspace
    normed_d: torch.Tensor,  # [Q, R, H] bf16 workspace: the normalized dest (rows past T zero)
    normed_m: torch.Tensor,  # [O, R, H] bf16 workspace: the normalized message
    hid_part: torch.Tensor,  # [O, 18, R, 64] fp32 workspace: down's partials by K part of 256 (dest's 9, message's)
    mixed: torch.Tensor,  # [O, T, H] fp32 workspace
    sq_part: torch.Tensor,  # [O, T, 16] fp32 workspace: X's square sums by chunk (9 used)
    out: torch.Tensor,  # [O, T, H] bf16 out
    n_src: hl.constexpr,
    eps: hl.constexpr,
) -> torch.Tensor:
    hl.specialize(s0.size())
    hl.specialize(s0.stride())
    hl.specialize(s1.size())
    hl.specialize(s1.stride())
    hl.specialize(s2.size())
    hl.specialize(s2.stride())
    hl.specialize(s3.size())
    hl.specialize(s3.stride())
    hl.specialize(last.size())
    hl.specialize(last.stride())
    hl.specialize(addend.size())
    hl.specialize(addend.stride())
    hl.specialize(query.size())
    hl.specialize(query.stride())
    hl.specialize(m0.size())
    hl.specialize(m0.stride())
    hl.specialize(m1.size())
    hl.specialize(m1.stride())
    hl.specialize(mquery.size())
    hl.specialize(mquery.stride())
    hl.specialize(down.size())
    hl.specialize(down.stride())
    hl.specialize(gain_forget.size())
    hl.specialize(gain_forget.stride())
    hl.specialize(norm_w.size())
    hl.specialize(norm_w.stride())
    hl.specialize(dest.size())
    hl.specialize(dest.stride())
    hl.specialize(msg.size())
    hl.specialize(msg.stride())
    hl.specialize(normed_d.size())
    hl.specialize(normed_d.stride())
    hl.specialize(normed_m.size())
    hl.specialize(normed_m.stride())
    hl.specialize(hid_part.size())
    hl.specialize(hid_part.stride())
    hl.specialize(mixed.size())
    hl.specialize(mixed.stride())
    hl.specialize(sq_part.size())
    hl.specialize(sq_part.stride())
    hl.specialize(out.size())
    hl.specialize(out.stride())
    queries = query.size(0)
    outputs = out.size(0)
    q_step = (
        queries // outputs
    )  # the output's destination: its own (Q = O) or the shared one (Q = 1)
    tokens = last.size(0)
    hidden = last.size(1)
    chunks = hidden // 256
    rows = normed_d.size(1)
    inv_h = 1.0 / hidden

    hl.prefetch_code()
    hl.pdl_wait()
    # The next kernel's launch and pre-wait prologue overlap this kernel (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

    # Rd. Stock: attn_res (the destinations), controller_norm's first half.
    for r_t, r_q in hl.tile([tokens, queries], block_size=[1, 1]):
        cc = (
            hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]
        )  # [16, 256]: the 9 chunks of the row
        live = cc < hidden
        q = hl.load(query, [r_q.begin, cc], extra_mask=live)
        x0 = hl.load(s0, [r_t.begin, cc], extra_mask=live)
        if n_src > 1:
            x1 = hl.load(s1, [r_t.begin, cc], extra_mask=live)
        if n_src > 2:
            x2 = hl.load(s2, [r_t.begin, cc], extra_mask=live)
        if n_src > 3:
            x3 = hl.load(s3, [r_t.begin, cc], extra_mask=live)
        xl = hl.load(last, [r_t.begin, cc], extra_mask=live)
        xa = hl.load(addend, [r_t.begin, cc], extra_mask=live)
        mx, total, acc = _first(x0.to(torch.float32), q, inv_h)
        if n_src > 1:
            mx, total, acc = _next(x1.to(torch.float32), q, inv_h, mx, total, acc)
        if n_src > 2:
            mx, total, acc = _next(x2.to(torch.float32), q, inv_h, mx, total, acc)
        if n_src > 3:
            mx, total, acc = _next(x3.to(torch.float32), q, inv_h, mx, total, acc)
        mx, total, acc = _next(
            xl.to(torch.float32) + xa.to(torch.float32), q, inv_h, mx, total, acc
        )
        d = acc * (1.0 / total)
        hl.store(dest, [r_q.begin, r_t.begin, cc], d, extra_mask=live)
        d_r = torch.rsqrt(torch.sum(torch.sum(d * d, dim=1), dim=0) * inv_h + 1e-6)
        hl.store(
            normed_d,
            [r_q.begin, r_t.begin, cc],
            (d * d_r).to(torch.bfloat16),
            extra_mask=live,
        )

    # Rm. Stock: the message bank's attn_res, controller_norm's second half.
    for m_t, m_o in hl.tile([tokens, outputs], block_size=[1, 1]):
        mc = hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]
        m_live = mc < hidden
        mq = hl.load(mquery, [m_o.begin, mc], extra_mask=m_live)
        y0 = hl.load(m0, [m_t.begin, mc], extra_mask=m_live)
        y1 = hl.load(m1, [m_t.begin, mc], extra_mask=m_live)
        mmx, mtot, macc = _first(y0.to(torch.float32), mq, inv_h)
        mmx, mtot, macc = _next(y1.to(torch.float32), mq, inv_h, mmx, mtot, macc)
        m = macc * (1.0 / mtot)
        hl.store(msg, [m_o.begin, m_t.begin, mc], m, extra_mask=m_live)
        m_r = torch.rsqrt(torch.sum(torch.sum(m * m, dim=1), dim=0) * inv_h + 1e-6)
        hl.store(
            normed_m,
            [m_o.begin, m_t.begin, mc],
            (m * m_r).to(torch.bfloat16),
            extra_mask=m_live,
        )

    # D. Stock: controller_down (bf16 normed @ down.T, fp32 partials by K part): the dest's half, the message's.
    for dd_k, dd_o in hl.tile([chunks, outputs], block_size=[1, 1]):
        dd_cols = dd_k.begin * 256 + hl.arange(256)
        dd_acc = hl.dot(
            down[dd_o.begin, :, dd_cols],
            normed_d[dd_o.begin * q_step, :, dd_cols].permute(1, 0),
            out_dtype=torch.float32,
        )  # [rank, R]
        hid_part[dd_o.begin, dd_k.begin, :, :] = dd_acc.permute(1, 0)

    for dm_k, dm_o in hl.tile([chunks, outputs], block_size=[1, 1]):
        dm_cols = dm_k.begin * 256 + hl.arange(256)
        dm_acc = hl.dot(
            down[dm_o.begin, :, hidden + dm_cols],
            normed_m[dm_o.begin, :, dm_cols].permute(1, 0),
            out_dtype=torch.float32,
        )
        hid_part[dm_o.begin, chunks + dm_k.begin, :, :] = dm_acc.permute(1, 0)

    # X. Stock: controller_mix (h = bf16 sum of the parts; (1 - tanh(h @ forget.T)) * dest + tanh(h @ gain.T) * msg).
    for x_c, x_o in hl.tile([chunks, outputs], block_size=[1, 1]):
        cols = x_c.begin * 256 + hl.arange(256)
        rr = hl.arange(rows)
        r_live = rr < tokens
        dt = hl.load(
            dest,
            [x_o.begin * q_step, rr[None, :], cols[:, None]],
            extra_mask=r_live[None, :],
        )
        mt = hl.load(
            msg, [x_o.begin, rr[None, :], cols[:, None]], extra_mask=r_live[None, :]
        )
        hp = hl.load(
            hid_part,
            [
                x_o.begin,
                hl.arange(32)[:, None, None],
                rr[None, :, None],
                hl.arange(64)[None, None, :],
            ],
            extra_mask=(hl.arange(32)[:, None, None] < 2 * chunks)
            & r_live[None, :, None],
        )
        hb = torch.sum(hp, dim=0).to(torch.bfloat16)  # [R, rank]
        gf = hl.dot(
            gain_forget[x_o.begin, 2 * x_c.begin * 256 + hl.arange(512), :],
            hb.permute(1, 0),
            out_dtype=torch.float32,
        )  # [512, R]: (gain, forget) row pairs
        g, f = hl.split(gf.reshape(256, 2, rows).permute(0, 2, 1))
        v = (1.0 - _tanh(f)) * dt + _tanh(g) * mt
        hl.store(
            mixed,
            [x_o.begin, rr[None, :], cols[:, None]],
            v,
            extra_mask=r_live[None, :],
        )
        hl.store(
            sq_part,
            [x_o.begin, rr, x_c.begin],
            torch.sum(v * v, dim=0),
            extra_mask=r_live,
        )

    # N. Stock: the input RMSNorm of the mix (bf16).
    for n_t, n_o in hl.tile([tokens, outputs], block_size=[1, 1]):
        sp = hl.arange(16)
        ss = torch.sum(
            hl.load(sq_part, [n_o.begin, n_t.begin, sp], extra_mask=sp < chunks), dim=0
        )
        nc = hl.arange(16)[:, None] * 256 + hl.arange(256)[None, :]
        n_live = nc < hidden
        y = (
            hl.load(mixed, [n_o.begin, n_t.begin, nc], extra_mask=n_live)
            * torch.rsqrt(ss * inv_h + eps)
            * hl.load(norm_w, [n_o.begin, nc], extra_mask=n_live).to(torch.float32)
        )
        hl.store(
            out, [n_o.begin, n_t.begin, nc], y.to(torch.bfloat16), extra_mask=n_live
        )
    return out
