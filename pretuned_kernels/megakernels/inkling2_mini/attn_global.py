"""Inkling-2-Mini global (full-attention) attention sublayer of a batch-1 verify window (T = 8 rows) on one GPU as one
Helion megakernel, on SGLang's TP1 layouts: attn_local.py's sublayer with a global layer's differences:

- the K / V verify convs are dynamic: each row's weight is static_w[lag] + its own projection (weight_proj @ the
  k / v input stream, bf16), residual on, (2W + 1)^-0.5 (attention_prologue's DYNAMIC branch; PD computes the
  projections next to P);
- q and rel take the log-scaling tau of their row's position (bf16(bf16(clip) * tau));
- attention covers every cached key (no window; the rel bias only where q_pos - k_pos < rel_extent): A's tasks are
  (KV group, split), each an online softmax over the pages last - split, last - split - SPLITS, ... (attn_core.py's
  split walk), and M merges the SPLITS partials with AN's.

Roots: P [68 x KS], PD [KS], PKV [Hk x T], A [Hk x SPLITS], AN [Hk], M [T x Hk], O [18 x OP], J [T x 9].
"""

from __future__ import annotations

from pretuned_kernels.megakernels.inkling2_mini.attn_local import _q_rows
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _rel_tile
from pretuned_kernels.megakernels.inkling2_mini.attn_local import _sconv_verify
from pretuned_kernels.megakernels.inkling2_small._common import LN2
from pretuned_kernels.megakernels.inkling2_small._common import LOG2E
from pretuned_kernels.megakernels.inkling2_small._common import _l2_clip
from pretuned_kernels.megakernels.inkling2_small._common import _rsqrt_approx
from pretuned_kernels.megakernels.inkling2_small._common import _sigmoid
import torch

import helion.language as hl


def _sconv_verify_dyn(
    raw_rows: torch.Tensor,  # [taps, width] fp32: the conv input of rows row - taps + 1 .. row (bf16 values)
    in_window: torch.Tensor,  # [taps] bool: the tap's row is a verify row (else the conv-state slot)
    tap: torch.Tensor,  # [taps] int: hl.arange(taps)
    cols: torch.Tensor,  # [width]: the stream's columns
    row: int,
    static_w: torch.Tensor,  # [W, D]: the static weight by lag
    dyn: torch.Tensor,  # [taps] fp32: the row's dynamic weight (bf16 values) by lag, for these columns' head
    conv_cache: torch.Tensor,  # [slots, taps - 1, D]
    slot: torch.Tensor,
    pool: torch.Tensor,
    window: torch.Tensor,  # [B, T, taps - 1, D] out
    taps: int,
) -> torch.Tensor:
    """One verify row of the dynamic short conv (attention_prologue's _verify_sconv, DYNAMIC: lag 0 (the row) first,
    weight static_w[lag] + dyn[lag], residual on, (2W + 1)^-0.5) + the window save, bf16 like the stock output."""
    has_cache = pool & (slot > 0)
    prior = hl.load(
        conv_cache,
        [
            slot,
            torch.clamp_min(row - (taps - 1) + tap + (taps - 1), 0)[:, None],
            cols[None, :],
        ],
        extra_mask=(~in_window)[:, None] & pool,
    ).to(torch.float32)
    value = torch.where(
        in_window[:, None], raw_rows, torch.where(has_cache, prior, 0.0)
    )
    raw = torch.where(in_window[:, None], raw_rows, prior)
    hl.store(
        window,
        [0, row, (tap - 1)[:, None], cols[None, :]],
        raw.to(torch.bfloat16),
        extra_mask=(tap >= 1)[:, None] & pool,
    )
    acc = hl.zeros([cols.size(0)], dtype=torch.float32)
    current = hl.zeros([cols.size(0)], dtype=torch.float32)
    for lag in hl.static_range(taps):
        v_l = torch.sum(
            torch.where((tap == taps - 1 - lag)[:, None], value, 0.0), dim=0
        )
        d_l = torch.sum(torch.where(tap == lag, dyn, 0.0), dim=0)
        acc = acc + v_l * (hl.load(static_w, [lag, cols]).to(torch.float32) + d_l)
        if lag == 0:
            current = v_l
    return (
        ((acc + current) * (2 * taps + 1) ** -0.5).to(torch.bfloat16).to(torch.float32)
    )


def _rel_r(
    part: torch.Tensor,
    r_scale_rows: torch.Tensor,
    tok: int,
    head: int,
    live: torch.Tensor,
    tau: torch.Tensor,
    r_col: int,
    d_rel: int,
    tokens: int,
    threshold: float,
    eps: float,
) -> torch.Tensor:
    """_rel_bias's left operand: the rows' clipped, tau-scaled r (bf16) in their token's K block."""
    r_d = hl.arange(d_rel)
    r_raw = (
        torch.sum(
            hl.load(
                part,
                [
                    slice(None),
                    tok[:, None],
                    (r_col + head * d_rel)[:, None] + r_d[None, :],
                ],
                extra_mask=live[None, :, None],
            ),
            dim=0,
        )
        .to(torch.bfloat16)
        .to(torch.float32)
    )
    r_bf = _l2_clip(r_scale_rows.to(torch.float32) * r_raw, threshold, eps).to(
        torch.bfloat16
    )
    r_bf = (r_bf.to(torch.float32) * tau[:, None]).to(torch.bfloat16)
    rows = tok.size(0)
    kk = hl.arange(tokens * d_rel)
    spread = r_bf[:, None, :].expand(rows, tokens, d_rel).reshape(rows, tokens * d_rel)
    return torch.where(tok[:, None] == (kk // d_rel)[None, :], spread, 0.0)


def _tau(pos: torch.Tensor, floor: float, alpha: float) -> torch.Tensor:
    """compute_log_scaling_tau: 1 + alpha * log(max((pos + 1) / floor, 1))."""
    return 1.0 + alpha * torch.log(
        torch.clamp_min((pos + 1).to(torch.float32) * (1.0 / floor), 1.0)
    )


def _ink_mini_attn_global(
    x: torch.Tensor,  # [S, R, H] bf16: the attention input streams (S = 3: q, k, v; S = 1: one); rows past T zero
    w_qkvr: torch.Tensor,  # [N, KS, H/KS] bf16 view of kvqr's weight [N, H] (N = 8600: k | v | q | r | gate | sinks)
    part: torch.Tensor,  # [KS, R, N] fp32 workspace: the qkvr split-K partials
    wkv: torch.Tensor,  # [2 Dd, KS, H/KS] bf16 view of cat(k_sconv.weight_proj, v_sconv.weight_proj) (Dd = Hk x W)
    dyn_part: torch.Tensor,  # [KS, R, 2 Dd] fp32 workspace: the dynamic weight projections' split-K partials
    k_conv_w: torch.Tensor,  # [W, Dkv]: k_sconv.static_w (by lag; Dkv = 8 heads x 128, W = 4 taps)
    v_conv_w: torch.Tensor,  # [W, Dkv]: v_sconv.static_w
    k_conv_cache: torch.Tensor,  # [slots, W - 1, Dkv] bf16: k_sconv's conv-state stream of this visit
    v_conv_cache: torch.Tensor,  # [slots, W - 1, Dkv] bf16
    k_window: torch.Tensor,  # [B, T, W - 1, Dkv] bf16 out: each verify row's K conv window
    v_window: torch.Tensor,  # [B, T, W - 1, Dkv] bf16 out
    kv_slot: torch.Tensor,  # [1] int64: the request's K/V conv-state slot
    kv_pool: torch.Tensor,  # [1] bool: whether it has one
    q_scale: torch.Tensor,  # [Hq, 128] bf16: q_l2_clip scale
    r_scale: torch.Tensor,  # [Hq, 16] bf16: rel_l2_clip scale
    rel_proj: torch.Tensor,  # [16, E] bf16: rel_logits_proj (E = rel_extent = 1024)
    k_cache: torch.Tensor,  # [P, BS, Hk, 128] bf16: the layer's (SWA) K cache, pages of BS keys
    v_cache: torch.Tensor,  # [P, BS, Hk, 128] bf16
    page_table: torch.Tensor,  # [MP] int32: the request's pages
    seq_len: torch.Tensor,  # [1] int32: keys in the cache, the T new rows included
    kv_loc: torch.Tensor,  # [T] int64: the new rows' KV cache slots (page * BS + row)
    q_ws: torch.Tensor,  # [T, Hk, 4, 128] bf16 workspace (padded heads zero)
    rel_ws: torch.Tensor,  # [T, Hq, E] bf16 workspace
    att_ws: torch.Tensor,  # [Hk, SPLITS, 32, 128] fp32 workspace: per-split normalized partial outputs
    lse_ws: torch.Tensor,  # [Hk, PAGES, 32] fp32 workspace: per-page log2-sum-exp2 (-inf: no visible key)
    kv_new: torch.Tensor,  # [2, 16, Hk, 128] bf16 workspace: (K | V, new row (T used), KV head, dim)
    att_new: torch.Tensor,  # [Hk, 32, 128] fp32 workspace: AN's normalized partial outputs
    lse_new: torch.Tensor,  # [Hk, 32] fp32 workspace: AN's log2-sum-exp2
    o_in: torch.Tensor,  # [R, OP, 3072 / OP] bf16 workspace: gate-sink output by wo K part (pad rows zero)
    wo: torch.Tensor,  # [H, OP, 3072 / OP] bf16 view of wo_ud's weight [H, 3072] (OP = 8: a KV group's heads a part)
    part_o: torch.Tensor,  # [OP, R, H] fp32 workspace: wo partials by K part
    a_conv_w: torch.Tensor,  # [H, W] bf16: attn_sconv weight
    a_conv_cache: torch.Tensor,  # [slots, W - 1, H] bf16: attn_sconv's conv-state stream of this visit
    a_window: torch.Tensor,  # [B, T, W - 1, H] bf16 out
    a_slot: torch.Tensor,  # [1] int64
    a_pool: torch.Tensor,  # [1] bool
    out: torch.Tensor,  # [T, H] bf16 out: attn_sconv(wo rows) (the layer's attention output)
    qk_threshold: hl.constexpr,
    rel_threshold: hl.constexpr,
    clip_eps: hl.constexpr,
    norm_eps: hl.constexpr,
    store_kv: hl.constexpr,
    tau_floor: hl.constexpr,
    tau_alpha: hl.constexpr,  # M stores the new rows into the KV cache (else the caller stores kv_new after)
) -> torch.Tensor:
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(w_qkvr.size())
    hl.specialize(w_qkvr.stride())
    hl.specialize(part.size())
    hl.specialize(wkv.size())
    hl.specialize(wkv.stride())
    hl.specialize(dyn_part.size())
    hl.specialize(dyn_part.stride())
    hl.specialize(part.stride())
    hl.specialize(k_conv_w.size())
    hl.specialize(k_conv_w.stride())
    hl.specialize(v_conv_w.size())
    hl.specialize(v_conv_w.stride())
    hl.specialize(k_conv_cache.size())
    hl.specialize(k_conv_cache.stride())
    hl.specialize(v_conv_cache.size())
    hl.specialize(v_conv_cache.stride())
    hl.specialize(k_window.size())
    hl.specialize(k_window.stride())
    hl.specialize(v_window.size())
    hl.specialize(v_window.stride())
    hl.specialize(kv_slot.size())
    hl.specialize(kv_slot.stride())
    hl.specialize(kv_pool.size())
    hl.specialize(kv_pool.stride())
    hl.specialize(q_scale.size())
    hl.specialize(q_scale.stride())
    hl.specialize(r_scale.size())
    hl.specialize(r_scale.stride())
    hl.specialize(rel_proj.size())
    hl.specialize(rel_proj.stride())
    hl.specialize(k_cache.size())
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.size())
    hl.specialize(v_cache.stride())
    hl.specialize(page_table.size())
    hl.specialize(page_table.stride())
    hl.specialize(seq_len.size())
    hl.specialize(seq_len.stride())
    hl.specialize(kv_loc.size())
    hl.specialize(kv_loc.stride())
    hl.specialize(q_ws.size())
    hl.specialize(q_ws.stride())
    hl.specialize(rel_ws.size())
    hl.specialize(rel_ws.stride())
    hl.specialize(att_ws.size())
    hl.specialize(att_ws.stride())
    hl.specialize(lse_ws.size())
    hl.specialize(lse_ws.stride())
    hl.specialize(kv_new.size())
    hl.specialize(kv_new.stride())
    hl.specialize(att_new.size())
    hl.specialize(att_new.stride())
    hl.specialize(lse_new.size())
    hl.specialize(lse_new.stride())
    hl.specialize(o_in.size())
    hl.specialize(o_in.stride())
    hl.specialize(wo.size())
    hl.specialize(wo.stride())
    hl.specialize(part_o.size())
    hl.specialize(part_o.stride())
    hl.specialize(a_conv_w.size())
    hl.specialize(a_conv_w.stride())
    hl.specialize(a_conv_cache.size())
    hl.specialize(a_conv_cache.stride())
    hl.specialize(a_window.size())
    hl.specialize(a_window.stride())
    hl.specialize(a_slot.size())
    hl.specialize(a_slot.stride())
    hl.specialize(a_pool.size())
    hl.specialize(a_pool.stride())
    hl.specialize(out.size())
    hl.specialize(out.stride())
    streams = x.size(0)
    hidden = x.size(2)
    n_qkvr, k_splits, k_per = w_qkvr.size()
    tokens = q_ws.size(0)
    kv_heads, padded, head_dim = q_ws.size(1), q_ws.size(2), q_ws.size(3)
    heads = q_scale.size(0)
    group = heads // kv_heads
    d_rel = r_scale.size(1)
    rel_extent = rel_proj.size(1)
    page_size = k_cache.size(1)
    n_pages = att_ws.size(1)
    rows = padded * tokens  # attention rows of a KV group: (token, padded head)
    kv_width = kv_heads * head_dim
    q_width = heads * head_dim
    k_col = 0
    v_col = kv_width
    q_col = 2 * kv_width
    r_col = q_col + q_width
    gate_col = r_col + heads * d_rel
    sink_col = gate_col + q_width
    o_parts, o_split = wo.size(1), wo.size(2)
    taps = k_conv_w.size(0)
    d_dyn = wkv.size(0) // 2
    scale_log2 = head_dim**-0.5 * LOG2E
    new_keys = kv_new.size(1)
    live_pages = n_pages  # M merges every split
    x4 = x.view(streams, x.size(1), k_splits, k_per)
    att_flat = att_ws.view(
        att_ws.size(0), att_ws.size(1), att_ws.size(2) * att_ws.size(3)
    )
    stream_step = (
        streams // 3
    )  # S = 3: column block -> its stream; S = 1: stream 0 throughout

    hl.prefetch_code()
    hl.pdl_wait()

    # P. Stock: kvqr (bf16 x bf16 -> bf16; here fp32 partials by K split, summed by the readers in a fixed order). K
    # columns read the k stream, V columns the v stream, the rest the q stream.
    for p_n, p_s in hl.tile([n_qkvr, k_splits], block_size=[128, 1]):
        p_blk = (
            p_n.begin // kv_width
        )  # 0: K columns, 1: V columns, 2 and up: the q stream's
        p_rest = 1 - 1 // (
            p_blk // 2 + 1
        )  # p_blk >= 2, in integer arithmetic (a scalar has no where)
        p_stream = ((p_blk * (1 - p_rest) + 2 * p_rest + 1) % 3) * stream_step
        p_acc = hl.zeros([p_n, x.size(1)], dtype=torch.float32)
        for p_k in hl.tile(k_per, block_size=128):
            p_acc = hl.dot(
                w_qkvr[p_n, p_s.begin, p_k],
                x4[p_stream, :, p_s.begin, p_k].permute(1, 0),
                acc=p_acc,
            )
        part[p_s.begin, :, p_n] = p_acc.permute(1, 0)

    # PD. Stock: the dynamic conv weights (k_sconv / v_sconv weight_proj @ the k / v input stream; fp32 partials by K
    # split, summed and rounded to bf16 by PKV).
    for d_s in hl.tile(k_splits, block_size=1):
        d_acc_k = hl.zeros([wkv.size(0), x.size(1)], dtype=torch.float32)
        d_acc_v = hl.zeros([wkv.size(0), x.size(1)], dtype=torch.float32)
        for d_k in hl.tile(k_per, block_size=128):
            d_w = wkv[:, d_s.begin, d_k]
            d_acc_k = hl.dot(
                d_w, x4[stream_step, :, d_s.begin, d_k].permute(1, 0), acc=d_acc_k
            )
            d_acc_v = hl.dot(
                d_w, x4[2 * stream_step, :, d_s.begin, d_k].permute(1, 0), acc=d_acc_v
            )
        d_sel = (hl.arange(wkv.size(0)) < d_dyn)[:, None]
        dyn_part[d_s.begin, :, :] = torch.where(d_sel, d_acc_k, d_acc_v).permute(1, 0)

    # PKV. Stock: attention_prologue's K / V verify sconvs (windows saved), K L2 clip, V RMSNorm (no gamma), bf16 at
    # every step. The rows go to kv_new (M stores them into the cache).
    for k_g, k_t in hl.tile([kv_heads, tokens], block_size=[1, 1]):
        k_cols = k_g.begin * head_dim + hl.arange(head_dim)
        k_tap = hl.arange(taps)
        k_src = k_t.begin - (taps - 1) + k_tap
        k_in = k_src >= 0
        k_raw = (
            torch.sum(
                hl.load(
                    part,
                    [
                        slice(None),
                        torch.clamp_min(k_src, 0)[:, None],
                        (k_col + k_cols)[None, :],
                    ],
                    extra_mask=k_in[None, :, None],
                ),
                dim=0,
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        v_raw = (
            torch.sum(
                hl.load(
                    part,
                    [
                        slice(None),
                        torch.clamp_min(k_src, 0)[:, None],
                        (v_col + k_cols)[None, :],
                    ],
                    extra_mask=k_in[None, :, None],
                ),
                dim=0,
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        k_dyn = torch.sum(
            hl.load(dyn_part, [slice(None), k_t.begin, k_g.begin * taps + k_tap]), dim=0
        )
        v_dyn = torch.sum(
            hl.load(
                dyn_part, [slice(None), k_t.begin, d_dyn + k_g.begin * taps + k_tap]
            ),
            dim=0,
        )
        k_conv = _sconv_verify_dyn(
            k_raw,
            k_in,
            k_tap,
            k_cols,
            k_t.begin,
            k_conv_w,
            k_dyn.to(torch.bfloat16).to(torch.float32),
            k_conv_cache,
            kv_slot[0],
            kv_pool[0],
            k_window,
            taps,
        )
        v_conv = _sconv_verify_dyn(
            v_raw,
            k_in,
            k_tap,
            k_cols,
            k_t.begin,
            v_conv_w,
            v_dyn.to(torch.bfloat16).to(torch.float32),
            v_conv_cache,
            kv_slot[0],
            kv_pool[0],
            v_window,
            taps,
        )
        k_new = _l2_clip(k_conv[None, :], qk_threshold, clip_eps).to(torch.bfloat16)
        kv_new[0, k_t.begin, k_g.begin, :] = k_new.reshape(head_dim)
        v_rstd = _rsqrt_approx(
            torch.sum(v_conv * v_conv, dim=0) * (1.0 / head_dim) + norm_eps
        )
        kv_new[1, k_t.begin, k_g.begin, :] = (v_conv * v_rstd).to(torch.bfloat16)

    # A. Stock: paged_rel_bias_decode over every cached key (scores q.k * scale + rel[q_pos - k_pos] where q_pos - k_pos
    # < rel_extent); one task per (KV group, split): an online softmax over the split's pages, newest first (the T new
    # rows' keys are AN's).
    for a_g, a_s in hl.tile([kv_heads, n_pages], block_size=[1, 1]):
        cache_end = seq_len[0] - tokens
        a_rows = hl.arange(rows)
        r_tok = a_rows // padded
        r_head = a_rows % padded
        a_hl = r_head < group
        a_head = a_g.begin * group + torch.where(a_hl, r_head, 0)
        q_pos = cache_end + r_tok
        a_tau = _tau(q_pos, tau_floor, tau_alpha)
        a_qs = hl.load(q_scale, [a_head[:, None], hl.arange(head_dim)[None, :]])
        a_rs = hl.load(r_scale, [a_head[:, None], hl.arange(d_rel)[None, :]])
        qq = _q_rows(
            part,
            a_qs,
            r_tok,
            a_head,
            a_hl,
            q_col,
            head_dim,
            qk_threshold,
            clip_eps,
            tau=a_tau,
        )
        r_blk = _rel_r(
            part,
            a_rs,
            r_tok,
            a_head,
            a_hl,
            a_tau,
            r_col,
            d_rel,
            tokens,
            rel_threshold,
            clip_eps,
        )
        keys = hl.arange(page_size)
        last_c = (cache_end + page_size - 1) // page_size - 1
        n_iter = torch.clamp_min(last_c - a_s.begin + n_pages, 0) // n_pages
        m_i = hl.full([rows], -1e30, dtype=torch.float32)
        l_i = hl.zeros([rows], dtype=torch.float32)
        a_acc = hl.zeros([rows, head_dim], dtype=torch.float32)
        for a_k in hl.tile(n_iter, block_size=1):
            page_idx = last_c - a_s.begin - a_k.begin * n_pages
            blk = page_table[page_idx]
            kv_pos = page_idx * page_size + keys
            a_in = kv_pos < cache_end
            kk = hl.load(
                k_cache, [blk, keys, a_g.begin, slice(None)], extra_mask=a_in[:, None]
            )
            vv = hl.load(
                v_cache, [blk, keys, a_g.begin, slice(None)], extra_mask=a_in[:, None]
            )
            dist = q_pos[:, None] - kv_pos[None, :]
            valid = a_in[None, :] & a_hl[:, None]
            tile = _rel_tile(
                rel_proj, cache_end - page_idx * page_size, keys, tokens, d_rel
            )
            bias = (
                hl.dot(r_blk, tile, out_dtype=torch.float32)
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            bias = torch.where(dist < rel_extent, bias, 0.0)
            scores = hl.dot(qq, kk.permute(1, 0), out_dtype=torch.float32)
            logits = torch.where(valid, scores * scale_log2 + bias * LOG2E, -1e30)
            m_new = torch.maximum(m_i, torch.amax(logits, dim=1))
            alpha = torch.exp2(m_i - m_new)
            prob = torch.where(valid, torch.exp2(logits - m_new[:, None]), 0.0)
            l_i = l_i * alpha + torch.sum(prob, dim=1)
            a_acc = a_acc * alpha[:, None] + hl.dot(
                prob.to(torch.bfloat16), vv, out_dtype=torch.float32
            )
            m_i = m_new
        seen = l_i > 0.0
        att_ws[a_g.begin, a_s.begin, :, :] = (
            a_acc / torch.where(seen, l_i, 1.0)[:, None]
        )
        lse_ws[a_g.begin, a_s.begin, :] = torch.where(
            seen, m_i + torch.log2(torch.where(seen, l_i, 1.0)), float("-inf")
        )

    # AN. The same over the T new keys of each KV group (kv_new; every one is inside every row's window).
    for n_g in hl.tile(kv_heads, block_size=1):
        n_rows = hl.arange(rows)
        n_tok = n_rows // padded
        n_head = n_rows % padded
        n_keys = hl.arange(new_keys)
        n_hl = n_head < group
        n_hd = n_g.begin * group + torch.where(n_hl, n_head, 0)
        n_rtile = _rel_tile(rel_proj, 0, n_keys, tokens, d_rel)
        n_qs = hl.load(q_scale, [n_hd[:, None], hl.arange(head_dim)[None, :]])
        n_rs = hl.load(r_scale, [n_hd[:, None], hl.arange(d_rel)[None, :]])
        nk = kv_new[0, :, n_g.begin, :]
        nv = kv_new[1, :, n_g.begin, :]
        n_tau = _tau(seq_len[0] - tokens + n_tok, tau_floor, tau_alpha)
        nq = _q_rows(
            part,
            n_qs,
            n_tok,
            n_hd,
            n_hl,
            q_col,
            head_dim,
            qk_threshold,
            clip_eps,
            tau=n_tau,
        )
        n_dist = n_tok[:, None] - n_keys[None, :]
        n_valid = (n_dist >= 0) & n_hl[:, None]
        n_bias = (
            hl.dot(
                _rel_r(
                    part,
                    n_rs,
                    n_tok,
                    n_hd,
                    n_hl,
                    n_tau,
                    r_col,
                    d_rel,
                    tokens,
                    rel_threshold,
                    clip_eps,
                ),
                n_rtile,
                out_dtype=torch.float32,
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        n_scores = hl.dot(nq, nk.permute(1, 0), out_dtype=torch.float32)
        n_logits = torch.where(
            n_valid, n_scores * scale_log2 + n_bias * LOG2E, float("-inf")
        )
        n_max = torch.amax(n_logits, dim=1)
        n_safe = torch.where(n_max > float("-inf"), n_max, 0.0)
        n_prob = torch.exp2(n_logits - n_safe[:, None])
        n_sum = torch.sum(n_prob, dim=1)
        n_pv = hl.dot(n_prob.to(torch.bfloat16), nv, out_dtype=torch.float32)
        n_seen = n_sum > 0.0
        att_new[n_g.begin, :, :] = n_pv / torch.where(n_seen, n_sum, 1.0)[:, None]
        lse_new[n_g.begin, :] = torch.where(
            n_seen, n_safe + torch.log2(n_sum), float("-inf")
        )

    # M. Stock: the split merge (natural-log lse), then combine_gate_sink: out * sigmoid(gate) * sigmoid(lse - sink),
    # bf16; one task per (token, KV group): its padded heads' rows. A partial of weight 0 is still read (finite: A
    # only writes normalized partials into the zeroed workspace). The task also stores the token's new K / V rows of
    # the group into the cache, after every A task read it (M waits for them).
    for m_t, m_g in hl.tile([tokens, kv_heads], block_size=[1, 1]):
        m_hh = hl.arange(padded)
        m_live = m_hh < group
        m_head = m_g.begin * group + torch.where(m_live, m_hh, 0)
        m_r = m_t.begin * padded + m_hh  # the heads' attention rows in the group
        m_dims = hl.arange(head_dim)
        m_pages = hl.arange(n_pages)
        gate = (
            torch.sum(
                hl.load(
                    part,
                    [
                        slice(None),
                        m_t.begin,
                        (gate_col + m_head * head_dim)[:, None] + m_dims[None, :],
                    ],
                ),
                dim=0,
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )  # [padded, D]
        sink = torch.sum(
            hl.load(part, [slice(None), m_t.begin, sink_col + m_head]), dim=0
        )
        sink = sink.to(torch.bfloat16).to(torch.float32)  # [padded]
        m_lse = torch.where(
            (m_pages < live_pages)[:, None],
            hl.load(
                lse_ws,
                [m_g.begin, m_pages[:, None], m_r[None, :]],
                extra_mask=(m_pages < live_pages)[:, None],
            ),
            float("-inf"),
        )  # [pages, padded]: slots past the window's 9 have no task
        n_lse = hl.load(lse_new, [m_g.begin, m_r])  # [padded]
        top = torch.maximum(torch.amax(m_lse, dim=0), n_lse)
        top = torch.where(top > float("-inf"), top, 0.0)
        n_weight = torch.exp2(n_lse - top)
        p_weight = torch.exp2(m_lse - top[None, :])
        total = torch.sum(p_weight, dim=0) + n_weight
        att = hl.load(
            att_flat,
            [
                m_g.begin,
                m_pages[:, None, None],
                (m_r * head_dim)[None, :, None] + m_dims[None, None, :],
            ],
            extra_mask=(m_pages < live_pages)[:, None, None],
        )  # [pages, padded, D]
        merged = (
            torch.sum(att * p_weight[:, :, None], dim=0)
            + hl.load(att_new, [m_g.begin, m_r[:, None], m_dims[None, :]])
            * n_weight[:, None]
        )
        merged = merged / torch.where(total > 0.0, total, 1.0)[:, None]
        lse = (top + torch.log2(total)) * LN2
        gated = merged * _sigmoid(gate)
        gated = gated * _sigmoid(lse - sink)[:, None]
        m_col0 = (
            m_head * head_dim
        )  # (a group's heads lie in one wo K part: o_split is 3 x 128 columns)
        hl.store(
            o_in,
            [
                m_t.begin,
                (m_col0 // o_split)[:, None],
                (m_col0 % o_split)[:, None] + m_dims[None, :],
            ],
            gated.to(torch.bfloat16),
            extra_mask=m_live[:, None],
        )
        if store_kv:
            m_loc = kv_loc[m_t.begin]
            m_ok = (hl.zeros([head_dim], dtype=torch.int64) + m_loc) >= 0
            hl.store(
                k_cache,
                [m_loc // page_size, m_loc % page_size, m_g.begin, m_dims],
                kv_new[0, m_t.begin, m_g.begin, :],
                extra_mask=m_ok,
            )
            hl.store(
                v_cache,
                [m_loc // page_size, m_loc % page_size, m_g.begin, m_dims],
                kv_new[1, m_t.begin, m_g.begin, :],
                extra_mask=m_ok,
            )

    # The next kernel's launch overlaps O and J (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

    # O. Stock: wo_ud (bf16; here fp32 partials by K quarter, summed in order by J).
    for o_n, o_q in hl.tile([hidden, o_parts], block_size=[128, 1]):
        o_acc = hl.zeros([o_n, o_in.size(0)], dtype=torch.float32)
        for o_k in hl.tile(o_split, block_size=128):
            o_acc = hl.dot(
                wo[o_n, o_q.begin, o_k],
                o_in[:, o_q.begin, o_k].permute(1, 0),
                acc=o_acc,
            )
        part_o[o_q.begin, :, o_n] = o_acc.permute(1, 0)

    # J. Stock: the bf16 wo rows t - 3 .. t (the quarters summed in order), attn_sconv (verify window) -> out.
    for j_t, j_c in hl.tile([tokens, hidden // 256], block_size=[1, 1]):
        j_cols = j_c.begin * 256 + hl.arange(256)
        j_tap = hl.arange(taps)
        j_src = j_t.begin - (taps - 1) + j_tap
        j_in = j_src >= 0
        j_rows = torch.clamp_min(j_src, 0)
        j_sum = hl.zeros([taps, 256], dtype=torch.float32)
        for j_q in hl.static_range(o_parts):
            j_sum = j_sum + hl.load(
                part_o,
                [j_q, j_rows[:, None], j_cols[None, :]],
                extra_mask=j_in[:, None],
            )
        j_raw = j_sum.to(torch.bfloat16).to(torch.float32)
        y = _sconv_verify(
            j_raw,
            j_in,
            j_tap,
            j_cols,
            j_t.begin,
            a_conv_w,
            a_conv_cache,
            a_slot[0],
            a_pool[0],
            a_window,
            taps,
        )
        out[j_t.begin, j_cols] = y.to(torch.bfloat16)
    return out
