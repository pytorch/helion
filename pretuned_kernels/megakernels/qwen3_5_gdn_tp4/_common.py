# ruff: noqa: ANN001, ANN202
"""Helpers of the Qwen3.5 TP4 Gated-DeltaNet mixer megakernels (the mixer and the
merged MoE + GDN layer): in_proj's window rows from its K-chunk partials,
SGLang's ``causal_conv1d_update`` (state, window row, post-window state) and the
core's causal products.

A window token's results never read a later token's values: those terms are
selected out, not multiplied by zero, so a non-finite later (rejected) draft
cannot reach an earlier token's output or ring record (as in SGLang's kernels)."""

from __future__ import annotations

import torch

import helion.language as hl


def _shift(x, lanes, d):
    """``x[t + d]`` over the window lanes (0 off the window), exactly: one term."""
    pick = lanes[None, :] == lanes[:, None] + d
    return torch.sum(torch.where(pick[:, :, None], x[None, :, :], 0.0), dim=1)


def finite(x):
    """``x`` with its non-finite entries as 0, so a later product's zero terms stay
    zero: ``0 * NaN`` would carry a rejected draft's non-finite values into an
    earlier token's sums."""
    return torch.where(torch.abs(x) < float("inf"), x, 0.0)


def proj_rows(parts, chunks, scale, lanes, live, channels):
    """An in_proj output's window rows for ``channels``: BF16(sum over the K
    chunks' FP32 partials in chunk order * scale), as [lanes, channels] FP32
    holding the BF16 values (0 past the window)."""
    lane = torch.where(live, lanes, 0)
    acc = hl.zeros([lanes.size(0), channels.size(0)], dtype=torch.float32)
    for c in hl.static_range(chunks):
        acc = acc + hl.load(
            parts, [c, lane[:, None], channels[None, :]], extra_mask=live[:, None]
        )
    return (acc * scale).to(torch.bfloat16).to(torch.float32)


def conv_silu(x, state2, conv_weight, state_row0, channels, lanes, live):
    """SGLang's ``causal_conv1d_update`` (width 4, SiLU, no bias) of the window rows
    ``x`` [lanes, channels]: token t sums bf16(w_j * E[t + j]) in FP32 over E =
    [state0, state1, state2, x_0 ..], the output rounds to BF16. Returns [lanes,
    channels] FP32 holding those BF16 values."""
    acc = hl.zeros([lanes.size(0), channels.size(0)], dtype=torch.float32)
    for j in hl.static_range(4):
        src = lanes + j - 3
        from_state = live & (src < 0)
        s = hl.load(
            state2,
            [
                (state_row0 + channels)[None, :],
                torch.where(from_state, src + 3, 0)[:, None],
            ],
            extra_mask=from_state[:, None],
        ).to(torch.float32)
        e = torch.where(from_state[:, None], s, _shift(x, lanes, j - 3))
        w = hl.load(conv_weight, [channels, j]).to(torch.float32)
        acc = acc + (e * w[None, :]).to(torch.bfloat16).to(torch.float32)
    return (acc / (1.0 + torch.exp(-acc))).to(torch.bfloat16).to(torch.float32)


def store_conv_window(
    x, state2, window2, state_row0, window_row0, channels, lanes, live, ok=None
):
    """The deduplicated verify window row ``[state[1], state[2], x_0 .. x_{T-1}]``
    of ``channels`` (SGLang's commit restores the accepted step's state from it);
    ``ok`` False (a padding request): no row."""
    two = hl.arange(2)
    hl.store(
        window2,
        [(window_row0 + channels)[:, None], two[None, :]],
        hl.load(state2, [(state_row0 + channels)[:, None], (two + 1)[None, :]]),
        extra_mask=None if ok is None else ok & (two[None, :] >= 0),
    )
    hl.store(
        window2,
        [(window_row0 + channels)[None, :], (lanes + 2)[:, None]],
        x.to(torch.bfloat16),
        extra_mask=live[:, None],
    )


def store_conv_state(x, state2, state_row0, channels, lanes, live, tokens, state_len):
    """The post-window conv state ``[x_{T-3}, x_{T-2}, x_{T-1}]`` of ``channels``
    (the kernels assert ``tokens >= state_len``: no old column stays)."""
    tail = live & (lanes >= tokens - state_len)
    hl.store(
        state2,
        [
            (state_row0 + channels)[None, :],
            torch.where(tail, lanes - (tokens - state_len), 0)[:, None],
        ],
        x.to(torch.bfloat16),
        extra_mask=tail[:, None],
    )


# The ReplaySSM verify core's task body, shared by the GDN mixer and the merged
# MoE + GDN layer (one copy: the order of its loads and math sets the FP32
# rounding the two kernels must agree on bit for bit). The callers keep the task
# setup, the key head's ring key stores between ``core_key_products`` and
# ``core_outputs`` (their task's condition), the cumulative sums (``torch.cumsum``
# lowers in a kernel body only, not in a traced helper) and the output hand-off.


def core_operands(
    g1,
    dc2,
    h0_2,
    kc2,
    ba_partials2,
    mixed_qkv,
    dt_bias,
    A_log,
    slot,
    rslot,
    h,
    hv,
    v_cols,
    kcols,
    hist_live,
    phys_c,
    ba_slices,
    tokens,
    lane,
    req,
    win,
    qkv_rows,
    live,
    q_channels,
    k_channels,
    v_channels,
    v_heads,
    heads,
    ring,
    head_v,
    z_gate,
):
    """A core task's loads in issue order and the gates: the committed history's
    log-decays ``g_hist`` and update vectors ``d_hist`` [v_cols, L], the
    checkpoint rows ``h0_all`` and history keys ``k_hist_all`` (no producer in
    the launch, issued first); in_proj_ba's partials summed (BF16, ``b_s`` /
    ``a_s``, rows ``lane`` or, with a request ``req``, ``req * win + lane``),
    the window's log-decays ``g_s`` and ``beta_s`` (the ba root ends early, so
    its wait and loads issue before the conv wait instead of after the key
    products; the caller takes their cumulative sum); ``z_gate`` (the z rows'
    partials, chunks, in_proj scales, the lanes and the conv's channel count, or
    None): the gated norm's ``gate`` (``gc_z``, its live lanes, rows and value
    channels), named before the conv's rows so its wait and loads precede the
    conv wait; the window's q / k rows and ``v_s`` [v_cols, lanes] (the conv's
    output, rows ``qkv_rows``)."""
    g_hist = torch.where(
        hist_live,
        hl.load(g1, [(rslot * v_heads + hv) * ring + phys_c], extra_mask=hist_live),
        0.0,
    )
    d_hist = (
        hl.load(
            dc2,
            [((rslot * v_heads + hv) * ring + phys_c)[:, None], v_cols[None, :]],
            extra_mask=hist_live[:, None],
        )
        .to(torch.float32)
        .T
    )
    h0_all = hl.load(
        h0_2, [((slot * v_heads + hv) * head_v + v_cols)[:, None], kcols[None, :]]
    )
    k_hist_all = hl.load(
        kc2,
        [((rslot * heads + h) * ring + phys_c)[:, None], kcols[None, :]],
        extra_mask=hist_live[:, None],
    )
    ba_rows = (hl.arange(ba_slices) * tokens)[:, None] + (
        lane if req is None else req * win + lane
    )[None, :]
    b_s = torch.sum(
        hl.load(ba_partials2, [ba_rows, hv], extra_mask=live[None, :]), dim=0
    ).to(torch.bfloat16)
    a_s = torch.sum(
        hl.load(ba_partials2, [ba_rows, v_heads + hv], extra_mask=live[None, :]),
        dim=0,
    ).to(torch.bfloat16)
    b_s = b_s.to(torch.float32)
    a_s = a_s.to(torch.float32)
    x = a_s + hl.load(dt_bias, [hv]).to(torch.float32)
    softplus = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
    g_s = torch.where(live, -torch.exp(hl.load(A_log, [hv])) * softplus, 0.0)
    beta_s = torch.where(live, 1.0 / (1.0 + torch.exp(-b_s)), 0.0)
    gate = None
    if z_gate is not None:
        z_parts, z_chunks, z_scales, lanes, conv_dim = z_gate
        gc_live = lanes < win
        gc_rows = req * win + torch.where(gc_live, lanes, 0)
        gc_channels = hv * head_v + v_cols
        gc_z = proj_rows(
            z_parts,
            z_chunks,
            hl.load(z_scales, [1]),
            req * win + lanes,
            gc_live,
            conv_dim + gc_channels,
        )
        gate = (gc_z, gc_live, gc_rows, gc_channels)
    q_full = hl.load(
        mixed_qkv, [qkv_rows[:, None], q_channels[None, :]], extra_mask=live[:, None]
    ).to(torch.float32)
    k_full = hl.load(
        mixed_qkv, [qkv_rows[:, None], k_channels[None, :]], extra_mask=live[:, None]
    ).to(torch.float32)
    v_s = (
        hl.load(
            mixed_qkv,
            [qkv_rows[:, None], v_channels[None, :]],
            extra_mask=live[:, None],
        )
        .to(torch.float32)
        .T
    )
    return (
        g_hist,
        d_hist,
        h0_all,
        k_hist_all,
        b_s,
        a_s,
        g_s,
        beta_s,
        gate,
        q_full,
        k_full,
        v_s,
    )


def core_key_products(
    q_full,
    k_full,
    live,
    scale,
    h0_all,
    k_hist_all,
    hw_q,
    hw_k,
    scores_q,
    scores_k,
    kk_mat,
    kq_mat,
):
    """The window's key products (one K step covers the whole head): the q / k
    rows' inverse norms, the BF16 query ``q_t`` and the normalized key's high /
    low parts ``k_t`` / ``k_r`` (the ring's records), ``kk_mat`` / ``kq_mat`` on
    the raw BF16 key rows (exact operands) scaled by the inverse norms after (one
    product each instead of the normalized key's two parts), the checkpoint
    projections ``hw_q`` / ``hw_k`` and the history keys' ``scores_q`` /
    ``scores_k`` (the accumulators come zeroed)."""
    q_rnorm = torch.where(
        live, 1.0 / torch.sqrt(torch.sum(q_full * q_full, dim=1) + 1e-6), 0.0
    )
    k_rnorm = torch.where(
        live, 1.0 / torch.sqrt(torch.sum(k_full * k_full, dim=1) + 1e-6), 0.0
    )
    q_t = (q_full * (q_rnorm * scale)[:, None]).to(torch.bfloat16)
    k_prec = k_full * k_rnorm[:, None]
    k_t = k_prec.to(torch.bfloat16)
    k_r = (k_prec - k_t.to(torch.float32)).to(torch.bfloat16)
    k_raw = k_full.to(torch.bfloat16)
    kk_mat = hl.dot(k_raw, k_raw.T, acc=kk_mat) * (k_rnorm[:, None] * k_rnorm[None, :])
    kq_mat = hl.dot(k_raw, q_t.T, acc=kq_mat) * k_rnorm[:, None]
    hw_q = hl.dot(h0_all, q_t.T, acc=hw_q)
    hw_k = hl.dot(h0_all, k_raw.T, acc=hw_k) * k_rnorm[None, :]
    scores_q = hl.dot(k_hist_all, q_t.T, acc=scores_q)
    scores_k = hl.dot(k_hist_all, k_t.T, acc=scores_k)
    return k_t, k_r, kk_mat, kq_mat, hw_q, hw_k, scores_q, scores_k


def core_outputs(
    g_hist,
    g_prefix,
    hist_live,
    d_hist,
    hw_q,
    hw_k,
    scores_q,
    scores_k,
    lanes,
    live,
    beta_s,
    cum_g,
    exp_g,
    kk_mat,
    kq_mat,
    v_s,
):
    """The history replay (the committed d records decayed to the window start),
    ``T^T = ((I + A)^-1)^T`` for the strictly lower A (A^8 = 0) as (I + N)(I +
    N^2)(I + N^4) with N = -A^T (built directly: the key products are
    symmetric), ``d_spec = R T^T`` and the output ``o_tile`` [v_cols, lanes] (FP32);
    ``g_prefix``: ``g_hist``'s cumulative sum."""
    g_total = torch.sum(g_hist, dim=0)
    replay_decay = torch.where(hist_live, torch.exp(g_total - g_prefix), 0.0)
    d_scaled = (d_hist * replay_decay[None, :]).to(torch.bfloat16)
    total_decay = torch.exp(g_total)
    hw_q = total_decay * hw_q + hl.dot(d_scaled, scores_q.to(torch.bfloat16))
    hw_k = total_decay * hw_k + hl.dot(d_scaled, scores_k.to(torch.bfloat16))
    upper = (lanes[:, None] < lanes[None, :]) & live[:, None] & live[None, :]
    n1 = finite(
        torch.where(
            upper,
            -(beta_s[None, :] * torch.exp(cum_g[None, :] - cum_g[:, None]) * kk_mat),
            0.0,
        )
    )
    eye = (lanes[:, None] == lanes[None, :]).to(torch.float32)
    n2 = hl.dot(n1, n1)
    n4 = hl.dot(n2, n2)
    tt = hl.dot(hl.dot(eye + n1, eye + n2), eye + n4)
    r_mat = finite(beta_s[None, :] * (v_s - exp_g[None, :] * hw_k))
    d_spec = hl.dot(r_mat, tt)
    causal = (lanes[:, None] <= lanes[None, :]) & live[:, None] & live[None, :]
    f_mat = torch.where(
        causal, torch.exp(cum_g[None, :] - cum_g[:, None]) * kq_mat, 0.0
    )
    o_tile = exp_g[None, :] * hw_q + hl.dot(d_spec, f_mat)
    return d_spec, o_tile
