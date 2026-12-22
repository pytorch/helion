# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash GDP block for a TP4 speculative-verify step (1-8 requests' NEXTN windows of
4 rows: T = 4..32 tokens) as one persistent Gluon megakernel: from the block input (the
previous block's wide-residual read, RMSNormed, BF16) through the Gated Delta Product mixer,
the tensor-parallel all-reduce and the wide-residual write to the next block's input(s).

The model (``_setup`` has the PyTorch reference; SGLang #59465's decode path):

- ``in_proj`` (BF16, this rank's 10 of 40 heads: rows ``[z | V0..V2 | K0..K2 | Q | b | a]``,
  padded to a multiple of 32) -> BF16 ``projected`` rows;
- per request the depthwise causal conv (width 4, FP32 products and sum, SiLU, BF16) of the
  ``[V | K | Q]`` channels over its window, the conv state and the dedup verify window;
- per (request, head) the GDP core: the FP32 state ``S [64, 128]`` decayed per token by
  ``exp(-exp(A_log) softplus(min(a, a_upper) + dt_bias))``, then 3 Householder steps
  ``S += sigmoid(b_j) (v_j - S kq_j) kq_j^T`` (``kq_j`` l2-normalized), the output
  ``S l2norm(q) / sqrt(128)`` (BF16), the state after every token to the verify scratch,
  and the gated norm ``rmsnorm(out * silu(z)) * w`` (group 64, BF16);
- ``out_proj`` (BF16) -> this rank's partial (symmetric memory);
- the partials summed in rank order (FP32), the 3-stream wide-residual write
  ``Y_k = retention_k X_k + write_k U`` (FP32, in place), and the next block's ``R`` reads
  (1 or 2) ``RMSNorm(sum_k read_k Y_k) * w`` (BF16).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. in_proj: 128-row tiles x K chunks (FP32 partials);
  2. conv per (request, ``cblock(T)`` channels): values BF16, keys / queries
     l2-normalized FP32;
  3. core per (request, head, ``vrows`` state rows) (``vrows(T)``: more, smaller tasks
     while few requests leave SMs idle); 3b. the gated norm per (request, head);
  4. out_proj: 128-row tiles over the full K;
  5-6. the tail per (token, 512 columns) in two roots (a row-wide sum of squares apart).

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_gdp_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
import pathlib
import sys

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
import torch
import torch.distributed as dist

import helion
import helion.language as hl

IP_CHUNKS = int(
    os.environ.get("M5F_IP_CHUNKS", "2")
)  # in_proj's K chunks (FP32 partials)
COLS = 512  # the tail's columns a task
OP_ROWS = int(
    os.environ.get("M5F_OP_ROWS", "64")
)  # out_proj's rows a task (64: 88 tasks; B=8 -0.9 us)


def rows(tokens: int) -> int:
    """The MMA token rows: T rounded up to a power of two from 8; rows past T zero."""
    return max(8, 1 << (tokens - 1).bit_length())


def cblock(tokens: int) -> int:
    """The conv's channels a task (whole key heads: 128 a head): wider with more requests
    (fewer, longer tasks; B=4 -1.4 us at 256, B=8 -1.3 at 512; B=1 +0.9 at 256)."""
    env = int(os.environ.get("M5F_CBLOCK", "0"))
    if env:
        return env
    return 128 if tokens <= 8 else (256 if tokens <= 16 else 512)


def tail_rows(tokens: int) -> int:
    """The wide-residual tail's tokens a task (a power of two dividing 4): about 44-88
    tasks, each a chain of dependent loads (B=4 -2.9 / -2.8 us at 2 tokens on the GDP / MoE
    tails, B=8 -6.0 / -4.9 at 4)."""
    return int(os.environ.get("M5F_TAIL_ROWS", "0")) or (
        1 if tokens <= 8 else (2 if tokens <= 16 else 4)
    )


def vrows(tokens: int) -> int:
    """The core's state rows a task (of a head's 64): 2 T, i.e. 80 tasks at every T (10 heads x
    B requests x 64 / 2T); B=2 -2.5, B=4 -2.0, B=8 -1.6 us against 8/16/32 at T <= 8/16/32."""
    env = int(os.environ.get("M5F_VROWS", "0"))
    if env:
        return env
    return min(64, 2 * tokens)


def _log_alpha(a_sum, a_upper, dt_bias, a_exp):
    """log alpha = -exp(A_log) softplus(bf16(min(bf16(a), a_upper)) + dt_bias) (softplus
    threshold 20), from a's FP32 partial sum."""
    a = torch.minimum(a_sum.to(torch.bfloat16).to(torch.float32), a_upper)
    x = a.to(torch.bfloat16).to(torch.float32) + dt_bias
    sp = torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(torch.clamp(x, max=20.0))))
    return -a_exp * sp


def _core_task(
    proj_part,
    conv_out,
    kqn,
    scratch2,
    core_o,
    state,
    base,
    wrow,
    live,
    h,
    cv,
    ck,
    a_exp,
    dt_bias,
    a_upper,
    win,
    heads,
    chunks,
    a_off,
    b_off,
    key_dim,
    value_dim,
    bcast,
):
    """One core task's body (a traced helper: its Python loops unroll at trace time, so
    every load of the task issues first, ahead of the recurrence's dependent math). The
    key / query rows are this request's l2-normalized FP32 rows (``kqn``) read as
    [rows, 128] tiles whose rows repeat (the state slice's layout: the products and the
    rank-1 updates need no layout conversion) or, with ``bcast`` off (many rows: the
    repeated rows' registers), as [1, 128] rows (one conversion each); the values are
    [rows] vectors; the gates come from the in_proj partials (scalars)."""

    def krow(row, col):
        if bcast:
            return hl.load(kqn, [row + 0 * cv[:, None], col + ck[None, :]])
        return hl.load(kqn, [row, col + ck[None, :]])

    a_s, b_s, k_s, v_s, q_s = [], [], [], [], []
    for t in range(win):
        row = base + t
        a_s.append([hl.load(proj_part, [p, row, a_off + h]) for p in range(chunks)])
        b_s.append(
            [
                [
                    hl.load(proj_part, [p, row, b_off + j * heads + h])
                    for p in range(chunks)
                ]
                for j in range(3)
            ]
        )
        k_s.append([krow(row, j * key_dim + h * 128) for j in range(3)])
        v_s.append(
            [hl.load(conv_out, [row, j * value_dim + h * 64 + cv]) for j in range(3)]
        )
        q_s.append(krow(row, 3 * key_dim + h * 128))
    for t in range(win):
        row = base + t
        a_sum = a_s[t][0]
        for p in range(1, chunks):  # in chunk order
            a_sum = a_sum + a_s[t][p]
        state = state * torch.exp(_log_alpha(a_sum, a_upper, dt_bias, a_exp))
        for j in range(3):
            b_sum = b_s[t][j][0]
            for p in range(1, chunks):
                b_sum = b_sum + b_s[t][j][p]
            beta = 1.0 / (1.0 + torch.exp(-b_sum.to(torch.bfloat16).to(torch.float32)))
            u = torch.sum(state * k_s[t][j], dim=1)
            state = (
                state + (beta * (v_s[t][j].to(torch.float32) - u))[:, None] * k_s[t][j]
            )
        o = torch.sum(state * q_s[t], dim=1) * (1.0 / 128.0**0.5)
        srow = ((wrow * win + t) * heads + h) * 64 + cv
        hl.store(scratch2, [srow[:, None], ck[None, :]], state, extra_mask=live)
        hl.store(core_o, [row, h * 64 + cv], o.to(torch.bfloat16))


def _conv_task(
    cv_r,
    cv_c,
    cache_idx,
    win_idx,
    conv_w,
    conv_state,
    conv_win,
    proj_part,
    conv_out,
    kqn,
    win,
    chunks,
    cblock,
    value_dim,
    v_all,
):
    """A conv task (request ``cv_r``, channels ``cv_c``; a traced helper): SGLang's
    fused_gdp_decode_prep over the request's window; a key / query tile is one head's row: its
    l2 norm (Cake's use_qk_l2norm, eps 1e-6) here. (Helpers run on proxies: hl.load / hl.store,
    no subscripts.)"""
    cv_slot = hl.load(cache_idx, [cv_r.begin])
    cv_wrow = hl.load(win_idx, [cv_r.begin])
    cv_live = cv_slot >= 0
    cv_s = torch.where(cv_live, cv_slot, 0)
    cv_w = torch.where(cv_live, cv_wrow, 0)
    cv_isv = cv_c.index < v_all
    cv_w0 = hl.load(conv_w, [cv_c, 0]).to(torch.float32)
    cv_w1 = hl.load(conv_w, [cv_c, 1]).to(torch.float32)
    cv_w2 = hl.load(conv_w, [cv_c, 2]).to(torch.float32)
    cv_w3 = hl.load(conv_w, [cv_c, 3]).to(torch.float32)
    cv_s0 = hl.load(conv_state, [cv_s, cv_c, 0])
    cv_s1 = hl.load(conv_state, [cv_s, cv_c, 1])
    cv_s2 = hl.load(conv_state, [cv_s, cv_c, 2])
    hl.store(conv_win, [cv_w, cv_c, 0], cv_s1, extra_mask=cv_live)
    hl.store(conv_win, [cv_w, cv_c, 1], cv_s2, extra_mask=cv_live)
    for cv_t in range(win):
        cv_row = cv_r.begin * win + cv_t
        cv_x = hl.zeros([cv_c], dtype=torch.float32)
        for cv_p in range(chunks):  # in chunk order
            cv_x = cv_x + hl.load(proj_part, [cv_p, cv_row, cv_c.index + value_dim])
        cv_xb = cv_x.to(torch.bfloat16)
        cv_acc = cv_s0.to(torch.float32) * cv_w0
        cv_acc = cv_acc + cv_s1.to(torch.float32) * cv_w1
        cv_acc = cv_acc + cv_s2.to(torch.float32) * cv_w2
        cv_acc = cv_acc + cv_xb.to(torch.float32) * cv_w3
        cv_y = (cv_acc / (1.0 + torch.exp(-cv_acc))).to(torch.bfloat16)
        hl.store(conv_out, [cv_row, cv_c], cv_y, extra_mask=cv_isv)
        cv_yf = cv_y.to(torch.float32)
        cv_ss = hl.zeros([cv_c], dtype=torch.float32)
        for cv_hd in range(cblock // 128):  # each 128-channel head row's norm
            cv_in = (cv_c.index - cv_c.begin) // 128 == cv_hd
            cv_ss = cv_ss + torch.where(
                cv_in, torch.sum(torch.where(cv_in, cv_yf * cv_yf, 0.0)), 0.0
            )
        cv_n = cv_yf * torch.rsqrt(cv_ss + 1e-6)
        hl.store(
            kqn, [cv_row, cv_c.index - v_all], cv_n, extra_mask=cv_c.index >= v_all
        )
        cv_s0 = cv_s1
        cv_s1 = cv_s2
        cv_s2 = cv_xb
        hl.store(conv_win, [cv_w, cv_c, 2 + cv_t], cv_xb, extra_mask=cv_live)
    hl.store(conv_state, [cv_s, cv_c, 0], cv_s0, extra_mask=cv_live)
    hl.store(conv_state, [cv_s, cv_c, 1], cv_s1, extra_mask=cv_live)
    hl.store(conv_state, [cv_s, cv_c, 2], cv_s2, extra_mask=cv_live)


def _core_root_task(
    co_r,
    co_h,
    co_q,
    cache_idx,
    win_idx,
    ssm2,
    proj_part,
    conv_out,
    kqn,
    scratch2,
    core_o,
    a_log,
    dt_bias,
    a_upper,
    win,
    heads,
    chunks,
    a_off,
    b_off,
    key_dim,
    value_dim,
    vrows,
):
    """A core task (request ``co_r``, head ``co_h``, state rows slice ``co_q``; a traced helper):
    the state slice from the pool, then ``_core_task``."""
    co_slot = hl.load(cache_idx, [co_r.begin])
    co_wrow = hl.load(win_idx, [co_r.begin])
    co_live = co_slot >= 0
    co_s = torch.where(co_live, co_slot, 0)
    co_w = torch.where(co_live, co_wrow, 0)
    h = co_h.begin
    co_v = co_q.begin * vrows + hl.arange(vrows)
    co_k = hl.arange(128)
    co_state = hl.load(ssm2, [((co_s * heads + h) * 64 + co_v)[:, None], co_k[None, :]])
    _core_task(
        proj_part,
        conv_out,
        kqn,
        scratch2,
        core_o,
        co_state,
        co_r.begin * win,
        co_w,
        co_live,
        h,
        co_v,
        co_k,
        torch.exp(hl.load(a_log, [h])),
        hl.load(dt_bias, [h]),
        hl.load(a_upper, [h]),
        win,
        heads,
        chunks,
        a_off,
        b_off,
        key_dim,
        value_dim,
        vrows <= 8,
    )


def _gated_task(
    gn_r, gn_h, cache_idx, proj_part, core_o, norm_w, gated, win, chunks, eps
):
    """A gated-norm task (request ``gn_r``, head ``gn_h``; a traced helper): rmsnorm(out *
    silu(z)) * w (group 64, BF16); a padding request's rows zero."""
    gn_live = hl.load(cache_idx, [gn_r.begin]) >= 0
    gn_t = gn_r.begin * win + hl.arange(win)
    gn_c = gn_h.begin * 64 + hl.arange(64)
    gn_z = hl.zeros([win, 64], dtype=torch.float32)
    for gn_p in range(chunks):  # in chunk order
        gn_z = gn_z + hl.load(proj_part, [gn_p, gn_t[:, None], gn_c[None, :]])
    gn_z = gn_z.to(torch.bfloat16).to(torch.float32)
    gn_g = hl.load(core_o, [gn_t[:, None], gn_c[None, :]]).to(torch.float32) * (
        gn_z / (1.0 + torch.exp(-gn_z))
    )
    gn_rstd = torch.rsqrt(torch.sum(gn_g * gn_g, dim=1) / 64.0 + eps)
    gn_y = gn_g * gn_rstd[:, None] * hl.load(norm_w, [gn_c]).to(torch.float32)[None, :]
    hl.store(
        gated,
        [gn_t[:, None], gn_c[None, :]],
        torch.where(gn_live, gn_y, 0.0).to(torch.bfloat16),
    )


def _peer_sum(remote, t, c):
    """The ranks' BF16 partials of a (token tile, columns) tile summed in rank order (FP32; a
    traced helper)."""
    u = hl.zeros([t, c], dtype=torch.float32)
    for peer in remote:
        u = u + hl.load(peer, [t, c]).to(torch.float32)
    return u


def _wide_tail_a(u, t, cb, streams, conn, reads, rd, ss, n_reads, extra=None):
    """A (token tile, 512 columns) task of the wide residual (a traced helper): the
    all-reduced update ``u`` [rows, 512] (FP32 sum of the ranks' BF16 partials) as the
    all-reduce's BF16 rows (plus an ``extra`` update in FP32), the 3-stream write
    ``Y_k = retention_k X_k + write_k U`` in place, the next reads in BF16 (the norm's input
    dtype, as SGLang's read casts it) and their squares (column block ``cb.begin // 512``)."""
    u = u.to(torch.bfloat16).to(torch.float32)
    if extra is not None:
        u = u + extra
    y = []
    for k in range(3):
        yk = (
            hl.load(conn, [1, k]) * hl.load(streams, [t, k, cb])
            + hl.load(conn, [0, k]) * u
        )
        hl.store(streams, [t, k, cb], yk)
        y.append(yk)
    for r in range(n_reads):
        rd_v = (
            (
                hl.load(reads, [r, 0]) * y[0]
                + hl.load(reads, [r, 1]) * y[1]
                + hl.load(reads, [r, 2]) * y[2]
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        hl.store(rd, [r, t, cb], rd_v)
        hl.store(ss, [r, t, cb.begin // 512], torch.sum(rd_v * rd_v, dim=1))


def _wide_tail_b(t, cb, rd, ss, norm_next, out, n_reads, hidden, eps):
    """The next block's input norm(s) for a (token tile, 512 columns) task: each row's
    squares over its column blocks, the read's RMSNorm (BF16)."""
    for r in range(n_reads):
        rstd = torch.rsqrt(
            torch.sum(hl.load(ss, [r, t, slice(None)]), dim=1) / hidden + eps
        )
        w = hl.load(norm_next, [r, cb]).to(torch.float32)
        hl.store(
            out,
            [r, t, cb],
            (hl.load(rd, [r, t, cb]) * rstd[:, None] * w[None, :]).to(torch.bfloat16),
        )


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    # the GDP core's FP32 dots (its WY solve) in IEEE FP32, not TF32
    dot_precision="ieee",
    persistent_reserved_sms=_setup.reserved_sms("GDP"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_gdp_tp4(
    x,  # [M, 5632] bf16: the block input (M = rows(T); rows past T zero), pointer loads
    x_k,  # [M, 44, 128] bf16: the same rows by K step (a distinct view, ring)
    w_in,  # [NP, 44, 128] bf16: this rank's in_proj rows by K step
    conv_w,  # [CD, 4] bf16 (column 3 = the current token)
    a_log,  # [H] fp32
    dt_bias,  # [H] fp32
    a_upper,  # [H] fp32: a's clamp (the decay's lower bound)
    norm_w,  # [H * 64] bf16: the gated norm's weight
    w_out,  # [5632, VD / 128, 128] bf16: out_proj rows by K step
    conv_state,  # [slots, CD, 3] bf16, updated in place
    conv_win,  # [wslots, CD, W + 2] bf16: the dedup verify windows
    ssm,  # [slots, H, 64, 128] fp32 (read only)
    ssm_scratch,  # [wslots, W, H, 64, 128] fp32: the state after each window token
    cache_idx,  # [B] int32: the requests' pool slots (-1: padding request)
    win_idx,  # [B] int32: the requests' verify scratch rows
    streams,  # [T, 3, 5632] fp32: the wide residual, updated in place
    conn,  # [2, 3] fp32: this block's write weights, retentions
    reads,  # [R, 3] fp32: the next block's read weights
    norm_next,  # [R, 5632] bf16: the next block's input norm weights
    # scratch
    proj_part,  # [IP_CHUNKS, M, NP] fp32
    conv_out,  # [M, 3 VD] bf16: the conv's value channels
    kqn,  # [M, 4 KD] fp32: the conv's key / query channels, l2-normalized per head
    core_o,  # [M, VD] bf16: the core's output
    gated,  # [M, VD] bf16 (rows past T zero)
    gated_k,  # [M, VD / 128, 128] bf16: the same rows by K step (ring)
    symm,  # [M, 5632] bf16 symmetric: this rank's out_proj partial (rows past T zero)
    rd,  # [R, T, 5632] fp32: the reads
    ss,  # [R, T, 11] fp32: their squares per column block
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    group_name: hl.ProcessGroupName,
    win: hl.constexpr,
    vrows: hl.constexpr,
    cblock: hl.constexpr,
    eps: hl.constexpr,
    tail_rows: hl.constexpr,  # the wide-residual tail's tokens a task
    op_rows: hl.constexpr,  # out_proj's rows a task
) -> None:
    m_rows, hidden = x.shape
    tokens = streams.size(0)
    reqs = cache_idx.size(0)
    np_rows, k_steps, _ = w_in.shape
    conv_dim = conv_w.size(0)
    heads = a_log.size(0)
    value_dim = heads * 64
    key_dim = heads * 128
    v_all = 3 * value_dim
    b_off = value_dim + conv_dim
    a_off = b_off + 3 * heads
    chunks = proj_part.size(0)
    chunk_steps = k_steps // chunks
    out_steps = w_out.size(1)
    n_reads = reads.size(0)
    vslices = 64 // vrows
    scratch2 = ssm_scratch.view(-1, 128)  # rows (scratch row, token, head, v)
    ssm2 = ssm.view(-1, 128)  # rows (slot, head, v)
    remote = torch.ops.symm_mem.get_remote_tensors(symm, group_name)

    hl.pdl_wait()
    hl.prefetch_code()

    # 1. in_proj: FP32 partials of K chunks (BF16 MMAs)
    for ip_n, ip_c in hl.tile([np_rows, chunks], block_size=[128, 1]):
        ip_acc = hl.zeros([ip_n, m_rows], dtype=torch.float32)
        for ip_k in hl.tile(chunk_steps, block_size=1):
            ip_step = ip_c.begin * chunk_steps + ip_k.begin
            ip_acc = hl.dot(w_in[ip_n, ip_step, :], x_k[:, ip_step, :].T, acc=ip_acc)
        proj_part[ip_c.begin, :, ip_n] = ip_acc.T[None, :, :]

    # 2. conv per (request, 128 channels): SGLang's fused_gdp_decode_prep; a key / query
    # tile is one head's row: its l2 norm (Cake's use_qk_l2norm, eps 1e-6) here
    for cv_r, cv_c in hl.tile([reqs, conv_dim], block_size=[1, cblock]):
        _conv_task(
            cv_r,
            cv_c,
            cache_idx,
            win_idx,
            conv_w,
            conv_state,
            conv_win,
            proj_part,
            conv_out,
            kqn,
            win,
            chunks,
            cblock,
            value_dim,
            v_all,
        )

    # 3. the GDP core per (request, head, ``vrows`` rows of the state): the FP32 state slice
    # decayed per token, the 3 Householder steps a token, the output (BF16) and the state
    # after each token to the verify scratch, in Cake's sequential order
    for co_r, co_h, co_q in hl.tile([reqs, heads, vslices], block_size=[1, 1, 1]):
        _core_root_task(
            co_r,
            co_h,
            co_q,
            cache_idx,
            win_idx,
            ssm2,
            proj_part,
            conv_out,
            kqn,
            scratch2,
            core_o,
            a_log,
            dt_bias,
            a_upper,
            win,
            heads,
            chunks,
            a_off,
            b_off,
            key_dim,
            value_dim,
            vrows,
        )

    # 3b. the gated norm per (request, head): rmsnorm(out * silu(z)) * w (group 64, BF16);
    # a padding request's rows zero
    for gn_r, gn_h in hl.tile([reqs, heads], block_size=[1, 1]):
        _gated_task(
            gn_r, gn_h, cache_idx, proj_part, core_o, norm_w, gated, win, chunks, eps
        )

    # 4. out_proj: 128-row tiles over the full K -> this rank's partial (BF16)
    for op_n in hl.tile(hidden, block_size=op_rows):
        op_acc = hl.zeros([op_n, m_rows], dtype=torch.float32)
        for op_k in hl.tile(out_steps, block_size=1):
            op_acc = hl.dot(
                w_out[op_n, op_k.begin, :], gated_k[:, op_k.begin, :].T, acc=op_acc
            )
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm[:, op_n] = op_acc.T.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 5. the partials in rank order, the wide-residual write, the next reads + squares
    # (over every row of the partials: the in-band transport has each rank read all of
    # them; a row past T reads and drops them)
    for ta_t, ta_c in hl.tile([m_rows, hidden], block_size=[tail_rows, 512]):
        ta_u = _peer_sum(remote, ta_t, ta_c)
        if ta_t.begin < tokens:
            _wide_tail_a(ta_u, ta_t, ta_c, streams, conn, reads, rd, ss, n_reads)
    # the next block's input norm(s)
    for tb_t, tb_c in hl.tile([tokens, hidden], block_size=[tail_rows, 512]):
        _wide_tail_b(tb_t, tb_c, rd, ss, norm_next, out, n_reads, hidden, eps)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(["x_k", "w_in", "gated_k", "w_out"])


def warps(bound) -> int:
    """8 warps at 8 requests (the core's 32-row state slices: its recurrence's latency
    over twice the warps, -2.4 us at B=8); fewer requests keep 4."""
    return 8 if bound.fake_args[15].size(0) > 16 else 4  # streams: T rows


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    stages = int(os.environ.get("M5F_GDP_STAGES", "0")) or 5
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=int(os.environ.get("M5F_GDP_WARPS", "0")) or warps(bound),
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def scratch(
    device: torch.device,
    tokens: int,
    reads: int,
    proj_rows: int,
    conv_dim: int,
    value_dim: int,
    key_dim: int,
) -> dict[str, torch.Tensor]:
    f32, bf16 = torch.float32, torch.bfloat16
    M, H = rows(tokens), _setup.HIDDEN

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "proj_part": z(IP_CHUNKS, M, proj_rows),
        "conv_out": z(M, 3 * value_dim, dtype=bf16),
        "kqn": z(M, 4 * key_dim),
        "core_o": z(M, value_dim, dtype=bf16),
        "gated": z(M, value_dim, dtype=bf16),
        "rd": z(reads, tokens, H),
        "ss": z(reads, tokens, H // COLS),
        "out": z(reads, tokens, H, dtype=bf16),
    }


def weight_args(w: dict) -> dict:
    """The kernel's weight views of SGLang's tensors (read in place)."""
    NP, H = w["w_in"].shape
    VD = w["w_out"].size(1)
    return {
        "w_in": w["w_in"].view(NP, H // 128, 128),
        "conv_w": w["conv_w"],
        "a_log": w["a_log"],
        "dt_bias": w["dt_bias"],
        "a_upper": w["a_upper"],
        "norm_w": w["norm_w"],
        "w_out": w["w_out"].view(H, VD // 128, 128),
        "conn": w["conn"],
    }


def kernel_args(
    x,
    wv: dict,
    state: dict,
    cache_idx,
    win_idx,
    streams,
    reads,
    norm_next,
    symm,
    group_name,
    win=_setup.WINDOW,
    eps=_setup.NORM_EPS,
    out=None,
):
    """``m5f_gdp_tp4``'s arguments: the block input ``x`` [rows(T), 5632] (contiguous BF16,
    rows past T zero), the weight views, the GDP state (``conv_state``, ``conv_win``, ``ssm``,
    ``ssm_scratch``), the residual ``streams`` [T, 3, 5632] (sets T), the next reads; ``out``
    [R, T, 5632] BF16 (default: scratch) takes the next block's input(s)."""
    tokens = streams.size(0)
    m, hidden = x.shape
    assert m == rows(tokens), (m, tokens)
    NP = wv["w_in"].size(0)
    CD = wv["conv_w"].size(0)
    VD = wv["norm_w"].size(0)
    KD = 2 * VD
    sc = scratch(x.device, tokens, reads.size(0), NP, CD, VD, KD)
    return (
        x,
        x.view(m, hidden // 128, 128),
        wv["w_in"],
        wv["conv_w"],
        wv["a_log"],
        wv["dt_bias"],
        wv["a_upper"],
        wv["norm_w"],
        wv["w_out"],
        state["conv_state"],
        state["conv_win"],
        state["ssm"],
        state["ssm_scratch"],
        cache_idx,
        win_idx,
        streams,
        wv["conn"],
        reads,
        norm_next,
        sc["proj_part"],
        sc["conv_out"],
        sc["kqn"],
        sc["core_o"],
        sc["gated"],
        sc["gated"].view(m, VD // 128, 128),
        symm,
        sc["rd"],
        sc["ss"],
        sc["out"] if out is None else out,
        group_name,
        win,
        vrows(tokens),
        cblock(tokens),
        eps,
        tail_rows(tokens),
        OP_ROWS,
    )


def compile_kernel(args: tuple, kind: str = "GDP"):
    """Compiled for ``args`` with the width's reserved SMs of ``kind`` (GDP, or SGDP: a shortcut
    block's MK, beside SGLang's routed path)."""
    return _setup.compile_for_width(m5f_gdp_tp4, kind, mk_config, args, "streams")


# ---------------------------------------------------------------------------- check / timing

REQS = tuple(int(b) for b in os.environ.get("REQS", "1,2,4,8").split(","))
NREADS = int(os.environ.get("NREADS", "2"))
# One GPU at a TP4 rank's shapes (the all-reduce over the one rank).
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))


def _state(shape, B, device, seed):
    st = _setup.gdp_state(shape, slots=2 * B + 3, seed=seed, device=device)
    W = _setup.WINDOW
    st["conv_win"] = torch.zeros(
        B + 2, shape.conv_dim, W + 2, device=device, dtype=torch.bfloat16
    )
    st["ssm_scratch"] = torch.zeros(B + 2, W, shape.heads, 64, 128, device=device)
    return st


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.GdpShape(world=SIM_WORLD or world)
    wts = _setup.gdp_weights(shape, rank=rank, device=device)
    wv = weight_args(wts)
    ok = True
    W = _setup.WINDOW
    for B in REQS:
        T = B * W
        g = torch.Generator(device=device).manual_seed(11 + B)
        x = torch.randn(T, shape.hidden, generator=g, device=device).to(torch.bfloat16)
        xpad = torch.zeros(rows(T), shape.hidden, device=device, dtype=torch.bfloat16)
        xpad[:T] = x
        st = _state(shape, B, device, seed=B)
        # slots: request b at 2b + 1; the last request a padding one when B > 1
        cache_idx = torch.arange(B, device=device, dtype=torch.int32) * 2 + 1
        if B > 1:
            cache_idx[-1] = -1
        win_idx = torch.arange(B, device=device, dtype=torch.int32) + 1
        streams0 = torch.randn(T, 3, shape.hidden, generator=g, device=device) * 2.0
        streams = streams0.clone()
        reads = wts["reads"][:NREADS].contiguous()
        norm_next = wts["norm_next"][:NREADS].contiguous()
        symm = symmetric_buffer(
            (rows(T), shape.hidden), torch.bfloat16, group.group_name, device
        )
        args = kernel_args(
            xpad,
            wv,
            st,
            cache_idx,
            win_idx,
            streams,
            reads,
            norm_next,
            symm,
            group.group_name,
        )
        fn = compile_kernel(args)
        if os.environ.get("M5F_CODE"):
            bound = m5f_gdp_tp4.bind(args)
            pathlib.Path(f"{os.environ['M5F_CODE']}.B{B}.py").write_text(
                bound.to_triton_code(mk_config(bound))
            )
        conv0 = st["conv_state"].clone()
        fn(*args)
        torch.cuda.synchronize()
        sc = scratch(
            device,
            T,
            NREADS,
            shape.proj_rows,
            shape.conv_dim,
            shape.value_dim,
            shape.key_dim,
        )
        lines = []
        live = cache_idx >= 0
        slots = cache_idx.clamp(min=0).long()
        proj = _setup.in_proj(x, wts["w_in"])
        prep = _setup.gdp_prep(proj, conv0[slots], wts["conv_w"], wts["a_upper"], shape)
        core, states = _setup.gdp_core(
            prep, st["ssm"][slots], wts["a_log"], wts["dt_bias"]
        )
        gn = _setup.gated_norm(core, prep["z"], wts["norm_w"])
        lv = live.repeat_interleave(W)
        gn = torch.where(lv[:, None], gn, torch.zeros_like(gn))
        part = _setup.out_proj(gn, wts["w_out"])
        got_proj = sum(sc["proj_part"][c, :T] for c in range(IP_CHUNKS)).to(
            torch.bfloat16
        )
        ok &= report(
            lines,
            "in_proj",
            got_proj[:, : shape.proj_dim],
            proj[:, : shape.proj_dim],
            2e-2,
        )
        vdim3 = 3 * shape.value_dim
        convs = prep["conv"].view(B, W, -1)[live]
        got_conv = sc["conv_out"][:T].view(B, W, -1)[live]
        ok &= report(
            lines,
            "conv out (v)",
            got_conv.reshape(-1, vdim3),
            convs[..., :vdim3].reshape(-1, vdim3),
            2e-2,
        )
        kq = convs[..., vdim3:].float().reshape(-1, 4 * shape.heads, 128)
        kq = kq * torch.rsqrt((kq * kq).sum(-1, keepdim=True) + 1e-6)
        got_kq = sc["kqn"][:T].view(B, W, -1)[live].reshape(-1, 4 * shape.heads, 128)
        ok &= report(lines, "conv out (kq)", got_kq, kq, 2e-2)
        ok &= report(
            lines,
            "conv state",
            st["conv_state"][slots[live]],
            prep["conv_state"][live],
            2e-2,
        )
        ok &= report(
            lines,
            "conv window",
            st["conv_win"][win_idx[live].long()],
            prep["window"][live],
            2e-2,
        )
        ok &= report(
            lines,
            "ssm scratch",
            st["ssm_scratch"][win_idx[live].long()],
            states[live],
            2e-2,
        )
        core_l = core.reshape(B, W, -1)[live]
        ok &= report(
            lines, "core out", sc["core_o"][:T].view(B, W, -1)[live], core_l, 2e-2
        )
        ok &= report(lines, "gated norm", sc["gated"][:T], gn, 2e-2)
        ok &= report(lines, "partial", symm[:T], part, 2e-2)
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part.contiguous(), group=group)
        usum = sum(p.float() for p in parts).to(torch.bfloat16).float()
        ref_y, ref_out = _setup.wide_tail(usum, streams0, wts["conn"], reads, norm_next)
        ok &= report(lines, "streams out", streams, ref_y, 2e-2)
        ok &= report(lines, "next inputs", sc["out"], ref_out, 2e-2)
        if verbose:
            say(f"rank{rank} B={B} T={T}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_gdp_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.GdpShape(world=SIM_WORLD or world)
    layers = int(os.environ.get("LAYERS", "4"))
    sets = [
        _setup.gdp_weights(shape, rank=rank, seed=li, device=device)
        for li in range(layers)
    ]
    W = _setup.WINDOW
    results = {}
    for B in REQS:
        T = B * W
        x = torch.zeros(rows(T), shape.hidden, device=device, dtype=torch.bfloat16)
        x[:T] = torch.randn(T, shape.hidden, device=device).to(torch.bfloat16)
        cache_idx = torch.arange(B, device=device, dtype=torch.int32) * 2 + 1
        win_idx = torch.arange(B, device=device, dtype=torch.int32) + 1
        streams = torch.randn(T, 3, shape.hidden, device=device)
        symms = [
            symmetric_buffer(
                (rows(T), shape.hidden), torch.bfloat16, group.group_name, device
            )
            for _ in range(2)
        ]
        calls = []
        for li, wts in enumerate(sets):
            st = _state(shape, B, device, seed=li)
            args = kernel_args(
                x,
                weight_args(wts),
                st,
                cache_idx,
                win_idx,
                streams,
                wts["reads"][:NREADS].contiguous(),
                wts["norm_next"][:NREADS].contiguous(),
                symms[li % 2],
                group.group_name,
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose and rank == 0:
            say(
                f"m5f_gdp_tp4 B={B} T={T}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_gdp_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_gdp_tp4",
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        correctness_check(group)
        if not check_only:
            benchmark(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
