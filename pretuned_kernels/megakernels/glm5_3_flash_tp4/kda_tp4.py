# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 Flash KDA speculative verification as one Gluon megakernel: a KDA
layer's TP4 shard (16 heads of 128) for up to 8 requests of T <= 8 draft tokens
each, from the layer's mHC pre output to the FFN's input (the attention -> FFN
mHC boundary folded into its tail), writing the per-token recurrent states
(``intermediate_ssm``) and conv windows that SGLang's commit reads
(``_setup.kda_reference`` has the PyTorch reference). Under SGLang's ReplaySSM
spec-verify (``--enable-linear-replayssm-spec``) ``issm`` is instead the layer's
rings (raw v, pre-norm k, log decay, beta per window token, at each request's
state slot): the kernel writes the window's raw inputs there and no states, and
SGLang's commit replays the accepted tokens into the recurrent state. The rows
of several requests are ``_common.window_rows``': request b's token t at row
8 b + t, the lanes past its window dead (one request: its T rows).

Roots, in launch order (one persistent CTA per SM, TMA ring):
  1. f_a projection in 8 K splits of 512 (8 tasks); each task also computes its
     split of the beta projection by a register dot from a plain-load alias of
     the hidden states (off the ring); partials into ``pfa`` and ``pbeta``.
  2. g_a projection (the low-rank output gate's first factor), 8 K splits.
  3. q/k/v projection: [rows, 4096] x [6144, 4096]^T per head (its q, k, v
     rows) in 4 K splits of 1024 (12 tasks a head, 192 tasks, head-major), each
     split's partial into ``pq`` at the task's head. Every projection takes all
     rows in one task per weight tile: the weights stream once a step.
  3b. up to 4 requests, the decay (the F_B projection of f_a) and beta per
     (request, head), once for the head's recurrence tasks.
  4. recurrence per (request, head, 16 value rows a request) (128 tasks; 3
     requests: 64 rows, 96 tasks; past 4 requests the whole head, 128 rows, a
     task, which computes its decay and beta): the causal conv of q, k (all
     128 channels) and v (the task's rows), the q/k L2 norm and the delta rule
     over the request's T tokens in order; each token's conv window and
     recurrent state (a padding request's slot, -1: zero state, no writes)
     (ReplaySSM: the window's conv outputs v and k, decays and betas into the
     rings instead of the states; the decays and betas up to 4 requests from
     3b).
  5. gated RMSNorm per (request, head) (16 tasks a request) with the gate
     G_B(g_a) (past 4 requests after the head's delta rule, which the
     recurrence task leaves to it), the BF16 operand of
  6. the output projection [rows, 2048] x [4096, 2048]^T in 2 K splits (128
     tasks; past 4 requests one K split, 32 output rows a task), BF16 partials
     into this rank's symmetric buffer; then the
     boundary's comb (raw: the previous boundary's logits, their Sinkhorn here;
     the scratch ``_mhc.comb_scratch``);
  7-9. the mHC boundary (``_mhc``): the ranks' partials summed split-major in
     rank order (FP32, BF16), hc_post, the FFN's hc_pre and
     post_attention_layernorm -> the FFN input, R', the FFN's post / comb
     (chunk tasks of 8 token rows; past 4 requests 16, one wave at 64 lanes).

Split-K partials are summed by their readers in split order and the all-reduce
in rank order (no atomics): the kernel is deterministic run to run. Lanes past
the window (T < 8) are masked off every partial load and cache store; their
register lanes never mix into a window token's values (every cross-lane
reduction is over channels, the delta rule runs the T tokens only). The norm
writes them zero, so the output projection and the boundary give them zero
li and R' (finite post' / comb').

A task waits for a producer root at its first read of that root's output, in
source order: the recurrence reads f_a's partials (and computes the decay)
before the q/k/v projection's, and the norm reads the gate before the
recurrence output. A recurrence task waits for its head's 12 projection tasks
only (a readiness counter per head: ``pq`` keeps the head an axis of its own,
and a request's rows are a tile of 8 rows, not an index tensor), so the first
heads' recurrences run beside the projection's second wave.

``correctness_check()`` compares every rank with the torch reference (``_setup``) on
synthetic weights; ``main()`` runs it, then times the kernel with cold weights::

    GLMF_B=4 GLMF_T=6 NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_flash_tp4/kda_tp4.py [--check]
"""

from __future__ import annotations

import functools
from itertools import starmap
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import _mhc
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import lanes
from pretuned_kernels.megakernels.kda_mtp._common import conv_tap
from pretuned_kernels.megakernels.kda_mtp._common import conv_weights
from pretuned_kernels.megakernels.kda_mtp._common import conv_window
from pretuned_kernels.megakernels.kda_mtp._common import delta_step
from pretuned_kernels.megakernels.kda_mtp._common import silu_conv
import torch
import torch.distributed as dist

import helion
import helion.language as hl

LANES = 8  # window token lanes (T <= 8)
V_TILE = 16  # value rows per recurrence task
QKV_SPLITS = 4
GATE_SPLITS = 8


def _out_splits(tokens):
    """The output projection's K splits: 2, past 4 requests (32 rows) 1: each
    rank's partial goes to its peers once (the all-reduce's in-band bytes)."""
    return 2 if tokens <= 32 else 1


def _psum(p, live):
    """The q/k/v projection's output [8, C] from its K-split partials ``p``
    [splits, 8, C]: summed in order, rounded to bf16 (the projection's dtype);
    0 past the window."""
    p = torch.where(live[None, :, None], p, 0.0)
    return torch.sum(p, dim=0).to(torch.bfloat16).to(torch.float32)


def _token_operands(stg, sdec, sbeta, task, rh, d, t, vt):
    """Token ``t``'s recurrence operands for a task of ``vt`` value rows: q, k,
    decay [1, 128], v [vt, 1], beta (``kda_mtp``'s ``token_operands`` at any
    value tile; the decay and beta of the task's (request, head) ``rh``)."""
    zd = d[None, :] * 0
    j = hl.arange(vt)[:, None]
    zj = j * 0
    q = hl.load(stg, [task + zd, zd, zd + t, d[None, :]])
    k = hl.load(stg, [task + zd, zd + 1, zd + t, d[None, :]])
    e = hl.load(sdec, [rh + zd, zd + t, d[None, :]])
    v = hl.load(stg, [task + zj, zj + 2, zj + t, j])
    b = hl.load(sbeta, [rh, t])
    return q, k, e, v, b


def _chunked_operands(stg, sdec, sbeta, task, k3, t, v3):
    """Token ``t``'s recurrence operands (``t`` a device value) for a head's state
    held as [key chunk, value row, key in chunk] (``k3`` [C, 1, 128 / C] the
    keys, ``v3`` [1, 128, 1] the value rows): q, k, decay [C, 1, 128 / C], v
    [1, 128, 1], beta."""
    zk = k3 * 0
    zv = v3 * 0
    q = hl.load(stg, [task + zk, zk, zk + t, k3])
    k = hl.load(stg, [task + zk, zk + 1, zk + t, k3])
    e = hl.load(sdec, [task + zk, zk + t, k3])
    v = hl.load(stg, [task + zv, zv + 2, zv + t, v3])
    b = hl.load(sbeta, [task, t])
    return q, k, e, v, b


def _win3(iconv, row, okt, col, x0, x1, x2, cmask):
    """Token t's conv window (inputs at t-2, t-1, t) -> iconv[row, t], channels
    where ``cmask``, tokens where ``okt`` (in the window, a real request)."""
    tt = hl.arange(8)[:, None]
    zt = tt * 0
    m = okt & cmask[None, :]
    lane = torch.where(okt, tt, 0)
    hl.store(
        iconv, [row + zt, lane, zt, col[None, :]], x2.to(torch.bfloat16), extra_mask=m
    )
    hl.store(
        iconv,
        [row + zt, lane, zt + 1, col[None, :]],
        x1.to(torch.bfloat16),
        extra_mask=m,
    )
    hl.store(
        iconv,
        [row + zt, lane, zt + 2, col[None, :]],
        x0.to(torch.bfloat16),
        extra_mask=m,
    )


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glmf_kda_tp4(
    # T: the rows (several requests: ``_common.window_rows``); L: lanes(T)
    x4,  # [T, 4, 1024] bf16: the layer's mHC pre output (4 K splits)
    w_qkv,  # [48, 128, 4, 1024] bf16: fused_qkvbfg_a_proj rows q k v (head tiles of 128)
    x8,  # [T, 8, 512] bf16: the same hidden states (8 K splits)
    w_fa,  # [128, 8, 512] bf16: rows f_a
    w_ga,  # [128, 8, 512] bf16: rows g_a
    xp,  # [T, 8, 512] bf16: the hidden states, plain loads (off the ring)
    w_beta,  # [16, 8, 512] bf16: rows b
    f_b,  # [2048, 128] bf16: fused_fg_b[0]
    g_b,  # [2048, 128] bf16: fused_fg_b[1]
    conv_w,  # [3, 4, 2048] fp32: conv weights taps-major (prepared once)
    a_log,  # [16] fp32
    dt_bias,  # [2048] fp32
    conv_state,  # [P, 3, 6144] bf16 (read only)
    rec_state,  # [P, 16, 128, 128] fp32 (read only)
    state_idx,  # [B] int32: each request's mamba slot (-1: padding)
    # [R, T, 16, 128, 128] fp32: per-token recurrent states (written); ReplaySSM:
    # SGLang's rings (rawv [P, 16, L, 128] bf16, rawk [P, 16, L, 128] bf16, g [P, 16, L,
    # 128] fp32, beta [P, 16, L] fp32), written at each request's slot, tokens t < T
    issm,
    iconv,  # [R, T, 3, 6144] bf16: per-token conv windows (written)
    iconv_idx,  # [B] int32: each request's intermediate row
    norm_w,  # [128] fp32: the gated norm's weight
    w_out,  # [4096, 2, 1024] bf16: o_proj's K splits (past 4 requests [4096, 1, 2048])
    # scratch (fp32 but ob)
    pq,  # [3, 4, L, 16, 128] q/k/v projection's split-K partials (q/k/v, split, lane, head, row)
    pfa,  # [8, L, 128] f_a projection's split-K partials
    pga,  # [8, L, 128] g_a projection's split-K partials
    pbeta,  # [8, L, 16] beta projection's split-K partials
    stg,  # [128, 3, 8, 128] per recurrence task q, k (normalized), v
    sdec,  # [128, 8, 128] decay per (request, head) (a recurrence task's past 4)
    sbeta,  # [128, 8] beta per (request, head) (a recurrence task's past 4)
    opre,  # [L, 2048] recurrence output before the gated norm
    ob,  # [T, splits, 2048 / splits] bf16: the gated norm's output (o_proj's K splits)
    symmetric_partial,  # [splits, T, 4096] bf16 symmetric memory: this rank's o_proj K-split partials
    # the mHC boundary after the attention (``_mhc``): its residual streams and
    # mixes in, the FFN's hc fn / base / scale and norm, the FFN input and next
    # mixes out
    r,  # [T, 4, 4096] bf16
    post,  # [T, 4] fp32
    comb,  # [T, 4, 4] fp32
    fn_pad,  # [32, 4, 4096] bf16
    hc_scale,  # [3] fp32
    base_pre,  # [4] fp32
    base_post,  # [4] fp32
    base_comb,  # [4, 4] fp32
    ffn_norm_w,  # [4096] bf16: post_attention_layernorm
    mix_part,  # [S, 8, 32] fp32 scratch (the Sinkhorn's mixes)
    mix_t,  # [8, 32, S] fp32 scratch: the same, token-major (finalize's warp-local sums)
    gram_part,  # [8, 4, 4, S] fp32 scratch, token-major
    sq_part,  # [8, S] fp32 scratch, token-major
    li,  # [T, 4096] bf16 out: the FFN's input
    r_new,  # [T, 4, 4096] bf16 out
    post_out,  # [T, 4] fp32 out
    comb_out,  # [T, 4, 4] fp32 out (``comb_out_raw``: logits)
    comb_s,  # [T, 4, 4] fp32 scratch: the final comb (``comb_in_raw``: the head root's Sinkhorn)
    group_name: hl.ProcessGroupName,
    comb_in_raw: hl.constexpr,  # comb holds the previous boundary's logits: Sinkhorn them here
    comb_out_raw: hl.constexpr,  # comb_out gets this boundary's logits (the next MK takes them raw)
) -> None:
    hl.specialize(x4.size())
    hl.specialize(x4.stride())
    hl.specialize(w_qkv.size())
    hl.specialize(w_qkv.stride())
    hl.specialize(x8.size())
    hl.specialize(x8.stride())
    hl.specialize(w_fa.size())
    hl.specialize(w_fa.stride())
    hl.specialize(w_ga.size())
    hl.specialize(w_ga.stride())
    hl.specialize(xp.size())
    hl.specialize(xp.stride())
    hl.specialize(w_beta.size())
    hl.specialize(w_beta.stride())
    hl.specialize(f_b.size())
    hl.specialize(f_b.stride())
    hl.specialize(g_b.size())
    hl.specialize(g_b.stride())
    hl.specialize(conv_w.size())
    hl.specialize(conv_w.stride())
    hl.specialize(a_log.size())
    hl.specialize(a_log.stride())
    hl.specialize(dt_bias.size())
    hl.specialize(dt_bias.stride())
    hl.specialize(conv_state.size())
    hl.specialize(conv_state.stride())
    hl.specialize(rec_state.size())
    hl.specialize(rec_state.stride())
    hl.specialize(state_idx.size())
    hl.specialize(state_idx.stride())
    if not isinstance(issm, tuple):  # (ReplaySSM: the rings' shapes stay symbolic)
        hl.specialize(issm.size())
        hl.specialize(issm.stride())
    hl.specialize(iconv.size())
    hl.specialize(iconv.stride())
    hl.specialize(iconv_idx.size())
    hl.specialize(iconv_idx.stride())
    hl.specialize(norm_w.size())
    hl.specialize(norm_w.stride())
    hl.specialize(w_out.size())
    hl.specialize(w_out.stride())
    hl.specialize(pq.size())
    hl.specialize(pq.stride())
    hl.specialize(pfa.size())
    hl.specialize(pfa.stride())
    hl.specialize(pga.size())
    hl.specialize(pga.stride())
    hl.specialize(pbeta.size())
    hl.specialize(pbeta.stride())
    hl.specialize(stg.size())
    hl.specialize(stg.stride())
    hl.specialize(sdec.size())
    hl.specialize(sdec.stride())
    hl.specialize(sbeta.size())
    hl.specialize(sbeta.stride())
    hl.specialize(opre.size())
    hl.specialize(opre.stride())
    hl.specialize(ob.size())
    hl.specialize(ob.stride())
    hl.specialize(symmetric_partial.size())
    hl.specialize(symmetric_partial.stride())
    hl.specialize(r.size())
    hl.specialize(r.stride())
    hl.specialize(post.size())
    hl.specialize(post.stride())
    hl.specialize(comb.size())
    hl.specialize(comb.stride())
    hl.specialize(fn_pad.size())
    hl.specialize(fn_pad.stride())
    hl.specialize(hc_scale.size())
    hl.specialize(hc_scale.stride())
    hl.specialize(base_pre.size())
    hl.specialize(base_pre.stride())
    hl.specialize(base_post.size())
    hl.specialize(base_post.stride())
    hl.specialize(base_comb.size())
    hl.specialize(base_comb.stride())
    hl.specialize(ffn_norm_w.size())
    hl.specialize(ffn_norm_w.stride())
    hl.specialize(mix_part.size())
    hl.specialize(mix_part.stride())
    hl.specialize(mix_t.size())
    hl.specialize(mix_t.stride())
    hl.specialize(gram_part.size())
    hl.specialize(gram_part.stride())
    hl.specialize(sq_part.size())
    hl.specialize(sq_part.stride())
    hl.specialize(li.size())
    hl.specialize(li.stride())
    hl.specialize(r_new.size())
    hl.specialize(r_new.stride())
    hl.specialize(post_out.size())
    hl.specialize(post_out.stride())
    hl.specialize(comb_out.size())
    hl.specialize(comb_out.stride())
    hl.specialize(comb_s.size())
    hl.specialize(comb_s.stride())
    tokens = x4.size(0)  # the rows: ``_common.window_rows(requests, window)``
    heads = a_log.size(0)
    head = f_b.size(1)
    seg = heads * head
    hidden = w_out.size(0)
    qkv_k = w_qkv.size(3)
    gate_k = w_fa.size(2)
    qkv_splits = w_qkv.size(2)
    out_k = w_out.size(2)  # (host code: a size read in a device loop stays symbolic)
    out_splits = w_out.size(1)
    hs = heads // out_splits  # heads an output projection K split
    # Several requests: request b's window token t at row 8 b + t (lanes past the
    # window dead). The projections take every row in one task per weight tile
    # (token tile ``tn``: the weights stream once a step); the recurrence and the
    # gated norm run per request on its 8 lanes, a tile of the rows (a task reads
    # the partials of its head and request only).
    # (Arithmetic, not the _common helpers: pure host statements, gone from the
    # generated host code.)
    reqs = (tokens + 7) // 8  # requests_of
    win = tokens - 8 * (reqs - 1)  # window_of
    rl = max(8 * reqs, 32 * (reqs // 3), 64 * (reqs // 5))  # lanes (<= 8 requests)
    tn = max(16, rl)  # the projections' token tile
    # value rows a recurrence task (a power of two): 16 a request, 128 tasks (3
    # requests: 64, 96 tasks; past 4 requests the head, 128 tasks)
    vt = 2 * rl
    assert (
        w_qkv.size(0) == 3 * heads
        and w_qkv.size(1) == head
        and w_fa.size(1) == 8
        and pq.size(1) == qkv_splits
    )
    # up to 8 requests (64 rows), a slot and scratch row each
    assert (
        tokens <= 64
        and state_idx.size(0) == (tokens + 7) // 8
        and head == 128
        and heads * 8 == stg.size(0)
    )
    assert li.size() == (tokens, hidden) and symmetric_partial.size() == (
        out_splits,
        tokens,
        hidden,
    )
    assert mix_part.size(0) * 128 == hidden
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    scale = head**-0.5
    eps = 1e-5
    lower_bound = -5.0
    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )

    hl.pdl_wait()
    # The code toward L2 first: in a decoder layer the MoE's weight stream
    # evicted it.
    hl.prefetch_code()
    # 1. f_a (128 rows) and beta (16 rows), 8 K splits of 512 (8 tasks)
    for tile_s, tile_m, tile_n in hl.tile([8, 128, tokens], block_size=[1, 128, tn]):
        t8 = hl.arange(rl)
        j16 = hl.arange(16)
        kk = hl.arange(gate_k)
        hx = hl.load(
            xp,
            [
                torch.where(t8 < tokens, t8, 0)[:, None],
                tile_s.begin + t8[:, None] * 0,
                kk[None, :],
            ],
            extra_mask=(t8 < tokens)[:, None],
        )
        wb = hl.load(
            w_beta, [j16[:, None], tile_s.begin + j16[:, None] * 0, kk[None, :]]
        )
        # beta: this split's [8, 512] x [16, 512]^T in registers (off the ring)
        pb = hl.dot(hx, wb.T)  # [8, 16] fp32
        hl.store(pbeta, [tile_s.begin + t8[:, None] * 0, t8[:, None], j16[None, :]], pb)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(gate_k, block_size=64):
            acc = hl.dot(
                w_fa[tile_m, tile_s.begin, tile_k],
                x8[tile_n, tile_s.begin, tile_k].T,
                acc=acc,
            )
        pfa[tile_s.begin, tile_n, tile_m] = acc.T
    # 2. g_a (128 rows), 8 K splits of 512 (8 tasks)
    for tile_s, tile_m, tile_n in hl.tile([8, 128, tokens], block_size=[1, 128, tn]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(gate_k, block_size=64):
            acc = hl.dot(
                w_ga[tile_m, tile_s.begin, tile_k],
                x8[tile_n, tile_s.begin, tile_k].T,
                acc=acc,
            )
        pga[tile_s.begin, tile_n, tile_m] = acc.T
    # 3. q/k/v projection (6144 rows): per head, its q, k and v rows (128 each)
    # in K splits (4 of 1024: 12 tasks a head, 192 tasks), head-major so the
    # first heads finish in the first wave. The partials keep the head an axis
    # of its own (written at the task's head): a recurrence task waits for its
    # head's 12 tasks, not the whole projection.
    for tile_ks, tile_n, tile_h in hl.tile(
        [3 * qkv_splits, tokens, heads], block_size=[1, tn, 1]
    ):
        kind = tile_ks.begin // qkv_splits
        sp = tile_ks.begin % qkv_splits
        acc = hl.zeros([head, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(qkv_k, block_size=64):
            acc = hl.dot(
                w_qkv[kind * heads + tile_h.begin, :, sp, tile_k],
                x4[tile_n, sp, tile_k].T,
                acc=acc,
            )
        pq[kind, sp, tile_n, tile_h.begin, :] = acc.T

    # 3b. up to 4 requests, per (request, head): the decay exp(-5 sigmoid(
    # exp(A_log) (F_B(f_a) + dt))) and beta of the window's tokens, once for
    # the head's recurrence tasks (2-8 of them, each would redo the F_B dot and
    # reload F_B). It needs f_a only: after the q/k/v projection in source
    # order its tasks take workers that projection's second wave leaves free.
    # (Past 4 requests a recurrence task is a whole (request, head): one empty
    # task here, as a root can't be absent.)
    for dch in hl.tile(
        [heads] if reqs == 1 else ([tokens, heads] if reqs <= 4 else [1]),
        block_size=[1] if reqs == 1 else ([8, 1] if reqs <= 4 else [1]),
    ):
        if reqs <= 4:
            h = dch[-1].begin
            tt = hl.arange(8)
            d = hl.arange(128)
            zt = tt[:, None] * 0
            live = tt < win
            s8 = hl.arange(8)[:, None, None]
            if reqs == 1:
                lanes_r = tt
                rh = h + zt
            else:
                tile_r = dch[0]  # the request: its 8 lanes
                lanes_r = tile_r.index
                rh = tile_r.id * heads + h + zt
            fa = torch.sum(
                hl.load(
                    pfa,
                    [s8, lanes_r[None, :, None], d[None, None, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )
            braw = torch.sum(
                hl.load(
                    pbeta,
                    [s8, lanes_r[None, :, None], h + zt[None, :, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )  # [8, 1]
            fb = hl.load(f_b, [h * 128 + d[:, None], d[None, :]])  # [d, j]
            dtb = hl.load(dt_bias, [h * 128 + zt + d[None, :]])
            al = hl.load(a_log, [h])
            beta = torch.sigmoid(braw.to(torch.bfloat16).to(torch.float32))
            gate = hl.dot(fa.to(torch.bfloat16), fb.T)  # [8, 128] fp32
            graw = gate.to(torch.bfloat16).to(torch.float32) + dtb
            logd = lower_bound * torch.sigmoid(torch.exp(al) * graw)
            hl.store(sdec, [rh, tt[:, None], d[None, :]], torch.exp(logd))
            hl.store(sbeta, [rh, tt[:, None]], beta)
            if isinstance(issm, tuple):
                # ReplaySSM: the window's log decays and betas into the rings at
                # the request's state slot (a padding request: none)
                _ring_v, _ring_k, ring_g, ring_beta = issm
                if reqs == 1:
                    slot = hl.load(state_idx, [0])
                else:
                    slot = hl.load(state_idx, [tile_r.id])
                ok = slot >= 0
                sl = torch.where(ok, slot, 0)
                okt = ((zt + ok) != 0) & live[:, None]
                hl.store(
                    ring_g,
                    [sl + zt, h + zt, tt[:, None], d[None, :]],
                    logd,
                    extra_mask=okt,
                )
                hl.store(
                    ring_beta, [sl + zt, h + zt, tt[:, None]], beta, extra_mask=okt
                )

    # 4. per (request, head, value rows: 16 a request, a power of two): (past 4
    # requests the F_B decay and beta,) the conv (q, k all channels; v this
    # task's rows), q/k L2 norm, then the delta rule over the window's tokens
    # in order. The operands
    # go through task-private scratch (the compiler places the CTA barriers
    # between) so the chain runs in the state's layout: key vectors [1, 128],
    # value columns [vt, 1]. Several requests: the request is a tile of 8 rows
    # (its lanes), so a task still waits for its head's projection tasks only.
    for rec in hl.tile(
        [heads, head] if reqs == 1 else [tokens, heads, head],
        block_size=[1, 16] if reqs == 1 else [8, 1, vt],
    ):
        tile_h, tile_v = rec[-2], rec[-1]
        h = tile_h.begin
        v0 = tile_v.begin
        tt = hl.arange(8)
        d = hl.arange(128)
        vr = v0 + hl.arange(vt)
        zt = tt[:, None] * 0
        z2 = vr[:, None] * 0
        live = tt < win
        if reqs == 1:
            slot = hl.load(state_idx, [0])
            row = hl.load(iconv_idx, [0])
        else:
            tile_r = rec[0]  # the request: its 8 lanes
            slot = hl.load(state_idx, [tile_r.id])
            row = hl.load(iconv_idx, [tile_r.id])
        ok = slot >= 0
        sl = torch.where(ok, slot, 0)
        # int64 through the loaded slot: the scratch addresses need no widening
        if reqs == 1:
            task = h * 8 + tile_v.id + slot * 0
            rh = h + slot * 0
        else:
            task = (tile_r.id * heads + h) * (head // vt) + tile_v.id + slot * 0
            rh = tile_r.id * heads + h + slot * 0
        mine = (d >= v0) & (d < v0 + vt)
        okt = ((zt + ok) != 0) & live[:, None]
        # every global load first: past 4 requests the f_a and beta sums are
        # this task's first reads of a projection (it waits for f_a there), up
        # to 4 the first token's decay (its head's decay root task); q/k/v at
        # _psum
        if reqs > 4:
            s8 = hl.arange(8)[:, None, None]
            fa = torch.sum(
                hl.load(
                    pfa,
                    [s8, tile_r.index[None, :, None], d[None, None, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )
            braw = torch.sum(
                hl.load(
                    pbeta,
                    [s8, tile_r.index[None, :, None], h + zt[None, :, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )
            fb = hl.load(f_b, [h * 128 + d[:, None], d[None, :]])  # [d, j]
            dtb = hl.load(dt_bias, [h * 128 + zt + d[None, :]])
            al = hl.load(a_log, [h])
        wq0, wq1, wq2, wq3 = conv_weights(conv_w, 0, h * 128 + d)
        wk0, wk1, wk2, wk3 = conv_weights(conv_w, 1, h * 128 + d)
        wv0, wv1, wv2, wv3 = conv_weights(conv_w, 2, h * 128 + vr)
        st = hl.load(
            rec_state,
            [sl + z2, h + z2, vr[:, None], d[None, :]],
            extra_mask=(z2 + ok) != 0,
        )  # [vt v, 128 k]
        if reqs > 4:
            beta = torch.sigmoid(braw.to(torch.bfloat16).to(torch.float32))
            gate = hl.dot(fa.to(torch.bfloat16), fb.T)  # [8, 128] fp32
            graw = gate.to(torch.bfloat16).to(torch.float32) + dtb
            logd = lower_bound * torch.sigmoid(torch.exp(al) * graw)  # [8, 128]
            hl.store(sdec, [task + zt, tt[:, None], d[None, :]], torch.exp(logd))
            hl.store(sbeta, [task + zt, tt[:, None]], beta)
        cq = h * 128 + d
        ck = seg + cq
        cv = 2 * seg + h * 128 + vr
        # the committed windows (inputs only), then the projection outputs once;
        # the shifted taps read them back from this task's stg slots, which the
        # normalized q, k, v overwrite below
        hq1 = conv_window(conv_state, sl, ok, cq, 1)
        hq2 = conv_window(conv_state, sl, ok, cq, 2)
        hq3 = conv_window(conv_state, sl, ok, cq, 3)
        hk1 = conv_window(conv_state, sl, ok, ck, 1)
        hk2 = conv_window(conv_state, sl, ok, ck, 2)
        hk3 = conv_window(conv_state, sl, ok, ck, 3)
        hv1 = conv_window(conv_state, sl, ok, cv, 1)
        hv2 = conv_window(conv_state, sl, ok, cv, 2)
        hv3 = conv_window(conv_state, sl, ok, cv, 3)
        if reqs == 1:
            q_0 = _psum(pq[0, :, :, h, :], live)
            k_0 = _psum(pq[1, :, :, h, :], live)
            v_0 = _psum(pq[2, :, :, h, tile_v], live)
        else:
            q_0 = _psum(pq[0, :, tile_r, h, :], live)
            k_0 = _psum(pq[1, :, tile_r, h, :], live)
            v_0 = _psum(pq[2, :, tile_r, h, tile_v], live)
        hl.store(stg, [task + zt, zt, tt[:, None], d[None, :]], q_0)
        hl.store(stg, [task + zt, zt + 1, tt[:, None], d[None, :]], k_0)
        hl.store(stg, [task + zt, zt + 2, tt[:, None], (vr - v0)[None, :]], v_0)
        q_1 = conv_tap(stg, task, 0, d, hq1, 1)
        q_2 = conv_tap(stg, task, 0, d, hq2, 2)
        q_3 = conv_tap(stg, task, 0, d, hq3, 3)
        k_1 = conv_tap(stg, task, 1, d, hk1, 1)
        k_2 = conv_tap(stg, task, 1, d, hk2, 2)
        k_3 = conv_tap(stg, task, 1, d, hk3, 3)
        v_1 = conv_tap(stg, task, 2, vr - v0, hv1, 1)
        v_2 = conv_tap(stg, task, 2, vr - v0, hv2, 2)
        v_3 = conv_tap(stg, task, 2, vr - v0, hv3, 3)
        _win3(iconv, row, okt, cq, q_0, q_1, q_2, mine)
        _win3(iconv, row, okt, ck, k_0, k_1, k_2, mine)
        _win3(iconv, row, okt, cv, v_0, v_1, v_2, vr >= 0)
        yq = silu_conv(q_3, q_2, q_1, q_0, wq0, wq1, wq2, wq3)
        yk = silu_conv(k_3, k_2, k_1, k_0, wk0, wk1, wk2, wk3)
        yv = silu_conv(v_3, v_2, v_1, v_0, wv0, wv1, wv2, wv3)  # [8, vt]
        if isinstance(issm, tuple):
            # ReplaySSM: the window's conv outputs into the rings at the slot, in
            # BF16: v (this task's rows) and pre-norm k (its share of the
            # channels); past 4 requests the log decays and betas too
            ring_v, ring_k, ring_g, ring_beta = issm
            hl.store(
                ring_k,
                [sl + zt, h + zt, tt[:, None], d[None, :]],
                yk.to(torch.bfloat16),
                extra_mask=okt & mine[None, :],
            )
            hl.store(
                ring_v,
                [sl + zt, h + zt, tt[:, None], vr[None, :]],
                yv.to(torch.bfloat16),
                extra_mask=okt,
            )
            if reqs > 4:
                hl.store(
                    ring_g,
                    [sl + zt, h + zt, tt[:, None], d[None, :]],
                    logd,
                    extra_mask=okt,
                )
                hl.store(
                    ring_beta, [sl + zt, h + zt, tt[:, None]], beta, extra_mask=okt
                )
        hl.store(
            stg,
            [task + zt, zt, tt[:, None], d[None, :]],
            yq * (torch.rsqrt(torch.sum(yq * yq, dim=1) + 1e-6) * scale)[:, None],
        )
        hl.store(
            stg,
            [task + zt, zt + 1, tt[:, None], d[None, :]],
            yk * torch.rsqrt(torch.sum(yk * yk, dim=1) + 1e-6)[:, None],
        )
        hl.store(stg, [task + zt, zt + 2, tt[:, None], (vr - v0)[None, :]], yv)
        okv = (z2 + ok) != 0
        # (past 4 requests the norm root runs the delta rule: this task's
        # operands stay in its stg / sdec / sbeta slot)
        if reqs <= 4:
            for t in hl.static_range(win):
                q_t, k_t, e_t, v_t, b_t = _token_operands(
                    stg, sdec, sbeta, task, rh, d, t, vt
                )
                st, o_t = delta_step(st, q_t, k_t, e_t, v_t, b_t)
                if not isinstance(issm, tuple):  # (ReplaySSM: no states)
                    hl.store(
                        issm,
                        [row + z2, t + z2, h + z2, vr[:, None], d[None, :]],
                        st,
                        extra_mask=okv,
                    )
                if reqs == 1:
                    hl.store(opre, [t + z2, h * 128 + vr[:, None]], o_t)
                else:
                    hl.store(opre, [tile_r.begin + t + z2, h * 128 + vr[:, None]], o_t)
    # 5. per (request, head): gated RMSNorm (gate = sigmoid(G_B(g_a))) -> bf16
    # operand of the output projection
    for nrm in hl.tile(
        [heads] if reqs == 1 else [tokens, heads],
        block_size=[1] if reqs == 1 else [8, 1],
    ):
        tile_h = nrm[-1]
        h = tile_h.begin
        tt = hl.arange(8)
        d = hl.arange(128)
        live = tt < win
        if reqs == 1:
            lane = torch.where(live, tt, 0)
            slot = hl.load(state_idx, [0])
        else:
            tile_r = nrm[0]  # the request: its 8 lanes
            slot = hl.load(state_idx, [tile_r.id])
        s8 = hl.arange(8)[:, None, None]
        # the gate first: its projection finishes long before the recurrence
        if reqs == 1:
            ga = torch.sum(
                hl.load(
                    pga,
                    [s8, tt[None, :, None], d[None, None, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )
        else:
            ga = torch.sum(
                hl.load(
                    pga,
                    [s8, tile_r.index[None, :, None], d[None, None, :]],
                    extra_mask=live[None, :, None],
                ),
                dim=0,
            )
        gb = hl.load(g_b, [h * 128 + d[:, None], d[None, :]])  # [d, j]
        nw = hl.load(norm_w, [tt[:, None] * 0 + d[None, :]])  # [8, 128]
        g = torch.sigmoid(
            hl.dot(ga.to(torch.bfloat16), gb.T).to(torch.bfloat16).to(torch.float32)
        )
        if reqs > 4:
            # Past 4 requests this task runs the (request, head)'s delta rule
            # first, all 128 value rows (the recurrence task left the operands
            # in its slot): the recurrence tasks stay short, and every task of
            # this root starts the rule at once after them, so its token loop is
            # rolled (one step's code, fetched cold once instead of a window's
            # by every SM together: 13 vs 6 us a 6-step rule at 8 requests)
            row = hl.load(iconv_idx, [tile_r.id])
            ok = slot >= 0
            sl = torch.where(ok, slot, 0)
            task = tile_r.id * heads + h + slot * 0
            # The state as [4 key chunks, 128 value rows, 32 keys]: its
            # coalesced layout (32 contiguous keys: 4 a thread on 8 lanes, then
            # the value rows on lanes and warps) keeps a row's chunks in its
            # thread, so a key sum is in-thread adds and 3 shuffles a row: 24
            # shuffles a token per thread, 160 as [128, 128] (32 lanes a row).
            vs = hl.arange(128)
            v3 = vs[None, :, None]
            k3 = hl.arange(4)[:, None, None] * 32 + hl.arange(32)[None, None, :]
            z3 = v3 * 0
            okv = (z3 + ok) != 0
            st = hl.load(rec_state, [sl + z3, h + z3, v3, k3], extra_mask=okv)
            for tok in hl.tile(win, block_size=1):
                q_t, k_t, e_t, v_t, b_t = _chunked_operands(
                    stg, sdec, sbeta, task, k3, tok.begin, v3
                )
                st = st * e_t
                kv = torch.sum(torch.sum(st * k_t, dim=0), dim=1)  # chunks first
                st = st + (b_t * (v_t - kv[None, :, None])) * k_t
                o_t = torch.sum(torch.sum(st * q_t, dim=0), dim=1)
                if not isinstance(issm, tuple):  # (ReplaySSM: no states)
                    hl.store(
                        issm,
                        [row + z3, tok.begin + z3, h + z3, v3, k3],
                        st,
                        extra_mask=okv,
                    )
                hl.store(opre, [tile_r.begin + tok.begin, h * 128 + vs], o_t)
        # SGLang's verify rounds the recurrence output to BF16 before the norm
        if reqs == 1:
            o = (
                hl.load(opre, [lane[:, None], h * 128 + d[None, :]])
                .to(torch.bfloat16)
                .to(torch.float32)
            )
        else:
            o = (
                hl.load(
                    opre,
                    [tile_r.index[:, None], h * 128 + d[None, :]],
                    extra_mask=live[:, None],
                )
                .to(torch.bfloat16)
                .to(torch.float32)
            )
        rinv = torch.rsqrt(torch.sum(o * o, dim=1) * (1.0 / 128) + eps)
        on = o * rinv[:, None] * nw * g
        if reqs == 1:
            hl.store(
                ob,
                [lane[:, None], tt[:, None] * 0 + h // hs, (h % hs) * 128 + d[None, :]],
                torch.where((tt[:, None] * 0 + slot) >= 0, on, 0.0).to(torch.bfloat16),
                extra_mask=live[:, None],
            )
        else:
            # every lane of the request: the dead ones (and a padding request's)
            # zero, the output projection's columns
            hl.store(
                ob,
                [
                    tile_r.index[:, None],
                    tt[:, None] * 0 + h // hs,
                    (h % hs) * 128 + d[None, :],
                ],
                torch.where(
                    ((tt[:, None] * 0 + slot) >= 0) & live[:, None], on, 0.0
                ).to(torch.bfloat16),
                extra_mask=(tile_r.index < tokens)[:, None],
            )
    # 6. output projection in 2 K splits (128 tasks of 128 KB: the ring holds
    # most of a task's weights before its input is ready), BF16 into this rank's
    # symmetric partial (stock's AR dtype: the all-reduce's in-band bytes, not
    # its sum, set its latency). Past 4 requests one K split (the in-band bytes
    # halved: 2 splits at 64 rows end the projection ~8 us later), the token
    # lanes the MMA's M (64) and 32 output rows a task, 128 tasks
    for tile_m, tile_n, tile_s in hl.tile(
        [hidden, tokens, out_splits], block_size=[64 if reqs <= 4 else 32, tn, 1]
    ):
        if reqs <= 4:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(out_k, block_size=128):
                acc = hl.dot(
                    w_out[tile_m, tile_s.begin, tile_k],
                    ob[tile_n, tile_s.begin, tile_k].T,
                    acc=acc,
                )
            symmetric_partial[tile_s.begin, tile_n, tile_m] = acc.T.to(torch.bfloat16)
        else:
            acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
            for tile_k in hl.tile(out_k, block_size=128):
                acc = hl.dot(
                    ob[tile_n, tile_s.begin, tile_k],
                    w_out[tile_m, tile_s.begin, tile_k].T,
                    acc=acc,
                )
            symmetric_partial[tile_s.begin, tile_n, tile_m] = acc.to(torch.bfloat16)

    # 6b. the boundary's comb (raw: the previous boundary's logits, their
    # Sinkhorn here, before the chunk root reads it; final: copied). Last of the
    # body's roots: its tasks take workers the others leave idle (as the first
    # root they shift the static placement of every later root: +4 us); past 4
    # requests one a request (8 rows), few enough to fit beside the output
    # projection's 128 tasks
    for cs_t in hl.tile(tokens, block_size=2 if reqs <= 4 else 8):
        cs_c = comb[cs_t, :, :]
        if comb_in_raw:
            cs_c = _mhc.sinkhorn_init(cs_c)
            for _cs_it in hl.tile(19, block_size=1):  # ITERS - 1
                cs_c = _mhc.sinkhorn_step(cs_c)
        comb_s[cs_t, :, :] = cs_c
    hl.pdl_launch_dependents()
    # 7-9. the mHC boundary (``_mhc``): the all-reduce of the ranks' o_proj
    # partials, hc_post, the FFN's hc_pre -> the FFN input, R', the FFN's post /
    # comb
    for tt, tc in hl.tile([tokens, hidden], block_size=[8 if reqs <= 4 else 16, 128]):
        _mhc.chunk(
            remote_partials,
            tt,
            tc,
            r,
            post,
            comb_s,
            fn_pad,
            r_new,
            mix_part,
            gram_part,
            sq_part,
            ksplit=out_splits,
            mix_t=mix_t,
        )
    for tb, tn in hl.tile([tokens, hidden], block_size=[8, 512]):
        _mhc.finalize(
            tb,
            tn,
            hidden,
            r_new,
            ffn_norm_w,
            mix_part,
            gram_part,
            sq_part,
            hc_scale,
            base_pre,
            li,
            mix_t=mix_t,
        )
    for ts in hl.tile(tokens, block_size=2):
        c = _mhc.comb_logits(
            ts,
            hidden,
            mix_part,
            sq_part,
            hc_scale,
            base_post,
            base_comb,
            post_out,
        )
        if not comb_out_raw:
            c = _mhc.sinkhorn_init(c)
            # ITERS - 1 (a literal: a module int reaches the kernel as a runtime scalar)
            for _it in hl.tile(19, block_size=1):
                c = _mhc.sinkhorn_step(c)
        comb_out[ts, :, :] = c


RING_LOADS = frozenset(["w_qkv", "x4", "w_fa", "w_ga", "x8", "w_out", "ob"])


def mk_config(bound) -> helion.Config:
    """The loads of ``RING_LOADS`` through the TMA ring (8 deep; 6 at 32 and 64
    token lanes: the shared memory), every other access by pointer; one persistent CTA
    per SM claiming the tasks root by root; every projection's K loop
    warp-specialized (``k_loops``: each projection is a 3-D root, the output
    projection with a unit split dimension); several requests' all-reduce in
    band as Lamport words."""
    # (Imported here, below the kernel: its source lines stay put.)
    from pretuned_kernels.megakernels._ring_config import lamport_transports

    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="k_loops")
    rows = bound.fake_args[0].size(0)
    several = {}
    if rows > 8:
        # several requests: the all-reduce in band as Lamport words (half the
        # epoch-tagged words' bytes: at 4 requests the tagged push costs 6.5 us)
        several["cross_loop_transport"] = lamport_transports(bound)
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=8 if lanes(rows) <= 16 else 6,
        num_warps=8,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        **several,
    )


@functools.cache
def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch buffers on ``device`` for ``tokens`` rows
    (``_common.window_rows``), one set for every call of a width."""
    f32 = torch.float32
    S, D, H = _setup.SEGMENT, _setup.KDA_HEAD_DIM, _setup.KDA_HEADS
    rows = lanes(tokens)  # the projections' row lanes (one request: LANES)
    tasks = H * D // V_TILE  # recurrence tasks (at most: V_TILE value rows a request)

    def z(*shape: int, dtype=f32):
        return torch.zeros(*shape, device=device, dtype=dtype)

    return {
        "pq": z(3, QKV_SPLITS, rows, H, D),
        "pfa": z(GATE_SPLITS, rows, D),
        "pga": z(GATE_SPLITS, rows, D),
        "pbeta": z(GATE_SPLITS, rows, H),
        "stg": z(tasks, 3, LANES, D),
        "sdec": z(tasks, LANES, D),
        "sbeta": z(tasks, LANES),
        "opre": z(rows, S),
        "ob": z(
            tokens, _out_splits(tokens), S // _out_splits(tokens), dtype=torch.bfloat16
        ),
        "comb_s": _mhc.comb_scratch(device, tokens),
    }


def prepared_weights(
    fused_weight, fg_b, conv_weight, norm_weight, output_weight
) -> dict:
    """The layer's per-rank weights as the kernel reads them: views of SGLang's
    fused a-proj rows (no copies), F_B / G_B, the conv weights taps-major and
    the norm weight in FP32 (prepared once per layer)."""
    S, D, H = _setup.SEGMENT, _setup.KDA_HEAD_DIM, _setup.KDA_HEADS
    hidden = fused_weight.size(1)
    w = fused_weight
    fa, ga, b = _setup.FA_ROW, _setup.GA_ROW, _setup.B_ROW
    return {
        "w_qkv": w[: 3 * S].view(3 * H, D, QKV_SPLITS, hidden // QKV_SPLITS),
        "w_fa": w[fa : fa + D].view(D, GATE_SPLITS, hidden // GATE_SPLITS),
        "w_ga": w[ga : ga + D].view(D, GATE_SPLITS, hidden // GATE_SPLITS),
        "w_beta": w[b : b + H].view(H, GATE_SPLITS, hidden // GATE_SPLITS),
        "f_b": fg_b[0],
        "g_b": fg_b[1],
        # taps-major rows; SGLang's weight is channel-major [3S, 4]
        "conv_w": conv_weight.view(3, S, 4).transpose(1, 2).contiguous(),
        "norm_w": norm_weight.float().contiguous(),
        "w_out": output_weight.view(output_weight.size(0), 2, S // 2),
    }


def kernel_args(
    hidden_states,
    pw,
    a_log,
    dt_bias,
    conv_state,
    rec_state,
    state_idx,
    issm,
    iconv,
    iconv_idx,
    symmetric_partial,
    mhc,
    out,
    group_name,
    comb_in_raw=False,
    comb_out_raw=False,
) -> tuple:
    """``glmf_kda_tp4``'s arguments: K-split views of the hidden states, the
    prepared weights ``pw``, the state, the module's scratch, the mHC boundary's
    ``mhc`` (``_mhc.boundary_operands``: the FFN side's) and ``out`` = (li,
    r_new, post_out, comb_out). ``comb_in_raw``: mhc's comb holds the previous
    boundary's logits (``_mhc.comb_logits``), else the final comb; ``comb_out_raw``:
    comb_out gets this boundary's logits, else the final comb (each mode pair
    compiles a kernel of its own)."""
    tokens, hidden = hidden_states.shape
    sc = scratch(hidden_states.device, tokens)
    x4 = hidden_states.view(tokens, QKV_SPLITS, hidden // QKV_SPLITS)
    x8 = hidden_states.view(tokens, GATE_SPLITS, hidden // GATE_SPLITS)
    # a distinct view object for the plain loads: the memory ops of one tensor
    # object share its name, which would take x8's dots off the ring
    xp = hidden_states.view(tokens, GATE_SPLITS, hidden // GATE_SPLITS)
    return (
        x4,
        pw["w_qkv"],
        x8,
        pw["w_fa"],
        pw["w_ga"],
        xp,
        pw["w_beta"],
        pw["f_b"],
        pw["g_b"],
        pw["conv_w"],
        a_log,
        dt_bias,
        conv_state,
        rec_state,
        state_idx,
        issm,
        iconv,
        iconv_idx,
        pw["norm_w"],
        pw["w_out"].reshape(pw["w_out"].size(0), _out_splits(tokens), -1),
        sc["pq"],
        sc["pfa"],
        sc["pga"],
        sc["pbeta"],
        sc["stg"],
        sc["sdec"],
        sc["sbeta"],
        sc["opre"],
        sc["ob"],
        symmetric_partial,
        *_mhc.tail_args(mhc, hidden_states.device, hidden),
        *out,
        sc["comb_s"],
        group_name,
        bool(comb_in_raw),
        bool(comb_out_raw),
    )


def symmetric_partial_spec(tokens: int) -> tuple[tuple[int, ...], torch.dtype]:
    """The (shape, dtype) of the symmetric buffer the kernel's o_proj writes: BF16
    partials of its K splits (two; past 4 requests one)."""
    return (_out_splits(tokens), tokens, _setup.HIDDEN), torch.bfloat16


def compile_kernel(args: tuple):
    """``glmf_kda_tp4`` compiled for ``args`` (once per binding)."""
    return compiled(glmf_kda_tp4, mk_config, args)


def _args(t: dict, partial, mhc, out, group_name, raw=False) -> tuple:
    """``kernel_args`` of ``_setup.kda_inputs``' tensors ``t``."""
    pw = prepared_weights(
        t["fused_weight"],
        t["fg_b"],
        t["conv_weight"],
        t["norm_weight"],
        t["output_weight"],
    )
    return kernel_args(
        t["hidden_states"],
        pw,
        t["a_log"],
        t["dt_bias"],
        t["conv_state"],
        t["recurrent_state"],
        t["state_indices"],
        # ReplaySSM: SGLang's rings in place of the per-token states
        tuple(t[n] for n in _setup.KDA_RINGS)
        if "replayssm_rawv" in t
        else t["intermediate_ssm"],
        t["intermediate_conv"],
        t["intermediate_indices"],
        partial,
        mhc,
        out,
        group_name,
        raw,
        raw,
    )


# ---------------------------- check and timing (torch.distributed.run, 4 ranks)

# GLMF_RSSM=1: SGLang's ReplaySSM spec-verify form (the rings, no per-token states)
RSSM = os.environ.get("GLMF_RSSM") == "1"


def _inputs(seed: int, padded: bool = False, device="cuda") -> dict:
    """``_setup.kda_inputs``' layer for ``_setup.B`` requests of ``_setup.T`` tokens
    (one request: as is): request b's window in rows 8 b + t (``_setup.pad_rows``,
    dead lanes zero), its own state slot and scratch row (``padded``: every odd
    request a padding slot, -1), the scratch rows in reverse order."""
    t = _setup.kda_inputs(
        seed=seed, padded=padded and _setup.B == 1, device=device, rings=RSSM
    )
    B, T = _setup.B, _setup.T
    if B == 1:
        return t
    g = torch.Generator(device=device).manual_seed(seed + 1)
    dense = torch.randn(B * T, _setup.HIDDEN, device=device, generator=g)
    slots = [-1 if padded and b % 2 else (5 + 3 * b) % 8 for b in range(B)]
    shape = t["intermediate_ssm"].shape[1:]
    return {
        **t,
        "hidden_states": _setup.pad_rows(dense.to(torch.bfloat16)),
        "state_indices": torch.tensor(slots, device=device).int(),
        "intermediate_ssm": torch.full((B + 2, *shape), 42.0, device=device),
        "intermediate_conv": torch.full(
            (B + 2, *t["intermediate_conv"].shape[1:]),
            42.0,
            device=device,
            dtype=torch.bfloat16,
        ),
        "intermediate_indices": torch.arange(B + 1, 1, -1, device=device).int(),
    }


def _reference(t: dict) -> torch.Tensor:
    """``_setup.kda_reference`` request by request (the caches written into ``t``):
    the o_proj partial in ``t``'s rows (BF16 [rows, 4096], dead lanes zero)."""
    B, T = _setup.B, _setup.T
    if B == 1:
        return _setup.kda_reference(t)
    x = _setup.unpad_rows(t["hidden_states"])
    parts = [
        _setup.kda_reference(
            {
                **t,
                "hidden_states": x[b * T : (b + 1) * T],
                "state_indices": t["state_indices"][b : b + 1],
                "intermediate_indices": t["intermediate_indices"][b : b + 1],
            }
        )
        for b in range(B)
    ]
    return _setup.pad_rows(torch.cat(parts))


def _writes_correct(candidate: dict, reference: dict) -> bool:
    """``_setup.kda_writes_correct`` for every request: the scratch rows of the
    padding requests (and of none) unchanged, the requests' rows within
    tolerance (ReplaySSM: the conv windows, and the rings by ``_rings_correct``)."""
    ok = True
    for name in ("intermediate_conv",) if RSSM else _setup.KDA_WRITES:
        value, want = candidate[name], reference[name]
        untouched = torch.ones(value.shape[0], dtype=torch.bool, device=value.device)
        for slot, row in zip(
            candidate["state_indices"].tolist(),
            candidate["intermediate_indices"].tolist(),
            strict=True,
        ):
            untouched[row] &= slot < 0
        ok &= torch.equal(value[untouched], want[untouched])
        atol, rtol = (2e-3, 8e-3) if name == "intermediate_conv" else (3e-4, 2e-2)
        ok &= torch.allclose(value.float(), want.float(), atol=atol, rtol=rtol)
    return ok


def _ring_written(candidate: dict, name: str) -> torch.Tensor:
    """The ring entries a step writes: the live requests' slots, window tokens."""
    value = candidate[name]
    written = torch.zeros(value.shape[:3], dtype=torch.bool, device=value.device)
    for slot in candidate["state_indices"].tolist():
        if slot >= 0:
            written[slot, :, : _setup.T] = True
    return written


def _ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    """The largest distance in BF16 ulps between same-shape BF16 tensors."""
    if not a.numel():
        return 0
    ia, ib = a.view(torch.int16).int(), b.view(torch.int16).int()
    # sign-magnitude -> a monotonic integer line
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return int((ia - ib).abs().max())


def _rings_correct(candidate: dict, reference: dict) -> tuple[bool, list]:
    """ReplaySSM: every ring against the reference's: the entries the step must
    leave alone unchanged, the written ones within the tolerance of the
    projections' rounding (each ring value derives from a BF16 projection the
    kernel sums in another order: rawv / rawk as the conv windows, atol 2e-3 rtol
    8e-3; the log decay g from the BF16 F_B(f_a) dot, atol and rtol 1e-2; beta atol 1e-3).
    Returns (ok, report rows: the share of bitwise-equal entries, the largest
    difference, BF16 ulps)."""
    tol = {
        "replayssm_rawv": (2e-3, 8e-3),
        "replayssm_rawk": (2e-3, 8e-3),
        "replayssm_g": (1e-2, 1e-2),
        "replayssm_beta": (1e-3, 0.0),
    }
    ok, rows = True, []
    for name in _setup.KDA_RINGS:
        value, want = candidate[name], reference[name]
        written = _ring_written(candidate, name)
        untouched = torch.equal(value[~written], want[~written])
        a, b = value[written], want[written]
        same = (a == b).float().mean().item() if a.numel() else 1.0
        diff = (a.float() - b.float()).abs().max().item() if a.numel() else 0.0
        atol, rtol = tol[name]
        good = untouched and torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)
        ok &= good
        ulp = f", {_ulps(a, b)} ulp" if value.dtype == torch.bfloat16 else ""
        rows.append(
            f"  {name:<22} {'ok' if good else 'DIFFER  <-- FAIL'}: bitwise "
            f"{100 * same:.2f}%, max |d| {diff:.2e}{ulp}"
            + ("" if untouched else ", entries it must not write CHANGED")
        )
    return ok, rows


def _sglang_fold():
    """SGLang's ReplaySSM commit kernel (``commit_kda_replayssm_spec``), or None
    without SGLang on the path."""
    try:
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
            commit_kda_replayssm_spec,
        )
    except ImportError:
        return None
    return commit_kda_replayssm_spec


def _replay_correct(candidate: dict, reference: dict) -> tuple[bool, list]:
    """ReplaySSM: the state SGLang's commit makes of the kernel's rings, for every
    accept length 1..T of every live request (SGLang's fold kernel when SGLang is
    on the path, else its torch mirror ``_setup.kda_replay``): against the same
    replay of the reference's rings at the per-token states' tolerance (atol
    3e-4, rtol 2e-2: the rings differ by the projections' rounding), and against
    the reference's FP32 state after that token (atol 4e-3, rtol 2e-2: the replay
    reads BF16 k / v). With SGLang, the torch mirror against its kernel on the
    kernel's rings too (atol 1e-5, rtol 1e-4)."""
    fold = _sglang_fold()
    live = [
        (s, r)
        for s, r in zip(
            candidate["state_indices"].tolist(),
            candidate["intermediate_indices"].tolist(),
            strict=True,
        )
        if s >= 0
    ]
    rings = [candidate[n] for n in _setup.KDA_RINGS]
    ref_rings = [reference[n] for n in _setup.KDA_RINGS]
    h0 = candidate["recurrent_state"]
    ok = True
    worst = dict.fromkeys(("vs replayed ref rings", "vs ref state", "mirror"), 0.0)

    def replay(ring, a):
        """{slot: state} of every live slot after a tokens of ``ring``."""
        if fold is None:
            return {
                s: _setup.kda_replay(h0[s], *(x[s] for x in ring), a) for s, _ in live
            }
        idx = torch.tensor([s for s, _ in live], device=h0.device, dtype=torch.int32)
        state = h0.clone()
        fold(
            state,
            *ring,
            idx,
            torch.full_like(idx, a),
            _setup.RING_LEN,
            _setup.KDA_HEADS,
            null_block_id=-1,
        )
        return {s: state[s] for s, _ in live}

    def note(key, got, want, atol, rtol):
        nonlocal ok
        ok &= torch.allclose(got, want, atol=atol, rtol=rtol)
        worst[key] = max(worst[key], (got - want).abs().max().item())

    for a in range(1, _setup.T + 1):
        if not live:
            break
        got, ref = replay(rings, a), replay(ref_rings, a)
        for s, r in live:
            note("vs replayed ref rings", got[s], ref[s], 3e-4, 2e-2)
            note(
                "vs ref state",
                got[s],
                reference["intermediate_ssm"][r, a - 1],
                4e-3,
                2e-2,
            )
            if fold is not None:
                mirror = _setup.kda_replay(h0[s], *(x[s] for x in rings), a)
                note("mirror", mirror, got[s], 1e-5, 1e-4)
    src = "SGLang fold kernel" if fold is not None else "NO SGLang: torch replay"
    rows = [
        f"  {'replayed state':<22} {'ok' if ok else 'DIFFER  <-- FAIL'} ({src}, "
        f"accept 1..{_setup.T}): " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items())
    ]
    return ok, rows


def _dead_lanes_ok(out) -> bool:
    """Every output finite; the dead lanes of li and R' zero (several requests)."""
    ok = all(bool(torch.isfinite(o).all()) for o in out)
    if _setup.B > 1:
        dead = torch.ones(_setup.ROWS, dtype=torch.bool, device=out[0].device)
        dead[_setup.live_rows(device=out[0].device)] = False
        ok &= not bool(out[0][dead].any()) and not bool(out[1][dead].any())
    return ok


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank its own layer shard and ``_setup.B`` windows (``_inputs``), for
    requests, padding slots and requests with raw combs in and out: li, R',
    post', comb' against the boundary of the ranks' ``_setup.kda_reference``
    partials, request by request (``_setup.report_boundary``), the cache writes
    against the reference's (``_writes_correct``), every output finite and the
    dead lanes zero. Then every case again back to back (no host
    synchronization) and once more with NaN scratch and outputs: the same bits,
    cache writes included."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    T, H = _setup.ROWS, _setup.HIDDEN  # GLMF_B requests of GLMF_T tokens
    partial = symmetric_buffer(*symmetric_partial_spec(T), group.group_name, device)
    t = _setup.boundary_inputs(seed=11, device=device)
    launches, ok = [], True
    writes = _setup.KDA_WRITES + (_setup.KDA_RINGS if RSSM else ())
    cases = [
        ("request", False, False),
        ("padding", True, False),
        ("request, raw combs", False, True),
    ]
    if RSSM and _setup.B > 1:
        cases.append(("request 0 alone", "alone", True))
    first = None  # the first case's request-0 outputs and rings
    for name, padded, raw in cases:
        if raw:  # the comb as logits
            t = dict(t, comb=_setup.comb_logits(seed=5, device=device))
        inputs = _inputs(seed=3 + rank, padded=padded is True, device=device)
        if padded == "alone":  # every request but request 0 a padding slot
            inputs["state_indices"][1:] = -1
        reference = {**inputs, **{n: inputs[n].clone() for n in writes}}
        out = _mhc.new_outputs(t["r"])
        args = _args(
            inputs, partial, _mhc.boundary_operands(t), out, group.group_name, raw
        )
        kernel = compile_kernel(args)
        kernel(*args)
        torch.cuda.synchronize()
        rows = []
        ok &= _setup.report_boundary(rows, out, _reference(reference), t, group, raw)
        good = _writes_correct(inputs, reference)
        rows.append(f"  {'cache writes':<22} {'ok' if good else 'DIFFER  <-- FAIL'}")
        if RSSM:
            ring_ok, ring_rows = _rings_correct(inputs, reference)
            replay_ok, replay_rows = _replay_correct(inputs, reference)
            rows += ring_rows + replay_rows
            good &= ring_ok and replay_ok
            if _setup.B > 1:
                s0 = int(inputs["state_indices"][0])
                live0 = slice(0, _setup.T)  # request 0's rows
                mine = [o[live0].clone() for o in out[:2]] + [
                    inputs[n][s0, :, : _setup.T].clone() for n in _setup.KDA_RINGS
                ]
                if first is None and name == "request, raw combs":
                    first = mine
                if padded == "alone":
                    alone = first is not None and all(
                        starmap(torch.equal, zip(mine, first, strict=True))
                    )
                    rows.append(
                        f"  {'vs all requests':<22} "
                        f"{'bitwise' if alone else 'DIFFER  <-- FAIL'} (li, R', rings)"
                    )
                    good &= alone
        dead = _dead_lanes_ok(out)
        rows.append(
            f"  {'finite, dead lanes 0':<22} {'ok' if dead else 'NO  <-- FAIL'}"
        )
        ok &= good and dead
        written = (
            [inputs[n] for n in ("intermediate_conv", *_setup.KDA_RINGS)]
            if RSSM
            else [inputs[n] for n in _setup.KDA_WRITES]
        )
        launches.append((functools.partial(kernel, *args), [*out, *written]))
        if verbose or not ok:
            say(
                f"rank{rank} B={_setup.B} T={_setup.T}{' ReplaySSM' if RSSM else ''} "
                f"{name}\n" + "\n".join(rows)
            )
    poisoned = [
        *launches[-1][1][:4],
        *scratch(device, T).values(),
        *_mhc.scratch(device, H, T).values(),
    ]
    back_to_back, nan = _setup.repeat_bitwise(launches, poisoned)
    ok &= back_to_back and nan
    if verbose or not ok:
        say(
            f"rank{rank} repeats: back to back {'bitwise' if back_to_back else 'DIFFER  <-- FAIL'}, "
            f"NaN scratch {'bitwise' if nan else 'DIFFERS  <-- FAIL'}"
        )
    verdict(ok, group, "glmf_kda_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing: ``LAYERS`` distinct layers (default 8: weights and
    states) of ``_setup.B`` requests back to back, ``REPS`` times (default 4) in
    one CUDA graph."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    T = _setup.ROWS
    t = _setup.boundary_inputs(device=device)
    mhc, out = _mhc.boundary_operands(t), _mhc.new_outputs(t["r"])
    partial = symmetric_buffer(*symmetric_partial_spec(T), group.group_name, device)
    args = [
        _args(
            _inputs(seed=1000 * i + rank, device=device),
            partial,
            mhc,
            out,
            group.group_name,
        )
        for i in range(layers)
    ]
    kernel = compile_kernel(args[0])

    def step() -> None:
        for a in args:
            kernel(*a)

    median, minimum = graph_time(step, layers, reps)
    if verbose:
        say(
            f"rank{rank} B={_setup.B} T={_setup.T}{' ReplaySSM' if RSSM else ''} rows={T} "
            f"us/launch med {median:.2f} min {minimum:.2f}"
        )
    return {T: {"latency_us": median, "min_latency_us": minimum}}


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The four-rank check, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main("glmf_kda_tp4", correctness_check, benchmark, verbose, check_only)


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
