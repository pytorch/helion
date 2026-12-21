# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) Gated-DeltaNet mixer for a speculative
verify step as one Gluon megakernel: from the mixer input x (the HC read's
output) to the mixer output, for B requests of a window of S tokens (T = B S
rows, S = 4 served, T <= 32). It replaces SGLang's target-verify sequence:
fused BF16 in_proj GEMM, the q|k|v|z|b|a split, ``causal_conv1d_update``, the
ReplaySSM circular verify core (``gdn_replayssm_spec_decode``,
``launch_mode="verify"``), the sigmoid-gated RMSNorm and the BF16 out_proj
GEMM: 6 launches.

The model and its state (``_gdn``): in_proj BF16 [16480, 2560], rows
``[q | k | v | z | b | a]``; conv state [slots, 10240, 3] and the deduplicated
verify window rows [wslots, 10240, S + 2] (MambaPool, updated in place as the
Triton conv updates them); the BF16 checkpoint [slots, 48, 128, 128] (read
only) and the request rings d / k / g with the D and K low parts (BF16
checkpoint: ``rawv`` / ``rawk``), cursors write_pos / cache_base / is_flush per
ring row; out_proj BF16 [2560, 6144].

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch;
before the wait, in_proj's first 512 K columns go toward L2):
  1. in_proj b|a rows: the last 128 rows over the whole K (BF16, the core's b|a);
  2. in_proj q|k|v|z rows: 128-row tiles over the whole K (one wave), the conv in
     the epilogue: a q|k|v tile's conv + SiLU of every request, its window row
     and new state; a z tile's rows as they are;
  - small roots beside them: with ``fold`` the FP32 output sums zeroed (by
    workers in_proj leaves idle); each request's checkpoint slot, ring row, live
    flag and cursors, once; out_proj's weights toward L2 once root 1 is done;
  3. core + gated norm per (request, value head), after one hl.barrier(): the
     ReplaySSM circular verify of the head's 128 value columns (checkpoint
     projections, committed history replay, the window's causal products), its
     ring records, then the head's RMSNorm times sigmoid(z) (BF16) into the
     out_proj operand;
  4. out_proj: 128 rows x one of 12 K chunks of 4 value heads: FP32 partials, or
     FP32 atomic sums from a 16-row token tile (and with ``fold``);
  5. the output: the partials summed in chunk order (BF16; 64 columns a task),
     the atomic sums converted, or with ``fold`` nothing (the next HC write reads
     the FP32 sums).

A padded request (state index < 0) writes no state and outputs 0, as SGLang's
kernels; a ring row with its flush flag set writes no records (SGLang's verify
launch leaves those rows to the fold).

``main()`` checks the kernel against SGLang's own kernels (conv, core, gated
norm) and torch GEMMs on synthetic weights and states, then times it with cold
weights against SGLang's sequence (SGLang importable)::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/gdn_tp1.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys

from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.qwen3_8_tp1 import _gdn
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import BA0
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import CONV_DIM
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import HEAD
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import HEADS
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import HIDDEN
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import IN_ROWS
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import KEY_DIM
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import OUT_CHUNK
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import OUT_CHUNKS
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import RING
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import V_HEADS
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import VALUE_DIM
from pretuned_kernels.megakernels.qwen3_8_tp1._gdn import Z0
import torch

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    # the core's small causal FP32 products in FP32 (its BF16 products are exact)
    dot_precision="ieee",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_gdn(
    x,  # [token tile, 2560] bf16: the mixer input (rows past T zero)
    w_in,  # [16480, 2560] bf16: in_proj
    conv_w,  # [10240, 4] bf16 (column 3 = the current token)
    conv_state,  # [slots, 10240, 3] bf16, updated in place
    conv_win,  # [wslots, 10240, S + 2] bf16: deduplicated verify windows (physical)
    a_log,  # [48] fp32
    dt_bias,  # [48] bf16 or fp32
    h0,  # [slots, 48, 128, 128] bf16 checkpoint [v, k] (read only)
    d_cache,  # [rslots, 48, 16, 128] bf16
    k_cache,  # [rslots, 16, 16, 128] bf16
    g_cache,  # [rslots, 48, 16] fp32
    dlow_cache,  # [rslots, 48, 16, 128] bf16: the D low parts (rawv)
    klow_cache,  # [rslots, 16, 16, 128] bf16: the K low parts (rawk)
    state_idx,  # [B] int32: the requests' mamba slots (conv state, checkpoint; < 0: padding)
    win_idx,  # [B] int32: their conv window rows
    replay_idx,  # [B] int32: their ring / cursor rows
    write_pos,  # [rslots] int32
    cache_base,  # [rslots] int32
    is_flush,  # [rslots] int8
    norm_w,  # [128] bf16: the gated RMSNorm weight
    w_out,  # [2560, 12, 512] bf16: out_proj by K chunk
    # scratch
    act,  # [T, 16384] bf16: the core's operands [conv(q | k | v) | z]
    act_ba,  # [T, 128] bf16: in_proj's last 128 rows (z tail | b | a; a tensor of its own:
    #          a root sharing act's stores would wait for the other)
    gated,  # [tile T, 12, 512] bf16: the gated norm output by out_proj K chunk
    op_part,  # [12, T, 2560] fp32: out_proj partials (8-row tile)
    op_acc,  # [token tile, 2560] fp32: out_proj sums by FP32 atomics, wider tiles (zero between launches)
    req_info,  # [8, 8] int32: per request its slot, ring row, live flag, cursor and ring base (this launch's)
    out,  # [T, 2560] bf16 out: the mixer output (not written with ``fold``)
    fold: hl.constexpr = False,  # on: the output is op_acc's FP32 sums (the next HC write rounds them), no final
) -> None:
    # (sizes from the tensors: a module-level int would reach the kernel as a runtime scalar)
    x_rows, hidden_in = x.shape
    in_rows = w_in.size(0)
    conv_dim = conv_w.size(0)
    heads, ring, head = k_cache.shape[1:]
    v_heads = d_cache.size(1)
    group = v_heads // heads
    key_dim = heads * head
    value_dim = v_heads * head
    z0 = conv_dim
    ba0 = z0 + value_dim
    ba_col0 = ba0 - (in_rows - 128)  # b's column in act_ba
    hidden, out_chunks, out_chunk = w_out.shape
    requests = state_idx.size(0)
    window = conv_win.size(2) - 2
    tokens = requests * window
    lanes_n = 8  # window token lanes
    assert 3 <= window <= lanes_n and tokens <= 32
    assert in_rows == ba0 + 2 * v_heads and conv_dim == 2 * key_dim + value_dim
    assert conv_win.size(2) == window + 2 and ring == 16 and head == 128
    tokb = (
        8 if tokens <= 8 else (16 if tokens <= 16 else 32)
    )  # the GEMMs' token tile (N)
    # in_proj's K step: 256 for the 8-row tile (512 B weight row segments stream ~5%
    # faster; 3 ring stages of 68 KB fit once the core's checkpoint operand is split
    # in two K halves), 128 for the wider tiles (their 4 / 3 stages)
    kblk = 256 if tokb == 8 else 128
    # out_proj's K chunks sum by FP32 atomics from 16 rows, and at every row count with
    # ``fold`` (nondeterministic order), as chunk-ordered partials at 8 rows otherwise
    atomic_out = fold or tokb >= 16
    # the core's tasks: per (request, value head) up to 6 requests (at most 288 tasks: two
    # waves of the grid), per (request, key head) from 7, its 3 value heads in turn (the
    # key head's loads, norms, key products and ring keys once; one wave)
    grouped = requests > 6
    hv_task = group if grouped else 1  # (value heads a core task runs)
    # (x and the out_proj operand hold every row of the token tile: no TMA zero fill)
    assert x_rows >= tokb and gated.size(0) >= tokb
    win_cols = window + 2
    scale = head**-0.5
    # Flat views: gathers index rows of 2-D views.
    state2 = conv_state.view(conv_state.size(0) * conv_dim, 3)
    win2 = conv_win.view(conv_win.size(0) * conv_dim, win_cols)
    h0_2 = h0.view(h0.size(0) * v_heads * head, head)
    h0_f = h0.view(
        h0.size(0) * v_heads, head * head
    )  # (a checkpoint a row: prefetches)
    kc2 = k_cache.view(k_cache.size(0) * heads * ring, head)
    klow2 = klow_cache.view(klow_cache.size(0) * heads * ring, head)
    dc2 = d_cache.view(d_cache.size(0) * v_heads * ring, head)
    dlow2 = dlow_cache.view(dlow_cache.size(0) * v_heads * ring, head)
    g1 = g_cache.view(g_cache.size(0) * v_heads * ring)
    gated_f = gated.view(gated.size(0), value_dim)
    # out_proj's weights as 10 L2 prefetch rows (24 KB) a q|k|v|z tile of in_proj
    w_out_pf = w_out.view(10 * (ba0 // 128), hidden * value_dim // (10 * (ba0 // 128)))

    # Before the wait (L2 prefetches only, while the previous launch's tail runs):
    # in_proj's first 512 K columns of every row toward L2 (the q|k|v|z tasks all
    # start there; HC read -> GDN chain -1.1 us at B=1, -1.7 at B=2)
    for pw, pk in hl.tile([in_rows, 512], block_size=[16, 512]):
        hl.prefetch(w_in, [pw, pk])
    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # 1. in_proj's b|a rows (the last 128 rows: all in bounds, TMA zero fill past
    # the end is slow; the z rows among them are the next root's) over the whole K
    # -> the core's b|a operands (BF16, SGLang's GEMM output)
    for br, bv in hl.tile(
        [0, in_rows - 128], [x_rows, in_rows], block_size=[tokb, 128]
    ):
        b_acc = hl.zeros([bv, br], dtype=torch.float32)
        for bk in hl.tile(hidden_in, block_size=kblk):
            b_acc = hl.dot(
                hl.load(w_in, [bv, bk], eviction_policy="evict_first"),
                x[br, bk].T,
                acc=b_acc,
            )
        hl.store(
            act_ba,
            [br.index[:, None], (bv.index - (in_rows - 128))[None, :]],
            b_acc.T.to(torch.bfloat16),
            extra_mask=(br.index < tokens)[:, None],
        )

    # 2. in_proj's q|k|v|z rows, 128-row tiles over the whole K (one wave) with the
    # conv in the epilogue, as SGLang holds the core's operands (``act`` = [conv(q |
    # k | v) | z | b | a], BF16): a q|k|v tile's conv + SiLU of every request (+ its
    # window row and new state; a padded request writes neither), a z tile's rows
    for ir, iv in hl.tile([x_rows, ba0], block_size=[tokb, 128]):
        i_acc = hl.zeros([iv, ir], dtype=torch.float32)
        for ik in hl.tile(hidden_in, block_size=kblk):
            i_acc = hl.dot(
                hl.load(w_in, [iv, ik], eviction_policy="evict_first"),
                x[ir, ik].T,
                acc=i_acc,
            )
        i_x = i_acc.T.to(torch.bfloat16).to(torch.float32)
        i_live = ir.index < tokens
        if iv.begin < conv_dim:
            i_req = ir.index // window
            i_lane = ir.index - i_req * window
            i_slot = hl.load(state_idx, [i_req], extra_mask=i_live)
            i_on = i_live & (i_slot >= 0)
            i_row0 = torch.where(i_on, i_slot, 0) * conv_dim
            i_cv = _gdn.conv_tile(
                i_x, state2, conv_w, i_row0, iv.index, ir.index, i_lane, i_live
            )
            hl.store(
                act,
                [ir.index[:, None], iv.index[None, :]],
                i_cv.to(torch.bfloat16),
                extra_mask=i_live[:, None],
            )
            i_win0 = hl.load(win_idx, [i_req], extra_mask=i_on) * conv_dim
            _gdn.store_conv_window_tile(
                i_x, state2, win2, i_row0, i_win0, iv.index, i_lane, i_on
            )
            _gdn.store_conv_state_tile(
                i_x, state2, i_row0, iv.index, i_lane, i_on, window
            )
        else:
            hl.store(
                act,
                [ir.index[:, None], iv.index[None, :]],
                i_x.to(torch.bfloat16),
                extra_mask=i_live[:, None],
            )

    # (fold) op_acc zeroed for this launch's sums, by workers in_proj leaves idle: its
    # reader (the previous mixer's HC write) finished before this launch's wait
    for zt, zn in hl.tile([tokb, hidden], block_size=[tokb, 512]):
        if fold:
            op_acc[zt, zn] = hl.zeros([zt, zn], dtype=torch.float32)

    # The requests' checkpoint slot, ring row, live flag, write cursor and ring base, once
    # (each core task then reads its record with independent loads instead of a chain of
    # three dependent scalar loads ahead of its history reads)
    for rq in hl.tile(requests, block_size=8):
        rq_slot = hl.load(state_idx, [rq])
        rq_rslot = hl.load(replay_idx, [rq])
        rq_real = rq_slot >= 0
        rq_r = torch.where(rq_real & (rq_rslot >= 0), rq_rslot, 0)
        req_info[rq, 0] = torch.where(rq_real, rq_slot, 0)
        req_info[rq, 1] = rq_r
        req_info[rq, 2] = (rq_real & (hl.load(is_flush, [rq_r]) == 0)).to(torch.int32)
        req_info[rq, 3] = hl.load(write_pos, [rq_r])
        req_info[rq, 4] = hl.load(cache_base, [rq_r])

    # out_proj's weights toward L2 once in_proj's stream is (nearly) done: guarded by
    # an element of the b|a tile's output, so each task waits for that root (a
    # prefetch in an in_proj task would hold back its release: an in-flight
    # prefetch delays a release)
    for pf in hl.tile(w_out_pf.size(0), block_size=16):
        pf_b = act_ba[0, 0]
        if pf_b == pf_b:
            hl.prefetch(w_out_pf, [pf, slice(None)])

    # (the core waits for the activations as a whole: one wait, then every load)
    hl.barrier()

    # 3. the ReplaySSM circular verify + gated norm: per (request, value head) up to 6
    # requests, per (request, key head) from 7 (``grouped``)
    for c_r, c_hv in hl.tile([requests, v_heads // hv_task], block_size=[1, 1]):
        if not grouped:
            hv = c_hv.begin
            h = hv // group
            lanes = hl.arange(lanes_n)
            live = lanes < window
            rows = c_r.begin * window + lanes
            slot = req_info[c_r.begin, 0]
            rslot = req_info[c_r.begin, 1]
            on = req_info[c_r.begin, 2] != 0
            cols = hl.arange(head)
            q_ch = h * head + cols
            k_ch = key_dim + q_ch
            v_ch = 2 * key_dim + hv * head + cols
            wp = req_info[c_r.begin, 3]
            base = req_info[c_r.begin, 4]
            hist = hl.arange(ring)
            hist_live = (hist < wp) & on
            phys_c = (base + hist) & (ring - 1)
            phys_s = (base + wp + lanes) & (ring - 1)
            spec_store = live & ((wp + lanes) < ring) & on
            d_rows_c = (rslot * v_heads + hv) * ring + phys_c
            d_rows_s = (rslot * v_heads + hv) * ring + phys_s
            k_rows_c = (rslot * heads + h) * ring + phys_c
            k_rows_s = (rslot * heads + h) * ring + phys_s

            # The committed history (no producer in this launch), issued first.
            g_hist = torch.where(
                hist_live, hl.load(g1, [d_rows_c], extra_mask=hist_live), 0.0
            )
            d_hist = (
                hl.load(
                    dc2,
                    [d_rows_c[:, None], cols[None, :]],
                    extra_mask=hist_live[:, None],
                )
                .to(torch.float32)
                .T
            )
            # (with the 256 K step, the checkpoint in two K halves: each of its dots'
            # shared-memory operands 16 KB instead of 32)
            half = hl.arange(head // 2)
            h0_rows = ((slot * v_heads + hv) * head + cols)[:, None]
            if kblk == 256:
                h0_lo = hl.load(h0_2, [h0_rows, half[None, :]])
                h0_hi = hl.load(h0_2, [h0_rows, (half + head // 2)[None, :]])
            else:
                h0_all = hl.load(h0_2, [h0_rows, cols[None, :]])
            k_hist = hl.load(
                kc2, [k_rows_c[:, None], cols[None, :]], extra_mask=hist_live[:, None]
            )

            # History replay: the committed d records decayed to the window start (before
            # the wait: no input of this launch).
            g_prefix = torch.cumsum(g_hist, dim=0)
            g_total = torch.sum(g_hist, dim=0)
            replay_decay = torch.where(hist_live, torch.exp(g_total - g_prefix), 0.0)
            d_scaled = (d_hist * replay_decay[None, :]).to(torch.bfloat16)
            total_decay = torch.exp(g_total)

            # The step's activations, one wait and every load behind it: the gates, the
            # window's q / k / v rows (the conv's output) and z.
            b_s = hl.load(act_ba, [rows, ba_col0 + hv], extra_mask=live).to(
                torch.float32
            )
            a_s = hl.load(act_ba, [rows, ba_col0 + v_heads + hv], extra_mask=live).to(
                torch.float32
            )
            q_full = hl.load(
                act, [rows[:, None], q_ch[None, :]], extra_mask=live[:, None]
            ).to(torch.float32)
            k_full = hl.load(
                act, [rows[:, None], k_ch[None, :]], extra_mask=live[:, None]
            ).to(torch.float32)
            v_s = (
                hl.load(act, [rows[:, None], v_ch[None, :]], extra_mask=live[:, None])
                .to(torch.float32)
                .T
            )
            z_f = hl.load(
                act,
                [rows[:, None], (z0 + hv * head + cols)[None, :]],
                extra_mask=live[:, None],
            ).to(torch.float32)
            xg = a_s + dt_bias[hv].to(torch.float32)
            softplus = torch.where(xg <= 20.0, torch.log(1.0 + torch.exp(xg)), xg)
            g_s = torch.where(live, -torch.exp(a_log[hv]) * softplus, 0.0)
            beta_s = torch.where(live, 1.0 / (1.0 + torch.exp(-b_s)), 0.0)
            cum_g = torch.cumsum(g_s, dim=0)
            exp_g = torch.exp(cum_g)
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
            # The key products on the raw BF16 key rows (exact operands), scaled by the
            # rows' inverse norms after; the ring stores the normalized key's parts.
            k_raw = k_full.to(torch.bfloat16)
            kk_mat = hl.dot(
                k_raw, k_raw.T, acc=hl.zeros([lanes_n, lanes_n], dtype=torch.float32)
            ) * (k_rnorm[:, None] * k_rnorm[None, :])
            kq_mat = (
                hl.dot(
                    k_raw, q_t.T, acc=hl.zeros([lanes_n, lanes_n], dtype=torch.float32)
                )
                * k_rnorm[:, None]
            )
            # Checkpoint projections (the non-window contribution) and history scores.
            if kblk == 256:
                q_lo = hl.load(
                    act,
                    [rows[:, None], (h * head + half)[None, :]],
                    extra_mask=live[:, None],
                ).to(torch.float32)
                q_hi = hl.load(
                    act,
                    [rows[:, None], (h * head + head // 2 + half)[None, :]],
                    extra_mask=live[:, None],
                ).to(torch.float32)
                k_lo = hl.load(
                    act,
                    [rows[:, None], (key_dim + h * head + half)[None, :]],
                    extra_mask=live[:, None],
                ).to(torch.bfloat16)
                k_hi = hl.load(
                    act,
                    [rows[:, None], (key_dim + h * head + head // 2 + half)[None, :]],
                    extra_mask=live[:, None],
                ).to(torch.bfloat16)
                q_lo_t = (q_lo * (q_rnorm * scale)[:, None]).to(torch.bfloat16)
                q_hi_t = (q_hi * (q_rnorm * scale)[:, None]).to(torch.bfloat16)
                hw_q = hl.dot(
                    h0_hi,
                    q_hi_t.T,
                    acc=hl.dot(
                        h0_lo,
                        q_lo_t.T,
                        acc=hl.zeros([head, lanes_n], dtype=torch.float32),
                    ),
                )
                hw_k = (
                    hl.dot(
                        h0_hi,
                        k_hi.T,
                        acc=hl.dot(
                            h0_lo,
                            k_lo.T,
                            acc=hl.zeros([head, lanes_n], dtype=torch.float32),
                        ),
                    )
                    * k_rnorm[None, :]
                )
            else:
                hw_q = hl.dot(
                    h0_all, q_t.T, acc=hl.zeros([head, lanes_n], dtype=torch.float32)
                )
                hw_k = (
                    hl.dot(
                        h0_all,
                        k_raw.T,
                        acc=hl.zeros([head, lanes_n], dtype=torch.float32),
                    )
                    * k_rnorm[None, :]
                )
            scores_q = hl.dot(
                k_hist, q_t.T, acc=hl.zeros([ring, lanes_n], dtype=torch.float32)
            )
            scores_k = hl.dot(
                k_hist, k_t.T, acc=hl.zeros([ring, lanes_n], dtype=torch.float32)
            )
            if hv % group == 0:  # the key head's first value head commits its ring keys
                hl.store(
                    kc2,
                    [k_rows_s[:, None], cols[None, :]],
                    k_t,
                    extra_mask=spec_store[:, None],
                )
                hl.store(
                    klow2,
                    [k_rows_s[:, None], cols[None, :]],
                    k_r,
                    extra_mask=spec_store[:, None],
                )

            hw_q = total_decay * hw_q + hl.dot(d_scaled, scores_q.to(torch.bfloat16))
            hw_k = total_decay * hw_k + hl.dot(d_scaled, scores_k.to(torch.bfloat16))

            # T^T = ((I + A)^-1)^T for the strictly lower A (A^8 = 0): (I + N)(I + N^2)(I + N^4)
            # with N = -A^T (the key products are symmetric).
            upper = (lanes[:, None] < lanes[None, :]) & live[:, None] & live[None, :]
            n1 = _gdn.finite(
                torch.where(
                    upper,
                    -(
                        beta_s[None, :]
                        * torch.exp(cum_g[None, :] - cum_g[:, None])
                        * kk_mat
                    ),
                    0.0,
                )
            )
            eye = (lanes[:, None] == lanes[None, :]).to(torch.float32)
            n2 = hl.dot(n1, n1)
            if window <= 4:  # N^4 = 0
                tt = hl.dot(eye + n1, eye + n2)
            else:
                tt = hl.dot(hl.dot(eye + n1, eye + n2), eye + hl.dot(n2, n2))
            # R and D = R T^T (causal), then the outputs.
            r_mat = _gdn.finite(beta_s[None, :] * (v_s - exp_g[None, :] * hw_k))
            d_spec = hl.dot(r_mat, tt)
            causal = (lanes[:, None] <= lanes[None, :]) & live[:, None] & live[None, :]
            f_mat = torch.where(
                causal, torch.exp(cum_g[None, :] - cum_g[:, None]) * kq_mat, 0.0
            )
            o_tile = exp_g[None, :] * hw_q + hl.dot(d_spec, f_mat)

            # This window's records at the circular spec positions.
            d_hi = d_spec.to(torch.bfloat16)
            hl.store(
                dc2,
                [d_rows_s[:, None], cols[None, :]],
                d_hi.T,
                extra_mask=spec_store[:, None],
            )
            hl.store(
                dlow2,
                [d_rows_s[:, None], cols[None, :]],
                (d_spec - d_hi.to(torch.float32)).to(torch.bfloat16).T,
                extra_mask=spec_store[:, None],
            )
            hl.store(g1, [d_rows_s], g_s, extra_mask=spec_store)

            # The gated RMSNorm of the head on the core's BF16 output (0 for a padded
            # request): RMSNorm(o) * w * sigmoid(z), BF16, into the out_proj operand.
            o_f = torch.where(on, o_tile.T, 0.0).to(torch.bfloat16).to(torch.float32)
            rstd = torch.rsqrt(
                torch.sum(o_f * o_f, dim=1) / head + 1e-6
            )  # rms_norm_eps
            y = (
                o_f
                * rstd[:, None]
                * norm_w[:].to(torch.float32)[None, :]
                * torch.sigmoid(z_f)
            )
            hl.store(
                gated_f,
                [rows[:, None], (hv * head + cols)[None, :]],
                y.to(torch.bfloat16),
                extra_mask=live[:, None],
            )
        else:  # (c_hv: the key head)
            h = c_hv.begin
            lanes = hl.arange(lanes_n)
            live = lanes < window
            rows = c_r.begin * window + lanes
            slot = req_info[c_r.begin, 0]
            rslot = req_info[c_r.begin, 1]
            on = req_info[c_r.begin, 2] != 0
            cols = hl.arange(head)
            q_ch = h * head + cols
            k_ch = key_dim + q_ch
            wp = req_info[c_r.begin, 3]
            base = req_info[c_r.begin, 4]
            hist = hl.arange(ring)
            hist_live = (hist < wp) & on
            phys_c = (base + hist) & (ring - 1)
            phys_s = (base + wp + lanes) & (ring - 1)
            spec_store = live & ((wp + lanes) < ring) & on
            k_rows_c = (rslot * heads + h) * ring + phys_c
            k_rows_s = (rslot * heads + h) * ring + phys_s
            # Before the wait: the key head's committed ring keys, and its value heads'
            # checkpoints toward L2 (each read in turn below).
            pf_hv = hl.arange(4)
            hl.prefetch(
                h0_f,
                [
                    slot * v_heads
                    + h * group
                    + torch.where(pf_hv < group, pf_hv, group - 1),
                    slice(None),
                ],
            )
            k_hist = hl.load(
                kc2, [k_rows_c[:, None], cols[None, :]], extra_mask=hist_live[:, None]
            )
            # The key head's part, once: its q / k rows, norms, key products, history
            # scores and ring keys.
            q_full = hl.load(
                act, [rows[:, None], q_ch[None, :]], extra_mask=live[:, None]
            ).to(torch.float32)
            k_full = hl.load(
                act, [rows[:, None], k_ch[None, :]], extra_mask=live[:, None]
            ).to(torch.float32)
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
            kk_mat = hl.dot(
                k_raw, k_raw.T, acc=hl.zeros([lanes_n, lanes_n], dtype=torch.float32)
            ) * (k_rnorm[:, None] * k_rnorm[None, :])
            kq_mat = (
                hl.dot(
                    k_raw, q_t.T, acc=hl.zeros([lanes_n, lanes_n], dtype=torch.float32)
                )
                * k_rnorm[:, None]
            )
            scores_q = hl.dot(
                k_hist, q_t.T, acc=hl.zeros([ring, lanes_n], dtype=torch.float32)
            ).to(torch.bfloat16)
            scores_k = hl.dot(
                k_hist, k_t.T, acc=hl.zeros([ring, lanes_n], dtype=torch.float32)
            ).to(torch.bfloat16)
            hl.store(
                kc2,
                [k_rows_s[:, None], cols[None, :]],
                k_t,
                extra_mask=spec_store[:, None],
            )
            hl.store(
                klow2,
                [k_rows_s[:, None], cols[None, :]],
                k_r,
                extra_mask=spec_store[:, None],
            )
            upper = (lanes[:, None] < lanes[None, :]) & live[:, None] & live[None, :]
            causal = (lanes[:, None] <= lanes[None, :]) & live[:, None] & live[None, :]
            eye = (lanes[:, None] == lanes[None, :]).to(torch.float32)
            # Its value heads in turn (the per-head form's math on the shared parts).
            for c_j in hl.tile(group, block_size=1):
                hv = h * group + c_j.begin
                v_ch = 2 * key_dim + hv * head + cols
                d_rows_c = (rslot * v_heads + hv) * ring + phys_c
                d_rows_s = (rslot * v_heads + hv) * ring + phys_s
                g_hist = torch.where(
                    hist_live, hl.load(g1, [d_rows_c], extra_mask=hist_live), 0.0
                )
                d_hist = (
                    hl.load(
                        dc2,
                        [d_rows_c[:, None], cols[None, :]],
                        extra_mask=hist_live[:, None],
                    )
                    .to(torch.float32)
                    .T
                )
                h0_all = hl.load(
                    h0_2,
                    [((slot * v_heads + hv) * head + cols)[:, None], cols[None, :]],
                )
                b_s = hl.load(act_ba, [rows, ba_col0 + hv], extra_mask=live).to(
                    torch.float32
                )
                a_s = hl.load(
                    act_ba, [rows, ba_col0 + v_heads + hv], extra_mask=live
                ).to(torch.float32)
                v_s = (
                    hl.load(
                        act, [rows[:, None], v_ch[None, :]], extra_mask=live[:, None]
                    )
                    .to(torch.float32)
                    .T
                )
                z_f = hl.load(
                    act,
                    [rows[:, None], (z0 + hv * head + cols)[None, :]],
                    extra_mask=live[:, None],
                ).to(torch.float32)
                g_prefix = torch.cumsum(g_hist, dim=0)
                g_total = torch.sum(g_hist, dim=0)
                replay_decay = torch.where(
                    hist_live, torch.exp(g_total - g_prefix), 0.0
                )
                d_scaled = (d_hist * replay_decay[None, :]).to(torch.bfloat16)
                total_decay = torch.exp(g_total)
                xg = a_s + dt_bias[hv].to(torch.float32)
                softplus = torch.where(xg <= 20.0, torch.log(1.0 + torch.exp(xg)), xg)
                g_s = torch.where(live, -torch.exp(a_log[hv]) * softplus, 0.0)
                beta_s = torch.where(live, 1.0 / (1.0 + torch.exp(-b_s)), 0.0)
                cum_g = torch.cumsum(g_s, dim=0)
                exp_g = torch.exp(cum_g)
                hw_q = hl.dot(
                    h0_all, q_t.T, acc=hl.zeros([head, lanes_n], dtype=torch.float32)
                )
                hw_k = (
                    hl.dot(
                        h0_all,
                        k_raw.T,
                        acc=hl.zeros([head, lanes_n], dtype=torch.float32),
                    )
                    * k_rnorm[None, :]
                )
                hw_q = total_decay * hw_q + hl.dot(d_scaled, scores_q)
                hw_k = total_decay * hw_k + hl.dot(d_scaled, scores_k)
                n1 = _gdn.finite(
                    torch.where(
                        upper,
                        -(
                            beta_s[None, :]
                            * torch.exp(cum_g[None, :] - cum_g[:, None])
                            * kk_mat
                        ),
                        0.0,
                    )
                )
                n2 = hl.dot(n1, n1)
                if window <= 4:
                    tt = hl.dot(eye + n1, eye + n2)
                else:
                    tt = hl.dot(hl.dot(eye + n1, eye + n2), eye + hl.dot(n2, n2))
                r_mat = _gdn.finite(beta_s[None, :] * (v_s - exp_g[None, :] * hw_k))
                d_spec = hl.dot(r_mat, tt)
                f_mat = torch.where(
                    causal, torch.exp(cum_g[None, :] - cum_g[:, None]) * kq_mat, 0.0
                )
                o_tile = exp_g[None, :] * hw_q + hl.dot(d_spec, f_mat)
                d_hi = d_spec.to(torch.bfloat16)
                hl.store(
                    dc2,
                    [d_rows_s[:, None], cols[None, :]],
                    d_hi.T,
                    extra_mask=spec_store[:, None],
                )
                hl.store(
                    dlow2,
                    [d_rows_s[:, None], cols[None, :]],
                    (d_spec - d_hi.to(torch.float32)).to(torch.bfloat16).T,
                    extra_mask=spec_store[:, None],
                )
                hl.store(g1, [d_rows_s], g_s, extra_mask=spec_store)
                o_f = (
                    torch.where(on, o_tile.T, 0.0).to(torch.bfloat16).to(torch.float32)
                )
                rstd = torch.rsqrt(torch.sum(o_f * o_f, dim=1) / head + 1e-6)
                y = (
                    o_f
                    * rstd[:, None]
                    * norm_w[:].to(torch.float32)[None, :]
                    * torch.sigmoid(z_f)
                )
                hl.store(
                    gated_f,
                    [rows[:, None], (hv * head + cols)[None, :]],
                    y.to(torch.bfloat16),
                    extra_mask=live[:, None],
                )

    # 4. out_proj partials per (128 rows, K chunk of 4 value heads)
    for on_, oc, otok in hl.tile(
        [hidden, out_chunks, gated.size(0)], block_size=[128, 1, tokb]
    ):
        o_acc = hl.zeros([on_, otok], dtype=torch.float32)
        for ok in hl.tile(out_chunk, block_size=128):
            o_acc = hl.dot(
                hl.load(w_out, [on_, oc.begin, ok], eviction_policy="evict_first"),
                gated[otok, oc.begin, ok].T,
                acc=o_acc,
            )
        if atomic_out:
            hl.atomic_add(op_acc, [otok, on_], o_acc.T)
        else:
            hl.store(
                op_part,
                [oc.begin, otok.index[:, None], on_.index[None, :]],
                o_acc.T,
                extra_mask=(otok.index < tokens)[:, None],
            )

    hl.pdl_launch_dependents()
    # 5. the mixer output: the partials in chunk order, BF16 (64 columns a task: 40
    # tasks; 256 left the 12-partial loads of 10 tasks on the critical path)
    for fn, ft in hl.tile([hidden, tokens], block_size=[64, tokb]):
        if fold:
            pass
        elif atomic_out:
            out[ft, fn] = op_acc[ft, fn].to(torch.bfloat16)
            op_acc[ft, fn] = hl.zeros([ft, fn], dtype=torch.float32)
        else:
            f_acc = hl.zeros([ft, fn], dtype=torch.float32)
            for fc in hl.static_range(out_chunks):
                f_acc = f_acc + op_part[fc, ft, fn]
            out[ft, fn] = f_acc.to(torch.bfloat16)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(os.environ.get("Q38_GDN_RING", "x,w_in,w_out,gated").split(","))


def mk_config(bound, stages: int = 4) -> helion.Config:
    """The dot operands of ``RING_LOADS`` through the TMA ring (``stages`` deep),
    every other access by pointer; one persistent CTA per SM claiming tasks root by
    root; the ring roots and their loops warp-specialized."""
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
    )


def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """``_scratch`` of the device with its index (``cuda`` and ``cuda:0`` are one set)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens)


@functools.cache
def _scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The mixer's scratch on ``device`` for ``tokens`` rows (one set shared by
    every launch)."""
    f32, bf16 = torch.float32, torch.bfloat16
    return {
        "act": torch.zeros(tokens, BA0, device=device, dtype=bf16),
        "act_ba": torch.zeros(tokens, 128, device=device, dtype=bf16),
        "gated": torch.zeros(
            token_tile(tokens), OUT_CHUNKS, OUT_CHUNK, device=device, dtype=bf16
        ),
        "op_part": torch.zeros(OUT_CHUNKS, tokens, HIDDEN, device=device, dtype=f32),
        "op_acc": torch.zeros(token_tile(tokens), HIDDEN, device=device, dtype=f32),
        "req_info": torch.zeros(8, 8, device=device, dtype=torch.int32),
    }


SCRATCH_ORDER = ("act", "act_ba", "gated", "op_part", "op_acc", "req_info")
STATE_ORDER = (
    "conv_state",
    "conv_win",
)
CACHE_ORDER = ("h0", "d_cache", "k_cache", "g_cache", "dlow_cache", "klow_cache")
INDEX_ORDER = (
    "state_idx",
    "win_idx",
    "replay_idx",
    "write_pos",
    "cache_base",
    "is_flush",
)


def token_tile(tokens: int) -> int:
    """The GEMMs' token tile (their MMA N) for ``tokens`` rows."""
    return 8 if tokens <= 8 else (16 if tokens <= 16 else 32)


def padded_input(x: torch.Tensor) -> torch.Tensor:
    """``x`` [T, 2560] with the token tile's rows (a copy, zero rows after T, when T
    is short of it): the in_proj reads whole tiles (TMA zero fill is slow)."""
    tokens = x.size(0)
    if tokens >= token_tile(tokens):
        return x
    xp = x.new_zeros(token_tile(tokens), x.size(1))
    xp[:tokens] = x
    return xp


def folded_output(device, tokens: int) -> torch.Tensor:
    """The ``fold`` launch's output: op_acc's first ``tokens`` rows, FP32 [T, 2560]
    (contiguous; valid until the next launch for ``tokens`` rows zeroes it)."""
    return scratch(device, tokens)["op_acc"][:tokens]


def kernel_args(x, lw: dict, st: dict, out, fold: bool = False) -> tuple:
    """``q38_gdn``'s arguments: the mixer input ``x`` [T or more rows, 2560] BF16
    (``padded_input``: a copy when short of the token tile), the layer's
    weights ``lw`` (``w_in`` [16480, 2560], ``conv_w`` [10240, 4], ``a_log``,
    ``dt_bias``, ``norm_w``, ``w_out`` [2560, 6144]), its state ``st`` (the layer's
    slices of MambaPool's conv state / window / checkpoint / rings, the requests'
    indices and the cursors) and the output ``out`` [T, 2560] BF16 (``fold``: not
    written; the output is ``folded_output``)."""
    tokens = out.size(0)
    sc = scratch(x.device, tokens)
    if x.size(0) < token_tile(tokens):
        x = padded_input(x)
    return (
        x,
        lw["w_in"],
        lw["conv_w"],
        st["conv_state"],
        st["conv_win"],
        lw["a_log"],
        lw["dt_bias"],
        *(st[n] for n in CACHE_ORDER),
        *(st[n] for n in INDEX_ORDER),
        lw["norm_w"],
        lw["w_out"].view(HIDDEN, OUT_CHUNKS, OUT_CHUNK),
        *(sc[n] for n in SCRATCH_ORDER),
        out,
        bool(fold),
    )


# (one config function per depth: ``compiled`` caches by binding and function)
_MK_CONFIGS = {s: functools.partial(mk_config, stages=s) for s in range(2, 9)}


def compile_kernel(args: tuple):
    """``q38_gdn`` compiled for ``args`` (once per binding): ring stages 3 for the
    8-row token tile (68 KB stages: K step 256), 4 for 16 rows, 3 for 32 (their
    boxes would not fit 4)."""
    rows = args[0].size(0)
    stages = int(os.environ.get("Q38_GDN_STAGES", "0")) or (
        3 if rows <= 8 else (4 if rows <= 16 else 3)
    )
    return compiled(q38_gdn, _MK_CONFIGS[stages], args)


# ---------------------------------------------------------------- check and timing


def synthetic_layer(seed: int, device) -> dict:
    """One layer's weights at roughly the checkpoint's magnitudes."""
    g = torch.Generator(device=device).manual_seed(seed)

    def rn(*shape: int, scale: float):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    return {
        "w_in": rn(IN_ROWS, HIDDEN, scale=0.02),
        "conv_w": rn(CONV_DIM, 4, scale=0.3),
        "a_log": (torch.rand(V_HEADS, generator=g, device=device) * 2.0).float(),
        "dt_bias": rn(V_HEADS, scale=0.5),
        "norm_w": (1 + 0.1 * torch.randn(HEAD, generator=g, device=device)).to(
            torch.bfloat16
        ),
        "w_out": rn(HIDDEN, VALUE_DIM, scale=0.02),
    }


# (state slot, window row, ring row, write_pos, cache_base) per request; state slot -1: padding
REQUESTS = (
    (1, 2, 2, 2, 5),
    (4, 0, 5, 0, 0),
    (-1, 3, 0, 0, 0),
    (0, 5, 1, 9, 11),
    (6, 1, 3, 3, 14),
    (2, 4, 6, 13, 7),
    (5, 6, 4, 12, 2),
    (3, 7, 7, 1, 15),
)
SLOTS, WSLOTS, RSLOTS = 8, 9, 9


def synthetic_state(seed: int, requests, window: int, device, flush_row=None) -> dict:
    """MambaPool slices of one layer for ``requests`` (``REQUESTS`` rows): conv
    state, conv windows (garbage before the run), checkpoint, rings, cursors."""
    g = torch.Generator(device=device).manual_seed(seed)

    def rn(*shape: int, scale: float = 1.0):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    wp = torch.zeros(RSLOTS, dtype=torch.int32, device=device)
    cb = torch.zeros(RSLOTS, dtype=torch.int32, device=device)
    for _, _, ring_row, w, b in requests:
        wp[ring_row], cb[ring_row] = w, b
    fl = torch.zeros(RSLOTS, dtype=torch.int8, device=device)
    if flush_row is not None:
        fl[flush_row] = 1
    i32 = functools.partial(torch.tensor, dtype=torch.int32, device=device)
    return {
        "conv_state": rn(SLOTS, CONV_DIM, 3),
        "conv_win": rn(WSLOTS, CONV_DIM, window + 2),
        "h0": rn(SLOTS, V_HEADS, HEAD, HEAD, scale=0.05),
        "d_cache": rn(RSLOTS, V_HEADS, RING, HEAD, scale=0.1),
        "k_cache": rn(RSLOTS, HEADS, RING, HEAD, scale=0.09),
        "g_cache": -torch.rand(RSLOTS, V_HEADS, RING, generator=g, device=device) * 0.3,
        "dlow_cache": rn(RSLOTS, V_HEADS, RING, HEAD, scale=1e-4),
        "klow_cache": rn(RSLOTS, HEADS, RING, HEAD, scale=1e-4),
        "state_idx": i32([r[0] for r in requests]),
        "win_idx": i32([r[1] for r in requests]),
        "replay_idx": i32([r[2] for r in requests]),
        "write_pos": wp,
        "cache_base": cb,
        "is_flush": fl,
    }


def window_view(phys: torch.Tensor, window: int) -> torch.Tensor:
    """MambaPool's deduplicated conv window view of one layer's physical [wslots,
    dim, S + 2] buffer: [wslots, S, dim, 3], step t = columns t..t+2."""
    s = phys.stride()
    return phys.as_strided(
        (phys.size(0), window, phys.size(1), 3), (s[0], s[2], s[1], s[2])
    )


def reference(x, lw: dict, st: dict) -> dict:
    """SGLang's target-verify sequence (its conv, core and gated-norm kernels,
    torch BF16 GEMMs), mutating ``st``: {mixed, core, gated, out}."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
        gdn_replayssm_spec_decode,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    tokens = x.size(0)
    requests = st["state_idx"].size(0)
    window = tokens // requests
    proj = (x.float() @ lw["w_in"].float().T).to(torch.bfloat16)
    conv_in = (
        proj[:, :CONV_DIM].contiguous().view(requests, window, CONV_DIM).transpose(1, 2)
    )
    mixed = causal_conv1d_update(
        conv_in,
        st["conv_state"],
        lw["conv_w"],
        None,
        "silu",
        conv_state_indices=st["state_idx"],
        intermediate_conv_window=window_view(st["conv_win"], window),
        intermediate_state_indices=st["win_idx"],
    )
    mixed = mixed.transpose(1, 2).reshape(tokens, CONV_DIM)
    core = torch.empty(tokens, V_HEADS, HEAD, dtype=torch.bfloat16, device=x.device)
    gdn_replayssm_spec_decode(
        q=mixed[:, :KEY_DIM].contiguous().view(tokens, HEADS, HEAD),
        k=mixed[:, KEY_DIM : 2 * KEY_DIM].contiguous().view(tokens, HEADS, HEAD),
        v=mixed[:, 2 * KEY_DIM :].contiguous().view(tokens, V_HEADS, HEAD),
        a=proj[:, BA0 + V_HEADS :].contiguous(),
        b=proj[:, BA0 : BA0 + V_HEADS].contiguous(),
        A_log=lw["a_log"],
        dt_bias=lw["dt_bias"],
        checkpoint_state=st["h0"],
        d_cache=st["d_cache"],
        k_cache=st["k_cache"],
        g_cache=st["g_cache"],
        rawv_cache=st["dlow_cache"],
        rawk_cache=st["klow_cache"],
        beta_cache=None,
        out=core,
        query_start_loc=torch.arange(requests + 1, dtype=torch.int32, device=x.device)
        * window,
        ssm_state_indices=st["state_idx"],
        replay_indices=st["replay_idx"],
        write_pos=st["write_pos"],
        cache_base=st["cache_base"],
        is_flush=st["is_flush"],
        max_cache_len=RING,
        max_spec_len=window,
        scale=HEAD**-0.5,
        use_qk_l2norm_in_kernel=True,
        null_block_id=-1,
        launch_mode="verify",
    )
    gated = rms_norm_gated(
        x=core.view(-1, HEAD),
        weight=lw["norm_w"],
        bias=None,
        z=proj[:, Z0:BA0].contiguous().view(-1, HEAD),
        eps=_gdn.EPS,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="sigmoid",
    ).view(tokens, VALUE_DIM)
    out = (gated.float() @ lw["w_out"].float().T).to(torch.bfloat16)
    return {
        "mixed": mixed,
        "core": core.view(tokens, VALUE_DIM),
        "gated": gated,
        "out": out,
    }


def _errors(got, ref):
    d = got.float() - ref.float()
    return d.abs().max().item(), (d.norm() / ref.float().norm().clamp_min(1e-30)).item()


def _clone(st: dict) -> dict:
    return {k: v.clone() for k, v in st.items()}


def correctness_check(cases=None, verbose: bool = True) -> bool:
    """The kernel against ``reference`` on synthetic weights and states: the
    mixer output, the conv output and the gated norm within 1e-2 relative RMS
    (live rows), the conv state / window rows bitwise up to in_proj's BF16
    rounding, the ring records (hi + lo) within 1e-2; a second launch on fresh
    state copies: the states bitwise equal, the output bitwise at 8 rows and within
    1e-3 from 16 (out_proj's FP32 atomics sum in any order)."""
    device = torch.device("cuda")
    window = 4
    cases = cases or ((1, None), (2, None), (3, None), (4, None), (8, None), (2, 5))
    ok = True
    fold = (
        os.environ.get("Q38_GDN_FOLD", "0") == "1"
    )  # the folded output (op_acc's FP32 sums, rounded here)
    lw = synthetic_layer(3, device)
    for requests, flush_row in cases:
        reqs = REQUESTS[:requests] if requests > 1 else REQUESTS[:1]
        tokens = requests * window
        st0 = synthetic_state(11 + requests, reqs, window, device, flush_row)
        g = torch.Generator(device=device).manual_seed(5 + requests)
        x = torch.randn(tokens, HIDDEN, generator=g, device=device).to(torch.bfloat16)
        st_ref, st_k = _clone(st0), _clone(st0)
        ref = reference(x, lw, st_ref)
        out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=device)
        args = kernel_args(x, lw, st_k, out, fold)
        kern = compile_kernel(args)
        kern(*args)
        torch.cuda.synchronize()

        def result(out=out, tokens=tokens):
            return folded_output(device, tokens).to(torch.bfloat16) if fold else out

        sc = scratch(device, tokens)
        live_req = [
            i
            for i, r in enumerate(reqs)
            if r[0] >= 0 and (flush_row is None or r[2] != flush_row)
        ]
        rows = torch.tensor(
            [i * window + t for i in live_req for t in range(window)], device=device
        )
        lines = []

        def chk(name, got, want, tol, lines=lines):
            nonlocal ok
            ma, rel = _errors(got, want)
            good = rel <= tol
            ok &= good
            lines.append(
                f"  {name:12s} max {ma:.3g} rel {rel:.3g} {'ok' if good else 'FAIL'}"
            )

        chk("out", result()[rows], ref["out"][rows], 1e-2)
        chk("gated", sc["gated"].view(-1, VALUE_DIM)[rows], ref["gated"][rows], 1e-2)
        chk("mixed", sc["act"][rows, :CONV_DIM], ref["mixed"][rows], 1e-2)
        pad_rows = [
            i * window + t
            for i, r in enumerate(reqs)
            if r[0] < 0
            for t in range(window)
        ]
        if pad_rows:
            pad = result()[torch.tensor(pad_rows, device=device)]
            good = bool((pad == 0).all())
            ok &= good
            lines.append(f"  padded rows  {'zero' if good else 'NONZERO'}")
        for name in ("conv_state", "conv_win", "g_cache"):
            chk(name, st_k[name], st_ref[name], 1e-2)
        chk(
            "d hi+lo",
            st_k["d_cache"].float() + st_k["dlow_cache"].float(),
            st_ref["d_cache"].float() + st_ref["dlow_cache"].float(),
            1e-2,
        )
        chk(
            "k hi+lo",
            st_k["k_cache"].float() + st_k["klow_cache"].float(),
            st_ref["k_cache"].float() + st_ref["klow_cache"].float(),
            1e-2,
        )
        first = result().clone()
        st_k2 = _clone(st0)
        args2 = kernel_args(x, lw, st_k2, out, fold)
        kern(*args2)
        torch.cuda.synchronize()
        states_same = all(torch.equal(st_k[n], st_k2[n]) for n in st_k)
        if fold or token_tile(tokens) >= 16:
            rel = _errors(result()[rows], first[rows])[1]
            same = states_same and rel <= 1e-3
            how = f"states bitwise, out rel {rel:.2g}"
        else:
            same = states_same and torch.equal(first, result())
            how = "bitwise"
        ok &= same
        lines.append(f"  repeat       {how if same else 'DIFFERS'}")
        if verbose:
            print(
                f"B={requests} T={tokens} flush_row={flush_row}\n" + "\n".join(lines),
                flush=True,
            )
    print(f"q38_gdn check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def stock_step(x, lw: dict, st: dict):
    """SGLang's served sequence for timing: in_proj GEMM, the split copy, conv,
    core, gated norm, out_proj GEMM."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
        gdn_replayssm_spec_decode,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    tokens = x.size(0)
    requests = st["state_idx"].size(0)
    window = tokens // requests
    qsl = torch.arange(requests + 1, dtype=torch.int32, device=x.device) * window
    wv = window_view(st["conv_win"], window)
    core = torch.empty(tokens, V_HEADS, HEAD, dtype=torch.bfloat16, device=x.device)

    def step():
        proj = torch.mm(x, lw["w_in"].t())
        mixed_in = proj[:, :CONV_DIM].contiguous()
        z = proj[:, Z0:BA0].contiguous()
        b = proj[:, BA0 : BA0 + V_HEADS].contiguous()
        a = proj[:, BA0 + V_HEADS :].contiguous()
        mixed = (
            causal_conv1d_update(
                mixed_in.view(requests, window, CONV_DIM).transpose(1, 2),
                st["conv_state"],
                lw["conv_w"],
                None,
                "silu",
                conv_state_indices=st["state_idx"],
                intermediate_conv_window=wv,
                intermediate_state_indices=st["win_idx"],
            )
            .transpose(1, 2)
            .reshape(tokens, CONV_DIM)
        )
        gdn_replayssm_spec_decode(
            q=mixed[:, :KEY_DIM].view(tokens, HEADS, HEAD),
            k=mixed[:, KEY_DIM : 2 * KEY_DIM].view(tokens, HEADS, HEAD),
            v=mixed[:, 2 * KEY_DIM :].view(tokens, V_HEADS, HEAD),
            a=a,
            b=b,
            A_log=lw["a_log"],
            dt_bias=lw["dt_bias"],
            checkpoint_state=st["h0"],
            d_cache=st["d_cache"],
            k_cache=st["k_cache"],
            g_cache=st["g_cache"],
            rawv_cache=st["dlow_cache"],
            rawk_cache=st["klow_cache"],
            beta_cache=None,
            out=core,
            query_start_loc=qsl,
            ssm_state_indices=st["state_idx"],
            replay_indices=st["replay_idx"],
            write_pos=st["write_pos"],
            cache_base=st["cache_base"],
            is_flush=st["is_flush"],
            max_cache_len=RING,
            max_spec_len=window,
            scale=HEAD**-0.5,
            use_qk_l2norm_in_kernel=True,
            null_block_id=-1,
            launch_mode="verify",
        )
        gated = rms_norm_gated(
            x=core.view(-1, HEAD),
            weight=lw["norm_w"],
            bias=None,
            z=z.view(-1, HEAD),
            eps=_gdn.EPS,
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="sigmoid",
        )
        return torch.mm(gated.view(tokens, VALUE_DIM), lw["w_out"].t())

    return step


def benchmark(requests_list=(1, 2, 4, 8), verbose: bool = True) -> dict:
    """Cold-weight timing: ``LAYERS`` (default 12) distinct weight copies (116 MB
    each) back to back, ``REPS`` (default 4) times in one CUDA graph; us per layer
    (median, min), the kernel and SGLang's sequence."""
    from pretuned_kernels.megakernels.qwen3_8_tp1.hc_tp1 import graph_time

    device = torch.device("cuda")
    layers = int(os.environ.get("LAYERS", "12"))
    reps = int(os.environ.get("REPS", "4"))
    window = 4
    lws = [synthetic_layer(100 + i, device) for i in range(layers)]
    mb = (IN_ROWS * HIDDEN + HIDDEN * VALUE_DIM) * 2 / 1e6
    res = {}
    for requests in requests_list:
        reqs = [(r[0] if r[0] >= 0 else 7, *r[1:]) for r in REQUESTS[:requests]]
        tokens = requests * window
        sts = [synthetic_state(200 + i, reqs, window, device) for i in range(layers)]
        g = torch.Generator(device=device).manual_seed(5)
        x = torch.randn(tokens, HIDDEN, generator=g, device=device).to(torch.bfloat16)
        out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=device)
        launches = []
        for lw, st in zip(lws, sts, strict=True):
            args = kernel_args(
                x, lw, st, out, os.environ.get("Q38_GDN_FOLD", "0") == "1"
            )
            launches.append(functools.partial(compile_kernel(args), *args))

        def step(launches=launches):
            for launch in launches:
                launch()

        med, mn = graph_time(step, layers, reps)
        row = {"kernel": (med, mn)}
        if os.environ.get("Q38_GDN_STOCK", "1") == "1":
            stocks = [stock_step(x, lw, st) for lw, st in zip(lws, sts, strict=True)]

            def sstep(stocks=stocks):
                for s in stocks:
                    s()

            row["stock"] = graph_time(sstep, layers, reps)
        res[requests] = row
        if verbose:
            extra = (
                f"  stock med {row['stock'][0]:.2f} min {row['stock'][1]:.2f}"
                if "stock" in row
                else ""
            )
            print(
                f"KERNEL q38_gdn B={requests} T={tokens} us/layer med {med:.2f} min {mn:.2f} "
                f"(~{mb:.0f} MB -> {mb / med:.2f} TB/s){extra}",
                flush=True,
            )
    return res


def main(check_only: bool = False) -> None:
    ok = correctness_check()
    if not ok:
        raise AssertionError("q38_gdn differs from its reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
