# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) MoE sublayer as one Gluon megakernel,
with the FFN's gated-residual write and the next sublayer's read folded into
its tail (``_hc``): from the FFN input x and the streams R to R', the next
attention's input and the next write's gate logits, for a verify window of
T <= 32 rows (padded to 8, 16 or 32: the experts' token tile). It replaces
SGLang's ``Qwen2MoeSparseMoeBlock`` (router GEMM,
input quant, trtllm-gen routed experts with in-kernel routing, finalize, BF16
shared expert and its gate) and the HC boundary after it.

The model (``_moe``): BF16 router [512, 2560], top 10 renormalized; 512 NVFP4
experts (intermediate 640) in FlashInfer's trtllm-gen layout, read in place as
SGLang holds them: W13 [512, 1280, 1280] (rows [up; gate], gated-act
interleave + epilogue shuffle), W2 [512, 2560, 320] (shuffled rows), E4M3
block scales 128x4-interleaved per 128-row tile; untied gate / up alphas; BF16
shared expert (intermediate 640) times sigmoid(x . w_gate).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. router partials: experts x K chunks (the ``route_in`` image: none, the
     launch before summed the router logits into ``route_logits``; root 5's
     shared gate / up partials run here instead);
  2. input quant: FlashInfer's NVFP4 of x; the down sums zeroed;
  3. routing: one token a task, the partials summed in order (``route_in``: the
     logits read, then zeroed), top 10 by pairs; each token's picks also as a
     bitmap of 16 int32 words;
  4. / 5. the shared gate logit (x . w_gate) and the shared gate / up partials;
  6. shared SiLU(gate) * up (BF16);
  7. shared down -> gated shared output;
  8. routed W13 per (128-row tile, distinct-expert slot j): the window's j-th
     distinct expert (ascending), full K, SwiGLU, NVFP4 activation of every
     window token (the slots past the distinct count find none); the next
     read's Wd and Wu go toward L2 meanwhile;
  9. routed W2 per (fifth of the hidden, slot j): 4 tiles of 128 rows, K in 3
     steps of 256 (the activation is 768 wide: its last 128 values and scales are
     zero, and the weights' last step reads past their 640 as TMA zero fill),
     each row stored at its hidden column in the row of each token's pick;
  10. combine + the write + the next read's down, per (fifth, branch, quarter):
     the token's 10 pick rows weighted in pick order plus the gated shared output
     -> the MoE output (BF16), R' = bf16(R + s_b * out), y, the sums of squares,
     and y Wd_b^T added into the branch's down sums (FP32 atomics);
  11. / 12. the next sublayer's read (``_hc``): finalize, up.

``tail`` off (the layer before the PLE layer: the PLE MK writes its output into
the streams): the MoE output alone. The down sums' zeros, the read's prefetch
and roots 11 / 12 run no work, and root 10 only combines (branch 0's tasks).

``main()`` checks the kernel against a torch reference on synthetic weights and
times it with cold weights::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/moe_tp1.py [--check]
"""

from __future__ import annotations

import functools
import operator
import os
import sys

from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import expert_of
from pretuned_kernels.megakernels.qwen3_8_tp1 import _hc
from pretuned_kernels.megakernels.qwen3_8_tp1 import _moe
from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1
import torch

import helion
import helion.language as hl

HIDDEN = 2560
EXPERTS = 512
INTER = 640  # routed and shared intermediate
ROUTER_CHUNKS = 10
SHARED_CHUNKS = 5
W2_PARTS = (
    5  # routed W2 tasks per expert: 4 tiles of 128 rows = 512 hidden columns each
)
W13_STEPS = int(
    os.environ.get("Q38_W13_STEPS", "10")
)  # W13's K steps (10: 256 values each, 5: 512)
ACT_K = 768  # the activation's width as W2 reads it (3 K steps of 256; 640.. zero)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_moe(
    x,  # [T, 2560] bf16: the FFN input, plain loads (input quant, shared gate)
    xr,  # [T, 10, 256] bf16: the same as the router's K chunks (a distinct view)
    xs,  # [T, 5, 512] bf16: the same as the shared gate / up's K chunks
    router_w,  # [512, 10, 256] bf16
    w13,  # [512, 1280, 1280] uint8 (trtllm-gen layout)
    w13_scale,  # [512, 10 * 10, 8, 256] e4m3 (per 128-row tile and K step of 256)
    w2,  # [512, 2560, 320] uint8 (trtllm-gen layout)
    w2_scale,  # [512, 20, 40, 128] e4m3 (per 128-row tile: 10 groups of 4 scale columns, 512 bytes each)
    alpha_gate,  # [512] fp32: GEMM1 gate alpha
    alpha_up,  # [512] fp32: GEMM1 up alpha
    alpha2,  # [512] fp32: GEMM2 alpha
    sgu,  # [1280, 5, 512] bf16: shared gate_up (gate rows [0, 640))
    sdn,  # [2560, 640] bf16: shared down
    sg_w,  # [2560] bf16: shared_expert_gate
    scales,  # [2] fp32: input global scale, activation global scale
    # scratch
    router_partials,  # [8, 10, 512] fp32
    input_q,  # [T, 1280] uint8
    input_scale,  # [T, 160] e4m3
    topk_ids,  # [8, 16] int32
    topk_weights,  # [8, 16] fp32
    token_experts,  # [8, 16] int32
    activation_q,  # [10 T, T, 384] uint8: slot j = the j-th distinct expert (bytes 320.. zero)
    activation_scale,  # [10 T, T, 48] e4m3 (40.. zero)
    s_part,  # [T, 1280, 5] fp32: shared gate / up partials
    s_act,  # [T, 640] bf16
    s_gate_part,  # [8, 8] fp32: the shared gate's logit partials (5 K chunks)
    shared_out,  # [T, 2560] bf16
    routed_out,  # [5, 10, T, 512] bf16: each pick's W2 row, by (fifth of the hidden, pick)
    # the gated-residual tail: the streams, the write's gate logits, the next read
    r_c,  # [T, 20, 512] bf16: the streams in, by chunk
    qlog,  # [T, 4, 80] fp32: this write's gate logit partials
    w1,  # [4, 2560] bf16: the next read's hc_norm.weight
    w1_f,  # [10240] bf16: the same, flat
    wd_c,  # [320, 20, 512] bf16 (the L2 prefetch's)
    wu_p,  # [4, 2560, 320] bf16
    inj,  # [4, 4, 2560] bf16
    wd_q,  # [320, 20, 4, 128] bf16: Wd by (chunk, quarter)
    sq4,  # [T, 4, 20] fp32 scratch: R' sums of squares by (branch, fifth x quarter)
    d_acc,  # [T, 4, 320] fp32 scratch: y_b Wd_b^T (zeroed by root 2b, atomics)
    tvec,  # [rows, 320] bf16 scratch: the read's low-rank vector t (rows past T zero)
    moe_out,  # [T, 2560] bf16 out: the MoE output (routed + gated shared)
    r_new_c,  # [T, 20, 512] bf16 out: R'
    x_out,  # [T, 2560] bf16 out: the next sublayer's input
    qlog_out,  # [T, 4, 80] fp32 out (``inject``): the next write's gate logit partials
    inject: hl.constexpr,
    route_in: hl.constexpr = False,  # on: the router logits come in (``route_logits``), no router root
    route_logits=None,  # [rows, 512] fp32 (``route_in``): x router_w^T, summed by the launch before (zeroed here)
    tail: hl.constexpr = True,  # off: the MoE output alone (no write, no next read: the layer before the PLE layer)
) -> None:
    tokens = x.size(0)
    rows = input_q.size(
        0
    )  # the window padded to 8 / 16 / 32 rows: the experts' token tile
    assert tokens <= rows <= 32
    tail_rows = rows  # the tail's token tile: the whole window (one tile of tasks; no spills at 32 rows)
    # the shared activation's column tile (rows x cols x 8 partials: registers); 16 at 32 rows: 40 tasks, the shared
    # down's wait on them shorter
    act_cols = 1024 // rows if rows < 32 else 16
    slots = tokens * 10
    w13_steps = (
        w13_scale.size(1) // 10
    )  # W13's K steps (the scale view's: 10 = 256 values each)
    w13_view = w13.view(512, 1280, w13_steps, 1280 // w13_steps)
    input_q_groups = input_q.view(rows, 160, 8)
    input_q_steps = input_q.view(rows, w13_steps, 1280 // w13_steps)
    input_scale_steps = input_scale.view(rows, w13_steps, 160 // w13_steps)
    w2_rows = w2.view(512, 20, 128, 320)
    activation_q_groups = activation_q.view(slots, rows, 12, 4, 8)
    activation_scale_groups = activation_scale.view(slots, rows, 12, 4)
    routed_rows = routed_out.view(5, 10 * tokens, 512)
    wd_flat = wd_c.view(128, 25600)  # (prefetch rows of 50 KB)
    wu_flat = wu_p.view(128, 25600)

    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # 1. router partials. ``route_in``: the logits come in, and the shared gate / up
    # partials (root 5's work) run here instead: the first root streams through the
    # ring (with only pointer-load roots ahead of the first ring root, the shared
    # down's first ring steps read a corrupt row 0: a compiler issue).
    first_n, first_c, first_b = (1280, 5, 128) if route_in else (512, 10, 64)
    for rt_e, rt_c, rt_t in hl.tile(
        [first_n, first_c, tokens], block_size=[first_b, 1, rows]
    ):
        if route_in:
            rt_acc = hl.zeros([rt_e, rt_t], dtype=torch.float32)
            for rt_k in hl.tile(512, block_size=64):
                rt_acc = hl.dot(
                    hl.load(
                        sgu, [rt_e, rt_c.begin, rt_k], eviction_policy="evict_first"
                    ),
                    xs[rt_t, rt_c.begin, rt_k].T,
                    acc=rt_acc,
                )
            s_part[rt_t, rt_e, rt_c.begin] = rt_acc.T
        else:
            rt_acc = hl.zeros([rt_e, rt_t], dtype=torch.float32)
            for rt_k in hl.tile(256, block_size=128):
                rt_acc = hl.dot(
                    hl.load(
                        router_w,
                        [rt_e, rt_c.begin, rt_k],
                        eviction_policy="evict_first",
                    ),
                    xr[rt_t, rt_c.begin, rt_k].T,
                    acc=rt_acc,
                )
            router_partials[rt_t, rt_c, rt_e] = rt_acc.T[:, None, :]

    # 2. the routed input's NVFP4 copy (FlashInfer's arithmetic)
    for qt_row, qt_grp in hl.tile([tokens, 160], block_size=[1, 32]):
        qt_lane = hl.arange(8)[None, :]
        qt_offsets = qt_grp.index[:, None] * 16
        qt_low = x[qt_row, qt_offsets + qt_lane * 2].to(torch.float32)
        qt_high = x[qt_row, qt_offsets + qt_lane * 2 + 1].to(torch.float32)
        qt_q, qt_s = _moe.quant_input(qt_low, qt_high, hl.load(scales, [0]))
        input_q_groups[qt_row, qt_grp, :] = qt_q
        input_scale[qt_row, qt_grp] = qt_s.to(torch.float8_e4m3fn)

    # 2b. the down sums' zeros (the tail adds into them)
    for z_t in hl.tile(tokens, block_size=tail_rows):
        if tail:
            d_acc[z_t, :, :] = hl.zeros([z_t, 4, 320], dtype=torch.float32)

    # 3. routing, one token a task (padding rows pick no experts). ``route_in``: the
    # token's logits as the launch before summed them, then zeros stored in their
    # place for the next launch that sums into them (``route_logits``' contract; the
    # store's barrier orders it after the reads).
    for rk_t in hl.tile(rows, block_size=1):
        rk_tok = rk_t.begin
        rk_e = hl.arange(512)
        if route_in:
            rk_l = hl.load(route_logits, [rk_tok, rk_e])
            hl.store(route_logits, [rk_tok, rk_e], hl.zeros([512], dtype=torch.float32))
            rk_sum = rk_l
        else:
            rk_c = hl.arange(16)
            rk_p = hl.load(
                router_partials,
                [rk_tok + rk_c[:, None] * 0, rk_c[:, None], rk_e[None, :]],
                extra_mask=(rk_c < 10)[:, None],
            )
            rk_sum = torch.sum(rk_p, dim=0)
        rk_id, rk_w, rk_u = _moe.route10(
            rk_sum.to(torch.bfloat16), hl.arange(16) * 0 + rk_tok < tokens
        )
        topk_ids[rk_t, :] = rk_id[None, :]
        topk_weights[rk_t, :] = rk_w[None, :]
        token_experts[rk_t, :] = rk_u[None, :]

    # 4. the shared expert's gate logit partials: x . w_gate by K chunks of 512
    for sg_c, sg_t in hl.tile([5, tokens], block_size=[1, rows]):
        sg_cols = sg_c.begin * 512 + hl.arange(512)
        s_gate_part[sg_t, sg_c.begin] = torch.sum(
            x[sg_t, sg_cols].to(torch.float32)
            * hl.load(sg_w, [sg_cols]).to(torch.float32)[None, :],
            dim=1,
        )

    # 5. shared gate / up partials
    for sp_n, sp_c, sp_t in hl.tile([1280, 5, tokens], block_size=[128, 1, rows]):
        if not route_in:
            sp_acc = hl.zeros([sp_n, sp_t], dtype=torch.float32)
            for sp_k in hl.tile(512, block_size=64):
                sp_acc = hl.dot(
                    hl.load(
                        sgu, [sp_n, sp_c.begin, sp_k], eviction_policy="evict_first"
                    ),
                    xs[sp_t, sp_c.begin, sp_k].T,
                    acc=sp_acc,
                )
            s_part[sp_t, sp_n, sp_c.begin] = sp_acc.T

    # 6. shared SiLU(gate) * up (BF16), over the padded rows (the shared down's
    # operand: rows past T are zero)
    for sa_j, sa_t in hl.tile([640, rows], block_size=[act_cols, rows]):
        sa_lane = hl.arange(8)
        sa_live = (sa_t.index < tokens)[:, None, None] & (sa_lane < 5)[None, None, :]
        sa_g = hl.load(
            s_part,
            [
                sa_t.index[:, None, None],
                sa_j.index[None, :, None],
                sa_lane[None, None, :],
            ],
            extra_mask=sa_live,
        )
        sa_u = hl.load(
            s_part,
            [
                sa_t.index[:, None, None],
                sa_j.index[None, :, None] + 640,
                sa_lane[None, None, :],
            ],
            extra_mask=sa_live,
        )
        sa_gate = torch.sum(sa_g, dim=2).to(torch.bfloat16).to(torch.float32)
        sa_up = torch.sum(sa_u, dim=2).to(torch.bfloat16).to(torch.float32)
        s_act[sa_t, sa_j] = (sa_gate * torch.sigmoid(sa_gate) * sa_up).to(
            torch.bfloat16
        )

    # 7. shared down -> the gated shared output (padded rows)
    for sd_n, sd_t in hl.tile([2560, rows], block_size=[128, rows]):
        sd_acc = hl.zeros([sd_n, sd_t], dtype=torch.float32)
        for sd_k in hl.tile(640, block_size=64):
            sd_acc = hl.dot(
                hl.load(sdn, [sd_n, sd_k], eviction_policy="evict_first"),
                s_act[sd_t, sd_k].T,
                acc=sd_acc,
            )
        sd_lane = hl.arange(8)
        sd_logit = torch.sum(
            hl.load(
                s_gate_part,
                [sd_t.index[:, None], sd_lane[None, :]],
                extra_mask=(sd_lane < 5)[None, :],
            ),
            dim=1,
        )
        sd_gate = (
            torch.sigmoid(sd_logit.to(torch.bfloat16).to(torch.float32))
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        shared_out[sd_t, sd_n] = (
            sd_acc.T.to(torch.bfloat16).to(torch.float32) * sd_gate[:, None]
        ).to(torch.bfloat16)

    # 8. routed W13 per (row tile, distinct expert): the window's j-th distinct
    # expert (ascending ids), one 128-row tile over the full K, then the SwiGLU and
    # NVFP4 activation of its 64 intermediates for every window token (the token
    # tile spans the padded rows: no TMA box past the scratch). Tiles first: an
    # expert's 10 tiles go to 10 workers, the live slots lead.
    for p_tile, p_t, p_j in hl.tile([10, rows, slots], block_size=[1, rows, 1]):
        p_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
        p_counts = popcount(p_words)
        p_before = hl.cumsum(p_counts, dim=0) - p_counts
        p_distinct = torch.sum(p_counts)
        p_gs = hl.load(scales, [1])
        if p_j.begin < p_distinct:
            p_expert = expert_of(p_words, p_counts, p_before, p_j.begin)
            p_alpha_g = alpha_gate[p_expert]
            p_alpha_u = alpha_up[p_expert]
            p_acc = hl.zeros([128, p_t], dtype=torch.float32)
            for p_s in hl.tile(w13_steps, block_size=1):
                p_acc = hl.dot_scaled(
                    hl.load(
                        w13_view,
                        [
                            p_expert,
                            p_tile.begin * 128 + hl.arange(128),
                            p_s.begin,
                            slice(None),
                        ],
                        eviction_policy="evict_first",
                    ),
                    scale_tile(
                        hl.load(
                            w13_scale,
                            [
                                p_expert,
                                p_tile.begin * w13_steps + p_s.begin,
                                slice(None),
                                slice(None),
                            ],
                            eviction_policy="evict_first",
                        ),
                        40 // w13_steps,
                    ),
                    "e2m1",
                    input_q_steps[p_t, p_s.begin, :].T,
                    input_scale_steps[p_t, p_s.begin, :],
                    "e2m1",
                    acc=p_acc,
                    out_dtype=torch.float32,
                )
            p_packed, p_bs = _moe.routed_act(p_acc, p_alpha_u, p_alpha_g, p_gs)
            activation_q_groups[p_j.begin, p_t, p_tile.begin, :, :] = p_packed
            activation_scale_groups[p_j.begin, p_t, p_tile.begin, :] = p_bs

    # The next read's weights toward L2 while the experts stream (the tail's GEMVs
    # then read them from L2): Wd and Wu (6.5 MB each, contiguous) as 128 rows of
    # 50 KB, one bulk prefetch a row.
    for pf in hl.tile(128, block_size=4):
        if tail:
            hl.prefetch(wd_flat, [pf, slice(None)])
            hl.prefetch(wu_flat, [pf, slice(None)])

    # 9. routed W2 per (fifth, distinct expert): 128-row tiles, K in 3 steps of 256,
    # for every window token that picked the expert, stored in the token's row of
    # its pick (physical row b*32 + 8 c + m holds hidden b*32 + 4 m + c).
    for q_part, q_t, q_j in hl.tile([5, rows, slots], block_size=[1, rows, 1]):
        q_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
        q_counts = popcount(q_words)
        q_before = hl.cumsum(q_counts, dim=0) - q_counts
        q_distinct = torch.sum(q_counts)
        if q_j.begin < q_distinct:
            q_expert = expert_of(q_words, q_counts, q_before, q_j.begin)
            q_alpha = alpha2[q_expert]
            q_hits = topk_ids[q_t, :] == q_expert
            q_where = torch.sum(torch.where(q_hits, hl.arange(16)[None, :], 0), dim=1)
            q_used = (torch.sum(q_hits.to(torch.int32), dim=1) > 0) & (
                q_t.index < tokens
            )
            for q_n in hl.tile(4, block_size=1):
                q_row_tile = q_part.begin * 4 + q_n.begin
                q_acc = hl.zeros([128, q_t], dtype=torch.float32)
                # K steps of 256 (16 of the tile's 40 rows of 128 scale bytes): the
                # last reads past the 640 as TMA zero fill
                for q_g in hl.tile(40, block_size=16):
                    q_acc = hl.dot_scaled(
                        hl.load(
                            w2_rows,
                            [
                                q_expert,
                                q_row_tile,
                                slice(None),
                                q_g.begin * 8 + hl.arange(128),
                            ],
                            eviction_policy="evict_first",
                        ),
                        scale_tile(
                            hl.load(
                                w2_scale,
                                [q_expert, q_row_tile, q_g, slice(None)],
                                eviction_policy="evict_first",
                            ),
                            4,
                        ),
                        "e2m1",
                        activation_q[q_j.begin, q_t, q_g.begin * 8 + hl.arange(128)].T,
                        activation_scale[q_j.begin, q_t, q_g.begin + hl.arange(16)],
                        "e2m1",
                        acc=q_acc,
                        out_dtype=torch.float32,
                    )
                q_values = (q_acc.T * q_alpha).to(torch.bfloat16)
                q_phys = hl.arange(128)
                q_hidden = (q_phys // 32) * 32 + (q_phys % 8) * 4 + (q_phys % 32) // 8
                hl.store(
                    routed_rows,
                    [
                        q_part.begin,
                        (q_where * tokens + q_t.index)[:, None],
                        (q_n.begin * 128 + q_hidden)[None, :],
                    ],
                    q_values,
                    extra_mask=q_used[:, None],
                )

    # The tail's code toward L2 again: the experts' weight stream evicted it.
    hl.prefetch_code()
    # 10. combine + the write + the next read's down projection, per (fifth af of
    # the hidden, branch ab, quarter aq of the fifth: 128 columns): the token's 10
    # pick rows weighted in pick order plus the gated shared output -> the MoE
    # output, R' = bf16(R + s_b * out) and y = bf16(R' (1 + w_b)) of the columns,
    # their sum of squares, and y Wd_b^T over the columns added into the branch's
    # down sums (FP32 atomics: one handoff for combine, write and down). The
    # down product is a register dot (the padded window rows are N).
    for af, ab, aq, at in hl.tile([5, 4, 4, tokens], block_size=[1, 1, 1, tail_rows]):
        # (without the tail: the combine alone, branch 0's tasks)
        if tail or ab.begin == 0:
            a_chunk = ab.begin * 5 + af.begin
            a_ccol = aq.begin * 128 + hl.arange(128)
            a_cols = af.begin * 512 + a_ccol
            a_r = r_c[at, a_chunk, a_ccol].to(torch.float32)
            a_w1 = 1.0 + hl.load(w1_f, [a_chunk * 512 + a_ccol]).to(torch.float32)
            # the shared output first: it is ready long before the routed rows
            a_shared = shared_out[at, a_cols].to(torch.float32)
            a_routed = hl.zeros([at, 128], dtype=torch.float32)
            for a_k in hl.static_range(10):  # the picks, in order
                a_routed = a_routed + topk_weights[at, a_k][:, None] * routed_out[
                    af.begin, a_k, at, a_ccol
                ].to(torch.float32)
            a_moe = (a_routed.to(torch.bfloat16).to(torch.float32) + a_shared).to(
                torch.bfloat16
            )
            if ab.begin == 0:
                moe_out[at, a_cols] = a_moe
            if tail:
                a_rn = _moe.write_cols(a_chunk, at, a_r, a_moe.to(torch.float32), qlog)
                r_new_c[at, a_chunk, a_ccol] = a_rn.to(torch.bfloat16)
                sq4[at, ab.begin, af.begin * 4 + aq.begin] = torch.sum(
                    a_rn * a_rn, dim=1
                )
                a_y = (a_rn * a_w1[None, :]).to(torch.bfloat16)
                for a_n in hl.tile(320, block_size=64):
                    # Wd rows as M, the 8 window rows as N (mma.sync); from 16 rows the
                    # window rows as M (mma.sync; N=16 would be a body-issued tcgen05 per step)
                    if tail_rows == 8:
                        a_d = hl.dot(
                            hl.load(
                                wd_q,
                                [a_n, a_chunk, aq.begin, slice(None)],
                                eviction_policy="evict_first",
                            ),
                            a_y.T,
                        ).T
                    else:
                        a_d = hl.dot(
                            a_y,
                            hl.load(
                                wd_q,
                                [a_n, a_chunk, aq.begin, slice(None)],
                                eviction_policy="evict_first",
                            ).T,
                        )
                    hl.atomic_add(d_acc, [at, ab.begin, a_n], a_d)

    # 11. the next read's finalize, per 32 low-rank values: t = silu(sum_b rstd_b *
    # down_b / 4) from the branches' down sums -> ``tvec`` (BF16, the up's operand,
    # padded rows; computed once: the up tasks stream it through the ring).
    for ft, ft_t in hl.tile([320, tokens], block_size=[32, tail_rows]):
        if tail:
            f_rs = _moe.rstd4(ft_t, sq4)  # [ft_t, 4]
            f_pre = torch.sum(d_acc[ft_t, :, ft] * f_rs[:, :, None], dim=1) * 0.25
            tvec[ft_t, ft] = (f_pre * torch.sigmoid(f_pre)).to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 12. the next read's up, per 32 hidden columns (x 4 branches = 128 rows of the
    # permuted Wu): x^ of its columns (R' as stored, rstd, 1 + w) and the next write's
    # gate logit partials ahead of its dot, g = sigmoid(Wu t), x = mean_b(g_b x^_b).
    for uc, ut in hl.tile([2560, tokens], block_size=[32, tail_rows]):
        if tail:
            u_rs = _moe.rstd4(ut, sq4)  # [ut, 4]
            u_xn = _moe.normed4(r_new_c, uc, ut, w1, u_rs)  # [ut, 4, 32]
            if inject:
                qlog_out[ut, :, uc.id] = _hc.up_logits(u_xn, uc, inj)
            u_acc = hl.zeros([128, ut], dtype=torch.float32)
            for uk in hl.tile(320, block_size=64):
                u_acc = hl.dot(
                    hl.load(
                        wu_p, [slice(None), uc, uk], eviction_policy="evict_first"
                    ).reshape(128, 64),
                    tvec[ut, uk].T,
                    acc=u_acc,
                )
            x_out[ut, uc] = _moe.up_mix_rows(u_acc.T, u_xn)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(
    os.environ.get(
        "Q38_MOE_RING",
        "router_w,xr,sgu,xs,w13_view,w13_scale,input_q_steps,input_scale_steps,w2_rows,w2_scale,"
        "activation_q,activation_scale,sdn,s_act,wd_q,wu_p,tvec",
    ).split(",")
)


def mk_config(bound, pipe: int = 3) -> helion.Config:
    """The dot operands of ``RING_LOADS`` through the TMA ring, every other access
    by pointer; one persistent CTA per SM claiming tasks root by root; the ring
    roots and their loops warp-specialized."""
    pipe = int(os.environ.get("Q38_MOE_PIPE", pipe))
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=int(os.environ.get("Q38_MOE_STAGES", "5")),
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        # The body's cp.async pipelines (the up task's down-sum loads, the only
        # pointer loads feeding a dot) ``pipe`` deep (Q38_MOE_PIPE): 3 at 8 rows, 1
        # (none) at 16-32 rows, where their tiles would crowd out the TMA ring.
        range_num_stages=[pipe] * len(bound.config_spec.range_num_stages),
    )


def padded_rows(tokens: int) -> int:
    """The window's token tile: T padded to 8, 16 or 32 rows (the routing tables,
    the NVFP4 input, the activations and the shared rows have that many; rows past
    T stay zero / pick no expert)."""
    assert 1 <= tokens <= 32, tokens
    return 8 if tokens <= 8 else 16 if tokens <= 16 else 32


def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """``_scratch`` of the device with its index (``cuda`` and ``cuda:0`` are one set)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens)


@functools.cache
def _scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The MoE part's scratch on ``device`` for ``tokens`` rows (one set shared by
    every launch). The activation's columns past the experts' 640 (W2's last K
    step) stay zero: no launch writes them."""
    f32, u8, e4m3, bf16 = (
        torch.float32,
        torch.uint8,
        torch.float8_e4m3fn,
        torch.bfloat16,
    )

    def z(*shape: int, dtype=f32):
        return torch.zeros(*shape, device=device, dtype=dtype)

    slots = tokens * _moe.TOP_K
    rows = padded_rows(tokens)
    return {
        "router_partials": z(rows, ROUTER_CHUNKS, EXPERTS),
        "input_q": z(rows, HIDDEN // 2, dtype=u8),
        "input_scale": z(rows, HIDDEN // 16, dtype=e4m3),
        "topk_ids": z(rows, _moe.PICK_LANES, dtype=torch.int32),
        "topk_weights": z(rows, _moe.PICK_LANES),
        "token_experts": z(rows, _moe.WORDS, dtype=torch.int32),
        "activation_q": z(slots, rows, ACT_K // 2, dtype=u8),
        "activation_scale": z(slots, rows, ACT_K // 16, dtype=e4m3),
        "s_part": z(tokens, 2 * INTER, SHARED_CHUNKS),
        "s_act": z(rows, INTER, dtype=bf16),
        "s_gate_part": z(rows, 8),
        "shared_out": z(rows, HIDDEN, dtype=bf16),
        "routed_out": z(W2_PARTS, _moe.TOP_K, tokens, HIDDEN // W2_PARTS, dtype=bf16),
        "sq4": z(tokens, _hc.BRANCHES, 20),
        "d_acc": z(tokens, _hc.BRANCHES, _hc.LOWRANK),
        "tvec": z(rows, _hc.LOWRANK, dtype=bf16),
        "route_logits": z(rows, EXPERTS),
    }


def route_logits(device: torch.device, tokens: int) -> torch.Tensor:
    """The router logits [rows, 512] FP32 a ``route_in`` launch reads (``scratch``'s).
    Contract: zero between launches. The launch before (hc_tp1's ``route`` image, the
    FFN read) adds x router_w^T into rows [0, T); this kernel's routing reads them and
    stores zeros back. A producer launch not followed by its ``route_in`` consumer must
    zero the buffer itself."""
    return scratch(device, tokens)["route_logits"]


SCRATCH_ORDER = (
    "router_partials",
    "input_q",
    "input_scale",
    "topk_ids",
    "topk_weights",
    "token_experts",
    "activation_q",
    "activation_scale",
    "s_part",
    "s_act",
    "s_gate_part",
    "shared_out",
    "routed_out",
)


def prepared_weights(w: dict) -> dict:
    """The kernel's operands of one layer's MoE (``w``: SGLang's processed tensors
    of ``Qwen2MoeSparseMoeBlock`` with the FlashInfer trtllm-gen NVFP4 runner:
    ``w13`` [512, 1280, 1280] uint8, ``w13s`` [512, 1280, 160] e4m3 (swizzled),
    ``w2`` [512, 2560, 320] uint8, ``w2s`` [512, 2560, 40] e4m3 (swizzled),
    ``alpha_gate`` / ``alpha_up`` / ``alpha2`` [512] fp32 (g1_alphas,
    g1_alphas_up, g2_alphas), ``in_global`` / ``act_global`` (w13 / w2
    input_scale_quant), the BF16 ``router`` [512, 2560], shared ``sgu`` [1280,
    2560] (gate rows first), ``sdn`` [2560, 640], ``sg`` [1, 2560]): views of the
    same memory and the two global scales in one vector."""
    E, H, N = EXPERTS, HIDDEN, INTER
    return {
        "router": w["router"].view(E, ROUTER_CHUNKS, H // ROUTER_CHUNKS),
        "w13": w["w13"].view(torch.uint8).view(E, 2 * N, H // 2),
        "w13s": w["w13s"]
        .view(torch.float8_e4m3fn)
        .view(E, (2 * N // 128) * W13_STEPS, 80 // W13_STEPS, 256),
        "w2": w["w2"].view(torch.uint8).view(E, H, N // 2),
        "w2s": w["w2s"].view(torch.float8_e4m3fn).view(E, H // 128, N // 16, 128),
        "alpha_gate": w["alpha_gate"].float().contiguous(),
        "alpha_up": w["alpha_up"].float().contiguous(),
        "alpha2": w["alpha2"].float().contiguous(),
        "sgu": w["sgu"].view(2 * N, SHARED_CHUNKS, H // SHARED_CHUNKS),
        "sdn": w["sdn"],
        "sg": w["sg"].reshape(H),
        "scales": torch.stack([w["in_global"].reshape(()), w["act_global"].reshape(())])
        .float()
        .contiguous(),
    }


def kernel_args(
    x, r, qlog, mw, hw, outs, inject=True, route_in=False, tail=True
) -> tuple:
    """``q38_moe``'s arguments: the FFN input ``x`` [T, 2560] BF16, the streams ``r``
    [T, 10240] BF16 and this write's gate logit partials ``qlog`` [T, 4, 80], the
    MoE's prepared weights ``mw`` (``prepared_weights``), the next read's ``hw``
    (``_hc.prepared``), ``outs`` = (moe_out, r_new, x_out, qlog_out)
    (``new_outputs``). ``route_in``: the router logits of x come in ``route_logits``
    (summed by the launch before, see its contract). ``tail`` off: the MoE output
    alone (``r`` / ``qlog`` / ``hw`` are read for their shapes only)."""
    assert tail or not route_in
    tokens = x.size(0)
    sc = scratch(x.device, tokens)
    chunks = (tokens, _hc.CHUNKS, _hc.CHUNK_K)
    return (
        x,
        x.view(tokens, ROUTER_CHUNKS, HIDDEN // ROUTER_CHUNKS),
        x.view(tokens, SHARED_CHUNKS, HIDDEN // SHARED_CHUNKS),
        mw["router"],
        mw["w13"],
        mw["w13s"],
        mw["w2"],
        mw["w2s"],
        mw["alpha_gate"],
        mw["alpha_up"],
        mw["alpha2"],
        mw["sgu"],
        mw["sdn"],
        mw["sg"],
        mw["scales"],
        *(sc[n] for n in SCRATCH_ORDER),
        r.view(chunks),
        qlog,
        hw["w1"],
        hw["w1"].view(-1),
        hw["wd"],
        hw["wu"],
        hw["inj"],
        hw["wd"].view(_hc.LOWRANK, _hc.CHUNKS, 4, _hc.CHUNK_K // 4),
        sc["sq4"],
        sc["d_acc"],
        sc["tvec"],
        outs[0],
        outs[1].view(chunks),
        outs[2],
        outs[3],
        bool(inject),
        *((True, sc["route_logits"]) if route_in else ()),
        *(() if tail else (False, None, False)),
    )


def new_outputs(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(moe_out [T, 2560] BF16, r_new [T, 10240] BF16, x_out [T, 2560] BF16, qlog_out
    [T, 4, 80] FP32)."""
    tokens = x.size(0)
    return (
        x.new_empty(tokens, HIDDEN),
        x.new_empty(tokens, _hc.BRANCHES * HIDDEN),
        x.new_empty(tokens, HIDDEN),
        x.new_empty(tokens, _hc.BRANCHES, _hc.UP_TASKS, dtype=torch.float32),
    )


def _mk_config_wide(bound) -> helion.Config:
    return mk_config(bound, pipe=int(os.environ.get("Q38_MOE_PIPE_WIDE", "2")))


def compile_kernel(args: tuple):
    """``q38_moe`` compiled for ``args`` (once per binding)."""
    return compiled(
        q38_moe, mk_config if args[0].size(0) <= 8 else _mk_config_wide, args
    )


# ---------------------------------------------------------------- check and timing


def synthetic(seed: int, device, logical: bool = True) -> dict:
    """One layer's MoE weights at the checkpoint's magnitudes, SGLang's processed
    form (``prepared_weights``' keys) plus, with ``logical``, the experts in the
    logical ModelOpt layout (``w13_log`` rows [gate; up], ``w13s_log``, ``w2_log``,
    ``w2s_log``) for the reference."""
    from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import _row_maps
    from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import swizzle_scales

    g = torch.Generator(device=device).manual_seed(seed)
    E, H, N = EXPERTS, HIDDEN, INTER

    def rand_bytes(*size: int):
        return torch.randint(
            0, 256, size, generator=g, device=device, dtype=torch.uint8
        )

    def rand_scales(*size: int):
        v = torch.exp2(torch.randint(-3, 0, size, generator=g, device=device).float())
        v = v * (1 + torch.randint(0, 8, size, generator=g, device=device).float() / 8)
        return v.to(torch.float8_e4m3fn)

    def rn(*size: int, scale):
        return (torch.randn(*size, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    w13_log = rand_bytes(E, 2 * N, H // 2)
    w13s_log = rand_scales(E, 2 * N, H // 16)
    w2_log = rand_bytes(E, H, N // 2)
    w2s_log = rand_scales(E, H, N // 16)
    phys13, phys2 = _row_maps(device, N, H)
    upgate = torch.cat((w13_log[:, N:], w13_log[:, :N]), dim=1)
    upgate_s = torch.cat((w13s_log[:, N:], w13s_log[:, :N]), dim=1)
    in_global = torch.tensor([64.0], device=device)
    act_global = torch.tensor([64.0], device=device)
    w = {
        "w13": upgate[:, phys13].contiguous(),
        "w13s": swizzle_scales(upgate_s[:, phys13].contiguous()),
        "w2": w2_log[:, phys2].contiguous(),
        "w2s": swizzle_scales(w2s_log[:, phys2].contiguous()),
        "alpha_gate": (torch.rand(E, generator=g, device=device) * 0.5 + 0.75)
        / (64.0 * 64),
        "alpha_up": (torch.rand(E, generator=g, device=device) * 0.5 + 0.75)
        / (64.0 * 64),
        "alpha2": (torch.rand(E, generator=g, device=device) * 0.5 + 0.75)
        / (64.0 * 16),
        "in_global": in_global,
        "act_global": act_global,
        "router": rn(E, H, scale=0.02),
        "sgu": rn(2 * N, H, scale=0.02),
        "sdn": rn(H, N, scale=0.04),
        "sg": rn(1, H, scale=0.02),
    }
    if logical:
        w.update(w13_log=w13_log, w13s_log=w13s_log, w2_log=w2_log, w2s_log=w2s_log)
    return w


def reference(x, w, input_q, input_scale):
    """FP32 torch MoE on the logical weights (``synthetic``): (output [T, 2560], top-k
    ids [T, 10], the per-pick W2 rows [T, 10, 2560] BF16 in id order, the gated
    shared output [T, 2560]). W13 reads the kernel's NVFP4 input (``input_q`` /
    ``input_scale``); the activations are NVFP4 by exact division."""
    from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import _nvfp4_quant
    from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import e2m1_decode

    N, K = INTER, _moe.TOP_K
    T = x.shape[0]
    xf = x.float()
    logits = (xf @ w["router"].float().T).to(torch.bfloat16).float()
    vals, ids = torch.sort(logits, dim=-1, descending=True, stable=True)
    ids, wts = ids[:, :K], torch.softmax(vals[:, :K], dim=-1)
    gin, gact = w["in_global"].item(), w["act_global"].item()
    xq = e2m1_decode(input_q) * input_scale.float().repeat_interleave(16, 1) / gin
    rows = torch.zeros(T, K, HIDDEN, device=x.device)
    routed = torch.zeros(T, HIDDEN, device=x.device)
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k])
            w13 = e2m1_decode(w["w13_log"][e]) * w["w13s_log"][
                e
            ].float().repeat_interleave(16, 1)
            h = w13 @ xq[t] * gin  # the alphas carry 1 / (input global * weight global)
            gate, up = h[:N] * w["alpha_gate"][e], h[N:] * w["alpha_up"][e]
            act = gate * torch.sigmoid(gate) * up
            aq = _nvfp4_quant(act[None], gact, act[None] * gact)[0] / gact
            w2 = e2m1_decode(w["w2_log"][e]) * w["w2s_log"][
                e
            ].float().repeat_interleave(16, 1)
            y = (w2 @ aq * gact * w["alpha2"][e]).to(torch.bfloat16).float()
            rows[t, k] = y
            routed[t] += wts[t, k] * y
    h = xf @ w["sgu"].float().T
    a = (
        (
            torch.nn.functional.silu(h[:, :N].bfloat16().float())
            * h[:, N:].bfloat16().float()
        )
        .bfloat16()
        .float()
    )
    sh = (a @ w["sdn"].float().T).bfloat16().float()
    gate = (
        torch.sigmoid((xf @ w["sg"].float().reshape(-1)).bfloat16().float())
        .bfloat16()
        .float()
    )
    shared = (sh * gate[:, None]).bfloat16().float()
    return routed.bfloat16().float() + shared, ids, rows, shared


def window(tokens: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(tokens, HIDDEN, generator=g, device=device) * 2).to(
        torch.bfloat16
    )


def _errors(got, ref):
    d = got.float() - ref.float()
    return d.abs().max().item(), (d.norm() / ref.float().norm().clamp_min(1e-30)).item()


def correctness_check(tokens_list=(1, 4, 12, 32), verbose: bool = True) -> bool:
    """Against ``reference`` on synthetic weights: the top-10 ids as sets, each
    pick's W2 row, the shared output and the MoE output within 2e-2 relative RMS;
    the HC tail (R', x, the next gates) against ``hc_tp1.reference`` on the kernel's
    own MoE output within 1e-2; a second launch, and once more with the scratch and
    outputs NaN (but the activation's zero columns): the MoE output and R' bitwise
    equal, x and the gates within 1e-2 (FP32 atomics: summation order). The
    ``route_in`` image: the logits fed as x router_w^T (FP32) before each launch,
    the same checks, and the logits buffer zero after each launch. The tail-less
    image: the ids and the MoE output, and a second launch bitwise."""
    device = torch.device("cuda")
    ok = True
    w = synthetic(11, device)
    mw = prepared_weights(w)
    for tokens in tokens_list:
        for inject, route_in in ((True, False), (False, False), (True, True)):
            hwr = hc_tp1.synthetic(7 + tokens, device)
            if not inject:
                hwr = {k: v for k, v in hwr.items() if k != "inject"}
            hw = _hc.prepared(hwr)
            x = window(tokens, 3 + tokens, device)
            g = torch.Generator(device=device).manual_seed(5)
            r = (torch.randn(tokens, 4 * HIDDEN, generator=g, device=device) * 4).to(
                torch.bfloat16
            )
            qlog = hc_tp1.random_qlog(tokens, 17, device)
            outs = new_outputs(x)
            args = kernel_args(x, r, qlog, mw, hw, outs, inject, route_in)
            kern = compile_kernel(args)
            sc = scratch(device, tokens)
            logits = x.float() @ w["router"].float().t()

            def launch(
                kern=kern,
                args=args,
                route_in=route_in,
                sc=sc,
                logits=logits,
                tokens=tokens,
            ):
                # (route_in: the logits fed first; True when the launch left them zero)
                if route_in:
                    sc["route_logits"].zero_()
                    sc["route_logits"][:tokens] = logits
                kern(*args)
                torch.cuda.synchronize()
                return not route_in or not bool(sc["route_logits"].any())

            zeroed = launch()
            ref, ids, rows_ref, shared_ref = reference(
                x, w, sc["input_q"][:tokens], sc["input_scale"][:tokens]
            )
            got_ids = sc["topk_ids"][:tokens, : _moe.TOP_K].long()
            rows = [f"  distinct experts {len(set(got_ids.flatten().tolist()))}"]
            same_ids = torch.equal(got_ids.sort(-1).values, ids.sort(-1).values)
            rows.append(f"  top-k ids {'equal' if same_ids else 'DIFFER'}")
            ok &= same_ids
            # each pick's W2 row: [fifth, pick, T, 512] -> [T, pick, 2560], matched by expert
            got_rows = (
                sc["routed_out"]
                .permute(2, 1, 0, 3)
                .reshape(tokens, _moe.TOP_K, HIDDEN)
                .float()
            )
            order = got_ids.argsort(-1)[..., None].expand(-1, -1, HIDDEN)
            exp_rows = rows_ref.gather(
                1, ids.argsort(-1)[..., None].expand(-1, -1, HIDDEN)
            )
            for label, got, exp, tol in (
                ("routed rows", got_rows.gather(1, order), exp_rows, 2e-2),
                ("shared out", sc["shared_out"][:tokens], shared_ref, 2e-2),
                ("moe out", outs[0], ref, 2e-2),
            ):
                ma, rel = _errors(got, exp)
                rows.append(f"  {label:12s} max {ma:.3g} rel {rel:.3g}")
                ok &= rel <= tol
            rr, xr, gr = hc_tp1.reference(
                r, outs[0], _hc.gates_reference(qlog), hwr, True
            )
            checks = [("r_new", outs[1], rr), ("x", outs[2], xr)]
            if inject:
                checks.append(("gates", _hc.gates_reference(outs[3]), gr))
            for label, got, exp in checks:
                ma, rel = _errors(got, exp)
                rows.append(f"  {label:12s} max {ma:.3g} rel {rel:.3g}")
                ok &= rel <= 1e-2
            written = [0, 1, 2] + ([3] if inject else [])
            first = [o.clone() for o in outs]

            def rerun_ok(label, first=first, outs=outs, written=written, rows=rows):
                # the MoE output and R' bitwise; the read's x and gate logits come
                # through FP32 atomics (the down sums): their order may differ
                exact = all(torch.equal(first[i], outs[i]) for i in (0, 1))
                drift = max(
                    (_errors(outs[i], first[i])[1] for i in written if i >= 2),
                    default=0.0,
                )
                rows.append(
                    f"  {label}: moe/R' {'bitwise' if exact else 'DIFFER'}, x/gates drift rel {drift:.2g}"
                )
                return exact and drift <= 1e-2

            zeroed &= launch()
            same = rerun_ok("repeat")
            act = (
                sc["activation_q"][..., : INTER // 2],
                sc["activation_scale"][..., : INTER // 16],
            )
            for buf in [
                *(v for k, v in sc.items() if not k.startswith("activation")),
                *act,
                *_hc.scratch(device, tokens).values(),
                *outs,
            ]:
                if buf.dtype.is_floating_point and buf.element_size() > 1:
                    buf.fill_(float("nan"))
                else:
                    buf.view(torch.uint8).fill_(255)
            zeroed &= launch()
            nan_ok = rerun_ok("NaN scratch")
            ok &= same and nan_ok
            if route_in:
                rows.append(
                    f"  route logits {'zeroed' if zeroed else 'NOT ZEROED'} after each launch"
                )
                ok &= zeroed
            if verbose:
                print(
                    f"T={tokens} inject={inject} route_in={route_in}\n"
                    + "\n".join(rows),
                    flush=True,
                )
        # the tail-less image (the layer before the PLE layer): the MoE output alone
        hw = _hc.prepared(hc_tp1.synthetic(7 + tokens, device))
        x = window(tokens, 3 + tokens, device)
        r = torch.zeros(tokens, 4 * HIDDEN, dtype=torch.bfloat16, device=device)
        qlog = hc_tp1.random_qlog(tokens, 17, device)
        outs = new_outputs(x)
        args = kernel_args(x, r, qlog, mw, hw, outs, True, tail=False)
        kern = compile_kernel(args)
        sc = scratch(device, tokens)
        kern(*args)
        torch.cuda.synchronize()
        ref, ids, _, _ = reference(
            x, w, sc["input_q"][:tokens], sc["input_scale"][:tokens]
        )
        got_ids = sc["topk_ids"][:tokens, : _moe.TOP_K].long()
        same_ids = torch.equal(got_ids.sort(-1).values, ids.sort(-1).values)
        ma, rel = _errors(outs[0], ref)
        first = outs[0].clone()
        kern(*args)
        torch.cuda.synchronize()
        same = torch.equal(first, outs[0])
        ok &= same_ids and rel <= 2e-2 and same
        if verbose:
            print(
                f"T={tokens} tail=False\n  top-k ids {'equal' if same_ids else 'DIFFER'}\n"
                f"  moe out      max {ma:.3g} rel {rel:.3g}\n"
                f"  repeat {'bitwise' if same else 'DIFFER'}",
                flush=True,
            )
    print(f"q38_moe check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark(tokens_list=(4, 8), verbose: bool = True) -> dict:
    """Cold-weight timing: ``LAYERS`` (default 8) distinct weight copies (about 1.4 GB
    each) back to back, ``REPS`` (default 4) times in one CUDA graph; us per launch
    (median, min) and the windows' distinct experts."""
    device = torch.device("cuda")
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    mws = [
        prepared_weights(synthetic(100 + i, device, logical=False))
        for i in range(layers)
    ]
    hws = [_hc.prepared(hc_tp1.synthetic(200 + i, device)) for i in range(layers)]
    torch.cuda.empty_cache()
    res = {}
    for tokens in tokens_list:
        x = window(tokens, 9, device)
        g = torch.Generator(device=device).manual_seed(5)
        r = (torch.randn(tokens, 4 * HIDDEN, generator=g, device=device) * 4).to(
            torch.bfloat16
        )
        qlog = hc_tp1.random_qlog(tokens, 13, device)
        outs = new_outputs(x)
        launches, distinct = [], []
        for mw, hw in zip(mws, hws, strict=True):
            args = kernel_args(x, r, qlog, mw, hw, outs)
            launch = functools.partial(compile_kernel(args), *args)
            launch()
            torch.cuda.synchronize()
            ids = scratch(device, tokens)["topk_ids"][:tokens, : _moe.TOP_K]
            distinct.append(len(set(ids.flatten().tolist())))
            launches.append(launch)

        def step(launches=launches):
            for launch in launches:
                launch()

        med, mn = hc_tp1.graph_time(step, layers, reps)
        res[tokens] = (med, mn)
        d = sum(distinct) / len(distinct)
        mb = (
            d * (2 * INTER * HIDDEN // 2 * 1.125 + HIDDEN * INTER // 2 * 1.125)
            + 3 * INTER * HIDDEN * 2
            + EXPERTS * HIDDEN * 2
            + 2 * 320 * 10240 * 2
        ) / 1e6
        if verbose:
            print(
                f"KERNEL q38_moe T={tokens} distinct {d:.1f} us/launch med {med:.2f} min {mn:.2f} "
                f"(~{mb:.0f} MB -> {mb / med:.2f} TB/s)",
                flush=True,
            )
    return res


def main(check_only: bool = False) -> None:
    ok = correctness_check()
    if not ok:
        raise AssertionError("q38_moe differs from its reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
