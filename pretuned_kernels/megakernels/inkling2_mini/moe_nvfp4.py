"""Inkling-2-Mini router + routed experts (NVFP4 layers 0-19) on one GPU as one Helion megakernel, batch-1 verify
window of T = 8 rows, on SGLang's TP1 layouts: expert weights in checkpoint row order (W13 rows gate 2i / up 2i+1),
block scales in CUTLASS's 128 x 4 swizzled atoms (swizzle_blockscale), all 128 experts local.

Stock (SGLang Inkling2MoE, T <= 32 verify, ep_size 1): Inkling2Gate (linear_k_group_partials + route_topk: sigmoid +
bias stable top-8, logsigmoid-renormalized weights x route_scale), route_metadata, routed_quant quantize
(four-over-six NVFP4 of each routed token row), routed_swap_matmul GEMM1 (W13), swiglu_quantize_routed (scale,
bf16 gate/up, capped SwiGLU x gamma, bf16, four-over-six), GEMM2 (W2), routed_rows (scale, bf16 rows); the layer's
routed_sconv_epilogue then sums each token's rows, convolves and adds the residual. Here C does that epilogue.

Roots (H = 2304, I = 1152; S = 64 expert slots: slot j is the j-th distinct expert (ascending); tasks past the
distinct count do nothing):
    G1  (router K step of 128 columns) -> fp32 logit partials                                     [18]
    G2  token -> biased-sigmoid stable top-8 ids and their renormalized weights (gammas)          [T]
    Q   (token, 256 columns) -> four-over-six NVFP4 x                                             [T x 9]
    R1  (128-row W13 tile, slot) -> the tile's 64 bf16 SwiGLU columns of the token rows (h)       [18 x S]
    Z   (slot, token) -> four-over-six NVFP4 of the token's h row (zq, zs, z_amax)               [S x T]
    R2  (128-row W2 tile, slot) -> bf16 routed rows of the tokens routing to the slot's expert    [18 x S]
    C   (token, 256 columns) -> combine + mlp_sconv (verify window) + residual -> out              [T x 9]
Token rows pad to 16 (dot_scaled needs N >= 16).
"""

from __future__ import annotations

from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import distinct_table
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import expert_of
from pretuned_kernels.megakernels.inkling2_small._common import E4M3
from pretuned_kernels.megakernels.inkling2_small._common import _renorm
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.inkling2_small._common import _select
from pretuned_kernels.megakernels.inkling2_small._fp4 import capped_swiglu
from pretuned_kernels.megakernels.inkling2_small._fp4 import quant46
from pretuned_kernels.megakernels.inkling2_small._fp4 import quant46s
from pretuned_kernels.megakernels.inkling2_small._fp4 import rcp_rn
import torch

import helion.language as hl


def _ink_mini_moe_nvfp4(
    x: torch.Tensor,  # [T, H] bf16: the MoE input (mlp_norm output)
    gate_w: torch.Tensor,  # [H/128, 128, 128] bf16 view of the router weight [N = 128, H]: (K step, expert, k)
    gate_b: torch.Tensor,  # [N] fp32 router bias
    logit_part: torch.Tensor,  # [G, R, N] fp32 workspace: router logit K-part partials
    ids: torch.Tensor,  # [T * K] int32 out: expert ids, token-major
    gammas: torch.Tensor,  # [T * K] fp32 out: routing weights (route_scale applied)
    w13f: torch.Tensor,  # [E, 2I/128, 128, H/2] uint8 view: e2m1x2 W13 rows, gate (2i) / up (2i+1)
    w13sf: torch.Tensor,  # [E, 2I/128, H/16*128/256, 256] uint8 view of the swizzled E4M3 scales (a tile's atoms)
    w13_amax: torch.Tensor,  # [E] fp32
    w13_den: torch.Tensor,  # [1] fp32
    w2f: torch.Tensor,  # [E, H/128, 128, I/2] uint8 view: e2m1x2 W2 rows
    w2sf: torch.Tensor,  # [E, H/128, I/16*128/256, 256] uint8 view of the swizzled scales (one tile's atoms)
    w2_amax: torch.Tensor,  # [E] fp32
    w2_den: torch.Tensor,  # [1] fp32
    xqf: torch.Tensor,  # [R, H/2] uint8 workspace (R = 16 token rows)
    xsf: torch.Tensor,  # [R, H/16] uint8
    x_amax: torch.Tensor,  # [R] fp32
    h: torch.Tensor,  # [S, 2I/128, T, 64] bf16: token rows of the SwiGLU columns, a block per R1 task
    zqf: torch.Tensor,  # [S, R, I/2] uint8
    zsf: torch.Tensor,  # [S, R, I/16 + 8] uint8 (rows padded to 80 bytes: TMA strides are 16-byte multiples)
    z_amax: torch.Tensor,  # [S, R] fp32
    rows_out: torch.Tensor,  # [T * K, H] bf16 workspace: the routed rows
    attention: torch.Tensor,  # [T, H] bf16: the layer's attention output (after attn_sconv)
    partial: torch.Tensor,  # [T, H] bf16: the residual partial before this layer (zeros at a block boundary)
    conv_w: torch.Tensor,  # [H, W] bf16: mlp_sconv weight (W = 4 taps)
    conv_cache: torch.Tensor,  # [slots, W - 1, H] bf16: mlp_sconv's conv-state stream of this layer
    conv_slot: torch.Tensor,  # [1] int64: the request's conv-state slot
    conv_mask: torch.Tensor,  # [1] bool: whether the request has a conv-state slot
    window: torch.Tensor,  # [B, T, W - 1, H] bf16 out: each verify row's conv window (the commit's input)
    out: torch.Tensor,  # [T, H] bf16 out: partial + attention + mlp_sconv(combined routed rows) (the next partial)
    gate_cap: hl.constexpr,
    up_cap: hl.constexpr,
    route_scale: hl.constexpr,
) -> torch.Tensor:
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(gate_w.size())
    hl.specialize(gate_w.stride())
    hl.specialize(gate_b.size())
    hl.specialize(gate_b.stride())
    hl.specialize(logit_part.size())
    hl.specialize(logit_part.stride())
    hl.specialize(ids.size())
    hl.specialize(ids.stride())
    hl.specialize(gammas.size())
    hl.specialize(gammas.stride())
    hl.specialize(w13f.size())
    hl.specialize(w13f.stride())
    hl.specialize(w13sf.size())
    hl.specialize(w13sf.stride())
    hl.specialize(w13_amax.size())
    hl.specialize(w13_amax.stride())
    hl.specialize(w13_den.size())
    hl.specialize(w13_den.stride())
    hl.specialize(w2f.size())
    hl.specialize(w2f.stride())
    hl.specialize(w2sf.size())
    hl.specialize(w2sf.stride())
    hl.specialize(w2_amax.size())
    hl.specialize(w2_amax.stride())
    hl.specialize(w2_den.size())
    hl.specialize(w2_den.stride())
    hl.specialize(xqf.size())
    hl.specialize(xqf.stride())
    hl.specialize(xsf.size())
    hl.specialize(xsf.stride())
    hl.specialize(x_amax.size())
    hl.specialize(x_amax.stride())
    hl.specialize(h.size())
    hl.specialize(h.stride())
    hl.specialize(zqf.size())
    hl.specialize(zqf.stride())
    hl.specialize(zsf.size())
    hl.specialize(zsf.stride())
    hl.specialize(z_amax.size())
    hl.specialize(z_amax.stride())
    hl.specialize(rows_out.size())
    hl.specialize(rows_out.stride())
    hl.specialize(attention.size())
    hl.specialize(attention.stride())
    hl.specialize(partial.size())
    hl.specialize(partial.stride())
    hl.specialize(conv_w.size())
    hl.specialize(conv_w.stride())
    hl.specialize(conv_cache.size())
    hl.specialize(conv_cache.stride())
    hl.specialize(window.size())
    hl.specialize(window.stride())
    hl.specialize(out.size())
    hl.specialize(out.stride())
    hidden = x.size(1)
    t13 = w13f.size(1)  # 128-row W13 tiles
    q_chunks = hidden // 256  # Q's 256-value chunks
    t2 = w2f.size(1)  # 128-row W2 tiles
    pairs = ids.size(0)
    topk = 8
    tokens = pairs // topk
    g_steps = gate_w.size(0)
    router_n = gate_w.size(1)
    rows = xqf.size(0)
    assert rows == 2 * tokens, "the MMA pads T = 8 token rows to 16"
    slots = h.size(0)
    taps = conv_w.size(1)
    conv_scale = (taps + 1) ** -0.5
    # Z's flat view of h (made here: an aliasing argument would hide R1 -> Z from the scheduler)
    hflat = h.view(slots, h.size(1) * h.size(2) * h.size(3))

    # The code outgrows the launch prefetch and weights streamed between launches evict it from L2. The launch
    # overlaps the previous kernel's tail (PDL); x is its output.
    hl.prefetch_code()
    hl.pdl_wait()

    # G1. Stock: Inkling2Gate's linear_k_group_partials (bf16 x bf16 -> fp32 router logits by K part). One 128-wide K
    # step a task: no K loop for the software pipeline to stage (its gate_w tiles would take num_stages x 32 KB of
    # shared memory beside the ring).
    for g_s in hl.tile(g_steps, block_size=1):
        g_lhs = gate_w[g_s.begin, :, :]
        g_r = hl.arange(rows)
        g_rhs = hl.load(
            x,
            [g_r[:, None], (g_s.begin * 128 + hl.arange(128))[None, :]],
            extra_mask=(g_r < tokens)[:, None],
        )
        g_acc = hl.dot(g_lhs, g_rhs.permute(1, 0), out_dtype=torch.float32)
        logit_part[g_s.begin, :, :] = g_acc.permute(1, 0)

    # G2. Stock: route_topk (K parts summed in order, biased sigmoid, stable top-8 by key desc / id asc) and its
    # logsigmoid-renormalized weights x route_scale.
    for g2_t in hl.tile(tokens, block_size=1):
        logits = torch.sum(logit_part[:, g2_t.begin, :], dim=0)
        bias = gate_b[hl.arange(router_n)]
        sel = _select(logits, bias, router_n, router_n)
        ids[g2_t.begin * topk + hl.arange(topk)] = sel
        gammas[g2_t.begin * topk + hl.arange(topk)] = _renorm(
            logits, sel, router_n, route_scale
        )

    # Q. Stock: routed_quant quantize (four-over-six NVFP4 of each token row, row amax over the full row); one task
    # per (token row, 256-column chunk = one R1 K step).
    for q_t, q_c in hl.tile([tokens, q_chunks], block_size=[1, 1]):
        xrow = x[q_t.begin, :].to(torch.float32)
        amax = torch.amax(torch.abs(xrow), dim=-1) + hl.zeros([1], dtype=torch.float32)
        xc = x[q_t.begin, q_c.begin * 256 + hl.arange(256)].to(torch.float32)
        packed, scale = quant46(xc.reshape(1, 16, 16), amax)
        xqf[q_t.begin, q_c.begin * 128 + hl.arange(128)] = packed.reshape(128).to(
            torch.uint8
        )
        xsf[q_t.begin, q_c.begin * 16 + hl.arange(16)] = scale.reshape(16).to(
            torch.uint8
        )
        if q_c.begin == 0:
            x_amax[q_t.begin + hl.arange(1)] = amax

    # R1. Stock: GEMM1 + swiglu (scale, bf16 gate/up, capped SwiGLU x gamma, bf16).
    for r1_q, r1_j in hl.tile([t13, slots], block_size=[1, 1]):
        lids = hl.load(ids, [hl.arange(pairs)])
        words, counts, before, distinct = distinct_table(lids, 4)
        if r1_j.begin < distinct:
            e = expert_of(words, before, r1_j.begin, 4, counts)
            # The epilogue's operands load ahead of the K loop, under its weight stream.
            scale = (x_amax[hl.arange(rows)] * w13_amax[e]) * rcp_rn(
                1536.0 * w13_den[0]
            )
            # gamma of (token row, expert): the routing weight where the token routes to it, else 0
            slot = hl.arange(rows)[:, None] * topk + hl.arange(topk)[None, :]
            live = slot < pairs
            rid = hl.load(ids, [slot], extra_mask=live)
            rg = hl.load(gammas, [slot], extra_mask=live)
            gamma = torch.sum(torch.where((rid == e) & live, rg, 0.0), dim=-1)
            acc = hl.zeros([128, rows], dtype=torch.float32)
            # 256-byte K steps over the 1152-byte rows (5 steps: the last box's second half lies past the end and
            # the TMA fills it with zeros: exact zero products), so a ring slot carries R2's bytes too.
            for r1_k in hl.tile(w13f.size(3), block_size=256):
                lhs = w13f[e, r1_q.begin, :, r1_k]
                lhs_s = _scale_tile(
                    w13sf[e, r1_q.begin, r1_k.begin // 16 + hl.arange(16), :], 8
                )
                rhs = xqf[:, r1_k]
                rhs_s = xsf[:, r1_k.begin // 8 + hl.arange(32)]
                acc = hl.dot_scaled(
                    lhs,
                    lhs_s.view(E4M3),
                    "e2m1",
                    rhs.permute(1, 0),
                    rhs_s.view(E4M3),
                    "e2m1",
                    acc=acc,
                    out_dtype=torch.float32,
                )
            # (gate, up) row pairs
            y = (acc * scale[None, :]).reshape(64, 2, rows).permute(0, 2, 1)
            gate, up = hl.split(y)
            gate = gate.to(torch.bfloat16).to(torch.float32)
            up = up.to(torch.bfloat16).to(torch.float32)
            v = capped_swiglu(gate, up, gamma[None, :], gate_cap, up_cap).to(
                torch.bfloat16
            )
            # The token rows as one contiguous block per task (T = 8: the first half of the MMA's 16 rows).
            v_t, v_pad = hl.split(
                v.permute(1, 0).reshape(2, tokens, 64).permute(1, 2, 0)
            )
            h[r1_j.begin, r1_q.begin, :, :] = v_t

    # Z. Stock: swiglu_quantize_routed's four-over-six quantization of the bf16 SwiGLU row; one task per (distinct
    # expert, token row) over the whole row (all of the slot's R1 tiles): its zq / zs writes are address ranges of
    # one row, so R2's tasks of the slot wait on the slot's counter. The row's 18 tiles load as 16 + 2 (arange sizes
    # are powers of two); four-over-six blocks never straddle the parts (16-column blocks, 64-column tiles). The
    # row amax is the max of the loaded values (what the tiles' maxima would give).
    for z_t, z_j in hl.tile([tokens, slots], block_size=[1, 1]):
        distinct2 = distinct_table(hl.load(ids, [hl.arange(pairs)]), 4)[3]
        if z_j.begin < distinct2:
            row = z_t.begin * 64
            ha = hl.load(
                hflat,
                [
                    z_j.begin,
                    (hl.arange(16) * (tokens * 64))[:, None]
                    + row
                    + hl.arange(64)[None, :],
                ],
            ).to(torch.float32)
            hb = hl.load(
                hflat,
                [
                    z_j.begin,
                    ((16 + hl.arange(2)) * (tokens * 64))[:, None]
                    + row
                    + hl.arange(64)[None, :],
                ],
            ).to(torch.float32)
            amax2 = torch.maximum(
                torch.amax(torch.amax(torch.abs(ha), dim=1), dim=0),
                torch.amax(torch.amax(torch.abs(hb), dim=1), dim=0),
            ) + hl.zeros([1], dtype=torch.float32)
            packed_a, scale_a = quant46s(ha.reshape(1, 64, 16), amax2)
            packed_b, scale_b = quant46s(hb.reshape(1, 8, 16), amax2)
            zqf[z_j.begin, z_t.begin, hl.arange(512)] = packed_a.reshape(512).to(
                torch.uint8
            )
            zqf[z_j.begin, z_t.begin, 512 + hl.arange(64)] = packed_b.reshape(64).to(
                torch.uint8
            )
            zsf[z_j.begin, z_t.begin, hl.arange(64)] = scale_a.reshape(64).to(
                torch.uint8
            )
            zsf[z_j.begin, z_t.begin, 64 + hl.arange(8)] = scale_b.reshape(8).to(
                torch.uint8
            )
            z_amax[z_j.begin, z_t.begin + hl.arange(1)] = amax2

    # R2. Stock: GEMM2 (W2) + routed_rows (scale, bf16 rows of the routed tokens).
    for r2_o, r2_j in hl.tile([t2, slots], block_size=[1, 1]):
        lids3 = hl.load(ids, [hl.arange(pairs)])
        words3, counts3, before3, distinct3 = distinct_table(lids3, 4)
        if r2_j.begin < distinct3:
            e2 = expert_of(words3, before3, r2_j.begin, 4, counts3)
            scale2 = (z_amax[r2_j.begin, hl.arange(rows)] * w2_amax[e2]) * rcp_rn(
                1536.0 * w2_den[0]
            )
            slot2 = hl.arange(rows)[:, None] * topk + hl.arange(topk)[None, :]
            live2 = slot2 < pairs
            rid2 = hl.load(ids, [slot2], extra_mask=live2)
            match = ((rid2 == e2) & live2).to(torch.int32)
            route = torch.sum(match * slot2, dim=-1)
            routed = torch.sum(match, dim=-1) > 0
            acc2 = hl.zeros([128, rows], dtype=torch.float32)
            # 256-byte K steps over the 576-byte rows (3 steps: the last box's tail lies past the end and the TMA
            # fills it with zeros: exact zero products).
            for r2_k in hl.tile(w2f.size(3), block_size=256):
                lhs2 = w2f[e2, r2_o.begin, :, r2_k]
                lhs2_s = _scale_tile(
                    w2sf[e2, r2_o.begin, r2_k.begin // 16 + hl.arange(16), :], 8
                )
                rhs2 = zqf[r2_j.begin, :, r2_k]
                rhs2_s = zsf[r2_j.begin, :, r2_k.begin // 8 + hl.arange(32)]
                acc2 = hl.dot_scaled(
                    lhs2,
                    lhs2_s.view(E4M3),
                    "e2m1",
                    rhs2.permute(1, 0),
                    rhs2_s.view(E4M3),
                    "e2m1",
                    acc=acc2,
                    out_dtype=torch.float32,
                )
            val = (acc2 * scale2[None, :]).to(torch.bfloat16).permute(1, 0)
            hl.store(
                rows_out,
                [route[:, None], r2_o.begin * 128 + hl.arange(128)[None, :]],
                val,
                extra_mask=routed[:, None],
            )

    # The next kernel's launch overlaps C (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

    # Each C task reads its columns of every routed slot: one barrier after R2 costs less here than a release per
    # R2 task for C's per-chunk waits.
    hl.barrier()

    # C. Stock: routed_sconv_epilogue (sconv.cuh, MTP verify): each verify row's combine of its routed rows (bf16 of
    # the fp32 sum in top-k order), the short conv over rows t - 3 .. t (rows before the window from the request's
    # conv-state slot, 0 without one), its window saved for the commit, residual, (W + 1)^-0.5, then partial +
    # attention + bf16(conv) -> out (the next partial). One task per (token, 256 columns); rows t - 3 .. t combine
    # here (no other task's output is read).
    for c_t, c_c in hl.tile([tokens, hidden // 256], block_size=[1, 1]):
        c_cols = c_c.begin * 256 + hl.arange(256)
        c_tap = hl.arange(taps)
        c_src = c_t.begin - (taps - 1) + c_tap
        c_in = c_src >= 0
        c_row = torch.clamp_min(c_src, 0)
        # Inputs no expert task writes first: their loads overlap the wait for R2.
        c_slot = conv_slot[0]
        c_pool = conv_mask[0]
        c_has = c_pool & (c_slot > 0)
        prior = hl.load(
            conv_cache,
            [c_slot, torch.clamp_min(c_src + (taps - 1), 0)[:, None], c_cols[None, :]],
            extra_mask=(~c_in)[:, None] & c_pool,
        ).to(torch.float32)
        weight = conv_w[c_cols, :].to(torch.float32).permute(1, 0)
        c_part = partial[c_t.begin, c_cols].to(torch.float32)
        c_attn = attention[c_t.begin, c_cols].to(torch.float32)
        comb = hl.zeros([taps, 256], dtype=torch.float32)
        for c_k in hl.static_range(topk):
            comb = comb + hl.load(
                rows_out,
                [(c_row * topk + c_k)[:, None], c_cols[None, :]],
                extra_mask=c_in[:, None],
            ).to(torch.float32)
        comb = comb.to(torch.bfloat16).to(torch.float32)
        value = torch.where(c_in[:, None], comb, torch.where(c_has, prior, 0.0))
        raw = torch.where(c_in[:, None], comb, prior)
        hl.store(
            window,
            [0, c_t.begin, (c_tap - 1)[:, None], c_cols[None, :]],
            raw.to(torch.bfloat16),
            extra_mask=(c_tap >= 1)[:, None] & c_pool,
        )
        acc = hl.zeros([256], dtype=torch.float32)
        current = hl.zeros([256], dtype=torch.float32)
        for c_j in hl.static_range(taps):
            pick = (c_tap == c_j)[:, None]
            v_j = torch.sum(torch.where(pick, value, 0.0), dim=0)
            acc = acc + v_j * torch.sum(torch.where(pick, weight, 0.0), dim=0)
            if c_j == taps - 1:
                current = v_j
        y = ((acc + current) * conv_scale).to(torch.bfloat16).to(torch.float32)
        out[c_t.begin, c_cols] = ((0.0 + c_part) + c_attn + y).to(torch.bfloat16)
    return out
