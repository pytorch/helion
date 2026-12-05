"""Inkling-2-Mini router + routed experts (MXFP8 layers 20-23) on one GPU as one Helion megakernel, batch-1 verify
window of T = 8 rows, on SGLang's TP1 layouts: expert weights [E, N, K] e4m3 in checkpoint row order (W13 rows gate
2i / up 2i+1); the e8m0 block scales (one per 32 values of a row) in a copy swizzled into CUTLASS's 128 x 4 atoms
(mx_scales: SGLang keeps them row-major, whose [128, 8] K-step tiles no tensor descriptor or tcgen05.cp takes), all
128 experts local. Adapted from moe_nvfp4.py (router, combine epilogue) and inkling2_small/moe_mxfp8.py (Q, R1, R2).

Stock (SGLang Inkling2MoE, T <= 32 verify, ep_size 1, MXFP8): Inkling2Gate (router GEMM + route_topk), route_metadata,
mxfp8_quantize of the token rows (e8m0 exponent per 32 values, e4m3), routed_swap_ab_matmul GEMM1 (W13, bf16 out),
mxfp8_swiglu_quantize_routed (capped SwiGLU x gamma, bf16, MXFP8), GEMM2 (W2, bf16 out), routed_rows; the layer's
routed_sconv_epilogue then sums each token's rows, convolves and adds the residual. Here C does that epilogue.

Roots (H = 2304, I = 1152; S = 64 expert slots: slot j is the j-th distinct expert (ascending); tasks past the
distinct count do nothing):
    G1  (router K step of 128 columns) -> fp32 logit partials                                     [18]
    G2  token -> biased-sigmoid stable top-8 ids and their renormalized weights (gammas)          [T]
    Q   (token, 256 columns) -> MXFP8 x (pad rows stay 0)                                         [T x 9]
    R1  (128-row W13 tile, slot) -> the tile's 64 SwiGLU columns as two MXFP8 blocks of every     [18 x S]
        token row (zq, zs: its own blocks, so no row-max hop and no quantize root)
    R2  (128-row W2 tile, slot) -> bf16 routed rows of the tokens routing to the slot's expert    [18 x S]
    C   (token, 256 columns) -> combine + mlp_sconv (verify window) + residual -> out              [T x 9]
Token rows pad to 16 (dot_scaled needs N >= 16). W2's K (I = 1152) is 4.5 steps of 256: the last box's tail lies
past the weight's end (the TMA fills zeros), and zq / zs / the W2 scales pad to 5 steps with zeros.
"""

from __future__ import annotations

from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import distinct_table
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import expert_of
from pretuned_kernels.megakernels.inkling2_small._common import _mxfp8_block
from pretuned_kernels.megakernels.inkling2_small._common import _renorm
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.inkling2_small._common import _select
from pretuned_kernels.megakernels.inkling2_small._fp4 import capped_swiglu
import torch

import helion.language as hl


def mx_scales(scales: torch.Tensor, steps: int) -> torch.Tensor:
    """SGLang's row-major e8m0 weight scales [E, N, K / 32] (uint8) as the kernel's swizzled copy [E, N / 128, steps,
    8, 128]: per 128-row tile and 256-value K step, the step's two 512-byte (32 row, 4 row group, 4 column) atoms
    (byte r32 * 16 + group * 4 + c of an atom is row group * 32 + r32, column c of its 4); K blocks past K / 32
    (W2's half step) are 0."""
    e, n, kb = scales.shape
    padded = scales.new_zeros(e, n, steps * 8)
    padded[:, :, :kb] = scales
    atoms = padded.view(e, n // 128, 4, 32, steps * 2, 4).permute(0, 1, 4, 3, 2, 5)
    return atoms.contiguous().view(e, n // 128, steps, 8, 128)


def _ink_mini_moe_mxfp8(
    x: torch.Tensor,  # [T, H] bf16: the MoE input (mlp_norm output)
    gate_w: torch.Tensor,  # [H/128, 128, 128] bf16 view of the router weight [N = 128, H]: (K step, expert, k)
    gate_b: torch.Tensor,  # [N] fp32 router bias
    logit_part: torch.Tensor,  # [G, R, N] fp32 workspace: router logit K-part partials
    ids: torch.Tensor,  # [T * K] int32 out: expert ids, token-major
    gammas: torch.Tensor,  # [T * K] fp32 out: routing weights (route_scale applied)
    w13: torch.Tensor,  # [E, 2I/128, 128, H/256, 256] e4m3 view: W13 rows, gate (2i) / up (2i+1)
    w13_s: torch.Tensor,  # [E, 2I/128, H/256, 8, 128] uint8: mx_scales of W13
    w2: torch.Tensor,  # [E, H/128, 128, I] e4m3 view: W2 rows
    w2_s: torch.Tensor,  # [E, H/128, ceil(I/256), 8, 128] uint8: mx_scales of W2
    xq: torch.Tensor,  # [R, H/256, 256] e4m3 workspace (R = 16 token rows; pad rows 0)
    xs4: torch.Tensor,  # [H/256, R, 8] uint8 workspace: a K step's 16 rows' exponents contiguous
    zq: torch.Tensor,  # [S, R, ceil(I/256), 256] e4m3 workspace: each distinct expert's SwiGLU rows (padding 0)
    zs4: torch.Tensor,  # [S, ceil(I/256), R, 8] uint8 workspace (padding 0)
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
    hl.specialize(w13.size())
    hl.specialize(w13.stride())
    hl.specialize(w13_s.size())
    hl.specialize(w13_s.stride())
    hl.specialize(w2.size())
    hl.specialize(w2.stride())
    hl.specialize(w2_s.size())
    hl.specialize(w2_s.stride())
    hl.specialize(xq.size())
    hl.specialize(xq.stride())
    hl.specialize(xs4.size())
    hl.specialize(xs4.stride())
    hl.specialize(zq.size())
    hl.specialize(zq.stride())
    hl.specialize(zs4.size())
    hl.specialize(zs4.stride())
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
    t13, k13 = w13.size(1), w13.size(3)  # 128-row W13 tiles, 256-value K steps
    t2 = w2.size(1)  # 128-row W2 tiles
    z_cols = (
        w13.size(2) // 2
    )  # each W13 tile's SwiGLU columns (two 32-value MXFP8 blocks)
    x_step = xq.size(2)
    z_step = zq.size(3)
    pairs = ids.size(0)
    topk = 8
    tokens = pairs // topk
    g_steps = gate_w.size(0)
    router_n = gate_w.size(1)
    rows = xq.size(0)
    assert rows == 2 * tokens, "the MMA pads T = 8 token rows to 16"
    slots = zq.size(0)
    taps = conv_w.size(1)
    conv_scale = (taps + 1) ** -0.5
    # The activation scales by K step: a step's [16 rows, 8] tile is 128 contiguous bytes, a tensor-descriptor box
    # (xsf / zsf), so every operand of the scaled MMAs streams through the ring.
    xsf = xs4.view(xs4.size(0), xs4.size(1) * xs4.size(2))
    zsf = zs4.view(zs4.size(0), zs4.size(1), zs4.size(2) * zs4.size(3))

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

    # Q. Stock: mxfp8_quantize of each token row; one task per (token row, 256-column chunk = one R1 K step).
    for q_t, q_c in hl.tile([tokens, k13], block_size=[1, 1]):
        xc = x[q_t.begin, q_c.begin * x_step + hl.arange(x_step)].to(torch.float32)
        q_values, q_exps = _mxfp8_block(xc.reshape(x_step // 32, 32))
        xq[q_t.begin, q_c.begin, :] = q_values.reshape(x_step)
        xs4[q_c.begin, q_t.begin, :] = q_exps

    # R1. Stock: routed_swap_ab_matmul GEMM1 (bf16 gate/up) + mxfp8_swiglu_quantize_routed (capped SwiGLU x gamma,
    # bf16, MXFP8 per 32 columns: this tile's 64 columns are two blocks of every row).
    for r1_q, r1_j in hl.tile([t13, slots], block_size=[1, 1]):
        lids = hl.load(ids, [hl.arange(pairs)])
        words, counts, before, distinct = distinct_table(lids, 4)
        if r1_j.begin < distinct:
            e = expert_of(words, before, r1_j.begin, 4, counts)
            # gamma of (token row, expert): the routing weight where the token routes to it, else 0 (pad rows too)
            slot = hl.arange(rows)[:, None] * topk + hl.arange(topk)[None, :]
            live = slot < pairs
            rid = hl.load(ids, [slot], extra_mask=live)
            rg = hl.load(gammas, [slot], extra_mask=live)
            gamma = torch.sum(torch.where((rid == e) & live, rg, 0.0), dim=-1)
            acc = hl.zeros([128, rows], dtype=torch.float32)
            for r1_k in hl.tile(k13, block_size=1):
                lhs = w13[e, r1_q.begin, :, r1_k.begin, :]
                lhs_s = _scale_tile(w13_s[e, r1_q.begin, r1_k.begin, :, :], 2)
                rhs = xq[:, r1_k.begin, :]
                rhs_s = xsf[r1_k.begin, :].reshape(rows, 8)
                acc = hl.dot_scaled(
                    lhs,
                    lhs_s,
                    "e4m3",
                    rhs.permute(1, 0),
                    rhs_s,
                    "e4m3",
                    acc=acc,
                    out_dtype=torch.float32,
                )
            # (gate, up) row pairs
            y = acc.reshape(z_cols, 2, rows).permute(0, 2, 1)
            gate, up = hl.split(y)
            gate = gate.to(torch.bfloat16).to(torch.float32)
            up = up.to(torch.bfloat16).to(torch.float32)
            v = (
                capped_swiglu(gate, up, gamma[None, :], gate_cap, up_cap)
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            z_values, z_exps = _mxfp8_block(v.permute(1, 0).reshape(rows * 2, 32))
            z_col = r1_q.begin * z_cols
            hl.store(
                zq,
                [
                    r1_j.begin,
                    hl.arange(rows),
                    z_col // z_step,
                    z_col % z_step + hl.arange(z_cols),
                ],
                z_values.reshape(rows, z_cols),
            )
            hl.store(
                zs4,
                [
                    r1_j.begin,
                    z_col // z_step,
                    hl.arange(rows),
                    z_col % z_step // 32 + hl.arange(2),
                ],
                z_exps.reshape(rows, 2),
            )

    # R2. Stock: GEMM2 (W2, bf16 out) + routed_rows (bf16 rows of the routed tokens).
    for r2_o, r2_j in hl.tile([t2, slots], block_size=[1, 1]):
        lids3 = hl.load(ids, [hl.arange(pairs)])
        words3, counts3, before3, distinct3 = distinct_table(lids3, 4)
        if r2_j.begin < distinct3:
            e2 = expert_of(words3, before3, r2_j.begin, 4, counts3)
            slot2 = hl.arange(rows)[:, None] * topk + hl.arange(topk)[None, :]
            live2 = slot2 < pairs
            rid2 = hl.load(ids, [slot2], extra_mask=live2)
            match = ((rid2 == e2) & live2).to(torch.int32)
            route = torch.sum(match * slot2, dim=-1)
            routed = torch.sum(match, dim=-1) > 0
            acc2 = hl.zeros([128, rows], dtype=torch.float32)
            # 256-value K steps over the 1152-value rows (5 steps: the last box's second half lies past the end and
            # the TMA fills it with zeros; zq / the scales are 0 there: exact zero products), so a ring slot carries
            # R1's bytes too.
            for r2_k in hl.tile(w2.size(3), block_size=256):
                lhs2 = w2[e2, r2_o.begin, :, r2_k]
                lhs2_s = _scale_tile(w2_s[e2, r2_o.begin, r2_k.begin // 256, :, :], 2)
                rhs2 = zq[r2_j.begin, :, r2_k.begin // 256, :]
                rhs2_s = zsf[r2_j.begin, r2_k.begin // 256, :].reshape(rows, 8)
                acc2 = hl.dot_scaled(
                    lhs2,
                    lhs2_s,
                    "e4m3",
                    rhs2.permute(1, 0),
                    rhs2_s,
                    "e4m3",
                    acc=acc2,
                    out_dtype=torch.float32,
                )
            val = acc2.to(torch.bfloat16).permute(1, 0)
            hl.store(
                rows_out,
                [route[:, None], r2_o.begin * 128 + hl.arange(128)[None, :]],
                val,
                extra_mask=routed[:, None],
            )

    # The next kernel's launch overlaps C (its wait still follows this kernel's end).
    hl.pdl_launch_dependents()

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
