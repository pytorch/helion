# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash shortcut GDP + MoE block's mixer and routed path for a TP4 speculative-verify
step (1-8 requests' NEXTN windows of 4 rows: T = 4..32 tokens) as one persistent Gluon
megakernel. The block's three residual streams make the routed MoE independent of the GDP mixer:
one launch holds both sets of roots, which share no data, and the dynamic dispatch interleaves
them in source order.

- the GDP roots: ``m5f_gdp_tp4``'s (in_proj, conv, core, gated norm, out_proj, the all-reduce and
  the wide-residual write to the next block's inputs); their bodies are that module's traced
  helpers, the two GEMM roots' K loops written in both kernels;
- the routed roots: SGLang #59465's ``Mistral5ShortcutMoELayer.forward_routed_local`` to this
  rank's routed latent partial (BF16; the MoE tail MK all-reduces it), in place of the router +
  fc1_latent + top-10 + mxfp8_quantize and FlashInfer's CuteDSL W4A8 experts:
  - the router (BF16, FP32 logits) and fc1_latent (BF16 -> the latent, BF16); the top 10 of
    ``logits + bias`` (ties to the lower id), weights ``sigmoid(logits)`` of the chosen
    renormalized (``/ (sum + 1e-20)``) times the routed scale;
  - the latent's MXFP8 (FlashInfer's ``mxfp8_quantize``: per 32 columns E4M3 at the UE8M0 power
    of two at or above amax / 448), in ``XQ_COPIES`` copies (every W13 task reads the whole
    latent: one copy's L2 lines under every SM's loads cost B=8 4-8 us);
  - 512 experts a rank at a quarter of the intermediate (1792 rows), MXFP4 read in place as
    SGLang stores them for CuteDSL: W13 [512, 1792, 768] and W2 [512, 1536, 896] uint8 in
    checkpoint row order, their UE8M0 scales in the MMA layout (per 128 rows and 128 columns one
    512-byte 128x4-swizzled block); e2m1 x e4m3 block-scaled MMAs (padded fp4 ring slots,
    [4, 256] scale boxes through tcgen05.cp, step-major token scales);
  - the W13 epilogue as CuteDSL's: relu(16 tanh(x / 16))^2 of the FP32 accumulator, MXFP8 per 32
    intermediates; W2's FP32 rows BF16; each token's 10 routes weighted in pick order (FP32).
Token rows: ``rows(T)`` = T rounded up to a power of two, at least 16 (every dot tcgen05, one
TMA ring); the GDP input's rows past T zero, the routed input's any values (a view running into
the next buffer).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  R0 router; R1 fc1_latent; R2 top-10 + pick map; R3 latent + MXFP8; G1 in_proj; G2 conv;
  G3 core; G3b gated norm; R4 W13 per (two 128-row tiles, distinct-expert slot); G4 out_proj;
  R5 W2 per (two 128-row tiles, slot) to each picking token's route row; G5 the tail (rank-order
  sum, wide-residual write, the next reads); R6 the routes weighted per (token, 512 columns).
The routed chain is the longer one: its head goes first, so W13 starts sooner and no top-10
task holds a worker waiting on a router behind in_proj (overlap_bench, 12-22, B=8: -2.4 us at
119 distinct experts, -2.9 at 243; B=1..4 within +-1). (Other orders measured slower: W13
split around the GDP chain, the tail between two halves of W2, out_proj after W2.)

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_sgdp_routed_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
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
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _routed
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
from pretuned_kernels.megakernels.mistral5_flash_tp4 import m5f_gdp_tp4 as gdp
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import REQS
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import SCALE
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _expert_of
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _finalize_task
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _latent_task
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _pick_map
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _topk_task
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _w2_epilogue
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _w13_epilogue
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import flashinfer_experts
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import reference_experts
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import reference_head
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import rows
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import synthetic
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import weight_views
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _conv_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _core_root_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _gated_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _peer_sum
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_a
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_b
import torch
import torch.distributed as dist

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    # the GDP core's FP32 dots in IEEE FP32, not TF32 (the routed dots are BF16 / block-scaled)
    dot_precision="ieee",
    persistent_reserved_sms=_setup.reserved_sms("FUSED"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_sgdp_routed_tp4(
    # the GDP MK's (m5f_gdp_tp4)
    x,  # [M, 5632] bf16: the GDP input (rows past T zero)
    x_k,  # [M, 44, 128] bf16: the same rows by K step (ring)
    w_in,  # [NP, 44, 128] bf16
    conv_w,  # [CD, 4] bf16
    a_log,  # [H] fp32
    dt_bias,  # [H] fp32
    a_upper,  # [H] fp32
    norm_w,  # [H * 64] bf16
    w_out,  # [5632, VD / 128, 128] bf16
    conv_state,  # [slots, CD, 3] bf16, updated in place
    conv_win,  # [wslots, CD, W + 2] bf16
    ssm,  # [slots, H, 64, 128] fp32
    ssm_scratch,  # [wslots, W, H, 64, 128] fp32
    cache_idx,  # [B] int32
    win_idx,  # [B] int32
    streams,  # [T, 3, 5632] fp32, updated in place
    conn,  # [2, 3] fp32
    reads,  # [R, 3] fp32
    norm_next,  # [R, 5632] bf16
    proj_part,  # [IP_CHUNKS, M, NP] fp32 scratch
    conv_out,  # [M, 3 VD] bf16 scratch
    kqn,  # [M, 4 KD] fp32 scratch
    core_o,  # [M, VD] bf16 scratch
    gated,  # [M, VD] bf16 scratch (rows past T zero)
    gated_k,  # [M, VD / 128, 128] bf16: the same rows by K step (ring)
    symm,  # [M, 5632] bf16 symmetric: this rank's out_proj partial
    rd,  # [R, T, 5632] fp32 scratch
    ss,  # [R, T, 11] fp32 scratch
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    # the routed MK's (m5f_moe_routed_tp4)
    xr_k,  # [M, 44, 128] bf16: the routed input by K step (rows past T: any values)
    w_g,  # [512, 44, 128] bf16
    w_f,  # [1536, 44, 128] bf16
    bias,  # [512] fp32
    w13,  # [512, 1792, 6, 128] uint8
    w13_s,  # [512, 14, 24, 256] uint8
    w2,  # [512, 1536, 7, 128] uint8
    w2_s,  # [512, 12, 28, 256] uint8
    part_g,  # [CHUNKS, M, 512] fp32 scratch
    part_f,  # [CHUNKS, M, 1536] fp32 scratch
    ids,  # [M, 10] int32 scratch
    wts,  # [M, 10] fp32 scratch
    picks,  # [M, 16] int32 scratch (rows past T zero)
    x_q,  # [M, 6, 256] e4m3 scratch (rows past T zero)
    x_s,  # [6, M / 2, 16] uint8 scratch
    z_q,  # [S, M, 7, 256] e4m3 scratch
    z_s,  # [7, S, M / 2, 16] uint8 scratch
    g2,  # [M * 10, 1536] bf16 scratch
    r_out,  # [T, 1536] bf16 out: this rank's routed latent partial
    group_name: hl.ProcessGroupName,
    win: hl.constexpr,
    vrows: hl.constexpr,
    cblock: hl.constexpr,
    eps: hl.constexpr,
    tail_rows: hl.constexpr,
    op_rows: hl.constexpr,
    scale: hl.constexpr,
    clamp: hl.constexpr,
    g_rows: hl.constexpr,
) -> None:
    # the GDP MK's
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
    cols = 512
    vslices = 64 // vrows
    scratch2 = ssm_scratch.view(-1, 128)
    ssm2 = ssm.view(-1, 128)
    remote = torch.ops.symm_mem.get_remote_tensors(symm, group_name)
    # the routed MK's
    latent = r_out.size(1)
    r_chunks = part_g.size(0)
    n_exp = bias.size(0)
    r_chunk_steps = k_steps // r_chunks
    inter = w13.size(1)
    w13_steps = w13.size(2)
    w2_steps = w2.size(2)
    slot_n = z_q.size(0)
    top_k = 10
    w13_tiles = inter // 128
    w2_tiles = latent // 128
    cols = 512
    copies = x_q.size(0)
    x_flat = x_q.view(copies, m_rows, latent)
    x_s_flat = x_s.view(copies, w13_steps * m_rows * 8)
    z_flat = z_q.view(slot_n, m_rows, inter)
    z_s_flat = z_s.view(w2_steps * slot_n * m_rows * 8)

    hl.pdl_wait()
    hl.prefetch_code()

    # R0. the router: FP32 partials of K r_chunks (BF16 MMAs)
    for g_n, g_c in hl.tile([n_exp, r_chunks], block_size=[g_rows, 1]):
        g_acc = hl.zeros([g_n, m_rows], dtype=torch.float32)
        for g_k in hl.tile(r_chunk_steps, block_size=1):
            g_step = g_c.begin * r_chunk_steps + g_k.begin
            g_acc = hl.dot(w_g[g_n, g_step, :], xr_k[:, g_step, :].T, acc=g_acc)
        part_g[g_c.begin, :, g_n] = g_acc.T[None, :, :]

    # R1. fc1_latent: FP32 partials of K r_chunks
    for f_n, f_c in hl.tile([latent, r_chunks], block_size=[g_rows, 1]):
        f_acc = hl.zeros([f_n, m_rows], dtype=torch.float32)
        for f_k in hl.tile(r_chunk_steps, block_size=1):
            f_step = f_c.begin * r_chunk_steps + f_k.begin
            f_acc = hl.dot(w_f[f_n, f_step, :], xr_k[:, f_step, :].T, acc=f_acc)
        part_f[f_c.begin, :, f_n] = f_acc.T[None, :, :]

    # R2. the top-10 per token (FP32 logits: the partials in chunk order) and its pick map
    for tk_t in hl.tile(tokens, block_size=1):
        _topk_task(tk_t.begin, part_g, bias, ids, wts, picks, r_chunks, scale)

    # R3. the latent: the partials in chunk order, BF16 (the GEMM's output); MXFP8 per 32,
    # its bytes step-major
    for lt_t, lt_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _latent_task(lt_t, lt_c, part_f, x_flat, x_s_flat, r_chunks, m_rows)

    # G1. in_proj: FP32 partials of K chunks (BF16 MMAs)
    for ip_n, ip_c in hl.tile([np_rows, chunks], block_size=[128, 1]):
        ip_acc = hl.zeros([ip_n, m_rows], dtype=torch.float32)
        for ip_k in hl.tile(chunk_steps, block_size=1):
            ip_step = ip_c.begin * chunk_steps + ip_k.begin
            ip_acc = hl.dot(w_in[ip_n, ip_step, :], x_k[:, ip_step, :].T, acc=ip_acc)
        proj_part[ip_c.begin, :, ip_n] = ip_acc.T[None, :, :]

    # G2. conv per (request, 128 channels): SGLang's fused_gdp_decode_prep; a key / query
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

    # G3. the GDP core per (request, head, ``vrows`` rows of the state): the FP32 state slice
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

    # G3b. the gated norm per (request, head): rmsnorm(out * silu(z)) * w (group 64, BF16);
    # a padding request's rows zero
    for gn_r, gn_h in hl.tile([reqs, heads], block_size=[1, 1]):
        _gated_task(
            gn_r, gn_h, cache_idx, proj_part, core_o, norm_w, gated, win, chunks, eps
        )

    # R4. W13 per (two row tiles, distinct expert): full K, the activation, MXFP8 per 32
    # (two tiles a task: half the claims and expert lookups, -4..-6 % against one)
    for p_pair, p_j in hl.tile([w13_tiles // 2, slot_n], block_size=[1, 1]):
        p_words, p_counts, p_before, p_distinct = _pick_map(picks)
        if p_j.begin < p_distinct:
            p_e = _expert_of(p_words, p_counts, p_before, p_j.begin)
            for p_half in hl.static_range(2):
                p_tile = p_pair.begin * 2 + p_half
                p_acc = hl.zeros([128, m_rows], dtype=torch.float32)
                for p_s in hl.tile(w13_steps, block_size=1):
                    p_acc = hl.dot_scaled(
                        w13[p_e, p_tile * 128 + hl.arange(128), p_s.begin, :],
                        scale_tile(
                            w13_s[p_e, p_tile, p_s.begin * 4 + hl.arange(4), :], 2
                        ),
                        "e2m1",
                        x_q[p_j.begin % copies, :, p_s.begin, :].T,
                        x_s[p_j.begin % copies, p_s.begin, :, :].reshape(m_rows, 8),
                        "e4m3",
                        acc=p_acc,
                        out_dtype=torch.float32,
                    )
                _w13_epilogue(
                    p_acc,
                    clamp,
                    z_flat,
                    z_s_flat,
                    p_j.begin,
                    p_pair.begin,
                    p_half,
                    slot_n,
                    m_rows,
                )

    # G4. out_proj: 128-row tiles over the full K -> this rank's partial (BF16)
    for op_n in hl.tile(hidden, block_size=op_rows):
        op_acc = hl.zeros([op_n, m_rows], dtype=torch.float32)
        for op_k in hl.tile(out_steps, block_size=1):
            op_acc = hl.dot(
                w_out[op_n, op_k.begin, :], gated_k[:, op_k.begin, :].T, acc=op_acc
            )
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm[:, op_n] = op_acc.T.to(torch.bfloat16)

    # R5. W2 per (two row tiles, slot): BF16 rows at the picking tokens' route rows
    for q_pair, q_j in hl.tile([w2_tiles // 2, slot_n], block_size=[1, 1]):
        q_words, q_counts, q_before, q_distinct = _pick_map(picks)
        if q_j.begin < q_distinct:
            q_e = _expert_of(q_words, q_counts, q_before, q_j.begin)
            # (the route rows here, not in a helper: a helper's load over a 10-wide arange
            # traces as 16 wide)
            q_t = hl.arange(m_rows)
            q_hits = hl.load(ids, [q_t[:, None], hl.arange(top_k)[None, :]]) == q_e
            q_pick = torch.sum(torch.where(q_hits, hl.arange(top_k)[None, :], 0), dim=1)
            q_used = (torch.sum(q_hits.to(torch.int32), dim=1) > 0) & (q_t < tokens)
            q_route = q_t * top_k + q_pick
            for q_half in hl.static_range(2):
                q_tile = q_pair.begin * 2 + q_half
                q_acc = hl.zeros([128, m_rows], dtype=torch.float32)
                for q_s in hl.tile(w2_steps, block_size=1):
                    q_acc = hl.dot_scaled(
                        w2[q_e, q_tile * 128 + hl.arange(128), q_s.begin, :],
                        scale_tile(
                            w2_s[q_e, q_tile, q_s.begin * 4 + hl.arange(4), :], 2
                        ),
                        "e2m1",
                        z_q[q_j.begin, :, q_s.begin, :].T,
                        z_s[q_s.begin, q_j.begin, :, :].reshape(m_rows, 8),
                        "e4m3",
                        acc=q_acc,
                        out_dtype=torch.float32,
                    )
                _w2_epilogue(q_acc, g2, q_route, q_used, q_tile)

    hl.pdl_launch_dependents()

    # G5. the partials in rank order, the wide-residual write, the next reads + squares
    # (over every row of the partials: the in-band transport has each rank read all of
    # them; a row past T reads and drops them)
    for ta_t, ta_c in hl.tile([m_rows, hidden], block_size=[tail_rows, 512]):
        ta_u = _peer_sum(remote, ta_t, ta_c)
        if ta_t.begin < tokens:
            _wide_tail_a(ta_u, ta_t, ta_c, streams, conn, reads, rd, ss, n_reads)
    # the next block's input norm(s)
    for tb_t, tb_c in hl.tile([tokens, hidden], block_size=[tail_rows, 512]):
        _wide_tail_b(tb_t, tb_c, rd, ss, norm_next, out, n_reads, hidden, eps)

    # R6. finalize per (token, 512 columns): the routes weighted in pick order (FP32), BF16
    for f2_t, f2_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _finalize_task(f2_t, f2_c, g2, wts, r_out)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = gdp.RING_LOADS | _routed.RING_LOADS


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    stages = int(os.environ.get("M5F_FUSED_STAGES", "0")) or 5
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=int(os.environ.get("M5F_GDP_WARPS", "0")) or gdp.warps(bound),
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def gdp_scratch(
    device: torch.device,
    tokens: int,
    reads: int,
    proj_rows: int,
    conv_dim: int,
    value_dim: int,
    key_dim: int,
) -> dict[str, torch.Tensor]:
    """The GDP roots' scratch (``m5f_gdp_tp4.scratch`` at ``rows(T)``: 16 rows from 8)."""
    f32, bf16 = torch.float32, torch.bfloat16
    M, H = rows(tokens), _setup.HIDDEN

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "proj_part": z(gdp.IP_CHUNKS, M, proj_rows),
        "conv_out": z(M, 3 * value_dim, dtype=bf16),
        "kqn": z(M, 4 * key_dim),
        "core_o": z(M, value_dim, dtype=bf16),
        "gated": z(M, value_dim, dtype=bf16),
        "rd": z(reads, tokens, H),
        "ss": z(reads, tokens, H // gdp.COLS),
        "out": z(reads, tokens, H, dtype=bf16),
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
    xr,
    rw: dict,
    experts: dict,
    scale,
    out=None,
    r_out=None,
    win=_setup.WINDOW,
    eps=_setup.NORM_EPS,
    clamp=_setup.CLAMP,
):
    """``m5f_sgdp_routed_tp4``'s arguments: the GDP MK's (``m5f_gdp_tp4.kernel_args``, with ``x``
    and ``symm`` at ``rows(T)``), then the routed input ``xr`` [rows(T), 5632] (contiguous BF16,
    rows past T: any values), the head weights ``rw`` (``w_gate`` [512, 5632], ``w_fc1``
    [1536, 5632] BF16, ``bias`` [512] FP32), the expert views (``weight_views``) and the routed
    scale; ``out`` [R, T, 5632] / ``r_out`` [T, 1536] (BF16) default to scratch."""
    tokens = streams.size(0)
    m, hidden = x.shape
    assert m == rows(tokens) and tuple(xr.shape) == (m, hidden) and symm.size(0) == m, (
        m,
        tokens,
    )
    NP = wv["w_in"].size(0)
    CD = wv["conv_w"].size(0)
    VD = wv["norm_w"].size(0)
    sc = gdp_scratch(x.device, tokens, reads.size(0), NP, CD, VD, 2 * VD)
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
        *_routed.head_tensors(xr, rw, experts, tokens, r_out),
        group_name,
        win,
        gdp.vrows(tokens),
        gdp.cblock(tokens),
        eps,
        gdp.tail_rows(tokens),
        gdp.OP_ROWS,
        *_routed.head_constants(scale, clamp),
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(
        m5f_sgdp_routed_tp4, "FUSED", mk_config, args, "streams"
    )


def _arg(args: tuple, name: str) -> torch.Tensor:
    return args[list(m5f_sgdp_routed_tp4.signature.parameters).index(name)]


def routed_out(args: tuple) -> torch.Tensor:
    """The launch's routed latent partial [T, 1536] (BF16)."""
    return _arg(args, "r_out")


# ---------------------------------------------------------------------------- check / timing

NREADS = int(os.environ.get("NREADS", "2"))
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))


def _inputs(B, seed, device):
    """One width's inputs (as m5f_gdp_tp4's check, at ``rows(T)``): the GDP input, state, slots
    (the last request a padding one when B > 1), streams, and the routed input (its rows past T
    random: they must not matter)."""
    shape = _setup.GdpShape(world=SIM_WORLD or dist.get_world_size())
    T = B * _setup.WINDOW
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.zeros(rows(T), shape.hidden, device=device, dtype=torch.bfloat16)
    x[:T] = torch.randn(T, shape.hidden, generator=g, device=device).to(torch.bfloat16)
    st = gdp._state(shape, B, device, seed=B)
    cache_idx = torch.arange(B, device=device, dtype=torch.int32) * 2 + 1
    if B > 1:
        cache_idx[-1] = -1
    win_idx = torch.arange(B, device=device, dtype=torch.int32) + 1
    streams = torch.randn(T, 3, shape.hidden, generator=g, device=device) * 2.0
    xr = torch.randn(rows(T), shape.hidden, generator=g, device=device).to(
        torch.bfloat16
    )
    return x, st, cache_idx, win_idx, streams, xr


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """The GDP outputs against the standalone GDP MK on the same inputs (2e-2: its dots at 8
    rows below 16 tokens); the routed path: ids / weights / the latent's MXFP8 against PyTorch,
    the routed partial against PyTorch and against FlashInfer's CuteDSL W4A8 experts on the
    kernel's own latent and routes (2e-2)."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.GdpShape(world=SIM_WORLD or world)
    wts = _setup.gdp_weights(shape, rank=rank, device=device)
    wv = gdp.weight_args(wts)
    w = synthetic(0, device)
    ev = weight_views(w["w13"], w["w13_scale"], w["w2"], w["w2_scale"])
    ok = True
    for B in REQS:
        T = B * _setup.WINDOW
        x, st, cache_idx, win_idx, streams, xr = _inputs(B, 11 + B, device)
        reads = wts["reads"][:NREADS].contiguous()
        norm_next = wts["norm_next"][:NREADS].contiguous()
        # the standalone GDP MK on copies
        st0 = {k: v.clone() for k, v in st.items()}
        streams0 = streams.clone()
        symm8 = symmetric_buffer(
            (gdp.rows(T), shape.hidden), torch.bfloat16, group.group_name, device
        )
        ga = gdp.kernel_args(
            x[: gdp.rows(T)].contiguous(),
            wv,
            st0,
            cache_idx,
            win_idx,
            streams0,
            reads,
            norm_next,
            symm8,
            group.group_name,
        )
        gdp.compile_kernel(ga, "SGDP")(*ga)
        torch.cuda.synchronize()
        g_out = ga[list(gdp.m5f_gdp_tp4.signature.parameters).index("out")].clone()
        symm = symmetric_buffer(
            (rows(T), shape.hidden), torch.bfloat16, group.group_name, device
        )
        args = kernel_args(
            x,
            wv,
            st,
            cache_idx,
            win_idx,
            streams,
            reads,
            norm_next,
            symm,
            group.group_name,
            xr,
            w,
            ev,
            SCALE,
        )
        fn = compile_kernel(args)
        fn(*args)
        torch.cuda.synchronize()
        lines = []
        ok &= report(lines, "streams", streams, streams0, 2e-2)
        ok &= report(lines, "next inputs", _arg(args, "out"), g_out, 2e-2)
        live = cache_idx >= 0
        for name in ("conv_state", "conv_win", "ssm_scratch"):
            idx = (cache_idx if name == "conv_state" else win_idx)[live].long()
            ok &= report(lines, name, st[name][idx], st0[name][idx], 2e-2)
        # the routed path
        r_ids, r_wts, _xd, r_xq, r_xs = reference_head(xr[:T], w)
        ids, wt = _arg(args, "ids")[:T], _arg(args, "wts")[:T]
        same = (ids.sort(1).values == r_ids.sort(1).values).float().mean().item()
        lines.append(f"  ids (as sets) agree {same:.4f}")
        ok &= same > 0.99
        ok &= report(
            lines, "weights (sorted)", wt.sort(1).values, r_wts.sort(1).values, 1e-3
        )
        xq = _arg(args, "x_q")[0].view(rows(T), -1)[:T].contiguous()
        xs = (
            _arg(args, "x_s")[0]
            .view(-1, rows(T), 8)[:, :T]
            .permute(1, 0, 2)
            .reshape(T, -1)
            .contiguous()
        )
        qeq = (xq.view(torch.uint8) == r_xq.view(torch.uint8)).float().mean().item()
        seq = (xs == r_xs).float().mean().item()
        lines.append(
            f"  latent MXFP8 vs torch  values equal {qeq:.5f}, scales equal {seq:.5f}"
        )
        ok &= qeq > 0.999 and seq > 0.999
        xd = (
            xq.float().view(T, -1, 32) * torch.exp2(xs.float() - 127.0)[..., None]
        ).view(T, -1)
        out = routed_out(args)
        ok &= report(
            lines, "routed out vs torch", out, reference_experts(xd, ids, wt, w), 2e-2
        )
        fi = flashinfer_experts(xq, xs, ids.contiguous(), wt.contiguous(), w)
        if fi is not None:
            ok &= report(lines, "routed out vs FlashInfer", out, fi, 2e-2)
        else:
            lines.append("  (flashinfer not importable: FlashInfer comparison skipped)")
        if verbose:
            say(f"rank{rank} B={B} T={T}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_sgdp_routed_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    """Graph time per launch at each B, ``LAYERS`` distinct weight sets (cold experts)."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.GdpShape(world=SIM_WORLD or world)
    layers = int(os.environ.get("LAYERS", "4"))
    sets = [
        _setup.gdp_weights(shape, rank=rank, seed=li, device=device)
        for li in range(layers)
    ]
    rsets = [synthetic(li, device) for li in range(layers)]
    results = {}
    for B in REQS:
        T = B * _setup.WINDOW
        calls = []
        symms = [
            symmetric_buffer(
                (rows(T), shape.hidden), torch.bfloat16, group.group_name, device
            )
            for _ in range(2)
        ]
        for li, (wts, w) in enumerate(zip(sets, rsets, strict=True)):
            x, st, cache_idx, win_idx, streams, xr = _inputs(B, li, device)
            ev = weight_views(w["w13"], w["w13_scale"], w["w2"], w["w2_scale"])
            args = kernel_args(
                x,
                gdp.weight_args(wts),
                st,
                cache_idx,
                win_idx,
                streams,
                wts["reads"][:NREADS].contiguous(),
                wts["norm_next"][:NREADS].contiguous(),
                symms[li % 2],
                group.group_name,
                xr,
                w,
                ev,
                SCALE,
                r_out=torch.zeros(
                    T, _setup.LATENT, device=device, dtype=torch.bfloat16
                ),
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose and rank == 0:
            say(
                f"m5f_sgdp_routed_tp4 B={B} T={T}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_sgdp_routed_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_sgdp_routed_tp4",
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        if os.environ.get("SKIP_CHECK") != "1":
            correctness_check(group)
        if not check_only:
            benchmark(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
