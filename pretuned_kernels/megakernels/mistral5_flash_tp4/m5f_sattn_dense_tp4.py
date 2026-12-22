# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash shortcut attention + MoE block on a DENSE verify step (every request's keys
fit the top-k: SGLang's top-k takes each request whole, so no index logits and no top-k run) for
TP4 (1-8 requests' NEXTN windows of 4 rows: T = 4..32 tokens) as one persistent Gluon
megakernel: the attention front MK's dense-step roots (``m5f_attn_front_tp4``: the projection,
q, the FP8 K / V and index-key stores, each row's key slots), the attention out MK's
(``m5f_attn_out_tp4``: the sparse MQA over those slots, the split merge, o_proj, the all-reduce
and the wide-residual write) and the routed path's (``_routed``: SGLang #59465's
``forward_routed_local`` to this rank's routed latent partial) in one launch. The block's
residual streams make the routed path independent of the attention: the dynamic dispatch
interleaves the two root sets in source order. Each root's body is its module's traced helper;
the GEMM roots' K loops are written here too. A sparse step (a request past 2048 keys) runs
``m5f_attn_front_routed_tp4`` (the front's roots + the routed head), SGLang's top-k, then
``m5f_attn_out_experts_tp4`` (the out's roots + the routed experts).

Token rows: ``rows(T)`` = T rounded up to a power of two, at least 16; the block inputs' rows past
T: any values; the attention output's rows past T zero.

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  F1 projection; R0 router; R1 fc1_latent; F4 q; F5 K / V; F6 index key; F7 key slots;
  R2 top-10; R3 latent + MXFP8; A1 sparse MQA; R4 W13; A2 split merge; R5 W2; A3 o_proj;
  A4 the tail; R6 the routes weighted.
The routed chain (router -> top-10 -> W13 -> W2) is the longer one: its top-10 and latent are
claimed before the MQA, and the merge and o_proj (whose tasks would hold workers waiting on the
MQA) after W13 and W2 (attn_overlap_bench, 12-22, B=8: 109.2 -> 99.4 us at 119 distinct
experts, B=2/4 -4/-7 us, B=1 +1.3).

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_sattn_dense_tp4.py [--check]
"""

from __future__ import annotations

import functools
import math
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
from pretuned_kernels.megakernels.mistral5_flash_tp4 import (
    m5f_attn_front_tp4 as attn_front,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4 import m5f_attn_out_tp4 as attn_out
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
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import (
    _dense_slots,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import (
    _index_key_task,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import _kv_store
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import _q_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import (
    _chunked_peer_sum,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _merge_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_begin
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_end
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_step
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_a
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_b
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import tail_rows
import torch
import torch.distributed as dist

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("DFUSED"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_sattn_dense_tp4(
    # the attention front MK's (m5f_attn_front_tp4), a dense step's part
    x_k,  # [M, 44, 128] bf16: the block input by K step (rows past T: any values)
    w_x,  # [2696, 44, 128] bf16: wq shard | wk | wv | indexer wk | weights_proj
    kn_w,  # [128] fp32: the indexer's key LayerNorm
    kn_b,  # [128] fp32
    loc,  # [T] int64: the window rows' KV cache slots
    page_table,  # [T, W] int32: each row's request's pages
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] fp32: its key scales (2048 + j)
    part_x,  # [X_CHUNKS, M, 2696] fp32 scratch
    q_out,  # [T, 2048] bf16 scratch: the attention queries
    # the attention out MK's (m5f_attn_out_tp4; its q: q_out by head)
    slots,  # [T, 2048] int32 scratch: each row's keys' slots (-1 past its count)
    lengths,  # [T] int32: each row's key count
    k_cache,  # [slots, 256] e4m3
    v_cache,  # [slots, 256] e4m3
    kv_scales,  # [slots, 4] fp32: sk0, sk1, sv0, sv1
    w_o,  # [5632, 16, 128] bf16: this rank's o_proj columns by K step
    streams,  # [T, 3, 5632] fp32: the wide residual, updated in place
    conn,  # [2, 3] fp32: the attention connection's write weights, retentions
    reads,  # [R, 3] fp32: the next block's read weights
    norm_next,  # [R, 5632] bf16: the next block's input norm weights
    # scratch
    part,  # [T, S, 8, 256] fp32: the splits' normalized partials
    lse,  # [T, S, 8] fp32: their log2-sum-exp2
    o,  # [M, 2048] bf16: the attention output (rows past T zero)
    o_k,  # [M, 16, 128] bf16: the same by K step (ring)
    symm_o,  # [OP_CHUNKS, M, 5632] bf16 symmetric: this rank's o_proj partials
    rd,  # [R, T, 5632] fp32: the reads (BF16 values)
    ss,  # [R, T, 11] fp32: their squares per column block
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    # the routed path's (_routed)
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
    eps: hl.constexpr,
    q_scale: hl.constexpr,  # sm_scale * log2(e)
    pick_block: hl.constexpr,  # the splits' picks a step
    tail_rows: hl.constexpr,  # the wide-residual tail's tokens a task
    op_rows: hl.constexpr,  # o_proj's rows a task
    scale: hl.constexpr,  # the routed scale
    clamp: hl.constexpr,  # the activation clamp
    g_rows: hl.constexpr,  # the head GEMMs' rows a task
    kv_floor: hl.constexpr,  # the KV scales' amax floor
) -> None:
    # the attention front MK's
    k_steps = x_k.size(1)
    nx = w_x.size(0)
    x_chunks = part_x.size(0)
    x_steps = k_steps // x_chunks
    q_cols = 8 * 256
    kr_off = q_cols + 2 * 256
    pages_w = page_table.size(1)
    page = 64
    idx_floor = 1e-10
    ln_eps = 1e-6
    # the attention out MK's
    tokens = q_out.size(0)
    q = q_out.view(tokens, 8, 256)
    m_rows = o.size(0)
    n_splits = part.size(1)
    hidden = streams.size(2)
    op_chunks = symm_o.size(0)
    op_steps = w_o.size(1) // op_chunks
    n_reads = reads.size(0)
    attn_top_k = 2048
    remote = torch.ops.symm_mem.get_remote_tensors(symm_o, group_name)
    # the routed path's
    latent = r_out.size(1)
    r_chunks = part_g.size(0)
    n_exp = bias.size(0)
    r_chunk_steps = xr_k.size(1) // r_chunks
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

    # F1. the projection: FP32 partials of K chunks (BF16 MMAs)
    for xp_n, xp_c in hl.tile([nx, x_chunks], block_size=[128, 1]):
        xp_acc = hl.zeros([xp_n, m_rows], dtype=torch.float32)
        for xp_k in hl.tile(x_steps, block_size=1):
            xp_step = xp_c.begin * x_steps + xp_k.begin
            xp_acc = hl.dot(w_x[xp_n, xp_step, :], x_k[:, xp_step, :].T, acc=xp_acc)
        part_x[xp_c.begin, :, xp_n] = xp_acc.T[None, :, :]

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

    # F4. q per (token, 512 columns): the partials in chunk order, BF16
    for qo_t, qo_c in hl.tile([tokens, q_cols // 512], block_size=[1, 1]):
        _q_task(qo_t, qo_c, part_x, q_out, x_chunks)

    # F5. K / V per token: two 128-groups each, E4M3 at a UE8M0 scale, into the slot
    for kv_t in hl.tile(tokens, block_size=1):
        kv_slot = loc[kv_t.begin]
        if kv_slot >= 0:
            _kv_store(
                part_x,
                k_cache,
                v_cache,
                kv_scales,
                kv_t.begin,
                kv_slot,
                q_cols,
                x_chunks,
                kv_floor,
            )

    # F6. the index key per token: LayerNorm (FP32, BF16), E4M3 at a UE8M0 scale, into the
    # index-K cache's page
    for ik_t in hl.tile(tokens, block_size=1):
        ik_slot = loc[ik_t.begin]
        if ik_slot >= 0:
            _index_key_task(
                ik_t.begin,
                ik_slot,
                part_x,
                kn_w,
                kn_b,
                cache_keys,
                cache_scales,
                kr_off,
                x_chunks,
                page,
                ln_eps,
                idx_floor,
            )

    # F7. a dense step's rows: all their keys' slots (the top-k takes a short request whole)
    for ds_t in hl.tile(tokens, block_size=1):
        _dense_slots(
            ds_t.begin, hl.arange(attn_top_k), page_table, lengths, slots, pages_w, page
        )

    # R2. the top-10 per token (FP32 logits: the partials in chunk order) and its pick map
    for tk_t in hl.tile(tokens, block_size=1):
        _topk_task(tk_t.begin, part_g, bias, ids, wts, picks, r_chunks, scale)

    # R3. the latent: the partials in chunk order, BF16 (the GEMM's output); MXFP8 per 32,
    # its bytes step-major
    for lt_t, lt_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _latent_task(lt_t, lt_c, part_f, x_flat, x_s_flat, r_chunks, m_rows)

    # A1. the sparse MQA per (token, split): the split's picks in blocks, swapped
    # operands, the online softmax in the log2 domain (sparse_mqa_prefill_triton's FP8 loop)
    for sp_t, sp_s in hl.tile([tokens, n_splits], block_size=[1, 1]):
        sp_tok = sp_t.begin
        sp_q, sp_lo, sp_hi, sp_m, sp_l, sp_acc, sp_lo_half = _mqa_begin(
            sp_tok, sp_s.begin, q, lengths, q_scale, n_splits, attn_top_k
        )
        for sp_i in hl.tile(
            (sp_hi - sp_lo + pick_block - 1) // pick_block, block_size=1
        ):
            sp_m, sp_l, sp_acc = _mqa_step(
                sp_tok,
                sp_lo + sp_i.begin * pick_block,
                sp_hi,
                pick_block,
                slots,
                k_cache,
                v_cache,
                kv_scales,
                sp_q,
                sp_lo_half,
                sp_m,
                sp_l,
                sp_acc,
            )
        _mqa_end(sp_tok, sp_s.begin, sp_m, sp_l, sp_acc, part, lse)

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

    # A2. the splits merged per (token, head): weights 2^(lse - max), normalized; BF16
    for mg_t, mg_h in hl.tile([tokens, 8], block_size=[1, 1]):
        _merge_task(mg_t, mg_h, lse, part, o)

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

    # A3. o_proj in K chunks -> this rank's partials (BF16), one a chunk
    for op_n, op_c in hl.tile([hidden, op_chunks], block_size=[op_rows, 1]):
        op_acc = hl.zeros([op_n, m_rows], dtype=torch.float32)
        for op_k in hl.tile(op_steps, block_size=1):
            op_step = op_c.begin * op_steps + op_k.begin
            op_acc = hl.dot(w_o[op_n, op_step, :], o_k[:, op_step, :].T, acc=op_acc)
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm_o[op_c.begin, :, op_n] = op_acc.T.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # A4. the partials in rank order (BF16: the all-reduce's row), the wide-residual write,
    # the next reads (BF16) + their squares
    # (over every row of the partials: the in-band transport has each rank read all of
    # them; a row past T reads and drops them)
    for ta_t, ta_c in hl.tile([m_rows, hidden], block_size=[tail_rows, 512]):
        ta_u = _chunked_peer_sum(remote, ta_t, ta_c, op_chunks)
        if ta_t.begin < tokens:
            _wide_tail_a(ta_u, ta_t, ta_c, streams, conn, reads, rd, ss, n_reads)
    # the next block's input norm(s)
    for tb_t, tb_c in hl.tile([tokens, hidden], block_size=[tail_rows, 512]):
        _wide_tail_b(tb_t, tb_c, rd, ss, norm_next, out, n_reads, hidden, eps)

    # R6. finalize per (token, 512 columns): the routes weighted in pick order (FP32), BF16
    for f2_t, f2_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _finalize_task(f2_t, f2_c, g2, wts, r_out)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(["x_k", "w_x"]) | attn_out.RING_LOADS | _routed.RING_LOADS


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    # 5 stages up to 16 rows; at 32 the sparse MQA's SMEM beside the ring leaves room for 4
    m = int(
        bound.fake_args[list(m5f_sattn_dense_tp4.signature.parameters).index("o")].size(
            0
        )
    )
    stages = int(os.environ.get("M5F_DFUSED_STAGES", "0")) or (5 if m <= 16 else 4)
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=int(os.environ.get("M5F_OUT_WARPS", "0")) or 4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def front_scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The front roots' scratch at ``rows(T)``."""

    def z(*size: int, dtype=torch.float32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "part_x": z(attn_front.X_CHUNKS, rows(tokens), _setup.X_ROWS),
        "q_out": z(tokens, _setup.Q_HEADS * _setup.HEAD_D, dtype=torch.bfloat16),
        "slots": z(tokens, _setup.TOPK, dtype=torch.int32),
    }


def kernel_args(
    x,
    loc,
    lengths,
    page_table,
    kv: dict,
    w: dict,
    streams,
    symm_o,
    group_name,
    xr,
    rw: dict,
    experts: dict,
    scale,
    out=None,
    r_out=None,
    eps=_setup.NORM_EPS,
    clamp=_setup.CLAMP,
    kv_floor: float = 0.0,
):
    """``m5f_sattn_dense_tp4``'s arguments: the attention input ``x`` [rows(T), 5632] (BF16,
    rows past T: any values), the window's slots ``loc`` [T], the rows' key counts (each at
    most 2048), the per-row page table [T, W], the caches ``kv`` (k_cache, v_cache,
    kv_scales, index_k), the weights (``_setup.attn_weights``), the streams, ``symm_o``
    [OP_CHUNKS, rows(T), 5632]; then the routed input ``xr`` [rows(T), 5632] (rows past T: any
    values), the head weights ``rw`` (``w_gate``, ``w_fc1``, ``bias``), the expert views
    (``_routed.weight_views``), the routed scale; ``out`` [R, T, 5632] / ``r_out`` [T, 1536]
    (BF16) default to scratch."""
    tokens = loc.size(0)
    M, H = rows(tokens), _setup.HIDDEN
    assert x.size(0) == M and symm_o.size(1) == M, (
        tuple(x.shape),
        tuple(symm_o.shape),
        tokens,
    )
    QC = _setup.Q_HEADS * _setup.HEAD_D
    fs = front_scratch(x.device, tokens)
    sc = attn_out.scratch(x.device, tokens, w["reads"].size(0), M)
    ik = kv["index_k"]
    pages = ik.size(0)
    return (
        x.view(M, H // 128, 128),
        w["w_x"].view(-1, H // 128, 128),
        w["kn_w"],
        w["kn_b"],
        loc,
        page_table,
        ik.view(torch.float8_e4m3fn).view(pages, 66, 128),
        ik.view(torch.float32).view(pages, 2112),
        fs["part_x"],
        fs["q_out"],
        fs["slots"],
        lengths,
        kv["k_cache"],
        kv["v_cache"],
        kv["kv_scales"],
        w["w_o"].view(H, QC // 128, 128),
        streams,
        w["conn"],
        w["reads"],
        w["norm_next"],
        sc["part"],
        sc["lse"],
        sc["o"],
        sc["o"].view(M, QC // 128, 128),
        symm_o,
        sc["rd"],
        sc["ss"],
        sc["out"] if out is None else out,
        *_routed.head_tensors(xr, rw, experts, tokens, r_out),
        group_name,
        eps,
        (_setup.HEAD_D**-0.5) * math.log2(math.e),
        attn_out.pick_block(tokens),
        tail_rows(tokens),
        int(os.environ.get("M5F_OPO_ROWS", "64")),
        *_routed.head_constants(scale, clamp),
        kv_floor,
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(
        m5f_sattn_dense_tp4, "DFUSED", mk_config, args, "lengths"
    )


def _arg(args: tuple, name: str) -> torch.Tensor:
    return args[list(m5f_sattn_dense_tp4.signature.parameters).index(name)]


def routed_out(args: tuple) -> torch.Tensor:
    """The launch's routed latent partial [T, 1536] (BF16)."""
    return _arg(args, "r_out")


# ---------------------------------------------------------------------------- check / timing

NREADS = int(os.environ.get("NREADS", "2"))
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))
# each request's context before its window (cycled): all dense (context + window <= 2048)
DCTXS = tuple(int(c) for c in os.environ.get("DCTXS", "700,1500,300,2040").split(","))


def _inputs(B, rank, device, seed):
    W, H = _setup.WINDOW, _setup.HIDDEN
    T = B * W
    ctxs = [DCTXS[b % len(DCTXS)] for b in range(B)]
    assert all(c + W <= _setup.TOPK for c in ctxs), ctxs
    kv, pt_rows, lengths, loc = attn_front.make_caches(B, ctxs, device, seed=seed)
    g = torch.Generator(device=device).manual_seed(41 + seed + 100 * rank)
    gx = torch.Generator(device=device).manual_seed(40 + seed)  # replicated block input
    x = torch.zeros(rows(T), H, device=device, dtype=torch.bfloat16)
    x[:T] = torch.randn(T, H, generator=gx, device=device).to(torch.bfloat16)
    gs = torch.Generator(device=device).manual_seed(31 + seed)  # replicated streams
    streams = torch.randn(T, 3, H, generator=gs, device=device) * 2.0
    xr = torch.randn(rows(T), H, generator=g, device=device).to(torch.bfloat16)
    return kv, pt_rows, lengths, loc, x, streams, xr, ctxs


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """The attention outputs against the standalone front + out MKs on the same inputs (the
    caches, q, slots, o, streams, next inputs; 2e-2: their MMAs at 8 rows below 16 tokens);
    the routed path as ``m5f_sgdp_routed_tp4``'s
    check (PyTorch, FlashInfer's CuteDSL experts on the kernel's latent and routes)."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.attn_weights(SIM_WORLD or world, rank=rank, device=device)
    w["reads"] = w["reads"][:NREADS].contiguous()
    w["norm_next"] = w["norm_next"][:NREADS].contiguous()
    rw = synthetic(0, device)
    ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
    ok = True
    H = _setup.HIDDEN
    for B in REQS:
        T = B * _setup.WINDOW
        kv, pt_rows, lengths, loc, x, streams, xr, ctxs = _inputs(B, rank, device, B)
        # the reference: the front MK, then the out MK on its queries and slots
        kv0 = {k: v.clone() for k, v in kv.items()}
        streams0 = streams.clone()
        xf = torch.zeros(attn_front.rows(T), H, device=device, dtype=torch.bfloat16)
        xf[:T] = x[:T]
        fa = attn_front.kernel_args(xf, w, loc, lengths, pt_rows, kv0)
        attn_front.compile_kernel(fa)(*fa)
        torch.cuda.synchronize()
        fsc = attn_front.scratch(device, T, pt_rows.size(1))
        q_ref, slots_ref = fsc["q_out"].clone(), fsc["slots"].clone()
        symm8 = symmetric_buffer(
            (attn_out.OP_CHUNKS, attn_out.rows(T), H),
            torch.bfloat16,
            group.group_name,
            device,
        )
        dist.barrier()
        oa = attn_out.kernel_args(
            q_ref, slots_ref, lengths, kv0, w, streams0, symm8, group.group_name
        )
        attn_out.compile_kernel(oa)(*oa)
        torch.cuda.synchronize()
        o_ref = attn_out.scratch(device, T, NREADS)["o"][:T].clone()
        out_ref = oa[
            list(attn_out.m5f_attn_out_tp4.signature.parameters).index("out")
        ].clone()
        symm = symmetric_buffer(
            (attn_out.OP_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
        )
        dist.barrier()
        args = kernel_args(
            x,
            loc,
            lengths,
            pt_rows,
            kv,
            w,
            streams,
            symm,
            group.group_name,
            xr,
            rw,
            ev,
            SCALE,
        )
        fn = compile_kernel(args)
        fn(*args)
        torch.cuda.synchronize()
        lines = []
        # 2e-2: the front MK's projection at 8 rows below 16 tokens (here 16)
        ok &= report(lines, "q", _arg(args, "q_out"), q_ref, 2e-2)
        same = torch.equal(_arg(args, "slots"), slots_ref)
        lines.append(f"  slots exact: {same}")
        ok &= same
        for name in ("k_cache", "v_cache"):
            ok &= report(
                lines, name, kv[name][loc].float(), kv0[name][loc].float(), 1e-6
            )
        ok &= report(
            lines, "kv scales", kv["kv_scales"][loc], kv0["kv_scales"][loc], 1e-6
        )
        same = torch.equal(kv["index_k"], kv0["index_k"])
        lines.append(f"  index cache exact: {same}")
        ok &= same
        ok &= report(lines, "attention out", _arg(args, "o")[:T], o_ref, 2e-2)
        ok &= report(lines, "streams", streams, streams0, 2e-2)
        ok &= report(lines, "next inputs", _arg(args, "out"), out_ref, 2e-2)
        r_ids, r_wts, _xd, r_xq, r_xs = reference_head(xr[:T], rw)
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
        xd = (
            xq.float().view(T, -1, 32) * torch.exp2(xs.float() - 127.0)[..., None]
        ).view(T, -1)
        r = routed_out(args)
        ok &= report(
            lines, "routed out vs torch", r, reference_experts(xd, ids, wt, rw), 2e-2
        )
        fi = flashinfer_experts(xq, xs, ids.contiguous(), wt.contiguous(), rw)
        if fi is not None:
            ok &= report(lines, "routed out vs FlashInfer", r, fi, 2e-2)
        if verbose:
            say(f"rank{rank} B={B} T={T} ctxs={ctxs}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_sattn_dense_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    H = _setup.HIDDEN
    results = {}
    for B in REQS:
        T = B * _setup.WINDOW
        symms = [
            symmetric_buffer(
                (attn_out.OP_CHUNKS, rows(T), H),
                torch.bfloat16,
                group.group_name,
                device,
            )
            for _ in range(2)
        ]
        calls = []
        for li in range(layers):
            w = _setup.attn_weights(
                SIM_WORLD or world, rank=rank, seed=li, device=device
            )
            w["reads"] = w["reads"][:NREADS].contiguous()
            w["norm_next"] = w["norm_next"][:NREADS].contiguous()
            rw = synthetic(li, device)
            ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
            kv, pt_rows, lengths, loc, x, streams, xr, _ctxs = _inputs(
                B, rank, device, li
            )
            args = kernel_args(
                x,
                loc,
                lengths,
                pt_rows,
                kv,
                w,
                streams,
                symms[li % 2],
                group.group_name,
                xr,
                rw,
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
                f"m5f_sattn_dense_tp4 B={B} T={T}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_sattn_dense_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_sattn_dense_tp4",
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
