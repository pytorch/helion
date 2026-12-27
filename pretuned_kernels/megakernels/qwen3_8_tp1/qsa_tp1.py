# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) QSA attention chain of a target-verify
window (B requests x 4 rows, B <= 8) as two Gluon megakernels, from the
attention input (the HC read's output) to the o_proj output (``_qsa`` has the
model and the reference):

``q38_qsa_front`` (roots in launch order; one persistent CTA per SM, TMA ring):
  1. the window rows' rope cos | sin; 2. the top-512's level-0 histograms zeroed;
  3-5. k | v, q and index_qk projections: (K chunk, weight rows) tasks, FP32 partials;
  6. k | v prep per (request, KV head): k norm + rope, v; the window's K / V into
     the pool at ``out_cache_loc`` (slot 0: a padding row, skipped);
  7. q prep per (head, request): GemmaRMSNorm + rope -> the attention's queries,
     laid out [request, KV head, 64 rows (row j * 12 + head i; 48.. zero), 256];
  8. indexer prep per request: index q norm + rope (eager roundings), the raw
     index keys and their rope positions into the pending ring;
  9. compress per request: each row closing a group of 4 writes its compressed key;
  10. dense splits per (request, KV head, pages): when every row of the request
      has at most 512 groups (top-512 takes them all: every token up to the row's
      position), all 4 rows x 12 heads as one 64-row query tile with a causal mask;
  11. logits per (request, page lane) of the rows with more than 512 groups, which
      also histogram them (the top-512's level 0, a lane's adds in one of its copies);
  12. top-512 candidates per worker (SM-filling workers dealt to the rows in proportion
      to their chunks, ``_flash_decode``'s planner): each chunk's keys in or above the
      row's level-0 threshold bin appended to the row's candidate list;
  13. top-512 picks per row: the exact top-512 of its candidates in registers
      (``_topk``), placed in group order (all groups when a row has at most 512,
      without reading its logits; a row whose list outgrows its buffer streams its logits);
  14. the gate projection (read by the out MK's merge): after the top-512, so its weight
      stream runs beside the picks rather than ahead of the dense splits and the logits;
  15. sparse splits per (row, KV head, split of 128, 256 or 320 entries): the row's expanded
      selection (its groups' tokens + its uncompressed tail) gathered from the pool
      by slot, the row's 12 heads as a 16-row query tile.

``q38_qsa_out``:
  1. merge per (row, KV head, columns): the active splits, the output gate
     bf16(attn * sigmoid(gate));
  2. o_proj per (K chunk, 128 rows): FP32 partials;
  3. the K chunks summed in order -> the output (BF16).

Every split sum runs in a fixed order (the top-512's histograms count by integer
atomics): deterministic run to run. With ``fold`` (``Q38_QSA_FOLD=1``) o_proj sums its
K chunks by FP32 atomics into ``o_sum`` (the next HC write reads them) and the out MK
has no step 3.

``main()`` checks the chain against ``_qsa.reference`` (FP32) on synthetic
weights and pools (dense, sparse and mixed windows of 1 / 2 / 4 / 8 requests)
and times it::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/qsa_tp1.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys

from pretuned_kernels.megakernels import _flash_decode
from pretuned_kernels.megakernels import _topk
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.qwen3_8_tp1 import _hc
from pretuned_kernels.megakernels.qwen3_8_tp1 import _qsa
from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1
import torch

import helion
import helion.language as hl

# K chunks of the projections (2560 / KC each) and of o_proj (6144 / OC = 1024: 4 heads): one task a
# (128 rows, K chunk); a wave of fewer, longer tasks streams faster than 1.6 waves of short ones
KC = int(os.environ.get("Q38_QSA_KC", "2"))
OC = int(os.environ.get("Q38_QSA_OC", "6"))
# pages per dense split (a dense request has <= 2051 tokens: 33 pages): 1 up to 8 rows (more, shorter
# tasks), 2 beyond (half the tasks beside the gate stream)
DPP = int(os.environ.get("Q38_QSA_DPP", "1"))
DPP_WIDE = int(os.environ.get("Q38_QSA_DPP_WIDE", "2"))


def _splits(tokens: int) -> int:
    return 33 if (DPP if tokens <= 8 else DPP_WIDE) == 1 else 17


# the gate projection's K chunks (48 * GKC tasks): 1 up to 16 rows (fewer lanes beside the attention), 2 at 32
# (mma.sync from 32 rows: a 20-step task outlasts the attention)
GKC = int(os.environ.get("Q38_QSA_GKC", "1"))
GKC_WIDE = int(os.environ.get("Q38_QSA_GKC_WIDE", "2"))
MGS = int(
    os.environ.get("Q38_QSA_MGS", "8")
)  # merge: dense splits per step (their loads issue together)


# a draft decode step's (one row a request) up to 4 rows: 2 (their short attention leaves the 48 gate tasks the
# front's tail; 8 rows' outlasts them)
DEC_GKC = int(os.environ.get("Q38_QSA_DEC_GKC", "2"))


def _gkc(tokens: int, decode: bool = False) -> int:
    if decode and tokens <= 4:
        return DEC_GKC
    return GKC if tokens <= 16 else GKC_WIDE


def _sparse_entries(tokens: int) -> int:
    """Selected entries a sparse attention task takes: 128 for one request's window, 256 from two
    requests (or five draft decode rows) on, 320 beyond four requests (7 splits a row: the root's tasks
    in 3 waves), where the root has tasks to spare (fewer, longer tasks)."""
    return 128 if tokens <= 4 else (256 if tokens <= 16 else 320)


def _sparse_splits(tokens: int) -> int:
    """Sparse splits a row: the expanded selection (2048 + 3 entries) and a draft decode tail of 4."""
    return -(-(2048 + 3 + 4) // _sparse_entries(tokens))


LOGIT_LANES = 128  # logits page lanes a request at most (compressed pages round-robin)
TOPK_CHUNK = 1024  # the top-512's logits a task an iteration (the front's tk_chunk)
TOPK_COPIES = 2  # the top-512's level-0 histogram copies (a logits lane adds to copy lane % 2: half the atomics on a request's hot bins)
TOPK_CAND = 2048  # a row's top-512 candidates in registers (tk_buf's length; more: the row streams its logits, as many an iteration)
LOG2E = 1.4426950408889634


@functools.cache
def _sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _logit_lanes(device, batch: int) -> int:
    """Logits page lanes a request: one wave of logits tasks (batch x lanes within the SMs), at most
    LOGIT_LANES (a wider lane count at one request loses)."""
    return max(1, min(LOGIT_LANES, _sms(device) // batch))


def _tokb(tokens: int) -> int:
    """The projections' token tile (their MMAs' N)."""
    return 8 if tokens <= 8 else (16 if tokens <= 16 else 32)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_qsa_front(
    x,  # [T, KC, 2560 / KC] bf16: the attention input in K chunks (a view)
    w_q,  # [24, 2, 256, KC, 2560 / KC] bf16: qkv_proj's q | gate rows per head (a view)
    w_kv,  # [2, 2, 256, KC, 2560 / KC] bf16: qkv_proj's (k | v, KV head) rows (a view)
    w_idx,  # [5, 128, KC, 2560 / KC] bf16: index_qk_proj per index head (a view)
    xg,  # [T, GKC, 2560 / GKC] bf16: the attention input in the gate's K chunks (a view)
    w_g,  # [24, 2, 256, GKC, 2560 / GKC] bf16: qkv_proj's q | gate rows per head in the gate's K chunks (a view)
    q_norm,  # [256] bf16
    k_norm,  # [256] bf16
    iq_norm,  # [128] bf16
    ik_norm,  # [128] bf16
    cos_sin,  # [max_pos, 64] fp32
    amap,  # [32] int64: the mrope axis of each rotary pair
    positions,  # [3, T] int64
    k_cache,  # [slots, 2, 256] bf16
    v_cache,  # [slots, 2, 256] bf16
    k_pages,  # [pages, 64, 2, 256] bf16: the K pool by page (a view)
    v_halves,  # [pages, 64, 2, 2, 128] bf16: the V pool by page and column half (a view)
    loc,  # [T] int64: out_cache_loc
    ring_k,  # [ring slots, 128] bf16: this layer's pending ring (a view)
    ring_pos,  # [ring slots, 3] int64
    comp,  # [compressed slots, 128] bf16: this layer's compressed cache (a view)
    state_slots,  # [T] int64
    ring_locs,  # [T, 4] int32
    write_locs,  # [T] int32
    comp_lens,  # [T] int32
    page_table,  # [T, MP] int32: compressed pages (full-KV page ids)
    r2t,  # [request slots, width] int32: req_to_token
    row_req,  # [T] int32
    row_len,  # [T] int32: each row's length (its position + 1)
    q_parts,  # [KC, T, 24, 256] fp32 scratch
    kv_parts,  # [KC, T, 2, 2, 256] fp32 scratch: (k | v, KV head)
    idx_parts,  # [KC, T, 5, 128] fp32 scratch
    cs_ws,  # [T, 2, 64] fp32 scratch: the window rows' rope cos | sin
    g_parts,  # [GKC, T, 24, 256] fp32 out: the output gate's K-chunk partials (the out MK's merge)
    q_attn,  # [B, 2, 64, 256] bf16 scratch: the queries by (request, KV head)
    iq,  # [T, 4, 128] bf16 out: the index queries
    logits,  # [T, LW] fp32 scratch (rows with more than 512 groups)
    tk_cnt,  # [T, level0_width(TOPK_COPIES)] int32 scratch: a row's level-0 histogram copies, then its list length / bin / keys above (zeroed first)
    tk_stat,  # [T, LW / TOPK_CHUNK] int32 scratch: per chunk, its candidates' start in the row's list
    tk_buf,  # [T, 2, TOPK_CAND] int32 scratch: a row's top-512 candidates (keys | groups), a block a chunk
    topk,  # [T, 512] int32 out: the selected groups (-1 past a row's count)
    att_ws,  # [B, 2, S, 64, 256] bf16 out: dense split outputs
    att_halves,  # [B, 2, S, 64, 2, 128] bf16: the same by column half (a distinct view)
    lse_ws,  # [B, 2, S, 64] fp32 out
    sp_ws,  # [T, 2, S, 16, 256] bf16 out: sparse split outputs (the row's 12 heads)
    sp_lse,  # [T, 2, S, 16] fp32 out
    o_sum,  # [T, 2560] fp32: the o_proj sums of the out MK's fold (zeroed here by the rope root)
    sel_len,  # decode: [R] int32, the MTP shared state's captured lengths by request slot (else unused)
    lg_lanes: hl.constexpr = LOGIT_LANES,  # logits page lanes a request (front_args: _logit_lanes)
    fold: hl.constexpr = False,  # on: the out MK sums o_proj by FP32 atomics into o_sum (no reduce root)
    decode: hl.constexpr = False,  # an MTP draft decode step (below)
    tail_w: hl.constexpr = 0,  # decode: the shared state's tail width (the positions drafted since the capture)
    tk_chunk: hl.constexpr = TOPK_CHUNK,  # the top-512's logits a task an iteration (tk_stat's chunk)
    tk_workers: hl.constexpr = 148,  # the top-512 candidates' workers (front_args: the SMs)
) -> None:
    """``decode``: one row per request (W = T / B = 1), the indexer skipped: the roots of the index
    projection / prep, the compress, the logits and the top-512 run no work, and each row attends the
    draft extend's selection reused as SGLang's ``lookup_mtp_sparse_indices`` builds it - the request's
    captured row ``topk[slot]`` ([R, F + tail_w] int32 token positions: the anchor's expansion, valid
    entries first) and the positions ``sel_len[slot]`` .. pos drafted since (at most ``tail_w``) -
    dense (every token up to pos) when the anchor took all its groups (sel_len // 4 <= 512); the rope
    root writes each row's anchor length into ``comp_lens`` (a [T] scratch here) for the out MK. The dense
    path attends [0, min(pos, sel_len + tail_w - 1)]: SGLang's lookup (its tail stops at sel_len + tail_w - 1;
    a captured row has pos <= sel_len + tail_w - 1, NEXTN: tail_w = num_steps + 1), so a dense row has at
    most 2051 + tail_w tokens, within the dense splits; a never-captured or padding slot (sel_len 1)
    attends tokens 0 .. min(pos, tail_w) (SGLang: token 0 and the tail; its output is discarded)."""
    tokens, kc, kk = x.shape
    batch = q_attn.size(0)
    w = tokens // batch  # rows per request: 4 (verify window), 1 (draft decode)
    qrows = q_attn.size(
        2
    )  # the attention's query rows per (request, KV head): W x 12 heads padded (64 / 16)
    splits = att_ws.size(2)
    dpp = 1 if splits >= 33 else 2  # pages per dense split
    qpr = 4 if tokens <= 8 else 8  # q prep rows a task (beyond 8 rows: half the tasks)
    gkc, gk = xg.size(1), xg.size(2)
    tokb = 16 if tokens <= 16 else 32  # (the projections' MMA M: mma.sync from 16 rows)
    tkc2 = (
        1 << (tk_stat.size(1) - 1).bit_length()
    )  # (top-512 chunks a row, a power of 2)
    assert tokens == w * batch and tokens <= 32
    assert (
        not decode or w == 1
    )  # (decode reads the request and its captured length by row)
    head_dim = 256
    idim = 128
    page = 64
    nsp = sp_lse.size(2)  # sparse splits of sqw entries a row
    sqw = _sparse_entries(tokens)
    scale_log2 = 0.0625 * 1.4426950408889634  # head_dim^-0.5 * log2(e)
    iq_f = iq.view(tokens, 4 * idim)  # (the logits' query rows: 4 index heads a row)
    # (the sparse root gathers whole 512 B rows: one a (slot, KV head))
    kvh = k_cache.size(1)
    k_rows = k_cache.view(k_cache.size(0) * kvh, head_dim)
    v_rows = v_cache.view(v_cache.size(0) * kvh, head_dim)
    tk_cnt_1 = tk_cnt.view(tokens * tk_cnt.size(1))
    tkw = tk_cnt.size(1)  # (a row's words: its level-0 copies, then 128)
    tkcp = (tkw - 128) // 2048
    bp2 = 1 << (batch - 1).bit_length()
    tp2 = 1 << (tokens - 1).bit_length()

    hl.pdl_wait()
    hl.prefetch_code()

    # root: the window rows' rope cos | sin over the rotary dims (the preps read them)
    for rp_t in hl.tile(tokens, block_size=tokb):
        rp_cos, rp_sin = _rope_cs(cos_sin, positions, amap, rp_t)
        rp_c = hl.arange(64)
        hl.store(cs_ws, [rp_t.index[:, None], rp_c[None, :] * 0, rp_c[None, :]], rp_cos)
        hl.store(
            cs_ws, [rp_t.index[:, None], rp_c[None, :] * 0 + 1, rp_c[None, :]], rp_sin
        )
        if fold:  # (o_sum's readers - the previous QSA layer's next HC write - finished before this wait)
            for rp_z in hl.tile(o_sum.size(1), block_size=512):
                o_sum[rp_t, rp_z] = hl.zeros([rp_t, rp_z], dtype=torch.float32)
        if decode:  # each row's anchor length (the out MK's merge)
            comp_lens[rp_t] = hl.load(sel_len, [row_req[rp_t]])

    # root: the top-512's level-0 histograms and counts zeroed (their readers, the previous layer's top-512,
    # finished before this wait), in 512-column tasks
    for zc_t, zc_k in hl.tile([tokens, tk_cnt.size(1)], block_size=[tokb, 512]):
        if not decode:
            tk_cnt[zc_t, zc_k] = hl.zeros([zc_t, zc_k], dtype=torch.int32)

    # root: k | v projection, (K chunk, k | v, KV head, 64 rows) (half-size tasks: the k | v preps, which every
    # dense split waits for, start ~4 us earlier)
    for pk_c, pk_s, pk_h, pk_n, pk_t in hl.tile(
        [kc, 2, 2, head_dim, tokens], block_size=[1, 1, 1, 64, tokb]
    ):
        pk_acc = hl.zeros([pk_t, pk_n], dtype=torch.float32)
        for pk_k in hl.tile(kk, block_size=128):
            pk_acc = hl.dot(
                x[pk_t, pk_c.begin, pk_k],
                hl.load(
                    w_kv,
                    [pk_s.begin, pk_h.begin, pk_n, pk_c.begin, pk_k],
                    eviction_policy="evict_first",
                ).T,
                acc=pk_acc,
            )
        kv_parts[pk_c.begin, pk_t, pk_s.begin, pk_h.begin, pk_n] = pk_acc

    # root: q projection, (K chunk, 128 rows, head)
    for pq_c, pq_n, pq_h, pq_t in hl.tile(
        [kc, head_dim, 24, tokens], block_size=[1, 128, 1, tokb]
    ):
        pq_acc = hl.zeros([pq_t, pq_n], dtype=torch.float32)
        for pq_k in hl.tile(kk, block_size=128):
            pq_acc = hl.dot(
                x[pq_t, pq_c.begin, pq_k],
                hl.load(
                    w_q,
                    [pq_h.begin, 0, pq_n, pq_c.begin, pq_k],
                    eviction_policy="evict_first",
                ).T,
                acc=pq_acc,
            )
        q_parts[pq_c.begin, pq_t, pq_h.begin, pq_n] = pq_acc

    # root: index_qk projection, (K chunk, index head) of 128 rows (after the q projection: its tasks run long and
    # the q preps wrap onto the first lanes)
    for pi_c, pi_h, pi_n, pi_t in hl.tile(
        [kc, 5, idim, tokens], block_size=[1, 1, 128, tokb]
    ):
        if not decode:
            pi_acc = hl.zeros([pi_t, pi_n], dtype=torch.float32)
            for pi_k in hl.tile(kk, block_size=128):
                pi_acc = hl.dot(
                    x[pi_t, pi_c.begin, pi_k],
                    hl.load(
                        w_idx,
                        [pi_h.begin, pi_n, pi_c.begin, pi_k],
                        eviction_policy="evict_first",
                    ).T,
                    acc=pi_acc,
                )
            idx_parts[pi_c.begin, pi_t, pi_h.begin, pi_n] = pi_acc

    # (prep order k | v, q, index, compress: at one request the k | v and q preps take the lanes the
    # projections leave idle (the q preps no longer queue behind index projection tasks))
    # root: k | v prep per (request, KV head): the window's K / V into the pool
    for kp_t, kp_h in hl.tile([tokens, 2], block_size=[4, 1]):
        kp_head = kp_h.begin
        kp_cols = hl.arange(head_dim)
        kp_k = _parts_sum5(kv_parts, kc, kp_t, 0, kp_head, kp_cols)
        kp_kr = _parts_sum5(kv_parts, kc, kp_t, 0, kp_head, hl.arange(64))
        kp_v = _parts_sum5(kv_parts, kc, kp_t, 1, kp_head, kp_cols)
        kp_cos, kp_sin = _rope_ws(cs_ws, kp_t)
        kp_n, kp_r = _norm_rope(kp_k, kp_kr, k_norm, kp_cos, kp_sin, False)
        kp_slot = loc[kp_t].to(torch.int64)  # (pool offsets pass 2**31 elements)
        kp_live = kp_slot != 0
        hl.store(
            k_cache,
            [kp_slot[:, None], kp_head + kp_cols[None, :] * 0, kp_cols[None, :]],
            kp_n.to(torch.bfloat16),
            extra_mask=kp_live[:, None] & (kp_cols[None, :] >= 64),
        )
        kp_rc = hl.arange(64)
        hl.store(
            k_cache,
            [kp_slot[:, None], kp_head + kp_rc[None, :] * 0, kp_rc[None, :]],
            kp_r.to(torch.bfloat16),
            extra_mask=kp_live[:, None],
        )
        hl.store(
            v_cache,
            [kp_slot[:, None], kp_head + kp_cols[None, :] * 0, kp_cols[None, :]],
            kp_v.to(torch.bfloat16),
            extra_mask=kp_live[:, None],
        )

    # root: q prep per (head, request): norm + rope -> q_attn rows j * 12 + head % 12
    for qp_h, qp_t in hl.tile([24, tokens], block_size=[1, qpr]):
        qp_head = qp_h.begin
        qp_cols = hl.arange(head_dim)
        qp_x = _parts_sum(q_parts, kc, qp_t, qp_head, qp_cols)
        qp_xr = _parts_sum(q_parts, kc, qp_t, qp_head, hl.arange(64))
        qp_cos, qp_sin = _rope_ws(cs_ws, qp_t)
        qp_n, qp_r = _norm_rope(qp_x, qp_xr, q_norm, qp_cos, qp_sin, False)
        qp_b = qp_t.index // w
        qp_rows = (qp_t.index % w) * 12 + qp_head % 12
        qp_kvh = qp_head // 12
        hl.store(
            q_attn,
            [
                qp_b[:, None],
                qp_kvh + qp_rows[:, None] * 0,
                qp_rows[:, None],
                qp_cols[None, :],
            ],
            qp_n.to(torch.bfloat16),
            extra_mask=qp_cols[None, :] >= 64,
        )
        qp_rc = hl.arange(64)
        hl.store(
            q_attn,
            [
                qp_b[:, None],
                qp_kvh + qp_rows[:, None] * 0,
                qp_rows[:, None],
                qp_rc[None, :],
            ],
            qp_r.to(torch.bfloat16),
        )

    # root: index prep per (request, index head) (0..3: index q, eager rope; 4: the raw keys and
    # their positions into the pending ring)
    for ip_t, ip_h in hl.tile([tokens, 5], block_size=[4, 1]):
        if not decode:
            ip_head = ip_h.begin
            ip_x = _parts_sum(idx_parts, kc, ip_t, ip_head, hl.arange(idim))
            ip_xr = _parts_sum(idx_parts, kc, ip_t, ip_head, hl.arange(64))
            ip_cos, ip_sin = _rope_ws(cs_ws, ip_t)
            ip_n, ip_r = _norm_rope(ip_x, ip_xr, iq_norm, ip_cos, ip_sin, True)
            ip_cols = hl.arange(idim)
            ip_qh = ip_head % 4
            hl.store(
                iq,
                [ip_t.index[:, None], ip_qh + ip_cols[None, :] * 0, ip_cols[None, :]],
                ip_n.to(torch.bfloat16),
                extra_mask=(
                    (ip_cols[None, :] >= 64) & (ip_cols[None, :] * 0 + ip_head < 4)
                ),
            )
            ip_rc = hl.arange(64)
            hl.store(
                iq,
                [ip_t.index[:, None], ip_qh + ip_rc[None, :] * 0, ip_rc[None, :]],
                ip_r.to(torch.bfloat16),
                extra_mask=(ip_rc[None, :] * 0 + ip_head) < 4,
            )
            ip_slot = state_slots[ip_t]
            hl.store(
                ring_k,
                [ip_slot[:, None], ip_cols[None, :]],
                ip_x.to(torch.bfloat16),
                extra_mask=(ip_cols[None, :] * 0 + ip_head) == 4,
            )
            ip_ax = hl.arange(4)
            hl.store(
                ring_pos,
                [ip_slot[:, None], ip_ax[None, :]],
                hl.load(
                    positions,
                    [ip_ax[None, :], ip_t.index[:, None]],
                    extra_mask=ip_ax[None, :] < 3,
                ),
                extra_mask=(ip_ax[None, :] < 3) & ((ip_ax[None, :] * 0 + ip_head) == 4),
            )

    # root: compress per request: each row closing a group of 4 writes its compressed key
    for cp_t in hl.tile(tokens, block_size=4):
        if not decode:
            cp_wl = write_locs[cp_t]
            cp_live = cp_wl != 0
            cp_cols = hl.arange(idim)
            cp_rc = hl.arange(64)
            cp_sum = hl.zeros([cp_t, idim], dtype=torch.float32)
            cp_sumr = hl.zeros([cp_t, 64], dtype=torch.float32)
            for cp_m in hl.static_range(4):
                cp_slot = ring_locs[cp_t, cp_m]
                cp_sum = cp_sum + hl.load(
                    ring_k, [cp_slot[:, None], cp_cols[None, :]]
                ).to(torch.float32)
                cp_sumr = cp_sumr + hl.load(
                    ring_k, [cp_slot[:, None], cp_rc[None, :]]
                ).to(torch.float32)
            cp_mean = (cp_sum * 0.25).to(torch.bfloat16).to(torch.float32)
            cp_meanr = (cp_sumr * 0.25).to(torch.bfloat16).to(torch.float32)
            cp_first = ring_locs[cp_t, 0]
            cp_rot = cp_rc % 32
            cp_pos = hl.load(
                ring_pos, [cp_first[:, None], hl.load(amap, [cp_rot])[None, :]]
            )
            cp_cos = hl.load(cos_sin, [cp_pos, cp_rot[None, :]])
            cp_sin = hl.load(cos_sin, [cp_pos, (cp_rot + 32)[None, :]])
            cp_n, cp_r = _norm_rope(cp_mean, cp_meanr, ik_norm, cp_cos, cp_sin, True)
            hl.store(
                comp,
                [cp_wl[:, None], cp_cols[None, :]],
                cp_n.to(torch.bfloat16),
                extra_mask=cp_live[:, None] & (cp_cols[None, :] >= 64),
            )
            hl.store(
                comp,
                [cp_wl[:, None], cp_rc[None, :]],
                cp_r.to(torch.bfloat16),
                extra_mask=cp_live[:, None],
            )

    # root: dense attention splits per (request, KV head, dpp pages): when every row of the request takes
    # all its groups, every token up to each row's position; one block (no rescale), the output in two
    # column halves (registers). dpp = 2: the two pages side by side (both pages' K / V in flight
    # together, one softmax over the two score blocks; a split past the request's last page re-reads
    # that page, fully masked)
    for ds_b, ds_h, ds_s in hl.tile([batch, 2, splits], block_size=[1, 1, 1]):
        ds_rq = hl.arange(bp2)
        ds_rl = hl.load(row_len, [ds_rq * w + (w - 1)], extra_mask=ds_rq < batch)
        if not decode:
            ds_rc = hl.load(comp_lens, [ds_rq * w + (w - 1)], extra_mask=ds_rq < batch)
        else:  # (the anchor's groups; a dense row attends its anchor's tokens + the tail at most: SGLang's lookup)
            ds_sl = hl.load(
                sel_len,
                [hl.load(row_req, [ds_rq], extra_mask=ds_rq < batch)],
                extra_mask=ds_rq < batch,
            )
            ds_rc = ds_sl // 4
            ds_rl = torch.minimum(ds_rl, ds_sl + tail_w)
        ds_smax = torch.amax(
            torch.where(
                (ds_rq < batch) & (ds_rc <= 512),
                (ds_rl + dpp * page - 1) // (dpp * page),
                0,
            )
        )
        ds_go = ds_s.begin < ds_smax
        if ds_go:
            ds_r0 = ds_b.begin * w
            ds_req = row_req[ds_r0]
            if not decode:
                ds_len = row_len[ds_r0 + (w - 1)]
            else:  # (at most the anchor + the tail)
                ds_len = torch.minimum(row_len[ds_r0], sel_len[ds_req] + tail_w)
            ds_pages = (ds_len + page - 1) // page
            ds_pa = dpp * ds_s.begin
            if not decode:
                ds_live = (comp_lens[ds_r0 + (w - 1)] <= 512) & (ds_pa < ds_pages)
                ds_lim = (
                    row_len[ds_r0]
                    - 1
                    + torch.minimum(
                        hl.arange(qrows) // 12, hl.arange(qrows) * 0 + (w - 1)
                    )
                )
            else:
                ds_live = (sel_len[ds_req] // 4 <= 512) & (ds_pa < ds_pages)
                ds_lim = ds_len - 1 + hl.arange(qrows) * 0
            if ds_live:
                ds_q = hl.load(
                    q_attn,
                    [
                        ds_b.begin,
                        ds_h.begin,
                        hl.arange(qrows)[:, None],
                        hl.arange(head_dim)[None, :],
                    ],
                )
                ds_pg0 = r2t[ds_req, ds_pa * page] // page
                ds_s0 = hl.dot(
                    ds_q, k_pages[ds_pg0, :, ds_h.begin, :].T, out_dtype=torch.float32
                )
                ds_s0 = torch.where(
                    (ds_pa * page + hl.arange(page))[None, :] <= ds_lim[:, None],
                    ds_s0 * scale_log2,
                    float("-inf"),
                )
                if dpp == 1:
                    ds_m = torch.amax(ds_s0, dim=1)
                    ds_ms = torch.where(ds_m == float("-inf"), 0.0, ds_m)
                    ds_p0 = torch.exp2(ds_s0 - ds_ms[:, None])
                    ds_l = torch.sum(ds_p0, dim=1)
                    ds_seen = ds_l > 0.0
                    ds_ls = torch.where(ds_seen, ds_l, 1.0)
                    ds_p0b = ds_p0.to(torch.bfloat16)
                    ds_lo = hl.dot(
                        ds_p0b,
                        v_halves[ds_pg0, :, ds_h.begin, 0, :],
                        out_dtype=torch.float32,
                    )
                    ds_hi = hl.dot(
                        ds_p0b,
                        v_halves[ds_pg0, :, ds_h.begin, 1, :],
                        out_dtype=torch.float32,
                    )
                    att_halves[ds_b.begin, ds_h.begin, ds_s.begin, :, 0, :] = (
                        ds_lo / ds_ls[:, None]
                    ).to(torch.bfloat16)
                    att_halves[ds_b.begin, ds_h.begin, ds_s.begin, :, 1, :] = (
                        ds_hi / ds_ls[:, None]
                    ).to(torch.bfloat16)
                    lse_ws[ds_b.begin, ds_h.begin, ds_s.begin, :] = torch.where(
                        ds_seen, ds_m + torch.log2(ds_ls), float("-inf")
                    )
                else:
                    ds_pg1 = (
                        r2t[
                            ds_req,
                            torch.minimum(ds_pages * 0 + ds_pa + 1, ds_pages - 1)
                            * page,
                        ]
                        // page
                    )
                    ds_s1 = hl.dot(
                        ds_q,
                        k_pages[ds_pg1, :, ds_h.begin, :].T,
                        out_dtype=torch.float32,
                    )
                    ds_s1 = torch.where(
                        ((ds_pa + 1) * page + hl.arange(page))[None, :]
                        <= ds_lim[:, None],
                        ds_s1 * scale_log2,
                        float("-inf"),
                    )
                    ds_m = torch.maximum(
                        torch.amax(ds_s0, dim=1), torch.amax(ds_s1, dim=1)
                    )
                    ds_ms = torch.where(ds_m == float("-inf"), 0.0, ds_m)
                    ds_p0 = torch.exp2(ds_s0 - ds_ms[:, None])
                    ds_p1 = torch.exp2(ds_s1 - ds_ms[:, None])
                    ds_l = torch.sum(ds_p0, dim=1) + torch.sum(ds_p1, dim=1)
                    ds_seen = ds_l > 0.0
                    ds_ls = torch.where(ds_seen, ds_l, 1.0)
                    ds_p0b = ds_p0.to(torch.bfloat16)
                    ds_p1b = ds_p1.to(torch.bfloat16)
                    ds_lo = hl.dot(
                        ds_p0b,
                        v_halves[ds_pg0, :, ds_h.begin, 0, :],
                        out_dtype=torch.float32,
                    )
                    ds_lo = hl.dot(
                        ds_p1b,
                        v_halves[ds_pg1, :, ds_h.begin, 0, :],
                        acc=ds_lo,
                        out_dtype=torch.float32,
                    )
                    ds_hi = hl.dot(
                        ds_p0b,
                        v_halves[ds_pg0, :, ds_h.begin, 1, :],
                        out_dtype=torch.float32,
                    )
                    ds_hi = hl.dot(
                        ds_p1b,
                        v_halves[ds_pg1, :, ds_h.begin, 1, :],
                        acc=ds_hi,
                        out_dtype=torch.float32,
                    )
                    att_halves[ds_b.begin, ds_h.begin, ds_s.begin, :, 0, :] = (
                        ds_lo / ds_ls[:, None]
                    ).to(torch.bfloat16)
                    att_halves[ds_b.begin, ds_h.begin, ds_s.begin, :, 1, :] = (
                        ds_hi / ds_ls[:, None]
                    ).to(torch.bfloat16)
                    lse_ws[ds_b.begin, ds_h.begin, ds_s.begin, :] = torch.where(
                        ds_seen, ds_m + torch.log2(ds_ls), float("-inf")
                    )

    # root: logits per (request, page lane): the request's rows when one has more than 512 groups
    # (after compress); lg_lanes lanes (one wave of tasks), 8 pages an iteration (their page ids, then
    # their 128 keys: independent loads; fewer, larger iterations stream faster at long context), the W rows
    # x 4 index heads as one [128 keys, 16] dot, each page read once for the W rows
    for lg_l, lg_b in hl.tile([lg_lanes, batch], block_size=[1, 1]):
        if not decode:
            lg_rows = lg_b.begin * w + hl.arange(4)
            lg_ns = hl.load(comp_lens, [lg_rows])
            lg_nmax = torch.amax(lg_ns)
            if lg_nmax > 512:
                lg_pages = (lg_nmax + 15) // 16
                lg_q = hl.load(
                    iq_f, [lg_rows[:, None], hl.arange(4 * idim)[None, :]]
                ).reshape(16, idim)  # (row, index head)
                lg_last = lg_b.begin * w + w - 1  # (the request's rows share its pages)
                # (a carried pipeline: the page ids load two iterations ahead, their keys one)
                lg_pv1 = lg_l.begin * 8 + hl.arange(8)
                lg_pg1 = hl.load(
                    page_table, [lg_last, lg_pv1], extra_mask=lg_pv1 < lg_pages
                )
                lg_kr1 = (lg_pg1[:, None] * 16 + hl.arange(16)[None, :]).reshape(128)
                lg_keys1 = hl.load(comp, [lg_kr1[:, None], hl.arange(idim)[None, :]])
                lg_pv2 = lg_pv1 + lg_lanes * 8
                lg_pg2 = hl.load(
                    page_table, [lg_last, lg_pv2], extra_mask=lg_pv2 < lg_pages
                )
                for lg_p0 in hl.grid(lg_l.begin * 8, lg_pages, lg_lanes * 8):
                    lg_pv = lg_p0 + hl.arange(8)
                    lg_keys = lg_keys1
                    lg_kr1 = (lg_pg2[:, None] * 16 + hl.arange(16)[None, :]).reshape(
                        128
                    )
                    lg_keys1 = hl.load(
                        comp, [lg_kr1[:, None], hl.arange(idim)[None, :]]
                    )
                    lg_pv2 = lg_pv + lg_lanes * 16
                    lg_pg2 = hl.load(
                        page_table, [lg_last, lg_pv2], extra_mask=lg_pv2 < lg_pages
                    )
                    lg_s = hl.dot(lg_keys, lg_q.T, out_dtype=torch.float32)  # [128, 16]
                    lg_s = torch.sum(
                        torch.relu(lg_s).reshape(128, 4, 4), dim=2
                    )  # [128, W]
                    lg_cols = (lg_pv[:, None] * 16 + hl.arange(16)[None, :]).reshape(
                        128
                    )
                    lg_v = lg_s.T * 0.08838834764831845  # [W, 128]
                    lg_ok = lg_cols[None, :] < lg_ns[:, None]
                    hl.store(
                        logits,
                        [lg_rows[:, None], lg_cols[None, :]],
                        lg_v,
                        extra_mask=lg_ok,
                    )
                    _topk.count0_rows(  # (the top-512's level-0 histogram: the lane's copy)
                        torch.where(lg_ok, lg_v.view(torch.int32), -1),
                        lg_rows[:, None] * tkw + (lg_l.begin % tkcp) * 2048,
                        tk_cnt_1,
                        4 * 128,
                    )

    # roots: top-512 groups per row (SGLang's fast_topk) of the rows with more than 512 groups (keys: the
    # logits' FP32 bits, logits >= 0; ties in group order, the picks listed in group order), in two roots after
    # the logits root's level-0 histogram:
    #  - candidates: tk_workers workers dealt to the rows in proportion to their chunks of tk_chunk logits
    #    (_flash_decode's planner: a contiguous run of a row's chunks each); a chunk's keys in or above the row's
    #    level-0 threshold bin (every pick, and the bin's other keys) go to the row's candidate list (tk_buf) as one
    #    block, in group order, at the start the row's list length (tk_cnt[row, -1], zeroed with the
    #    histogram) had (tk_stat[row, chunk]);
    #  - picks: a row's exact top-512 of its candidates in registers (_topk: the bits below the level-0 bin),
    #    each pick at its group-order place (_topk.block_places); a row whose list outgrows
    #    tk_buf streams its logits instead (four histogram levels, then the picks chunk by chunk); a row with at most
    #    512 groups lists 0..n-1, -1 past them
    for c1_w in hl.tile(tk_workers, block_size=1):
        if not decode:
            c1_ns = _row_lens(comp_lens, tokens)
            c1_first, c1_count = _flash_decode.proportional_plan(
                _row_chunks(c1_ns, tk_chunk), tk_workers
            )
            c1_row, c1_split, c1_splits = _flash_decode.proportional_split(
                c1_w.begin, c1_first, c1_count
            )
            c1_n = _at(c1_ns, c1_row)
            if c1_n > 512:
                c1_nch = (c1_n + tk_chunk - 1) // tk_chunk
                c1_lo = c1_split * c1_nch // c1_splits
                c1_hi = (c1_split + 1) * c1_nch // c1_splits
                c1_next = _topk.keys(  # (each chunk's keys load an iteration ahead)
                    logits, c1_row, c1_lo * tk_chunk + hl.arange(tk_chunk), c1_n
                )
                # (the level-0 threshold bin: the largest with 512 keys at or above it)
                c1_d, c1_above = _topk.digit(
                    _topk.level0_hist(tk_cnt, c1_row, tkcp), 0, 512
                )
                c1_bin = c1_d << 20  # (_topk.LEVEL0_SHIFT)
                if c1_split == 0:  # (the bin and the keys above it, for the picks root)
                    tk_cnt[c1_row, tkw - 2] = c1_bin
                    tk_cnt[c1_row, tkw - 3] = c1_above
                # (two passes over the run: its candidates counted, one claim of the list, then listed)
                c1_cnt = c1_n * 0
                for c1_c in hl.grid(c1_lo * tk_chunk, c1_hi * tk_chunk, tk_chunk):
                    c1_key = c1_next
                    c1_next = _topk.keys(
                        logits, c1_row, c1_c + tk_chunk + hl.arange(tk_chunk), c1_n
                    )
                    c1_cnt = c1_cnt + _topk.count(c1_key >= c1_bin)
                c1_next = _topk.keys(
                    logits, c1_row, c1_lo * tk_chunk + hl.arange(tk_chunk), c1_n
                )
                c1_run = hl.atomic_add(tk_cnt, [c1_row, tkw - 1], c1_cnt)
                for c1_c in hl.grid(c1_lo * tk_chunk, c1_hi * tk_chunk, tk_chunk):
                    c1_cols = c1_c + hl.arange(tk_chunk)
                    c1_key = c1_next
                    c1_next = _topk.keys(logits, c1_row, c1_cols + tk_chunk, c1_n)
                    c1_keep = c1_key >= c1_bin
                    c1_pos = c1_run + _topk.icumsum(c1_keep) - 1
                    c1_fit = c1_keep & (c1_pos < tk_buf.size(2))
                    hl.store(tk_buf, [c1_row, 0, c1_pos], c1_key, extra_mask=c1_fit)
                    hl.store(tk_buf, [c1_row, 1, c1_pos], c1_cols, extra_mask=c1_fit)
                    tk_stat[c1_row, c1_c // tk_chunk] = c1_run
                    c1_run = c1_run + _topk.count(c1_keep)
    for c2_t in hl.tile(tokens, block_size=1):
        if not decode:
            c2_rr = hl.arange(tp2)
            c2_rc = hl.load(
                comp_lens, [c2_rr // w * w + (w - 1)], extra_mask=c2_rr < tokens
            )
            c2_rmax = torch.amax(
                torch.where((c2_rr < tokens) & (c2_rc > 512), c2_rr + 1, 0)
            )
            c2_row = c2_t.begin
            c2_n = comp_lens[c2_row]
            # (every load the picks need, issued at once: the list's tail past its length is masked later)
            c2_total = tk_cnt[c2_row, tkw - 1]
            c2_bin = tk_cnt[c2_row, tkw - 2]
            c2_above = tk_cnt[c2_row, tkw - 3]
            c2_j = hl.arange(tk_buf.size(2))
            c2_key = hl.load(tk_buf, [c2_row, 0, c2_j])
            c2_col = hl.load(tk_buf, [c2_row, 1, c2_j])
            c2_c = hl.arange(tkc2)
            c2_start = hl.load(
                tk_stat,
                [c2_row, c2_c],
                extra_mask=c2_c < (c2_n + tk_chunk - 1) // tk_chunk,
            )
            if c2_row < c2_rmax:
                c2_small = hl.arange(512)
                hl.store(
                    topk,
                    [c2_row, c2_small],
                    torch.where(c2_small < c2_n, c2_small, -1),
                    extra_mask=(c2_small * 0 + c2_n) <= 512,
                )
                if c2_n > 512:
                    if c2_total <= tk_buf.size(2):
                        c2_ok = c2_j < c2_total
                        # (the 20 bits below the level-0 bin: 5 a level, 32-bin histograms)
                        c2_thr, c2_room = _topk.threshold_in(
                            c2_key, c2_ok, 512, 20, c2_bin >> 20, c2_total, c2_above, 5
                        )
                        c2_eq = c2_ok & (c2_key == c2_thr)
                        c2_take = c2_eq
                        if _topk.count(c2_eq) > c2_room:  # (the first in group order)
                            c2_take = _topk.tie_cut(-c2_col, c2_eq, c2_room)
                        c2_sel = (c2_ok & (c2_key > c2_thr)) | c2_take
                        c2_pos = _topk.block_places(
                            c2_sel, c2_col // tk_chunk, c2_start, tkc2
                        )
                        hl.store(
                            topk,
                            [c2_row, c2_pos],
                            c2_col,
                            extra_mask=c2_sel & (c2_pos < 512),
                        )
                    else:  # (a long list: the row streams its logits)
                        c2_pfx = c2_n * 0
                        c2_above = c2_n * 0
                        for c2_lv in hl.static_range(4):  # (_topk.LEVELS)
                            c2_h = hl.zeros([256], dtype=torch.int32)
                            for c2_s in hl.grid(0, c2_n, tk_buf.size(2)):
                                c2_sk = _topk.keys(
                                    logits,
                                    c2_row,
                                    c2_s + hl.arange(tk_buf.size(2)),
                                    c2_n,
                                )
                                c2_h = c2_h + _topk.level_hist(
                                    c2_sk, c2_sk >= 0, c2_lv, c2_pfx
                                )
                            c2_pfx, c2_above = _topk.level_step(
                                c2_h, c2_above, c2_pfx, c2_lv, 512
                            )
                        c2_sthr, c2_sroom = _topk.finish(c2_n, c2_pfx, c2_above, 512)
                        c2_taken = c2_n * 0
                        c2_ties = c2_n * 0
                        for c2_p in hl.grid(0, c2_n, tk_buf.size(2)):
                            c2_pc = c2_p + hl.arange(tk_buf.size(2))
                            c2_pk = _topk.keys(logits, c2_row, c2_pc, c2_n)
                            c2_ps, c2_pp, c2_taken, c2_ties = _topk.stream_picks(
                                c2_pk, c2_pk >= 0, c2_sthr, c2_sroom, c2_taken, c2_ties
                            )
                            hl.store(
                                topk,
                                [c2_row, c2_pp],
                                c2_pc,
                                extra_mask=c2_ps & (c2_pp < 512),
                            )

    # root: gate projection, (gate K chunk, 128 rows, head) -> the out MK's merge (here, after the top-512: its
    # 48 tasks' weight stream would otherwise hold the dense splits' and the logits lanes' SMs ahead of them)
    for pg_c, pg_n, pg_h, pg_t in hl.tile(
        [gkc, head_dim, 24, tokens], block_size=[1, 128, 1, tokb]
    ):
        pg_acc = hl.zeros([pg_t, pg_n], dtype=torch.float32)
        for pg_k in hl.tile(gk, block_size=128):
            pg_acc = hl.dot(
                xg[pg_t, pg_c.begin, pg_k],
                hl.load(
                    w_g,
                    [pg_h.begin, 1, pg_n, pg_c.begin, pg_k],
                    eviction_policy="evict_first",
                ).T,
                acc=pg_acc,
            )
        g_parts[pg_c.begin, pg_t, pg_h.begin, pg_n] = pg_acc

    hl.pdl_launch_dependents()
    # root: sparse attention splits per (row, KV head, split of sqw entries): the row's
    # expanded selection (online softmax over chunks of 64 entries), the row's 12 heads as a 16-row tile
    for sq_h, sq_q, sq_t in hl.tile([2, nsp, tokens], block_size=[1, 1, 1]):
        sq_rr = hl.arange(tp2)
        if not decode:
            sq_rc = hl.load(
                comp_lens, [sq_rr // w * w + (w - 1)], extra_mask=sq_rr < tokens
            )
        else:  # (the anchor's groups)
            sq_rc = (
                hl.load(
                    sel_len,
                    [hl.load(row_req, [sq_rr], extra_mask=sq_rr < tokens)],
                    extra_mask=sq_rr < tokens,
                )
                // 4
            )
        sq_rmax = torch.amax(
            torch.where((sq_rr < tokens) & (sq_rc > 512), sq_rr + 1, 0)
        )
        sq_go = sq_t.begin < sq_rmax
        if sq_go:
            sq_row = sq_t.begin
            sq_b = sq_row // w
            sq_j = sq_row % w
            sq_len = row_len[sq_row]
            sq_pos = sq_len - 1
            sq_req = row_req[sq_row]
            if not decode:
                sq_n = torch.minimum(comp_lens[sq_row], sq_len * 0 + 512) * 4
                sq_tail0 = (sq_pos + 1) // 4 * 4
                sq_count = sq_n + torch.maximum(sq_len * 0, sq_len - sq_tail0)
            else:  # the anchor's expansion (n entries) + the positions drafted since
                sq_a = sel_len[sq_req]
                sq_n = torch.minimum(sq_a // 4, sq_a * 0 + 512) * 4 + sq_a % 4
                sq_tail0 = sq_a
                sq_count = sq_n + torch.clamp(
                    torch.minimum(sq_len - sq_a, sq_len * 0 + tail_w), min=0
                )
            sq_lo = sq_len * 0 + sq_q.begin * sqw
            sq_hi = torch.minimum(sq_count, sq_lo + sqw)
            if not decode:
                sq_live = (comp_lens[sq_b * w + (w - 1)] > 512) & (sq_lo < sq_hi)
            else:
                sq_live = (sq_a // 4 > 512) & (sq_lo < sq_hi)
            sq_rows = hl.arange(16)
            sq_mine = sq_rows < 12
            sq_cols = hl.arange(head_dim)
            if sq_live:
                sq_qt = hl.load(
                    q_attn,
                    [
                        sq_b,
                        sq_h.begin,
                        (sq_j * 12 + sq_rows)[:, None],
                        sq_cols[None, :],
                    ],
                    extra_mask=sq_mine[:, None],
                )  # (q_attn rows j * 12 .. j * 12 + 11 are this row's)
                sq_max = hl.full([16], float("-inf"), dtype=torch.float32)
                sq_sum = hl.zeros([16], dtype=torch.float32)
                sq_acc = hl.zeros([16, head_dim], dtype=torch.float32)
                for sq_e in hl.grid(sq_lo, sq_hi, 64):
                    sq_c = sq_e + hl.arange(64)
                    if not decode:
                        sq_blk = hl.load(
                            topk, [sq_row, sq_c // 4], extra_mask=sq_c < sq_n
                        )
                        sq_tpos = sq_tail0 + sq_c - sq_n
                        sq_tok = torch.where(
                            sq_c < sq_n,
                            torch.where(sq_blk >= 0, sq_blk * 4 + sq_c % 4, -1),
                            torch.where(
                                (sq_c - sq_n < 3) & (sq_tpos <= sq_pos), sq_tpos, -1
                            ),
                        )
                    else:  # (the captured token rows)
                        sq_tpos = sq_tail0 + sq_c - sq_n
                        sq_tok = torch.where(
                            sq_c < sq_n,
                            hl.load(  # (sq_len * 0 +: the verify images' loop-carried copies keep their order)
                                topk,
                                [sq_len * 0 + sq_req, sq_c],
                                extra_mask=sq_c < sq_n,
                            ),
                            torch.where(
                                (sq_c - sq_n < tail_w) & (sq_tpos <= sq_pos),
                                sq_tpos,
                                -1,
                            ),
                        )
                    sq_ok = (sq_tok >= 0) & (sq_tok < sq_len) & (sq_c < sq_hi)
                    # (int64: a pool's element offsets pass 2**31 from slot 2**31 / 512 on)
                    sq_slot = hl.load(r2t, [sq_req, torch.where(sq_ok, sq_tok, 0)])
                    sq_slot = sq_slot.to(torch.int64)
                    # (the pool row of (slot, KV head))
                    sq_kr = (sq_slot * kvh + sq_h.begin)[:, None]
                    sq_key = hl.load(
                        k_rows, [sq_kr, sq_cols[None, :]], extra_mask=sq_ok[:, None]
                    )
                    sq_val = hl.load(
                        v_rows, [sq_kr, sq_cols[None, :]], extra_mask=sq_ok[:, None]
                    )
                    sq_sc = hl.dot(sq_qt, sq_key.T, out_dtype=torch.float32)
                    sq_sc = torch.where(
                        sq_ok[None, :] & sq_mine[:, None],
                        sq_sc * scale_log2,
                        float("-inf"),
                    )
                    sq_new = torch.maximum(sq_max, torch.amax(sq_sc, dim=1))
                    sq_safe = torch.where(sq_new == float("-inf"), 0.0, sq_new)
                    sq_corr = torch.exp2(sq_max - sq_safe)
                    sq_p = torch.exp2(sq_sc - sq_safe[:, None])
                    sq_acc = hl.dot(
                        sq_p.to(torch.bfloat16),
                        sq_val,
                        acc=sq_acc * sq_corr[:, None],
                        out_dtype=torch.float32,
                    )
                    sq_sum = sq_sum * sq_corr + torch.sum(sq_p, dim=1)
                    sq_max = sq_new
                sq_seen = sq_sum > 0.0
                sq_ss = torch.where(sq_seen, sq_sum, 1.0)
                hl.store(
                    sp_ws,
                    [
                        sq_row,
                        sq_h.begin,
                        sq_q.begin,
                        sq_rows[:, None],
                        sq_cols[None, :],
                    ],
                    (sq_acc / sq_ss[:, None]).to(torch.bfloat16),
                    extra_mask=sq_mine[:, None],
                )
                hl.store(
                    sp_lse,
                    [sq_row, sq_h.begin, sq_q.begin, sq_rows],
                    torch.where(sq_seen, sq_max + torch.log2(sq_ss), float("-inf")),
                    extra_mask=sq_mine,
                )


def _row_lens(comp_lens, rows: int) -> list:
    """Each row's group count (scalar loads: the row count is a build constant)."""
    return [hl.load(comp_lens, [r]) for r in range(rows)]


def _row_chunks(ns: list, chunk: int) -> list:
    """Each row's top-512 work in chunks of ``chunk`` logits (none for a row of at most 512 groups): the
    planner's steps."""
    return [torch.where(n > 512, (n + chunk - 1) // chunk, n * 0) for n in ns]


def _at(vals: list, i):
    """``vals[i]`` for a tensor index ``i`` (a select over the build-constant list)."""
    out = vals[0]
    for r in range(1, len(vals)):
        out = torch.where(i == r, vals[r], out)
    return out


def _parts_sum(parts, kc, t_tile, head, cols):
    """BF16(sum over the K chunks' FP32 partials, in chunk order) of one head's
    rows at columns ``cols`` [t, len(cols)], as FP32."""
    acc = hl.load(
        parts, [0, t_tile.index[:, None], head + cols[None, :] * 0, cols[None, :]]
    )
    for c in hl.static_range(1, kc):
        acc = acc + hl.load(
            parts, [c, t_tile.index[:, None], head + cols[None, :] * 0, cols[None, :]]
        )
    return acc.to(torch.bfloat16).to(torch.float32)


def _parts_sum5(parts, kc, t_tile, which, head, cols):
    """``_parts_sum`` of the (k | v, KV head) partials [KC, T, 2, 2, 256]."""
    acc = hl.load(
        parts,
        [
            0,
            t_tile.index[:, None],
            which + cols[None, :] * 0,
            head + cols[None, :] * 0,
            cols[None, :],
        ],
    )
    for c in hl.static_range(1, kc):
        acc = acc + hl.load(
            parts,
            [
                c,
                t_tile.index[:, None],
                which + cols[None, :] * 0,
                head + cols[None, :] * 0,
                cols[None, :],
            ],
        )
    return acc.to(torch.bfloat16).to(torch.float32)


def _rope_cs(cos_sin, positions, amap, t_tile):
    """cos / sin [t, 64] of the window rows over the rotary dims: dim d uses
    rotary pair d % 32 at the position of that pair's mrope axis."""
    rot = hl.arange(64) % 32
    pos = hl.load(positions, [hl.load(amap, [rot])[None, :], t_tile.index[:, None]])
    cos = hl.load(cos_sin, [pos, rot[None, :]])
    sin = hl.load(cos_sin, [pos, (rot + 32)[None, :]])
    return cos, sin


def _rope_ws(cs_ws, t_tile):
    """The rope root's cos / sin [t, 64] of the window rows."""
    c = hl.arange(64)
    cos = hl.load(cs_ws, [t_tile.index[:, None], c[None, :] * 0, c[None, :]])
    sin = hl.load(cs_ws, [t_tile.index[:, None], c[None, :] * 0 + 1, c[None, :]])
    return cos, sin


def _pair_swap32(x):
    """x [n, w] with its 32-column blocks swapped pairwise (0 <-> 1, 2 <-> 3, ...):
    column d's NeoX rotation partner for d < 64."""
    n = x.size(0)
    w = x.size(1)
    lo, hi = hl.split(x.reshape(n, w // 64, 2, 32).permute(0, 1, 3, 2))
    return hl.join(hi, lo).permute(0, 1, 3, 2).reshape(n, w)


def _norm_rope(x, xr, norm_w, cos, sin, eager):
    """GemmaRMSNorm (BF16) of rows x [t, w] (BF16 values as FP32), ``xr`` [t, 64]
    their rotary dims: (the normed rows [t, w] (their dims >= 64 are the output),
    the NeoX-roped rotary dims [t, 64]). ``eager``: ``qsa_index_q_prep`` /
    ``qsa_index_k_compress``'s rope (cos / sin and each product rounded to BF16),
    else ``fused_qk_gemma_rmsnorm_rope_gate``'s (FP32 math, BF16)."""
    w = x.size(1)
    inv = torch.rsqrt(torch.sum(x * x, dim=1) / w + 1e-6)
    w1 = hl.load(norm_w, [hl.arange(w)]).to(torch.float32) + 1.0
    w1r = hl.load(norm_w, [hl.arange(64)]).to(torch.float32) + 1.0
    xn = (x * inv[:, None] * w1[None, :]).to(torch.bfloat16).to(torch.float32)
    xrn = (xr * inv[:, None] * w1r[None, :]).to(torch.bfloat16).to(torch.float32)
    xp = _pair_swap32(xrn)
    first = hl.arange(64)[None, :] < 32
    if eager:
        c = cos.to(torch.bfloat16).to(torch.float32)
        s = sin.to(torch.bfloat16).to(torch.float32)
        a = (xrn * c).to(torch.bfloat16).to(torch.float32)
        b = (xp * s).to(torch.bfloat16).to(torch.float32)
        rot = torch.where(first, a - b, a + b)
    else:
        rot = torch.where(first, xrn * cos - xp * sin, xrn * cos + xp * sin)
    return xn, rot


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_qsa_out(
    row_len,  # [T] int32: each row's length (its position + 1)
    comp_lens,  # [T] int32 (decode: each row's anchor length, from the front MK)
    w_o,  # [2560, OC, 6144 / OC] bf16: o_proj in K chunks (a view)
    g_parts,  # [KC, T, 24, 256] fp32: the front's output gate K-chunk partials
    att_ws,  # [B, 2, S, 64, 256] bf16: the front's dense split outputs
    lse_ws,  # [B, 2, S, 64] fp32
    sp_ws,  # [T, 2, S, 16, 256] bf16: the front's sparse split outputs (the row's 12 heads)
    sp_lse,  # [T, 2, S, 16] fp32
    attn,  # [T, 24, 256] bf16 out: the attention output (pre-gate)
    ag,  # [T, OC, 6144 / OC] bf16 out: bf16(attn * sigmoid(gate)), o_proj's input
    ag_h,  # [T, 24, 256] bf16: the same by head (a distinct view)
    op_parts,  # [OC, T, 2560] fp32 scratch
    out,  # [T, 2560] bf16 out (not written with ``fold``)
    o_sum,  # [T, 2560] fp32 out with ``fold``: the o_proj sums (FP32 atomics; zeroed by the front MK)
    mg_cfg,  # [MGS, 1 | 2]: the merge's splits per step; 2: o_proj with the weights as M (shape only)
    fold: hl.constexpr = False,  # on: the output is o_sum's FP32 sums (the next HC write rounds them), no reduce
    decode: hl.constexpr = False,  # an MTP draft decode step (``q38_qsa_front``'s)
    tail_w: hl.constexpr = 0,
    # ``hc`` (with ``fold``): the HC launch after the attention folded in (hc_tp1's roots with write + inject + read
    # + route, on o_sum as the block output); the tensors are hc_tp1.kernel_args' (``out_args``' ``hc``)
    hc: hl.constexpr = False,
    hc_route: hl.constexpr = False,  # (``hc``) hc_tp1's ``route`` image: the router logits of x into h_route_logits
    h_r=None,  # [T, 4, 2560] bf16: the residual streams in
    h_r_c=None,  # [T, 20, 512] bf16: the same, by chunk
    h_out_c=None,  # [T, 5, 512] fp32: o_sum by chunk (a view of o_sum)
    h_qlog=None,  # [T, 4, 80] fp32: this write's gate logit partials
    h_w1=None,  # [4, 2560] bf16: the read's hc_norm.weight
    h_w1_f=None,  # [10240] bf16: the same, flat
    h_wd_c=None,  # [320, 20, 512] bf16: input_mix_weight_down by chunk
    h_wu_p=None,  # [4, 2560, 320] bf16: input_mix_weight_up by branch
    h_inj=None,  # [4, 4, 2560] bf16: the read's block_inject_weight
    h_y_c=None,  # [T, 20, 512] bf16 scratch
    h_d_part=None,  # [T, 320, 20] fp32 scratch
    h_sq_part=None,  # [T, 20] fp32 scratch
    h_tvec=None,  # [T, 320] bf16 scratch
    h_r_new_c=None,  # [T, 20, 512] bf16 out: R'
    h_x=None,  # [T, 2560] bf16 out: the FFN's input
    h_qlog_out=None,  # [T, 4, 80] fp32 out: the next write's gate logit partials
    h_sq_rep=None,  # [T, 5, 20] fp32 scratch
    h_router=None,  # [512, 2560] bf16: the next MoE block's router weight
    h_route_logits=None,  # [rows, 512] fp32: x router^T added in (hc_tp1's ``route`` contract)
) -> None:
    kc, tokens = g_parts.size(0), g_parts.size(1)
    w = tokens // att_ws.size(0)  # rows per request
    sqw = _sparse_entries(tokens)  # (the front's sparse split size)
    mcol = 64 if tokens <= 16 else 128  # merge columns a task (one wave of merge tasks)
    mgs = mg_cfg.size(0) * 64 // mcol  # (splits a merge step: the same bytes a step)
    op_wt = mg_cfg.size(1) > 1  # o_proj with the weights as M (tcgen05)
    dpp = 1 if att_ws.size(2) >= 33 else 2  # pages per dense split
    hidden, oc, ok = w_o.shape
    tokb = 16 if tokens <= 16 else 32  # (the projections' MMA M: mma.sync from 16 rows)
    assert tokens <= 32
    assert not decode or w == 1
    head_dim = 256
    page = 64
    assert not hc or (fold and not decode)
    # (``hc``: hc_tp1's tiles at these rows)
    h_tokb = 8 if tokens <= 8 else (16 if tokens <= 16 else 32)
    h_own_y = 1 < tokens <= 8
    h_ft_rows = 16 if h_own_y else 32
    h_prep_rows = 4 if tokens <= 16 else 8

    hl.pdl_wait()
    hl.prefetch_code()

    # root: merge per (row, KV head, mcol columns): the active splits in order (online); the output gate
    for mg_t, mg_h, mg_c in hl.tile([tokens, 2, head_dim], block_size=[1, 1, mcol]):
        mg_row = mg_t.begin
        mg_b = mg_row // w
        mg_j = mg_row % w
        mg_r0 = mg_b * w
        if not decode:
            mg_dense = comp_lens[mg_r0 + (w - 1)] <= 512
            mg_rl = row_len[mg_r0 + (w - 1)]
        else:  # (comp_lens: the anchor lengths; a dense row attends at most its anchor + the tail, as the front)
            mg_dense = comp_lens[mg_r0 + (w - 1)] // 4 <= 512
            mg_rl = torch.minimum(row_len[mg_r0], comp_lens[mg_r0] + tail_w)
        mg_act = torch.where(
            mg_dense, (mg_rl + dpp * page - 1) // (dpp * page), 0
        )  # (dpp pages a split: dense rows have at most 2051 + tail_w tokens, within the front's splits)
        mg_len = row_len[mg_row]
        if not decode:
            mg_n = torch.minimum(comp_lens[mg_row], mg_len * 0 + 512) * 4
            mg_count = mg_n + torch.maximum(mg_len * 0, mg_len - (mg_len // 4 * 4))
        else:
            mg_a = comp_lens[mg_row]
            mg_n = torch.minimum(mg_a // 4, mg_a * 0 + 512) * 4 + mg_a % 4
            mg_count = mg_n + torch.clamp(
                torch.minimum(mg_len - mg_a, mg_len * 0 + tail_w), min=0
            )
        mg_splits = torch.where(mg_dense, 0, (mg_count + sqw - 1) // sqw)
        mg_i = hl.arange(16)
        mg_live_i = mg_i < 12
        mg_qrow = mg_j * 12 + torch.where(
            mg_live_i, mg_i, 0
        )  # the q_attn rows of this row's 12 heads
        mg_cols = mg_c.index
        mg_u2 = hl.arange(mgs)[:, None]
        mg_u3 = hl.arange(mgs)[:, None, None]
        mg_q2 = mg_qrow[None, :]
        mg_q3 = mg_qrow[None, :, None]
        mg_c3 = mg_cols[None, None, :]
        mg_m = hl.full([16], float("-inf"), dtype=torch.float32)
        mg_den = hl.zeros([16], dtype=torch.float32)
        mg_num = hl.zeros([16, mg_c], dtype=torch.float32)
        # (mgs splits a step: their loads issue together)
        for mg_s0 in hl.grid(0, mg_act.to(torch.int32), mgs):
            mg_ok2 = (mg_s0 + mg_u2) < mg_act
            mg_l = hl.load(
                lse_ws, [mg_b, mg_h.begin, mg_s0 + mg_u2, mg_q2], extra_mask=mg_ok2
            )
            mg_l = torch.where(mg_ok2, mg_l, float("-inf"))
            mg_v = hl.load(
                att_ws,
                [mg_b, mg_h.begin, mg_s0 + mg_u3, mg_q3, mg_c3],
                extra_mask=(mg_s0 + mg_u3) < mg_act,
            ).to(torch.float32)
            mg_new = torch.maximum(mg_m, torch.amax(mg_l, dim=0))
            mg_safe = torch.where(mg_new == float("-inf"), 0.0, mg_new)
            mg_cr = torch.exp2(mg_m - mg_safe)
            mg_w = torch.exp2(mg_l - mg_safe[None, :])
            mg_num = mg_num * mg_cr[:, None] + torch.sum(mg_w[:, :, None] * mg_v, dim=0)
            mg_den = mg_den * mg_cr + torch.sum(mg_w, dim=0)
            mg_m = mg_new
        mg_i2 = mg_i[None, :]
        mg_i3 = mg_i[None, :, None]
        for mg_p0 in hl.grid(0, mg_splits.to(torch.int32), mgs):
            mg_okq = (mg_p0 + mg_u2) < mg_splits
            mg_l = hl.load(
                sp_lse, [mg_row, mg_h.begin, mg_p0 + mg_u2, mg_i2], extra_mask=mg_okq
            )
            mg_l = torch.where(mg_okq, mg_l, float("-inf"))
            mg_v = hl.load(
                sp_ws,
                [mg_row, mg_h.begin, mg_p0 + mg_u3, mg_i3, mg_c3],
                extra_mask=(mg_p0 + mg_u3) < mg_splits,
            ).to(torch.float32)
            mg_new = torch.maximum(mg_m, torch.amax(mg_l, dim=0))
            mg_safe = torch.where(mg_new == float("-inf"), 0.0, mg_new)
            mg_cr = torch.exp2(mg_m - mg_safe)
            mg_w = torch.exp2(mg_l - mg_safe[None, :])
            mg_num = mg_num * mg_cr[:, None] + torch.sum(mg_w[:, :, None] * mg_v, dim=0)
            mg_den = mg_den * mg_cr + torch.sum(mg_w, dim=0)
            mg_m = mg_new
        mg_attn = (mg_num / torch.where(mg_den > 0.0, mg_den, 1.0)[:, None]).to(
            torch.bfloat16
        )
        mg_head = mg_h.begin * 12 + torch.where(mg_live_i, mg_i, 0)
        mg_g = hl.zeros([16, mg_c], dtype=torch.float32)
        for mg_k in hl.static_range(kc):
            mg_g = mg_g + hl.load(
                g_parts, [mg_k, mg_row, mg_head[:, None], mg_cols[None, :]]
            )
        mg_gate = mg_g.to(torch.bfloat16).to(torch.float32)
        hl.store(
            attn,
            [mg_row, mg_head[:, None], mg_cols[None, :]],
            mg_attn,
            extra_mask=mg_live_i[:, None],
        )
        mg_gated = (mg_attn.to(torch.float32) * torch.sigmoid(mg_gate)).to(
            torch.bfloat16
        )
        hl.store(
            ag_h,
            [mg_row, mg_head[:, None], mg_cols[None, :]],
            mg_gated,
            extra_mask=mg_live_i[:, None],
        )

    # root: o_proj per (K chunk, 128 rows): FP32 partials (the gated input by pointer: the
    # weights stream ahead of the merge)
    for op_c, op_n, op_t in hl.tile([oc, hidden, tokens], block_size=[1, 128, tokb]):
        if op_wt:  # (the weights as M: tcgen05, the tokens as N)
            op_acc_t = hl.zeros([op_n, op_t], dtype=torch.float32)
            for op_k in hl.tile(ok, block_size=128):
                op_acc_t = hl.dot(
                    hl.load(
                        w_o, [op_n, op_c.begin, op_k], eviction_policy="evict_first"
                    ),
                    ag[op_t, op_c.begin, op_k].T,
                    acc=op_acc_t,
                )
            if fold:
                hl.atomic_add(o_sum, [op_t, op_n], op_acc_t.T)
            else:
                op_parts[op_c.begin, op_t, op_n] = op_acc_t.T
        else:  # (the tokens as M: mma.sync from the body)
            op_acc = hl.zeros([op_t, op_n], dtype=torch.float32)
            for op_k in hl.tile(ok, block_size=128):
                op_acc = hl.dot(
                    ag[op_t, op_c.begin, op_k],
                    hl.load(
                        w_o, [op_n, op_c.begin, op_k], eviction_policy="evict_first"
                    ).T,
                    acc=op_acc,
                )
            if fold:
                hl.atomic_add(o_sum, [op_t, op_n], op_acc)
            else:
                op_parts[op_c.begin, op_t, op_n] = op_acc

    hl.pdl_launch_dependents()
    # root: the K chunks in order -> the output, per o_proj row tile
    for rd_t, rd_n in hl.tile([tokens, hidden], block_size=[4, 128]):
        if not fold:
            rd_acc = op_parts[0, rd_t, rd_n]
            for rd_c in hl.static_range(1, oc):
                rd_acc = rd_acc + op_parts[rd_c, rd_t, rd_n]
            out[rd_t, rd_n] = rd_acc.to(torch.bfloat16)

    # (``hc``) hc_tp1's roots (see there), the block output o_sum's FP32 sums read once complete: the prep (R', and
    # y / sum of squares at 1 and 16-32 rows), the down partials, the finalize, the up (x, the next write's gate
    # logit partials, the next MoE's router logits)
    for hp_c, hp_t in hl.tile([20, tokens], block_size=[1, h_prep_rows]):
        if hc:
            _hc.prep(
                hp_c,
                hp_t,
                h_r_c,
                h_out_c,
                h_qlog,
                h_w1_f,
                h_r_new_c,
                h_y_c,
                h_sq_part,
                write=True,
                read=not h_own_y,
            )

    for hd_n, hd_c, hd_t in hl.tile([320, 20, tokens], block_size=[64, 1, h_tokb]):
        if hc:
            if not h_own_y:
                hd_acc = hl.zeros([hd_n, hd_t], dtype=torch.float32)
                for hd_k in hl.tile(512, block_size=128):
                    hd_acc = hl.dot(
                        hl.load(
                            h_wd_c,
                            [hd_n, hd_c.begin, hd_k],
                            eviction_policy="evict_first",
                        ),
                        h_y_c[hd_t, hd_c.begin, hd_k].T,
                        acc=hd_acc,
                    )
                h_d_part[hd_t, hd_n, hd_c.begin] = hd_acc.T
            else:
                hd_g = hc_tp1._chunk_gate(hd_c.begin, hd_t, h_qlog)
                hd_acc = hl.zeros([hd_n, hd_t], dtype=torch.float32)
                hd_sq = hl.zeros([hd_t], dtype=torch.float32)
                for hd_k in hl.tile(512, block_size=128):
                    hd_rv = (
                        (
                            h_r_c[hd_t, hd_c.begin, hd_k].to(torch.float32)
                            + hd_g[:, None]
                            * _hc.block_out(h_out_c[hd_t, hd_c.begin % 5, hd_k])
                        )
                        .to(torch.bfloat16)
                        .to(torch.float32)
                    )
                    hd_sq = hd_sq + torch.sum(hd_rv * hd_rv, dim=1)
                    hd_w1 = 1.0 + hl.load(
                        h_w1_f, [hd_c.begin * _hc.CHUNK_K + hd_k.index]
                    ).to(torch.float32)
                    hd_acc = hl.dot(
                        hl.load(
                            h_wd_c,
                            [hd_n, hd_c.begin, hd_k],
                            eviction_policy="evict_first",
                        ),
                        (hd_rv * hd_w1[None, :]).to(torch.bfloat16).T,
                        acc=hd_acc,
                    )
                h_d_part[hd_t, hd_n, hd_c.begin] = hd_acc.T
                h_sq_part[hd_t, hd_c.begin] = hd_sq
                h_sq_rep[hd_t, hd_n.begin // 64, hd_c.begin] = hd_sq

    for hf_n, hf_t in hl.tile([320, tokens], block_size=[h_ft_rows, 8]):
        if hc:
            if not h_own_y:
                _hc.finalize(hf_n, hf_t, h_d_part, h_sq_part, h_tvec)
            else:
                hc_tp1._finalize_rep(hf_n, hf_t, h_d_part, h_sq_rep, h_tvec)

    for hu_c, hu_t in hl.tile([2560, tokens], block_size=[32, h_tokb]):
        if hc:
            hu_xn = _hc.up_inputs(
                hu_c, hu_t, h_r, o_sum, h_qlog, h_w1, h_sq_part, write=True
            )
            h_qlog_out[hu_t, :, hu_c.id] = _hc.up_logits(hu_xn, hu_c, h_inj)
            hu_acc = hl.zeros([128, hu_t], dtype=torch.float32)
            for hu_k in hl.tile(320, block_size=64):
                hu_acc = hl.dot(
                    hl.load(
                        h_wu_p, [slice(None), hu_c, hu_k], eviction_policy="evict_first"
                    ).reshape(128, 64),
                    h_tvec[hu_t, hu_k].T,
                    acc=hu_acc,
                )
            if hc_route:
                hu_x = _hc.up_mix(hu_acc, hu_xn)
                h_x[hu_t, hu_c] = hu_x
                for hu_e in hl.tile(512, block_size=128):
                    if h_tokb == 8:  # (hc_tp1's two forms)
                        hu_l = hl.dot(
                            hl.load(
                                h_router, [hu_e, hu_c], eviction_policy="evict_first"
                            ),
                            hu_x.T,
                        ).T
                    else:
                        hu_l = hl.dot(
                            hu_x,
                            hl.load(
                                h_router, [hu_e, hu_c], eviction_policy="evict_first"
                            ).T,
                        )
                    hl.atomic_add(h_route_logits, [hu_t, hu_e], hu_l)
            else:
                h_x[hu_t, hu_c] = _hc.up_mix(hu_acc, hu_xn)


# ---------------------------------------------------------------- host side

FRONT_RING = frozenset(
    ["x", "w_q", "w_kv", "w_idx", "xg", "w_g", "k_pages", "v_halves"]
)
OUT_RING = frozenset(["w_o"])
# (``hc``: hc_tp1's ring operands under the out MK's names)
OUT_HC_RING = OUT_RING | frozenset(["h_wd_c", "h_y_c", "h_wu_p", "h_tvec", "h_router"])


def _mk_config(
    ring, stages, warps=4, pipe=0, pipeline="dynamic", worker_registers=None
):
    """``pipe`` > 0: the K loops of the ring roots pipeline their pointer loads ``pipe`` - 1 steps deep
    (default: ``stages`` - 1).  ``worker_registers``: the ring workers' setmaxnreg budgets (default: the rule's)."""

    def mk_config(bound) -> helion.Config:
        fields = ring_config_fields(bound, ring, warp_specialize="root_loops")
        extra = {}
        if pipe:
            spec = bound.config_spec
            grid = spec.kernel_grid_fact
            groups = [tuple(g.block_ids) for g in spec.range_num_stages]
            ws = fields["range_warp_specializes"]
            extra["range_num_stages"] = [
                pipe if (w and g not in grid.grid_groups) else 0
                for g, w in zip(groups, ws, strict=True)
            ]
        if worker_registers is not None:
            extra["worker_registers"] = list(worker_registers)
        return helion.Config(
            indexing=fields["indexing"],
            pid_type="persistent_blocked",
            num_sm_multiplier=1,
            num_stages=stages,
            num_warps=warps,
            cross_loop_pipeline=pipeline,
            range_warp_specializes=fields["range_warp_specializes"],
            **extra,
        )

    return mk_config


def _env(name, default):
    return int(os.environ.get(name, default))


# (more than 8 rows: the projections' MMAs are tcgen05, an MMA partition with its own ring
# beside the attention's in the front / chain)
# (the front at 8 warps: at 4 its 255 registers a thread spilled 224-1170 bytes, the sparse root's K / V gathers
# and the top-512 the most; 8 warps take 168 registers and spill nothing, the SMEM is unchanged)
FRONT_WARPS = _env("Q38_QSA_FWARPS", "8")
# (cross_loop_pipeline "dynamic" = claimed dispatch for the multi-wave guarded roots; "static": none)
# (the narrow front's two producers at 48 registers too: at the rule's 40, with the F38 store layouts, B=2 reloads its
# spilled entry values as 36 LDL + 4 LDL.LU where 48 keeps 30 LDL.64 + 10 LDL: B=2 front 131K / 256K 53.40 / 60.46 ->
# 52.80 / 59.40 us/layer (chain 65.38 / 73.63 -> 64.86 / 72.59), below the pre-F38 60.09 at 256K; B=1 8K / 131K
# 37.35 / 42.21 -> 37.33 / 42.16 (stack 24 -> 8 B); 12-15, GB300, ABBA)
front_config = _mk_config(
    FRONT_RING,
    _env("Q38_QSA_FSTAGES", "4"),
    warps=FRONT_WARPS,
    pipeline=os.environ.get("Q38_QSA_FPIPELINE", "dynamic"),
    worker_registers=[_env("Q38_QSA_FWREGS", "48")] * 2,
)
# (the wide front's two producers at 48 registers, not the rule's 40: at 40, with the F38 store layouts, ptxas spills
# one more entry value (stack 8 -> 16 B) and reloads it in the body's inner loops: B=8 131K / 256K front 128.3 / 160.1
# us/layer vs 126.6 / 159.1 before F38; at 48 (or 56) none spills: 125.7 / 158.2; B=4 / 6 131K unchanged or better
# (78.5 -> 78.4, 116.8 -> 116.2); 64 spills again; 12-14, GB300, ABAB x2)
front_config_wide = _mk_config(
    FRONT_RING,
    _env("Q38_QSA_FSTAGES_WIDE", "4"),
    warps=FRONT_WARPS,
    pipeline=os.environ.get("Q38_QSA_FPIPELINE_WIDE", "static"),
    worker_registers=[_env("Q38_QSA_FWREGS_WIDE", "48")] * 2,
)
out_config = _mk_config(OUT_RING, _env("Q38_QSA_OSTAGES", "5"))
out_config_wide = _mk_config(OUT_RING, _env("Q38_QSA_OSTAGES_WIDE", "4"))
# (``hc`` past 16 rows: 3 stages (4 of the w_o lane's 32 KB beside the HC's tcgen05 ring would not fit) and 8 warps
# (at 4 the partition sat at 255 registers with an 8 B spill at 32 rows and ran the HC roots ~3.5 us/layer slower;
# at 20 / 24 rows 8 B remain, as in q38_hc's own images there; 8 warps at up to 16 rows lose ~1.3 us/layer)
out_hc_config = _mk_config(OUT_HC_RING, _env("Q38_QSA_OSTAGES", "5"))
out_hc_config_wide = _mk_config(OUT_HC_RING, _env("Q38_QSA_OSTAGES_WIDE", "4"))
out_hc_config_x = _mk_config(
    OUT_HC_RING, _env("Q38_QSA_OSTAGES_HC_X", "3"), _env("Q38_QSA_HC_WARPS_X", "8")
)
# The row counts whose out MK runs the ``hc`` image (the caller's choice): on where the fold measured neutral or better
# against the out MK + q38_hc launches (QSA chain, 12-12, pad-rotated, us/layer: B = 1..8 -0.96 / -0.25 / -0.77 /
# +0.14 / +0.30 / +1.47 / +1.05 / +1.70; one 128K request -1.27), off past 20 rows (the 8-warp image).
HC_ROWS = frozenset(
    int(v) for v in os.environ.get("Q38_QSA_HC_ROWS", "4,8,12,16,20").split(",") if v
)


def prepared_weights(w: dict) -> dict:
    """A QSA layer's weights as the kernels read them (views of SGLang's tensors:
    no copy): ``qkv`` [13312, 2560], ``idx`` [640, 2560], ``o`` [2560, 6144], the
    norms (BF16 raw Gemma weights)."""
    qkv = w["qkv"]
    K = _qsa.HIDDEN
    return {
        "w_q": qkv[: 2 * _qsa.Q_SIZE].view(_qsa.HEADS, 2, _qsa.HEAD_DIM, KC, K // KC),
        "w_kv": qkv[2 * _qsa.Q_SIZE :].view(
            2, _qsa.KV_HEADS, _qsa.HEAD_DIM, KC, K // KC
        ),
        "w_idx": w["idx"].view(_qsa.IDX_HEADS + 1, _qsa.IDX_DIM, KC, K // KC),
        "w_o": w["o"].view(_qsa.HIDDEN, OC, _qsa.Q_SIZE // OC),
        "q_norm": w["q_norm"],
        "k_norm": w["k_norm"],
        "iq_norm": w["iq_norm"],
        "ik_norm": w["ik_norm"],
    }


OPWT_ROWS = int(
    os.environ.get("Q38_QSA_OPWT_ROWS", "16")
)  # o_proj weights as M (tcgen05) beyond this many rows (32: -2 us)


@functools.cache
def _mg_cfg(device, tokens):
    return torch.empty(
        MGS, 2 if tokens > OPWT_ROWS else 1, device=device, dtype=torch.int8
    )


def scratch(device, tokens: int, logit_width: int, w: int = _qsa.W) -> dict:
    """The chain's scratch for ``tokens`` rows of ``w`` rows a request (4: a verify window, 1: a draft decode
    step)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens, logit_width, w)


@functools.cache
def _scratch(device, tokens: int, logit_width: int, w: int = _qsa.W) -> dict:
    f32, bf16 = torch.float32, torch.bfloat16
    B = tokens // w
    qrows = (
        _qsa.QROWS if w > 1 else 16
    )  # (one row a request: its 12 heads in a 16-row tile)

    def z(*shape: int, dtype: torch.dtype = f32) -> torch.Tensor:
        return torch.zeros(*shape, device=device, dtype=dtype)

    return {
        "q_parts": z(KC, tokens, _qsa.HEADS, _qsa.HEAD_DIM),
        "g_parts": z(_gkc(tokens, w == 1), tokens, _qsa.HEADS, _qsa.HEAD_DIM),
        "kv_parts": z(KC, tokens, 2, _qsa.KV_HEADS, _qsa.HEAD_DIM),
        "idx_parts": z(KC, tokens, 5, _qsa.IDX_DIM),
        "cs_ws": z(tokens, 2, 64),
        "q_attn": z(B, _qsa.KV_HEADS, qrows, _qsa.HEAD_DIM, dtype=bf16),
        "iq": z(tokens, _qsa.IDX_HEADS, _qsa.IDX_DIM, dtype=bf16),
        "logits": z(tokens, logit_width),
        "tk_cnt": z(tokens, _topk.level0_width(TOPK_COPIES), dtype=torch.int32),
        "tk_buf": z(tokens, 2, TOPK_CAND, dtype=torch.int32),
        "tk_stat": z(tokens, max(2, -(-logit_width // TOPK_CHUNK)), dtype=torch.int32),
        "topk": torch.full(
            (tokens, _qsa.BLOCK_TOPK), -1, device=device, dtype=torch.int32
        ),
        "att_ws": z(
            B, _qsa.KV_HEADS, _splits(tokens), qrows, _qsa.HEAD_DIM, dtype=bf16
        ),
        "lse_ws": z(B, _qsa.KV_HEADS, _splits(tokens), qrows),
        "sp_ws": z(
            tokens, _qsa.KV_HEADS, _sparse_splits(tokens), 16, _qsa.HEAD_DIM, dtype=bf16
        ),
        "sp_lse": z(tokens, _qsa.KV_HEADS, _sparse_splits(tokens), 16),
        "attn": z(tokens, _qsa.HEADS, _qsa.HEAD_DIM, dtype=bf16),
        "ag": z(tokens, OC, _qsa.Q_SIZE // OC, dtype=bf16),
        "op_parts": z(OC, tokens, _qsa.HIDDEN),
        "o_sum": z(tokens, _qsa.HIDDEN),
        # (a draft decode step's: the rows' anchor lengths; inert indexer stand-ins)
        "anchor": z(tokens, dtype=torch.int32),
        "dec_slots": z(tokens, dtype=torch.int64),
        "dec_ring": z(tokens, 4, dtype=torch.int32),
        "dec_stub": z(tokens, dtype=torch.int32),
    }


FOLD = os.environ.get("Q38_QSA_FOLD", "0") == "1"


def front_args(
    x,
    pw,
    cos_sin,
    amap,
    positions,
    st,
    md,
    sc,
    fold=None,
    sel_len=None,
    decode=False,
    tail_w=0,
) -> tuple:
    """``q38_qsa_front``'s arguments: input ``x`` [T, 2560] BF16, prepared weights
    ``pw``, the rope cache / axis map, mrope ``positions`` [3, T], the layer's pool
    state ``st`` (``k`` / ``v`` [slots, 2, 256], ``ring_k`` [ring slots, 1, 128],
    ``ring_pos``, ``comp`` [compressed slots, 1, 128], ``r2t``, ``out_cache_loc``),
    the step metadata ``md`` (``_qsa.graph_metadata``' names) and the scratch ``sc``; ``decode``: an MTP draft
    decode step (``decode_args``: ``sel_len`` the captured lengths, ``tail_w`` the shared state's tail width)."""
    T = x.shape[0]
    k, v = st["k"], st["v"]
    pages = k.shape[0] // _qsa.PAGE
    return (
        x.view(T, KC, -1),
        pw["w_q"],
        pw["w_kv"],
        pw["w_idx"],
        x.view(T, _gkc(T, decode), -1),
        pw["w_q"].view(_qsa.HEADS, 2, _qsa.HEAD_DIM, _gkc(T, decode), -1),
        pw["q_norm"],
        pw["k_norm"],
        pw["iq_norm"],
        pw["ik_norm"],
        cos_sin,
        amap,
        positions,
        k,
        v,
        k.view(pages, _qsa.PAGE, _qsa.KV_HEADS, _qsa.HEAD_DIM),
        v.view(pages, _qsa.PAGE, _qsa.KV_HEADS, 2, _qsa.HEAD_DIM // 2),
        st["out_cache_loc"],
        st["ring_k"].view(st["ring_k"].shape[0], -1),
        st["ring_pos"],
        st["comp"].view(st["comp"].shape[0], -1),
        md["state_slots"],
        md["ring_locs"],
        md["write_locs"],
        md["comp_lens"],
        md["page_table"],
        st["r2t"],
        md["row_req"],
        md["row_len"],
        sc["q_parts"],
        sc["kv_parts"],
        sc["idx_parts"],
        sc["cs_ws"],
        sc["g_parts"],
        sc["q_attn"],
        sc["iq"],
        sc["logits"],
        sc["tk_cnt"],
        sc["tk_stat"],
        sc["tk_buf"],
        sc["topk"],
        sc["att_ws"],
        sc["att_ws"].view(*sc["att_ws"].shape[:4], 2, _qsa.HEAD_DIM // 2),
        sc["lse_ws"],
        sc["sp_ws"],
        sc["sp_lse"],
        sc["o_sum"],
        _no_sel(x.device) if sel_len is None else sel_len,
        _logit_lanes(x.device, sc["q_attn"].shape[0]),
        FOLD if fold is None else bool(fold),
        *((True, int(tail_w)) if decode else (False, 0)),
        TOPK_CHUNK,
        _sms(x.device),
    )


@functools.cache
def _no_sel(device):
    """The verify images' ``sel_len`` (read only by decode)."""
    return torch.zeros(1, dtype=torch.int32, device=device)


def out_args(x, pw, md, sc, out, fold=None, decode=False, tail_w=0, hc=None) -> tuple:
    """``q38_qsa_out``'s arguments (``front_args``' names; ``out`` [T, 2560] BF16). ``hc`` = (r [T, 10240] BF16,
    qlog [T, 4, 80] FP32, the read's prepared weights (``_hc.prepared``), outs = (r_new, x, qlog_out)
    (``hc_tp1.new_outputs``), route = (router [512, 2560] BF16, route_logits [rows, 512] FP32) or None): the HC
    launch after the attention folded in (the fold image; hc_tp1.kernel_args' contract, the block output = o_sum's
    FP32 sums)."""
    if hc is not None:
        assert not decode and (FOLD if fold is None else bool(fold))
        r, qlog, hw, outs, route = hc
        tokens = r.size(0)
        hs = _hc.scratch(r.device, tokens)
        chunks = (tokens, _hc.CHUNKS, _hc.CHUNK_K)
        tail = (
            False,
            0,
            True,
            route is not None,
            r.view(tokens, _hc.BRANCHES, _hc.HIDDEN),
            r.view(chunks),
            sc["o_sum"].view(tokens, _hc.CHUNKS // _hc.BRANCHES, _hc.CHUNK_K),
            qlog,
            hw["w1"],
            hw["w1"].view(-1),
            hw["wd"],
            hw["wu"],
            hw["inj"],
            *(hs[n] for n in _hc.SCRATCH_ORDER),
            outs[0].view(chunks),
            outs[1],
            outs[2],
            hc_tp1._sq_rep(r.device, tokens),
            *(route if route is not None else ()),
        )
    else:
        tail = (True, int(tail_w)) if decode else ()
    return (
        md["row_len"],
        md["comp_lens"],
        pw["w_o"],
        sc["g_parts"],
        sc["att_ws"],
        sc["lse_ws"],
        sc["sp_ws"],
        sc["sp_lse"],
        sc["attn"],
        sc["ag"],
        sc["ag"].view(sc["ag"].shape[0], _qsa.HEADS, _qsa.HEAD_DIM),
        sc["op_parts"],
        out,
        sc["o_sum"],
        _mg_cfg(out.device, out.shape[0]),
        FOLD if fold is None else bool(fold),
        *tail,
    )


def decode_args(
    x,
    pw,
    cos_sin,
    amap,
    positions,
    st,
    md,
    sel,
    sel_len,
    tail_w: int,
    out=None,
    fold=False,
) -> tuple:
    """A draft decode step's (``q38_qsa_front``, ``q38_qsa_out``) arguments + its output: one row per request,
    ``md`` with ``row_len`` / ``row_req`` [T] (the step's graph metadata), the MTP shared state's layer rows ``sel``
    [R, F + tail_w] int32 / ``sel_len`` [R] int32 (``QSAMTPSharedSparseIndices.indices[slot]`` /
    ``captured_len[slot]``); ``out`` [T, 2560] BF16 (allocated if None). The indexer's arguments are inert
    stand-ins (their roots run no work). ``fold``: o_proj sums into the FP32 o_sum (the output; no reduce root)."""
    T = x.shape[0]
    sc = scratch(x.device, T, _qsa.CPAGE, 1)
    dmd = {
        "row_len": md["row_len"],
        "row_req": md["row_req"],
        "comp_lens": sc[
            "anchor"
        ],  # (written by the front MK's rope root, read by the out MK)
        "page_table": sc["dec_stub"].view(T, 1),
        "state_slots": sc["dec_slots"],
        "ring_locs": sc["dec_ring"],
        "write_locs": sc["dec_stub"],
    }
    fa = front_args(
        x,
        pw,
        cos_sin,
        amap,
        positions,
        st,
        dmd,
        dict(sc, topk=sel),
        fold=fold,
        sel_len=sel_len,
        decode=True,
        tail_w=tail_w,
    )
    if out is None:
        out = torch.empty(T, _qsa.HIDDEN, dtype=torch.bfloat16, device=x.device)
    oa = out_args(x, pw, dmd, sc, out, fold=fold, decode=True, tail_w=tail_w)
    return fa, oa, (sc["o_sum"] if fold else out)


def run_decode(
    x,
    pw,
    cos_sin,
    amap,
    positions,
    st,
    md,
    sel,
    sel_len,
    tail_w: int,
    out=None,
    fold=False,
):
    """A draft decode step's attention (front MK -> out MK): the o_proj output [T, 2560] BF16 (``fold``: its FP32
    sums, ``o_sum``); writes the rows' K / V into the pool as SGLang's decode does (``st["out_cache_loc"]``)."""
    fa, oa, out = decode_args(
        x, pw, cos_sin, amap, positions, st, md, sel, sel_len, tail_w, out, fold
    )
    compile_front(fa)(*fa)
    compile_out(oa)(*oa)
    return out


def compile_front(args):
    return compiled(
        q38_qsa_front,
        front_config if args[0].shape[0] <= 8 else front_config_wide,
        args,
    )


def compile_out(args):
    if len(args) > 18 and args[18] is True:  # (``hc``)
        rows = args[0].shape[0]
        cfg = (
            out_hc_config
            if rows <= 8
            else (out_hc_config_wide if rows <= 16 else out_hc_config_x)
        )
        return compiled(q38_qsa_out, cfg, args)
    return compiled(
        q38_qsa_out, out_config if args[0].shape[0] <= 8 else out_config_wide, args
    )  # (args[0]: row_len [T])


def run_chain(x, pw, cos_sin, amap, positions, st, md, out=None, fold=None):
    """front MK (with the top-512 and the attention) -> out MK (output gate, o_proj):
    (the o_proj output [T, 2560] BF16, the selection, the scratch); mutates the pool
    state as SGLang's chain does."""
    T = x.shape[0]
    sc = scratch(x.device, T, md["page_table"].shape[1] * _qsa.CPAGE)
    fold = FOLD if fold is None else bool(fold)
    fa = front_args(x, pw, cos_sin, amap, positions, st, md, sc, fold)
    compile_front(fa)(*fa)
    if out is None:
        out = torch.empty(T, _qsa.HIDDEN, dtype=torch.bfloat16, device=x.device)
    oa = out_args(x, pw, md, sc, out, fold)
    compile_out(oa)(*oa)
    return (sc["o_sum"] if fold else out), sc["topk"], sc


def _synthetic_weights(device, seed: int = 1) -> dict:
    g = torch.Generator(device=device).manual_seed(seed)

    def rn(*shape: int, scale: float) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    return {
        "qkv": rn(_qsa.QKV_ROWS, _qsa.HIDDEN, scale=0.02),
        "idx": rn(_qsa.IDX_ROWS, _qsa.HIDDEN, scale=0.02),
        "o": rn(_qsa.HIDDEN, _qsa.Q_SIZE, scale=0.01),
        "q_norm": rn(_qsa.HEAD_DIM, scale=0.1),
        "k_norm": rn(_qsa.HEAD_DIM, scale=0.1),
        "iq_norm": rn(_qsa.IDX_DIM, scale=0.1),
        "ik_norm": rn(_qsa.IDX_DIM, scale=0.1),
    }


def _synthetic_state(device, prefixes, seed: int = 2, ring: int = 8, width: int = 0):
    """A pool with B requests of committed lengths ``prefixes`` (random pages,
    K / V, pending-ring keys and compressed keys): (state, metadata, positions).
    ``width``: the page table's tokens (a CUDA graph's: the max context's; 0: the
    longest request's)."""
    g = torch.Generator(device=device).manual_seed(seed)
    B = len(prefixes)
    page = _qsa.PAGE
    need = [(p + _qsa.W + page - 1) // page for p in prefixes]
    width = width or (max(prefixes) + _qsa.W + 2 * page) // page * page
    pool_pages = sum(need) + 8
    perm = (torch.randperm(pool_pages - 1, generator=g, device=device) + 1).tolist()
    r2t = torch.zeros(B + 1, width, dtype=torch.int32, device=device)
    lane = torch.arange(page, device=device, dtype=torch.int32)
    used = 0
    for b in range(B):
        for p in range(need[b]):
            r2t[b + 1, p * page : (p + 1) * page] = perm[used] * page + lane
            used += 1
    slots = pool_pages * page

    def rn(*shape: int, scale: float) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    ring_pos = torch.zeros((B + 1) * ring, 3, dtype=torch.int64, device=device)
    for b, length in enumerate(prefixes):
        for p in range(max(0, length - ring + _qsa.W - 1), length):
            ring_pos[(b + 1) * ring + p % ring] = p
    seq = torch.tensor(prefixes, dtype=torch.int64, device=device)
    reqs = torch.arange(1, B + 1, device=device)
    rows = torch.arange(_qsa.W * B, device=device)
    pos = seq[rows // _qsa.W] + rows % _qsa.W
    st = {
        "k": rn(slots, 2, _qsa.HEAD_DIM, scale=1.0),
        "v": rn(slots, 2, _qsa.HEAD_DIM, scale=0.5),
        "ring_k": rn((B + 1) * ring, 1, _qsa.IDX_DIM, scale=0.5),
        "ring_pos": ring_pos,
        "comp": rn(slots // _qsa.RATIO, 1, _qsa.IDX_DIM, scale=1.0),
        "r2t": r2t,
        "out_cache_loc": r2t[reqs[rows // _qsa.W], pos].long(),
    }
    md = _qsa.graph_metadata(seq, reqs, r2t, ring)
    return st, md, pos[None, :].expand(3, -1).contiguous()


def _errors(got, exp) -> tuple[float, float]:
    got, exp = got.float(), exp.float()
    diff = got - exp
    return diff.abs().max().item(), (diff.norm() / exp.norm().clamp_min(1e-30)).item()


def _check_case(prefixes, fold: bool, width: int = 0) -> bool:
    """The chain against ``_qsa.reference`` (FP32) on a synthetic pool: the pool
    writes, the queries, the index logits, the selection (as sets: ties may flip a
    group), the attention and the output on the kernels' own selection, and a
    repeat launch (bitwise; FP32-atomic order with ``fold``)."""
    dev = torch.device("cuda")
    w = _synthetic_weights(dev)
    pw = prepared_weights(w)
    st0, md, positions = _synthetic_state(dev, prefixes, width=width)
    cos_sin = _qsa.rope_cache(65536, dev)
    amap = _qsa.axis_map(dev)
    B = len(prefixes)
    T = _qsa.W * B
    g = torch.Generator(device=dev).manual_seed(5)
    x = torch.randn(T, _qsa.HIDDEN, generator=g, device=dev).to(torch.bfloat16)

    def clone(st):
        return {k: v.clone() for k, v in st.items()}

    s_ref = clone(st0)
    ref = _qsa.reference(x, w, s_ref, md, positions, cos_sin)
    s_k = clone(st0)
    out, topk, sc = run_chain(x, pw, cos_sin, amap, positions, s_k, md, fold=fold)
    torch.cuda.synchronize()
    ok = True
    lines = []

    def rep(name, got, exp, tol):
        nonlocal ok
        ma, rel = _errors(got, exp)
        ok &= rel <= tol
        lines.append(f"  {name:<14} max {ma:.3g} rel {rel:.3g}")

    loc = st0["out_cache_loc"]
    rep("k cache", s_k["k"][loc], s_ref["k"][loc], 1e-2)
    rep("v cache", s_k["v"][loc], s_ref["v"][loc], 1e-2)
    sl = md["state_slots"]
    rep("ring k", s_k["ring_k"][sl], s_ref["ring_k"][sl], 1e-2)
    same_pos = torch.equal(s_k["ring_pos"][sl], s_ref["ring_pos"][sl])
    ok &= same_pos
    lines.append(f"  ring pos       {'equal' if same_pos else 'DIFFER'}")
    wl = md["write_locs"].long()
    if (wl != 0).any():
        rep("comp", s_k["comp"][wl[wl != 0]], s_ref["comp"][wl[wl != 0]], 2e-2)
    q_rows = (
        sc["q_attn"][:, :, : _qsa.W * _qsa.GQA]
        .reshape(B, _qsa.KV_HEADS, _qsa.W, _qsa.GQA, _qsa.HEAD_DIM)
        .permute(0, 2, 1, 3, 4)
        .reshape(T, _qsa.HEADS, _qsa.HEAD_DIM)
    )
    rep("q", q_rows, ref["q"], 1e-2)
    rep("iq", sc["iq"], ref["iq"], 1e-2)
    for t, lg in ref["logits"].items():
        rep(f"logits r{t}", sc["logits"][t, : lg.numel()], lg, 2e-2)
    # A dense request reads every token: the kernels list the selection of the
    # rows on the sparse path only.
    comp_lens = md["comp_lens"].cpu()
    tk = ref["topk"].clone()
    for t in range(T):
        if comp_lens[t // _qsa.W * _qsa.W + _qsa.W - 1] <= _qsa.BLOCK_TOPK:
            continue
        tk[t] = topk[t]
        got = set(topk[t][topk[t] >= 0].tolist())
        exp = set(ref["topk"][t][ref["topk"][t] >= 0].tolist())
        if got != exp:
            # (a few groups may swap at a near-tie: the kernels' FP32 logits vs the reference's)
            ok &= len(got ^ exp) <= 8
            lines.append(f"  topk r{t}: {len(got ^ exp)} of {len(exp)} groups differ")
    ref2 = _qsa.reference(
        x, w, clone(st0), md, positions, cos_sin, topk_override=tk.to(topk.device)
    )
    rep("attn", sc["attn"], ref2["attn"], 2e-2)
    rep("out", out, ref2["out"], 2e-2)
    first = out.clone()
    out2, _, _ = run_chain(x, pw, cos_sin, amap, positions, clone(st0), md, fold=fold)
    if fold:
        _, rel = _errors(out2, first)
        ok &= rel < 1e-5
        lines.append(f"  repeat         FP32 atomic order: rel {rel:.2e}")
    else:
        same = torch.equal(first, out2)
        ok &= same
        lines.append(f"  repeat         {'bitwise' if same else 'DIFFER'}")
    print(
        f"q38_qsa B={B} prefixes={prefixes} fold={int(fold)}: "
        f"{'PASS' if ok else 'FAIL'}\n" + "\n".join(lines),
        flush=True,
    )
    return ok


def correctness_check() -> bool:
    """Dense (every row <= 512 groups), sparse (> 2048 tokens) and mixed windows
    at the served request counts, the FP32-sum image once."""
    cases = [
        ([900], False),
        ([900, 3000], False),
        ([900, 2500, 4000, 5000], False),
        ([900, 1500, 2100, 2600, 3000, 3500, 4000, 5000], False),
        ([900, 3000], True),
    ]
    ok = True
    for prefixes, fold in cases:
        ok &= _check_case(prefixes, fold)
    # scratch reuse: the second window's rows have fewer top-512 chunks than the
    # first's on the same scratch (one page-table width, as a CUDA graph's); topk
    # and tk_stat sit between -7 sentinels, which no store may reach
    dev, width = torch.device("cuda"), 12288
    md = _synthetic_state(dev, [9000, 9000], width=width)[1]
    sc = scratch(dev, 2 * _qsa.W, md["page_table"].shape[1] * _qsa.CPAGE)
    pads = _sentinel(sc, ("topk", "tk_stat", "tk_buf"))
    for prefixes in ([9000, 9000], [5000, 5000]):
        ok &= _check_case(prefixes, False, width)
    clean = all(bool((p == -7).all()) for p in pads)
    print(f"q38_qsa scratch reuse: sentinels {'intact' if clean else 'WRITTEN'}")
    return ok and clean


def _sentinel(sc: dict, names, pad: int = 1024) -> list:
    """Re-seat ``sc``'s ``names`` between ``pad`` -7 elements on each side: the
    paddings (a store out of its buffer lands in one)."""
    pads = []
    for name in names:
        t = sc[name]
        big = torch.full((2 * pad + t.numel(),), -7, dtype=t.dtype, device=t.device)
        big[pad : pad + t.numel()] = t.reshape(-1)
        sc[name] = big[pad : pad + t.numel()].view(t.shape)
        pads += [big[:pad], big[pad + t.numel() :]]
    return pads


def hc_check(
    cases=(
        (900,),
        (900, 3000),
        (900, 2100, 4000),
        (900, 2500, 4000, 5000),
        (900, 1500, 2600, 3500, 5000),
        (900, 1500, 2100, 2600, 3500, 5000),
        (900, 1500, 2100, 2600, 3000, 3500, 5000),
        (900, 1500, 2100, 2600, 3000, 3500, 4000, 5000),
    ),
    verbose: bool = True,
) -> bool:
    """The ``hc`` images (the HC launch folded into the out MK; route on / off) against hc_tp1's images on the same
    o_sum (the fused launch's own FP32 sums): R' bitwise; x within 1e-4 and the next write's gate logit partials
    within 1e-6 (FP32 sums whose order follows the partition's layout: 1-ulp flips, e.g. one x element at 12 / 20 / 28
    rows, a token tile past T); the router logits within 1e-4 (FP32 atomics on that x), and none past T; o_sum against
    the plain fold image's within 1e-5; and all of that again for a rerun with the HC scratch and outputs NaN-filled."""
    dev = torch.device("cuda")
    w = _synthetic_weights(dev)
    pw = prepared_weights(w)
    cos_sin = _qsa.rope_cache(65536, dev)
    amap = _qsa.axis_map(dev)
    hw = _hc.prepared(hc_tp1.synthetic(29, dev))
    router = (
        torch.randn(
            512,
            _qsa.HIDDEN,
            device=dev,
            generator=torch.Generator(device=dev).manual_seed(3),
        )
        * 0.02
    ).to(torch.bfloat16)
    ok = True
    for prefixes in cases:
        st0, md, positions = _synthetic_state(dev, list(prefixes))
        T = _qsa.W * len(prefixes)
        g = torch.Generator(device=dev).manual_seed(5)
        x = torch.randn(T, _qsa.HIDDEN, generator=g, device=dev).to(torch.bfloat16)
        r = (torch.randn(T, 4 * _qsa.HIDDEN, generator=g, device=dev) * 4).to(
            torch.bfloat16
        )
        qlog = hc_tp1.random_qlog(T, 17, dev)
        sc = scratch(dev, T, md["page_table"].shape[1] * _qsa.CPAGE)
        out = torch.empty(T, _qsa.HIDDEN, dtype=torch.bfloat16, device=dev)
        logits = torch.zeros(max(T, 8), 512, device=dev)

        def front(st0=st0, md=md, positions=positions, x=x, sc=sc):
            st = {k: v.clone() for k, v in st0.items()}
            fa = front_args(x, pw, cos_sin, amap, positions, st, md, sc, True)
            compile_front(fa)(*fa)

        front()  # the plain fold image's sums
        oa = out_args(x, pw, md, sc, out, True)
        compile_out(oa)(*oa)
        torch.cuda.synchronize()
        o_plain = sc["o_sum"].clone()
        for route_on in (True, False):
            route = (router, logits) if route_on else None
            outs = hc_tp1.new_outputs(r)
            ha = out_args(x, pw, md, sc, out, True, hc=(r, qlog, hw, outs, route))
            kern = compile_out(ha)
            for nan_scratch in (False, True):  # a rerun, HC scratch and outputs NaN
                if nan_scratch:
                    # (``r.device``: ``_sq_rep`` keeps another buffer for "cuda")
                    scratch_ = (
                        *_hc.scratch(dev, T).values(),
                        hc_tp1._sq_rep(r.device, T),
                    )
                    for buf in (*outs, *scratch_):
                        buf.fill_(float("nan"))
                front()
                logits.zero_()
                kern(*ha)
                torch.cuda.synchronize()
                # hc_tp1 on the sums of this very launch. Not one launch against
                # the other: the atomics that make o_sum add in another order each
                # time, so its last bits differ, and now and then an element of R'
                # or qlog' rounds the other way.
                o_hc = sc["o_sum"].clone()
                ref_outs = hc_tp1.new_outputs(r)
                ref_logits = torch.zeros_like(logits)
                hargs = hc_tp1.kernel_args(
                    r,
                    o_hc,
                    qlog,
                    hw,
                    ref_outs,
                    route=(router, ref_logits) if route_on else None,
                )
                hc_tp1.compile_kernel(hargs)(*hargs)
                torch.cuda.synchronize()
                same = torch.equal(outs[0], ref_outs[0])
                same &= _errors(outs[1], ref_outs[1])[1] <= 1e-4
                same &= _errors(outs[2], ref_outs[2])[1] <= 1e-6
                if not same and verbose:
                    for name, a, b in zip(
                        ("R'", "x", "qlog'"), outs, ref_outs, strict=True
                    ):
                        d = (a.float() - b.float()).abs()
                        print(
                            f"  {name}: {int((a != b).sum())}/{d.numel()} differ, max {float(d.max()):.3g}, rel "
                            f"{_errors(a, b)[1]:.2g}",
                            flush=True,
                        )
                lrel = _errors(logits[:T], ref_logits[:T])[1] if route_on else 0.0
                zero = not bool(logits[T if route_on else 0 :].any())
                orel = _errors(o_hc, o_plain)[1]
                case_ok = same and lrel <= 1e-4 and zero and orel <= 1e-5
                ok &= case_ok
                if verbose:
                    print(
                        f"q38_qsa hc B={len(prefixes)} T={T} route={int(route_on)}"
                        f"{' NaN scratch' if nan_scratch else ''}: R' bitwise, x + qlog' "
                        f"{'ok' if same else 'DIFFER'}, logits rel {lrel:.2g}{'' if zero else ' (WRITTEN)'}, o_sum vs "
                        f"fold rel {orel:.2g} {'ok' if case_ok else 'FAIL'}",
                        flush=True,
                    )
    if verbose:
        print(f"q38_qsa hc check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark(layers: int = 12, reps: int = 4) -> None:
    """The chain of ``layers`` distinct synthetic layers in one CUDA graph (cold
    weights), us per layer, at 1 / 2 / 4 / 8 requests."""
    dev = torch.device("cuda")
    w = _synthetic_weights(dev)
    cos_sin = _qsa.rope_cache(65536, dev)
    amap = _qsa.axis_map(dev)
    for B in (1, 2, 4, 8):
        prefixes = [900 + 37 * b for b in range(B)]
        st0, md, positions = _synthetic_state(dev, prefixes)
        T = _qsa.W * B
        x = torch.randn(T, _qsa.HIDDEN, device=dev).to(torch.bfloat16)
        sc = scratch(dev, T, md["page_table"].shape[1] * _qsa.CPAGE)
        out = torch.empty(T, _qsa.HIDDEN, dtype=torch.bfloat16, device=dev)
        launches = []
        for _ in range(layers):
            pw = prepared_weights({k: v.clone() for k, v in w.items()})
            st = {k: v.clone() for k, v in st0.items()}
            fa = front_args(x, pw, cos_sin, amap, positions, st, md, sc)
            oa = out_args(x, pw, md, sc, out)
            launches += [(compile_front(fa), fa), (compile_out(oa), oa)]

        def step(launches=launches):
            for kernel, args in launches:
                kernel(*args)

        step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                step()
        graph.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(10):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            graph.replay()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) * 1e3 / (reps * layers))
        times.sort()
        print(
            f"KERNEL q38_qsa chain B={B} us/layer med {times[5]:.2f} min {times[0]:.2f}",
            flush=True,
        )


def main(check_only: bool = False) -> None:
    if not correctness_check():
        raise AssertionError("q38_qsa differs from its reference")
    if not hc_check():
        raise AssertionError("q38_qsa's hc image differs from hc_tp1")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
