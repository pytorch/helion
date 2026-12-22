# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash DSA attention front for a TP4 speculative-verify step (1-8 requests'
NEXTN windows of 4 rows: T = 4..32 tokens) as one persistent Gluon megakernel: from the
block input to the attention queries, the window's FP8 KV rows, its index keys and every
row's index logits over its request's keys (SGLang's ``topk_transform_paged_v2`` reads
them). SGLang #59465's ``Mistral5Attention`` qkv_proj + ``Mistral5DSAIndexer.forward_fused``
+ the DSA backend's verify-path stores and DeepGEMM ``fp8_paged_mqa_logits``:

- one projection of the block input: this rank's 8 q heads (2048 rows) | wk | wv (256 each,
  the kv head replicated) | the indexer's wk (128) | weights_proj (8), BF16 MMAs, FP32
  partials of K chunks summed in order, BF16 (the GEMMs' outputs);
- q (BF16) for the sparse attention;
- K and V each as two 128-groups of E4M3 with a UE8M0 power-of-two scale (exact, by bits:
  ``_ue8m0_pow2_scale``), into the window's KV cache slots, the scales [sk0, sk1, sv0, sv1];
- the index key: LayerNorm(128) (FP32, BF16), E4M3 at one power-of-two scale, into the
  index-K cache's page (keys at row ``slot % 64``, the scale at ``2048 + slot % 64``);
- with a request past 2048 keys (SGLang's top-k takes every key of a shorter one, whatever
  its logits): the indexer's q input LayerNorm (FP32 statistics, BF16), wq_b (BF16), the
  index queries per head as E4M3 at a power-of-two scale, the head weights
  ``weights_proj * 8^-0.5 * 128^-0.5 * q_scale``, and the logits (``_paged_logits``,
  DeepGEMM's epilogue order); a shorter request's rows get zero logits over the 2048 keys.

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. the projection: 128-row tiles x K chunks (FP32 partials);
  2. the q input LayerNorm per (token, 512 columns) (long steps only);
  3. wq_b: 128-row tiles x K chunks (long steps only);
  4. q per (token, 512 columns); 5. K / V per token; 6. the index key per token;
  7. the index queries per token (long steps; else zero logits);
  8. the logits per run of pages (long requests only).

    PYTHONPATH=. python -m torch.distributed.run --standalone --nproc-per-node=1 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_attn_front_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys

from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._paged_logits import paged_page
from pretuned_kernels.megakernels._paged_logits import paged_request
from pretuned_kernels.megakernels._paged_logits import paged_run
from pretuned_kernels.megakernels._paged_logits import paged_span
from pretuned_kernels.megakernels._paged_logits import paged_steps
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
import torch
import torch.distributed as dist
import triton

import helion
import helion.language as hl

X_CHUNKS = int(os.environ.get("M5F_X_CHUNKS", "4"))  # the projection's K chunks
Q_CHUNKS = int(os.environ.get("M5F_QB_CHUNKS", "4"))  # wq_b's K chunks
STEP_PAGES = 2  # the logits' pages a step


def rows(tokens: int) -> int:
    """The MMA token rows: T rounded up to a power of two from 8; rows past T zero."""
    return max(8, 1 << (tokens - 1).bit_length())


def _pow2_scale(amax, floor):
    """``_ue8m0_pow2_scale``: the power of two at or above max(amax, floor) / 448, exact
    (by bits), and its reciprocal (0 for a zero scale)."""
    raw = torch.clamp(amax, min=floor) * (1.0 / 448.0)
    scale = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    return scale, torch.where(scale == 0.0, 0.0, 1.0 / scale)


def _kv_store(part_x, k_cache, v_cache, kv_scales, tok, slot, q_cols, chunks, floor):
    """One token's K / V (a traced helper: its Python loops unroll at trace time): each
    128-group's partials in chunk order, BF16, E4M3 at its UE8M0 scale, into the slot; the
    scales [sk0, sk1, sv0, sv1]."""
    g = hl.arange(128)
    scales = []
    for j in range(4):  # k0, k1, v0, v1
        cols = q_cols + j * 128 + g
        v = hl.load(part_x, [0, tok, cols])
        for p in range(1, chunks):
            v = v + hl.load(part_x, [p, tok, cols])
        v = v.to(torch.bfloat16).to(torch.float32)
        s, inv = _pow2_scale(torch.amax(torch.abs(v)), floor)
        q = torch.clamp(v * inv, -448.0, 448.0).to(torch.float8_e4m3fn)
        if j < 2:
            hl.store(k_cache, [slot, j * 128 + g], q)
        else:
            hl.store(v_cache, [slot, (j - 2) * 128 + g], q)
        scales.append(s)
    for j in range(4):
        hl.store(kv_scales, [slot, j], scales[j])


def _q_task(qo_t, qo_c, part_x, q_out, chunks):
    """A query task (token ``qo_t``, 512 columns; a traced helper): the projection's partials
    in chunk order, BF16."""
    qo_cols = qo_c.begin * 512 + hl.arange(512)
    qo_v = hl.load(part_x, [0, qo_t.begin, qo_cols])
    for qo_p in range(1, chunks):
        qo_v = qo_v + hl.load(part_x, [qo_p, qo_t.begin, qo_cols])
    hl.store(q_out, [qo_t.begin, qo_cols], qo_v.to(torch.bfloat16))


def _index_key_task(
    tok,
    slot,
    part_x,
    kn_w,
    kn_b,
    cache_keys,
    cache_scales,
    kr_off,
    chunks,
    page,
    ln_eps,
    idx_floor,
):
    """One token's index key (a traced helper): LayerNorm (FP32, BF16), E4M3 at a UE8M0 scale,
    into the index-K cache's page (the key at row ``slot % 64``, the scale at
    ``2048 + slot % 64``)."""
    ihead = 128
    ik_cols = kr_off + hl.arange(ihead)
    ik_v = hl.load(part_x, [0, tok, ik_cols])
    for ik_p in range(1, chunks):
        ik_v = ik_v + hl.load(part_x, [ik_p, tok, ik_cols])
    ik_v = ik_v.to(torch.bfloat16).to(torch.float32)
    ik_mean = torch.sum(ik_v) / ihead
    ik_d = ik_v - ik_mean
    ik_rstd = torch.rsqrt(torch.sum(ik_d * ik_d) / ihead + ln_eps)
    ik_n = (
        (ik_d * ik_rstd * hl.load(kn_w, [slice(None)]) + hl.load(kn_b, [slice(None)]))
        .to(torch.bfloat16)
        .to(torch.float32)
    )
    ik_s, ik_inv = _pow2_scale(torch.amax(torch.abs(ik_n)), idx_floor)
    ik_page = slot // page
    ik_off = slot % page
    hl.store(
        cache_keys,
        [ik_page, ik_off, slice(None)],
        torch.clamp(ik_n * ik_inv, -448.0, 448.0).to(torch.float8_e4m3fn),
    )
    hl.store(cache_scales, [ik_page, 32 * page + ik_off], ik_s)


def _dense_slots(tok, z, page_table, lengths, slots, pages_w, page):
    """A short request's row (a traced helper; ``z``: the 2048 key lanes): all its keys'
    slots (the top-k takes them whole), -1 past its count."""
    pg = hl.load(page_table, [tok, z // page], extra_mask=z // page < pages_w)
    n = hl.load(lengths, [tok])
    hl.store(slots, [tok, z], torch.where(z < n, pg * page + z % page, -1))


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("FRONT"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_attn_front_tp4(
    x,  # [M, 5632] bf16: the block input (rows past T zero)
    x_k,  # [M, 44, 128] bf16: the same by K step (ring)
    w_x,  # [2696, 44, 128] bf16: wq shard | wk | wv | indexer wk | weights_proj
    ln_w,  # [5632] fp32: the indexer's q input LayerNorm
    ln_b,  # [5632] fp32
    w_qb,  # [1024, 44, 128] bf16: the indexer's wq_b
    kn_w,  # [128] fp32: the indexer's key LayerNorm
    kn_b,  # [128] fp32
    loc,  # [T] int64: the window rows' KV cache slots
    lengths,  # [T] int32: each row's key count (its context + its window up to it)
    page_table,  # [T, W] int32: each row's request's pages (SGLang's per-row table)
    k_cache,  # [slots, 256] e4m3
    v_cache,  # [slots, 256] e4m3
    kv_scales,  # [slots, 4] fp32: sk0, sk1, sv0, sv1
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] fp32: its key scales (2048 + j)
    # scratch / outputs
    part_x,  # [X_CHUNKS, M, 2696] fp32
    ln_x,  # [M, 5632] bf16: the normed input (rows past T zero)
    ln_k,  # [M, 44, 128] bf16: the same by K step (ring)
    part_q,  # [Q_CHUNKS, M, 8, 128] fp32
    q_out,  # [T, 2048] bf16 out: the attention queries
    q8,  # [M * 8, 128] e4m3 out: the index queries (row r's heads at 8 r)
    raw_w,  # [M, 8] fp32: weights_proj's BF16 outputs
    q_scale,  # [M, 8] fp32: the index queries' scales
    logits,  # [T, W * 64] fp32 out
    slots,  # [T, 2048] int32 out: a short request's rows' keys (all of them; -1 past a row's count)
    kv_floor: hl.constexpr,  # the KV scales' amax floor (448 * scale_floor)
) -> None:
    m_rows, k_steps, _ = x_k.shape
    hidden = x.size(1)
    tokens = loc.size(0)
    nx = w_x.size(0)
    nq = w_qb.size(0)
    x_chunks = part_x.size(0)
    q_chunks = part_q.size(0)
    x_steps = k_steps // x_chunks
    q_steps = k_steps // q_chunks
    heads = 8
    head_dim = 256
    q_cols = heads * head_dim
    ihead = 128
    kr_off = q_cols + 2 * head_dim
    w_off = kr_off + ihead
    pages_w = page_table.size(1)
    window = 4
    requests = tokens // window
    req_lanes = triton.next_power_of_2(requests)
    lane_rows = triton.next_power_of_2(tokens)
    logit_tasks = min(pages_w * requests, 148)
    top_k = 2048
    page = 64
    idx_floor = 1e-10
    ln_eps = 1e-6
    weight_scale = 0.03125  # 8^-0.5 * 128^-0.5
    col_blocks = hidden // 512

    hl.pdl_wait()
    hl.prefetch_code()

    # 1. the projection: FP32 partials of K chunks (BF16 MMAs)
    for xp_n, xp_c in hl.tile([nx, x_chunks], block_size=[128, 1]):
        xp_acc = hl.zeros([xp_n, m_rows], dtype=torch.float32)
        for xp_k in hl.tile(x_steps, block_size=1):
            xp_step = xp_c.begin * x_steps + xp_k.begin
            xp_acc = hl.dot(w_x[xp_n, xp_step, :], x_k[:, xp_step, :].T, acc=xp_acc)
        part_x[xp_c.begin, :, xp_n] = xp_acc.T[None, :, :]

    # 2. the q input LayerNorm per (token, 512 columns): the token's statistics (FP32, one
    # pass of sums; each task its own copy), its columns (BF16)
    for ln_t, ln_c in hl.tile([tokens, col_blocks], block_size=[1, 1]):
        ln_lanes = hl.arange(lane_rows)
        if (
            torch.amax(hl.load(lengths, [ln_lanes], extra_mask=ln_lanes < tokens))
            > top_k
        ):
            ln_sum = hl.zeros([512], dtype=torch.float32)
            ln_sq = hl.zeros([512], dtype=torch.float32)
            for ln_i in hl.static_range(11):
                ln_v = x[ln_t.begin, ln_i * 512 + hl.arange(512)].to(torch.float32)
                ln_sum = ln_sum + ln_v
                ln_sq = ln_sq + ln_v * ln_v
            ln_mean = torch.sum(ln_sum) / hidden
            ln_rstd = torch.rsqrt(
                torch.clamp(torch.sum(ln_sq) / hidden - ln_mean * ln_mean, min=0.0)
                + ln_eps
            )
            ln_cols = ln_c.begin * 512 + hl.arange(512)
            ln_x[ln_t.begin, ln_cols] = (
                (x[ln_t.begin, ln_cols].to(torch.float32) - ln_mean)
                * ln_rstd
                * ln_w[ln_cols]
                + ln_b[ln_cols]
            ).to(torch.bfloat16)

    # 3. wq_b over the normed input: FP32 partials of K chunks
    for qb_n, qb_c in hl.tile([nq, q_chunks], block_size=[128, 1]):
        qb_lanes = hl.arange(lane_rows)
        if (
            torch.amax(hl.load(lengths, [qb_lanes], extra_mask=qb_lanes < tokens))
            > top_k
        ):
            qb_acc = hl.zeros([qb_n, m_rows], dtype=torch.float32)
            for qb_k in hl.tile(q_steps, block_size=1):
                qb_step = qb_c.begin * q_steps + qb_k.begin
                qb_acc = hl.dot(
                    w_qb[qb_n, qb_step, :], ln_k[:, qb_step, :].T, acc=qb_acc
                )
            part_q[qb_c.begin, :, qb_n.begin // 128, :] = qb_acc.T

    # 4. q per (token, 512 columns): the partials in chunk order, BF16
    for qo_t, qo_c in hl.tile([tokens, q_cols // 512], block_size=[1, 1]):
        _q_task(qo_t, qo_c, part_x, q_out, x_chunks)

    # 5. K / V per token: two 128-groups each, E4M3 at a UE8M0 scale, into the slot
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

    # 6. the index key per token: LayerNorm (FP32, BF16), E4M3 at a UE8M0 scale, into the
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

    # 7. the index queries per token: per head E4M3 at a UE8M0 scale; the head weights'
    # inputs (weights_proj's BF16 outputs and the scales). A short request's rows: zero
    # logits over the 2048 keys its top-k takes whole, and those keys' slots (a dense step
    # takes them without the top-k)
    for iq_t in hl.tile(tokens, block_size=1):
        if hl.load(lengths, [iq_t.begin // window * window + window - 1]) > top_k:
            iq_v = part_q[0, iq_t.begin, :, :]
            for iq_p in hl.static_range(1, q_chunks):
                iq_v = iq_v + part_q[iq_p, iq_t.begin, :, :]
            iq_v = iq_v.to(torch.bfloat16).to(torch.float32)
            iq_s, iq_inv = _pow2_scale(torch.amax(torch.abs(iq_v), dim=1), idx_floor)
            q8[iq_t.begin * heads + hl.arange(heads), :] = torch.clamp(
                iq_v * iq_inv[:, None], -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            iq_cols = w_off + hl.arange(heads)
            iq_w = part_x[0, iq_t.begin, iq_cols]
            for iq_p in hl.static_range(1, x_chunks):
                iq_w = iq_w + part_x[iq_p, iq_t.begin, iq_cols]
            raw_w[iq_t.begin, :] = iq_w.to(torch.bfloat16).to(torch.float32)
            q_scale[iq_t.begin, :] = iq_s
        else:
            iq_z = hl.arange(top_k)
            hl.store(
                logits,
                [iq_t.begin, iq_z],
                hl.zeros([top_k], dtype=torch.float32),
                extra_mask=iq_z < pages_w * page,
            )
            _dense_slots(iq_t.begin, iq_z, page_table, lengths, slots, pages_w, page)

    hl.pdl_launch_dependents()
    # 8. the logits (``_paged_logits``): every long request's pages in contiguous runs
    # over the tasks, its window's 4 rows x 8 heads one MMA a page, DeepGEMM's epilogue
    for lg_w in hl.tile(logit_tasks, block_size=1):
        lg_run = paged_run(
            lg_w,
            logit_tasks,
            requests,
            window,
            lengths,
            req_lanes=req_lanes,
            min_keys=top_k,
            page=page,
        )
        for lg_bt in hl.tile(requests, block_size=1):
            lg_steps, lg_p0 = paged_span(lg_bt.begin, lg_run)
            if lg_steps > 0:
                lg_req, lg_ph1, lg_ph2, lg_ph3, lg_ph4 = paged_request(
                    lg_bt.begin,
                    lg_steps,
                    lg_p0,
                    page_table,
                    window,
                    q8,
                    raw_w,
                    q_scale,
                    weight_scale,
                    window=window,
                    group=window,
                    heads=heads,
                    page=page,
                    step_pages=2,
                )
                for lg_i in hl.tile(paged_steps(lg_steps, 2), block_size=1):
                    lg_ph1, lg_ph2, lg_ph3, lg_ph4 = paged_page(
                        lg_i.begin,
                        lg_req,
                        page_table,
                        cache_keys,
                        cache_scales,
                        logits,
                        lg_ph1,
                        lg_ph2,
                        lg_ph3,
                        lg_ph4,
                        group=window,
                        page=page,
                        step_pages=2,
                    )


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(["x_k", "w_x", "ln_k", "w_qb", "cache_keys"])


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS)
    stages = int(os.environ.get("M5F_FRONT_STAGES", "0")) or 5
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
    )


@functools.cache
def scratch(
    device: torch.device, tokens: int, width: int, m_rows: int = 0
) -> dict[str, torch.Tensor]:
    """The kernel's scratch at ``m_rows`` token rows (default ``rows(T)``)."""
    f32, bf16, e4m3 = torch.float32, torch.bfloat16, torch.float8_e4m3fn
    M, H = m_rows or rows(tokens), _setup.HIDDEN

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "part_x": z(X_CHUNKS, M, _setup.X_ROWS),
        "ln_x": z(M, H, dtype=bf16),
        "part_q": z(Q_CHUNKS, M, _setup.IDX_HEADS, _setup.IDX_D),
        "q_out": z(tokens, _setup.Q_HEADS * _setup.HEAD_D, dtype=bf16),
        "q8": z(M * _setup.IDX_HEADS, _setup.IDX_D, dtype=e4m3),
        "raw_w": z(M, _setup.IDX_HEADS),
        "q_scale": z(M, _setup.IDX_HEADS),
        "logits": z(tokens, width * _setup.PAGE),
        "slots": z(tokens, _setup.TOPK, dtype=torch.int32),
    }


def kernel_args(x, w: dict, loc, lengths, page_table, kv: dict, kv_floor: float = 0.0):
    """``m5f_attn_front_tp4``'s arguments: the block input ``x`` [rows(T), 5632] (BF16,
    rows past T zero), the weights (``_setup.attn_weights``), the window's slots ``loc``
    [T] (sets T), the rows' key counts, the per-row page table [T, W] and the caches
    ``kv`` (k_cache, v_cache, kv_scales, index_k [pages, 64 * 132] uint8)."""
    tokens = loc.size(0)
    m, hidden = x.shape
    assert m == rows(tokens), (m, tokens)
    sc = scratch(x.device, tokens, page_table.size(1))
    ik = kv["index_k"]
    pages = ik.size(0)
    cache_keys = ik.view(torch.float8_e4m3fn).view(pages, 66, 128)
    cache_scales = ik.view(torch.float32).view(pages, 2112)
    return (
        x,
        x.view(m, hidden // 128, 128),
        w["w_x"].view(-1, hidden // 128, 128),
        w["ln_w"],
        w["ln_b"],
        w["w_qb"].view(-1, hidden // 128, 128),
        w["kn_w"],
        w["kn_b"],
        loc,
        lengths,
        page_table,
        kv["k_cache"],
        kv["v_cache"],
        kv["kv_scales"],
        cache_keys,
        cache_scales,
        sc["part_x"],
        sc["ln_x"],
        sc["ln_x"].view(m, hidden // 128, 128),
        sc["part_q"],
        sc["q_out"],
        sc["q8"],
        sc["raw_w"],
        sc["q_scale"],
        sc["logits"],
        sc["slots"],
        kv_floor,
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(
        m5f_attn_front_tp4, "FRONT", mk_config, args, "lengths"
    )


# ---------------------------------------------------------------------------- check / timing

REQS = tuple(int(b) for b in os.environ.get("REQS", "1,2,4,8").split(","))
# each request's context before its window (cycled): short (< 2048: no indexer) and long
CTXS = tuple(int(c) for c in os.environ.get("CTXS", "3000,700,5000,9000").split(","))
WIDTH_PAGES = int(
    os.environ.get("WIDTH_PAGES", "256")
)  # the page table's width (16K keys)


def make_caches(B: int, ctxs, device, seed: int = 0):
    """A synthetic KV pool for B requests: request b's pages contiguous (shuffled page ids),
    its context filled with random FP8 rows; the per-row page table, key counts and the
    window's slots."""
    W, page = _setup.WINDOW, _setup.PAGE
    g = torch.Generator(device=device).manual_seed(500 + seed)
    req_pages = [-(-(c + W) // page) for c in ctxs]
    total = sum(req_pages) + 2
    perm = torch.randperm(total, generator=g, device=device).to(torch.int32) + 0
    perm = perm[perm != 0][: sum(req_pages)]  # page 0: SGLang's dummy
    table = torch.zeros(B, WIDTH_PAGES, dtype=torch.int32, device=device)
    o = 0
    for b, n in enumerate(req_pages):
        table[b, :n] = perm[o : o + n]
        o += n
    slots = total * page
    kv = {
        "k_cache": (torch.randn(slots, 256, generator=g, device=device) * 2).to(
            torch.float8_e4m3fn
        ),
        "v_cache": (torch.randn(slots, 256, generator=g, device=device) * 2).to(
            torch.float8_e4m3fn
        ),
        "kv_scales": torch.full((slots, 4), 0.0625, device=device),
        "index_k": torch.zeros(total, page * 132, dtype=torch.uint8, device=device),
    }
    ik = kv["index_k"]
    ik.view(torch.float8_e4m3fn).view(total, 66, 128)[:, :64] = (
        torch.randn(total, 64, 128, generator=g, device=device) * 40
    ).to(torch.float8_e4m3fn)
    ik.view(torch.float32).view(total, 2112)[:, 2048:] = 2.0**-8
    rows_ = torch.arange(B * W, device=device)
    req = rows_ // W
    ctx_t = torch.tensor(list(ctxs), device=device)
    pos = ctx_t[req] + rows_ % W
    lengths = (pos + 1).to(torch.int32)
    loc = table[req, pos // page].long() * page + pos % page
    pt_rows = table[req].contiguous()
    return kv, pt_rows, lengths, loc


def correctness_check(verbose: bool = True) -> bool:
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.attn_weights(device=device)
    ok = True
    W, page = _setup.WINDOW, _setup.PAGE
    for B in REQS:
        T = B * W
        ctxs = [CTXS[(b) % len(CTXS)] for b in range(B)]
        kv, pt_rows, lengths, loc = make_caches(B, ctxs, device, seed=B)
        g = torch.Generator(device=device).manual_seed(40 + B)
        x = torch.zeros(rows(T), _setup.HIDDEN, device=device, dtype=torch.bfloat16)
        x[:T] = torch.randn(T, _setup.HIDDEN, generator=g, device=device).to(
            torch.bfloat16
        )
        args = kernel_args(x, w, loc, lengths, pt_rows, kv)
        fn = compile_kernel(args)
        sc = scratch(device, T, pt_rows.size(1))
        fn(*args)
        torch.cuda.synchronize()
        ref = _setup.attn_front(x[:T], w)
        lines = []
        ok &= report(lines, "q", sc["q_out"], ref["q"], 2e-2)
        ok &= report(
            lines, "k fp8", kv["k_cache"][loc].float(), ref["k8"].float(), 2e-2
        )
        ok &= report(
            lines, "v fp8", kv["v_cache"][loc].float(), ref["v8"].float(), 2e-2
        )
        ok &= report(lines, "kv scales", kv["kv_scales"][loc], ref["kv_scales"], 1e-6)
        ik = kv["index_k"]
        pages = ik.size(0)
        keys = ik.view(torch.float8_e4m3fn).view(pages, 66, 128)
        kscales = ik.view(torch.float32).view(pages, 2112)
        ok &= report(
            lines,
            "index keys",
            keys[loc // page, loc % page].float(),
            ref["ik8"].float(),
            2e-2,
        )
        ok &= report(
            lines,
            "index key scales",
            kscales[loc // page, 2048 + loc % page],
            ref["ik_scale"],
            1e-6,
        )
        long_rows = [t for t in range(T) if lengths[(t // W) * W + W - 1] > _setup.TOPK]
        if long_rows:
            lr = torch.tensor(long_rows, device=device)
            q8 = sc["q8"].view(-1, 8, 128)[lr]
            ok &= report(lines, "index q", q8.float(), ref["iq8"][lr].float(), 2e-2)
            wts = sc["raw_w"][lr] * 0.03125 * sc["q_scale"][lr]
            ok &= report(lines, "head weights", wts, ref["weights"][lr], 2e-2)
            # the logits over each long row's keys
            errs = []
            for t in long_rows:
                n = int(lengths[t])
                pos = torch.arange(n, device=device)
                pg = pt_rows[t, pos // page].long()
                k8 = keys[pg, pos % page]
                ks = kscales[pg, 2048 + pos % page]
                lg = _setup.index_logits(ref["iq8"][t], ref["weights"][t], k8, ks)
                errs.append((sc["logits"][t, :n], lg))
            got = torch.cat([e[0] for e in errs])
            want = torch.cat([e[1] for e in errs])
            ok &= report(lines, "logits", got, want, 2e-2)
        short_rows = [t for t in range(T) if t not in long_rows]
        if short_rows:
            z = sc["logits"][torch.tensor(short_rows, device=device), :2048]
            lines.append(f"  short-row logits zero: {bool((z == 0).all())}")
            ok &= bool((z == 0).all())
            good = True
            for t in short_rows:
                n = int(lengths[t])
                pos = torch.arange(_setup.TOPK, device=device)
                want = torch.where(
                    pos < n,
                    pt_rows[t, (pos // page).clamp(max=pt_rows.size(1) - 1)] * page
                    + pos % page,
                    -1,
                ).to(torch.int32)
                good &= bool(torch.equal(sc["slots"][t], want))
            lines.append(f"  short-row slots exact: {good}")
            ok &= good
        if verbose:
            say(f"B={B} T={T} ctxs={ctxs}\n" + "\n".join(lines))
    return ok


def benchmark(verbose: bool = True) -> dict:
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    sets = [_setup.attn_weights(seed=li, device=device) for li in range(layers)]
    W = _setup.WINDOW
    results = {}
    for B in REQS:
        T = B * W
        ctxs = [CTXS[b % len(CTXS)] for b in range(B)]
        cache_sets = [make_caches(B, ctxs, device, seed=li) for li in range(layers)]
        x = torch.zeros(rows(T), _setup.HIDDEN, device=device, dtype=torch.bfloat16)
        x[:T] = torch.randn(T, _setup.HIDDEN, device=device).to(torch.bfloat16)
        calls = []
        for li, w in enumerate(sets):
            kv, pt_rows, lengths, loc = cache_sets[li]
            args = kernel_args(x, w, loc, lengths, pt_rows, kv)
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose:
            say(
                f"m5f_attn_front_tp4 B={B} T={T} ctxs={ctxs}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    _rank, _local, group = initialize_group("m5f_attn_front_tp4")
    try:
        ok = correctness_check()
        verdict(ok, group, "m5f_attn_front_tp4")
        if not check_only:
            benchmark()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
