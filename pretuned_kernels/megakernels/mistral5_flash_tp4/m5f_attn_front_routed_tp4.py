# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash shortcut attention + MoE block, a SPARSE verify step's first launch (a request
past 2048 keys: SGLang's top-k reads the index logits) for TP4 (1-8 requests' NEXTN windows of 4
rows: T = 4..32 tokens): the attention front MK's roots (``m5f_attn_front_tp4``: the
projection, q, the FP8 K / V and index-key stores, the index queries and the paged index
logits) and the routed path's head (``_routed``: router, fc1_latent, top-10 + pick map, the
latent's MXFP8) in one persistent launch. SGLang's ``topk_transform_paged_v2`` then picks each
row's keys, and ``m5f_attn_out_experts_tp4`` runs the out MK's roots beside the routed experts
on this launch's head outputs (the routed scratch, ``_routed.routed_scratch``). Each root's
body is its module's (the front's roots as they are there; the head's traced helpers).

Token rows: ``rows(T)`` = T rounded up to a power of two, at least 16 (the routed head's
GEMMs); the block inputs' rows past T: any values.

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1 projection; R0 router; R1 fc1_latent; 2 q input LayerNorm; 3 wq_b; 4 q; 5 K / V;
  6 index key; R2 top-10 + pick map; R3 latent + MXFP8; 7 index queries; 8 logits.

    PYTHONPATH=. python -m torch.distributed.run --standalone --nproc-per-node=1 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_attn_front_routed_tp4.py [--check]
"""

from __future__ import annotations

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
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _routed
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
from pretuned_kernels.megakernels.mistral5_flash_tp4 import (
    m5f_attn_front_tp4 as attn_front,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _latent_task
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _topk_task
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
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import (
    _pow2_scale,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_front_tp4 import _q_task
import torch
import torch.distributed as dist
import triton

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("SFRONT"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_attn_front_routed_tp4(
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
    # the routed path's head (_routed)
    xr_k,  # [M, 44, 128] bf16: the routed input by K step (rows past T: any values)
    w_g,  # [512, 44, 128] bf16
    w_f,  # [1536, 44, 128] bf16
    bias,  # [512] fp32
    part_g,  # [CHUNKS, M, 512] fp32 scratch
    part_f,  # [CHUNKS, M, 1536] fp32 scratch
    ids,  # [M, 10] int32 out
    wts,  # [M, 10] fp32 out
    picks,  # [M, 16] int32 out (rows past T zero)
    x_q,  # [COPIES, M, 6, 256] e4m3 out (rows past T zero)
    x_s,  # [COPIES, 6, M / 2, 16] uint8 out
    kv_floor: hl.constexpr,  # the KV scales' amax floor (448 * scale_floor)
    scale: hl.constexpr,  # the routed scale
    g_rows: hl.constexpr,  # the head GEMMs' rows a task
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
    # the routed head's
    latent = part_f.size(2)
    r_chunks = part_g.size(0)
    n_exp = bias.size(0)
    r_chunk_steps = xr_k.size(1) // r_chunks
    cols = 512
    copies = x_q.size(0)
    x_flat = x_q.view(copies, m_rows, latent)
    x_s_flat = x_s.view(copies, x_q.size(2) * m_rows * 8)

    hl.pdl_wait()
    hl.prefetch_code()

    # 1. the projection: FP32 partials of K chunks (BF16 MMAs)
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

    # R2. the top-10 per token (FP32 logits: the partials in chunk order) and its pick map
    for tk_t in hl.tile(tokens, block_size=1):
        _topk_task(tk_t.begin, part_g, bias, ids, wts, picks, r_chunks, scale)

    # R3. the latent: the partials in chunk order, BF16 (the GEMM's output); MXFP8 per 32,
    # its bytes step-major
    for lt_t, lt_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _latent_task(lt_t, lt_c, part_f, x_flat, x_s_flat, r_chunks, m_rows)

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
RING_LOADS = attn_front.RING_LOADS | frozenset(["xr_k", "w_g", "w_f"])
HEAD = (
    "xr_k",
    "w_g",
    "w_f",
    "bias",
    "part_g",
    "part_f",
    "ids",
    "wts",
    "picks",
    "x_q",
    "x_s",
)


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS)
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=int(os.environ.get("M5F_SFRONT_STAGES", "0")) or 5,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
    )


def kernel_args(
    x,
    w: dict,
    loc,
    lengths,
    page_table,
    kv: dict,
    xr,
    rw: dict,
    experts: dict,
    scale,
    kv_floor: float = 0.0,
):
    """``m5f_attn_front_routed_tp4``'s arguments: the attention front MK's
    (``m5f_attn_front_tp4.kernel_args``, the block input ``x`` at ``rows(T)``), then the routed
    input ``xr`` [rows(T), 5632] (rows past T: any values), the head weights ``rw`` (``w_gate``,
    ``w_fc1``, ``bias``), the expert views (``weight_views``: the routed scratch's shapes), the
    routed scale."""
    tokens = loc.size(0)
    m, hidden = x.shape
    assert m == rows(tokens), (m, tokens)
    sc = attn_front.scratch(x.device, tokens, page_table.size(1), m)
    ik = kv["index_k"]
    pages = ik.size(0)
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
        ik.view(torch.float8_e4m3fn).view(pages, 66, 128),
        ik.view(torch.float32).view(pages, 2112),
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
        *_routed.tensor_args(HEAD, xr, rw, experts, tokens),
        kv_floor,
        float(scale),
        _routed.head_constants(scale)[2],
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(
        m5f_attn_front_routed_tp4, "SFRONT", mk_config, args, "lengths"
    )


def arg(args: tuple, name: str) -> torch.Tensor:
    return args[list(m5f_attn_front_routed_tp4.signature.parameters).index(name)]


# ---------------------------------------------------------------------------- check / timing

REQS = attn_front.REQS
CTXS = attn_front.CTXS


def inputs(B: int, device, seed: int):
    """A step's inputs: the front MK's caches (``make_caches``: CTXS cycled, long and short
    requests), the block input and the routed input at ``rows(T)``."""
    W, H = _setup.WINDOW, _setup.HIDDEN
    T = B * W
    ctxs = [CTXS[b % len(CTXS)] for b in range(B)]
    kv, pt_rows, lengths, loc = attn_front.make_caches(B, ctxs, device, seed=seed)
    g = torch.Generator(device=device).manual_seed(40 + seed)
    x = torch.zeros(rows(T), H, device=device, dtype=torch.bfloat16)
    x[:T] = torch.randn(T, H, generator=g, device=device).to(torch.bfloat16)
    xr = torch.randn(rows(T), H, generator=g, device=device).to(torch.bfloat16)
    return kv, pt_rows, lengths, loc, x, xr, ctxs


def correctness_check(verbose: bool = True) -> bool:
    """The front outputs against the front MK on the same inputs (its 8 rows below 16 tokens:
    2e-2), the logits of the long rows, the short rows' zero logits and slots; the routed head
    against PyTorch (``reference_head``)."""
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.attn_weights(device=device)
    rw = synthetic(0, device)
    ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
    ok = True
    H = _setup.HIDDEN
    for B in REQS:
        T = B * _setup.WINDOW
        kv, pt_rows, lengths, loc, x, xr, ctxs = inputs(B, device, B)
        kv0 = {k: v.clone() for k, v in kv.items()}
        xf = torch.zeros(attn_front.rows(T), H, device=device, dtype=torch.bfloat16)
        xf[:T] = x[:T]
        fa = attn_front.kernel_args(xf, w, loc, lengths, pt_rows, kv0)
        attn_front.compile_kernel(fa)(*fa)
        torch.cuda.synchronize()
        ref = attn_front.scratch(device, T, pt_rows.size(1))
        args = kernel_args(x, w, loc, lengths, pt_rows, kv, xr, rw, ev, _routed.SCALE)
        compile_kernel(args)(*args)
        torch.cuda.synchronize()
        lines = []
        ok &= report(lines, "q", arg(args, "q_out"), ref["q_out"], 2e-2)
        for name in ("k_cache", "v_cache", "kv_scales"):
            ok &= report(
                lines, name, kv[name][loc].float(), kv0[name][loc].float(), 2e-2
            )
        page = _setup.PAGE
        ok &= report(
            lines,
            "index cache (window rows)",
            kv["index_k"].view(-1, page * 132)[loc // page].float(),
            kv0["index_k"].view(-1, page * 132)[loc // page].float(),
            2e-2,
        )
        long_rows = [t for t in range(T) if lengths[(t // 4) * 4 + 3] > _setup.TOPK]
        short_rows = [t for t in range(T) if t not in long_rows]
        if long_rows:
            got, want = [], []
            for t in long_rows:
                n = int(lengths[t])
                got.append(arg(args, "logits")[t, :n])
                want.append(ref["logits"][t, :n])
            ok &= report(
                lines, "logits (long rows)", torch.cat(got), torch.cat(want), 2e-2
            )
        if short_rows:
            sr = torch.tensor(short_rows, device=device)
            same = torch.equal(arg(args, "slots")[sr], ref["slots"][sr])
            zero = bool((arg(args, "logits")[sr, :2048] == 0).all())
            lines.append(f"  short rows: slots exact {same}, logits zero {zero}")
            ok &= same and zero
        r_ids, r_wts, _xd, _r_xq, _r_xs = reference_head(xr[:T], rw)
        ids, wt = arg(args, "ids")[:T], arg(args, "wts")[:T]
        same = (ids.sort(1).values == r_ids.sort(1).values).float().mean().item()
        lines.append(f"  ids (as sets) agree {same:.4f}")
        ok &= same > 0.99
        ok &= report(
            lines, "weights (sorted)", wt.sort(1).values, r_wts.sort(1).values, 1e-3
        )
        if verbose:
            say(f"B={B} T={T} ctxs={ctxs}\n" + "\n".join(lines))
    return ok


def benchmark(verbose: bool = True) -> dict:
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    results = {}
    for B in REQS:
        T = B * _setup.WINDOW
        calls = []
        for li in range(layers):
            w = _setup.attn_weights(seed=li, device=device)
            rw = synthetic(li, device)
            ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
            kv, pt_rows, lengths, loc, x, xr, ctxs = inputs(B, device, li)
            args = kernel_args(
                x, w, loc, lengths, pt_rows, kv, xr, rw, ev, _routed.SCALE
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose:
            say(
                f"m5f_attn_front_routed_tp4 B={B} T={T} ctxs={ctxs}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    _rank, _local, group = initialize_group("m5f_attn_front_routed_tp4")
    try:
        if os.environ.get("SKIP_CHECK") != "1":
            verdict(correctness_check(), group, "m5f_attn_front_routed_tp4")
        if not check_only:
            benchmark()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
