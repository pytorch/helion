# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Mistral-Large-4 DSA indexer for a speculative-verify step (1-16 requests'
windows of 4 rows), from the layer input to every row's logits over its request's
keys, as one persistent Gluon megakernel (``glm5_3_indexer_tp4``'s structure); the
top-2048
selection stays SGLang's (``topk_transform_paged_v2`` reads the logits).
Replicated on every rank (SGLang's indexer weights are not tensor-parallel).

The key and the head gates come from the attention front (``ml4_attn_front_tp4``:
its kv root projects wk and weights_proj beside kv_a, its key root stores the
window's FP8 keys in the index-K cache and the SSMax-scaled BF16 gates). The
roots (SGLang's ``Indexer._fused_q_prepare_and_store`` query half without
q-LoRA + DeepGEMM's ``fp8_paged_mqa_logits``):

- norm, per (token, 1024 columns): the q input LayerNorm (the token's FP32
  statistics, each task its own copy; BF16 output) and its FP8 copy with a UE8M0
  scale per 128 (DeepGEMM's input quant), the E8M0 byte repeated for the
  block-scaled MMA's 4 groups of 32.
- q: wq_b (block FP8 [32 * 128, 6144]) as MXFP8 block-scaled MMAs, per head and
  K chunk of 1536 (FP32 partials).
- query, per (token, 8 heads): the partials in chunk order (BF16: DeepGEMM's
  output), RoPE of each head's leading 64 dims (the indexer's table: identity on
  a NoPE indexer), the head weights (the front's gates * softmax_scale *
  heads^-0.5) folded in by magnitude, FP8 at one scale (the task's 8 heads), the
  weights' signs (the task's byte of the row's int32 word):
  w_h relu(q_h . k) = sign(w_h) relu((|w_h| q_h) . k).
- logits (``_paged_logits``' pair form), per (request, page pair): the pair's
  128 keys against the window's 4 rows in one MMA (issued from an MMA
  partition), DeepGEMM's FP32 epilogue with each head's sign xor'd into its
  ReLU and each 8 heads' scale; every request's pages split evenly over the
  tasks (a task reads 1-2 requests' queries and a contiguous run of each one's
  pages).

A request whose window's last row has at most 2048 keys (SGLang's top-k then
takes every key, whatever its logits) gets zero logits over them; a step without a
longer request skips every root (wq_b is not streamed).

The split-K partials are summed in a fixed order (no atomics): the outputs are
run-to-run deterministic.

``correctness_check()`` compares with the torch reference (``_setup``) at the
served window, each rank on its own copy; ``main()`` runs it, then times the
kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_indexer_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._paged_logits import PAIR
from pretuned_kernels.megakernels._paged_logits import paged_pair_request
from pretuned_kernels.megakernels._paged_logits import paged_pair_step
from pretuned_kernels.megakernels._paged_logits import paged_run
from pretuned_kernels.megakernels._paged_logits import paged_span
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm_setup
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import (
    rope_interleaved,
)
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import fp8_ue8m0_groups
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import mx_rows
import torch
import torch.distributed as dist
import triton

import helion
import helion.language as hl

# wq_b's stream rides the TMA ring with its scale bytes and the FP8 input's; every
# other memory op is a pointer access.
RING_LOADS = ("qb_view", "wq_mx", "xq8_steps", "xs8", "cache_keys")
CONFIG = {
    "block_sizes": [],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    # (with a page pair's keys a slot, 4 overrun the shared memory)
    "num_stages": 3,
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization derived from
    ``bound`` (the logits' MMAs issue from the MMA partition: the body runs the
    epilogue alone, a step's accumulator double-buffered)."""
    config = dict(CONFIG)
    return helion.Config(**config, **ring_config_fields(bound, RING_LOADS))


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def ml4_indexer_tp4(
    x,  # [T, 6144] bf16: the layer's input RMSNorm output
    ln_weight,  # [6144] f32: the q input LayerNorm
    ln_bias,  # [6144] f32
    wq_b,  # [4096, 6144] e4m3: per head 128 rows (rope 64 | nope 64)
    wq_mx,  # [32, 24, 8, 128] uint8: their E8M0 scale bytes per (row, 32 columns)
    gates,  # [R, 32] f32: the front's head gates (BF16 values, SSMax applied; R =
    # ml4_moe_tp4.mx_rows(T), a power of two)
    cos_sin,  # [max_position, 64] f32: the indexer's rotary table, cos (32) | sin (32)
    positions,  # [T] int64
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    page_table,  # [T, W] int32: each row's request's pages (SGLang's per-row table)
    lengths,  # [T] int32: row i's key count (its context + its window up to row i)
    xq8,  # [R, 6144] e4m3: scratch, the normed input in FP8 (rows past T stay 0)
    xs8,  # [24, 8, R] uint8: scratch, its E8M0 bytes per (row, 32 columns), a K step's
    # [R rows, 8 groups] as [8, R] (a tensor-descriptor box)
    weight_scale: float,  # softmax_scale * heads ** -0.5
):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(ln_weight.size())
    hl.specialize(ln_weight.stride())
    hl.specialize(wq_b.size())
    hl.specialize(wq_b.stride())
    hl.specialize(wq_mx.size())
    hl.specialize(wq_mx.stride())
    hl.specialize(gates.size())
    hl.specialize(gates.stride())
    hl.specialize(cos_sin.size())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(positions.stride())
    hl.specialize(cache_keys.size())
    hl.specialize(cache_keys.stride())
    hl.specialize(cache_scales.size())
    hl.specialize(cache_scales.stride())
    hl.specialize(page_table.size())
    hl.specialize(page_table.stride())
    hl.specialize(lengths.size())
    hl.specialize(lengths.stride())
    hl.specialize(xq8.size())
    hl.specialize(xq8.stride())
    hl.specialize(xs8.size())
    hl.specialize(xs8.stride())

    rows, hidden = x.shape
    heads = 32
    head_dim = wq_b.size(0) // heads
    pages_w = page_table.size(1)
    mx_rows = xq8.size(0)
    # 1-16 requests' windows of 4 rows (DSpark's verify window; fewer rows: one
    # request's)
    window = min(rows, 4)
    requests = rows // window
    assert rows == requests * window and head_dim == 128 and rows <= mx_rows
    dev = x.device
    page = 64
    q_steps = hidden // 256
    b_chunks = 4
    b_chunk_steps = q_steps // b_chunks
    qb_view = wq_b.view(heads * head_dim, q_steps, 256)
    xq8_steps = xq8.view(mx_rows, q_steps, 256)
    xs8_flat = xs8.view(q_steps * mx_rows * 8)
    q_parts = torch.empty(
        (b_chunks, mx_rows, heads * head_dim), dtype=torch.float32, device=dev
    )
    q_parts_heads = q_parts.view(b_chunks, mx_rows, heads, head_dim)
    # The queries, scales and logits in R rows; rows past ``rows`` are never read
    # back.
    rows_pad = mx_rows
    q8 = torch.empty((rows_pad, heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    q8_rows = q8.view(rows_pad * heads, head_dim)
    # a row's FP8 scales, one per 8 heads (the head weights' magnitudes are in its
    # queries), and its head weights' signs (bit h of an int32 word: w_h < 0; a
    # query task writes its byte, signs8 [rows, 4])
    row_scale = torch.empty((rows_pad, heads // 8), dtype=torch.float32, device=dev)
    signs8 = torch.empty((rows_pad, heads // 8), dtype=torch.int8, device=dev)
    signs = signs8.view(torch.int32).view(rows_pad)
    logits = torch.empty((rows_pad, pages_w * page), dtype=torch.float32, device=dev)
    logit_tasks = min(pages_w, 148)
    req_lanes = triton.next_power_of_2(requests)
    # (request b's pages: row b * window of SGLang's per-row table)
    page_table_req = page_table.view(requests, window * pages_w)
    # SGLang's top-k takes every key of a row with at most index_topk (2048) of them,
    # whatever its logits: a request whose window's last row has no more keys needs
    # none (finite logits), and a step without a longer request skips every root
    # (the lengths are the step's metadata, written before the graph's kernels).
    top_k = 2048

    # (no pre-wait wq_b prefetch: a pre-wait loop may not read the lengths, and a
    # short window, the common case, streams no wq_b at all)
    hl.pdl_wait()
    hl.prefetch_code()

    # norm per (token, 1024 columns): the token's LayerNorm statistics (FP32, one
    # pass of sums; each task its own copy), its columns normed (BF16), then FP8
    # with a UE8M0 scale per 128
    for ln_t, ln_g in hl.tile([rows, hidden], block_size=[1, 1024]):
        ln_lanes = hl.arange(mx_rows)
        if torch.amax(hl.load(lengths, [ln_lanes], extra_mask=ln_lanes < rows)) > top_k:
            ln_token = ln_t.begin
            ln_sum = hl.zeros([1], dtype=torch.float32)
            ln_sq = hl.zeros([1], dtype=torch.float32)
            for ln_a in hl.tile(hidden, block_size=8192):
                ln_x = x[ln_token, ln_a].to(torch.float32)
                ln_sum = ln_sum + torch.sum(ln_x)
                ln_sq = ln_sq + torch.sum(ln_x * ln_x)
            ln_mean = ln_sum / hidden
            ln_rstd = torch.rsqrt(
                torch.clamp(ln_sq / hidden - ln_mean * ln_mean, min=0.0) + 1e-6
            )
            ln_y = (
                (
                    (x[ln_token, ln_g].to(torch.float32) - ln_mean)
                    * ln_rstd
                    * ln_weight[ln_g]
                    + ln_bias[ln_g]
                )
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            ln_q8, ln_e8 = fp8_ue8m0_groups(ln_y.reshape(1, 8, 128))
            xq8[ln_token, ln_g] = ln_q8.reshape(1024)
            # each group's byte for the MMA's 4 groups of 32: the 4 K steps' 8 bytes
            ln_bytes = (
                ln_e8.reshape(4, 2)[:, :, None] + hl.zeros([4, 2, 4], dtype=torch.uint8)
            ).reshape(4, 8)
            hl.store(
                xs8_flat,
                [
                    (ln_g.begin // 256 + hl.arange(4))[:, None] * (mx_rows * 8)
                    + ln_token * 8
                    + hl.arange(8)[None, :]
                ],
                ln_bytes,
            )

    # q: per (head, K chunk), MXFP8 MMAs -> FP32 partials
    for qb_h, qb_c in hl.tile([heads, b_chunks], block_size=[1, 1]):
        qb_lanes = hl.arange(mx_rows)
        if torch.amax(hl.load(lengths, [qb_lanes], extra_mask=qb_lanes < rows)) > top_k:
            qb_acc = hl.zeros([head_dim, mx_rows], dtype=torch.float32)
            for qb_s in hl.tile(b_chunk_steps, block_size=1):
                qb_step = qb_c.begin * b_chunk_steps + qb_s.begin
                qb_acc = hl.dot_scaled(
                    qb_view[qb_h.begin * head_dim + hl.arange(head_dim), qb_step, :],
                    _scale_tile(wq_mx[qb_h.begin, qb_step, :, :], 2),
                    "e4m3",
                    xq8_steps[:, qb_step, :].permute(1, 0),
                    xs8[qb_step, :, :].reshape(mx_rows, 8),
                    "e4m3",
                    acc=qb_acc,
                    out_dtype=torch.float32,
                )
            q_parts[qb_c.begin, :, qb_h.begin * head_dim + hl.arange(head_dim)] = (
                qb_acc.permute(1, 0)
            )

    # the queries per (token, 8 heads): RoPE, the head weights folded in by
    # magnitude, FP8 at one scale, the weights' signs
    for qp_t, qp_h in hl.tile([rows, heads], block_size=[1, 8]):
        # (the last row of this row's request)
        if hl.load(lengths, [qp_t.begin // window * window + window - 1]) > top_k:
            qp_token = qp_t.begin
            qp_pos = positions[qp_token]
            qp_cos = cos_sin[qp_pos, :32]
            qp_sin = cos_sin[qp_pos, 32:]
            qp_lo = q_parts_heads[0, qp_token, qp_h, :64]
            qp_hi = q_parts_heads[0, qp_token, qp_h, 64:]
            for qp_c in hl.static_range(1, b_chunks):
                qp_lo = qp_lo + q_parts_heads[qp_c, qp_token, qp_h, :64]
                qp_hi = qp_hi + q_parts_heads[qp_c, qp_token, qp_h, 64:]
            # (|w_h| before RoPE: a head's rotation is linear, and both halves
            # then take it in the partials' layout)
            # ([1, 8] summed over its token: the weights in a reduction's layout,
            # which both their broadcast and their signs take)
            qp_w = torch.sum(gates[qp_t, qp_h], dim=0) * weight_scale
            qp_wa = torch.abs(qp_w)[:, None]
            qp_lo = rope_interleaved(
                qp_lo.to(torch.bfloat16).to(torch.float32) * qp_wa,
                qp_cos[None, :],
                qp_sin[None, :],
                sin_first=True,
            )
            qp_hi = qp_hi.to(torch.bfloat16).to(torch.float32) * qp_wa
            qp_max = torch.maximum(
                torch.amax(torch.abs(qp_lo), dim=[0, 1]),
                torch.amax(torch.abs(qp_hi), dim=[0, 1]),
            )
            qp_scale = torch.clamp(qp_max, min=1e-4) / 448.0
            qp_inv_scale = 1.0 / qp_scale
            q8[qp_token, qp_h, :64] = torch.clamp(
                qp_lo * qp_inv_scale, -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            q8[qp_token, qp_h, 64:] = torch.clamp(
                qp_hi * qp_inv_scale, -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            row_scale[qp_token, qp_h.begin // 8] = qp_scale
            qp_bit = torch.where(qp_w < 0, 1, 0) << hl.arange(8)
            signs8[qp_token, qp_h.begin // 8] = torch.sum(qp_bit).to(torch.int8)
        else:
            # (finite logits for the keys SGLang's top-k takes whole: 512 a task)
            qp_cols = qp_h.begin // 8 * 512 + hl.arange(512)
            hl.store(
                logits,
                [qp_t.begin, qp_cols],
                hl.zeros([512], dtype=torch.float32),
                extra_mask=qp_cols < pages_w * page,
            )

    hl.pdl_launch_dependents()
    # logits (``_paged_logits``' pair form): every request's page pairs in
    # contiguous runs over the tasks, a pair's keys stacked in one ring slot (one
    # M = 128 MMA for the window's 4 rows), the heads' signs and scales applied in
    # DeepGEMM's epilogue as sums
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
            unit=PAIR,
        )
        for lg_bt in hl.tile(requests, block_size=1):
            lg_units, lg_u0 = paged_span(lg_bt.begin, lg_run)
            if lg_units > 0:
                (
                    lg_req,
                    lg_ph1,
                    lg_ph2,
                    lg_ph3,
                    lg_ph4,
                    lg_sc1,
                    lg_sc2,
                    lg_sg1,
                ) = paged_pair_request(
                    lg_bt.begin,
                    lg_units,
                    lg_u0,
                    page_table_req,
                    q8_rows,
                    lengths,
                    cache_scales,
                    signs,
                    row_scale,
                    window=window,
                    group=window,
                    lanes=window,
                    width=pages_w,
                    heads=heads,
                    page=page,
                )
                for lg_i in hl.tile(lg_units, block_size=1):
                    (
                        lg_ph1,
                        lg_ph2,
                        lg_ph3,
                        lg_ph4,
                        lg_sc1,
                        lg_sc2,
                        lg_sg1,
                    ) = paged_pair_step(
                        lg_i.begin,
                        lg_req,
                        page_table_req,
                        cache_keys,
                        cache_scales,
                        logits,
                        signs,
                        lg_ph1,
                        lg_ph2,
                        lg_ph3,
                        lg_ph4,
                        lg_sc1,
                        lg_sc2,
                        lg_sg1,
                        group=window,
                        page=page,
                    )
    return logits, q8, row_scale, signs


def compile_kernel(args: tuple):
    """``ml4_indexer_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(ml4_indexer_tp4, mk_config, args)


# The served verify steps: 1-16 requests' windows of 4 rows; per step the
# requests' contexts (a window's last row at most 2048 keys: SGLang's top-k takes
# them all).
TOKENS = tuple(int(t) for t in os.environ.get("TOKENS", "4,8,16,32,64").split(","))
CONTEXTS = {
    4: ((1980,), (8000,)),
    8: ((1980, 8000), (5000, 3000)),
    16: ((1980, 8000, 300, 5000), (1000, 2000, 1500, 600)),
    32: ((1980, 8000, 300, 5000, 2600, 700, 4100, 1200), (1000,) * 8),
    64: (
        (1980, 8000, 300, 5000, 2600, 700, 4100, 1200) * 2,
        (900, 1500, 2000, 600) * 4,
    ),
}
WIDE_PAGES = 3170


def scratch(device, tokens: int = 4) -> dict:
    hidden = _setup.HIDDEN
    rows = mx_rows(tokens)
    return {
        "xq8": torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn, device=device),
        "xs8": torch.zeros(hidden // 256, 8, rows, dtype=torch.uint8, device=device),
    }


def _inputs(tokens: int, contexts, width: int, seed: int, device) -> dict:
    """One step of ``len(contexts)`` requests' windows (``tokens`` rows): each
    request ``glm5_3_tp4``'s indexer inputs (x, positions, an index-K cache of
    random keys, its pages, lengths) at its context, the caches in one pool, the
    page table per row (SGLang's) padded to ``width`` (0: the widest request's),
    the widest rotary table, random head gates; ``parts`` keeps the requests'
    own inputs (``_setup.indexer_reference`` each)."""
    window = tokens // len(contexts)
    parts = [
        glm_setup.indexer_inputs(window, c, seed=seed + 7 * i)
        for i, c in enumerate(contexts)
    ]
    width = width or max(p["page_table"].numel() for p in parts)
    tables, base = [], 0
    for p in parts:
        pt = p["page_table"] + base
        pt = torch.cat(
            [pt, torch.zeros(width - pt.numel(), dtype=pt.dtype, device=device)]
        )
        tables.append(pt[None, :].expand(window, width))
        base += p["cache"].size(0)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 3)
    gates = torch.zeros(mx_rows(tokens), 32, device=device)
    gates[:tokens] = (
        torch.randn(tokens, 32, generator=g, device=device).to(torch.bfloat16).float()
    )
    return {
        "x": torch.cat([p["x"] for p in parts]),
        "positions": torch.cat([p["positions"] for p in parts]),
        "cache": torch.cat([p["cache"] for p in parts]),
        "page_table": torch.cat(tables).contiguous(),
        "lengths": torch.cat([p["lengths"] for p in parts]),
        "cos_sin": max((p["cos_sin"] for p in parts), key=lambda t: t.size(0)),
        "gates": gates,
        "parts": parts,
        "window": window,
    }


def _args(inp: dict, w: dict, s: dict) -> tuple:
    keys, scales = glm_setup.cache_views(inp["cache"])
    return (
        inp["x"],
        w["ln_weight"],
        w["ln_bias"],
        w["wq_b"],
        w["wq_mx"],
        inp["gates"],
        inp["cos_sin"],
        inp["positions"],
        keys,
        scales,
        inp["page_table"],
        inp["lengths"],
        s["xq8"],
        s["xs8"],
        _setup.INDEXER_WEIGHT_SCALE,
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Against ``_setup.indexer_reference`` (the folded form, a scale per 8
    heads; each request on its own inputs) for every served step's requests
    (``CONTEXTS``; the first also with a served graph's page-table width): per
    request with more than 2048 keys, the FP8 queries and row scales within 2e-2
    relative RMS, the sign words, and each row's logits over its keys within
    1e-2 (and their distance from DeepGEMM's per-head FP8 form, reported); per
    shorter request, zero logits over its first 2048 keys (SGLang's top-k takes
    them all); a second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.indexer_weights(seed=5, device=device)
    ok = True
    for tokens in TOKENS:
        s = scratch(device, tokens)
        cases = [(c, 0) for c in CONTEXTS[tokens]] + [(CONTEXTS[tokens][0], WIDE_PAGES)]
        for contexts, width in cases:
            inp = _inputs(tokens, contexts, width, 11 + contexts[0], device)
            window = inp["window"]
            args = _args(inp, w, s)
            out = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            rows = []
            for b, part in enumerate(inp["parts"]):
                r0, r1 = b * window, (b + 1) * window
                lens = [int(n) for n in part["lengths"]]
                if lens[-1] <= 2048:
                    n = min(2048, out[0].size(1))
                    zero = bool((out[0][r0:r1, :n] == 0).all())
                    rows.append(
                        f"  {f'request {b} logits':<22} "
                        + ("zero (short)" if zero else "NONZERO  <-- FAIL")
                    )
                    ok &= zero
                    continue
                gates = inp["gates"][r0:r1]
                ref = _setup.indexer_reference(part, w, gates, scale_heads=8)
                base = _setup.indexer_reference(part, w, gates)
                ok &= report(
                    rows,
                    f"request {b} queries",
                    out[1][r0:r1].float(),
                    ref["q8"].float(),
                    2e-2,
                )
                ok &= report(
                    rows,
                    f"request {b} row scales",
                    out[2][r0:r1],
                    ref["row_scale"],
                    2e-2,
                )
                # (a near-zero weight's sign may flip with its rounding)
                flips = int((out[3][r0:r1] ^ ref["signs"]).ne(0).sum())
                rows.append(
                    f"  {f'request {b} sign words':<22} {flips} of {r1 - r0} differ"
                )
                got = torch.cat([out[0][r0 + i, :n] for i, n in enumerate(lens)])
                exp = torch.cat([ref["logits"][i, :n] for i, n in enumerate(lens)])
                per_head = torch.cat(
                    [base["logits"][i, :n] for i, n in enumerate(lens)]
                )
                report(rows, f"request {b} vs per-head", got, per_head, 1.0)
                ok &= report(rows, f"request {b} logits", got, exp, 1e-2)
            again = compile_kernel(args)(*args)
            valid = [int(n) for n in inp["lengths"]]
            # (the queries of the longer requests' rows: the shorter ones' are not
            # computed)
            long_rows = [
                r
                for b, part in enumerate(inp["parts"])
                if int(part["lengths"][-1]) > 2048
                for r in range(b * window, (b + 1) * window)
            ]
            same = all(
                torch.equal(again[0][i, :n], out[0][i, :n]) for i, n in enumerate(valid)
            ) and all(
                torch.equal(_bits(a[long_rows]), _bits(c[long_rows]))
                for a, c in zip(out[1:4], again[1:4], strict=True)
            )
            rows.append(
                f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(
                    f"rank{rank} T={tokens} contexts {contexts} page table "
                    f"{tuple(inp['page_table'].shape)}\n" + "\n".join(rows)
                )
    verdict(ok, group, "ml4_indexer_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window: ``LAYERS`` weight copies
    (default 8) back to back, ``REPS`` times (default 4) in one CUDA graph;
    ``CONTEXT`` keys (default 1024 and 8192), the page table a served graph's
    width."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    results = {}
    for tokens in TOKENS:
        s = scratch(device, tokens)
        for context in [
            int(c) for c in os.environ.get("CONTEXT", "1024,8192").split(",")
        ]:
            args = []
            for i in range(layers):
                inp = _inputs(
                    tokens, (context,) * max(1, tokens // 4), WIDE_PAGES, i, device
                )
                w = _setup.indexer_weights(seed=100 + i, device=device)
                args.append(_args(inp, w, s))

            def step(args=args) -> None:
                for a in args:
                    compile_kernel(a)(*a)

            median, minimum = graph_time(step, layers, reps)
            if verbose:
                say(
                    f"rank{rank} T={tokens} context={context} us/launch med {median:.2f} "
                    f"min {minimum:.2f}"
                )
            results[(tokens, context)] = {
                "latency_us": median,
                "min_latency_us": minimum,
            }
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local_rank, group = initialize_group("ml4_indexer_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_indexer_tp4",
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        correctness_check(group, verbose=verbose)
        return {} if check_only else benchmark(group, verbose=verbose)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
