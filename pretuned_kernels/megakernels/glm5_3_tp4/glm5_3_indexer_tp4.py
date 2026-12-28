# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) DSA indexer for a speculative-verify step (B requests'
windows of the same rows, 6 at EAGLE 5/1/6), from the layer input and q_lora to
every row's logits over its keys, as one persistent Gluon megakernel; the top-2048
selection stays SGLang's (``topk_transform_paged_v2`` reads the logits).
Replicated on every rank (SGLang's indexer weights are not tensor-parallel).

The key runs in the attention front (``glm5_3_attn_front_tp4``, as
sgl-nvidia-mega's QkvAProjSmallM + MlaPrologue): its kv root projects wk beside
kv_a and its key root stores the window's FP8 keys in the index-K cache, which
this kernel's logits read. The roots (SGLang's
``Indexer._fused_q_prepare_and_store`` query half + DeepGEMM's
``fp8_paged_mqa_logits``):

- gate: weights_proj (BF16 [32, 6144]) in 16-row tasks (mma.sync) over every
  row of the step (``lanes``) as FP32 partials of 8 K chunks; summed in chunk
  order and rounded to BF16 (the GEMM output).
- q: wq_b (BF16 [32 * 128, 2048]) as FP32 partials of 4 K chunks.
- query, per (token, 8 or 16 heads): RoPE of each head's leading 64 dims, the
  head weights (the gate * softmax_scale * heads^-0.5) folded in by magnitude, FP8
  at one scale per 8 heads, the weights' signs (bits of the row's int32 word):
  w_h relu(q_h . k) = sign(w_h) relu((|w_h| q_h) . k).
- logits (``_paged_logits``' pair form): every request's page pairs (its last
  row's key count bounds them; the page table may be a CUDA graph's, the max
  context's pages) flattened in contiguous runs over the tasks; per pair the FP8
  scores of its 128 keys against a row group's queries in one MMA (issued from an
  MMA partition), then DeepGEMM's FP32 epilogue as sums with each head's sign
  xor'd into its ReLU and each 8 heads' scale, times the key's scale. The queries
  lie on each request's power-of-two lanes (8 for a 6-row window); the logits go
  to SGLang's dense rows.

The split-K partials are summed in a fixed order (no atomics): the outputs are
run-to-run deterministic.

``correctness_check()`` compares with the torch reference (``_setup``) at the
served window for 1, 4 and 8 requests, each rank on its own copy; ``main()`` runs
it, then times the kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_tp4/glm5_3_indexer_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._paged_logits import PAIR
from pretuned_kernels.megakernels._paged_logits import paged_pair_request
from pretuned_kernels.megakernels._paged_logits import paged_pair_step
from pretuned_kernels.megakernels._paged_logits import paged_run
from pretuned_kernels.megakernels._paged_logits import paged_span
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import hadamard_rows
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import (
    rope_interleaved,
)
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The GEMMs' operands ride the TMA ring; every other memory op is a pointer
# access (``mk_config``).
RING_LOADS = (
    "kg_w",
    "x_chunked",
    "qb_w",
    "q_lora_chunked",
    "cache_keys",
    "cache_scales",
)

CONFIG = {
    # The loops without a block size, in loop order: the gate's rows (kg_t)
    # and K steps (kg_k), q's rows (qb_t) and K steps (qb_k).
    "block_sizes": [8, 256, 16, 128],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    # (a slot holds a page pair's keys, 16 KB: 4 overrun the shared memory)
    "num_stages": 3,
}


def lanes(rows: int) -> int:
    """The token lanes of ``rows`` window rows: the next power of two, at least 16
    (the GEMMs' token tile: every row in one task, each weight tile streamed once)."""
    return max(16, 1 << (rows - 1).bit_length())


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the gate's and q's token tiles at the rows' lanes, its K
    steps halved past 32 lanes, the logits' MMAs issued from an MMA partition,
    and the ring's indexing and warp specialization (the roots whose dots read
    a ``RING_LOADS`` operand) derived from ``bound``."""
    n = lanes(int(bound.fake_args[0].size(0)))
    config = dict(CONFIG)
    # past 32 lanes, half the K steps (the slots' token boxes double again)
    k = 1 + (n > 32)
    config["block_sizes"] = [n, 256 // k, n, 128 // k]
    return helion.Config(**config, **ring_config_fields(bound, RING_LOADS))


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_indexer_tp4(
    x,  # [T, 6144] bf16: the layer's input RMSNorm output
    q_lora,  # [T, 2048] bf16
    wgate,  # [32, 6144] bf16: weights_proj
    wq_b,  # [4096, 2048] bf16: per head 128 rows (rope 64 | nope 64)
    cos_sin,  # [max_position, 64] f32: cos (32) | sin (32)
    positions,  # [T] int64
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    page_table,  # [B, W] int32: each request's pages (a request's row of SGLang's
    # per-row table, e.g. its [::window] view)
    lengths,  # [T] int32: row i's key count (its context + its window up to row i)
    weight_scale: float,  # softmax_scale * heads ** -0.5
    hadamard: hl.constexpr = False,  # GLM-5.4: the queries' Hadamard after RoPE
):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(q_lora.size())
    hl.specialize(q_lora.stride())
    hl.specialize(wgate.size())
    hl.specialize(wgate.stride())
    hl.specialize(wq_b.size())
    hl.specialize(wq_b.stride())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(cache_keys.stride())
    hl.specialize(cache_scales.stride())
    hl.specialize(page_table.size())
    hl.specialize(lengths.size())

    rows, hidden = x.shape
    q_lora_n = q_lora.size(1)
    gate_rows = wgate.size(0)
    heads = 32
    head_dim = wq_b.size(0) // heads
    # B requests' windows of the same rows
    requests, pages_w = page_table.shape
    window = rows // requests
    assert rows == requests * window and head_dim == 128 and gate_rows == heads
    # The queries of request b's row t at lane b * lane_n + t (lane_n: the
    # window's next power of two), ``group`` rows to a logits MMA (N = group *
    # heads, a divisor of the window: no dead lanes).
    lane_n = 1 << (window - 1).bit_length()
    group = 4 if window % 4 == 0 else 2 if window % 2 == 0 else 1
    # (the logits' step loop carries each row group's sign words by name,
    # lg_sg1..3: the served 6-row window's three groups)
    assert window // group == 3, "the logits root names 3 row groups' sign words"
    lane_rows = requests * lane_n
    req_lanes = 1 << (requests - 1).bit_length()
    dev = x.device
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    page = 64
    g_chunks = 8
    g_chunk_k = hidden // g_chunks
    x_chunked = x.view(rows, g_chunks, g_chunk_k)
    kg_w = wgate.view(gate_rows, g_chunks, g_chunk_k)
    g_parts = torch.empty(
        (g_chunks, lane_rows, gate_rows), dtype=torch.float32, device=dev
    )
    b_chunks = 4
    b_chunk_k = q_lora_n // b_chunks
    q_lora_chunked = q_lora.view(rows, b_chunks, b_chunk_k)
    qb_w = wq_b.view(heads * head_dim, b_chunks, b_chunk_k)
    q_parts = torch.empty(
        (b_chunks, rows, heads * head_dim), dtype=torch.float32, device=dev
    )
    q_parts_heads = q_parts.view(b_chunks, rows, heads, head_dim)
    q8 = torch.empty(
        (lane_rows, heads, head_dim), dtype=torch.float8_e4m3fn, device=dev
    )
    q8_rows = q8.view(lane_rows * heads, head_dim)
    # a row's FP8 scales, one per 8 consecutive heads (the head weights' magnitudes
    # are in its queries), and its head weights' signs (bit h of an int32 word: w_h
    # < 0; a query task writes its part of the word: its bytes of signs8 [lanes, 4])
    scale_heads = 8
    row_scale = torch.empty(
        (lane_rows, heads // scale_heads), dtype=torch.float32, device=dev
    )
    signs8 = torch.empty((lane_rows, 4), dtype=torch.int8, device=dev)
    signs = signs8.view(torch.int32).view(lane_rows)
    # The query tasks, (token, task_heads heads): the fewest heads (whole scale
    # groups) whose tasks fit one wave of a B200's 148 workers (at 6-row windows: 8
    # heads up to 6 requests, 16 up to 12, then 32).
    # (``hadamard``: at least 16 heads, its MMAs' rows)
    min_heads = 2 * scale_heads if hadamard else scale_heads
    task_heads = (
        min_heads
        if rows * (heads // min_heads) <= 148
        else 2 * min_heads
        if rows * (heads // (2 * min_heads)) <= 148
        else heads
    )
    task_groups = task_heads // scale_heads
    q_tasks = heads // task_heads
    sign_dt = (
        torch.int8
        if task_heads == 8
        else torch.int16
        if task_heads == 16
        else torch.int32
    )
    signs_t = signs8.view(sign_dt)
    logits = torch.empty((rows, pages_w * page), dtype=torch.float32, device=dev)
    # Logits tasks: each takes the pages s, s + logit_tasks, ... of the rows'
    # keys (the page table may be far wider, e.g. a CUDA graph's max context).
    # 148: at most one per worker of a B200 (148 SMs; a GB300 runs 152 workers,
    # 4 of them without one). Measured against 128 tasks (an earlier variant,
    # with other changes), not against 152.
    logit_tasks = min(pages_w, 148)

    # wq_b (and weights_proj) toward L2 before the grid wait (pre-wait loops:
    # they stream under the front's tail, as sgl-nvidia-mega's IndexerQProj
    # stages wq_b ahead of its grid wait); the q and gate tasks then read their
    # slabs from L2.
    for pw_qb_n, pw_qb_c in hl.tile([heads * head_dim, b_chunks], block_size=[128, 1]):
        hl.prefetch(qb_w, [pw_qb_n, pw_qb_c.begin, slice(None)])
    for pw_kg_n, pw_kg_c in hl.tile([gate_rows, g_chunks], block_size=[16, 1]):
        hl.prefetch(kg_w, [pw_kg_n, pw_kg_c.begin, slice(None)])
    hl.pdl_wait()
    hl.prefetch_code()

    # gate: FP32 partials of the K chunks.
    for kg_n, kg_c, kg_t in hl.tile(
        [gate_rows, g_chunks, rows], block_size=[16, 1, None]
    ):
        kg_acc = hl.zeros([kg_n, kg_t], dtype=torch.float32)
        for kg_k in hl.tile(g_chunk_k):
            kg_acc = hl.dot(
                kg_w[kg_n, kg_c.begin, kg_k],
                x_chunked[kg_t, kg_c.begin, kg_k].T,
                acc=kg_acc,
            )
        kg_l = kg_t.index + (lane_n - window) * (kg_t.index // window)
        hl.store(
            g_parts,
            [kg_c.begin, kg_l[:, None], kg_n.index[None, :]],
            kg_acc.T,
            extra_mask=(kg_t.index < rows)[:, None],
        )

    # q: FP32 partials of the K chunks.
    for qb_n, qb_c, qb_t in hl.tile(
        [heads * head_dim, b_chunks, rows], block_size=[128, 1, None]
    ):
        qb_acc = hl.zeros([qb_n, qb_t], dtype=torch.float32)
        for qb_k in hl.tile(b_chunk_k):
            qb_acc = hl.dot(
                qb_w[qb_n, qb_c.begin, qb_k],
                q_lora_chunked[qb_t, qb_c.begin, qb_k].T,
                acc=qb_acc,
            )
        q_parts[qb_c.begin, qb_t, qb_n] = qb_acc.T

    # The queries per (token, task_heads heads): RoPE, the head weights (the gate's K
    # chunks in order, BF16, * softmax_scale * heads^-0.5) folded in by magnitude,
    # FP8 at one scale per 8 heads (w_h relu(q_h . k) = sign(w_h) relu((|w_h| q_h) .
    # k)), the weights' signs.
    for qp_t, qp_g in hl.tile([rows, q_tasks], block_size=[1, 1]):
        qp_token = qp_t.begin
        qp_lane = qp_token + (lane_n - window) * (qp_token // window)
        qp_pos = positions[qp_token]
        qp_cos = cos_sin[qp_pos, :32]
        qp_sin = cos_sin[qp_pos, 32:]
        qp_h = qp_g.begin * task_heads + hl.arange(task_heads)
        qp_w = torch.sum(g_parts[:, qp_lane, qp_h], dim=0)
        qp_w = qp_w.to(torch.bfloat16).to(torch.float32) * weight_scale
        qp_lo = torch.sum(q_parts_heads[:, qp_token, qp_h, :64], dim=0)
        qp_hi = torch.sum(q_parts_heads[:, qp_token, qp_h, 64:], dim=0)
        qp_lo = rope_interleaved(
            qp_lo.to(torch.bfloat16).to(torch.float32),
            qp_cos[None, :],
            qp_sin[None, :],
            sin_first=True,
        )
        qp_hi = qp_hi.to(torch.bfloat16).to(torch.float32)
        if hadamard:
            # rotate_activation on the BF16 RoPE output: BF16 out
            qp_lo, qp_hi = hadamard_rows(
                qp_lo.to(torch.bfloat16).to(torch.float32), qp_hi
            )
            qp_lo = qp_lo.to(torch.bfloat16).to(torch.float32)
            qp_hi = qp_hi.to(torch.bfloat16).to(torch.float32)
        qp_lo = qp_lo * torch.abs(qp_w)[:, None]
        qp_hi = qp_hi * torch.abs(qp_w)[:, None]
        qp_hmax = torch.maximum(
            torch.amax(torch.abs(qp_lo), dim=1), torch.amax(torch.abs(qp_hi), dim=1)
        )
        qp_gmax = torch.amax(qp_hmax.reshape(task_groups, scale_heads), dim=1)
        qp_scale = torch.clamp(qp_gmax, min=1e-4) / 448.0
        qp_inv = (
            (1.0 / qp_scale)[:, None]
            .expand(task_groups, scale_heads)
            .reshape(task_heads)
        )
        q8[qp_lane, qp_h, :64] = torch.clamp(qp_lo * qp_inv[:, None], -448.0, 448.0).to(
            torch.float8_e4m3fn
        )
        q8[qp_lane, qp_h, 64:] = torch.clamp(qp_hi * qp_inv[:, None], -448.0, 448.0).to(
            torch.float8_e4m3fn
        )
        row_scale[qp_lane, qp_g.begin * task_groups + hl.arange(task_groups)] = qp_scale
        qp_bit = torch.where(qp_w < 0, 1, 0).to(torch.int64) << hl.arange(
            task_heads
        ).to(torch.int64)
        signs_t[qp_lane, qp_g.begin] = torch.sum(qp_bit).to(sign_dt)

    hl.pdl_launch_dependents()
    # logits (``_paged_logits``' pair form): the requests' page pairs in contiguous
    # runs over the tasks, each pair's keys stacked in one ring slot (one M = 128
    # MMA a row group: 3 x N = 64 at a 6-row window), the heads' signs and the
    # row's scale applied in DeepGEMM's epilogue as sums
    for lg_w in hl.tile(logit_tasks, block_size=1):
        lg_run = paged_run(
            lg_w,
            logit_tasks,
            requests,
            window,
            lengths,
            req_lanes=req_lanes,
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
                    lg_sg1,
                    lg_sg2,
                    lg_sg3,
                ) = paged_pair_request(
                    lg_bt.begin,
                    lg_units,
                    lg_u0,
                    page_table,
                    q8_rows,
                    lengths,
                    cache_scales,
                    signs,
                    row_scale,
                    window=window,
                    group=group,
                    lanes=lane_n,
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
                        lg_sg1,
                        lg_sg2,
                        lg_sg3,
                    ) = paged_pair_step(
                        lg_i.begin,
                        lg_req,
                        page_table,
                        cache_keys,
                        cache_scales,
                        logits,
                        signs,
                        lg_ph1,
                        lg_ph2,
                        lg_ph3,
                        lg_ph4,
                        lg_sg1,
                        lg_sg2,
                        lg_sg3,
                        group=group,
                        page=page,
                    )
    return logits, q8, row_scale, signs


def compile_kernel(args: tuple):
    """``glm5_3_indexer_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(glm5_3_indexer_tp4, mk_config, args)


# The served verify window (EAGLE 5/1/6; the MTP draft extend's is 6 too) and the
# served request counts the checks and timings cover.
WINDOW = 6
REQUESTS = tuple(int(b) for b in os.environ.get("REQUESTS", "1,4,8").split(","))


def front_side(inp: dict, w: dict) -> None:
    """The attention front's part of the indexer (reference arithmetic): the
    window's FP8 keys and scales into ``inp``'s cache at its slots."""
    k8, k_scale, _ = _setup.indexer_key_reference(
        inp["x"], inp["positions"], inp["cos_sin"], w
    )
    keys, scales = _setup.cache_views(inp["cache"])
    slot = inp["cache_slot"]
    keys[slot // 64, slot % 64] = k8
    scales[slot // 64, 32 * 64 + slot % 64] = k_scale


def gate_weight(w: dict) -> torch.Tensor:
    """weights_proj (BF16 [32, hidden]) of ``indexer_weights``' [wk |
    weights_proj | zero rows]."""
    return w["wkw"][128:160].contiguous()


def batch(inps: list[dict], width: int = 0) -> dict:
    """Requests' inputs (``_setup.indexer_inputs``, each after ``front_side``) as
    one step's: their rows stacked, their caches concatenated into one pool (each
    request's pages offset by the pool pages before it) and the page table
    [B, max(width, pages)] (page 0 past a request's pages, as a graph's stale
    rows)."""
    pages = max(width, *(i["page_table"].numel() for i in inps))
    offsets = [0]
    for i in inps[:-1]:
        offsets.append(offsets[-1] + i["cache"].size(0))
    table = torch.zeros(len(inps), pages, dtype=torch.int32, device=inps[0]["x"].device)
    for b, (i, off) in enumerate(zip(inps, offsets, strict=True)):
        table[b, : i["page_table"].numel()] = i["page_table"] + off
    cos_sin = max((i["cos_sin"] for i in inps), key=lambda c: c.size(0))
    return {
        "x": torch.cat([i["x"] for i in inps]),
        "q_lora": torch.cat([i["q_lora"] for i in inps]),
        "positions": torch.cat([i["positions"] for i in inps]),
        "lengths": torch.cat([i["lengths"] for i in inps]),
        "cache": torch.cat([i["cache"] for i in inps]),
        "page_table": table,
        "cos_sin": cos_sin,
    }


def _args(step: dict, w: dict):
    keys, scales = _setup.cache_views(step["cache"])
    return (
        step["x"],
        step["q_lora"],
        gate_weight(w),
        w["wq_b"],
        step["cos_sin"],
        step["positions"],
        keys,
        scales,
        step["page_table"],
        step["lengths"],
        _setup.INDEXER_WEIGHT_SCALE,
    )


# A served CUDA graph's page-table width (SGLang's DSA real_page_table: the max
# context's 64-key pages).
WIDE_PAGES = 3170


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def _step(
    requests: int,
    contexts: list[int],
    w: dict,
    width: int,
    seed: int,
    base: bool = False,
):
    """A step of ``requests`` windows after ``contexts`` keys each (their keys
    stored as the front leaves them) and each request's reference (the folded
    head weights'; with ``base``, also DeepGEMM's per-head FP8 one)."""
    inps, refs, bases = [], [], []
    for b in range(requests):
        inp = _setup.indexer_inputs(WINDOW, contexts[b], seed=seed + 31 * b)
        refs.append(_setup.indexer_reference(inp, w, folded=True, scale_heads=8))
        if base:
            bases.append(_setup.indexer_reference(inp, w))
        front_side(inp, w)
        inps.append(inp)
    if base:
        return batch(inps, width), refs, bases
    return batch(inps, width), refs


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Against ``_setup.indexer_reference`` per request at the served window, for
    1, 4 and 8 requests of short contexts (one page short of the top-k), mixed
    ones and long ones (the page table a CUDA graph's width): the FP8 queries
    and head weights within 2e-2 relative RMS, each row's logits over its keys
    within 1e-2, and a second launch bitwise equal. The keys are the front's
    check."""
    rank = group.rank()
    w = _setup.indexer_weights(seed=5)
    ok = True
    for requests in REQUESTS:
        cases = (
            ("short", [1980] * requests, 0),
            ("mixed", [1980 + 3000 * (b % 3) for b in range(requests)], 0),
            ("long", [8000] * requests, WIDE_PAGES),
        )
        for name, contexts, width in cases:
            step, refs, bases = _step(
                requests, contexts, w, width, seed=11 + contexts[0], base=True
            )
            args = _args(step, w)
            out = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            # the kernel's queries, row scales and signs on each request's lanes
            lane_n = 1 << (WINDOW - 1).bit_length()
            lane = torch.tensor(
                [b * lane_n + t for b in range(requests) for t in range(WINDOW)],
                device=out[1].device,
            )
            ref = {
                k: torch.cat([r[k] for r in refs])
                for k in ("q8", "row_scale", "signs", "weights")
            }
            rows = []
            ok &= report(
                rows, "queries (FP8)", out[1][lane].float(), ref["q8"].float(), 2e-2
            )
            ok &= report(rows, "row scales", out[2][lane], ref["row_scale"], 2e-2)
            # (a near-zero weight's sign may flip with its BF16 rounding)
            flips = int((out[3][lane] ^ ref["signs"]).ne(0).sum())
            rows.append(f"  {'sign words differing':<22} {flips} of {len(lane)}")
            # Each row's logits over its own keys (the reference covers the
            # request's pages only).
            valid = [int(n) for n in step["lengths"]]
            got = torch.cat([out[0][i, :n] for i, n in enumerate(valid)])
            exp = torch.cat(
                [
                    refs[i // WINDOW]["logits"][i % WINDOW, :n]
                    for i, n in enumerate(valid)
                ]
            )
            base = torch.cat(
                [
                    bases[i // WINDOW]["logits"][i % WINDOW, :n]
                    for i, n in enumerate(valid)
                ]
            )
            report(rows, "logits vs per-head FP8", got, base, 1.0)
            ok &= report(rows, "logits", got, exp, 1e-2)
            again = compile_kernel(args)(*args)
            same = all(
                torch.equal(_bits(a[lane]), _bits(b[lane]))
                for a, b in zip(out[1:4], again[1:4], strict=True)
            ) and all(
                torch.equal(again[0][i, :n], out[0][i, :n]) for i, n in enumerate(valid)
            )
            rows.append(
                f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(
                    f"rank{rank} B={requests} x {WINDOW} rows, {name} contexts "
                    f"{contexts[:4]}..., page table {tuple(step['page_table'].shape)}\n"
                    + "\n".join(rows)
                )
    verdict(ok, group, "glm5_3_indexer_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window per request count: ``LAYERS``
    weight and cache copies (default 8) back to back, ``REPS`` times (default 4)
    in one CUDA graph; ``CONTEXT`` keys a request (8192), the page table a served
    graph's width."""
    rank = group.rank()
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    context = int(os.environ.get("CONTEXT", "8192"))
    results = {}
    for requests in REQUESTS:
        args = []
        for i in range(layers):
            w = _setup.indexer_weights(seed=100 + i)
            step, _ = _step(requests, [context] * requests, w, WIDE_PAGES, seed=i)
            args.append(_args(step, w))

        def step_fn(args=args) -> None:
            for a in args:
                compile_kernel(a)(*a)

        median, minimum = graph_time(step_fn, layers, reps)
        if verbose:
            say(
                f"rank{rank} B={requests} x {WINDOW} rows context={context} us/launch "
                f"med {median:.2f} min {minimum:.2f}"
            )
        results[requests] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check on every rank, then the cold-weight timing (``check_only``:
    the check alone)."""
    return run_main(
        "glm5_3_indexer_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
