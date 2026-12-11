# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Mistral-Large-4 attention output side for a TP4 speculative-verify window (one
request, T <= 8 tokens), from the FP8 MLA queries and the indexer's top-k to the
MoE's input, as one persistent Gluon megakernel (``glm5_3_attn_out_tp4``'s
structure).

Per rank: 16 heads. The roots:

- splits: per (token, split of 64 top-k picks; 128 past 4 rows), the sparse MLA
  over the picked slots of the raw FP8 MLA cache (the layer's, or its KV provider's)
  with swapped operands (slots as the MMA rows, heads as its columns): QK over the
  576 dims (a NoPE layer's rope dims are zero in the query and the cache), the
  softmax (log2 domain, the layer's scale), P (E4M3, times 256; 448 for 128 picks)
  V over the 512 latent dims; BF16 partials and the log2-sum-exp2 per head (FP32).
- value up-projection with the splits' merge: per (head, up to 2 tokens: W_UV's and
  o_proj's tasks then fit one wave side by side), W_UV (128 value rows) over the
  512 latent dims of the tokens' split partials (one MMA), each token's combined
  by their normalized log2-sum-exp2 weights, BF16; and the
  values as o_proj's MXFP8 operands: hi = E4M3 over each 32-group's E8M0 scale, lo
  = E4M3 of the remainder over its own (hi + lo: each value to ~2^-8 of its
  group's largest, about BF16's rounding of it).
- o_proj: block FP8 [6144, 2048] (its block scales as MXFP8 bytes) against the
  values (SGLang's small-M W8A16 kernel keeps the activation BF16): per 128-row
  tile and K chunk of 8 heads, one block-scaled MMA a K step over the hi and lo
  operands as 32 columns, the halves summed (FP32 partials).
- publish: per (token, 512 columns), the chunks' partials summed in order, BF16
  (the GEMM output), into this rank's symmetric partial.
- the all-reduce (rank order, FP32) + residual and the post-attention RMSNorm.
- with ``route`` (a MoE follows; ``ml4_moe_tp4`` then starts prerouted), the next
  MoE's head: its router folded through o_proj as ``glm5_3_attn_out_tp4`` does
  (``router_fold_weights``: with W' = W_router diag(gamma), Q_r = W' W_o^(r), the
  rank's term Q_r v + W'[:, slice r] residual[slice r], FP32 weights as BF16 hi +
  lo; per (64 experts, 128 K) task, summed in K order into this rank's symmetric
  term; the ranks' terms summed in rank order as they land, before the all-reduce
  ends); per token after the norm, the sum times its rstd and the softmax top-4;
  and in every norm task its columns' NVFP4 (E4M3 scales per 16 at the input
  global scale, E2M1 pairs) and FP8 (UE8M0 per 128) inputs.

The splits are merged and the partials summed in a fixed order (no float atomics):
the outputs are run-to-run deterministic.

``correctness_check()`` compares every rank with the torch reference (``_setup``);
``main()`` runs it, then times the kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_attn_out_tp4.py [--check]
"""

from __future__ import annotations

import functools
import math
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import fp8_ue8m0_groups
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import nvfp4_pairs
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import route_softmax
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The weight streams ride the TMA ring: W_UV and o_proj (with its scale bytes),
# with their activation operands; the split tasks' cache rows are TMA gathers,
# which their dots read in place; every other memory op is a pointer access.
RING_LOADS = (
    "w_uv",
    "att_ws",
    "op_view",
    "o_mx",
    "vq8_steps",
    "vqs_steps",
    "router_chunks",
    "attn_v",
    "residual_rows",
)
GATHER_LOADS = ("kv_cache",)
CONFIG = {
    # the router fold's residual term (rows, K), W_UV's K, the fold's attention
    # term (rows, K)
    "block_sizes": [16, 64, 64, 16, 64],
    "num_warps": 8,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 3,
    "cross_loop_inband_protocol": ["lamport"],
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization derived from
    ``bound``; the split tasks' cp.async pipe takes one slot (one wave of them:
    no next task to prefetch), which leaves shared memory for the gathered latent
    rows."""
    default = bound.config_spec.default_config().config
    stages = [0] * len(default["range_num_stages"])
    stages[0] = 2
    config = dict(CONFIG)
    # Lamport for every in-band transport of the binding (the all-reduce, and with
    # ``route`` the ranks' router terms).
    config["cross_loop_inband_protocol"] = ["lamport"] * len(
        default["cross_loop_inband_protocol"]
    )
    if len(default["block_sizes"]) < len(CONFIG["block_sizes"]):
        # ``route=False``: the router fold's roots are empty, their K loops gone
        config["block_sizes"] = [
            b for i, b in enumerate(CONFIG["block_sizes"]) if i not in (1, 4)
        ]
    return helion.Config(
        **config,
        **ring_config_fields(bound, RING_LOADS, gathers=GATHER_LOADS),
        range_num_stages=stages,
    )


def fp8_e8m0_rows(v):
    """E4M3 of [G, 32] FP32 rows over each row's E8M0 scale (2^ceil(log2(max(amax,
    2^-126) / 448)), so a zero row stays zero): the values and the FP32 scales."""
    amax = torch.clamp(torch.amax(torch.abs(v), dim=-1), min=1.1754943508222875e-38)
    raw = amax * (1.0 / 448.0)
    exponent = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = torch.maximum(exponent, hl.full([1], 1, dtype=torch.int32))
    scale = (exponent << 23).view(torch.float32)
    q = torch.clamp(v / scale[:, None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def e8m0_bytes(scale):
    """FP32 powers of two -> their E8M0 bytes."""
    return ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def ml4_attn_out_tp4(
    q,  # [T, 16, 576] e4m3: the absorbed queries (latent 512 | rope 64)
    kv_cache,  # [slots, 576] e4m3: the layer's (or its KV provider's) raw MLA cache
    topk,  # [T, 2048] int32: each row's picked slots (-1: none)
    w_uv,  # [16, 128, 512] bf16: W_UV per head (K contiguous)
    o_proj,  # [6144, 2048] e4m3
    o_mx,  # [48, 8, 8, 128] uint8: its E8M0 scale bytes per (row, 32 columns), K steps of 256
    # o_proj's MXFP8 value operands (``scratch``: zero once; rows past the window
    # stay zero, nothing writes them)
    vq8,  # [32, 2048] e4m3: hi rows 0-15, lo rows 16-31
    vqs_steps,  # [8, 8, 32] uint8: their E8M0 bytes, a K step's [32 rows, 8 groups]
    scale_log2: float,  # the layer's softmax scale * log2(e)
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16: post_attention_layernorm
    symmetric_partial,  # [T, 6144] bf16 symmetric memory
    # the next MoE's head (``route``; else unused): its router folded through
    # o_proj (``router_fold_weights``), this rank's router term, its input global
    # scale and the ml4_moe_tp4 scratch its prerouted launch reads
    router_hilo,  # [256, 2048 + 1536] bf16: [Q_r | W'_slice r] hi / lo per 64 experts
    symmetric_router,  # [T, 128] fp32 symmetric memory: this rank's router term
    moe_scales,  # [2] fp32: routed input global scale, routed activation global scale
    topk_ids,  # [8, 4] int32 out
    topk_weights,  # [8, 4] fp32 out
    token_experts,  # [8, 4] int32 out: the picks as a bitmap of the 128 experts
    input_q,  # [T, 3072] uint8 out: the routed experts' NVFP4 input
    input_scale,  # [T, 384] e4m3 out
    xq8,  # [16, 6144] e4m3 out: the shared expert's FP8 input (rows past T stay 0)
    xs8,  # [24, 8, 16] uint8 out: its E8M0 bytes (ml4_moe_tp4's layout)
    rank: int,  # this rank's index in the group: its residual slice r
    group_name: hl.ProcessGroupName,
    route: hl.constexpr = False,
):
    hl.specialize(q.size())
    hl.specialize(q.stride())
    hl.specialize(kv_cache.stride())
    hl.specialize(topk.size())
    hl.specialize(topk.stride())
    hl.specialize(w_uv.size())
    hl.specialize(w_uv.stride())
    hl.specialize(o_proj.size())
    hl.specialize(o_proj.stride())
    hl.specialize(o_mx.size())
    hl.specialize(o_mx.stride())
    hl.specialize(vq8.size())
    hl.specialize(vq8.stride())
    hl.specialize(vqs_steps.size())
    hl.specialize(vqs_steps.stride())
    hl.specialize(residual.size())
    hl.specialize(residual.stride())
    hl.specialize(norm_weight.size())
    hl.specialize(norm_weight.stride())
    hl.specialize(symmetric_partial.size())
    hl.specialize(symmetric_partial.stride())
    hl.specialize(router_hilo.size())
    hl.specialize(router_hilo.stride())
    hl.specialize(symmetric_router.size())
    hl.specialize(symmetric_router.stride())
    hl.specialize(moe_scales.size())
    hl.specialize(moe_scales.stride())
    hl.specialize(topk_ids.size())
    hl.specialize(topk_ids.stride())
    hl.specialize(topk_weights.size())
    hl.specialize(topk_weights.stride())
    hl.specialize(token_experts.size())
    hl.specialize(token_experts.stride())
    hl.specialize(input_q.size())
    hl.specialize(input_q.stride())
    hl.specialize(input_scale.size())
    hl.specialize(input_scale.stride())
    hl.specialize(xq8.size())
    hl.specialize(xq8.stride())
    hl.specialize(xs8.size())
    hl.specialize(xs8.stride())

    rows, heads, qk_dim = q.shape
    top_k = topk.size(1)
    v_head, kv_lora = w_uv.shape[1:]
    hidden, q_width = o_proj.shape
    rope_dim = qk_dim - kv_lora
    assert rows <= 16 and heads in (8, 16) and qk_dim == 576 and kv_lora == 512
    assert q_width == heads * v_head and v_head == 128
    dev = residual.device
    # Splits of 64 picks (32 a token) up to 4 tokens; past 4 (more requests'
    # windows), 128 picks (16 a token); one token: 32 picks. (Arithmetic on the
    # specialized row count.)
    longer = (rows + 11) // 16
    split_n = 64 * (1 + longer) // (1 + 2 // (rows + 1))
    splits = top_k // split_n
    p_scale = 256.0 + 192.0 * longer
    assert splits * split_n == top_k
    padded_rows = 1 << (rows - 1).bit_length()
    # the splits' BF16 partials per head, rows token * splits + split (a W_UV
    # task's tokens are one box of them)
    att_ws = torch.empty(
        (heads, padded_rows * splits, kv_lora), dtype=torch.bfloat16, device=dev
    )
    lse_ws = torch.empty((padded_rows, splits, heads), dtype=torch.float32, device=dev)
    # W_UV tasks of 64 split columns (2 tokens of 32 splits, 4 of 16; one
    # head's 128 columns: at 4 rows W_UV's and o_proj's tasks fit one wave of
    # workers side by side)
    uv_tokens = max(1, min(padded_rows, 64 // splits))
    attn_v = torch.empty((rows, heads, v_head), dtype=torch.bfloat16, device=dev)
    # o_proj: FP8 K steps of 256 (8 E8M0 bytes a row), two chunks of 8 heads.
    op_steps = q_width // 256
    op_chunk_steps = op_steps // 2
    op_view = o_proj.view(hidden, op_steps, 256)
    # the values' hi / lo MXFP8 operand by K step
    vq8_steps = vq8.view(32, op_steps, 256)
    vqs_rows = vqs_steps.view(op_steps * 32, 8)
    # the two K chunks' partials, rows of chunk 0 then of chunk 1
    op_partials = torch.empty((2 * rows, hidden), dtype=torch.float32, device=dev)
    op_part0 = op_partials[:rows]
    op_part1 = op_partials[rows:]

    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    residual_output = torch.empty_like(output)
    communication_n = 512
    norm_tasks = hidden // communication_n
    norm_partial = torch.empty((rows, norm_tasks), dtype=torch.float32, device=dev)
    norm_input = torch.empty((rows, hidden), dtype=torch.float32, device=dev)

    # the next MoE's head: the router fold's K in chunks of 128, a head's values
    # each (Q_r), then this rank's residual slice (W'_slice r); its NVFP4 / FP8
    # inputs (ml4_moe_tp4's quant roots' math and layouts)
    experts = router_hilo.size(0) // 2
    residual_chunks = router_hilo.size(1) // v_head - heads
    k_chunks = heads + residual_chunks
    router_chunks = router_hilo.view(2 * experts, k_chunks, v_head)
    # (the whole residual by chunk: a slice view's row stride would give its ring
    # loads a buffer of their own)
    residual_rows = residual.view(rows, hidden // v_head, v_head)
    router_parts = torch.empty(
        (k_chunks, rows, experts), dtype=torch.float32, device=dev
    )
    remote_routers = torch.ops.symm_mem.get_remote_tensors(symmetric_router, group_name)
    # each token's sum of the ranks' router terms (in rank order), before the rstd
    router_sum = torch.empty((rows, experts), dtype=torch.float32, device=dev)
    quant_groups = communication_n // 16
    xs8_flat = xs8.view(xs8.numel())
    mx_rows = xq8.size(0)

    hl.pdl_wait()
    hl.prefetch_code()

    # The router fold's residual term per (64 experts' hi + lo rows, K chunk of
    # this rank's slice): first in root order, beside the splits' wave (no wait).
    for rr_e, rr_c, rr_t in hl.tile(
        [2 * experts, residual_chunks, rows], block_size=[128, 1, None]
    ):
        if route:
            rr_acc = hl.zeros([rr_e, rr_t], dtype=torch.float32)
            for rr_k in hl.tile(v_head):
                rr_acc = hl.dot(
                    router_chunks[rr_e, heads + rr_c.begin, rr_k],
                    residual_rows[rr_t, rank * residual_chunks + rr_c.begin, rr_k].T,
                    acc=rr_acc,
                )
            rr_sum = torch.sum(rr_acc.reshape(2, 64, rr_acc.size(1)), dim=0)
            router_parts[heads + rr_c.begin, rr_t, rr_e.begin // 2 + hl.arange(64)] = (
                rr_sum.T
            )

    # Sparse MLA splits: one block of picks of one token's top-k (no online
    # rescaling), swapped operands: S^T = K q^T over the latent and the rope dims,
    # O^T = V^T P^T.
    for sp_t, sp_s in hl.tile([rows, splits], block_size=[1, 1]):
        sp_token = sp_t.begin
        sp_q_lat = q[sp_token, :, :kv_lora]
        sp_q_rope = q[sp_token, :, kv_lora:]
        slot = topk[sp_token, sp_s.begin * split_n + hl.arange(split_n)]
        valid = slot >= 0
        # An unused pick (-1) reads the row at its top-k position (its P is 0).
        safe = torch.where(valid, slot, sp_s.begin * split_n + hl.arange(split_n))
        key_lat = hl.load(kv_cache, [safe[:, None], hl.arange(kv_lora)[None, :]])
        key_rope = hl.load(
            kv_cache, [safe[:, None], (kv_lora + hl.arange(rope_dim))[None, :]]
        )
        scores = hl.dot(key_lat, sp_q_lat.T, out_dtype=torch.float32)
        scores = hl.dot(key_rope, sp_q_rope.T, acc=scores, out_dtype=torch.float32)
        scores = torch.where(valid[:, None], scores * scale_log2, float("-inf"))
        sp_max = torch.amax(scores, dim=0)
        safe_max = torch.where(sp_max == float("-inf"), 0.0, sp_max)
        prob = torch.exp2(scores - safe_max[None, :])
        sp_sum = torch.sum(prob, dim=0)
        acc = hl.dot(
            key_lat.T, (prob * p_scale).to(torch.float8_e4m3fn), out_dtype=torch.float32
        )
        seen = sp_sum > 0.0
        safe_sum = torch.where(seen, sp_sum, 1.0)
        att_ws[:, sp_token * splits + sp_s.begin, :] = (
            acc / (p_scale * safe_sum[None, :])
        ).T.to(torch.bfloat16)
        lse_ws[sp_token, sp_s.begin, :] = torch.where(
            seen, safe_max + torch.log2(safe_sum), float("-inf")
        )

    # Value up-projection per (head, up to 4 tokens) over the tokens' split
    # partials (one MMA: their splits as its columns), each token's splits merged
    # by their normalized log2-sum-exp2 weights (computed under the MMAs), BF16;
    # then the values as o_proj's two MXFP8 operands (hi = E4M3 of v over its
    # 32-group E8M0 scale, lo = E4M3 of the remainder v - hi over its own), so the
    # hi and lo block-scaled MMAs against the FP8 weight approach the W8A16
    # product (SGLang's small-M o_proj keeps the values BF16).
    for uv_h, uv_t in hl.tile([heads, rows], block_size=[1, uv_tokens]):
        uv_lse = lse_ws[uv_t, :, uv_h.begin]
        uv_best = torch.amax(uv_lse, dim=1)
        uv_best = torch.where(uv_best == float("-inf"), 0.0, uv_best)
        uv_w = torch.exp2(uv_lse - uv_best[:, None])
        uv_den = torch.sum(uv_w, dim=1)
        uv_w = uv_w / torch.where(uv_den > 0, uv_den, 1.0)[:, None]
        uv_acc = hl.zeros([v_head, uv_tokens * splits], dtype=torch.float32)
        for uv_k in hl.tile(kv_lora):
            uv_acc = hl.dot(
                w_uv[uv_h.begin, :, uv_k],
                att_ws[
                    uv_h.begin,
                    uv_t.begin * splits + hl.arange(uv_tokens * splits),
                    uv_k,
                ].T,
                acc=uv_acc,
            )
        uv_v = torch.sum(
            uv_acc.reshape(v_head, uv_tokens, splits) * uv_w[None, :, :], dim=2
        )
        uv_v = uv_v.T.to(torch.bfloat16)
        attn_v[uv_t, uv_h.begin, :] = uv_v
        uv_g = uv_v.to(torch.float32).reshape(uv_tokens * 4, 32)
        uv_hi, uv_hs = fp8_e8m0_rows(uv_g)
        uv_lo, uv_ls = fp8_e8m0_rows(uv_g - uv_hi.to(torch.float32) * uv_hs[:, None])
        uv_rows = uv_t.begin + hl.arange(uv_tokens)
        uv_live = (uv_rows < rows)[:, None]
        uv_cols = (uv_h.begin * v_head + hl.arange(v_head))[None, :]
        hl.store(
            vq8,
            [uv_rows[:, None], uv_cols],
            uv_hi.reshape(uv_tokens, v_head),
            extra_mask=uv_live,
        )
        hl.store(
            vq8,
            [16 + uv_rows[:, None], uv_cols],
            uv_lo.reshape(uv_tokens, v_head),
            extra_mask=uv_live,
        )
        # (a head's 128 columns: 4 of its K step's 8 groups)
        uv_srow = (uv_h.begin // 2 * 32 + uv_rows)[:, None]
        uv_g4 = (uv_h.begin % 2 * 4 + hl.arange(4))[None, :]
        hl.store(
            vqs_rows,
            [uv_srow, uv_g4],
            e8m0_bytes(uv_hs).reshape(uv_tokens, 4),
            extra_mask=uv_live,
        )
        hl.store(
            vqs_rows,
            [16 + uv_srow, uv_g4],
            e8m0_bytes(uv_ls).reshape(uv_tokens, 4),
            extra_mask=uv_live,
        )

    # o_proj per (128-row tile, K chunk of 8 heads): one block-scaled MMA a K step
    # over the values' 32 columns (hi rows 0-15, lo 16-31; rows past the window
    # zero), the hi and lo halves summed -> FP32 partials
    for op_tile, op_c in hl.tile([hidden // 128, 2], block_size=[1, 1]):
        op_acc = hl.zeros([128, 32], dtype=torch.float32)
        for op_s in hl.tile(op_chunk_steps, block_size=1):
            op_step = op_c.begin * op_chunk_steps + op_s.begin
            op_acc = hl.dot_scaled(
                op_view[op_tile.begin * 128 + hl.arange(128), op_step, :],
                _scale_tile(o_mx[op_tile.begin, op_step, :, :], 2),
                "e4m3",
                vq8_steps[:, op_step, :].permute(1, 0),
                vqs_steps[op_step, :, :].reshape(32, 8),
                "e4m3",
                acc=op_acc,
                out_dtype=torch.float32,
            )
        op_y = torch.sum(op_acc.reshape(128, 2, 16), dim=1)
        hl.store(
            op_partials,
            [
                (op_c.begin * rows + hl.arange(16))[:, None],
                (op_tile.begin * 128 + hl.arange(128))[None, :],
            ],
            op_y.permute(1, 0),
            extra_mask=(hl.arange(16) < rows)[:, None],
        )
    # The router fold's attention term per (64 experts' hi + lo rows, head): Q_r
    # over the head's values (BF16, as o_proj's W8A16 reads them).
    for rq_e, rq_h, rq_t in hl.tile(
        [2 * experts, heads, rows], block_size=[128, 1, None]
    ):
        if route:
            rq_acc = hl.zeros([rq_e, rq_t], dtype=torch.float32)
            for rq_k in hl.tile(v_head):
                rq_acc = hl.dot(
                    router_chunks[rq_e, rq_h.begin, rq_k],
                    attn_v[rq_t, rq_h.begin, rq_k].T,
                    acc=rq_acc,
                )
            rq_sum = torch.sum(rq_acc.reshape(2, 64, rq_acc.size(1)), dim=0)
            router_parts[rq_h.begin, rq_t, rq_e.begin // 2 + hl.arange(64)] = rq_sum.T
    # This rank's router term per token: the chunks in K order, published.
    for rp_t in hl.tile(rows, block_size=1):
        if route:
            rp_token = rp_t.begin
            rp_sum = router_parts[0, rp_token, :]
            for rp_c in hl.static_range(1, k_chunks):
                rp_sum = rp_sum + router_parts[rp_c, rp_token, :]
            symmetric_router[rp_token, :] = rp_sum
    # the chunks' sum in order, BF16 (SGLang's o_proj output), published
    for pub_t, pub_n in hl.tile([rows, hidden], block_size=[1, communication_n]):
        symmetric_partial[pub_t, pub_n] = (
            op_part0[pub_t, pub_n] + op_part1[pub_t, pub_n]
        ).to(torch.bfloat16)
    # Each token's sum of the ranks' router terms (in rank order), a root of its
    # own: the terms land long before the all-reduce ends.
    for rs_t in hl.tile(rows, block_size=1):
        if route:
            rs_token = rs_t.begin
            rs_total = hl.zeros([experts], dtype=torch.float32)
            for remote_router in remote_routers:
                rs_total = rs_total + remote_router[rs_token, :]
            router_sum[rs_token, :] = rs_total

    hl.pdl_launch_dependents()
    # Each token's sum over ranks (in rank order), then the residual.
    for comm_tile_t, comm_tile_n in hl.tile(
        [rows, hidden], block_size=[1, communication_n]
    ):
        comm_token = comm_tile_t.begin
        comm_residual = residual[comm_token, comm_tile_n].to(torch.float32)
        comm_total = hl.zeros([comm_tile_n], dtype=torch.float32)
        for remote_partial in remote_partials:
            comm_total = comm_total + remote_partial[comm_token, comm_tile_n].to(
                torch.float32
            )
        comm_sum = comm_total + comm_residual
        residual_output[comm_token, comm_tile_n] = comm_sum.to(torch.bfloat16)
        comm_sum = comm_sum.to(torch.bfloat16).to(torch.float32)
        norm_partial[comm_token, comm_tile_n.id] = torch.sum(comm_sum * comm_sum)
        norm_input[comm_token, comm_tile_n] = comm_sum
    for norm_tile_t, norm_tile_n in hl.tile(
        [rows, hidden], block_size=[1, communication_n]
    ):
        norm_token = norm_tile_t.begin
        norm_weights = norm_weight[norm_tile_n].to(torch.float32)
        norm_scale = torch.rsqrt(
            torch.sum(norm_partial[norm_token, :]) / hidden + NORM_EPS
        )
        norm_out = (norm_input[norm_token, norm_tile_n] * norm_scale * norm_weights).to(
            torch.bfloat16
        )
        output[norm_token, norm_tile_n] = norm_out
        if route:
            # the next MoE's inputs: NVFP4 (E4M3 scales of each 16-group's maximum
            # at the global scale, E2M1 pairs low nibble first) and FP8 (a UE8M0
            # scale per 128, its byte for the MMA's 4 groups of 32)
            nq_x = norm_out.to(torch.float32)
            nq_lo, nq_hi = hl.split(nq_x.reshape(1, quant_groups, 8, 2))
            nq_amax = torch.maximum(
                torch.amax(torch.abs(nq_lo), dim=-1),
                torch.amax(torch.abs(nq_hi), dim=-1),
            )
            nq_q, nq_bs = nvfp4_pairs(nq_lo, nq_hi, nq_amax, hl.load(moe_scales, [0]))
            input_q[
                norm_token, norm_tile_n.begin // 2 + hl.arange(communication_n // 2)
            ] = nq_q.reshape(communication_n // 2)
            input_scale[
                norm_token, norm_tile_n.begin // 16 + hl.arange(quant_groups)
            ] = nq_bs.reshape(quant_groups)
            nq_q8, nq_e8 = fp8_ue8m0_groups(nq_x.reshape(1, 4, 128))
            xq8[norm_token, norm_tile_n] = nq_q8.reshape(communication_n)
            nq_bytes = (
                nq_e8.reshape(2, 2)[:, :, None] + hl.zeros([2, 2, 4], dtype=torch.uint8)
            ).reshape(2, 8)
            hl.store(
                xs8_flat,
                [
                    (norm_tile_n.begin // 256 + hl.arange(2))[:, None] * (mx_rows * 8)
                    + norm_token * 8
                    + hl.arange(8)[None, :]
                ],
                nq_bytes,
            )
    # The next MoE's routing per token, after the norm's root: the ranks' summed
    # router terms times the rstd (the router over the normed rows), then the
    # softmax top-4 (the window's padding lanes stay the scratch's: no pick).
    for rt_t in hl.tile(rows, block_size=1):
        if route:
            rt_token = rt_t.begin
            rt_scale = torch.rsqrt(
                torch.sum(norm_partial[rt_token, :]) / hidden + NORM_EPS
            )
            rt_id, rt_w, rt_u = route_softmax(
                router_sum[rt_token, :] * rt_scale,
                hl.arange(4) * 0 + rt_token < rows,
                experts,
                1.0,  # the routed scaling factor
            )
            topk_ids[rt_t, :] = rt_id[None, :]
            topk_weights[rt_t, :] = rt_w[None, :]
            token_experts[rt_t, :] = rt_u[None, :]
    return output, residual_output, attn_v


def compile_kernel(args: tuple):
    """``ml4_attn_out_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(ml4_attn_out_tp4, mk_config, args)


# The served windows: 4 rows a request (DSpark gamma 3 + 1), 1-4 requests.
TOKENS = tuple(int(t) for t in os.environ.get("TOKENS", "4,8,16").split(","))
SCALE_LOG2 = _setup.SOFTMAX_SCALE * math.log2(math.e)


@functools.cache
def scratch(device, heads: int = 16) -> dict[str, torch.Tensor]:
    """o_proj's value operands for every launch on ``device`` (zero once: rows past
    the window stay zero, nothing writes them)."""
    q_width = heads * 128
    return {
        "vq8": torch.zeros(32, q_width, dtype=torch.float8_e4m3fn, device=device),
        "vqs_steps": torch.zeros(
            q_width // 256, 8, 32, dtype=torch.uint8, device=device
        ),
    }


def router_fold_weights(
    router: torch.Tensor,
    norm_weight: torch.Tensor,
    o_proj: torch.Tensor,
    rank: int,
    world: int,
) -> torch.Tensor:
    """``router_hilo`` (``glm5_3_attn_out_tp4.router_fold_weights``): ``[Q_r |
    W'[:, slice r]]`` as FP32 split into BF16 hi + lo, with ``W' = router
    diag(norm_weight)`` (exact in FP64), ``Q_r = W' o_proj`` (``o_proj`` this
    rank's dequantized [hidden, heads * 128] shard; the FP64 product rounded to
    FP32) and slice r = columns [hidden / world * r, hidden / world * (r + 1));
    rows 128 b + [0, 64) the hi halves of experts 64 b + [0, 64), rows 128 b +
    [64, 128) their lo halves."""
    width = router.size(1) // world
    scaled = router.double() * norm_weight.double()[None, :]
    full = torch.cat(
        [scaled @ o_proj.double(), scaled[:, width * rank : width * (rank + 1)]], dim=1
    ).float()
    hi = full.to(torch.bfloat16)
    lo = (full - hi.float()).to(torch.bfloat16)
    blocks = router.size(0) // 64
    return torch.stack(
        [hi.view(blocks, 64, -1), lo.view(blocks, 64, -1)], dim=1
    ).reshape(2 * router.size(0), -1)


def router_buffers(rows: int, group_name: str, device) -> list[torch.Tensor]:
    """Two [rows, 128] FP32 symmetric router terms for consecutive launches to
    alternate between (``symmetric_partials``' rule)."""
    return [
        symmetric_buffer((rows, 128), torch.float32, group_name, device)
        for _ in range(2)
    ]


def moe_head(
    device, tokens: int, router_hilo=None, symmetric=None, global_scale: float = 1.0
) -> dict:
    """The next MoE's head arguments: its folded router (``router_fold_weights``; a
    placeholder without ``route``), this rank's symmetric router term, input global
    scales and ``ml4_moe_tp4``'s scratch."""
    from pretuned_kernels.megakernels.mistral_large4_tp4 import ml4_moe_tp4 as moe

    sc = moe.scratch(device, tokens, _setup.HIDDEN)
    if router_hilo is None:
        shape = _setup.AttnShape()
        width = (shape.heads + _setup.HIDDEN // 4 // shape.v_head) * shape.v_head
        router_hilo = torch.zeros(256, width, dtype=torch.bfloat16, device=device)
    return {
        "router_hilo": router_hilo,
        "symmetric": symmetric,
        "scales": torch.tensor([global_scale, 1.0], device=device),
        **{k: sc[k] for k in HEAD_SCRATCH},
    }


HEAD_SCRATCH = (
    "topk_ids",
    "topk_weights",
    "token_experts",
    "input_q",
    "input_scale",
    "xq8",
    "xs8",
)


def launch_args(
    c, w, residual, norm_weight, partial, head, rank, group_name, route=False
):
    return (
        c["q"],
        c["kv_cache"],
        c["topk"],
        w["w_uv"],
        w["o_proj"],
        w["o_mx"],
        *scratch(residual.device, w["w_uv"].size(0)).values(),
        SCALE_LOG2,
        residual,
        norm_weight,
        partial,
        head["router_hilo"],
        head["symmetric"],
        head["scales"],
        *(head[k] for k in HEAD_SCRATCH),
        rank,
        group_name,
        route,
    )


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.out_reference`` per served window, for a short
    context (every slot picked, the rest -1) and a long one (2048 random picks):
    the value rows, the residual output and the normed output within 2e-2
    relative RMS, a second launch bitwise equal; with the next MoE's head
    (``route``), its picks (as sets; the router fold reads the unrounded rows, so
    a swap at a near tie, within 1e-2 of the largest logit, passes) and weights
    (1e-2) against the router over the normed output, and its NVFP4 / FP8 inputs
    and scales within 2e-2 (bitwise but for rare one-code NVFP4 flips at rounding
    ties: Triton divides FP32 with div.full)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.AttnShape()
    w = _setup.out_weights(shape, seed=100 + rank, device=device)
    o_proj = _setup.fp8_block_dequant(w["o_proj"], w["o_scale"])
    ok = True
    for tokens in TOKENS:
        g = torch.Generator(device=device)
        g.manual_seed(7)
        residual = torch.randn(tokens, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        norm_weight = (
            1 + 0.1 * torch.randn(shape.hidden, generator=g, device=device)
        ).to(torch.bfloat16)
        router = (torch.randn(128, shape.hidden, generator=g, device=device) * 0.02).to(
            torch.bfloat16
        )
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)
        routers = router_buffers(tokens, group.group_name, device)
        hilo = router_fold_weights(router, norm_weight, o_proj, rank, group.size())
        for context, route in ((300, False), (5000, False), (5000, True)):
            head = moe_head(device, tokens, hilo if route else None, routers[0], 2.0)
            c = _setup.make_cache(tokens, context, shape, seed=11 + rank, device=device)
            launch = launch_args(
                c,
                w,
                residual,
                norm_weight,
                partials[0],
                head,
                rank,
                group.group_name,
                route,
            )
            out = compile_kernel(launch)(*launch)
            torch.cuda.synchronize()
            _, v, partial = _setup.out_reference(
                c["q"], c["kv_cache"], c["topk"], w, _setup.SOFTMAX_SCALE, shape
            )
            rows = []
            ok &= report(rows, "value rows", out[2], v, 2e-2)
            output, residual_output = all_reduce_norm(
                partial, residual, norm_weight, NORM_EPS
            )
            ok &= report(rows, "residual_out", out[1], residual_output, 2e-2)
            ok &= report(rows, "output", out[0], output, 2e-2)
            if route:
                x = out[0]
                logits = x.float() @ router.float().T
                ids, wts = _setup.route_softmax(logits)
                got = head["topk_ids"][:tokens].long()
                same = torch.equal(got.sort(-1).values, ids.sort(-1).values)
                # a swap passes at a near tie: the picks' logits within 1e-2 of
                # the largest of the 4th largest
                fourth = logits.topk(4, dim=-1).values[:, -1:]
                tie = 1e-2 * logits.abs().amax(-1, keepdim=True)
                near = bool((logits.gather(1, got) >= fourth - tie).all())
                verdict_ids = "equal" if same else "near-tie swap" if near else "DIFFER"
                rows.append(
                    f"  {'top-k ids':<22} {verdict_ids}"
                    + ("" if same or near else "  <-- FAIL")
                )
                ok &= same or near
                if same:
                    ok &= report(
                        rows,
                        "topk weights",
                        head["topk_weights"][:tokens].gather(1, got.argsort(-1)),
                        wts.gather(1, ids.argsort(-1)),
                        1e-2,
                    )
                q4, s4 = _setup.moe_input_nvfp4(x, 2.0)
                ok &= report(
                    rows, "input (NVFP4)", head["input_q"].float(), q4.float(), 2e-2
                )
                ok &= report(
                    rows, "input scales", head["input_scale"].float(), s4.float(), 2e-2
                )
                q8, s8 = _setup.fp8_group_quant(x)
                ok &= report(
                    rows, "input (FP8)", head["xq8"][:tokens].float(), q8.float(), 2e-2
                )
                e8 = head["xs8"].view(-1, 16, 8)[:, :tokens, ::4]  # [steps, T, 2]
                got_s = torch.exp2(
                    e8.permute(1, 0, 2).reshape(tokens, -1).float() - 127
                )
                ok &= report(rows, "input FP8 scales", got_s, s8, 2e-2)
            head["symmetric"] = routers[1]
            launch = launch_args(
                c,
                w,
                residual,
                norm_weight,
                partials[1],
                head,
                rank,
                group.group_name,
                route,
            )
            again = compile_kernel(launch)(*launch)
            deterministic = torch.equal(again[0], out[0])
            rows.append(
                f"  {'determinism':<22} "
                f"{'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            if verbose or not ok:
                say(
                    f"rank{rank} T={tokens} context={context} route={route}\n"
                    + "\n".join(rows)
                )
    verdict(ok, group, "ml4_attn_out_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window (context 8192): ``LAYERS``
    distinct weight copies (default 16) back to back, ``REPS`` times in one CUDA
    graph; without and with the next MoE's head (``ROUTE`` = 0,1)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "16"))
    reps = int(os.environ.get("REPS", "4"))
    shape = _setup.AttnShape()
    ws = [
        _setup.out_weights(shape, seed=1000 * i + rank, device=device)
        for i in range(layers)
    ]
    norm_weight = torch.ones(shape.hidden, device=device, dtype=torch.bfloat16)
    results = {}
    for tokens in TOKENS:
        context = int(os.environ.get("CONTEXT", "8192"))
        c = _setup.make_cache(tokens, context, shape, seed=11 + rank, device=device)
        g = torch.Generator(device=device).manual_seed(3)
        residual = torch.randn(tokens, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        router = (torch.randn(128, shape.hidden, generator=g, device=device) * 0.02).to(
            torch.bfloat16
        )
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)
        routers = router_buffers(tokens, group.group_name, device)
        for route in [r == "1" for r in os.environ.get("ROUTE", "0,1").split(",")]:
            # per layer its own folded router (cold, as the weights)
            heads = [
                moe_head(
                    device,
                    tokens,
                    router_fold_weights(
                        router,
                        norm_weight,
                        _setup.fp8_block_dequant(w["o_proj"], w["o_scale"]),
                        rank,
                        group.size(),
                    )
                    if route
                    else None,
                    routers[i % 2],
                )
                for i, w in enumerate(ws)
            ]

            def step(
                c=c, residual=residual, partials=partials, heads=heads, route=route
            ) -> None:
                for i, w in enumerate(ws):
                    launch = launch_args(
                        c,
                        w,
                        residual,
                        norm_weight,
                        partials[i % 2],
                        heads[i],
                        rank,
                        group.group_name,
                        route,
                    )
                    compile_kernel(launch)(*launch)

            median, minimum = graph_time(step, layers, reps)
            if verbose:
                say(
                    f"rank{rank} T={tokens} context={context} route={route} "
                    f"us/launch med {median:.2f} min {minimum:.2f}"
                )
            results[(tokens, route)] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check at the launched world size, then the cold-weight timing."""
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local_rank, group = initialize_group("ml4_attn_out_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_attn_out_tp4",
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
