# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Mistral-Large-4 MLA prologue for a TP4 speculative-verify step (1-16 requests'
windows of 4 rows, T <= 64 tokens), from the layer's input RMSNorm output to the FP8 queries, the
window's MLA cache rows and its index keys, as one persistent Gluon megakernel
(``glm5_3_attn_front_tp4``'s structure; no q-LoRA: q_proj projects the hidden
states directly).

Per rank: 16 heads of 128 query dims (nope 64 | pe 64; a NoPE layer's 128 are all
nope). The roots:

- quant: per (token, 1024 columns), the hidden states in FP8 with a UE8M0 scale
  per 128 (SGLang's per-token-group quant ahead of DeepGEMM), the E8M0 byte
  repeated for the block-scaled MMA's 4 groups of 32; rows past the window stay
  zero.
- q: q_proj's block-FP8 [2048, 6144] shard as MXFP8 block-scaled MMAs (per head
  and K chunk of 1024: FP32 partials).
- kv: the kv weight (BF16, replicated: kv_a's latent | k_pe rows on a layer that
  stores its own KV, then the indexer's wk rows on a layer with its own indexer),
  64-row tasks per K chunk of 1024 (FP32 partials).
- absorb: per (head, 128 latent rows), W_UK over the head's nope dims of q (the
  q partials summed in chunk order, BF16: DeepGEMM's output; times the BF16 SSMax
  factor log1p(pos) * s + b, BF16), BF16, then E4M3.
- q rope: per token, the pe dims of every head (the same BF16 SSMax-scaled q),
  interleaved RoPE (the layer's table: LeRoPE's), E4M3; zeros on a NoPE layer.
- kv cache (a layer that stores its own KV): per token, the latent (BF16) through
  the kv_a RMSNorm (BF16) and the RoPE'd k_pe (zeros on a NoPE layer), E4M3 into
  the window's MLA cache slot. Else one empty task (a KV consumer reads its
  provider's cache).
- key (a layer with its own indexer): per token, wk's output (BF16) through the
  key LayerNorm, RoPE of the leading 64 dims (the indexer's table: identity on a
  NoPE indexer), BF16, one FP8 scale (max(1e-4, absmax) / 448) into the index-K
  cache at the token's slot; and the head gates (weights_proj's BF16 output times
  the indexer's SSMax factor, BF16) for ``ml4_indexer_tp4``. Else one empty task.

The layer kind comes from the specialized sizes: ``w_uk``'s nope width (64: RoPE,
128: NoPE), ``kv_a_norm``'s (512: stores its KV, 1: a consumer) and
``k_norm_weight``'s (128: its own indexer, 1: none).

The split-K partials are summed in a fixed order (no float atomics): the outputs
are run-to-run deterministic.

``correctness_check()`` compares every rank with the torch reference (``_setup``)
for every layer kind; ``main()`` runs it, then times the kernel with cold
weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_attn_front_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import (
    rope_interleaved,
)
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import fp8_ue8m0_groups
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import mx_rows
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The weight streams ride the TMA ring with their activation operands (q_proj with
# its scale bytes and the FP8 input's); every other memory op is a pointer access.
RING_LOADS = ("q_view", "q_mx", "xq8_steps", "xs8", "kv_view", "x_chunked", "w_uk")
CONFIG = {
    "block_sizes": [],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 3,
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization derived from
    ``bound``; past 16 rows 2 ring slots (a slot's token operands grow with the
    rows: 3 overrun the shared memory)."""
    config = dict(CONFIG)
    if mx_rows(int(bound.fake_args[0].size(0))) > 16:
        config["num_stages"] = 2
    return helion.Config(**config, **ring_config_fields(bound, RING_LOADS))


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def ml4_attn_front_tp4(
    hidden_states,  # [T, 6144] bf16: the layer's input RMSNorm output
    q_w,  # [2048, 6144] e4m3: this rank's q_proj rows (per head nope | pe)
    q_mx,  # [16, 24, 8, 128] uint8: their E8M0 scale bytes per (row, 32 columns)
    kv_w,  # [kv_n, 6144] bf16: kv_a (512 | 64 k_pe with RoPE: a KV provider) | an indexer's
    # wk (128) | weights_proj (32) | 32 zero rows
    kv_a_norm,  # [512] bf16 (a KV provider) or [1] (a consumer: unused)
    w_uk,  # [16, 512, nope] bf16: W_UK per head (K contiguous); nope 64 (RoPE) or 128 (NoPE)
    ssmax,  # [2, 16] f32: SSMax's per-head s | b
    idx_ssmax,  # [2, 32] f32: the indexer's (its head gates')
    cos_sin,  # [max_position, 64] f32: the layer's rotary table, cos (32) | sin (32)
    positions,  # [T] int64
    cache_loc,  # [T] int64: the window's MLA cache slots
    kv_cache,  # [slots, 576] e4m3: the layer's raw MLA cache (unused by a consumer)
    k_norm_weight,  # [128] f32: the index key's LayerNorm (an indexer) or [1]
    k_norm_bias,  # [128] f32 or [1]
    idx_cos_sin,  # [max_position, 64] f32: the indexer's rotary table (identity: NoPE)
    idx_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    idx_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    # scratch in R = ml4_moe_tp4.mx_rows(T) rows (the MXFP8 MMAs' token columns)
    xq8,  # [R, 6144] e4m3: scratch, the FP8 input (rows past T stay 0)
    xs8,  # [24, 8, R] uint8: scratch, its E8M0 bytes per (row, 32 columns), a K step's
    # [R rows, 8 groups] as [8, R] (a tensor-descriptor box)
    gates,  # [R, 32] f32: the indexer's head gates (BF16 values), the indexer kernel's input
):
    hl.specialize(hidden_states.size())
    hl.specialize(hidden_states.stride())
    hl.specialize(q_w.size())
    hl.specialize(q_w.stride())
    hl.specialize(q_mx.size())
    hl.specialize(q_mx.stride())
    hl.specialize(kv_w.size())
    hl.specialize(kv_w.stride())
    hl.specialize(kv_a_norm.size())
    hl.specialize(kv_a_norm.stride())
    hl.specialize(w_uk.size())
    hl.specialize(w_uk.stride())
    hl.specialize(ssmax.size())
    hl.specialize(ssmax.stride())
    hl.specialize(idx_ssmax.size())
    hl.specialize(idx_ssmax.stride())
    hl.specialize(gates.size())
    hl.specialize(gates.stride())
    hl.specialize(cos_sin.size())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(positions.stride())
    hl.specialize(cache_loc.size())
    hl.specialize(cache_loc.stride())
    hl.specialize(kv_cache.size())
    hl.specialize(kv_cache.stride())
    hl.specialize(k_norm_weight.size())
    hl.specialize(k_norm_weight.stride())
    hl.specialize(idx_cos_sin.size())
    hl.specialize(idx_cos_sin.stride())
    hl.specialize(idx_keys.size())
    hl.specialize(idx_keys.stride())
    hl.specialize(idx_scales.size())
    hl.specialize(idx_scales.stride())
    hl.specialize(xq8.size())
    hl.specialize(xq8.stride())
    hl.specialize(xs8.size())
    hl.specialize(xs8.stride())

    rows, hidden = hidden_states.shape
    heads, kv_lora, nope = w_uk.shape
    qk_head = q_w.size(0) // heads
    rope = 64
    mx_rows = xq8.size(0)
    assert rows <= mx_rows and qk_head == 128 and kv_lora == 512
    dev = hidden_states.device
    # The layer kind, in integer arithmetic on the specialized sizes (a comparison
    # here is symbolic): RoPE (nope 64) or NoPE (128); its own KV; its own indexer.
    has_rope = (qk_head - nope) // rope
    provider = kv_a_norm.size(0) // kv_lora
    has_indexer = k_norm_weight.size(0) // 128
    kv_main = provider * (kv_lora + rope * has_rope)
    kv_n = kv_w.size(0)
    assert kv_n == kv_main + 192 * has_indexer and kv_n > 0
    # One empty task for a root the layer doesn't have (a block over the window).
    kc_block = 16 - 15 * provider
    kp_block = 16 - 15 * has_indexer
    eps = 1e-5  # a literal: a module-level float reaches the kernel as a scalar
    q_steps = hidden // 256
    q_chunks = 6
    q_chunk_steps = q_steps // q_chunks
    q_view = q_w.view(heads * qk_head, q_steps, 256)
    xq8_steps = xq8.view(mx_rows, q_steps, 256)
    xs8_flat = xs8.view(q_steps * mx_rows * 8)
    q_parts = torch.empty(
        (q_chunks, mx_rows, heads * qk_head), dtype=torch.float32, device=dev
    )
    q_heads = q_parts.view(q_chunks, mx_rows, heads, qk_head)
    a_chunks = 6
    a_chunk_k = hidden // a_chunks
    x_chunked = hidden_states.view(rows, a_chunks, a_chunk_k)
    kv_view = kv_w.view(kv_n, a_chunks, a_chunk_k)
    kv_parts = torch.empty((a_chunks, rows, kv_n), dtype=torch.float32, device=dev)
    q8 = torch.empty(
        (rows, heads, kv_lora + rope), dtype=torch.float8_e4m3fn, device=dev
    )
    q8_rows = q8.view(rows, heads * (kv_lora + rope))

    # q_proj's and the kv weight's rows toward L2 before the grid wait (they
    # stream under the previous kernel's all-reduce and norm, which read none).
    for pw_h, pw_c in hl.tile([heads, q_chunks], block_size=[1, 1]):
        hl.prefetch(
            q_view,
            [
                pw_h.begin * qk_head + hl.arange(qk_head),
                pw_c.begin * q_chunk_steps + hl.arange(q_chunk_steps),
                slice(None),
            ],
        )
    for pw_r, pw_a in hl.tile([kv_n, a_chunks], block_size=[64, 1]):
        hl.prefetch(kv_view, [pw_r, pw_a.begin, slice(None)])
    hl.pdl_wait()
    hl.prefetch_code()

    # quant: the input per (token, 1024 columns) in FP8, a UE8M0 scale per 128
    for qt_t, qt_g in hl.tile([rows, hidden], block_size=[1, 1024]):
        qt_v = hidden_states[qt_t.begin, qt_g].to(torch.float32)
        qt_q8, qt_e8 = fp8_ue8m0_groups(qt_v.reshape(1, 8, 128))
        xq8[qt_t.begin, qt_g] = qt_q8.reshape(1024)
        # each group's byte for the MMA's 4 groups of 32: the 4 K steps' 8 bytes
        qt_bytes = (
            qt_e8.reshape(4, 2)[:, :, None] + hl.zeros([4, 2, 4], dtype=torch.uint8)
        ).reshape(4, 8)
        hl.store(
            xs8_flat,
            [
                (qt_g.begin // 256 + hl.arange(4))[:, None] * (mx_rows * 8)
                + qt_t.begin * 8
                + hl.arange(8)[None, :]
            ],
            qt_bytes,
        )

    # kv: the kv weight's 64-row tiles per K chunk -> FP32 partials (ahead of q in
    # source order: it reads the input as it lands, q waits for the quant)
    for kv_r, kv_c, kv_t in hl.tile(
        [kv_n, a_chunks, rows], block_size=[64, 1, mx_rows]
    ):
        kv_acc = hl.zeros([kv_r, kv_t], dtype=torch.float32)
        for kv_k in hl.tile(a_chunk_k, block_size=128):
            kv_acc = hl.dot(
                kv_view[kv_r, kv_c.begin, kv_k],
                x_chunked[kv_t, kv_c.begin, kv_k].T,
                acc=kv_acc,
            )
        kv_parts[kv_c.begin, kv_t, kv_r] = kv_acc.T

    # q: per (head, K chunk), MXFP8 MMAs -> FP32 partials
    for q_h, q_c in hl.tile([heads, q_chunks], block_size=[1, 1]):
        q_acc = hl.zeros([qk_head, mx_rows], dtype=torch.float32)
        for q_s in hl.tile(q_chunk_steps, block_size=1):
            q_step = q_c.begin * q_chunk_steps + q_s.begin
            q_acc = hl.dot_scaled(
                q_view[q_h.begin * qk_head + hl.arange(qk_head), q_step, :],
                _scale_tile(q_mx[q_h.begin, q_step, :, :], 2),
                "e4m3",
                xq8_steps[:, q_step, :].permute(1, 0),
                xs8[q_step, :, :].reshape(mx_rows, 8),
                "e4m3",
                acc=q_acc,
                out_dtype=torch.float32,
            )
        q_parts[q_c.begin, :, q_h.begin * qk_head + hl.arange(qk_head)] = q_acc.permute(
            1, 0
        )

    hl.pdl_launch_dependents()
    # absorb per (head, 128 latent rows): W_UK over the head's SSMax-scaled nope dims
    for ab_h, ab_l in hl.tile([heads, kv_lora], block_size=[1, 128]):
        ab_live = hl.arange(mx_rows) < rows
        ab_pos = hl.load(positions, [hl.arange(mx_rows)], extra_mask=ab_live)
        ab_factor = (
            (
                torch.log1p(ab_pos.to(torch.float32)) * hl.load(ssmax, [0, ab_h.begin])
                + hl.load(ssmax, [1, ab_h.begin])
            )
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        ab_acc = hl.zeros([ab_l, mx_rows], dtype=torch.float32)
        # (K blocks of 64, of 32 at 64 rows: the six partials' operand pipes
        # of [rows, block] FP32 fit the shared memory)
        for ab_k in hl.tile(nope, block_size=64 // (1 + mx_rows // 64)):
            ab_q = q_heads[0, :, ab_h.begin, ab_k]
            for ab_c in hl.static_range(1, q_chunks):
                ab_q = ab_q + q_heads[ab_c, :, ab_h.begin, ab_k]
            ab_q = (ab_q.to(torch.bfloat16).to(torch.float32) * ab_factor[:, None]).to(
                torch.bfloat16
            )
            ab_acc = hl.dot(w_uk[ab_h.begin, ab_l, ab_k], ab_q.T, acc=ab_acc)
        hl.store(
            q8_rows,
            [
                hl.arange(mx_rows)[:, None],
                (ab_h.begin * (kv_lora + rope) + ab_l.begin + hl.arange(128))[None, :],
            ],
            ab_acc.permute(1, 0).to(torch.bfloat16).to(torch.float8_e4m3fn),
            extra_mask=ab_live[:, None],
        )

    # q rope per token: every head's SSMax-scaled pe dims (zeros on a NoPE layer)
    for qr_t in hl.tile(rows, block_size=1):
        qr_token = qr_t.begin
        qr_cols = kv_lora + hl.arange(rope)
        if has_rope:
            qr_pos = hl.load(positions, [qr_token])
            qr_cos = hl.load(cos_sin, [qr_pos, slice(None, rope // 2)])
            qr_sin = hl.load(cos_sin, [qr_pos, slice(rope // 2, None)])
            qr_factor = (
                (
                    torch.log1p(qr_pos.to(torch.float32))
                    * hl.load(ssmax, [0, slice(None)])
                    + hl.load(ssmax, [1, slice(None)])
                )
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            qr_pe = hl.load(q_heads, [0, qr_token, slice(None), slice(nope, None)])
            for qr_c in hl.static_range(1, q_chunks):
                qr_pe = qr_pe + hl.load(
                    q_heads, [qr_c, qr_token, slice(None), slice(nope, None)]
                )
            qr_pe = (
                (qr_pe.to(torch.bfloat16).to(torch.float32) * qr_factor[:, None])
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            qr_q = rope_interleaved(qr_pe, qr_cos[None, :], qr_sin[None, :])
            hl.store(q8, [qr_token, slice(None), qr_cols], qr_q.to(torch.float8_e4m3fn))
        else:
            hl.store(
                q8,
                [qr_token, slice(None), qr_cols],
                hl.zeros([heads, rope], dtype=torch.float8_e4m3fn),
            )

    # kv cache per token (a KV provider): the normed latent and the RoPE'd k_pe
    for kc_t in hl.tile(rows, block_size=kc_block):
        if provider:
            kc_token = kc_t.begin
            kc_w = hl.load(kv_a_norm, [slice(None)]).to(torch.float32)
            kc_slot = hl.load(cache_loc, [kc_token])
            kc_x = hl.load(kv_parts, [0, kc_token, slice(None, kv_lora)])
            for kc_c in hl.static_range(1, a_chunks):
                kc_x = kc_x + hl.load(kv_parts, [kc_c, kc_token, slice(None, kv_lora)])
            kc_x = kc_x.to(torch.bfloat16).to(torch.float32)
            kc_inv = torch.rsqrt(torch.sum(kc_x * kc_x) / kv_lora + eps)
            hl.store(
                kv_cache,
                [kc_slot, slice(None, kv_lora)],
                (kc_x * kc_inv * kc_w).to(torch.bfloat16).to(torch.float8_e4m3fn),
            )
            if has_rope:
                kc_pos = hl.load(positions, [kc_token])
                kc_cos = hl.load(cos_sin, [kc_pos, slice(None, rope // 2)])
                kc_sin = hl.load(cos_sin, [kc_pos, slice(rope // 2, None)])
                kc_pe = hl.load(kv_parts, [0, kc_token, slice(kv_lora, kv_lora + rope)])
                for kc_c in hl.static_range(1, a_chunks):
                    kc_pe = kc_pe + hl.load(
                        kv_parts, [kc_c, kc_token, slice(kv_lora, kv_lora + rope)]
                    )
                kc_pe = kc_pe.to(torch.bfloat16).to(torch.float32)
                hl.store(
                    kv_cache,
                    [kc_slot, slice(kv_lora, None)],
                    rope_interleaved(kc_pe[None, :], kc_cos[None, :], kc_sin[None, :])
                    .reshape(rope)
                    .to(torch.float8_e4m3fn),
                )
            else:
                hl.store(
                    kv_cache,
                    [kc_slot, slice(kv_lora, None)],
                    hl.zeros([rope], dtype=torch.float8_e4m3fn),
                )

    # the index key per token (a layer with its own indexer)
    for kp_t in hl.tile(rows, block_size=kp_block):
        if has_indexer:
            kp_token = kp_t.begin
            kp_pos = hl.load(positions, [kp_token])
            kp_slot = hl.load(cache_loc, [kp_token])
            kp_page = kp_slot // 64
            kp_row = kp_slot % 64
            kp_cos = hl.load(idx_cos_sin, [kp_pos, slice(None, 32)])
            kp_sin = hl.load(idx_cos_sin, [kp_pos, slice(32, None)])
            kp_lo = hl.load(kv_parts, [0, kp_token, slice(kv_main, kv_main + 64)])
            kp_hi = hl.load(kv_parts, [0, kp_token, slice(kv_main + 64, kv_main + 128)])
            for kp_c in hl.static_range(1, a_chunks):
                kp_lo = kp_lo + hl.load(
                    kv_parts, [kp_c, kp_token, slice(kv_main, kv_main + 64)]
                )
                kp_hi = kp_hi + hl.load(
                    kv_parts, [kp_c, kp_token, slice(kv_main + 64, kv_main + 128)]
                )
            kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
            kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            kp_mean = (torch.sum(kp_lo) + torch.sum(kp_hi)) / 128
            kp_dlo = kp_lo - kp_mean
            kp_dhi = kp_hi - kp_mean
            kp_inv = torch.rsqrt(
                (torch.sum(kp_dlo * kp_dlo) + torch.sum(kp_dhi * kp_dhi)) / 128 + 1e-6
            )
            kp_lo = kp_dlo * kp_inv * hl.load(
                k_norm_weight, [slice(None, 64)]
            ) + hl.load(k_norm_bias, [slice(None, 64)])
            kp_hi = kp_dhi * kp_inv * hl.load(
                k_norm_weight, [slice(64, None)]
            ) + hl.load(k_norm_bias, [slice(64, None)])
            kp_lo = rope_interleaved(
                kp_lo[None, :], kp_cos[None, :], kp_sin[None, :], sin_first=True
            ).reshape(64)
            kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
            kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            kp_max = torch.maximum(
                torch.amax(torch.abs(kp_lo)), torch.amax(torch.abs(kp_hi))
            )
            kp_scale = torch.clamp(kp_max, min=1e-4) / 448.0
            kp_inv_scale = 1.0 / kp_scale
            hl.store(
                idx_keys,
                [kp_page, kp_row, slice(None, 64)],
                torch.clamp(kp_lo * kp_inv_scale, -448.0, 448.0).to(
                    torch.float8_e4m3fn
                ),
            )
            hl.store(
                idx_keys,
                [kp_page, kp_row, slice(64, None)],
                torch.clamp(kp_hi * kp_inv_scale, -448.0, 448.0).to(
                    torch.float8_e4m3fn
                ),
            )
            hl.store(idx_scales, [kp_page, 2048 + kp_row], kp_scale)
            # the head gates: weights_proj's output (BF16) times the indexer's SSMax
            # factor (FP32), BF16
            kp_g = hl.load(kv_parts, [0, kp_token, slice(kv_main + 128, kv_main + 160)])
            for kp_c in hl.static_range(1, a_chunks):
                kp_g = kp_g + hl.load(
                    kv_parts, [kp_c, kp_token, slice(kv_main + 128, kv_main + 160)]
                )
            kp_gf = torch.log1p(kp_pos.to(torch.float32)) * hl.load(
                idx_ssmax, [0, slice(None)]
            ) + hl.load(idx_ssmax, [1, slice(None)])
            hl.store(
                gates,
                [kp_token, slice(None)],
                (kp_g.to(torch.bfloat16).to(torch.float32) * kp_gf)
                .to(torch.bfloat16)
                .to(torch.float32),
            )
    return q8


def compile_kernel(args: tuple):
    """``ml4_attn_front_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(ml4_attn_front_tp4, mk_config, args)


# The served windows: 4 rows a request (DSpark gamma 3 + 1), 1-16 requests.
TOKENS = tuple(int(t) for t in os.environ.get("TOKENS", "4,8,16,32,64").split(","))
# (RoPE, stores its KV, own indexer): the layer kinds the model has.
KINDS = (
    (True, True, True),  # e.g. layer 0
    (False, True, True),  # NoPE provider with an indexer (layer 3)
    (True, True, False),  # a shared-top-k layer (17)
    (False, False, True),  # a KV consumer (39)
)
MAX_POSITION = 32768


def scratch(device, tokens: int = 4) -> dict:
    """The per-launch scratch of ``tokens`` rows (zeroed once: rows past the window
    stay zero)."""
    hidden = _setup.HIDDEN
    rows = mx_rows(tokens)
    return {
        "xq8": torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn, device=device),
        "xs8": torch.zeros(hidden // 256, 8, rows, dtype=torch.uint8, device=device),
        "gates": torch.zeros(rows, 32, dtype=torch.float32, device=device),
    }


def layer_inputs(kind, tokens: int, seed: int, device, context: int = 1000) -> dict:
    """One layer's weights (``_setup.front_weights``) of ``kind``, an input
    window, the MLA cache and the index-K cache."""
    has_rope, provider, indexer = kind
    w = _setup.front_weights(
        has_rope=has_rope, provider=provider, indexer=indexer, seed=seed, device=device
    )
    g = torch.Generator(device=device)
    g.manual_seed(seed + 5)
    slots = 4096
    pool = slots // 64
    cache = torch.zeros(pool, 132 * 64, dtype=torch.uint8, device=device)
    keys = cache.view(torch.float8_e4m3fn).view(pool, 66, 128)
    scales = cache.view(torch.float32).view(pool, 33 * 64)
    one_f = torch.ones(1, dtype=torch.float32, device=device)
    return {
        "w": w,
        "x": torch.randn(tokens, _setup.HIDDEN, generator=g, device=device).to(
            torch.bfloat16
        ),
        "positions": torch.arange(context, context + tokens, device=device),
        "cache_loc": torch.randperm(slots, generator=g, device=device)[:tokens],
        "kv_cache": torch.zeros(slots, 576, dtype=torch.float8_e4m3fn, device=device),
        "cs": _setup.yarn_cos_sin(MAX_POSITION, device=device),
        "idx_cs": (
            _setup.yarn_cos_sin(MAX_POSITION, device=device)
            if has_rope
            else _setup.identity_cos_sin(MAX_POSITION, device=device)
        ),
        "keys": keys,
        "scales": scales,
        "kv_a_norm": w["kv_a_norm"]
        if provider
        else torch.ones(1, dtype=torch.bfloat16, device=device),
        "k_norm_weight": w["k_norm_weight"] if indexer else one_f,
        "k_norm_bias": w["k_norm_bias"] if indexer else one_f,
    }


def kernel_args(li: dict, s: dict) -> tuple:
    w = li["w"]
    return (
        li["x"],
        w["q_w"],
        w["q_mx"],
        w["kv_w"],
        li["kv_a_norm"],
        w["w_uk"],
        w["ssmax"],
        w["idx_ssmax"],
        li["cs"],
        li["positions"],
        li["cache_loc"],
        li["kv_cache"],
        li["k_norm_weight"],
        li["k_norm_bias"],
        li["idx_cs"],
        li["keys"],
        li["scales"],
        s["xq8"],
        s["xs8"],
        s["gates"],
    )


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.front_reference`` per layer kind: the FP8
    queries, the cache rows and the index keys (dequantized) within 2e-2
    relative RMS, a second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    ok = True
    for tokens in TOKENS:
        s = scratch(device, tokens)
        for kind in KINDS:
            li = layer_inputs(kind, tokens, seed=100 + rank, device=device)
            args = kernel_args(li, s)
            q8 = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            ref = _setup.front_reference(
                li["x"], li["w"], li["positions"], li["cs"], li["idx_cs"]
            )
            rows = []
            ok &= report(rows, "q (FP8)", q8.float(), ref["q8"].float(), 2e-2)
            if kind[1]:
                ok &= report(
                    rows,
                    "cache rows (FP8)",
                    li["kv_cache"][li["cache_loc"]].float(),
                    ref["kv8"].float(),
                    2e-2,
                )
            if kind[2]:
                page, row = li["cache_loc"] // 64, li["cache_loc"] % 64
                got_k = li["keys"][page, row].float()
                got_s = li["scales"][page, 2048 + row]
                ok &= report(
                    rows,
                    "index keys (FP8)",
                    got_k * got_s[:, None],
                    ref["k8"].float() * ref["k_scale"][:, None],
                    2e-2,
                )
                ok &= report(
                    rows, "head gates", s["gates"][:tokens], ref["gates"].float(), 2e-2
                )
            again = compile_kernel(args)(*args)
            deterministic = torch.equal(again.view(torch.uint8), q8.view(torch.uint8))
            rows.append(
                f"  {'determinism':<22} {'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            if verbose or not ok:
                say(
                    f"rank{rank} T={tokens} kind (rope, provider, indexer)={kind}\n"
                    + "\n".join(rows)
                )
    verdict(ok, group, "ml4_attn_front_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per layer kind: ``LAYERS`` distinct weight copies
    (default 8) back to back, ``REPS`` times (default 4) in one CUDA graph."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    results = {}
    for tokens in TOKENS:
        s = scratch(device, tokens)
        for kind in KINDS[: int(os.environ.get("KINDS", str(len(KINDS))))]:
            lis = [
                layer_inputs(kind, tokens, seed=1000 * i + rank, device=device)
                for i in range(layers)
            ]
            all_args = [kernel_args(li, s) for li in lis]
            megabytes = (
                lis[0]["w"]["q_w"].numel()
                + 2 * lis[0]["w"]["kv_w"].numel()
                + 2 * lis[0]["w"]["w_uk"].numel()
            ) / 1e6

            def step(all_args=all_args) -> None:
                for a in all_args:
                    compile_kernel(a)(*a)

            median, minimum = graph_time(step, layers, reps)
            if verbose:
                say(
                    f"rank{rank} T={tokens} kind={kind} us/launch med {median:.2f} min {minimum:.2f} "
                    f"(~{megabytes:.1f} MB -> {megabytes / median:.2f} TB/s)"
                )
            results[(tokens, kind)] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check at the launched world size, then the cold-weight timing."""
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local_rank, group = initialize_group("ml4_attn_front_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_attn_front_tp4",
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
