# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) MoE + the next layer's attention front as one persistent
Gluon megakernel, for a TP8 speculative-verify window (T <= 8 tokens).

``glm5_3_moe_tp4``'s roots (router, quant, routing, shared expert, routed W13 /
W2, combine, all-reduce with the residual, the next layer's input RMSNorm),
then ``glm5_3_attn_front_tp4``'s roots on the norm's output, every q_a row on
this rank (TP8's replicated form: no q_a exchange across trays): q_a, kv_a |
k_pe, the q norm, q_b, the W_UK absorption, q RoPE and the window's cache rows.
The front's weight steps share the MoE's ring and stream ahead of the norm;
its q_a / kv_a K chunks (1024) are the norm's tiles, one to one.

FUSION PROBE (eche/par/glm8-fuse-ft): the MoE body is ``glm5_3_moe_tp4``'s,
repeated (a Helion K loop stays in its kernel); the front's task bodies are
``glm5_3_attn_front_tp4``'s helpers.
"""

from __future__ import annotations

import dataclasses
import operator
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import FP4_MAX
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import expert_of
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import fp4_nibble
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_attn_front_tp4 as front
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as moe
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_absorb_q
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_absorb_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_kv_a_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_kv_cache
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_a_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_b_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_norm_replicated
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_rope
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_moe_tp4 import _route
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import pick_bits
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The front's tensors (its prologue's host names): their ring loads are TMA,
# every other access a pointer; the MoE's keep ``glm5_3_moe_tp4``'s indexing.
FRONT_TENSORS = frozenset(
    {
        "qa_w",
        "x_qa_chunked",
        "kv_w",
        "x_chunked",
        "qa_parts",
        "kv_parts",
        "q_a_norm",
        "q_lora",
        "q_lora_chunked",
        "qb_w",
        "qb_parts",
        "w_uk",
        "q8",
        "positions",
        "cos_sin",
        "cache_loc",
        "kv_a_norm",
        "kv_cache",
    }
)
CONFIG = {
    **moe.CONFIG,
    "block_sizes": moe.CONFIG["block_sizes"] + front.CONFIG["block_sizes"],
}


def mk_config(bound) -> helion.Config:
    """The MoE's indexing, warp specialization and DSMEM for its roots, the
    front's ring fields for its own, and the front's q_b tail."""
    spec = bound.config_spec
    facts = spec.memory_op_facts
    count = len(spec.default_config().config["indexing"])
    ring = ring_config_fields(bound, front.RING_LOADS)
    indexing = list(ring["indexing"])
    for fact in facts:
        if fact.tensor_name not in FRONT_TENSORS:
            indexing[fact.indexing_index] = (
                "pointer"
                if f"{fact.kind} {fact.tensor_name}" in moe.POINTER_ACCESSES
                else "tensor_descriptor"
            )
    assert len(indexing) == count
    graph = bound.host_function.device_ir.tile_dependency_graph
    tails = len(spec.cross_loop_tmem_prefetch)
    return helion.Config(
        **CONFIG,
        indexing=indexing,
        range_warp_specializes=[True] * len(spec.range_warp_specialize),
        cross_loop_dsmem=[
            load.tensor_name in moe.DSMEM_TENSORS
            for _, load in graph.dsmem_candidates
        ],
        # The front's q_b (the last candidate but the absorb's W_UK loop).
        cross_loop_tmem_prefetch=[False] * (tails - 2) + [True, False],
    )


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_moe_front_tp4(
    hidden_input,  # [T, 6144] bf16, the post-attention RMSNorm output
    router_weight,  # [256, 6144] bf16
    correction_bias,  # [256] f32
    w13,  # [256, 1024, 3072] uint8 (trtllm-gen layout)
    w13_scale,  # [256, 8 * 12, 16, 256] e4m3 (swizzled)
    w2,  # [256, 6144, 256] uint8 (trtllm-gen layout)
    w2_scale,  # [256, 48, 16, 256] e4m3 (swizzled, 128-row tiles)
    alpha1,  # [256] f32
    alpha2,  # [256] f32
    input_global_scale,  # [1] f32
    activation_global_scale,  # [1] f32
    shared_w13,  # [1024, 6144] bf16: gate [0, 512), up [512, 1024)
    shared_w2,  # [6144, 512] bf16
    top_k: int,
    routed_scale: float,
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16, the next layer's
    symmetric_partial,  # [T, 6144] bf16 symmetric memory
    q_a,  # [2048, 6144] bf16: every q_a row (replicated)
    kv_a,  # [576, 6144] bf16: kv_a (512) | k_pe (64), replicated
    q_a_norm,  # [2048] bf16
    kv_a_norm,  # [512] bf16
    q_b,  # [heads * 256, 2048] bf16: per head nope (192) | pe (64)
    w_uk,  # [heads, 512, 192] bf16: W_UK per head (K contiguous)
    cos_sin,  # [max_position, 64] f32: cos (32) | sin (32)
    positions,  # [T] int64
    cache_loc,  # [T] int64: the window's MLA cache slots
    kv_cache,  # [slots, 576] e4m3: the next layer's raw MLA cache
    group_name: hl.ProcessGroupName,
):
    hl.specialize(hidden_input.size())
    hl.specialize(hidden_input.stride())
    hl.specialize(router_weight.size())
    hl.specialize(router_weight.stride())
    hl.specialize(correction_bias.size())
    hl.specialize(correction_bias.stride())
    hl.specialize(w13.size())
    hl.specialize(w13.stride())
    hl.specialize(w13_scale.size())
    hl.specialize(w13_scale.stride())
    hl.specialize(w2.size())
    hl.specialize(w2.stride())
    hl.specialize(w2_scale.size())
    hl.specialize(w2_scale.stride())
    hl.specialize(alpha1.size())
    hl.specialize(alpha1.stride())
    hl.specialize(alpha2.size())
    hl.specialize(alpha2.stride())
    hl.specialize(input_global_scale.size())
    hl.specialize(input_global_scale.stride())
    hl.specialize(activation_global_scale.size())
    hl.specialize(activation_global_scale.stride())
    hl.specialize(shared_w13.size())
    hl.specialize(shared_w13.stride())
    hl.specialize(shared_w2.size())
    hl.specialize(shared_w2.stride())
    hl.specialize(residual.size())
    hl.specialize(residual.stride())
    hl.specialize(norm_weight.size())
    hl.specialize(norm_weight.stride())
    hl.specialize(symmetric_partial.size())
    hl.specialize(symmetric_partial.stride())
    top_k = hl.specialize(top_k)
    hl.specialize(q_a.size())
    hl.specialize(q_a.stride())
    hl.specialize(kv_a.size())
    hl.specialize(kv_a.stride())
    hl.specialize(q_a_norm.size())
    hl.specialize(kv_a_norm.size())
    hl.specialize(q_b.size())
    hl.specialize(q_b.stride())
    hl.specialize(w_uk.size())
    hl.specialize(w_uk.stride())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(cache_loc.size())
    hl.specialize(kv_cache.stride())

    rows, hidden = hidden_input.shape
    experts = router_weight.size(0)
    twice_intermediate, packed_hidden = w13.shape[1:]
    intermediate = twice_intermediate // 2
    packed_intermediate = intermediate // 2
    hidden_groups = hidden // 16
    activation_groups = intermediate // 16
    shared_twice = shared_w13.size(0)
    shared_intermediate = shared_twice // 2
    # Eight picks; the 8-word expert bitmaps.
    assert experts == 256 and top_k == 8
    # W2 takes a rank's whole intermediate as one K step (TP4 512, TP8 256).
    assert intermediate in (256, 512)
    # Token rows padded to a power of two: the routing table's rows.
    assert rows <= 8
    padded_rows = 8
    slots = rows * top_k
    # K steps of 512 FP4 values: 256 packed bytes and 32 scales per row.
    w13_steps = packed_hidden // 256
    w13_tiles = twice_intermediate // 128
    # W2: 128-row tiles of one K step, a sixth of them per task.
    w2_tiles = hidden // 128
    w2_parts = 6
    w2_part_tiles = w2_tiles // w2_parts
    w2_rows = w2.view(experts, w2_tiles, 128, packed_intermediate)
    w2_scale_groups = intermediate // 64  # of four E4M3 scales (16 FP4 values each)

    # 16 K chunks: the router's 64-task stream ends first (it heads the routing
    # chain), the routing sums 16 partials.
    router_chunks = 16
    router_chunk_k = hidden // router_chunks
    router_weight_chunked = router_weight.view(experts, router_chunks, router_chunk_k)
    router_x = hidden_input.view(rows, router_chunks, router_chunk_k)
    # padded_rows rows: the routing root's tasks (one token each) cover all 8
    # rows and read the rows past ``rows``, which no task writes (their results
    # are guarded off).
    router_partials = torch.empty(
        (padded_rows, router_chunks, experts),
        dtype=torch.float32,
        device=hidden_input.device,
    )
    router_logits = torch.empty(
        (rows, experts), dtype=torch.float32, device=hidden_input.device
    )
    input_q = torch.empty(
        (rows, packed_hidden), dtype=torch.uint8, device=hidden_input.device
    )
    input_q_groups = input_q.view(rows, hidden_groups, 8)
    input_q_steps = input_q.view(rows, w13_steps, 256)
    input_scale = torch.empty(
        (rows, hidden_groups), dtype=torch.float8_e4m3fn, device=hidden_input.device
    )
    input_scale_steps = input_scale.view(rows, w13_steps, 32)
    topk_weights = torch.empty(
        (padded_rows, top_k), dtype=torch.float32, device=hidden_input.device
    )
    topk_ids = torch.empty(
        (padded_rows, top_k), dtype=torch.int32, device=hidden_input.device
    )
    # Each token's picks as a bitmap of the experts (bit b of word w: expert 32
    # w + b).
    expert_words = experts // 32
    token_experts = torch.empty(
        (padded_rows, expert_words), dtype=torch.int32, device=hidden_input.device
    )

    w13_view = w13.view(experts, twice_intermediate, w13_steps, 256)
    activation_q = torch.empty(
        (slots, rows, packed_intermediate), dtype=torch.uint8, device=w13.device
    )
    activation_q_groups = activation_q.view(slots, rows, w13_tiles, 4, 8)
    activation_scale = torch.empty(
        (slots, rows, activation_groups), dtype=torch.float8_e4m3fn, device=w13.device
    )
    activation_scale_groups = activation_scale.view(slots, rows, w13_tiles, 4)
    routed_output = torch.empty(
        (rows, top_k, hidden), dtype=torch.bfloat16, device=w2.device
    )
    routed_rows = routed_output.view(rows * top_k, hidden)

    # Shared expert: K-split gate/up partials, then SiLU and the BF16 down
    # input.
    shared_chunks = 8
    shared_chunk_k = hidden // shared_chunks
    shared_partials = torch.empty(
        (shared_chunks, rows, shared_twice), dtype=torch.float32, device=w13.device
    )
    shared_w13_chunked = shared_w13.view(shared_twice, shared_chunks, shared_chunk_k)
    hidden_chunked = hidden_input.view(rows, shared_chunks, shared_chunk_k)
    shared_act = torch.empty(
        (rows, shared_intermediate), dtype=torch.bfloat16, device=w13.device
    )
    shared_output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=w2.device)

    assert symmetric_partial.size() == (rows, hidden)
    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=w2.device)
    residual_output = torch.empty_like(output)
    communication_n = 1024
    norm_tasks = hidden // communication_n
    norm_partial = torch.empty(
        (rows, norm_tasks), dtype=torch.float32, device=w2.device
    )
    norm_input = torch.empty((rows, hidden), dtype=torch.float32, device=w2.device)

    # The front's prologue (``glm5_3_attn_front_tp4``'s host names): its input
    # is the norm's output.
    q_lora_n = q_a_norm.size(0)
    kv_lora = kv_a_norm.size(0)
    heads, _, nope = w_uk.shape
    qk_head = q_b.size(0) // heads
    rope = qk_head - nope
    assert q_a.size(0) == q_lora_n
    assert heads in (8, 16) and kv_lora == 512 and nope == 192 and rope == 64
    eps = 1e-5
    a_chunks = 6
    a_chunk_k = hidden // a_chunks
    x_chunked = output.view(rows, a_chunks, a_chunk_k)
    qa_chunks = a_chunks
    qa_chunk_k = a_chunk_k
    x_qa_chunked = x_chunked
    qa_w = q_a.view(q_lora_n, qa_chunks, qa_chunk_k)
    kv_n = kv_lora + rope
    kv_w = kv_a.view(kv_n, a_chunks, a_chunk_k)
    qa_parts = torch.empty(
        (qa_chunks, rows, q_lora_n), dtype=torch.float32, device=w2.device
    )
    kv_parts = torch.empty((a_chunks, rows, kv_n), dtype=torch.float32, device=w2.device)
    q_lora = torch.empty((rows, q_lora_n), dtype=torch.bfloat16, device=w2.device)
    b_chunks = 4
    b_chunk_k = q_lora_n // b_chunks
    q_lora_chunked = q_lora.view(rows, b_chunks, b_chunk_k)
    qb_w = q_b.view(heads * qk_head, b_chunks, b_chunk_k)
    qb_parts = torch.empty(
        (b_chunks, rows, heads, qk_head), dtype=torch.float32, device=w2.device
    )
    q8 = torch.empty(
        (rows, heads, kv_lora + rope), dtype=torch.float8_e4m3fn, device=w2.device
    )

    # Programmatic dependent launch: wait for the previous kernel at entry.
    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # Router projection: K chunks of the 256 x 6144 BF16 weight.
    for router_tile_e, router_tile_c, router_tile_t in hl.tile(
        [experts, router_chunks, rows], block_size=[64, 1, None]
    ):
        router_acc = hl.zeros([router_tile_e, router_tile_t], dtype=torch.float32)
        for router_tile_k in hl.tile(router_chunk_k):
            router_acc = hl.dot(
                router_weight_chunked[
                    router_tile_e, router_tile_c.begin, router_tile_k
                ],
                router_x[router_tile_t, router_tile_c.begin, router_tile_k].T,
                acc=router_acc,
            )
        router_partials[router_tile_t, router_tile_c, router_tile_e] = router_acc.T[
            :, None, :
        ]

    # The input's NVFP4 copy (routed experts).
    for quant_tile_row, quant_tile_group in hl.tile(
        [rows, hidden_groups], block_size=[1, None]
    ):
        packed_lane = hl.arange(8)[None, :]
        group_offsets = quant_tile_group.index[:, None] * 16
        low_values = hidden_input[quant_tile_row, group_offsets + packed_lane * 2].to(
            torch.float32
        )
        high_values = hidden_input[
            quant_tile_row, group_offsets + packed_lane * 2 + 1
        ].to(torch.float32)
        global_scale = torch.sum(input_global_scale[:])
        block_scale_f32 = (
            torch.maximum(
                torch.amax(torch.abs(low_values), dim=-1),
                torch.amax(torch.abs(high_values), dim=-1),
            )
            * global_scale
            / FP4_MAX
        )
        block_scale = block_scale_f32.to(torch.float8_e4m3fn)
        actual_scale = block_scale.to(torch.float32)
        divisor = torch.where(actual_scale > 0, actual_scale, 1.0)
        low = fp4_nibble(low_values * global_scale / divisor[:, :, None])
        high = fp4_nibble(high_values * global_scale / divisor[:, :, None])
        input_q_groups[quant_tile_row, quant_tile_group, :] = (low | high << 4).to(
            torch.uint8
        )
        input_scale[quant_tile_row, quant_tile_group] = block_scale

    # Routing, one token a task (padded rows pick no experts).
    for topk_tile_t in hl.tile(padded_rows, block_size=1):
        topk_token = topk_tile_t.begin
        # The bias loads under the partials' sum.
        topk_bias = correction_bias[:]
        topk_logits = torch.sum(router_partials[topk_token, :, :], dim=0)
        if topk_token < rows:
            router_logits[topk_token, :] = topk_logits
        topk_id, topk_weight, topk_union = _route(
            topk_logits,
            topk_bias,
            hl.arange(top_k) * 0 + topk_token < rows,
            experts,
            routed_scale,
        )
        topk_ids[topk_tile_t, :] = topk_id[None, :]
        topk_weights[topk_tile_t, :] = topk_weight[None, :]
        token_experts[topk_tile_t, :] = topk_union[None, :]

    # Shared gate/up: BF16 K chunks.
    for sp_tile_n, sp_tile_c, sp_tile_t in hl.tile(
        [shared_twice, shared_chunks, rows], block_size=[128, 1, None]
    ):
        sp_acc = hl.zeros([sp_tile_n, sp_tile_t], dtype=torch.float32)
        for sp_tile_k in hl.tile(shared_chunk_k):
            sp_acc = hl.dot(
                shared_w13_chunked[sp_tile_n, sp_tile_c.begin, sp_tile_k],
                hidden_chunked[sp_tile_t, sp_tile_c.begin, sp_tile_k].T,
                acc=sp_acc,
            )
        shared_partials[sp_tile_c.begin, sp_tile_t, sp_tile_n] = sp_acc.T

    # Shared SiLU(gate) * up in BF16 (SGLang's BF16 GEMM output and SiluAndMul).
    for sa_tile_t, sa_tile_j in hl.tile(
        [rows, shared_intermediate], block_size=[1, None]
    ):
        sa_gate = torch.sum(shared_partials[:, sa_tile_t, sa_tile_j], dim=0)
        sa_up = torch.sum(
            shared_partials[:, sa_tile_t, sa_tile_j.index + shared_intermediate], dim=0
        )
        g = sa_gate.to(torch.bfloat16).to(torch.float32)
        u = sa_up.to(torch.bfloat16).to(torch.float32)
        shared_act[sa_tile_t, sa_tile_j] = (g * torch.sigmoid(g) * u).to(torch.bfloat16)

    # Shared down projection (BF16), ahead of the routed experts: its weights
    # stream while the routing runs; 64-row tasks (96) end sooner once the
    # activation lands, so their workers join W13 earlier.
    for sd_tile_n, sd_tile_t in hl.tile([hidden, rows], block_size=[64, None]):
        sd_acc = hl.zeros([sd_tile_n, sd_tile_t], dtype=torch.float32)
        for sd_tile_k in hl.tile(shared_intermediate):
            sd_acc = hl.dot(
                shared_w2[sd_tile_n, sd_tile_k],
                shared_act[sd_tile_t, sd_tile_k].T,
                acc=sd_acc,
            )
        shared_output[sd_tile_t, sd_tile_n] = sd_acc.T.to(torch.bfloat16)

    # Routed W13 per (row tile, distinct expert): the window's j-th distinct
    # expert (ascending ids), one 128-row tile over the full K, then SwiGLU and
    # the NVFP4 activation of the tile's 64 intermediates for every token of the
    # window.
    for p_tile, p_t, p_j in hl.tile([w13_tiles, rows, slots], block_size=[1, None, 1]):
        p_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
        p_counts = popcount(p_words)
        p_before = hl.cumsum(p_counts, dim=0) - p_counts
        p_distinct = torch.sum(p_counts)
        p_global_scale = torch.sum(activation_global_scale[:])
        if p_j.begin < p_distinct:
            p_expert = expert_of(
                p_words, p_before, p_j.begin, lanes=expert_words, counts=p_counts
            )
            p_alpha = alpha1[p_expert]
            p_acc = hl.zeros([128, p_t], dtype=torch.float32)
            for p_s in hl.tile(w13_steps, block_size=1):
                p_acc = hl.dot_scaled(
                    w13_view[
                        p_expert, p_tile.begin * 128 + hl.arange(128), p_s.begin, :
                    ],
                    scale_tile(
                        w13_scale[p_expert, p_tile.begin * w13_steps + p_s.begin, :, :]
                    ),
                    "e2m1",
                    input_q_steps[p_t, p_s.begin, :].T,
                    input_scale_steps[p_t, p_s.begin, :],
                    "e2m1",
                    acc=p_acc,
                    out_dtype=torch.float32,
                )
            p_tokens = p_acc.size(1)
            # [T, 4 blocks, half, up/gate, m] -> [T, 4, m, half, up/gate]
            p_pre = (
                (p_acc.T * p_alpha).reshape(p_tokens, 4, 2, 2, 8).permute(0, 1, 4, 2, 3)
            )
            p_up, p_gate = hl.split(p_pre)
            p_act = p_gate * torch.sigmoid(p_gate) * p_up
            p_block_scale = (
                torch.amax(torch.abs(p_act.reshape(p_tokens, 4, 16)), dim=-1)
                * p_global_scale
                / FP4_MAX
            ).to(torch.float8_e4m3fn)
            p_actual = p_block_scale.to(torch.float32)
            p_divisor = torch.where(p_actual > 0, p_actual, 1.0)
            p_low, p_high = hl.split(
                fp4_nibble(p_act * p_global_scale / p_divisor[:, :, None, None])
            )
            activation_q_groups[p_j.begin, p_t, p_tile.begin, :, :] = (
                p_low | p_high << 4
            ).to(torch.uint8)
            activation_scale_groups[p_j.begin, p_t, p_tile.begin, :] = p_block_scale

    # Routed W2 per (sixth, distinct expert): 128-row tiles of one K step, for
    # every token of the window that picked the expert, stored in the token's
    # row of its pick.
    for q_part, q_t, q_j in hl.tile([w2_parts, rows, slots], block_size=[1, None, 1]):
        q_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
        q_counts = popcount(q_words)
        q_before = hl.cumsum(q_counts, dim=0) - q_counts
        q_distinct = torch.sum(q_counts)
        if q_j.begin < q_distinct:
            q_expert = expert_of(
                q_words, q_before, q_j.begin, lanes=expert_words, counts=q_counts
            )
            q_alpha = alpha2[q_expert]
            q_hits = topk_ids[q_t, :] == q_expert
            q_where = torch.sum(
                torch.where(q_hits, hl.arange(top_k)[None, :], 0), dim=1
            )
            q_used = (torch.sum(q_hits.to(torch.int32), dim=1) > 0) & (q_t.index < rows)
            for q_n in hl.tile(w2_part_tiles, block_size=1):
                q_row_tile = q_part.begin * w2_part_tiles + q_n.begin
                q_acc = hl.zeros([128, q_t], dtype=torch.float32)
                for _q_k in hl.tile(1, block_size=1):
                    q_acc = hl.dot_scaled(
                        w2_rows[q_expert, q_row_tile, :, :],
                        scale_tile(
                            w2_scale[q_expert, q_row_tile, :, :], w2_scale_groups
                        ),
                        "e2m1",
                        activation_q[q_j.begin, q_t, :].T,
                        activation_scale[q_j.begin, q_t, :],
                        "e2m1",
                        acc=q_acc,
                        out_dtype=torch.float32,
                    )
                # Physical row b*32 + 8 c + m holds hidden b*32 + 4 m + c.
                q_values = (q_acc.T * q_alpha).to(torch.bfloat16)
                q_phys = hl.arange(128)
                q_hidden = (q_phys // 32) * 32 + (q_phys % 8) * 4 + (q_phys % 32) // 8
                hl.store(
                    routed_rows,
                    [
                        (q_t.index * top_k + q_where)[:, None],
                        (q_row_tile * 128 + q_hidden)[None, :],
                    ],
                    q_values,
                    extra_mask=q_used[:, None],
                )

    # Each token's top-k rows, weighted in pick order, plus the shared output.
    for partial_tile_t, partial_tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        partial_token = partial_tile_t.begin
        # The shared expert's output first: it is ready long before the routed
        # rows.
        partial_shared = shared_output[partial_token, partial_tile_n].to(torch.float32)
        partial_values = routed_output[partial_token, :, partial_tile_n].to(
            torch.float32
        )
        partial_weights = (
            topk_weights[partial_token, :].to(torch.bfloat16).to(torch.float32)
        )
        partial_routed = torch.sum(partial_values * partial_weights[:, None], dim=0)
        symmetric_partial[partial_token, partial_tile_n] = (
            partial_routed + partial_shared
        ).to(torch.bfloat16)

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
        # The weights first: they do not wait for the all-reduce.
        norm_weights = norm_weight[norm_tile_n].to(torch.float32)
        norm_scale = torch.rsqrt(
            torch.sum(norm_partial[norm_token, :]) / hidden + NORM_EPS
        )
        output[norm_token, norm_tile_n] = (
            norm_input[norm_token, norm_tile_n] * norm_scale * norm_weights
        ).to(torch.bfloat16)

    # The front: q_a rows, FP32 partials of the norm's 1024-column tiles.
    for qa_n, qa_c, qa_t in hl.tile(
        [q_lora_n, qa_chunks, rows], block_size=[128, 1, None]
    ):
        qa_acc = hl.zeros([qa_n, qa_t], dtype=torch.float32)
        for qa_k in hl.tile(qa_chunk_k):
            qa_acc = hl.dot(
                qa_w[qa_n, qa_c.begin, qa_k],
                x_qa_chunked[qa_t, qa_c.begin, qa_k].T,
                acc=qa_acc,
            )
        front_q_a_store(qa_parts, qa_n, qa_c, qa_t, qa_acc)

    # kv_a | k_pe rows.
    for kv_r, kv_c, kv_t in hl.tile([kv_n, a_chunks, rows], block_size=[64, 1, None]):
        kv_acc = hl.zeros([kv_r, kv_t], dtype=torch.float32)
        for kv_k in hl.tile(a_chunk_k):
            kv_acc = hl.dot(
                kv_w[kv_r, kv_c.begin, kv_k],
                x_chunked[kv_t, kv_c.begin, kv_k].T,
                acc=kv_acc,
            )
        front_kv_a_store(kv_parts, kv_r, kv_c, kv_t, kv_acc)

    # q norm per token: q_lora, the indexer's input.
    for ql_t in hl.tile(rows, block_size=1):
        front_q_norm_replicated(qa_parts, qa_chunks, q_a_norm, q_lora, q_lora_n, eps, ql_t)

    # q_b: FP32 partials of 4 K chunks of q_lora.
    for qb_c, qb_n, qb_t in hl.tile(
        [b_chunks, heads * qk_head, rows], block_size=[1, 128, None]
    ):
        hl.prefetch(qb_w, [qb_n, qb_c.begin, slice(None)])
        qb_acc = hl.zeros([qb_n, qb_t], dtype=torch.float32)
        for qb_k in hl.tile(b_chunk_k):
            qb_acc = hl.dot(
                qb_w[qb_n, qb_c.begin, qb_k],
                q_lora_chunked[qb_t, qb_c.begin, qb_k].T,
                acc=qb_acc,
            )
        front_q_b_store(qb_parts, qk_head, qb_c, qb_n, qb_t, qb_acc)

    hl.pdl_launch_dependents()
    # Absorb per (head, 128 latent rows): W_UK over the head's BF16 nope dims.
    for ab_h, ab_l, ab_t in hl.tile([heads, kv_lora, rows], block_size=[1, 128, None]):
        ab_acc = hl.zeros([ab_l, ab_t], dtype=torch.float32)
        for ab_k in hl.tile(nope):
            ab_q = front_absorb_q(qb_parts, b_chunks, ab_h, ab_t, ab_k)
            ab_acc = hl.dot(
                w_uk[ab_h.begin, ab_l, ab_k], ab_q.to(torch.bfloat16).T, acc=ab_acc
            )
        front_absorb_store(q8, ab_h, ab_l, ab_t, ab_acc)

    # q rope per token.
    for qr_t in hl.tile(rows, block_size=1):
        front_q_rope(qb_parts, b_chunks, nope, rope, kv_lora, positions, cos_sin, q8, qr_t)

    # kv per token into the cache slot.
    for kc_t in hl.tile(rows, block_size=1):
        front_kv_cache(
            kv_parts, a_chunks, kv_lora, rope, eps, kv_a_norm, positions, cache_loc,
            cos_sin, kv_cache, kc_t,
        )
    return (
        output,
        residual_output,
        router_logits,
        topk_weights,
        topk_ids,
        q_lora,
        q8,
    )


def compile_kernel(args: tuple):
    """``glm5_3_moe_front_tp4`` compiled for ``args`` with ``mk_config``."""
    return compiled(glm5_3_moe_front_tp4, mk_config, args)
