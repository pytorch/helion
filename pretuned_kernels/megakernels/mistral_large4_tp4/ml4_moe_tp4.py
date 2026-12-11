# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral-Large-4 NVFP4 MoE sublayer for a TP4 speculative-verify step (1-16
requests' windows of 4 rows: T <= 64 tokens, in 8-64 token lanes) as one
persistent Gluon megakernel, with the TP all-reduce, the residual
add and the next layer's input RMSNorm folded into its tail: from the FFN's
input (the post-attention RMSNorm output) to the next layer's attention input
and residual.

The model (``_setup.moe_reference`` has the PyTorch reference):

- router: BF16 [128, 6144] -> FP32 logits; FP32 softmax, the top 4 (ties to the
  lower expert), renormalized (+ 1e-20), times the routed scale (1.0);
- 128 routed experts at a quarter of the intermediate (1536) per rank, NVFP4
  (group 16), in FlashInfer's trtllm-gen layout, read in place (SGLang's
  ``flashinfer_trtllm`` runner): W13 [128, 3072, 3072] (rows [up; gate],
  gated-act interleave + epilogue shuffle), W2 [128, 6144, 768] (shuffled
  rows), 128x4-interleaved E4M3 block scales per 128-row tile and 512-wide K
  step; one alpha per expert and GEMM (gate == up);
- one block-FP8 shared expert (SGLang's ``FP8_PB_WO`` DeepGEMM linears): gate /
  up [3072, 6144] and down [6144, 1536] E4M3 with a power-of-two scale per 128 x
  128 block, their inputs quantized per token and 128 columns with UE8M0
  scales; run as MXFP8 block-scaled MMAs (``_setup.mx_weight_scales``).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. router partials: 128 experts x one of 16 K chunks of 384 (16 tasks);
  2. input quant per (token, 128 columns): the routed experts' NVFP4 copy and
     the shared expert's FP8 copy (UE8M0 per 128 columns, as MXFP8 bytes per 32);
  3. routing, one token a task (padding rows pick no experts): the 16 partials
     summed in order, softmax, top 4 over 128 lanes (two picks a reduction),
     the picks also as a bitmap of 4 int32 words (``token_experts``);
  4. shared gate / up: 128-row tiles x 4 K chunks of 1536 (96 tasks), FP32
     partials;
  5. routed W13 per (128-row tile, distinct-expert slot j): the window's j-th
     distinct expert (ascending), full K, SwiGLU and the NVFP4 activation of
     its 64 intermediates for every window token; slots past the distinct
     count find none;
  6. shared activation per (token, 128 intermediates): the partials summed in
     chunk order, BF16 gate / up, SiLU(gate) * up in BF16, FP8 (UE8M0 per 128);
  7. shared down: 128-row tiles over the full K (1536) -> shared output (BF16);
  8. routed W2 per (part of 2 tiles of 128 rows, slot j): K = 1536 in 3 steps
     of 512, each row stored at its hidden column in the row of each token's
     pick, in a part-major scratch [part, pick, token, 256];
  9. combine per part: each token's 4 pick rows weighted in pick order (BF16
     weights, as FlashInfer packs them) plus the shared output -> this rank's
     partial in symmetric memory;
  10-11. the ranks' partials summed in rank order plus the residual (the
     residual output, BF16), then the next layer's input RMSNorm.

Every split sum is in a fixed order and the all-reduce in rank order (no float
atomics): deterministic run to run.

``correctness_check()`` compares every rank with the torch reference on synthetic
weights; ``main()`` runs it, then times the kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_moe_tp4.py [--check]

(``--nproc-per-node=1`` runs the same at world 1.)
"""

from __future__ import annotations

import functools
import operator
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
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import nvfp4_pairs
from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import swiglu_nvfp4
from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import up_gate
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4._setup import NORM_EPS
import torch
import torch.distributed as dist

import helion
import helion.language as hl


def lanes(tokens: int) -> int:
    """The window's token lanes, a power of two from 8 (2 requests of 4 rows) to
    256: the routing's rows and (token-dense, up to 64) the routed GEMMs' token
    columns (one task a weight tile over every row)."""
    assert tokens <= 256
    return max(8, 1 << (tokens - 1).bit_length())


# the MXFP8 MMAs' fewest token columns (block-scaled e4m3 MMAs take N >= 16)
MX_ROWS = 16
# the shared expert's token columns a task (past 64 rows: row blocks of 64, the
# ring slot's operand)
SHARED_ROW_BLOCK = 64

TOP_K = 4
ROUTE_LANES = 128  # the routing's expert lanes (128 experts)
WORDS = ROUTE_LANES // 32  # int32 words of a token's expert bitmap
ROUTER_CHUNKS = 16  # the router's K splits
SHARED_CHUNKS = 4  # the shared gate / up K splits
W2_PART_TILES = 2  # routed W2: 128-row tiles per task


def mx_rows(tokens: int) -> int:
    """The shared expert's MXFP8 token columns: the lanes, at least ``MX_ROWS``."""
    return max(MX_ROWS, lanes(tokens))


def slots(tokens: int) -> int:
    """The routed GEMMs' distinct-expert slots: every pick, at most every expert."""
    return min(tokens * TOP_K, ROUTE_LANES)


CHUNK = 16
# Past PACK_ABOVE tokens the routed GEMMs run on chunks of 16 picking tokens (at
# 64 tokens token-dense GEMMs stream as fast without the packing's head).
PACK_ABOVE = int(os.environ.get("ML4_MOE_PACK_ABOVE", "64"))


def packed(tokens: int) -> bool:
    """Whether the routed GEMMs run on chunks of 16 picking tokens (the kernel
    follows its scratch: ``slot_count`` of more than one slot)."""
    return tokens > max(PACK_ABOVE, CHUNK)


def chunk_slots(tokens: int) -> int:
    """The routed GEMMs' chunk slots when packed (else 1, unused): at most
    sum over experts of ceil(n_e / 16) with sum n_e = 4 T over at most
    min(4 T, 128) experts, i.e. (4 T + 15 min(4 T, 128)) / 16 rounded up."""
    if not packed(tokens):
        return 1
    picks = tokens * TOP_K
    return (picks + 15 * min(picks, ROUTE_LANES) + 15) // CHUNK


def _expert_of(words, counts, before, j):
    """Expert of the j-th set bit (ascending) of a bitmap of 4 words (word w's
    bit b is expert 32 w + b), given each word's popcount and exclusive prefix
    count (``qwen3_5_moe_tp4._common.expert_of`` over 4 words)."""
    hit = (before <= j) & (before + counts > j)
    word = hl.reduce(operator.or_, torch.where(hit, words, 0), dim=0)
    word_index = torch.sum(torch.where(hit, hl.arange(4), 0))
    rank = j - torch.sum(torch.where(hit, before, 0))
    bits = hl.arange(32).to(torch.int32)
    upto = popcount(word & ((2 << bits) - 1))
    return word_index * 32 + torch.sum((upto <= rank).to(torch.int32))


def route_softmax(logits, live, experts, routed_scale):
    """A token's top 4 from its FP32 router logits [128]: FP32 softmax (max
    subtracted), the largest probabilities (one sort network over their bits,
    which order like the values: probabilities are >= 0; largest first, ties to
    the lower expert), renormalized over their sum + 1e-20, times
    ``routed_scale``. Returns the ids in pick order (``experts`` where ``live``
    fails), the FP32 weights and the picks as a bitmap of 4 int32 words (bit b
    of word w: expert 32 w + b)."""
    lanes = 128
    m = torch.amax(logits)
    e = torch.exp(logits - m)
    probs = e / torch.sum(e)
    indices = hl.arange(lanes).to(torch.int32)
    ids = torch.topk(probs.view(torch.int32), 4).indices.to(torch.int32)
    weights = torch.sum(
        torch.where(indices[None, :] == ids[:, None], probs[None, :], 0.0), dim=1
    )
    total = torch.sum(weights) + 1e-20
    ids = torch.where(live, ids, experts)
    words = hl.arange(4)
    union = torch.sum(
        torch.where(
            ((ids >> 5)[None, :] == words[:, None]) & live[None, :],
            1 << (ids & 31)[None, :],
            0,
        ),
        dim=1,
    )
    return ids, weights / total * routed_scale, union


def fp8_ue8m0_groups(v):
    """SGLang's per-token-group FP8 quant of [R, G, 128] FP32 groups with UE8M0
    scales: the E4M3 values and each group's E8M0 exponent byte [R, G] (the
    scale 2^ceil(log2(max(amax, 1e-10) / 448)))."""
    amax = torch.clamp(torch.amax(torch.abs(v), dim=-1), min=1e-10)
    raw = amax * (1.0 / 448.0)
    # ceil to a power of two: round the bits up to the next exponent
    exponent = ((raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000) >> 23
    scale = (exponent << 23).view(torch.float32)
    q = torch.clamp(v / torch.unsqueeze(scale, 2), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    return q, exponent.to(torch.uint8)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def ml4_moe_tp4(
    x,  # [T, 6144] bf16: the FFN input (post-attention RMSNorm output), plain loads
    xr,  # [T, 16, 384] bf16: the same rows as the router's K chunks (a distinct view)
    router_weight,  # [128, 16, 384] bf16
    w13,  # [128, 3072, 3072] uint8 (trtllm-gen layout)
    w13_scale,  # [128, 24 * 12, 16, 256] e4m3 (per 128-row tile and K step)
    w2,  # [128, 6144, 768] uint8 (trtllm-gen layout)
    w2_scale,  # [128, 48, 3, 16, 256] e4m3 (per 128-row tile and K step)
    alpha1,  # [128] fp32: GEMM1 alpha (gate == up)
    alpha2,  # [128] fp32: GEMM2 alpha
    sw13,  # [3072, 6144] e4m3: shared gate [0, 1536) | up [1536, 3072)
    sw13_mx,  # [24, 24, 8, 128] uint8: its E8M0 scale bytes per (row, 32 columns)
    sw2,  # [6144, 1536] e4m3: shared down
    sw2_mx,  # [48, 6, 8, 128] uint8
    scales,  # [2] fp32: routed input global scale, routed activation global scale
    # scratch
    router_partials,  # [L, 16, 128] fp32 (L = lanes(T): 8 or 16)
    input_q,  # [T, 3072] uint8: routed NVFP4 input
    input_scale,  # [T, 384] e4m3
    xq8,  # [M, 6144] e4m3: the shared expert's FP8 input (M = mx_rows(T); rows
    # past T stay 0)
    xs8,  # [24, 8, M] uint8: its E8M0 bytes per (row, 32 columns), a K step's
    # [M rows, 8 groups] row-major; read as [M / B, 8, B] boxes (B = min(M, 64)
    # rows: a block's [B, 8] bytes as one tensor-descriptor box)
    topk_ids,  # [L, 4] int32
    topk_weights,  # [L, 4] fp32
    token_experts,  # [L, 4] int32
    shared_partials,  # [4, M, 3072] fp32
    sact_q,  # [M, 1536] e4m3: the shared down's FP8 input (rows past T stay 0)
    sact_s,  # [6, 8, M] uint8 (as xs8)
    activation_q,  # [S, T, 768] uint8: slot j = the j-th distinct expert (S =
    # slots(T) = min(4 T, 128)); packed [C, 16, 768]: slot j = the j-th
    # chunk of 16 picking tokens of an expert (C = chunk_slots(T))
    activation_scale,  # [S, T, 96] e4m3 (packed [C, 16, 96])
    # packed the routed-token chunks (else [1]-row placeholders):
    slot_expert,  # [C] int32: each chunk slot's expert
    slot_chunk,  # [C] int32: its chunk of the expert's picking tokens
    slot_count,  # [C] int32: its tokens (0: no chunk)
    stage_rows,  # [128, L] int32: per (expert, position among its picking tokens,
    # ascending) the pick's routed row (pick k of token t: k T + t)
    packed_q,  # [128, L, 3072] uint8: per (expert, position) the token's NVFP4
    # input row (a chunk: 16 consecutive positions; past the count stale, those
    # columns are never stored)
    packed_scale,  # [128, L, 384] e4m3
    routed_output,  # [24, 4, T, 256] bf16: each pick's W2 row, by (part, pick)
    shared_output,  # [T, 6144] bf16
    symmetric_partial,  # [T, 6144] bf16 symmetric memory: this rank's MoE partial
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16: the next layer's input_layernorm
    norm_partial,  # [L, 6] fp32 scratch (past 16 tokens [L, 3])
    norm_input,  # [T, 6144] fp32 scratch
    output,  # [T, 6144] bf16 out: the next layer's attention input
    residual_output,  # [T, 6144] bf16 out
    group_name: hl.ProcessGroupName,
    # True: the previous kernel (ml4_attn_out_tp4's route) wrote the picks and the
    # quantized inputs (topk_ids .. xs8): the router, quant and routing roots run empty
    prerouted: hl.constexpr = False,
) -> None:
    tokens, hidden = x.shape
    experts = w13.size(0)
    twice_intermediate, packed_hidden = w13.shape[1:]
    intermediate = twice_intermediate // 2
    packed_intermediate = intermediate // 2
    hidden_groups = hidden // 16
    router_chunks, router_k = xr.shape[1:]
    shared_twice = sw13.size(0)
    shared_intermediate = shared_twice // 2
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    top_k = 4
    padded_rows = max(8, 1 << (tokens - 1).bit_length())  # lanes(tokens)
    mx_rows = xq8.size(0)
    shared_chunks = 4
    w2_part_tiles = 2
    assert experts == 128 and topk_ids.size(1) == top_k
    assert token_experts.size(1) == 4 and tokens <= padded_rows <= mx_rows
    assert router_partials.size() == (padded_rows, router_chunks, 128)
    slots = min(tokens * top_k, experts)
    # Packed (``packed(T)``: the scratch's chunk slots): the routed GEMMs run per
    # chunk of 16 tokens that picked an expert (their input rows packed: one TMA
    # box), not per expert over every token (whose token operand grows past the
    # ring's shared memory).
    chunk = 16
    chunk_grid = slot_count.size(0)
    packed = 1 - 1 // chunk_grid
    lane_n = chunk if packed else tokens
    lane_block = chunk if packed else padded_rows
    slot_n = chunk_grid if packed else slots
    # Routed K steps of 512 FP4 values: 256 packed bytes and 32 scales per row.
    w13_steps = packed_hidden // 256
    w13_tiles = twice_intermediate // 128
    w2_steps = packed_intermediate // 256
    w2_tiles = hidden // 128
    w2_parts = w2_tiles // w2_part_tiles
    part_columns = w2_part_tiles * 128
    assert routed_output.size() == (w2_parts, top_k, tokens, part_columns)
    w13_view = w13.view(experts, twice_intermediate, w13_steps, 256)
    w2_rows = w2.view(experts, w2_tiles, 128, w2_steps, 256)
    input_q_groups = input_q.view(tokens, hidden_groups, 8)
    input_q_steps = input_q.view(tokens, w13_steps, 256)
    input_scale_steps = input_scale.view(tokens, w13_steps, 32)
    activation_q_groups = activation_q.view(slot_n, lane_n, w13_tiles, 4, 8)
    activation_scale_groups = activation_scale.view(slot_n, lane_n, w13_tiles, 4)
    activation_q_steps = activation_q.view(slot_n, lane_n, w2_steps, 256)
    activation_scale_steps = activation_scale.view(slot_n, lane_n, w2_steps, 32)
    stage_lanes = stage_rows.size(1)
    stage_rows_flat = stage_rows.view(stage_rows.size(0) * stage_lanes)
    # (a chunk = 16 consecutive positions of an expert: row e L / 16 + chunk)
    stage_chunks = packed_q.size(0) * stage_lanes // chunk
    packed_q_steps = packed_q.view(stage_chunks, chunk, w13_steps, 256)
    packed_scale_steps = packed_scale.view(stage_chunks, chunk, w13_steps, 32)
    # the plan / pack roots' token row blocks (a [64, 128] bit matrix a block)
    row_block = min(padded_rows, 64)
    row_blocks = padded_rows // row_block
    routed_rows = routed_output.view(w2_parts, top_k * tokens, part_columns)
    # Shared expert: FP8 K steps of 256 values (8 E8M0 bytes per row).
    s_steps = hidden // 256
    s_chunk_steps = s_steps // shared_chunks
    s_tiles = shared_twice // 128
    sw13_view = sw13.view(shared_twice, s_steps, 256)
    srb = min(mx_rows, 64)  # SHARED_ROW_BLOCK
    xq8_steps = xq8.view(mx_rows, s_steps, 256)
    xs8_flat = xs8.view(s_steps * mx_rows * 8)
    xs8_blocks = xs8.view(s_steps, mx_rows // srb, 8, srb)
    sd_steps = shared_intermediate // 256
    sw2_view = sw2.view(hidden, sd_steps, 256)
    sact_q_steps = sact_q.view(mx_rows, sd_steps, 256)
    sact_s_groups = sact_s.view(sd_steps, mx_rows, 8)
    sact_s_blocks = sact_s.view(sd_steps, mx_rows // srb, 8, srb)
    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )
    # the all-reduce / norm columns a task (1024; past 16 tokens 2048: fewer waves)
    communication_n = hidden // norm_partial.size(1)
    # past 16 tokens 16 combine rows and 4 shared-activation rows a task
    wide = 1 - 1 // (1 + tokens // 17)
    combine_rows = 8 + 8 * wide
    sa_rows = 1 + 3 * wide

    # The shared expert's FP8 weights toward L2 before the grid wait (about 28 MB a
    # rank: they stream under the previous kernel's all-reduce and norm, which read
    # none of them; the shared gate / up lead the routed W13 below).
    for pws_r in hl.tile(shared_twice, block_size=64):
        hl.prefetch(sw13, [pws_r, slice(None)])
    for pwd_r in hl.tile(hidden, block_size=128):
        hl.prefetch(sw2, [pwd_r, slice(None)])
    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # 1. router partials: 128 experts x one K chunk
    for rt_e, rt_c, rt_t in hl.tile(
        [experts, router_chunks, tokens], block_size=[128, 1, 16]
    ):
        if not prerouted:
            rt_acc = hl.zeros([rt_e, rt_t], dtype=torch.float32)
            for rt_k in hl.tile(router_k, block_size=128):
                rt_acc = hl.dot(
                    router_weight[rt_e, rt_c.begin, rt_k],
                    xr[rt_t, rt_c.begin, rt_k].T,
                    acc=rt_acc,
                )
            router_partials[rt_t, rt_c, rt_e] = rt_acc.T[:, None, :]

    # 2. the input's copies per (token, 1024 columns): the routed experts' NVFP4
    # (64 groups of 16) and the shared expert's FP8 (UE8M0 per 128 columns, its
    # E8M0 byte repeated for the block-scaled MMA's 4 groups of 32)
    for qt_row, qt_grp in hl.tile([tokens, hidden_groups], block_size=[1, 64]):
        if not prerouted:
            qt_lane = hl.arange(8)[None, :]
            qt_offsets = qt_grp.index[:, None] * 16
            qt_low = x[qt_row, qt_offsets + qt_lane * 2].to(torch.float32)
            qt_high = x[qt_row, qt_offsets + qt_lane * 2 + 1].to(torch.float32)
            qt_amax = torch.maximum(
                torch.amax(torch.abs(qt_low), dim=-1),
                torch.amax(torch.abs(qt_high), dim=-1),
            )
            qt_q, qt_bs = nvfp4_pairs(qt_low, qt_high, qt_amax, hl.load(scales, [0]))
            input_q_groups[qt_row, qt_grp, :] = qt_q
            input_scale[qt_row, qt_grp] = qt_bs
            # the same 1024 columns as FP8 (8 UE8M0 groups)
            qt_cols = qt_grp.begin * 16 + hl.arange(1024)
            qt_v = x[qt_row.begin, qt_cols].to(torch.float32)
            qt_q8, qt_e8 = fp8_ue8m0_groups(qt_v.reshape(1, 8, 128))
            xq8[qt_row.begin, qt_cols] = qt_q8.reshape(1024)
            # each group's byte for the MMA's 4 groups of 32: the 4 K steps' 8 bytes
            qt_bytes = (
                qt_e8.reshape(4, 2)[:, :, None] + hl.zeros([4, 2, 4], dtype=torch.uint8)
            ).reshape(4, 8)
            hl.store(
                xs8_flat,
                [
                    (qt_grp.begin // 16 + hl.arange(4))[:, None] * (mx_rows * 8)
                    + qt_row.begin * 8
                    + hl.arange(8)[None, :]
                ],
                qt_bytes,
            )

    # 3. routing, one token a task (padding rows pick no experts)
    for rk_t in hl.tile(padded_rows, block_size=1):
        if not prerouted:
            rk_tok = rk_t.begin
            rk_e = hl.arange(128)
            rk_c = hl.arange(router_chunks)
            rk_p = hl.load(
                router_partials,
                [rk_tok + rk_c[:, None] * 0, rk_c[:, None], rk_e[None, :]],
            )
            rk_id, rk_w, rk_u = route_softmax(
                torch.sum(rk_p, dim=0),
                hl.arange(top_k) * 0 + rk_tok < tokens,
                experts,
                1.0,  # the routed scaling factor
            )
            topk_ids[rk_t, :] = rk_id[None, :]
            topk_weights[rk_t, :] = rk_w[None, :]
            token_experts[rk_t, :] = rk_u[None, :]

    # 3b. (packed) the chunk slots (one task): the experts in ascending order,
    # each ceil(n / 16) chunks of its n picking tokens; per slot its expert, chunk
    # and count (the slots past the last chunk count 0)
    for pl_t in hl.tile(1, block_size=1):
        if packed:
            pl_e = hl.arange(128)
            pl_n = hl.zeros([128], dtype=torch.int32)
            for pl_rb in hl.static_range(row_blocks):
                pl_rows = pl_rb * row_block + hl.arange(row_block)
                pl_words = hl.load(
                    token_experts, [pl_rows[:, None], (pl_e // 32)[None, :]]
                )
                pl_bit = (
                    ((pl_words & (1 << (pl_e % 32))[None, :]) != 0)
                    & (pl_rows < tokens)[:, None]
                ).to(torch.int32)
                pl_n = pl_n + torch.sum(pl_bit, dim=0).to(torch.int32)
            pl_chunks = (pl_n + 15) // 16
            pl_start = hl.cumsum(pl_chunks, dim=0) - pl_chunks
            pl_c = hl.arange(padded_rows // 16)
            pl_slot = pl_start[:, None] + pl_c[None, :] + pl_t.begin
            pl_live = pl_c[None, :] < pl_chunks[:, None]
            hl.store(
                slot_expert,
                [pl_slot],
                (pl_e[:, None] + pl_c[None, :] * 0).to(torch.int32),
                extra_mask=pl_live,
            )
            hl.store(
                slot_chunk,
                [pl_slot],
                (pl_c[None, :] + pl_e[:, None] * 0).to(torch.int32),
                extra_mask=pl_live,
            )
            hl.store(
                slot_count,
                [pl_slot],
                torch.clamp(pl_n[:, None] - 16 * pl_c[None, :], 0, 16).to(torch.int32),
                extra_mask=pl_live,
            )
            pl_rest = hl.arange(256)
            pl_total = torch.sum(pl_chunks)
            hl.store(
                slot_count,
                [pl_rest],
                (pl_rest * 0).to(torch.int32),
                extra_mask=(pl_rest >= pl_total) & (pl_rest < chunk_grid),
            )

    # 3c. (packed) per token: its position among each of its experts' picking
    # tokens (ascending), its NVFP4 input row staged at each (expert, position)
    # and the pick's routed row
    for pk_t in hl.tile(tokens, block_size=1):
        if packed:
            pk_tok = pk_t.begin
            pk_k = hl.arange(top_k)
            pk_ids = topk_ids[pk_tok, :]
            pk_pos = hl.zeros([top_k], dtype=torch.int32)
            for pk_rb in hl.static_range(row_blocks):
                pk_rows = pk_rb * row_block + hl.arange(row_block)
                pk_words = hl.load(
                    token_experts, [pk_rows[:, None], hl.arange(4)[None, :]]
                )
                for pk_j in hl.static_range(4):  # top_k picks
                    pk_ej = torch.sum(torch.where(pk_k == pk_j, pk_ids, 0))
                    pk_word = torch.sum(
                        torch.where(hl.arange(4)[None, :] == pk_ej // 32, pk_words, 0),
                        dim=1,
                    )
                    pk_bit = ((pk_word & (1 << (pk_ej % 32))) != 0) & (pk_rows < pk_tok)
                    pk_pos = pk_pos + torch.where(
                        pk_k == pk_j, torch.sum(pk_bit.to(torch.int32)), 0
                    ).to(torch.int32)
            # the row whole (one load each, masked to pow2 widths), then its copies
            pk_cols = hl.arange(4096)
            pk_cm = pk_cols < packed_hidden
            pk_q = hl.load(input_q, [pk_tok, pk_cols], extra_mask=pk_cm)
            pk_gcols = hl.arange(512)
            pk_gm = pk_gcols < hidden_groups
            pk_s = hl.load(input_scale, [pk_tok, pk_gcols], extra_mask=pk_gm)
            for pk_i in hl.static_range(4):  # top_k picks
                pk_ei = torch.sum(torch.where(pk_k == pk_i, pk_ids, 0))
                pk_pi = torch.sum(torch.where(pk_k == pk_i, pk_pos, 0))
                hl.store(packed_q, [pk_ei, pk_pi, pk_cols], pk_q, extra_mask=pk_cm)
                hl.store(packed_scale, [pk_ei, pk_pi, pk_gcols], pk_s, extra_mask=pk_gm)
            hl.store(
                stage_rows_flat,
                [pk_ids * stage_lanes + pk_pos],
                (pk_k * tokens + pk_tok).to(torch.int32),
            )

    # 4. shared gate / up: FP32 partials of K chunks (MXFP8 MMAs)
    # (per row block of 64 past 64 rows)
    for sg_tile, sg_c, sg_r in hl.tile(
        [s_tiles, shared_chunks, mx_rows], block_size=[1, 1, srb]
    ):
        sg_acc = hl.zeros([128, sg_r], dtype=torch.float32)
        for sg_s in hl.tile(s_chunk_steps, block_size=1):
            sg_step = sg_c.begin * s_chunk_steps + sg_s.begin
            sg_acc = hl.dot_scaled(
                sw13_view[sg_tile.begin * 128 + hl.arange(128), sg_step, :],
                _scale_tile(sw13_mx[sg_tile.begin, sg_step, :, :], 2),
                "e4m3",
                xq8_steps[sg_r, sg_step, :].permute(1, 0),
                xs8_blocks[sg_step, sg_r.begin // srb, :, :].reshape(srb, 8),
                "e4m3",
                acc=sg_acc,
                out_dtype=torch.float32,
            )
        shared_partials[sg_c.begin, sg_r, sg_tile.begin * 128 + hl.arange(128)] = (
            sg_acc.permute(1, 0)
        )

    # 6. shared activation per (token, 128 intermediates): the gate / up
    # partials in chunk order, BF16 (DeepGEMM's output), SiLU(gate) * up in BF16
    # (SiluAndMul), FP8 with a UE8M0 scale per 128 (the down's input quant)
    for sa_t, sa_j in hl.tile([tokens, shared_intermediate], block_size=[sa_rows, 128]):
        if sa_rows == 1:
            sa_gate = hl.zeros([sa_j], dtype=torch.float32)
            sa_up = hl.zeros([sa_j], dtype=torch.float32)
            for sa_c in hl.static_range(4):  # shared_chunks, in order
                sa_gate = sa_gate + shared_partials[sa_c, sa_t.begin, sa_j]
                sa_up = (
                    sa_up
                    + shared_partials[
                        sa_c, sa_t.begin, sa_j.index + shared_intermediate
                    ]
                )
            sa_g16 = sa_gate.to(torch.bfloat16).to(torch.float32)
            sa_u16 = sa_up.to(torch.bfloat16).to(torch.float32)
            sa_act = (sa_g16 * torch.sigmoid(sa_g16) * sa_u16).to(torch.bfloat16)
            sa_q8, sa_e8 = fp8_ue8m0_groups(sa_act.to(torch.float32).reshape(1, 1, 128))
            sact_q[sa_t.begin, sa_j] = sa_q8.reshape(128)
            sa_group = sa_j.begin // 128
            hl.store(
                sact_s_groups,
                [sa_group // 2, sa_t.begin, (sa_group % 2) * 4 + hl.arange(4)],
                sa_e8.reshape(1) + hl.zeros([4], dtype=torch.uint8),
            )
        else:
            sa_rgate = hl.zeros([sa_t, sa_j], dtype=torch.float32)
            sa_rup = hl.zeros([sa_t, sa_j], dtype=torch.float32)
            for sa_rc in hl.static_range(4):  # shared_chunks, in order
                sa_rgate = sa_rgate + shared_partials[sa_rc, sa_t, sa_j]
                sa_rup = sa_rup + hl.load(
                    shared_partials,
                    [
                        sa_rc,
                        sa_t.index[:, None],
                        (sa_j.index + shared_intermediate)[None, :],
                    ],
                )
            sa_rg16 = sa_rgate.to(torch.bfloat16).to(torch.float32)
            sa_ru16 = sa_rup.to(torch.bfloat16).to(torch.float32)
            sa_ract = (sa_rg16 * torch.sigmoid(sa_rg16) * sa_ru16).to(torch.bfloat16)
            sa_rq8, sa_re8 = fp8_ue8m0_groups(
                sa_ract.to(torch.float32).reshape(sa_rows, 1, 128)
            )
            sact_q[sa_t, sa_j] = sa_rq8.reshape(sa_rows, 128)
            sa_rgroup = sa_j.begin // 128
            hl.store(
                sact_s_groups,
                [
                    sa_rgroup // 2,
                    sa_t.index[:, None],
                    ((sa_rgroup % 2) * 4 + hl.arange(4))[None, :],
                ],
                sa_re8.reshape(sa_rows, 1) + hl.zeros([sa_t, 4], dtype=torch.uint8),
            )

    # 5. routed W13 per (row tile, distinct expert): the window's j-th distinct
    # expert (ascending ids), one 128-row tile over the full K, then SwiGLU and
    # the NVFP4 activation of its 64 intermediates for every window token.
    # Tiles first: an expert's tiles go to different workers, the live slots
    # lead.
    # (Packed per (row tile, chunk slot) over the chunk's packed rows.)
    for p_tile, p_t, p_j in hl.tile(
        [w13_tiles, lane_n, slot_n], block_size=[1, lane_block, 1]
    ):
        if packed:
            p_gs = hl.load(scales, [1])
            if hl.load(slot_count, [p_j.begin]) > 0:
                p_expert = hl.load(slot_expert, [p_j.begin])
                p_row = p_expert * (stage_lanes // chunk) + hl.load(
                    slot_chunk, [p_j.begin]
                )
                p_alpha = alpha1[p_expert]
                p_acc = hl.zeros([128, p_t], dtype=torch.float32)
                for p_s in hl.tile(w13_steps, block_size=1):
                    p_acc = hl.dot_scaled(
                        w13_view[
                            p_expert, p_tile.begin * 128 + hl.arange(128), p_s.begin, :
                        ],
                        scale_tile(
                            w13_scale[
                                p_expert, p_tile.begin * w13_steps + p_s.begin, :, :
                            ]
                        ),
                        "e2m1",
                        packed_q_steps[p_row, p_t, p_s.begin, :].T,
                        packed_scale_steps[p_row, p_t, p_s.begin, :],
                        "e2m1",
                        acc=p_acc,
                        out_dtype=torch.float32,
                    )
                p_up, p_gate = up_gate(p_acc)
                p_packed, p_bs = swiglu_nvfp4(p_up * p_alpha, p_gate * p_alpha, p_gs)
                activation_q_groups[p_j.begin, p_t, p_tile.begin, :, :] = p_packed
                activation_scale_groups[p_j.begin, p_t, p_tile.begin, :] = p_bs
        else:
            p_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
            p_counts = popcount(p_words)
            p_before = hl.cumsum(p_counts, dim=0) - p_counts
            p_distinct = torch.sum(p_counts)
            p_gs = hl.load(scales, [1])
            if p_j.begin < p_distinct:
                p_expert = _expert_of(p_words, p_counts, p_before, p_j.begin)
                p_alpha = alpha1[p_expert]
                p_acc = hl.zeros([128, p_t], dtype=torch.float32)
                for p_s in hl.tile(w13_steps, block_size=1):
                    p_acc = hl.dot_scaled(
                        w13_view[
                            p_expert, p_tile.begin * 128 + hl.arange(128), p_s.begin, :
                        ],
                        scale_tile(
                            w13_scale[
                                p_expert, p_tile.begin * w13_steps + p_s.begin, :, :
                            ]
                        ),
                        "e2m1",
                        input_q_steps[p_t, p_s.begin, :].T,
                        input_scale_steps[p_t, p_s.begin, :],
                        "e2m1",
                        acc=p_acc,
                        out_dtype=torch.float32,
                    )
                p_up, p_gate = up_gate(p_acc)
                p_packed, p_bs = swiglu_nvfp4(p_up * p_alpha, p_gate * p_alpha, p_gs)
                activation_q_groups[p_j.begin, p_t, p_tile.begin, :, :] = p_packed
                activation_scale_groups[p_j.begin, p_t, p_tile.begin, :] = p_bs

    # 7. shared down: 128-row tiles over the full K -> the shared output (BF16)
    # (after W13 in source order: its first wave on the workers W13 leaves first,
    # its input long ready)
    # (per row block of 64 past 64 rows)
    for sd_tile, sd_r in hl.tile([w2_tiles, mx_rows], block_size=[1, srb]):
        sd_acc = hl.zeros([128, sd_r], dtype=torch.float32)
        for sd_s in hl.tile(sd_steps, block_size=1):
            sd_acc = hl.dot_scaled(
                sw2_view[sd_tile.begin * 128 + hl.arange(128), sd_s.begin, :],
                _scale_tile(sw2_mx[sd_tile.begin, sd_s.begin, :, :], 2),
                "e4m3",
                sact_q_steps[sd_r, sd_s.begin, :].permute(1, 0),
                sact_s_blocks[sd_s.begin, sd_r.begin // srb, :, :].reshape(srb, 8),
                "e4m3",
                acc=sd_acc,
                out_dtype=torch.float32,
            )
        sd_rows = sd_acc.permute(1, 0).to(torch.bfloat16)
        hl.store(
            shared_output,
            [
                sd_r.index[:, None],
                (sd_tile.begin * 128 + hl.arange(128))[None, :],
            ],
            sd_rows,
            extra_mask=(sd_r.index < tokens)[:, None],
        )

    # 8. routed W2 per (part, distinct expert): 128-row tiles of 3 K steps for
    # every window token that picked the expert, stored in the token's row of
    # its pick (physical row b*32 + 8 c + m holds hidden b*32 + 4 m + c).
    # (Packed per (part, chunk slot): the chunk's tokens' rows.)
    for q_part, q_t, q_j in hl.tile(
        [w2_parts, lane_n, slot_n], block_size=[1, lane_block, 1]
    ):
        if packed:
            q_count = hl.load(slot_count, [q_j.begin])
            if q_count > 0:
                q_expert = hl.load(slot_expert, [q_j.begin])
                q_row = hl.load(
                    stage_rows,
                    [q_expert, hl.load(slot_chunk, [q_j.begin]) * chunk + q_t.index],
                )
                q_live = q_t.index < q_count
                q_alpha = alpha2[q_expert]
                for q_n in hl.tile(w2_part_tiles, block_size=1):
                    q_row_tile = q_part.begin * w2_part_tiles + q_n.begin
                    q_acc = hl.zeros([128, q_t], dtype=torch.float32)
                    for q_s in hl.tile(w2_steps, block_size=1):
                        q_acc = hl.dot_scaled(
                            w2_rows[q_expert, q_row_tile, :, q_s.begin, :],
                            scale_tile(w2_scale[q_expert, q_row_tile, q_s.begin, :, :]),
                            "e2m1",
                            activation_q_steps[q_j.begin, q_t, q_s.begin, :].T,
                            activation_scale_steps[q_j.begin, q_t, q_s.begin, :],
                            "e2m1",
                            acc=q_acc,
                            out_dtype=torch.float32,
                        )
                    q_values = (q_acc.T * q_alpha).to(torch.bfloat16)
                    q_phys = hl.arange(128)
                    q_hidden = (
                        (q_phys // 32) * 32 + (q_phys % 8) * 4 + (q_phys % 32) // 8
                    )
                    hl.store(
                        routed_rows,
                        [
                            q_part.begin,
                            q_row[:, None],
                            (q_n.begin * 128 + q_hidden)[None, :],
                        ],
                        q_values,
                        extra_mask=q_live[:, None],
                    )
        else:
            q_words = hl.reduce(operator.or_, token_experts[:, :], dim=0)
            q_counts = popcount(q_words)
            q_before = hl.cumsum(q_counts, dim=0) - q_counts
            q_distinct = torch.sum(q_counts)
            if q_j.begin < q_distinct:
                q_expert = _expert_of(q_words, q_counts, q_before, q_j.begin)
                q_alpha = alpha2[q_expert]
                q_hits = topk_ids[q_t, :] == q_expert
                q_where = torch.sum(
                    torch.where(q_hits, hl.arange(top_k)[None, :], 0), dim=1
                )
                q_used = (torch.sum(q_hits.to(torch.int32), dim=1) > 0) & (
                    q_t.index < tokens
                )
                for q_n in hl.tile(w2_part_tiles, block_size=1):
                    q_row_tile = q_part.begin * w2_part_tiles + q_n.begin
                    q_acc = hl.zeros([128, q_t], dtype=torch.float32)
                    for q_s in hl.tile(w2_steps, block_size=1):
                        q_acc = hl.dot_scaled(
                            w2_rows[q_expert, q_row_tile, :, q_s.begin, :],
                            scale_tile(w2_scale[q_expert, q_row_tile, q_s.begin, :, :]),
                            "e2m1",
                            activation_q_steps[q_j.begin, q_t, q_s.begin, :].T,
                            activation_scale_steps[q_j.begin, q_t, q_s.begin, :],
                            "e2m1",
                            acc=q_acc,
                            out_dtype=torch.float32,
                        )
                    q_values = (q_acc.T * q_alpha).to(torch.bfloat16)
                    q_phys = hl.arange(128)
                    q_hidden = (
                        (q_phys // 32) * 32 + (q_phys % 8) * 4 + (q_phys % 32) // 8
                    )
                    hl.store(
                        routed_rows,
                        [
                            q_part.begin,
                            (q_where * tokens + q_t.index)[:, None],
                            (q_n.begin * 128 + q_hidden)[None, :],
                        ],
                        q_values,
                        extra_mask=q_used[:, None],
                    )

    # The tail's code toward L2 again: the experts' weight stream evicted it.
    hl.prefetch_code()
    # 9. combine per part (it waits for that part's W2 tasks only): each token's
    # pick rows weighted in pick order (BF16 weights) plus the shared output
    for c_t, c_n in hl.tile([tokens, hidden], block_size=[combine_rows, 256]):
        # the shared output first: it is ready long before the routed rows
        c_shared = shared_output[c_t, c_n].to(torch.float32)
        c_columns = c_n.index - c_n.begin
        c_routed = hl.zeros([c_t, c_n], dtype=torch.float32)
        for c_k in hl.static_range(4):  # top_k picks, in order
            c_w = topk_weights[c_t, c_k].to(torch.bfloat16).to(torch.float32)
            c_routed = c_routed + c_w[:, None] * routed_output[
                c_n.id, c_k, c_t, c_columns
            ].to(torch.float32)
        symmetric_partial[c_t, c_n] = (c_routed + c_shared).to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 10. each token's sum over ranks (in rank order), then the residual
    for comm_t, comm_n in hl.tile([tokens, hidden], block_size=[1, communication_n]):
        comm_token = comm_t.begin
        comm_residual = residual[comm_token, comm_n].to(torch.float32)
        comm_total = hl.zeros([comm_n], dtype=torch.float32)
        for remote_partial in remote_partials:
            comm_total = comm_total + remote_partial[comm_token, comm_n].to(
                torch.float32
            )
        comm_sum = comm_total + comm_residual
        residual_output[comm_token, comm_n] = comm_sum.to(torch.bfloat16)
        comm_sum = comm_sum.to(torch.bfloat16).to(torch.float32)
        norm_partial[comm_token, comm_n.id] = torch.sum(comm_sum * comm_sum)
        norm_input[comm_token, comm_n] = comm_sum
    # 11. the next layer's input RMSNorm
    for nm_t, nm_n in hl.tile([tokens, hidden], block_size=[1, communication_n]):
        nm_token = nm_t.begin
        # the weights first: they do not wait for the all-reduce
        nm_weights = norm_weight[nm_n].to(torch.float32)
        nm_scale = torch.rsqrt(torch.sum(norm_partial[nm_token, :]) / hidden + NORM_EPS)
        output[nm_token, nm_n] = (
            norm_input[nm_token, nm_n] * nm_scale * nm_weights
        ).to(torch.bfloat16)


# The dot operands streamed through the TMA ring; every other access is a
# pointer.
RING_LOADS = frozenset(
    [
        "router_weight",
        "xr",
        "w13_view",
        "w13_scale",
        "input_q_steps",
        "input_scale_steps",
        "w2_rows",
        "w2_scale",
        "activation_q_steps",
        "activation_scale_steps",
        "packed_q_steps",
        "packed_scale_steps",
        "sw13_view",
        "sw13_mx",
        "xq8_steps",
        "xs8_blocks",
        "sw2_view",
        "sw2_mx",
        "sact_q_steps",
        "sact_s_blocks",
    ]
)


def mk_config(bound) -> helion.Config:
    """The dot operands of ``RING_LOADS`` through the TMA ring, every other
    access by pointer; one persistent CTA per SM claiming tasks root by root;
    the ring roots and their loops warp-specialized; the all-reduce in band
    (Lamport). Every positional list is derived from the bound kernel. Ring slots:
    4, past 16 token lanes 3 (a slot's token operands grow with the lanes: four
    of 32 or 64 lanes overrun the shared memory)."""
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    tokens = int(bound.fake_args[0].size(0))
    # (Lamport for every in-band transport the binding has: a 256-row binding has
    # no Lamport candidate)
    inband = bound.config_spec.default_config().config.get(
        "cross_loop_inband_protocol", []
    )
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=4 if lanes(tokens) <= 16 or packed(tokens) else 3,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_inband_protocol=["lamport"] * len(inband),
    )


@functools.cache
def _staging(device: torch.device, lanes: int, hidden: int) -> dict[str, torch.Tensor]:
    """The packed mode's per-(expert, position) staging, shared by the windows of
    the same lanes (every launch rewrites what it reads)."""
    E = ROUTE_LANES
    return {
        "stage_rows": torch.zeros(E, lanes, dtype=torch.int32, device=device),
        "packed_q": torch.zeros(
            E, lanes, hidden // 2, dtype=torch.uint8, device=device
        ),
        "packed_scale": torch.zeros(
            E, lanes, hidden // 16, dtype=torch.float8_e4m3fn, device=device
        ),
    }


def _routed_scratch(
    z, device: torch.device, tokens: int, hidden: int, N: int
) -> dict[str, torch.Tensor]:
    """The routed GEMMs' activation slots and (packed) chunk tables."""
    u8, e4m3, i32 = torch.uint8, torch.float8_e4m3fn, torch.int32
    if not packed(tokens):
        return {
            "activation_q": z(slots(tokens), tokens, N // 2, dtype=u8),
            "activation_scale": z(slots(tokens), tokens, N // 16, dtype=e4m3),
            "slot_expert": z(1, dtype=i32),
            "slot_chunk": z(1, dtype=i32),
            "slot_count": z(1, dtype=i32),
            "stage_rows": z(1, CHUNK, dtype=i32),
            "packed_q": z(1, CHUNK, hidden // 2, dtype=u8),
            "packed_scale": z(1, CHUNK, hidden // 16, dtype=e4m3),
        }
    c = chunk_slots(tokens)
    return {
        "activation_q": z(c, CHUNK, N // 2, dtype=u8),
        "activation_scale": z(c, CHUNK, N // 16, dtype=e4m3),
        "slot_expert": z(c, dtype=i32),
        "slot_chunk": z(c, dtype=i32),
        "slot_count": z(c, dtype=i32),
        **_staging(device, lanes(tokens), hidden),
    }


@functools.cache
def scratch(device: torch.device, tokens: int, hidden: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch buffers on ``device``, one set for every call (the
    MXFP8 operands' rows past ``tokens`` stay zero: nothing writes them)."""
    f32, u8, e4m3 = torch.float32, torch.uint8, torch.float8_e4m3fn
    shape = _setup.MOE_SHAPE
    N, SI = shape.intermediate, shape.shared_intermediate

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    mx = mx_rows(tokens)
    parts = hidden // 128 // W2_PART_TILES
    return {
        "router_partials": z(lanes(tokens), ROUTER_CHUNKS, ROUTE_LANES),
        "input_q": z(tokens, hidden // 2, dtype=u8),
        "input_scale": z(tokens, hidden // 16, dtype=e4m3),
        "xq8": z(mx, hidden, dtype=e4m3),
        "xs8": z(hidden // 256, 8, mx, dtype=u8),
        "topk_ids": z(lanes(tokens), TOP_K, dtype=torch.int32),
        "topk_weights": z(lanes(tokens), TOP_K),
        "token_experts": z(lanes(tokens), WORDS, dtype=torch.int32),
        "shared_partials": z(SHARED_CHUNKS, mx, 2 * SI),
        "sact_q": z(mx, SI, dtype=e4m3),
        "sact_s": z(SI // 256, 8, mx, dtype=u8),
        **_routed_scratch(z, device, tokens, hidden, N),
        "routed_output": z(
            parts, TOP_K, tokens, W2_PART_TILES * 128, dtype=torch.bfloat16
        ),
        "shared_output": z(tokens, hidden, dtype=torch.bfloat16),
        "norm_partial": z(lanes(tokens), hidden // (1024 if tokens <= 16 else 2048)),
        "norm_input": z(tokens, hidden),
    }


SCRATCH_A = (
    "router_partials",
    "input_q",
    "input_scale",
    "xq8",
    "xs8",
    "topk_ids",
    "topk_weights",
    "token_experts",
    "shared_partials",
    "sact_q",
    "sact_s",
    "activation_q",
    "activation_scale",
    "slot_expert",
    "slot_chunk",
    "slot_count",
    "stage_rows",
    "packed_q",
    "packed_scale",
    "routed_output",
    "shared_output",
)


def kernel_args(
    x,
    weight_args,
    symmetric_partial,
    residual,
    norm_weight,
    out,
    group_name,
    prerouted=False,
):
    """``ml4_moe_tp4``'s arguments: the input ``x`` [T, 6144] (contiguous BF16, T
    <= 8; two views), the weights (``_setup.moe_kernel_weight_args``), the
    scratch (cached per device and T), the symmetric partial, the residual, the
    next layer's norm weight and ``out`` = (output, residual_output); ``prerouted``:
    the scratch already holds the picks and quantized inputs (ml4_attn_out_tp4's
    route)."""
    tokens, hidden = x.shape
    sc = scratch(x.device, tokens, hidden)
    xr = x.view(tokens, ROUTER_CHUNKS, hidden // ROUTER_CHUNKS)
    router, *rest = weight_args
    return (
        x,
        xr,
        router.view(router.size(0), ROUTER_CHUNKS, hidden // ROUTER_CHUNKS),
        *rest,
        *(sc[n] for n in SCRATCH_A),
        symmetric_partial,
        residual,
        norm_weight,
        sc["norm_partial"],
        sc["norm_input"],
        *out,
        group_name,
        prerouted,
    )


def compile_kernel(args: tuple):
    """``ml4_moe_tp4`` compiled for ``args`` (once per binding)."""
    return compiled(ml4_moe_tp4, mk_config, args)


# ---------------------------- check and timing (torch.distributed.run)

# The served verify windows: 4 rows a request (DSpark gamma 3 + 1), 1-16 requests.
TOKENS = tuple(
    int(t) for t in os.environ.get("TOKENS", "4,8,16,32,64,128,256").split(",")
)
# Distinct experts of a window per row count (uniform routing: ~15.3 at 4 rows,
# ~28 at 8, ~51 at 16, ~81 at 32, ~111 at 64; at most 4 a row).
DISTINCT = {
    4: (8, 13, 16),
    8: (16, 24, 32),
    16: (32, 48, 64),
    32: (48, 80, 112),
    64: (80, 112, 128),
}


def distinct_counts(tokens: int) -> tuple[int, ...]:
    """``DISTINCT``'s counts at ``tokens`` (else half and all of its picks)."""
    picks = min(4 * tokens, ROUTE_LANES)
    return DISTINCT.get(tokens, (picks // 2, picks))


def dense_activation(sc: dict, tokens: int, nd: int) -> tuple:
    """The routed activation as [nd, T, ...] per distinct expert (ascending):
    packed gathered from the chunk slots (absent picks stay 0)."""
    if not packed(tokens):
        return sc["activation_q"][:nd], sc["activation_scale"][:nd]
    experts = sorted({int(e) for e in sc["topk_ids"][:tokens].flatten()})
    rank = {e: j for j, e in enumerate(experts)}
    aq, as_ = sc["activation_q"], sc["activation_scale"]
    q = aq.new_zeros(nd, tokens, aq.size(-1))
    s = as_.new_zeros(nd, tokens, as_.size(-1))
    for c in range(aq.size(0)):
        n = int(sc["slot_count"][c])
        if n == 0:
            continue
        e, ch = int(sc["slot_expert"][c]), int(sc["slot_chunk"][c])
        j = rank[e]
        rows = sc["stage_rows"][e, 16 * ch : 16 * ch + n].long() % tokens
        q[j, rows] = aq[c, :n]
        s[j, rows] = as_[c, :n]
    return q, s


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank its own weights (``_setup.moe_weights``) and windows routed to
    ``DISTINCT`` experts: against ``_setup.moe_reference`` (each routed GEMM on the
    kernel's NVFP4 copies) the top-4 ids as sets, the NVFP4 copies, the shared
    output, this rank's partial, the residual output and the normed output
    (2e-2 relative RMS); a second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.MOE_SHAPE
    H = shape.hidden
    weights = _setup.moe_weights(shape, seed=100 + rank, device=device)
    ok = True
    for T in TOKENS:
        partials = [
            symmetric_buffer((T, H), torch.bfloat16, group.group_name, device)
            for _ in range(2)
        ]
        g = torch.Generator(device=device).manual_seed(7)
        residual = torch.randn(T, H, generator=g, device=device).to(torch.bfloat16)
        norm_weight = (1 + 0.1 * torch.randn(H, generator=g, device=device)).to(
            torch.bfloat16
        )
        for i, distinct in enumerate(distinct_counts(T)):
            gx = torch.Generator(device=device).manual_seed(10 * i + 3)
            x = torch.randn(T, H, generator=gx, device=device).to(torch.bfloat16)
            w = dict(weights, router=_setup.window_router(x, distinct, shape, seed=i))
            out = (
                torch.empty(T, H, device=device, dtype=torch.bfloat16),
                torch.empty(T, H, device=device, dtype=torch.bfloat16),
            )
            args = kernel_args(
                x,
                _setup.moe_kernel_weight_args(w, shape),
                partials[0],
                residual,
                norm_weight,
                out,
                group.group_name,
            )
            kernel = compile_kernel(args)
            kernel(*args)
            torch.cuda.synchronize()
            sc = {k: v.clone() for k, v in scratch(device, T, H).items()}
            got_ids = sc["topk_ids"][:T].long()
            d = len(set(got_ids.flatten().tolist()))
            nd = len(sorted({int(e) for e in got_ids.flatten()}))
            act_q, act_s = dense_activation(sc, T, nd)
            reference, ids, wts, quant = _setup.moe_reference(
                x, w, (sc["input_q"], sc["input_scale"], act_q, act_s), shape
            )
            rows = [f"  routed experts {d}"]
            same_ids = torch.equal(got_ids.sort(-1).values, ids.long().sort(-1).values)
            rows.append(
                f"  {'top-k ids':<22} {'equal' if same_ids else 'DIFFER  <-- FAIL'}"
            )
            ok &= same_ids
            ok &= report(
                rows,
                "topk weights",
                sc["topk_weights"][:T].gather(1, got_ids.argsort(-1)),
                wts.gather(1, ids.long().argsort(-1)),
                1e-5,
            )
            for label, (got, exact) in quant.items():
                ok &= report(rows, label, got, exact, 2e-2)
            ok &= report(rows, "partial", partials[0], reference, 2e-2)
            output, residual_output = all_reduce_norm(
                reference, residual, norm_weight, NORM_EPS
            )
            ok &= report(rows, "residual_out", out[1], residual_output, 2e-2)
            ok &= report(rows, "output", out[0], output, 2e-2)
            first = out[0].clone()
            args = kernel_args(
                x,
                _setup.moe_kernel_weight_args(w, shape),
                partials[1],
                residual,
                norm_weight,
                out,
                group.group_name,
            )
            compile_kernel(args)(*args)
            torch.cuda.synchronize()
            deterministic = torch.equal(first, out[0])
            rows.append(
                f"  {'determinism':<22} "
                f"{'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            # prerouted: the scratch holds this window's picks and inputs
            args = kernel_args(
                x,
                _setup.moe_kernel_weight_args(w, shape),
                partials[0],
                residual,
                norm_weight,
                out,
                group.group_name,
                prerouted=True,
            )
            compile_kernel(args)(*args)
            torch.cuda.synchronize()
            same = torch.equal(first, out[0])
            rows.append(
                f"  {'prerouted':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(f"rank{rank} T={T} D={distinct}\n" + "\n".join(rows))
    verdict(ok, group, "ml4_moe_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing: ``LAYERS`` distinct weight copies (default 6, about
    2.1 GB each) back to back, ``REPS`` times (default 4) in one CUDA graph, each
    copy's router routing the window to ``DISTINCT`` experts (env DISTINCT: one
    count); ``PREROUTED`` = 0,1: also (1) or only prerouted launches (as served
    after ``ml4_attn_out_tp4``'s route: the scratch holds one launch's picks and
    inputs, every copy streams its own weights for them)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "6"))
    reps = int(os.environ.get("REPS", "4"))
    shape = _setup.MOE_SHAPE
    H, N, SI = shape.hidden, shape.intermediate, shape.shared_intermediate
    weights = []
    for i in range(layers):
        w = _setup.moe_weights(shape, seed=1000 * i + rank, device=device)
        for key in ("w13_log", "w13s_log", "w2_log", "w2s_log"):
            del w[key]
        weights.append(w)
    torch.cuda.empty_cache()
    norm_weight = torch.ones(H, device=device, dtype=torch.bfloat16)
    env_counts = [int(os.environ["DISTINCT"])] if "DISTINCT" in os.environ else None
    results = {}
    for T in TOKENS:
        partials = [
            symmetric_buffer((T, H), torch.bfloat16, group.group_name, device)
            for _ in range(2)
        ]
        g = torch.Generator(device=device).manual_seed(3)
        x = torch.randn(T, H, generator=g, device=device).to(torch.bfloat16)
        residual = torch.randn(T, H, generator=g, device=device).to(torch.bfloat16)
        out = (
            torch.empty(T, H, device=device, dtype=torch.bfloat16),
            torch.empty(T, H, device=device, dtype=torch.bfloat16),
        )
        modes = [m == "1" for m in os.environ.get("PREROUTED", "0").split(",")]
        counts = env_counts or distinct_counts(T)
        for distinct, prerouted in [(d, m) for d in counts for m in modes]:
            calls = []
            for i, w in enumerate(weights):
                wi = dict(w, router=_setup.window_router(x, distinct, shape, seed=i))
                calls.append(
                    kernel_args(
                        x,
                        _setup.moe_kernel_weight_args(wi, shape),
                        partials[i % 2],
                        residual,
                        norm_weight,
                        out,
                        group.group_name,
                        prerouted=prerouted,
                    )
                )
            if prerouted:
                # the picks and inputs of copy 0's routing
                first = kernel_args(
                    x,
                    _setup.moe_kernel_weight_args(
                        dict(
                            weights[0],
                            router=_setup.window_router(x, distinct, shape, seed=0),
                        ),
                        shape,
                    ),
                    partials[0],
                    residual,
                    norm_weight,
                    out,
                    group.group_name,
                )
                compile_kernel(first)(*first)
                torch.cuda.synchronize()
            kernel = compile_kernel(calls[0])

            def step(calls=calls, kernel=kernel) -> None:
                for c in calls:
                    kernel(*c)

            median, minimum = graph_time(step, layers, reps)
            expert_bytes = 3 * N * H // 2 + 3 * N * H // 16
            shared_bytes = 3 * SI * H
            mb = (distinct * expert_bytes + shared_bytes) / 1e6
            if verbose:
                say(
                    f"rank{rank} T={T} D={distinct} prerouted={int(prerouted)} "
                    f"us/launch med {median:.2f} "
                    f"min {minimum:.2f} (~{mb:.0f} MB -> {mb / median:.2f} TB/s)"
                )
            results[(T, distinct, prerouted)] = {
                "latency_us": median,
                "min_latency_us": minimum,
            }
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check at the launched world size, then the cold-weight timing."""
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        # NVSHMEM refuses a 1-rank rendezvous: the default symmetric-memory
        # backend serves a single-GPU check
        _rank, _local_rank, group = initialize_group("ml4_moe_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_moe_tp4",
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
