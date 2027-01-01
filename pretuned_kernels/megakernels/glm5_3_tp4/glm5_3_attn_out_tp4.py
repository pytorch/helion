# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) attention output side for a TP4 speculative-verify
step (1-8 requests' windows of 6 rows, T <= 64 tokens: each row reads only its
own queries and picks), from the FP8 MLA queries and the indexer's top-k to the
MoE's input, as one persistent Gluon megakernel.

Per rank: 16 heads. The roots:

- sparse MLA chunks: per (token, chunk), the sparse MLA over the picked slots
  of the raw FP8 MLA cache (``_setup``) with swapped operands (slots as the
  MMA rows, heads as its columns), in splits of 64 top-k picks (32 at one row;
  128 past 4 rows): QK over the 576 dims, the softmax (log2 domain), P in E4M3
  against the 512 latent dims. One split a chunk (``_sparse_mla.split``, P
  times 256, 448 for 128 picks), or with ``chunked`` (the windows in
  ``CHUNKED_ROWS``) a row's splits in as many chunks as keep the tasks within
  one wave (48 rows: 3 chunks of 5-6 splits, as stock's trtllm-gen spreads a
  row's KV over 3 CTAs), a chunk's splits folded online (``_sparse_mla``'s
  chunk recipe); BF16 partials and the log2-sum-exp2 per head (FP32), as stock
  stores its multi-CTA KV-split partials.
- value up-projection with the chunks' merge: per (head, 128 value rows, a
  group of tokens: up to 128 chunk columns, 8 tokens of 16 chunks, 1 of 64;
  with ``chunked`` at least 8 tokens, its tasks within one wave), W_UV over
  the 512 latent dims of the tokens' chunk partials (the MMA's columns,
  token-major), then each token's chunks combined by their normalized
  log2-sum-exp2 weights (computed from the chunks' log2-sum-exp2s under the
  MMAs), BF16 (SGLang's bmm output; the merged latent is not rounded first).
- o_proj: BF16 [6144, 4096] in three K chunks (5, 5 and 6 heads), a root each:
  the first two store FP32 partials, the last chunk's task adds them to its own
  in chunk order and publishes the BF16 sum (SGLang's BF16 o_proj output) into
  this rank's symmetric partial.
- the all-reduce (rank order, FP32) + residual and the post-attention RMSNorm
  (``qwen3_5_moe_tp4``'s tail).
- the next MoE's router logits, folded through o_proj as the reference
  megakernel does (``router_fold_weights``): with W' = W_router diag(gamma)
  (gamma: the post-attention norm weight) and Q_r = W' W_o^(r), the rank's term
  Q_r attn_v + W'[:, slice r] residual[slice r] (FP32 weights as BF16 hi + lo,
  interleaved per 64 experts so that one 128-row tile holds both halves: the
  ring's o_proj tile shape; per (64 experts, 256 K) task, then summed in K order
  into this rank's symmetric term); per token, the ranks' terms summed in rank
  order as they land (a root of its own, before the all-reduce ends), then
  times its RMSNorm rstd.
- the next MoE's routing, per token in a root after the norm's (beside the
  norm tasks): the MoE's ``_route`` (noaux_tc top-8: picks in pick order,
  their normalized scaled weights, the picks as a bitmap of the experts).
- the next MoE's input in NVFP4, in every norm task: its 512 columns in groups
  of 16 (the MoE quant root's math: E4M3 block scales at the MoE's input
  global scale, E2M1 pairs, low nibble first).
  The MoE kernel then starts routed, on a quantized input.
  ``route=False`` (a dense layer: no MoE follows) drops the router fold, the
  routing and the NVFP4 input (their roots run empty); the outputs are the
  same.
- with ``warm_shared`` (the caller passes the next MoE's shared expert): each
  all-reduce task first warms its share of the shared expert's weights in L2
  (bulk L2 prefetches, no waits) before it polls the ranks' partials, so the
  MoE reads them from L2.

It serves the target's verify window and the MTP draft's attention (one row a
decode step: 32-pick splits; the window in the draft extend). The chunks are
merged and the partials summed in a fixed order (no float atomics): the outputs
are run-to-run deterministic.

``correctness_check()`` compares every rank with the torch reference
(``_setup``) at every served window; ``main()`` runs it, then times the kernel
with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_tp4/glm5_3_attn_out_tp4.py [--check]
"""

from __future__ import annotations

import inspect
import math
import os
import sys
from typing import Any

from pretuned_kernels.megakernels import _flash_decode as fd
from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels._sparse_mla import NO_MAX
from pretuned_kernels.megakernels._sparse_mla import keys as sparse_keys
from pretuned_kernels.megakernels._sparse_mla import queries as sparse_queries
from pretuned_kernels.megakernels._sparse_mla import raw_scores as sparse_scores
from pretuned_kernels.megakernels._sparse_mla import split as sparse_split
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import FP4_MAX
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import fp4_nibble
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_moe_tp4 import _route
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The weight streams ride the TMA ring: W_UV and o_proj, with their activation
# operands; the split tasks' cache rows are TMA gathers, which their dots read
# in place; every other memory op is a pointer access. ``mk_config`` derives
# the indexing and warp specialization from the binding
# (``ring_config_fields``), so one source serves every world size (the
# all-reduce loads a partial per rank) and window.
RING_LOADS = (
    "w_uv",
    "att_rows",
    "op_w0",
    "op_x0",
    "op_w1",
    "op_x1",
    "op_w2",
    "op_x2",
    "router_chunks",
    "attn_v",
    "residual_rows",
)
GATHER_LOADS = ("kv_cache",)
# With the window bank its rows too.
WINDOW_GATHERS = ("window_cache",)

# The windows (row counts) that run the sparse MLA chunks (``chunked``, set by
# ``launch_args``). Four ranks (GB300, 12-15), us/launch one split a task ->
# chunks, 8K / 128K: 18 rows 37.0 -> 36.6 / 39.9 -> 39.5, 24 37.3 -> 35.8 /
# 43.0 -> 39.3, 30 42.5 -> 41.2 / 47.1 -> 46.1, 36 49.3 -> 46.3 / 54.2 -> 51.6,
# 42 60.4 -> 53.2 / 65.8 -> 59.6, 48 60.4 -> 53.6 / 67.1 -> 60.8. (24 rows
# with the router fold's residual term right after the chunks: before, the
# chunks lost there, as every chunk task ended together and the fold's chain
# then held the routing.) Up to 9 rows a chunk is one split (the same code); at
# 12 the chunks need a 7-slot ring and lose (+1.2 / +3.0 us, one rank).
CHUNKED_ROWS = frozenset({18, 24, 30, 36, 42, 48})
# The windows (row counts) whose three-part queries keep the single bank's
# 128-pick splits with the window bank (``window_stack``, set by
# ``launch_args``): their QK's parts stack (``_sparse_mla.split``'s
# ``stack_qk``), 17 parts a row (6 rows: 102 tasks, one wave). Else the window
# bank doubles them (256 picks, 9 parts a row: 54 tasks, each twice as long).
# Four ranks (GB300, 12-25), us/launch 6 rows 1K / 256K: 34.3 -> 32.4 / 35.6 ->
# 33.9 (128-pick splits without the stacking: 36.0 / 37.7).
STACKED_WINDOW_ROWS = frozenset({5, 6})
# W_UV's and o_proj's last weight tiles stream into tensor memory ahead of their
# tasks' waits, the router fold's attention term's not (the candidates: W_UV, the
# o_proj chunks, that term): tiles a loop, by (T, heads); else 8 each. W_UV's
# are all 8 of its K steps (its slots then hold no weight box).
TAIL_TILES = {
    (1, 16): [8, 11, 11, 11, 0],
    (6, 8): [8, 8, 8, 11, 0],
}
# With the window bank up to 16 rows the chunks run online (their loops'
# accumulators and gathered rows beside the ring's): 6 tail tiles a loop, as
# tensor memory holds, and 4 ring slots, as shared memory holds.
WINDOW_TAILS = [6, 6, 6, 6, 0]
WINDOW_STAGES = 4
# Three-part queries (``q`` [3, T, heads, 576]; with the window bank too: its
# splits are parts of their own): their staged parts leave shared memory for 6
# ring slots, and with 256-pick splits (past 6 rows, or with the window bank
# outside ``STACKED_WINDOW_ROWS``; their queries loaded without a cp.async pipe)
# for 4.
SPLIT_STAGES = 6
SPLIT_LONG_STAGES = 4
# With the window bank spread over the stacked splits (``window_stack``) their
# 32 gathered window rows (18 KB) take one ring slot's room (6: 240.5 KB).
SPLIT_WINDOW_STAGES = 5
CONFIG = {
    # The router fold's residual term (rows, K), W_UV's K, per o_proj chunk its
    # rows and K, then the fold's attention term (rows, K).
    "block_sizes": [16, 64, 64, 16, 64, 16, 64, 16, 64, 16, 64],
    "num_warps": 8,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    # Eight ring slots: all 8 of a W_UV task's [128, 64] partial boxes in
    # flight (one L2 round trip). Its weight reads tensor memory at every K
    # step (the tail holds all 8 tiles beside a one-buffer accumulator ring),
    # so no slot holds a weight box.
    "num_stages": 8,
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization (the roots
    whose dots read a ``RING_LOADS`` operand) derived from ``bound``.

    The split tasks fit one wave of workers: their loads' cp.async pipe (the
    first loop's) takes one slot, not ``num_stages - 1`` (no next task to
    prefetch), which leaves shared memory for the gathered latent rows (read
    in place until the P V product); with three-part queries' 256-pick splits
    none, so that 4 ring slots fit beside those rows."""
    default = bound.config_spec.default_config().config
    rows = int(bound.fake_args[0].size(-3))
    split = bound.fake_args[0].dim() == 4
    stages = [0] * len(default["range_num_stages"])
    window = len(bound.fake_args) > WINDOW_ARG and bool(bound.fake_args[WINDOW_ARG])
    window_stack = len(bound.fake_args) > WINDOW_STACK_ARG and bool(
        bound.fake_args[WINDOW_STACK_ARG]
    )
    # (three-part queries' 256-pick splits: past 6 rows, or with the window bank
    # outside ``STACKED_WINDOW_ROWS``)
    long_split = split and (rows > 6 or (window and not window_stack))
    stages[0] = 1 if long_split else 2
    # Past 16 rows (several requests' windows): the o_proj and router-fold
    # token tiles take every row (lanes: the next power of two), and the ring
    # holds 4 slots of W_UV's partial and weight boxes (32 KB: its tasks
    # outnumber the workers, so its accumulator ring takes 2 buffers and
    # leaves tensor memory for one tail tile a loop, the best of 0, 1, 4 and 7
    # at 24 rows).
    lanes = max(16, 1 << (rows - 1).bit_length())
    tails = TAIL_TILES.get(
        tuple(map(int, bound.fake_args[0].shape[-3:-1])),
        [8, 8, 8, 8, 0] if lanes == 16 else [1, 1, 1, 1, 0],
    )
    if lanes == 16 and window and not split:
        tails = list(WINDOW_TAILS)
    config = dict(CONFIG)
    config["block_sizes"] = [
        lanes if i in (0, 3, 5, 7, 9) else b
        for i, b in enumerate(CONFIG["block_sizes"])
    ]
    if lanes > 16:
        config["num_stages"] = 4
    elif split and window and window_stack:
        config["num_stages"] = SPLIT_WINDOW_STAGES
    elif split:
        config["num_stages"] = SPLIT_LONG_STAGES if long_split else SPLIT_STAGES
    elif window:
        config["num_stages"] = WINDOW_STAGES
    # Lamport for every in-band transport of the binding (the all-reduce, and
    # with ``route`` the ranks' router terms).
    config["cross_loop_transport"] = lamport_transports(bound)
    if len(default["block_sizes"]) < len(CONFIG["block_sizes"]):
        # ``route=False``: the router fold's roots are empty, so their K loops
        # (block sizes 1 and 10) and its attention term's prefetch are gone.
        config["block_sizes"] = [
            b for i, b in enumerate(config["block_sizes"]) if i not in (1, 10)
        ]
        tails = tails[:-1]
    return helion.Config(
        **config,
        **ring_config_fields(
            bound, RING_LOADS, gathers=GATHER_LOADS + (WINDOW_GATHERS if window else ())
        ),
        range_num_stages=stages,
        cross_loop_tmem_prefetch=tails,
    )


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_attn_out_tp4(
    q,  # [T, 16, 576] e4m3 (or [3, T, 16, 576]: ``hilo``): the absorbed queries (latent 512 | rope 64)
    kv_cache,  # [slots, 576] e4m3: one layer's raw MLA cache
    topk,  # [T, 2048] int32: each row's picked slots (-1: none)
    window_cache,  # [slots, 576] e4m3: the window bank's MLA cache (GLM-5.4's later
    # loop cycles: the slot's own cache); any [n, 576] without ``window``
    window_slots,  # [T, W] int32: each row's window slots in it (-1: none); [T, 1]
    # without ``window``
    w_uv,  # [16, 256, 512] bf16: W_UV per head (K contiguous)
    o_proj,  # [6144, 4096] bf16
    scale_log2: float,  # softmax scale * log2(e)
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16: post_attention_layernorm
    symmetric_partial,  # [T, 6144] bf16 symmetric memory
    router_hilo,  # [512, 4096 + 6144 / 4] bf16: [Q_r | W'_slice r] hi / lo (router_fold_weights)
    symmetric_router,  # [T, 256] fp32 symmetric memory: this rank's router term
    correction_bias,  # [256] f32: the next MoE's routing bias
    routed_scale: float,  # the next MoE's routed scaling factor
    topk_ids,  # [R >= T, 8] int32 out: the next MoE's picks (rows past T: the caller's)
    topk_weights,  # [R, 8] f32 out: their weights
    token_experts,  # [R, 256 / 32] int32 out: the picks as a bitmap of the experts
    input_global_scale,  # [1] f32: the next MoE's NVFP4 input global scale
    input_q,  # [T, 6144 / 2] uint8 out: the MoE input in NVFP4 (low nibble first)
    input_scale,  # [T, 6144 / 16] e4m3 out: its linear block scales
    rank: int,  # this rank's index in the group: its residual slice r
    group_name: hl.ProcessGroupName,
    route: hl.constexpr = True,  # False: a dense layer (no fold, routing, NVFP4)
    chunked: hl.constexpr = False,  # the sparse MLA chunks (``CHUNKED_ROWS``)
    window: hl.constexpr = False,  # a second bank: the window slots (``launch_args``)
    window_stack: hl.constexpr = False,  # its splits stacked (``STACKED_WINDOW_ROWS``)
    shared_w13=None,  # the next MoE's shared expert gate/up (any contiguous BF16) with ``warm_shared``
    shared_w2=None,  # and its down projection
    warm_shared: hl.constexpr = False,  # the all-reduce tasks warm them in L2 (``launch_args``)
):
    hl.specialize(q.size())
    hl.specialize(q.stride())
    hl.specialize(kv_cache.stride())
    hl.specialize(topk.size())
    hl.specialize(topk.stride())
    hl.specialize(window_cache.stride())
    hl.specialize(window_slots.size())
    hl.specialize(window_slots.stride())
    hl.specialize(w_uv.size())
    hl.specialize(w_uv.stride())
    hl.specialize(o_proj.size())
    hl.specialize(o_proj.stride())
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
    hl.specialize(correction_bias.size())
    hl.specialize(correction_bias.stride())
    hl.specialize(topk_ids.size())
    hl.specialize(topk_ids.stride())
    hl.specialize(topk_weights.size())
    hl.specialize(topk_weights.stride())
    hl.specialize(token_experts.size())
    hl.specialize(token_experts.stride())
    hl.specialize(input_global_scale.size())
    hl.specialize(input_global_scale.stride())
    hl.specialize(input_q.size())
    hl.specialize(input_q.stride())
    hl.specialize(input_scale.size())
    hl.specialize(input_scale.stride())
    if warm_shared:
        hl.specialize(shared_w13.size())
        hl.specialize(shared_w13.stride())
        hl.specialize(shared_w2.size())
        hl.specialize(shared_w2.stride())

    # The persistent workers (the MK's grid, num_sm_multiplier 1): the chunk tasks and
    # W_UV's tasks each take one wave of them. (A host call ahead of every tensor
    # the kernel derives: one after them would cost those their TMA.)
    workers = helion.runtime.get_num_sm(residual.device)
    rows, heads, qk_dim = q.shape[-3:]
    top_k = topk.size(1)
    v_head, kv_lora = w_uv.shape[1:]
    hidden, q_width = o_proj.shape
    rope_dim = qk_dim - kv_lora
    # Heads a rank: 16 at TP4, 8 at TP8 (the QK / PV MMAs' N).
    assert rows <= 64 and heads in (8, 16) and qk_dim == 576 and kv_lora == 512
    assert q_width == heads * v_head
    dev = residual.device
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    # Splits of 64 picks (32 a token) up to 4 tokens; past 4, 128 picks (16 a
    # token): one window's split tasks stay within one wave of workers. One
    # token (the MTP draft's decode step): 32 picks (64 splits), its gathers
    # latency bound (W=1: 26.8 us vs 31.3 at 64, 33.2 at 128). (Arithmetic on
    # the specialized row count: a branch merges into a symbol.)
    longer = 1 - 1 // (1 + rows // 5)
    split_n = 64 * (1 + longer) // (1 + 2 // (rows + 1))
    # Three-part queries (GLM-5.4 up to 16 rows, ``glm5_3_attn_front_tp4``'s
    # ``q_split``): the three-part QK and P (``_sparse_mla``), stock's precision
    # there. Past 6 rows, or with the window bank (but ``window_stack``), their
    # splits take 256 picks: 12 rows' tasks fit one wave (128: 192 tasks, 42.4 us
    # vs 34.3 at 8K), and without the stacking the window bank's 6 rows take 9
    # parts, not 17 (36.8 us vs 35.1; one bank: 27.9 vs 37.0).
    hilo = q.dim() == 4
    long_window = window and not window_stack
    longer_split = 1 - (1 - int(long_window)) * (1 // (1 + rows // 7))
    split_n = split_n * (1 + int(hilo) * longer_split)
    splits = top_k // split_n
    assert splits * split_n == top_k
    # One-split three-part splits of up to 128 picks stack their QK's parts
    # (``_sparse_mla.split``'s ``stack_qk``; the queries as rows): a 6-row window's
    # splits -1.1 us; with the window bank (``window_stack``) its parts' too. Its
    # accumulator [split_n, 64] FP32 takes what tensor memory holds beside the
    # tails; the queries' fourth part, 9 KB more shared memory (256 picks:
    # neither fits).
    stack_qk = hilo and split_n <= 128 and (not window or window_stack)
    q_mla = q.view(-1, qk_dim) if stack_qk else q
    # Chunks: one split each, or with ``chunked`` each (row, chunk) task folds a
    # balanced run of a row's splits online into one partial, as many chunks a
    # row as keep the tasks within one wave of the workers (GB300's 152): 48 rows
    # 3 chunks of 5-6 splits (144 tasks, as stock's trtllm-gen spreads a row's KV
    # over 3 CTAs; one split a task was 768 tasks, 5.05 waves), 30 rows 5 of 3-4;
    # up to 9 rows every split is its own chunk. The runs' lengths differ by at
    # most one: a shorter run's worker starts the next roots early. The partials'
    # slots (the merge's columns) round the chunks up to a power of two. W_UV's
    # tasks take one wave too (below).
    chunks = max(1, min(splits, workers // rows)) if chunked else splits
    chunk_run = -(-splits // chunks)
    # With ``window`` (GLM-5.4's dual bank: one softmax over the top-k picks in
    # ``kv_cache`` and the window slots in ``window_cache``), the window's splits
    # extend each row's splits: the chunks take balanced runs of all of them
    # online (a run's window splits after its top-k ones), so the tasks, the
    # partials and the merge are the single bank's (a part of its own would take
    # a second wave at 48 rows and, at 6, double the merge's slots). The window's
    # rows are TMA gathers too (``mk_config``), read in place. With the
    # three-part queries the window's splits (of at most 128 picks) are parts of
    # their own past the chunks (``window_parts``: one-split tasks; the online
    # chunks' steps took 45.7 / 57.3 us at 6 / 12 rows to the parts' 36.9 / 44.5).
    w_width = window_slots.size(1)
    w_split_n = min(split_n, 128)
    w_splits = w_width // w_split_n if window else 0
    assert not window or w_splits * w_split_n == w_width
    run_splits = splits + w_splits
    one_split = chunk_run == 1 and not window
    window_parts = window and hilo and chunk_run == 1
    # With the stacked three-part queries (6 rows) the window's slots spread over
    # the chunks' splits instead, ``w_spread`` each (``_sparse_mla.split``'s
    # ``window_cache``: stock's fused sparse decode's layout, 8 of 128 a split):
    # the single bank's parts, slots, W_UV and o_proj tasks (a part of its own
    # doubled W_UV's slots and tasks and left o_proj no free workers). Four ranks
    # (GB300, 12-26), the 6-row layer chain us 1K / 256K: 82.9 -> 81.0 / 85.1 ->
    # 83.0 (one bank: 77.6 / 78.7). (256-pick splits: their gathered rows leave
    # no shared memory for the window's 32.)
    w_spread = w_width // chunks if window_parts and stack_qk else 0
    window_spread = w_spread > 0
    # (32: ``_sparse_mla.W_ROWS``, a literal: a module-level int is a runtime scalar)
    assert not window_spread or (w_spread * chunks == w_width and w_spread <= 32)
    parts = chunks + w_splits if window_parts and not window_spread else chunks
    slots = 1 << (parts - 1).bit_length()
    # Token-major chunk partials (latent contiguous): W_UV reads a head's rows of
    # a group of tokens' (token, slot)s as its MMA's columns, the tokens padded
    # to a power of two (the padding rows and a token's slots past its chunks,
    # which no chunk writes, are masked off): up to 128 columns (one window's
    # padded rows x splits = 64 or 128). With ``chunked``, a group is at least one
    # window's padded rows (8), and as few tokens as keep its tasks (heads x 2 x
    # groups) within one wave: 8 at 6 rows (one window: 4 tokens +3.3 us) to 30
    # rows, 16 at 36-48 rows (8 tokens: 192 tasks, +2.6 us at 48 rows).
    # Token-major, a token's chunks are adjacent columns
    # of W_UV's accumulator, which a thread holds in one piece (at 8 warps too,
    # where each warpgroup loads half the columns), so the merge stays in
    # registers (chunk-major, it is a cross-warpgroup reduction through shared
    # memory).
    padded_rows = 1 << (rows - 1).bit_length()
    uv_groups = workers // (heads * (v_head // 128))
    uv_tokens = (
        min(padded_rows, max(8, 1 << (-(-rows // uv_groups) - 1).bit_length()))
        if chunked
        else min(padded_rows, 128 // slots)
    )
    uv_rows = (rows + uv_tokens - 1) // uv_tokens * uv_tokens
    att_ws = torch.empty(
        (padded_rows, slots, heads, kv_lora), dtype=torch.bfloat16, device=dev
    )
    att_rows = att_ws.view(padded_rows * slots, heads, kv_lora)
    lse_ws = torch.empty((padded_rows, slots, heads), dtype=torch.float32, device=dev)
    attn_v = torch.empty((rows, heads, v_head), dtype=torch.bfloat16, device=dev)
    # o_proj in three K chunks of 5, 5 and 6 heads: 3 x 48 tasks fit one per
    # worker (4 x 48 left 40 of them a second task, after the attention).
    op_chunks = 3
    op_k1 = heads // 3 * v_head
    op_k2 = 2 * (heads // 3) * v_head
    attn_v_rows = attn_v.view(rows, q_width)
    op_w0 = o_proj[:, :op_k1]
    op_w1 = o_proj[:, op_k1:op_k2]
    op_w2 = o_proj[:, op_k2:]
    op_x0 = attn_v_rows[:, :op_k1]
    op_x1 = attn_v_rows[:, op_k1:op_k2]
    op_x2 = attn_v_rows[:, op_k2:]
    # The first two chunks' partials (the last chunk's task adds them).
    op_partials = torch.empty(
        (op_chunks - 1, rows, hidden), dtype=torch.float32, device=dev
    )

    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )
    # The router fold's K in chunks of 256: a head's value rows each (Q_r), then
    # this rank's residual slice (W'_slice).
    experts = router_hilo.size(0) // 2
    residual_chunks = router_hilo.size(1) // v_head - heads
    k_chunks = heads + residual_chunks
    router_chunks = router_hilo.view(2 * experts, k_chunks, v_head)
    # (the whole residual by chunk: a slice view's row stride would give its
    # ring loads a buffer of their own)
    residual_rows = residual.view(rows, hidden // v_head, v_head)
    router_parts = torch.empty(
        (k_chunks, rows, experts), dtype=torch.float32, device=dev
    )
    remote_routers = torch.ops.symm_mem.get_remote_tensors(symmetric_router, group_name)
    router_logits = torch.empty((rows, experts), dtype=torch.float32, device=dev)
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    residual_output = torch.empty_like(output)
    # All-reduce / norm tiles of 512 columns up to 8 rows: each task polls every
    # rank's tile, so more, smaller tasks shorten the tail (1024: +0.5 us at
    # TP8); 1024 at 12-16 rows, 2048 past 16 (``ml4_attn_out_tp4``'s: fewer,
    # larger tasks, so the norm's row sums wait on fewer of them).
    communication_n = 512 * (
        1 + (1 - 1 // (1 + rows // 12)) + 2 * (1 - 1 // (1 + rows // 17))
    )
    norm_tasks = hidden // communication_n
    norm_block = 1 << (norm_tasks - 1).bit_length()
    norm_partial = torch.empty((rows, norm_tasks), dtype=torch.float32, device=dev)
    norm_input = torch.empty((rows, hidden), dtype=torch.float32, device=dev)
    # The MoE input's NVFP4 groups of 16 (8 packed bytes each).
    input_q_groups = input_q.view(rows, hidden // 16, 8)
    quant_groups = communication_n // 16
    if warm_shared:
        # The shared expert's 2 KB rows (gate/up, then down) over the
        # all-reduce tasks, the same power of two a task.
        warm_gate_up = shared_w13.view(-1, 1024)
        warm_down = shared_w2.view(-1, 1024)
        warm_split = warm_gate_up.size(0)
        warm_rows = warm_split + warm_down.size(0)
        warm_tasks = rows * norm_tasks
        warm_per = 1 << ((warm_rows + warm_tasks - 1) // warm_tasks - 1).bit_length()

    hl.pdl_wait()
    hl.prefetch_code()

    # Sparse MLA chunks per (row, chunk): one row a task, as every row is live
    # with its own top-k list (a row group shares no keys). One split a chunk: the
    # split itself (``_sparse_mla.split``); else the chunk's splits online
    # (``_sparse_mla``'s chunk recipe; with ``window`` its run's top-k splits,
    # then its window splits in ``window_cache``). (``one_split`` and ``window``
    # are trace-time: one branch is compiled.)
    for ck_t, ck_c in hl.tile([rows, parts], block_size=[1, 1]):
        if one_split:
            sp_out, sp_lse = sparse_split(
                q_mla,
                ck_t.begin,
                kv_cache,
                topk,
                ck_t.begin,
                ck_c.begin,
                split_n=split_n,
                top_k=top_k,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                scale_log2=scale_log2,
                p_scale=256.0 + 192.0 * longer,
                mask_unused=False,
                hilo=hilo,
                stack_qk=stack_qk,
                heads=heads,
            )
            att_ws[ck_t.begin, ck_c.begin, :, :] = sp_out.T.to(torch.bfloat16)
            lse_ws[ck_t.begin, ck_c.begin, :] = sp_lse
        elif window_spread:
            ws_out, ws_lse = sparse_split(
                q_mla,
                ck_t.begin,
                kv_cache,
                topk,
                ck_t.begin,
                ck_c.begin,
                split_n=split_n,
                top_k=top_k,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                scale_log2=scale_log2,
                p_scale=256.0 + 192.0 * longer,
                mask_unused=False,
                hilo=hilo,
                stack_qk=stack_qk,
                heads=heads,
                window_cache=window_cache,
                window_slots=window_slots,
                w_n=w_spread,
            )
            att_ws[ck_t.begin, ck_c.begin, :, :] = ws_out.T.to(torch.bfloat16)
            lse_ws[ck_t.begin, ck_c.begin, :] = ws_lse
        elif window_parts:
            # (a data-dependent branch: each stores its own partial, as their
            # splits' widths differ past 6 rows)
            if ck_c.begin < chunks:
                wp_out, wp_lse = sparse_split(
                    q_mla,
                    ck_t.begin,
                    kv_cache,
                    topk,
                    ck_t.begin,
                    ck_c.begin,
                    split_n=split_n,
                    top_k=top_k,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                    scale_log2=scale_log2,
                    p_scale=256.0 + 192.0 * longer,
                    mask_unused=False,
                    hilo=hilo,
                    stack_qk=stack_qk,
                    heads=heads,
                )
                att_ws[ck_t.begin, ck_c.begin, :, :] = wp_out.T.to(torch.bfloat16)
                lse_ws[ck_t.begin, ck_c.begin, :] = wp_lse
            else:
                ww_out, ww_lse = sparse_split(
                    q_mla,
                    ck_t.begin,
                    window_cache,
                    window_slots,
                    ck_t.begin,
                    ck_c.begin - chunks,
                    split_n=w_split_n,
                    top_k=w_width,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                    scale_log2=scale_log2,
                    p_scale=256.0 + 192.0 * longer,
                    mask_unused=False,
                    hilo=hilo,
                    stack_qk=stack_qk,
                    heads=heads,
                )
                att_ws[ck_t.begin, ck_c.begin, :, :] = ww_out.T.to(torch.bfloat16)
                lse_ws[ck_t.begin, ck_c.begin, :] = ww_lse
        else:
            ck_lo = ck_c.begin * run_splits // chunks
            ck_hi = (ck_c.begin + 1) * run_splits // chunks
            ck_top = min(ck_hi, splits) if window else ck_hi
            ck_ql, ck_qr = sparse_queries(
                q, ck_t.begin, kv_lora=kv_lora, rope_dim=rope_dim
            )
            ck_max = hl.full([heads], NO_MAX, dtype=torch.float32)
            ck_sum = hl.zeros([heads], dtype=torch.float32)
            ck_acc = hl.zeros([kv_lora, heads], dtype=torch.float32)
            for ck_i in hl.grid(ck_lo, ck_top):
                ck_key, ck_rope, ck_valid = sparse_keys(
                    kv_cache,
                    topk,
                    ck_t.begin,
                    ck_i * split_n,
                    split_n=split_n,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                )
                ck_s = fd.masked(
                    sparse_scores(ck_key, ck_rope, ck_ql, ck_qr), ck_valid[:, None]
                )
                ck_max, ck_sum, ck_acc = fd.fused_step(
                    [ck_s],
                    [ck_key],
                    ck_max,
                    ck_sum,
                    ck_acc,
                    scale_log2,
                    True,
                    swap=True,
                )
            if window:
                for ck_w in hl.grid(max(ck_lo, splits), ck_hi):
                    wk_key, wk_rope, wk_valid = sparse_keys(
                        window_cache,
                        window_slots,
                        ck_t.begin,
                        (ck_w - splits) * split_n,
                        split_n=split_n,
                        kv_lora=kv_lora,
                        rope_dim=rope_dim,
                    )
                    wk_s = fd.masked(
                        sparse_scores(wk_key, wk_rope, ck_ql, ck_qr), wk_valid[:, None]
                    )
                    ck_max, ck_sum, ck_acc = fd.fused_step(
                        [wk_s],
                        [wk_key],
                        ck_max,
                        ck_sum,
                        ck_acc,
                        scale_log2,
                        True,
                        swap=True,
                    )
            ck_out, ck_lse = fd.split_finish(
                ck_acc, ck_max, ck_sum, 1.0 / fd.P_SCALE_FP8, swap=True
            )
            att_ws[ck_t.begin, ck_c.begin, :, :] = ck_out.T
            lse_ws[ck_t.begin, ck_c.begin, :] = ck_lse

    # The router fold's residual term per (64 experts, K chunk of this rank's
    # slice), right after the chunks: it reads only the residual, so its tasks
    # take the workers the chunks leave free (or follow a worker's chunk task),
    # and the fold's last terms wait only on attention's (after o_proj, it held
    # the per-token sums, the ranks' sums and the routing behind o_proj, and the
    # all-reduce's tasks behind those waits: 4 ranks, 48 rows, -4.3 us at 8K,
    # -5.4 at 128K; 12 rows -1.4 / -3.4; 1 row -2.3 / -3.0).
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
            # hi + lo of the tile's 64 experts
            rr_sum = torch.sum(rr_acc.reshape(2, 64, rr_acc.size(1)), dim=0)
            router_parts[heads + rr_c.begin, rr_t, rr_e.begin // 2 + hl.arange(64)] = (
                rr_sum.T
            )

    # Value up-projection per (head, 128 value rows, group of tokens) over the
    # tokens' chunk partials, then each token's chunks merged. Their normalized
    # weights (from the log2-sum-exp2s) come first: the loads and math run
    # under the MMAs, not after the accumulator lands.
    for uv_h, uv_n, uv_t in hl.tile(
        [heads, v_head, uv_rows], block_size=[1, 128, uv_tokens]
    ):
        uv_live = uv_t.index < rows
        uv_lse = torch.where(
            uv_live[:, None], lse_ws[uv_t, :, uv_h.begin], float("-inf")
        )
        if parts < slots:
            # (a token's slots past its chunks hold no partial)
            uv_lse = torch.where(
                (hl.arange(slots) < parts)[None, :], uv_lse, float("-inf")
            )
        uv_best = torch.amax(uv_lse, dim=1)
        uv_best = torch.where(uv_best == float("-inf"), 0.0, uv_best)
        uv_w = torch.exp2(uv_lse - uv_best[:, None])
        uv_den = torch.sum(uv_w, dim=1)
        uv_w = uv_w / torch.where(uv_den > 0, uv_den, 1.0)[:, None]
        uv_acc = hl.zeros([uv_n, slots * uv_tokens], dtype=torch.float32)
        for uv_k in hl.tile(kv_lora):
            uv_acc = hl.dot(
                w_uv[uv_h.begin, uv_n, uv_k],
                att_rows[
                    uv_t.begin * slots + hl.arange(uv_tokens * slots),
                    uv_h.begin,
                    uv_k,
                ].T,
                acc=uv_acc,
            )
        uv_parts = uv_acc.reshape(uv_acc.size(0), uv_tokens, slots)
        uv_parts = torch.where(uv_live[None, :, None], uv_parts, 0.0)
        if parts < slots:
            uv_parts = torch.where(
                (hl.arange(slots) < parts)[None, None, :], uv_parts, 0.0
            )
        uv_out = torch.sum(uv_parts * uv_w[None, :, :], dim=2)
        hl.store(
            attn_v_rows,
            [uv_t.index[:, None], (uv_h.begin * v_head + uv_n.index)[None, :]],
            uv_out.T.to(torch.bfloat16),
            extra_mask=uv_live[:, None],
        )

    # o_proj: the three K chunks, a root each.
    for o0_n, o0_t in hl.tile([hidden, rows], block_size=[128, None]):
        # The first chunk's tasks run during the attention: warm L2 with their
        # rows of the later chunks (streamed after the value up-projection).
        hl.prefetch(op_w1, [o0_n, slice(None)])
        hl.prefetch(op_w2, [o0_n, slice(None)])
        o0_acc = hl.zeros([o0_n, o0_t], dtype=torch.float32)
        for o0_k in hl.tile(op_k1):
            o0_acc = hl.dot(op_w0[o0_n, o0_k], op_x0[o0_t, o0_k].T, acc=o0_acc)
        op_partials[0, o0_t, o0_n] = o0_acc.T
    for o1_n, o1_t in hl.tile([hidden, rows], block_size=[128, None]):
        o1_acc = hl.zeros([o1_n, o1_t], dtype=torch.float32)
        for o1_k in hl.tile(op_k2 - op_k1):
            o1_acc = hl.dot(op_w1[o1_n, o1_k], op_x1[o1_t, o1_k].T, acc=o1_acc)
        op_partials[1, o1_t, o1_n] = o1_acc.T
    for o2_n, o2_t in hl.tile([hidden, rows], block_size=[128, None]):
        o2_acc = hl.zeros([o2_n, o2_t], dtype=torch.float32)
        for o2_k in hl.tile(q_width - op_k2):
            o2_acc = hl.dot(op_w2[o2_n, o2_k], op_x2[o2_t, o2_k].T, acc=o2_acc)
        # Publish from the last chunk's task: the BF16 sum of the chunks in
        # order (SGLang's BF16 o_proj output).
        o2_sum = op_partials[0, o2_t, o2_n] + op_partials[1, o2_t, o2_n] + o2_acc.T
        symmetric_partial[o2_t, o2_n] = o2_sum.to(torch.bfloat16)

    # The router fold's attention term per (64 experts, head): Q_r over the
    # head's value rows.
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

    # This rank's router term per token: the chunks in K order.
    for rp_t in hl.tile(rows, block_size=1):
        if route:
            rp_token = rp_t.begin
            rp_sum = router_parts[0, rp_token, :]
            for rp_c in hl.static_range(1, k_chunks):
                rp_sum = rp_sum + router_parts[rp_c, rp_token, :]
            symmetric_router[rp_token, :] = rp_sum

    hl.pdl_launch_dependents()
    # Each token's sum over ranks (in rank order), then the residual.
    for comm_tile_t, comm_tile_n in hl.tile(
        [rows, hidden], block_size=[1, communication_n]
    ):
        comm_token = comm_tile_t.begin
        if warm_shared:
            # This task's rows of the next MoE's shared expert to L2, before
            # the poll (GLM-5.4 layer, GB300 12-27: T=6 single / dual -0.5 /
            # -0.2 us, 256K -0.25 / -0.6; T=12 -0.5..+0.45; T=24 -0.25..-0.55;
            # T=48 -0.4..-1.0).
            warm_task = comm_token * norm_tasks + comm_tile_n.id
            warm_row = warm_task * warm_per + hl.arange(warm_per)
            if warm_task * warm_per < warm_split:
                warm_up_row = torch.clamp(warm_row, max=warm_split - 1)
                hl.prefetch(warm_gate_up, [warm_up_row, slice(None)])
            else:
                warm_down_row = torch.clamp(
                    warm_row - warm_split, min=0, max=warm_rows - warm_split - 1
                )
                hl.prefetch(warm_down, [warm_down_row, slice(None)])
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
    # The next MoE's routing per token, one root with the sum of the ranks'
    # router terms (in rank order), after the all-reduce in source: its tasks
    # take workers no norm task follows, and the terms, polled first, go
    # straight into the rstd and the routing (no handoff through memory). The
    # norm partials are read in a loop of their own, so their wait sits there,
    # after the poll, not at the task's start (GLM-5.4 layer, GB300 12-26: T=6
    # single / dual -0.29 / -0.2 us, T=12 -0.94 / -0.33, T=24 -0.6 / -0.9,
    # T=48 -2.2 / -1.2; dual 256K T=6 -0.54).
    for rs_t in hl.tile(rows, block_size=1):
        if route:
            rs_token = rs_t.begin
            rs_total = hl.zeros([experts], dtype=torch.float32)
            for remote_router in remote_routers:
                rs_total = rs_total + remote_router[rs_token, :]
            rt_ss = hl.zeros([rs_t], dtype=torch.float32)
            for rt_n in hl.tile(norm_tasks, block_size=norm_block):
                rt_ss = rt_ss + torch.sum(norm_partial[rs_t, rt_n], dim=1)
            rt_scale = torch.rsqrt(torch.sum(rt_ss) / hidden + NORM_EPS)
            lg_total = rs_total * rt_scale
            router_logits[rs_token, :] = lg_total
            route_bias = correction_bias[:]
            rt_ids, rt_weights, rt_bits = _route(
                lg_total,
                route_bias,
                hl.arange(8) * 0 + rs_token < rows,
                experts,
                routed_scale,
            )
            topk_ids[rs_t, :] = rt_ids[None, :]
            topk_weights[rs_t, :] = rt_weights[None, :]
            token_experts[rs_t, :] = rt_bits[None, :]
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
            # The next MoE's input in NVFP4: E4M3 block scales of the groups' maxima
            # at the global scale, then each value over its scale in E2M1.
            nq_global = torch.sum(input_global_scale[:])
            nq_lo, nq_hi = hl.split(
                norm_out.to(torch.float32).reshape(quant_groups, 8, 2)
            )
            nq_scale = (
                torch.maximum(
                    torch.amax(torch.abs(nq_lo), dim=-1),
                    torch.amax(torch.abs(nq_hi), dim=-1),
                )
                * nq_global
                / FP4_MAX
            ).to(torch.float8_e4m3fn)
            nq_f = nq_scale.to(torch.float32)
            nq_div = torch.where(nq_f > 0, nq_f, 1.0)
            nq_groups = norm_tile_n.id * quant_groups + hl.arange(quant_groups)
            input_q_groups[norm_token, nq_groups, :] = (
                fp4_nibble(nq_lo * nq_global / nq_div[:, None])
                | fp4_nibble(nq_hi * nq_global / nq_div[:, None]) << 4
            ).to(torch.uint8)
            input_scale[norm_token, nq_groups] = nq_scale
    return output, residual_output, attn_v, router_logits


# ``route``'s place in the kernel's arguments (``chunked`` and ``window``
# follow it), ``window``'s and ``window_slots``'.
_PARAMS = list(inspect.signature(glm5_3_attn_out_tp4.fn).parameters)
ROUTE_ARG = _PARAMS.index("route")
WINDOW_ARG = _PARAMS.index("window")
WINDOW_STACK_ARG = _PARAMS.index("window_stack")
WINDOW_SLOTS_ARG = _PARAMS.index("window_slots")


def launch_args(args: tuple) -> tuple:
    """``args`` with ``route`` (its default unless given), ``chunked`` (the
    window's row count in ``CHUNKED_ROWS``), ``window`` (``window_slots``
    wider than one slot) and ``window_stack`` (with it, three-part queries of a
    window in ``STACKED_WINDOW_ROWS``) filled in; the next MoE's shared expert
    (``shared_w13``, ``shared_w2``) after ``route``, if given, sets
    ``warm_shared``."""
    route = args[ROUTE_ARG] if len(args) > ROUTE_ARG else True
    rows = int(args[0].size(-3))
    window = int(args[WINDOW_SLOTS_ARG].size(1)) > 1
    window_stack = window and args[0].dim() == 4 and rows in STACKED_WINDOW_ROWS
    shared = tuple(args[ROUTE_ARG + 1 : ROUTE_ARG + 3]) or (None, None)
    warm = route and shared[0] is not None
    flags = (route, rows in CHUNKED_ROWS, window, window_stack)
    return (*args[:ROUTE_ARG], *flags, *shared, warm)


def no_window(rows: int, device) -> tuple:
    """``window_cache`` and ``window_slots`` of a single-bank layer."""
    return (
        torch.zeros((1, 576), dtype=torch.float8_e4m3fn, device=device),
        torch.full((rows, 1), -1, dtype=torch.int32, device=device),
    )


def compile_kernel(args: tuple):
    """``glm5_3_attn_out_tp4`` compiled for ``args`` (``launch_args``) with
    ``mk_config`` (once per binding); the callable takes ``args`` as given."""
    kernel = compiled(glm5_3_attn_out_tp4, mk_config, launch_args(args))
    return lambda *call: kernel(*launch_args(call))


def router_fold_weights(
    router: torch.Tensor,
    norm_weight: torch.Tensor,
    o_proj: torch.Tensor,
    rank: int,
    world: int,
) -> torch.Tensor:
    """``router_hilo``: ``[Q_r | W'[:, slice r]]`` (the reference megakernel's
    router hoist) as FP32 split into BF16 hi + lo, with ``W' = router
    diag(norm_weight)`` (exact in FP64), ``Q_r = W' o_proj`` (``o_proj`` this
    rank's [hidden, heads * 256] shard; the FP64 product rounded to FP32) and
    slice r = columns [hidden / world * r, hidden / world * (r + 1)); rows 128 b
    + [0, 64) the hi halves of experts 64 b + [0, 64), rows 128 b + [64, 128)
    their lo halves."""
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


# The served windows: the target's verify window (EAGLE 5/1/6; the MTP draft
# extend's is 6 too) and the MTP draft's decode step, of one request; 4 and 8
# requests' windows, 8 requests' decode steps. ``ROWS`` (comma-separated)
# overrides them.
TOKENS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,1,24,48,8").split(",") if t.strip()
)
SCALE_LOG2 = _setup.SOFTMAX_SCALE * math.log2(math.e)


def router_args(
    router: torch.Tensor,
    norm_weight: torch.Tensor,
    o_proj: torch.Tensor,
    residual: torch.Tensor,
    group: dist.ProcessGroup,
    bias: torch.Tensor | None = None,
    routed_scale: float = 2.5,
    input_global: float = 64.0,
) -> tuple:
    """The kernel's router fold, routing and NVFP4 input arguments
    (``router_hilo`` .. ``rank``) on this rank of ``group``: the picks'
    buffers (T's next power of two rows, at least 8) with the rows past T set
    once to no pick (experts / 0 / 0)."""
    rank, world = group.rank(), group.size()
    hilo = router_fold_weights(router, norm_weight, o_proj, rank, world)
    dev = hilo.device
    experts = router.size(0)
    rows, hidden = residual.shape
    picks = max(8, 1 << (rows - 1).bit_length())
    symmetric = symmetric_buffer((rows, experts), torch.float32, group.group_name, dev)
    if bias is None:
        bias = torch.zeros(experts, dtype=torch.float32, device=dev)
    return (
        hilo,
        symmetric,
        bias,
        routed_scale,
        torch.full((picks, 8), experts, dtype=torch.int32, device=dev),
        torch.zeros((picks, 8), dtype=torch.float32, device=dev),
        torch.zeros((picks, experts // 32), dtype=torch.int32, device=dev),
        torch.full((1,), input_global, dtype=torch.float32, device=dev),
        torch.empty((rows, hidden // 2), dtype=torch.uint8, device=dev),
        torch.empty((rows, hidden // 16), dtype=torch.float8_e4m3fn, device=dev),
        rank,
    )


def _check_picks(rows: list, logits: torch.Tensor, fold: tuple, tokens: int) -> bool:
    """The kernel's picks against a stable sort of its own logits (score +
    bias, higher first, then the lower expert): the ids and their bitmap
    equal, the weights within 1e-6."""
    bias, scale, ids, weights, bits = fold[2:7]
    scores = torch.sigmoid(logits.float())
    want = torch.sort(scores + bias[None, :], dim=-1, descending=True, stable=True)[1]
    want = want[:, :8]
    picked = torch.gather(scores, 1, want)
    want_weights = picked / picked.sum(-1, keepdim=True) * scale
    want_bits = torch.zeros(
        (tokens, bits.size(1)), dtype=torch.int64, device=ids.device
    )
    want_bits.scatter_add_(1, want // 32, torch.ones_like(want) << (want % 32))
    want_bits = torch.where(want_bits >= 2**31, want_bits - 2**32, want_bits).int()
    ids_ok = torch.equal(ids[:tokens].long(), want)
    bits_ok = torch.equal(bits[:tokens], want_bits)
    rows.extend(
        (
            f"  {'picks':<22} {'equal' if ids_ok else 'DIFFER  <-- FAIL'}",
            f"  {'pick bitmap':<22} {'equal' if bits_ok else 'DIFFERS  <-- FAIL'}",
        )
    )
    good = report(rows, "pick weights", weights[:tokens], want_weights, 1e-6)
    return ids_ok and bits_ok and good


def _check_quant(rows: list, output: torch.Tensor, fold: tuple) -> bool:
    """The kernel's NVFP4 input against the exact quantization of its normed
    output (FlashInfer rounding; a value on a rounding boundary takes the
    kernel's)."""
    global_scale, input_q, input_scale = fold[7:10]
    got = _setup.nvfp4_dequant(input_q, input_scale)
    want = _setup._nvfp4_quant(output.float(), global_scale.item(), got)
    same = torch.equal(got, want)
    rows.append(f"  {'NVFP4 input':<22} {'exact' if same else 'DIFFERS  <-- FAIL'}")
    return same


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.out_reference`` per served window, for a
    short context (every slot picked, the rest -1) and a long one (2048 random
    picks): the value rows (the sparse MLA merged inside), the residual output (the ranks'
    reference partials in rank order plus the residual) and the normed output
    within 2e-2 relative RMS (P in E4M3 over 128-pick splits above 4 rows:
    ~1.0e-2 at the short context), the folded router logits against the
    router on the reference's normed output (stock's MoE gate) within 1e-2,
    the picks equal to a stable sort of the kernel's own logits (their bitmap
    and weights from them), the NVFP4 input equal to the exact quantization of
    the kernel's normed output, a second launch bitwise equal, and the dense
    image (``route=False``) giving the same outputs bitwise."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.AttnShape()
    w = _setup.out_weights(shape, seed=100 + rank, device=device)
    router = (
        torch.randn(
            256,
            shape.hidden,
            generator=torch.Generator(device=device).manual_seed(5),
            device=device,
        )
        * 0.02
    ).to(torch.bfloat16)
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
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)
        bias = torch.randn(256, generator=g, device=device) * 0.05
        fold = router_args(router, norm_weight, w["o_proj"], residual, group, bias)
        for context in (300, 5000):
            c = _setup.make_cache(tokens, context, shape, seed=11 + rank, device=device)
            args = (
                c["q"],
                c["kv_cache"],
                c["topk"],
                *no_window(tokens, device),
                w["w_uv"],
                w["o_proj"],
                SCALE_LOG2,
            )
            launch = (
                *args,
                residual,
                norm_weight,
                partials[0],
                *fold,
                group.group_name,
            )
            out = compile_kernel(launch)(*launch)
            torch.cuda.synchronize()
            _, v, partial = _setup.out_reference(
                c["q"], c["kv_cache"], c["topk"], w, shape
            )
            rows = []
            ok &= report(rows, "value rows", out[2], v, 2e-2)
            output, residual_output = all_reduce_norm(
                partial, residual, norm_weight, NORM_EPS
            )
            ok &= report(rows, "residual_out", out[1], residual_output, 2e-2)
            ok &= report(rows, "output", out[0], output, 2e-2)
            logits = output.float() @ router.float().T
            ok &= report(rows, "router logits", out[3], logits, 1e-2)
            ok &= _check_picks(rows, out[3], fold, tokens)
            ok &= _check_quant(rows, out[0], fold)
            launch = (
                *args,
                residual,
                norm_weight,
                partials[1],
                *fold,
                group.group_name,
            )
            again = compile_kernel(launch)(*launch)
            deterministic = torch.equal(again[0], out[0])
            rows.append(
                f"  {'determinism':<22} "
                f"{'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            # A dense layer's image (route=False): the same residual output and
            # normed output, bitwise.
            dense = (
                *args,
                residual,
                norm_weight,
                partials[0],
                *fold,
                group.group_name,
                False,
            )
            plain = compile_kernel(dense)(*dense)
            same = torch.equal(plain[0], out[0]) and torch.equal(plain[1], out[1])
            rows.append(
                f"  {'route=False outputs':<22} "
                f"{'bitwise' if same else 'DIFFER  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(f"rank{rank} T={tokens} context {context}\n" + "\n".join(rows))
    verdict(ok, group, "glm5_3_attn_out_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per served window (``qwen3_5_moe_tp4.benchmark``):
    ``LAYERS`` distinct weight copies and caches (default 8; even) back to back,
    ``REPS`` times (default 4) in one CUDA graph; ``CONTEXT`` committed slots
    (default 8192)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    context = int(os.environ.get("CONTEXT", "8192"))
    shape = _setup.AttnShape()
    weights = [
        _setup.out_weights(shape, seed=1000 * i + rank, device=device)
        for i in range(layers)
    ]
    megabytes = (
        2 * shape.hidden * shape.heads * shape.v_head
        + 2 * shape.heads * shape.v_head * shape.kv_lora
    ) / 1e6
    results = {}
    for tokens in TOKENS:
        args = []
        for i, w in enumerate(weights):
            c = _setup.make_cache(tokens, context, shape, seed=i, device=device)
            args.append(
                (
                    c["q"],
                    c["kv_cache"],
                    c["topk"],
                    *no_window(tokens, device),
                    w["w_uv"],
                    w["o_proj"],
                    SCALE_LOG2,
                )
            )
        g = torch.Generator(device=device)
        g.manual_seed(3)
        residual = torch.randn(tokens, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        norm_weight = torch.ones(shape.hidden, device=device, dtype=torch.bfloat16)
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)
        router = (torch.randn(256, shape.hidden, generator=g, device=device) * 0.02).to(
            torch.bfloat16
        )
        folds = [
            router_args(router, norm_weight, w["o_proj"], residual, group)
            for w in weights
        ]

        def step(
            args=args,
            residual=residual,
            norm_weight=norm_weight,
            partials=partials,
            folds=folds,
            group_name=group.group_name,
        ) -> None:
            for i in range(layers):
                launch = (
                    *args[i],
                    residual,
                    norm_weight,
                    partials[i % 2],
                    *folds[i],
                    group_name,
                )
                compile_kernel(launch)(*launch)

        median, minimum = graph_time(step, layers, reps)
        if verbose:
            say(
                f"rank{rank} T={tokens} context={context} us/launch med {median:.2f} "
                f"min {minimum:.2f} (~{megabytes:.0f} MB weights -> "
                f"{megabytes / median:.2f} TB/s)"
            )
        results[tokens] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The four-rank check, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main(
        "glm5_3_attn_out_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
