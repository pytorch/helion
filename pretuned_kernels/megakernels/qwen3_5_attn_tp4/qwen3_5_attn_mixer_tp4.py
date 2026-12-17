# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.5 full-attention mixer for a TP4 speculative-verify window (one request,
T <= 8 tokens), from the layer's input RMSNorm output to the next RMSNorm, as one
persistent Gluon megakernel.

Per rank: 8 query heads (q and the output gate interleaved per head) on 1 KV head,
head_dim 256, FP8 E4M3 paged KV cache (page 64). The roots reproduce SGLang's
target-verify path (trtllm_mha backend, SM100):

- q / kv / gate projection: qkv_proj (ModelOpt per-tensor FP8 [4608, 4096], the
  physical layout of SGLang's transposed ``weight``) as FP32 partials of 4 K chunks:
  the q rows in 64-row tasks (128 tasks), the k | v rows (16 tasks, each also writing
  the window lanes' rope cos / sin table, gathered while its weights stream) and, in
  a root of their own that only the merge waits for, the gate rows (64 tasks). Each
  K step quantizes its slice of the BF16 input in registers with qkv_proj's static
  FP8 input quant (``clamp(x * (1 / input_scale))`` -> E4M3): the input rides the
  ring with the weights, so no task waits for a quant step. Partials sum in chunk
  order, * input_scale * weight_scale, and round to BF16 as SGLang's GEMM output does.
- q / kv prep: ``fused_qk_gemma_rmsnorm_rope_gate`` per head (GemmaRMSNorm with
  ``1 + w``, BF16; NeoX rope on the first 64 dims with mrope positions per lane,
  BF16), then ``fused_fp8_qkv_kv_cache``'s FP8: q with scale 1, K / V * (1 /
  scale). The kv prep reads each K chunk's k | v partial rows as one [token, 2, 256]
  load and the rope table (no dependent gathers behind its root barrier).
- cache splits / merge: the attention core on the shared split-decode block
  (``_flash_decode``), query rows token * 8 + head (64-row FP8 tile). The caller's
  plan (``split_plan``, passed as constexprs): one split task per persistent worker,
  the block's proportional plan giving each request a contiguous run of the workers
  in proportion to its committed steps (one each at least; every worker for one
  request); the active ones (at most one per 2 committed pages) take balanced
  contiguous page runs, each an online softmax over page pairs (TMA
  ring, page coordinates from the page table; the ring's KV producer orders on nothing
  the splits wait for, so the pages stream while q is prepared) with column-only
  masks (this step's window stays out of the splits); BF16 partials + log2-sum-exp2
  per row, in groups of ``per_box`` slots (one 16 KB box each). The merge per (head,
  ``merge_cols`` columns, request), one wave of tasks: first the window's own keys
  (causal) for the head's 8 query rows, which wait only for the q / kv prep (so they
  run while the splits finish), then the active groups in one pass (each group's lse
  and weighted partials into running sums that rescale as the max grows; fixed order:
  group, then slot), the output gate
  (``fused_sigmoid_mul``: ``bf16(attn * sigmoid(gate))``) and o_proj's static FP8
  input quant. The KV pool comes as int64 words ([2, slots, 32]; the kernel reads
  its FP8 view through TMA page boxes and the cache write copies words): a served
  pool's FP8 view passes 2^31 elements, which would widen every index of the kernel
  to int64 (Helion sizes index math by its arguments; 1.6-2x on the splits).
- o_proj: ModelOpt per-tensor FP8 ``[4096, 2048]`` as K-split FP32 partials, one
  publish task per (token, 512 columns): ``bf16(sum * input_scale * weight_scale)``
  into the symmetric partial.
- the tensor-parallel all-reduce (rank order, FP32) + residual and the next
  GemmaRMSNorm as SGLang's CuTe DSL ``kARResidualRMSNorm`` fusion computes them.
- cache write: the window's FP8 K / V into their slots, after every cache reader,
  V with non-finite values as 0. The next step's splits read the last committed
  page's slots at and past its ``cache_end`` (this window's rejected drafts among
  them) as masked keys, whose P of 0 still multiplies V in the MMA, so V there
  must be finite. Selecting those V rows to 0 in the splits instead takes the V
  pages off the ring, and writing the window before the splits makes them wait
  for it (both measured about 4 us slower). Slots past the window, or window
  slots another writer stored, are read as SGLang reads the slots past its
  window; an accepted token's non-finite V counts as 0 for the later tokens (in
  SGLang, NaN).

Latency rules the layout follows (GB300 timelines): every independent weight /
scale load sits first in its task; loads right behind a dependency wait that only
feed registers are pointer loads (the ring's register channel holds two slots, a
ring load there costs a round trip each), and small outputs are pointer stores (no
bulk-store drain ahead of the root's release); see ``_POINTER_OPS``.

``hl.prefetch_code()`` after the PDL wait brings the code toward L2: in a decoder
layer the MoE's weight stream evicted it (SGLang serving, 4 x GB300: -30..-50 us per
verify step with both mixers; the standalone timing alone does not show it).

Besides the next layer's input and residual, it returns the intermediate
activations SGLang materializes (qkv, q / k after norm and rope, attention output,
FP8 o_proj input) for checks.

``correctness_check()`` compares every stage with SGLang's kernels, the
FP8 projections and the all-reduce + norm with torch (``_setup``); ``main()`` runs
it, then times the kernel against SGLang's stock sequence; ``--check`` runs only
the check. Both need FlashInfer and SGLang with its kernels' module paths of the
2026-10-20 operator regroup (sgl-project/sglang#45112; checked at 175ab80)::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/qwen3_5_attn_tp4/qwen3_5_attn_mixer_tp4.py [--check]
"""

from __future__ import annotations

import collections
from itertools import starmap
import os
import sys
from typing import Any

from pretuned_kernels.megakernels import _flash_decode as fd
from pretuned_kernels.megakernels._qwen3_5_tp4 import FP8_MAX
from pretuned_kernels.megakernels._qwen3_5_tp4 import NORM_EPS
from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import bytes_equal
from pretuned_kernels.megakernels._qwen3_5_tp4 import errors
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import same
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import sglang_quant
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels.qwen3_5_attn_tp4 import _setup as s
import torch
import torch.distributed as dist

import helion
import helion.language as hl


def _proj(parts, chunks, scale, t_tile, head, cols):
    """Projection rows of one head over a column slice: BF16(sum over the K chunks'
    FP32 partials in chunk order * scale), as FP32 holding the BF16 values."""
    acc = parts[0, t_tile, head, cols]
    for c in hl.static_range(1, chunks):
        acc = acc + parts[c, t_tile, head, cols]
    return (acc * scale).to(torch.bfloat16).to(torch.float32)


def _proj_kv(parts, chunks, scale, t_tile):
    """k and v rows of the k | v projection over all columns from [token, 2, 256]
    boxes of each K chunk: BF16(sum over the chunks' FP32 partials in chunk order *
    scale), as FP32 holding the BF16 values."""
    acc = parts[0, t_tile, :, :]
    for c in hl.static_range(1, chunks):
        acc = acc + parts[c, t_tile, :, :]
    k, v = hl.split(acc.permute(0, 2, 1))
    return (k * scale).to(torch.bfloat16).to(torch.float32), (v * scale).to(
        torch.bfloat16
    ).to(torch.float32)


def _norm_rope_x(x, w1, cos, sin, head_dim):
    """fused_qk_gemma_rmsnorm_rope_gate for one head's projection rows x (BF16 values
    as FP32): GemmaRMSNorm over all 256 (BF16), NeoX rope on dims [0, 64) (x1 = [0,
    32), x2 = [32, 64); first = x1 cos - x2 sin, second = x2 cos + x1 sin, BF16), dims
    [64, 256) passed through. Returns (x, out)."""
    inv_rms = torch.rsqrt(torch.sum(x * x, dim=1) / head_dim + NORM_EPS)
    xn = _gemma_norm(x, inv_rms, w1)
    xp = _pair_swap32(xn)
    cols = hl.arange(head_dim)[None, :]
    rot = torch.where(cols < 32, xn * cos - xp * sin, xn * cos + xp * sin)
    out = torch.where(cols < 64, rot.to(torch.bfloat16).to(torch.float32), xn)
    return x, out


def _gemma_norm(x, inv_rms, w1):
    """GemmaRMSNorm's BF16 output (``x * inv_rms * w1``, w1 = 1 + w in FP32) as FP32."""
    return (x * inv_rms[:, None] * w1[None, :]).to(torch.bfloat16).to(torch.float32)


def _rope_tables(cos_sin, positions, axis_map, t_tile, tokens, head_dim):
    """cos / sin [lanes, head_dim] of the window tokens, column d using rotary lane
    d % 32, which reads position positions[axis_map[lane], t] (mrope)."""
    rot = hl.arange(head_dim) % 32
    live = t_tile.index < tokens
    lane = torch.where(live, t_tile.index, 0)
    pos = hl.load(positions, [hl.load(axis_map, [rot])[None, :], lane[:, None]])
    cos = hl.load(cos_sin, [pos, rot[None, :]])
    sin = hl.load(cos_sin, [pos, (rot + 32)[None, :]])
    return cos, sin


def _pair_swap32(x):
    """x [n, 256] with its 32-column blocks swapped pairwise (0 <-> 1, 2 <-> 3, ...):
    column d's NeoX rotation partner for d < 64."""
    n = x.size(0)
    lo, hi = hl.split(x.reshape(n, 4, 2, 32).permute(0, 1, 3, 2))
    return hl.join(hi, lo).permute(0, 1, 3, 2).reshape(n, 256)


def _norm_rope_head(parts, chunks, scale, t_tile, head, w1, cos, sin, head_dim):
    """_norm_rope_x of one head's projection rows (from the K-chunk partials)."""
    return _norm_rope_x(
        _proj(parts, chunks, scale, t_tile, head, slice(None)), w1, cos, sin, head_dim
    )


def _proj_rows(parts, chunks, scale, rows, live, head, head_dim):
    """_proj of one head over all columns at the input rows ``rows`` (several
    requests: a request's 8 lanes, those past its window ``live`` False)."""
    cols = hl.arange(head_dim)
    heads = (head + rows * 0)[:, None]  # (no scalar between index tensors)
    acc = hl.load(
        parts, [0, rows[:, None], heads, cols[None, :]], extra_mask=live[:, None]
    )
    for c in hl.static_range(1, chunks):
        acc = acc + hl.load(
            parts, [c, rows[:, None], heads, cols[None, :]], extra_mask=live[:, None]
        )
    return (acc * scale).to(torch.bfloat16).to(torch.float32)


def _rope_rows(cos_sin, positions, axis_map, rows, head_dim):
    """_rope_tables at the input rows ``rows``."""
    rot = hl.arange(head_dim) % 32
    pos = hl.load(positions, [hl.load(axis_map, [rot])[None, :], rows[:, None]])
    cos = hl.load(cos_sin, [pos, rot[None, :]])
    sin = hl.load(cos_sin, [pos, (rot + 32)[None, :]])
    return cos, sin


# Config.indexing slots (one per load / store, in the order Helion visits them: a
# loop's ops at the loop's place in its root) lowered as pointer accesses, each
# with its load or store and tensor (``config_spec.memory_op_facts``; see
# ``qwen3_5_moe_tp4``), by root; every other memory op is a tensor descriptor
# (TMA ring / bulk store). The schedule's readiness keys come from the tile
# subscripts, so they stay as they are.
# Callers pass the KV pool as int64 words ([2, slots, head_dim // 8]); see the kernel's note.
KV_WORDS = True
_MEMORY_OPS = 98
_POINTER_OPS = {
    3: "store q_parts",  # q projection partials
    13: "store kv_parts",  # k | v projection partials
    17: "store g_parts",  # gate projection partials
    # q prep: the q partials of K chunks 0 to 3; q_x, q_rope
    24: "load q_parts",
    25: "load q_parts",
    26: "load q_parts",
    27: "load q_parts",
    28: "store q_x",
    29: "store q_rope",
    41: "store kv_x",  # kv prep: kv_x's k and v rows, k_rope
    42: "store kv_x",
    43: "store k_rope",
    49: "load q8",  # cache splits
    # window attention: the window's key and V rows, row gathers kept pointer
    # accesses (as TMA gathers: not measured)
    59: "load k_win_w",
    61: "load v_win_w",
    71: "load q8",  # merge: the window's q rows, keys and V
    72: "load k_win",
    73: "load v_win",
    82: "store op_partials",  # o_proj partials
    85: "store symmetric_partial",  # publish
    86: "load residual",  # all-reduce
    91: "store residual_output",
    95: "load norm_partial",  # norm
    96: "load norm_input",
    97: "store output",
}


# The accesses of the all-reduce and norm roots (none with ``local_partial``).
_LOCAL_ONLY = {
    "load residual",
    "store residual_output",
    "load norm_partial",
    "load norm_input",
    "store output",
}


def _indexing():
    return [
        "pointer" if op in _POINTER_OPS else "tensor_descriptor"
        for op in range(_MEMORY_OPS)
    ]


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    config=helion.Config(
        block_sizes=[16, 256, 16, 128, 16, 128, 16, 128],
        num_warps=4,
        pid_type="persistent_blocked",
        cross_loop_pipeline="dynamic",
        num_sm_multiplier=1,
        num_stages=4,
        range_warp_specializes=[True] * 17,
        indexing=_indexing(),
    ),
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def qwen3_5_attn_mixer_tp4(
    hidden_states,  # [T, 4096] bf16: the layer's input RMSNorm output (or e4m3: its qkv_proj static FP8 input)
    qkv_weight,  # [4608, 4096] e4m3: q|gate per head (8 x 512), k (256), v (256)
    qkv_scales,  # [2] f32: input_scale, input_scale * weight_scale
    q_norm_weight,  # [256] bf16 (GemmaRMSNorm.weight; the norm adds 1)
    k_norm_weight,  # [256] bf16
    cos_sin_cache,  # [max_position, 64] f32: cos | sin
    positions,  # [3, T] int64: mrope positions (temporal, height, width)
    axis_map,  # [32] int64: the mrope axis of each rotary lane
    kv_cache,  # [2, slots, 32] int64: one layer's K | V pool allocation (1 KV head), its FP8 bytes as words
    kv_scales,  # [4] f32: 1 / k_scale, 1 / v_scale, k_scale * d^-0.5 * log2e, v_scale
    cache_loc,  # [T] int64: the window's slots
    page_table,  # [1, max_pages] int32
    seq_lens,  # [1] int32: committed + T
    o_proj_weight,  # [4096, 2048] e4m3 (row = output, K contiguous)
    o_scales,  # [2] f32: input_scale, input_scale * weight_scale
    residual,  # [T, 4096] bf16
    norm_weight,  # [4096] bf16, the next norm's (1 + w)
    symmetric_partial,  # [T, 4096] bf16 symmetric memory
    group_name: hl.ProcessGroupName,
    # The split plan (``split_plan`` in the caller): split tasks (the persistent workers),
    # merge task columns, splits per merge group box, workspace slots per request.
    splits: hl.constexpr,
    merge_cols: hl.constexpr,
    per_box: hl.constexpr,
    slots: hl.constexpr,
    local_partial: hl.constexpr = False,  # True: stop at this rank's o_proj partial
):
    hl.specialize(hidden_states.size())
    hl.specialize(hidden_states.stride())
    hl.specialize(qkv_weight.size())
    hl.specialize(qkv_weight.stride())
    hl.specialize(qkv_scales.size())
    hl.specialize(qkv_scales.stride())
    hl.specialize(q_norm_weight.size())
    hl.specialize(q_norm_weight.stride())
    hl.specialize(k_norm_weight.size())
    hl.specialize(k_norm_weight.stride())
    hl.specialize(cos_sin_cache.size())
    hl.specialize(cos_sin_cache.stride())
    hl.specialize(positions.size())
    hl.specialize(positions.stride())
    hl.specialize(axis_map.size())
    hl.specialize(axis_map.stride())
    hl.specialize(kv_cache.size())
    hl.specialize(kv_cache.stride())
    hl.specialize(kv_scales.size())
    hl.specialize(kv_scales.stride())
    hl.specialize(cache_loc.size())
    hl.specialize(cache_loc.stride())
    hl.specialize(page_table.size())
    hl.specialize(page_table.stride())
    hl.specialize(seq_lens.size())
    hl.specialize(seq_lens.stride())
    hl.specialize(o_proj_weight.size())
    hl.specialize(o_proj_weight.stride())
    hl.specialize(o_scales.size())
    hl.specialize(o_scales.stride())
    hl.specialize(residual.size())
    hl.specialize(residual.stride())
    hl.specialize(norm_weight.size())
    hl.specialize(norm_weight.stride())
    hl.specialize(symmetric_partial.size())
    hl.specialize(symmetric_partial.stride())

    tokens, hidden_dim = hidden_states.shape
    head_dim = q_norm_weight.size(0)
    q_width = o_proj_weight.size(1)
    heads = q_width // head_dim
    hidden = residual.size(1)
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    lanes_n = 8  # window token lanes (T <= 8)
    rows_n = 64  # heads * lanes: the attention's query rows
    page = 64
    ip_chunks = 4
    # Several requests (``seq_lens`` [B], B > 1): request b's window token t at row
    # b T + t of the inputs and outputs. The projections, o_proj and the all-reduce
    # take every row; the q / k prep, the cache splits, the merge and the cache write
    # run per request: the attention's buffers hold request b's 8 lanes at rows
    # 8 b .. 8 b + 7 (q8, k_win, v_win; a tile of those rows), its splits' partials
    # at slots b r_slots .. b r_slots + r_splits - 1.
    reqs = hl.specialize(seq_lens.size(0))
    # (the input already in qkv_proj's static FP8: the projections read it as it is)
    fp8_in = hidden_states.dtype == torch.float8_e4m3fn
    win = tokens // reqs  # T, the window of each request
    pad_rows = lanes_n * reqs
    # The split planner: one cache split task per persistent worker, each request a
    # contiguous run of them in proportion to its committed steps (the shared block's
    # proportional plan, recomputed in the splits and the merge); the active ones follow
    # the committed pages (at most one per 2 pages). A request's partials sit at its
    # slots, in groups of merge_n slots (the last group part empty).
    # Merge tasks (head, columns, request) in one wave of the workers; a group box
    # [merge_n split, 8 token, columns] BF16 of 16 KB (the ring's slot).
    mg_cols_n = merge_cols
    merge_n = per_box
    r_splits = splits
    r_slots = slots
    r_groups = slots // per_box
    assert tokens == reqs * win and win <= lanes_n and heads * lanes_n == rows_n
    assert page_table.size(0) == reqs and cache_loc.size(0) == tokens
    assert qkv_weight.shape == (2 * q_width + 2 * head_dim, hidden_dim)
    assert o_proj_weight.shape == (hidden, q_width)
    assert symmetric_partial.size() == (tokens, hidden)
    dev = residual.device

    # qkv_proj: the BF16 input in K chunks (each K step quantizes its slice); FP32
    # partials per K chunk.
    chunk_k = hidden_dim // ip_chunks
    hidden_chunked = hidden_states.view(tokens, ip_chunks, chunk_k)
    # [head, q | gate, row, K chunk, k] and [k | v, row, K chunk, k]
    qg_weight = qkv_weight[: 2 * q_width].view(heads, 2, head_dim, ip_chunks, chunk_k)
    kv_weight = qkv_weight[2 * q_width :].view(2, head_dim, ip_chunks, chunk_k)
    q_parts = torch.empty(
        (ip_chunks, tokens, heads, head_dim), dtype=torch.float32, device=dev
    )
    g_parts = torch.empty(
        (ip_chunks, tokens, heads, head_dim), dtype=torch.float32, device=dev
    )
    kv_parts = torch.empty(
        (ip_chunks, tokens, 2, head_dim), dtype=torch.float32, device=dev
    )
    # The window lanes' rope cos | sin per column (written by every k | v GEMM task).
    rope_cs = torch.empty((2, tokens, head_dim), dtype=torch.float32, device=dev)

    # The attention's inputs and partials. q8 rows: token * 8 + head (token lanes
    # past the window are never written: their rows only reach their own rows), so a
    # partial's rows are [token, 2048] = [token, o_proj K chunk, 512] (the merge's
    # tiles are boxes); lse is stored [split, head, token].
    q8 = torch.empty((pad_rows, heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    # (several requests: each request's 64 query rows, a split's q tile)
    q8_r = q8.view(reqs, rows_n, head_dim)
    # The window's FP8 K / V rows (the merge reads them; then the cache write).
    k_win = torch.empty((pad_rows, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    v_win = torch.empty((pad_rows, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    # The pool comes as int64 words: a served pool's FP8 view passes 2^31 elements, which
    # would widen every index of the kernel to int64 (Helion sizes index math by its
    # arguments). The splits read the FP8 view (TMA page boxes: per-dim coordinates);
    # the cache write copies words.
    assert kv_cache.dtype == torch.int64, kv_cache.dtype
    kv_words = kv_cache
    kv_cache = kv_words.view(torch.float8_e4m3fn)
    k_win_w = k_win.view(torch.int64)
    v_win_w = v_win.view(torch.int64)
    att_ws = torch.empty(
        (reqs * r_slots, rows_n, head_dim), dtype=torch.bfloat16, device=dev
    )
    lse_ws = torch.empty((reqs * r_slots, rows_n), dtype=torch.float32, device=dev)
    att_grp = att_ws.view(reqs * r_groups, merge_n, lanes_n, heads, head_dim)
    kv_pages = kv_cache.view(2, kv_cache.size(1) // page, page, head_dim)

    # Checks: what SGLang materializes (one tensor per writing root: q, gate and
    # k | v columns of qkv_proj's output, q / k after norm and rope, attention).
    q_x = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=dev)
    g_x = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=dev)
    kv_x = torch.empty((tokens, 2, head_dim), dtype=torch.bfloat16, device=dev)
    q_rope = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=dev)
    k_rope = torch.empty((tokens, head_dim), dtype=torch.bfloat16, device=dev)
    attn = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=dev)

    # o_proj: K chunks of 2 heads.
    op_chunks = 4
    op_chunk_k = q_width // op_chunks
    # (several requests: rows to o_proj's token tile, ``token_lanes``; those past the
    # window never stored, so its boxes read no row out of bounds)
    op_rows = (
        tokens
        if reqs == 1
        else (16 if tokens <= 16 else 1 << (tokens - 1).bit_length())
    )
    attn_fp8 = torch.empty((op_rows, q_width), dtype=torch.float8_e4m3fn, device=dev)
    attn_fp8_chunked = attn_fp8.view(op_rows, op_chunks, op_chunk_k)
    op_weight_chunked = o_proj_weight.view(hidden, op_chunks, op_chunk_k)
    op_partials = torch.empty(
        (op_chunks, tokens, hidden), dtype=torch.float32, device=dev
    )

    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )
    output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    residual_output = torch.empty_like(output)
    # (over 2 requests: 2048 columns a task, the publish's tasks one round)
    communication_n = 512 if reqs <= 2 else 2048
    norm_tasks = hidden // communication_n
    norm_partial = torch.empty((tokens, norm_tasks), dtype=torch.float32, device=dev)
    norm_input = torch.empty((tokens, hidden), dtype=torch.float32, device=dev)

    # Programmatic dependent launch: wait for the previous kernel at entry.
    hl.pdl_wait()
    # The code toward L2 first: in a decoder layer the MoE's weight stream evicted it.
    hl.prefetch_code()
    # q rows of each head: 64-row tasks, one FP8 K chunk each (several requests:
    # 128-row tasks, so the projections' tasks are one wave).
    for iq_h, iq_n, iq_c, iq_t in hl.tile(
        [heads, head_dim, ip_chunks, tokens],
        block_size=[1, 64 if reqs == 1 else 128, 1, None],
    ):
        iq_acc = hl.zeros([iq_n, iq_t], dtype=torch.float32)
        for iq_k in hl.tile(chunk_k):
            iq_acc = hl.dot(
                hl.load(
                    qg_weight,
                    [iq_h.begin, 0, iq_n, iq_c.begin, iq_k],
                    eviction_policy="evict_first",
                ),
                (
                    hidden_chunked[iq_t, iq_c.begin, iq_k]
                    if fp8_in
                    else torch.clamp(
                        hidden_chunked[iq_t, iq_c.begin, iq_k].to(torch.float32)
                        * (1.0 / qkv_scales[0]),
                        -FP8_MAX,
                        FP8_MAX,
                    ).to(torch.float8_e4m3fn)
                ).T,
                acc=iq_acc,
            )
        q_parts[iq_c.begin, iq_t, iq_h.begin, iq_n] = iq_acc.T

    # k | v rows (one request: each task also writes the window lanes' rope table;
    # several requests: the k prep gathers its request's).
    for ik_s, ik_n, ik_c, ik_t in hl.tile(
        [2, head_dim, ip_chunks, tokens], block_size=[1, 128, 1, None]
    ):
        if reqs == 1:
            ik_lanes = hl.arange(lanes_n)
            ik_live = ik_lanes < tokens
            ik_lane = torch.where(ik_live, ik_lanes, 0)
            ik_rot = hl.arange(head_dim) % 32
            ik_pos = hl.load(
                positions, [hl.load(axis_map, [ik_rot])[None, :], ik_lane[:, None]]
            )
            hl.store(
                rope_cs,
                [0, ik_lane[:, None], hl.arange(head_dim)[None, :]],
                hl.load(cos_sin_cache, [ik_pos, ik_rot[None, :]]),
                extra_mask=ik_live[:, None],
            )
            hl.store(
                rope_cs,
                [1, ik_lane[:, None], hl.arange(head_dim)[None, :]],
                hl.load(cos_sin_cache, [ik_pos, (ik_rot + 32)[None, :]]),
                extra_mask=ik_live[:, None],
            )
        ik_acc = hl.zeros([ik_n, ik_t], dtype=torch.float32)
        for ik_k in hl.tile(chunk_k):
            ik_acc = hl.dot(
                hl.load(
                    kv_weight,
                    [ik_s.begin, ik_n, ik_c.begin, ik_k],
                    eviction_policy="evict_first",
                ),
                (
                    hidden_chunked[ik_t, ik_c.begin, ik_k]
                    if fp8_in
                    else torch.clamp(
                        hidden_chunked[ik_t, ik_c.begin, ik_k].to(torch.float32)
                        * (1.0 / qkv_scales[0]),
                        -FP8_MAX,
                        FP8_MAX,
                    ).to(torch.float8_e4m3fn)
                ).T,
                acc=ik_acc,
            )
        kv_parts[ik_c.begin, ik_t, ik_s.begin, ik_n] = ik_acc.T

    # gate rows of each head (read by the merge only).
    for ig_h, ig_n, ig_c, ig_t in hl.tile(
        [heads, head_dim, ip_chunks, tokens], block_size=[1, 128, 1, None]
    ):
        ig_acc = hl.zeros([ig_n, ig_t], dtype=torch.float32)
        for ig_k in hl.tile(chunk_k):
            ig_acc = hl.dot(
                hl.load(
                    qg_weight,
                    [ig_h.begin, 1, ig_n, ig_c.begin, ig_k],
                    eviction_policy="evict_first",
                ),
                (
                    hidden_chunked[ig_t, ig_c.begin, ig_k]
                    if fp8_in
                    else torch.clamp(
                        hidden_chunked[ig_t, ig_c.begin, ig_k].to(torch.float32)
                        * (1.0 / qkv_scales[0]),
                        -FP8_MAX,
                        FP8_MAX,
                    ).to(torch.float8_e4m3fn)
                ).T,
                acc=ig_acc,
            )
        g_parts[ig_c.begin, ig_t, ig_h.begin, ig_n] = ig_acc.T

    # q prep per head: norm + rope (BF16), FP8 with scale 1 (several requests: per
    # (head, request), its 8 lanes; a lane past the window holds lane 0's values).
    for qp_h, qp_t in hl.tile(
        [heads, tokens if reqs == 1 else pad_rows], block_size=[1, lanes_n]
    ):
        qp_head = qp_h.begin
        qp_w1 = hl.load(q_norm_weight, [hl.arange(head_dim)]).to(torch.float32) + 1.0
        qp_scale = qkv_scales[1]
        if reqs == 1:
            qp_cos, qp_sin = _rope_tables(
                cos_sin_cache, positions, axis_map, qp_t, tokens, head_dim
            )
            qp_x, qp_out = _norm_rope_head(
                q_parts,
                ip_chunks,
                qp_scale,
                qp_t,
                qp_head,
                qp_w1,
                qp_cos,
                qp_sin,
                head_dim,
            )
            q_x[qp_t, qp_head, :] = qp_x.to(torch.bfloat16)
            q_rope[qp_t, qp_head, :] = qp_out.to(torch.bfloat16)
        else:
            qp_lanes = qp_t.index - qp_t.begin
            qp_live = qp_lanes < win
            qp_row = qp_t.id * win + torch.where(qp_live, qp_lanes, 0)
            qp_cos, qp_sin = _rope_rows(
                cos_sin_cache, positions, axis_map, qp_row, head_dim
            )
            qp_x, qp_out = _norm_rope_x(
                _proj_rows(
                    q_parts, ip_chunks, qp_scale, qp_row, qp_live, qp_head, head_dim
                ),
                qp_w1,
                qp_cos,
                qp_sin,
                head_dim,
            )
            qp_cols = hl.arange(head_dim)
            hl.store(
                q_x,
                [qp_row[:, None], (qp_head + qp_row * 0)[:, None], qp_cols[None, :]],
                qp_x.to(torch.bfloat16),
                extra_mask=qp_live[:, None],
            )
            hl.store(
                q_rope,
                [qp_row[:, None], (qp_head + qp_row * 0)[:, None], qp_cols[None, :]],
                qp_out.to(torch.bfloat16),
                extra_mask=qp_live[:, None],
            )
        q8[qp_t, qp_head, :] = qp_out.to(torch.float8_e4m3fn)

    # k prep (norm + rope, BF16) and v (BF16): the window's FP8 K / V rows
    # (* (1 / scale)).
    # (several requests: per request, its 8 lanes; the rope table gathered here)
    for kp_t in hl.tile(
        tokens if reqs == 1 else pad_rows, block_size=2 if reqs == 1 else lanes_n
    ):
        kp_w1 = hl.load(k_norm_weight, [hl.arange(head_dim)]).to(torch.float32) + 1.0
        kp_scale = qkv_scales[1]
        kp_kscale = kv_scales[0]
        kp_vscale = kv_scales[1]
        if reqs == 1:
            kp_rlane = torch.where(kp_t.index < tokens, kp_t.index, 0)
            kp_rcols = hl.arange(head_dim)
            kp_cos = hl.load(rope_cs, [0, kp_rlane[:, None], kp_rcols[None, :]])
            kp_sin = hl.load(rope_cs, [1, kp_rlane[:, None], kp_rcols[None, :]])
            kp_k, kp_v = _proj_kv(kv_parts, ip_chunks, kp_scale, kp_t)
        else:
            kp_lanes = kp_t.index - kp_t.begin
            kp_live = kp_lanes < win
            kp_row = kp_t.id * win + torch.where(kp_live, kp_lanes, 0)
            kp_cos, kp_sin = _rope_rows(
                cos_sin_cache, positions, axis_map, kp_row, head_dim
            )
            kp_k = _proj_rows(
                kv_parts, ip_chunks, kp_scale, kp_row, kp_live, 0, head_dim
            )
            kp_v = _proj_rows(
                kv_parts, ip_chunks, kp_scale, kp_row, kp_live, 1, head_dim
            )
        kp_x, kp_out = _norm_rope_x(kp_k, kp_w1, kp_cos, kp_sin, head_dim)
        if reqs == 1:
            kv_x[kp_t, 0, :] = kp_x.to(torch.bfloat16)
            kv_x[kp_t, 1, :] = kp_v.to(torch.bfloat16)
            k_rope[kp_t, :] = kp_out.to(torch.bfloat16)
        else:
            kp_cols = hl.arange(head_dim)
            hl.store(
                kv_x,
                [kp_row[:, None], (kp_row * 0)[:, None], kp_cols[None, :]],
                kp_x.to(torch.bfloat16),
                extra_mask=kp_live[:, None],
            )
            hl.store(
                kv_x,
                [kp_row[:, None], (kp_row * 0 + 1)[:, None], kp_cols[None, :]],
                kp_v.to(torch.bfloat16),
                extra_mask=kp_live[:, None],
            )
            hl.store(
                k_rope,
                [kp_row[:, None], kp_cols[None, :]],
                kp_out.to(torch.bfloat16),
                extra_mask=kp_live[:, None],
            )
        k_win[kp_t, :] = (kp_out * kp_kscale).to(torch.float8_e4m3fn)
        # V stored finite (NaN / inf as 0): the next step's splits read this
        # window's slots past their cache_end (its rejected drafts) with a P of 0.
        kp_vq = kp_v * kp_vscale
        kp_vq = torch.where(torch.abs(kp_vq) < float("inf"), kp_vq, 0.0)
        v_win[kp_t, :] = kp_vq.to(torch.float8_e4m3fn)

    # Cache splits, one task per persistent worker (the shared block's proportional
    # plan): request r takes the contiguous workers from r + (W - R) C_r // T (C_r its
    # predecessors' committed steps, T the batch's; one each at least, the rest in
    # proportion to the steps; one request: every worker). Split s of a request
    # attends pages [lo, hi) of its committed keys, at most one split per 2 pages
    # (fewer partials to merge at short prefixes; below 128 pages, an odd count leaves
    # one split a single page); its partial at the request's slot s. The first page is
    # loaded ahead of q, so the ring streams it before q is ready.
    for cs_s in hl.tile([r_splits], block_size=[1]):
        cs_first, cs_count = fd.proportional_plan(
            fd.request_steps(seq_lens, reqs, win, page), r_splits
        )
        cs_req, split, cs_n = fd.proportional_split(cs_s[0].begin, cs_first, cs_count)
        cache_end = seq_lens[cs_req] - win
        bmm1_log2 = kv_scales[2]
        out_scale = kv_scales[3] / 256.0
        if reqs == 1:
            q_tile = q8[:, :, :].reshape(rows_n, head_dim)
        else:
            q_tile = q8_r[cs_req, :, :]
        blocks = (cache_end + page - 1) // page
        lo, hi, _active = fd.split_pages(split, cs_n, blocks, 2)
        keys = hl.arange(page)
        run_max = hl.full([rows_n], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([rows_n], dtype=torch.float32)
        acc = hl.zeros([rows_n, head_dim], dtype=torch.float32)
        for blk in hl.grid(lo, hi, 2):
            pg_a = page_table[cs_req, blk]
            pg_b = page_table[cs_req, torch.minimum(hi * 0 + blk + 1, hi - 1)]
            key_a = kv_pages[0, pg_a, :, :]
            key_b = kv_pages[0, pg_b, :, :]
            value_a = kv_pages[1, pg_a, :, :]
            value_b = kv_pages[1, pg_b, :, :]
            # Column-only masks (this step's window stays out of the splits: the merge adds
            # it), computed before the step's dots.
            valid_a = (blk * page + keys < cache_end)[None, :]
            valid_b = ((blk * page + page + keys < cache_end) & (blk + 1 < hi))[None, :]
            run_max, run_sum, acc = fd.attend_step(
                q_tile,
                [key_a, key_b],
                [value_a, value_b],
                [valid_a, valid_b],
                run_max,
                run_sum,
                acc,
                bmm1_log2,
                True,
            )
        cs_part, cs_lse = fd.split_finish(acc, run_max, run_sum, out_scale)
        att_ws[cs_req * r_slots + split, :, :] = cs_part
        lse_rows = hl.arange(rows_n)
        hl.store(
            lse_ws,
            [
                cs_req * r_slots + split,
                (lse_rows % heads) * lanes_n + lse_rows // heads,
            ],
            cs_lse,
        )

    # The window's K / V into their cache slots (after every cache reader: the splits; the merge's window reads k_win / v_win).
    # (several requests: per request, its 8 lanes)
    for _wr_t in hl.tile(
        1 if reqs == 1 else pad_rows, block_size=1 if reqs == 1 else lanes_n
    ):
        wr_lanes = hl.arange(lanes_n)
        wr_live = wr_lanes < win
        wr_lane = torch.where(wr_live, wr_lanes, 0)
        wr_slot = hl.load(
            cache_loc,
            [wr_lane if reqs == 1 else _wr_t.id * win + wr_lane],
            extra_mask=wr_live,
        )
        wr_cols = hl.arange(head_dim // 8)  # (int64 words of a row)
        hl.store(
            kv_words,
            [0, wr_slot[:, None], wr_cols[None, :]],
            hl.load(
                k_win_w,
                [(wr_lanes if reqs == 1 else _wr_t.index)[:, None], wr_cols[None, :]],
            ),
            extra_mask=wr_live[:, None],
        )
        hl.store(
            kv_words,
            [1, wr_slot[:, None], wr_cols[None, :]],
            hl.load(
                v_win_w,
                [(wr_lanes if reqs == 1 else _wr_t.index)[:, None], wr_cols[None, :]],
            ),
            extra_mask=wr_live[:, None],
        )

    # Merge, per (head, merge_cols columns): the window's partial, then the active
    # splits' (those past the committed pages hold nothing) in a fixed order (by group
    # of per_box splits, then by slot); the output gate; o_proj's static FP8 input.
    # (several requests: per (head, 32 columns, request), its 8 lanes)
    for mg_j, mg_h, mg_cb, mg_t in hl.tile(
        [op_chunks, 2, head_dim, lanes_n if reqs == 1 else pad_rows],
        block_size=[1, 1, mg_cols_n, lanes_n],
    ):
        mg_head = mg_j.begin * 2 + mg_h.begin
        mg_cols = mg_cb.begin + hl.arange(mg_cols_n) if reqs == 1 else mg_cb.index
        mg_lanes = mg_t.index if reqs == 1 else mg_t.index - mg_t.begin
        mg_req = 0 if reqs == 1 else mg_t.id
        mg_live = mg_lanes < win
        mg_lane = torch.where(mg_live, mg_lanes, 0)
        mg_gscale = qkv_scales[1]
        mg_oscale = 1.0 / o_scales[0]
        # The gate (its GEMM long done): loaded ahead of the partials' wait.
        mg_gate = hl.zeros(
            [lanes_n, mg_cols_n] if reqs == 1 else [mg_t, mg_cb], dtype=torch.float32
        )
        for mg_c in hl.static_range(ip_chunks):
            mg_gate = mg_gate + hl.load(
                g_parts,
                [
                    mg_c,
                    (mg_lane if reqs == 1 else mg_req * win + mg_lane)[:, None],
                    (mg_head + mg_lane * 0)[:, None],
                    mg_cols[None, :],
                ],
                extra_mask=mg_live[:, None],
            )
        mg_gate16 = (mg_gate * mg_gscale).to(torch.bfloat16)
        # The window's own keys (causal: token i sees keys j <= i) for this head's
        # query rows, ahead of the splits' wait: scores, then P V on this task's 32
        # columns over the 8 key lanes (lanes past the window selected away), the
        # BF16 partial and lse a window split would store.
        wm_bmm1 = kv_scales[2]
        wm_oscale = kv_scales[3] / 256.0
        wm_keys = hl.arange(lanes_n)
        wm_valid = (wm_keys[None, :] <= mg_lane[:, None]) & (wm_keys[None, :] < win)
        mg_new, mg_lse_new = fd.window_partial(
            q8[mg_t, mg_head, :],
            k_win[:, :] if reqs == 1 else k_win[mg_t, :],
            v_win[:, mg_cb] if reqs == 1 else v_win[mg_t, mg_cb],
            wm_valid,
            wm_bmm1,
            wm_oscale,
            True,
        )
        mg_cache_end = seq_lens[mg_req] - win
        # The request's active splits (its split count under the proportional plan;
        # split 0 writes lse -inf with no committed keys).
        _, mg_count = fd.proportional_plan(
            fd.request_steps(seq_lens, reqs, win, page), r_splits
        )
        mg_active = fd.active_splits(
            fd.proportional_count(mg_req, mg_count),
            (mg_cache_end + page - 1) // page,
            2,
        )
        # One pass over the active groups (as many as the request's splits fill: 1 to
        # r_groups) of merge_n splits, [split, token, cols] boxes: each group's lse and
        # partials into the running max, weight sum and weighted sum, which start at the
        # window's partial and are rescaled when the max grows (fixed order: by group,
        # then by slot). Splits past the active ones hold anything (NaN included):
        # selected away, not multiplied by 0. (The two-pass form, the groups' lse max
        # first, waits for one more serial walk over the groups: B=8 128K +0.3..0.5 us.)
        mg_ids = hl.arange(merge_n)
        mg_groups = (mg_active + merge_n - 1) // merge_n
        mg_max = mg_lse_new
        mg_den, mg_num = fd.merge_add_one(
            mg_max * 0.0, mg_new * 0.0, mg_max, mg_lse_new, mg_new
        )
        for mg_g in hl.grid(mg_groups):
            mg_use = mg_g * merge_n + mg_ids < mg_active
            mg_max, mg_den, mg_num = fd.merge_group(
                mg_max,
                mg_den,
                mg_num,
                hl.load(
                    lse_ws,
                    [
                        (mg_req * r_slots + mg_g * merge_n + mg_ids)[:, None],
                        (mg_head * lanes_n + mg_lanes)[None, :],
                    ],
                    extra_mask=mg_use[:, None],
                ),
                att_grp[
                    mg_req * r_groups + mg_g,
                    :,
                    :,
                    mg_head,
                    mg_cb,
                ],
                mg_use,
            )
        mg_attn = fd.merge_finish(mg_den, mg_num).to(torch.bfloat16)
        hl.store(
            attn,
            [
                (mg_lane if reqs == 1 else mg_req * win + mg_lane)[:, None],
                (mg_head + mg_lane * 0)[:, None],
                mg_cols[None, :],
            ],
            mg_attn,
            extra_mask=mg_live[:, None],
        )
        mg_gated = (
            mg_attn.to(torch.float32) * torch.sigmoid(mg_gate16.to(torch.float32))
        ).to(torch.bfloat16)
        hl.store(
            attn_fp8_chunked,
            [
                (mg_lane if reqs == 1 else mg_req * win + mg_lane)[:, None],
                (mg_j.begin + mg_lane * 0)[:, None],
                (mg_h.begin * head_dim + mg_cols)[None, :],
            ],
            torch.clamp(mg_gated.to(torch.float32) * mg_oscale, -FP8_MAX, FP8_MAX).to(
                torch.float8_e4m3fn
            ),
            extra_mask=mg_live[:, None],
        )
        hl.store(
            g_x,
            [
                (mg_lane if reqs == 1 else mg_req * win + mg_lane)[:, None],
                (mg_head + mg_lane * 0)[:, None],
                mg_cols[None, :],
            ],
            mg_gate16,
            extra_mask=mg_live[:, None],
        )

    # o_proj: FP8 K chunks (2 heads) of 128 output rows.
    for op_tile_n, op_tile_c, op_tile_t in hl.tile(
        [hidden, op_chunks, tokens], block_size=[128, 1, None]
    ):
        op_acc = hl.zeros([op_tile_n, op_tile_t], dtype=torch.float32)
        for op_tile_k in hl.tile(op_chunk_k):
            op_acc = hl.dot(
                hl.load(
                    op_weight_chunked,
                    [op_tile_n, op_tile_c.begin, op_tile_k],
                    eviction_policy="evict_first",
                ),
                attn_fp8_chunked[op_tile_t, op_tile_c.begin, op_tile_k].T,
                acc=op_acc,
            )
        op_partials[op_tile_c.begin, op_tile_t, op_tile_n] = op_acc.T

    # This rank's o_proj output, the GEMM's BF16 result, into the symmetric partial.
    for pb_tile_t, pb_tile_n in hl.tile(
        [tokens, hidden], block_size=[1, communication_n]
    ):
        pb_token = pb_tile_t.begin
        pb_scale = o_scales[1]
        pb_sum = torch.sum(op_partials[:, pb_token, pb_tile_n], dim=0)
        symmetric_partial[pb_token, pb_tile_n] = (pb_sum * pb_scale).to(torch.bfloat16)

    # The next kernel may launch once this one reaches its all-reduce.
    hl.pdl_launch_dependents()

    # Each token's sum over ranks (in rank order), then the residual. With
    # ``local_partial`` the caller all-reduces the partial: this root and the norm's
    # are empty (one row of tasks each).
    for comm_tile_t, comm_tile_n in hl.tile(
        [1 if local_partial else tokens, hidden], block_size=[1, communication_n]
    ):
        if not local_partial:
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
            if reqs == 1:
                norm_partial[comm_token, comm_tile_n.begin // communication_n] = (
                    torch.sum(comm_sum * comm_sum)
                )
            else:  # (at the tile id, whose interval the norm's DSMEM transport takes)
                norm_partial[comm_token, comm_tile_n.id] = torch.sum(
                    comm_sum * comm_sum
                )
            norm_input[comm_token, comm_tile_n] = comm_sum
    for norm_tile_t, norm_tile_n in hl.tile(
        [1 if local_partial else tokens, hidden], block_size=[1, communication_n]
    ):
        if not local_partial:
            norm_token = norm_tile_t.begin
            norm_w = norm_weight[norm_tile_n].to(torch.float32)
            norm_scale = torch.rsqrt(
                torch.sum(norm_partial[norm_token, :]) / hidden + NORM_EPS
            )
            output[norm_token, norm_tile_n] = (
                norm_input[norm_token, norm_tile_n] * norm_scale * norm_w
            ).to(torch.bfloat16)

    return output, residual_output, q_x, g_x, kv_x, q_rope, k_rope, attn, attn_fp8


def _wide_indexing(spec) -> list[str]:
    """``indexing`` of a several-request binding: ``_POINTER_OPS``' accesses by
    kind, tensor and occurrence (the n-th load of a tensor), as their positions
    shift in these images (the splits read q8 through its per-request view q8_r);
    every other access a tensor descriptor where it can be."""
    occurrence = collections.Counter(_POINTER_OPS.values())
    seen = collections.Counter()
    picked = set()
    for fact in sorted(spec.memory_op_facts, key=lambda f: f.indexing_index):
        tensor = "q8" if fact.tensor_name == "q8_r" else fact.tensor_name
        name = f"{fact.kind} {tensor}"
        if seen[name] < occurrence[name]:
            picked.add(fact.indexing_index)
        seen[name] += 1
    # (with ``local_partial`` the all-reduce's and the norm's accesses are gone)
    missing = {n for n in occurrence if seen[n] < occurrence[n]}
    assert missing <= _LOCAL_ONLY, missing
    assert len(picked) == sum(min(seen[n], k) for n, k in occurrence.items()), picked
    count = len(spec.default_config().config["indexing"])
    return ["pointer" if op in picked else "tensor_descriptor" for op in range(count)]


# The norm's cluster slabs (``cross_loop_dsmem`` entries by their load's tensor).
_NORM_SLABS = frozenset({"norm_partial", "norm_input"})


def split_plan(device, requests: int, max_pages: int) -> tuple:
    """The kernel's split plan arguments (splits, merge_cols, per_box, slots) for ``requests``
    requests (``max_pages``: the page table's width, unused): one split task per persistent
    worker (SMs x the config's num_sm_multiplier, 1) under the shared block's proportional
    plan, 8 merge row tiles of 8 rows (heads x window lanes), head dim 256, and the slots
    of a request that holds every worker but one per other request (W - R + 1). Callers
    pass it (a user call in the kernel's host code would drop its TMA descriptors)."""
    del max_pages
    workers = helion.runtime.get_num_sm(device)
    cols, per_box, slots = fd.merge_plan(
        workers, requests, 8, 256, workers - requests + 1, 8, 16384
    )
    return (workers, cols, per_box, slots)


def token_lanes(rows: int) -> int:
    """The projections' token tile of ``rows`` window rows (16 up to 16 rows; a
    power of two over 16)."""
    return 16 if rows <= 16 else 1 << (rows - 1).bit_length()


def mk_config(bound) -> helion.Config:
    """The config for ``bound``'s requests: one request's is the kernel's own, the
    served B=1 image. Several requests' rows: the q, k | v, gate and o_proj token
    tiles at every row (each weight tile streams once a step); the q rows' K step
    128 (their 128-row weight box and the BF16 input box: K step 256 is out of
    shared memory from 32 lanes; 3 stages of it +0.4 us at B=3, 3148424), the q,
    k | v and gate K steps 64 from 32 lanes; 4 ring stages at 16 lanes, 5 from
    32; the partial's in-band words Lamport words (as the GDN mixer's); over
    2 requests up to 32 rows the norm's row sums and input over DSMEM (the
    all-reduce's 2 tasks a token one wave, clusters of 2: B=3 -0.7 us; at 2
    requests its 8 tasks a token would make clusters of 8, +8.3 us, 3150787)."""
    base = qwen3_5_attn_mixer_tp4.configs[0]
    reqs = bound.fake_args[12].size(0)
    if reqs == 1:
        return base
    lanes = token_lanes(bound.fake_args[0].size(0))
    spec = bound.config_spec
    default = spec.default_config().config
    blocks = list(base.config["block_sizes"])
    for i in (0, 2, 4, 6):  # the q, k | v, gate and o_proj token tiles
        blocks[i] = lanes
    for i in (1, 3, 5):  # the q, k | v and gate K steps
        blocks[i] = 128 if lanes <= 16 else 64
    config = dict(base.config)
    config.update(
        block_sizes=blocks,
        indexing=_wide_indexing(spec),
        range_warp_specializes=[True] * len(default["range_warp_specializes"]),
        cross_loop_dsmem=[
            reqs > 2 and lanes <= 32 and facts is not None and facts.name in _NORM_SLABS
            for facts in spec.cross_loop_dsmem_slabs
        ],
    )
    # Lamport words for every transport entry that can take them (none with
    # ``local_partial``).
    config["cross_loop_transport"] = lamport_transports(bound)
    # The rings as deep as shared memory holds (227 KB a CTA): the MMA partition
    # issues the projections' and the split loop's dots on a channel of its own
    # beside the body's, each num_stages deep. At 16 lanes 4 stages (B=2 192 KB;
    # 5 took 228 KB; K step 64 at 5 stages: 128K flat, 32K / 8K +0.8 / +0.5 us).
    # At 64 lanes the projections' slot is a 16 KB weight box and a 16 KB input
    # box at K step 128, so 3 stages (192 KB): the split loop's page boxes too
    # shallow at long context (B=5-8 128K +8.2..+12.4 us vs 500b8bbcc's 5). K
    # step 64 halves the slot: 5 stages in 213 KB, B=5-8 128K +1.1..+2.5 (8K
    # +0.0..+1.0; 4 stages of it +3.0..+5.1 at 128K). At 32 lanes too (213 KB):
    # B=3-4 128K -0.5 / -0.8 vs 4 stages at K step 128, 32K +0.3 / -0.3.
    config["num_stages"] = 4 if lanes <= 16 else 5
    if os.environ.get("Q35_ATTN_STAGES"):  # (probe)
        config["num_stages"] = int(os.environ["Q35_ATTN_STAGES"])
    # The ring's two one-warp producers recompute the proportional plan: 40 registers
    # each (the rule's 24 spills it; 40, 56 and 80 time the same); the one-warp MMA
    # partition issuing the split loop's dots shares their warpgroup, which runs at
    # its members' highest budget.
    config["worker_registers"] = [40, 40, 40]
    return helion.Config(**config)


# The same source without the one-request config, for several requests (static
# shapes: ``mk_config`` derives each width's config).
_qwen3_5_attn_mixer_tp4_rows = helion.kernel(
    qwen3_5_attn_mixer_tp4.fn,
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)


def compile_kernel(args: tuple):
    """``qwen3_5_attn_mixer_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    from pretuned_kernels.megakernels._ring_config import compiled

    one = args[12].size(0) == 1
    kernel = qwen3_5_attn_mixer_tp4 if one else _qwen3_5_attn_mixer_tp4_rows
    return compiled(kernel, mk_config, args)


def _call(*args: object) -> tuple:
    """The kernel on ``args``: its own config for one request, ``mk_config``'s for
    several (``compile_kernel``)."""
    if args[12].size(0) == 1:
        return qwen3_5_attn_mixer_tp4(*args)
    return compile_kernel(args)(*args)


# Q35_ATTN_LOCAL=1 (several requests): the kernel stops at its o_proj partial
# (``local_partial``), the caller's all-reduce; the check judges up to the partial.
LOCAL = os.environ.get("Q35_ATTN_LOCAL") == "1" and s.B > 1
# Q35_ATTN_FP8IN=1: the input handed over in qkv_proj's static FP8 (as a producer that
# quantizes it would).
FP8IN = os.environ.get("Q35_ATTN_FP8IN") == "1"


def _args(*args: object) -> tuple:
    """``s.kernel_args(*args)``, + ``local_partial`` under ``LOCAL``; the input in FP8
    under ``FP8IN``."""
    out = s.kernel_args(*args)
    if FP8IN:
        out = (sglang_quant(out[0], args[0]["qkv_input_scale"]), *out[1:])
    return (*out, *((True,) if LOCAL else ()))


# The committed prefix lengths the check and the timing run at.
CHECK_PREFIXES = tuple(
    int(p)
    for p in os.environ.get("Q35_ATTN_CHECK_PREFIXES", "77,2048,8192,8100").split(",")
)
BENCHMARK_PREFIXES = tuple(
    int(p) for p in os.environ.get("Q35_ATTN_PREFIXES", "2048,8192").split(",")
)


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every stage against SGLang's target-verify path (trtllm_mha backend, FP8 KV
    cache), each reference fed with the megakernel's previous stage (so each
    stage's error is its own): torch's FP8 qkv_proj, then
    ``fused_qk_gemma_rmsnorm_rope_gate``, ``fused_fp8_qkv_kv_cache`` (the KV
    cache must match bitwise) + FlashInfer's TRT-LLM decode kernel
    (``q_len_per_req = T``), ``fused_sigmoid_mul`` + ``static_quant_fp8``, torch
    for the FP8 o_proj and the all-reduce (FP32 sum in rank order) + residual
    and GemmaRMSNorm. The attention output is also judged against the exact FP32
    attention of the same FP8 inputs: no worse than 1.5x the TRT-LLM kernel's
    own error (both round P to E4M3 their own way). The "chain" rows run SGLang's
    whole sequence from the inputs. A second launch on the same inputs and state
    must be bitwise equal. Several requests (``_setup.B``): request b's committed
    prefix the case's + 37 b; with ``LOCAL`` the check stops at the partial."""
    rank = group.rank()
    dev = torch.device("cuda", torch.cuda.current_device())
    rope = s.rope_tables(dev)
    partials = symmetric_partials(s.ROWS, s.HIDDEN, group.group_name, dev)

    def run(layer, state, x, partial):
        out = _call(*_args(layer, state, x, rope, partial, group.group_name))
        torch.cuda.synchronize()
        return out, partial.clone()

    layer = s.make_layer(100 + rank, dev)
    norm_weight = layer["norm_weight"]
    ok = True
    for ci, prefix in enumerate(CHECK_PREFIXES):
        x = s.make_inputs(300 + 10 * ci + rank, dev)
        # The residual is replicated across TP ranks; so is the request's state
        # (its seed has no rank: every rank holds the same K / V values, as a
        # rank pair holding one KV head would).
        x["residual"] = s.make_inputs(999 + ci, dev)["residual"]
        state0 = s.make_state(200 + 10 * ci, prefix, dev)
        sk = s.clone_state(state0)
        outs, partial = run(layer, sk, x, partials[0])
        # (o_proj's FP8 input: its window rows)
        outs = (*outs[:-1], outs[-1][: s.ROWS])
        output, residual_out, q_x, g_x, kv_x, q_rope, k_rope, attn, attn8 = outs
        # qkv_proj's output as SGLang lays it out: [q_h | gate_h] x 8, k, v.
        qkv = torch.cat(
            (
                torch.stack((q_x, g_x), dim=2).reshape(s.ROWS, -1),
                kv_x.reshape(s.ROWS, -1),
            ),
            dim=1,
        )
        q_rope = q_rope.reshape(s.ROWS, -1)
        attn = attn.reshape(s.ROWS, -1)
        rows = []
        # qkv_proj (from the hidden input)
        ok &= report(rows, "qkv_proj", qkv, s.torch_qkv(x["hidden"], layer), 1e-2)
        # q / k norm + rope, gate (on the kernel's qkv)
        q_ref, k_ref, v_in, gate = s.sglang_qk_prep(qkv, layer, rope, state0)
        ok &= report(rows, "q norm+rope", q_rope, q_ref, 1e-2)
        ok &= report(rows, "k norm+rope", k_rope, k_ref, 1e-2)
        # attention + KV-cache write (on the kernel's q / k / v)
        sr = s.clone_state(state0)
        attn_ref = s.sglang_attention(q_rope, k_rope, v_in, layer, sr)
        exact = s.exact_attention(q_rope, sr)
        _, rel_x = errors(attn, exact)
        _, rel_rx = errors(attn_ref, exact)
        ok &= report(rows, "attention vs TRT-LLM", attn, attn_ref, 5e-2)
        good = rel_x < max(1.5 * rel_rx, 1e-2)
        rows.append(
            f"  {'attention vs exact':<22} rel-rms {rel_x:.3g} (TRT-LLM {rel_rx:.3g})"
            + ("" if good else "  <-- FAIL")
        )
        ok &= good
        for name in ("k_cache", "v_cache"):
            ok &= report(rows, name, sk[name], sr[name], 0, bitwise=True)
        # output gate + o_proj's FP8 input (on the kernel's attention output)
        ok &= bytes_equal(
            rows,
            "gate + fp8 input",
            attn8,
            sglang_quant(s.sglang_gate(attn, gate), layer["o_input_scale"]),
        )
        # o_proj (on the kernel's FP8 input), AR + residual + norm (on its partials)
        partial_ref = s.torch_o_proj(attn8, layer)
        ok &= report(rows, "o_proj partial", partial, partial_ref, 1e-2)
        if not LOCAL:
            out_ref, res_ref = all_reduce_norm(
                partial, x["residual"], norm_weight, NORM_EPS
            )
            ok &= report(rows, "residual_out", residual_out, res_ref, 1e-2)
            ok &= report(rows, "normed output", output, out_ref, 1e-2)
        # the whole SGLang chain from the inputs
        sch = s.clone_state(state0)
        qkv_ch = s.torch_qkv(x["hidden"], layer)
        q_ch, k_ch, v_ch, g_ch = s.sglang_qk_prep(qkv_ch, layer, rope, state0)
        a_ch = s.sglang_attention(q_ch, k_ch, v_ch, layer, sch)
        p_ch = s.torch_o_proj(
            sglang_quant(s.sglang_gate(a_ch, g_ch), layer["o_input_scale"]), layer
        )
        o_ch, r_ch = all_reduce_norm(p_ch, x["residual"], norm_weight, NORM_EPS)
        ok &= report(rows, "chain attention", attn, a_ch, 5e-2)
        # The partial is judged against the exact chain (the same gate, FP8 input and
        # o_proj on the exact attention of the chain's q): within 1.5x the SGLang
        # chain's error, the margin of "attention vs exact" (both chains' FP8 input
        # rounding dominates it: B=1 rows reach 1.08x). The two chains' difference
        # sums their errors (~0.05 at 128K), so it keeps only a sanity bound.
        a_x = s.exact_attention(q_ch, sch).to(a_ch.dtype)
        p_x = s.torch_o_proj(
            sglang_quant(s.sglang_gate(a_x, g_ch), layer["o_input_scale"]), layer
        )
        ok &= report(rows, "chain partial", partial, p_ch, 1e-1)
        _, rel_p = errors(partial, p_x)
        _, rel_rp = errors(p_ch, p_x)
        good = rel_p < max(1.5 * rel_rp, 1e-2)
        rows.append(
            f"  {'chain partial vs exact':<22} rel-rms {rel_p:.3g} (SGLang {rel_rp:.3g})"
            + ("" if good else "  <-- FAIL")
        )
        ok &= good
        if not LOCAL:
            ok &= report(rows, "chain residual_out", residual_out, r_ch, 2e-2)
            ok &= report(rows, "chain normed output", output, o_ch, 2e-2)
        # determinism (with ``LOCAL``: from the partial on)
        s2 = s.clone_state(state0)
        out2, partial2 = run(layer, s2, x, partials[1])
        out2 = (*out2[:-1], out2[-1][: s.ROWS])
        judged = slice(2, None) if LOCAL else slice(None)
        deterministic = all(
            starmap(
                same,
                zip((*outs[judged], partial), (*out2[judged], partial2), strict=True),
            )
        ) and all(same(sk[n], s2[n]) for n in ("k_cache", "v_cache"))
        rows.append(
            f"  {'determinism':<22} {'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
        )
        ok &= deterministic
        if verbose or not ok:
            say(f"rank{rank} B={s.B} prefix={prefix}\n" + "\n".join(rows))
    # (Q35_ATTN_NOCHECK=1: a timing probe with other numerics reports and goes on)
    if not ok and os.environ.get("Q35_ATTN_NOCHECK", "0") != "1":
        raise AssertionError(f"rank {rank}: qwen3_5_attn_mixer_tp4 differs from SGLang")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """``LAYERS`` distinct layers (default 16: weights and KV pools; an even
    count, as consecutive launches alternate two partials), each launched once a
    step, ``REPS`` steps (default 4) in one CUDA graph, at each of
    ``BENCHMARK_PREFIXES`` committed lengths: microseconds per layer (median and
    minimum of 10 replays) for the megakernel (with the all-reduce, residual and
    norm) and for SGLang's stock sequence (FlashInfer bmm_fp8 qkv_proj,
    fused_qk_gemma_rmsnorm_rope_gate, fused_fp8_qkv_kv_cache, TRT-LLM decode,
    fused_sigmoid_mul, FlashInfer bmm_fp8 o_proj) without the all-reduce,
    residual and norm."""
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear_bmm_flashinfer

    rank = group.rank()
    dev = torch.device("cuda", torch.cuda.current_device())
    n_layers = int(os.environ.get("LAYERS", "16"))
    assert n_layers % 2 == 0, "LAYERS must be even"
    reps = int(os.environ.get("REPS", "4"))
    rope = s.rope_tables(dev)
    partials = symmetric_partials(s.ROWS, s.HIDDEN, group.group_name, dev)
    layers = [s.make_layer(1000 * i + rank, dev) for i in range(n_layers)]
    x = s.make_inputs(77 + rank, dev)
    x["residual"] = s.make_inputs(4242, dev)["residual"]
    results = {}
    for prefix in BENCHMARK_PREFIXES:
        states = [s.make_state(2000 + i, prefix, dev) for i in range(n_layers)]

        def ours(states=states):
            for i in range(n_layers):
                _call(
                    *_args(
                        layers[i], states[i], x, rope, partials[i % 2], group.group_name
                    )
                )

        def stock(states=states):
            for i in range(n_layers):
                lw, st = layers[i], states[i]
                qkv = apply_fp8_linear_bmm_flashinfer(
                    x["hidden"],
                    lw["qkv_stored"],
                    lw["qkv_weight_scale"],
                    lw["qkv_input_scale"],
                    pre_quant_output_dtype=torch.bfloat16,
                )
                q, k, v, gate = s.sglang_qk_prep(qkv, lw, rope, st)
                attn = s.sglang_attention(q, k, v, lw, st)
                gated = fused_sigmoid_mul(attn, gate, inplace=True)
                apply_fp8_linear_bmm_flashinfer(
                    gated,
                    lw["o_proj_stored"],
                    lw["o_weight_scale"],
                    lw["o_input_scale"],
                    pre_quant_output_dtype=torch.bfloat16,
                )

        t_ours = graph_time(ours, n_layers, reps)
        t_stock = graph_time(stock, n_layers, reps, collective=False)
        results[prefix] = {"latency_us": t_ours[0], "sglang_latency_us": t_stock[0]}
        if verbose:
            say(
                f"rank{rank} B={s.B} T={s.T} local={int(LOCAL)} prefix={prefix} layers={n_layers} us/layer: "
                f"megakernel med {t_ours[0]:.2f} min {t_ours[1]:.2f} (incl. "
                f"AR+residual+norm) | SGLang stock med {t_stock[0]:.2f} min "
                f"{t_stock[1]:.2f} (excl. AR+residual+norm)",
            )
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The four-rank check, then the timing against SGLang's stock sequence
    (``check_only``: the check alone)."""
    return run_main(
        "qwen3_5_attn_mixer_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
