# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) MLA prologue for a TP4 speculative-verify step (1-8
requests' windows of 6 rows, T <= 64 tokens: each row has its own position and
cache slot), from the layer's input RMSNorm output to the FP8 queries and the
step's MLA cache rows, as one persistent Gluon megakernel.

Per rank: 16 heads. The roots:

- q_a: SGLang replicates the fused q_a / kv_a projection; here each rank
  computes a quarter of the q_a rows (BF16 [512, 6144]) as FP32 partials of 24
  K chunks and publishes their chunk-order sum, rounded to BF16 (the GEMM
  output), in symmetric memory; the kv_a | k_pe rows (BF16 [576, 6144]) stay
  replicated, FP32 partials of 6 K chunks in 64-row tasks. Given every q_a row
  and a 1-rank group (TP8, where the exchange spans two trays: ``replicated``),
  nothing is published: q_a runs 16-row tasks over its whole K (BF16 rows, and
  each task's sum of their squares per token; mma.sync on 8-token blocks, one
  wave with kv_a's 64-row tasks of 2 K chunks).
- q norm: per token, every rank's q_a in rank order, the q_a RMSNorm (BF16):
  ``q_lora``, the indexer's input. Replicated, q_b computes it (below).
- q_b: BF16 [16 * 256, 2048] as FP32 partials of 4 K chunks. Replicated: 16-row
  tasks over the whole K of the BF16 q_a rows, each normalizing the rows it
  streams by the RMS of the q_a tasks' sums of squares (BF16: the q norm's
  values, q_lora from the first task), BF16 q.
- absorb: per (head, 128 latent rows), W_UK over the head's 192 nope dims of
  q (the q_b partials summed, or the BF16 q), BF16, then E4M3 (``q_split``:
  three E4M3 parts of the BF16 values).
- q rope: per token, the 64 pe dims of each head's q (BF16), interleaved RoPE,
  E4M3 (``q_split``: three parts of the BF16 values).
- kv: per token, the kv_a rows (BF16) through the kv_a RMSNorm (BF16) and the
  RoPE'd k_pe, E4M3 into the window's MLA cache slot.
- key (a layer with its own DSA indexer, whose wk rows the kv_a weight carries
  after k_pe, as sgl-nvidia-mega's QkvAProjSmallM + MlaPrologue do): per token,
  the indexer key (BF16, the GEMM output) through its LayerNorm, RoPE of the
  leading 64 dims, BF16, one FP8 scale (max(1e-4, absmax) / 448) into the
  index-K cache at the token's slot (``glm5_3_indexer_tp4`` reads it). Without
  the indexer rows: one empty task. (wk's 128 rows keep the replicated first
  wave at the 152 workers: q_a 128 + kv 11 x 2 + the 2 empty roots; the
  indexer's weights_proj stays in ``glm5_3_indexer_tp4``.)

- warm (with ``warm_o_proj``, the next kernel's o_proj: the attention output
  MK's): the workers no later root uses (past the absorb's and q rope's, from
  the q_b tasks' last worker on: the first wave's kv tasks' workers, idle from
  the end of kv_a) warm o_proj's first two K chunks in L2, which the output
  MK's first o_proj tasks fill their rings and tensor-memory tails from as its
  split tasks end (their fill then waits on L2, not HBM, and the splits'
  hand-off to W_UV no longer waits behind it); each q_b task warms its share of
  W_UK (the absorb's weights). Without it, one empty task.

It serves the target's verify window and the MTP draft's attention (one row a
decode step, the window in the draft extend). The split-K partials are summed
in a fixed order and q_a's in rank order (no float atomics): the outputs are
run-to-run deterministic.

``correctness_check()`` compares every rank with the torch reference
(``_setup``) at every served window; ``main()`` runs it, then times the kernel
with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_tp4/glm5_3_attn_front_tp4.py [--check]
"""

from __future__ import annotations

import inspect
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels._sparse_mla import e4m3_parts
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The weight streams ride the TMA ring with their activation operands; every
# other memory op is a pointer access. ``mk_config`` derives the indexing and
# warp specialization from the binding (``ring_config_fields``), so one source
# serves every world size (the q_a gather reads a shard per rank) and window.
RING_LOADS = (
    "qa_w",
    "x_qa_chunked",
    "kv_w",
    "x_chunked",
    "qb_w",
    "q_lora_chunked",
    "w_uk",
)
# Every q_a row on the rank (``replicated``): q_b streams the BF16 q_a rows (the
# q norm folded in) and the absorb the BF16 q.
REPLICATED_RING_LOADS = (
    "qa_w",
    "x_qa_chunked",
    "kv_w",
    "x_chunked",
    "qb_w",
    "qa_rows_chunked",
    "w_uk",
    "q_bf",
)

CONFIG = {
    "block_sizes": [16, 64, 16, 64, 16, 64, 16, 64],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 4,
    # q_b's 8 weight tiles (all its K steps) stream into tensor memory ahead of its
    # tasks' waits (the absorb's W_UK loop takes none: its dot issues from the body).
    "cross_loop_tmem_prefetch": [8, 0],
}
# Replicated: q_a's and q_b's 16-row tasks issue mma.sync on 8-token blocks
# (whole 256-column K steps); no tensor-memory prefetch (their dots issue from
# the body).
REPLICATED_CONFIG = {
    **CONFIG,
    "block_sizes": [8, 512, 16, 128, 8, 512, 16, 64],
    "cross_loop_tmem_prefetch": [False, False],
}


def mk_config(bound) -> helion.Config:
    """The config (``CONFIG``, or ``REPLICATED_CONFIG`` with every q_a row on the
    rank: a 1-rank q_a group, as the kernel's ``is_replicated``) with the ring's
    indexing and warp specialization (the roots whose dots read a ring operand)
    derived from ``bound``, and Lamport words where in band (a 1-rank q_a group
    has no in-band transport)."""
    transport = lamport_transports(bound)
    group = bound.fake_args[GROUP_ARG]
    if dist.distributed_c10d._resolve_process_group(group).size() == 1:
        return helion.Config(
            **REPLICATED_CONFIG,
            **ring_config_fields(bound, REPLICATED_RING_LOADS),
            cross_loop_transport=transport,
        )
    # The token tiles: the step's rows on one MMA (lanes: the next power of two,
    # at least 16). Past 16 lanes (several requests' windows) the absorb's four
    # FP32 q_b partial pipes ([lanes, K] each, two slots) outgrow the shared
    # memory: its K box halves to 32 and the ring takes 3 slots (4 slots with
    # the 32 box: 234 KB at 32 lanes, over the 227 KB limit).
    rows = int(bound.fake_args[0].size(0))
    lanes = max(16, 1 << (rows - 1).bit_length())
    config = dict(CONFIG)
    config["block_sizes"] = [
        lanes if i % 2 == 0 else b for i, b in enumerate(CONFIG["block_sizes"])
    ]
    if lanes > 16:
        config["block_sizes"][7] = 32
        config["num_stages"] = 3
    return helion.Config(
        **config,
        **ring_config_fields(bound, RING_LOADS),
        cross_loop_transport=transport,
    )


def rope_interleaved(x, cos, sin, sin_first=False):
    """Interleaved RoPE of ``x`` [n, 64] (pairs 2i, 2i + 1 by frequency i), FP32.
    ``sin_first``: the odd lanes as x0 sin + x1 cos (the indexer's order; with
    FMA contraction the order changes the bits)."""
    n = x.size(0)
    x0, x1 = hl.split(x.reshape(n, 32, 2))
    even = x0 * cos - x1 * sin
    odd = x0 * sin + x1 * cos if sin_first else x1 * cos + x0 * sin
    return hl.join(even, odd).reshape(n, 64)


# SGLang's rotate_activation on a 128-dim index key or query (GLM-5.4: kept for
# MRoPE models): x H * 128^-0.5 with Sylvester's +-1 H. H = [[A, A], [A, -A]] for
# the 64-point A, so on the halves (lo, hi) of x: (lo A + hi A, lo A - hi A).
HADAMARD_SCALE = 128**-0.5


def hadamard_64():
    """The 64-point Sylvester matrix A [64, 64] FP32 (A[i, j] = (-1)^popcount(i &
    j)), built in registers."""
    i = hl.arange(64)
    return (1 - 2 * (popcount(i[:, None] & i[None, :]) & 1)).to(torch.float32)


def hadamard_vector(lo, hi):
    """The 128-point transform (times 128^-0.5) of one row's halves [64] FP32, by
    sums over A (a row: no MMA)."""
    a = hadamard_64()
    lo_a = torch.sum(lo[:, None] * a, dim=0)
    hi_a = torch.sum(hi[:, None] * a, dim=0)
    return (lo_a + hi_a) * HADAMARD_SCALE, (lo_a - hi_a) * HADAMARD_SCALE


def hadamard_rows(lo, hi):
    """The 128-point transform (times 128^-0.5) of rows' halves [n >= 16, 64]
    FP32 holding BF16 values: two MMAs against A (exact products)."""
    a = hadamard_64().to(torch.bfloat16)
    lo_a = hl.dot(lo.to(torch.bfloat16), a, out_dtype=torch.float32)
    hi_a = hl.dot(hi.to(torch.bfloat16), a, out_dtype=torch.float32)
    return (lo_a + hi_a) * HADAMARD_SCALE, (lo_a - hi_a) * HADAMARD_SCALE


# The front's task bodies, shared by ``glm5_3_attn_front_tp4`` and by kernels
# that run the front's roots beside other work (a fused MoE + front launch).
# A task body is everything in a root's task but its K loop (a Helion loop
# stays in the kernel): the kernel gives a root's tile loop, K loop and dots,
# and these helpers its partial sums, norms, RoPE and stores. They read the
# host names of ``glm5_3_attn_front_tp4``'s prologue, which such a kernel
# repeats (the ring rules name its tensors). In a helper, an access indexed by
# a scalar and slices only is an explicit ``hl.load`` / ``hl.store`` (the
# subscript form needs a tile index there).


def front_q_a_store(qa_parts, qa_n, qa_c, qa_t, qa_acc):
    """A q_a task's FP32 partial: ``qa_n`` rows of K chunk ``qa_c``."""
    qa_parts[qa_c.begin, qa_t, qa_n] = qa_acc.T


def front_kv_a_store(kv_parts, kv_r, kv_c, kv_t, kv_acc):
    """A kv_a | k_pe task's FP32 partial: ``kv_r`` rows of K chunk ``kv_c``."""
    kv_parts[kv_c.begin, kv_t, kv_r] = kv_acc.T


def front_publish_q_a(qa_parts, qa_chunks, symmetric_q_a, qs_t, qs_n):
    """This rank's q_a for (token, 128 columns): the chunk-order sum rounded to
    BF16 (the GEMM output), into its symmetric buffer."""
    qs_x = qa_parts[0, qs_t.begin, qs_n]
    for qs_a in hl.static_range(1, qa_chunks):
        qs_x = qs_x + qa_parts[qs_a, qs_t.begin, qs_n]
    symmetric_q_a[qs_t.begin, qs_n] = qs_x.to(torch.bfloat16)


def front_q_b_store(qb_parts, qk_head, qb_c, qb_n, qb_t, qb_acc):
    """A q_b task's FP32 partial: ``qb_n`` rows (of ``heads * qk_head``) of K
    chunk ``qb_c``, by head and head dim."""
    qb_parts[qb_c.begin, qb_t, qb_n.begin // qk_head, qb_n.index % qk_head] = qb_acc.T


def front_absorb_q(qb_parts, b_chunks, ab_h, ab_t, ab_k):
    """An absorb K step's q operand: head ``ab_h``'s nope dims ``ab_k``, the
    q_b partials summed in chunk order (FP32; the dot takes it in BF16)."""
    ab_q = qb_parts[0, ab_t, ab_h.begin, ab_k]
    for ab_c in hl.static_range(1, b_chunks):
        ab_q = ab_q + qb_parts[ab_c, ab_t, ab_h.begin, ab_k]
    return ab_q


def front_absorb_store(q8, ab_h, ab_l, ab_t, ab_acc):
    """An absorb task's 128 latent rows of a head's q: BF16, then E4M3 (``q_split``,
    a 4-D ``q8``: the BF16 values' three E4M3 parts, ``_sparse_mla.e4m3_parts``)."""
    if q8.dim() == 4:
        ab_p0, ab_p1, ab_p2 = e4m3_parts(ab_acc.T.to(torch.bfloat16).to(torch.float32))
        q8[0, ab_t, ab_h.begin, ab_l] = ab_p0
        q8[1, ab_t, ab_h.begin, ab_l] = ab_p1
        q8[2, ab_t, ab_h.begin, ab_l] = ab_p2
    else:
        q8[ab_t, ab_h.begin, ab_l] = ab_acc.T.to(torch.bfloat16).to(torch.float8_e4m3fn)


def front_q_rope(qb_parts, b_chunks, nope, rope, kv_lora, positions, cos_sin, q8, qr_t):
    """A token's q rope: every head's pe dims (the q_b partials summed, BF16),
    interleaved RoPE, E4M3."""
    qr_token = qr_t.begin
    qr_pos = hl.load(positions, [qr_token])
    qr_cos = hl.load(cos_sin, [qr_pos, slice(None, rope // 2)])
    qr_sin = hl.load(cos_sin, [qr_pos, slice(rope // 2, None)])
    qr_pe = hl.load(qb_parts, [0, qr_token, slice(None), slice(nope, None)])
    for qr_c in hl.static_range(1, b_chunks):
        qr_pe = qr_pe + hl.load(
            qb_parts, [qr_c, qr_token, slice(None), slice(nope, None)]
        )
    qr_pe = qr_pe.to(torch.bfloat16).to(torch.float32)
    # The pe columns by index: a slice (``kv_lora:``) gets a whole-row region
    # in the dependency analysis, so this root would wait for every absorb
    # task (a false write-after-write barrier on q8).
    qr_q = rope_interleaved(qr_pe, qr_cos[None, :], qr_sin[None, :])
    front_q_rope_store(q8, qr_token, kv_lora, rope, qr_q)


def front_q_rope_store(q8, qr_token, kv_lora, rope, qr_q):
    """A token's RoPE'd q pe dims (FP32) into ``q8``: E4M3, or with ``q_split`` (a
    4-D ``q8``) the BF16 values' three E4M3 parts."""
    if q8.dim() == 4:
        qr_p0, qr_p1, qr_p2 = e4m3_parts(qr_q.to(torch.bfloat16).to(torch.float32))
        for qr_i, qr_p in enumerate((qr_p0, qr_p1, qr_p2)):
            hl.store(q8, [qr_i, qr_token, slice(None), kv_lora + hl.arange(rope)], qr_p)
    else:
        hl.store(
            q8,
            [qr_token, slice(None), kv_lora + hl.arange(rope)],
            qr_q.to(torch.bfloat16).to(torch.float8_e4m3fn),
        )


def front_q_rope_bf(q_bf, nope, rope, kv_lora, positions, cos_sin, q8, qr_t):
    """``front_q_rope`` of BF16 q (whole-K q_b rows)."""
    qr_token = qr_t.begin
    qr_pos = hl.load(positions, [qr_token])
    qr_cos = hl.load(cos_sin, [qr_pos, slice(None, rope // 2)])
    qr_sin = hl.load(cos_sin, [qr_pos, slice(rope // 2, None)])
    qr_pe = hl.load(q_bf, [qr_token, slice(None), slice(nope, None)]).to(torch.float32)
    qr_q = rope_interleaved(qr_pe, qr_cos[None, :], qr_sin[None, :])
    front_q_rope_store(q8, qr_token, kv_lora, rope, qr_q)


def front_kv_cache(
    kv_parts,
    a_chunks,
    kv_lora,
    rope,
    eps,
    kv_a_norm,
    positions,
    cache_loc,
    cos_sin,
    kv_cache,
    kc_t,
):
    """A token's cache row: the kv_a rows (BF16) through the kv_a RMSNorm (BF16)
    and the RoPE'd k_pe (BF16, as stock's rotary writes it), E4M3 into its slot."""
    kc_token = kc_t.begin
    kc_w = hl.load(kv_a_norm, [slice(None)]).to(torch.float32)
    kc_pos = hl.load(positions, [kc_token])
    kc_slot = hl.load(cache_loc, [kc_token])
    kc_cos = hl.load(cos_sin, [kc_pos, slice(None, rope // 2)])
    kc_sin = hl.load(cos_sin, [kc_pos, slice(rope // 2, None)])
    kc_x = hl.load(kv_parts, [0, kc_token, slice(None, kv_lora)])
    kc_pe = hl.load(kv_parts, [0, kc_token, slice(kv_lora, kv_lora + rope)])
    for kc_c in hl.static_range(1, a_chunks):
        kc_x = kc_x + hl.load(kv_parts, [kc_c, kc_token, slice(None, kv_lora)])
        kc_pe = kc_pe + hl.load(
            kv_parts, [kc_c, kc_token, slice(kv_lora, kv_lora + rope)]
        )
    kc_x = kc_x.to(torch.bfloat16).to(torch.float32)
    kc_inv = torch.rsqrt(torch.sum(kc_x * kc_x) / kv_lora + eps)
    hl.store(
        kv_cache,
        [kc_slot, slice(None, kv_lora)],
        (kc_x * kc_inv * kc_w).to(torch.bfloat16).to(torch.float8_e4m3fn),
    )
    kc_pe = kc_pe.to(torch.bfloat16).to(torch.float32)
    hl.store(
        kv_cache,
        [kc_slot, slice(kv_lora, None)],
        rope_interleaved(kc_pe[None, :], kc_cos[None, :], kc_sin[None, :])
        .reshape(rope)
        .to(torch.bfloat16)
        .to(torch.float8_e4m3fn),
    )


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_attn_front_tp4(
    hidden_states,  # [T, 6144] bf16: the layer's input RMSNorm output
    q_a_local,  # [2048 / world or 2048, 6144] bf16: this rank's q_a rows
    kv_a,  # [576 (+128), 6144] bf16: kv_a (512) | k_pe (64) (| the indexer's wk (128):
    # a layer with its own indexer), replicated
    q_a_norm,  # [2048] bf16
    kv_a_norm,  # [512] bf16
    q_b,  # [4096, 2048] bf16: per head nope (192) | pe (64)
    w_uk,  # [16, 512, 192] bf16: W_UK per head (K contiguous)
    cos_sin,  # [max_position, 64] f32: cos (32) | sin (32)
    positions,  # [T] int64
    cache_loc,  # [T] int64: the window's MLA cache slots
    kv_cache,  # [slots, 576] e4m3: one layer's raw MLA cache
    k_norm_weight,  # [128] f32: the indexer key's LayerNorm (unused without the indexer rows)
    k_norm_bias,  # [128] f32
    idx_cos_sin,  # [max_position, 64] f32: the indexer's RoPE cache, cos (32) | sin (32)
    idx_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    idx_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    symmetric_q_a,  # [T, q_a rows] bf16 (symmetric memory when split): this rank's q_a
    group_name: hl.ProcessGroupName,
    hadamard: hl.constexpr = False,  # GLM-5.4: the index key's Hadamard after RoPE
    # GLM-5.4 at <= 16 rows: the queries' BF16 values as three E4M3 parts
    # [3, T, heads, 576] (stock's sparse MLA there reads BF16 queries)
    q_split: hl.constexpr = False,
    # The attention output MK's o_proj ([hidden, heads * v_head] bf16, this
    # layer's) with ``warm_workers`` (the launch's workers: the SM count; 0, no
    # warm): the warm root's L2 warm of its first two K chunks (and W_UK's).
    warm_o_proj=None,
    warm_workers: hl.constexpr = 0,
):
    hl.specialize(hidden_states.size())
    hl.specialize(hidden_states.stride())
    hl.specialize(q_a_local.size())
    hl.specialize(q_a_local.stride())
    hl.specialize(kv_a.size())
    hl.specialize(kv_a.stride())
    hl.specialize(symmetric_q_a.size())
    hl.specialize(symmetric_q_a.stride())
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
    hl.specialize(k_norm_weight.size())
    hl.specialize(idx_cos_sin.stride())
    hl.specialize(idx_keys.stride())
    hl.specialize(idx_scales.stride())
    if warm_workers:
        hl.specialize(warm_o_proj.size())
        hl.specialize(warm_o_proj.stride())

    rows, hidden = hidden_states.shape
    q_lora_n = q_a_norm.size(0)
    kv_lora = kv_a_norm.size(0)
    heads, _, nope = w_uk.shape
    qk_head = q_b.size(0) // heads
    rope = qk_head - nope
    assert (
        rows <= 64
        and heads in (8, 16)
        and kv_lora == 512
        and nope == 192
        and rope == 64
    )
    dev = hidden_states.device
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    eps = 1e-5
    remote_q_a = torch.ops.symm_mem.get_remote_tensors(symmetric_q_a, group_name)
    # With every q_a row on this rank (TP8, where the cross-tray exchange costs
    # more than the replicated rows' stream), q_a and q_b take their whole K a
    # task (16-row tasks: one wave with kv_a's in 2 K chunks) and nothing is
    # published; else (split q_a) K chunks of 128-row tasks.
    is_replicated = len(remote_q_a) == 1
    a_chunks = 2 if is_replicated else 6
    a_chunk_k = hidden // a_chunks
    x_chunked = hidden_states.view(rows, a_chunks, a_chunk_k)
    # This rank's q_a rows in more K chunks (fewer rows, as many tasks).
    q_local = q_a_local.size(0)
    qa_chunks = 1 if is_replicated else a_chunks * (q_lora_n // q_local)
    qa_tile = 16 if is_replicated else 128
    qa_chunk_k = hidden // qa_chunks
    # Replicated, the publish and q norm roots are empty: one task each.
    qs_tile = q_local if is_replicated else 128
    empty_rows = 8 if is_replicated else 1
    x_qa_chunked = hidden_states.view(rows, qa_chunks, qa_chunk_k)
    qa_w = q_a_local.view(q_local, qa_chunks, qa_chunk_k)
    # With the indexer's wk rows after k_pe, the kv tasks project them too and
    # the key root runs (its body is traced either way: in range without them).
    # has_indexer: 1 with the rows, else 0, in integer arithmetic on the
    # specialized sizes (a comparison here is symbolic, and a host helper's
    # call costs every root its TMA descriptors).
    idx_dim = k_norm_weight.size(0)
    has_indexer = (kv_a.size(0) - kv_lora - rope) // idx_dim
    kv_n = kv_lora + rope + idx_dim * has_indexer
    kw0 = (kv_lora + rope) * has_indexer
    # Without them, one empty key task (the empty roots' 8-row block).
    kp_block = 8 - 7 * has_indexer
    kv_w = kv_a.view(kv_n, a_chunks, a_chunk_k)
    qa_parts = torch.empty((qa_chunks, rows, q_local), dtype=torch.float32, device=dev)
    # Replicated: the q_a rows in BF16 (the GEMM output) and each q_a task's
    # sum of their squares per token.
    qa_rows = torch.empty((rows, q_local), dtype=torch.bfloat16, device=dev)
    qa_ss = torch.empty((q_local // qa_tile, rows), dtype=torch.float32, device=dev)
    kv_parts = torch.empty((a_chunks, rows, kv_n), dtype=torch.float32, device=dev)
    q_lora = torch.empty((rows, q_lora_n), dtype=torch.bfloat16, device=dev)
    b_chunks = 1 if is_replicated else 4
    b_tile = 16 if is_replicated else 128
    b_chunk_k = q_lora_n // b_chunks
    # q_b's activation: replicated, the q_a rows (the q norm folded into q_b);
    # else q_lora.
    qa_rows_chunked = qa_rows.view(rows, b_chunks, q_local // b_chunks)
    q_lora_chunked = q_lora.view(rows, b_chunks, b_chunk_k)
    qb_w = q_b.view(heads * qk_head, b_chunks, b_chunk_k)
    qb_parts = torch.empty(
        (b_chunks, rows, heads, qk_head), dtype=torch.float32, device=dev
    )
    # Replicated: q in BF16 (q_b's whole-K rows).
    q_bf = torch.empty((rows, heads, qk_head), dtype=torch.bfloat16, device=dev)
    q8 = torch.empty(
        (3, rows, heads, kv_lora + rope) if q_split else (rows, heads, kv_lora + rope),
        dtype=torch.float8_e4m3fn,
        device=dev,
    )

    # The warm's tasks: one a worker past the absorb's and q rope's (the static
    # placement's last wave: q_b's tasks from the first worker, then the
    # absorb's and q rope's, then this root's); those past q_b's workers (the
    # first wave's kv tasks' workers, idle from the end of kv_a) take o_proj's
    # first two K chunks (the output MK's o0 / o1 tasks fill from them as its
    # split tasks end; o0's own warm of the later chunks lands after o1's
    # fill) in rows of 32, the rest none. GLM-5.4 TP4 layer, GB300 12-27: T=6 -1.7 (1K) / -1.5 (256K) us,
    # window bank -0.6 / -0.65; T=12 -0.2..-1.0; T=48 -1.9..-2.4 (1K), -0.2 /
    # 0 (256K); served C=1 -0.11 ms/step. (All of o_proj and W_UV: its 54 MB
    # contend with q_b's stream, +1.5 us on the front.)
    if warm_workers:
        warm_cols = 2 * (heads // 3) * (warm_o_proj.size(1) // heads)
        warm_rows_view = warm_o_proj[:, :warm_cols]
        warm_rows = warm_rows_view.size(0)
        warm_qb_tasks = b_chunks * (heads * qk_head // b_tile)
        warm_after = heads * (kv_lora // 128) + rows
        warm_root_tasks = warm_workers - warm_after
        warm_skip = warm_qb_tasks - warm_after
        warm_per = (warm_rows + warm_workers - warm_qb_tasks - 1) // (
            warm_workers - warm_qb_tasks
        )
        warm_per = (warm_per + 31) // 32 * 32
        # W_UK's rows (one head's nope dims a latent row) over the q_b tasks
        warm_uk = w_uk.view(-1, nope)
        warm_uk_per = (
            1
            << ((warm_uk.size(0) + warm_qb_tasks - 1) // warm_qb_tasks - 1).bit_length()
        )
    else:
        warm_root_tasks = 1
        warm_skip = 1

    # q_a's and kv_a's weights toward L2 before the grid wait (pre-wait loops:
    # they stream under the previous kernel's combine and all-reduce, which
    # read no weights), each q_a / kv_a task's whole K range: those roots then
    # read it from L2. (A half prefix was best while the previous MoE launched
    # this kernel after its combine; launched as its weight stream ends, the
    # whole range lands in time.)
    for pw_qa_n, pw_qa_c in hl.tile([q_local, qa_chunks], block_size=[qa_tile, 1]):
        hl.prefetch(qa_w, [pw_qa_n, pw_qa_c.begin, slice(None)])
    for pw_kv_r, pw_kv_c in hl.tile([kv_n, a_chunks], block_size=[64, 1]):
        hl.prefetch(kv_w, [pw_kv_r, pw_kv_c.begin, slice(None)])
    hl.pdl_wait()
    hl.prefetch_code()

    # This rank's q_a rows: BF16 rows (replicated) or FP32 partials of its K
    # chunks.
    for qa_n, qa_c, qa_t in hl.tile(
        [q_local, qa_chunks, rows], block_size=[qa_tile, 1, None]
    ):
        qa_acc = hl.zeros([qa_n, qa_t], dtype=torch.float32)
        for qa_k in hl.tile(qa_chunk_k):
            qa_acc = hl.dot(
                qa_w[qa_n, qa_c.begin, qa_k],
                x_qa_chunked[qa_t, qa_c.begin, qa_k].T,
                acc=qa_acc,
            )
        if is_replicated:
            qa_bf = qa_acc.to(torch.bfloat16)
            qa_rows[qa_t, qa_n] = qa_bf.T
            # Its rows' squares per token, for q_b's q norm.
            qa_f = qa_bf.to(torch.float32)
            qa_ss[qa_n.id, qa_t] = torch.sum(qa_f * qa_f, dim=0)
        else:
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

    # Publish per (token, 128 columns) (split q_a only).
    for qs_t, qs_n in hl.tile([rows, q_local], block_size=[empty_rows, qs_tile]):
        if not is_replicated:
            front_publish_q_a(qa_parts, qa_chunks, symmetric_q_a, qs_t, qs_n)

    # q norm per token: q_lora, the indexer's input. Replicated: one task over
    # the window's rows from the q_a tasks' sums of squares (q_b's RMS and
    # operand, so q_b's tasks carry no store of their own).
    for ql_t in hl.tile(rows, block_size=empty_rows):
        if is_replicated:
            ql_rstd = torch.rsqrt(torch.sum(qa_ss[:, ql_t], dim=0) / q_lora_n + eps)
            for ql_k in hl.tile(q_lora_n, block_size=512):
                q_lora[ql_t, ql_k] = (
                    qa_rows[ql_t, ql_k].to(torch.float32)
                    * ql_rstd[:, None]
                    * q_a_norm[ql_k].to(torch.float32)[None, :]
                ).to(torch.bfloat16)
        else:
            # Every rank's published q_a in rank order. (A loop over the remote
            # buffers stays in the kernel: a helper's loop would see plain
            # tensors, not the kernel's per-rank arguments.)
            ql_token = ql_t.begin
            ql_sumsq = hl.zeros([1], dtype=torch.float32)
            for ql_remote in remote_q_a:
                ql_x = ql_remote[ql_token, :].to(torch.float32)
                ql_sumsq = ql_sumsq + torch.sum(ql_x * ql_x)
            ql_inv = torch.rsqrt(ql_sumsq / q_lora_n + eps)
            for ql_r, ql_remote in enumerate(remote_q_a):
                ql_cols = ql_r * q_local + hl.arange(q_local)
                q_lora[ql_token, ql_cols] = (
                    ql_remote[ql_token, :].to(torch.float32)
                    * ql_inv
                    * q_a_norm[ql_cols].to(torch.float32)
                ).to(torch.bfloat16)

    # kv per token: the normed latent and the RoPE'd k_pe into the cache slot.
    # This root and the key's come before q_b. They need only kv_a, so they
    # run while q_b waits for q_lora. After the absorb they were placed on the
    # absorb's workers and waited behind its tasks (the end of the front at 48
    # rows).
    for kc_t in hl.tile(rows, block_size=1):
        front_kv_cache(
            kv_parts,
            a_chunks,
            kv_lora,
            rope,
            eps,
            kv_a_norm,
            positions,
            cache_loc,
            cos_sin,
            kv_cache,
            kc_t,
        )

    # The indexer's key per token (one empty task without the indexer rows).
    for kp_t in hl.tile(rows, block_size=kp_block):
        if has_indexer:
            kp_token = kp_t.begin
            kp_pos = positions[kp_token]
            kp_slot = cache_loc[kp_token]
            kp_page = kp_slot // 64
            kp_row = kp_slot % 64
            kp_cos = idx_cos_sin[kp_pos, :32]
            kp_sin = idx_cos_sin[kp_pos, 32:]
            # The K chunks' partials in chunk order (the GEMM output: BF16).
            kp_lo = hl.load(kv_parts, [0, kp_token, slice(kw0, kw0 + 64)])
            kp_hi = hl.load(kv_parts, [0, kp_token, slice(kw0 + 64, kw0 + 128)])
            for kp_c in hl.static_range(1, a_chunks):
                kp_lo = kp_lo + hl.load(
                    kv_parts, [kp_c, kp_token, slice(kw0, kw0 + 64)]
                )
                kp_hi = kp_hi + hl.load(
                    kv_parts, [kp_c, kp_token, slice(kw0 + 64, kw0 + 128)]
                )
            kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
            kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            kp_mean = (torch.sum(kp_lo) + torch.sum(kp_hi)) / idx_dim
            kp_dlo = kp_lo - kp_mean
            kp_dhi = kp_hi - kp_mean
            kp_inv = torch.rsqrt(
                (torch.sum(kp_dlo * kp_dlo) + torch.sum(kp_dhi * kp_dhi)) / idx_dim
                + 1e-6
            )
            kp_lo = kp_dlo * kp_inv * k_norm_weight[:64] + k_norm_bias[:64]
            kp_hi = kp_dhi * kp_inv * k_norm_weight[64:] + k_norm_bias[64:]
            if hadamard:
                # SGLang's BF16 LayerNorm output (GLM-5.3's image keeps FP32)
                kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
                kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            kp_lo = rope_interleaved(
                kp_lo[None, :], kp_cos[None, :], kp_sin[None, :], sin_first=True
            ).reshape(64)
            kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
            kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            if hadamard:
                # rotate_activation: BF16 in, BF16 out
                kp_lo, kp_hi = hadamard_vector(kp_lo, kp_hi)
                kp_lo = kp_lo.to(torch.bfloat16).to(torch.float32)
                kp_hi = kp_hi.to(torch.bfloat16).to(torch.float32)
            kp_max = torch.maximum(
                torch.amax(torch.abs(kp_lo)), torch.amax(torch.abs(kp_hi))
            )
            kp_scale = torch.clamp(kp_max, min=1e-4) / 448.0
            kp_inv_scale = 1.0 / kp_scale
            idx_keys[kp_page, kp_row, :64] = torch.clamp(
                kp_lo * kp_inv_scale, -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            idx_keys[kp_page, kp_row, 64:] = torch.clamp(
                kp_hi * kp_inv_scale, -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            idx_scales[kp_page, 2048 + kp_row] = kp_scale

    # q_b. Replicated: whole K a 16-row task over the q_a rows, the q norm
    # folded in (each task normalizes the rows it streams by the RMS of the q_a
    # tasks' sums of squares, in BF16: the MMA's operand). Else FP32 partials
    # of 4 K chunks of q_lora, K chunks first: a head's tasks are consecutive,
    # so its absorb starts early.
    for qb_c, qb_n, qb_t in hl.tile(
        [b_chunks, heads * qk_head, rows], block_size=[1, b_tile, None]
    ):
        # The task's weight slab toward L2 ahead of its activation (the ring
        # holds only its first steps): it streams under the q_a work.
        hl.prefetch(qb_w, [qb_n, qb_c.begin, slice(None)])
        if warm_workers:
            # Its share of W_UK toward L2 (the absorb's weights).
            warm_uk_row = torch.clamp(
                (qb_c.begin + b_chunks * qb_n.id) * warm_uk_per
                + hl.arange(warm_uk_per),
                max=warm_uk.size(0) - 1,
            )
            hl.prefetch(warm_uk, [warm_uk_row, slice(None)])
        qb_acc = hl.zeros([qb_n, qb_t], dtype=torch.float32)
        if is_replicated:
            # The q norm's RMS per token: the q_a tasks' sums of squares in
            # task order.
            qb_ss = torch.sum(qa_ss[:, qb_t], dim=0)
            qb_rstd = torch.rsqrt(qb_ss / q_lora_n + eps)
        for qb_k in hl.tile(b_chunk_k):
            # The weight tile first: a computed activation joins its ring step.
            qb_wt = qb_w[qb_n, qb_c.begin, qb_k]
            if is_replicated:
                # The q norm (BF16, q_lora's values), the MMA's operand.
                qb_x = (
                    qa_rows_chunked[qb_t, qb_c.begin, qb_k].to(torch.float32)
                    * qb_rstd[:, None]
                    * q_a_norm[qb_k].to(torch.float32)[None, :]
                ).to(torch.bfloat16)
            else:
                qb_x = q_lora_chunked[qb_t, qb_c.begin, qb_k]
            qb_acc = hl.dot(qb_wt, qb_x.T, acc=qb_acc)
        if is_replicated:
            q_bf[qb_t, qb_n.begin // qk_head, qb_n.index % qk_head] = qb_acc.T.to(
                torch.bfloat16
            )
        else:
            front_q_b_store(qb_parts, qk_head, qb_c, qb_n, qb_t, qb_acc)

    hl.pdl_launch_dependents()
    # Absorb per (head, 128 latent rows): W_UK over the head's BF16 nope dims.
    for ab_h, ab_l, ab_t in hl.tile([heads, kv_lora, rows], block_size=[1, 128, None]):
        ab_acc = hl.zeros([ab_l, ab_t], dtype=torch.float32)
        for ab_k in hl.tile(nope):
            if is_replicated:
                ab_q = q_bf[ab_t, ab_h.begin, ab_k]
            else:
                ab_q = front_absorb_q(qb_parts, b_chunks, ab_h, ab_t, ab_k)
            ab_acc = hl.dot(
                w_uk[ab_h.begin, ab_l, ab_k], ab_q.to(torch.bfloat16).T, acc=ab_acc
            )
        front_absorb_store(q8, ab_h, ab_l, ab_t, ab_acc)

    # q rope per token: every head's pe dims.
    for qr_t in hl.tile(rows, block_size=1):
        if is_replicated:
            front_q_rope_bf(q_bf, nope, rope, kv_lora, positions, cos_sin, q8, qr_t)
        else:
            front_q_rope(
                qb_parts, b_chunks, nope, rope, kv_lora, positions, cos_sin, q8, qr_t
            )

    # The warm (one empty task without it: a grid loop stays a root).
    for wr_t in hl.tile(warm_root_tasks, block_size=1):
        if warm_workers:
            wr_task = wr_t.begin - warm_skip
            if wr_task >= 0 and wr_task * warm_per < warm_rows:
                for wr_k in hl.tile(warm_per, block_size=32):
                    wr_row = torch.clamp(
                        wr_task * warm_per + wr_k.index, max=warm_rows - 1
                    )
                    hl.prefetch(warm_rows_view, [wr_row, slice(None)])

    return q_lora, q8


# ``group_name``'s place in the kernel's arguments (``hadamard`` and ``q_split``
# may follow it).
GROUP_ARG = list(inspect.signature(glm5_3_attn_front_tp4.fn).parameters).index(
    "group_name"
)


def compile_kernel(args: tuple):
    """``glm5_3_attn_front_tp4`` compiled for ``args`` with ``mk_config`` (once
    per binding)."""
    return compiled(glm5_3_attn_front_tp4, mk_config, args)


# The served windows: the target's verify window (EAGLE 5/1/6; the MTP draft
# extend's is 6 too) and the MTP draft's decode step, of one request; 4 and 8
# requests' windows, 8 requests' decode steps. ``ROWS`` (comma-separated)
# overrides them.
TOKENS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,1,24,48,8").split(",") if t.strip()
)


def _inputs(shape, layer: int, rank: int, tokens: int, device, context: int = 1000):
    """Layer ``layer``'s (replicated) weights with this rank's q_a rows, an input
    window and an MLA cache."""
    w = _setup.front_weights(shape, seed=1000 * layer, device=device)
    q_local = shape.q_lora // dist.get_world_size()
    w["q_a_local"] = w["qkv_a"][rank * q_local : (rank + 1) * q_local].contiguous()
    w["kv_a"] = w["qkv_a"][shape.q_lora :].contiguous()
    g = torch.Generator(device=device)
    g.manual_seed(50 + layer)
    x = torch.randn(tokens, shape.hidden, generator=g, device=device).to(torch.bfloat16)
    cs = _setup.cos_sin_cache(32768, device=device)
    positions = torch.arange(context, context + tokens, device=device)
    kv_cache = torch.zeros(
        (4096, shape.kv_lora + shape.rope), dtype=torch.float8_e4m3fn, device=device
    )
    cache_loc = torch.randperm(4096, generator=g, device=device)[:tokens]
    return w, x, cs, positions, kv_cache, cache_loc


_NO_INDEXER = {}


def no_indexer(device) -> dict:
    """Placeholder indexer arguments of a layer without its own indexer (the key
    root is empty; nothing reads them)."""
    key = str(device)
    if key not in _NO_INDEXER:
        _NO_INDEXER[key] = {
            "k_norm_weight": torch.zeros(128, dtype=torch.float32, device=device),
            "k_norm_bias": torch.zeros(128, dtype=torch.float32, device=device),
            "cos_sin": torch.zeros((1, 64), dtype=torch.float32, device=device),
            "keys": torch.zeros((1, 66, 128), dtype=torch.float8_e4m3fn, device=device),
            "scales": torch.zeros((1, 2112), dtype=torch.float32, device=device),
        }
    return _NO_INDEXER[key]


def with_indexer_rows(kv_a, wk):
    """The front's kv weight of a layer with its own indexer: kv_a | k_pe, then
    the indexer's wk (BF16 [128, hidden])."""
    return torch.cat([kv_a, wk]).contiguous()


def _args(w, x, cs, positions, kv_cache, cache_loc, partial, group_name, idx=None):
    """The kernel's arguments; ``idx`` (a layer with its own indexer, ``w["kv_a"]``
    carrying its rows): k_norm_weight, k_norm_bias, cos_sin, keys, scales (the
    index-K cache's views)."""
    idx = idx or no_indexer(x.device)
    return (
        x,
        w["q_a_local"],
        w["kv_a"],
        w["q_a_norm"],
        w["kv_a_norm"],
        w["q_b"],
        w["w_uk"],
        cs,
        positions,
        cache_loc,
        kv_cache,
        idx["k_norm_weight"],
        idx["k_norm_bias"],
        idx["cos_sin"],
        idx["keys"],
        idx["scales"],
        partial,
        group_name,
    )


def indexer_inputs(w: dict, cs, kv_slots: int, seed: int = 7):
    """``w`` with the indexer's rows on its kv weight, the indexer weights and an
    index-K cache over ``kv_slots`` slots (random keys and scales; the MLA cache's
    slots and pages): (weights, idx arguments, indexer weights)."""
    device = w["kv_a"].device
    iw = _setup.indexer_weights(seed=seed, device=device)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 1)
    pool = kv_slots // 64
    cache = torch.empty(pool, 132 * 64, dtype=torch.uint8, device=device)
    keys = torch.randn(pool * 64, 128, generator=g, device=device)
    scales = torch.rand(pool * 64, generator=g, device=device) * 0.01 + 0.001
    cache[:, : 128 * 64] = keys.to(torch.float8_e4m3fn).view(torch.uint8).view(pool, -1)
    cache[:, 128 * 64 :] = scales.view(pool, 64).view(torch.uint8)
    k, sc = _setup.cache_views(cache)
    idx = {
        "k_norm_weight": iw["k_norm_weight"].float().contiguous(),
        "k_norm_bias": iw["k_norm_bias"].float().contiguous(),
        "cos_sin": cs,
        "keys": k,
        "scales": sc,
    }
    return dict(w, kv_a=with_indexer_rows(w["kv_a"], iw["wkw"][:128])), idx, iw


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.front_reference`` per served window: q_lora,
    the FP8 queries and the window's cache rows within 2e-2 relative RMS, and a
    second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.AttnShape()
    ok = True
    for tokens, with_idx in [(t, i) for t in TOKENS for i in (False, True)]:
        w, x, cs, positions, kv_cache, cache_loc = _inputs(
            shape, 0, rank, tokens, device
        )
        partials = symmetric_partials(
            tokens, shape.q_lora // group.size(), group.group_name, device
        )
        idx = iw = None
        if with_idx:
            w, idx, iw = indexer_inputs(w, cs, kv_cache.size(0))
        args = _args(
            w, x, cs, positions, kv_cache, cache_loc, partials[0], group.group_name, idx
        )
        q_lora, q8 = compile_kernel(args)(*args)
        torch.cuda.synchronize()
        ref_lora, ref_q8, ref_kv8 = _setup.front_reference(x, w, positions, cs, shape)
        rows = []
        ok &= report(rows, "q_lora", q_lora, ref_lora, 2e-2)
        if with_idx:
            k8, k_scale, _ = _setup.indexer_key_reference(x, positions, cs, iw)
            page, row = cache_loc // 64, cache_loc % 64
            got_k = idx["keys"][page, row].float()
            got_s = idx["scales"][page, 32 * 64 + row]
            ok &= report(
                rows,
                "index keys (FP8)",
                got_k * got_s[:, None],
                k8.float() * k_scale[:, None],
                2e-2,
            )

        ok &= report(rows, "q (FP8)", q8.float(), ref_q8.float(), 2e-2)
        ok &= report(
            rows,
            "cache rows (FP8)",
            kv_cache[cache_loc].float(),
            ref_kv8.float(),
            2e-2,
        )
        args = _args(
            w, x, cs, positions, kv_cache, cache_loc, partials[1], group.group_name, idx
        )
        again = compile_kernel(args)(*args)
        deterministic = torch.equal(again[1].view(torch.uint8), q8.view(torch.uint8))
        if with_idx:
            deterministic &= torch.equal(
                idx["keys"][page, row].view(torch.uint8),
                got_k.to(torch.float8_e4m3fn).view(torch.uint8),
            )
        rows.append(
            f"  {'determinism':<22} {'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
        )
        ok &= deterministic
        if verbose or not ok:
            say(
                f"rank{rank} glm5_3_attn_front_tp4 T={tokens}"
                f"{' (indexer rows)' if with_idx else ''}\n" + "\n".join(rows)
            )
    verdict(ok, group, "glm5_3_attn_front_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per served window: ``LAYERS`` distinct weight copies
    (default 8, even) back to back, ``REPS`` times (default 4) in one CUDA
    graph."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    shape = _setup.AttnShape()
    megabytes = (
        2
        * (
            (shape.q_lora // group.size() + shape.kv_lora + shape.rope) * shape.hidden
            + shape.heads * (shape.nope + shape.rope) * shape.q_lora
            + shape.heads * shape.kv_lora * shape.nope
        )
        / 1e6
    )
    results = {}
    for tokens in TOKENS:
        partials = symmetric_partials(
            tokens, shape.q_lora // group.size(), group.group_name, device
        )
        args = []
        for i in range(layers):
            w, x, cs, positions, kv_cache, cache_loc = _inputs(
                shape, i, rank, tokens, device
            )
            idx = None
            if os.environ.get("FRONT_IDX", "0") == "1":
                w, idx, _ = indexer_inputs(w, cs, kv_cache.size(0), seed=7 + i)
            args.append(
                _args(
                    w,
                    x,
                    cs,
                    positions,
                    kv_cache,
                    cache_loc,
                    partials[i % 2],
                    group.group_name,
                    idx,
                )
            )

        def step(args=args) -> None:
            for a in args:
                compile_kernel(a)(*a)

        median, minimum = graph_time(step, layers, reps)
        if verbose:
            say(
                f"rank{rank} T={tokens} us/launch med {median:.2f} min {minimum:.2f} "
                f"(~{megabytes:.0f} MB weights -> {megabytes / median:.2f} TB/s)"
            )
        results[tokens] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The four-rank check, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main(
        "glm5_3_attn_front_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
