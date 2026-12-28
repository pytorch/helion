# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) NVFP4 MoE for a TP4 speculative-verify step (up to 8
requests' windows: T <= 64 rows), with the tensor-parallel all-reduce, the
residual add and the next layer's input RMSNorm fused into the same persistent
Gluon megakernel.

The structure is ``qwen3_5_moe_tp4``'s; what differs is the model:

- 256 routed experts at a quarter of the intermediate (512) per rank, in
  FlashInfer's trtllm-gen layout, read in place (``qwen3_5_moe_tp4``'s
  docstring has the row maps): W13 [E, 1024, 3072], W2 [E, 6144, 256].
- Routing: DeepSeek-V3's noaux_tc with one group (``_route``, in
  ``stable_key``'s full-FP32 order: sigmoid scores, the top 8 of score +
  correction bias, their scores renormalized times the routed scale, 2.5),
  computed by the attention side (``glm5_3_attn_out_tp4``) from its router fold
  in its o_proj cross-rank step, as the reference megakernel does: the kernel
  takes the picks (``topk_ids`` in pick order, ``topk_weights`` and
  ``token_experts``, the picks as a bitmap of the experts), so W13's weights
  stream from entry.
- The routed experts' NVFP4 input (``input_q``, ``input_scale``: E2M1 pairs,
  16-group E4M3 scales over the input global scale) is the attention side's
  too: its norm tail writes it beside the BF16 input (as TensorRT-LLM's fused
  all-reduce + RMSNorm + FP4 quant does), so W13 reads it at entry, with no
  quant root and no hop.
- The shared expert is BF16 (gate rows [0, 512), up rows [512, 1024) of
  ``shared_w13``) with no gate: K-split gate / up, SiLU in BF16, BF16 down.
- W2's K (512) is one MMA step: 32 KB tiles (``scale_tiles``), two per task.
- Every weight streams once a launch (the shared expert's, and W13's, W2's
  and their scales for each distinct expert): their loads are evict_first
  (``qwen3_5_moe_tp4``'s), so the stream leaves L2 to the activations, the
  routed rows and the tail's buffers (4 ranks, captured routing: 6 / 12 / 24 /
  48 rows -0.8 / -1.9 / -3.9 / -6.5 us a launch).

The roots: shared gate / up, shared activation, routed W13 (128-row tile x
distinct-expert slot, full K, SwiGLU, NVFP4 activation), shared down, routed
W2 (64 KB part x slot), combine into this rank's symmetric partial, the
all-reduce with the residual and the norm.

GLM-5.4 (GlmLoop): before a loop region's first slot the kernel also takes
SGLang's region entry (``glm_loop_region_entry``) on the residual stream it
writes. ``blend``: the residual blended with the cycle's input, ``c + beta (x -
c)`` (each op rounded to BF16, as SGLang's kernel); ``gate``: the result also
written as the next cycle's input (``cycle_output``) and the next blend's
coefficient ``beta_out = sigmoid(gate_w . rms_norm(x) + gate_b)`` (the
parameter-free RMSNorm at FP32's epsilon; the dot in FP32 over the unrounded
normed values, one rounding fewer than SGLang's). The norm (the next slot's
input RMSNorm) then reads the blended residual. Off (the defaults: GLM-5.3 and
every other slot), the code is the plain tail's.

Every row of the step rides one token tile (``lanes``: the rows' next power of
two, at least 16) as the MMAs' columns, so each weight tile streams once for all
rows: the shared expert's, W13's and W2's. W2's values go out in hidden order
(``hidden_order``: contiguous row stores). Past 16 lanes the norm's row sums go
through global memory and the all-reduce takes wider tasks; past 32 lanes W13's
and W2's tasks take twice the tiles and the ring is 3 deep.
The shared down follows W13 in root order: its tasks wait for the shared
activation, and ahead of W13 they would hold workers W13's tiles need.

Split-K partials and the all-reduce are summed in a fixed order and the only
atomics are the compiler's int32 counters: the outputs are run-to-run
deterministic.

``correctness_check()`` compares every rank with a torch reference on the
logical weights (``_setup``) at the served steps; ``main()`` runs it, then
times the kernel alone with cold weights; ``--check`` runs only the check::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_tp4/glm5_3_moe_tp4.py [--check]
"""

from __future__ import annotations

import inspect
import operator
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import cold_l2_us
from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import FP4_MAX
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import expert_of
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import fp4_nibble
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import hidden_order
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import pick_bits
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The memory ops lowered as pointer accesses, by (kind, tensor); every other
# memory op is a tensor descriptor (``qwen3_5_moe_tp4``'s choice root for root).
# ``mk_config`` derives the indexing from the binding, so one source serves every
# world size (the all-reduce loads a partial per rank) and window.
POINTER_ACCESSES = frozenset(
    {
        "store shared_partials",  # shared gate / up
        "store shared_act",  # shared activation
        "store shared_output",  # shared down
        "load token_experts",  # W13 and W2: the expert bitmaps
        "store activation_q_groups",  # W13: the activation and its scales
        "store activation_scale_groups",
        "load shared_output",  # combine: shared output, routed rows, weights
        "load routed_output",
        "load topk_weights",
        "load residual",  # all-reduce
        "store residual_output",
        "store norm_partial",
        "store norm_input",
        "load norm_weight",  # norm
        "load norm_partial",
        "load norm_input",
        "store output",
    }
)
# With the region entry (``blend`` / ``gate``), its memory ops too.
REGION_ACCESSES = frozenset(
    {
        "load cycle_input",
        "load beta_in",
        "store cycle_output",
        "load gate_w",
        "store gate_partial",
        "load gate_partial",
        "load gate_b",
        "store beta_out",
    }
)
# Over DSMEM: a token's norm input and row partial sums (six of them, in
# clusters of six).
DSMEM_TENSORS = frozenset({"norm_partial", "norm_input", "gate_partial"})
# torch.nn.functional.rms_norm's default epsilon for FP32 (the damp gate's norm).
GATE_EPS = 1.1920928955078125e-07


def _route(logits, bias, live, experts, routed_scale):
    """A token's top-8 from its FP32 router logits [experts] (noaux_tc with one
    group): the sigmoid scores, the picks the largest score + bias in full FP32
    (``stable_key``'s order: ties to the lower expert), the top-8 of the
    order-preserving value bits (one sort network, largest first, ties to the
    lower index); the picks' scores (a register gather) over their sum times
    ``routed_scale``. Its ids in pick order (``experts`` where ``live`` fails),
    weights and the picks as a bitmap of the experts. (The gather, not one-hot
    sums over the experts: one 8-warp token task 1.66 -> 1.22 us, GB300 12-26;
    GLM-5.4 layer T=6 -0.36..-0.5 us, T=12 -0.43..-0.6, picks bitwise equal.)"""
    scores = torch.sigmoid(logits)
    bits = (scores + bias).view(torch.int32)
    values = torch.where(bits < 0, -2147483648 - bits, bits)
    picks = torch.topk(values, 8).indices
    ids = picks.to(torch.int32)
    # Every pick's score (a register gather: exact).
    weights = torch.gather(scores, 0, picks)
    total = torch.sum(weights)
    ids = torch.where(live, ids, experts)
    return ids, weights / total * routed_scale, pick_bits(ids, live, experts // 32)


def window_experts(token_experts, rows):
    """The step's rows of the picks' bitmaps [R >= rows, words] (rows past
    ``rows``: none, whatever a workspace shared with a longer step holds there)."""
    return hl.load(
        token_experts,
        [hl.arange(token_experts.size(0)), hl.arange(token_experts.size(1))],
        extra_mask=(hl.arange(token_experts.size(0)) < rows)[:, None],
    )


def scale_tiles(chunk, tiles, groups):
    """[tiles * groups * 2, 256]-byte swizzled scales of ``tiles`` consecutive
    128-row tiles (``scale_tile``'s per tile) -> [128 * tiles, 4 * groups]."""
    return (
        chunk.reshape(tiles, groups, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(128 * tiles, 4 * groups)
    )


CONFIG = {
    # The loops without a block size, in loop order: the shared gate / up's token
    # tile (index 0) and K steps, the shared activation's columns, W13's token tile
    # (3), the shared down's token tile (4) and K steps, W2's token tile (6), the
    # combine's columns (1024: against 512, 24 rows -1.9 us, 48 rows -4.5,
    # neutral at 6). The token tiles are the step's lanes (``mk_config``).
    "block_sizes": [16, 128, 256, 16, 16, 128, 16, 1024],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 4,
}
TOKEN_TILES = (0, 3, 4, 6)


def lanes(rows: int) -> int:
    """The token lanes of ``rows`` step rows: the next power of two, at least 16
    (the MMAs' columns: every row in one tile)."""
    return max(16, 1 << (rows - 1).bit_length())


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the token tiles at the step's lanes, the ring 3 deep past
    32 lanes (shared memory), and the per-op and per-loop lists derived from
    ``bound``: the indexing (``POINTER_ACCESSES``), every loop warp-specialized,
    DSMEM on the candidates that move ``DSMEM_TENSORS`` up to 16 lanes and Lamport
    words where in band. (Over DSMEM the all-reduce's tasks, six a row, must be one
    wave of the clusters of six: past 16 lanes they outnumber GB300's resident
    workers.)"""
    n = lanes(int(bound.fake_args[0].size(0)))
    config = dict(CONFIG)
    # The routed experts' W13 / W2 MMAs (token tiles 3 and 6) are max(8, next power of two)
    # wide: one window's 6 rows stay 8 wide, as the one-request image was (16 there: +1.25
    # us/launch at B=1); past 8 rows they equal the lanes.
    routed = max(8, 1 << (int(bound.fake_args[0].size(0)) - 1).bit_length())
    config["block_sizes"] = [
        (routed if i in (3, 6) else n) if i in TOKEN_TILES else b
        for i, b in enumerate(CONFIG["block_sizes"])
    ]
    if n > 32:
        config["num_stages"] = 3
    spec = bound.config_spec
    accesses = {
        fact.indexing_index: f"{fact.kind} {fact.tensor_name}"
        for fact in spec.memory_op_facts
    }
    count = len(spec.default_config().config["indexing"])
    graph = bound.host_function.device_ir.tile_dependency_graph
    return helion.Config(
        **config,
        indexing=[
            "pointer"
            if accesses.get(op, "load None") in POINTER_ACCESSES | REGION_ACCESSES
            else "tensor_descriptor"
            for op in range(count)
        ],
        range_warp_specializes=[True] * len(spec.range_warp_specialize),
        cross_loop_dsmem=[
            n <= 16 and load.tensor_name in DSMEM_TENSORS
            for _, load in graph.dsmem_candidates
        ],
        cross_loop_transport=lamport_transports(bound),
    )


@helion.kernel(
    # Static shapes: the step's rows are a plain int in the host code (the lanes'
    # task sizes below).
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_moe_tp4(
    hidden_input,  # [T, 6144] bf16, the post-attention RMSNorm output
    input_q,  # [T, 3072] uint8: its NVFP4 copy (E2M1 pairs, the even element low)
    input_scale,  # [T, 384] e4m3: the copy's 16-group block scales
    topk_ids,  # [R >= T, 8] int32: each token's picks in pick order (rows past T: none)
    topk_weights,  # [R, 8] f32: their weights (renormalized, times routed_scale)
    token_experts,  # [R, 8] int32: the picks' bitmap (bit b of word w: expert 32 w + b)
    w13,  # [256, 1024, 3072] uint8 (trtllm-gen layout)
    w13_scale,  # [256, 8 * 12, 16, 256] e4m3 (swizzled)
    w2,  # [256, 6144, 256] uint8 (trtllm-gen layout)
    w2_scale,  # [256, 48, 16, 256] e4m3 (swizzled, 128-row tiles)
    alpha1,  # [256] f32
    alpha2,  # [256] f32
    activation_global_scale,  # [1] f32
    shared_w13,  # [1024, 6144] bf16: gate [0, 512), up [512, 1024)
    shared_w2,  # [6144, 512] bf16
    top_k: int,
    routed_scale: float,
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16, the next layer's
    symmetric_partial,  # [T, 6144] bf16 symmetric memory
    group_name: hl.ProcessGroupName,
    cycle_input,  # [T, 6144] bf16: the region's cycle input (``blend``)
    beta_in,  # [T] bf16: its blend coefficient (``blend``)
    gate_w,  # [6144] bf16: the damp gate's weight (``gate``)
    gate_b,  # [1] bf16: its bias (``gate``)
    cycle_output,  # [T, 6144] bf16 out: the next cycle's input (``gate``)
    beta_out,  # [T] bf16 out: the next blend's coefficient (``gate``)
    blend: hl.constexpr = False,  # a region entry's blend (``launch_args``)
    gate: hl.constexpr = False,  # a region entry's damp gate
):
    hl.specialize(hidden_input.size())
    hl.specialize(hidden_input.stride())
    hl.specialize(input_q.size())
    hl.specialize(input_q.stride())
    hl.specialize(input_scale.size())
    hl.specialize(input_scale.stride())
    hl.specialize(topk_ids.size())
    hl.specialize(topk_ids.stride())
    hl.specialize(topk_weights.size())
    hl.specialize(topk_weights.stride())
    hl.specialize(token_experts.size())
    hl.specialize(token_experts.stride())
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
    hl.specialize(cycle_input.size())
    hl.specialize(cycle_input.stride())
    hl.specialize(beta_in.size())
    hl.specialize(gate_w.size())
    hl.specialize(gate_b.size())
    hl.specialize(cycle_output.size())
    hl.specialize(cycle_output.stride())
    hl.specialize(beta_out.size())
    top_k = hl.specialize(top_k)

    rows, hidden = hidden_input.shape
    experts = w13.size(0)
    twice_intermediate, packed_hidden = w13.shape[1:]
    intermediate = twice_intermediate // 2
    packed_intermediate = intermediate // 2
    activation_groups = intermediate // 16
    shared_twice = shared_w13.size(0)
    shared_intermediate = shared_twice // 2
    # Eight picks; the 8-word expert bitmaps.
    assert experts == 256 and top_k == 8
    # W2 takes a rank's whole intermediate as one K step (TP4 512, TP8 256).
    assert intermediate in (256, 512)
    # Up to 8 requests' windows; the routing tables cover every row (rows past
    # ``rows``: never read).
    assert rows <= 64
    expert_words = experts // 32
    assert topk_ids.size(0) >= rows and topk_ids.size(1) == top_k
    assert token_experts.size(0) >= rows and token_experts.size(1) == expert_words
    # The step's distinct experts: at most its picks, and at most the experts.
    slots = min(rows * top_k, experts)
    # (before any allocation: Helion does not see into the call, which would cost
    # the tensors allocated ahead of it their tensor descriptors)
    token_lanes = lanes(rows)
    # K steps of 512 FP4 values: 256 packed bytes and 32 scales per row.
    w13_steps = packed_hidden // 256
    w13_tiles = twice_intermediate // 128
    # Over 32 token lanes two W13 tiles a task: the expert's lookup and the task's
    # claim once for both (Qwen3.5's and Flash's multi-request form; at 48 rows
    # within noise of one tile, -0.2 us).
    w13_per_task = 2 if token_lanes > 32 else 1
    w13_tasks = w13_tiles // w13_per_task
    # W2: 32 KB ring steps (one K step of 256 rows at TP8's K 256, of 128 at TP4's K 512), so the ring step's
    # fixed cost (~0.16 us) stays small against its bytes.
    # Task size, by counting waves: W2's phase ~ (tasks on the critical worker) x (f + bytes / rate), with a
    # task's fixed cost f ~0.7-2 us (its activation's readiness and load before the first MMA, the epilogue).
    # Finer tasks pay f more often and win only where a coarser grid leaves a fractional last wave, so the part
    # count is chosen per model over its served windows. GLM-5.3 (D 25-40 distinct experts, 138 workers): sixths
    # of 128-row tiles (147 KB tasks) make 1.09-1.74 waves at TP8; two 32 KB tiles a task make 2.2-3.5 (TP8) /
    # 4.3-7.0 (TP4) waves: -0.3..-1.4 (TP8) and -0.6..-2.4 (TP4) us/layer. (``qwen3_5_moe_tp4`` keeps 128 KB
    # tasks: its served D ~30 is 0.83 waves of them on 144 workers, and 64 KB tasks there lose +0.7.) Past 32
    # lanes (D ~110-130) four tiles a task (128 KB, ~11-14 waves at TP4): 48 rows -1.4 us; neutral up to 32 lanes.
    w2_tile_rows = 32768 // packed_intermediate
    w2_tiles = hidden // w2_tile_rows
    w2_part_tiles = 4 if token_lanes > 32 else 2
    w2_parts = w2_tiles // w2_part_tiles
    w2_rows = w2.view(experts, w2_tiles, w2_tile_rows, packed_intermediate)
    w2_scale_rows = w2_scale.view(
        experts, w2_tiles, w2_scale.size(2) * w2_tile_rows // 128, 256
    )
    w2_scale_groups = intermediate // 64  # of four E4M3 scales (16 FP4 values each)

    input_q_steps = input_q.view(rows, w13_steps, 256)
    input_scale_steps = input_scale.view(rows, w13_steps, 32)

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
    # input. 16 K chunks (64 tasks of 128 rows x 384 columns): the shared
    # down's input is ready about half the stream sooner than with 8 chunks
    # while the W13 weight prefetch saturates the HBM, and the down tasks hold
    # their workers' W13 activation loads for that much less.
    shared_chunks = 16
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
    # The all-reduce / norm columns a task: 1024, past 16 lanes (the norm through
    # global memory) 2048, fewer tasks (48 rows -1.3 us).
    communication_n = 1024 if token_lanes <= 16 else 2048
    norm_tasks = hidden // communication_n
    norm_partial = torch.empty(
        (rows, norm_tasks), dtype=torch.float32, device=w2.device
    )
    norm_input = torch.empty((rows, hidden), dtype=torch.float32, device=w2.device)
    # The damp gate's dot per (row, task) (``gate``).
    gate_partial = torch.empty(
        (rows, norm_tasks if gate else 1), dtype=torch.float32, device=w2.device
    )

    # Programmatic dependent launch: wait for the previous kernel at entry.
    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # Shared gate/up: BF16 K chunks.
    for sp_tile_n, sp_tile_c, sp_tile_t in hl.tile(
        [shared_twice, shared_chunks, rows], block_size=[128, 1, None]
    ):
        sp_acc = hl.zeros([sp_tile_n, sp_tile_t], dtype=torch.float32)
        for sp_tile_k in hl.tile(shared_chunk_k):
            sp_acc = hl.dot(
                hl.load(
                    shared_w13_chunked,
                    [sp_tile_n, sp_tile_c.begin, sp_tile_k],
                    eviction_policy="evict_first",
                ),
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

    # Routed W13 per (row tiles, distinct expert): the step's j-th distinct
    # expert (ascending ids), its 128-row tiles (one, two past 32 lanes) over the
    # full K, then SwiGLU and the NVFP4 activation of each tile's 64
    # intermediates for every row of the step.
    for p_task, p_t, p_j in hl.tile([w13_tasks, rows, slots], block_size=[1, None, 1]):
        p_words = hl.reduce(operator.or_, window_experts(token_experts, rows), dim=0)
        p_counts = popcount(p_words)
        p_before = hl.cumsum(p_counts, dim=0) - p_counts
        p_distinct = torch.sum(p_counts)
        p_global_scale = torch.sum(activation_global_scale[:])
        if p_j.begin < p_distinct:
            p_expert = expert_of(
                p_words, p_before, p_j.begin, lanes=expert_words, counts=p_counts
            )
            p_alpha = alpha1[p_expert]
            for p_u in hl.tile(w13_per_task, block_size=1):
                p_tile = p_task.begin * w13_per_task + p_u.begin
                p_acc = hl.zeros([128, p_t], dtype=torch.float32)
                for p_s in hl.tile(w13_steps, block_size=1):
                    p_acc = hl.dot_scaled(
                        hl.load(
                            w13_view,
                            [
                                p_expert,
                                p_tile * 128 + hl.arange(128),
                                p_s.begin,
                                slice(None),
                            ],
                            eviction_policy="evict_first",
                        ),
                        scale_tile(
                            hl.load(
                                w13_scale,
                                [
                                    p_expert,
                                    p_tile * w13_steps + p_s.begin,
                                    slice(None),
                                    slice(None),
                                ],
                                eviction_policy="evict_first",
                            )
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
                    (p_acc.T * p_alpha)
                    .reshape(p_tokens, 4, 2, 2, 8)
                    .permute(0, 1, 4, 2, 3)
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
                activation_q_groups[p_j.begin, p_t, p_tile, :, :] = (
                    p_low | p_high << 4
                ).to(torch.uint8)
                activation_scale_groups[p_j.begin, p_t, p_tile, :] = p_block_scale

    # Shared down projection (BF16), after W13 in root order: its tasks wait for
    # the shared activation, and ahead of W13 they would hold workers W13's
    # tiles need (64-row tasks, 96: they end soon after their activation lands).
    for sd_tile_n, sd_tile_t in hl.tile([hidden, rows], block_size=[64, None]):
        sd_acc = hl.zeros([sd_tile_n, sd_tile_t], dtype=torch.float32)
        for sd_tile_k in hl.tile(shared_intermediate):
            sd_acc = hl.dot(
                hl.load(
                    shared_w2, [sd_tile_n, sd_tile_k], eviction_policy="evict_first"
                ),
                shared_act[sd_tile_t, sd_tile_k].T,
                acc=sd_acc,
            )
        shared_output[sd_tile_t, sd_tile_n] = sd_acc.T.to(torch.bfloat16)

    # Routed W2 per (64 KB part, distinct expert): 32 KB tiles of one K step, for
    # every row of the step that picked the expert, stored in the row's slot of
    # its pick.
    for q_part, q_t, q_j in hl.tile([w2_parts, rows, slots], block_size=[1, None, 1]):
        q_words = hl.reduce(operator.or_, window_experts(token_experts, rows), dim=0)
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
                q_acc = hl.zeros([w2_tile_rows, q_t], dtype=torch.float32)
                for _q_k in hl.tile(1, block_size=1):
                    q_acc = hl.dot_scaled(
                        hl.load(
                            w2_rows,
                            [q_expert, q_row_tile, slice(None), slice(None)],
                            eviction_policy="evict_first",
                        ),
                        scale_tiles(
                            hl.load(
                                w2_scale_rows,
                                [q_expert, q_row_tile, slice(None), slice(None)],
                                eviction_policy="evict_first",
                            ),
                            w2_tile_rows // 128,
                            w2_scale_groups,
                        ),
                        "e2m1",
                        activation_q[q_j.begin, q_t, :].T,
                        activation_scale[q_j.begin, q_t, :],
                        "e2m1",
                        acc=q_acc,
                        out_dtype=torch.float32,
                    )
                hl.store(
                    routed_rows,
                    [
                        (q_t.index * top_k + q_where)[:, None],
                        (q_row_tile * w2_tile_rows + hl.arange(w2_tile_rows))[None, :],
                    ],
                    hidden_order((q_acc.T * q_alpha).to(torch.bfloat16)),
                    extra_mask=q_used[:, None],
                )

    # The next kernel may launch once the weight stream is done: its CTAs take
    # the SMs this kernel's workers leave and fetch their constant weights
    # during the combine and the all-reduce (which read no weights).
    hl.pdl_launch_dependents()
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
        if blend:
            # The region entry's blend, c + beta (x - c), each op in BF16.
            rb_c = cycle_input[comm_token, comm_tile_n].to(torch.float32)
            rb_d = (comm_sum.to(torch.bfloat16).to(torch.float32) - rb_c).to(
                torch.bfloat16
            )
            rb_p = (beta_in[comm_token].to(torch.float32) * rb_d.to(torch.float32)).to(
                torch.bfloat16
            )
            comm_sum = rb_c + rb_p.to(torch.float32)
        residual_output[comm_token, comm_tile_n] = comm_sum.to(torch.bfloat16)
        comm_sum = comm_sum.to(torch.bfloat16).to(torch.float32)
        if gate:
            # The next cycle's input, and the damp gate's dot over the task's columns.
            cycle_output[comm_token, comm_tile_n] = comm_sum.to(torch.bfloat16)
            gate_partial[comm_token, comm_tile_n.id] = torch.sum(
                comm_sum * gate_w[comm_tile_n].to(torch.float32)
            )
        norm_partial[comm_token, comm_tile_n.id] = torch.sum(comm_sum * comm_sum)
        norm_input[comm_token, comm_tile_n] = comm_sum
    for norm_tile_t, norm_tile_n in hl.tile(
        [rows, hidden], block_size=[1, communication_n]
    ):
        norm_token = norm_tile_t.begin
        # The weights first: they do not wait for the all-reduce.
        norm_weights = norm_weight[norm_tile_n].to(torch.float32)
        norm_ms = torch.sum(norm_partial[norm_token, :]) / hidden
        norm_scale = torch.rsqrt(norm_ms + NORM_EPS)
        output[norm_token, norm_tile_n] = (
            norm_input[norm_token, norm_tile_n] * norm_scale * norm_weights
        ).to(torch.bfloat16)
        if gate:
            # The damp gate: sigmoid(gate_w . rms_norm(x) + gate_b), its logit in
            # BF16 (SGLang's), from the row's first task.
            ng_rms = torch.rsqrt(norm_ms + GATE_EPS)
            ng_logit = (
                ng_rms * torch.sum(gate_partial[norm_token, :])
                + gate_b[0].to(torch.float32)
            ).to(torch.bfloat16)
            if norm_tile_n.begin == 0:
                beta_out[norm_tile_t] = torch.sigmoid(ng_logit.to(torch.float32)).to(
                    torch.bfloat16
                )
    return (
        output,
        residual_output,
        topk_weights,
        topk_ids,
        routed_output,
        shared_output,
        input_q,
        input_scale,
        activation_q,
        activation_scale,
    )


_PARAMS = list(inspect.signature(glm5_3_moe_tp4.fn).parameters)
GROUP_ARG = _PARAMS.index("group_name")
_NO_REGION: dict = {}


def no_region(rows: int, hidden: int, device) -> tuple:
    """The region-entry tensors of a slot that opens no loop region (cached
    per shape: never read or written with ``blend`` and ``gate`` off)."""
    key = (rows, hidden, str(device))
    if key not in _NO_REGION:
        bf16 = torch.bfloat16
        _NO_REGION[key] = (
            torch.zeros((rows, hidden), dtype=bf16, device=device),
            torch.zeros((rows,), dtype=bf16, device=device),
            torch.zeros((hidden,), dtype=bf16, device=device),
            torch.zeros((1,), dtype=bf16, device=device),
            torch.zeros((rows, hidden), dtype=bf16, device=device),
            torch.zeros((rows,), dtype=bf16, device=device),
        )
    return _NO_REGION[key]


def launch_args(args: tuple) -> tuple:
    """``args`` through ``group_name`` with the region-entry tensors
    (``no_region``) and ``blend`` / ``gate`` (off) filled in when not given."""
    if len(args) > GROUP_ARG + 1:
        return tuple(args)
    hidden_input = args[0]
    region = no_region(hidden_input.size(0), hidden_input.size(1), hidden_input.device)
    return (*args, *region, False, False)


def compile_kernel(args: tuple):
    """``glm5_3_moe_tp4`` compiled for ``args`` (``launch_args``) with
    ``mk_config`` (once per binding); the callable takes ``args`` as given."""
    kernel = compiled(glm5_3_moe_tp4, mk_config, launch_args(args))
    return lambda *call: kernel(*launch_args(call))


# Served steps' rows: 1, 2, 4 and 8 requests' verify windows (6 rows each:
# speculative-num-draft-tokens, EAGLE 5/1/6).
TOKENS = (6, 12, 24, 48)
# A served step's distinct experts by its rows (GSM8K text, mean; random-token
# prompts route to fewer).
DISTINCT = {6: 30, 12: 53, 18: 73, 24: 86, 30: 99, 36: 110, 42: 118, 48: 127}


def region_reference(
    pre, cycle_input, beta_in, gate_w, gate_b, norm_weight, blend, gate
):
    """SGLang's region entry on the BF16 residual ``pre`` (``glm_loop_region_entry``:
    the blend op by op in BF16, the damp gate over the BF16-rounded normed values),
    then the slot's input RMSNorm: (normed output, residual, beta or None)."""
    x = pre
    if blend:
        c = cycle_input.float()
        d = (x.float() - c).to(torch.bfloat16).float()
        p = (beta_in.float()[:, None] * d).to(torch.bfloat16).float()
        x = (c + p).to(torch.bfloat16)
    beta = None
    xf = x.float()
    if gate:
        normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + GATE_EPS)).to(
            torch.bfloat16
        )
        logit = (normed.float() @ gate_w.float() + gate_b.float()).to(torch.bfloat16)
        beta = torch.sigmoid(logit.float()).to(torch.bfloat16)
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    return (out * norm_weight.float()).to(torch.bfloat16), x, beta


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.moe_reference`` on its own weights at each
    step of ``TOKENS``, for a "served" step (routed to the served mean of
    distinct experts, ``DISTINCT``), a "clustered" one (every row the same: one
    expert set) and a "spread" step one row shorter (independent rows: the most
    experts) in the same routing tables, with the reference's picks and NVFP4
    input (``_setup.moe_picks``, ``_setup.moe_input_nvfp4``): the NVFP4 input
    and activations against their exact quantization, the residual output and
    the normed output within 2e-2 relative RMS, and a second launch bitwise
    equal (``qwen3_5_moe_tp4``'s check)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.MoeShape()
    weights = _setup.moe_weights(shape, seed=100 + rank, device=device)
    weight_args = _setup.moe_kernel_weight_args(weights, shape)
    ok = True
    for window in TOKENS:
        g = torch.Generator(device=device)
        g.manual_seed(7)
        served = torch.randn(window, shape.hidden, generator=g, device=device)
        distinct = DISTINCT[window]
        router = _setup.window_router(
            served.to(torch.bfloat16), distinct, shape, seed=window
        )
        cases = {
            f"served D={distinct}, T={window}": (served, router),
            f"clustered, T={window}": (
                torch.randn(1, shape.hidden, generator=g, device=device).repeat(
                    window, 1
                ),
                weights["router"],
            ),
        }
        residual = torch.randn(window, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        norm_weight = (
            1 + 0.1 * torch.randn(shape.hidden, generator=g, device=device)
        ).to(torch.bfloat16)
        short = window - 1
        cases[f"spread, T={short}"] = (
            torch.randn(short, shape.hidden, generator=g, device=device),
            weights["router"],
        )
        partials = {
            tokens: symmetric_partials(tokens, shape.hidden, group.group_name, device)
            for tokens in (window, short)
        }
        for name, (xf, router) in cases.items():
            tokens = xf.size(0)
            x, res = xf.to(torch.bfloat16), residual[:tokens]
            logits = x.float() @ router.float().T
            picks = _setup.moe_picks(logits, weights["bias"], shape, lanes(window))
            x_q = _setup.moe_input_nvfp4(x, weights["input_global"].item())
            args = (
                x,
                *x_q,
                *picks,
                *weight_args,
                res,
                norm_weight,
                partials[tokens][0],
                group.group_name,
            )
            out = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            distinct = len(set(picks[0][:tokens].flatten().tolist()))
            partial, _, quant = _setup.moe_reference(
                x,
                dict(weights, router=router),
                (out[6], out[7], out[8][:distinct], out[9][:distinct]),
                shape,
            )
            rows = [f"  {'distinct experts':<22} {distinct}"]
            for label, (got, exact) in quant.items():
                ok &= report(rows, label, got, exact, 2e-2)
            output, residual_output = all_reduce_norm(
                partial, res, norm_weight, NORM_EPS
            )
            ok &= report(rows, "residual_out", out[1], residual_output, 2e-2)
            ok &= report(rows, "output", out[0], output, 2e-2)
            args = (
                x,
                *x_q,
                *picks,
                *weight_args,
                res,
                norm_weight,
                partials[tokens][1],
                group.group_name,
            )
            again = compile_kernel(args)(*args)
            deterministic = torch.equal(again[0], out[0])
            rows.append(
                f"  {'determinism':<22} "
                f"{'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            if name.startswith("served"):
                # GLM-5.4's region entries on this step: the damp gate alone (the
                # first cycle's), the blend and the gate, the blend alone (the coda's).
                gr = torch.Generator(device=device)
                gr.manual_seed(11 + window)
                cycle_input = (
                    residual_output.float()
                    + 0.5
                    * torch.randn(residual_output.shape, generator=gr, device=device)
                ).to(torch.bfloat16)
                beta_in = torch.rand(tokens, generator=gr, device=device).to(
                    torch.bfloat16
                )
                gate_w = (
                    0.02 * torch.randn(shape.hidden, generator=gr, device=device)
                ).to(torch.bfloat16)
                gate_b = torch.full((1,), 0.25, device=device).to(torch.bfloat16)
                for i, (blend, gate) in enumerate(
                    ((False, True), (True, True), (True, False))
                ):
                    cycle_output = torch.full_like(cycle_input, float("nan"))
                    beta_out = torch.full_like(beta_in, float("nan"))
                    args = (
                        x,
                        *x_q,
                        *picks,
                        *weight_args,
                        res,
                        norm_weight,
                        partials[tokens][i % 2],
                        group.group_name,
                        cycle_input,
                        beta_in,
                        gate_w,
                        gate_b,
                        cycle_output,
                        beta_out,
                        blend,
                        gate,
                    )
                    got = compile_kernel(args)(*args)
                    torch.cuda.synchronize()
                    ref_out, ref_x, ref_beta = region_reference(
                        residual_output,
                        cycle_input,
                        beta_in,
                        gate_w,
                        gate_b,
                        norm_weight,
                        blend,
                        gate,
                    )
                    tag = f"region {'blend+' if blend else ''}{'gate' if gate else ''}"
                    ok &= report(rows, f"{tag} residual", got[1], ref_x, 2e-2)
                    ok &= report(rows, f"{tag} output", got[0], ref_out, 2e-2)
                    if gate:
                        ok &= report(
                            rows,
                            f"{tag} cycle_out",
                            cycle_output,
                            got[1],
                            0.0,
                            bitwise=True,
                        )
                        ok &= report(rows, f"{tag} beta", beta_out, ref_beta, 1e-2)
            if verbose or not ok:
                say(f"rank{rank} {name}\n" + "\n".join(rows))
    verdict(ok, group, "glm5_3_moe_tp4")


# The timed steps' rows (1, 2, 4, 6 and 8 requests).
BENCHMARK_TOKENS = (6, 12, 24, 36, 48)


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served steps (``qwen3_5_moe_tp4.benchmark``):
    ``LAYERS`` distinct weight copies (default 8, about 1.4 GB each; even) back
    to back, ``REPS`` times (default 4) in one CUDA graph. Each copy's router
    routes the step to the served mean of distinct experts (``DISTINCT``; the
    env variable of that name sets one count for every step), or with
    ``ROUTES=DIR`` (a served capture: GLM-5.4's plugin GLM54_ROUTE_CAPTURE) a
    step of that many rows takes the captured routing tables, a different
    (step, layer) one per copy, spread over the capture."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    assert layers % 2 == 0, "LAYERS must be even"
    reps = int(os.environ.get("REPS", "4"))
    shape = _setup.MoeShape()
    weights = [
        _setup.moe_benchmark_weights(i, rank, device, shape) for i in range(layers)
    ]
    torch.cuda.empty_cache()
    norm_weight = torch.ones(shape.hidden, device=device, dtype=torch.bfloat16)
    results = {}
    captured = {}
    if os.environ.get("ROUTES"):
        import glob

        for f in sorted(glob.glob(os.path.join(os.environ["ROUTES"], "route_T*.pt"))):
            d = torch.load(f)
            captured.setdefault(int(d["rows"]), []).extend(
                zip(d["ids"], d["wts"], d["bits"], strict=True)
            )
    for tokens in BENCHMARK_TOKENS:
        distinct = int(os.environ.get("DISTINCT", DISTINCT[tokens]))
        g = torch.Generator(device=device)
        g.manual_seed(3)
        x = torch.randn(tokens, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        args = []
        for i, w in enumerate(weights):
            router = _setup.window_router(x, distinct, shape, seed=i)
            logits = x.float() @ router.float().T
            picks = _setup.moe_picks(logits, w["bias"], shape, lanes(tokens))
            if tokens in captured:
                table = captured[tokens][i * len(captured[tokens]) // layers]
                assert table[0].size(0) == lanes(tokens), table[0].shape
                picks = tuple(t.to(device) for t in table)
            x_q = _setup.moe_input_nvfp4(x, w["input_global"].item())
            args.append((*x_q, *picks, *_setup.moe_kernel_weight_args(w, shape)))
        residual = torch.randn(tokens, shape.hidden, generator=g, device=device).to(
            torch.bfloat16
        )
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)

        def launch(
            i: int, x=x, args=args, residual=residual, partials=partials
        ) -> tuple[torch.Tensor, ...]:
            call = (
                x,
                *args[i],
                residual,
                norm_weight,
                partials[i % 2],
                group.group_name,
            )
            return compile_kernel(call)(*call)

        def step(launch=launch) -> None:
            for i in range(layers):
                launch(i)

        median, minimum = graph_time(step, layers, reps)
        # (two launches, the partials' two buffers, as the layers alternate them)
        cold = cold_l2_us(lambda launch=launch: (launch(0), launch(1))) / 2
        routed = [
            len(set(args[i][2][:tokens].flatten().tolist())) for i in range(layers)
        ]
        if tokens in captured:
            distinct = sum(routed) / layers
        # Bytes a launch streams: the shared expert, and W13, W2 and their scales
        # for each distinct expert.
        H, N = shape.hidden, shape.intermediate
        expert_bytes = N * H + 2 * N * H // 16 + H * N // 2 + H * N // 16
        shared_bytes = 2 * 3 * shape.shared_intermediate * H
        megabytes = (distinct * expert_bytes + shared_bytes) / 1e6
        if verbose:
            say(
                f"rank{rank} T={tokens} distinct={'/'.join(map(str, routed))} "
                f"us/launch med {median:.2f} min {minimum:.2f} cold-L2 {cold:.2f} "
                f"(~{megabytes:.0f} MB -> {megabytes / median:.2f} TB/s)",
            )
        results[tokens] = {
            "latency_us": median,
            "min_latency_us": minimum,
            "cold_l2_us": cold,
        }
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The four-rank check, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main("glm5_3_moe_tp4", correctness_check, benchmark, verbose, check_only)


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
