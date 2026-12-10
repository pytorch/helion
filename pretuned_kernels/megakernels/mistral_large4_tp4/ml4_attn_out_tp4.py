# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Mistral-Large-4 attention output side for a TP4 speculative-verify window (one
request, T <= 8 tokens), from the FP8 MLA queries and the indexer's top-k to the
MoE's input, as one persistent Gluon megakernel (``glm5_3_attn_out_tp4``'s
structure without its router fold).

Per rank: 16 heads. The roots:

- splits: per (token, split of 64 top-k picks; 128 past 4 rows), the sparse MLA
  over the picked slots of the raw FP8 MLA cache (the layer's, or its KV provider's)
  with swapped operands (slots as the MMA rows, heads as its columns): QK over the
  576 dims (a NoPE layer's rope dims are zero in the query and the cache), the
  softmax (log2 domain, the layer's scale), P (E4M3, times 256; 448 for 128 picks)
  V over the 512 latent dims; BF16 partials and the log2-sum-exp2 per head (FP32).
- value up-projection with the splits' merge: per (head, token), W_UV (128 value
  rows) over the 512 latent dims of the token's split partials, combined by their
  normalized log2-sum-exp2 weights, BF16; and the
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

The splits are merged and the partials summed in a fixed order (no float atomics):
the outputs are run-to-run deterministic.

``correctness_check()`` compares every rank with the torch reference (``_setup``);
``main()`` runs it, then times the kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_attn_out_tp4.py [--check]
"""

from __future__ import annotations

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
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4._setup import NORM_EPS
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The weight streams ride the TMA ring: W_UV and o_proj (with its scale bytes),
# with their activation operands; the split tasks' cache rows are TMA gathers,
# which their dots read in place; every other memory op is a pointer access.
RING_LOADS = ("w_uv", "att_ws", "op_view", "o_mx", "vq8_steps", "vqs_steps")
GATHER_LOADS = ("kv_cache",)
CONFIG = {
    # W_UV's K
    "block_sizes": [64],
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
    config["cross_loop_inband_protocol"] = ["lamport"] * len(
        default["cross_loop_inband_protocol"]
    )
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
    scale_log2: float,  # the layer's softmax scale * log2(e)
    residual,  # [T, 6144] bf16
    norm_weight,  # [6144] bf16: post_attention_layernorm
    symmetric_partial,  # [T, 6144] bf16 symmetric memory
    group_name: hl.ProcessGroupName,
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
    hl.specialize(residual.size())
    hl.specialize(residual.stride())
    hl.specialize(norm_weight.size())
    hl.specialize(norm_weight.stride())
    hl.specialize(symmetric_partial.size())
    hl.specialize(symmetric_partial.stride())

    rows, heads, qk_dim = q.shape
    top_k = topk.size(1)
    v_head, kv_lora = w_uv.shape[1:]
    hidden, q_width = o_proj.shape
    rope_dim = qk_dim - kv_lora
    assert rows <= 8 and heads in (8, 16) and qk_dim == 576 and kv_lora == 512
    assert q_width == heads * v_head and v_head == 128
    dev = residual.device
    # Splits of 64 picks (32 a token) up to 4 tokens; past 4, 128 picks (16 a
    # token); one token: 32 picks. (Arithmetic on the specialized row count.)
    longer = rows // 5
    split_n = 64 * (1 + longer) // (1 + 2 // (rows + 1))
    splits = top_k // split_n
    p_scale = 256.0 + 192.0 * longer
    assert splits * split_n == top_k
    padded_rows = 1 << (rows - 1).bit_length()
    att_ws = torch.empty(
        (padded_rows, splits, heads, kv_lora), dtype=torch.bfloat16, device=dev
    )
    lse_ws = torch.empty((padded_rows, splits, heads), dtype=torch.float32, device=dev)
    attn_v = torch.empty((rows, heads, v_head), dtype=torch.bfloat16, device=dev)
    attn_v_rows = attn_v.view(rows, q_width)
    # o_proj: FP8 K steps of 256 (8 E8M0 bytes a row), two chunks of 8 heads.
    op_steps = q_width // 256
    op_chunk_steps = op_steps // 2
    op_view = o_proj.view(hidden, op_steps, 256)
    # the values' hi / lo MXFP8 operand: 32 rows (hi 0-15, lo 16-31; rows past
    # the window zero), its E8M0 bytes per (K step, row, 32 columns)
    vq8 = torch.zeros((32, q_width), dtype=torch.float8_e4m3fn, device=dev)
    vq8_steps = vq8.view(32, op_steps, 256)
    # its E8M0 bytes, a K step's [32 rows, 8 groups] as [8, 32] (a tensor-descriptor
    # box: 8 rows of 32 bytes)
    vqs_steps = torch.zeros((op_steps, 8, 32), dtype=torch.uint8, device=dev)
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

    hl.pdl_wait()
    hl.prefetch_code()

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
        att_ws[sp_token, sp_s.begin, :, :] = (acc / (p_scale * safe_sum[None, :])).T.to(
            torch.bfloat16
        )
        lse_ws[sp_token, sp_s.begin, :] = torch.where(
            seen, safe_max + torch.log2(safe_sum), float("-inf")
        )

    # Value up-projection per (head, token) over the token's split partials, the
    # splits merged by their normalized log2-sum-exp2 weights (computed under the
    # MMAs), BF16; then the values as o_proj's two MXFP8 operands (hi = E4M3 of v
    # over its 32-group E8M0 scale, lo = E4M3 of the remainder v - hi over its own),
    # so the hi and lo block-scaled MMAs against the FP8 weight approach the W8A16
    # product (SGLang's small-M o_proj keeps the values BF16).
    for uv_h, uv_t in hl.tile([heads, rows], block_size=[1, 1]):
        uv_token = uv_t.begin
        uv_lse = lse_ws[uv_token, :, uv_h.begin]
        uv_best = torch.amax(uv_lse, dim=0)
        uv_best = torch.where(uv_best == float("-inf"), 0.0, uv_best)
        uv_w = torch.exp2(uv_lse - uv_best)
        uv_den = torch.sum(uv_w, dim=0)
        uv_w = uv_w / torch.where(uv_den > 0, uv_den, 1.0)
        uv_acc = hl.zeros([v_head, splits], dtype=torch.float32)
        for uv_k in hl.tile(kv_lora):
            uv_acc = hl.dot(
                w_uv[uv_h.begin, :, uv_k],
                att_ws[uv_token, :, uv_h.begin, uv_k].T,
                acc=uv_acc,
            )
        uv_v = torch.sum(uv_acc * uv_w[None, :], dim=1).to(torch.bfloat16)
        uv_cols = uv_h.begin * v_head + hl.arange(v_head)
        attn_v_rows[uv_token, uv_cols] = uv_v
        uv_g = uv_v.to(torch.float32).reshape(4, 32)
        uv_hi, uv_hs = fp8_e8m0_rows(uv_g)
        uv_lo, uv_ls = fp8_e8m0_rows(uv_g - uv_hi.to(torch.float32) * uv_hs[:, None])
        vq8[uv_token, uv_cols] = uv_hi.reshape(v_head)
        vq8[16 + uv_token, uv_cols] = uv_lo.reshape(v_head)
        # (a head's 128 columns: 4 of its K step's 8 groups)
        uv_srow = uv_h.begin // 2 * 32 + uv_token
        uv_g4 = uv_h.begin % 2 * 4 + hl.arange(4)
        hl.store(vqs_rows, [uv_srow, uv_g4], e8m0_bytes(uv_hs))
        hl.store(vqs_rows, [16 + uv_srow, uv_g4], e8m0_bytes(uv_ls))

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
    # the chunks' sum in order, BF16 (SGLang's o_proj output), published
    for pub_t, pub_n in hl.tile([rows, hidden], block_size=[1, communication_n]):
        symmetric_partial[pub_t, pub_n] = (
            op_part0[pub_t, pub_n] + op_part1[pub_t, pub_n]
        ).to(torch.bfloat16)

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
        output[norm_token, norm_tile_n] = (
            norm_input[norm_token, norm_tile_n] * norm_scale * norm_weights
        ).to(torch.bfloat16)
    return output, residual_output, attn_v


def compile_kernel(args: tuple):
    """``ml4_attn_out_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(ml4_attn_out_tp4, mk_config, args)


# The served window: 4 rows (DSpark gamma 3 + 1).
TOKENS = (4,)
SCALE_LOG2 = _setup.SOFTMAX_SCALE * math.log2(math.e)


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.out_reference`` per served window, for a short
    context (every slot picked, the rest -1) and a long one (2048 random picks):
    the value rows, the residual output and the normed output within 2e-2
    relative RMS, a second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = _setup.AttnShape()
    w = _setup.out_weights(shape, seed=100 + rank, device=device)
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
        for context in (300, 5000):
            c = _setup.make_cache(tokens, context, shape, seed=11 + rank, device=device)
            args = (c["q"], c["kv_cache"], c["topk"], w["w_uv"], w["o_proj"], w["o_mx"])
            launch = (
                *args,
                SCALE_LOG2,
                residual,
                norm_weight,
                partials[0],
                group.group_name,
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
            launch = (
                *args,
                SCALE_LOG2,
                residual,
                norm_weight,
                partials[1],
                group.group_name,
            )
            again = compile_kernel(launch)(*launch)
            deterministic = torch.equal(again[0], out[0])
            rows.append(
                f"  {'determinism':<22} "
                f"{'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
            )
            ok &= deterministic
            if verbose or not ok:
                say(f"rank{rank} T={tokens} context={context}\n" + "\n".join(rows))
    verdict(ok, group, "ml4_attn_out_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window (context 8192): ``LAYERS``
    distinct weight copies (default 16) back to back, ``REPS`` times in one CUDA
    graph."""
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
        partials = symmetric_partials(tokens, shape.hidden, group.group_name, device)

        def step(c=c, residual=residual, partials=partials) -> None:
            for i, w in enumerate(ws):
                launch = (
                    c["q"],
                    c["kv_cache"],
                    c["topk"],
                    w["w_uv"],
                    w["o_proj"],
                    w["o_mx"],
                    SCALE_LOG2,
                    residual,
                    norm_weight,
                    partials[i % 2],
                    group.group_name,
                )
                compile_kernel(launch)(*launch)

        median, minimum = graph_time(step, layers, reps)
        if verbose:
            say(
                f"rank{rank} T={tokens} context={context} us/launch med {median:.2f} min {minimum:.2f}"
            )
        results[tokens] = {"latency_us": median, "min_latency_us": minimum}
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
