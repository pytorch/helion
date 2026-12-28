# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) dense MLP sublayer (layers 0-2: BF16, intermediate 12288, 3072 a
rank) at TP4 for a speculative-verify window (6 rows a request, T = 6-48), with the
all-reduce, the residual add and the next layer's input RMSNorm in one persistent
Gluon megakernel. Replaces SGLang's gate_up GEMM, SiluAndMul, the down GEMM and the
fused all-reduce + residual + RMSNorm.

The roots (one persistent CTA per SM, TMA ring, dynamic dispatch):

1. gate | up per (K chunk of 1024, half, 128 intermediates): FP32 partials (288 tasks
   of 256 KB, under two waves). The K chunk fastest, then gate before up: a block's
   tasks are adjacent, so down's first K chunk can start before the last wave ends;
2. activation per (16 rows, 128 intermediates): the chunk sums in order, each rounded
   to BF16 (the GEMM's output), SiLU(gate) * up in FP32, BF16 (SiluAndMul; no limit);
3. down per (128-row tile of the hidden, K chunk of 1024): FP32 partials (144 tasks:
   one wave), K chunk-major;
4. publish per (16 rows, 128 columns): the chunk sums in order, BF16 (the GEMM's
   output) into this rank's symmetric partial;
5. all-reduce + residual per (16 rows, 128 columns): the ranks' partials in rank order
   (FP32), BF16, + residual, BF16 (the residual output);
6. the next layer's input RMSNorm per (16 rows, 256 columns).

Every split sum is in a fixed order and the all-reduce in rank order (no atomics):
deterministic run to run, the same bits on every rank. The token tiles are the
window padded to 16 / 32 / 64 rows (one weight read a launch up to 64 rows); the
tail's tiles are 16 rows (a 64-row tile of 512 columns spills).

``correctness_check()`` compares every rank with the torch reference (``reference``,
SGLang's rounding points) at each window of ``ROWS``; ``main()`` runs it, then times
the kernel with cold weights against the stock chain (torch ops)::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_dense_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import same
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_flash_tp4._setup import poison
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

import helion
import helion.language as hl

HIDDEN = 6144
INTERMEDIATE = 3072  # a TP4 rank's share of 12288
UP_CHUNKS = (
    6  # gate | up's K chunks of 1024 (288 tasks of 256 KB: < 2 waves; 3 or 4: slower)
)
DOWN_CHUNKS = 3  # down's K chunks of 1024 (144 tasks: one wave)
NORM_EPS = 1e-5
# The weight streams' K block (TMA box [128, 64]) and ring stages (K blocks of 128 / 256
# and 3-8 stages: within 0.5 us at TP1, T=6 and 48).
K_BLOCK = 64
NUM_STAGES = 6
ROWS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,12,24,48").split(",") if t.strip()
)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm54_dense_tp4(
    xg,  # [T, 6, 1024] bf16: the MLP input (post_attention_layernorm) in gate | up's K chunks (a view)
    w13,  # [2, 24, 128, 6, 1024] bf16: this rank's gate | up rows as (half, 128-row block, row, K chunk, k) (a view)
    w2,  # [6144, 3, 1024] bf16: this rank's down [hidden, 3072] in K chunks (a view)
    residual,  # [T, 6144] bf16
    norm_w,  # [6144] bf16: the next layer's input_layernorm
    # scratch
    up_parts,  # [6, T, 6144] fp32: gate | up K-chunk partials
    act,  # [T, 3, 1024] bf16: the activation in down's K chunks
    down_parts,  # [3, T, 6144] fp32: down K-chunk partials
    symmetric_partial,  # [T, 6144] bf16 symmetric memory: this rank's MLP output
    norm_partial,  # [T, 48] fp32
    norm_input,  # [T, 6144] fp32
    output,  # [T, 6144] bf16 out: the next layer's normed input
    residual_out,  # [T, 6144] bf16 out: the residual stream after the MLP
    group_name: hl.ProcessGroupName,
) -> None:
    tokens, up_chunks, chunk_k = xg.shape
    blocks = w13.size(1)
    intermediate = blocks * 128
    hidden, down_chunks, down_k = w2.shape
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    eps = 1e-5
    assert down_chunks * down_k == intermediate and act.size(1) == down_chunks
    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )

    hl.pdl_wait()
    # The code toward L2 first: the previous launch's weight stream evicted it.
    hl.prefetch_code()

    # 1. gate | up per (K chunk, half, 128 intermediates): FP32 partials. The K chunk
    # fastest, then gate before up: an intermediate block's tasks are adjacent, so
    # the activation (and down's first K chunk) can start after the first wave.
    for gu_c, gu_h, gu_j, gu_t in hl.tile(
        [up_chunks, 2, blocks, tokens], block_size=[1, 1, 1, None]
    ):
        gu_acc = hl.zeros([128, gu_t], dtype=torch.float32)
        for gu_k in hl.tile(chunk_k, block_size=None):
            gu_acc = hl.dot(
                w13[gu_h.begin, gu_j.begin, :, gu_c.begin, gu_k],
                xg[gu_t, gu_c.begin, gu_k].T,
                acc=gu_acc,
            )
        up_parts[
            gu_c.begin,
            gu_t,
            gu_h.begin * intermediate + gu_j.begin * 128 + hl.arange(128),
        ] = gu_acc.T

    # 2. activation per (rows, 128 intermediates): gate / up chunk sums in order (BF16:
    # the GEMM's output), bf16(silu(gate) * up) (SGLang's SiluAndMul).
    for a_t, a_j in hl.tile([tokens, intermediate], block_size=[16, 128]):
        a_gate = up_parts[0, a_t, a_j]
        a_up = up_parts[0, a_t, a_j.index + intermediate]
        for a_c in hl.static_range(1, up_chunks):
            a_gate = a_gate + up_parts[a_c, a_t, a_j]
            a_up = a_up + up_parts[a_c, a_t, a_j.index + intermediate]
        a_g = a_gate.to(torch.bfloat16).to(torch.float32)
        a_u = a_up.to(torch.bfloat16).to(torch.float32)
        act[a_t, a_j.begin // down_k, a_j.index % down_k] = (
            a_g * torch.sigmoid(a_g) * a_u
        ).to(torch.bfloat16)

    # 3. down per (128-row tile, K chunk): FP32 partials (K chunk-major: the first
    # chunk's tasks first).
    for dn_n, dn_c, dn_t in hl.tile(
        [hidden, down_chunks, tokens], block_size=[128, 1, None]
    ):
        dn_acc = hl.zeros([dn_n, dn_t], dtype=torch.float32)
        for dn_k in hl.tile(down_k, block_size=None):
            dn_acc = hl.dot(
                w2[dn_n, dn_c.begin, dn_k], act[dn_t, dn_c.begin, dn_k].T, acc=dn_acc
            )
        down_parts[dn_c.begin, dn_t, dn_n] = dn_acc.T

    # 4. publish per (rows, 512 columns): the chunk sums in order, BF16 (the GEMM's
    # output) -> this rank's partial.
    for pb_t, pb_n in hl.tile([tokens, hidden], block_size=[16, 128]):
        pb_x = down_parts[0, pb_t, pb_n]
        for pb_c in hl.static_range(1, down_chunks):
            pb_x = pb_x + down_parts[pb_c, pb_t, pb_n]
        symmetric_partial[pb_t, pb_n] = pb_x.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 5. all-reduce + residual per (rows, 128 columns): rank order (FP32), BF16,
    # + residual, BF16.
    for ar_t, ar_n in hl.tile([tokens, hidden], block_size=[16, 128]):
        ar_sum = hl.zeros([ar_t, ar_n], dtype=torch.float32)
        for ar_r in hl.static_range(len(remote_partials)):
            ar_sum = ar_sum + remote_partials[ar_r][ar_t, ar_n].to(torch.float32)
        ar_x = (
            ar_sum.to(torch.bfloat16).to(torch.float32)
            + residual[ar_t, ar_n].to(torch.float32)
        ).to(torch.bfloat16)
        residual_out[ar_t, ar_n] = ar_x
        ar_f = ar_x.to(torch.float32)
        norm_input[ar_t, ar_n] = ar_f
        norm_partial[ar_t, ar_n.id] = torch.sum(ar_f * ar_f, dim=1)
    # 6. the next layer's input RMSNorm per (rows, 512 columns): bf16((x * r) * w).
    for nm_t, nm_n in hl.tile([tokens, hidden], block_size=[16, 256]):
        nm_scale = torch.rsqrt(torch.sum(norm_partial[nm_t, :], dim=1) / hidden + eps)
        output[nm_t, nm_n] = (
            norm_input[nm_t, nm_n]
            * nm_scale[:, None]
            * norm_w[nm_n].to(torch.float32)[None, :]
        ).to(torch.bfloat16)


# The weight streams ride the TMA ring with their activation operands; every other
# memory op is a pointer access.
RING_LOADS = ("w13", "xg", "w2", "act")


def token_block(tokens: int) -> int:
    """The token tiles' rows: the window padded to 16 / 32 / 64 (BF16 MMA N >= 16;
    one tile up to 64 rows, so each weight streams once a launch)."""
    assert 1 <= tokens <= 64, tokens
    return max(16, 1 << (tokens - 1).bit_length())


def mk_config(bound) -> helion.Config:
    """The dot operands of ``RING_LOADS`` through the TMA ring, every other access by
    pointer; one persistent CTA per SM; the ring roots' loops warp-specialized; the
    all-reduce in band (Lamport); the token tiles ``token_block`` rows."""
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    block = token_block(bound.fake_args[0].size(0))
    return helion.Config(
        # [gate | up's token tile, its K block, down's token tile, its K block]
        block_sizes=[block, K_BLOCK, block, K_BLOCK],
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=NUM_STAGES,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch buffers on ``device`` for ``tokens`` rows (one set a row
    count, reused by every call: the calls of a stream are ordered)."""
    f32, bf16 = torch.float32, torch.bfloat16

    def z(*shape: int, dtype=f32):
        return torch.zeros(*shape, device=device, dtype=dtype)

    return {
        "up_parts": z(UP_CHUNKS, tokens, 2 * INTERMEDIATE),
        "act": z(tokens, DOWN_CHUNKS, INTERMEDIATE // DOWN_CHUNKS, dtype=bf16),
        "down_parts": z(DOWN_CHUNKS, tokens, HIDDEN),
        "norm_partial": z(tokens, HIDDEN // 128),
        "norm_input": z(tokens, HIDDEN),
    }


def symmetric_partial_spec(tokens: int) -> tuple[tuple[int, ...], torch.dtype]:
    """The (shape, dtype) of the symmetric buffer of this rank's MLP output."""
    return (tokens, HIDDEN), torch.bfloat16


def kernel_args(
    x,
    gate_up,
    down,
    residual,
    norm_w,
    symmetric_partial,
    output,
    residual_out,
    group_name,
):
    """The kernel's arguments: x [T, 6144] BF16 (post_attention_layernorm's output),
    this rank's gate_up_proj weight [6144, 6144] BF16 (gate rows, then up rows: SGLang's
    MergedColumnParallelLinear shard) and down_proj weight [6144, 3072] BF16, the
    residual [T, 6144] BF16 and the next layer's input_layernorm weight; writes
    ``output`` (the normed next input) and ``residual_out`` ([T, 6144] BF16 each)."""
    tokens = x.shape[0]
    assert x.is_contiguous() and tuple(x.shape) == (tokens, HIDDEN)
    assert (
        tuple(gate_up.shape) == (2 * INTERMEDIATE, HIDDEN) and gate_up.is_contiguous()
    )
    assert tuple(down.shape) == (HIDDEN, INTERMEDIATE) and down.is_contiguous()
    sc = scratch(x.device, tokens)
    return (
        x.view(tokens, UP_CHUNKS, -1),
        gate_up.view(2, INTERMEDIATE // 128, 128, UP_CHUNKS, -1),
        down.view(HIDDEN, DOWN_CHUNKS, -1),
        residual,
        norm_w,
        sc["up_parts"],
        sc["act"],
        sc["down_parts"],
        symmetric_partial,
        sc["norm_partial"],
        sc["norm_input"],
        output,
        residual_out,
        group_name,
    )


def compile_kernel(args: tuple):
    """``glm54_dense_tp4`` compiled for ``args`` with ``mk_config`` (once a binding)."""
    return compiled(glm54_dense_tp4, mk_config, args)


def launch(
    x,
    gate_up,
    down,
    residual,
    norm_w,
    symmetric_partial,
    output,
    residual_out,
    group_name,
):
    """The dense MLP sublayer on x: (``output``, ``residual_out``)."""
    args = kernel_args(
        x,
        gate_up,
        down,
        residual,
        norm_w,
        symmetric_partial,
        output,
        residual_out,
        group_name,
    )
    compile_kernel(args)(*args)
    return output, residual_out


# ---------------------------- check and timing (torch.distributed.run, 4 ranks)


def weights(seed: int = 0, device="cuda") -> dict:
    """One rank's dense MLP weights (synthetic, checkpoint-like scales)."""
    g = torch.Generator(device=device).manual_seed(seed)
    return {
        "gate_up": (
            0.02 * torch.randn(2 * INTERMEDIATE, HIDDEN, generator=g, device=device)
        ).bfloat16(),
        "down": (
            0.02 * torch.randn(HIDDEN, INTERMEDIATE, generator=g, device=device)
        ).bfloat16(),
    }


def reference(x, w: dict) -> torch.Tensor:
    """This rank's MLP output (BF16 [T, 6144]) at SGLang's rounding points: gate | up
    in BF16, SiLU(gate) * up in FP32 -> BF16, down in BF16."""
    gu = (x.float() @ w["gate_up"].float().T).bfloat16().float()
    gate, up = gu[:, :INTERMEDIATE], gu[:, INTERMEDIATE:]
    act = (gate * torch.sigmoid(gate) * up).bfloat16().float()
    return (act @ w["down"].float().T).bfloat16()


def _ar_norm(partial, residual, norm_w):
    """The all-reduce in rank order (FP32), BF16, + residual, BF16, and its RMSNorm."""
    peers = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, partial)
    total = torch.zeros_like(partial, dtype=torch.float32)
    for p in peers:
        total += p.float()
    pre = (total.bfloat16().float() + residual.float()).bfloat16()
    pf = pre.float()
    out = (
        pf * torch.rsqrt(pf.square().mean(-1, keepdim=True) + NORM_EPS) * norm_w.float()
    )
    return out.bfloat16(), pre


def _case(seed, rows, device, x_scale=1.0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (x_scale * torch.randn(rows, HIDDEN, generator=g, device=device)).bfloat16()
    residual = (0.5 * torch.randn(rows, HIDDEN, generator=g, device=device)).bfloat16()
    norm_w = (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16()
    return x, residual, norm_w


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Per window of ``ROWS`` rows, rank-dependent weights, back-to-back launches with
    changing inputs (random rows, rows 8x larger): this rank's partial and both
    outputs against ``reference`` + the all-reduce / RMSNorm; then the last again with
    NaN scratch (the same bits) and every rank's outputs the same bits."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    w = weights(seed=rank, device=device)
    gn = group.group_name
    ok = True
    for rows_n in ROWS:
        partial = symmetric_buffer(*symmetric_partial_spec(rows_n), gn, device)
        cases = [_case(100 + s, rows_n, device) for s in range(2)] + [
            _case(104, rows_n, device, 8.0)
        ]
        outs = []
        dist.barrier()
        for x, residual, norm_w in cases:
            out = torch.empty(rows_n, HIDDEN, device=device, dtype=torch.bfloat16)
            res = torch.empty_like(out)
            launch(x, w["gate_up"], w["down"], residual, norm_w, partial, out, res, gn)
            outs.append((out, res, partial.clone()))
        torch.cuda.synchronize()
        rows = []
        for i, ((x, residual, norm_w), (out, res, part)) in enumerate(
            zip(cases, outs, strict=True)
        ):
            ref = reference(x, w)
            ok &= report(rows, f"case {i} partial", part, ref, 1e-2)
            ref_out, ref_res = _ar_norm(ref, residual, norm_w)
            ok &= report(rows, f"case {i} residual", res, ref_res, 1e-2)
            ok &= report(rows, f"case {i} output", out, ref_out, 1e-2)
        x, residual, norm_w = cases[-1]
        first_out, first_res = outs[-1][0].clone(), outs[-1][1].clone()
        out, res = torch.empty_like(first_out), torch.empty_like(first_res)
        poison([out, res, *scratch(device, rows_n).values()])
        dist.barrier()
        launch(x, w["gate_up"], w["down"], residual, norm_w, partial, out, res, gn)
        torch.cuda.synchronize()
        repeat = same(out, first_out) and same(res, first_res)
        rows.append(
            f"  {'NaN scratch repeat':<22} {'bitwise' if repeat else 'DIFFERS  <-- FAIL'}"
        )
        peers = [torch.empty_like(out) for _ in range(group.size())]
        dist.all_gather(peers, out, group=group)
        agree = all(torch.equal(p, out) for p in peers)
        rows.append(
            f"  {'ranks agree':<22} {'bitwise' if agree else 'DIFFER  <-- FAIL'}"
        )
        ok &= repeat and agree
        if verbose or not ok:
            say(f"rank{rank} rows={rows_n}\n" + "\n".join(rows))
    verdict(ok, group, "glm5_4_dense_tp4")


def _stock_step(x, w, residual, norm_w, group):
    """The stock chain (torch ops standing in for SGLang's kernels): gate_up GEMM,
    SiLU * up, down GEMM, all-reduce, residual add and RMSNorm."""

    def call():
        gu = torch.mm(x, w["gate_up"].T)
        gate, up = gu[:, :INTERMEDIATE], gu[:, INTERMEDIATE:]
        y = torch.mm(
            (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16(),
            w["down"].T,
        )
        dist.all_reduce(y, group=group)
        pre = y + residual
        pf = pre.float()
        return (
            pf
            * torch.rsqrt(pf.square().mean(-1, keepdim=True) + NORM_EPS)
            * norm_w.float()
        ).bfloat16()

    return call


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per window: ``LAYERS`` distinct weight copies (default 4,
    113 MB a rank each) back to back, ``REPS`` times (default 8) in one CUDA graph,
    against the stock chain."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    reps = int(os.environ.get("REPS", "8"))
    ws = [weights(seed=1000 * i + rank, device=device) for i in range(layers)]
    megabytes = 3 * HIDDEN * INTERMEDIATE * 2 / 1e6
    results = {}
    for rows_n in ROWS:
        partial = symmetric_buffer(
            *symmetric_partial_spec(rows_n), group.group_name, device
        )
        x, residual, norm_w = _case(7, rows_n, device)
        out = torch.empty(rows_n, HIDDEN, device=device, dtype=torch.bfloat16)
        res = torch.empty_like(out)
        args = [
            kernel_args(
                x,
                w["gate_up"],
                w["down"],
                residual,
                norm_w,
                partial,
                out,
                res,
                group.group_name,
            )
            for w in ws
        ]

        def step(args=args) -> None:
            for a in args:
                compile_kernel(a)(*a)

        median, minimum = graph_time(step, layers, reps)
        stocks = [_stock_step(x, w, residual, norm_w, group) for w in ws]

        def stock_step(stocks=stocks) -> None:
            for s in stocks:
                s()

        stock_median, _ = graph_time(stock_step, layers, reps)
        if verbose and rank == 0:
            say(
                f"rows={rows_n}: helion us/launch med {median:.2f} min {minimum:.2f} "
                f"(~{megabytes:.0f} MB -> {megabytes / median:.2f} TB/s) | stock chain med {stock_median:.2f}"
            )
        results[rows_n] = {"latency_us": median, "stock_us": stock_median}
    return results


@torch.inference_mode()
def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    return run_main(
        "glm5_4_dense_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
