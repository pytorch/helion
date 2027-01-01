# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) MTP draft MoE at TP4 for 1-8 requests' rows (a draft decode step's
B rows; the draft extend's B ``select_index`` rows), with the all-reduce, the residual
add and the draft's final norm (shared_head.norm) in one persistent Gluon megakernel:
GLM-5.3 Flash's ``glmf_mtp_moe_tp4`` (one row) / ``glmf_mtp_moe_rows_tp4`` (several
rows, distinct-expert slots) at GLM-5.4's draft shapes. Replaces SGLang's router GEMM,
FlashInfer's trtllm_bf16_moe (routing, FC1, SwiGLU, FC2, finalize), the BF16 shared
expert (gate_up GEMM, silu_and_mul, down GEMM), the shared add, the all-reduce and the
fused add + RMSNorm.

GLM-5.4's NextN layer is BF16 (the checkpoint's draft is unquantized): router BF16
[256, 6144] (FP32 logits), sigmoid + FP32 correction bias, top 8 (one group), the picks'
scores renormalized times 2.5; 256 routed experts at 512 intermediates a rank in
FlashInfer's TRT-LLM BF16 block layout read in place (W13 [256, 96 K blocks, 1024, 64],
W2 [256, 8, 6144, 64]); one BF16 shared expert (gate_up [1024, 6144], down [6144, 512]).
No SwiGLU limit (``swiglu_clamp=False``: the config has none; SGLang passes no
gemm1_clamp_limit). The combine works on twelfths of the hidden (512 columns, the
kernels' ``w2_parts`` from the scratch's shape).

Every split sum is in a fixed order and the all-reduce in rank order (no atomics):
deterministic run to run. ``correctness_check()`` compares every rank with the torch
reference (``reference``: SGLang's rounding points) at each window of ``ROWS``;
``main()`` runs it, then times the kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_draft_moe_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import same
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import _setup as flash
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import mtp_moe_tp4 as mtp
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

HIDDEN = 6144
SHAPE = glm53.MoeShape(hidden=HIDDEN, intermediate=512, num_experts=256)
TOP_K = 8
ROUTE_LANES = 512
ROUTER_CHUNKS = 16  # K chunks of 384
W13_CHUNKS = 8  # K chunks of 768 (12 blocks of 64)
W2_PARTS = HIDDEN // 512  # the combine's 512-column parts
SPLIT = mtp.SPLIT
NORM_EPS = 1e-5
ROWS = tuple(int(t) for t in os.environ.get("ROWS", "1,2,4,8").split(",") if t.strip())


@functools.cache
def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch buffers on ``device`` for ``tokens`` rows (one set a row
    count, reused by every call)."""
    f32, bf16 = torch.float32, torch.bfloat16
    n = SHAPE.intermediate
    halves = (("a", SPLIT), ("b", TOP_K - SPLIT))

    def z(*shape: int, dtype=f32):
        return torch.zeros(*shape, device=device, dtype=dtype)

    if tokens > 1:
        slots = TOP_K * tokens
        return {
            "router_partials": z(tokens, ROUTER_CHUNKS, ROUTE_LANES),
            "topk_ids": z(tokens, TOP_K, dtype=torch.int32),
            "topk_weights": z(tokens, TOP_K),
            "token_experts": z(tokens, ROUTE_LANES // 32, dtype=torch.int32),
            "s_parts": z(W13_CHUNKS, tokens, 2 * n),
            "w13_parts": z(slots, 2 * n // 128, tokens, W13_CHUNKS, 128),
            "shared_act": z(tokens, n, dtype=bf16),
            "routed_act": z(slots, tokens, n, dtype=bf16),
            "shared_output": z(tokens, HIDDEN, dtype=bf16),
            "routed_output": z(W2_PARTS, TOP_K, tokens, HIDDEN // W2_PARTS, dtype=bf16),
            "norm_partial": z(tokens, HIDDEN // 128),
            "norm_input": z(tokens, HIDDEN),
        }
    return {
        "router_partials": z(tokens, ROUTER_CHUNKS, ROUTE_LANES),
        "topk_ids": z(tokens, TOP_K, dtype=torch.int32),
        "topk_weights": z(tokens, TOP_K),
        "s_parts": z(W13_CHUNKS, tokens, 2 * n),
        **{
            f"w13_parts_{h}": z(k, 2 * n // 128, tokens, W13_CHUNKS, 128)
            for h, k in halves
        },
        "shared_act": z(tokens, n, dtype=bf16),
        **{f"routed_act_{h}": z(k, tokens, n, dtype=bf16) for h, k in halves},
        "shared_output": z(tokens, HIDDEN, dtype=bf16),
        "norm_partial": z(tokens, HIDDEN // 128),
        "norm_input": z(tokens, HIDDEN),
        **{
            f"routed_output_{h}": z(W2_PARTS, k, tokens, HIDDEN // W2_PARTS, dtype=bf16)
            for h, k in halves
        },
    }


def symmetric_partial_spec(tokens: int) -> tuple[tuple[int, ...], torch.dtype]:
    """The (shape, dtype) of the symmetric buffer of this rank's MoE partial."""
    return (tokens, HIDDEN), torch.bfloat16


def kernel_args(
    x, w: dict, residual, norm_w, symmetric_partial, output, group_name
) -> tuple:
    """The kernel's arguments: x [T, 6144] BF16 (the MoE input: post_attention_layernorm's
    output), ``w`` (router [256, 6144] BF16, bias [256] FP32, w13 [256, 96, 1024, 64] and
    w2 [256, 8, 6144, 64] in the TRT-LLM BF16 block layout, sw13 [1024, 6144] = gate | up,
    sw2 [6144, 512]), residual [T, 6144] BF16, shared_head.norm's weight; writes
    ``output`` [T, 6144] BF16 (the draft hidden state)."""
    tokens = x.shape[0]
    assert x.is_contiguous() and x.shape[1] == HIDDEN
    sc = scratch(x.device, tokens)
    e = w["w13"].shape[0]
    kb = w["w13"].shape[1]
    operands = (
        x.view(tokens, ROUTER_CHUNKS, -1),
        x.view(tokens, W13_CHUNKS, -1),
        x.view(tokens, W13_CHUNKS, kb // W13_CHUNKS, 64),
        w["router"].view(e, ROUTER_CHUNKS, -1),
        w["bias"],
        w["w13"].view(e, W13_CHUNKS, kb // W13_CHUNKS, w["w13"].shape[2], 64),
        w["w2"].view(e, w["w2"].shape[1], w["w2"].shape[2] // 128, 128, 64),
        w["sw13"].view(w["sw13"].shape[0], W13_CHUNKS, -1),
        w["sw2"],
        residual,
        norm_w,
    )
    if tokens > 1:
        scr = tuple(sc[k] for k in mtp.ROWS_SCRATCH_ORDER)
    else:
        scr = tuple(
            sc[k]
            for k in (
                "router_partials",
                "topk_ids",
                "topk_weights",
                "s_parts",
                "w13_parts_a",
                "w13_parts_b",
                "shared_act",
                "routed_act_a",
                "routed_act_b",
                "shared_output",
                "routed_output_a",
                "routed_output_b",
            )
        )
    return (
        *operands,
        *scr,
        symmetric_partial,
        sc["norm_partial"],
        sc["norm_input"],
        output,
        group_name,
        False,  # swiglu_clamp: GLM-5.4 has no SwiGLU limit
    )


def compile_kernel(args: tuple):
    """The kernel of ``args``' rows (``mtp.kernel_for``: one row or several) compiled
    for ``args`` with ``mtp.mk_config`` (once per binding)."""
    return compiled(mtp.kernel_for(args[0].size(0)), mtp.mk_config, args)


def weights(seed: int = 0, device="cuda") -> dict:
    """One rank's draft MoE weights at GLM-5.4's shapes (synthetic, checkpoint-like
    scales; ``flash.mtp_moe_weights`` at ``SHAPE``)."""
    return flash.mtp_moe_weights(seed=seed, device=device, shape=SHAPE)


def reference(x, w: dict):
    """This rank's draft MoE partial (BF16 [T, H]) and the top-k ids at SGLang's rounding
    points: FP32 router logits, the picks; per pick SiLU(gate) * up in FP32 (no limit),
    BF16, the W2 row in BF16, weighted by the BF16 weights in pick order (FP32), BF16;
    the shared expert's gate | up in BF16, its activation in BF16, its down in BF16;
    routed + shared in BF16."""
    _, ids, wts = glm53.route_reference(x, w, SHAPE)
    c = w["canon"]
    out = torch.zeros(x.shape[0], HIDDEN, device=x.device)
    for t in range(x.shape[0]):
        for k in range(TOP_K):
            e = int(ids[t, k])
            gate = x[t].float() @ c["gate"][e].float().T
            up = x[t].float() @ c["up"][e].float().T
            act = (gate * torch.sigmoid(gate) * up).bfloat16().float()
            y = (act @ c["down"][e].float().T).bfloat16().float()
            out[t] += y * wts[t, k].bfloat16().float()
    n = SHAPE.shared_intermediate
    gate_up = (x.float() @ w["sw13"].float().T).bfloat16().float()
    gate, up = gate_up[:, :n], gate_up[:, n:]
    act = (gate * torch.sigmoid(gate) * up).bfloat16().float()
    shared = (act @ w["sw2"].float().T).bfloat16().float()
    return (out.bfloat16().float() + shared).bfloat16(), ids


def _case(w, seed, partial, group_name, rows, x_scale=1.0, distinct=0):
    device = w["bias"].device
    g = torch.Generator(device=device).manual_seed(seed)
    x = (x_scale * torch.randn(rows, HIDDEN, generator=g, device=device)).bfloat16()
    residual = (0.02 * torch.randn(rows, HIDDEN, generator=g, device=device)).bfloat16()
    norm_w = (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16()
    out = torch.empty(rows, HIDDEN, device=device, dtype=torch.bfloat16)
    if distinct:
        w = dict(w, router=glm53.window_router(x, distinct, SHAPE, seed=seed))
    return (
        x,
        residual,
        norm_w,
        out,
        w,
        kernel_args(x, w, residual, norm_w, partial, out, group_name),
    )


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Per window of ``ROWS`` rows, rank-dependent weights, back-to-back launches with
    changing inputs: random rows, rows routed to few experts in all (several rows: 8,
    and 3 new a row), rows 8x larger; each against ``reference`` (top-8 ids as sets,
    this rank's partial, the output: all-reduce in rank order + residual + RMSNorm);
    then the last again with NaN scratch (the same bits) and, several rows, row 0 alone
    (the one-row kernel: the same bits)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    w = weights(seed=rank, device=device)
    gn = group.group_name
    ok = True
    for rows_n in ROWS:
        partial = symmetric_buffer(*symmetric_partial_spec(rows_n), gn, device)
        cases = [_case(w, 100 + seed, partial, gn, rows_n) for seed in range(2)]
        if rows_n > 1:
            for seed, distinct in ((102, 8), (103, min(8 * rows_n, 8 + 3 * rows_n))):
                cases.append(_case(w, seed, partial, gn, rows_n, distinct=distinct))
        cases.append(_case(w, 104, partial, gn, rows_n, x_scale=8.0))
        torch.cuda.synchronize()
        dist.barrier()
        ids, partials = [], []
        for case in cases:
            compile_kernel(case[-1])(*case[-1])
            ids.append(scratch(device, rows_n)["topk_ids"].clone())
            partials.append(partial.clone())
        torch.cuda.synchronize()
        rows = []
        for i, (x, residual, norm_w, out, wi, _) in enumerate(cases):
            ref, ref_ids = reference(x, wi)
            same_ids = torch.equal(
                ids[i].long().sort(-1).values, ref_ids.sort(-1).values
            )
            distinct = len(set(ref_ids.flatten().tolist()))
            rows.append(
                f"  case {i} ({distinct} experts) top-k ids {'equal' if same_ids else 'DIFFER  <-- FAIL'}"
            )
            ok &= same_ids
            ok &= report(rows, f"case {i} partial", partials[i], ref, 1e-2)
            normed, _ = all_reduce_norm(ref, residual, norm_w, NORM_EPS)
            ok &= report(rows, f"case {i} output", out, normed, 1e-2)
        x, residual, norm_w, out, wi, args = cases[-1]
        first = out.clone()
        flash.poison([out, *scratch(device, rows_n).values()])
        dist.barrier()
        compile_kernel(args)(*args)
        torch.cuda.synchronize()
        repeat = same(out, first)
        rows.append(
            f"  {'NaN scratch repeat':<22} {'bitwise' if repeat else 'DIFFERS  <-- FAIL'}"
        )
        ok &= repeat
        if rows_n > 1:
            partial0 = symmetric_buffer(*symmetric_partial_spec(1), gn, device)
            out0 = torch.empty(1, HIDDEN, device=device, dtype=torch.bfloat16)
            args0 = kernel_args(x[:1], wi, residual[:1], norm_w, partial0, out0, gn)
            compile_kernel(args0)(*args0)
            torch.cuda.synchronize()
            alone = same(out0, out[:1]) and same(partial0, partial[:1])
            rows.append(
                f"  {'row 0 alone':<22} {'bitwise' if alone else 'DIFFERS  <-- FAIL'}"
            )
            ok &= alone
        if verbose or not ok:
            say(f"rank{rank} rows={rows_n}\n" + "\n".join(rows))
    verdict(ok, group, "glm5_4_draft_moe_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per window: ``LAYERS`` distinct weight copies (default 2,
    4.9 GB each) back to back, ``REPS`` times (default 8) in one CUDA graph; rows routed
    to ``GLM54_D`` distinct experts (default 8 a row: all distinct)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "2"))
    reps = int(os.environ.get("REPS", "8"))
    ws = []
    for i in range(layers):
        w = weights(seed=1000 * i + rank, device=device)
        del w["canon"]
        ws.append(w)
    torch.cuda.empty_cache()
    results = {}
    for rows_n in ROWS:
        partial = symmetric_buffer(
            *symmetric_partial_spec(rows_n), group.group_name, device
        )
        counts = os.environ.get("GLM54_D", str(8 * rows_n)).split(",")
        for d in sorted(
            {min(8 * rows_n, max(8, int(c))) for c in counts}, reverse=True
        ):
            args = [
                _case(
                    w,
                    i,
                    partial,
                    group.group_name,
                    rows_n,
                    distinct=d if rows_n > 1 else 0,
                )[-1]
                for i, w in enumerate(ws)
            ]

            def step(args=args) -> None:
                for a in args:
                    compile_kernel(a)(*a)

            median, minimum = graph_time(step, layers, reps)
            if verbose:
                say(
                    f"rank{rank} rows={rows_n} D={d} us/launch med {median:.2f} min {minimum:.2f}"
                )
            results[(rows_n, d)] = {"latency_us": median, "min_latency_us": minimum}
    return results


@torch.inference_mode()
def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    return run_main(
        "glm5_4_draft_moe_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
