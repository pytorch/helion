# ruff: noqa: ANN001
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) attention output side for a TP4 speculative-verify step:
``glm5_3_attn_out_tp4`` (the sparse MLA over the indexer's top-k, W_UV, o_proj,
the all-reduce, the residual, the post-attention norm and the next MoE's router
fold, routing and NVFP4 input), with the dual bank of a later loop cycle's layer
(``window``): the top-k picks in the paired cycle-0 layer's MLA cache and the
window slots in the layer's own cache (SGLang's hybrid SWA pool) in one softmax.
The window's splits are partials of their own after a row's chunks; W_UV's merge
weighs every partial by its log2-sum-exp2.

The prelude's, cycle 0's and the coda's layers run the single bank (GLM-5.3's
image). ``correctness_check()`` compares every rank with the torch reference
(``_setup.dual_out_reference``) for 1-8 requests' windows at a context below the
window (front slots -1), a short one, an 8K one and a 256K one (the long-context
target), with three-part queries up to 16 rows (and three-part P: value rows
within 5e-3); ``main()`` runs it, then times the kernel with cold
weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_attn_out_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import cold_l2_us
from pretuned_kernels.megakernels._qwen3_5_tp4 import all_reduce_norm
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import SCALE_LOG2
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import _check_picks
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import _check_quant
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import compile_kernel
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import no_window
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_out_tp4 import router_args
from pretuned_kernels.megakernels.glm5_4_tp4 import _setup
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

# The served verify windows (EAGLE 5/1/6: 1, 2, 4 and 8 requests' 6 rows; 18 for
# 3 requests, the first past the fused stock paths) and the contexts the check
# covers: below the window (its front slots -1), short, 8K and 256K. ``ROWS`` /
# ``CONTEXTS`` (comma-separated) override them.
TOKENS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,12,18,24,48").split(",") if t.strip()
)
CONTEXTS = tuple(
    int(c)
    for c in os.environ.get("CONTEXTS", "60,300,8192,262144").split(",")
    if c.strip()
)


# From this context on, the check's cache is as large as the served pool (2.76M
# slots: SGLang's full_layer_tokens at 0.88 of a GB300) with the picks at its
# end, so the slots' byte offsets near 2^31 (int32 headroom).
POOL_CONTEXT = 262144
POOL_SLOTS = 2_759_296


def served_pool(c: dict) -> dict:
    """``make_cache``'s cache moved to the end of a served-size pool."""
    shift = POOL_SLOTS - c["kv_cache"].size(0)
    cache = torch.zeros(
        (POOL_SLOTS, c["kv_cache"].size(1)),
        dtype=c["kv_cache"].dtype,
        device=c["kv_cache"].device,
    )
    cache[shift:] = c["kv_cache"]
    topk = torch.where(c["topk"] >= 0, c["topk"] + shift, -1).to(torch.int32)
    return dict(c, kv_cache=cache, topk=topk)


# Up to 16 rows the queries are their BF16 values' three E4M3 parts
# (``glm5_4_attn_front_tp4``'s ``q_split``): the kernel's three-part QK and P,
# stock's precision there.
SPLIT_ROWS = 16


def query_parts(q: torch.Tensor) -> torch.Tensor:
    """BF16 queries [T, heads, 576] as ``_sparse_mla.e4m3_parts`` writes them:
    [3, T, heads, 576] E4M3."""
    x = q.float()
    p0 = x.to(torch.float8_e4m3fn)
    r = (x - p0.float()) * 16
    p1 = r.to(torch.float8_e4m3fn)
    p2 = ((r - p1.float()) * 16).to(torch.float8_e4m3fn)
    return torch.stack((p0, p1, p2))


def served_queries(c: dict, tokens: int, seed: int) -> dict:
    """``make_cache``'s cache with the queries the served window gets (``q``) and
    their values (``q_ref``): up to ``SPLIT_ROWS`` rows fresh BF16 values in three
    E4M3 parts (E4M3 values would leave the low parts zero), else its E4M3 ones."""
    if tokens > SPLIT_ROWS:
        return dict(c, q_ref=c["q"])
    g = torch.Generator(device=c["q"].device)
    g.manual_seed(seed)
    q = (torch.randn(c["q"].shape, generator=g, device=c["q"].device) * 2).to(
        torch.bfloat16
    )
    return dict(c, q=query_parts(q), q_ref=q)


def _router(shape, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(5)
    return (torch.randn(256, shape.hidden, generator=g, device=device) * 0.02).to(
        torch.bfloat16
    )


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against ``_setup.dual_out_reference`` per window and context
    (up to 16 rows the single bank too, the window empty): the value rows, the
    residual and normed outputs within 2e-2 relative RMS (GLM-5.3's bounds: P in
    E4M3; the value rows within 5e-3 with the three-part queries up to 16
    rows), the folded router logits within 1e-2, the picks equal to a stable
    sort of the kernel's own logits, the NVFP4 input exact, a second launch
    bitwise equal. As served, the launches warm the next MoE's shared expert
    (``warm_shared``; GLM-5.3's check runs without it)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = glm53.AttnShape()
    w = glm53.out_weights(shape, seed=100 + rank, device=device)
    router = _router(shape, device)
    moe = glm53.MOE_SHAPE
    shared = (
        torch.randn(2 * moe.shared_intermediate, moe.hidden, device=device).to(
            torch.bfloat16
        ),
        torch.randn(moe.hidden, moe.shared_intermediate, device=device).to(
            torch.bfloat16
        ),
    )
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
        for context in CONTEXTS:
            c = glm53.make_cache(tokens, context, shape, seed=11 + rank, device=device)
            c = served_queries(c, tokens, seed=21 + rank)
            if context >= POOL_CONTEXT:
                c = served_pool(c)
            win = _setup.make_window(tokens, context, shape, device=device)
            # int32 headroom: the largest slot's byte offset in each cache
            for name, cache in (("kv", c["kv_cache"]), ("window", win["window_cache"])):
                assert cache.size(0) * cache.stride(0) < 2**31, name
            # the dual bank; up to 16 rows the single bank too (its split
            # queries take GLM-5.4's path of their own: the one-split tasks)
            banks = ("dual", "single") if tokens <= SPLIT_ROWS else ("dual",)
            for bank in banks:
                wc, ws = (
                    (win["window_cache"], win["window_slots"])
                    if bank == "dual"
                    else no_window(tokens, device)
                )
                args = (
                    c["q"],
                    c["kv_cache"],
                    c["topk"],
                    wc,
                    ws,
                    w["w_uv"],
                    w["o_proj"],
                    SCALE_LOG2,
                )
                rows = []
                for i, partial_buf in enumerate(partials[:2]):
                    launch = (
                        *args,
                        residual,
                        norm_weight,
                        partial_buf,
                        *fold,
                        group.group_name,
                        True,
                        *shared,
                    )
                    got = compile_kernel(launch)(*launch)
                    torch.cuda.synchronize()
                    if i == 0:
                        out = [t.clone() for t in got]
                        _, v, partial = _setup.dual_out_reference(
                            c["q_ref"],
                            c["kv_cache"],
                            c["topk"],
                            wc,
                            ws,
                            w,
                            shape,
                        )
                        ok &= report(
                            rows,
                            "value rows",
                            out[2],
                            v,
                            5e-3 if tokens <= SPLIT_ROWS else 2e-2,
                        )
                        output, residual_output = all_reduce_norm(
                            partial, residual, norm_weight, glm53.NORM_EPS
                        )
                        ok &= report(
                            rows, "residual_out", out[1], residual_output, 2e-2
                        )
                        ok &= report(rows, "output", out[0], output, 2e-2)
                        logits = output.float() @ router.float().T
                        ok &= report(rows, "router logits", out[3], logits, 1e-2)
                        ok &= _check_picks(rows, out[3], fold, tokens)
                        ok &= _check_quant(rows, out[0], fold)
                    else:
                        same = torch.equal(got[0], out[0])
                        rows.append(
                            f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
                        )
                        ok &= same
                if verbose or not ok:
                    say(
                        f"rank{rank} T={tokens} context {context} ({bank} bank)\n"
                        + "\n".join(rows)
                    )
    ok &= overflow_probe(group, w, router, verbose)
    verdict(ok, group, "glm5_4_attn_out_tp4")


# Query magnitudes the probe injects: two within the three parts' exact range
# (|q| <= 448, an E4M3 query's) and one past it.
PROBE_VALUES = (100.0, 200.0, 600.0)


def overflow_probe(
    group: dist.ProcessGroup, w: dict, router: torch.Tensor, verbose: bool
) -> bool:
    """Large queries: 6 and 12 rows at an 8K context, dual bank, with one latent
    value per head of row 0 and one rope value per head of row 1 set to
    +-``PROBE_VALUES``, against the BF16 queries' reference. Within the three
    parts' range (|q| <= 448) the value rows stay within 5e-3; past it the parts'
    E4M3 casts saturate (satfinite: +-448, never NaN, as an E4M3 query's past
    448), and the value rows must stay finite (the error is reported)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = glm53.AttnShape()
    ok = True
    for tokens in (6, 12):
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
        c = glm53.make_cache(tokens, 8192, shape, seed=11 + rank, device=device)
        c = served_queries(c, tokens, seed=21 + rank)
        win = _setup.make_window(tokens, 8192, shape, device=device)
        wc, ws = win["window_cache"], win["window_slots"]
        rows = []
        for value in PROBE_VALUES:
            q = c["q_ref"].clone()
            heads = torch.arange(q.size(1), device=device)
            q[0, heads, 7 + 31 * heads] = value
            q[1, heads, shape.kv_lora + 5] = -value
            launch = (
                query_parts(q),
                c["kv_cache"],
                c["topk"],
                wc,
                ws,
                w["w_uv"],
                w["o_proj"],
                SCALE_LOG2,
                residual,
                norm_weight,
                partials[0],
                *fold,
                group.group_name,
            )
            got = compile_kernel(launch)(*launch)
            torch.cuda.synchronize()
            _, v, _ = _setup.dual_out_reference(
                q, c["kv_cache"], c["topk"], wc, ws, w, shape
            )
            finite = bool(torch.isfinite(got[2]).all())
            err = float((got[2].float() - v.float()).norm() / v.float().norm())
            within = value <= 448
            good = finite and (err <= 5e-3 or not within)
            ok &= good
            rows.append(
                f"  |q| {value:>5.0f} ({'in range' if within else 'past 448'})"
                f"  value rows rel-rms {err:.3g}  finite {finite}"
                f"{'' if good else '  <-- FAIL'}"
            )
        if verbose or not ok:
            say(f"rank{rank} T={tokens} overflow probe (8K, dual)\n" + "\n".join(rows))
    return ok


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing of the dual-bank image per window
    (``glm5_3_attn_out_tp4.benchmark``'s protocol: ``LAYERS`` distinct weight
    copies and caches back to back, ``REPS`` times in one CUDA graph) at
    ``CONTEXT`` committed slots (default 8192); ``BANK=single``: the single bank
    with the served queries (BF16 up to 16 rows)."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    context = int(os.environ.get("CONTEXT", "8192"))
    single = os.environ.get("BANK", "dual") == "single"
    shape = glm53.AttnShape()
    weights = [
        glm53.out_weights(shape, seed=1000 * i + rank, device=device)
        for i in range(layers)
    ]
    results = {}
    for tokens in TOKENS:
        args = []
        for i, w in enumerate(weights):
            c = glm53.make_cache(tokens, context, shape, seed=i, device=device)
            c = served_queries(c, tokens, seed=30 + i)
            win = _setup.make_window(tokens, context, shape, seed=50 + i, device=device)
            if single:
                win["window_cache"], win["window_slots"] = no_window(tokens, device)
            args.append(
                (
                    c["q"],
                    c["kv_cache"],
                    c["topk"],
                    win["window_cache"],
                    win["window_slots"],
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
        router = _router(shape, device)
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
            layers=layers,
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
        # (two launches, the partials' two buffers, as the layers alternate them)
        cold = cold_l2_us(lambda step=step: step(layers=2)) / 2
        if verbose:
            say(
                f"rank{rank} T={tokens} context={context} {'single' if single else 'dual'} bank us/launch "
                f"med {median:.2f} min {minimum:.2f} cold-L2 {cold:.2f}"
            )
        results[tokens] = {
            "latency_us": median,
            "min_latency_us": minimum,
            "cold_l2_us": cold,
        }
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check on every rank, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main(
        "glm5_4_attn_out_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
