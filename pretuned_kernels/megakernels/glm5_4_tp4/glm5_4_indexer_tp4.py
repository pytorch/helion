# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) DSA indexer for a speculative-verify step:
``glm5_3_indexer_tp4`` (weights_proj and wq_b on the TMA ring, the queries, the
paged FP8 logits that SGLang's top-k reads) with ``hadamard``: GLM-5.4's queries
and keys pass SGLang's rotate_activation (a 128-point Hadamard, scale 128^-0.5)
after RoPE, as SGLang keeps it for MRoPE models; the keys' half is the attention
front's key root (``glm5_3_attn_front_tp4`` with ``hadamard``). MRoPE is the
plain interleaved RoPE at a token's position for text and for decode tokens (the
three axes equal), so the kernel takes one position a token.

The 21 indexer layers of the 106 layer passes run it (the prelude's, cycle 0's
and the coda's full layers; a later cycle reuses cycle 0's top-k).
``correctness_check()`` compares with the torch reference
(``_setup.indexer_reference``) at the served 6-row window for 1, 4 and 8
requests of short, mixed, 8K and 256K contexts (the page table a served CUDA
graph's width at 266,240 tokens); ``main()`` runs it, then times the kernel::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_indexer_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import WINDOW
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import _args
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import _bits
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import batch
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import compile_kernel
from pretuned_kernels.megakernels.glm5_4_tp4 import _setup
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

REQUESTS = tuple(int(b) for b in os.environ.get("REQUESTS", "1,4,8").split(","))
# A served CUDA graph's page-table width: the max context's (266,240 tokens)
# 64-key pages.
WIDE_PAGES = 4160
LONG = 262144


def front_side(inp: dict, w: dict) -> None:
    """The attention front's part (reference arithmetic, with the Hadamard): the
    window's FP8 keys and scales into ``inp``'s cache at its slots."""
    k8, k_scale, _ = _setup.indexer_key_reference(
        inp["x"], inp["positions"], inp["cos_sin"], w
    )
    keys, scales = glm53.cache_views(inp["cache"])
    slot = inp["cache_slot"]
    keys[slot // 64, slot % 64] = k8
    scales[slot // 64, 32 * 64 + slot % 64] = k_scale


def _step(requests: int, contexts: list[int], w: dict, width: int, seed: int):
    """A step of ``requests`` windows after ``contexts`` keys each and each
    request's reference."""
    inps, refs = [], []
    for b in range(requests):
        inp = glm53.indexer_inputs(WINDOW, contexts[b], seed=seed + 31 * b)
        refs.append(_setup.indexer_reference(inp, w))
        front_side(inp, w)
        inps.append(inp)
    return batch(inps, width), refs


def launch(args: tuple):
    call = (*args, True)
    return compile_kernel(call)(*call)


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Against ``_setup.indexer_reference`` per request: the FP8 queries and
    row scales within 2e-2 relative RMS, each row's logits over its keys within
    1e-2, and a second launch bitwise equal."""
    rank = group.rank()
    w = glm53.indexer_weights(seed=5)
    ok = True
    for requests in REQUESTS:
        cases = (
            ("short", [1980] * requests, 0),
            ("mixed", [1980 + 3000 * (b % 3) for b in range(requests)], 0),
            ("8K", [8000] * requests, WIDE_PAGES),
            ("256K", [LONG - 64 * (b % 2) for b in range(requests)], WIDE_PAGES),
        )
        for name, contexts, width in cases:
            step, refs = _step(requests, contexts, w, width, seed=11 + contexts[0])
            args = _args(step, w)
            out = launch(args)
            torch.cuda.synchronize()
            lane_n = 1 << (WINDOW - 1).bit_length()
            lane = torch.tensor(
                [b * lane_n + t for b in range(requests) for t in range(WINDOW)],
                device=out[1].device,
            )
            ref = {
                k: torch.cat([r[k] for r in refs]) for k in ("q8", "row_scale", "signs")
            }
            rows = []
            ok &= report(
                rows, "queries (FP8)", out[1][lane].float(), ref["q8"].float(), 2e-2
            )
            ok &= report(rows, "row scales", out[2][lane], ref["row_scale"], 2e-2)
            flips = int((out[3][lane] ^ ref["signs"]).ne(0).sum())
            rows.append(f"  {'sign words differing':<22} {flips} of {len(lane)}")
            valid = [int(n) for n in step["lengths"]]
            got = torch.cat([out[0][i, :n] for i, n in enumerate(valid)])
            exp = torch.cat(
                [
                    refs[i // WINDOW]["logits"][i % WINDOW, :n]
                    for i, n in enumerate(valid)
                ]
            )
            ok &= report(rows, "logits", got, exp, 1e-2)
            again = launch(args)
            same = all(
                torch.equal(_bits(a[lane]), _bits(b[lane]))
                for a, b in zip(out[1:4], again[1:4], strict=True)
            ) and all(
                torch.equal(again[0][i, :n], out[0][i, :n]) for i, n in enumerate(valid)
            )
            rows.append(
                f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(
                    f"rank{rank} B={requests} x {WINDOW} rows, {name} contexts "
                    f"{contexts[:4]}..., page table {tuple(step['page_table'].shape)}\n"
                    + "\n".join(rows)
                )
            del step, refs, out, again
            torch.cuda.empty_cache()
    verdict(ok, group, "glm5_4_indexer_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing per request count (``glm5_3_indexer_tp4.benchmark``'s
    protocol): ``LAYERS`` weight and cache copies (default 8) back to back,
    ``REPS`` times in one CUDA graph; ``CONTEXT`` keys a request (8192)."""
    rank = group.rank()
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    context = int(os.environ.get("CONTEXT", "8192"))
    results = {}
    for requests in REQUESTS:
        args = []
        for i in range(layers):
            w = glm53.indexer_weights(seed=100 + i)
            step, _ = _step(requests, [context] * requests, w, WIDE_PAGES, seed=i)
            args.append(_args(step, w))

        def step_fn(args=args) -> None:
            for a in args:
                launch(a)

        median, minimum = graph_time(step_fn, layers, reps)
        if verbose:
            say(
                f"rank{rank} B={requests} x {WINDOW} rows context={context} us/launch "
                f"med {median:.2f} min {minimum:.2f}"
            )
        results[requests] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check on every rank, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main(
        "glm5_4_indexer_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
