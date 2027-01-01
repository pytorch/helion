# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) MLA prologue for a TP4 speculative-verify step:
``glm5_3_attn_front_tp4`` (q_a split over the ranks, kv_a | k_pe, the norms,
q_b, the W_UK absorb, RoPE, the FP8 queries and the window's MLA cache rows, and
in a layer with its own indexer the index key into the index-K cache) with
``hadamard``: GLM-5.4's index key passes SGLang's rotate_activation (a 128-point
Hadamard, scale 128^-0.5) after its RoPE. MRoPE is the plain interleaved RoPE at
one position a token for text and decode tokens (the three axes equal; after
images each axis is the position plus the request's delta, still equal). Up to
16 rows the queries are their BF16 values' three E4M3 parts (``q_split``): there
stock's sparse MLA reads BF16 queries, which the parts carry exactly.

A later loop cycle's layer writes its cache rows into SGLang's window sub-pool:
the same kernel with that pool's layer buffer and slots. ``correctness_check()``
compares every rank with the torch references (``glm5_3_tp4._setup.front_reference``
and ``_setup.indexer_key_reference``) for 1-8 requests' windows at positions
near 1K and past 256K, with an MLA cache as large as the served pool (2.76M
slots: the slots' byte offsets near 2^31); ``main()`` runs it, then times the
kernel::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_attn_front_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_partials
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import _args
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import compile_kernel
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import indexer_inputs
from pretuned_kernels.megakernels.glm5_4_tp4 import _setup
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

TOKENS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,12,18,24,48").split(",") if t.strip()
)
# The served pool's MLA slots at 0.88 of a GB300 (SGLang's full_layer_tokens).
POOL_SLOTS = 2_759_296
# Positions near 1K and past 256K (the context's last window).
POSITIONS = (1000, 262144)


# The windows whose queries are three E4M3 parts (``q_split``): up to 16 rows,
# where stock's sparse MLA reads BF16 queries.
SPLIT_ROWS = 16


def query_values(q8: torch.Tensor) -> torch.Tensor:
    """The queries ``q8`` carries (FP32): E4M3, or with ``q_split`` (4-D) the BF16
    values from their three parts."""
    if q8.dim() == 3:
        return q8.float()
    p0, p1, p2 = q8.float()
    return p0 + (p1 + p2 / 16) / 16


def launch(args: tuple, q_split: bool = False, warm: tuple = ()):
    """The front for ``args`` (``hadamard``, ``q_split``); ``warm``: (o_proj, the
    SM count), the warm of the output MK's o_proj."""
    call = (*args, True, q_split, *warm)
    return compile_kernel(call)(*call)


def _inputs(shape, layer: int, rank: int, world: int, tokens: int, start: int, device):
    """Layer ``layer``'s weights with this rank's q_a rows, a window at positions
    ``start`` .., the RoPE cache past them, a served-size MLA cache and the
    window's slots near its end."""
    w = glm53.front_weights(shape, seed=1000 * layer, device=device)
    q_local = shape.q_lora // world
    w["q_a_local"] = w["qkv_a"][rank * q_local : (rank + 1) * q_local].contiguous()
    w["kv_a"] = w["qkv_a"][shape.q_lora :].contiguous()
    g = torch.Generator(device=device)
    g.manual_seed(50 + layer)
    x = torch.randn(tokens, shape.hidden, generator=g, device=device).to(torch.bfloat16)
    cs = glm53.cos_sin_cache(start + tokens + 64, device=device)
    positions = torch.arange(start, start + tokens, device=device)
    kv_cache = torch.zeros(
        (POOL_SLOTS, shape.kv_lora + shape.rope),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    cache_loc = (
        POOL_SLOTS - 1 - torch.randperm(4096, generator=g, device=device)[:tokens]
    )
    return w, x, cs, positions, kv_cache, cache_loc


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against the references per window, position and layer kind
    (with and without its own indexer): q_lora, the FP8 queries (up to 16 rows
    the BF16 values of their three parts, within 5e-3), the window's
    cache rows and the index keys (dequantized) within 2e-2 relative RMS, and a
    second launch (with the warm of an output MK's o_proj) bitwise equal."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    shape = glm53.AttnShape()
    # The second launch warms an o_proj (its outputs bitwise the first's).
    warm = (
        torch.empty(
            (shape.hidden, shape.heads * shape.v_head),
            dtype=torch.bfloat16,
            device=device,
        ),
        torch.cuda.get_device_properties(device).multi_processor_count,
    )
    ok = True
    for tokens in TOKENS:
        q_split = tokens <= SPLIT_ROWS
        for start in POSITIONS:
            for with_idx in (False, True):
                w, x, cs, positions, kv_cache, cache_loc = _inputs(
                    shape, 0, rank, world, tokens, start, device
                )
                partials = symmetric_partials(
                    tokens, shape.q_lora // world, group.group_name, device
                )
                idx = iw = None
                if with_idx:
                    # (the index-K cache over the pool's last 4096 slots' pages)
                    w, idx, iw = indexer_inputs(w, cs, 8192)
                    loc_idx = cache_loc - (POOL_SLOTS - 8192)
                rows = []
                outs = []
                for i in range(2):
                    loc = loc_idx if with_idx else cache_loc
                    cache = kv_cache[POOL_SLOTS - 8192 :] if with_idx else kv_cache
                    args = _args(
                        w,
                        x,
                        cs,
                        positions,
                        cache,
                        loc,
                        partials[i],
                        group.group_name,
                        idx,
                    )
                    outs.append(launch(args, q_split, warm if i else ()))
                    torch.cuda.synchronize()
                    if i == 0:
                        cache_rows = cache[loc].clone()
                        if with_idx:
                            page, row = loc // 64, loc % 64
                            got_k = idx["keys"][page, row].clone()
                            got_s = idx["scales"][page, 32 * 64 + row].clone()
                q_lora, q8 = outs[0]
                ref_lora, ref_q8, ref_kv8 = glm53.front_reference(
                    x,
                    w,
                    positions,
                    cs,
                    shape,
                    q_dtype=torch.bfloat16 if q_split else torch.float8_e4m3fn,
                )
                ok &= report(rows, "q_lora", q_lora, ref_lora, 2e-2)
                ok &= report(
                    rows,
                    "q (3 x FP8)" if q_split else "q (FP8)",
                    query_values(q8),
                    ref_q8.float(),
                    5e-3 if q_split else 2e-2,
                )
                ok &= report(
                    rows, "cache rows (FP8)", cache_rows.float(), ref_kv8.float(), 2e-2
                )
                same = torch.equal(outs[1][1].view(torch.uint8), q8.view(torch.uint8))
                if with_idx:
                    k8, k_scale, _ = _setup.indexer_key_reference(x, positions, cs, iw)
                    ok &= report(
                        rows,
                        "index keys (FP8)",
                        got_k.float() * got_s[:, None],
                        k8.float() * k_scale[:, None],
                        2e-2,
                    )
                    same &= torch.equal(
                        idx["keys"][page, row].view(torch.uint8),
                        got_k.view(torch.uint8),
                    )
                rows.append(
                    f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
                )
                ok &= same
                if verbose or not ok:
                    say(
                        f"rank{rank} glm5_4_attn_front_tp4 T={tokens} positions "
                        f"{start}..{'' if not with_idx else ' (indexer rows)'}\n"
                        + "\n".join(rows)
                    )
                del kv_cache
                torch.cuda.empty_cache()
    verdict(ok, group, "glm5_4_attn_front_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing of a layer with its own indexer (the Hadamard key) per
    window: ``LAYERS`` distinct weight copies (default 8) back to back, ``REPS``
    times in one CUDA graph."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    shape = glm53.AttnShape()
    results = {}
    for tokens in TOKENS:
        partials = symmetric_partials(
            tokens, shape.q_lora // world, group.group_name, device
        )
        args = []
        for i in range(layers):
            w = glm53.front_weights(shape, seed=1000 * i, device=device)
            q_local = shape.q_lora // world
            w["q_a_local"] = w["qkv_a"][
                rank * q_local : (rank + 1) * q_local
            ].contiguous()
            w["kv_a"] = w["qkv_a"][shape.q_lora :].contiguous()
            x = torch.randn(tokens, shape.hidden, device=device).to(torch.bfloat16)
            cs = glm53.cos_sin_cache(32768, device=device)
            positions = torch.arange(1000, 1000 + tokens, device=device)
            kv_cache = torch.zeros(
                (8192, shape.kv_lora + shape.rope),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            loc = torch.randperm(8192, device=device)[:tokens]
            w, idx, _ = indexer_inputs(w, cs, 8192, seed=7 + i)
            args.append(
                _args(
                    w,
                    x,
                    cs,
                    positions,
                    kv_cache,
                    loc,
                    partials[i % 2],
                    group.group_name,
                    idx,
                )
            )

        q_split = tokens <= SPLIT_ROWS

        def step(args=args, q_split=q_split) -> None:
            for a in args:
                launch(a, q_split)

        median, minimum = graph_time(step, layers, reps)
        if verbose:
            say(
                f"rank{rank} T={tokens} (indexer rows, Hadamard{', q in 3 parts' if q_split else ''})"
                f" us/launch med {median:.2f} min {minimum:.2f}"
            )
        results[tokens] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check on every rank, then the cold-weight timing (``check_only``: the
    check alone)."""
    return run_main(
        "glm5_4_attn_front_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
