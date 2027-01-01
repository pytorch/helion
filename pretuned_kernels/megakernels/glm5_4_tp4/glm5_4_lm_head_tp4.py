# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) TP4 verify LM head, vocab-sharded: this rank's FP32 logits
shard [T, vocab / W] of a verify window (6B rows), for SGLang's vocab-shard logits
layout (``LogitsLayout(kind="vocab")``: its verify takes the greedy tokens over the
ranks' shards, ``sharded_target_tokens``, and gathers the shards only for a batch
that needs full logits). GLM-5.3 Flash's ``mtp_lm_head_tp4`` G root alone, at its
block sizes: the vocab-parallel GEMV with whole-K tasks per 64 vocab rows, the FP32
sum rounded to BF16 like the stock GEMM's output; no all-gather of the shards, no
greedy argmax. The values are that kernel's shard bitwise (same tiles, same K
order), so the tokens equal its gathered logits' argmax.

``correctness_check()`` compares every window's shard with Flash's gathered logits
(this rank's columns, bitwise) and a second launch bitwise; ``main()`` runs it, then
times it against Flash's gathered launch and the stock path (paired warm / cold-L2
medians)::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_lm_head_tp4.py [--check]

``LM_ROWS`` (a comma list) overrides the windows.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import benchmark as paired_timing
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_flash_tp4 import mtp_lm_head_tp4 as flash
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm53
from pretuned_kernels.megakernels.glm5_3_tp4._setup import VOCAB
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

import helion
import helion.language as hl

RING_LOADS = flash.RING_LOADS


def glm5_4_lm_head_shard(
    x: torch.Tensor,  # [T, K] bf16, final-norm output
    w: torch.Tensor,  # [V / W, K] bf16, this rank's lm head shard
    shard: torch.Tensor,  # [T, V / W] fp32
) -> torch.Tensor:
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(w.size())
    hl.specialize(w.stride())
    hl.specialize(shard.size())
    hl.specialize(shard.stride())

    tokens = x.size(0)
    vocab = w.size(0)
    k_blk = hl.register_block_size(w.size(1))
    hl.pdl_wait()
    # Flash's G: per 64 vocab rows (whole K), the FP32 sum rounded to BF16.
    for g_v, g_t in hl.tile([vocab, tokens], block_size=[64, None]):
        acc = hl.zeros([g_v, g_t], dtype=torch.float32)
        for g_k in hl.tile(w.size(1), block_size=k_blk):
            acc = hl.dot(w[g_v, g_k], x[g_t, g_k].permute(1, 0), acc=acc)
        shard[g_t, g_v] = acc.permute(1, 0).to(torch.bfloat16).to(torch.float32)
    hl.pdl_launch_dependents()
    return shard


glm5_4_lm_head_shard_tp4 = helion.kernel(
    glm5_4_lm_head_shard,
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)


def mk_config(bound) -> helion.Config:
    """Flash's G tiles at the window (``mtp_lm_head_tp4.mk_config``): the weight
    stream and its activation operand on the TMA ring, the window in one token
    tile (16 / 32 / 64 rows) with K blocks of 256 at 4 stages (128 at 6 past 32
    rows)."""
    fields = ring_config_fields(bound, RING_LOADS)
    tokens = bound.fake_args[0].size(0)
    rows, k_block, stages = (
        (16, 256, 4) if tokens <= 16 else (32, 256, 4) if tokens <= 32 else (64, 128, 6)
    )
    return helion.Config(
        block_sizes=[k_block, rows],
        indexing=fields["indexing"],
        range_warp_specializes=fields["range_warp_specializes"],
        num_stages=stages,
        num_warps=4,
    )


def kernel_args(hidden, weight, shard) -> tuple:
    assert hidden.is_contiguous() and weight.is_contiguous() and shard.is_contiguous()
    assert shard.dtype == torch.float32
    assert tuple(shard.shape) == (hidden.size(0), weight.size(0)), shard.shape
    return (hidden, weight, shard)


def compile_kernel(args: tuple):
    """``glm5_4_lm_head_shard_tp4`` compiled for ``args`` (once per binding)."""
    return compiled(glm5_4_lm_head_shard_tp4, mk_config, args)


def launch(hidden, weight, shard) -> torch.Tensor:
    """This rank's FP32 logits shard [T, vocab / W] into ``shard`` (``weight``: this
    rank's [vocab / W, H] shard)."""
    args = kernel_args(hidden, weight, shard)
    compile_kernel(args)(*args)
    return shard


# ---------------------------- check and timing (torch.distributed.run, 4 ranks)

# The verify windows (6B rows, B = 1-8 requests).
LM_ROWS = tuple(
    int(t) for t in os.environ.get("LM_ROWS", "6,12,18,24,30,36,42,48").split(",") if t
)


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    rank, world = group.rank(), group.size()
    cols = VOCAB // world
    failures = []
    for tokens in LM_ROWS:
        ws = flash.make_workspaces(tokens, group.group_name, world)
        ws.need_logits.fill_(1)
        for seed, ties in ((21, False), (23, True)):
            hidden, weight = glm53.lm_head_inputs(seed, rank, tokens, ties)
            full = torch.full((tokens, VOCAB), float("nan"), device="cuda")
            flash.launch(hidden, weight, ws, full, group.group_name, rank, world)
            shard = torch.full((tokens, cols), float("nan"), device="cuda")
            launch(hidden, weight, shard)
            first = shard.clone()
            shard.fill_(float("nan"))
            launch(hidden, weight, shard)
            torch.cuda.synchronize()
            got = []
            if not torch.equal(first, full[:, rank * cols : (rank + 1) * cols]):
                got.append("shard differs from Flash's gathered logits")
            if not torch.equal(shard, first):
                got.append("second launch differs")
            # the shards' greedy tokens (first max over the gathered row) are Flash's
            peers = [torch.empty_like(first) for _ in range(world)]
            dist.all_gather(peers, first, group=group)
            ids = torch.cat(peers, dim=1).argmax(dim=1)
            if not torch.equal(ids, ws.greedy_ids):
                got.append("argmax over the shards differs from Flash's greedy tokens")
            failures += [f"T={tokens} seed {seed}: {f}" for f in got]
            if verbose and rank == 0:
                say(
                    f"rank0 lm shard T={tokens} seed {seed}: {'; '.join(got) or 'passed'}"
                )
    if failures:
        say(f"rank{rank} lm shard: " + "; ".join(failures))
    verdict(not failures, group, "glm5_4_lm_head_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    rank, world = group.rank(), group.size()
    results = {}
    for tokens in LM_ROWS:
        hidden, weight = glm53.lm_head_inputs(31, rank, tokens)
        ws = flash.make_workspaces(tokens, group.group_name, world)
        ws.need_logits.fill_(1)
        full = torch.empty(tokens, VOCAB, device="cuda")
        shard = torch.empty(tokens, VOCAB // world, device="cuda")

        def shard_call(hidden=hidden, weight=weight, shard=shard):
            return launch(hidden, weight, shard)

        def gathered_call(hidden=hidden, weight=weight, ws=ws, full=full):
            return flash.launch(hidden, weight, ws, full, group.group_name, rank, world)

        timing = paired_timing(
            {
                "shard": shard_call,
                "gathered": gathered_call,
                "stock": glm53.stock_lm_head(hidden, weight, group),
            },
            validate=lambda name, out: None,
        )
        results[tokens] = timing
        if verbose and rank == 0:
            s, g, k = timing["shard"], timing["gathered"], timing["stock"]
            say(
                f"lm head T={tokens}: shard {s[0]:7.2f} warm {s[1]:7.2f} cold | "
                f"Flash gathered {g[0]:7.2f} warm {g[1]:7.2f} cold | "
                f"stock {k[0]:7.2f} warm {k[1]:7.2f} cold"
            )
    return results


@torch.inference_mode()
def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    return run_main(
        "glm5_4_lm_head_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
