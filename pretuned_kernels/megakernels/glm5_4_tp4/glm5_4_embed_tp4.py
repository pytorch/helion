# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.4 (GlmLoop) verify step's embedding at TP4 (6 rows a request, T = 6-48): the
vocab-parallel lookup, its all-reduce and the first layer's input RMSNorm in one
persistent Gluon megakernel. Replaces SGLang's fused vocab-parallel lookup, the
one-shot all-reduce and the RMSNorm kernel at the start of the step.

The roots (one persistent CTA per SM, dynamic dispatch):

1. lookup per (row, 512 columns): this rank's embedding row of the token (its shard's
   id range), zeros for another shard's id (SGLang's vocab-parallel lookup), into this
   rank's symmetric partial;
2. all-reduce per (16 rows, 128 columns): the ranks' partials in rank order (FP32; one
   is nonzero), BF16: the embedding (the residual stream);
3. the first layer's input RMSNorm per (16 rows, 256 columns): bf16((x * r) * w).

The all-reduce is in rank order (no atomics): deterministic run to run, the same bits on
every rank; the embedding is exact (one nonzero term).

``correctness_check()`` compares every rank with the torch lookup + RMSNorm at each
window of ``ROWS``; ``main()`` runs it, then times the kernel against the stock chain::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_4_tp4/glm5_4_embed_tp4.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels.glm5_4_tp4._common import run_main
import torch
import torch.distributed as dist

import helion
import helion.language as hl

HIDDEN = 6144
VOCAB = 154880
NORM_EPS = 1e-5
ROWS = tuple(
    int(t) for t in os.environ.get("ROWS", "6,12,18,24,30,36,42,48").split(",") if t
)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm54_embed_tp4(
    input_ids,  # [T] int64 (or int32): the step's tokens
    embed,  # [vocab / 4 (+ padding), 6144] bf16: this rank's embedding rows
    vocab_range,  # [2] int64: their token ids [start, end)
    norm_w,  # [6144] bf16: the first layer's input_layernorm
    # scratch
    symmetric_partial,  # [T, 6144] bf16 symmetric memory: this rank's lookup
    norm_partial,  # [T, 48] fp32
    norm_input,  # [T, 6144] fp32
    output,  # [T, 6144] bf16 out: the first layer's normed input
    residual_out,  # [T, 6144] bf16 out: the embedding (the residual stream)
    group_name: hl.ProcessGroupName,
) -> None:
    tokens = input_ids.size(0)
    hidden = embed.size(1)
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    eps = 1e-5
    remote_partials = torch.ops.symm_mem.get_remote_tensors(
        symmetric_partial, group_name
    )

    hl.pdl_wait()

    # 1. lookup per (row, 512 columns): this rank's row of the token, or zeros.
    for lk_t, lk_n in hl.tile([tokens, hidden], block_size=[1, 512]):
        lk_id = input_ids[lk_t.begin].to(torch.int64)
        lk_mine = (lk_id >= vocab_range[0]) & (lk_id < vocab_range[1])
        lk_row = torch.where(lk_mine, lk_id - vocab_range[0], 0)
        lk_x = hl.load(embed, [lk_row, lk_n], extra_mask=lk_mine)
        symmetric_partial[lk_t, lk_n] = lk_x[None, :]

    hl.pdl_launch_dependents()
    # 2. all-reduce per (rows, 128 columns): rank order (FP32), BF16.
    for ar_t, ar_n in hl.tile([tokens, hidden], block_size=[16, 128]):
        ar_sum = hl.zeros([ar_t, ar_n], dtype=torch.float32)
        for ar_r in hl.static_range(len(remote_partials)):
            ar_sum = ar_sum + remote_partials[ar_r][ar_t, ar_n].to(torch.float32)
        ar_x = ar_sum.to(torch.bfloat16)
        residual_out[ar_t, ar_n] = ar_x
        ar_f = ar_x.to(torch.float32)
        norm_input[ar_t, ar_n] = ar_f
        norm_partial[ar_t, ar_n.id] = torch.sum(ar_f * ar_f, dim=1)
    # 3. the first layer's input RMSNorm per (rows, 256 columns): bf16((x * r) * w).
    for nm_t, nm_n in hl.tile([tokens, hidden], block_size=[16, 256]):
        nm_scale = torch.rsqrt(torch.sum(norm_partial[nm_t, :], dim=1) / hidden + eps)
        output[nm_t, nm_n] = (
            norm_input[nm_t, nm_n]
            * nm_scale[:, None]
            * norm_w[nm_n].to(torch.float32)[None, :]
        ).to(torch.bfloat16)


def mk_config(bound) -> helion.Config:
    """Every access by pointer; one persistent CTA per SM; the all-reduce in band
    (Lamport)."""
    count = len(bound.config_spec.default_config().config["indexing"])
    return helion.Config(
        indexing=["pointer"] * count,
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_warps=4,
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch buffers on ``device`` for ``tokens`` rows."""
    return {
        "norm_partial": torch.zeros(
            tokens, HIDDEN // 128, device=device, dtype=torch.float32
        ),
        "norm_input": torch.zeros(tokens, HIDDEN, device=device, dtype=torch.float32),
    }


def symmetric_partial_spec(tokens: int) -> tuple[tuple[int, ...], torch.dtype]:
    """The (shape, dtype) of the symmetric buffer of this rank's lookup."""
    return (tokens, HIDDEN), torch.bfloat16


def kernel_args(
    input_ids,
    embed,
    vocab_range,
    norm_w,
    symmetric_partial,
    output,
    residual_out,
    group_name,
):
    """The kernel's arguments: the step's token ids [T], this rank's embedding rows
    [rows, 6144] BF16 (SGLang's VocabParallelEmbedding shard) and their ids [start,
    end) as an int64 [2] tensor, the first layer's input_layernorm weight; writes
    ``output`` (the normed input) and ``residual_out`` (the embedding)."""
    tokens = input_ids.shape[0]
    assert embed.is_contiguous() and embed.size(1) == HIDDEN
    sc = scratch(input_ids.device, tokens)
    return (
        input_ids,
        embed,
        vocab_range,
        norm_w,
        symmetric_partial,
        sc["norm_partial"],
        sc["norm_input"],
        output,
        residual_out,
        group_name,
    )


def compile_kernel(args: tuple):
    """``glm54_embed_tp4`` compiled for ``args`` with ``mk_config`` (once a binding)."""
    return compiled(glm54_embed_tp4, mk_config, args)


def launch(
    input_ids,
    embed,
    vocab_range,
    norm_w,
    symmetric_partial,
    output,
    residual_out,
    group_name,
):
    """The embedding and its first input RMSNorm: (``output``, ``residual_out``)."""
    args = kernel_args(
        input_ids,
        embed,
        vocab_range,
        norm_w,
        symmetric_partial,
        output,
        residual_out,
        group_name,
    )
    compile_kernel(args)(*args)
    return output, residual_out


# ---------------------------- check and timing (torch.distributed.run, 4 ranks)


def _table(device, vocab: int = VOCAB):
    """The whole (synthetic) embedding table, the same on every rank."""
    g = torch.Generator(device=device).manual_seed(5)
    return (0.02 * torch.randn(vocab, HIDDEN, generator=g, device=device)).to(
        torch.bfloat16
    )


def _shard(table, rank: int, world: int):
    per = table.size(0) // world
    return table[rank * per : (rank + 1) * per].contiguous(), torch.tensor(
        [rank * per, (rank + 1) * per], dtype=torch.int64, device=table.device
    )


def reference(table, ids, norm_w) -> tuple[torch.Tensor, torch.Tensor]:
    """(normed input, embedding): the lookup and the RMSNorm in FP32, BF16."""
    x = table[ids.long()]
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    return (out * norm_w.float()).to(torch.bfloat16), x


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Every rank against the torch lookup + RMSNorm at each window of ``ROWS`` (ids
    from every shard, the last id of each shard and of the vocab included): the
    embedding bitwise, the normed input within 1e-2 relative RMS; a second launch
    bitwise."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    table = _table(device)
    embed, vocab_range = _shard(table, rank, world)
    g = torch.Generator(device=device).manual_seed(9)
    norm_w = (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).to(
        torch.bfloat16
    )
    ok = True
    per = VOCAB // world
    for tokens in ROWS:
        ids = torch.randint(0, VOCAB, (tokens,), generator=g, device=device)
        edges = torch.tensor(
            [per - 1, per, 2 * per - 1, VOCAB - 1, 0, 3 * per], device=device
        )
        ids[: min(tokens, edges.numel())] = edges[: min(tokens, edges.numel())]
        dist.broadcast(ids, 0, group=group)
        sym = symmetric_buffer(
            *symmetric_partial_spec(tokens), group.group_name, device
        )
        out = torch.full((tokens, HIDDEN), float("nan"), device=device).to(
            torch.bfloat16
        )
        res = torch.full_like(out, float("nan"))
        launch(ids, embed, vocab_range, norm_w, sym, out, res, group.group_name)
        torch.cuda.synchronize()
        ref_out, ref_x = reference(table, ids, norm_w)
        rows = []
        ok &= report(rows, "embedding", res, ref_x, 0.0, bitwise=True)
        ok &= report(rows, "normed input", out, ref_out, 1e-2)
        first = out.clone()
        launch(ids, embed, vocab_range, norm_w, sym, out, res, group.group_name)
        torch.cuda.synchronize()
        deterministic = torch.equal(first, out)
        rows.append(
            f"  {'determinism':<22} {'bitwise' if deterministic else 'DIFFERS  <-- FAIL'}"
        )
        ok &= deterministic
        if verbose or not ok:
            say(f"rank{rank} glm5_4_embed_tp4 T={tokens}\n" + "\n".join(rows))
    verdict(ok, group, "glm5_4_embed_tp4")


def _stock_step(ids, embed, vocab_range, norm_w, group):
    """The stock chain: the masked lookup, the all-reduce, the RMSNorm (torch ops)."""
    mine = (ids >= vocab_range[0]) & (ids < vocab_range[1])
    x = torch.nn.functional.embedding(torch.where(mine, ids - vocab_range[0], 0), embed)
    x = x * mine[:, None].to(x.dtype)
    dist.all_reduce(x, group=group)
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS) * norm_w.float()
    ).to(torch.bfloat16)


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """us/launch of the kernel (CUDA graph, ``LAYERS`` launches back to back,
    ``REPS`` times) at each window of ``ROWS``."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    table = _table(device)
    embed, vocab_range = _shard(table, rank, world)
    del table
    norm_w = torch.ones(HIDDEN, device=device, dtype=torch.bfloat16)
    results = {}
    for tokens in ROWS:
        g = torch.Generator(device=device).manual_seed(tokens)
        ids = torch.randint(0, VOCAB, (tokens,), generator=g, device=device)
        sym = symmetric_buffer(
            *symmetric_partial_spec(tokens), group.group_name, device
        )
        out = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
        res = torch.empty_like(out)

        def step(ids=ids, sym=sym, out=out, res=res) -> None:
            for _ in range(layers):
                launch(ids, embed, vocab_range, norm_w, sym, out, res, group.group_name)

        median, minimum = graph_time(step, layers, reps)
        results[tokens] = median
        if rank == 0 and verbose:
            say(
                f"glm5_4_embed_tp4 T={tokens}: us/launch med {median:.2f} min {minimum:.2f}"
            )
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    return run_main(
        "glm5_4_embed_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
