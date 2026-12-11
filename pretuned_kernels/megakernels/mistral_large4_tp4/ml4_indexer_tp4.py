# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Mistral-Large-4 DSA indexer for a speculative-verify window (one request,
T <= 8 rows), from the layer input to every row's logits over its keys, as one
persistent Gluon megakernel (``glm5_3_indexer_tp4``'s structure); the top-2048
selection stays SGLang's (``topk_transform_paged_v2`` reads the logits).
Replicated on every rank (SGLang's indexer weights are not tensor-parallel).

The key and the head gates come from the attention front (``ml4_attn_front_tp4``:
its kv root projects wk and weights_proj beside kv_a, its key root stores the
window's FP8 keys in the index-K cache and the SSMax-scaled BF16 gates). The
roots (SGLang's ``Indexer._fused_q_prepare_and_store`` query half without
q-LoRA + DeepGEMM's ``fp8_paged_mqa_logits``):

- norm, per (token, 1024 columns): the q input LayerNorm (the token's FP32
  statistics, each task its own copy; BF16 output) and its FP8 copy with a UE8M0
  scale per 128 (DeepGEMM's input quant), the E8M0 byte repeated for the
  block-scaled MMA's 4 groups of 32.
- q: wq_b (block FP8 [32 * 128, 6144]) as MXFP8 block-scaled MMAs, per head and
  K chunk of 1536 (FP32 partials).
- query, per (token, 8 heads): the partials in chunk order (BF16: DeepGEMM's
  output), RoPE of each head's leading 64 dims (the indexer's table: identity on
  a NoPE indexer), an FP8 scale per head (q_scale).
- logits: ``glm5_3_indexer_tp4``'s (``page_logits``: DeepGEMM's FP32 epilogue),
  the head weights the front's gates times softmax_scale * heads^-0.5 * q_scale.

A window whose last row has at most 2048 keys (SGLang's top-k then takes every
key, whatever its logits) skips every root (wq_b is not streamed).

The split-K partials are summed in a fixed order (no atomics): the outputs are
run-to-run deterministic.

``correctness_check()`` compares with the torch reference (``_setup``) at the
served window, each rank on its own copy; ``main()`` runs it, then times the
kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral_large4_tp4/ml4_indexer_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup as glm_setup
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import (
    rope_interleaved,
)
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_indexer_tp4 import page_logits
from pretuned_kernels.megakernels.inkling2_small._common import _scale_tile
from pretuned_kernels.megakernels.mistral_large4_tp4 import _setup
from pretuned_kernels.megakernels.mistral_large4_tp4.ml4_moe_tp4 import fp8_ue8m0_groups
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# wq_b's stream rides the TMA ring with its scale bytes and the FP8 input's; every
# other memory op is a pointer access.
RING_LOADS = ("qb_view", "wq_mx", "xq8_steps", "xs8")
CONFIG = {
    "block_sizes": [],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 4,
}
MX_ROWS = 16


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization derived from
    ``bound``."""
    return helion.Config(**CONFIG, **ring_config_fields(bound, RING_LOADS))


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def ml4_indexer_tp4(
    x,  # [T, 6144] bf16: the layer's input RMSNorm output
    ln_weight,  # [6144] f32: the q input LayerNorm
    ln_bias,  # [6144] f32
    wq_b,  # [4096, 6144] e4m3: per head 128 rows (rope 64 | nope 64)
    wq_mx,  # [32, 24, 8, 128] uint8: their E8M0 scale bytes per (row, 32 columns)
    gates,  # [16, 32] f32: the front's head gates (BF16 values, SSMax applied)
    cos_sin,  # [max_position, 64] f32: the indexer's rotary table, cos (32) | sin (32)
    positions,  # [T] int64
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    page_table,  # [W] int32: the request's pages
    lengths,  # [T] int32: row i's key count (context + window up to row i)
    xq8,  # [16, 6144] e4m3: scratch, the normed input in FP8 (rows past T stay 0)
    xs8,  # [24, 8, 16] uint8: scratch, its E8M0 bytes per (row, 32 columns), a K step's
    # [16 rows, 8 groups] as [8, 16] (a tensor-descriptor box)
    weight_scale: float,  # softmax_scale * heads ** -0.5
):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(ln_weight.size())
    hl.specialize(ln_weight.stride())
    hl.specialize(wq_b.size())
    hl.specialize(wq_b.stride())
    hl.specialize(wq_mx.size())
    hl.specialize(wq_mx.stride())
    hl.specialize(gates.size())
    hl.specialize(gates.stride())
    hl.specialize(cos_sin.size())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(positions.stride())
    hl.specialize(cache_keys.size())
    hl.specialize(cache_keys.stride())
    hl.specialize(cache_scales.size())
    hl.specialize(cache_scales.stride())
    hl.specialize(page_table.size())
    hl.specialize(page_table.stride())
    hl.specialize(lengths.size())
    hl.specialize(lengths.stride())
    hl.specialize(xq8.size())
    hl.specialize(xq8.stride())
    hl.specialize(xs8.size())
    hl.specialize(xs8.stride())

    rows, hidden = x.shape
    heads = 32
    head_dim = wq_b.size(0) // heads
    pages_w = page_table.size(0)
    mx_rows = xq8.size(0)
    assert rows <= 8 and head_dim == 128 and rows <= mx_rows
    dev = x.device
    page = 64
    q_steps = hidden // 256
    b_chunks = 4
    b_chunk_steps = q_steps // b_chunks
    qb_view = wq_b.view(heads * head_dim, q_steps, 256)
    xq8_steps = xq8.view(mx_rows, q_steps, 256)
    xs8_flat = xs8.view(q_steps * mx_rows * 8)
    q_parts = torch.empty(
        (b_chunks, mx_rows, heads * head_dim), dtype=torch.float32, device=dev
    )
    q_parts_heads = q_parts.view(b_chunks, mx_rows, heads, head_dim)
    # The queries, scales and logits in 8 rows, the logits in groups of 2 rows (a
    # [keys, 2 * heads] MMA and its epilogue each); rows past ``rows`` are never
    # read back.
    row_groups = (rows + 1) // 2
    rows_pad = 8
    q8 = torch.empty((rows_pad, heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    q8_rows = q8.view(rows_pad * heads, head_dim)
    q_scale = torch.empty((rows_pad, heads), dtype=torch.float32, device=dev)
    logits = torch.empty((rows_pad, pages_w * page), dtype=torch.float32, device=dev)
    logit_tasks = min(pages_w, 148)
    # SGLang's top-k takes every key of a row with at most index_topk (2048) of them,
    # whatever its logits: a window whose last row has no more keys skips every root
    # (the lengths are the step's metadata, written before the graph's kernels).
    top_k = 2048

    # (no pre-wait wq_b prefetch: a pre-wait loop may not read the lengths, and a
    # short window, the common case, streams no wq_b at all)
    hl.pdl_wait()
    hl.prefetch_code()

    # norm per (token, 1024 columns): the token's LayerNorm statistics (FP32, one
    # pass of sums; each task its own copy), its columns normed (BF16), then FP8
    # with a UE8M0 scale per 128
    for ln_t, ln_g in hl.tile([rows, hidden], block_size=[1, 1024]):
        if hl.load(lengths, [rows - 1]) > top_k:
            ln_token = ln_t.begin
            ln_sum = hl.zeros([1], dtype=torch.float32)
            ln_sq = hl.zeros([1], dtype=torch.float32)
            for ln_a in hl.tile(hidden, block_size=8192):
                ln_x = x[ln_token, ln_a].to(torch.float32)
                ln_sum = ln_sum + torch.sum(ln_x)
                ln_sq = ln_sq + torch.sum(ln_x * ln_x)
            ln_mean = ln_sum / hidden
            ln_rstd = torch.rsqrt(
                torch.clamp(ln_sq / hidden - ln_mean * ln_mean, min=0.0) + 1e-6
            )
            ln_y = (
                (
                    (x[ln_token, ln_g].to(torch.float32) - ln_mean)
                    * ln_rstd
                    * ln_weight[ln_g]
                    + ln_bias[ln_g]
                )
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            ln_q8, ln_e8 = fp8_ue8m0_groups(ln_y.reshape(1, 8, 128))
            xq8[ln_token, ln_g] = ln_q8.reshape(1024)
            # each group's byte for the MMA's 4 groups of 32: the 4 K steps' 8 bytes
            ln_bytes = (
                ln_e8.reshape(4, 2)[:, :, None] + hl.zeros([4, 2, 4], dtype=torch.uint8)
            ).reshape(4, 8)
            hl.store(
                xs8_flat,
                [
                    (ln_g.begin // 256 + hl.arange(4))[:, None] * (mx_rows * 8)
                    + ln_token * 8
                    + hl.arange(8)[None, :]
                ],
                ln_bytes,
            )

    # q: per (head, K chunk), MXFP8 MMAs -> FP32 partials
    for qb_h, qb_c in hl.tile([heads, b_chunks], block_size=[1, 1]):
        if hl.load(lengths, [rows - 1]) > top_k:
            qb_acc = hl.zeros([head_dim, mx_rows], dtype=torch.float32)
            for qb_s in hl.tile(b_chunk_steps, block_size=1):
                qb_step = qb_c.begin * b_chunk_steps + qb_s.begin
                qb_acc = hl.dot_scaled(
                    qb_view[qb_h.begin * head_dim + hl.arange(head_dim), qb_step, :],
                    _scale_tile(wq_mx[qb_h.begin, qb_step, :, :], 2),
                    "e4m3",
                    xq8_steps[:, qb_step, :].permute(1, 0),
                    xs8[qb_step, :, :].reshape(mx_rows, 8),
                    "e4m3",
                    acc=qb_acc,
                    out_dtype=torch.float32,
                )
            q_parts[qb_c.begin, :, qb_h.begin * head_dim + hl.arange(head_dim)] = (
                qb_acc.permute(1, 0)
            )

    # the queries per (token, 8 heads): RoPE, FP8 per head and its scale
    for qp_t, qp_h in hl.tile([rows, heads], block_size=[1, 8]):
        if hl.load(lengths, [rows - 1]) > top_k:
            qp_token = qp_t.begin
            qp_pos = positions[qp_token]
            qp_cos = cos_sin[qp_pos, :32]
            qp_sin = cos_sin[qp_pos, 32:]
            qp_lo = q_parts_heads[0, qp_token, qp_h, :64]
            qp_hi = q_parts_heads[0, qp_token, qp_h, 64:]
            for qp_c in hl.static_range(1, b_chunks):
                qp_lo = qp_lo + q_parts_heads[qp_c, qp_token, qp_h, :64]
                qp_hi = qp_hi + q_parts_heads[qp_c, qp_token, qp_h, 64:]
            qp_lo = rope_interleaved(
                qp_lo.to(torch.bfloat16).to(torch.float32),
                qp_cos[None, :],
                qp_sin[None, :],
                sin_first=True,
            )
            qp_hi = qp_hi.to(torch.bfloat16).to(torch.float32)
            qp_max = torch.maximum(
                torch.amax(torch.abs(qp_lo), dim=1), torch.amax(torch.abs(qp_hi), dim=1)
            )
            qp_scale = torch.clamp(qp_max, min=1e-4) / 448.0
            qp_inv_scale = 1.0 / qp_scale
            q8[qp_token, qp_h, :64] = torch.clamp(
                qp_lo * qp_inv_scale[:, None], -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            q8[qp_token, qp_h, 64:] = torch.clamp(
                qp_hi * qp_inv_scale[:, None], -448.0, 448.0
            ).to(torch.float8_e4m3fn)
            q_scale[qp_token, qp_h] = qp_scale
        else:
            # (finite logits for the keys SGLang's top-k takes whole: 512 a task)
            qp_cols = qp_h.begin // 8 * 512 + hl.arange(512)
            hl.store(
                logits,
                [qp_t.begin, qp_cols],
                hl.zeros([512], dtype=torch.float32),
                extra_mask=qp_cols < pages_w * page,
            )

    hl.pdl_launch_dependents()
    # logits per work item (``glm5_3_indexer_tp4``'s schedule)
    for lg_w in hl.tile(logit_tasks, block_size=1):
        lg_len = lengths[rows - 1]
        lg_pages = torch.where(lg_len > top_k, (lg_len + page - 1) // page, 0)
        lg_ipp = torch.where(lg_pages * row_groups <= logit_tasks, row_groups, 1)
        lg_gpi = row_groups // lg_ipp
        lg_items = lg_pages * lg_ipp
        lg_steps = (lg_items - lg_w.begin + logit_tasks - 1) // logit_tasks
        for lg_i in hl.tile(lg_steps, block_size=1):
            lg_item = lg_w.begin + lg_i.begin * logit_tasks
            lg_page = lg_item // lg_ipp
            lg_g0 = lg_item % lg_ipp * lg_gpi
            lg_phys = page_table[lg_page]
            lg_pos = lg_page * page + hl.arange(page)
            lg_keys = cache_keys[lg_phys, :page, :]
            lg_kscale = cache_scales[lg_phys, 32 * page + hl.arange(page)]
            for lg_gt in hl.tile(lg_g0, lg_g0 + lg_gpi, block_size=1):
                lg_g = lg_gt.begin
                lg_rows = lg_g * 2 + hl.arange(2)
                lg_wts = gates[lg_rows, :heads] * weight_scale * q_scale[lg_rows, :]
                page_logits(
                    lg_pos,
                    lg_keys,
                    lg_kscale,
                    [q8_rows[lg_g * 2 * heads + hl.arange(2 * heads), :]],
                    [lg_wts.reshape(2, 8, 4)],
                    logits,
                    lg_g,
                )
    return logits, q8, q_scale


def compile_kernel(args: tuple):
    """``ml4_indexer_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(ml4_indexer_tp4, mk_config, args)


# The served verify window: 4 rows (DSpark gamma 3 + 1).
TOKENS = (4,)
WIDE_PAGES = 3170


def scratch(device) -> dict:
    hidden = _setup.HIDDEN
    return {
        "xq8": torch.zeros(MX_ROWS, hidden, dtype=torch.float8_e4m3fn, device=device),
        "xs8": torch.zeros(hidden // 256, 8, MX_ROWS, dtype=torch.uint8, device=device),
    }


def _inputs(tokens: int, context: int, width: int, seed: int, device) -> dict:
    """``glm5_3_tp4``'s indexer inputs (x, positions, the index-K cache with random
    keys, the page table, lengths, a rotary table), the page table padded to
    ``width`` and random head gates."""
    inp = glm_setup.indexer_inputs(tokens, context, seed=seed)
    if width:
        pt = inp["page_table"]
        pad = torch.zeros(width - pt.numel(), dtype=pt.dtype, device=pt.device)
        inp["page_table"] = torch.cat([pt, pad])
    g = torch.Generator(device=device)
    g.manual_seed(seed + 3)
    gates = torch.zeros(MX_ROWS, 32, device=device)
    gates[:tokens] = (
        torch.randn(tokens, 32, generator=g, device=device).to(torch.bfloat16).float()
    )
    inp["gates"] = gates
    return inp


def _args(inp: dict, w: dict, s: dict) -> tuple:
    keys, scales = glm_setup.cache_views(inp["cache"])
    return (
        inp["x"],
        w["ln_weight"],
        w["ln_bias"],
        w["wq_b"],
        w["wq_mx"],
        inp["gates"],
        inp["cos_sin"],
        inp["positions"],
        keys,
        scales,
        inp["page_table"],
        inp["lengths"],
        s["xq8"],
        s["xs8"],
        _setup.INDEXER_WEIGHT_SCALE,
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Against ``_setup.indexer_reference`` at the served window for a short
    context and a long one (also with a served graph's page-table width): the
    FP8 queries and head weights within 2e-2 relative RMS, each row's logits
    over its keys within 1e-2, a second launch bitwise equal."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.indexer_weights(seed=5, device=device)
    s = scratch(device)
    ok = True
    for tokens in TOKENS:
        for context, width in ((1980, 0), (8000, 0), (8000, WIDE_PAGES)):
            inp = _inputs(tokens, context, width, 11 + context, device)
            ref = _setup.indexer_reference(inp, w, inp["gates"][:tokens])
            args = _args(inp, w, s)
            out = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            rows = []
            if int(inp["lengths"][-1]) <= 2048:
                say(
                    f"rank{rank} T={tokens} context {context}: skipped (top-k takes every key)"
                )
                continue
            ok &= report(
                rows, "queries (FP8)", out[1][:tokens].float(), ref["q8"].float(), 2e-2
            )
            ok &= report(
                rows,
                "head weights",
                inp["gates"][:tokens] * _setup.INDEXER_WEIGHT_SCALE * out[2][:tokens],
                ref["weights"],
                2e-2,
            )
            valid = [int(n) for n in inp["lengths"]]
            got = torch.cat([out[0][i, :n] for i, n in enumerate(valid)])
            exp = torch.cat([ref["logits"][i, :n] for i, n in enumerate(valid)])
            ok &= report(rows, "logits", got, exp, 1e-2)
            again = compile_kernel(args)(*args)
            same = all(
                torch.equal(_bits(a), _bits(b))
                for a, b in zip(
                    (out[1][:tokens], out[2][:tokens]),
                    (again[1][:tokens], again[2][:tokens]),
                    strict=True,
                )
            ) and all(
                torch.equal(again[0][i, :n], out[0][i, :n]) for i, n in enumerate(valid)
            )
            rows.append(
                f"  {'determinism':<22} {'bitwise' if same else 'DIFFERS  <-- FAIL'}"
            )
            ok &= same
            if verbose or not ok:
                say(
                    f"rank{rank} T={tokens} context {context} page table "
                    f"{inp['page_table'].numel()}\n" + "\n".join(rows)
                )
    verdict(ok, group, "ml4_indexer_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window: ``LAYERS`` weight copies
    (default 8) back to back, ``REPS`` times (default 4) in one CUDA graph;
    ``CONTEXT`` keys (default 1024 and 8192), the page table a served graph's
    width."""
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    s = scratch(device)
    results = {}
    for tokens in TOKENS:
        for context in [
            int(c) for c in os.environ.get("CONTEXT", "1024,8192").split(",")
        ]:
            args = []
            for i in range(layers):
                inp = _inputs(tokens, context, WIDE_PAGES, i, device)
                w = _setup.indexer_weights(seed=100 + i, device=device)
                args.append(_args(inp, w, s))

            def step(args=args) -> None:
                for a in args:
                    compile_kernel(a)(*a)

            median, minimum = graph_time(step, layers, reps)
            if verbose:
                say(
                    f"rank{rank} T={tokens} context={context} us/launch med {median:.2f} "
                    f"min {minimum:.2f}"
                )
            results[(tokens, context)] = {
                "latency_us": median,
                "min_latency_us": minimum,
            }
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local_rank, group = initialize_group("ml4_indexer_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_indexer_tp4",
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
