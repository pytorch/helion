# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) DSA indexer for a speculative-verify window (one
request, T <= 8 rows), from the layer input and q_lora to every row's logits
over its keys, as one persistent Gluon megakernel; the top-2048 selection stays
SGLang's (``topk_transform_paged_v2`` reads the logits). Replicated on every
rank (SGLang's indexer weights are not tensor-parallel).

The key runs in the attention front (``glm5_3_attn_front_tp4``, as
sgl-nvidia-mega's QkvAProjSmallM + MlaPrologue): its kv root projects wk beside
kv_a and its key root stores the window's FP8 keys in the index-K cache, which
this kernel's logits read. The roots (SGLang's
``Indexer._fused_q_prepare_and_store`` query half + DeepGEMM's
``fp8_paged_mqa_logits``):

- gate: weights_proj (BF16 [32, 6144]) in 16-row tasks (mma.sync on 8-token
  blocks) as FP32 partials of 8 K chunks; summed in chunk order and rounded to
  BF16 (the GEMM output).
- q: wq_b (BF16 [32 * 128, 2048]) as FP32 partials of 4 K chunks.
- query, per token: RoPE of each head's leading 64 dims, an FP8 scale per head
  (q_scale).
- logits, per work item (the window's own keys already in the cache, from the
  front): a page of 64 keys and one 2-row group while the pages' groups fit the tasks (short
  contexts), else a page and every group; a fixed number of tasks each looping
  over every logit_tasks-th item up to the last row's key count (the page
  table may be a CUDA graph's: the max context's pages): the FP8 scores of the
  page's keys against each group's heads (one MMA a group), then
  DeepGEMM's FP32 epilogue in its order: relu as (s + |s|), four FMA chains over
  the heads (h = 4 k + m, k ascending), (c0 + c2) + (c1 + c3), halved, times the
  key's scale.

Fed the kernel's FP8 queries, head weights and cache, DeepGEMM's
``fp8_paged_mqa_logits`` returns the same logits bit for bit. The split-K
partials are summed in a fixed order (no atomics): the outputs are run-to-run
deterministic.

``correctness_check()`` compares with the torch reference (``_setup``) at the
served window, each rank on its own copy; ``main()`` runs it, then times the
kernel with cold weights::

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/glm5_3_tp4/glm5_3_indexer_tp4.py [--check]
"""

from __future__ import annotations

import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.glm5_3_tp4 import _setup
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import (
    rope_interleaved,
)
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The GEMMs' operands ride the TMA ring; every other memory op is a pointer
# access (``mk_config``).
RING_LOADS = ("kg_w", "x_chunked", "qb_w", "q_lora_chunked")

CONFIG = {
    # The loops without a block size, in loop order: the gate's rows (kg_t)
    # and K steps (kg_k), q's rows (qb_t) and K steps (qb_k).
    "block_sizes": [8, 256, 16, 128],
    "num_warps": 4,
    "pid_type": "persistent_blocked",
    "cross_loop_pipeline": "dynamic",
    "num_sm_multiplier": 1,
    "num_stages": 4,
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the ring's indexing and warp specialization (the roots
    whose dots read a ``RING_LOADS`` operand) derived from ``bound``."""
    return helion.Config(**CONFIG, **ring_config_fields(bound, RING_LOADS))


def page_logits(pos, keys, kscale, row_q, row_w, logits, first_group=0):
    """The logits of a page of 64 keys at positions ``pos`` (``keys`` FP8, scales
    ``kscale``) into ``logits``: each 2-row group's FP8 scores and DeepGEMM's
    epilogue (relu as s + |s|, four FMA chains over h = 4 k + m, (c0 + c2) +
    (c1 + c3), halved, times the key's scale). Flash's pooled indexer
    (``glm5_3_flash_tp4.mla_frontidx_tp4``) shares it."""
    page = 64
    kk = hl.arange(8)
    for g in hl.static_range(len(row_q)):
        group_rows = (first_group + g) * 2 + hl.arange(2)
        s = hl.dot(keys, row_q[g].T, out_dtype=torch.float32)
        r = (s + torch.abs(s)).reshape(page, 2, 8, 4)
        c = hl.zeros([page, 2, 4], dtype=torch.float32)
        for k in hl.static_range(8):
            rk = torch.sum(torch.where(kk[None, None, :, None] == k, r, 0.0), dim=2)
            wk = torch.sum(torch.where(kk[None, :, None] == k, row_w[g], 0.0), dim=1)
            c = c + rk * wk[None, :, :]
        pair = torch.sum(c.reshape(page, 2, 2, 2), dim=2)
        out = torch.sum(pair, dim=2) * 0.5 * kscale[:, None]
        hl.store(logits, [group_rows[:, None], pos[None, :]], out.T)


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_indexer_tp4(
    x,  # [T, 6144] bf16: the layer's input RMSNorm output
    q_lora,  # [T, 2048] bf16
    wgate,  # [32, 6144] bf16: weights_proj
    wq_b,  # [4096, 2048] bf16: per head 128 rows (rope 64 | nope 64)
    cos_sin,  # [max_position, 64] f32: cos (32) | sin (32)
    positions,  # [T] int64
    cache_keys,  # [pages, 66, 128] e4m3: the index-K cache's keys (rows 0-63)
    cache_scales,  # [pages, 2112] f32: the same cache's key scales (2048 + j)
    page_table,  # [W] int32: the request's pages
    lengths,  # [T] int32: row i's key count (context + window up to row i)
    weight_scale: float,  # softmax_scale * heads ** -0.5
):
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(q_lora.size())
    hl.specialize(q_lora.stride())
    hl.specialize(wgate.size())
    hl.specialize(wgate.stride())
    hl.specialize(wq_b.size())
    hl.specialize(wq_b.stride())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(cache_keys.stride())
    hl.specialize(cache_scales.stride())
    hl.specialize(page_table.size())
    hl.specialize(lengths.size())

    rows, hidden = x.shape
    q_lora_n = q_lora.size(1)
    gate_rows = wgate.size(0)
    heads = 32
    head_dim = wq_b.size(0) // heads
    pages_w = page_table.size(0)
    assert rows <= 8 and head_dim == 128 and gate_rows == heads
    dev = x.device
    # Literals: a module-level int reaches the kernel as a runtime scalar.
    page = 64
    g_chunks = 8
    g_chunk_k = hidden // g_chunks
    x_chunked = x.view(rows, g_chunks, g_chunk_k)
    kg_w = wgate.view(gate_rows, g_chunks, g_chunk_k)
    # (8 rows: the logits' 2-row groups read the padding row of an odd window;
    # its logits are never read back.)
    g_parts = torch.empty((g_chunks, 8, gate_rows), dtype=torch.float32, device=dev)
    b_chunks = 4
    b_chunk_k = q_lora_n // b_chunks
    q_lora_chunked = q_lora.view(rows, b_chunks, b_chunk_k)
    qb_w = wq_b.view(heads * head_dim, b_chunks, b_chunk_k)
    q_parts = torch.empty(
        (b_chunks, rows, heads * head_dim), dtype=torch.float32, device=dev
    )
    q_parts_heads = q_parts.view(b_chunks, rows, heads, head_dim)
    # The queries, head weights and logits in 8 rows, the logits in groups of 2
    # rows (a [keys, 2 * heads] MMA and its epilogue each: power-of-two shapes
    # whatever the row count); rows past ``rows`` are never written nor read
    # back (callers take the first rows). (Arithmetic on the specialized rows.)
    row_groups = (rows + 1) // 2
    rows_pad = 8
    q8 = torch.empty((rows_pad, heads, head_dim), dtype=torch.float8_e4m3fn, device=dev)
    q8_rows = q8.view(rows_pad * heads, head_dim)
    q_scale = torch.empty((rows_pad, heads), dtype=torch.float32, device=dev)
    logits = torch.empty((rows_pad, pages_w * page), dtype=torch.float32, device=dev)
    # Logits tasks: each takes the pages s, s + logit_tasks, ... of the rows'
    # keys (the page table may be far wider, e.g. a CUDA graph's max context).
    # 148: at most one per worker of a B200 (148 SMs; a GB300 runs 152 workers,
    # 4 of them without one). Measured against 128 tasks (an earlier variant,
    # with other changes), not against 152.
    logit_tasks = min(pages_w, 148)

    # wq_b (and weights_proj) toward L2 before the grid wait (pre-wait loops:
    # they stream under the front's tail, as sgl-nvidia-mega's IndexerQProj
    # stages wq_b ahead of its grid wait); the q and gate tasks then read their
    # slabs from L2.
    for pw_qb_n, pw_qb_c in hl.tile([heads * head_dim, b_chunks], block_size=[128, 1]):
        hl.prefetch(qb_w, [pw_qb_n, pw_qb_c.begin, slice(None)])
    for pw_kg_n, pw_kg_c in hl.tile([gate_rows, g_chunks], block_size=[16, 1]):
        hl.prefetch(kg_w, [pw_kg_n, pw_kg_c.begin, slice(None)])
    hl.pdl_wait()
    hl.prefetch_code()

    # gate: FP32 partials of the K chunks.
    for kg_n, kg_c, kg_t in hl.tile(
        [gate_rows, g_chunks, rows], block_size=[16, 1, None]
    ):
        kg_acc = hl.zeros([kg_n, kg_t], dtype=torch.float32)
        for kg_k in hl.tile(g_chunk_k):
            kg_acc = hl.dot(
                kg_w[kg_n, kg_c.begin, kg_k],
                x_chunked[kg_t, kg_c.begin, kg_k].T,
                acc=kg_acc,
            )
        g_parts[kg_c.begin, kg_t, kg_n] = kg_acc.T

    # q: FP32 partials of the K chunks.
    for qb_n, qb_c, qb_t in hl.tile(
        [heads * head_dim, b_chunks, rows], block_size=[128, 1, None]
    ):
        qb_acc = hl.zeros([qb_n, qb_t], dtype=torch.float32)
        for qb_k in hl.tile(b_chunk_k):
            qb_acc = hl.dot(
                qb_w[qb_n, qb_c.begin, qb_k],
                q_lora_chunked[qb_t, qb_c.begin, qb_k].T,
                acc=qb_acc,
            )
        q_parts[qb_c.begin, qb_t, qb_n] = qb_acc.T

    # The queries per (token, 8 heads): RoPE, FP8 per head and its scale.
    for qp_t, qp_h in hl.tile([rows, heads], block_size=[1, 8]):
        qp_token = qp_t.begin
        qp_pos = positions[qp_token]
        qp_cos = cos_sin[qp_pos, :32]
        qp_sin = cos_sin[qp_pos, 32:]
        qp_lo = torch.sum(q_parts_heads[:, qp_token, qp_h, :64], dim=0)
        qp_hi = torch.sum(q_parts_heads[:, qp_token, qp_h, 64:], dim=0)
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

    hl.pdl_launch_dependents()
    # Logits per page: the page's keys (the window's stored by the front)
    # against every row's heads, DeepGEMM's epilogue. Rows see increasing key
    # counts: the last row's bounds the pages. A task takes the pages w, w +
    # logit_tasks, ...
    # Work items: (page, row group) while the pages' groups fit the tasks
    # (short contexts: more tasks, a shorter chain each), else whole pages; a
    # task takes the items w, w + logit_tasks, ...
    for lg_w in hl.tile(logit_tasks, block_size=1):
        lg_len = lengths[rows - 1]
        lg_pages = (lg_len + page - 1) // page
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
                # The group's head weights: gate (the gate root's K chunks in
                # chunk order, BF16) * softmax_scale * heads^-0.5 * q_scale
                # (here, not in the query root: its tasks wait for q alone).
                lg_gate = g_parts[0, lg_rows, :heads]
                for lg_c in hl.static_range(1, g_chunks):
                    lg_gate = lg_gate + g_parts[lg_c, lg_rows, :heads]
                lg_wts = (
                    lg_gate.to(torch.bfloat16).to(torch.float32)
                    * weight_scale
                    * q_scale[lg_rows, :]
                )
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
    """``glm5_3_indexer_tp4`` compiled for ``args`` with ``mk_config`` (once per
    binding)."""
    return compiled(glm5_3_indexer_tp4, mk_config, args)


# The served verify window (EAGLE 5/1/6; the MTP draft extend's is 6 too).
TOKENS = (6,)


def front_side(inp: dict, w: dict) -> None:
    """The attention front's part of the indexer (reference arithmetic): the
    window's FP8 keys and scales into ``inp``'s cache at its slots."""
    k8, k_scale, _ = _setup.indexer_key_reference(
        inp["x"], inp["positions"], inp["cos_sin"], w
    )
    keys, scales = _setup.cache_views(inp["cache"])
    slot = inp["cache_slot"]
    keys[slot // 64, slot % 64] = k8
    scales[slot // 64, 32 * 64 + slot % 64] = k_scale


def gate_weight(w: dict) -> torch.Tensor:
    """weights_proj (BF16 [32, hidden]) of ``indexer_weights``' [wk |
    weights_proj | zero rows]."""
    return w["wkw"][128:160].contiguous()


def _args(inp: dict, w: dict):
    keys, scales = _setup.cache_views(inp["cache"])
    return (
        inp["x"],
        inp["q_lora"],
        gate_weight(w),
        w["wq_b"],
        inp["cos_sin"],
        inp["positions"],
        keys,
        scales,
        inp["page_table"],
        inp["lengths"],
        _setup.INDEXER_WEIGHT_SCALE,
    )


# A served CUDA graph's page-table width (SGLang's DSA real_page_table: the max
# context's 64-key pages).
WIDE_PAGES = 3170


def _wide(inp: dict, width: int) -> dict:
    """``inp`` with its page table padded to ``width`` entries (page 0 past the
    request's pages, as a graph's stale rows)."""
    if not width:
        return inp
    pt = inp["page_table"]
    pad = torch.zeros(width - pt.numel(), dtype=pt.dtype, device=pt.device)
    return dict(inp, page_table=torch.cat([pt, pad]))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """Against ``_setup.indexer_reference`` at the served window (the cache as
    the front leaves it: ``front_side``), for a short context
    (one page short of the top-k) and a long one: the FP8 queries and head
    weights within 2e-2 relative RMS, each row's logits over its keys within
    1e-2, and a second launch bitwise equal; the long context also with the page
    table padded to a CUDA graph's width (the served one's: the max context's
    pages). The keys are the front's check."""
    rank = group.rank()
    w = _setup.indexer_weights(seed=5)
    ok = True
    for tokens in TOKENS:
        for context, width in ((1980, 0), (8000, 0), (8000, WIDE_PAGES)):
            inp = _wide(
                _setup.indexer_inputs(tokens, context, seed=11 + context), width
            )
            ref = _setup.indexer_reference(inp, w)
            front_side(inp, w)
            args = _args(inp, w)
            out = compile_kernel(args)(*args)
            torch.cuda.synchronize()
            rows = []
            ok &= report(
                rows, "queries (FP8)", out[1][:tokens].float(), ref["q8"].float(), 2e-2
            )
            # The head weights from the kernel's query scales (it forms them
            # with the logits).
            ok &= report(
                rows,
                "head weights",
                ref["gates"].float() * _setup.INDEXER_WEIGHT_SCALE * out[2][:tokens],
                ref["weights"],
                2e-2,
            )
            # Each row's logits over its own keys (the reference covers the
            # request's pages only).
            valid = [int(n) for n in inp["lengths"]]
            got = torch.cat([out[0][i, :n] for i, n in enumerate(valid)])
            exp = torch.cat([ref["logits"][i, :n] for i, n in enumerate(valid)])
            ok &= report(rows, "logits", got, exp, 1e-2)
            args = _args(inp, w)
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
    verdict(ok, group, "glm5_3_indexer_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    """Cold-weight timing at the served window: ``LAYERS`` weight copies (default
    8) back to back, ``REPS`` times (default 4) in one CUDA graph; ``CONTEXT``
    keys (8192), the page table a served graph's width."""
    rank = group.rank()
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    context = int(os.environ.get("CONTEXT", "8192"))
    results = {}
    for tokens in TOKENS:
        args = []
        for i in range(layers):
            inp = _wide(_setup.indexer_inputs(tokens, context, seed=i), WIDE_PAGES)
            w = _setup.indexer_weights(seed=100 + i)
            front_side(inp, w)
            args.append(_args(inp, w))

        def step(args=args) -> None:
            for a in args:
                compile_kernel(a)(*a)

        median, minimum = graph_time(step, layers, reps)
        if verbose:
            say(
                f"rank{rank} T={tokens} context={context} us/launch med {median:.2f} "
                f"min {minimum:.2f}"
            )
        results[tokens] = {"latency_us": median, "min_latency_us": minimum}
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    """The check on every rank, then the cold-weight timing (``check_only``:
    the check alone)."""
    return run_main(
        "glm5_3_indexer_tp4", correctness_check, benchmark, verbose, check_only
    )


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
