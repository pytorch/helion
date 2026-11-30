"""Assemble glm5_3_moe_front_tp4.py: glm5_3_moe_tp4's kernel body, then the front's roots (replicated q_a)."""
import re, sys
D = "/home/eche/local/fin/par/glm8moe/wt/pretuned_kernels/megakernels/glm5_3_tp4/"
moe = open(D + "glm5_3_moe_tp4.py").read().split("\n")
# kernel body: from the signature's arg list to the line before "    return ("
start = next(i for i, l in enumerate(moe) if l.startswith("def glm5_3_moe_tp4("))
ret = next(i for i, l in enumerate(moe) if i > start and l.startswith("    return ("))
sig_end = next(i for i in range(start, ret) if moe[i].startswith("):"))
args = moe[start + 1 : sig_end]
body = moe[sig_end + 1 : ret]
assert args[-1].strip().startswith("group_name")
args = args[:-1]
text = "\n".join(body)
# One PDL trigger: the front's (before its absorb), which the next launch (the attention) waits for.
text = text.replace("    hl.pdl_launch_dependents()\n", "", 1)
assert "pdl_launch_dependents" not in text
HEAD = '''# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""GLM-5.3 (GlmMoeDsa) MoE + the next layer's attention front as one persistent
Gluon megakernel, for a TP8 speculative-verify window (T <= 8 tokens).

``glm5_3_moe_tp4``'s roots (router, quant, routing, shared expert, routed W13 /
W2, combine, all-reduce with the residual, the next layer's input RMSNorm),
then ``glm5_3_attn_front_tp4``'s roots on the norm's output, every q_a row on
this rank (TP8's replicated form: no q_a exchange across trays): q_a, kv_a |
k_pe, the q norm, q_b, the W_UK absorption, q RoPE and the window's cache rows.
The front's weight steps share the MoE's ring and stream ahead of the norm;
its q_a / kv_a K chunks (1024) are the norm's tiles, one to one.

FUSION PROBE (eche/par/glm8-fuse-ft): the MoE body is ``glm5_3_moe_tp4``'s,
repeated (a Helion K loop stays in its kernel); the front's task bodies are
``glm5_3_attn_front_tp4``'s helpers.
"""

from __future__ import annotations

import dataclasses
import operator
import os
import sys
from typing import Any

from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import run_main
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import FP4_MAX
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import expert_of
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import fp4_nibble
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_attn_front_tp4 as front
from pretuned_kernels.megakernels.glm5_3_tp4 import glm5_3_moe_tp4 as moe
from pretuned_kernels.megakernels.glm5_3_tp4._setup import NORM_EPS
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_absorb_q
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_absorb_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_kv_a_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_kv_cache
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_a_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_b_store
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_norm_replicated
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_attn_front_tp4 import front_q_rope
from pretuned_kernels.megakernels.glm5_3_tp4.glm5_3_moe_tp4 import _route
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import pick_bits
import torch
import torch.distributed as dist

import helion
import helion.language as hl

# The front's tensors (its prologue's host names): their ring loads are TMA,
# every other access a pointer; the MoE's keep ``glm5_3_moe_tp4``'s indexing.
FRONT_TENSORS = frozenset(
    {
        "qa_w",
        "x_qa_chunked",
        "kv_w",
        "x_chunked",
        "qa_parts",
        "kv_parts",
        "q_a_norm",
        "q_lora",
        "q_lora_chunked",
        "qb_w",
        "qb_parts",
        "w_uk",
        "q8",
        "positions",
        "cos_sin",
        "cache_loc",
        "kv_a_norm",
        "kv_cache",
    }
)
CONFIG = {
    **moe.CONFIG,
    "block_sizes": moe.CONFIG["block_sizes"] + front.CONFIG["block_sizes"],
}


def mk_config(bound) -> helion.Config:
    """The MoE's indexing, warp specialization and DSMEM for its roots, the
    front's ring fields for its own, and the front's q_b tail."""
    spec = bound.config_spec
    facts = spec.memory_op_facts
    count = len(spec.default_config().config["indexing"])
    ring = ring_config_fields(bound, front.RING_LOADS)
    indexing = list(ring["indexing"])
    for fact in facts:
        if fact.tensor_name not in FRONT_TENSORS:
            indexing[fact.indexing_index] = (
                "pointer"
                if f"{fact.kind} {fact.tensor_name}" in moe.POINTER_ACCESSES
                else "tensor_descriptor"
            )
    assert len(indexing) == count
    graph = bound.host_function.device_ir.tile_dependency_graph
    tails = len(spec.cross_loop_tmem_prefetch)
    return helion.Config(
        **CONFIG,
        indexing=indexing,
        range_warp_specializes=[True] * len(spec.range_warp_specialize),
        cross_loop_dsmem=[
            load.tensor_name in moe.DSMEM_TENSORS
            for _, load in graph.dsmem_candidates
        ],
        # The front's q_b (the last candidate but the absorb's W_UK loop).
        cross_loop_tmem_prefetch=[False] * (tails - 2) + [True, False],
    )


@helion.kernel(
    static_shapes=False,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def glm5_3_moe_front_tp4(
'''
FARGS = '''    q_a,  # [2048, 6144] bf16: every q_a row (replicated)
    kv_a,  # [576, 6144] bf16: kv_a (512) | k_pe (64), replicated
    q_a_norm,  # [2048] bf16
    kv_a_norm,  # [512] bf16
    q_b,  # [heads * 256, 2048] bf16: per head nope (192) | pe (64)
    w_uk,  # [heads, 512, 192] bf16: W_UK per head (K contiguous)
    cos_sin,  # [max_position, 64] f32: cos (32) | sin (32)
    positions,  # [T] int64
    cache_loc,  # [T] int64: the window's MLA cache slots
    kv_cache,  # [slots, 576] e4m3: the next layer's raw MLA cache
    group_name: hl.ProcessGroupName,
):'''
FSPEC = '''    hl.specialize(q_a.size())
    hl.specialize(q_a.stride())
    hl.specialize(kv_a.size())
    hl.specialize(kv_a.stride())
    hl.specialize(q_a_norm.size())
    hl.specialize(kv_a_norm.size())
    hl.specialize(q_b.size())
    hl.specialize(q_b.stride())
    hl.specialize(w_uk.size())
    hl.specialize(w_uk.stride())
    hl.specialize(cos_sin.stride())
    hl.specialize(positions.size())
    hl.specialize(cache_loc.size())
    hl.specialize(kv_cache.stride())
'''
# The front's prologue after the MoE's (its host tensors), before the MoE's first root.
FPRO = '''
    # The front's prologue (``glm5_3_attn_front_tp4``'s host names): its input
    # is the norm's output.
    q_lora_n = q_a_norm.size(0)
    kv_lora = kv_a_norm.size(0)
    heads, _, nope = w_uk.shape
    qk_head = q_b.size(0) // heads
    rope = qk_head - nope
    assert q_a.size(0) == q_lora_n
    assert heads in (8, 16) and kv_lora == 512 and nope == 192 and rope == 64
    eps = 1e-5
    a_chunks = 6
    a_chunk_k = hidden // a_chunks
    x_chunked = output.view(rows, a_chunks, a_chunk_k)
    qa_chunks = a_chunks
    qa_chunk_k = a_chunk_k
    x_qa_chunked = x_chunked
    qa_w = q_a.view(q_lora_n, qa_chunks, qa_chunk_k)
    kv_n = kv_lora + rope
    kv_w = kv_a.view(kv_n, a_chunks, a_chunk_k)
    qa_parts = torch.empty(
        (qa_chunks, rows, q_lora_n), dtype=torch.float32, device=w2.device
    )
    kv_parts = torch.empty((a_chunks, rows, kv_n), dtype=torch.float32, device=w2.device)
    q_lora = torch.empty((rows, q_lora_n), dtype=torch.bfloat16, device=w2.device)
    b_chunks = 4
    b_chunk_k = q_lora_n // b_chunks
    q_lora_chunked = q_lora.view(rows, b_chunks, b_chunk_k)
    qb_w = q_b.view(heads * qk_head, b_chunks, b_chunk_k)
    qb_parts = torch.empty(
        (b_chunks, rows, heads, qk_head), dtype=torch.float32, device=w2.device
    )
    q8 = torch.empty(
        (rows, heads, kv_lora + rope), dtype=torch.float8_e4m3fn, device=w2.device
    )
'''
FROOTS = '''
    # The front: q_a rows, FP32 partials of the norm's 1024-column tiles.
    for qa_n, qa_c, qa_t in hl.tile(
        [q_lora_n, qa_chunks, rows], block_size=[128, 1, None]
    ):
        # The task's weight slab toward L2 ahead of the norm (the ring holds
        # only its first steps): it streams under the MoE's tail.
        hl.prefetch(qa_w, [qa_n, qa_c.begin, slice(None)])
        qa_acc = hl.zeros([qa_n, qa_t], dtype=torch.float32)
        for qa_k in hl.tile(qa_chunk_k):
            qa_acc = hl.dot(
                qa_w[qa_n, qa_c.begin, qa_k],
                x_qa_chunked[qa_t, qa_c.begin, qa_k].T,
                acc=qa_acc,
            )
        front_q_a_store(qa_parts, qa_n, qa_c, qa_t, qa_acc)

    # kv_a | k_pe rows.
    for kv_r, kv_c, kv_t in hl.tile([kv_n, a_chunks, rows], block_size=[64, 1, None]):
        hl.prefetch(kv_w, [kv_r, kv_c.begin, slice(None)])
        kv_acc = hl.zeros([kv_r, kv_t], dtype=torch.float32)
        for kv_k in hl.tile(a_chunk_k):
            kv_acc = hl.dot(
                kv_w[kv_r, kv_c.begin, kv_k],
                x_chunked[kv_t, kv_c.begin, kv_k].T,
                acc=kv_acc,
            )
        front_kv_a_store(kv_parts, kv_r, kv_c, kv_t, kv_acc)

    # q norm per token: q_lora, the indexer's input.
    for ql_t in hl.tile(rows, block_size=1):
        front_q_norm_replicated(qa_parts, qa_chunks, q_a_norm, q_lora, q_lora_n, eps, ql_t)

    # q_b: FP32 partials of 4 K chunks of q_lora.
    for qb_c, qb_n, qb_t in hl.tile(
        [b_chunks, heads * qk_head, rows], block_size=[1, 128, None]
    ):
        hl.prefetch(qb_w, [qb_n, qb_c.begin, slice(None)])
        qb_acc = hl.zeros([qb_n, qb_t], dtype=torch.float32)
        for qb_k in hl.tile(b_chunk_k):
            qb_acc = hl.dot(
                qb_w[qb_n, qb_c.begin, qb_k],
                q_lora_chunked[qb_t, qb_c.begin, qb_k].T,
                acc=qb_acc,
            )
        front_q_b_store(qb_parts, qk_head, qb_c, qb_n, qb_t, qb_acc)

    hl.pdl_launch_dependents()
    # Absorb per (head, 128 latent rows): W_UK over the head's BF16 nope dims.
    for ab_h, ab_l, ab_t in hl.tile([heads, kv_lora, rows], block_size=[1, 128, None]):
        ab_acc = hl.zeros([ab_l, ab_t], dtype=torch.float32)
        for ab_k in hl.tile(nope):
            ab_q = front_absorb_q(qb_parts, b_chunks, ab_h, ab_t, ab_k)
            ab_acc = hl.dot(
                w_uk[ab_h.begin, ab_l, ab_k], ab_q.to(torch.bfloat16).T, acc=ab_acc
            )
        front_absorb_store(q8, ab_h, ab_l, ab_t, ab_acc)

    # q rope per token.
    for qr_t in hl.tile(rows, block_size=1):
        front_q_rope(qb_parts, b_chunks, nope, rope, kv_lora, positions, cos_sin, q8, qr_t)

    # kv per token into the cache slot.
    for kc_t in hl.tile(rows, block_size=1):
        front_kv_cache(
            kv_parts, a_chunks, kv_lora, rope, eps, kv_a_norm, positions, cache_loc,
            cos_sin, kv_cache, kc_t,
        )
'''
# insert spec lines after the MoE's top_k specialize; the prologue before the PDL wait
anchor = "    top_k = hl.specialize(top_k)\n"
assert anchor in text
text = text.replace(anchor, anchor + FSPEC, 1)
anchor = "    # Programmatic dependent launch: wait for the previous kernel at entry.\n"
assert anchor in text
text = text.replace(anchor, FPRO.lstrip("\n") + "\n" + anchor, 1)
RET = '''    return (
        output,
        residual_output,
        router_logits,
        topk_weights,
        topk_ids,
        q_lora,
        q8,
    )


def compile_kernel(args: tuple):
    """``glm5_3_moe_front_tp4`` compiled for ``args`` with ``mk_config``."""
    return compiled(glm5_3_moe_front_tp4, mk_config, args)
'''
out = HEAD + "\n".join(args) + "\n" + FARGS + "\n" + text + "\n" + FROOTS + RET
open(sys.argv[1], "w").write(out)
