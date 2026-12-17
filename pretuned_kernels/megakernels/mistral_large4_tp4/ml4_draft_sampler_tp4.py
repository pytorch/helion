# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Mistral-Large-4's DSpark draft proposal at TP4 as one Helion megakernel launch
per draft block: the draft LM head over this rank's vocab shard (softcapped base
logits), the RNN Markov head's chain of ``S`` steps, the argmax / Gumbel-max pick of
each step's token across the ranks, and the kept step logits (sampled rows only).

Stock (SGLang's folded proposal, ``DsparkDraftSampler``: ``compute_base_logits`` +
``draft_markov_block`` with ``RNNHead``): the LM head GEMM on the shard, the NCCL
all-gather of the base logits, the softcap; then per step the joint projection over
``[state | markov_w1[prev] | hidden]``, the replicated ``markov_w2`` GEMV over the
whole vocab, and the sample kernels. Here the bias GEMV and the pick stay on the
rank's vocab shard and only one (score, id) word per request row and step crosses
the ranks.

Roots (rank r; R requests, S steps, rows = R S; L the Markov rank):

    H    joint projection's hidden columns, 64 outputs x K chunk -> FP32 parts [3L / 64 x KS]
    E_s  64 outputs of a gate (g / c: E_s gc; o: E_s o) over [state_s | w1[prev]]:
         gc -> pre-activations, o -> latent tanh(o)                             [L / 64 x (2 | 1)]
    U_s  the next state from the g / c pre-activations                         [L / 128]
    G    LM head 64 vocab rows x every row -> softcapped BF16 base logits      [V / W / 64]
    B_s  BV vocab rows: markov_w2 bias + base -> step logits (kept rows: symm),
         per request row the block's best key and its first id                 [V / W / BV]
    R_s  this rank's best key and id per request row (symm)                    [R]
    F_s  every rank's best -> the step's token                                 [R]
    A    every peer's kept step logits -> the full-vocab step logits          [R x S x V / W / 2048]

Numerics follow SGLang's BF16 roundings: the LM head and the joint projection round
their FP32 sums to BF16 once (here the joint projection's three column groups are
summed in FP32 first), every elementwise op of the head rounds to BF16, the bias to
BF16 and the step logits to BF16 (the step dtype). Temperature rows pick
``argmax(logit / T - log(-log1p(-u)))`` with Philox uniforms ``u`` (Helion's stream
keyed by SGLang's draft noise key and block counter, not SGLang's counters).

Calls and graph replays must occur in identical collective order across ranks on one
ordered CUDA stream.
"""

from __future__ import annotations

import dataclasses
import functools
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
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import helion
import helion.language as hl

HIDDEN = 6144
VOCAB = 204800
RANK_L = 512  # markov_rank
STEPS = 3  # gamma
SOFTCAP = 30.0
# the joint projection's hidden columns in K chunks (H: 24 x KS tasks)
H_CHUNKS = 4
B_BLOCK = 128
INT_MAX = 2**31 - 1

# block_sizes entries of the row tiles (H, G); the others are request tiles
ROW_TILES = (2, 7)

GATHER_LOADS = ()
RING_LOADS = (
    "w",
    "x",
    "wjh",
    "x_chunked",
    "wjh_chunked",
    "w2",
    "wje",
    "wjs",
    "embw",
    "state",
    "lat",
)


def _philox_asm(rounds: int = 10) -> str:
    """PTX of Triton's ``tl.philox`` (Philox4x32, ``rounds`` rounds) on counters
    ($4..$7) and key words ($8, $9), each output word ($0..$3) as SGLang's draft noise
    maps it to a uniform: (float(word) + 0.5) * 2**-32."""
    body = [
        ".reg .u32 c0, c1, c2, c3, k0, k1, h0, h2;",
        ".reg .f32 f;",
        "mov.b32 c0, $4; mov.b32 c1, $5; mov.b32 c2, $6; mov.b32 c3, $7;",
        "mov.b32 k0, $8; mov.b32 k1, $9;",
    ]
    for _ in range(rounds):
        body += [
            "mul.hi.u32 h0, c2, 0xCD9E8D57;",
            "mul.hi.u32 h2, c0, 0xD2511F53;",
            "xor.b32 h2, h2, c3; xor.b32 h2, h2, k1;",
            "mul.lo.u32 c3, c0, 0xD2511F53;",
            "xor.b32 h0, h0, c1; xor.b32 h0, h0, k0;",
            "mul.lo.u32 c1, c2, 0xCD9E8D57;",
            "mov.b32 c0, h0; mov.b32 c2, h2;",
            "add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;",
        ]
    for i, c in enumerate(("c0", "c1", "c2", "c3")):
        body += [
            f"cvt.rn.f32.u32 f, {c};",
            "add.rn.f32 f, f, 0f3F000000;",
            f"mul.rn.f32 ${i}, f, 0f2F800000;",
        ]
    return "{ " + " ".join(body) + " }"


PHILOX_ASM = _philox_asm()


def draft_uniform(seed_lo, seed_hi, token, row, step, offset) -> torch.Tensor:
    """SGLang's draft noise uniform of each (row, vocab id) at ``step``
    (``markov_sample.py``: one Philox call per 4 ids, word id % 4 of id // 4)."""
    words = hl.inline_asm_elementwise(
        PHILOX_ASM,
        "=f,=f,=f,=f,r,r,r,r,r,r",
        [token // 4, row, step, offset, seed_lo, seed_hi],
        dtype=(torch.float32, torch.float32, torch.float32, torch.float32),
        is_pure=True,
        pack=1,
    )
    lane = token % 4
    return torch.where(
        lane == 0,
        words[0],
        torch.where(lane == 1, words[1], torch.where(lane == 2, words[2], words[3])),
    )


def ml4_draft_sampler(
    x: torch.Tensor,  # [R S, K] bf16: the draft's hidden rows (request-major)
    w: torch.Tensor,  # [V / W, K] bf16: this rank's LM head shard
    wjh: torch.Tensor,  # [3L, K] bf16: joint_proj.weight's hidden columns
    wjs: torch.Tensor,  # [3, L, L] bf16: its state columns
    wje: torch.Tensor,  # [3, L, L] bf16: its previous-embedding columns
    jb: torch.Tensor,  # [3, L] bf16: joint_proj.bias
    w1: torch.Tensor,  # [V, L] bf16: markov_w1
    w2: torch.Tensor,  # [V / W, L] bf16: this rank's markov_w2 rows
    anchor: torch.Tensor,  # [R] int64: the block anchors
    temps: torch.Tensor,  # [R] fp32: step temperatures (0: argmax)
    seed: torch.Tensor,  # [2] int32: the draft noise key's low and high words
    noise_off: torch.Tensor,  # [1] int64: the block's noise counter
    base: torch.Tensor,  # [R, S, V / W] bf16: softcapped base logits (workspace)
    hparts: torch.Tensor,  # [KS, R, S, 3, L] fp32: H's K-chunk parts (workspace)
    state: torch.Tensor,  # [S, R, L] bf16: state_s (state[0] zeros, never written)
    gc: torch.Tensor,  # [S, R, 2, L] fp32: g / c pre-activations, BF16-rounded
    lat: torch.Tensor,  # [S, R, L] bf16: the steps' latents tanh(o)
    embw: torch.Tensor,  # [S, R, L] bf16: markov_w1 rows of the steps' previous tokens
    pre: torch.Tensor,  # [S, R, 3, L] fp32: the joint projection's state + hidden + bias terms
    bmax: torch.Tensor,  # [S, R, V / W / BV] fp32: B's block best keys
    barg: torch.Tensor,  # [S, R, V / W / BV] int32: their first ids (global vocab)
    cmax: torch.Tensor,  # [S, R] fp32 symm: this rank's best key per step
    carg: torch.Tensor,  # [S, R] int32 symm: its id
    tok: torch.Tensor,  # [S, R] int64: the steps' tokens (workspace)
    kept: torch.Tensor,  # [R, S, V / W] bf16 symm: this rank's kept step logits
    tokens: torch.Tensor,  # [R, S] int64: the drafted tokens (out)
    step_logits: torch.Tensor,  # [R, S, W, V / W] bf16: kept step logits (out)
    group_name: hl.ProcessGroupName,
    rank: hl.constexpr,
    world: hl.constexpr,
) -> torch.Tensor:
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(w.size())
    hl.specialize(w.stride())
    hl.specialize(wjh.size())
    hl.specialize(wjh.stride())
    hl.specialize(wjs.size())
    hl.specialize(wjs.stride())
    hl.specialize(wje.size())
    hl.specialize(wje.stride())
    hl.specialize(jb.size())
    hl.specialize(jb.stride())
    hl.specialize(w1.size())
    hl.specialize(w1.stride())
    hl.specialize(w2.size())
    hl.specialize(w2.stride())
    hl.specialize(anchor.size())
    hl.specialize(temps.size())
    hl.specialize(seed.size())
    hl.specialize(noise_off.size())
    hl.specialize(base.size())
    hl.specialize(base.stride())
    hl.specialize(hparts.size())
    hl.specialize(hparts.stride())
    hl.specialize(state.size())
    hl.specialize(state.stride())
    hl.specialize(gc.size())
    hl.specialize(gc.stride())
    hl.specialize(lat.size())
    hl.specialize(lat.stride())
    hl.specialize(embw.size())
    hl.specialize(embw.stride())
    hl.specialize(pre.size())
    hl.specialize(pre.stride())
    hl.specialize(bmax.size())
    hl.specialize(bmax.stride())
    hl.specialize(barg.size())
    hl.specialize(barg.stride())
    hl.specialize(cmax.size())
    hl.specialize(carg.size())
    hl.specialize(tok.size())
    hl.specialize(kept.size())
    hl.specialize(kept.stride())
    hl.specialize(tokens.size())
    hl.specialize(tokens.stride())
    hl.specialize(step_logits.size())
    hl.specialize(step_logits.stride())

    requests = anchor.size(0)
    steps = base.size(1)
    vocab = w.size(0)
    hidden = x.size(1)
    rank_l = w2.size(1)
    chunks = hparts.size(0)
    chunk_k = hidden // chunks
    k_blk = hl.register_block_size(hidden)
    hk_blk = hl.register_block_size(chunk_k)
    hp = hparts.view(chunks, requests * steps, 3 * rank_l)
    base_rows = base.view(requests * steps, vocab)
    remote_max = torch.ops.symm_mem.get_remote_tensors(cmax, group_name)
    remote_arg = torch.ops.symm_mem.get_remote_tensors(carg, group_name)
    remote_kept = torch.ops.symm_mem.get_remote_tensors(kept, group_name)

    hl.pdl_wait()

    # H. The joint projection's hidden term of every row (stock: part of the
    # per-step joint_proj GEMM), FP32 parts per K chunk.
    for h_n, h_c, h_t in hl.tile(
        [3 * rank_l, chunks, requests * steps], block_size=[64, 1, None]
    ):
        h_acc = hl.zeros([h_n, h_t], dtype=torch.float32)
        for h_k in hl.tile(
            h_c.begin * chunk_k, (h_c.begin + 1) * chunk_k, block_size=hk_blk
        ):
            h_acc = hl.dot(wjh[h_n, h_k], x[h_t, h_k].permute(1, 0), acc=h_acc)
        hp[h_c.begin, h_t, h_n] = h_acc.permute(1, 0)

    # X. The anchors' markov_w1 rows.
    for x_r in hl.tile(requests, block_size=1):
        x_tok = anchor[x_r].to(torch.int32)
        embw[0, x_r, :] = hl.load(w1, [x_tok[:, None], hl.arange(rank_l)[None, :]])

    # ---- step 0 (state 0: no state term; the anchors' embeddings)
    # E_0 gc. Gate / candidate pre-activations, BF16-rounded (joint_proj's output).
    for e_g, e_n, e_r in hl.tile([2, rank_l, requests], block_size=[1, 64, None]):
        e_acc = hl.zeros([e_n, e_r], dtype=torch.float32)
        for e_k in hl.tile(rank_l, block_size=128):
            e_emb = embw[0, e_r, e_k]
            e_acc = hl.dot(wje[e_g.begin, e_n, e_k], e_emb.permute(1, 0), acc=e_acc)
        e_h = hparts[0, e_r, 0, e_g.begin, e_n]
        for e_c in hl.static_range(1, chunks):
            e_h = e_h + hparts[e_c, e_r, 0, e_g.begin, e_n]
        e_u = e_acc.permute(1, 0) + e_h + jb[e_g.begin, e_n].to(torch.float32)[None, :]
        gc[0, e_r, e_g.begin, e_n] = e_u.to(torch.bfloat16).to(torch.float32)
    # E_0 o. The latent tanh(o), BF16.
    for o_n, o_r in hl.tile([rank_l, requests], block_size=[64, None]):
        o_acc = hl.zeros([o_n, o_r], dtype=torch.float32)
        for o_k in hl.tile(rank_l, block_size=128):
            o_emb = embw[0, o_r, o_k]
            o_acc = hl.dot(wje[2, o_n, o_k], o_emb.permute(1, 0), acc=o_acc)
        o_h = hparts[0, o_r, 0, 2, o_n]
        for o_c in hl.static_range(1, chunks):
            o_h = o_h + hparts[o_c, o_r, 0, 2, o_n]
        o_u = (o_acc.permute(1, 0) + o_h + jb[2, o_n].to(torch.float32)[None, :]).to(
            torch.bfloat16
        )
        lat[0, o_r, o_n] = torch.tanh(o_u.to(torch.float32)).to(torch.bfloat16)
    # U_0. state_1 = sigmoid(g) * 0 + (1 - sigmoid(g)) * tanh(c), each op in BF16.
    for u_r, u_j in hl.tile([requests, rank_l], block_size=[None, 128]):
        u_g = torch.sigmoid(gc[0, u_r, 0, u_j]).to(torch.bfloat16).to(torch.float32)
        u_c = torch.tanh(gc[0, u_r, 1, u_j]).to(torch.bfloat16).to(torch.float32)
        u_keep = (1.0 - u_g).to(torch.bfloat16).to(torch.float32)
        state[1, u_r, u_j] = (u_keep * u_c).to(torch.bfloat16)

    # P_1. Step 1's state term (state_1 is known long before step 0's token) with
    # the hidden term and the bias: the step's E roots add only the embedding term.
    for p1_g, p1_n, p1_r in hl.tile([3, rank_l, requests], block_size=[1, 64, None]):
        p1_acc = hl.zeros([p1_n, p1_r], dtype=torch.float32)
        for p1_k in hl.tile(rank_l, block_size=128):
            p1_acc = hl.dot(
                wjs[p1_g.begin, p1_n, p1_k],
                state[1, p1_r, p1_k].permute(1, 0),
                acc=p1_acc,
            )
        p1_h = hparts[0, p1_r, 1, p1_g.begin, p1_n]
        for p1_c in hl.static_range(1, chunks):
            p1_h = p1_h + hparts[p1_c, p1_r, 1, p1_g.begin, p1_n]
        pre[1, p1_r, p1_g.begin, p1_n] = (
            p1_acc.permute(1, 0)
            + p1_h
            + jb[p1_g.begin, p1_n].to(torch.float32)[None, :]
        )

    # G. The LM head GEMM on the shard (BF16 logits as stock's GEMM rounds them),
    # then the softcap tanh(l / cap) * cap, each op in BF16.
    for g_v, g_t in hl.tile([vocab, requests * steps], block_size=[64, None]):
        g_acc = hl.zeros([g_v, g_t], dtype=torch.float32)
        for g_k in hl.tile(hidden, block_size=k_blk):
            g_acc = hl.dot(w[g_v, g_k], x[g_t, g_k].permute(1, 0), acc=g_acc)
        g_l = g_acc.to(torch.bfloat16).to(torch.float32)
        g_q = (g_l / 30.0).to(torch.bfloat16).to(torch.float32)
        g_th = torch.tanh(g_q).to(torch.bfloat16).to(torch.float32)
        base_rows[g_t, g_v] = (g_th * 30.0).to(torch.bfloat16).permute(1, 0)

    # B_0. The bias (markov_w2 rows . latent, BF16) + base -> the BF16 step logits;
    # a sampled row's logits kept; per request row the block's best key and its
    # first id.
    for b_v, b_r in hl.tile([vocab, requests], block_size=[128, None]):
        b_acc = hl.zeros([b_v, b_r], dtype=torch.float32)
        for b_k in hl.tile(rank_l, block_size=64):
            b_acc = hl.dot(w2[b_v, b_k], lat[0, b_r, b_k].permute(1, 0), acc=b_acc)
        b_bias = b_acc.to(torch.bfloat16).to(torch.float32).permute(1, 0)
        b_val = (base[b_r, 0, b_v].to(torch.float32) + b_bias).to(torch.bfloat16)
        b_t = temps[b_r]
        b_sampled = b_t > 0.0
        hl.store(kept, [b_r, 0, b_v], b_val, extra_mask=b_sampled[:, None])
        b_id = rank * vocab + b_v.index
        b_f = b_val.to(torch.float32)
        # Philox uniforms only when the tile has a sampled row (Helion's Philox
        # is slow); argmax rows keep the logit. (The pick in both branches: Gluon
        # merges no values across them.)
        if torch.sum(b_sampled.to(torch.int32)) > 0:
            b_u = draft_uniform(
                seed[0],
                seed[1],
                b_id[None, :],
                b_r.index[:, None],
                b_id[None, :] * 0 + 0,
                noise_off[0].to(torch.int32),
            )
            b_key = torch.where(
                b_sampled[:, None],
                b_f / torch.where(b_sampled, b_t, 1.0)[:, None]
                - torch.log(-torch.log1p(-b_u)),
                b_f,
            )
            b_best = torch.amax(b_key, dim=1)
            bmax[0, b_r, b_v.id] = b_best
            barg[0, b_r, b_v.id] = torch.amin(
                torch.where(b_key == b_best[:, None], b_id[None, :], 2147483647),
                dim=1,
            )
        else:
            b_gbest = torch.amax(b_f, dim=1)
            bmax[0, b_r, b_v.id] = b_gbest
            barg[0, b_r, b_v.id] = torch.amin(
                torch.where(b_f == b_gbest[:, None], b_id[None, :], 2147483647),
                dim=1,
            )
    # R_0. This rank's best per request row.
    for r_r in hl.tile(requests, block_size=1):
        r_m = bmax[0, r_r, :]
        r_best = torch.amax(r_m, dim=1)
        cmax[0, r_r] = r_best
        carg[0, r_r] = torch.amin(
            torch.where(r_m == r_best[:, None], barg[0, r_r, :], 2147483647), dim=1
        )
    # F_0. Every rank's best in rank (= vocab id) order: the step's token.
    for f_r in hl.tile(requests, block_size=1):
        f_bests = [m[0, f_r] for m in remote_max]
        f_ids = [a[0, f_r] for a in remote_arg]
        f_top = f_bests[0]
        f_id = f_ids[0]
        for peer in hl.static_range(world):
            f_take = f_bests[peer] > f_top
            f_top = torch.where(f_take, f_bests[peer], f_top)
            f_id = torch.where(f_take, f_ids[peer], f_id)
        tok[0, f_r] = f_id.to(torch.int64)
        tokens[f_r, 0] = f_id.to(torch.int64)
        embw[1, f_r, :] = hl.load(
            w1, [f_id.to(torch.int32)[:, None], hl.arange(rank_l)[None, :]]
        )

    # ---- step 1
    for e1_g, e1_n, e1_r in hl.tile([2, rank_l, requests], block_size=[1, 64, None]):
        e1_acc = hl.zeros([e1_n, e1_r], dtype=torch.float32)
        for e1_k in hl.tile(rank_l, block_size=128):
            e1_emb = embw[1, e1_r, e1_k]
            e1_acc = hl.dot(
                wje[e1_g.begin, e1_n, e1_k], e1_emb.permute(1, 0), acc=e1_acc
            )
        e1_u = e1_acc.permute(1, 0) + pre[1, e1_r, e1_g.begin, e1_n]
        gc[1, e1_r, e1_g.begin, e1_n] = e1_u.to(torch.bfloat16).to(torch.float32)
    for o1_n, o1_r in hl.tile([rank_l, requests], block_size=[64, None]):
        o1_acc = hl.zeros([o1_n, o1_r], dtype=torch.float32)
        for o1_k in hl.tile(rank_l, block_size=128):
            o1_emb = embw[1, o1_r, o1_k]
            o1_acc = hl.dot(wje[2, o1_n, o1_k], o1_emb.permute(1, 0), acc=o1_acc)
        o1_u = (o1_acc.permute(1, 0) + pre[1, o1_r, 2, o1_n]).to(torch.bfloat16)
        lat[1, o1_r, o1_n] = torch.tanh(o1_u.to(torch.float32)).to(torch.bfloat16)
    # U_1. state_2 = g * state_1 + (1 - g) * tanh(c), each op in BF16.
    for u1_r, u1_j in hl.tile([requests, rank_l], block_size=[None, 128]):
        u1_g = torch.sigmoid(gc[1, u1_r, 0, u1_j]).to(torch.bfloat16).to(torch.float32)
        u1_c = torch.tanh(gc[1, u1_r, 1, u1_j]).to(torch.bfloat16).to(torch.float32)
        u1_keep = (1.0 - u1_g).to(torch.bfloat16).to(torch.float32)
        u1_old = (u1_g * state[1, u1_r, u1_j].to(torch.float32)).to(torch.bfloat16)
        u1_new = (u1_keep * u1_c).to(torch.bfloat16)
        state[2, u1_r, u1_j] = (u1_old.to(torch.float32) + u1_new.to(torch.float32)).to(
            torch.bfloat16
        )
    # P_2. Step 2's state, hidden and bias terms of o (during B_1).
    for p2_n, p2_r in hl.tile([rank_l, requests], block_size=[64, None]):
        p2_acc = hl.zeros([p2_n, p2_r], dtype=torch.float32)
        for p2_k in hl.tile(rank_l, block_size=128):
            p2_acc = hl.dot(
                wjs[2, p2_n, p2_k], state[2, p2_r, p2_k].permute(1, 0), acc=p2_acc
            )
        p2_h = hparts[0, p2_r, 2, 2, p2_n]
        for p2_c in hl.static_range(1, chunks):
            p2_h = p2_h + hparts[p2_c, p2_r, 2, 2, p2_n]
        pre[2, p2_r, 2, p2_n] = (
            p2_acc.permute(1, 0) + p2_h + jb[2, p2_n].to(torch.float32)[None, :]
        )
    for b1_v, b1_r in hl.tile([vocab, requests], block_size=[128, None]):
        b1_acc = hl.zeros([b1_v, b1_r], dtype=torch.float32)
        for b1_k in hl.tile(rank_l, block_size=64):
            b1_acc = hl.dot(
                w2[b1_v, b1_k], lat[1, b1_r, b1_k].permute(1, 0), acc=b1_acc
            )
        b1_bias = b1_acc.to(torch.bfloat16).to(torch.float32).permute(1, 0)
        b1_val = (base[b1_r, 1, b1_v].to(torch.float32) + b1_bias).to(torch.bfloat16)
        b1_t = temps[b1_r]
        b1_sampled = b1_t > 0.0
        hl.store(kept, [b1_r, 1, b1_v], b1_val, extra_mask=b1_sampled[:, None])
        b1_id = rank * vocab + b1_v.index
        b1_f = b1_val.to(torch.float32)
        # Philox uniforms only when the tile has a sampled row (Helion's Philox
        # is slow); argmax rows keep the logit. (The pick in both branches: Gluon
        # merges no values across them.)
        if torch.sum(b1_sampled.to(torch.int32)) > 0:
            b1_u = draft_uniform(
                seed[0],
                seed[1],
                b1_id[None, :],
                b1_r.index[:, None],
                b1_id[None, :] * 0 + 1,
                noise_off[0].to(torch.int32),
            )
            b1_key = torch.where(
                b1_sampled[:, None],
                b1_f / torch.where(b1_sampled, b1_t, 1.0)[:, None]
                - torch.log(-torch.log1p(-b1_u)),
                b1_f,
            )
            b1_best = torch.amax(b1_key, dim=1)
            bmax[1, b1_r, b1_v.id] = b1_best
            barg[1, b1_r, b1_v.id] = torch.amin(
                torch.where(b1_key == b1_best[:, None], b1_id[None, :], 2147483647),
                dim=1,
            )
        else:
            b1_gbest = torch.amax(b1_f, dim=1)
            bmax[1, b1_r, b1_v.id] = b1_gbest
            barg[1, b1_r, b1_v.id] = torch.amin(
                torch.where(b1_f == b1_gbest[:, None], b1_id[None, :], 2147483647),
                dim=1,
            )
    for r1_r in hl.tile(requests, block_size=1):
        r1_m = bmax[1, r1_r, :]
        r1_best = torch.amax(r1_m, dim=1)
        cmax[1, r1_r] = r1_best
        carg[1, r1_r] = torch.amin(
            torch.where(r1_m == r1_best[:, None], barg[1, r1_r, :], 2147483647), dim=1
        )
    for f1_r in hl.tile(requests, block_size=1):
        f1_bests = [m[1, f1_r] for m in remote_max]
        f1_ids = [a[1, f1_r] for a in remote_arg]
        f1_top = f1_bests[0]
        f1_id = f1_ids[0]
        for peer in hl.static_range(world):
            f1_take = f1_bests[peer] > f1_top
            f1_top = torch.where(f1_take, f1_bests[peer], f1_top)
            f1_id = torch.where(f1_take, f1_ids[peer], f1_id)
        tok[1, f1_r] = f1_id.to(torch.int64)
        tokens[f1_r, 1] = f1_id.to(torch.int64)
        embw[2, f1_r, :] = hl.load(
            w1, [f1_id.to(torch.int32)[:, None], hl.arange(rank_l)[None, :]]
        )

    # ---- step 2 (its state update unused)
    for o2_n, o2_r in hl.tile([rank_l, requests], block_size=[64, None]):
        o2_acc = hl.zeros([o2_n, o2_r], dtype=torch.float32)
        for o2_k in hl.tile(rank_l, block_size=128):
            o2_emb = embw[2, o2_r, o2_k]
            o2_acc = hl.dot(wje[2, o2_n, o2_k], o2_emb.permute(1, 0), acc=o2_acc)
        o2_u = (o2_acc.permute(1, 0) + pre[2, o2_r, 2, o2_n]).to(torch.bfloat16)
        lat[2, o2_r, o2_n] = torch.tanh(o2_u.to(torch.float32)).to(torch.bfloat16)
    for b2_v, b2_r in hl.tile([vocab, requests], block_size=[128, None]):
        b2_acc = hl.zeros([b2_v, b2_r], dtype=torch.float32)
        for b2_k in hl.tile(rank_l, block_size=64):
            b2_acc = hl.dot(
                w2[b2_v, b2_k], lat[2, b2_r, b2_k].permute(1, 0), acc=b2_acc
            )
        b2_bias = b2_acc.to(torch.bfloat16).to(torch.float32).permute(1, 0)
        b2_val = (base[b2_r, 2, b2_v].to(torch.float32) + b2_bias).to(torch.bfloat16)
        b2_t = temps[b2_r]
        b2_sampled = b2_t > 0.0
        hl.store(kept, [b2_r, 2, b2_v], b2_val, extra_mask=b2_sampled[:, None])
        b2_id = rank * vocab + b2_v.index
        b2_f = b2_val.to(torch.float32)
        # Philox uniforms only when the tile has a sampled row (Helion's Philox
        # is slow); argmax rows keep the logit. (The pick in both branches: Gluon
        # merges no values across them.)
        if torch.sum(b2_sampled.to(torch.int32)) > 0:
            b2_u = draft_uniform(
                seed[0],
                seed[1],
                b2_id[None, :],
                b2_r.index[:, None],
                b2_id[None, :] * 0 + 2,
                noise_off[0].to(torch.int32),
            )
            b2_key = torch.where(
                b2_sampled[:, None],
                b2_f / torch.where(b2_sampled, b2_t, 1.0)[:, None]
                - torch.log(-torch.log1p(-b2_u)),
                b2_f,
            )
            b2_best = torch.amax(b2_key, dim=1)
            bmax[2, b2_r, b2_v.id] = b2_best
            barg[2, b2_r, b2_v.id] = torch.amin(
                torch.where(b2_key == b2_best[:, None], b2_id[None, :], 2147483647),
                dim=1,
            )
        else:
            b2_gbest = torch.amax(b2_f, dim=1)
            bmax[2, b2_r, b2_v.id] = b2_gbest
            barg[2, b2_r, b2_v.id] = torch.amin(
                torch.where(b2_f == b2_gbest[:, None], b2_id[None, :], 2147483647),
                dim=1,
            )
    for r2_r in hl.tile(requests, block_size=1):
        r2_m = bmax[2, r2_r, :]
        r2_best = torch.amax(r2_m, dim=1)
        cmax[2, r2_r] = r2_best
        carg[2, r2_r] = torch.amin(
            torch.where(r2_m == r2_best[:, None], barg[2, r2_r, :], 2147483647), dim=1
        )
    for f2_r in hl.tile(requests, block_size=1):
        f2_bests = [m[2, f2_r] for m in remote_max]
        f2_ids = [a[2, f2_r] for a in remote_arg]
        f2_top = f2_bests[0]
        f2_id = f2_ids[0]
        for peer in hl.static_range(world):
            f2_take = f2_bests[peer] > f2_top
            f2_top = torch.where(f2_take, f2_bests[peer], f2_top)
            f2_id = torch.where(f2_take, f2_ids[peer], f2_id)
        tok[2, f2_r] = f2_id.to(torch.int64)
        tokens[f2_r, 2] = f2_id.to(torch.int64)

    # A. The sampled rows' step logits from every rank's shard (stock: the whole
    # vocab's step logits on every rank).
    for a_r, a_s, a_v in hl.tile([requests, steps, vocab], block_size=[1, 1, 2048]):
        a_keep = (temps[a_r] > 0.0)[:, None, None]
        for peer in hl.static_range(world):
            hl.store(
                step_logits,
                [a_r, a_s, peer, a_v],
                hl.load(remote_kept[peer], [a_r, a_s, a_v], extra_mask=a_keep),
                extra_mask=a_keep,
            )
    hl.pdl_launch_dependents()
    return tokens


CONFIG = {
    "cross_loop_pipeline": "dynamic",
    "num_stages": int(os.environ.get("ML4DS_STAGES", "5")),
    "num_warps": 4,
}


def mk_config(bound) -> helion.Config:
    """``CONFIG`` with the K blocks and the ring's indexing and warp specialization
    derived from ``bound``."""
    config = dict(bound.config_spec.default_config().config)
    config.update(CONFIG)
    if os.environ.get("ML4DS_PRINT_CONFIG"):
        say(f"default config: {bound.config_spec.default_config()}")
        for fact in bound.config_spec.memory_op_facts:
            say(f"fact {fact}")
    # the K blocks, then the request (and row) tiles: whole windows padded to a
    # power of two of at least 16 (the MMAs' N)
    rows = int(bound.fake_args[0].size(0))
    requests = int(bound.fake_args[8].size(0))
    box = lambda n: max(16, 1 << (n - 1).bit_length())  # noqa: E731
    sizes = list(config["block_sizes"])
    # the LM head's and H's K blocks: 128 (a ring slot's lanes 16 + 4 KB at up to 16
    # rows), 64 past 16 rows (their row boxes would double the slot)
    sizes[0] = sizes[1] = 128 if box(rows) <= 16 else 64
    for i in range(2, len(sizes)):
        sizes[i] = box(rows) if i in ROW_TILES else box(requests)
    config["block_sizes"] = sizes
    # no cp.async pipes (the E roots' operands load once a task)
    config["range_num_stages"] = [0] * len(config["range_num_stages"])
    config.update(ring_config_fields(bound, RING_LOADS, gathers=GATHER_LOADS))
    return helion.Config(**config)


ml4_draft_sampler_tp4 = helion.kernel(
    ml4_draft_sampler,
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)


@dataclasses.dataclass(frozen=True)
class Workspaces:
    base: torch.Tensor
    hparts: torch.Tensor
    state: torch.Tensor
    gc: torch.Tensor
    lat: torch.Tensor
    embw: torch.Tensor
    pre: torch.Tensor
    bmax: torch.Tensor
    barg: torch.Tensor
    cmax: torch.Tensor
    carg: torch.Tensor
    tok: torch.Tensor
    kept: torch.Tensor


# Symmetric buffers live for the process (torch finds a handle by address).
@functools.cache
def make_workspaces(
    requests: int, vocab_shard: int, group_name: str, device: torch.device
) -> Workspaces:
    s, r, rl = STEPS, requests, RANK_L
    blocks = vocab_shard // B_BLOCK
    ws = Workspaces(
        base=torch.empty(r, s, vocab_shard, dtype=torch.bfloat16, device=device),
        hparts=torch.empty(H_CHUNKS, r, s, 3, rl, dtype=torch.float32, device=device),
        state=torch.zeros(s, r, rl, dtype=torch.bfloat16, device=device),
        gc=torch.empty(s, r, 2, rl, dtype=torch.float32, device=device),
        lat=torch.empty(s, r, rl, dtype=torch.bfloat16, device=device),
        embw=torch.empty(s, r, rl, dtype=torch.bfloat16, device=device),
        pre=torch.empty(s, r, 3, rl, dtype=torch.float32, device=device),
        bmax=torch.empty(s, r, blocks, dtype=torch.float32, device=device),
        barg=torch.empty(s, r, blocks, dtype=torch.int32, device=device),
        cmax=symm_mem.empty(s, r, dtype=torch.float32, device=device),
        carg=symm_mem.empty(s, r, dtype=torch.int32, device=device),
        tok=torch.empty(s, r, dtype=torch.int64, device=device),
        kept=symm_mem.empty(r, s, vocab_shard, dtype=torch.bfloat16, device=device),
    )
    for buffer in (ws.cmax, ws.carg, ws.kept):
        symm_mem.rendezvous(buffer, group_name)
    return ws


@dataclasses.dataclass(frozen=True)
class SamplerWeights:
    """This rank's views of the draft's weights."""

    w: torch.Tensor  # [V / W, K] LM head shard
    wjh: torch.Tensor  # [3L, K]
    wjs: torch.Tensor  # [3, L, L]
    wje: torch.Tensor  # [3, L, L]
    jb: torch.Tensor  # [3, L]
    w1: torch.Tensor  # [V, L]
    w2: torch.Tensor  # [V / W, L]


def sampler_weights(
    lm_head_shard, joint_weight, joint_bias, markov_w1, markov_w2, rank, world
) -> SamplerWeights:
    rl = markov_w1.size(1)
    vocab_shard = lm_head_shard.size(0)
    return SamplerWeights(
        w=lm_head_shard,
        wjh=joint_weight[:, 2 * rl :],
        wjs=joint_weight[:, :rl].view(3, rl, rl),
        wje=joint_weight[:, rl : 2 * rl].view(3, rl, rl),
        jb=joint_bias.view(3, rl),
        w1=markov_w1,
        w2=markov_w2[rank * vocab_shard : (rank + 1) * vocab_shard],
    )


def noise_seed(key: int, device) -> torch.Tensor:
    """The kernel's ``seed``: a draft noise key's two 32-bit words (as int32 bits)."""
    words = [(key >> shift) & 0xFFFFFFFF for shift in (0, 32)]
    return torch.tensor(
        [w - (1 << 32) if w >= 1 << 31 else w for w in words],
        dtype=torch.int32,
        device=device,
    )


def launch_args(
    hidden,
    anchor,
    temps,
    seed,
    noise_off,
    weights: SamplerWeights,
    ws: Workspaces,
    tokens,
    step_logits,
    group_name: str,
    rank: int,
    world: int,
) -> tuple:
    requests = anchor.size(0)
    vocab_shard = weights.w.size(0)
    return (
        hidden,
        weights.w,
        weights.wjh,
        weights.wjs,
        weights.wje,
        weights.jb,
        weights.w1,
        weights.w2,
        anchor,
        temps,
        seed,
        noise_off,
        ws.base,
        ws.hparts,
        ws.state,
        ws.gc,
        ws.lat,
        ws.embw,
        ws.pre,
        ws.bmax,
        ws.barg,
        ws.cmax,
        ws.carg,
        ws.tok,
        ws.kept,
        tokens.view(requests, STEPS),
        step_logits.view(requests, STEPS, world, vocab_shard),
        group_name,
        rank,
        world,
    )


def launch(*args: object) -> None:
    compiled(ml4_draft_sampler_tp4, mk_config, args)(*args)


# ---- reference (SGLang's RNNHead chain and pick, on the full vocab)


def stock_uniforms(
    key: int, offset: int, rows: int, step: int, vocab: int
) -> torch.Tensor:
    """SGLang's draft noise uniforms [rows, vocab] of a step (``markov_sample.py``'s
    ``_select_block``: Triton's Philox on (id // 4, row, step, offset), word id % 4)."""
    import triton
    import triton.language as tl

    @triton.jit
    def _uniforms(out, KEY, OFFSET, STEP, VOCAB, BLOCK: tl.constexpr):
        row, part = tl.program_id(0), tl.program_id(1)
        quad = part * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
        lane = tl.zeros([BLOCK // 4], tl.int64)
        w0, w1, w2, w3 = tl.philox(
            KEY,
            quad.to(tl.uint32),
            (lane + row).to(tl.uint32),
            (lane + STEP).to(tl.uint32),
            ((lane + OFFSET) & 0xFFFFFFFF).to(tl.uint32),
            10,
        )
        bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
        u = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
        i = part * BLOCK + tl.arange(0, BLOCK)
        tl.store(out + row * VOCAB + i, u, i < VOCAB)

    out = torch.empty(rows, vocab, dtype=torch.float32, device="cuda")
    _uniforms[(rows, triton.cdiv(vocab, 1024))](
        out, key, offset, step, vocab, BLOCK=1024
    )
    return out


def reference(
    hidden,
    anchor,
    temps,
    full_lm_head,
    joint_weight,
    joint_bias,
    w1,
    w2_full,
    forced_tokens,
    key=None,
    offset=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Base logits, per step the BF16 step logits and the argmax token; steps
    after the first take ``forced_tokens`` (the kernel's) as the previous tokens,
    so that sampled rows stay comparable."""
    requests = anchor.size(0)
    base = torch.matmul(hidden, full_lm_head.T)  # bf16
    base = torch.tanh(base / SOFTCAP) * SOFTCAP
    base = base.view(requests, STEPS, -1)
    hid = hidden.view(requests, STEPS, -1)
    rl = w1.size(1)
    state = torch.zeros(requests, rl, dtype=hidden.dtype, device=hidden.device)
    prev = anchor
    logits, argmax = [], []
    for s in range(STEPS):
        emb = w1[prev]
        z = torch.cat([state, emb, hid[:, s]], dim=-1)
        g_raw, c_raw, o_raw = torch.nn.functional.linear(
            z, joint_weight, joint_bias
        ).chunk(3, dim=-1)
        gate = torch.sigmoid(g_raw)
        cand = torch.tanh(c_raw)
        state = gate * state + (1.0 - gate) * cand
        bias = torch.nn.functional.linear(torch.tanh(o_raw), w2_full)
        value = (base[:, s].float() + bias.float()).to(torch.bfloat16)
        logits.append(value)
        pick = value.float()
        if key is not None:
            u = stock_uniforms(key, offset, requests, s, pick.size(1))
            sampled_key = pick / temps.clamp(min=1e-30)[:, None] - torch.log(
                -torch.log1p(-u)
            )
            pick = torch.where(temps[:, None] > 0, sampled_key, pick)
        argmax.append(torch.argmax(pick, dim=-1))
        prev = forced_tokens[:, s]
    return torch.stack(logits, 1), torch.stack(argmax, 1)


def make_inputs(
    requests: int, rank: int, world: int, vocab: int, seed: int = 0
) -> dict[str, Any]:
    """Shared (same on every rank) full weights and inputs; this rank's views."""
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(seed)
    rl, k = RANK_L, HIDDEN

    def rnd(*shape: int, std: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, device=device) * std).to(
            torch.bfloat16
        )

    full_lm_head = rnd(vocab, k, std=0.02)
    joint_weight = rnd(3 * rl, 2 * rl + k, std=0.02)
    joint_bias = rnd(3 * rl, std=0.1)
    w1 = rnd(vocab, rl, std=1.0)
    w2 = rnd(vocab, rl, std=0.05)
    hidden = rnd(requests * STEPS, k, std=1.0)
    anchor = torch.randint(0, vocab, (requests,), generator=g, device=device)
    temps = torch.zeros(requests, dtype=torch.float32, device=device)
    if os.environ.get("ALLGREEDY", "0") != "1":
        temps[1::2] = 0.7
    shard = vocab // world
    weights = sampler_weights(
        full_lm_head[rank * shard : (rank + 1) * shard],
        joint_weight,
        joint_bias,
        w1,
        w2,
        rank,
        world,
    )
    return {
        "hidden": hidden,
        "anchor": anchor,
        "temps": temps,
        "full_lm_head": full_lm_head,
        "joint_weight": joint_weight,
        "joint_bias": joint_bias,
        "w1": w1,
        "w2": w2,
        "weights": weights,
    }


TOKENS = tuple(int(t) for t in os.environ.get("REQUESTS", "1,4,16").split(","))


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    rank, world = group.rank(), group.size()
    vocab = int(os.environ.get("VOCAB", str(VOCAB if world > 1 else VOCAB // 4)))
    device = torch.device("cuda", torch.cuda.current_device())
    ok = True
    rows = []
    for requests in TOKENS:
        inp = make_inputs(requests, rank, world, vocab)
        ws = make_workspaces(requests, vocab // world, group.group_name, device)
        tokens = torch.full((requests * STEPS,), -1, dtype=torch.int64, device=device)
        step_logits = torch.full(
            (requests, STEPS, vocab), float("nan"), dtype=torch.bfloat16, device=device
        )
        seed = noise_seed(0x123456789ABCDEF, device)
        noise_off = torch.tensor([7], dtype=torch.int64, device=device)
        args = launch_args(
            inp["hidden"],
            inp["anchor"],
            inp["temps"],
            seed,
            noise_off,
            inp["weights"],
            ws,
            tokens,
            step_logits,
            group.group_name,
            rank,
            world,
        )
        launch(*args)
        torch.cuda.synchronize()
        got = tokens.view(requests, STEPS)
        ref_logits, ref_argmax = reference(
            inp["hidden"],
            inp["anchor"],
            inp["temps"],
            inp["full_lm_head"],
            inp["joint_weight"],
            inp["joint_bias"],
            inp["w1"],
            inp["w2"],
            got,
            key=0x123456789ABCDEF,
            offset=7,
        )
        greedy = inp["temps"] == 0
        sampled = ~greedy
        rows.append(f"rank{rank} R={requests} vocab={vocab}")
        mism = int((got[greedy] != ref_argmax[greedy]).sum())
        # a greedy mismatch must be a near tie of the reference's logits
        near = 0
        if mism:
            bad = (got != ref_argmax) & greedy[:, None]
            gv = ref_logits.float().gather(2, got.clamp(0, vocab - 1)[:, :, None])[
                ..., 0
            ]
            mv = ref_logits.float().amax(2)
            near = int(((mv - gv).abs() <= 0.0625 * mv.abs().clamp(min=1))[bad].sum())
        rows.append(f"  greedy tokens: {mism} differ ({near} near ties)")
        ok &= mism == near
        if bool(sampled.any()):
            ok &= report(
                rows,
                "kept step logits",
                step_logits[sampled],
                ref_logits[sampled],
                2e-2,
            )
            # the sampled token's logit / T is within reach of the max
            gv = ref_logits.float().gather(2, got.clamp(0, vocab - 1)[:, :, None])[
                ..., 0
            ]
            mv = ref_logits.float().amax(2)
            gap = ((mv - gv) / inp["temps"][:, None].clamp(min=1e-6))[sampled]
            rows.append(
                f"  sampled tokens: max (max - logit) / T {gap.max().item():.2f}"
            )
            ok &= bool((gap < 30).all())
            smism = int((got[sampled] != ref_argmax[sampled]).sum())
            rows.append(
                f"  sampled tokens vs SGLang's noise: {smism} of {got[sampled].numel()} differ"
            )
            ok &= smism <= max(1, got[sampled].numel() // 8)
            unwritten = bool(torch.isnan(step_logits[greedy].float()).all())
            rows.append(f"  greedy rows' step logits unwritten: {unwritten}")
            ok &= unwritten
    if verbose and rank == 0 or not ok:
        say("\n".join(rows))
    verdict(ok, group, "ml4_draft_sampler_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict[str, Any]:
    rank, world = group.rank(), group.size()
    vocab = int(os.environ.get("VOCAB", str(VOCAB if world > 1 else VOCAB // 4)))
    device = torch.device("cuda", torch.cuda.current_device())
    results = {}
    for requests in TOKENS:
        inp = make_inputs(requests, rank, world, vocab, seed=3)
        ws = make_workspaces(requests, vocab // world, group.group_name, device)
        tokens = torch.empty(requests * STEPS, dtype=torch.int64, device=device)
        step_logits = torch.empty(
            requests, STEPS, vocab, dtype=torch.bfloat16, device=device
        )
        seed = noise_seed(0x123456789ABCDEF, device)
        noise_off = torch.tensor([7], dtype=torch.int64, device=device)
        args = launch_args(
            inp["hidden"],
            inp["anchor"],
            inp["temps"],
            seed,
            noise_off,
            inp["weights"],
            ws,
            tokens,
            step_logits,
            group.group_name,
            rank,
            world,
        )
        median, minimum = graph_time(lambda args=args: launch(*args), 1, 4)
        if verbose:
            say(f"rank{rank} R={requests} us/launch med {median:.2f} min {minimum:.2f}")
        results[requests] = median
    return results


def main(verbose: bool = True, check_only: bool = False) -> dict[str, Any]:
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local_rank, group = initialize_group("ml4_draft_sampler_tp4")
    else:
        _rank, _local_rank, group = initialize(
            kernel_name="ml4_draft_sampler_tp4",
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
