# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash DSA attention output side for a TP4 speculative-verify step (1-8 requests'
NEXTN windows of 4 rows: T = 4..32 tokens) as one persistent Gluon megakernel: from the
queries (``m5f_attn_front_tp4``) and the top-k KV slots (SGLang's ``topk_transform_paged_v2``)
to the next block's input(s). SGLang #59465's ``sparse_mqa_prefill_triton`` FP8 path +
o_proj + the fused push all-reduce / wide residual:

- the sparse MQA per (token, split of its picks): this rank's 8 heads over the row's picked
  slots of the FP8 KV cache (block-128 UE8M0 scales), swapped operands (the picks as the
  MMA's rows, the heads as its columns): q (BF16) times sm_scale log2(e) rounded to BF16,
  ``S^T = K q^T`` per 128-group (K in BF16, exact) times the keys' scales, the base-2 online
  softmax, ``O^T += V^T (P * sv)`` per group (P * sv in BF16; with K and V times their
  power-of-two scales, exact in BF16, one MMA each over the 256 dims); each split's normalized partial
  (FP32) and its log2-sum-exp2;
- the splits merged per (token, head) by their normalized log2-sum-exp2 weights, BF16;
- o_proj (BF16) in K chunks -> this rank's BF16 partials (symmetric memory);
- the partials summed in rank order (FP32, BF16: the all-reduce's row), the 3-stream
  wide-residual write and the next block's ``R`` reads ``RMSNorm(bf16(sum_k read_k Y_k)) * w``.

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. splits per (token, split); 2. merge per (token, head);
  3. o_proj: 64-row tiles, one K chunk (one partial); 4-5. the tail per (token, 512 columns).

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_attn_out_tp4.py [--check]
"""

from __future__ import annotations

import functools
import math
import os
import sys

from pretuned_kernels.megakernels._distributed import initialize
from pretuned_kernels.megakernels._distributed import initialize_group
from pretuned_kernels.megakernels._qwen3_5_tp4 import SIGNAL_PAD_BYTES
from pretuned_kernels.megakernels._qwen3_5_tp4 import graph_time
from pretuned_kernels.megakernels._qwen3_5_tp4 import report
from pretuned_kernels.megakernels._qwen3_5_tp4 import say
from pretuned_kernels.megakernels._qwen3_5_tp4 import symmetric_buffer
from pretuned_kernels.megakernels._qwen3_5_tp4 import verdict
from pretuned_kernels.megakernels._ring_config import lamport_transports
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_a
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_b
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import tail_rows
import torch
import torch.distributed as dist

import helion
import helion.language as hl

OP_CHUNKS = int(
    os.environ.get("M5F_OP_CHUNKS", "1")
)  # o_proj's K chunks (BF16 partials)
NO_MAX = (
    -1.0e30
)  # the running max's start: finite (an all-unused block: exp2(0) on zeros)


def rows(tokens: int) -> int:
    """The MMA token rows: T rounded up to a power of two from 8; rows past T zero."""
    return max(8, 1 << (tokens - 1).bit_length())


def pick_block(tokens: int) -> int:
    """The splits' picks a step (the MMA's rows)."""
    return int(os.environ.get("M5F_PICK_BLOCK", "0")) or 64


def splits(tokens: int) -> int:
    """A row's picks split over this many tasks: about one wave of the workers."""
    env = int(os.environ.get("M5F_SPLITS", "0"))
    return env or max(1, 128 // tokens)


def _mqa_begin(tok, split, q, lengths, q_scale, n_splits, top_k):
    """A sparse-MQA task's start (token ``tok``, split ``split``; a traced helper): the query
    times sm_scale log2(e) (BF16), the split's pick range, the online softmax's state."""
    sp_q = (hl.load(q, [tok, slice(None), slice(None)]).to(torch.float32) * q_scale).to(
        torch.bfloat16
    )
    sp_eff = torch.clamp(hl.load(lengths, [tok]), max=top_k)
    sp_chunk = (sp_eff + n_splits - 1) // n_splits
    sp_lo = split * sp_chunk
    sp_hi = torch.minimum(sp_lo + sp_chunk, sp_eff)
    sp_m = hl.full([8], -1.0e30, dtype=torch.float32)
    sp_l = hl.zeros([8], dtype=torch.float32)
    sp_acc = hl.zeros([256, 8], dtype=torch.float32)
    sp_lo_half = hl.arange(256) < 128
    return sp_q, sp_lo, sp_hi, sp_m, sp_l, sp_acc, sp_lo_half


def _mqa_step(
    tok,
    first,
    sp_hi,
    pick_block,
    slots,
    k_cache,
    v_cache,
    kv_scales,
    sp_q,
    sp_lo_half,
    sp_m,
    sp_l,
    sp_acc,
):
    """One block of a split's picks (from ``first``; a traced helper): swapped operands (the
    picks as the MMA's rows), the online softmax in the log2 domain (sparse_mqa_prefill_triton's
    FP8 loop). K and V times their power-of-two group scales: exact in BF16, so one MMA over the
    256 dims gives the per-group products; V's scale moves off P exactly."""
    sp_cols = first + hl.arange(pick_block)
    sp_in = sp_cols < sp_hi
    sp_slot = hl.load(slots, [tok, sp_cols], extra_mask=sp_in)
    sp_ok = sp_in & (sp_slot >= 0)
    sp_safe = torch.where(sp_ok, sp_slot, sp_cols)
    sp_k = hl.load(k_cache, [sp_safe, hl.arange(256)])
    sp_v = hl.load(v_cache, [sp_safe, hl.arange(256)])
    sp_sk0 = hl.load(kv_scales, [sp_safe, 0])
    sp_sk1 = hl.load(kv_scales, [sp_safe, 1])
    sp_sv0 = hl.load(kv_scales, [sp_safe, 2])
    sp_sv1 = hl.load(kv_scales, [sp_safe, 3])
    sp_kd = (
        sp_k.to(torch.float32)
        * torch.where(sp_lo_half[None, :], sp_sk0[:, None], sp_sk1[:, None])
    ).to(torch.bfloat16)
    sp_sc = hl.dot(sp_kd, sp_q.T, out_dtype=torch.float32)
    sp_sc = torch.where(sp_ok[:, None], sp_sc, float("-inf"))
    sp_new = torch.maximum(sp_m, torch.amax(sp_sc, dim=0))
    sp_corr = torch.exp2(sp_m - sp_new)
    sp_p = torch.exp2(sp_sc - sp_new[None, :])
    sp_l = sp_l * sp_corr + torch.sum(sp_p, dim=0)
    sp_vd = (
        sp_v.to(torch.float32)
        * torch.where(sp_lo_half[None, :], sp_sv0[:, None], sp_sv1[:, None])
    ).to(torch.bfloat16)
    sp_acc = hl.dot(
        sp_vd.T,
        sp_p.to(torch.bfloat16),
        acc=sp_acc * sp_corr[None, :],
        out_dtype=torch.float32,
    )
    return sp_new, sp_l, sp_acc


def _mqa_end(tok, split, sp_m, sp_l, sp_acc, part, lse):
    """A split's normalized partial (FP32) and its log2-sum-exp2 (a traced helper)."""
    sp_seen = sp_l > 0.0
    sp_inv = torch.where(sp_seen, 1.0 / torch.where(sp_seen, sp_l, 1.0), 0.0)
    hl.store(part, [tok, split, slice(None), slice(None)], (sp_acc * sp_inv[None, :]).T)
    hl.store(
        lse,
        [tok, split, slice(None)],
        torch.where(
            sp_seen, sp_m + torch.log2(torch.where(sp_seen, sp_l, 1.0)), float("-inf")
        ),
    )


def _merge_task(mg_t, mg_h, lse, part, o):
    """The splits merged for (token ``mg_t``, head ``mg_h``; a traced helper): weights
    2^(lse - max), normalized; BF16."""
    mg_l = hl.load(lse, [mg_t.begin, slice(None), mg_h.begin])
    mg_max = torch.amax(mg_l)
    mg_w = torch.exp2(mg_l - torch.where(mg_max == float("-inf"), 0.0, mg_max))
    mg_sum = torch.sum(mg_w)
    mg_w = mg_w * torch.where(mg_sum > 0.0, 1.0 / mg_sum, 0.0)
    mg_v = torch.sum(
        mg_w[:, None]
        * hl.load(part, [mg_t.begin, slice(None), mg_h.begin, slice(None)]),
        dim=0,
    )
    hl.store(
        o, [mg_t.begin, mg_h.begin * 256 + hl.arange(256)], mg_v.to(torch.bfloat16)
    )


def _chunked_peer_sum(remote, t, c, chunks):
    """The ranks' BF16 o_proj partials of a (token tile, columns) tile, each rank's chunks in
    order, summed in rank order (FP32; a traced helper)."""
    u = hl.zeros([t, c], dtype=torch.float32)
    for peer in remote:
        for c2 in range(chunks):
            u = u + hl.load(peer, [c2, t, c]).to(torch.float32)
    return u


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("OUT"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_attn_out_tp4(
    q,  # [T, 8, 256] bf16: the attention queries
    slots,  # [T, 2048] int32: each row's top-k KV slots (-1 past its picks)
    lengths,  # [T] int32: each row's key count
    k_cache,  # [slots, 256] e4m3
    v_cache,  # [slots, 256] e4m3
    kv_scales,  # [slots, 4] fp32: sk0, sk1, sv0, sv1
    w_o,  # [5632, 16, 128] bf16: this rank's o_proj columns by K step
    streams,  # [T, 3, 5632] fp32: the wide residual, updated in place
    conn,  # [2, 3] fp32: the attention connection's write weights, retentions
    reads,  # [R, 3] fp32: the next block's read weights
    norm_next,  # [R, 5632] bf16: the next block's input norm weights
    # scratch
    part,  # [T, S, 8, 256] fp32: the splits' normalized partials
    lse,  # [T, S, 8] fp32: their log2-sum-exp2
    o,  # [M, 2048] bf16: the attention output (rows past T zero)
    o_k,  # [M, 16, 128] bf16: the same by K step (ring)
    symm_o,  # [OP_CHUNKS, T, 5632] bf16 symmetric: this rank's o_proj partials
    rd,  # [R, T, 5632] fp32: the reads (BF16 values)
    ss,  # [R, T, 11] fp32: their squares per column block
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    group_name: hl.ProcessGroupName,
    eps: hl.constexpr,
    q_scale: hl.constexpr,  # sm_scale * log2(e)
    pick_block: hl.constexpr,  # the splits' picks a step
    tail_rows: hl.constexpr,  # the wide-residual tail's tokens a task
    op_rows: hl.constexpr,  # o_proj's rows a task
) -> None:
    tokens = q.size(0)
    m_rows = o.size(0)
    n_splits = part.size(1)
    hidden = streams.size(2)
    op_chunks = symm_o.size(0)
    op_steps = w_o.size(1) // op_chunks
    n_reads = reads.size(0)
    top_k = 2048
    remote = torch.ops.symm_mem.get_remote_tensors(symm_o, group_name)

    hl.pdl_wait()
    hl.prefetch_code()

    # 1. the sparse MQA per (token, split): the split's picks in blocks, swapped
    # operands, the online softmax in the log2 domain (sparse_mqa_prefill_triton's FP8 loop)
    for sp_t, sp_s in hl.tile([tokens, n_splits], block_size=[1, 1]):
        sp_tok = sp_t.begin
        sp_q, sp_lo, sp_hi, sp_m, sp_l, sp_acc, sp_lo_half = _mqa_begin(
            sp_tok, sp_s.begin, q, lengths, q_scale, n_splits, top_k
        )
        for sp_i in hl.tile(
            (sp_hi - sp_lo + pick_block - 1) // pick_block, block_size=1
        ):
            sp_m, sp_l, sp_acc = _mqa_step(
                sp_tok,
                sp_lo + sp_i.begin * pick_block,
                sp_hi,
                pick_block,
                slots,
                k_cache,
                v_cache,
                kv_scales,
                sp_q,
                sp_lo_half,
                sp_m,
                sp_l,
                sp_acc,
            )
        _mqa_end(sp_tok, sp_s.begin, sp_m, sp_l, sp_acc, part, lse)

    # 2. the splits merged per (token, head): weights 2^(lse - max), normalized; BF16
    for mg_t, mg_h in hl.tile([tokens, 8], block_size=[1, 1]):
        _merge_task(mg_t, mg_h, lse, part, o)

    # 3. o_proj in K chunks -> this rank's partials (BF16), one a chunk
    for op_n, op_c in hl.tile([hidden, op_chunks], block_size=[op_rows, 1]):
        op_acc = hl.zeros([op_n, m_rows], dtype=torch.float32)
        for op_k in hl.tile(op_steps, block_size=1):
            op_step = op_c.begin * op_steps + op_k.begin
            op_acc = hl.dot(w_o[op_n, op_step, :], o_k[:, op_step, :].T, acc=op_acc)
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm_o[op_c.begin, :, op_n] = op_acc.T.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 4. the partials in rank order (BF16: the all-reduce's row), the wide-residual write,
    # the next reads (BF16) + their squares
    # (over every row of the partials: the in-band transport has each rank read all of
    # them; a row past T reads and drops them)
    for ta_t, ta_c in hl.tile([m_rows, hidden], block_size=[tail_rows, 512]):
        ta_u = _chunked_peer_sum(remote, ta_t, ta_c, op_chunks)
        if ta_t.begin < tokens:
            _wide_tail_a(ta_u, ta_t, ta_c, streams, conn, reads, rd, ss, n_reads)
    # the next block's input norm(s)
    for tb_t, tb_c in hl.tile([tokens, hidden], block_size=[tail_rows, 512]):
        _wide_tail_b(tb_t, tb_c, rd, ss, norm_next, out, n_reads, hidden, eps)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(["w_o", "o_k"])


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS)
    stages = int(os.environ.get("M5F_OUT_STAGES", "0")) or 6
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=int(os.environ.get("M5F_OUT_WARPS", "0")) or 4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def scratch(
    device: torch.device, tokens: int, reads: int, m_rows: int = 0
) -> dict[str, torch.Tensor]:
    """The attention roots' scratch on ``device``, one set for every call of these sizes: the
    output's rows ``m_rows`` (default ``rows(T)``; the MKs with the routed roots: theirs)."""
    f32, bf16 = torch.float32, torch.bfloat16
    M, H = m_rows or rows(tokens), _setup.HIDDEN
    QC = _setup.Q_HEADS * _setup.HEAD_D

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    S = splits(tokens)
    return {
        "part": z(tokens, S, _setup.Q_HEADS, _setup.HEAD_D),
        "lse": z(tokens, S, _setup.Q_HEADS),
        "o": z(M, QC, dtype=bf16),
        "rd": z(reads, tokens, H),
        "ss": z(reads, tokens, H // 512),
        "out": z(reads, tokens, H, dtype=bf16),
    }


def kernel_args(
    q,
    slots,
    lengths,
    kv: dict,
    w: dict,
    streams,
    symm_o,
    group_name,
    eps=_setup.NORM_EPS,
    out=None,
):
    """``m5f_attn_out_tp4``'s arguments: the queries ``q`` [T, 2048] (BF16), the top-k
    ``slots`` [T, 2048] (int32), the rows' key counts, the KV cache (k_cache, v_cache,
    kv_scales), the weights (``_setup.attn_weights``: w_o, conn, reads, norm_next), the
    residual ``streams`` [T, 3, 5632] and the symmetric o_proj partials."""
    tokens = q.size(0)
    M = rows(tokens)
    sc = scratch(q.device, tokens, w["reads"].size(0))
    H = _setup.HIDDEN
    QC = _setup.Q_HEADS * _setup.HEAD_D
    return (
        q.view(tokens, _setup.Q_HEADS, _setup.HEAD_D),
        slots,
        lengths,
        kv["k_cache"],
        kv["v_cache"],
        kv["kv_scales"],
        w["w_o"].view(H, QC // 128, 128),
        streams,
        w["conn"],
        w["reads"],
        w["norm_next"],
        sc["part"],
        sc["lse"],
        sc["o"],
        sc["o"].view(M, QC // 128, 128),
        symm_o,
        sc["rd"],
        sc["ss"],
        sc["out"] if out is None else out,
        group_name,
        eps,
        (_setup.HEAD_D**-0.5) * math.log2(math.e),
        pick_block(tokens),
        tail_rows(tokens),
        int(os.environ.get("M5F_OPO_ROWS", "64")),
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(m5f_attn_out_tp4, "OUT", mk_config, args, "lengths")


# ---------------------------------------------------------------------------- check / timing

REQS = tuple(int(b) for b in os.environ.get("REQS", "1,2,4,8").split(","))
NREADS = int(os.environ.get("NREADS", "2"))
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))
CTXS = tuple(int(c) for c in os.environ.get("CTXS", "3000,700,5000,9000").split(","))


def make_inputs(B: int, ctxs, device, seed: int = 0):
    """A synthetic KV cache and top-k for B requests: each row's picks are distinct random
    slots of its request's context + window (all of them below 2048 keys), -1 past them."""
    W = _setup.WINDOW
    T = B * W
    g = torch.Generator(device=device).manual_seed(700 + seed)
    total = sum(c + W for c in ctxs) + 64
    kv = {
        "k_cache": (torch.randn(total, 256, generator=g, device=device) * 2).to(
            torch.float8_e4m3fn
        ),
        "v_cache": (torch.randn(total, 256, generator=g, device=device) * 2).to(
            torch.float8_e4m3fn
        ),
        "kv_scales": torch.exp2(
            torch.randint(-7, -3, (total, 4), generator=g, device=device).float()
        ),
    }
    slots = torch.full((T, _setup.TOPK), -1, dtype=torch.int32, device=device)
    lengths = torch.zeros(T, dtype=torch.int32, device=device)
    base = 0
    for b, c in enumerate(ctxs):
        for t in range(W):
            n = c + t + 1
            lengths[b * W + t] = n
            k = min(n, _setup.TOPK)
            pick = torch.randperm(n, generator=g, device=device)[:k] + base
            slots[b * W + t, :k] = pick.to(torch.int32)
        base += c + W
    return kv, slots, lengths


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.attn_weights(SIM_WORLD or world, rank=rank, device=device)
    w["reads"] = w["reads"][:NREADS].contiguous()
    w["norm_next"] = w["norm_next"][:NREADS].contiguous()
    ok = True
    W, H = _setup.WINDOW, _setup.HIDDEN
    for B in REQS:
        T = B * W
        ctxs = [CTXS[b % len(CTXS)] for b in range(B)]
        kv, slots, lengths = make_inputs(B, ctxs, device, seed=B)
        g = torch.Generator(device=device).manual_seed(41 + B + 100 * rank)
        q = (torch.randn(T, 2048, generator=g, device=device) * 2).to(torch.bfloat16)
        gs = torch.Generator(device=device).manual_seed(31 + B)  # replicated streams
        streams0 = torch.randn(T, 3, H, generator=gs, device=device) * 2.0
        streams = streams0.clone()
        symm = symmetric_buffer(
            (OP_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
        )
        dist.barrier()
        args = kernel_args(q, slots, lengths, kv, w, streams, symm, group.group_name)
        fn = compile_kernel(args)
        fn(*args)
        torch.cuda.synchronize()
        sc = scratch(device, T, NREADS)
        lines = []
        ref_o = []
        for t in range(T):
            k = int(min(lengths[t], _setup.TOPK))
            sl = slots[t, :k].long()
            ref_o.append(
                _setup.sparse_mqa(
                    q[t].view(8, 256),
                    kv["k_cache"][sl],
                    kv["v_cache"][sl],
                    kv["kv_scales"][sl],
                ).view(2048)
            )
        ref_o = torch.stack(ref_o)
        ok &= report(lines, "attention out", sc["o"][:T], ref_o, 2e-2)
        part = (sc["o"][:T].float() @ w["w_o"].float().T).to(torch.bfloat16)
        ok &= report(lines, "o_proj partial", symm[:, :T].float().sum(0), part, 2e-2)
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part.contiguous(), group=group)
        usum = sum(p.float() for p in parts).to(torch.bfloat16).float()
        ref_y, ref_out = _setup.wide_tail(
            usum, streams0, w["conn"], w["reads"], w["norm_next"]
        )
        ok &= report(lines, "streams out", streams, ref_y, 2e-2)
        ok &= report(lines, "next inputs", sc["out"], ref_out, 2e-2)
        if verbose:
            say(f"rank{rank} B={B} T={T} ctxs={ctxs}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_attn_out_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    sets = []
    for li in range(layers):
        w = _setup.attn_weights(SIM_WORLD or world, rank=rank, seed=li, device=device)
        w["reads"] = w["reads"][:NREADS].contiguous()
        w["norm_next"] = w["norm_next"][:NREADS].contiguous()
        sets.append(w)
    W, H = _setup.WINDOW, _setup.HIDDEN
    results = {}
    for B in REQS:
        T = B * W
        ctxs = [CTXS[b % len(CTXS)] for b in range(B)]
        inputs = [make_inputs(B, ctxs, device, seed=li) for li in range(layers)]
        q = torch.randn(T, 2048, device=device).to(torch.bfloat16)
        streams = torch.randn(T, 3, H, device=device)
        symms = [
            symmetric_buffer(
                (OP_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
            )
            for _ in range(2)
        ]
        calls = []
        for li, w in enumerate(sets):
            kv, slots, lengths = inputs[li]
            args = kernel_args(
                q, slots, lengths, kv, w, streams, symms[li % 2], group.group_name
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose and rank == 0:
            say(
                f"m5f_attn_out_tp4 B={B} T={T} ctxs={ctxs}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_attn_out_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_attn_out_tp4",
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        correctness_check(group)
        if not check_only:
            benchmark(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
