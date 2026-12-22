# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash shortcut attention + MoE block, a SPARSE verify step's second launch (after
``m5f_attn_front_routed_tp4`` and SGLang's ``topk_transform_paged_v2``) for TP4 (1-8 requests'
NEXTN windows of 4 rows: T = 4..32 tokens): the attention out MK's roots
(``m5f_attn_out_tp4``: the sparse MQA over each row's picks, the split merge, o_proj, the
all-reduce and the wide-residual write) and the routed experts (``_routed``: W13 per distinct
expert, the activation and MXFP8, W2 to each picking token's route row, the weighted finalize)
on the head's outputs the first launch left in the routed scratch, in one persistent launch.
Each root's body is its module's traced helper; the GEMM roots' K loops are written here.

Token rows: ``rows(T)`` = T rounded up to a power of two, at least 16.

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  A1 sparse MQA; R4 W13; A2 split merge; R5 W2; A3 o_proj; A4 the tail; R6 the routes
  weighted.

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_attn_out_experts_tp4.py [--check]
"""

from __future__ import annotations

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
from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import scale_tile
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _routed
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
from pretuned_kernels.megakernels.mistral5_flash_tp4 import (
    m5f_attn_front_routed_tp4 as front_routed,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4 import m5f_attn_out_tp4 as attn_out
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import SCALE
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _expert_of
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _finalize_task
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _pick_map
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _w2_epilogue
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import _w13_epilogue
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import flashinfer_experts
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import reference_experts
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import rows
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import synthetic
from pretuned_kernels.megakernels.mistral5_flash_tp4._routed import weight_views
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import (
    _chunked_peer_sum,
)
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _merge_task
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_begin
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_end
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_attn_out_tp4 import _mqa_step
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_a
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import _wide_tail_b
from pretuned_kernels.megakernels.mistral5_flash_tp4.m5f_gdp_tp4 import tail_rows
import torch
import torch.distributed as dist

import helion
import helion.language as hl


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("SOUT"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_attn_out_experts_tp4(
    # the attention out MK's (m5f_attn_out_tp4)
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
    symm_o,  # [OP_CHUNKS, M, 5632] bf16 symmetric: this rank's o_proj partials
    rd,  # [R, T, 5632] fp32: the reads (BF16 values)
    ss,  # [R, T, 11] fp32: their squares per column block
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    # the routed experts' (_routed); ids .. x_s: the head's outputs (m5f_attn_front_routed_tp4)
    w13,  # [512, 1792, 6, 128] uint8
    w13_s,  # [512, 14, 24, 256] uint8
    w2,  # [512, 1536, 7, 128] uint8
    w2_s,  # [512, 12, 28, 256] uint8
    ids,  # [M, 10] int32: each token's 10 experts
    wts,  # [M, 10] fp32: their weights
    picks,  # [M, 16] int32: the pick map (rows past T zero)
    x_q,  # [COPIES, M, 6, 256] e4m3: the latent's MXFP8 (rows past T zero)
    x_s,  # [COPIES, 6, M / 2, 16] uint8: its scales
    z_q,  # [S, M, 7, 256] e4m3 scratch
    z_s,  # [7, S, M / 2, 16] uint8 scratch
    g2,  # [M * 10, 1536] bf16 scratch
    r_out,  # [T, 1536] bf16 out: this rank's routed latent partial
    group_name: hl.ProcessGroupName,
    eps: hl.constexpr,
    q_scale: hl.constexpr,  # sm_scale * log2(e)
    pick_block: hl.constexpr,  # the splits' picks a step
    tail_rows: hl.constexpr,  # the wide-residual tail's tokens a task
    op_rows: hl.constexpr,  # o_proj's rows a task
    clamp: hl.constexpr,  # the activation clamp
) -> None:
    # the attention out MK's
    tokens = q.size(0)
    m_rows = o.size(0)
    n_splits = part.size(1)
    hidden = streams.size(2)
    op_chunks = symm_o.size(0)
    op_steps = w_o.size(1) // op_chunks
    n_reads = reads.size(0)
    attn_top_k = 2048
    remote = torch.ops.symm_mem.get_remote_tensors(symm_o, group_name)
    # the routed experts'
    latent = r_out.size(1)
    inter = w13.size(1)
    w13_steps = w13.size(2)
    w2_steps = w2.size(2)
    slot_n = z_q.size(0)
    top_k = 10
    w13_tiles = inter // 128
    w2_tiles = latent // 128
    copies = x_q.size(0)
    cols = 512
    z_flat = z_q.view(slot_n, m_rows, inter)
    z_s_flat = z_s.view(w2_steps * slot_n * m_rows * 8)

    hl.pdl_wait()
    hl.prefetch_code()

    # A1. the sparse MQA per (token, split): the split's picks in blocks, swapped
    # operands, the online softmax in the log2 domain (sparse_mqa_prefill_triton's FP8 loop)
    for sp_t, sp_s in hl.tile([tokens, n_splits], block_size=[1, 1]):
        sp_tok = sp_t.begin
        sp_q, sp_lo, sp_hi, sp_m, sp_l, sp_acc, sp_lo_half = _mqa_begin(
            sp_tok, sp_s.begin, q, lengths, q_scale, n_splits, attn_top_k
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

    # R4. W13 per (two row tiles, distinct expert): full K, the activation, MXFP8 per 32
    # (two tiles a task: half the claims and expert lookups, -4..-6 % against one)
    for p_pair, p_j in hl.tile([w13_tiles // 2, slot_n], block_size=[1, 1]):
        p_words, p_counts, p_before, p_distinct = _pick_map(picks)
        if p_j.begin < p_distinct:
            p_e = _expert_of(p_words, p_counts, p_before, p_j.begin)
            for p_half in hl.static_range(2):
                p_tile = p_pair.begin * 2 + p_half
                p_acc = hl.zeros([128, m_rows], dtype=torch.float32)
                for p_s in hl.tile(w13_steps, block_size=1):
                    p_acc = hl.dot_scaled(
                        w13[p_e, p_tile * 128 + hl.arange(128), p_s.begin, :],
                        scale_tile(
                            w13_s[p_e, p_tile, p_s.begin * 4 + hl.arange(4), :], 2
                        ),
                        "e2m1",
                        x_q[p_j.begin % copies, :, p_s.begin, :].T,
                        x_s[p_j.begin % copies, p_s.begin, :, :].reshape(m_rows, 8),
                        "e4m3",
                        acc=p_acc,
                        out_dtype=torch.float32,
                    )
                _w13_epilogue(
                    p_acc,
                    clamp,
                    z_flat,
                    z_s_flat,
                    p_j.begin,
                    p_pair.begin,
                    p_half,
                    slot_n,
                    m_rows,
                )

    # A2. the splits merged per (token, head): weights 2^(lse - max), normalized; BF16
    for mg_t, mg_h in hl.tile([tokens, 8], block_size=[1, 1]):
        _merge_task(mg_t, mg_h, lse, part, o)

    # R5. W2 per (two row tiles, slot): BF16 rows at the picking tokens' route rows
    for q_pair, q_j in hl.tile([w2_tiles // 2, slot_n], block_size=[1, 1]):
        q_words, q_counts, q_before, q_distinct = _pick_map(picks)
        if q_j.begin < q_distinct:
            q_e = _expert_of(q_words, q_counts, q_before, q_j.begin)
            # (the route rows here, not in a helper: a helper's load over a 10-wide arange
            # traces as 16 wide)
            q_t = hl.arange(m_rows)
            q_hits = hl.load(ids, [q_t[:, None], hl.arange(top_k)[None, :]]) == q_e
            q_pick = torch.sum(torch.where(q_hits, hl.arange(top_k)[None, :], 0), dim=1)
            q_used = (torch.sum(q_hits.to(torch.int32), dim=1) > 0) & (q_t < tokens)
            q_route = q_t * top_k + q_pick
            for q_half in hl.static_range(2):
                q_tile = q_pair.begin * 2 + q_half
                q_acc = hl.zeros([128, m_rows], dtype=torch.float32)
                for q_s in hl.tile(w2_steps, block_size=1):
                    q_acc = hl.dot_scaled(
                        w2[q_e, q_tile * 128 + hl.arange(128), q_s.begin, :],
                        scale_tile(
                            w2_s[q_e, q_tile, q_s.begin * 4 + hl.arange(4), :], 2
                        ),
                        "e2m1",
                        z_q[q_j.begin, :, q_s.begin, :].T,
                        z_s[q_s.begin, q_j.begin, :, :].reshape(m_rows, 8),
                        "e4m3",
                        acc=q_acc,
                        out_dtype=torch.float32,
                    )
                _w2_epilogue(q_acc, g2, q_route, q_used, q_tile)

    # A3. o_proj in K chunks -> this rank's partials (BF16), one a chunk
    for op_n, op_c in hl.tile([hidden, op_chunks], block_size=[op_rows, 1]):
        op_acc = hl.zeros([op_n, m_rows], dtype=torch.float32)
        for op_k in hl.tile(op_steps, block_size=1):
            op_step = op_c.begin * op_steps + op_k.begin
            op_acc = hl.dot(w_o[op_n, op_step, :], o_k[:, op_step, :].T, acc=op_acc)
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm_o[op_c.begin, :, op_n] = op_acc.T.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # A4. the partials in rank order (BF16: the all-reduce's row), the wide-residual write,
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

    # R6. finalize per (token, 512 columns): the routes weighted in pick order (FP32), BF16
    for f2_t, f2_c in hl.tile([tokens, latent // cols], block_size=[1, 1]):
        _finalize_task(f2_t, f2_c, g2, wts, r_out)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = attn_out.RING_LOADS | frozenset(
    ["w13", "w13_s", "x_q", "x_s", "w2", "w2_s", "z_q", "z_s"]
)
EXPERTS = (
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "ids",
    "wts",
    "picks",
    "x_q",
    "x_s",
    "z_q",
    "z_s",
    "g2",
    "r_out",
)


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    # 5 stages up to 16 rows; at 32 the sparse MQA's SMEM beside the ring leaves room for 4
    m = int(
        bound.fake_args[
            list(m5f_attn_out_experts_tp4.signature.parameters).index("o")
        ].size(0)
    )
    stages = int(os.environ.get("M5F_SOUT_STAGES", "0")) or (5 if m <= 16 else 4)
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


def kernel_args(
    q,
    slots,
    lengths,
    kv: dict,
    w: dict,
    streams,
    symm_o,
    group_name,
    xr,
    rw: dict,
    experts: dict,
    out=None,
    r_out=None,
    eps=_setup.NORM_EPS,
    clamp=_setup.CLAMP,
):
    """``m5f_attn_out_experts_tp4``'s arguments: the attention out MK's
    (``m5f_attn_out_tp4.kernel_args``; ``symm_o`` [OP_CHUNKS, rows(T), 5632]), then the routed
    experts' (``_routed.tensor_args``: the expert views, the routed scratch the head filled,
    ``r_out`` [T, 1536] BF16, default scratch; ``xr``/``rw`` as the head's launch)."""
    tokens = q.size(0)
    M = rows(tokens)
    assert symm_o.size(1) == M, (tuple(symm_o.shape), tokens)
    sc = attn_out.scratch(q.device, tokens, w["reads"].size(0), M)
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
        *_routed.tensor_args(EXPERTS, xr, rw, experts, tokens, r_out),
        group_name,
        eps,
        (_setup.HEAD_D**-0.5) * math.log2(math.e),
        attn_out.pick_block(tokens),
        tail_rows(tokens),
        int(os.environ.get("M5F_OPO_ROWS", "64")),
        float(clamp),
    )


def compile_kernel(args: tuple):
    return _setup.compile_for_width(
        m5f_attn_out_experts_tp4, "SOUT", mk_config, args, "lengths"
    )


def arg(args: tuple, name: str) -> torch.Tensor:
    return args[list(m5f_attn_out_experts_tp4.signature.parameters).index(name)]


def routed_out(args: tuple) -> torch.Tensor:
    """The launch's routed latent partial [T, 1536] (BF16)."""
    return arg(args, "r_out")


# ---------------------------------------------------------------------------- check / timing

NREADS = int(os.environ.get("NREADS", "2"))
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))


def picked_slots(fa: tuple, lengths, page_table) -> torch.Tensor:
    """Each row's keys as SGLang's top-k picks them, in PyTorch: a short request's rows the
    front's slots (all its keys), a long one's its 2048 largest logits (any order)."""
    logits = front_routed.arg(fa, "logits")
    slots = front_routed.arg(fa, "slots").clone()
    page = _setup.PAGE
    for t in range(slots.size(0)):
        n = int(lengths[(t // 4) * 4 + 3])
        if n > _setup.TOPK:
            n = int(lengths[t])
            pos = torch.topk(logits[t, :n], _setup.TOPK).indices
            slots[t] = (page_table[t, pos // page] * page + pos % page).to(torch.int32)
    return slots


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    """The head launch (``m5f_attn_front_routed_tp4``), the picks in PyTorch, then this launch:
    the attention outputs against the out MK on the same queries and picks (2e-2: its rows);
    the routed partial against PyTorch and FlashInfer's CuteDSL experts on the head's latent
    and routes."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    w = _setup.attn_weights(SIM_WORLD or world, rank=rank, device=device)
    w["reads"] = w["reads"][:NREADS].contiguous()
    w["norm_next"] = w["norm_next"][:NREADS].contiguous()
    rw = synthetic(0, device)
    ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
    ok = True
    H = _setup.HIDDEN
    for B in front_routed.REQS:
        T = B * _setup.WINDOW
        kv, pt_rows, lengths, loc, x, xr, ctxs = front_routed.inputs(B, device, B)
        fa = front_routed.kernel_args(
            x, w, loc, lengths, pt_rows, kv, xr, rw, ev, SCALE
        )
        front_routed.compile_kernel(fa)(*fa)
        torch.cuda.synchronize()
        q = front_routed.arg(fa, "q_out")
        slots = picked_slots(fa, lengths, pt_rows)
        g = torch.Generator(device=device).manual_seed(31 + B)  # replicated streams
        streams = torch.randn(T, 3, H, generator=g, device=device) * 2.0
        streams0 = streams.clone()
        symm8 = symmetric_buffer(
            (attn_out.OP_CHUNKS, attn_out.rows(T), H),
            torch.bfloat16,
            group.group_name,
            device,
        )
        dist.barrier()
        oa = attn_out.kernel_args(
            q, slots, lengths, kv, w, streams0, symm8, group.group_name
        )
        attn_out.compile_kernel(oa)(*oa)
        torch.cuda.synchronize()
        o_ref = attn_out.scratch(device, T, NREADS)["o"][:T].clone()
        out_ref = oa[
            list(attn_out.m5f_attn_out_tp4.signature.parameters).index("out")
        ].clone()
        symm = symmetric_buffer(
            (attn_out.OP_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
        )
        dist.barrier()
        args = kernel_args(
            q, slots, lengths, kv, w, streams, symm, group.group_name, xr, rw, ev
        )
        compile_kernel(args)(*args)
        torch.cuda.synchronize()
        lines = []
        ok &= report(lines, "attention out", arg(args, "o")[:T], o_ref, 2e-2)
        ok &= report(lines, "streams", streams, streams0, 2e-2)
        ok &= report(lines, "next inputs", arg(args, "out"), out_ref, 2e-2)
        ids, wt = arg(args, "ids")[:T], arg(args, "wts")[:T]
        xq = arg(args, "x_q")[0].view(rows(T), -1)[:T].contiguous()
        xs = (
            arg(args, "x_s")[0]
            .view(-1, rows(T), 8)[:, :T]
            .permute(1, 0, 2)
            .reshape(T, -1)
            .contiguous()
        )
        xd = (
            xq.float().view(T, -1, 32) * torch.exp2(xs.float() - 127.0)[..., None]
        ).view(T, -1)
        r = routed_out(args)
        ok &= report(
            lines, "routed out vs torch", r, reference_experts(xd, ids, wt, rw), 2e-2
        )
        fi = flashinfer_experts(xq, xs, ids.contiguous(), wt.contiguous(), rw)
        if fi is not None:
            ok &= report(lines, "routed out vs FlashInfer", r, fi, 2e-2)
        if verbose:
            say(f"rank{rank} B={B} T={T} ctxs={ctxs}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_attn_out_experts_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    """This launch alone (its head launch run once ahead of the timing)."""
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    H = _setup.HIDDEN
    results = {}
    for B in front_routed.REQS:
        T = B * _setup.WINDOW
        symms = [
            symmetric_buffer(
                (attn_out.OP_CHUNKS, rows(T), H),
                torch.bfloat16,
                group.group_name,
                device,
            )
            for _ in range(2)
        ]
        calls = []
        for li in range(layers):
            w = _setup.attn_weights(
                SIM_WORLD or world, rank=rank, seed=li, device=device
            )
            w["reads"] = w["reads"][:NREADS].contiguous()
            w["norm_next"] = w["norm_next"][:NREADS].contiguous()
            rw = synthetic(li, device)
            ev = weight_views(rw["w13"], rw["w13_scale"], rw["w2"], rw["w2_scale"])
            kv, pt_rows, lengths, loc, x, xr, _ctxs = front_routed.inputs(B, device, li)
            fa = front_routed.kernel_args(
                x, w, loc, lengths, pt_rows, kv, xr, rw, ev, SCALE
            )
            front_routed.compile_kernel(fa)(*fa)
            torch.cuda.synchronize()
            slots = picked_slots(fa, lengths, pt_rows)
            streams = torch.randn(T, 3, H, device=device)
            args = kernel_args(
                front_routed.arg(fa, "q_out").clone(),
                slots,
                lengths,
                kv,
                w,
                streams,
                symms[li % 2],
                group.group_name,
                xr,
                rw,
                ev,
                r_out=torch.zeros(
                    T, _setup.LATENT, device=device, dtype=torch.bfloat16
                ),
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose and rank == 0:
            say(
                f"m5f_attn_out_experts_tp4 B={B} T={T}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_attn_out_experts_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_attn_out_experts_tp4",
            world_size=world,
            signal_pad_bytes=SIGNAL_PAD_BYTES,
        )
    try:
        if os.environ.get("SKIP_CHECK") != "1":
            correctness_check(group)
        if not check_only:
            benchmark(group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
