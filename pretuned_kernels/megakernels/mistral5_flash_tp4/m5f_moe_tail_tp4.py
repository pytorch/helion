# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash latent-MoE output side for a TP4 speculative-verify step (1-8 requests'
NEXTN windows of 4 rows: T = 4..32 tokens) as one persistent Gluon megakernel: from the
routed experts' latent partials (this rank's 1792 intermediate rows of every expert,
FlashInfer's output, in a symmetric buffer) and the shared expert's input to the next
block's input(s). SGLang #59465's ``Mistral5ShortcutMoELayer`` after its experts:

- the routed latent partials all-reduced (rank order, FP32, BF16 sum), the latent RMSNorm
  (1536, BF16) and fc2_latent (BF16; replicated in the model, here each rank computes
  1/world of its rows) -> the routed update (BF16);
- the shared expert's TP shard: up_proj (BF16) -> clamped relu2 (relu(16 tanh(x / 16))^2
  in FP32, BF16) -> down_proj (BF16) plus this rank's rows of the routed update -> this
  rank's partial (symmetric memory);
- the partials summed in rank order (FP32, BF16: shared expert + routed update), the 3-stream
  wide-residual write ``Y_k = retention_k X_k + write_k U`` (FP32, in place) and the next
  block's ``R`` reads (1 or 2) ``RMSNorm(bf16(sum_k read_k Y_k)) * w`` (BF16).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  0. the routed latent partial published to symmetric memory, per token;
  1. up_proj: 128-row tiles x K chunks (FP32 partials);
  2. the routed all-reduce + latent norm, per token;
  3. fc2_latent: this rank's 1/world of the rows in 64-row tiles (the full K);
  4. the activation per (8 tokens, 256 intermediate columns);
  5. down_proj: 64-row tiles (one K chunk: one partial, the all-reduce's bytes once) ->
     this rank's partial (BF16), its fc2 rows plus the routed update;
  6-7. the tail per (token, 512 columns) in two roots (a row-wide sum of squares apart).

    NVSHMEM_DISABLE_CUDA_VMM=1 PYTHONPATH=. \\
      python -m torch.distributed.run --standalone --nproc-per-node=4 \\
      pretuned_kernels/megakernels/mistral5_flash_tp4/m5f_moe_tail_tp4.py [--check]
"""

from __future__ import annotations

import functools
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
from pretuned_kernels.megakernels._ring_config import compiled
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

UP_CHUNKS = int(
    os.environ.get("M5F_UP_CHUNKS", "4")
)  # up_proj's K chunks (FP32 partials)
DN_CHUNKS = int(
    os.environ.get("M5F_DN_CHUNKS", "1")
)  # down_proj's K chunks (BF16 partials)


def rows(tokens: int) -> int:
    """The MMA token rows: T rounded up to a power of two from 8; rows past T zero."""
    return max(8, 1 << (tokens - 1).bit_length())


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    persistent_reserved_sms=_setup.reserved_sms("MOE"),
    wait_deadline_s=20,
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def m5f_moe_tail_tp4(
    x_k,  # [M, 44, 128] bf16: the shared expert's input by K step (rows past T zero)
    w_up,  # [I, 44, 128] bf16: this rank's up_proj rows by K step
    w_down,  # [5632, I / 128, 128] bf16: down_proj rows by K step
    fc2_norm,  # [1536] bf16
    w_fc2,  # [5632, 12, 128] bf16: fc2_latent rows by K step
    streams,  # [T, 3, 5632] fp32: the wide residual, updated in place
    conn,  # [2, 3] fp32: the moe connection's write weights, retentions
    reads,  # [R, 3] fp32: the next block's read weights
    norm_next,  # [R, 5632] bf16: the next block's input norm weights
    routed_in,  # [T, 1536] bf16: this rank's routed latent partial (the experts' output)
    symm_r,  # [T, 1536] bf16 symmetric: the same, published for the peers
    # scratch
    up_part,  # [UP_CHUNKS, M, I] fp32
    lat,  # [M, 1536] bf16: the normed routed latent (rows past T zero)
    lat_k,  # [M, 12, 128] bf16: the same rows by K step (ring)
    routed,  # [5632, M] fp32: the routed update (BF16 values), this rank's fc2 rows only
    h,  # [M, I] bf16: the activation (rows past T zero)
    h_k,  # [M, I / 128, 128] bf16: the same rows by K step (ring)
    symm_s,  # [DN_CHUNKS, T, 5632] bf16 symmetric: this rank's shared expert partials
    rd,  # [R, T, 5632] fp32: the reads (BF16 values)
    ss,  # [R, T, 11] fp32: their squares per column block
    out,  # [R, T, 5632] bf16 out: the next block's input(s)
    group_name: hl.ProcessGroupName,
    eps: hl.constexpr,
    clamp: hl.constexpr,
    up_rows: hl.constexpr,  # up_proj's rows a task
    tail_rows: hl.constexpr,  # the wide-residual tail's tokens a task
    dn_rows: hl.constexpr,  # down_proj's rows a task
    f2_rows: hl.constexpr,  # fc2_latent's rows a task
    f2_lo: hl.constexpr,  # this rank's fc2_latent rows [f2_lo, f2_hi) (1/world of them)
    f2_hi: hl.constexpr,
) -> None:
    m_rows, k_steps, _ = x_k.shape
    inter = w_up.size(0)
    hidden = streams.size(2)
    tokens = streams.size(0)
    latent = symm_r.size(1)
    lat_steps = w_fc2.size(1)
    down_steps = w_down.size(1)
    chunks = up_part.size(0)
    dn_chunks = symm_s.size(0)
    chunk_steps = k_steps // chunks
    n_reads = reads.size(0)
    remote_r = torch.ops.symm_mem.get_remote_tensors(symm_r, group_name)
    remote_s = torch.ops.symm_mem.get_remote_tensors(symm_s, group_name)

    hl.pdl_wait()
    hl.prefetch_code()

    # 0. publish the routed latent partial (the peers' all-reduce reads wait on these stores)
    for pb_t in hl.tile(tokens, block_size=1):
        symm_r[pb_t.begin, :] = routed_in[pb_t.begin, :]

    # 1. up_proj: FP32 partials of K chunks (BF16 MMAs)
    for up_n, up_c in hl.tile([inter, chunks], block_size=[up_rows, 1]):
        up_acc = hl.zeros([up_n, m_rows], dtype=torch.float32)
        for up_k in hl.tile(chunk_steps, block_size=1):
            up_step = up_c.begin * chunk_steps + up_k.begin
            up_acc = hl.dot(w_up[up_n, up_step, :], x_k[:, up_step, :].T, acc=up_acc)
        up_part[up_c.begin, :, up_n] = up_acc.T[None, :, :]

    # 2. the routed latent partials in rank order (FP32, BF16), the latent RMSNorm (BF16)
    for ar_t in hl.tile(tokens, block_size=1):
        ar_u = hl.zeros([latent], dtype=torch.float32)
        for peer in remote_r:
            ar_u = ar_u + peer[ar_t.begin, :].to(torch.float32)
        ar_u = ar_u.to(torch.bfloat16).to(torch.float32)
        ar_rstd = torch.rsqrt(torch.sum(ar_u * ar_u) / latent + eps)
        lat[ar_t.begin, :] = (ar_u * ar_rstd * fc2_norm[:].to(torch.float32)).to(
            torch.bfloat16
        )

    # 3. fc2_latent (replicated in the model) over the normed latent, this rank's 1/world of
    # its rows -> the routed update (BF16 values); the down_proj partials carry it to the
    # peers (the all-reduce sums every rank's rows)
    for f2_n in hl.tile(f2_lo, f2_hi, block_size=f2_rows):
        f2_acc = hl.zeros([f2_n, m_rows], dtype=torch.float32)
        for f2_k in hl.tile(lat_steps, block_size=1):
            f2_acc = hl.dot(
                w_fc2[f2_n, f2_k.begin, :], lat_k[:, f2_k.begin, :].T, acc=f2_acc
            )
        routed[f2_n, :] = f2_acc.to(torch.bfloat16).to(torch.float32)

    # 4. the activation: the up partials in chunk order (BF16: the GEMM's output), the
    # clamped relu2 (FP32), BF16
    for ac_t, ac_c in hl.tile([tokens, inter], block_size=[8, 256]):
        ac_x = hl.zeros([ac_t, ac_c], dtype=torch.float32)
        for ac_p in hl.static_range(chunks):
            ac_x = ac_x + up_part[ac_p, ac_t, ac_c]
        ac_x = ac_x.to(torch.bfloat16).to(torch.float32)
        ac_y = clamp * torch.tanh(ac_x * (1.0 / clamp))
        ac_y = torch.where(ac_y > 0.0, ac_y, 0.0)
        h[ac_t, ac_c] = (ac_y * ac_y).to(torch.bfloat16)

    # 5. down_proj in K chunks -> this rank's partials (BF16), one a chunk; chunk 0 of this
    # rank's fc2 rows adds the routed update
    for dn_n, dn_c in hl.tile([hidden, dn_chunks], block_size=[dn_rows, 1]):
        dn_acc = hl.zeros([dn_n, m_rows], dtype=torch.float32)
        for dn_k in hl.tile(down_steps // dn_chunks, block_size=1):
            dn_step = dn_c.begin * (down_steps // dn_chunks) + dn_k.begin
            dn_acc = hl.dot(w_down[dn_n, dn_step, :], h_k[:, dn_step, :].T, acc=dn_acc)
        dn_own = (dn_n.index >= f2_lo) & (dn_n.index < f2_hi) & (dn_c.begin == 0)
        dn_acc = dn_acc + hl.load(
            routed, [dn_n, slice(None)], extra_mask=dn_own[:, None]
        )
        # (every row, unmasked: one tile a task filling the buffer, the peers' reads
        # wait for each tile in band instead of for the whole root)
        symm_s[dn_c.begin, :, dn_n] = dn_acc.T.to(torch.bfloat16)

    hl.pdl_launch_dependents()
    # 6. the partials in rank order (shared expert + routed update), the wide-residual write,
    # the next reads (BF16) + their squares
    # (over every row of the partials: the in-band transport has each rank read all of
    # them; a row past T reads and drops them)
    for ta_t, ta_c in hl.tile([m_rows, hidden], block_size=[tail_rows, 512]):
        ta_u = hl.zeros([ta_t, ta_c], dtype=torch.float32)
        for peer in remote_s:
            for ta_c2 in hl.static_range(dn_chunks):
                ta_u = ta_u + peer[ta_c2, ta_t, ta_c].to(torch.float32)
        if ta_t.begin < tokens:
            _wide_tail_a(ta_u, ta_t, ta_c, streams, conn, reads, rd, ss, n_reads)
    # the next block's input norm(s)
    for tb_t, tb_c in hl.tile([tokens, hidden], block_size=[tail_rows, 512]):
        _wide_tail_b(tb_t, tb_c, rd, ss, norm_next, out, n_reads, hidden, eps)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(["x_k", "w_up", "lat_k", "w_fc2", "h_k", "w_down"])


def mk_config(bound) -> helion.Config:
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    stages = int(os.environ.get("M5F_MOE_STAGES", "0")) or 8
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=stages,
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
        cross_loop_transport=lamport_transports(bound),
    )


@functools.cache
def scratch(
    device: torch.device, tokens: int, reads: int, inter: int
) -> dict[str, torch.Tensor]:
    f32, bf16 = torch.float32, torch.bfloat16
    M, H, L = rows(tokens), _setup.HIDDEN, _setup.LATENT

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "up_part": z(UP_CHUNKS, M, inter),
        "lat": z(M, L, dtype=bf16),
        "routed": z(H, M),
        "h": z(M, inter, dtype=bf16),
        "rd": z(reads, tokens, H),
        "ss": z(reads, tokens, H // 512),
        "out": z(reads, tokens, H, dtype=bf16),
    }


def kernel_args(
    x,
    w: dict,
    streams,
    routed_in,
    symm_r,
    symm_s,
    group_name,
    eps=_setup.NORM_EPS,
    clamp=_setup.CLAMP,
    out=None,
):
    """``m5f_moe_tail_tp4``'s arguments: the shared expert's input ``x`` [rows(T), 5632]
    (contiguous BF16, rows past T zero), the weights (``_setup.moe_tail_weights``), the
    residual ``streams`` [T, 3, 5632] (sets T), the routed latent partial ``symm_r`` and the
    shared partial ``symm_s`` (symmetric); ``out`` [R, T, 5632] BF16 (default: scratch) takes
    the next block's input(s)."""
    tokens = streams.size(0)
    m, hidden = x.shape
    assert m == rows(tokens), (m, tokens)
    inter = w["w_up"].size(0)
    L = w["w_fc2"].size(1)
    sc = scratch(x.device, tokens, w["reads"].size(0), inter)
    return (
        x.view(m, hidden // 128, 128),
        w["w_up"].view(inter, hidden // 128, 128),
        w["w_down"].view(hidden, inter // 128, 128),
        w["fc2_norm"],
        w["w_fc2"].view(hidden, L // 128, 128),
        streams,
        w["conn"],
        w["reads"],
        w["norm_next"],
        routed_in,
        symm_r,
        sc["up_part"],
        sc["lat"],
        sc["lat"].view(m, L // 128, 128),
        sc["routed"],
        sc["h"],
        sc["h"].view(m, inter // 128, 128),
        symm_s,
        sc["rd"],
        sc["ss"],
        sc["out"] if out is None else out,
        group_name,
        eps,
        clamp,
        int(os.environ.get("M5F_UP_ROWS", "64")),
        tail_rows(tokens),
        int(os.environ.get("M5F_DN_ROWS", "64")),
        int(os.environ.get("M5F_F2_ROWS", "64")),
        *w["f2_span"],
    )


def compile_kernel(args: tuple):
    return compiled(m5f_moe_tail_tp4, mk_config, args)


# ---------------------------------------------------------------------------- check / timing

REQS = tuple(int(b) for b in os.environ.get("REQS", "1,2,4,8").split(","))
NREADS = int(os.environ.get("NREADS", "2"))
SIM_WORLD = int(os.environ.get("SIM_WORLD", "0"))


def correctness_check(group: dist.ProcessGroup, verbose: bool = True) -> None:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    wts = _setup.moe_tail_weights(SIM_WORLD or world, rank=rank, device=device)
    wts["reads"] = wts["reads"][:NREADS].contiguous()
    wts["norm_next"] = wts["norm_next"][:NREADS].contiguous()
    ok = True
    W = _setup.WINDOW
    H, L = _setup.HIDDEN, _setup.LATENT
    for B in REQS:
        T = B * W
        g = torch.Generator(device=device).manual_seed(21 + B + 100 * rank)
        x = torch.randn(T, H, generator=g, device=device).to(torch.bfloat16)
        xpad = torch.zeros(rows(T), H, device=device, dtype=torch.bfloat16)
        xpad[:T] = x
        lat_part = (torch.randn(T, L, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        gs = torch.Generator(device=device).manual_seed(31 + B)  # replicated streams
        streams0 = torch.randn(T, 3, H, generator=gs, device=device) * 2.0
        streams = streams0.clone()
        symm_r = symmetric_buffer((T, L), torch.bfloat16, group.group_name, device)
        symm_s = symmetric_buffer(
            (DN_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
        )
        dist.barrier()
        args = kernel_args(
            xpad, wts, streams, lat_part, symm_r, symm_s, group.group_name
        )
        fn = compile_kernel(args)
        fn(*args)
        torch.cuda.synchronize()
        sc = scratch(device, T, NREADS, wts["w_up"].size(0))
        lines = []
        part = _setup.mlp_partial(x, wts["w_up"], wts["w_down"])
        lats = [torch.empty_like(lat_part) for _ in range(world)]
        dist.all_gather(lats, lat_part, group=group)
        routed = _setup.routed_finish(
            sum(p.float() for p in lats), wts["fc2_norm"], wts["w_fc2"]
        )
        lo, hi = wts["f2_span"]
        own = torch.zeros_like(routed)
        own[:, lo:hi] = routed[:, lo:hi]
        ok &= report(
            lines,
            "routed update",
            sc["routed"][lo:hi, :T].T.to(torch.bfloat16),
            routed[:, lo:hi],
            2e-2,
        )
        part = (
            part.float() + own.float()
        )  # chunk 0 of this rank's fc2 rows carries the update
        ok &= report(lines, "partial", symm_s[:, :T].float().sum(0), part, 2e-2)
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part.contiguous(), group=group)
        usum = (
            sum(parts).to(torch.bfloat16).float()
        )  # (SIM_WORLD: rank 0's fc2 rows only)
        ref_y, ref_out = _setup.wide_tail(
            usum, streams0, wts["conn"], wts["reads"], wts["norm_next"]
        )
        ok &= report(lines, "streams out", streams, ref_y, 2e-2)
        ok &= report(lines, "next inputs", sc["out"], ref_out, 2e-2)
        if verbose:
            say(f"rank{rank} B={B} T={T}\n" + "\n".join(lines))
    verdict(ok, group, "m5f_moe_tail_tp4")


def benchmark(group: dist.ProcessGroup, verbose: bool = True) -> dict:
    rank, world = group.rank(), group.size()
    device = torch.device("cuda", torch.cuda.current_device())
    layers = int(os.environ.get("LAYERS", "4"))
    sets = []
    for li in range(layers):
        w = _setup.moe_tail_weights(
            SIM_WORLD or world, rank=rank, seed=li, device=device
        )
        w["reads"] = w["reads"][:NREADS].contiguous()
        w["norm_next"] = w["norm_next"][:NREADS].contiguous()
        sets.append(w)
    W = _setup.WINDOW
    H, L = _setup.HIDDEN, _setup.LATENT
    results = {}
    for B in REQS:
        T = B * W
        x = torch.zeros(rows(T), H, device=device, dtype=torch.bfloat16)
        x[:T] = torch.randn(T, H, device=device).to(torch.bfloat16)
        streams = torch.randn(T, 3, H, device=device)
        symm_rs = [
            symmetric_buffer((T, L), torch.bfloat16, group.group_name, device)
            for _ in range(2)
        ]
        symm_ss = [
            symmetric_buffer(
                (DN_CHUNKS, rows(T), H), torch.bfloat16, group.group_name, device
            )
            for _ in range(2)
        ]
        routed_in = torch.randn(T, L, device=device).to(torch.bfloat16)
        calls = []
        for li, w in enumerate(sets):
            args = kernel_args(
                x,
                w,
                streams,
                routed_in,
                symm_rs[li % 2],
                symm_ss[li % 2],
                group.group_name,
            )
            calls.append((compile_kernel(args), args))

        def step(calls=calls):
            for fn, a in calls:
                fn(*a)

        med, best = graph_time(step, len(calls), reps=4)
        results[B] = med
        if verbose and rank == 0:
            say(
                f"m5f_moe_tail_tp4 B={B} T={T}: {med:.1f} us/launch (min {best:.1f}), {layers} weight sets"
            )
    return results


def main() -> None:
    check_only = "--check" in sys.argv
    world = int(os.environ["WORLD_SIZE"])
    if world == 1:
        _rank, _local, group = initialize_group("m5f_moe_tail_tp4")
    else:
        _rank, _local, group = initialize(
            kernel_name="m5f_moe_tail_tp4",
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
