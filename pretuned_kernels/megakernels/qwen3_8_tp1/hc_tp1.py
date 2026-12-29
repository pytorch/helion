# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) gated-residual boundary as one Gluon
megakernel (``_hc``): the write of a sublayer's output into the 4 residual
streams and the read of the next sublayer's input, for a verify window of T <= 32
rows (the weight-streaming roots' token tile: 8 rows up to T = 8, else T padded to 16 or 32). It replaces SGLang's ``GatedResidual.combine`` (+ the next ``hc_norm``) and
the next ``GatedResidual.mix`` (CuTe split-K down / up): 5 launches.

Images (constexpr):
- ``write`` and ``inject`` (the 94 boundaries inside the stack): streams + block
  output + the write's gate logits in; R', the next sublayer's input x and the
  next write's gate logits out;
- ``write`` off (the first read of the stack, and the PLE layer's read after its
  embedding joins the streams): R in, x and gate logits out;
- ``inject`` off (the last layer's FFN write + the stack's final mixer): R' and x
  out, no gate logits;
- ``read`` off (the write before the PLE layer, whose embedding joins the streams
  before its read): the prep root alone, R' out;
- the block output BF16, or FP32 (a producer's FP32 sum without a final conversion
  root, the GDN mixer MK's out_proj atomics): rounded to BF16 on load (the same R' and
  x bits as the BF16 output); the BF16 images' device code is unchanged;
- ``route`` on (an FFN read whose MoE block runs moe_tp1 with ``route_in``): the up
  tasks also add the next MoE's router logits of their 32 columns of x into
  ``route_logits`` (FP32 atomics). Contract: route_logits is zero when the launch
  starts; the MoE launch that consumes it (moe_tp1 ``route_in``, next on the stream)
  zeroes it after its routing reads it. A route launch must always be followed by its
  consumer (or the buffer zeroed).

Roots, in launch order (one persistent CTA per SM, TMA ring, dynamic dispatch):
  1. prep: 20 chunk tasks per 4 window rows (8 at T = 32): R' (stored), y = bf16(R'
     (1 + w)), the chunks' sums of squares;
  2. down: 5 Wd row tiles x 20 chunks (100 tasks), y streamed beside the weights;
  3. finalize: 10 tasks of 32 low-rank values;
  4. up: 80 tasks of 32 hidden columns x 4 branches -> x and the gate logits.
From 2 to 8 rows (the read images) no down task waits for a prep task: each builds its
chunk's y and sum of squares from the inputs itself (the prep root keeps the write),
keeps a copy of the sums per Wd row tile (``sq_rep``), so that a finalize task waits
for its own row tile's 20 down tasks only, and the finalize tasks are 20 of 16 values.

``main()`` checks the kernel against a torch reference on synthetic weights and
times it with cold weights (``LAYERS`` copies back to back in one CUDA graph)::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/hc_tp1.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys

from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.qwen3_8_tp1 import _hc
import torch

import helion
import helion.language as hl

# The token tile (the MMAs' N): 16 rows, tcgen05's floor (8 lowers to mma.sync).
TOKB = int(os.environ.get("Q38_HC_TOKB", "16"))


def _chunk_gate(chunk, tt, qlog):
    """[tt] the write gate of chunk ``chunk``'s branch: ``_hc.gates`` of that branch alone."""
    lane = hl.arange(_hc.UP_LANES)
    branch = hl.arange(1) + chunk // 5
    q = hl.load(
        qlog,
        [tt.index[:, None, None], branch[None, :, None], lane[None, None, :]],
        extra_mask=(lane < _hc.UP_TASKS)[None, None, :],
    )
    return 2.0 * torch.sigmoid(torch.sum(torch.sum(q, dim=2), dim=1) * 0.25)


def _finalize_rep(ft, tt, d_part, sq_rep, tvec):
    """``_hc.finalize`` with the chunks' sums of squares from ``sq_rep`` [T, 5, 20] (a copy per 64-row tile of Wd,
    written by that tile's down tasks): a finalize task reads only its own row tile's down tasks' outputs."""
    lane = hl.arange(_hc.LANES)
    dp = hl.load(
        d_part,
        [tt.index[:, None, None], ft.index[None, :, None], lane[None, None, :]],
        extra_mask=(lane < _hc.CHUNKS)[None, None, :],
    )  # [tt, ft, 32]
    rep = hl.arange(1) + ft.begin // 64
    sq = hl.load(
        sq_rep,
        [tt.index[:, None, None], rep[None, :, None], lane[None, None, :]],
        extra_mask=(lane < _hc.CHUNKS)[None, None, :],
    )
    ln = lane[None, :]
    sq = torch.sum(sq, dim=1)  # [tt, 32]
    rs = [
        torch.rsqrt(
            torch.sum(torch.where((ln >= 5 * b) & (ln < 5 * b + 5), sq, 0.0), dim=1)
            / _hc.HIDDEN
            + _hc.EPS
        )
        for b in range(_hc.BRANCHES)
    ]
    scale = torch.where(
        ln < 5,
        rs[0][:, None],
        torch.where(
            ln < 10,
            rs[1][:, None],
            torch.where(ln < 15, rs[2][:, None], rs[3][:, None]),
        ),
    )  # [tt, 32]
    pre = torch.sum(dp * scale[:, None, :], dim=2) * 0.25
    tvec[tt, ft] = (pre * torch.sigmoid(pre)).to(torch.bfloat16)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_hc(
    r,  # [T, 4, 2560] bf16: the residual streams in
    r_c,  # [T, 20, 512] bf16: the same, by chunk (a distinct view)
    out,  # [T, 2560] bf16 or fp32 (rounded to bf16 on load): the block output (``write``)
    out_c,  # [T, 5, 512]: the same, by chunk
    qlog,  # [T, 4, 80] fp32: this write's gate logit partials (``write``)
    w1,  # [4, 2560] bf16: the read's hc_norm.weight (Gemma: x^ scales by 1 + w)
    w1_f,  # [10240] bf16: the same, flat
    wd_c,  # [320, 20, 512] bf16: input_mix_weight_down by chunk
    wu_p,  # [4, 2560, 320] bf16: input_mix_weight_up by branch
    inj,  # [4, 4, 2560] bf16: the read's block_inject_weight (``inject``)
    y_c,  # [T, 20, 512] bf16 scratch: bf16(R' (1 + w))
    d_part,  # [T, 320, 20] fp32 scratch
    sq_part,  # [T, 20] fp32 scratch
    tvec,  # [T, 320] bf16 scratch
    r_new_c,  # [T, 20, 512] bf16 out (``write``): R'
    x,  # [T, 2560] bf16 out: the next sublayer's input
    qlog_out,  # [T, 4, 80] fp32 out (``inject``): the next write's gate logit partials
    sq_rep,  # [T, 5, 20] fp32 scratch: the chunks' sums of squares, one copy per 64-row tile of Wd (its down tasks')
    write: hl.constexpr,
    inject: hl.constexpr,
    read: hl.constexpr = True,  # off: the write alone (prep root: R' only)
    route: hl.constexpr = False,  # on: the next MoE's router logits from the read's x (``route_logits``)
    router_w=None,  # [512, 2560] bf16 (``route``): the next MoE block's router (gate) weight
    route_logits=None,  # [rows, 512] fp32 (``route``): x router_w^T added in (FP32 atomics; see the contract below)
) -> None:
    tokens = r.size(0)
    assert tokens <= 32
    # The weight-streaming roots' token tile (the MMAs' N): 8 rows up to 8, else the window padded to 16 or 32 rows
    # (each weight tile streamed once; the ring's boxes of y and the low-rank values past T rows read as zeros).
    tokb = 8 if tokens <= 8 else (16 if tokens <= 16 else 32)
    # From 2 to 8 rows, each down task builds its operand y (and its chunk's sum of squares) from the inputs itself: no
    # down task waits for a prep task (the 5 row tiles of a chunk repeat its small loads). From 16 rows the prep root
    # builds them once a chunk (the repeated loads grow with the rows), and at 1 row too (its broadcast single-row
    # loads make the down tasks slower than the hop they save). A finalize task: 16 low-rank values with own y (20
    # tasks), else 32.
    own_y = read and 1 < tokens <= 8
    ft_rows = 16 if own_y else 32
    hl.pdl_wait()
    hl.prefetch_code()

    # The prep's token tile: 4 rows (20 x ceil(T / 4) tasks: up to 80 by T = 16, half the rows' loads in flight per
    # task), 8 at T = 32 (4-row tasks would be 160, past one wave of 148 SMs).
    prep_rows = 4 if tokens <= 16 else 8
    for pc, pt in hl.tile([20, tokens], block_size=[1, prep_rows]):
        _hc.prep(
            pc,
            pt,
            r_c,
            out_c,
            qlog,
            w1_f,
            r_new_c,
            y_c,
            sq_part,
            write=write,
            read=read and not own_y,
        )

    for nt, kc, tt in hl.tile([320, 20, tokens], block_size=[64, 1, tokb]):
        if read:
            if not own_y:
                acc = hl.zeros([nt, tt], dtype=torch.float32)
                for kk in hl.tile(512, block_size=128):
                    acc = hl.dot(
                        hl.load(
                            wd_c, [nt, kc.begin, kk], eviction_policy="evict_first"
                        ),
                        y_c[tt, kc.begin, kk].T,
                        acc=acc,
                    )
                d_part[tt, nt, kc.begin] = acc.T
            else:
                if write:
                    gk = _chunk_gate(kc.begin, tt, qlog)
                acc = hl.zeros([nt, tt], dtype=torch.float32)
                sq = hl.zeros([tt], dtype=torch.float32)
                for kk in hl.tile(512, block_size=128):
                    rv = r_c[tt, kc.begin, kk].to(torch.float32)
                    if write:
                        rv = (
                            (
                                rv
                                + gk[:, None]
                                * _hc.block_out(out_c[tt, kc.begin % 5, kk])
                            )
                            .to(torch.bfloat16)
                            .to(torch.float32)
                        )
                    sq = sq + torch.sum(rv * rv, dim=1)
                    w1k = 1.0 + hl.load(w1_f, [kc.begin * _hc.CHUNK_K + kk.index]).to(
                        torch.float32
                    )
                    acc = hl.dot(
                        hl.load(
                            wd_c, [nt, kc.begin, kk], eviction_policy="evict_first"
                        ),
                        (rv * w1k[None, :]).to(torch.bfloat16).T,
                        acc=acc,
                    )
                d_part[tt, nt, kc.begin] = acc.T
                sq_part[tt, kc.begin] = sq
                sq_rep[tt, nt.begin // 64, kc.begin] = sq

    for ft, ft_t in hl.tile([320, tokens], block_size=[ft_rows, 8]):
        if read:
            if not own_y:
                _hc.finalize(ft, ft_t, d_part, sq_part, tvec)
            else:
                _finalize_rep(ft, ft_t, d_part, sq_rep, tvec)

    hl.pdl_launch_dependents()
    for uc, ut in hl.tile([2560, tokens], block_size=[32, tokb]):
        if read:
            xn = _hc.up_inputs(uc, ut, r, out, qlog, w1, sq_part, write=write)
            if inject:
                qlog_out[ut, :, uc.id] = _hc.up_logits(xn, uc, inj)
            u_acc = hl.zeros([128, ut], dtype=torch.float32)
            for uk in hl.tile(320, block_size=64):
                u_acc = hl.dot(
                    hl.load(
                        wu_p, [slice(None), uc, uk], eviction_policy="evict_first"
                    ).reshape(128, 64),
                    tvec[ut, uk].T,
                    acc=u_acc,
                )
            if route:
                # The next MoE's router on this task's 32 columns of x: partial logits
                # of the 512 experts, added into route_logits (the MoE's routing reads
                # the sums and zeroes them: ``route`` contract).
                x_tile = _hc.up_mix(u_acc, xn)
                x[ut, uc] = x_tile
                for re in hl.tile(512, block_size=128):
                    if tokb == 8:  # router rows as M, the 8 window rows as N (mma.sync)
                        r_part = hl.dot(
                            hl.load(router_w, [re, uc], eviction_policy="evict_first"),
                            x_tile.T,
                        ).T
                    else:  # the window rows as M (mma.sync)
                        r_part = hl.dot(
                            x_tile,
                            hl.load(
                                router_w, [re, uc], eviction_policy="evict_first"
                            ).T,
                        )
                    hl.atomic_add(route_logits, [ut, re], r_part)
            else:
                x[ut, uc] = _hc.up_mix(u_acc, xn)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(
    os.environ.get("Q38_HC_RING", "wd_c,y_c,wu_p,tvec,router_w").split(",")
)


def mk_config(bound) -> helion.Config:
    """The dot operands through the TMA ring, every other access by pointer; one
    persistent CTA per SM claiming tasks root by root; the ring roots and their
    loops warp-specialized. Every positional list is derived from the bound kernel."""
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    # (the write-only image has one root: no cross-loop dependency to pipeline)
    cross = (
        {}
        if bound.config_spec.cross_loop_pipeline is None
        else {"cross_loop_pipeline": "dynamic"}
    )
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=int(os.environ.get("Q38_HC_STAGES", "6")),
        num_warps=4,
        range_warp_specializes=fields["range_warp_specializes"],
        **cross,
    )


def kernel_args(
    r, out, qlog, pw, outs, write=True, inject=True, read=True, route=None
) -> tuple:
    """``q38_hc``'s arguments: streams ``r`` [T, 10240] BF16, block output ``out`` [T,
    2560] BF16 or FP32 (rounded to BF16 on load) and the write's gate logit partials ``qlog`` [T, 4, 80] FP32
    (``write``; any tensors of those shapes otherwise), the read's prepared weights
    ``pw`` (``_hc.prepared``), ``outs`` = (r_new, x, qlog_out) (``new_outputs``).
    ``route`` = (router_w [512, 2560] BF16, route_logits [rows, 512] FP32): the read
    also adds the next MoE's router logits of x into route_logits (the ``route``
    image; the logits must be zero before the launch, and the consumer zeroes them:
    moe_tp1's ``route_in`` routing)."""
    tokens = r.size(0)
    sc = _hc.scratch(r.device, tokens)
    chunks = (tokens, _hc.CHUNKS, _hc.CHUNK_K)
    return (
        r.view(tokens, _hc.BRANCHES, _hc.HIDDEN),
        r.view(chunks),
        out,
        out.view(tokens, _hc.CHUNKS // _hc.BRANCHES, _hc.CHUNK_K),
        qlog,
        pw["w1"],
        pw["w1"].view(-1),
        pw["wd"],
        pw["wu"],
        pw["inj"],
        *(sc[n] for n in _hc.SCRATCH_ORDER),
        outs[0].view(chunks),
        outs[1],
        outs[2],
        _sq_rep(r.device, tokens),
        bool(write),
        bool(inject),
        bool(read),
        *((True, route[0], route[1]) if route is not None else ()),
    )


@functools.cache
def _sq_rep(device, tokens):
    return torch.zeros(
        tokens, _hc.LOWRANK // 64, _hc.CHUNKS, device=device, dtype=torch.float32
    )


def new_outputs(r: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(r_new [T, 10240] BF16, x [T, 2560] BF16, qlog_out [T, 4, 80] FP32)."""
    tokens = r.size(0)
    return (
        r.new_empty(tokens, _hc.BRANCHES * _hc.HIDDEN),
        r.new_empty(tokens, _hc.HIDDEN),
        r.new_empty(tokens, _hc.BRANCHES, _hc.UP_TASKS, dtype=torch.float32),
    )


def compile_kernel(args: tuple):
    """``q38_hc`` compiled for ``args`` (once per binding)."""
    return compiled(q38_hc, mk_config, args)


# ---------------------------------------------------------------- check and timing


def reference(r, out, gate, w, write=True):
    """FP32 torch reference: (R' [T, 10240], x [T, 2560], the next write's gates
    [T, 4]) for the write gates ``gate`` [T, 4] and the raw BF16 weights ``w``
    (``norm``, ``down``, ``up``, ``inject``)."""
    H, B = _hc.HIDDEN, _hc.BRANCHES
    rf = r.float().view(-1, B, H)
    if write:
        rf = (
            (rf + gate.float()[:, :, None] * out.float()[:, None, :])
            .to(torch.bfloat16)
            .float()
        )
    rstd = torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + _hc.EPS)
    xn = (rf * rstd * (1.0 + w["norm"].float().view(B, H))).flatten(-2)
    t = torch.nn.functional.silu(xn @ w["down"].float().t() / B)
    g = torch.sigmoid(t @ w["up"].float().t())
    xo = (g.view(-1, B, H) * xn.view(-1, B, H)).mean(-2)
    gate_next = None
    if "inject" in w:
        gate_next = 2.0 * torch.sigmoid(xn @ w["inject"].float().t() / B)
    return rf.flatten(-2), xo, gate_next


def synthetic(seed: int, device) -> dict:
    """Random BF16 weights of one GatedResidual at the checkpoint's magnitudes."""
    g = torch.Generator(device=device).manual_seed(seed)
    H, B, L = _hc.HIDDEN, _hc.BRANCHES, _hc.LOWRANK

    def rn(*shape: int, scale):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    return {
        "norm": rn(B * H, scale=0.1),
        "down": rn(L, B * H, scale=0.02),
        "up": rn(B * H, L, scale=0.05),
        "inject": rn(B, B * H, scale=0.02),
    }


def random_qlog(tokens: int, seed: int, device) -> torch.Tensor:
    """Gate logit partials [T, 4, 80] (their sums ~ N(0, 4))."""
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        tokens, _hc.BRANCHES, _hc.UP_TASKS, generator=g, device=device
    ) * (4.0 / _hc.UP_TASKS**0.5)


def _errors(got, ref):
    d = got.float() - ref.float()
    return d.abs().max().item(), (d.norm() / ref.float().norm().clamp_min(1e-30)).item()


def correctness_check(
    tokens_list=(4, 8, 1, 16, 32, 12, 24), verbose: bool = True
) -> bool:
    """Each image against ``reference`` on synthetic weights and inputs: R' (BF16
    rounding of the same sum: within 1e-2), x and the next gates within 1e-2
    relative RMS; a second launch bitwise equal, and once more after the scratch
    and outputs are filled with NaN. The ``route`` image also: the router logits
    (zeroed before each launch, the contract) against x router_w^T of the kernel's
    own x within 1e-2 (FP32 atomics: reruns within 1e-2), rows past T zero."""
    device = torch.device("cuda")
    ok = True
    for tokens in tokens_list:
        images = (
            (True, True, True, False),
            (False, True, True, False),
            (True, False, True, False),
            (True, False, False, False),
        )
        for write, inject, read, route in (*images, (True, True, True, True)):
            w = synthetic(7 + tokens, device)
            if not inject:
                w = {k: v for k, v in w.items() if k != "inject"}
            pw = _hc.prepared(w)
            g = torch.Generator(device=device).manual_seed(3)
            r = (torch.randn(tokens, 4 * 2560, generator=g, device=device) * 4).to(
                torch.bfloat16
            )
            out = (torch.randn(tokens, 2560, generator=g, device=device) * 2).to(
                torch.bfloat16
            )
            qlog = random_qlog(tokens, 11, device)
            outs = new_outputs(r)
            rbuf = None
            if route:
                router_w = (
                    torch.randn(512, 2560, generator=g, device=device) * 0.02
                ).to(torch.bfloat16)
                rbuf = (
                    router_w,
                    torch.full((max(8, tokens), 512), float("nan"), device=device),
                )
            args = kernel_args(r, out, qlog, pw, outs, write, inject, read, route=rbuf)
            kern = compile_kernel(args)

            def launch(kern=kern, args=args, route=route, rbuf=rbuf):
                if route:
                    rbuf[1].zero_()
                kern(*args)
                torch.cuda.synchronize()
                return rbuf[1].clone() if route else None

            logits = launch()
            rr, xr, gr = reference(r, out, _hc.gates_reference(qlog), w, write)
            rows = []
            if write:
                ma, rel = _errors(outs[0], rr)
                rows.append(f"  r_new  max {ma:.3g} rel {rel:.3g}")
                ok &= rel <= 1e-2
            if read:
                ma, rel = _errors(outs[1], xr)
                rows.append(f"  x      max {ma:.3g} rel {rel:.3g}")
                ok &= rel <= 1e-2
            if inject:
                ma, rel = _errors(_hc.gates_reference(outs[2]), gr)
                rows.append(f"  gates  max {ma:.3g} rel {rel:.3g}")
                ok &= rel <= 1e-2
            if route:
                ma, rel = _errors(
                    logits[:tokens], outs[1].float() @ rbuf[0].float().t()
                )
                pad_zero = not bool(logits[tokens:].any())
                rows.append(
                    f"  logits max {ma:.3g} rel {rel:.3g}  rows past T {'zero' if pad_zero else 'NONZERO'}"
                )
                ok &= rel <= 1e-2 and pad_zero
            written = [i for i, on in enumerate((write, read, inject)) if on]
            first = [o.clone() for o in outs]

            def same_logits(again, route=route, logits=logits):
                return not route or _errors(again, logits)[1] <= 1e-2

            same = same_logits(launch()) and all(
                torch.equal(first[i], outs[i]) for i in written
            )
            for buf in [*_hc.scratch(device, tokens).values(), *outs]:
                buf.fill_(float("nan"))
            nan_ok = same_logits(launch()) and all(
                torch.equal(first[i], outs[i]) for i in written
            )
            rows.append(
                f"  repeat {'bitwise' if same else 'DIFFERS'}  NaN scratch {'bitwise' if nan_ok else 'DIFFERS'}"
            )
            ok &= same and nan_ok
            if write:
                # The block output as an FP32 sum whose BF16 rounding is ``out``: R' bitwise; x and the gate logit
                # partials up to FP32 summation order (the FP32 load's layout reorders the up task's sums: rare
                # 1-ulp BF16 flips of x, relative RMS <= 1e-4).
                noise = (
                    torch.rand(out.shape, generator=g, device=device) - 0.5
                ) * 2**-9
                out32 = out.float() * (1.0 + noise)
                assert torch.equal(out32.to(torch.bfloat16), out)
                args32 = kernel_args(
                    r, out32, qlog, pw, outs, write, inject, read, route=rbuf
                )
                kern32 = compile_kernel(args32)
                logits32 = launch(kern32, args32)
                errs = [_errors(outs[i], first[i]) for i in written[1:]]
                same32 = (
                    same_logits(logits32)
                    and torch.equal(first[0], outs[0])
                    and all(rel <= 1e-4 for _, rel in errs)
                )
                rows.append(
                    f"  FP32 block output: R' {'bitwise' if torch.equal(first[0], outs[0]) else 'DIFFERS'}"
                    + "".join(
                        f", {('x', 'gates')[k]} max {ma:.3g} rel {rel:.3g}"
                        for k, (ma, rel) in enumerate(errs)
                    )
                )
                ok &= same32
            if verbose:
                print(
                    f"T={tokens} write={write} inject={inject} read={read} route={route}\n"
                    + "\n".join(rows),
                    flush=True,
                )
    print(f"q38_hc check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def graph_time(step, calls, reps):
    for _ in range(2):
        step()
        torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            step()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(10):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1e3 / (reps * calls))
    times.sort()
    return times[len(times) // 2], times[0]


def benchmark(tokens_list=(4, 8, 16, 32), verbose: bool = True) -> dict:
    """Cold-weight timing: ``LAYERS`` (default 16) distinct weight copies back to
    back, ``REPS`` (default 4) times in one CUDA graph; us per launch (median, min)."""
    device = torch.device("cuda")
    layers = int(os.environ.get("LAYERS", "16"))
    reps = int(os.environ.get("REPS", "4"))
    pws = [_hc.prepared(synthetic(100 + i, device)) for i in range(layers)]
    mb = (2 * 320 * 10240 * 2 + 4 * 10240 * 2) / 1e6
    res = {}
    for tokens in tokens_list:
        g = torch.Generator(device=device).manual_seed(5)
        r = (torch.randn(tokens, 4 * 2560, generator=g, device=device) * 4).to(
            torch.bfloat16
        )
        out = (torch.randn(tokens, 2560, generator=g, device=device) * 2).to(
            torch.bfloat16
        )
        qlog = random_qlog(tokens, 13, device)
        outs = new_outputs(r)
        for read, o in ((True, out), (False, out), (True, out.float())):
            launches = []
            for pw in pws:
                args = kernel_args(r, o, qlog, pw, outs, read=read)
                launches.append(functools.partial(compile_kernel(args), *args))

            def step(launches=launches):
                for launch in launches:
                    launch()

            med, mn = graph_time(step, layers, reps)
            if o.dtype == torch.float32:
                if verbose:
                    print(
                        f"KERNEL q38_hc FP32 block output T={tokens} us/launch med {med:.2f} min {mn:.2f}",
                        flush=True,
                    )
            elif read:
                res[tokens] = (med, mn)
                if verbose:
                    print(
                        f"KERNEL q38_hc T={tokens} us/launch med {med:.2f} min {mn:.2f} (~{mb:.1f} MB -> {mb / med:.2f} TB/s)",
                        flush=True,
                    )
            elif verbose:
                print(
                    f"KERNEL q38_hc write-only T={tokens} us/launch med {med:.2f} min {mn:.2f}",
                    flush=True,
                )
    return res


def main(check_only: bool = False) -> None:
    ok = correctness_check()
    if not ok:
        raise AssertionError("q38_hc differs from its reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
