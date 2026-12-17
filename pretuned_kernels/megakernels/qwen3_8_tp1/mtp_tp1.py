# ruff: noqa: ANN001, ANN002, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) MTP draft input fusion as one Gluon
megakernel (``q38_mtp``): SGLang's ``Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared``
for a draft forward of T <= 32 rows (a draft decode step: one row per request; a
draft extend: the requests' verify windows). It replaces SGLang's two Gemma
RMSNorms (flashinfer), two BF16 GEMMs (cuBLAS) and the broadcast add: 5 launches
(~25 us in situ at T = 1 and 4).

The math, per row:

- SGLang: y_e = bf16(e * rsqrt(mean(e^2) + eps) * (1 + w_e)) [2560] (the draft
  token's embedding e), y_h = bf16(h * rsqrt(mean(h^2) + eps) * (1 + w_h))
  [10240] (the target's 4 hyper-connection streams h, one norm over all 4);
  out_b = bf16(bf16(y_e We^T) + bf16(y_h,b Wh^T)) [4, 2560] (fc_hidden shared by
  the 4 streams);
- here the norms' rstd factor out of the projections (as the HC MK's down):
  z = bf16(x (1 + w)), out_b = bf16(bf16(rstd_e z_e We^T) + bf16(rstd_h z_h,b
  Wh^T)) (the operand's BF16 rounding moves ahead of the rstd: ~1 BF16 ulp).

Roots (one persistent CTA per SM, the projections' operands through the TMA
ring):
  1. / 2. prep: 5 + 20 tasks of 512 columns: z (stored; the dots' operand rows
     pad to the token tile, so no TMA box reaches past them) and the columns'
     sums of squares;
  3. projections: 32 output columns x the token tile per task (80 tasks):
     fc_embedding's K loop (N = the token tile), then fc_hidden's with the 4
     streams as rows (N = 4 x the token tile), rstd from the partials, the
     [tokens, 4, 32] block stored in one statement.

Module (cold weights, 8 copies, GB300): T = 1/2/4/8/16 12.9/12.8/13.1/12.6/16.7
us (T = 32: 28.4).

``main()`` checks the kernel against a torch reference of SGLang's chain on
synthetic weights and times it with cold weights::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/mtp_tp1.py [--check]
"""

from __future__ import annotations

import functools
import os
import sys

from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
import torch

import helion
import helion.language as hl

HIDDEN = 2560
STREAMS = 4
EPS = 1e-6
ROWS = 32  # output columns per task (the dots' M; a literal in the kernel: a module int would be a symbol)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_mtp(
    e,  # [T, 2560] bf16: the draft tokens' embeddings
    h,  # [T, 4, 2560] bf16: the target's hyper-connection streams
    ne,  # [2560] bf16: pre_fc_norm_embedding.weight (Gemma: 1 + w)
    nh,  # [4, 2560] bf16: pre_fc_norm_hidden.weight
    we,  # [2560, 2560] bf16: fc_embedding.weight
    wh,  # [2560, 2560] bf16: fc_hidden.weight
    z_e,  # [TB, 2560] bf16 scratch: bf16(e (1 + w_e)) (TB = the token tile's rows; rows past T stay zero)
    z_h,  # [TB, 4, 2560] bf16 scratch: bf16(h (1 + w_h))
    sq_e,  # [T, 5] fp32 scratch: e's sum-of-squares partials (512 columns each)
    sq_h,  # [T, 20] fp32 scratch: h's (stream-major)
    out,  # [T, 4, 2560] bf16 out: the fused streams
) -> None:
    tokens = e.size(0)
    assert tokens <= 32
    # the token tile: 8 rows up to 8, else T padded to 16 or 32 (the ring's boxes past T rows read as zeros)
    tokb = 8 if tokens <= 8 else (16 if tokens <= 16 else 32)
    rows = 32  # ROWS
    # the K step: 256 columns up to a 16-row token tile, 128 at 32 rows (the 4 streams' slot: 128 x 256 would not fit)
    kblk = 256 if tokb <= 16 else 128
    hl.pdl_wait()
    hl.prefetch_code()
    # 1. the embedding's prep: 5 tasks of 512 columns
    for ec, et in hl.tile([2560, tokens], block_size=[512, 8]):
        ve = e[et, ec].to(torch.float32)
        z_e[et, ec] = (ve * (1.0 + ne[ec].to(torch.float32))[None, :]).to(
            torch.bfloat16
        )
        sq_e[et, ec.id] = torch.sum(ve * ve, dim=1)
    # 2. the streams' prep: 4 x 5 tasks of 512 columns
    for hb, hc, ht in hl.tile([4, 2560, tokens], block_size=[1, 512, 8]):
        vh = h[ht, hb.begin, hc].to(torch.float32)
        z_h[ht, hb.begin, hc] = (
            vh * (1.0 + nh[hb.begin, hc].to(torch.float32))[None, :]
        ).to(torch.bfloat16)
        sq_h[ht, hb.begin * 5 + hc.id] = torch.sum(vh * vh, dim=1)
    # 3. the projections: ROWS output columns x the token tile per task: fc_embedding's K loop (N = the token
    # tile), then fc_hidden's over the 4 streams as rows (N = 4 x the token tile); the norms' rstd factor out of
    # the dots (applied to the sums)
    for gn, gt in hl.tile([2560, tokens], block_size=[rows, tokb]):
        acc_e = hl.zeros([gn, gt], dtype=torch.float32)
        for kk in hl.tile(2560, block_size=kblk):
            acc_e = hl.dot(we[gn, kk], z_e[gt, kk].T, acc=acc_e)
        acc_h = hl.zeros([rows, 4 * tokb], dtype=torch.float32)
        for hk in hl.tile(2560, block_size=kblk):
            zh = z_h[gt, :, hk].reshape(4 * tokb, kblk)
            acc_h = hl.dot(wh[gn, hk], zh.T, acc=acc_h)
        lane = hl.arange(8)
        se = hl.load(
            sq_e, [gt.index[:, None], lane[None, :]], extra_mask=(lane < 5)[None, :]
        )
        re = torch.rsqrt(torch.sum(se, dim=1) / 2560.0 + EPS)
        l32 = hl.arange(32)
        sh = hl.load(
            sq_h, [gt.index[:, None], l32[None, :]], extra_mask=(l32 < 20)[None, :]
        )
        rh = torch.rsqrt(torch.sum(sh, dim=1) / 10240.0 + EPS)
        oe = (acc_e.T * re[:, None]).to(torch.bfloat16).to(torch.float32)  # [gt, gn]
        oh = (
            (acc_h.T.reshape(tokb, 4, rows) * rh[:, None, None])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        out[gt, :, gn] = (oe[:, None, :] + oh).to(torch.bfloat16)


RING_LOADS = frozenset(os.environ.get("Q38_MTP_RING", "we,wh,z_e,z_h").split(","))


def mk_config(bound) -> helion.Config:
    """The weights through the TMA ring, every other access by pointer; one
    persistent CTA per SM claiming tasks."""
    fields = ring_config_fields(
        bound,
        RING_LOADS,
        warp_specialize=os.environ.get("Q38_MTP_WSMODE", "root_loops"),
    )
    ws = os.environ.get("Q38_MTP_WS", "1") == "1"
    cross = (
        {}
        if bound.config_spec.cross_loop_pipeline is None
        else {"cross_loop_pipeline": "dynamic"}
    )
    return helion.Config(
        **cross,
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=int(os.environ.get("Q38_MTP_STAGES", "4")),
        num_warps=4,
        range_warp_specializes=fields["range_warp_specializes"]
        if ws
        else [False] * len(fields["range_warp_specializes"]),
    )


def prepared(w: dict) -> dict:
    """The MTP fusion's operands (``w``: ``ne`` [2560], ``nh`` [10240], ``we`` /
    ``wh`` [2560, 2560], BF16 as SGLang holds them) as views (no copy)."""
    return {
        "ne": w["ne"],
        "nh": w["nh"].view(STREAMS, HIDDEN),
        "we": w["we"],
        "wh": w["wh"],
    }


def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens)


@functools.cache
def _scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    # the dots' operands have the token tile's rows (rows past T stay zero): no TMA box reaches past them
    rows = max(8, tokens)
    f32 = torch.float32
    return {
        "z_e": torch.zeros(rows, HIDDEN, device=device, dtype=torch.bfloat16),
        "z_h": torch.zeros(rows, STREAMS, HIDDEN, device=device, dtype=torch.bfloat16),
        "sq_e": torch.zeros(tokens, 5, device=device, dtype=f32),
        "sq_h": torch.zeros(tokens, 20, device=device, dtype=f32),
    }


def kernel_args(e, h, pw, out) -> tuple:
    """``q38_mtp``'s arguments: embeddings ``e`` [T, 2560], streams ``h`` [T, 10240],
    the prepared weights ``pw`` (``prepared``), ``out`` [T, 10240]."""
    tokens = e.size(0)
    sc = scratch(e.device, tokens)
    return (
        e,
        h.view(tokens, STREAMS, HIDDEN),
        pw["ne"],
        pw["nh"],
        pw["we"],
        pw["wh"],
        sc["z_e"],
        sc["z_h"],
        sc["sq_e"],
        sc["sq_h"],
        out.view(tokens, STREAMS, HIDDEN),
    )


def compile_kernel(args: tuple):
    """``q38_mtp`` compiled for ``args`` (once per binding)."""
    return compiled(q38_mtp, mk_config, args)


def run(e, h, pw) -> torch.Tensor:
    """The fused streams [T, 10240] BF16."""
    out = torch.empty(
        e.size(0), STREAMS * HIDDEN, device=e.device, dtype=torch.bfloat16
    )
    args = kernel_args(e, h, pw, out)
    compile_kernel(args)(*args)
    return out


# ---------------------------------------------------------------- check and timing


def gemma_norm(x, w):
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())
    ).to(x.dtype)


def reference(e, h, w):
    """SGLang's ``_fuse_residual_linear_shared`` in torch (BF16 GEMMs)."""
    ye = torch.nn.functional.linear(gemma_norm(e, w["ne"]), w["we"])
    yh = gemma_norm(h, w["nh"]).view(h.size(0), STREAMS, HIDDEN)
    return (ye.unsqueeze(-2) + torch.nn.functional.linear(yh, w["wh"])).view(h.shape)


def synthetic(seed: int, device) -> dict:
    g = torch.Generator(device=device).manual_seed(seed)

    def rn(*shape, scale):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    return {
        "ne": rn(HIDDEN, scale=0.1),
        "nh": rn(STREAMS * HIDDEN, scale=0.1),
        "we": rn(HIDDEN, HIDDEN, scale=0.02),
        "wh": rn(HIDDEN, HIDDEN, scale=0.02),
    }


def _errors(got, ref):
    d = got.float() - ref.float()
    return d.abs().max().item(), (d.norm() / ref.float().norm().clamp_min(1e-30)).item()


def correctness_check(tokens_list=(1, 2, 4, 8, 12, 24), verbose: bool = True) -> bool:
    device = torch.device("cuda")
    ok = True
    for tokens in tokens_list:
        w = synthetic(3 + tokens, device)
        pw = prepared(w)
        g = torch.Generator(device=device).manual_seed(tokens)
        e = (torch.randn(tokens, HIDDEN, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        h = (torch.randn(tokens, STREAMS * HIDDEN, generator=g, device=device) * 4).to(
            torch.bfloat16
        )
        got = run(e, h, pw)
        torch.cuda.synchronize()
        ref = reference(e, h, w)
        ma, rel = _errors(got, ref)
        again = run(e, h, pw)
        same = torch.equal(got, again)
        good = rel <= 1e-2 and same
        ok &= good
        if verbose:
            print(
                f"T={tokens} out max {ma:.3g} rel {rel:.3g} repeat {'bitwise' if same else 'DIFFERS'}",
                flush=True,
            )
    print(f"q38_mtp check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark(tokens_list=(1, 4, 8), verbose: bool = True) -> None:
    from pretuned_kernels.megakernels.qwen3_8_tp1.hc_tp1 import graph_time

    device = torch.device("cuda")
    layers = int(os.environ.get("LAYERS", "8"))
    ws = [synthetic(100 + i, device) for i in range(layers)]
    pws = [prepared(w) for w in ws]
    for tokens in tokens_list:
        g = torch.Generator(device=device).manual_seed(5)
        e = (torch.randn(tokens, HIDDEN, generator=g, device=device) * 0.5).to(
            torch.bfloat16
        )
        h = (torch.randn(tokens, STREAMS * HIDDEN, generator=g, device=device) * 4).to(
            torch.bfloat16
        )
        out = torch.empty(tokens, STREAMS * HIDDEN, device=device, dtype=torch.bfloat16)
        launches = []
        for pw in pws:
            args = kernel_args(e, h, pw, out)
            launches.append(functools.partial(compile_kernel(args), *args))

        def step(launches=launches):
            for launch in launches:
                launch()

        def ref_step(ws=ws, e=e, h=h):
            for w in ws:
                reference(e, h, w)

        med, mn = graph_time(step, layers, 4)
        rmed, _ = graph_time(ref_step, layers, 4)
        if verbose:
            print(
                f"KERNEL q38_mtp T={tokens} us/launch med {med:.2f} min {mn:.2f} | torch chain {rmed:.2f}",
                flush=True,
            )


def main(check_only: bool = False) -> None:
    if not correctness_check():
        raise AssertionError("q38_mtp differs from its reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
