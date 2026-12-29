# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1) PLE state commit after a target verify in one launch
(``q38_ple_commit``): SGLang's ``commit_ple_states_after_verify`` rolls each
request's accepted step of the PLE short-conv state and of the n-gram context
from their per-step (intermediate) caches into the main slots, and the
interval-crossing step into the track slots: ``fused_mamba_state_scatter_with_mask``
for 2 state pairs x (main, track), 4 launches each (two int32 casts, the source
rows, the copy). Here: one launch, 4 roots (conv main / conv track / context main
/ context track), the raw indices read as they are.

Per root, request i with step s = steps[i] >= 0, destination d = dst[i] and
source row r = src[i] (i without ``src``): dst_state[:, d] = inter[:, r, s] when
0 <= d < slots, 0 <= r < rows and s < steps' extent (SGLang's bounds check).

Module (GB300, the 2 pairs x (main, track)): n = 1/4/8/32 requests 5.3/6.0/7.2/11.4 us
vs SGLang's 4 scatters (16 launches) 18.3/19.5/18.2/18.9. The request count is dynamic (one compile
serves every batch of 2+ requests: the kernel runs eagerly, outside the CUDA graphs).

``main()`` checks the kernel against SGLang's ``fused_mamba_state_scatter_with_mask``
on synthetic pools (bitwise) and times both::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/ple_commit_tp1.py [--check]
"""

from __future__ import annotations

import sys

import torch

import helion
import helion.language as hl

CONV_CHUNK = 8192  # conv state elements per task


@helion.kernel(
    static_shapes=False,  # (the request count stays dynamic: one compile for every batch; the pool dims specialized)
    config=helion.Config(num_warps=4),
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def q38_ple_commit(
    conv,  # [L, S1, E] the short-conv state (the entry flattened)
    iconv,  # [L, R1, W, E] its per-step cache
    ctx,  # [S1c, C] int64: the n-gram context
    ictx,  # [R1c, W, C] int64: its per-step cache
    dst,  # [n] int: the main slots
    steps,  # [n] int: the accepted steps (< 0: none)
    src,  # [n] int: the per-step cache rows (``has_src``)
    tdst,  # [n] int: the track slots (``has_track``)
    tsteps,  # [n] int: the track steps (< 0: none)
    has_src: hl.constexpr,
    has_track: hl.constexpr,
) -> None:
    n = steps.size(0)
    # (strides too: runtime strides would stop the loads vectorizing)
    hl.specialize(conv.stride(0))
    hl.specialize(conv.stride(1))
    hl.specialize(conv.stride(2))
    hl.specialize(iconv.stride(0))
    hl.specialize(iconv.stride(1))
    hl.specialize(iconv.stride(2))
    hl.specialize(iconv.stride(3))
    hl.specialize(ctx.stride(0))
    hl.specialize(ctx.stride(1))
    hl.specialize(ictx.stride(0))
    hl.specialize(ictx.stride(1))
    hl.specialize(ictx.stride(2))
    layers, slots, entry = (
        hl.specialize(conv.size(0)),
        hl.specialize(conv.size(1)),
        hl.specialize(conv.size(2)),
    )
    rows, width = hl.specialize(iconv.size(1)), hl.specialize(iconv.size(2))
    cslots, ctx_len = hl.specialize(ctx.size(0)), hl.specialize(ctx.size(1))
    crows, cwidth = hl.specialize(ictx.size(0)), hl.specialize(ictx.size(1))
    for ci, ce in hl.tile([n * layers, entry], block_size=[1, CONV_CHUNK]):
        i = ci.index // layers
        layer = ci.index % layers
        s = hl.load(steps, [i]).to(torch.int64)
        d = hl.load(dst, [i]).to(torch.int64)
        r = hl.load(src, [i]).to(torch.int64) if has_src else i.to(torch.int64)
        ok = (s >= 0) & (s < width) & (d >= 0) & (d < slots) & (r >= 0) & (r < rows)
        v = hl.load(
            iconv,
            [layer[:, None], r[:, None], s[:, None], ce.index[None, :]],
            extra_mask=ok[:, None],
        )
        hl.store(
            conv,
            [layer[:, None], d[:, None], ce.index[None, :]],
            v,
            extra_mask=ok[:, None],
        )
    for ti, tent in hl.tile([n * layers, entry], block_size=[1, CONV_CHUNK]):
        if has_track:
            i2 = ti.index // layers
            layer2 = ti.index % layers
            s2 = hl.load(tsteps, [i2]).to(torch.int64)
            d2 = hl.load(tdst, [i2]).to(torch.int64)
            r2 = hl.load(src, [i2]).to(torch.int64) if has_src else i2.to(torch.int64)
            ok2 = (
                (s2 >= 0)
                & (s2 < width)
                & (d2 >= 0)
                & (d2 < slots)
                & (r2 >= 0)
                & (r2 < rows)
            )
            v2 = hl.load(
                iconv,
                [layer2[:, None], r2[:, None], s2[:, None], tent.index[None, :]],
                extra_mask=ok2[:, None],
            )
            hl.store(
                conv,
                [layer2[:, None], d2[:, None], tent.index[None, :]],
                v2,
                extra_mask=ok2[:, None],
            )
    for xi in hl.tile(n, block_size=1):
        lanes = hl.arange(8)
        s3 = steps[xi].to(torch.int64)
        d3 = dst[xi].to(torch.int64)
        r3 = src[xi].to(torch.int64) if has_src else xi.index.to(torch.int64)
        ok3 = (
            (s3 >= 0)
            & (s3 < cwidth)
            & (d3 >= 0)
            & (d3 < cslots)
            & (r3 >= 0)
            & (r3 < crows)
        )
        m3 = ok3[:, None] & (lanes < ctx_len)[None, :]
        c3 = hl.load(ictx, [r3[:, None], s3[:, None], lanes[None, :]], extra_mask=m3)
        hl.store(ctx, [d3[:, None], lanes[None, :]], c3, extra_mask=m3)
    for yi in hl.tile(n, block_size=1):
        if has_track:
            lanes4 = hl.arange(8)
            s4 = tsteps[yi].to(torch.int64)
            d4 = tdst[yi].to(torch.int64)
            r4 = src[yi].to(torch.int64) if has_src else yi.index.to(torch.int64)
            ok4 = (
                (s4 >= 0)
                & (s4 < cwidth)
                & (d4 >= 0)
                & (d4 < cslots)
                & (r4 >= 0)
                & (r4 < crows)
            )
            m4 = ok4[:, None] & (lanes4 < ctx_len)[None, :]
            c4 = hl.load(
                ictx, [r4[:, None], s4[:, None], lanes4[None, :]], extra_mask=m4
            )
            hl.store(ctx, [d4[:, None], lanes4[None, :]], c4, extra_mask=m4)


def commit(
    conv_state,
    iconv_state,
    context,
    icontext,
    dst,
    steps,
    src=None,
    tdst=None,
    tsteps=None,
) -> None:
    """SGLang's commit_ple_states_after_verify for the short-conv pair (``conv_state``
    [L, S1, *entry], ``iconv_state`` [L, R1, W, *entry]) and the n-gram pair
    (``context`` [S1c, C], ``icontext`` [R1c, W, C], C <= 8), the track scatter with
    ``tdst`` / ``tsteps``."""
    assert context.size(1) <= 8
    has_track = tdst is not None
    q38_ple_commit(
        conv_state.flatten(2),
        iconv_state.flatten(3),
        context,
        icontext,
        dst,
        steps,
        src if src is not None else steps,
        tdst if has_track else dst,
        tsteps if has_track else steps,
        src is not None,
        has_track,
    )


# ---------------------------------------------------------------- check and timing


def _case(n, slots, rows, width, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    conv = torch.randn(1, slots, 10240, 9, generator=g, device=dev).to(torch.bfloat16)
    iconv = torch.randn(1, rows, width, 10240, 9, generator=g, device=dev).to(
        torch.bfloat16
    )
    ctx = torch.randint(0, 1000, (slots, 2), generator=g, device=dev)
    ictx = torch.randint(0, 1000, (rows, width, 2), generator=g, device=dev)
    dst = torch.randperm(slots - 1, generator=g, device=dev)[:n] + 1
    steps = torch.randint(-1, width, (n,), generator=g, device=dev)
    tdst = torch.randperm(slots - 1, generator=g, device=dev)[:n] + 1
    tsteps = torch.where(
        torch.rand(n, generator=g, device=dev) < 0.3,
        torch.randint(0, width, (n,), generator=g, device=dev),
        -1,
    )
    return conv, iconv, ctx, ictx, dst, steps, tdst, tsteps


def correctness_check(verbose: bool = True) -> bool:
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_mamba_state_scatter_with_mask,
    )

    dev = torch.device("cuda")
    ok = True
    for n in (1, 2, 4, 8, 32):
        for track in (False, True):
            for dt in (torch.int64, torch.int32):
                conv, iconv, ctx, ictx, dst, steps, tdst, tsteps = _case(
                    n, 40, 33, 4, n * 3 + int(track), dev
                )
                dst, steps, tdst, tsteps = (
                    t.to(dt) for t in (dst, steps, tdst, tsteps)
                )
                a = [conv.clone(), ctx.clone()]
                b = [conv.clone(), ctx.clone()]
                commit(
                    a[0],
                    iconv,
                    a[1],
                    ictx,
                    dst,
                    steps,
                    None,
                    tdst if track else None,
                    tsteps if track else None,
                )
                for st, it in ((b[0], iconv), (b[1].unsqueeze(0), ictx.unsqueeze(0))):
                    fused_mamba_state_scatter_with_mask(st, it, dst, steps, None)
                    if track:
                        fused_mamba_state_scatter_with_mask(st, it, tdst, tsteps, None)
                same = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
                ok &= same
                if verbose and not same:
                    print(f"n={n} track={track} {dt} DIFFERS", flush=True)
    print(f"q38_ple_commit check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark() -> None:
    from pretuned_kernels.megakernels.qwen3_8_tp1.hc_tp1 import graph_time
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_mamba_state_scatter_with_mask,
    )

    dev = torch.device("cuda")
    for n in (1, 4, 8, 32):
        conv, iconv, ctx, ictx, dst, steps, tdst, tsteps = _case(n, 40, 33, 4, n, dev)

        def ours(
            conv=conv,
            iconv=iconv,
            ctx=ctx,
            ictx=ictx,
            dst=dst,
            steps=steps,
            tdst=tdst,
            tsteps=tsteps,
        ):
            commit(conv, iconv, ctx, ictx, dst, steps, None, tdst, tsteps)

        def sglang(
            conv=conv,
            iconv=iconv,
            ctx=ctx,
            ictx=ictx,
            dst=dst,
            steps=steps,
            tdst=tdst,
            tsteps=tsteps,
        ):
            for st, it in ((conv, iconv), (ctx.unsqueeze(0), ictx.unsqueeze(0))):
                fused_mamba_state_scatter_with_mask(st, it, dst, steps, None)
                fused_mamba_state_scatter_with_mask(st, it, tdst, tsteps, None)

        med, mn = graph_time(ours, 1, 20)
        rmed, _ = graph_time(sglang, 1, 20)
        print(
            f"KERNEL q38_ple_commit n={n} us med {med:.2f} min {mn:.2f} | SGLang 4 scatters {rmed:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("q38_ple_commit differs from SGLang's scatters")
    if "--check" not in sys.argv:
        benchmark()
