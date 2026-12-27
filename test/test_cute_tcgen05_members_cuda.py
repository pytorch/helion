"""GPU checks of members loops on the tcgen05 pipeline (``cute_mma._mma_member_chains``).

Each member's output must equal its own GEMM: on the stacked MMA (the
member-interleaved virtual concat; a CTA pair and one CTA; K-major and N-major
B; output edges, which run on the pair), on member-major tiles (members past
one MMA: the scheduler's leading axis names a tile's member), and on
member-major tiles over the members' own A operands (the swap-AB decode form,
``w_g^T`` on the MMA's M side under one shared ``x^T``).
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
import helion.language as hl

pytestmark = pytest.mark.cuda


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_kn(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    y1t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k].T
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xt)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xt)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)
    return y0t, y1t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members5_kn(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y3 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y4 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc3 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc4 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
            acc2 = torch.addmm(acc2, xa, w2[tile_k, tile_n])
            acc3 = torch.addmm(acc3, xa, w3[tile_k, tile_n])
            acc4 = torch.addmm(acc4, xa, w4[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
        y2[tile_m, tile_n] = acc2.to(x.dtype)
        y3[tile_m, tile_n] = acc3.to(x.dtype)
        y4[tile_m, tile_n] = acc4.to(x.dtype)
    return y0, y1, y2, y3, y4


def _config(bm: int, bn: int, *, cluster_m: int) -> helion.Config:
    return helion.Config(
        block_sizes=[bm, bn, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=1,
        tcgen05_c_stages=2,
        l2_groupings=[1],
    )


def _inputs(m: int, n: int, k: int, members: int, *, kn: bool = False):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16, generator=g)
    ws = [
        torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16, generator=g) / k**0.5
        for _ in range(members)
    ]
    return x, ws, [w.t().contiguous() for w in ws] if kn else ws


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "m,n,bm,bn,cluster_m",
    [
        (512, 512, 256, 128, 2),  # the pair: CTA v holds half v of each member
        (512, 512, 128, 128, 1),
        (500, 488, 256, 128, 2),  # output edges on the pair
        (2048, 197, 256, 32, 2),  # register stores of 16 columns per CTA
        (64, 1024, 64, 32, 1),  # a decode's seed: whole 64-row one-CTA tiles
        (56, 8192, 256, 128, 2),  # a decode's pair seed: one CTA has no rows
    ],
)
def test_stacked_members_match_their_gemms(m, n, bm, bn, cluster_m):
    x, ws, args = _inputs(m, n, 512, 2)
    bound = members2.bind((x, *args))
    code = bound.to_code(_config(bm, bn, cluster_m=cluster_m))
    assert "tma_atom_b_m1" in code
    ys = bound.compile_config(_config(bm, bn, cluster_m=cluster_m))(x, *args)
    for y, w in zip(ys, ws, strict=True):
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "m,n,k",
    [
        (616, 768, 768),  # 36 pairs of 256 x 128: under a quarter of the SMs
        (700, 1000, 1000),  # every axis ends in a partial tile
        (1100, 300, 1016),  # output rows that no TMA store addresses
        (2100, 520, 72),  # one whole K tile and an 8-deep one
    ],
)
def test_the_seeds_of_members_clip_every_edge(m, n, k):
    # NaN follows column k - 1 of each row. One read of it, by the TMA box of
    # the last K tile, spoils a row of outputs.
    g = torch.Generator(device=DEVICE).manual_seed(0)

    def rows(count: int, scale: float) -> torch.Tensor:
        t = torch.full((count, k + 8), float("nan"), device=DEVICE)
        t[:, :k] = torch.randn(count, k, device=DEVICE, generator=g) * scale
        return t.to(torch.bfloat16)[:, :k]

    x, w0, w1 = rows(m, 1.0), rows(n, k**-0.5), rows(n, k**-0.5)
    bound = members2.bind((x, w0, w1))
    default = bound.config_spec.default_config()
    assert "tma_atom_b_m1" in bound.to_code(default)
    for config in (default, *bound.config_spec.compiler_seed_configs):
        ys = bound.compile_config(config)(x, w0, w1)
        for y, w in zip(ys, (w0, w1), strict=True):
            torch.testing.assert_close(
                y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
            )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "m,n,bm,bn,cluster_m",
    [
        (64, 1024, 64, 32, 1),  # a small launch: 64 member tiles, not 32
        (500, 488, 256, 64, 2),  # output edges on the pair
        (8192, 512, 128, 128, 1),  # CTAs move between the members' tiles
    ],
)
def test_member_major_knob_tiles_match_their_gemms(m, n, bm, bn, cluster_m):
    # Two members that stack into one MMA run member-major tiles where the
    # ``tcgen05_member_major`` knob asks for them.
    x, ws, args = _inputs(m, n, 512, 2)
    bound = members2.bind((x, *args))
    config = helion.Config(
        **{**_config(bm, bn, cluster_m=cluster_m).config, "tcgen05_member_major": True}
    )
    assert "tcgen05_member_idx" in bound.to_code(config)
    ys = bound.compile_config(config)(x, *args)
    for y, w in zip(ys, ws, strict=True):
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_n_major_stacked_members_match_their_gemms():
    x, ws, args = _inputs(512, 512, 512, 2, kn=True)
    config = _config(256, 128, cluster_m=2)
    ys = members2_kn.bind((x, *args)).compile_config(config)(x, *args)
    for y, w in zip(ys, ws, strict=True):
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_members_loops_that_keep_their_lowering_match_their_gemms(monkeypatch):
    # A flat launch, a member whose base is off 16 bytes (only the binding
    # knows it) and a forced warp MMA keep the lowering members loops had
    # before: one MMA per chain over the K loop's lanes, never a lane-free
    # K loop around the fallback.
    x, ws, args = _inputs(512, 256, 512, 2)
    backing = torch.empty(256 * 512 + 4, device=DEVICE, dtype=torch.bfloat16)
    shifted = backing[4:].view(256, 512)
    shifted.copy_(ws[1])
    cases = [
        ((x, *args), helion.Config(block_sizes=[64, 64, 64], pid_type="flat")),
        ((x, args[0], shifted), _config(256, 128, cluster_m=2)),
    ]
    for case_args, config in cases:
        bound = members2.bind(case_args)
        assert "tma_atom_b_m1" not in bound.to_code(config)
        ys = bound.compile_config(config)(*case_args)
        for y, w in zip(ys, ws, strict=True):
            torch.testing.assert_close(
                y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
            )
    # (the warp MMA's m16n8k16 tile: N 8 and K 16)
    monkeypatch.setenv("HELION_CUTE_MMA_IMPL", "warp")
    config = helion.Config(block_sizes=[64, 8, 16], pid_type="persistent_interleaved")
    bound = members2.bind((x, *args))
    ys = bound.compile_config(config)(x, *args)
    for y, w in zip(ys, ws, strict=True):
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_swap_ab_members_run_member_major_tiles():
    # decode: 32 tokens on the MMA's N side, each member's weights on its M
    x, ws, args = _inputs(32, 512, 1024, 2)
    bound = members2_t.bind((x, *args))
    config = _config(128, 32, cluster_m=1)
    assert "tcgen05_member_idx" in bound.to_code(config)
    yts = bound.compile_config(config)(x, *args)
    for yt, w in zip(yts, ws, strict=True):
        torch.testing.assert_close(
            yt.float(), w.float() @ x.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("m", [512, 8192])
def test_wide_members_run_member_major_tiles(m):
    # Five N-major members take 320 columns at their narrowest: past one
    # MMA. At M = 8192 the 160 tiles outnumber the CTAs, so a CTA moves
    # from one member's tile to another's (the guarded copies and stores,
    # the accumulator's wait and release across members).
    x, ws, args = _inputs(m, 256, 512, 5, kn=True)
    bound = members5_kn.bind((x, *args))
    config = _config(256, 256, cluster_m=2)
    assert "tcgen05_member_idx" in bound.to_code(config)
    ys = bound.compile_config(config)(x, *args)
    for y, w in zip(ys, ws, strict=True):
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _colvec_gemm2(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = h.size()
    n = wg.size(0)
    og = torch.empty([m, n], dtype=h.dtype, device=h.device)
    ou = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tm, tn in hl.tile([m, n]):
        ag = hl.zeros([tm, tn], dtype=torch.float32)
        au = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(d):
            ha = h[tm, tk]
            ag = torch.addmm(ag, ha, wg[tn, tk].T)
            au = torch.addmm(au, ha, wu[tn, tk].T)
        r = rstd[tm][:, None]
        og[tm, tn] = torch.nn.functional.silu(r * ag).to(h.dtype)
        ou[tm, tn] = (r * au).to(h.dtype)
    return og, ou


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _colvec_gemm2_fp32(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = h.size()
    n = wg.size(0)
    og = torch.empty([m, n], dtype=torch.float32, device=h.device)
    ou = torch.empty([m, n], dtype=torch.float32, device=h.device)
    for tm, tn in hl.tile([m, n]):
        ag = hl.zeros([tm, tn], dtype=torch.float32)
        au = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(d):
            ha = h[tm, tk]
            ag = torch.addmm(ag, ha, wg[tn, tk].T)
            au = torch.addmm(au, ha, wu[tn, tk].T)
        r = rstd[tm][:, None]
        og[tm, tn] = r * ag
        ou[tm, tn] = r * au
    return og, ou


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _qkv_bias_act(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    bq: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wq.size(0)
    oq = torch.empty([m, n], dtype=x.dtype, device=x.device)
    ok = torch.empty([m, n], dtype=x.dtype, device=x.device)
    ov = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        aq = hl.zeros([tm, tn], dtype=torch.float32)
        ak = hl.zeros([tm, tn], dtype=torch.float32)
        av = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xa = x[tm, tk]
            aq = torch.addmm(aq, xa, wq[tn, tk].T)
            ak = torch.addmm(ak, xa, wk[tn, tk].T)
            av = torch.addmm(av, xa, wv[tn, tk].T)
        oq[tm, tn] = torch.nn.functional.silu(aq + bq[tn]).to(x.dtype)
        ok[tm, tn] = (ak + bk[tn]).to(x.dtype)
        ov[tm, tn] = torch.relu(av + bv[tn]).to(x.dtype)
    return oq, ok, ov


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _members2_res(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        a0 = hl.zeros([tm, tn], dtype=torch.float32)
        a1 = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xa = x[tm, tk]
            a0 = torch.addmm(a0, xa, w0[tn, tk].T)
            a1 = torch.addmm(a1, xa, w1[tn, tk].T)
        y0[tm, tn] = (a0 + r0[tm, tn]).to(x.dtype)
        y1[tm, tn] = (a1 + r1[tm, tn]).to(x.dtype)
    return y0, y1


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_members_colvec_epilogue_and_swap_ab_cuda() -> None:
    torch.manual_seed(0)
    eps = 1e-5
    # Full-tile stacked + member-major, partial-M (300), decode swap_ab (16).
    for m in (512, 300, 16):
        h = torch.randn((m, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
        wg = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
        wu = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
        ss = (h.float() ** 2).sum(1)
        rstd = torch.rsqrt(ss / 512 + eps)
        r_ref = rstd[:, None]
        og_ref = torch.nn.functional.silu(r_ref * (h.float() @ wg.float().t())).to(
            torch.bfloat16
        )
        ou_ref = (r_ref * (h.float() @ wu.float().t())).to(torch.bfloat16)
        bound = _colvec_gemm2.bind((h, wg, wu, rstd))
        cfgs = [bound.config_spec.compiler_seed_configs[0]]
        if m == 512:
            mm_cfg = dict(cfgs[0].config)
            mm_cfg["tcgen05_member_major"] = True
            cfgs.append(helion.Config(**mm_cfg))
        for cfg in cfgs:
            og, ou = bound.compile_config(cfg)(h, wg, wu, rstd)
            torch.testing.assert_close(og.float(), og_ref.float(), atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(ou.float(), ou_ref.float(), atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_members_colvec_fp32_swap_ab_cuda() -> None:
    torch.manual_seed(1)
    eps = 1e-5
    h16 = torch.randn((16, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    wg16 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
    wu16 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
    ss16 = torch.linspace(1.0, 64.0, 16, device=DEVICE, dtype=torch.float32)
    rstd16 = torch.rsqrt(ss16 / 512 + eps)
    r16_ref = rstd16[:, None]
    b16_f32 = _colvec_gemm2_fp32.bind((h16, wg16, wu16, rstd16))
    assert b16_f32.config_spec.tcgen05.swap_ab
    og32, ou32 = b16_f32.compile_config(b16_f32.config_spec.compiler_seed_configs[0])(
        h16, wg16, wu16, rstd16
    )
    torch.testing.assert_close(
        og32, r16_ref * (h16.float() @ wg16.float().t()), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        ou32, r16_ref * (h16.float() @ wu16.float().t()), atol=2e-2, rtol=2e-2
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_members_qkv_bias_and_residual_cuda() -> None:
    torch.manual_seed(2)
    # 3-member QKV + per-member bias + mixed activations (prefill & decode swap_ab).
    for m in (512, 16):
        x = torch.randn((m, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
        ws = [
            torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
            for _ in range(3)
        ]
        bs = [
            torch.randn((512,), device=DEVICE, dtype=torch.bfloat16) * 0.1
            for _ in range(3)
        ]
        bound_qkv = _qkv_bias_act.bind((x, *ws, *bs))
        oq, ok, ov = bound_qkv.compile_config(
            bound_qkv.config_spec.compiler_seed_configs[0]
        )(x, *ws, *bs)
        torch.testing.assert_close(
            oq.float(),
            torch.nn.functional.silu(x.float() @ ws[0].float().t() + bs[0].float())
            .to(torch.bfloat16)
            .float(),
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            ok.float(),
            (x.float() @ ws[1].float().t() + bs[1].float()).to(torch.bfloat16).float(),
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            ov.float(),
            torch.relu(x.float() @ ws[2].float().t() + bs[2].float())
            .to(torch.bfloat16)
            .float(),
            atol=2e-2,
            rtol=2e-2,
        )

    # 2-member exact 2-D residuals (stacked 2-CTA).
    x = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
    w1 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * (512**-0.5)
    r0 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    r1 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    bound_res = _members2_res.bind((x, w0, w1, r0, r1))
    o0, o1 = bound_res.compile_config(bound_res.config_spec.compiler_seed_configs[0])(
        x, w0, w1, r0, r1
    )
    torch.testing.assert_close(
        o0.float(),
        (x.float() @ w0.float().t() + r0.float()).to(torch.bfloat16).float(),
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        o1.float(),
        (x.float() @ w1.float().t() + r1.float()).to(torch.bfloat16).float(),
        atol=2e-2,
        rtol=2e-2,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_bias(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc0 + b0[tile_n]).to(x.dtype)
        y1[tile_m, tile_n] = (acc1 + b1[tile_n]).to(x.dtype)
    return y0, y1


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("cluster_m", [1, 2])
def test_members_add_the_bias_of_their_own_columns(cluster_m):
    # The sums are exact, and every column has a bias of its own.
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x, w0, w1 = (
        torch.randint(-1, 2, size, device=DEVICE, generator=g).bfloat16()
        for size in ((512, 64), (256, 64), (256, 64))
    )
    b = torch.arange(256, device=DEVICE).float()
    config = dict(_config(128 * cluster_m, 64, cluster_m=cluster_m).config)
    config["tcgen05_aux_load_placement"] = "pre_acc_wait"
    args = (x, w0, w1, b, -b)
    bound = members2_bias.bind(args)
    y0, y1 = bound.compile_config(helion.Config.from_dict(config))(*args)
    assert torch.equal(y0, (x.float() @ w0.float().t() + b).bfloat16())
    assert torch.equal(y1, (x.float() @ w1.float().t() - b).bfloat16())


def _padded(shape: tuple[int, ...], scale: float, g: torch.Generator) -> torch.Tensor:
    """Random values inside a larger tensor of NaN."""
    t = torch.full([size + 8 for size in shape], float("nan"), device=DEVICE)
    box = tuple(slice(size) for size in shape)
    t[box] = torch.randn(shape, device=DEVICE, generator=g) * scale
    return t.to(torch.bfloat16)[box]


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "epilogue,m,n,k",
    [
        ("bias", 616, 768, 768),
        ("bias", 197, 768, 768),  # one row of pairs, all of them partial
        ("bias", 700, 1000, 1000),
        ("rows", 700, 1000, 1000),
        ("residual", 700, 1000, 1000),
    ],
)
def test_the_epilogues_of_members_clip_every_edge(epilogue, m, n, k):
    # NaN lies past the last row and column of every input. An epilogue that
    # read it would spoil an output.
    g = torch.Generator(device=DEVICE).manual_seed(0)
    count = 3 if epilogue == "bias" else 2
    x = _padded((m, k), 1.0, g)
    ws = [_padded((n, k), k**-0.5, g) for _ in range(count)]
    dots = [x.float() @ w.float().t() for w in ws]
    if epilogue == "bias":
        bs = [_padded((n,), 0.5, g) for _ in ws]
        args = (x, *ws, *bs)
        bound = _qkv_bias_act.bind(args)
        q, key, v = (dot + b.float() for dot, b in zip(dots, bs, strict=True))
        expected = torch.nn.functional.silu(q), key, v.relu()
    elif epilogue == "rows":
        r = _padded((m,), 0.5, g).float()
        args = (x, *ws, r)
        bound = _colvec_gemm2.bind(args)
        expected = (
            torch.nn.functional.silu(r[:, None] * dots[0]),
            r[:, None] * dots[1],
        )
    else:
        rs = [_padded((m, n), 0.5, g) for _ in ws]
        args = (x, *ws, *rs)
        bound = _members2_res.bind(args)
        expected = tuple(dot + r.float() for dot, r in zip(dots, rs, strict=True))
    spec = bound.config_spec
    for config in (spec.default_config(), *spec.compiler_seed_configs):
        assert config.config["tcgen05_cluster_m"] == 2
        for y, ref in zip(bound.compile_config(config)(*args), expected, strict=True):
            torch.testing.assert_close(y.float(), ref, atol=2e-2, rtol=2e-2)
