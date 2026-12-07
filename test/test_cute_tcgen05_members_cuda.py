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
        (64, 1024, 64, 32, 1),  # a decode's seed: whole 64-row one-CTA tiles
        (16, 512, 256, 128, 2),  # a decode's pair seed: one CTA has no rows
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
