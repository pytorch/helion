"""SM10x GPU numerical tests for tcgen05 column/tile reductions and slice aux."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_dense_tcgen05 import masked_gemm_columns
from helion._testing.cute_row_reduction import bounded_tile_amax
from helion._testing.cute_row_reduction import bounded_tile_sum
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


@helion.kernel(backend="cute", static_shapes=True)
def _head_merge_colsum(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor, c1: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        y = acc.to(p.dtype)
        out3[tile_h.begin, tile_m, tile_d] = y
        c1[tile_h.begin, tile_m.id, tile_d] = torch.sum(y.to(torch.float32), 0)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _dense_col_stats(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    col_sum: torch.Tensor,
    col_sq: torch.Tensor,
    col_max: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        yf = y.to(torch.float32)
        col_sum[tile_m.id, tile_n] = torch.sum(yf, 0)
        col_sq[tile_m.id, tile_n] = torch.sum(yf * yf, 0)
        col_max[tile_m.id, tile_n] = torch.amax(yf, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _standalone_col_sum(
    a: torch.Tensor, b: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        part[tile_m.id, tile_n] = torch.sum(acc, 0)
    return part


@helion.kernel(backend="cute", static_shapes=True)
def _rider_and_walker_col_sinks(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    c_ride: torch.Tensor,
    c_walk: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        c_ride[tile_m.id, tile_n] = torch.sum(y.to(torch.float32), 0)
        c_walk[tile_m.id, tile_n] = torch.amax(acc, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_column_partials(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # helion.inductor's kernel for the sum and maximum of torch.bmm(a, b)
    # over dim 1. It stores no matrix, so every CTA computes one tile.
    batch, m, k = a.size()
    n = b.size(2)
    block_i = hl.register_block_size(m)
    block_j = hl.register_block_size(n)
    shape = [batch, helion.cdiv(m, block_i), n]
    sums = torch.empty(shape, dtype=torch.float32, device=a.device)
    peaks = torch.empty(shape, dtype=torch.float32, device=a.device)
    for z, i, j in hl.tile([batch, m, n], block_size=[1, block_i, block_j]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, i, t], b[z.begin, t, j])
        sums[z.begin, i.id, j] = torch.sum(acc, 0)
        peaks[z.begin, i.id, j] = torch.amax(acc, 0)
    return sums, peaks


@pytest.mark.parametrize(
    ("m", "n", "k"), [(200, 300, 40), (256, 256, 100), (257, 100, 192), (200, 48, 300)]
)
def test_batched_column_partials_of_partial_tiles(m: int, n: int, k: int) -> None:
    # The product is negative everywhere. A row past M that counted as zero
    # would become the maximum of its tile.
    torch.manual_seed(0)
    a = torch.rand((3, m, k), device=DEVICE).to(torch.bfloat16) + 0.25
    b = -torch.rand((3, k, n), device=DEVICE).to(torch.bfloat16) - 0.25
    bound = _batched_column_partials._bind_isolated((a, b))
    exact = torch.bmm(a.double(), b.double())
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds
    for config in (bound.config_spec.default_config(), *seeds):
        sums, peaks = bound.compile_config(config, allow_print=False)(a, b)
        torch.testing.assert_close(
            sums.sum(1).double(), exact.sum(1), rtol=1e-4, atol=0
        )
        torch.testing.assert_close(
            peaks.amax(1).double(), exact.amax(1), rtol=1e-4, atol=0
        )


def test_head_merge_colsum_numerics() -> None:
    torch.manual_seed(0)
    h, m, k, d = 16, 256, 256, 64
    p = torch.softmax(torch.randn((h, m, k), device=DEVICE), -1).to(torch.bfloat16)
    v = torch.randn((h, k, d), device=DEVICE, dtype=torch.bfloat16) * 0.5
    out3 = torch.empty((h, m, d), device=DEVICE, dtype=torch.bfloat16)
    c1 = torch.empty((h, m // 128, d), device=DEVICE, dtype=torch.float32)
    bound = _head_merge_colsum._bind_isolated((p, v, out3, c1))
    seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("pid_type") == "persistent_interleaved"
    )
    bound.compile_config(seed, allow_print=False)(p, v, out3, c1)
    ref_y = torch.bmm(p, v)
    ref_c1 = ref_y.float().view(h, m // 128, 128, d).sum(dim=2)
    torch.testing.assert_close(out3, ref_y, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(c1, ref_c1, rtol=1e-2, atol=5e-2)


@pytest.mark.parametrize("shape", [(256, 128, 128), (130, 72, 64)])
def test_dense_col_stats_and_standalone_numerics(shape: tuple[int, int, int]) -> None:
    m, n, k = shape
    torch.manual_seed(1)
    a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    b = torch.randn((k, n), device=DEVICE, dtype=torch.bfloat16) * 0.25
    m_tiles = (m + 127) // 128
    out = torch.empty((m, n), device=DEVICE, dtype=torch.bfloat16)
    col_sum = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
    col_sq = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
    col_max = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
    bound = _dense_col_stats._bind_isolated((a, b, out, col_sum, col_sq, col_max))
    cfg = (
        bound.config_spec.compiler_seed_configs[0]
        if bound.config_spec.compiler_seed_configs
        else bound.config_spec.default_config()
    )
    fn = bound.compile_config(cfg, allow_print=False)
    fn(a, b, out, col_sum, col_sq, col_max)
    ref_y = (a @ b).to(torch.bfloat16)
    torch.testing.assert_close(out, ref_y, rtol=1e-2, atol=2e-2)
    for t in range(m_tiles):
        sl = ref_y[t * 128 : min((t + 1) * 128, m)].float()
        torch.testing.assert_close(col_sum[t], sl.sum(dim=0), rtol=1e-2, atol=5e-2)
        torch.testing.assert_close(
            col_sq[t], (sl * sl).sum(dim=0), rtol=1e-2, atol=5e-2
        )
        torch.testing.assert_close(col_max[t], sl.amax(dim=0), rtol=1e-2, atol=2e-2)

    if shape == (256, 128, 128):
        # Verify NaN propagates through warp reduce-scatter and warp combine.
        a_nan = a.clone()
        a_nan[5, 0] = float("nan")
        fn(a_nan, b, out, col_sum, col_sq, col_max)
        assert torch.isnan(col_max[0]).all()
        assert not torch.isnan(col_max[1]).any()

        # Verify rider + standalone walker sharing one SMEM exchange buffer.
        c_ride = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
        c_walk = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
        bound_rw = _rider_and_walker_col_sinks._bind_isolated(
            (a, b, out, c_ride, c_walk)
        )
        bound_rw.compile_config(
            bound_rw.config_spec.default_config(), allow_print=False
        )(a, b, out, c_ride, c_walk)
        ref_f32_full = a.float() @ b.float()
        for t in range(m_tiles):
            sl_y = ref_y[t * 128 : (t + 1) * 128].float()
            sl_a = ref_f32_full[t * 128 : (t + 1) * 128]
            torch.testing.assert_close(c_ride[t], sl_y.sum(dim=0), rtol=1e-2, atol=5e-2)
            torch.testing.assert_close(
                c_walk[t], sl_a.amax(dim=0), rtol=1e-2, atol=5e-2
            )

    part = torch.empty((m_tiles, n), device=DEVICE, dtype=torch.float32)
    bound_s = _standalone_col_sum._bind_isolated((a, b, part))
    bound_s.compile_config(bound_s.config_spec.default_config(), allow_print=False)(
        a, b, part
    )
    ref_f32 = a.float() @ b.float()
    for t in range(m_tiles):
        sl = ref_f32[t * 128 : min((t + 1) * 128, m)]
        torch.testing.assert_close(part[t], sl.sum(dim=0), rtol=2e-2, atol=1e-1)


@helion.kernel(backend="cute", static_shapes=True)
def _tunable_m_col_stats_gpu(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    block_m = hl.register_block_size(m)
    y = torch.empty([m, n], dtype=a.dtype, device=a.device)
    c1 = torch.empty([helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device)
    c2 = torch.empty([helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device)
    cm = torch.empty([helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        v = acc.to(a.dtype)
        y[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        c1[tile_m.id, tile_n] = torch.sum(vf, 0)
        c2[tile_m.id, tile_n] = torch.sum(vf * vf, 0)
        cm[tile_m.id, tile_n] = torch.amax(vf, 0)
    return y, c1, c2, cm


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_slice_broadcast_gelu_gpu(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        yv = acc * sa[tile_m, :] * sb[:, tile_n] + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(yv).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_slice_broadcast_fp8_out_gpu(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * sa[tile_m, :] * sb[:, tile_n]).to(
            torch.float8_e4m3fn
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_subscript_broadcast_aux_gpu(
    a: torch.Tensor, b: torch.Tensor, v: torch.Tensor, lw: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * v[tile_m][:, None] + lw[tile_n][None, :]).to(
            torch.bfloat16
        )
    return out


def test_two_cta_col_reduction_numerics_and_cta1_nan() -> None:
    torch.manual_seed(2)
    m, n, k = 1024, 512, 256
    a = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    b = torch.randn((k, n), device=DEVICE, dtype=torch.bfloat16) * 0.25
    bound = _tunable_m_col_stats_gpu._bind_isolated((a, b))
    cfg = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    fn = bound.compile_config(cfg, allow_print=False)
    y, c1, c2, cm = fn(a, b)
    ref_y = (a @ b).to(torch.bfloat16)
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=2e-2)
    yf = y.float().view(m // 256, 256, n)
    torch.testing.assert_close(c1, yf.sum(dim=1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c2, (yf * yf).sum(dim=1), rtol=1e-4, atol=5e-4)
    torch.testing.assert_close(cm, yf.amax(dim=1), rtol=1e-4, atol=1e-4)

    # Verify NaN in CTA 1's half (rows 384..511 of tile 1) propagates across DSMEM.
    a_nan = a.clone()
    a_nan[400, 0] = float("nan")
    _, _, _, cm_nan = fn(a_nan, b)
    assert not torch.isnan(cm_nan[0]).any()
    assert torch.isnan(cm_nan[1]).all()
    assert not torch.isnan(cm_nan[2]).any()


def test_slice_and_subscript_broadcast_aux_numerics() -> None:
    torch.manual_seed(3)
    a8 = (torch.randn((1024, 512), device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    b8 = (torch.randn((1024, 512), device=DEVICE) * 0.5).to(torch.float8_e4m3fn).t()
    sa = torch.rand((1024, 1), device=DEVICE, dtype=torch.float32) + 0.5
    sb = torch.rand((1, 1024), device=DEVICE, dtype=torch.float32) + 0.5
    bias = torch.randn((1024,), device=DEVICE, dtype=torch.bfloat16) * 0.2
    bound_fp8 = _fp8_slice_broadcast_gelu_gpu._bind_isolated((a8, b8, sa, sb, bias))
    ref_fp8 = torch.nn.functional.gelu(
        (a8.float() @ b8.float()) * sa * sb + bias.float()
    ).to(torch.bfloat16)
    wg2_seed = next(
        s
        for s in bound_fp8.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_epi_warp_groups") == 2
    )
    for seed in (
        next(
            s
            for s in bound_fp8.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_cluster_m") == 2
        ),
        wg2_seed,
    ):
        cfg = dict(seed.config)
        bound_fp8.config_spec.normalize(cfg, _fix_invalid=True)
        out_fp8 = bound_fp8.compile_config(
            helion.Config.from_dict(cfg), allow_print=False
        )(a8, b8, sa, sb, bias)
        torch.testing.assert_close(out_fp8, ref_fp8, rtol=2e-2, atol=2e-2)

    a16 = torch.randn((512, 256), device=DEVICE, dtype=torch.bfloat16) * 0.25
    b16 = torch.randn((256, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
    v = torch.randn((512,), device=DEVICE, dtype=torch.float32)
    lw = torch.randn((512,), device=DEVICE, dtype=torch.float32)
    bound_bf16 = _bf16_subscript_broadcast_aux_gpu._bind_isolated((a16, b16, v, lw))
    out_bf16 = bound_bf16.compile_config(
        bound_bf16.config_spec.default_config(), allow_print=False
    )(a16, b16, v, lw)
    ref_bf16 = ((a16.float() @ b16.float()) * v[:, None] + lw[None, :]).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out_bf16, ref_bf16, rtol=2e-2, atol=2e-2)

    # FP8-in -> FP8-out with (M, 1) and (1, N) FP32 scales.
    bound_fp8_out = _fp8_slice_broadcast_fp8_out_gpu._bind_isolated((a8, b8, sa, sb))
    cfg_out = dict(
        next(
            s
            for s in bound_fp8_out.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_cluster_m") == 2
        ).config
    )
    bound_fp8_out.config_spec.normalize(cfg_out, _fix_invalid=True)
    out_f8 = bound_fp8_out.compile_config(
        helion.Config.from_dict(cfg_out), allow_print=False
    )(a8, b8, sa, sb)
    ref_f8 = ((a8.float() @ b8.float()) * sa * sb).to(torch.float8_e4m3fn)
    torch.testing.assert_close(out_f8.float(), ref_f8.float(), rtol=1e-1, atol=1e-1)


@helion.kernel(backend="cute", static_shapes=True)
def _ln_bwd_tunable_gpu(
    dy: torch.Tensor,
    w: torch.Tensor,
    lw: torch.Tensor,
    xhat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = dy.size()
    n = w.size(1)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    out = torch.empty([m, n], dtype=torch.float32, device=dy.device)
    r1 = torch.empty([m, helion.cdiv(n, bn)], dtype=torch.float32, device=dy.device)
    r2 = torch.empty([m, helion.cdiv(n, bn)], dtype=torch.float32, device=dy.device)
    c1 = torch.empty([helion.cdiv(m, bm), n], dtype=torch.float32, device=dy.device)
    c2 = torch.empty([helion.cdiv(m, bm), n], dtype=torch.float32, device=dy.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, dy[tile_m, tile_k], w[tile_k, tile_n])
        g = acc.to(dy.dtype).to(torch.float32)
        a = g * lw[tile_n][None, :]
        xh = xhat[tile_m, tile_n]
        out[tile_m, tile_n] = a * n
        r1[tile_m, tile_n.id] = torch.sum(a, 1)
        r2[tile_m, tile_n.id] = torch.sum(a * xh, 1)
        c1[tile_m.id, tile_n] = torch.sum(g * xh, 0)
        c2[tile_m.id, tile_n] = torch.sum(g, 0)
    return out, r1, r2, c1, c2


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_rank3_row_sink_gpu(
    do: torch.Tensor,
    vt: torch.Tensor,
    keep: torch.Tensor,
    p: torch.Tensor,
    prs: torch.Tensor,
) -> torch.Tensor:
    bs, m, kk = do.size()
    n = vt.size(2)
    out = torch.empty([bs, m, n], dtype=torch.float32, device=do.device)
    for tile_l, tile_m, tile_n in hl.tile([bs, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc,
                do[tile_l.begin, tile_m, tile_k],
                vt[tile_l.begin, tile_k, tile_n],
            )
        kf = keep[tile_l.begin, tile_m, tile_n].to(do.dtype).to(torch.float32)
        dpk = (acc.to(do.dtype).to(torch.float32) * (kf * 1.1111111111111112)).to(
            do.dtype
        )
        t = dpk.to(torch.float32) * p[tile_l.begin, tile_m, tile_n].to(torch.float32)
        out[tile_l.begin, tile_m, tile_n] = t
        prs[tile_l.begin, tile_m, tile_n.id] = torch.sum(t, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _tile_amax_2d_sink_gpu(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    pmax = torch.empty(
        [helion.cdiv(m, bm), helion.cdiv(n, bn)],
        dtype=torch.float32,
        device=x.device,
    )
    psum = torch.empty(
        [helion.cdiv(m, bm), helion.cdiv(n, bn)],
        dtype=torch.float32,
        device=x.device,
    )
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        g = acc.to(x.dtype)
        out[tm, tn] = g
        pmax[tm.id, tn.id] = torch.amax(torch.abs(g.to(torch.float32)), [0, 1])
        psum[tm.id, tn.id] = torch.sum(g.to(torch.float32), [0, 1])
    return out, pmax, psum


@helion.kernel(backend="cute", static_shapes=True)
def _standalone_tile_sum_2d_sink_gpu(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    psum = torch.empty(
        [helion.cdiv(m, bm), helion.cdiv(n, bn)],
        dtype=torch.float32,
        device=x.device,
    )
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        psum[tm.id, tn.id] = torch.sum(acc.to(x.dtype).to(torch.float32), [0, 1])
    return psum


def test_multi_sink_dag_riding_and_rank3_row_sink_numerics() -> None:
    torch.manual_seed(4)
    m, n, k = 1024, 512, 256
    dy = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16) * 0.2
    w = torch.randn((k, n), device=DEVICE, dtype=torch.bfloat16) * 0.2
    lw = torch.randn((n,), device=DEVICE, dtype=torch.float32) * 0.5
    xh = torch.randn((m, n), device=DEVICE, dtype=torch.float32) * 0.5
    bound_ln = _ln_bwd_tunable_gpu._bind_isolated((dy, w, lw, xh))
    cfg_ln = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    out, r1, r2, c1, c2 = bound_ln.compile_config(cfg_ln, allow_print=False)(
        dy, w, lw, xh
    )
    ref_g = (dy @ w).to(torch.bfloat16).float()
    ref_a = ref_g * lw[None, :]
    torch.testing.assert_close(out, ref_a * n, rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(r1.sum(1), ref_a.sum(1), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(r2.sum(1), (ref_a * xh).sum(1), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(c1.sum(0), (ref_g * xh).sum(0), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(c2.sum(0), ref_g.sum(0), rtol=1e-2, atol=5e-2)

    # Rank-3 batched axis=1 sink + rank-3 slice-tiled exact aux (tests both
    # bm=64 default lanes ownership and bm=128 persistent thread ownership).
    # Use l_dim=96 so 96 * 2 = 192 tiles exceed a full 74-pair GB200/GB300 wave
    # and exercise rank-3 cross-tile epi_tma lookahead across batch boundaries.
    l_dim, bm_dim, bn_dim, bk_dim = 96, 256, 256, 64
    do = (
        torch.randn((l_dim, bm_dim, bk_dim), device=DEVICE, dtype=torch.bfloat16) * 0.25
    )
    vt = (
        torch.randn((l_dim, bk_dim, bn_dim), device=DEVICE, dtype=torch.bfloat16) * 0.25
    )
    keep = torch.rand((l_dim, bm_dim, bn_dim), device=DEVICE) < 0.9
    p = torch.randn((l_dim, bm_dim, bn_dim), device=DEVICE, dtype=torch.bfloat16) * 0.25
    prs = torch.empty(
        (l_dim, bm_dim, bn_dim // 128), device=DEVICE, dtype=torch.float32
    )
    bound_bmm = _bmm_rank3_row_sink_gpu._bind_isolated((do, vt, keep, p, prs))
    ref_dpk = (
        torch.bmm(do, vt).to(torch.bfloat16).float()
        * (keep.to(torch.bfloat16).float() * 1.1111111111111112)
    ).to(torch.bfloat16)
    ref_t = ref_dpk.float() * p.float()
    ref_prs = ref_t.view(l_dim, bm_dim, bn_dim // 128, 128).sum(-1)
    for cfg in (
        bound_bmm.config_spec.default_config(),
        helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
        ),
        helion.Config(
            block_sizes=[256, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_aux_load_mode="epi_tma",
            tcgen05_aux_stages=4,
            tcgen05_epi_subtile_n=32,
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
        ),
    ):
        prs.zero_()
        out_bmm = bound_bmm.compile_config(cfg, allow_print=False)(do, vt, keep, p, prs)
        torch.testing.assert_close(out_bmm, ref_t, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(prs, ref_prs, rtol=1e-2, atol=5e-2)

    # Also verify ln_bwd with epi_tma (staging rider xhat) + epi_subtile_n=32
    # and per-tile batched 2-CTA column exchange.
    cfg_ln_epi = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_aux_load_mode="epi_tma",
        tcgen05_aux_stages=2,
        tcgen05_epi_subtile_n=32,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    out_e, r1_e, r2_e, c1_e, c2_e = bound_ln.compile_config(
        cfg_ln_epi, allow_print=False
    )(dy, w, lw, xh)
    torch.testing.assert_close(out_e, ref_a * n, rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(r1_e.sum(1), ref_a.sum(1), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(r2_e.sum(1), (ref_a * xh).sum(1), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(c1_e.sum(0), (ref_g * xh).sum(0), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(c2_e.sum(0), ref_g.sum(0), rtol=1e-2, atol=5e-2)


def test_2d_tile_sinks_two_cta_amax_and_standalone_one_cta_sum_numerics() -> None:
    torch.manual_seed(5)
    m, n, k = 1024, 512, 256
    x = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wt = torch.randn((k, n), device=DEVICE, dtype=torch.bfloat16) * 0.25
    bound = _tile_amax_2d_sink_gpu._bind_isolated((x, wt))
    cfg = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    fn = bound.compile_config(cfg, allow_print=False)
    out, pmax, psum_2d = fn(x, wt)
    bm, bn = cfg.config["block_sizes"][:2]
    ref_pm = out.float().abs().view(m // bm, bm, n // bn, bn).amax(dim=(1, 3))
    ref_ps = out.float().view(m // bm, bm, n // bn, bn).sum(dim=(1, 3))
    torch.testing.assert_close(pmax, ref_pm, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(psum_2d, ref_ps, rtol=1e-2, atol=5e-2)

    x_nan = x.clone()
    x_nan[400, 0] = float("nan")
    _, pmax_nan, _ = fn(x_nan, wt)
    assert not torch.isnan(pmax_nan[0]).any()
    assert torch.isnan(pmax_nan[1]).all()
    assert not torch.isnan(pmax_nan[2]).any()

    # Standalone (no tile store) 1-CTA ragged 2-D sum ([0, 1]).
    xr = torch.randn((150, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wtr = torch.randn((64, 140), device=DEVICE, dtype=torch.bfloat16) * 0.25
    bound_s = _standalone_tile_sum_2d_sink_gpu._bind_isolated((xr, wtr))
    cfg_s = helion.Config(
        block_sizes=[128, 128, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
    )
    psum = bound_s.compile_config(cfg_s, allow_print=False)(xr, wtr)
    ref_g = (xr @ wtr).to(torch.bfloat16).float()
    ref_sum = torch.tensor(
        [
            [ref_g[:128, :128].sum(), ref_g[:128, 128:].sum()],
            [ref_g[128:, :128].sum(), ref_g[128:, 128:].sum()],
        ],
        device=DEVICE,
    )
    torch.testing.assert_close(psum, ref_sum, rtol=1e-2, atol=5e-2)


@pytest.mark.parametrize(("limit", "min_n"), [(32, 1), (64, 1), (32, 128), (64, 128)])
def test_bounded_tile_reductions_numerics(limit: int, min_n: int) -> None:
    # A tile of at most 64 rows cannot use the exchange of the native epilogue,
    # so two reductions run instead. Small integers keep the sums exact. The
    # last tile holds 1000 % limit rows.
    torch.manual_seed(6)
    x = torch.randint(-2, 3, (1000, 256), device=DEVICE).bfloat16()
    wt = torch.randint(-2, 3, (256, 128), device=DEVICE).bfloat16()
    exact = (x.float() @ wt.float()).bfloat16().float()
    for kernel in (bounded_tile_sum, bounded_tile_amax):
        bound = kernel._bind_isolated((x, wt, limit, min_n))
        configs = [bound.config_spec.default_config()]
        if (limit, min_n) == (32, 1):
            # A tile side of one element, or of one thread, has no thread axis.
            configs += [
                helion.Config(block_sizes=[32, 32, 16]),
                helion.Config(block_sizes=[32, 1, 16]),
                helion.Config(block_sizes=[16, 1, 16], num_threads=[1, 1, 1]),
            ]
        for config in configs:
            result = bound.compile_config(config, allow_print=False)(
                x, wt, limit, min_n
            )
            bm, bn = config.config["block_sizes"][:2]
            rows = exact.split(bm)
            if kernel is bounded_tile_sum:
                expected = torch.stack(
                    [torch.stack([t.sum() for t in r.split(bn, 1)]) for r in rows]
                )
            else:
                out, result = result
                torch.testing.assert_close(out.float(), exact, rtol=0, atol=0)
                expected = torch.stack(
                    [
                        torch.stack([t.abs().amax() for t in r.split(bn, 1)])
                        for r in rows
                    ]
                )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def _masked_rounded_col_sum(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    part = torch.empty((helion.cdiv(m, 128), n), dtype=torch.float32, device=a.device)
    for tm, tn in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        x = acc + 1.0
        if mask is not None:
            x = torch.where(mask[tm, tn], 0.0, x)
        out[tm, tn] = x.to(a.dtype)
        part[tm.id, tn] = x.to(a.dtype).float().sum(0)
    return out, part


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ragged", [False, True])
def test_masked_rounded_col_sum(dtype: torch.dtype, ragged: bool) -> None:
    # The last three rows share a tile with masked lanes. The +1 would
    # contribute even on a zero-padded GEMM row without the reduction mask.
    m, n, k = (131, 72, 64) if ragged else (256, 128, 128)
    a = torch.zeros((m, k), dtype=dtype, device=DEVICE)
    b = torch.zeros((k, n), dtype=dtype, device=DEVICE)
    rows = torch.arange(m, device=DEVICE)
    cols = torch.arange(n, device=DEVICE)
    a[:, 0] = rows % 8
    a[:, 1] = 1
    b[0] = cols % 16
    b[1] = torch.finfo(dtype).eps / 4
    mask = (rows[:, None] + cols[None, :] * 3) % 7 == 0
    args = (a, b, None if ragged else mask)
    bound = _masked_rounded_col_sum._bind_isolated(args)
    seeds = bound.config_spec.compiler_seed_configs
    cfg = seeds[0] if seeds else bound.config_spec.default_config()
    fn = bound.compile_config(cfg, allow_print=False)
    out, part = fn(*args)

    # All rounded values are small integers. An fp32 sum is exact, while
    # summing before the cast would retain the quarter-ulp perturbation.
    ref = (a.float() @ b.float() + 1).to(dtype)
    if not ragged:
        ref.masked_fill_(mask, 0)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    for i, tile in enumerate(ref.split(128)):
        torch.testing.assert_close(part[i], tile.float().sum(0), atol=0, rtol=0)

    a[-1, 0] = float("nan")
    _, poisoned = fn(*args)
    expected = torch.ones_like(mask[-1]) if ragged else ~mask[-1]
    assert torch.equal(poisoned[-1].isnan(), expected)
    assert not poisoned[0].isnan().any()


@pytest.mark.parametrize(
    ("dtype", "zero_on_true"), [(torch.bfloat16, True), (torch.float16, False)]
)
def test_zero_mask_rounding_and_noncanonical_bytes(
    dtype: torch.dtype, zero_on_true: bool
) -> None:
    m, n, k = 256, 128, 128
    a = torch.zeros((m, k), dtype=dtype, device=DEVICE)
    b = torch.zeros((k, n), dtype=dtype, device=DEVICE)
    a[:, :2] = 1
    b[0] = torch.arange(n, device=DEVICE) % 31 + 1
    b[1] = torch.finfo(dtype).eps / 4
    pattern = torch.tensor(
        [0, 1, 2, 0, 128, 255, 0, 0], dtype=torch.uint8, device=DEVICE
    )
    row = torch.arange(m, device=DEVICE)[:, None]
    col = torch.arange(n, device=DEVICE)
    bits = pattern[(row + col) % 8]
    args = (a, b, bits.view(torch.bool), zero_on_true, False, hl.constexpr(0.0))
    bound = masked_gemm_columns._bind_isolated(args)
    seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_aux_load_mode") == "epi_tma"
    )
    # Check eligibility. The final fragment layout guard runs in CuTe.
    op = "true" if zero_on_true else "false"
    assert f"_cute_mask_bool_zero_{op}_u4_b16(" in bound.to_code(seed)
    fn = bound.compile_config(seed, allow_print=False)
    out, part = fn(*args)
    zero = bits != 0 if zero_on_true else bits == 0
    ref = b[0].expand(m, n).masked_fill(zero, 0)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(part, ref.float().view(2, 128, n).sum(1), atol=0, rtol=0)

    # Arithmetic masking of a NaN or infinity would contaminate these zeros.
    a[0, 0], a[1, 0] = float("nan"), float("inf")
    out, _ = fn(*args)
    assert torch.equal(out[0].isnan(), ~zero[0])
    assert torch.equal(out[1].isinf(), ~zero[1])
    assert (out[:2][zero[:2]] == 0).all()
