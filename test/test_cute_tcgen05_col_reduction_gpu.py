"""SM10x GPU numerical tests for tcgen05 column-reduction (axis=0) epilogue sinks."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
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
