"""CPU codegen and SM100 GPU parity tests for CuTe bind-time row-stats fission."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import row_stats_fission as _row_stats_fission_mod
from helion._compiler.cute.row_stats_fission import _should_materialize_stage0_lhs
from helion._compiler.cute.state import cute_env_state
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_EPS = 1e-5
_FP8_E4M3_MAX = 448.0


_IMPURE_HELPER_CALLS = 0


def _impure_atomic_helper(
    xs: torch.Tensor, counts: torch.Tensor, tm: hl.Tile
) -> torch.Tensor:
    global _IMPURE_HELPER_CALLS
    _IMPURE_HELPER_CALLS += 1
    hl.atomic_add(counts, [tm], hl.full([tm], 1, dtype=torch.int32))
    return xs


class _ImpureAliasOps:
    """Module-like namespace whose ``sum`` performs an atomic side effect."""

    @staticmethod
    def sum(
        xs: torch.Tensor, counts: torch.Tensor, tm: hl.Tile, dim: int = -1
    ) -> torch.Tensor:
        hl.atomic_add(counts, [tm], hl.full([tm], 1, dtype=torch.int32))
        return torch.sum(xs, dim=dim)


class _SquaredSumAliasOps:
    """Module-like namespace whose ``sum`` spells ``sum`` but squares tile sums."""

    @staticmethod
    def sum(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.sum(x, dim=dim).square()


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_exact_mm(x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xn = (xs * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=False,
    cute_materialize_transformed_operands=False,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_exact_mm_opt_out(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xn = (xs * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _ln_exact_mm(
    x: torch.Tensor, g: torch.Tensor, b: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        s1 = hl.zeros([tm], dtype=torch.float32)
        s2 = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            s1 = s1 + torch.sum(xs, dim=-1)
            s2 = s2 + torch.sum(xs * xs, dim=-1)
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xn = (
                (xs - mean[:, None]) * rstd[:, None] * g[tk].to(torch.float32)[None, :]
                + b[tk].to(torch.float32)[None, :]
            ).to(x.dtype)
            acc = torch.addmm(acc, xn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _res_rms_exact_mm(
    x: torch.Tensor, y: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = x[tm, tk].to(torch.float32) + y[tm, tk].to(torch.float32)
            ss = ss + torch.sum(hs * hs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = x[tm, tk].to(torch.float32) + y[tm, tk].to(torch.float32)
            hn = (hs * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, hn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=False,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _res_rms_region_fission_only_mm(
    x: torch.Tensor, y: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = x[tm, tk].to(torch.float32) + y[tm, tk].to(torch.float32)
            ss = ss + torch.sum(hs * hs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = x[tm, tk].to(torch.float32) + y[tm, tk].to(torch.float32)
            hn = (hs * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, hn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _gelu_ln_mm(
    h: torch.Tensor, g: torch.Tensor, b: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tm, tn in hl.tile([m, n]):
        s1 = hl.zeros([tm], dtype=torch.float32)
        s2 = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = h[tm, tk].to(torch.float32)
            u = hs * 0.5 * (torch.erf(hs * 0.7071067811865476) + 1.0)
            s1 = s1 + torch.sum(u, dim=-1)
            s2 = s2 + torch.sum(u * u, dim=-1)
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            hs = h[tm, tk].to(torch.float32)
            u = hs * 0.5 * (torch.erf(hs * 0.7071067811865476) + 1.0)
            gk = g[tk].to(torch.float32)
            bk = b[tk].to(torch.float32)
            a = (((u - mean[:, None]) * rstd[:, None]) * gk[None, :] + bk[None, :]).to(
                h.dtype
            )
            acc = torch.addmm(acc, a, wt[tk, tn])
        out[tm, tn] = acc.to(h.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _fp8_quant_mm(
    x: torch.Tensor, w_fp8_t: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w_fp8_t.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        amax = hl.full([tm], 0.0, dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            amax = torch.maximum(amax, torch.amax(torch.abs(xs), dim=-1))
        scale = torch.clamp(amax, min=1e-12) / _FP8_E4M3_MAX
        inv_scale = 1.0 / scale
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xq = torch.clamp(
                xs * inv_scale[:, None], min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX
            ).to(torch.float8_e4m3fn)
            acc = hl.dot(xq, w_fp8_t[tk, tn], acc=acc)
        out[tm, tn] = (acc * scale[:, None] * w_scale[tn]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _epilogue_only_rms_fold(x: torch.Tensor, wgt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wgt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wgt[tk, tn])
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=True,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _side_effect_preloop_mm(
    x: torch.Tensor, wt: torch.Tensor, dbg: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        dbg[tm] = rstd
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xn = (x[tm, tk].to(torch.float32) * rstd[:, None]).to(x.dtype)
            acc = torch.addmm(acc, xn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=False,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_materialize_only_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xn = (xs * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xn, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    cute_region_fission=False,
    cute_materialize_transformed_operands=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _fp8_quant_materialize_only_mm(
    x: torch.Tensor, w_fp8_t: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w_fp8_t.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        amax = hl.full([tm], 0.0, dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            amax = torch.maximum(amax, torch.amax(torch.abs(xs), dim=-1))
        scale = torch.clamp(amax, min=1e-12) / _FP8_E4M3_MAX
        inv_scale = 1.0 / scale
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            xq = torch.clamp(
                xs * inv_scale[:, None], min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX
            ).to(torch.float8_e4m3fn)
            acc = hl.dot(xq, w_fp8_t[tk, tn], acc=acc)
        out[tm, tn] = (acc * scale[:, None] * w_scale[tn]).to(x.dtype)
    return out


def test_stage0_lhs_cost_model_general_regimes() -> None:
    """Verify the first-principles compute/bandwidth cost model across
    width narrowing, multi-input bandwidth savings, SFU amortization, and
    negative widening/cheap-elementwise regimes."""
    bf = torch.bfloat16
    fp32 = torch.float32
    fp8 = torch.float8_e4m3fn
    # 1. Width narrowing: bf16 -> fp8 and fp32 -> bf16 always materialize.
    assert _should_materialize_stage0_lhs(fp8, (bf,), 0, 512)
    assert _should_materialize_stage0_lhs(bf, (fp32,), 0, 512)
    # 2. Width widening: fp8 -> bf16 never materializes (increases HBM traffic).
    assert not _should_materialize_stage0_lhs(bf, (fp8,), 32, 8192)
    # 3. Multi-input bandwidth savings: 2x bf16 -> 1x bf16 saves HBM reads
    #    for n_tiles >= 2 (N > 128), not for a single tile (N <= 128).
    assert _should_materialize_stage0_lhs(bf, (bf, bf), 0, 256)
    assert not _should_materialize_stage0_lhs(bf, (bf, bf), 0, 128)
    # 4. SFU compute amortization scales with transcendental op count:
    #    - 1 transcendental (16 units) on bf16 (2 B) crosses at N >= 4096 (32 tiles).
    assert not _should_materialize_stage0_lhs(bf, (bf,), 16, 2048)
    assert _should_materialize_stage0_lhs(bf, (bf,), 16, 4096)
    #    - 2 transcendentals (32 units) on bf16 crosses at N >= 2048 (16 tiles).
    assert not _should_materialize_stage0_lhs(bf, (bf,), 32, 1024)
    assert _should_materialize_stage0_lhs(bf, (bf,), 32, 2048)
    #    - Cheap single-input elementwise (0 SFU units) never materializes.
    assert not _should_materialize_stage0_lhs(bf, (bf,), 0, 65536)


def test_row_stats_fission_opt_in_settings_and_small_n_gate() -> None:
    """Verify strict separation of opt-in settings and single-tile N gate:
    - Both False: no fission or scratch buffers.
    - ``cute_region_fission=True`` alone: hoists ``[m]`` stats without
      materializing ``[m, k]`` LHS operands.
    - ``cute_materialize_transformed_operands=True`` alone: declines stats-only
      split when cost model declines ``[m, k]``, and fires when ``[m, k]`` is
      materialized (e.g. narrowing FP8).
    - Single-tile ``N <= 256`` declines fission (avoids pure launch overhead)."""
    bf = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    x = torch.empty(1024, 1024, dtype=bf)
    y = torch.empty(1024, 1024, dtype=bf)
    g = torch.empty(1024, dtype=bf)
    wt = torch.empty(1024, 1024, dtype=bf).T
    wt_small_n = torch.empty(256, 1024, dtype=bf).T
    w_fp8_t = torch.empty(1024, 1024, dtype=fp8).T
    w_scale = torch.empty(1024, dtype=torch.float32)

    with gb300_target():
        # Explicit opt-out (False, False) leaves fission disabled.
        b_opt_out = cpu_bind(_rms_exact_mm_opt_out, (x, g, wt))
        assert cute_env_state(b_opt_out._env).fission_plan is None

        # cute_region_fission=True alone hoists [m] stats without allocating [m, k].
        b_region_only = cpu_bind(_res_rms_region_fission_only_mm, (x, y, g, wt))
        p_region = cute_env_state(b_region_only._env).fission_plan
        assert p_region is not None and p_region.row_stats_region_indices == (0,)
        assert "_helion_row_stat_0" in p_region.materialized_names
        assert "_helion_row_quant_0" not in p_region.materialized_names

        # cute_materialize_transformed_operands=True alone never splits a
        # stats-only kernel that does not materialize an [m, k] operand.
        b_mat_only_stats = cpu_bind(_rms_materialize_only_mm, (x, g, wt))
        assert cute_env_state(b_mat_only_stats._env).fission_plan is None

        # cute_materialize_transformed_operands=True alone DOES fire when
        # Stage 0 materializes a narrowed [m, k] operand (bf16 -> fp8).
        b_mat_only_fp8 = cpu_bind(_fp8_quant_materialize_only_mm, (x, w_fp8_t, w_scale))
        p_mat_fp8 = cute_env_state(b_mat_only_fp8._env).fission_plan
        assert (
            p_mat_fp8 is not None
            and "_helion_row_quant_0" in p_mat_fp8.materialized_names
        )

        # Single-tile N <= 256 declines fission (no N-tile recomputation).
        b_small_n = cpu_bind(_rms_exact_mm, (x, g, wt_small_n))
        assert cute_env_state(b_small_n._env).fission_plan is None


def test_row_stats_fission_admits_exact_norms() -> None:
    bf = torch.bfloat16
    x = torch.empty(4096, 4096, dtype=bf)
    y = torch.empty(4096, 4096, dtype=bf)
    g = torch.empty(4096, dtype=bf)
    b = torch.empty(4096, dtype=bf)
    wt = torch.empty(4096, 4096, dtype=bf).T

    with gb300_target():
        for name, kernel, args in (
            ("rms_exact", _rms_exact_mm, (x, g, wt)),
            ("ln_exact", _ln_exact_mm, (x, g, b, wt)),
        ):
            bound = cpu_bind(kernel, args)
            plan = cute_env_state(bound._env).fission_plan
            assert plan is not None and plan.row_stats_region_indices == (0,), name
            assert "_helion_row_stat_0" in plan.materialized_names, name
            assert "_helion_row_quant_0" not in plan.materialized_names, name
            dc = bound.config_spec.default_config()
            src = bound.to_code(dc)
            assert src.count("PyCodeCache.load") == 2, name

        b_res = cpu_bind(_res_rms_exact_mm, (x, y, g, wt))
        plan_res = cute_env_state(b_res._env).fission_plan
        assert plan_res is not None and plan_res.row_stats_region_indices == (0,)
        assert "_helion_row_quant_0" in plan_res.materialized_names
        assert "_helion_row_stat_0" not in plan_res.materialized_names
        assert b_res.config_spec.tcgen05.row_stats_reduction_seed is not None
        assert b_res.config_spec.compiler_seed_configs
        for cfg in (
            b_res.config_spec.default_config(),
            b_res.config_spec.compiler_seed_configs[0],
        ):
            d = dict(cfg.config)
            b_res.config_spec.normalize(d, _fix_invalid=True)
            src_res = b_res.to_code(helion.Config(**d))
            assert src_res.count("PyCodeCache.load") == 2
            assert "tcgen05" in src_res

        b16 = cpu_bind(_rms_exact_mm, (torch.empty(16, 4096, dtype=bf), g, wt))
        assert cute_env_state(b16._env).fission_plan is not None
        d16 = dict(b16.config_spec.default_config().config)
        b16.config_spec.normalize(d16, _fix_invalid=True)
        src16 = b16.to_code(helion.Config(**d16))
        assert src16.count("PyCodeCache.load") == 2


def test_row_stats_fission_amax_and_tiled_fallback() -> None:
    """Cover amax collapse (-inf and 0.0 floor preservation) and non-collapsed
    tiled Stage 0 fallback (sub-range bounds and narrow bf16 sum)."""
    bf = torch.bfloat16
    x = torch.empty(256, 512, dtype=bf)
    w = torch.empty(512, 512, dtype=bf).T

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _amax_neg_inf_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            mx = hl.full([tm], float("-inf"), dtype=torch.float32)
            for tk in hl.tile(k):
                mx = torch.maximum(mx, torch.amax(x_in[tm, tk].to(torch.float32), -1))
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) - mx[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, w_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _amax_zero_floor_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            mx = hl.full([tm], 0.0, dtype=torch.float32)
            for tk in hl.tile(k):
                mx = torch.maximum(mx, torch.amax(x_in[tm, tk].to(torch.float32), -1))
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) - mx[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, w_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _subrange_stats_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(0, k // 2):
                xs = x_in[tm, tk].to(torch.float32)
                ss = ss + torch.sum(xs * xs, dim=-1)
            rstd = torch.rsqrt(ss / (k // 2) + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, w_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _bf16_narrow_sum_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                ss = ss + torch.sum(x_in[tm, tk], dim=-1)
            scale = 1.0 / (ss + 1.0)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * scale[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, w_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    with gb300_target():
        for name, fn, expect_collapsed in (
            ("amax_neg_inf", _amax_neg_inf_mm, True),
            ("amax_zero_floor", _amax_zero_floor_mm, True),
            ("subrange_stats", _subrange_stats_mm, False),
            ("bf16_narrow_sum", _bf16_narrow_sum_mm, False),
        ):
            bound = cpu_bind(fn, (x, w))
            plan = cute_env_state(bound._env).fission_plan
            assert plan is not None and plan.row_stats_region_indices == (0,), name
            has_red_loop = bool(bound.config_spec.reduction_loops)
            assert has_red_loop is expect_collapsed, name
            if name == "amax_zero_floor":
                assert plan.replacement_body is not None
                assert any(
                    "maximum" in str(ast.dump(s))
                    for s in plan.replacement_body
                    if isinstance(s, ast.For)
                )
            src = bound.to_code(bound.config_spec.default_config())
            assert src.count("PyCodeCache.load") == 2, name


def test_row_stats_fission_declines_impure_helpers_and_shadowed_reducers() -> None:
    """Verify safety declines: epilogue-only reductions, stores/atomics in the
    pre-loop, input mutations, tile_n dependence, impure Python helper calls
    in the tiled path, and shadowed reducer names."""
    bf = torch.bfloat16
    x = torch.empty(256, 512, dtype=bf)
    w = torch.empty(512, 512, dtype=bf).T
    dbg = torch.empty(256, dtype=torch.float32)

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _atomic_xor_preloop_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor, flags: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32)
                ss = ss + torch.sum(xs * xs, dim=-1)
            hl.atomic_xor(flags, [tm], hl.full([tm], 1, dtype=torch.int32))
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _impure_helper_preloop_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = _impure_atomic_helper(x_in[tm, tk].to(torch.float32), counts, tm)
                ss = ss + torch.sum(xs * xs, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _local_alias_impure_sum_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            ops = _ImpureAliasOps
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32)
                ss = ss + ops.sum(xs, counts, tm, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _local_alias_squared_sum_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            ops = _SquaredSumAliasOps
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32)
                ss = ss + ops.sum(xs, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _hl_store_mutates_input_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32)
                ss = ss + torch.sum(xs * xs, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
                hl.store(x_in, [tm, tk], xn)
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _tile_n_dependent_stats_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor, bias_n: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            b_mean = torch.sum(bias_n[tn].to(torch.float32))
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32) + b_mean
                ss = ss + torch.sum(xs * xs, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=False,
        cute_materialize_transformed_operands=False,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _impure_helper_preloop_off_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor, counts_in: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = _impure_atomic_helper(
                    x_in[tm, tk].to(torch.float32), counts_in, tm
                )
                ss = ss + torch.sum(xs * xs, dim=-1)
            rstd = torch.rsqrt(ss / k + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xn = (x_in[tm, tk].to(torch.float32) * rstd[:, None]).to(x_in.dtype)
                acc = torch.addmm(acc, xn, wt_in[tk, tn])
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    counts = torch.empty(256, dtype=torch.int32)
    with gb300_target():
        # Verify the pre-propagation disallowed-global-call check declines
        # direct impure helpers without running an extra trace-time call.
        global _IMPURE_HELPER_CALLS
        _IMPURE_HELPER_CALLS = 0
        cpu_bind(_impure_helper_preloop_off_mm, (x, w, counts))
        calls_off = _IMPURE_HELPER_CALLS
        _IMPURE_HELPER_CALLS = 0
        b_impure_on = cpu_bind(_impure_helper_preloop_mm, (x, w, counts))
        calls_on = _IMPURE_HELPER_CALLS
        assert cute_env_state(b_impure_on._env).fission_plan is None
        assert calls_on == calls_off > 0

        # Verify local-module-alias kernels actually succeed through
        # propagate_types and are declined specifically by the typed
        # TensorType receiver check in _is_pure_stats_preloop_ast.
        orig_pure_check = _row_stats_fission_mod._is_pure_stats_preloop_ast
        pure_results: list[bool] = []

        def _spy_pure_check(*args: object, **kwargs: object) -> bool:
            res = orig_pure_check(*args, **kwargs)  # type: ignore[arg-type]
            pure_results.append(res)
            return res

        for name, fn, args in (
            ("local_alias_impure_sum", _local_alias_impure_sum_mm, (x, w, counts)),
            ("local_alias_squared_sum", _local_alias_squared_sum_mm, (x, w)),
        ):
            pure_results.clear()
            with patch.object(
                _row_stats_fission_mod, "_is_pure_stats_preloop_ast", _spy_pure_check
            ):
                bound_alias = cpu_bind(fn, args)
            assert cute_env_state(bound_alias._env).fission_plan is None, name
            assert pure_results == [False], (name, pure_results)

        for name, fn, args in (
            ("epilogue_only_rms", _epilogue_only_rms_fold, (x, w)),
            ("side_effect_preloop", _side_effect_preloop_mm, (x, w, dbg)),
            ("atomic_xor_preloop", _atomic_xor_preloop_mm, (x, w, counts)),
            ("hl_store_mutates_input", _hl_store_mutates_input_mm, (x, w)),
            (
                "tile_n_dependent_stats",
                _tile_n_dependent_stats_mm,
                (x, w, torch.empty(512, dtype=bf)),
            ),
        ):
            bound = cpu_bind(fn, args)
            assert cute_env_state(bound._env).fission_plan is None, name


def test_row_stats_fission_narrowing_fp8_and_safety_guards() -> None:
    """Verify width-narrowing Stage-0 materialization (bf16 -> fp8), unused
    stat-buffer pruning, LDG.128 vectorization, and AST safety declines."""
    bf = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    x = torch.empty(1024, 1024, dtype=bf)
    w_fp8_t = torch.empty(1024, 1024, dtype=fp8).T
    w_scale = torch.empty(1024, dtype=torch.float32)

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _fp8_quant_no_epilogue_stat_mm(
        x_in: torch.Tensor, w_in: torch.Tensor
    ) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            amax = hl.full([tm], 0.0, dtype=torch.float32)
            for tk in hl.tile(k):
                amax = torch.maximum(
                    amax, torch.amax(torch.abs(x_in[tm, tk].to(torch.float32)), dim=-1)
                )
            inv_scale = _FP8_E4M3_MAX / torch.clamp(amax, min=1e-12)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xq = torch.clamp(
                    x_in[tm, tk].to(torch.float32) * inv_scale[:, None],
                    min=-_FP8_E4M3_MAX,
                    max=_FP8_E4M3_MAX,
                ).to(torch.float8_e4m3fn)
                acc = hl.dot(xq, w_in[tk, tn], acc=acc)
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _fp8_cumsum_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            amax = hl.full([tm], 0.0, dtype=torch.float32)
            for tk in hl.tile(k):
                amax = torch.maximum(
                    amax, torch.amax(torch.abs(x_in[tm, tk].to(torch.float32)), dim=-1)
                )
            inv_scale = _FP8_E4M3_MAX / torch.clamp(amax, min=1e-12)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xq = torch.cumsum(
                    x_in[tm, tk].to(torch.float32) * inv_scale[:, None], dim=-1
                ).to(torch.float8_e4m3fn)
                acc = hl.dot(xq, w_in[tk, tn], acc=acc)
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        cute_materialize_transformed_operands=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _fp8_shape_attr_mm(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        m, k = x_in.size()
        _, n = w_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            amax = hl.full([tm], 0.0, dtype=torch.float32)
            for tk in hl.tile(k):
                amax = torch.maximum(
                    amax, torch.amax(torch.abs(x_in[tm, tk].to(torch.float32)), dim=-1)
                )
            inv_scale = _FP8_E4M3_MAX / torch.clamp(amax, min=1e-12)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = x_in[tm, tk].to(torch.float32)
                xq = (xs * inv_scale[:, None] / xs.shape[-1]).to(torch.float8_e4m3fn)
                acc = hl.dot(xq, w_in[tk, tn], acc=acc)
            out[tm, tn] = acc.to(x_in.dtype)
        return out

    with gb300_target():
        b = cpu_bind(_fp8_quant_mm, (x, w_fp8_t, w_scale))
        plan = cute_env_state(b._env).fission_plan
        assert plan is not None and plan.row_stats_region_indices == (0,)
        assert "_helion_row_quant_0" in plan.materialized_names
        assert "_helion_row_stat_0" in plan.materialized_names
        assert b.config_spec.compiler_seed_configs
        d = dict(b.config_spec.compiler_seed_configs[0].config)
        b.config_spec.normalize(d, _fix_invalid=True)
        src = b.to_code(helion.Config(**d))
        assert src.count("PyCodeCache.load") == 2
        assert "tcgen05" in src
        assert "ir.VectorType.get([8]" in src

        # When Stage 1 no longer reads the stat buffer, Stage 0 prunes it.
        b_no_stat = cpu_bind(_fp8_quant_no_epilogue_stat_mm, (x, w_fp8_t))
        plan_no_stat = cute_env_state(b_no_stat._env).fission_plan
        assert plan_no_stat is not None
        assert "_helion_row_quant_0" in plan_no_stat.materialized_names
        assert "_helion_row_stat_0" not in plan_no_stat.materialized_names

        # K-tile-dependent ops (cumsum, xs.shape[-1]) decline LHS materialization.
        for name, fn in (
            ("cumsum", _fp8_cumsum_mm),
            ("shape_attr", _fp8_shape_attr_mm),
        ):
            b_safe = cpu_bind(fn, (x, w_fp8_t))
            p_safe = cute_env_state(b_safe._env).fission_plan
            assert p_safe is not None, name
            assert "_helion_row_quant_0" not in p_safe.materialized_names, name


def test_row_stats_fission_wide_transcendental_materialization() -> None:
    """Verify Stage-0 materialization of transcendental-containing same-width
    LHS operands on wide-N grids with 1-D k-vector loads, exact K=768 divisor
    vectorization, default_config() on decode M=16/64 & odd-8 vocab N=50264,
    plus narrow-N and non-transcendental negative guards."""
    bf = torch.bfloat16

    with gb300_target():
        # Wide-N vocab shapes (decode M=16/64, prefill M=4096, odd-8 N=50264):
        # Stage 0 materializes [m, k] bf16 with 1-D g[:]/b[:], prunes unused
        # stat buffers, and default_config() compiles cleanly on tcgen05.
        for m_val, n_val in ((16, 30528), (64, 30528), (4096, 30528), (8192, 50264)):
            b = cpu_bind(
                _gelu_ln_mm,
                (
                    torch.empty(m_val, 768, dtype=bf),
                    torch.empty(768, dtype=bf),
                    torch.empty(768, dtype=bf),
                    torch.empty(n_val, 768, dtype=bf).T,
                ),
            )
            plan = cute_env_state(b._env).fission_plan
            assert plan is not None
            assert "_helion_row_quant_0" in plan.materialized_names
            assert "_helion_row_stat_0" not in plan.materialized_names
            dc = b.config_spec.default_config()
            src = b.to_code(dc)
            assert src.count("PyCodeCache.load") == 2
            assert "tcgen05" in src, (m_val, n_val, dc)
            if m_val == 4096:
                assert "ir.VectorType.get([8]" in src

        # Narrow N (< 4096 for single transcendental) keeps LHS inline.
        b_narrow = cpu_bind(
            _gelu_ln_mm,
            (
                torch.empty(4096, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(1024, 768, dtype=bf).T,
            ),
        )
        plan_narrow = cute_env_state(b_narrow._env).fission_plan
        assert plan_narrow is not None
        assert "_helion_row_quant_0" not in plan_narrow.materialized_names

        # Single-input non-transcendental wide-N norm keeps LHS inline.
        b_rms_wide = cpu_bind(
            _rms_exact_mm,
            (
                torch.empty(4096, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(30528, 768, dtype=bf).T,
            ),
        )
        plan_rms_wide = cute_env_state(b_rms_wide._env).fission_plan
        assert plan_rms_wide is not None
        assert "_helion_row_quant_0" not in plan_rms_wide.materialized_names


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_row_stats_fission_sm100_parity() -> None:
    """Live SM100 numerical parity for Stage-0 multi-input residual-RMSNorm,
    wide-N transcendental GeLU-LayerNorm, and stats-only RMSNorm fission."""
    torch.manual_seed(0)
    bf = torch.bfloat16

    x = torch.randn(256, 1024, device=DEVICE, dtype=bf) * 0.5
    y = torch.randn(256, 1024, device=DEVICE, dtype=bf) * 0.5
    g = torch.randn(1024, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt = (torch.randn(512, 1024, device=DEVICE, dtype=bf) * 0.05).T
    h = x.float() + y.float()
    rstd = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + _EPS)
    ref_res = ((h * rstd * g.float()).to(bf).float() @ wt.float()).to(bf)
    b_res = _res_rms_exact_mm.bind((x, y, g, wt))
    plan_res = cute_env_state(b_res._env).fission_plan
    assert plan_res is not None and "_helion_row_quant_0" in plan_res.materialized_names
    fn_res = b_res.compile_config(b_res.config_spec.default_config())
    got_res = fn_res(x, y, g, wt)
    torch.testing.assert_close(got_res, ref_res, atol=1e-1, rtol=2e-2)

    h2 = torch.randn(128, 768, device=DEVICE, dtype=bf) * 0.5
    g2 = torch.randn(768, device=DEVICE, dtype=bf) * 0.5 + 1.0
    b2 = torch.randn(768, device=DEVICE, dtype=bf) * 0.1
    wt2 = (torch.randn(4096, 768, device=DEVICE, dtype=bf) * 0.05).T
    hs = h2.float()
    u = hs * 0.5 * (torch.erf(hs * 0.7071067811865476) + 1.0)
    mean = u.mean(dim=-1, keepdim=True)
    rstd2 = torch.rsqrt((u * u).mean(dim=-1, keepdim=True) - mean * mean + _EPS)
    a_ref = (((u - mean) * rstd2) * g2.float() + b2.float()).to(bf)
    ref_gelu = (a_ref.float() @ wt2.float()).to(bf)
    b_gelu = _gelu_ln_mm.bind((h2, g2, b2, wt2))
    plan_gelu = cute_env_state(b_gelu._env).fission_plan
    assert (
        plan_gelu is not None and "_helion_row_quant_0" in plan_gelu.materialized_names
    )
    fn_gelu = b_gelu.compile_config(b_gelu.config_spec.default_config())
    got_gelu = fn_gelu(h2, g2, b2, wt2)
    torch.testing.assert_close(got_gelu, ref_gelu, atol=1e-1, rtol=2e-2)

    x3 = torch.randn(128, 512, device=DEVICE, dtype=bf) * 0.5
    g3 = torch.randn(512, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt3 = (torch.randn(512, 512, device=DEVICE, dtype=bf) * 0.05).T
    rstd3 = torch.rsqrt((x3.float() ** 2).mean(dim=-1, keepdim=True) + _EPS)
    ref_rms = ((x3.float() * rstd3 * g3.float()).to(bf).float() @ wt3.float()).to(bf)
    b_rms = _rms_exact_mm.bind((x3, g3, wt3))
    plan_rms = cute_env_state(b_rms._env).fission_plan
    assert (
        plan_rms is not None
        and "_helion_row_stat_0" in plan_rms.materialized_names
        and "_helion_row_quant_0" not in plan_rms.materialized_names
    )
    fn_rms = b_rms.compile_config(b_rms.config_spec.default_config())
    got_rms = fn_rms(x3, g3, wt3)
    torch.testing.assert_close(got_rms, ref_rms, atol=1e-1, rtol=2e-2)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_row_stats_fission_fp8_quant_sm100_parity() -> None:
    """Live SM100 parity for width-narrowing bf16 -> fp8 Stage-0 materialization."""
    torch.manual_seed(1)
    bf = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    x = torch.randn(256, 1024, device=DEVICE, dtype=bf) * 0.5
    w_fp8_t = (
        (torch.randn(512, 1024, device=DEVICE, dtype=torch.float32) * 0.5).to(fp8).T
    )
    w_scale = torch.rand(512, device=DEVICE, dtype=torch.float32) * 0.2 + 0.05

    amax = x.float().abs().amax(dim=-1, keepdim=True)
    scale = amax.clamp(min=1e-12) / _FP8_E4M3_MAX
    xq_ref = (x.float() / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(fp8)
    ref = ((xq_ref.float() @ w_fp8_t.float()) * scale * w_scale[None, :]).to(bf)

    b_fp8 = _fp8_quant_mm.bind((x, w_fp8_t, w_scale))
    plan_fp8 = cute_env_state(b_fp8._env).fission_plan
    assert plan_fp8 is not None and "_helion_row_quant_0" in plan_fp8.materialized_names
    cfg = dict(b_fp8.config_spec.compiler_seed_configs[0].config)
    b_fp8.config_spec.normalize(cfg, _fix_invalid=True)
    fn_fp8 = b_fp8.compile_config(helion.Config(**cfg))
    got = fn_fp8(x, w_fp8_t, w_scale)
    torch.testing.assert_close(got, ref, atol=1e-1, rtol=2e-2)


def test_row_stats_fission_stage1_prologue_and_tmem_a_hoisted_mn_vecs() -> None:
    """Stage-1 operand prologues read Stage-0 row-stat tensors as read-only
    within Stage 1's separate launch, promote a valid tcgen05 default config,
    and bind raw hoisted ``mn_vecs`` without ``hoisted_mn_dag`` under TMEM-A."""
    bf = torch.bfloat16

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        cute_region_fission=True,
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _ln_exact(
        x: torch.Tensor, g: torch.Tensor, b: torch.Tensor, wt: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = wt.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            s1 = hl.zeros([tm], dtype=torch.float32)
            s2 = hl.zeros([tm], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = x[tm, tk].to(torch.float32)
                s1 = s1 + torch.sum(xs, dim=-1)
                s2 = s2 + torch.sum(xs * xs, dim=-1)
            mean = s1 / k
            rstd = torch.rsqrt(s2 / k - mean * mean + _EPS)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xs = x[tm, tk].to(torch.float32)
                gk = g[tk].to(torch.float32)
                bk = b[tk].to(torch.float32)
                a = (
                    ((xs - mean[:, None]) * rstd[:, None]) * gk[None, :] + bk[None, :]
                ).to(x.dtype)
                acc = torch.addmm(acc, a, wt[tk, tn])
            out[tm, tn] = acc.to(x.dtype)
        return out

    with gb300_target():
        for m, n, k in ((512, 512, 256), (1000, 512, 256)):
            x = torch.empty(m, k, dtype=bf)
            g = torch.empty(k, dtype=bf)
            b = torch.empty(k, dtype=bf)
            wt = torch.empty(n, k, dtype=bf).T
            bound = cpu_bind(_ln_exact, (x, g, b, wt))
            tc = bound.config_spec.tcgen05
            assert tc.search_enabled and tc.fission_bundle and tc.prologue_active
            default_src = bound.to_code(bound.config_spec.default_config())
            assert default_src.count("PyCodeCache.load") == 2
            tmem_seed = next(
                (
                    s
                    for s in bound.config_spec.compiler_seed_configs
                    if s.config.get("tcgen05_a_source") == "tmem"
                ),
                None,
            )
            if m % 128:
                # A search has too few pairs here and turns this seed into one
                # CTA of [128, 256, 64]. Its partial tile of 1000 rows cannot
                # hold the transform, and scalar threads would run the product.
                assert tmem_seed is None
                continue
            assert tmem_seed is not None
            tmem_src = bound.to_code(tmem_seed)
            assert "tcgen05_tmem_t_pipe" in tmem_src

        # Verify block_n=8, block_k=16 (32B K-major B rows) is rejected under
        # fix_invalid=False and repaired under fix_invalid=True.
        b_chk = cpu_bind(
            _ln_exact,
            (
                torch.empty(512, 256, dtype=bf),
                torch.empty(256, dtype=bf),
                torch.empty(256, dtype=bf),
                torch.empty(512, 256, dtype=bf).T,
            ),
        )
        cfg_bn8 = dict(b_chk.config_spec.autotune_reference_config().config)
        cfg_bn8["block_sizes"] = [1, 128, 8, 16]
        b_chk.config_spec.normalize(dict(cfg_bn8), _fix_invalid=False)
        b_chk.config_spec.normalize(cfg_bn8, _fix_invalid=True)
        assert cfg_bn8["block_sizes"][3] >= 32 or cfg_bn8["block_sizes"][2] >= 16

        # MN-major B (contiguous [K, N]) must NOT be rejected at bn=8, bk=16.
        b_mn_b = cpu_bind(
            _ln_exact,
            (
                torch.empty(512, 256, dtype=bf),
                torch.empty(256, dtype=bf),
                torch.empty(256, dtype=bf),
                torch.empty(256, 512, dtype=bf),
            ),
        )
        cfg_mn_b = dict(b_mn_b.config_spec.autotune_reference_config().config)
        cfg_mn_b["block_sizes"] = [1, 128, 8, 16]
        b_mn_b.config_spec.normalize(cfg_mn_b, _fix_invalid=False)
        assert cfg_mn_b["block_sizes"] == [1, 128, 8, 16]

        # Fixed-M pinned kernel with K-major B must repair config["block_sizes"]
        # in place rather than mutating a shallow view copy.
        @helion.kernel(static_shapes=True, backend="cute")
        def _fixed_m_mm(x_in: torch.Tensor, wt_in: torch.Tensor) -> torch.Tensor:
            m, k = x_in.size()
            _, n = wt_in.size()
            out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
            for tm, tn in hl.tile([m, n], block_size=[128, None]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x_in[tm, tk], wt_in[tk, tn])
                out[tm, tn] = acc.to(x_in.dtype)
            return out

        b_fm = cpu_bind(
            _fixed_m_mm,
            (torch.empty(512, 256, dtype=bf), torch.empty(512, 256, dtype=bf).T),
        )
        cfg_fm = dict(b_fm.config_spec.autotune_reference_config().config)
        cfg_fm["block_sizes"] = [8, 16]
        b_fm.config_spec.normalize(dict(cfg_fm), _fix_invalid=False)
        b_fm.config_spec.normalize(cfg_fm, _fix_invalid=True)
        assert cfg_fm["block_sizes"][1] >= 32 or cfg_fm["block_sizes"][0] >= 16

        # Verify TMEM-A honors row_major_2d for contiguous (1, M) per-row vectors.
        @helion.kernel(static_shapes=True, backend="cute")
        def _row_scale_1xm(
            x: torch.Tensor, scale_1m: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                s_row = scale_1m[:, tm].reshape([tm, 1]).to(torch.float32)
                for tk in hl.tile(k):
                    a = (
                        x[tm, tk].to(torch.float32) * s_row
                        + g[tk].to(torch.float32)[None, :]
                    ).to(x.dtype)
                    acc = torch.addmm(acc, a, wt[tk, tn])
                out[tm, tn] = acc.to(x.dtype)
            return out

        b_1m = cpu_bind(
            _row_scale_1xm,
            (
                torch.empty(512, 512, dtype=bf),
                torch.empty(1, 512, dtype=torch.float32),
                torch.empty(512, dtype=bf),
                torch.empty(512, 512, dtype=bf).T,
            ),
        )
        tmem_1m = next(
            s
            for s in b_1m.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        src_1m = b_1m.to_code(tmem_1m)
        assert "scale_1m[cutlass.Int32(0)," in src_1m


def test_row_stats_fission_short_non_pow2_seed_unrolls_across_warps() -> None:
    """Short non-pow2 widths (K=768, 1536) seed Stage 0 with next_pow2 threads
    and red_loop=None (128/256 threads) rather than a 32/64-thread rolled loop,
    while wider widths (K=3072, 4096) keep their exact-divisible rolled loop."""
    bf = torch.bfloat16
    with gb300_target():
        for k_val, exp_threads, exp_rl in (
            (768, 128, None),
            (1536, 256, None),
            (3072, 128, 1024),
            (4096, 256, 2048),
        ):
            b = cpu_bind(
                _rms_exact_mm,
                (
                    torch.empty(64, k_val, dtype=bf),
                    torch.empty(k_val, dtype=bf),
                    torch.empty(512, k_val, dtype=bf).T,
                ),
            )
            seed = b.config_spec.tcgen05.row_stats_reduction_seed
            assert seed is not None, k_val
            assert seed[4] == exp_threads, (k_val, seed)
            assert seed[8] == exp_rl, (k_val, seed)
            cfg = dict(b.config_spec.compiler_seed_configs[0].config)
            b.config_spec.normalize(cfg, _fix_invalid=True)
            src = b.to_code(helion.Config(**cfg))
            assert src.count("PyCodeCache.load") == 2, k_val
            if k_val == 768:
                # ConfigGeneration.flatten -> unflatten drops Stage 0's
                # non-matmul num_threads and cute_vector_widths; _stage_config
                # restores them so Stage 0 keeps 128 threads and vec=8.
                gen = ConfigGeneration(b.config_spec)
                rt_cfg = gen.unflatten(gen.flatten(helion.Config(**cfg)))
                src_rt = b.to_code(rt_cfg)
                assert f"block=({exp_threads}, 1, 1)" in src_rt
                assert "cutlass.range_constexpr(8)" in src_rt
                # An explicit rolled reduction_loops=[256] clamps threads to 32.
                rolled_cfg = dict(rt_cfg.config) | {"reduction_loops": [256]}
                b.config_spec.normalize(rolled_cfg, _fix_invalid=True)
                src_rolled = b.to_code(helion.Config(**rolled_cfg))
                assert "block=(32, 1, 1)" in src_rolled


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_row_stats_fission_short_non_pow2_sm100_parity() -> None:
    """Verify SM100 numerical parity of the masked next_pow2-thread unrolled
    Stage-0 reduction (K=768, 128 threads, red_loop=None)."""
    torch.manual_seed(7)
    bf = torch.bfloat16
    m, k, n = 64, 768, 512
    x = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    g = torch.randn(k, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt = (torch.randn(n, k, device=DEVICE, dtype=bf) * 0.25).t()
    bound = _rms_exact_mm.bind((x, g, wt))
    seed = bound.config_spec.tcgen05.row_stats_reduction_seed
    assert seed is not None and seed[4] == 128 and seed[8] is None
    cfg = dict(bound.config_spec.compiler_seed_configs[0].config)
    bound.config_spec.normalize(cfg, _fix_invalid=True)
    out = bound.compile_config(helion.Config(**cfg))(x, g, wt)
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + _EPS)
    ref = (((xf * rstd * g.float()[None, :]).to(bf).float()) @ wt.float()).to(bf)
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)
