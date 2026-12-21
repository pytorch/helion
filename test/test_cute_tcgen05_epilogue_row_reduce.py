"""CPU-only codegen and safety tests for small 2-D auxiliary row reductions in
tcgen05 epilogues (``_AuxiliaryTensorLoadExpr.colvec_row_reduce``)."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import default_cute_mma_support
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_EPS = 1e-5


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _mm_rstd_from_partials(
    d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, hd = d.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=d.dtype, device=d.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(hd):
            acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
        rstd = torch.rsqrt(torch.sum(part[tm, :], dim=-1) / hd + _EPS)
        out[tm, tn] = (acc * rstd[:, None]).to(d.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _mm_amax_from_partials(
    d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, hd = d.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=d.dtype, device=d.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(hd):
            acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
        scale = torch.amax(part[tm, :], dim=-1)
        out[tm, tn] = (acc * scale[:, None]).to(d.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _mm_amin_from_partials(
    d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, hd = d.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=d.dtype, device=d.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(hd):
            acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
        scale = torch.amin(part[tm, :], dim=-1)
        out[tm, tn] = (acc * scale[:, None]).to(d.dtype)
    return out


def test_epilogue_colvec_row_reduce_codegen_all_regimes() -> None:
    bf = torch.bfloat16
    wt = torch.empty(4096, 4096, dtype=bf).T

    with gb300_target():
        # Whole 2-CTA (M=4096), ragged 2-CTA (M=600), pair128 (M=128), and
        # 1-CTA small-M (M=64) all lower cleanly without normalize_reduction_threads
        # failure and emit the inline row reduction over part[tm, :].
        for m, p_cols, expected_loop in (
            (4096, 16, "cutlass.range_constexpr(16)"),
            (4096, 256, "range(cutlass.Int32(256))"),
            (600, 16, "cutlass.range_constexpr(16)"),
            (128, 16, "cutlass.range_constexpr(16)"),
            (64, 16, "cutlass.range_constexpr(16)"),
        ):
            d = torch.empty(m, 4096, dtype=bf)
            part = torch.empty(m, p_cols, dtype=torch.float32)
            bound = cpu_bind(_mm_rstd_from_partials, (d, wt, part))
            assert not bound.config_spec.reduction_block_ids, (m, p_cols)
            for cfg in (
                bound.config_spec.default_config(),
                bound.config_spec.compiler_seed_configs[0],
            ):
                dd = dict(cfg.config)
                bound.config_spec.normalize(dd, _fix_invalid=True)
                src = bound.to_code(helion.Config(**dd))
                assert "tcgen05" in src, (m, p_cols)
                assert expected_loop in src, (m, p_cols)
                assert "cute.math.rsqrt" in src, (m, p_cols)

        # amax and amin reduction ops lower with NaN-propagating fmax/fmin.
        for kern, expected_op in (
            (_mm_amax_from_partials, "cute.arch.fmax("),
            (_mm_amin_from_partials, "cute.arch.fmin("),
        ):
            b_ex = cpu_bind(
                kern,
                (
                    torch.empty(1024, 1024, dtype=bf),
                    torch.empty(1024, 1024, dtype=bf).T,
                    torch.empty(1024, 16, dtype=torch.float32),
                ),
            )
            assert not b_ex.config_spec.reduction_block_ids
            s0 = b_ex.config_spec.compiler_seed_configs[0]
            d0 = dict(s0.config)
            b_ex.config_spec.normalize(d0, _fix_invalid=True)
            src_ex = b_ex.to_code(helion.Config(**d0))
            assert "cutlass.range_constexpr(16)" in src_ex
            assert expected_op in src_ex
            assert "nan=True" in src_ex


def test_epilogue_colvec_row_reduce_declines_out_of_envelope() -> None:
    bf = torch.bfloat16
    d = torch.empty(1024, 1024, dtype=bf)
    wt = torch.empty(1024, 1024, dtype=bf).T

    with gb300_target():
        # P > 512 is declined so its reduction block_id remains active.
        b_big = cpu_bind(
            _mm_rstd_from_partials,
            (d, wt, torch.empty(1024, 1024, dtype=torch.float32)),
        )
        assert b_big.config_spec.reduction_block_ids

        # Non-contiguous trailing dim (stride(1) != 1) is declined.
        part_col = torch.empty(16, 1024, dtype=torch.float32).T
        b_strided = cpu_bind(_mm_rstd_from_partials, (d, wt, part_col))
        assert b_strided.config_spec.reduction_block_ids

        # Non-FP32 auxiliary tensor (bf16) is declined to preserve exact rounding.
        b_bf16 = cpu_bind(
            _mm_rstd_from_partials, (d, wt, torch.empty(1024, 16, dtype=bf))
        )
        assert b_bf16.config_spec.reduction_block_ids

        # External consumer of the row reduction prevents absorption.
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _mm_shared_row_sum(
            d_in: torch.Tensor, w_in: torch.Tensor, part_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, hd = d_in.size()
            _, n = w_in.size()
            out = torch.empty([m, n], dtype=d_in.dtype, device=d_in.device)
            sums = torch.empty([m], dtype=torch.float32, device=d_in.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(hd):
                    acc = torch.addmm(acc, d_in[tm, tk], w_in[tk, tn])
                s = torch.sum(part_in[tm, :], dim=-1)
                sums[tm] = s
                out[tm, tn] = (acc * torch.rsqrt(s / hd + _EPS)[:, None]).to(d_in.dtype)
            return out, sums

        b_shared = cpu_bind(
            _mm_shared_row_sum, (d, wt, torch.empty(1024, 16, dtype=torch.float32))
        )
        assert b_shared.config_spec.reduction_block_ids

        # Mutated auxiliary tensor is declined (not read-only).
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _mm_mutating_part(
            d_in: torch.Tensor, w_in: torch.Tensor, part_in: torch.Tensor
        ) -> torch.Tensor:
            m, hd = d_in.size()
            _, n = w_in.size()
            out = torch.empty([m, n], dtype=d_in.dtype, device=d_in.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(hd):
                    acc = torch.addmm(acc, d_in[tm, tk], w_in[tk, tn])
                part_in[tm, 0] = 1.0
                rstd = torch.rsqrt(torch.sum(part_in[tm, :], dim=-1) / hd + _EPS)
                out[tm, tn] = (acc * rstd[:, None]).to(d_in.dtype)
            return out

        b_mut = cpu_bind(
            _mm_mutating_part, (d, wt, torch.empty(1024, 16, dtype=torch.float32))
        )
        assert b_mut.config_spec.reduction_block_ids


def test_epilogue_colvec_row_reduce_small_m_cache() -> None:
    """Verify M=64 colvec_row_reduce unlocks dense_gemm_facts / one_cta_aligned_n
    (tile_n=48) and emits unrolled cutlass.range_constexpr with a 2-slot M-row
    cache."""
    bf = torch.bfloat16
    with gb300_target():
        b64 = cpu_bind(
            _mm_rstd_from_partials,
            (
                torch.empty(64, 4096, dtype=bf),
                torch.empty(6144, 4096, dtype=bf).T,
                torch.empty(64, 16, dtype=torch.float32),
            ),
        )
        assert b64.config_spec._cute_tcgen05_config.dense_gemm_facts is not None
        assert any(
            s.config.get("tcgen05_tile_n") == 48
            for s in b64.config_spec.compiler_seed_configs
        )
        d64 = dict(b64.config_spec.compiler_seed_configs[0].config)
        b64.config_spec.normalize(d64, _fix_invalid=True)
        src64 = b64.to_code(helion.Config(**d64))
        assert "cutlass.range_constexpr(cute.size(" in src64
        assert "_r0 = cutlass.Int32(-1)" in src64
        assert "_r1 = cutlass.Int32(-1)" in src64
        # TMA-store multi-row fragments must read R2S-retiled coordinates
        # (``tcgen05_tRS_cC_subtile``), never T2R coordinates.
        assert "tcgen05_tRS_cC_subtile" in src64


@helion.kernel(
    static_shapes=True,
    backend="cute",
    dot_precision="tf32",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _mm_rstd_fp32(
    d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, hd = d.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=d.dtype, device=d.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(hd):
            acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
        rstd = torch.rsqrt(torch.sum(part[tm, :], dim=-1) / hd + _EPS)
        out[tm, tn] = acc * rstd[:, None]
    return out


def test_epilogue_colvec_row_reduce_review_regressions() -> None:
    """Cover:
    1. Absorbed reduction block is pinned persistent so a rolled config
       (``reduction_loops=[64]`` on ``P=256``) normalizes to ``[None]``.
    2. ``fast_math=True`` propagates ``fastmath=True`` onto ``cute.math.rsqrt``.
    3. An FP32/TF32 GEMM blocked from tcgen05 (``epilogue_subtile=2``) keeps
       the real universal reduction over ``part`` and still enforces the
       reduction thread-budget check."""
    bf = torch.bfloat16

    @helion.kernel(static_shapes=True, backend="cute", fast_math=True)
    def _mm_rstd_fast_math(
        d: torch.Tensor, wt: torch.Tensor, part: torch.Tensor
    ) -> torch.Tensor:
        m, hd = d.size()
        _, n = wt.size()
        out = torch.empty([m, n], dtype=d.dtype, device=d.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(hd):
                acc = torch.addmm(acc, d[tm, tk], wt[tk, tn])
            rstd = torch.rsqrt(torch.sum(part[tm, :], dim=-1) / hd + _EPS)
            out[tm, tn] = (acc * rstd[:, None]).to(d.dtype)
        return out

    with gb300_target():
        # 1. Pinned persistent reduction_loops slot on P=256.
        b256 = cpu_bind(
            _mm_rstd_from_partials,
            (
                torch.empty(4096, 4096, dtype=bf),
                torch.empty(4096, 4096, dtype=bf).T,
                torch.empty(4096, 256, dtype=torch.float32),
            ),
        )
        assert b256.config_spec.reduction_loops
        assert b256.config_spec.reduction_loops[0].persistent_reason is not None
        d256 = dict(b256.config_spec.compiler_seed_configs[0].config)
        d256["reduction_loops"] = [64]
        b256.config_spec.normalize(d256, _fix_invalid=True)
        assert d256["reduction_loops"] == [None]
        src256 = b256.to_code(helion.Config(**d256))
        assert "range(cutlass.Int32(256))" in src256

        # 2. fast_math=True forwards fastmath=True directly to cute.math.rsqrt.
        bfm = cpu_bind(
            _mm_rstd_fast_math,
            (
                torch.empty(1024, 1024, dtype=bf),
                torch.empty(1024, 1024, dtype=bf).T,
                torch.empty(1024, 16, dtype=torch.float32),
            ),
        )
        dfm = dict(bfm.config_spec.compiler_seed_configs[0].config)
        bfm.config_spec.normalize(dfm, _fix_invalid=True)
        src_fm = bfm.to_code(helion.Config(**dfm))
        assert re.search(r"cute\.math\.rsqrt\([^)]*fastmath=True\)", src_fm)

    # 3. With ``tcgen05_tf32=True`` (matching live SM100/GB200 where TF32
    #    tcgen05 search is active and pins ``part`` persistent),
    #    ``epilogue_subtile=2`` routes FP32 off tcgen05:
    #    (a) over-budget ``block_sizes=[128, 128, 64]`` is rejected by
    #        ``normalize(..., _fix_invalid=True)`` (matching GB200);
    #    (b) with explicit ``num_threads`` leaving 16 reduction threads
    #        (``2 <= available < P=256``), the pinned epilogue reduction
    #        stays persistent (never writing a rolled chunk for a pinned
    #        spec) and renders the real universal ``warp_reduction_sum``
    #        over ``part.iterator`` (never suppressed to 0.0).
    with (
        gb300_target(),
        patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)),
    ):
        bf32 = cpu_bind(
            _mm_rstd_fp32,
            (
                torch.empty(256, 256, dtype=torch.float32),
                torch.empty(256, 256, dtype=torch.float32).T,
                torch.empty(256, 256, dtype=torch.float32),
            ),
        )
        assert bf32.config_spec.tcgen05.search_enabled
        assert bf32.config_spec.reduction_loops
        assert bf32.config_spec.reduction_loops[0].persistent_reason is not None

        # (a) Over-budget non-tcgen05 config is rejected loudly.
        df32_over = dict(bf32.config_spec.default_config().config)
        df32_over["block_sizes"] = [128, 128, 64]
        df32_over["epilogue_subtile"] = 2
        df32_over["reduction_loops"] = [None]
        with pytest.raises(helion.exc.InvalidConfig):
            bf32.config_spec.normalize(dict(df32_over), _fix_invalid=True)

        # (b) With 16 reduction threads left (8 * 8 * 1 = 64 non-reduction
        #     threads -> available = 1024 // 64 = 16 < P=256), the pinned
        #     reduction stays persistent (reduction_loops=[None]) and
        #     renders cleanly on the universal lowering.
        nt_map = {0: 8, 1: 8, 2: 1, 3: 0}
        df32_ok = dict(df32_over)
        df32_ok["num_threads"] = [
            nt_map[sp.block_id] for sp in bf32.config_spec.num_threads
        ]
        bf32.config_spec.normalize(df32_ok, _fix_invalid=True)
        assert df32_ok["reduction_loops"] == [None]
        src_f32 = bf32.to_code(helion.Config(**df32_ok))
        assert "part.iterator" in src_f32
        assert "warp_reduction_sum" in src_f32
        assert "block=(16, 8, 8)" in src_f32


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_epilogue_colvec_row_reduce_sm100_parity() -> None:
    """Verify SM100 GPU numerical parity for ``sum`` small 2-D auxiliary row
    reductions lowered inline inside the tcgen05 epilogue (small-M 1-CTA with
    strongly distinct per-row partials on ``bm=64`` TMA store, ragged 2-CTA,
    whole 2-CTA unrolled P=16, and looped P=64)."""
    torch.manual_seed(0)
    bf = torch.bfloat16
    for m, p_cols in ((64, 16), (600, 16), (1024, 16), (1024, 64)):
        d = torch.randn(m, 1024, device=DEVICE, dtype=bf) * 0.25
        wt = (torch.randn(1024, 1024, device=DEVICE, dtype=bf) * 0.25).t()
        if m == 64:
            # Strongly distinct per-row partials catch any M-row coordinate
            # mismatch between T2R and R2S-retiled fragments on bm=64 TMA store.
            row_ids = torch.arange(1, m + 1, device=DEVICE, dtype=torch.float32)
            part = row_ids[:, None].expand(m, p_cols).contiguous() * 0.25
        else:
            part = torch.rand(m, p_cols, device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
        ref_rstd = torch.rsqrt(part.sum(dim=-1) / 1024.0 + 1e-5)
        ref = ((d.float() @ wt.float()) * ref_rstd[:, None]).to(bf)
        bound = _mm_rstd_from_partials.bind((d, wt, part))
        dd = dict(bound.config_spec.compiler_seed_configs[0].config)
        bound.config_spec.normalize(dd, _fix_invalid=True)
        out = bound.compile_config(helion.Config(**dd))(d, wt, part)
        torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_epilogue_colvec_row_reduce_extrema_and_fallback_sm100_parity() -> None:
    """Verify SM100 GPU numerical parity for ``amax`` / ``amin`` with NaN
    propagation, plus both over-budget rejection and live numerical parity on
    the FP32/TF32 ``epilogue_subtile=2`` non-tcgen05 fallback path."""
    torch.manual_seed(1)
    bf = torch.bfloat16
    d = torch.randn(1024, 1024, device=DEVICE, dtype=bf) * 0.25
    wt = (torch.randn(1024, 1024, device=DEVICE, dtype=bf) * 0.25).t()
    part = torch.randn(1024, 16, device=DEVICE, dtype=torch.float32) * 0.5
    part[3, 5] = float("nan")
    for kern, ref_scale in (
        (_mm_amax_from_partials, part.amax(dim=-1)),
        (_mm_amin_from_partials, part.amin(dim=-1)),
    ):
        ref_ex = ((d.float() @ wt.float()) * ref_scale[:, None]).to(bf)
        bound_ex = kern.bind((d, wt, part))
        dd_ex = dict(bound_ex.config_spec.compiler_seed_configs[0].config)
        bound_ex.config_spec.normalize(dd_ex, _fix_invalid=True)
        out_ex = bound_ex.compile_config(helion.Config(**dd_ex))(d, wt, part)
        assert torch.isnan(out_ex[3]).all(), "NaN row must propagate"
        torch.testing.assert_close(out_ex, ref_ex, atol=1e-1, rtol=2e-2, equal_nan=True)

    # Non-tcgen05 fallback (fp32/tf32 with epilogue_subtile=2, P=256):
    # (a) over-budget block_sizes=[128, 128, 64] raises InvalidConfig;
    # (b) budgeted num_threads (8*8*1=64 non-reduction threads -> 16 reduction
    #     threads, 2 <= available < P=256) stays persistent, runs the universal
    #     reduction over ``part`` (never suppressed to 0.0), and matches eager
    #     PyTorch.
    d32 = torch.randn(256, 256, device=DEVICE, dtype=torch.float32) * 0.25
    wt32 = (torch.randn(256, 256, device=DEVICE, dtype=torch.float32) * 0.25).t()
    part32 = torch.rand(256, 256, device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    ref32 = (d32 @ wt32) * torch.rsqrt(part32.sum(dim=-1) / 256.0 + _EPS)[:, None]
    bf32 = _mm_rstd_fp32.bind((d32, wt32, part32))
    df32_over = dict(bf32.config_spec.default_config().config)
    df32_over["block_sizes"] = [128, 128, 64]
    df32_over["epilogue_subtile"] = 2
    df32_over["reduction_loops"] = [None]
    with pytest.raises(helion.exc.InvalidConfig):
        bf32.config_spec.normalize(dict(df32_over), _fix_invalid=True)
    nt_map = {0: 8, 1: 8, 2: 1, 3: 0}
    df32_ok = dict(df32_over)
    df32_ok["num_threads"] = [
        nt_map[sp.block_id] for sp in bf32.config_spec.num_threads
    ]
    bf32.config_spec.normalize(df32_ok, _fix_invalid=True)
    assert df32_ok["reduction_loops"] == [None]
    out32 = bf32.compile_config(helion.Config(**df32_ok))(d32, wt32, part32)
    torch.testing.assert_close(out32, ref32, atol=1e-2, rtol=1e-2)
