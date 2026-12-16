"""CPU codegen, safety-guard, and SM100 GPU parity tests for tcgen05 side
K-reductions and 1-D per-row side stores (``tcgen05/side_k_reduction.py``)."""

from __future__ import annotations

import ast

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05.operand_prologue import prologue_register_budget
from helion._testing import DEVICE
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
def _rms_fold_mm(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xk = x[tm, tk]
            xf = xk.to(torch.float32)
            ss = ss + torch.sum(xf * xf, dim=-1)
            acc = torch.addmm(acc, xk, wt[tk, tn])
        rstd = torch.rsqrt(ss / k + _EPS)
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _layernorm_fold_mm(
    x: torch.Tensor, wt: torch.Tensor, w_col_sum: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        s1 = hl.zeros([tm], dtype=torch.float32)
        s2 = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xk = x[tm, tk]
            xf = xk.to(torch.float32)
            s1 = s1 + torch.sum(xf, dim=-1)
            s2 = s2 + torch.sum(xf * xf, dim=-1)
            acc = torch.addmm(acc, xk, wt[tk, tn])
        mean = s1 / k
        rstd = torch.rsqrt(torch.clamp(s2 / k - mean * mean, min=0.0) + _EPS)
        out[tm, tn] = (
            (acc - mean[:, None] * w_col_sum[tn][None, :]) * rstd[:, None]
        ).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_reordered_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xk = x[tm, tk]
            xf = xk.to(torch.float32)
            ss = ss + torch.sum(xf * xf, dim=-1)
            xg = (xf * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xg, wt[tk, tn])
        rstd = torch.rsqrt(ss / k + _EPS)
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _residual_rms_reordered_mm(
    x: torch.Tensor, res: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            h = x[tm, tk].to(torch.float32) + res[tm, tk].to(torch.float32)
            ss = ss + torch.sum(h * h, dim=-1)
            hg = (h * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, hg, wt[tk, tn])
        rstd = torch.rsqrt(ss / k + _EPS)
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _residual_layernorm_fold_mm(
    x: torch.Tensor, res: torch.Tensor, wt: torch.Tensor, w_col_sum: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        s1 = hl.zeros([tm], dtype=torch.float32)
        s2 = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            h = x[tm, tk].to(torch.float32) + res[tm, tk].to(torch.float32)
            s1 = s1 + torch.sum(h, dim=-1)
            s2 = s2 + torch.sum(h * h, dim=-1)
            acc = torch.addmm(acc, h.to(x.dtype), wt[tk, tn])
        mean = s1 / k
        rstd = torch.rsqrt(torch.clamp(s2 / k - mean * mean, min=0.0) + _EPS)
        out[tm, tn] = (
            (acc - mean[:, None] * w_col_sum[tn][None, :]) * rstd[:, None]
        ).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _qkv_preceding_fold_mm(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xf = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xf * xf, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk2 in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk2], wt[tk2, tn])
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_reordered_with_rstd_store_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    rstd_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xk = x[tm, tk]
            xf = xk.to(torch.float32)
            ss = ss + torch.sum(xf * xf, dim=-1)
            xg = (xf * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xg, wt[tk, tn])
        rstd = torch.rsqrt(ss / k + _EPS)
        rstd_out[tm] = rstd
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out, rstd_out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _qkv_preceding_with_rstd_store_mm(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    rstd_out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        for tk in hl.tile(k):
            xf = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xf * xf, dim=-1)
        rstd = torch.rsqrt(ss / k + _EPS)
        rstd_out[tm] = rstd
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk2 in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk2], wt[tk2, tn])
        out[tm, tn] = (acc * rstd[:, None]).to(x.dtype)
    return out, rstd_out


def test_side_k_reduction_same_loop_fold_and_reordered() -> None:
    """Verify CPU codegen for same-loop fold, multi-stat LayerNorm fold,
    combined A-prologue + side-K (G=1 4-warp and G=2 8-warp), and residual
    shared side_2d norms on 2-CTA and 1-CTA tiles."""
    bf = torch.bfloat16
    x = torch.empty(512, 512, dtype=bf)
    res = torch.empty(512, 512, dtype=bf)
    g = torch.empty(512, dtype=bf)
    wt = torch.empty(512, 512, dtype=bf).T
    w_col_sum = torch.empty(512, dtype=torch.float32)

    with gb300_target():
        # 1. Pure same-loop RMSNorm fold (1 term, 1 post-terminal).
        b_rms = cpu_bind(_rms_fold_mm, (x, wt))
        tc = b_rms.config_spec.tcgen05
        assert tc.a_side_k_reduction and not tc.a_side_k_reduction_with_prologue
        assert tc.a_side_k_reduction_term_count == 1
        assert tc.a_side_k_reduction_post_count == 1
        cfg_rms = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        b_rms.config_spec.normalize(cfg_rms, _fix_invalid=True)
        src_rms = b_rms.to_code(helion.Config(**cfg_rms))
        assert "tcgen05_side_k_sStats" in src_rms
        assert "_sk_r_swz" in src_rms
        assert "_sk_acc_t0" in src_rms
        assert "ReductionOp.ADD" in src_rms
        assert "shuffle_sync_bfly" not in src_rms
        assert "tcgen05_side_k_stats_ready" in src_rms
        assert "tcgen05_prologue_raw_full_mbar" in src_rms

        # 2. Multi-stat LayerNorm fold (2 terms, 2 post-terminals with CSE).
        b_ln = cpu_bind(_layernorm_fold_mm, (x, wt, w_col_sum))
        tc_ln = b_ln.config_spec.tcgen05
        assert tc_ln.a_side_k_reduction
        assert tc_ln.a_side_k_reduction_term_count == 2
        assert tc_ln.a_side_k_reduction_post_count == 2
        cfg_ln = dict(b_ln.config_spec.compiler_seed_configs[0].config)
        b_ln.config_spec.normalize(cfg_ln, _fix_invalid=True)
        src_ln = b_ln.to_code(helion.Config(**cfg_ln))
        assert "tcgen05_side_k_stat_0" in src_ln
        assert "tcgen05_side_k_stat_1" in src_ln

        # 3. Combined A-prologue + side-K (G=1 4-warp and G=2 8-warp).
        b_reord = cpu_bind(_rms_reordered_mm, (x, g, wt))
        assert b_reord.config_spec.tcgen05.a_side_k_reduction_with_prologue
        for xw in (4, 8):
            cfg_r = dict(b_reord.config_spec.compiler_seed_configs[0].config)
            cfg_r["tcgen05_prologue_xform_warps"] = xw
            b_reord.config_spec.normalize(cfg_r, _fix_invalid=True)
            src_r = b_reord.to_code(helion.Config(**cfg_r))
            assert "tcgen05_side_k_sStats" in src_r
            assert "_cute_f32x8_to_bf16x8" in src_r
            if xw == 8:
                assert "number_of_threads=256" in src_r

        # 4. Residual RMSNorm (shared side_2d) & residual LayerNorm (2 terms).
        for fn, args in (
            (_residual_rms_reordered_mm, (x, res, g, wt)),
            (_residual_layernorm_fold_mm, (x, res, wt, w_col_sum)),
        ):
            b_res = cpu_bind(fn, args)
            assert b_res.config_spec.tcgen05.a_side_k_reduction_with_prologue
            cfg_res = dict(b_res.config_spec.compiler_seed_configs[0].config)
            b_res.config_spec.normalize(cfg_res, _fix_invalid=True)
            src_res = b_res.to_code(helion.Config(**cfg_res))
            assert "tcgen05_side_k_sStats" in src_res
            assert "_sk_sF_flat_0" in src_res


def test_side_k_reduction_preceding_loop_and_row_store() -> None:
    """Verify preceding-loop absorption and 1-D per-row FP32 ASideKRowStore
    emission in the epilogue (both same-loop and preceding-loop forms)."""
    bf = torch.bfloat16
    x = torch.empty(512, 512, dtype=bf)
    g = torch.empty(512, dtype=bf)
    wt = torch.empty(512, 512, dtype=bf).T

    with gb300_target():
        # Preceding-loop fold absorbs the first K-loop completely.
        b_prec = cpu_bind(_qkv_preceding_fold_mm, (x, wt))
        assert b_prec.config_spec.tcgen05.a_side_k_reduction
        cfg_p = dict(b_prec.config_spec.compiler_seed_configs[0].config)
        b_prec.config_spec.normalize(cfg_p, _fix_invalid=True)
        src_p = b_prec.to_code(helion.Config(**cfg_p))
        assert "tcgen05_side_k_sStats" in src_p
        assert "warp_reduction_sum" not in src_p

        # Per-row FP32 side stores emit once at n == 0 inside the epilogue.
        for fn, args in (
            (_rms_reordered_with_rstd_store_mm, (x, g, wt)),
            (_qkv_preceding_with_rstd_store_mm, (x, wt)),
        ):
            b_rs = cpu_bind(fn, args)
            assert b_rs.config_spec.tcgen05.a_side_k_reduction
            cfg_rs = dict(b_rs.config_spec.compiler_seed_configs[0].config)
            b_rs.config_spec.normalize(cfg_rs, _fix_invalid=True)
            src_rs = b_rs.to_code(helion.Config(**cfg_rs))
            assert "tcgen05_side_k_sStats" in src_rs
            assert "== cutlass.Int32(0):" in src_rs
            assert ".store(cutlass.Float32(tcgen05_side_k_stat_0))" in src_rs


def test_side_k_reduction_declines_and_envelope_guards() -> None:
    """Verify negative guards:
    - Non-FP32 (bf16) per-row side store declines.
    - Aliased / read-after-write per-row side store declines.
    - External non-matmul consumer of post-terminal broadcast declines.
    - K not divisible by 64 declines.
    - Envelope repair pins cluster_n=1, split_k=1, block_n<=256, and
      xform_warps=4 on pure side-K."""
    bf = torch.bfloat16
    x = torch.empty(512, 512, dtype=bf)
    wt = torch.empty(512, 512, dtype=bf).T

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _bf16_row_store_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        rstd_bf = torch.empty([m], dtype=x_in.dtype, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xk = x_in[tm, tk]
                xf = xk.to(torch.float32)
                ss = ss + torch.sum(xf * xf, dim=-1)
                acc = torch.addmm(acc, xk, wt_in[tk, tn])
            rstd = torch.rsqrt(ss / k + _EPS)
            rstd_bf[tm] = rstd.to(x_in.dtype)
            out[tm, tn] = (acc * rstd[:, None]).to(x_in.dtype)
        return out, rstd_bf

    @helion.kernel(
        static_shapes=True,
        backend="cute",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    def _external_broadcast_consumer_mm(
        x_in: torch.Tensor, wt_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x_in.size()
        _, n = wt_in.size()
        out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
        rstd_2d = torch.empty([m, n], dtype=torch.float32, device=x_in.device)
        for tm, tn in hl.tile([m, n]):
            ss = hl.zeros([tm], dtype=torch.float32)
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xk = x_in[tm, tk]
                xf = xk.to(torch.float32)
                ss = ss + torch.sum(xf * xf, dim=-1)
                acc = torch.addmm(acc, xk, wt_in[tk, tn])
            rstd = torch.rsqrt(ss / k + _EPS)
            rstd_2d[tm, tn] = rstd[:, None] + hl.zeros([tm, tn], dtype=torch.float32)
            out[tm, tn] = (acc * rstd[:, None]).to(x_in.dtype)
        return out, rstd_2d

    with gb300_target():
        assert not cpu_bind(
            _bf16_row_store_mm, (x, wt)
        ).config_spec.tcgen05.a_side_k_reduction
        assert not cpu_bind(
            _external_broadcast_consumer_mm, (x, wt)
        ).config_spec.tcgen05.a_side_k_reduction

        # Dual A+B operand prologue must decline side-K so the B transform is
        # never silently dropped.
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _dual_ab_prologue_side_k_mm(
            x_in: torch.Tensor,
            g_in: torch.Tensor,
            wt_in: torch.Tensor,
            s_in: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x_in.size()
            _, n = wt_in.size()
            out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
            for tm, tn in hl.tile([m, n]):
                ss = hl.zeros([tm], dtype=torch.float32)
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    xf = x_in[tm, tk].to(torch.float32)
                    ss = ss + torch.sum(xf * xf, dim=-1)
                    a = (xf * g_in[tk].to(torch.float32)[None, :]).to(x_in.dtype)
                    b = (
                        wt_in[tk, tn].to(torch.float32)
                        * s_in[tn].to(torch.float32)[None, :]
                    ).to(x_in.dtype)
                    acc = torch.addmm(acc, a, b)
                rstd = torch.rsqrt(ss / k + _EPS)
                out[tm, tn] = (acc * rstd[:, None]).to(x_in.dtype)
            return out

        assert not cpu_bind(
            _dual_ab_prologue_side_k_mm,
            (x, torch.empty(512, dtype=bf), wt, torch.empty(512, dtype=bf)),
        ).config_spec.tcgen05.a_side_k_reduction
        # K not divisible by 64 declines side-K reduction.
        b_k96 = cpu_bind(
            _rms_fold_mm,
            (torch.empty(512, 96, dtype=bf), torch.empty(512, 96, dtype=bf).T),
        )
        assert not b_k96.config_spec.tcgen05.a_side_k_reduction

        # Envelope normalization enforces cluster_n=1, split_k=1, xform_warps=4
        # on pure side-K and rejects invalid explicit configs when fix_invalid=False.
        b_rms = cpu_bind(_rms_fold_mm, (x, wt))
        cfg = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        cfg["tcgen05_cluster_n"] = 2
        cfg["tcgen05_split_k"] = 2
        cfg["tcgen05_prologue_xform_warps"] = 8
        with pytest.raises(helion.exc.InvalidConfig):
            b_rms.config_spec.normalize(dict(cfg), _fix_invalid=False)
        b_rms.config_spec.normalize(cfg, _fix_invalid=True)
        assert cfg["tcgen05_cluster_n"] == 1
        assert cfg["tcgen05_split_k"] == 1
        assert cfg["tcgen05_prologue_xform_warps"] == 4

        # Non-FP32 post-reduction terminal (int32) must decline side-K so
        # integer precision/semantics are never narrowed through FP32 sStats.
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _int32_post_terminal_mm(
            x_in: torch.Tensor, wt_in: torch.Tensor
        ) -> torch.Tensor:
            m, k = x_in.size()
            _, n = wt_in.size()
            out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
            for tm, tn in hl.tile([m, n]):
                ss = hl.zeros([tm], dtype=torch.float32)
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    xk = x_in[tm, tk]
                    xf = xk.to(torch.float32)
                    ss = ss + torch.sum(xf * xf, dim=-1)
                    acc = torch.addmm(acc, xk, wt_in[tk, tn])
                tag = ss.to(torch.int32) + 1
                out[tm, tn] = (acc * (tag[:, None] > 16777216).to(torch.float32)).to(
                    x_in.dtype
                )
            return out

        assert not cpu_bind(
            _int32_post_terminal_mm, (x, wt)
        ).config_spec.tcgen05.a_side_k_reduction

        # Non-128-multiple / small-M shapes (e.g. M=64, M=1000, M=12608) admit
        # side-K on 2-CTA bm=256 (TMA zero-fills tail rows and clips TMA stores),
        # while explicit 1-CTA bm=64 or epi_tile_m=64 is still rejected/repaired.
        b_m64 = cpu_bind(
            _rms_fold_mm,
            (torch.empty(64, 512, dtype=bf), torch.empty(512, 512, dtype=bf).T),
        )
        assert b_m64.config_spec.tcgen05.a_side_k_reduction
        src_m64_def = b_m64.to_code(b_m64.config_spec.default_config())
        assert "@cute.kernel" in src_m64_def
        src_m64 = b_m64.to_code(b_m64.config_spec.compiler_seed_configs[0])
        assert "tcgen05_side_k_sStats" in src_m64

        # Non-64-multiple K still declines side-K cleanly and compiles unfused.
        b_k80 = cpu_bind(
            _rms_fold_mm,
            (torch.empty(256, 80, dtype=bf), torch.empty(512, 80, dtype=bf).T),
        )
        assert not b_k80.config_spec.tcgen05.a_side_k_reduction

        cfg_bm64 = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        cfg_bm64["block_sizes"] = [64, 128, 64]
        cfg_bm64["tcgen05_cluster_m"] = 1
        cfg_bm64["tcgen05_cluster_n"] = 1
        cfg_bm64["tcgen05_cta_group"] = "auto"
        with pytest.raises(helion.exc.InvalidConfig):
            b_rms.config_spec.normalize(dict(cfg_bm64), _fix_invalid=False)
        b_rms.config_spec.normalize(cfg_bm64, _fix_invalid=True)
        assert cfg_bm64["block_sizes"][0] == 128
        assert "tcgen05_side_k_sStats" in b_rms.to_code(helion.Config(**cfg_bm64))

        cfg_epi64 = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        cfg_epi64["tcgen05_layout_overrides_epi_tile_m"] = 64
        with pytest.raises(helion.exc.InvalidConfig):
            b_rms.config_spec.normalize(dict(cfg_epi64), _fix_invalid=False)
        b_rms.config_spec.normalize(cfg_epi64, _fix_invalid=True)
        assert cfg_epi64["tcgen05_layout_overrides_epi_tile_m"] is None

        # (512, 512) at cluster_m=2, bm=128, cta_group="auto": repair and planner
        # agree — fix_invalid=False rejects, fix_invalid=True drops cluster_m to 1
        # (keeping bm=128) instead of raising bm to 256. Same for 128-row shapes.
        cfg_cm2_bm128 = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        cfg_cm2_bm128["block_sizes"] = [128, 128, 64]
        cfg_cm2_bm128["tcgen05_cluster_m"] = 2
        cfg_cm2_bm128["tcgen05_cta_group"] = "auto"
        with pytest.raises(helion.exc.InvalidConfig):
            b_rms.config_spec.normalize(dict(cfg_cm2_bm128), _fix_invalid=False)
        b_rms.config_spec.normalize(cfg_cm2_bm128, _fix_invalid=True)
        assert cfg_cm2_bm128["tcgen05_cluster_m"] == 1
        assert cfg_cm2_bm128["block_sizes"][0] == 128
        assert "tcgen05_side_k_sStats" in b_rms.to_code(helion.Config(**cfg_cm2_bm128))

        b_m128 = cpu_bind(
            _rms_fold_mm,
            (torch.empty(128, 512, dtype=bf), torch.empty(512, 512, dtype=bf).T),
        )
        assert b_m128.config_spec.tcgen05.a_side_k_reduction
        cfg_128 = dict(b_m128.config_spec.compiler_seed_configs[0].config)
        cfg_128["tcgen05_cluster_m"] = 2
        b_m128.config_spec.normalize(cfg_128, _fix_invalid=True)
        assert cfg_128["tcgen05_cluster_m"] == 1
        assert cfg_128["block_sizes"][0] == 128

        # Fixed M block_size=[256, None] must never IndexError in repair.
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _fixed_m256_rms_mm(
            x_in: torch.Tensor, g_in: torch.Tensor, wt_in: torch.Tensor
        ) -> torch.Tensor:
            m, k = x_in.size()
            _, n = wt_in.size()
            out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
            for tm, tn in hl.tile([m, n], block_size=[256, None]):
                ss = hl.zeros([tm], dtype=torch.float32)
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k, block_size=64):
                    xk = x_in[tm, tk]
                    xf = xk.to(torch.float32)
                    ss = ss + torch.sum(xf * xf, dim=-1)
                    xg = (xf * g_in[tk].to(torch.float32)[None, :]).to(x_in.dtype)
                    acc = torch.addmm(acc, xg, wt_in[tk, tn])
                rstd = torch.rsqrt(ss / k + _EPS)
                out[tm, tn] = (acc * rstd[:, None]).to(x_in.dtype)
            return out

        b_fixm = cpu_bind(_fixed_m256_rms_mm, (x, torch.empty(512, dtype=bf), wt))
        assert b_fixm.config_spec.tcgen05.a_side_k_reduction
        cfg_fixm = dict(b_fixm.config_spec.compiler_seed_configs[0].config)
        cfg_fixm["tcgen05_cluster_m"] = 1
        cfg_fixm["tcgen05_cluster_n"] = 1
        cfg_fixm["tcgen05_ab_stages"] = 3
        # With fixed M=256 and cluster_m=1: fix_invalid=False does not reject
        # the unchangeable fixed axis, fix_invalid=True does not IndexError,
        # and the 2-CTA seed still lowers fused side-K cleanly.
        b_fixm.config_spec.normalize(dict(cfg_fixm), _fix_invalid=False)
        b_fixm.config_spec.normalize(cfg_fixm, _fix_invalid=True)
        assert "tcgen05_side_k_sStats" in b_fixm.to_code(
            b_fixm.config_spec.compiler_seed_configs[0]
        )

        # Plain-epilogue _row_broadcast_operand (bias[tn][None, :]) without side-K.
        @helion.kernel(
            static_shapes=True,
            backend="cute",
            ignore_warnings=[helion.exc.FastMathUnused],
        )
        def _plain_row_broadcast_mm(
            x_in: torch.Tensor, wt_in: torch.Tensor, bias_in: torch.Tensor
        ) -> torch.Tensor:
            m, k = x_in.size()
            _, n = wt_in.size()
            out = torch.empty([m, n], dtype=x_in.dtype, device=x_in.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x_in[tm, tk], wt_in[tk, tn])
                out[tm, tn] = (acc + bias_in[tn][None, :]).to(x_in.dtype)
            return out

        b_plain = cpu_bind(
            _plain_row_broadcast_mm, (x, wt, torch.empty(512, dtype=torch.float32))
        )
        assert not b_plain.config_spec.tcgen05.a_side_k_reduction
        src_plain = b_plain.to_code(b_plain.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store_atom" in src_plain

        # 2-CTA CLC persistent scheduler warp (warp 6) must execute
        # setmaxregister_decrease on ALL CTAs (outside block_idx_in_cluster() == 0).
        cfg_clc = dict(b_rms.config_spec.compiler_seed_configs[0].config)
        cfg_clc["tcgen05_persistence_model"] = "clc_persistent"
        cfg_clc["tcgen05_strategy"] = "role_local_with_scheduler"
        cfg_clc["tcgen05_warp_spec_scheduler_warps"] = 1
        cfg_clc["tcgen05_cta_group"] = "auto"
        b_rms.config_spec.normalize(cfg_clc)
        src_clc = b_rms.to_code(helion.Config(**cfg_clc))
        tree = ast.parse(src_clc)
        sched_if = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and ast.unparse(node.test)
            == "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(6)"
        )
        assert isinstance(sched_if.body[0], ast.Expr)
        assert "setmaxregister_decrease(" in ast.unparse(sched_if.body[0])
        assert any(
            isinstance(s, ast.If) and "block_idx_in_cluster()" in ast.unparse(s.test)
            for s in sched_if.body[1:]
        )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_side_k_reduction_same_loop_sm100_parity() -> None:
    """Verify SM100 GPU numerical parity for same-loop RMSNorm fold, LayerNorm
    fold, combined A-prologue + side-K reordered RMSNorm (G=1 and G=2), and
    residual RMSNorm / LayerNorm."""
    torch.manual_seed(0)
    bf = torch.bfloat16
    m, k, n = 512, 512, 512
    x = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    res = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    g = torch.randn(k, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt = (torch.randn(n, k, device=DEVICE, dtype=bf) * 0.25).t()
    w_col_sum = wt.float().sum(dim=0)

    def _run(
        kern: object, args: tuple[torch.Tensor, ...], xw: int | None = None
    ) -> torch.Tensor:
        bound = kern.bind(args)  # type: ignore[attr-defined]
        cfg = dict(bound.config_spec.compiler_seed_configs[0].config)
        if xw is not None:
            cfg["tcgen05_prologue_xform_warps"] = xw
        bound.config_spec.normalize(cfg, _fix_invalid=True)
        return bound.compile_config(helion.Config(**cfg))(*args)

    # 1. RMSNorm fold
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1) + _EPS)
    ref_rms = ((xf @ wt.float()) * rstd[:, None]).to(bf)
    torch.testing.assert_close(
        _run(_rms_fold_mm, (x, wt)), ref_rms, atol=1e-1, rtol=2e-2
    )

    # 2. LayerNorm fold
    mean = xf.mean(dim=-1)
    ln_rstd = torch.rsqrt(
        torch.clamp((xf * xf).mean(dim=-1) - mean * mean, min=0.0) + _EPS
    )
    ref_ln = (
        ((xf @ wt.float()) - mean[:, None] * w_col_sum[None, :]) * ln_rstd[:, None]
    ).to(bf)
    torch.testing.assert_close(
        _run(_layernorm_fold_mm, (x, wt, w_col_sum)), ref_ln, atol=1e-1, rtol=2e-2
    )

    # 3. Reordered RMSNorm (G=1 4-warp and G=2 8-warp)
    xg = (xf * g.float()[None, :]).to(bf)
    ref_reord = ((xg.float() @ wt.float()) * rstd[:, None]).to(bf)
    for xw in (4, 8):
        torch.testing.assert_close(
            _run(_rms_reordered_mm, (x, g, wt), xw=xw), ref_reord, atol=1e-1, rtol=2e-2
        )

    # 4. Residual RMSNorm reordered & residual LayerNorm fold
    h = xf + res.float()
    h_rstd = torch.rsqrt((h * h).mean(dim=-1) + _EPS)
    hg = (h * g.float()[None, :]).to(bf)
    ref_res_rms = ((hg.float() @ wt.float()) * h_rstd[:, None]).to(bf)
    torch.testing.assert_close(
        _run(_residual_rms_reordered_mm, (x, res, g, wt)),
        ref_res_rms,
        atol=1e-1,
        rtol=2e-2,
    )
    h_mean = h.mean(dim=-1)
    h_ln_rstd = torch.rsqrt(
        torch.clamp((h * h).mean(dim=-1) - h_mean * h_mean, min=0.0) + _EPS
    )
    ref_res_ln = (
        ((h.to(bf).float() @ wt.float()) - h_mean[:, None] * w_col_sum[None, :])
        * h_ln_rstd[:, None]
    ).to(bf)
    torch.testing.assert_close(
        _run(_residual_layernorm_fold_mm, (x, res, wt, w_col_sum)),
        ref_res_ln,
        atol=1e-1,
        rtol=2e-2,
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_side_k_reduction_preceding_and_row_store_sm100_parity() -> None:
    """Verify SM100 GPU numerical parity for preceding-loop absorption and 1-D
    per-row FP32 ASideKRowStore outputs (both same-loop G=1/G=2 and preceding-loop)."""
    torch.manual_seed(1)
    bf = torch.bfloat16
    m, k, n = 512, 512, 512
    x = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    g = torch.randn(k, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt = (torch.randn(n, k, device=DEVICE, dtype=bf) * 0.25).t()

    xf = x.float()
    ref_rstd = torch.rsqrt((xf * xf).mean(dim=-1) + _EPS)
    ref_fold = ((xf @ wt.float()) * ref_rstd[:, None]).to(bf)
    xg = (xf * g.float()[None, :]).to(bf)
    ref_reord = ((xg.float() @ wt.float()) * ref_rstd[:, None]).to(bf)

    # 1. Preceding-loop fold (no row store)
    b_p = _qkv_preceding_fold_mm.bind((x, wt))
    cfg_p = dict(b_p.config_spec.compiler_seed_configs[0].config)
    b_p.config_spec.normalize(cfg_p, _fix_invalid=True)
    out_p = b_p.compile_config(helion.Config(**cfg_p))(x, wt)
    torch.testing.assert_close(out_p, ref_fold, atol=1e-1, rtol=2e-2)

    # 2. Same-loop reordered RMSNorm + ASideKRowStore (G=1 and G=2)
    b_rs = _rms_reordered_with_rstd_store_mm.bind((x, g, wt))
    for xw in (4, 8):
        cfg_rs = dict(b_rs.config_spec.compiler_seed_configs[0].config)
        cfg_rs["tcgen05_prologue_xform_warps"] = xw
        b_rs.config_spec.normalize(cfg_rs, _fix_invalid=True)
        out_rs, rstd_rs = b_rs.compile_config(helion.Config(**cfg_rs))(x, g, wt)
        torch.testing.assert_close(out_rs, ref_reord, atol=1e-1, rtol=2e-2)
        torch.testing.assert_close(rstd_rs, ref_rstd, atol=1e-5, rtol=1e-5)

    # 3. Preceding-loop fold + ASideKRowStore
    b_prs = _qkv_preceding_with_rstd_store_mm.bind((x, wt))
    cfg_prs = dict(b_prs.config_spec.compiler_seed_configs[0].config)
    b_prs.config_spec.normalize(cfg_prs, _fix_invalid=True)
    out_prs, rstd_prs = b_prs.compile_config(helion.Config(**cfg_prs))(x, wt)
    torch.testing.assert_close(out_prs, ref_fold, atol=1e-1, rtol=2e-2)
    torch.testing.assert_close(rstd_prs, ref_rstd, atol=1e-5, rtol=1e-5)

    # 4. Partial-M (M=1000, non-256-multiple) parity on BOTH SMEM and TMEM-A
    # with masked ASideKRowStore (zero-padded tail rows, clipped TMA stores).
    m_pm = 1000
    x_pm = torch.randn(m_pm, k, device=DEVICE, dtype=bf) * 0.25
    xf_pm = x_pm.float()
    ref_rstd_pm = torch.rsqrt((xf_pm * xf_pm).mean(dim=-1) + _EPS)
    xg_pm = (xf_pm * g.float()[None, :]).to(bf)
    ref_reord_pm = ((xg_pm.float() @ wt.float()) * ref_rstd_pm[:, None]).to(bf)
    b_pm = _rms_reordered_with_rstd_store_mm.bind((x_pm, g, wt))
    for a_src in ("smem", "tmem"):
        seed_pm = next(
            s
            for s in b_pm.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == a_src
        )
        out_pm, rstd_pm = b_pm.compile_config(seed_pm)(x_pm, g, wt)
        torch.testing.assert_close(out_pm, ref_reord_pm, atol=1e-1, rtol=2e-2)
        torch.testing.assert_close(rstd_pm, ref_rstd_pm, atol=1e-5, rtol=1e-5)


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _rms_reordered_out_arg(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor, rstd: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        ss = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xs = x[tm, tk].to(torch.float32)
            ss = ss + torch.sum(xs * xs, dim=-1)
            a = (xs * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, a, wt[tk, tn])
        r = torch.rsqrt(ss / k + _EPS)
        rstd[tm] = r
        out[tm, tn] = (acc * r[:, None]).to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _res_ln_reordered(
    r: torch.Tensor,
    y: torch.Tensor,
    g: torch.Tensor,
    wt: torch.Tensor,
    gw: torch.Tensor,
    bw: torch.Tensor,
) -> torch.Tensor:
    m, k = r.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=r.dtype, device=r.device)
    for tm, tn in hl.tile([m, n]):
        s1 = hl.zeros([tm], dtype=torch.float32)
        s2 = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            h = r[tm, tk].to(torch.float32) + y[tm, tk].to(torch.float32)
            s1 = s1 + torch.sum(h, dim=-1)
            s2 = s2 + torch.sum(h * h, dim=-1)
            a = (h * g[tk].to(torch.float32)[None, :]).to(r.dtype)
            acc = torch.addmm(acc, a, wt[tk, tn])
        mean = s1 / k
        rstd = torch.rsqrt(s2 / k - mean * mean + _EPS)
        o = rstd[:, None] * (acc - mean[:, None] * gw[tn][None, :]) + bw[tn][None, :]
        out[tm, tn] = o.to(r.dtype)
    return out


def test_side_k_reduction_partial_m_arg_aliasing_and_unified_cse() -> None:
    """Verify (1) pre-allocated writable ``rstd`` arg admits operand prologue +
    side-K when disjoint and declines when aliased, (2) partial-M shapes
    (M=1000, M=12608) admit 2-CTA side-K on SMEM and TMEM-A with
    ``post_acc_wait`` + ``l2_swizzle_size=1`` repair, and (3) unified multi-root
    FX DAG lowering deduplicates ``bf16 -> fp32`` conversions across reduction
    terms and the A-prologue."""
    bf = torch.bfloat16
    f32 = torch.float32

    with gb300_target():
        # 1. Pre-allocated rstd arg: disjoint admits side-K + prologue; aliased declines.
        x_d = torch.empty(512, 512, dtype=bf)
        g_d = torch.empty(512, dtype=bf)
        wt_d = torch.empty(512, 512, dtype=bf).T
        rstd_d = torch.empty(512, dtype=f32)
        b_disj = cpu_bind(_rms_reordered_out_arg, (x_d, g_d, wt_d, rstd_d))
        assert b_disj.config_spec.tcgen05.a_side_k_reduction
        assert b_disj.config_spec.tcgen05.prologue_active
        assert "tcgen05_side_k_sStats" in b_disj.to_code(
            b_disj.config_spec.compiler_seed_configs[0]
        )

        # Shared storage between x and rstd must decline operand prologue + side-K.
        buf = torch.empty(512 * 512, dtype=bf)
        x_alias = buf.view(512, 512)
        rstd_alias = buf[:1024].view(f32)
        b_alias = cpu_bind(_rms_reordered_out_arg, (x_alias, g_d, wt_d, rstd_alias))
        assert not b_alias.config_spec.tcgen05.a_side_k_reduction

        # 2. Partial-M (M=1000) admits 2-CTA side-K on both SMEM and TMEM-A,
        # and repairs pre_acc_wait -> post_acc_wait + cn=2 swizzle -> 1.
        b_m1000 = cpu_bind(
            _res_ln_reordered,
            (
                torch.empty(1000, 512, dtype=bf),
                torch.empty(1000, 512, dtype=bf),
                torch.empty(512, dtype=bf),
                torch.empty(512, 512, dtype=bf).T,
                torch.empty(512, dtype=f32),
                torch.empty(512, dtype=f32),
            ),
        )
        assert b_m1000.config_spec.tcgen05.a_side_k_reduction
        tmem_m1000 = next(
            s
            for s in b_m1000.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        smem_m1000 = next(
            s
            for s in b_m1000.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
        )
        cfg_bad = dict(tmem_m1000.config)
        cfg_bad["tcgen05_aux_load_placement"] = "pre_acc_wait"
        cfg_bad["tcgen05_cluster_n"] = 2
        cfg_bad["tcgen05_l2_swizzle_size"] = 8
        b_m1000.config_spec.normalize(cfg_bad, _fix_invalid=True)
        assert cfg_bad["tcgen05_aux_load_placement"] == "post_acc_wait"
        assert cfg_bad["tcgen05_l2_swizzle_size"] == 1

        # 3. Unified multi-root FX DAG CSE: r.float()+y.float()+g.float() converts
        # once per K-group (12 total across 4 groups on TMEM-A, vs 28 unshared).
        src_tmem = b_m1000.to_code(tmem_m1000)
        assert "_ta_u_g0" in src_tmem
        assert src_tmem.count(".to(cutlass.Float32)") < 20
        src_smem = b_m1000.to_code(smem_m1000)
        assert "_sk_u_i0" in src_smem

        # 4. FP16 unified multi-root DAG uses ``.to(cutlass.Float16)`` (never a
        # non-existent ``_cute_f32x8_to_f16x8`` helper) on SMEM side-K.
        f16 = torch.float16
        b_f16 = cpu_bind(
            _rms_reordered_out_arg,
            (
                torch.empty(512, 512, dtype=f16),
                torch.empty(512, dtype=f16),
                torch.empty(512, 512, dtype=f16).T,
                torch.empty(512, dtype=f32),
            ),
        )
        assert b_f16.config_spec.tcgen05.a_side_k_reduction
        smem_f16 = next(
            s
            for s in b_f16.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
        )
        src_f16 = b_f16.to_code(smem_f16)
        assert "_sk_u_i0" in src_f16
        assert "_cute_f32x8_to_f16x8" not in src_f16
        assert ".to(cutlass.Float16)" in src_f16

        # 5. Single aligned K-tile (K == bk == 64) on partial-M (M=1000) is
        # admitted by both repair and planner for TMEM-A.
        b_k64 = cpu_bind(
            _res_ln_reordered,
            (
                torch.empty(1000, 64, dtype=bf),
                torch.empty(1000, 64, dtype=bf),
                torch.empty(64, dtype=bf),
                torch.empty(512, 64, dtype=bf).T,
                torch.empty(512, dtype=f32),
                torch.empty(512, dtype=f32),
            ),
        )
        tmem_k64 = next(
            s
            for s in b_k64.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        b_k64.config_spec.normalize(dict(tmem_k64.config), _fix_invalid=False)
        assert "tcgen05_tmem_t_pipe" in b_k64.to_code(tmem_k64)


def test_side_k_exact_sd_smem_cap_and_coupled_ready_codegen() -> None:
    """Exact (128, 32) sD pricing unlocks ab=4, c=2 on 256x256 residual
    prologues and ab=6, c=2 on read-only fold (while rejecting ab=4, c=4 and
    repairing c_stages -> 2); SMEM side-K consolidates ready_mbar arrives to
    1 per CTA behind barrier_id=8 with mbarrier_test_wait spin-waiting."""
    bf = torch.bfloat16
    f32 = torch.float32
    with gb300_target():
        # 1. Read-only fold (rms_fold, M > N): ab=6, c=2 seeded, l2g=[2] seeded,
        # ready_mbar count=2, coupled barrier_id=8 ready signaling + mbarrier_test_wait.
        b_fold = cpu_bind(
            _rms_fold_mm,
            (torch.empty(16384, 4096, dtype=bf), torch.empty(4096, 4096, dtype=bf).T),
        )
        smem_seeds = [
            s
            for s in b_fold.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config["block_sizes"] == [256, 256, 64]
        ]
        assert smem_seeds and smem_seeds[0].config["tcgen05_ab_stages"] == 6
        assert smem_seeds[0].config["tcgen05_c_stages"] == 2
        assert any(s.config.get("l2_groupings") == [2] for s in smem_seeds)
        src_fold = b_fold.to_code(smem_seeds[0])
        assert (
            "mbarrier_init(tcgen05_prologue_ready_mbar + _p_ms, cutlass.Int32(2))"
            in src_fold
        )
        assert "cute.arch.barrier(barrier_id=8, number_of_threads=128)" in src_fold
        assert "cute.arch.mbarrier_test_wait(tcgen05_prologue_ready_mbar" in src_fold
        assert prologue_register_budget(4) == (200, 56, 232)
        assert prologue_register_budget(4, is_side_k=True) == (192, 96, 208)
        assert "cute.arch.setmaxregister_increase(208)" in src_fold
        assert "cute.arch.setmaxregister_decrease(96)" in src_fold
        # Plain 4-warp operand prologue without side-K keeps (200, 56, 232).

        @helion.kernel(static_shapes=True, backend="cute")
        def _plain_4w_prologue_mm(
            a: torch.Tensor, g: torch.Tensor, w: torch.Tensor
        ) -> torch.Tensor:
            m_p, k_p = a.size()
            _, n_p = w.size()
            out_p = torch.empty([m_p, n_p], dtype=a.dtype, device=a.device)
            for tm, tn in hl.tile([m_p, n_p]):
                acc_p = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k_p):
                    ag = (
                        a[tm, tk].to(torch.float32) * g[tk].to(torch.float32)[None, :]
                    ).to(a.dtype)
                    acc_p = torch.addmm(acc_p, ag, w[tk, tn])
                out_p[tm, tn] = acc_p.to(a.dtype)
            return out_p

        b_plain_pro = cpu_bind(
            _plain_4w_prologue_mm,
            (
                torch.empty(512, 256, dtype=bf),
                torch.empty(256, dtype=bf),
                torch.empty(512, 256, dtype=bf).T,
            ),
        )
        seed_plain_pro = next(
            s
            for s in b_plain_pro.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config.get("tcgen05_prologue_xform_warps") == 4
        )
        src_plain_pro = b_plain_pro.to_code(seed_plain_pro)
        assert "cute.arch.setmaxregister_increase(232)" in src_plain_pro
        assert "cute.arch.setmaxregister_decrease(56)" in src_plain_pro
        # Coupled ready arrive appears after the xform sA LDS copies.
        assert src_fold.index(
            "mbarrier_arrive(tcgen05_prologue_ready_mbar"
        ) > src_fold.index("cute.autovec_copy(_sk_sA_flat")
        # ab=6, c=4 and c=3 exceed SMEM cap -> refused when fix_invalid=False,
        # repaired to c=2; explicit tcgen05_epi_subtile_n=64 and c=1 ab=7 also refused.
        for bad_c in (3, 4):
            cfg_f_bad = dict(smem_seeds[0].config) | {"tcgen05_c_stages": bad_c}
            with pytest.raises(
                helion.exc.InvalidConfig, match="exceeds prologue SMEM cap"
            ):
                b_fold.config_spec.normalize(dict(cfg_f_bad), _fix_invalid=False)
            cfg_f_fix = dict(cfg_f_bad)
            b_fold.config_spec.normalize(cfg_f_fix, _fix_invalid=True)
            assert cfg_f_fix["tcgen05_ab_stages"] == 6
            assert cfg_f_fix["tcgen05_c_stages"] == 2
        with pytest.raises(helion.exc.InvalidConfig, match="exceeds prologue SMEM cap"):
            b_fold.config_spec.normalize(
                dict(smem_seeds[0].config) | {"tcgen05_epi_subtile_n": 64},
                _fix_invalid=False,
            )
        with pytest.raises(helion.exc.InvalidConfig, match="exceeds prologue SMEM cap"):
            b_fold.config_spec.normalize(
                dict(smem_seeds[0].config)
                | {"tcgen05_c_stages": 1, "tcgen05_ab_stages": 7},
                _fix_invalid=False,
            )
        # Wide configured subtile (64 > default 32) on 256x128 where narrow
        # inference returns None must price at 64, reducing the AB cap.
        smem_128 = next(
            s
            for s in b_fold.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config["block_sizes"] == [256, 128, 64]
        )
        with pytest.raises(helion.exc.InvalidConfig, match="exceeds prologue SMEM cap"):
            b_fold.config_spec.normalize(
                dict(smem_128.config) | {"tcgen05_epi_subtile_n": 64},
                _fix_invalid=False,
            )

        # 2. Rewriting side-K (rms_reordered, G=1): consolidated NamedBarrier +
        # 1 arrive per CTA (count=2), NO xform_empty_mbar (MMA must wait on rewrite).
        b_reord = cpu_bind(
            _rms_reordered_out_arg,
            (
                torch.empty(4096, 4096, dtype=bf),
                torch.empty(4096, dtype=bf),
                torch.empty(4096, 4096, dtype=bf).T,
                torch.empty(4096, dtype=f32),
            ),
        )
        smem_reord = next(
            s
            for s in b_reord.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config["block_sizes"] == [256, 256, 64]
        )
        src_reord = b_reord.to_code(smem_reord)
        assert (
            "mbarrier_init(tcgen05_prologue_ready_mbar + _p_ms, cutlass.Int32(2))"
            in src_reord
        )
        assert "cute.arch.barrier(barrier_id=8, number_of_threads=128)" in src_reord

        # 3. Residual multi-aux LayerNorm (16384x768x768): (128, 32) multi-aux
        # subtile unlocks ab=4, c=2 + l2_groupings=[16] on TMEM-A; ab=4, c=4 refused.
        b_rln = cpu_bind(
            _res_ln_reordered,
            (
                torch.empty(16384, 768, dtype=bf),
                torch.empty(16384, 768, dtype=bf),
                torch.empty(768, dtype=bf),
                torch.empty(768, 768, dtype=bf).T,
                torch.empty(768, dtype=f32),
                torch.empty(768, dtype=f32),
            ),
        )
        tmem_rln = [
            s
            for s in b_rln.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        ]
        assert tmem_rln and tmem_rln[0].config["tcgen05_ab_stages"] == 4
        assert tmem_rln[0].config["tcgen05_c_stages"] == 2
        assert any(s.config.get("l2_groupings") == [16] for s in tmem_rln)
        for bad_c in (3, 4):
            cfg_r_bad = dict(tmem_rln[0].config) | {"tcgen05_c_stages": bad_c}
            with pytest.raises(
                helion.exc.InvalidConfig, match="exceeds prologue SMEM cap"
            ):
                b_rln.config_spec.normalize(dict(cfg_r_bad), _fix_invalid=False)
            cfg_r_fix = dict(cfg_r_bad)
            b_rln.config_spec.normalize(cfg_r_fix, _fix_invalid=True)
            assert cfg_r_fix["tcgen05_ab_stages"] == 4
            assert cfg_r_fix["tcgen05_c_stages"] == 2

            # 4. Tall-M LayerNorm fold (16384x6144x4096): SMEM seeds set
            # pre_acc_wait, include tall-M l2_groupings=[16] and bk=128 ab=3,
            # and TMEM-A CLC seeds include l2_groupings=[4].
            b_ln41 = cpu_bind(
                _layernorm_fold_mm,
                (
                    torch.empty(16384, 4096, dtype=bf),
                    torch.empty(6144, 4096, dtype=bf).T,
                    torch.empty(6144, dtype=f32),
                ),
            )
            smem_256 = [
                s
                for s in b_ln41.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "smem"
                and s.config["block_sizes"][:2] == [256, 256]
            ]
            assert smem_256
            assert all(
                s.config.get("tcgen05_aux_load_placement") == "pre_acc_wait"
                for s in smem_256
            )
            assert any(s.config.get("l2_groupings") == [16] for s in smem_256)
            assert any(
                s.config["block_sizes"] == [256, 256, 128]
                and s.config["tcgen05_ab_stages"] == 2
                for s in smem_256
            )
            tmem_clc = [
                s
                for s in b_ln41.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
            ]
            assert any(s.config.get("l2_groupings") == [4] for s in tmem_clc)
            # Plain 16384x4096x4096 RMSNorm fold gets bk=128 ab=3 + l2g=[16],
            # and tall-M reordered keeps l2g=[2] and adds l2g=[16] for xw=8 too.
            b_rms44 = cpu_bind(
                _rms_fold_mm,
                (
                    torch.empty(16384, 4096, dtype=bf),
                    torch.empty(4096, 4096, dtype=bf).T,
                ),
            )
            assert any(
                s.config.get("tcgen05_a_source") == "smem"
                and s.config["block_sizes"] == [256, 256, 128]
                and s.config["tcgen05_ab_stages"] == 3
                and s.config.get("l2_groupings") == [16]
                for s in b_rms44.config_spec.compiler_seed_configs
            )
            b_rms43 = cpu_bind(
                _rms_reordered_mm,
                (
                    torch.empty(16384, 4096, dtype=bf),
                    torch.empty(4096, dtype=bf),
                    torch.empty(4096, 4096, dtype=bf).T,
                ),
            )
            xw8_l2 = {
                tuple(s.config.get("l2_groupings", ()))
                for s in b_rms43.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "smem"
                and s.config["block_sizes"][:2] == [256, 256]
                and s.config.get("tcgen05_prologue_xform_warps") == 8
            }
            assert (2,) in xw8_l2 and (16,) in xw8_l2


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_side_k_deep_ab_and_coupled_readonly_sm100_parity() -> None:
    """SM100 parity for ab=6 coupled read-only fold (barrier-8 ready + spin-wait), bk=128 ab=3 1-thr/row
    SW128-XOR vector accumulators, reordered SMEM (G=1 consolidated ready_mbar
    and G=2 8-warp), and ab=4 c=2 TMEM-A residual LayerNorm."""
    torch.manual_seed(7)
    bf = torch.bfloat16
    f32 = torch.float32
    # 1. Read-only fold at ab=6 (both multi-wrap K=512 > 6*64 and short K=128 < 6*64)
    #    plus bk=128 ab=3 (n_k_blks=2) 1-thread/row SW128-XOR parity.
    for k_dim in (512, 128):
        x = torch.randn(512, k_dim, device=DEVICE, dtype=bf) * 0.25
        wt = torch.randn(512, k_dim, device=DEVICE, dtype=bf).T * 0.25
        bound = _rms_fold_mm._bind_isolated((x, wt))
        smem_cfg = next(
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config["block_sizes"] == [256, 256, 64]
        )
        assert smem_cfg.config["tcgen05_ab_stages"] == 6
        got = bound.compile_config(smem_cfg)(x, wt)
        xf = x.float()
        rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + _EPS)
        ref = ((xf @ wt.float()) * rstd).to(bf)
        torch.testing.assert_close(got, ref, atol=3e-2, rtol=2e-2)
        if k_dim == 512:
            cfg_128 = dict(smem_cfg.config)
            cfg_128["block_sizes"] = [256, 256, 128]
            cfg_128["tcgen05_ab_stages"] = 3
            bound.config_spec.normalize(cfg_128)
            got_128 = bound.compile_config(helion.Config(**cfg_128))(x, wt)
            torch.testing.assert_close(got_128, ref, atol=3e-2, rtol=2e-2)

    # 2. Rewriting reordered SMEM (G=1 consolidated count=2 ready_mbar and G=2 8-warp).
    x_r = torch.randn(512, 512, device=DEVICE, dtype=bf) * 0.25
    g_r = torch.randn(512, device=DEVICE, dtype=bf) * 0.5
    wt_r = torch.randn(512, 512, device=DEVICE, dtype=bf).T * 0.25
    rstd_out = torch.empty(512, device=DEVICE, dtype=f32)
    b_r = _rms_reordered_out_arg._bind_isolated((x_r, g_r, wt_r, rstd_out))
    xf_r = x_r.float()
    ref_rstd = torch.rsqrt((xf_r * xf_r).mean(dim=-1) + _EPS)
    ref_r = (
        ((xf_r * g_r.float()).to(bf).float() @ wt_r.float()) * ref_rstd[:, None]
    ).to(bf)
    for xw in (4, 8):
        cfg_r = next(
            s
            for s in b_r.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "smem"
            and s.config["block_sizes"] == [256, 256, 64]
            and s.config.get("tcgen05_prologue_xform_warps") == xw
        )
        rstd_out.zero_()
        got_r = b_r.compile_config(cfg_r)(x_r, g_r, wt_r, rstd_out)
        torch.testing.assert_close(got_r, ref_r, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(rstd_out, ref_rstd, atol=2e-3, rtol=2e-3)

    # 3. Residual LayerNorm TMEM-A at ab=4, c=2.
    r_ln = torch.randn(512, 512, device=DEVICE, dtype=bf) * 0.2
    y_ln = torch.randn(512, 512, device=DEVICE, dtype=bf) * 0.2
    g_ln = torch.randn(512, device=DEVICE, dtype=bf) * 0.5
    wt_ln = torch.randn(512, 512, device=DEVICE, dtype=bf).T * 0.2
    gw_ln = torch.randn(512, device=DEVICE, dtype=f32) * 0.1
    bw_ln = torch.randn(512, device=DEVICE, dtype=f32) * 0.1
    b_ln = _res_ln_reordered._bind_isolated((r_ln, y_ln, g_ln, wt_ln, gw_ln, bw_ln))
    tmem_ln = next(
        s
        for s in b_ln.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    assert tmem_ln.config["tcgen05_ab_stages"] == 4
    got_ln = b_ln.compile_config(tmem_ln)(r_ln, y_ln, g_ln, wt_ln, gw_ln, bw_ln)
    h = r_ln.float() + y_ln.float()
    mean = h.mean(dim=-1, keepdim=True)
    rstd_ln = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) - mean * mean + _EPS)
    ref_ln = (
        rstd_ln * (((h * g_ln.float()).to(bf).float() @ wt_ln.float()) - mean * gw_ln)
        + bw_ln
    ).to(bf)
    torch.testing.assert_close(got_ln, ref_ln, atol=4e-2, rtol=2e-2)
