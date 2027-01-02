from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.tcgen05_config.seeds import _prologue_seed_configs
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_operand_prologue_kernels import k_b_gelu_mn
from helion._testing.cute_operand_prologue_kernels import k_b_gelu_nk_inplace
from helion._testing.cute_operand_prologue_kernels import k_batched_kvec_a
from helion._testing.cute_operand_prologue_kernels import k_chan_kn_b
from helion._testing.cute_operand_prologue_kernels import k_chan_nk_b
from helion._testing.cute_operand_prologue_kernels import k_dropout_bwd_a
from helion._testing.cute_operand_prologue_kernels import k_dual_scaled_2d_ab
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_a
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_b
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_scale_side_a
from helion._testing.cute_operand_prologue_kernels import k_gelu_a
from helion._testing.cute_operand_prologue_kernels import k_gelu_bf16_mul_a
from helion._testing.cute_operand_prologue_kernels import k_grp_kn_b
from helion._testing.cute_operand_prologue_kernels import k_grp_nk_b
from helion._testing.cute_operand_prologue_kernels import k_i4_custom_b
from helion._testing.cute_operand_prologue_kernels import k_i4sym_b
from helion._testing.cute_operand_prologue_kernels import k_i4zp_b
from helion._testing.cute_operand_prologue_kernels import k_int8_a
from helion._testing.cute_operand_prologue_kernels import k_mn_mask_zero_false
from helion._testing.cute_operand_prologue_kernels import k_mn_mask_zero_true
from helion._testing.cute_operand_prologue_kernels import k_mn_mul_sw128
from helion._testing.cute_operand_prologue_kernels import k_paired_k_rope_qk
from helion._testing.cute_operand_prologue_kernels import k_rmsnorm_a
from helion._testing.cute_operand_prologue_kernels import k_scale_dq_view_b
from helion._testing.cute_operand_prologue_kernels import k_scale_q_i8_rank4_a
from helion._testing.cute_operand_prologue_kernels import k_scale_q_only_rank4_a
from helion._testing.cute_operand_prologue_kernels import k_scale_qk_dual_ab
from helion._testing.cute_operand_prologue_kernels import k_softmax_pv_a
from helion._testing.cute_operand_prologue_kernels import k_swiglu_a
from helion._testing.cute_operand_prologue_kernels import k_weight_cast_kn
from helion._testing.cute_operand_prologue_kernels import k_weight_cast_nk
import helion.language as hl


def _is_sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _quotients(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device)
    for m, k in hl.tile(x.shape):
        out[m, k] = x[m, k].to(torch.float32) / d[m][:, None]
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _quotients_times(
    x: torch.Tensor, d: torch.Tensor, z: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """(x / d + z) @ w, a value of d and one of z per row. Without an infinity, the
    product with the identity has each element of the operand on its own."""
    m, n = x.size(0), w.size(1)
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(x.size(1)):
            q = x[tm, tk] / d[tm][:, None] + z[tm][:, None]
            q = q.clamp(-1e30, 1e30)
            acc = torch.addmm(acc, q.to(w.dtype), w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@unittest.skipUnless(_is_sm100(), "SM100 Blackwell tcgen05 GPU required")
class TestCuteTcgen05OperandPrologueGPU(TestCase):
    @onlyBackends(["cute"])
    def test_rows_divided_by_any_value_sm100(self) -> None:
        # The loop over K multiplies by the reciprocal of a row where that has the
        # bits of the division: for 0 and from 2**-126 to 2**126. One FMA for q + z
        # would round some elements another way.
        low, high = torch.tensor([2.0**-126, 2.0**126], device=DEVICE)
        zero = torch.zeros((), device=DEVICE)
        values = [0.0, -0.0, 1e-45, -1e-39, -3e38, math.inf, math.nan]
        special = torch.stack(
            [low, high, low.nextafter(zero), high.nextafter(1 / zero)]
            + [torch.tensor(value, device=DEVICE) for value in values]
        )
        g = torch.Generator(DEVICE).manual_seed(0)
        x = torch.randn(2048, 512, device=DEVICE, generator=g)
        d, z = torch.randn(2, 2048, device=DEVICE, generator=g)
        rows = torch.arange(0, 2048, 9, device=DEVICE)
        d[rows] = special[rows % special.numel()]
        z[rows] = 0
        # Quotients that a float32 holds, but for a divisor of 0.
        x[rows] *= torch.where(d[rows].abs() > 1, 2.0**100, 2.0**-100)[:, None]
        x, eye = x.bfloat16(), torch.eye(512, device=DEVICE, dtype=torch.bfloat16)
        bound = _quotients_times.bind((x, d, z, eye))
        code = bound.to_code(bound.config_spec.default_config())
        self.assertIn("if _ap_unscaled:", code)
        torch.testing.assert_close(
            bound(x, d, z, eye),
            (_quotients(x, d) + z[:, None]).clamp(-1e30, 1e30).bfloat16() @ eye,
            rtol=0,
            atol=0,
            equal_nan=True,
        )

    @onlyBackends(["cute"])
    def test_side_a_prologues_sm100(self) -> None:
        torch.manual_seed(0)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.5
        u = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.5
        w = torch.randn(k, n, dtype=torch.bfloat16, device=DEVICE) * 0.5
        g32 = torch.randn(m, k, dtype=torch.float32, device=DEVICE) * 0.5
        keep = torch.rand(m, k, device=DEVICE) > 0.3
        rstd = torch.rand(m, dtype=torch.float32, device=DEVICE) * 0.5 + 0.5
        gamma = torch.randn(k, dtype=torch.bfloat16, device=DEVICE) * 0.5

        b_dim, sm, sn, sk = 2, 256, 256, 256
        s_b = torch.randn(b_dim, sm, sk, dtype=torch.bfloat16, device=DEVICE)
        amax = s_b.float().amax(dim=-1, keepdim=True)
        e_ref = torch.exp(s_b.float() - amax)
        ssum = e_ref.sum(dim=-1, keepdim=True)
        fm = torch.rand(b_dim, sm, 1, device=DEVICE) > 0.1
        v_b = torch.randn(b_dim, sk, sn, dtype=torch.bfloat16, device=DEVICE) * 0.5

        cases = (
            ("gelu", k_gelu_a, (x, w), F.gelu(x.float()).to(torch.bfloat16) @ w),
            (
                "swiglu",
                k_swiglu_a,
                (x, u, w),
                (F.silu(x.float()) * u.float()).to(torch.bfloat16) @ w,
            ),
            (
                "rmsnorm",
                k_rmsnorm_a,
                (x, rstd, gamma, w),
                (x.float() * rstd[:, None] * gamma.float()[None, :]).to(torch.bfloat16)
                @ w,
            ),
            (
                "dropout_bwd",
                k_dropout_bwd_a,
                (g32, keep, w),
                torch.where(keep, g32 * 1.25, 0.0).to(torch.bfloat16) @ w,
            ),
            (
                "softmax_pv",
                k_softmax_pv_a,
                (s_b, amax, ssum, fm, v_b),
                torch.bmm(
                    torch.where(
                        fm,
                        (e_ref / ssum).to(torch.bfloat16),
                        torch.zeros(1, dtype=torch.bfloat16, device=DEVICE),
                    ),
                    v_b,
                ),
            ),
        )
        for label, kfn, args, ref in cases:
            with self.subTest(case=label):
                bk = kfn.bind(args)
                spec = bk.config_spec.tcgen05
                self.assertTrue(spec.prologue_active)
                seeds = _prologue_seed_configs(spec)
                picks = (
                    [
                        seeds[0],
                        seeds[1],
                        next(s for s in seeds if s.get("tcgen05_cluster_m") == 1),
                    ]
                    if label == "gelu"
                    else [seeds[0]]
                )
                for cfg in picks:
                    out = bk.compile_config(cfg)(*args)
                    torch.testing.assert_close(
                        out.float(), ref.float(), rtol=1.5e-2, atol=5e-2
                    )

    @onlyBackends(["cute"])
    def test_one_cta_prologue_output_edges_sm100(self) -> None:
        torch.manual_seed(0)
        for m, n in ((137, 512), (128, 544), (137, 544)):
            x = torch.randn(m, 512, dtype=torch.bfloat16, device=DEVICE) * 0.5
            w = torch.randn(n, 512, dtype=torch.bfloat16, device=DEVICE) * 0.5
            for fn, rhs, ref in (
                (k_gelu_a, w.T, F.gelu(x.float()).to(x.dtype) @ w.T),
                (k_b_gelu_nk_inplace, w, x @ F.gelu(w.float()).to(w.dtype).T),
            ):
                with self.subTest(m=m, n=n, fn=fn):
                    bound = fn.bind((x, rhs))
                    run = bound.compile_config(bound.config_spec.default_config())
                    torch.testing.assert_close(run(x, rhs), ref, rtol=1.5e-2, atol=5e-2)

    @onlyBackends(["cute"])
    def test_vector_along_the_other_tile_axis_sm100(self) -> None:
        # The tiles are square, so r[i][None, :] scales column p of the tile
        # by r[i.begin + p]. The value of row i for all columns is r[i][:, None].
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def scaled(
            x: torch.Tensor, w: torch.Tensor, r: torch.Tensor, side: hl.constexpr
        ) -> torch.Tensor:
            m, k = x.size()
            out = torch.empty((m, w.size(1)), device=x.device, dtype=torch.float32)
            for i, j in hl.tile([m, w.size(1)], block_size=[128, 128]):
                acc = hl.zeros([i, j], dtype=torch.float32)
                for t in hl.tile(k, block_size=128):
                    a = x[i, t]
                    b = w[t, j]
                    if side == "a":
                        a = (a.float() * r[i][None, :]).to(x.dtype)
                    else:
                        b = (b.float() * r[j][:, None]).to(x.dtype)
                    acc = torch.addmm(acc, a, b)
                out[i, j] = acc
            return out

        torch.manual_seed(0)
        x = torch.randint(-3, 4, (128, 128), device=DEVICE).bfloat16()
        w = torch.randint(-3, 4, (128, 128), device=DEVICE).bfloat16()
        r = torch.randint(1, 5, (128,), device=DEVICE).float()
        for side in ("a", "b"):
            with self.subTest(side=side):
                a = x.float() * r[None, :] if side == "a" else x.float()
                b = w.float() * r[:, None] if side == "b" else w.float()
                torch.testing.assert_close(scaled(x, w, r, side), a @ b)

    @onlyBackends(["cute"])
    def test_side_b_int8_fp8_pointwise_sm100(self) -> None:
        torch.manual_seed(1)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.5
        w_bf = torch.randn(k, n, dtype=torch.bfloat16, device=DEVICE) * 0.5
        wi8_nk = torch.randint(-120, 120, (n, k), dtype=torch.int8, device=DEVICE)
        wi8_kn = torch.randint(-120, 120, (k, n), dtype=torch.int8, device=DEVICE)
        wf8_nk = (torch.randn(n, k, device=DEVICE) * 2.0).to(torch.float8_e4m3fn)
        s1d = torch.rand(n, dtype=torch.bfloat16, device=DEVICE) * 0.02 + 0.005
        s_nk = torch.rand(n, 2, dtype=torch.bfloat16, device=DEVICE) * 0.02 + 0.005
        s_kn = torch.rand(2, n, dtype=torch.bfloat16, device=DEVICE) * 0.02 + 0.005

        cases = (
            (
                "chan_nk_int8",
                k_chan_nk_b,
                (x, wi8_nk, s1d),
                x @ (wi8_nk.float() * s1d.float()[:, None]).to(torch.bfloat16).t(),
            ),
            (
                "chan_nk_fp8",
                k_chan_nk_b,
                (x, wf8_nk, s1d),
                x @ (wf8_nk.float() * s1d.float()[:, None]).to(torch.bfloat16).t(),
            ),
            (
                "grp_nk_int8",
                k_grp_nk_b,
                (x, wi8_nk, s_nk),
                x
                @ (wi8_nk.float() * s_nk.float().repeat_interleave(128, dim=1))
                .to(torch.bfloat16)
                .t(),
            ),
            (
                "grp_kn_int8_mn",
                k_grp_kn_b,
                (x, wi8_kn, s_kn),
                x
                @ (wi8_kn.float() * s_kn.float().repeat_interleave(128, dim=0)).to(
                    torch.bfloat16
                ),
            ),
            (
                "b_gelu_mn",
                k_b_gelu_mn,
                (x, w_bf),
                x @ F.gelu(w_bf.float()).to(torch.bfloat16),
            ),
        )
        for label, kfn, args, ref in cases:
            with self.subTest(case=label):
                bk = kfn.bind(args)
                spec = bk.config_spec.tcgen05
                self.assertTrue(spec.prologue_active)
                seeds = _prologue_seed_configs(spec)
                out = bk.compile_config(seeds[0])(*args)
                torch.testing.assert_close(
                    out.float(), ref.float(), rtol=1.5e-2, atol=5e-2
                )

    @onlyBackends(["cute"])
    def test_side_b_packed_int4_sm100(self) -> None:
        torch.manual_seed(2)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.5
        s_kn = torch.rand(2, n, dtype=torch.bfloat16, device=DEVICE) * 0.02 + 0.005
        wq_t = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE).t()
        z_t = torch.randint(4, 12, (2, n), dtype=torch.uint8, device=DEVICE)

        lo_nb = wq_t & 0xF
        hi_nb = wq_t >> 4
        sc_rep = s_kn.float().repeat_interleave(64, dim=0)
        zp_rep = z_t.float().repeat_interleave(64, dim=0)

        ref_i4sym = x @ torch.stack(
            [
                ((lo_nb.int() - 8).float() * sc_rep).to(torch.bfloat16),
                ((hi_nb.int() - 8).float() * sc_rep).to(torch.bfloat16),
            ],
            dim=1,
        ).reshape(k, n)
        ref_i4zp = x @ torch.stack(
            [
                ((lo_nb.float() - zp_rep) * sc_rep).to(torch.bfloat16),
                ((hi_nb.float() - zp_rep) * sc_rep).to(torch.bfloat16),
            ],
            dim=1,
        ).reshape(k, n)
        ref_i4cust = x @ torch.stack(
            [
                torch.clamp((lo_nb.float() - 7.5) * sc_rep, -4.0, 4.0).to(
                    torch.bfloat16
                ),
                torch.clamp((hi_nb.float() - 7.5) * sc_rep, -4.0, 4.0).to(
                    torch.bfloat16
                ),
            ],
            dim=1,
        ).reshape(k, n)

        cases = (
            ("i4sym", k_i4sym_b, (x, wq_t, s_kn), ref_i4sym),
            ("i4zp", k_i4zp_b, (x, wq_t, s_kn, z_t), ref_i4zp),
            ("i4_custom", k_i4_custom_b, (x, wq_t, s_kn), ref_i4cust),
        )
        for label, kfn, args, ref in cases:
            with self.subTest(case=label):
                bk = kfn.bind(args)
                spec = bk.config_spec.tcgen05
                self.assertTrue(spec.prologue_active)
                seeds = _prologue_seed_configs(spec)
                picks = (
                    [
                        seeds[0],
                        seeds[1],
                        next(s for s in seeds if s.get("tcgen05_cluster_m") == 1),
                    ]
                    if label == "i4sym"
                    else [seeds[0]]
                )
                for cfg in picks:
                    out = bk.compile_config(cfg)(*args)
                    torch.testing.assert_close(
                        out.float(), ref.float(), rtol=1.5e-2, atol=5e-2
                    )

    @onlyBackends(["cute"])
    def test_edge_and_regression_prologues_sm100(self) -> None:
        torch.manual_seed(3)
        m, n, k = 512, 512, 256
        x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) * 0.5
        w = torch.randn(k, n, dtype=torch.bfloat16, device=DEVICE) * 0.5
        w_nk = w.t().contiguous()

        # 1. Side-A int8 dequant with odd ab_stages=3 and 8 transform warps.
        xi8 = torch.randint(-120, 120, (m, k), dtype=torch.int8, device=DEVICE)
        sc = torch.rand(m, dtype=torch.bfloat16, device=DEVICE) * 0.02 + 0.005
        ref_a_i8 = (xi8.float() * sc.float()[:, None]).to(torch.bfloat16) @ w
        bk_a_i8 = k_int8_a.bind((xi8, sc, w))
        seeds_i8 = _prologue_seed_configs(bk_a_i8.config_spec.tcgen05)
        cfg_odd = dict(seeds_i8[1].config)
        cfg_odd["tcgen05_ab_stages"] = 3
        cfg_odd["tcgen05_prologue_xform_warps"] = 8
        bk_a_i8.config_spec.normalize(cfg_odd)
        out_a_i8 = bk_a_i8.compile_config(helion.Config.from_dict(cfg_odd))(xi8, sc, w)
        torch.testing.assert_close(
            out_a_i8.float(), ref_a_i8.float(), rtol=1.5e-2, atol=5e-2
        )

        # 2. Explicit bf16 intermediate rounding on F.gelu(h) * u (h=1.0, u=1.5).
        h_const = torch.ones(m, k, dtype=torch.bfloat16, device=DEVICE)
        u_const = torch.full((m, k), 1.5, dtype=torch.bfloat16, device=DEVICE)
        w_id = torch.zeros(k, n, dtype=torch.bfloat16, device=DEVICE)
        w_id[0, 0] = 1.0
        ref_rnd = (F.gelu(h_const).float() * u_const.float()).to(torch.bfloat16) @ w_id
        bk_rnd = k_gelu_bf16_mul_a.bind((h_const, u_const, w_id))
        out_rnd = bk_rnd.compile_config(
            _prologue_seed_configs(bk_rnd.config_spec.tcgen05)[0]
        )(h_const, u_const, w_id)
        torch.testing.assert_close(
            out_rnd.float(), ref_rnd.float(), rtol=0.0, atol=1e-4
        )

        # 3. Batched GEMM with shared unbatched K-vec and [B, 1, K] K-vec.
        b_dim, sm, sn, sk = 2, 256, 256, 256
        xb = torch.randn(b_dim, sm, sk, dtype=torch.bfloat16, device=DEVICE) * 0.5
        g_shared = torch.randn(sk, dtype=torch.bfloat16, device=DEVICE) * 0.5
        g_b1k = torch.randn(b_dim, 1, sk, dtype=torch.bfloat16, device=DEVICE) * 0.5
        vb = torch.randn(b_dim, sk, sn, dtype=torch.bfloat16, device=DEVICE) * 0.5
        ref_bk = torch.bmm(
            (xb.float() * g_shared.float()[None, None, :] * g_b1k.float()).to(
                torch.bfloat16
            ),
            vb,
        )
        bk_bk = k_batched_kvec_a.bind((xb, g_shared, g_b1k, vb))
        out_bk = bk_bk.compile_config(
            _prologue_seed_configs(bk_bk.config_spec.tcgen05)[0]
        )(xb, g_shared, g_b1k, vb)
        torch.testing.assert_close(
            out_bk.float(), ref_bk.float(), rtol=1.5e-2, atol=5e-2
        )

        # 4. Side-B inplace + 2x2 cluster_n=2 seed.
        ref_b_inp = x @ F.gelu(w_nk.float()).to(torch.bfloat16).t()
        bk_b_inp = k_b_gelu_nk_inplace.bind((x, w_nk))
        s2x2 = next(
            s
            for s in _prologue_seed_configs(bk_b_inp.config_spec.tcgen05)
            if s.get("tcgen05_cluster_n") == 2
        )
        out_b_inp = bk_b_inp.compile_config(s2x2)(x, w_nk)
        torch.testing.assert_close(
            out_b_inp.float(), ref_b_inp.float(), rtol=1.5e-2, atol=5e-2
        )

    @onlyBackends(["cute"])
    def test_row_gather_prologue_sm100_gpu(self) -> None:
        torch.manual_seed(0)
        bf = torch.bfloat16
        # 1. True multi-wave persistent gather (4096x1024 at 128x128 = 256 tiles >
        #    148 B200 SMs) with odd ab_stages=5, exercising xform_issue/cons_state
        #    carryover, _ag_pending drain, and per-tile row-address preloads.
        x_mw = torch.randn(4096, 256, dtype=bf, device=DEVICE) * 0.25
        idx_mw = torch.randint(0, 4096, (4096,), dtype=torch.int32, device=DEVICE)
        w_mw = torch.randn(256, 1024, dtype=bf, device=DEVICE) * 0.25
        ref_mw = x_mw[idx_mw].float() @ w_mw.float()
        bk_mw = k_gather_rows_a.bind((x_mw, idx_mw, w_mw))
        cfg_mw = dict(_prologue_seed_configs(bk_mw.config_spec.tcgen05)[0].config)
        cfg_mw["block_sizes"] = [128, 128, 64]
        cfg_mw["tcgen05_cluster_m"] = 1
        cfg_mw["tcgen05_cluster_n"] = 1
        cfg_mw["tcgen05_ab_stages"] = 5
        bk_mw.config_spec.normalize(cfg_mw)
        cfg_mw_obj = helion.Config.from_dict(cfg_mw)
        self.assertIn("_cute_ring_cp_async_16_zfill", bk_mw.to_code(cfg_mw_obj))
        out_mw = bk_mw.compile_config(cfg_mw_obj)(x_mw, idx_mw, w_mw)
        torch.testing.assert_close(out_mw.float(), ref_mw, rtol=1.5e-2, atol=5e-2)

        # 2. 2x2 cluster_n=2 bare gather with odd ab_stages=5.
        x = torch.randn(1024, 512, dtype=bf, device=DEVICE) * 0.5
        idx = torch.randint(0, 1024, (512,), dtype=torch.int32, device=DEVICE)
        w = torch.randn(512, 512, dtype=bf, device=DEVICE) * 0.5
        ref_bare = x[idx].float() @ w.float()
        bk_bare = k_gather_rows_a.bind((x, idx, w))
        cfg_2x2 = dict(_prologue_seed_configs(bk_bare.config_spec.tcgen05)[0].config)
        cfg_2x2["block_sizes"] = [256, 256, 64]
        cfg_2x2["tcgen05_cluster_m"] = 2
        cfg_2x2["tcgen05_cluster_n"] = 2
        cfg_2x2["tcgen05_ab_stages"] = 5
        bk_bare.config_spec.normalize(cfg_2x2)
        cfg_2x2_obj = helion.Config.from_dict(cfg_2x2)
        self.assertIn("_cute_ring_cp_async_16_zfill", bk_bare.to_code(cfg_2x2_obj))
        out_bare = bk_bare.compile_config(cfg_2x2_obj)(x, idx, w)
        torch.testing.assert_close(out_bare.float(), ref_bare, rtol=1.5e-2, atol=5e-2)

        # 3. Strided int32 with negative/OOB zero-fill + FP16 M=300 non-256 tail.
        xf = torch.randn(600, 256, dtype=torch.float16, device=DEVICE) * 0.5
        idx_buf = torch.randint(-16, 616, (600,), dtype=torch.int32, device=DEVICE)
        idx_strided = idx_buf[::2]  # length 300, stride 2
        wf = torch.randn(256, 256, dtype=torch.float16, device=DEVICE) * 0.5
        valid = (idx_strided >= 0) & (idx_strided < 600)
        gathered_ref = torch.where(
            valid[:, None], xf[idx_strided.clamp(0, 599)], torch.zeros_like(xf[:300])
        )
        ref_tail = gathered_ref.float() @ wf.float()
        bk_tail = k_gather_rows_a.bind((xf, idx_strided, wf))
        s_tail = _prologue_seed_configs(bk_tail.config_spec.tcgen05)[0]
        self.assertIn("_cute_ring_cp_async_16_zfill", bk_tail.to_code(s_tail))
        out_tail = bk_tail.compile_config(s_tail)(xf, idx_strided, wf)
        torch.testing.assert_close(out_tail.float(), ref_tail, rtol=1.5e-2, atol=5e-2)

        # 4. Composed row-gather + row-scale + side-2D TMA.
        r = torch.randn(512, dtype=bf, device=DEVICE) * 0.5
        s = torch.randn(512, 512, dtype=bf, device=DEVICE) * 0.5
        ref_comp = ((x[idx].float() + s.float()) * r.float()[:, None]).to(
            bf
        ).float() @ w.float()
        bk_comp = k_gather_rows_scale_side_a.bind((x, idx, r, s, w))
        s_comp = _prologue_seed_configs(bk_comp.config_spec.tcgen05)[0]
        self.assertIn("_cute_ring_cp_async_16_zfill", bk_comp.to_code(s_comp))
        out_comp = bk_comp.compile_config(s_comp)(x, idx, r, s, w)
        torch.testing.assert_close(out_comp.float(), ref_comp, rtol=1.5e-2, atol=5e-2)

        # 5. B-side multi-wave row gather (1024x4096 at 128x128 = 256 tiles >
        #    148 B200 SMs) skips B prefetch while preserving A prefetch.
        a_bside = torch.randn(1024, 256, dtype=bf, device=DEVICE) * 0.25
        ref_bside = a_bside.float() @ x_mw[idx_mw].float().t()
        bk_bside = k_gather_rows_b.bind((a_bside, x_mw, idx_mw))
        cfg_bside = dict(_prologue_seed_configs(bk_bside.config_spec.tcgen05)[0].config)
        cfg_bside["block_sizes"] = [128, 128, 64]
        cfg_bside["tcgen05_cluster_m"] = 1
        cfg_bside["tcgen05_cluster_n"] = 1
        cfg_bside["tcgen05_ab_stages"] = 5
        bk_bside.config_spec.normalize(cfg_bside)
        cfg_bside_obj = helion.Config.from_dict(cfg_bside)
        c_bside = bk_bside.to_code(cfg_bside_obj)
        self.assertIn("_cute_ring_cp_async_16_zfill", c_bside)
        self.assertNotIn("cute.prefetch(tma_atom_b", c_bside)
        out_bside = bk_bside.compile_config(cfg_bside_obj)(a_bside, x_mw, idx_mw)
        torch.testing.assert_close(out_bside.float(), ref_bside, rtol=1.5e-2, atol=5e-2)

    @onlyBackends(["cute"])
    def test_dual_ab_prologue_sm100_gpu(self) -> None:
        torch.manual_seed(0)
        bf = torch.bfloat16
        # 1. Multi-wave 4-D batched scale_qk_bmm (8*8=64 batches * 4 tiles = 256
        #    two-CTA tiles > 74 pairs, 512 one-CTA tiles > 148 SMs).
        q = torch.randn(8, 512, 8, 128, dtype=bf, device=DEVICE) * 0.25
        k = torch.randn(8, 512, 8, 128, dtype=bf, device=DEVICE) * 0.25
        scale = 1.0 / (128.0**0.5)
        ref_qk = (
            torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()).reshape(64, 512, 512)
            * scale
        )
        bk_qk = k_scale_qk_dual_ab.bind((q, k))
        seeds_qk = _prologue_seed_configs(bk_qk.config_spec.tcgen05)
        s_2cta = next(s for s in seeds_qk if s.get("tcgen05_cluster_m") == 2)
        s_1cta = next(s for s in seeds_qk if s.get("tcgen05_cluster_m") == 1)
        for cfg in (s_2cta, s_1cta):
            code = bk_qk.to_code(cfg)
            self.assertIn("tcgen05_prologue_ready_mbar", code)
            self.assertIn("_ap_sdst_flat", code)
            self.assertIn("_bp_sdst_flat", code)
            out_qk = bk_qk.compile_config(cfg)(q, k)
            torch.testing.assert_close(out_qk.float(), ref_qk, rtol=2e-2, atol=5e-2)

        # 2. Single-side rank-4 batched prologues verify batch-axis reversal on
        #    both inplace (bf16) and compact_tma (int8) paths.
        bk_q1 = k_scale_q_only_rank4_a.bind((q, k))
        s_q1 = _prologue_seed_configs(bk_q1.config_spec.tcgen05)[0]
        self.assertIn("tcgen05_prologue_ready_mbar", bk_q1.to_code(s_q1))
        out_q1 = bk_q1.compile_config(s_q1)(q, k)
        torch.testing.assert_close(out_q1.float(), ref_qk, rtol=2e-2, atol=5e-2)

        q_i8 = torch.randint(-8, 8, (8, 512, 8, 128), dtype=torch.int8, device=DEVICE)
        ref_qi8 = (
            torch.einsum("bqhd,bkhd->bhqk", q_i8.float(), k.float()).reshape(
                64, 512, 512
            )
            * scale
        )
        bk_qi8 = k_scale_q_i8_rank4_a.bind((q_i8, k))
        self.assertEqual(bk_qi8.config_spec.tcgen05.prologue_raw_mode, "compact_tma")
        s_qi8 = _prologue_seed_configs(bk_qi8.config_spec.tcgen05)[0]
        self.assertIn("tcgen05_prologue_ready_mbar", bk_qi8.to_code(s_qi8))
        out_qi8 = bk_qi8.compile_config(s_qi8)(q_i8, k)
        torch.testing.assert_close(out_qi8.float(), ref_qi8, rtol=2e-2, atol=1e-1)

        # 3. 2-D dual-scaled GEMM with M-vec on A and N-vec on B.
        a = torch.randn(512, 512, dtype=bf, device=DEVICE) * 0.5
        b = torch.randn(512, 512, dtype=bf, device=DEVICE) * 0.5
        sa = torch.randn(512, dtype=bf, device=DEVICE) * 0.5
        sb = torch.randn(512, dtype=bf, device=DEVICE) * 0.5
        ref_2d = (a.float() * sa.float()[:, None]).to(bf).float() @ (
            b.float() * sb.float()[:, None]
        ).to(bf).float().t()
        bk_2d = k_dual_scaled_2d_ab.bind((a, b, sa, sb))
        s_2d = _prologue_seed_configs(bk_2d.config_spec.tcgen05)[0]
        self.assertIn("_bp_sdst_flat", bk_2d.to_code(s_2d))
        out_2d = bk_2d.compile_config(s_2d)(a, b, sa, sb)
        torch.testing.assert_close(out_2d.float(), ref_2d, rtol=1.5e-2, atol=5e-2)

    @onlyBackends(["cute"])
    def test_paired_k_slot_and_view_prologues_sm100_gpu(self) -> None:
        bf = torch.bfloat16
        torch.manual_seed(77)

        def _rope_ref(
            q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kT: torch.Tensor
        ) -> torch.Tensor:
            b, sq, h, d = q.shape
            x = q.permute(0, 2, 1, 3)
            x1, x2 = x[..., : d // 2].float(), x[..., d // 2 :].float()
            c, s = cos.float(), sin.float()
            rot = torch.cat(
                [(x1 * c - x2 * s).to(q.dtype), (x2 * c + x1 * s).to(q.dtype)], dim=-1
            ).reshape(b * h, sq, d)
            return torch.bmm(rot, kT)

        # 1. Paired-K D=64 (both 2-CTA and 1-CTA), D=128 (2-CTA), and ragged
        #    1000x1000 fp16 (2-CTA).
        for b, h, sq, skv, d, dt, check_1cta in (
            (4, 8, 512, 512, 64, bf, True),
            (2, 8, 512, 512, 128, bf, False),
            (1, 8, 1000, 1000, 64, torch.float16, False),
        ):
            q = torch.randn(b, sq, h, d, dtype=dt, device=DEVICE) * 0.5
            cos = torch.randn(sq, d // 2, dtype=dt, device=DEVICE) * 0.5
            sin = torch.randn(sq, d // 2, dtype=dt, device=DEVICE) * 0.5
            kT = torch.randn(b * h, d, skv, dtype=dt, device=DEVICE) * 0.5
            ref = _rope_ref(q, cos, sin, kT)
            bk = k_paired_k_rope_qk.bind((q, cos, sin, kT))
            seeds = _prologue_seed_configs(bk.config_spec.tcgen05)
            cfgs = [next(s for s in seeds if s.get("tcgen05_cluster_m") == 2)]
            if check_1cta:
                cfgs.append(next(s for s in seeds if s.get("tcgen05_cluster_m") == 1))
            for cfg in cfgs:
                code = bk.to_code(cfg)
                self.assertIn("cute.nvgpu.tcgen05", code)
                self.assertIn("_pk_rp1", code)
                out = bk.compile_config(cfg)(q, cos, sin, kT)
                torch.testing.assert_close(
                    out.float(), ref.float(), rtol=3e-2, atol=1.5e-1
                )

        # 2. scale_dq with math.sqrt before ds.view(...) lowers on side="B".
        ds = torch.randn(32, 512, 512, dtype=bf, device=DEVICE) * 0.25
        k = torch.randn(4, 512, 8, 64, dtype=bf, device=DEVICE) * 0.5
        c_val = math.sqrt(1.0 / math.sqrt(64))
        k_s = (k.permute(0, 2, 1, 3).float() * c_val).to(bf).reshape(32, 512, 64)
        ref_dq = torch.bmm(ds, k_s)
        bk_dq = k_scale_dq_view_b.bind((ds, k))
        s_dq = _prologue_seed_configs(bk_dq.config_spec.tcgen05)[0]
        self.assertIn("cute.nvgpu.tcgen05", bk_dq.to_code(s_dq))
        out_dq = bk_dq.compile_config(s_dq)(ds, k)
        torch.testing.assert_close(out_dq.float(), ref_dq.float(), rtol=2e-2, atol=1e-1)

    @onlyBackends(["cute"])
    def test_wide_n_coop_n2_w2c2_gelu_gpu(self) -> None:
        """2-CTA N-paired (block_n=512) + cooperative cluster_n=2 A-sharing
        (w2c2_256x512) matches eager GELU GEMM across multiple N clusters and
        persistent multi-tile reuse on Blackwell."""
        torch.manual_seed(0)
        # 5120x2048 -> 20 x 2 = 40 cluster tiles (>37 2x2 clusters on B200),
        # exercising both a second N cluster and persistent multi-tile wrapping.
        h = torch.randn((5120, 128), device=DEVICE, dtype=torch.bfloat16) * 0.5
        wt = torch.randn((128, 2048), device=DEVICE, dtype=torch.bfloat16) * 0.1
        ref = F.gelu(h.float()).to(torch.bfloat16) @ wt
        bk = k_gelu_a.bind((h, wt))
        w2c2_seed = next(
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.config.get("block_sizes") == [256, 512, 64]
            and s.config.get("tcgen05_cluster_m") == 2
            and s.config.get("tcgen05_cluster_n") == 2
        )
        code = bk.to_code(w2c2_seed)
        self.assertIn("tcgen05_prologue_coop_j", code)
        self.assertIn("tcgen05_nsub_sB", code)
        out = bk.compile_config(w2c2_seed)(h, wt)
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)

    @onlyBackends(["cute"])
    def test_batched_swapped_decode_and_ragged_n_one_cta_gpu(self) -> None:
        """Batched skinny-M (M=16, M=1) swap_ab=True inplace prologue and
        batched ragged-N (N=80) 1-CTA side-A prologue match eager on GPU."""

        @helion.kernel(static_shapes=True)
        def _batched_softmax_pv(
            s: torch.Tensor,
            amax: torch.Tensor,
            ssum: torch.Tensor,
            keep_mask: torch.Tensor,
            v: torch.Tensor,
        ) -> torch.Tensor:
            b, m, k = s.size()
            _, _, n = v.size()
            out = torch.empty([b, m, n], dtype=torch.bfloat16, device=s.device)
            for tb, tm, tn in hl.tile([b, m, n], block_size=[1, None, None]):
                mx = amax[tb, tm, :]
                rcp = 1.0 / ssum[tb, tm, :]
                kp = keep_mask[tb, tm, :]
                acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    e = torch.exp(s[tb, tm, tk].to(torch.float32) - mx)
                    p = torch.where(kp, (e * rcp).to(torch.bfloat16), 0.0).to(
                        torch.bfloat16
                    )
                    acc = torch.baddbmm(acc, p, v[tb, tk, tn])
                out[tb, tm, tn] = acc.to(torch.bfloat16)
            return out

        torch.manual_seed(0)
        for b, m, n, k in ((16, 16, 128, 256), (16, 1, 128, 256), (8, 128, 80, 128)):
            s = torch.randn(b, m, k, device=DEVICE, dtype=torch.bfloat16) * 0.25
            am = s.float().amax(dim=-1, keepdim=True)
            ex = torch.exp(s.float() - am)
            ss = ex.sum(dim=-1, keepdim=True)
            kp = torch.ones(b, m, 1, device=DEVICE, dtype=torch.bool)
            v = torch.randn(b, k, n, device=DEVICE, dtype=torch.bfloat16) * 0.25
            ref = torch.bmm((ex / ss).to(torch.bfloat16), v)
            bk = _batched_softmax_pv.bind((s, am, ss, kp, v))
            dc = bk.config_spec.default_config()
            code = bk.to_code(dc)
            self.assertIn("tcgen05_ab_tma", code)
            if n == 80:
                self.assertEqual(dc.config.get("tcgen05_cluster_m"), 1)
                self.assertIn("tcgen05_d_tma", code)
            out = bk.compile_config(dc)(s, am, ss, kp, v)
            torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=5e-2)

    @onlyBackends(["cute"])
    def test_prologue_side_store_cast_mm_gpu(self) -> None:
        """Guarded K-loop side store (``if tile_m.begin == 0: wb[tile_n, tile_k] = wt``)
        runs on tcgen05 (1-CTA, 2-CTA, and partial-N) and produces accurate
        outputs for both the GEMM result and the cached cast weight tensor."""
        from helion._testing.cute_operand_prologue_kernels import k_cast_mm_side_b

        torch.manual_seed(0)
        for m, n, k, expect_cm in (
            (128, 512, 512, 1),
            (2048, 2048, 512, 2),
            (512, 320, 512, 1),
        ):
            x = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
            w = torch.randn((n, k), device=DEVICE, dtype=torch.float32) * 0.25
            ref_wb = w.to(torch.bfloat16)
            ref_out = (x.float() @ ref_wb.float().t()).to(torch.bfloat16)
            bk = k_cast_mm_side_b.bind((x, w))
            dc = bk.config_spec.default_config()
            self.assertEqual(dc.config.get("tcgen05_cluster_m"), expect_cm)
            out, wb = bk.compile_config(dc)(x, w)
            torch.testing.assert_close(wb, ref_wb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=2e-2)

    @onlyBackends(["cute"])
    def test_mn_major_inplace_sw128_and_2cta_splitk_gpu(
        self,
    ) -> None:
        """GPU numerics for:
        1. MN-major in-place SW128 with bool compact_tma (both zero-when-true
           and zero-when-false PTX masks) across cta_mn=64 ([128, 256]
           cta_group="two") and cta_mn=128 ([256, 256], m_blk > 0) split_k=2;
        2. MN-major in-place SW128 with bf16 sw128 side-2D across cta_mn=64
           and cta_mn=128 (m_blk > 0) 2-CTA split_k=2."""
        torch.manual_seed(0)
        # 1. MN-major in-place SW128 + bool mask (zero_when_true & zero_when_false)
        # across cta_mn=64 ([128, 256]) and cta_mn=128 ([256, 256], m_blk > 0).
        dy = torch.randn((2048, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
        mask = torch.randint(0, 2, (2048, 512), device=DEVICE, dtype=torch.bool)
        h = torch.randn((2048, 256), device=DEVICE, dtype=torch.bfloat16) * 0.25
        ref_zt = torch.where(mask, 0.0, dy).to(torch.bfloat16).t() @ h
        bk_zt = k_mn_mask_zero_true.bind((dy, mask, h))
        for want_bm in (128, 256):
            sk2_zt = next(
                s
                for s in bk_zt.config_spec.compiler_seed_configs
                if s.config.get("block_sizes") == [want_bm, 256, 64]
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_split_k") == 2
            )
            out_zt = bk_zt.compile_config(sk2_zt)(dy, mask, h)
            torch.testing.assert_close(out_zt, ref_zt, atol=5e-2, rtol=2e-2)

        ref_zf = torch.where(mask, dy, 0.0).to(torch.bfloat16).t() @ h
        bk_zf = k_mn_mask_zero_false.bind((dy, mask, h))
        sk2_zf = next(
            s
            for s in bk_zf.config_spec.compiler_seed_configs
            if s.config.get("block_sizes") == [128, 256, 64]
            and s.config.get("tcgen05_cta_group") == "two"
            and s.config.get("tcgen05_split_k") == 2
        )
        out_zf = bk_zf.compile_config(sk2_zf)(dy, mask, h)
        torch.testing.assert_close(out_zf, ref_zf, atol=5e-2, rtol=2e-2)

        # 3. MN-major in-place SW128 + bf16 sw128 side-2D across cta_mn=64 and
        # cta_mn=128 (m_blk > 0) 2-CTA split_k=2.
        x2 = torch.randn((2048, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
        ref_sw = (dy * x2).to(torch.bfloat16).t() @ h
        bk_sw = k_mn_mul_sw128.bind((dy, x2, h))
        for want_bm in (128, 256):
            sk2_sw = next(
                s
                for s in bk_sw.config_spec.compiler_seed_configs
                if s.config.get("block_sizes") == [want_bm, 256, 64]
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_split_k") == 2
            )
            out_sw = bk_sw.compile_config(sk2_sw)(dy, x2, h)
            torch.testing.assert_close(out_sw, ref_sw, atol=5e-2, rtol=2e-2)

    @onlyBackends(["cute"])
    def test_tmem_a_256col_evict_first_sk8_gpu(self) -> None:
        """Swapped streaming decode TMEM-A with dynamic 256-col TMEM allocation,
        L2::evict_first TMA cache policy, and sk=8 ab=2 matches eager."""
        torch.manual_seed(0)
        x = torch.randn((1, 4096), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w = torch.randn((4096, 4096), device=DEVICE, dtype=torch.float32) * 0.1
        ref_wc = x @ w.to(torch.bfloat16).t()
        bk_wc = k_weight_cast_nk.bind((x, w))
        sk8 = next(
            s
            for s in bk_wc.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
            and s.config.get("tcgen05_split_k") == 8
            and s.config.get("tcgen05_ab_stages") == 2
        )
        out_wc = bk_wc.compile_config(sk8)(x, w)
        torch.testing.assert_close(out_wc, ref_wc, atol=5e-2, rtol=2e-2)

    @onlyBackends(["cute"])
    def test_two_groups_on_an_odd_number_of_stages_gpu(self) -> None:
        """Two groups of warps write A to TMEM from a ring of 3 stages, and each group
        reads every stage. If neither waits for the other, the launch fails: with a
        scale for each column at the first call, with one for each 64 rows later."""
        torch.manual_seed(0)
        n, k, group = 4096, 4096, 64
        x = torch.randn((16, k), device=DEVICE, dtype=torch.bfloat16)
        w = torch.randint(-128, 128, (k, n), device=DEVICE, dtype=torch.int8)
        pairs = torch.randint(0, 256, (n, k // 2), device=DEVICE, dtype=torch.uint8).T
        nibbles = torch.stack([pairs & 0xF, pairs >> 4], 1).reshape(k, n).int() - 8
        s = torch.rand((k // group, n), device=DEVICE, dtype=torch.bfloat16)
        rows = s.float().repeat_interleave(group, 0)
        for kernel, args, scaled in (
            (k_chan_kn_b, (x, w, s[0]), w.float() * s[0].float()),
            (k_grp_kn_b, (x, w, s), w.float() * rows),
            (k_i4sym_b, (x, pairs, s), nibbles.float() * rows),
        ):
            with self.subTest(kernel=kernel.name):
                bound = kernel.bind(args)
                seed = next(
                    seed.config
                    for seed in bound.config_spec.compiler_seed_configs
                    if seed.config.get("tcgen05_a_source") == "tmem"
                    and seed.config.get("tcgen05_split_k") == 8
                )
                run = bound.compile_config(
                    helion.Config.from_dict(
                        {
                            **seed,
                            "tcgen05_ab_stages": 3,
                            "tcgen05_prologue_xform_warps": 8,
                        }
                    )
                )
                expected = x @ scaled.to(x.dtype)
                for _ in range(30):
                    out = run(*args)
                    torch.testing.assert_close(out, expected, atol=1.0, rtol=2e-2)

    @onlyBackends(["cute"])
    def test_simt_gemv_b_cast_prologue_sm100_gpu_parity(self) -> None:
        """SM100 parity, rounding-boundary, col-major [K, N], and launch-contract
        checks for simt_gemv B-cast prologues."""

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_nk_fp32_out(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).t())
                out[tm, tn] = acc
            return out

        for m, n, k, dtype in (
            (1, 4096, 4096, torch.bfloat16),
            (1, 512, 4096, torch.float16),
            (1, 512, 1024, torch.bfloat16),
            (3, 512, 1024, torch.float16),
            (4, 512, 1024, torch.bfloat16),
        ):
            x = torch.randn((m, k), device=DEVICE, dtype=dtype) * 0.25
            w = torch.randn((n, k), device=DEVICE, dtype=torch.float32) * 0.1
            ref = x @ w.to(dtype).t()
            bk = k_weight_cast_nk.bind((x, w))
            self.assertTrue(bk.config_spec.tcgen05.simt_gemv_admitted)
            seed = next(
                s
                for s in bk.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            fn = bk.compile_config(seed)
            out = fn(x, w)
            torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)
            if m == 1 and k == 4096 and dtype is torch.bfloat16:
                # 32B cooperative kernel must refuse a 16B-only aligned base
                # (offset by 4 fp32 elements = 16 bytes), while binding on that
                # base falls back to the 16B cooperative path and matches ref.
                w_align16 = torch.empty(
                    (n * k + 4,), device=DEVICE, dtype=torch.float32
                )[4:].view(n, k)
                w_align16.copy_(w)
                with self.assertRaises(helion.exc.BackendUnsupported):
                    fn(x, w_align16)
                bk_a16 = k_weight_cast_nk.bind((x, w_align16))
                s_a16 = next(
                    s
                    for s in bk_a16.config_spec.compiler_seed_configs
                    if s.config.get("cute_matmul_family") == "simt_gemv"
                )
                torch.testing.assert_close(
                    bk_a16.compile_config(s_a16)(x, w_align16),
                    ref,
                    atol=5e-2,
                    rtol=2e-2,
                )
            if m == 3:
                # Wrong raw weight dtype, truncated N, and under-aligned 4-byte
                # offset fp32 weight base must all fail closed.
                with self.assertRaises(helion.exc.BackendUnsupported):
                    fn(x, w.to(dtype))
                with self.assertRaises(helion.exc.BackendUnsupported):
                    fn(x, w[: n - 4])
                w_unaligned = torch.empty(
                    (n * k + 1,), device=DEVICE, dtype=torch.float32
                )[1:].view(n, k)
                with self.assertRaises(helion.exc.BackendUnsupported):
                    fn(x, w_unaligned)

        # Positive non-square column-major [K, N] cases (rhs_n_stride_dim=1):
        # M=1 K=1024 (16B cooperative), M=1 K=2048 (32B cooperative), and
        # M=2 K=1024 (warp-per-column).
        for m_col, k_col in ((1, 1024), (1, 2048), (2, 1024)):
            x_col = (
                torch.randn((m_col, k_col), device=DEVICE, dtype=torch.bfloat16) * 0.25
            )
            w_col = (
                torch.randn((256, k_col), device=DEVICE, dtype=torch.float32) * 0.1
            ).t()
            bk_col = k_weight_cast_kn.bind((x_col, w_col))
            self.assertTrue(bk_col.config_spec.tcgen05.simt_gemv_admitted)
            s_col = next(
                s
                for s in bk_col.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            out_col = bk_col.compile_config(s_col)(x_col, w_col)
            torch.testing.assert_close(
                out_col, x_col @ w_col.to(torch.bfloat16), atol=5e-2, rtol=2e-2
            )

        # Deterministic rounding-boundary checks with FP32 output across both
        # 16B (K=1024) and 32B (K=4096) cooperative modes and both bf16/fp16:
        # 1.0 + 2**-9 rounds to 1.0 in bf16; 1.0 + 2**-12 rounds to 1.0 in fp16.
        for det_k, det_dt, det_val in (
            (1024, torch.bfloat16, 1.0 + 2.0**-9),
            (4096, torch.bfloat16, 1.0 + 2.0**-9),
            (4096, torch.float16, 1.0 + 2.0**-12),
        ):
            x_det = torch.ones((1, det_k), device=DEVICE, dtype=det_dt)
            w_det = torch.full(
                (128, det_k), det_val, device=DEVICE, dtype=torch.float32
            )
            bk_det = k_cast_nk_fp32_out.bind((x_det, w_det))
            self.assertTrue(bk_det.config_spec.tcgen05.simt_gemv_admitted)
            s_det = next(
                s
                for s in bk_det.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            out_det = bk_det.compile_config(s_det)(x_det, w_det)
            torch.testing.assert_close(
                out_det,
                torch.full((1, 128), float(det_k), device=DEVICE, dtype=torch.float32),
                atol=0.0,
                rtol=0.0,
            )


if __name__ == "__main__":
    unittest.main()
