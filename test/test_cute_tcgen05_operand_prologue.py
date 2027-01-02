from __future__ import annotations

import ast
import functools
import random
import re
import unittest

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.cute_mma import analyze_cute_mma_node
from helion._compiler.cute.cute_simt_gemv import simt_gemv_prologue_b_cast_facts
from helion._compiler.cute.pipeline_smem import Tcgen05PipelineSmemFacts
from helion._compiler.cute.pipeline_smem import prologue_extra_smem_bytes
from helion._compiler.cute.tcgen05.operand_prologue import prologue_register_budget
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface as tc_surface
from helion._compiler.cute.tcgen05_config.seeds import _prologue_seed_configs
from helion._compiler.device_ir import RootGraphInfo
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_operand_prologue_kernels import k_b_gelu_mn
from helion._testing.cute_operand_prologue_kernels import k_b_gelu_nk_inplace
from helion._testing.cute_operand_prologue_kernels import k_batched_kvec_a
from helion._testing.cute_operand_prologue_kernels import k_chan_nk_b
from helion._testing.cute_operand_prologue_kernels import k_dropout_bwd_a
from helion._testing.cute_operand_prologue_kernels import k_dual_scaled_2d_ab
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_a
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_b
from helion._testing.cute_operand_prologue_kernels import k_gather_rows_inline_a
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
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = pytest.mark.cpu_only


_bf16 = functools.partial(torch.empty, dtype=torch.bfloat16)


def _cosines(x, x_norms, y, y_norms, out):
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            a = x[m, k] / x_norms[m][:, None]
            b = y[n, k].to(torch.float32) / (y_norms[n][:, None] + 1e-6)
            acc = torch.addmm(acc, a.to(torch.bfloat16), b.to(torch.bfloat16).T)
        out[m, n] = acc.to(torch.bfloat16)


class TestCuteTcgen05OperandPrologueCPU(TestCase):
    @onlyBackends(["cute"])
    def test_a_row_divisor_becomes_a_reciprocal(self) -> None:
        # Taken once per row, unless div.full.f32 would scale a divisor of the
        # rows that the thread transforms.
        x, norms = _bf16(1024, 512), torch.empty(1024)
        for exact in False, True:
            kernel = helion.kernel(
                _cosines,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
                cute_exact_division=exact,
            )
            with gb300_target(), forbid_cuda_work():
                bound = cpu_bind(kernel, (x, norms, x, norms, _bf16(1024, 1024)))
                code = bound.to_code(bound.config_spec.default_config())
            self.assertIn("tcgen05_prologue_ready_mbar", code)
            for side in "_ap", "_bp":
                quotients = len(re.findall(rf"= {side}_d_\w+ / \w+\n", code))
                product = rf"\({side}u_\w+(\.to\(cutlass\.Float32\))?, {side}_rcp_"
                products = len(re.findall(product, code))
                self.assertGreater(quotients, 1, code)
                self.assertEqual(products, 0 if exact else quotients, code)
                self.assertEqual(code.count(f"if {side}_unscaled:"), int(not exact))
            # A row that is masked out is divided by 0. It does not keep the other rows
            # of its thread from the products.
            zeros = len(re.findall(r"_[ab]p_abs_s\d == cutlass\.Float32\(0\.0\)", code))
            self.assertEqual(zeros, len(re.findall(r" _[ab]p_rcp_s\d = ", code)))
            # The sum with 1e-6 leaves the loop over K with the reciprocal.
            sums = len(re.findall(r" _bp_row_s\d = _bp_mv0_s\d \+ 1e-06\n", code))
            self.assertEqual(sums, len(re.findall(r" _bp_rcp_s\d = ", code)))

    @onlyBackends(["cute"])
    def test_operand_prologue_peer_alignment(self) -> None:
        x = torch.empty(128, 512, dtype=torch.bfloat16)
        w = torch.empty(512, 128, dtype=x.dtype)
        wt = w.T.contiguous()
        odd = torch.empty(512, 129, dtype=x.dtype)[:, :128]
        shifted = torch.empty(128, 520, dtype=x.dtype)[:, 1:513]
        with gb300_target(), forbid_cuda_work():
            for fn, args, aligned in (
                (k_gelu_a, (x, odd), False),
                (k_gelu_a, (x, w), True),
                (k_b_gelu_nk_inplace, (shifted, wt), False),
                (k_b_gelu_nk_inplace, (x, wt), True),
                # 192 x 1003 on contiguous rows, and 63 of 64 columns.
                (k_gelu_a, (x[:, :192], torch.empty(192, 1003, dtype=x.dtype)), False),
                (k_b_gelu_nk_inplace, (shifted, wt[:63]), False),
            ):
                with self.subTest(kernel=fn, aligned=aligned):
                    bk = cpu_bind(fn, args)
                    self.assertTrue(bk.config_spec.tcgen05.prologue_active)
                    code = bk.to_code(bk.config_spec.default_config())
                    if aligned:
                        self.assertIn("tcgen05_prologue_ready_mbar", code)
                    else:
                        self.assertIn("dot_acc = dot_acc +", code)

    @onlyBackends(["cute"])
    def test_side_a_prologues_codegen(self) -> None:
        bf = torch.empty(512, 512, dtype=torch.bfloat16)
        f32 = torch.empty(512, 512, dtype=torch.float32)
        mask = torch.empty(512, 512, dtype=torch.bool)
        rstd = torch.empty(512, dtype=torch.float32)
        gamma = torch.empty(512, dtype=torch.bfloat16)
        sv = torch.empty(2, 256, 512, dtype=torch.bfloat16)
        am = torch.empty(2, 256, 1, dtype=torch.float32)
        fm = torch.empty(2, 256, 1, dtype=torch.bool)
        vv = torch.empty(2, 512, 256, dtype=torch.bfloat16)

        cases = (
            (
                "gelu",
                k_gelu_a,
                (bf, bf),
                [
                    "tcgen05_prologue_ready_mbar",
                    "_cute_gelu_erf_exact_f32x2",
                    "setmaxregister",
                    "alignment=1024",
                    "cute.arch.sync_warp()",
                ],
            ),
            (
                "swiglu",
                k_swiglu_a,
                (bf, bf, bf),
                [
                    "tcgen05_prologue_ready_mbar",
                    "_cute_silu_exact_f32x2",
                    "tcgen05_smem_p_side_0",
                ],
            ),
            (
                "rmsnorm",
                k_rmsnorm_a,
                (bf, rstd, gamma, bf),
                ["tcgen05_prologue_ready_mbar", "_ap_mv0_s0", "_ap_kv0_b0"],
            ),
            (
                "dropout_bwd",
                k_dropout_bwd_a,
                (f32, mask, bf),
                ["tcgen05_prologue_ready_mbar", "mbarrier_arrive", "cutlass.Uint8"],
            ),
            (
                "softmax_pv",
                k_softmax_pv_a,
                (sv, am, am, fm, vv),
                ["tcgen05_prologue_ready_mbar", "_cute_exp_exact_f32x2", "_ap_hm_s0"],
            ),
        )
        with gb300_target(), forbid_cuda_work():
            for label, fn, args, markers in cases:
                with self.subTest(case=label):
                    bk = cpu_bind(fn, args)
                    spec = bk.config_spec.tcgen05
                    self.assertTrue(spec.prologue_active)
                    self.assertEqual(spec.prologue_side, "A")
                    seeds = _prologue_seed_configs(spec)
                    self.assertTrue(seeds)
                    # Pick a cluster_n=1 seed to check the direct non-coop
                    # sync_warp + ready_mbar transform protocol.
                    seed = next(
                        (s for s in seeds if s.config.get("tcgen05_cluster_n", 1) == 1),
                        seeds[0],
                    )
                    code = bk.to_code(seed)
                    ast.parse(code)
                    for marker in markers:
                        self.assertIn(marker, code)

    @onlyBackends(["cute"])
    def test_a_small_product_can_be_stored_through_a_view(self) -> None:
        # Such a small product has no schedule on CTA pairs. One-CTA
        # pipelines cannot store the reordered rows, or the heads of partial
        # tiles, and with those schedules alone the reference config was
        # refused as well.
        @helion.kernel(static_shapes=True, backend="cute")
        def stores(
            x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, heads: hl.constexpr
        ) -> None:
            m = x.size(0)
            for tm, tn in hl.tile([m, w.size(1)]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(x.size(1)):
                    acc = torch.addmm(acc, torch.relu(x[tm, tk]), w[tk, tn])
                if heads:
                    rows = 64 * tm.index.reshape([tm, 1])
                    start = rows + 64 * m * (tn.index // 64)
                    out[start + tn.index % 64] = acc.to(out.dtype)
                else:
                    out[3 * (tm.index % 88) + tm.index // 88, tn] = acc.to(out.dtype)

        bf = torch.bfloat16
        with gb300_target(), forbid_cuda_work():
            for heads, m, n in ((True, 264, 768), (True, 1024, 1024), (False, 264, 64)):
                x, w = torch.empty(m, 1024, dtype=bf), torch.empty(1024, n, dtype=bf)
                out = torch.empty(m * n if heads else (m, n), dtype=bf)
                with self.subTest(heads=heads, m=m):
                    bound = cpu_bind(stores, (x, w, out, heads))
                    spec = bound.config_spec
                    code = bound.to_code(spec.default_config())
                    if m == 1024:  # whole tiles
                        self.assertIn("cute.gemm(", code)
                        continue
                    if heads:
                        self.assertIn("dot_acc = dot_acc +", code)
                    else:  # the register MMA stores rows at computed indices
                        self.assertIn("helion_mma_dag_tma", code)
                    code = bound.to_code(spec.autotune_reference_config())
                    self.assertIn("dot_acc = dot_acc +", code)

    @onlyBackends(["cute"])
    def test_one_cta_prologue_output_edges(self) -> None:
        with gb300_target(), forbid_cuda_work():
            for m, n in ((137, 512), (128, 544), (137, 544)):
                x = torch.empty(m, 512, dtype=torch.bfloat16)
                w = torch.empty(n, 512, dtype=torch.bfloat16)
                for fn, rhs in ((k_gelu_a, w.T), (k_b_gelu_nk_inplace, w)):
                    with self.subTest(m=m, n=n, fn=fn):
                        bound = cpu_bind(fn, (x, rhs))
                        default = bound.config_spec.default_config()
                        code = bound.to_code(default)
                        self.assertIn("tcgen05_prologue_ready_mbar", code)
                        self.assertIn("cute.gemm(", code)
                        self.assertNotIn("dot_acc = dot_acc +", code)

    @onlyBackends(["cute"])
    def test_side_b_prologues_codegen(self) -> None:
        bf = torch.empty(512, 512, dtype=torch.bfloat16)
        wi8 = torch.empty(512, 512, dtype=torch.int8)
        wf8 = torch.empty(512, 512, dtype=torch.float8_e4m3fn)
        s1d = torch.empty(512, dtype=torch.bfloat16)
        s_nk = torch.empty(512, 4, dtype=torch.bfloat16)
        s_kn = torch.empty(4, 512, dtype=torch.bfloat16)
        wq_t = torch.empty(512, 256, dtype=torch.uint8).t()
        z_t = torch.empty(4, 512, dtype=torch.uint8)

        cases = (
            (
                "chan_nk_int8",
                k_chan_nk_b,
                (bf, wi8, s1d),
                ["tcgen05_prologue_ready_mbar", "_cute_i8x8_to_bf16x8"],
            ),
            (
                "chan_nk_fp8",
                k_chan_nk_b,
                (bf, wf8, s1d),
                ["tcgen05_prologue_ready_mbar", "_cute_e4m3x8_to_f32x8"],
            ),
            (
                "grp_nk_int8",
                k_grp_nk_b,
                (bf, wi8, s_nk),
                ["tcgen05_prologue_ready_mbar", "_cute_i8x8_to_bf16x8"],
            ),
            (
                "grp_kn_int8_mn",
                k_grp_kn_b,
                (bf, wi8, s_kn),
                [
                    "tcgen05_prologue_ready_mbar",
                    "_cute_i8x8_to_bf16x8",
                    "_bp_sraw_mn",
                ],
            ),
            (
                "b_gelu_mn",
                k_b_gelu_mn,
                (bf, bf),
                ["tcgen05_prologue_ready_mbar", "_cute_gelu_erf_exact_f32x2"],
            ),
            (
                "i4sym_no_ast",
                k_i4sym_b,
                (bf, wq_t, s_kn),
                ["tcgen05_prologue_ready_mbar", "_cute_u4sym_x8_to_bf16x8"],
            ),
            (
                "i4zp_no_ast",
                k_i4zp_b,
                (bf, wq_t, s_kn, z_t),
                ["tcgen05_prologue_ready_mbar", "_cute_u4_x8_to_bf16x8_bias128"],
            ),
            (
                "i4_custom_general_dag",
                k_i4_custom_b,
                (bf, wq_t, s_kn),
                ["tcgen05_prologue_ready_mbar", "tcgen05_smem_prologue_raw"],
            ),
        )
        with gb300_target(), forbid_cuda_work():
            for label, fn, args, markers in cases:
                with self.subTest(case=label):
                    bk = cpu_bind(fn, args)
                    spec = bk.config_spec.tcgen05
                    self.assertTrue(spec.prologue_active)
                    self.assertEqual(spec.prologue_side, "B")
                    seeds = _prologue_seed_configs(spec)
                    self.assertTrue(seeds)
                    code = bk.to_code(seeds[0])
                    ast.parse(code)
                    for marker in markers:
                        self.assertIn(marker, code)

    @onlyBackends(["cute"])
    def test_guards_and_pricing_invariants(self) -> None:
        self.assertEqual(prologue_register_budget(4), (200, 56, 232))
        self.assertEqual(prologue_register_budget(8), (152, 40, 160))

        # SMEM pricing accounts for raw ring + side-2D rings + 1024B SW128 slack.
        facts = Tcgen05PipelineSmemFacts(
            2,
            2,
            232448,
            prologue_active=True,
            prologue_side="B",
            prologue_raw_mode="compact_tma",
            prologue_raw_itemsize=1,
            prologue_is_packed_int4=False,
        )
        extra = prologue_extra_smem_bytes(
            facts, bm=256, bn=256, bk=64, ab_stages=4, cluster_m=2
        )
        self.assertEqual(extra, 32768 + 128 + 1024)

        # Partial non-persistent shape falls back cleanly on default_config().
        with gb300_target(), forbid_cuda_work():
            h_part = torch.empty(300, 256, dtype=torch.bfloat16)
            w_part = torch.empty(256, 300, dtype=torch.bfloat16)
            bk_part = cpu_bind(k_gelu_a, (h_part, w_part))
            code_part = bk_part.to_code(bk_part.config_spec.default_config())
            ast.parse(code_part)

        # Mixed major side-2D (K-major primary + MN-major side) is declined.
        @helion.kernel(static_shapes=True, backend="cute")
        def _k_mixed_side(
            g: torch.Tensor, u_col: torch.Tensor, w: torch.Tensor
        ) -> torch.Tensor:
            m, k = g.size()
            _, nn = w.size()
            out = torch.empty([m, nn], dtype=g.dtype, device=g.device)
            for tm, tn in hl.tile([m, nn]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    a = (
                        F.silu(g[tm, tk].to(torch.float32))
                        * u_col[tm, tk].to(torch.float32)
                    ).to(g.dtype)
                    acc = torch.addmm(acc, a, w[tk, tn])
                out[tm, tn] = acc.to(g.dtype)
            return out

        with gb300_target(), forbid_cuda_work():
            bf = torch.empty(512, 512, dtype=torch.bfloat16)
            u_col = torch.empty(512, 512, dtype=torch.bfloat16).t()
            bk_mix = cpu_bind(_k_mixed_side, (bf, u_col, bf))
            self.assertFalse(bk_mix.config_spec.tcgen05.prologue_active)

            # N-contiguous packed 4-bit weights cleanly decline.
            wq_n_contig = torch.empty(256, 512, dtype=torch.uint8)
            s_kn = torch.empty(4, 512, dtype=torch.bfloat16)
            bk_i4_mn = cpu_bind(k_i4sym_b, (bf, wq_n_contig, s_kn))
            self.assertFalse(bk_i4_mn.config_spec.tcgen05.prologue_active)

            # Packed 4-bit loops without a fixed K block cleanly decline.
            @helion.kernel(static_shapes=True, backend="cute")
            def _k_i4_nofix(
                x: torch.Tensor, wq_t: torch.Tensor, s1d: torch.Tensor
            ) -> torch.Tensor:
                m, k = x.size()
                _, nn = wq_t.size()
                out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, nn]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    sc = s1d[tn].to(torch.float32)
                    for tkp in hl.tile(k // 2):
                        kb = tkp.begin * 2
                        bk = tkp.block_size * 2
                        b = wq_t[tkp, tn]
                        lo = (
                            ((b & 0xF).to(torch.int32) - 8).to(torch.float32)
                            * sc[None, :]
                        ).to(x.dtype)
                        hi = (
                            ((b >> 4).to(torch.int32) - 8).to(torch.float32)
                            * sc[None, :]
                        ).to(x.dtype)
                        wt = torch.stack([lo, hi], dim=1).reshape(bk, tn.block_size)
                        acc = hl.dot(x[tm, kb : kb + bk], wt, acc=acc)
                    out[tm, tn] = acc.to(x.dtype)
                return out

            wq_k_contig = torch.empty(512, 256, dtype=torch.uint8).t()
            s1d = torch.empty(512, dtype=torch.bfloat16)
            bk_nofix = cpu_bind(_k_i4_nofix, (bf, wq_k_contig, s1d))
            self.assertFalse(bk_nofix.config_spec.tcgen05.prologue_active)

            # Batched GEMM with shared unbatched K-vec + [B, 1, K] K-vec.
            sv = torch.empty(2, 256, 256, dtype=torch.bfloat16)
            g_shared = torch.empty(256, dtype=torch.bfloat16)
            g_b1k = torch.empty(2, 1, 256, dtype=torch.bfloat16)
            vv = torch.empty(2, 256, 256, dtype=torch.bfloat16)
            bk_bkvec = cpu_bind(k_batched_kvec_a, (sv, g_shared, g_b1k, vv))
            self.assertTrue(bk_bkvec.config_spec.tcgen05.prologue_active)
            bk_seeds = _prologue_seed_configs(bk_bkvec.config_spec.tcgen05)
            code_bkvec = bk_bkvec.to_code(bk_seeds[0])
            ast.parse(code_bkvec)
            self.assertIn(
                "gamma_b1k[cutlass.Int32(indices_0), cutlass.Int32(0), None]",
                code_bkvec,
            )

            # bf16-result F.gelu rounds to BFloat16 before downstream mul.
            bk_rnd = cpu_bind(k_gelu_bf16_mul_a, (bf, bf, bf))
            self.assertTrue(bk_rnd.config_spec.tcgen05.prologue_active)
            code_rnd = bk_rnd.to_code(
                _prologue_seed_configs(bk_rnd.config_spec.tcgen05)[0]
            )
            ast.parse(code_rnd)
            self.assertIn(".to(cutlass.BFloat16).to(cutlass.Float32)", code_rnd)

            # Side-A int8 dequant activates tcgen05 prologue.
            xi8 = torch.empty(512, 512, dtype=torch.int8)
            bk_a_i8 = cpu_bind(k_int8_a, (xi8, s1d, bf))
            self.assertTrue(bk_a_i8.config_spec.tcgen05.prologue_active)
            code_a_i8 = bk_a_i8.to_code(
                _prologue_seed_configs(bk_a_i8.config_spec.tcgen05)[0]
            )
            ast.parse(code_a_i8)
            self.assertIn("tcgen05_prologue_ready_mbar", code_a_i8)
            self.assertIn("_cute_i8x8_to_bf16x8", code_a_i8)

            # Side-B inplace (K-major bf16 pointwise) activates tcgen05 prologue.
            bk_b_inp = cpu_bind(k_b_gelu_nk_inplace, (bf, bf))
            self.assertTrue(bk_b_inp.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_b_inp.config_spec.tcgen05.prologue_raw_mode, "inplace")
            code_b_inp = bk_b_inp.to_code(
                _prologue_seed_configs(bk_b_inp.config_spec.tcgen05)[0]
            )
            ast.parse(code_b_inp)
            self.assertIn("tcgen05_prologue_ready_mbar", code_b_inp)

    @onlyBackends(["cute"])
    def test_row_gather_prologue_codegen_and_declines(self) -> None:
        bf = torch.bfloat16
        x = torch.empty(1024, 512, dtype=bf)
        idx = torch.empty(512, dtype=torch.int32)
        w = torch.empty(512, 512, dtype=bf)
        r = torch.empty(512, dtype=bf)
        s = torch.empty(512, 512, dtype=bf)
        with gb300_target(), forbid_cuda_work():
            # 1. Bare hoisted + inline row gather use cp.async without A TensorMap.
            for fn in (k_gather_rows_a, k_gather_rows_inline_a):
                bk = cpu_bind(fn, (x, idx, w))
                spec = bk.config_spec.tcgen05
                self.assertTrue(spec.prologue_active)
                self.assertEqual(spec.prologue_raw_mode, "row_gather")
                seeds = _prologue_seed_configs(spec)
                self.assertTrue(seeds)
                code = bk.to_code(seeds[0])
                ast.parse(code)
                self.assertIn("_cute_ring_cp_async_16_zfill", code)
                self.assertIn("tcgen05_prologue_ready_mbar", code)
                self.assertNotIn("make_tiled_tma_atom_A", code)

            # 1b. B-side multi-wave row gather omits tma_atom_b prefetch while
            # keeping tma_atom_a prefetch intact.
            a_bside = torch.empty(1024, 256, dtype=bf)
            x_bside = torch.empty(4096, 256, dtype=bf)
            idx_bside = torch.empty(4096, dtype=torch.int32)
            bk_bside = cpu_bind(k_gather_rows_b, (a_bside, x_bside, idx_bside))
            self.assertTrue(bk_bside.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_bside.config_spec.tcgen05.prologue_side, "B")
            self.assertEqual(
                bk_bside.config_spec.tcgen05.prologue_raw_mode, "row_gather"
            )
            cfg_bside = dict(
                _prologue_seed_configs(bk_bside.config_spec.tcgen05)[0].config
            )
            cfg_bside["block_sizes"] = [128, 128, 64]
            cfg_bside["tcgen05_cluster_m"] = 1
            cfg_bside["tcgen05_cluster_n"] = 1
            cfg_bside["tcgen05_ab_stages"] = 5
            bk_bside.config_spec.normalize(cfg_bside)
            c_bside = bk_bside.to_code(helion.Config.from_dict(cfg_bside))
            ast.parse(c_bside)
            self.assertIn("_cute_ring_cp_async_16_zfill", c_bside)
            self.assertNotIn("make_tiled_tma_atom_B", c_bside)
            self.assertNotIn("cute.prefetch(tma_atom_b", c_bside)
            self.assertIn("cute.prefetch(tma_atom_a", c_bside)

            # 2. Composed row-gather + row-scale + side-2D TMA shares the SW128
            # transform body and syncs the warp after cp_async_wait_group(0).
            bk_comp = cpu_bind(k_gather_rows_scale_side_a, (x, idx, r, s, w))
            self.assertTrue(bk_comp.config_spec.tcgen05.prologue_active)
            self.assertEqual(
                bk_comp.config_spec.tcgen05.prologue_raw_mode, "row_gather"
            )
            c_comp = bk_comp.to_code(
                _prologue_seed_configs(bk_comp.config_spec.tcgen05)[0]
            )
            ast.parse(c_comp)
            self.assertIn("_cute_ring_cp_async_16_zfill", c_comp)
            self.assertIn("tma_atom_p_side_0", c_comp)
            wait_pos = c_comp.index("cp_async_wait_group(0)")
            sync_pos = c_comp.index("cute.arch.sync_warp()", wait_pos)
            self.assertGreater(sync_pos, wait_pos)

            # 3. Non-SW128 swizzle override declines cleanly for both row-gather
            # and TMA-staged A/B prologues.
            bk_g = cpu_bind(k_gather_rows_a, (x, idx, w))
            cfg_no_swz = dict(
                _prologue_seed_configs(bk_g.config_spec.tcgen05)[0].config
            )
            cfg_no_swz["tcgen05_layout_overrides_smem_swizzle_a"] = 0
            c_no_swz = bk_g.to_code(helion.Config.from_dict(cfg_no_swz))
            self.assertNotIn("_cute_ring_cp_async_16_zfill", c_no_swz)

            bk_tma = cpu_bind(k_gelu_a, (s, w))
            cfg_tma_swz = dict(
                _prologue_seed_configs(bk_tma.config_spec.tcgen05)[0].config
            )
            cfg_tma_swz["tcgen05_layout_overrides_smem_swizzle_a"] = 0
            c_tma_swz = bk_tma.to_code(helion.Config.from_dict(cfg_tma_swz))
            self.assertNotIn("tcgen05_prologue_ready_mbar", c_tma_swz)

            # 4. Soundness declines: column-major x, int16 idx, shorter idx,
            # scalar idx[tm.begin] broadcast, non-64 K, misaligned base.
            x_col = torch.empty(512, 1024, dtype=bf).t()
            self.assertFalse(
                cpu_bind(
                    k_gather_rows_a, (x_col, idx, w)
                ).config_spec.tcgen05.prologue_active
            )
            self.assertFalse(
                cpu_bind(
                    k_gather_rows_a, (x, idx.to(torch.int16), w)
                ).config_spec.tcgen05.prologue_active
            )
            x_bad_k = torch.empty(1024, 96, dtype=bf)
            w_bad_k = torch.empty(96, 512, dtype=bf)
            bk_bad_k = cpu_bind(k_gather_rows_a, (x_bad_k, idx, w_bad_k))
            self.assertNotIn(
                "_cute_ring_cp_async_16_zfill",
                bk_bad_k.to_code(bk_bad_k.config_spec.default_config()),
            )
            x_unaligned = torch.empty(1024, 520, dtype=bf)[:, 1:513]
            k_gather_no_stage = helion.kernel(
                k_gather_rows_a.fn,
                static_shapes=True,
                backend="cute",
                cute_stage_unaligned_operands=False,
            )
            bk_un = cpu_bind(k_gather_no_stage, (x_unaligned, idx, w))
            self.assertFalse(bk_un.config_spec.tcgen05.prologue_active)
            self.assertFalse(bk_un.config_spec.tcgen05.search_enabled)
            self.assertNotIn(
                "_cute_ring_cp_async_16_zfill",
                bk_un.to_code(bk_un.config_spec.default_config()),
            )

            @helion.kernel(static_shapes=True, backend="cute")
            def _k_gather_shorter_idx(
                xt: torch.Tensor, idxt: torch.Tensor, wt: torch.Tensor
            ) -> torch.Tensor:
                m = idxt.size(0) * 2
                k = xt.size(1)
                nn = wt.size(1)
                out = torch.empty([m, nn], dtype=xt.dtype, device=xt.device)
                for tm, tn in hl.tile([m, nn]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, xt[idxt[tm], tk], wt[tk, tn])
                    out[tm, tn] = acc.to(out.dtype)
                return out

            self.assertFalse(
                cpu_bind(
                    _k_gather_shorter_idx,
                    (x, torch.empty(256, dtype=torch.int32), w),
                ).config_spec.tcgen05.prologue_active
            )

            @helion.kernel(static_shapes=True, backend="cute")
            def _k_gather_scalar_idx_broadcast(
                xt: torch.Tensor, idxt: torch.Tensor, wt: torch.Tensor
            ) -> torch.Tensor:
                m = idxt.size(0)
                k = xt.size(1)
                nn = wt.size(1)
                out = torch.empty([m, nn], dtype=xt.dtype, device=xt.device)
                for tm, tn in hl.tile([m, nn]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        row = xt[idxt[tm.begin], tk]
                        acc = torch.addmm(acc, row[None, :].expand(tm, tk), wt[tk, tn])
                    out[tm, tn] = acc.to(out.dtype)
                return out

            self.assertFalse(
                cpu_bind(
                    _k_gather_scalar_idx_broadcast, (x, idx, w)
                ).config_spec.tcgen05.prologue_active
            )

    @onlyBackends(["cute"])
    def test_dual_ab_prologue_codegen(self) -> None:
        bf = torch.bfloat16
        with gb300_target(), forbid_cuda_work():
            # 1. 4-D batched scale_qk_bmm unlocks simultaneous dual A+B tcgen05.
            q = torch.empty(4, 512, 8, 128, dtype=bf)
            k = torch.empty(4, 512, 8, 128, dtype=bf)
            bk_qk = cpu_bind(k_scale_qk_dual_ab, (q, k))
            spec_qk = bk_qk.config_spec.tcgen05
            self.assertTrue(spec_qk.prologue_active)
            self.assertEqual(spec_qk.prologue_side, "AB")
            # No flat_role_coordinates=True seed may leak onto a prologue.
            self.assertFalse(
                any(
                    s.config.get("tcgen05_flat_role_coordinates")
                    for s in bk_qk.config_spec.compiler_seed_configs
                )
            )
            seeds_qk = _prologue_seed_configs(spec_qk)
            self.assertTrue(seeds_qk)
            c_qk = bk_qk.to_code(seeds_qk[0])
            ast.parse(c_qk)
            self.assertIn("tcgen05_prologue_ready_mbar", c_qk)
            self.assertIn("_ap_sdst_flat", c_qk)
            self.assertIn("_bp_sdst_flat", c_qk)
            self.assertIn("tcgen05_ab_pipeline_tx_count = (0 + 0)", c_qk)
            self.assertIn("'prologue_raw_tma_order': [1, 3, 2, 0]", c_qk)
            self.assertIn("'prologue_b_raw_tma_order': [1, 3, 2, 0]", c_qk)

            # 1b. Single-side rank-4 prologue reverses nested batch dims on both
            # inplace (bf16) and compact_tma (int8) paths.
            bk_q1 = cpu_bind(k_scale_q_only_rank4_a, (q, k))
            self.assertTrue(bk_q1.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_q1.config_spec.tcgen05.prologue_side, "A")
            c_q1 = bk_q1.to_code(_prologue_seed_configs(bk_q1.config_spec.tcgen05)[0])
            ast.parse(c_q1)
            self.assertIn("'prologue_raw_tma_order': [1, 3, 2, 0]", c_q1)

            q_i8 = torch.empty(4, 512, 8, 128, dtype=torch.int8)
            bk_qi8 = cpu_bind(k_scale_q_i8_rank4_a, (q_i8, k))
            self.assertTrue(bk_qi8.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_qi8.config_spec.tcgen05.prologue_side, "A")
            self.assertEqual(
                bk_qi8.config_spec.tcgen05.prologue_raw_mode, "compact_tma"
            )
            c_qi8 = bk_qi8.to_code(
                _prologue_seed_configs(bk_qi8.config_spec.tcgen05)[0]
            )
            ast.parse(c_qi8)
            self.assertIn("'prologue_raw_tma_order': [1, 3, 2, 0]", c_qi8)
            self.assertIn(
                ", cutlass.Int32(indices_1), cutlass.Int32(indices_0))", c_qi8
            )

            # 2. 2-D dual-scaled GEMM with M-vec on A and N-vec on B.
            a = torch.empty(512, 512, dtype=bf)
            b = torch.empty(512, 512, dtype=bf)
            sa = torch.empty(512, dtype=bf)
            sb = torch.empty(512, dtype=bf)
            bk_2d = cpu_bind(k_dual_scaled_2d_ab, (a, b, sa, sb))
            self.assertEqual(bk_2d.config_spec.tcgen05.prologue_side, "AB")
            c_2d = bk_2d.to_code(_prologue_seed_configs(bk_2d.config_spec.tcgen05)[0])
            ast.parse(c_2d)
            self.assertIn("_ap_mv0_s0", c_2d)
            self.assertIn("_bp_mv0_s0", c_2d)

    @onlyBackends(["cute"])
    def test_paired_k_slot_prologue_and_view_math_codegen(self) -> None:
        from helion import exc
        from helion._compiler.cute.cute_mma import _decode_cute_mma_target
        from helion._compiler.cute.cute_mma import analyze_cute_mma_node
        from helion.runtime.cute.plan_facts import Tcgen05StaticTensorMap

        bf = torch.bfloat16
        with gb300_target():
            # 1. Paired-K rotate-half contractions across D=64, D=128, and
            #    ragged 1000x1000 (bf16 & fp16) lower to tcgen05 with merged
            #    K TensorMaps and a single CSE'd paired-half transform.
            for b, h, sq, skv, d, dt in (
                (8, 16, 512, 512, 64, bf),
                (1, 32, 512, 512, 128, bf),
                (1, 64, 1000, 1000, 64, torch.float16),
            ):
                q = torch.empty(b, sq, h, d, dtype=dt)
                cos = torch.empty(sq, d // 2, dtype=dt)
                sin = torch.empty(sq, d // 2, dtype=dt)
                kT = torch.empty(b * h, d, skv, dtype=dt)
                bk = cpu_bind(k_paired_k_rope_qk, (q, cos, sin, kT))
                tc = bk.config_spec.tcgen05
                self.assertTrue(tc.prologue_active)
                self.assertEqual(tc.prologue_side, "A")
                self.assertTrue(tc.prologue_paired_k)
                seeds = _prologue_seed_configs(tc)
                self.assertGreater(len(seeds), 0)
                code = bk.to_code(seeds[0])
                ast.parse(code)
                self.assertIn("cute.nvgpu.tcgen05", code)
                self.assertIn("_pk_rp1", code)
                self.assertIn("'prologue_raw_merge_k_dims': [3, 4]", code)
                self.assertIn("'rhs_merge_k_dims': [2, 3]", code)

                # Sub-half K block size (16 < half_k) must decline cleanly
                # without ZeroDivisionError in prologue_effective_bk callers.
                if d == 64 and sq == 512:
                    cfg_small_k = dict(seeds[0].config)
                    bs_small_k = list(cfg_small_k["block_sizes"])
                    bs_small_k[-1] = 16
                    cfg_small_k["block_sizes"] = bs_small_k
                    code_small_k = bk.to_code(helion.Config.from_dict(cfg_small_k))
                    ast.parse(code_small_k)
                    self.assertNotIn("_pk_rp1", code_small_k)

            # 2. Plain chained addmm (not paired-K) must remain un-admitted so
            #    accumulator recurrences keep their fallback.
            @helion.kernel(static_shapes=True, backend="cute")
            def _plain_two_dots(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                m, k = a.size()
                nn = b.size(1)
                out = torch.empty([m, nn], dtype=a.dtype, device=a.device)
                for tm, tn in hl.tile([m, nn]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
                        acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
                    out[tm, tn] = acc.to(out.dtype)
                return out

            bk_plain = cpu_bind(
                _plain_two_dots,
                (torch.empty(256, 256, dtype=bf), torch.empty(256, 256, dtype=bf)),
            )
            with bk_plain._env, bk_plain.host_function:
                admitted = [
                    n
                    for gi in bk_plain.host_function.device_ir.graphs
                    for n in gi.graph.nodes
                    if analyze_cute_mma_node(
                        n, device_ir=bk_plain.host_function.device_ir
                    )
                    is not None
                ]
                default_targets = [
                    n
                    for gi in bk_plain.host_function.device_ir.graphs
                    for n in gi.graph.nodes
                    if _decode_cute_mma_target(
                        n, device_ir=bk_plain.host_function.device_ir
                    )
                    is not None
                ]
            self.assertEqual(admitted, [])
            # Only the non-deferred inner dot0 (acc) decodes in default mode;
            # dot1 (acc_1) must stay None even after chained analysis ran.
            self.assertEqual([n.name for n in default_targets], ["acc"])

            # 2b. Paired-K kernel with no host .view() (so key_host_values_pass
            #     runs default-mode _decode_cute_mma_target before search
            #     registration) still admits paired-K via separate meta caches.
            @helion.kernel(static_shapes=True, backend="cute")
            def _paired_k_no_view(
                q5: torch.Tensor,
                cos: torch.Tensor,
                sin: torch.Tensor,
                k4: torch.Tensor,
            ) -> torch.Tensor:
                b, sq, h, _, half = q5.size()
                skv = k4.size(4)
                out = torch.empty(
                    [b, h, sq, skv], dtype=torch.bfloat16, device=q5.device
                )
                for tb, th, tm, tn in hl.tile(
                    [b, h, sq, skv], block_size=[1, 1, None, None]
                ):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(half):
                        x1 = q5[tb.begin, tm, th.begin, 0, tk].to(torch.float32)
                        x2 = q5[tb.begin, tm, th.begin, 1, tk].to(torch.float32)
                        c = cos[tm, tk].to(torch.float32)
                        s = sin[tm, tk].to(torch.float32)
                        o1 = (x1 * c - x2 * s).to(torch.bfloat16)
                        o2 = (x2 * c + x1 * s).to(torch.bfloat16)
                        acc = torch.addmm(acc, o1, k4[tb.begin, th.begin, 0, tk, tn])
                        acc = torch.addmm(acc, o2, k4[tb.begin, th.begin, 1, tk, tn])
                    out[tb.begin, th.begin, tm, tn] = acc.to(torch.bfloat16)
                return out

            bk_nv = cpu_bind(
                _paired_k_no_view,
                (
                    torch.empty(4, 512, 8, 2, 32, dtype=bf),
                    torch.empty(512, 32, dtype=bf),
                    torch.empty(512, 32, dtype=bf),
                    torch.empty(4, 8, 2, 32, 512, dtype=bf),
                ),
            )
            self.assertTrue(bk_nv.config_spec.tcgen05.prologue_active)
            self.assertTrue(bk_nv.config_spec.tcgen05.prologue_paired_k)

            # 3. Packed-int4 prologues keep bk=64 pricing and cluster_n=2 seeds.
            bk_i4 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty(2048, 512, dtype=bf),
                    torch.empty(2048, 256, dtype=torch.uint8).t(),
                    torch.empty(4, 2048, dtype=bf),
                ),
            )
            self.assertTrue(bk_i4.config_spec.tcgen05.prologue_active)
            self.assertFalse(bk_i4.config_spec.tcgen05.prologue_paired_k)
            i4_seeds = _prologue_seed_configs(bk_i4.config_spec.tcgen05)
            self.assertTrue(
                any(
                    s.get("tcgen05_cluster_n") == 2
                    and int(s.get("tcgen05_ab_stages", 0)) >= 5
                    for s in i4_seeds
                )
            )

            # 4. Non-64-multiple K sizes (D=80, D=32) decline operand_prologue
            #    at bind time so mma_dag retains them instead of falling back.
            for d_bad in (32, 80):
                qb = torch.empty(4, 128, 8, d_bad, dtype=bf)
                kb = torch.empty(4, 128, 8, d_bad, dtype=bf)
                bk_bad = cpu_bind(k_scale_qk_dual_ab, (qb, kb))
                self.assertFalse(bk_bad.config_spec.tcgen05.prologue_active)

            # 3. Pure math.sqrt before ds.view(...) preserves TMA view proof
            #    so scale_dq lowers through side="B" tcgen05 prologue.
            ds = torch.empty(384, 512, 512, dtype=bf)
            k_dq = torch.empty(32, 512, 12, 64, dtype=bf)
            bk_dq = cpu_bind(k_scale_dq_view_b, (ds, k_dq))
            self.assertTrue(bk_dq.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_dq.config_spec.tcgen05.prologue_side, "B")
            self.assertTrue(bk_dq.config_spec.tcgen05.matmul_operands_tma_provable)
            c_dq = bk_dq.to_code(_prologue_seed_configs(bk_dq.config_spec.tcgen05)[0])
            ast.parse(c_dq)
            self.assertIn("cute.nvgpu.tcgen05", c_dq)

            # 4. Launch-time merge_k_dims validator accepts contiguous slot+K
            #    views and refuses non-contiguous slot strides.
            tm = Tcgen05StaticTensorMap("A/B", 0, 4, 5, merge_k_dims=(3, 4))
            tm.refuse_unless_described(
                16,
                (
                    (1, False, 1024 * 64 * 2),
                    (1000, False, 64 * 64 * 2),
                    (64, False, 64 * 2),
                    (2, False, 32 * 2),
                    (32, True, 2),
                ),
                baked=True,
            )
            with self.assertRaises(exc.BackendUnsupported):
                tm.refuse_unless_described(
                    16,
                    (
                        (1, False, 1024 * 64 * 2),
                        (1000, False, 64 * 64 * 2),
                        (64, False, 64 * 2),
                        (2, False, 64 * 2),  # gap: 64 != 32
                        (32, True, 2),
                    ),
                    baked=True,
                )

    def test_wide_n_coop_n2_w2c2_and_ab_stages_min2_codegen(self) -> None:
        """2-CTA side-A N-paired (block_n=512) composes with cooperative
        cluster_n=2 A-sharing (w2c2_256x512) on whole 1024-column N clusters,
        and operand prologues enforce tcgen05_ab_stages >= 2 even on cap==1
        tiles."""
        with forbid_cuda_work(), gb300_target():
            bk = cpu_bind(
                k_gelu_a,
                (
                    torch.empty((8192, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 1024), dtype=torch.bfloat16),
                ),
            )
            w2c2_seeds = [
                s
                for s in bk.config_spec.compiler_seed_configs
                if s.config.get("block_sizes") == [256, 512, 64]
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_cluster_n") == 2
            ]
            self.assertTrue(w2c2_seeds)
            c = bk.to_code(w2c2_seeds[0])
            ast.parse(c)
            self.assertIn("tcgen05_prologue_coop_j", c)
            self.assertIn("tcgen05_nsub_sB", c)
            self.assertIn("_cute_cpasync_bulk_s2cluster", c)

            # Sampled [256, 512, 128] with cn=2 repairs bk -> 64 and keeps w2c2.
            bk128_cfg = dict(w2c2_seeds[0].config)
            bk128_cfg["block_sizes"] = [256, 512, 128]
            bk.config_spec.normalize(bk128_cfg, _fix_invalid=True)
            self.assertEqual(bk128_cfg["block_sizes"], [256, 512, 64])
            self.assertEqual(bk128_cfg["tcgen05_cluster_n"], 2)

            # Explicit ab_stages=1 on a prologue config is rejected under
            # strict validation and repaired to >= 2 during search normalization.
            bad_cfg = dict(w2c2_seeds[0].config)
            bad_cfg["tcgen05_ab_stages"] = 1
            with self.assertRaisesRegex(InvalidConfig, "tcgen05_ab_stages >= 2"):
                bk.config_spec.normalize(bad_cfg)
            repaired = dict(bad_cfg)
            bk.config_spec.normalize(repaired, _fix_invalid=True)
            self.assertGreaterEqual(repaired["tcgen05_ab_stages"], 2)
            bk.config_spec.normalize(dict(repaired))

            # Tile whose SMEM fits only 1 stage (k_swiglu_a [256, 512, 128] cm=2):
            # strict validation rejects both ab=1 and ab=3; search repair shrinks
            # the tile so >=2 stages fit and the repaired config passes strict
            # normalization.
            bk_sw = cpu_bind(
                k_swiglu_a,
                (
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(
                smem.max_ab_stages_that_fit(
                    bk_sw.config_spec.tcgen05, bm=256, bn=512, bk=128, cluster_m=2
                ),
                1,
            )
            base_sw = next(
                s
                for s in bk_sw.config_spec.compiler_seed_configs
                if s.config.get("block_sizes") == [256, 512, 64]
                and s.config.get("tcgen05_cluster_n") == 1
            )
            for start_ab in (1, 3):
                cap1_cfg = dict(base_sw.config)
                cap1_cfg["block_sizes"] = [256, 512, 128]
                cap1_cfg["tcgen05_ab_stages"] = start_ab
                with self.assertRaisesRegex(InvalidConfig, "tcgen05_ab_stages >= 2"):
                    bk_sw.config_spec.normalize(dict(cap1_cfg))
                rep_sw = dict(cap1_cfg)
                bk_sw.config_spec.normalize(rep_sw, _fix_invalid=True)
                self.assertGreaterEqual(rep_sw["tcgen05_ab_stages"], 2)
                bk_sw.config_spec.normalize(dict(rep_sw))

    def test_prologue_tile_cluster_normalization_and_search_surface(self) -> None:
        @helion.kernel(static_shapes=True)
        def _gelu_reg_k_le32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            bk = hl.register_block_size(16, 32)
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k, block_size=bk):
                    acc = hl.dot(F.gelu(x[tm, tk]), w[tk, tn], acc=acc)
                out[tm, tn] = acc.to(torch.bfloat16)
            return out

        @helion.kernel(static_shapes=True)
        def _gelu_fixed_k64(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k, block_size=64):
                    acc = hl.dot(F.gelu(x[tm, tk]), w[tk, tn], acc=acc)
                out[tm, tn] = acc.to(torch.bfloat16)
            return out

        @helion.kernel(static_shapes=True)
        def _gelu_under_device_if(
            x: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
            for tm, tn in hl.tile([m, n]):
                if tm.begin < rows[0]:
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = hl.dot(F.gelu(x[tm, tk]), w[tk, tn], acc=acc)
                    out[tm, tn] = acc.to(torch.bfloat16)
            return out

        @helion.kernel(static_shapes=True)
        def _paired_k_reg_le32(
            q5: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            k4: torch.Tensor,
        ) -> torch.Tensor:
            b, sq, h, _, half = q5.size()
            skv = k4.size(4)
            bk = hl.register_block_size(16, 32)
            out = torch.empty([b, h, sq, skv], dtype=torch.bfloat16, device=q5.device)
            for tb, th, tm, tn in hl.tile(
                [b, h, sq, skv], block_size=[1, 1, None, None]
            ):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(half, block_size=bk):
                    x1 = q5[tb.begin, tm, th.begin, 0, tk].to(torch.float32)
                    x2 = q5[tb.begin, tm, th.begin, 1, tk].to(torch.float32)
                    c = cos[tm, tk].to(torch.float32)
                    s = sin[tm, tk].to(torch.float32)
                    o1 = (x1 * c - x2 * s).to(torch.bfloat16)
                    o2 = (x2 * c + x1 * s).to(torch.bfloat16)
                    acc = torch.addmm(acc, o1, k4[tb.begin, th.begin, 0, tk, tn])
                    acc = torch.addmm(acc, o2, k4[tb.begin, th.begin, 1, tk, tn])
                out[tb.begin, th.begin, tm, tn] = acc.to(torch.bfloat16)
            return out

        with forbid_cuda_work(), gb300_target():
            # 1. Large operand-A prologue caps search M at 256, raises K
            # autotune floor to 64, disallows flat, and repairs sampled invalid
            # tiles (bk in (16, 32), bm=256 cm=1) while rejecting them strictly
            # under _fix_invalid=False.
            bk_gelu = cpu_bind(
                k_gelu_a,
                (
                    torch.empty((16384, 14336), dtype=torch.bfloat16),
                    torch.empty((14336, 4096), dtype=torch.bfloat16),
                ),
            )
            self.assertNotIn("flat", bk_gelu.config_spec.allowed_pid_types)
            mb = bk_gelu.config_spec.tcgen05.matmul_block_ids
            assert mb is not None
            self.assertLessEqual(
                bk_gelu.config_spec.block_sizes.block_id_lookup(mb[0]).max_size, 256
            )
            self.assertGreaterEqual(
                bk_gelu.config_spec.block_sizes.block_id_lookup(mb[2]).autotuner_min,
                64,
            )
            gen_gelu = ConfigGeneration(bk_gelu.config_spec)
            def_gelu = gen_gelu.default_flat_config_pair()
            assert def_gelu is not None
            self.assertIn("cute.nvgpu.tcgen05", bk_gelu.to_code(def_gelu[1]))
            base_cfg = dict(def_gelu[1].config)
            for idx, (bad_patch, want_bm, want_bk, want_cm) in enumerate(
                (
                    (
                        {
                            "block_sizes": [256, 256, 16],
                            "tcgen05_cluster_m": 2,
                            "tcgen05_cluster_n": 1,
                        },
                        256,
                        64,
                        2,
                    ),
                    (
                        {
                            "block_sizes": [256, 256, 32],
                            "tcgen05_cluster_m": 2,
                            "tcgen05_cluster_n": 1,
                        },
                        256,
                        64,
                        2,
                    ),
                    (
                        {
                            "block_sizes": [256, 256, 64],
                            "tcgen05_cluster_m": 1,
                            "tcgen05_cluster_n": 1,
                        },
                        128,
                        64,
                        1,
                    ),
                )
            ):
                strict = dict(base_cfg)
                strict.update(bad_patch)
                with self.assertRaises(InvalidConfig):
                    bk_gelu.config_spec.normalize(strict, _fix_invalid=False)
                repaired = dict(base_cfg)
                repaired.update(bad_patch)
                bk_gelu.config_spec.normalize(repaired, _fix_invalid=True)
                self.assertEqual(repaired["block_sizes"][0], want_bm)
                self.assertEqual(repaired["block_sizes"][2], want_bk)
                self.assertEqual(repaired["tcgen05_cluster_m"], want_cm)
                idem = dict(repaired)
                bk_gelu.config_spec.normalize(idem, _fix_invalid=True)
                self.assertEqual(idem, repaired)
                if idx == 0:
                    self.assertIn(
                        "cute.nvgpu.tcgen05",
                        bk_gelu.to_code(helion.Config.from_dict(repaired)),
                    )

            # 2. Fixed-K group-dequant prologue keeps 2-CTA [256, 128] cm=2
            # seeds through transfer_seed() instead of demoting them to
            # bm=256 cm=1, and lowers default_flat + that seed via tcgen05.
            bk_grp = cpu_bind(
                k_grp_kn_b,
                (
                    torch.empty((16384, 14336), dtype=torch.bfloat16),
                    torch.empty((14336, 4096), dtype=torch.int8),
                    torch.empty((112, 4096), dtype=torch.bfloat16),
                ),
            )
            gen_grp = ConfigGeneration(bk_grp.config_spec)
            def_grp = gen_grp.default_flat_config_pair()
            assert def_grp is not None
            self.assertNotEqual(def_grp[1].config.get("pid_type"), "flat")
            grp_seeds = gen_grp.seed_flat_config_pairs()
            cm2_256_128 = [
                c
                for _, c in grp_seeds
                if c.config["block_sizes"] == [256, 128]
                and c.config.get("tcgen05_cluster_m") == 2
            ]
            self.assertTrue(cm2_256_128)
            self.assertIn("cute.nvgpu.tcgen05", bk_grp.to_code(cm2_256_128[0]))
            for _, sc in grp_seeds:
                self.assertNotEqual(sc.config.get("pid_type"), "flat")
                if sc.config["block_sizes"][0] == 256:
                    self.assertEqual(sc.config.get("tcgen05_cluster_m"), 2)

            # 3. fp32 raw-ldg prologue (dropout backward) keeps default_flat and
            # random samples inside the persistent tcgen05 envelope.
            bk_drop = cpu_bind(
                k_dropout_bwd_a,
                (
                    torch.empty((16384, 4096), dtype=torch.float32),
                    torch.empty((16384, 4096), dtype=torch.bool),
                    torch.empty((4096, 14336), dtype=torch.bfloat16),
                ),
            )
            gen_drop = ConfigGeneration(bk_drop.config_spec)
            def_drop = gen_drop.default_flat_config_pair()
            assert def_drop is not None
            self.assertIn("cute.nvgpu.tcgen05", bk_drop.to_code(def_drop[1]))
            rng_state = random.getstate()
            random.seed(0)
            try:
                sample_cfgs = [
                    gen_drop.unflatten(gen_drop.random_flat()) for _ in range(12)
                ]
            finally:
                random.setstate(rng_state)
            for rc in sample_cfgs:
                self.assertNotEqual(rc.config.get("pid_type"), "flat")
                self.assertIn(rc.config["block_sizes"][0], (64, 128, 256))
                self.assertIn(rc.config["block_sizes"][2], (64, 128))
                if rc.config["block_sizes"][0] == 256:
                    self.assertEqual(rc.config.get("tcgen05_cluster_m"), 2)
            self.assertIn("cute.nvgpu.tcgen05", bk_drop.to_code(sample_cfgs[0]))

            # 4. Registered K bounds excluding (64, 128) match prologue_active
            # yet keep flat allowed so default_config() and a strict user
            # config omitting pid_type both succeed on the flat path.
            bk_reg = cpu_bind(
                _gelu_reg_k_le32,
                (
                    torch.empty((512, 512), dtype=torch.bfloat16),
                    torch.empty((512, 512), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_reg.config_spec.tcgen05.prologue_active)
            self.assertIn("flat", bk_reg.config_spec.allowed_pid_types)
            dc_reg = bk_reg.config_spec.default_config()
            self.assertEqual(dc_reg.config.get("pid_type", "flat"), "flat")
            user_reg: dict[str, object] = {"block_sizes": [128, 128, 32]}
            bk_reg.config_spec.normalize(user_reg, _fix_invalid=False)
            self.assertEqual(user_reg.get("pid_type", "flat"), "flat")

            # 5. Fixed K=64 on non-divisible K=96 matches prologue_active yet
            # keeps flat allowed rather than removing it when no persistent
            # prologue tile can lower.
            bk_fk96 = cpu_bind(
                _gelu_fixed_k64,
                (
                    torch.empty((512, 96), dtype=torch.bfloat16),
                    torch.empty((96, 512), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_fk96.config_spec.tcgen05.prologue_active)
            self.assertIn("flat", bk_fk96.config_spec.allowed_pid_types)

            # 6. Contraction under a device-side if matches prologue_active yet
            # keeps flat allowed so flat configs keep compiling (preserving the
            # KNOWN_GAPS.md device-branch contract without narrowing or widening it).
            bk_if = cpu_bind(
                _gelu_under_device_if,
                (
                    torch.empty((512, 512), dtype=torch.bfloat16),
                    torch.empty((512, 512), dtype=torch.bfloat16),
                    torch.empty((1,), dtype=torch.int32),
                ),
            )
            self.assertTrue(bk_if.config_spec.tcgen05.prologue_active)
            self.assertIn("flat", bk_if.config_spec.allowed_pid_types)
            ast.parse(
                bk_if.to_code(
                    helion.Config(block_sizes=[128, 128, 64], pid_type="flat")
                )
            )

            # 7. Paired-K RoPE prologue with half_k=64 whose registered K range
            # (16, 32) excludes half_k=64 keeps flat allowed.
            bk_pk = cpu_bind(
                _paired_k_reg_le32,
                (
                    torch.empty((1, 512, 1, 2, 64), dtype=torch.bfloat16),
                    torch.empty((512, 64), dtype=torch.bfloat16),
                    torch.empty((512, 64), dtype=torch.bfloat16),
                    torch.empty((1, 1, 2, 64, 512), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_pk.config_spec.tcgen05.prologue_active)
            self.assertTrue(bk_pk.config_spec.tcgen05.prologue_paired_k)
            self.assertIn("flat", bk_pk.config_spec.allowed_pid_types)

    def test_symfloat_scalar_where_elision_tmem_fp32_and_cluster_split_k_codegen(
        self,
    ) -> None:
        """Codegen coverage for SymFloat scalar leaves, where narrow-roundtrip
        elision + transcendental batch capping, fp32 TMA->TMEM-A, and swapped
        decode one-CTA cluster split-K."""

        @helion.kernel(static_shapes=True)
        def _symfloat_bmm(
            p: torch.Tensor,
            dp: torch.Tensor,
            d: torch.Tensor,
            keep: torch.Tensor,
            q: torch.Tensor,
            drop_scale: float,
        ) -> torch.Tensor:
            b, m, k = p.size()
            n = q.size(2)
            out = torch.empty([b, m, n], dtype=p.dtype, device=p.device)
            for tb, tm, tn in hl.tile([b, m, n]):
                acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
                d_row = d[tb, tm].to(torch.float32)[:, :, None]
                for tk in hl.tile(k):
                    pf = p[tb, tm, tk].to(torch.float32)
                    dpf = dp[tb, tm, tk].to(torch.float32)
                    kf = keep[tb, tm, tk]
                    ds = pf * (torch.where(kf, dpf * drop_scale, 0.0) - d_row)
                    acc = torch.baddbmm(acc, ds.to(p.dtype), q[tb, tk, tn])
                out[tb, tm, tn] = acc.to(p.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _softmax_where_pv(
            s: torch.Tensor,
            amax: torch.Tensor,
            ssum: torch.Tensor,
            keep: torch.Tensor,
            v: torch.Tensor,
        ) -> torch.Tensor:
            b, m, k = s.size()
            n = v.size(2)
            out = torch.empty([b, m, n], dtype=s.dtype, device=s.device)
            for tb, tm, tn in hl.tile([b, m, n]):
                acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
                am = amax[tb, tm].to(torch.float32)[:, :, None]
                rcp = (1.0 / ssum[tb, tm].to(torch.float32))[:, :, None]
                for tk in hl.tile(k):
                    e = torch.exp(s[tb, tm, tk].to(torch.float32) - am)
                    p = torch.where(keep[tb, tm, tk], (e * rcp).to(s.dtype), 0.0).to(
                        s.dtype
                    )
                    acc = torch.baddbmm(acc, p, v[tb, tk, tn])
                out[tb, tm, tn] = acc.to(s.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _fp32_cast_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=w.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tn, tk].T)
                out[tm, tn] = acc.to(w.dtype)
            return out

        with gb300_target(), forbid_cuda_work():
            # 1. SymFloat scalar leaf registers and default_config avoids flat
            #    on high-batch narrow shapes (e.g. B=1024, M=128, N=32, K=128).
            bk1 = cpu_bind(
                _symfloat_bmm,
                (
                    torch.empty((1024, 128, 128), dtype=torch.bfloat16),
                    torch.empty((1024, 128, 128), dtype=torch.bfloat16),
                    torch.empty((1024, 128), dtype=torch.float32),
                    torch.empty((1024, 128, 128), dtype=torch.bool),
                    torch.empty((1024, 128, 32), dtype=torch.bfloat16),
                    1.0 / 0.9,
                ),
            )
            self.assertTrue(bk1.config_spec.tcgen05.prologue_active)
            c1_cfg = bk1.config_spec.compiler_seed_configs[0]
            self.assertNotEqual(c1_cfg["pid_type"], "flat")
            c1 = bk1.to_code(c1_cfg)
            ast.parse(c1)
            self.assertIn("cute.nvgpu.tcgen05", c1)

            # 2. Root aten.where narrow roundtrip is elided directly to bf16.
            bk2 = cpu_bind(
                _softmax_where_pv,
                (
                    torch.empty((32, 512, 512), dtype=torch.bfloat16),
                    torch.empty((32, 512), dtype=torch.float32),
                    torch.empty((32, 512), dtype=torch.float32),
                    torch.empty((32, 512, 512), dtype=torch.bool),
                    torch.empty((32, 512, 64), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk2.config_spec.tcgen05.prologue_active)
            c2 = bk2.to_code(_prologue_seed_configs(bk2.config_spec.tcgen05)[0])
            ast.parse(c2)
            self.assertNotIn(").to(cutlass.BFloat16).to(cutlass.Float32)", c2)

            # 3. K-major fp32 cast prologue seeds TMA-fp32 -> TMEM-A.
            bk3 = cpu_bind(
                _fp32_cast_mm,
                (
                    torch.empty((8192, 4096), dtype=torch.float32),
                    torch.empty((512, 4096), dtype=torch.bfloat16),
                ),
            )
            tmem_seeds = [
                s
                for s in bk3.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
            ]
            self.assertTrue(tmem_seeds)
            c3 = bk3.to_code(tmem_seeds[0])
            ast.parse(c3)
            self.assertIn("cute.nvgpu.tcgen05.make_tmem_copy", c3)
            self.assertIn("cutlass.Float32", c3)

            # 4. Swapped decode M=1 fp32 cast seeds 1-CTA cluster split-K.
            bk4 = cpu_bind(
                _fp32_cast_mm,
                (
                    torch.empty((1, 4096), dtype=torch.float32),
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                ),
            )
            skc_seeds = [
                s
                for s in bk4.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_split_k_cluster") is True
            ]
            self.assertTrue(skc_seeds)
            self.assertEqual(skc_seeds[0].config["block_sizes"][0], 8)
            c4 = bk4.to_code(skc_seeds[0])
            ast.parse(c4)
            self.assertIn("st_async_f32x4", c4)
            self.assertIn("cute.logical_divide", c4)

    def test_batched_swapped_decode_and_ragged_n_one_cta_cpu(self) -> None:
        """Batched skinny-M (M=16 & M=1) swap_ab=True inplace prologue and
        batched ragged-N (N=80) 1-CTA side-A prologue CPU codegen."""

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

        with gb300_target(), forbid_cuda_work():
            # 1. Batched skinny-M (M=16 & M=1) swap_ab=True inplace prologue.
            for m_val in (16, 1):
                bk3 = cpu_bind(
                    _batched_softmax_pv,
                    (
                        torch.empty((64, m_val, 512), dtype=torch.bfloat16),
                        torch.empty((64, m_val, 1), dtype=torch.float32),
                        torch.empty((64, m_val, 1), dtype=torch.float32),
                        torch.empty((64, m_val, 1), dtype=torch.bool),
                        torch.empty((64, 512, 128), dtype=torch.bfloat16),
                    ),
                )
                self.assertTrue(bk3.config_spec.tcgen05.swap_ab)
                self.assertEqual(bk3.config_spec.tcgen05.prologue_side, "B")
                dc3 = bk3.config_spec.default_config()
                c3 = bk3.to_code(dc3)
                ast.parse(c3)
                self.assertIn("tcgen05_ab_tma", c3)
                self.assertIn("prologue_raw_full_mbar", c3)

            # Batched prologue with an atomic keeps a flat default (atomics guard).
            @helion.kernel(static_shapes=True)
            def _batched_softmax_pv_atomic(
                s: torch.Tensor,
                amax: torch.Tensor,
                ssum: torch.Tensor,
                keep_mask: torch.Tensor,
                v: torch.Tensor,
                counter: torch.Tensor,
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
                    hl.atomic_add(counter, [0], 1, sem="release")
                return out

            bk3a = cpu_bind(
                _batched_softmax_pv_atomic,
                (
                    torch.empty((16, 16, 256), dtype=torch.bfloat16),
                    torch.empty((16, 16, 1), dtype=torch.float32),
                    torch.empty((16, 16, 1), dtype=torch.float32),
                    torch.empty((16, 16, 1), dtype=torch.bool),
                    torch.empty((16, 256, 128), dtype=torch.bfloat16),
                    torch.empty((1,), dtype=torch.int32),
                ),
            )
            self.assertTrue(bk3a.config_spec.tcgen05.prologue_active)
            self.assertTrue(bk3a.config_spec.tcgen05.kernel_has_atomics)
            dc3a = bk3a.config_spec.default_config()
            self.assertEqual(dc3a.config.get("pid_type", "flat"), "flat")
            ast.parse(bk3a.to_code(dc3a))

            # 4. Batched ragged-N (N=80) 1-CTA side-A prologue keeps cm=1 + 3-D TMA store.
            bk4 = cpu_bind(
                _batched_softmax_pv,
                (
                    torch.empty((512, 128, 128), dtype=torch.bfloat16),
                    torch.empty((512, 128, 1), dtype=torch.float32),
                    torch.empty((512, 128, 1), dtype=torch.float32),
                    torch.empty((512, 128, 1), dtype=torch.bool),
                    torch.empty((512, 128, 80), dtype=torch.bfloat16),
                ),
            )
            pairs4 = ConfigGeneration(bk4.config_spec).seed_flat_config_pairs()
            self.assertTrue(
                any(c.config.get("tcgen05_cluster_m") == 1 for _, c in pairs4)
            )
            c4 = bk4.to_code(bk4.config_spec.default_config())
            ast.parse(c4)
            self.assertIn("tcgen05_ab_tma", c4)
            self.assertIn("tcgen05_d_tma", c4)

    def test_prologue_side_store_codegen_and_rejection(self) -> None:
        """Guarded K-loop side store ``if tile_other.begin == 0: dst[...] = wt``
        matches on both side B and side A, enables persistent 2-CTA tcgen05,
        hoists the zero-tile branch once per K-tile, and rejects non-zero
        conditions, unguarded stores, or views aliasing operands/outputs."""
        from helion._testing.cute_operand_prologue_kernels import k_cast_mm_side_b

        @helion.kernel(static_shapes=True, backend="cute")
        def _side_a_cast_mm(
            x: torch.Tensor, w: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=w.dtype, device=x.device)
            xb = torch.empty([m, k], dtype=w.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    xt = x[tile_m, tile_k].to(w.dtype)
                    if tile_n.begin == 0:
                        xb[tile_m, tile_k] = xt
                    acc = torch.addmm(acc, xt, w[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(w.dtype)
            return out, xb

        @helion.kernel(static_shapes=True, backend="cute")
        def _bad_cond_side_b(
            x: torch.Tensor, w: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            wb = torch.empty([n, k], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    wt = w[tile_n, tile_k].to(x.dtype)
                    if tile_m.begin == 1:
                        wb[tile_n, tile_k] = wt
                    acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out, wb

        @helion.kernel(static_shapes=True, backend="cute")
        def _aliased_view_side_b(
            x: torch.Tensor, w: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            wb = x.view_as(x)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    wt = w[tile_n, tile_k].to(x.dtype)
                    if tile_m.begin == 0:
                        wb[tile_n, tile_k] = wt
                    acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out, wb

        with gb300_target(), forbid_cuda_work():
            x = torch.empty((16384, 4096), dtype=torch.bfloat16)
            w = torch.empty((14336, 4096), dtype=torch.float32)
            bk = cpu_bind(k_cast_mm_side_b, (x, w))
            tc = bk.config_spec.tcgen05
            self.assertTrue(tc.search_enabled)
            self.assertTrue(tc.prologue_active)
            self.assertEqual(tc.prologue_side, "B")
            self.assertEqual(tc.prologue_raw_mode, "ldg")
            self.assertTrue(tc.prologue_has_side_store)
            self.assertFalse(tc.swap_ab)
            dc = bk.config_spec.default_config()
            self.assertEqual(dc.config.get("tcgen05_cluster_m"), 2)
            code = bk.to_code(dc)
            ast.parse(code)
            self.assertIn("wb[", code)
            # The tile_offset_0 == 0 check is hoisted once per K-tile (not per chunk).
            self.assertEqual(code.count("if tile_offset_0 == cutlass.Int32(0):"), 1)

            # A-side guarded side store must never admit TMEM-A (which would drop it).
            xa = torch.empty((512, 512), dtype=torch.float32)
            wa = torch.empty((512, 512), dtype=torch.bfloat16)
            bk_a = cpu_bind(_side_a_cast_mm, (xa, wa))
            tc_a = bk_a.config_spec.tcgen05
            self.assertTrue(tc_a.search_enabled)
            self.assertTrue(tc_a.prologue_active)
            self.assertEqual(tc_a.prologue_side, "A")
            self.assertTrue(tc_a.prologue_has_side_store)
            code_a = bk_a.to_code(bk_a.config_spec.default_config())
            ast.parse(code_a)
            self.assertIn("xb[", code_a)
            self.assertEqual(code_a.count("if tile_offset_1 == cutlass.Int32(0):"), 1)

            # Non-zero condition and aliased views are cleanly rejected (both
            # side B and side A, where root_node itself feeds the escaping store).
            bk_bad = cpu_bind(_bad_cond_side_b, (x, w))
            self.assertFalse(bk_bad.config_spec.tcgen05.prologue_active)

            @helion.kernel(static_shapes=True, backend="cute")
            def _bad_cond_side_a(
                xf: torch.Tensor, wb_in: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                m, k = xf.size()
                _, n = wb_in.size()
                out = torch.empty([m, n], dtype=wb_in.dtype, device=xf.device)
                xb = torch.empty([m, k], dtype=wb_in.dtype, device=xf.device)
                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        xt = xf[tile_m, tile_k].to(wb_in.dtype)
                        if tile_n.begin == 1:
                            xb[tile_m, tile_k] = xt
                        acc = torch.addmm(acc, xt, wb_in[tile_k, tile_n])
                    out[tile_m, tile_n] = acc.to(wb_in.dtype)
                return out, xb

            @helion.kernel(static_shapes=True, backend="cute")
            def _unguarded_store_side_a(
                xf: torch.Tensor, wb_in: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                m, k = xf.size()
                _, n = wb_in.size()
                out = torch.empty([m, n], dtype=wb_in.dtype, device=xf.device)
                xb = torch.empty([m, k], dtype=wb_in.dtype, device=xf.device)
                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        xt = xf[tile_m, tile_k].to(wb_in.dtype)
                        xb[tile_m, tile_k] = xt
                        acc = torch.addmm(acc, xt, wb_in[tile_k, tile_n])
                    out[tile_m, tile_n] = acc.to(wb_in.dtype)
                return out, xb

            self.assertFalse(
                cpu_bind(_bad_cond_side_a, (xa, wa)).config_spec.tcgen05.prologue_active
            )
            self.assertFalse(
                cpu_bind(
                    _unguarded_store_side_a, (xa, wa)
                ).config_spec.tcgen05.prologue_active
            )

            xs = torch.empty((128, 128), dtype=torch.bfloat16)
            ws = torch.empty((128, 128), dtype=torch.float32)
            bk_alias = cpu_bind(_aliased_view_side_b, (xs, ws))
            self.assertFalse(bk_alias.config_spec.tcgen05.prologue_active)

    def test_prologue_outer_shared_loop_packed_int4_align_and_cluster_splitk_cap(
        self,
    ) -> None:
        """Regression checks for:
        1. Outer MN vector shared with a second loop in the same tile stays
           materialized (not suppressed by the prologue of the first loop);
        2. 1-byte-offset packed-int4 weights decline the Uint32 LDG prologue;
        3. Cluster split-K prologue stage cap accounts for the DSMEM exchange
           buffer in _normalize_prologue_config."""

        @helion.kernel(static_shapes=True, backend="cute")
        def _shared_mn_two_loops(
            a: torch.Tensor,
            b: torch.Tensor,
            scale: torch.Tensor,
            extra: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = a.size()
            _, n = b.size()
            out = torch.empty([m, n], dtype=a.dtype, device=a.device)
            red = torch.empty([m, k], dtype=a.dtype, device=a.device)
            for tm, tn in hl.tile([m, n]):
                sc = scale[tm]
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(
                        acc, (a[tm, tk] * sc[:, None]).to(a.dtype), b[tk, tn]
                    )
                out[tm, tn] = acc.to(a.dtype)
                for tk2 in hl.tile(k):
                    red[tm, tk2] = (extra[tm, tk2] * sc[:, None]).to(a.dtype)
            return out, red

        with forbid_cuda_work(), gb300_target():
            # 1. Shared outer MN load feeding a second loop stays unsuppressed
            # (not in prologue.owned_outer_nodes).
            a = torch.empty((256, 256), dtype=torch.bfloat16)
            b = torch.empty((256, 256), dtype=torch.bfloat16)
            sc = torch.empty((256,), dtype=torch.bfloat16)
            ex = torch.empty((256, 256), dtype=torch.bfloat16)
            bk_sh = cpu_bind(_shared_mn_two_loops, (a, b, sc, ex))
            # The search does not offer it: no tcgen05 config has elements for
            # red[tm, tk2] beside the matmul.
            self.assertFalse(bk_sh.config_spec.tcgen05.search_enabled)
            dir_sh = bk_sh.host_function.device_ir
            with bk_sh._env, bk_sh.host_function:
                addmms = [
                    n
                    for g in dir_sh.graphs
                    for n in g.graph.nodes
                    if n.target is torch.ops.aten.addmm.default
                ]
                self.assertEqual(len(addmms), 1)
                cand_sh = analyze_cute_mma_node(addmms[0], device_ir=dir_sh)
                assert cand_sh is not None and cand_sh.operands.prologue is not None
                self.assertEqual(
                    cand_sh.operands.prologue.owned_outer_nodes, frozenset()
                )

            # 2. 1-byte-offset packed-int4 weights decline the Uint32 LDG path,
            # while 4-byte-aligned (non-16B-aligned) weights admit LDG at bind
            # and emit valid codegen.
            n_i4, k_i4 = 256, 256
            w_raw = torch.randint(0, 256, (n_i4, k_i4 // 2 + 4), dtype=torch.uint8)[
                :, 1 : 1 + k_i4 // 2
            ].t()
            self.assertNotEqual(w_raw.data_ptr() % 4, 0)
            bk_i4 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((256, k_i4), dtype=torch.bfloat16),
                    w_raw,
                    torch.empty((k_i4 // 64, n_i4), dtype=torch.bfloat16),
                ),
            )
            self.assertFalse(bk_i4.config_spec.tcgen05.prologue_active)

            w_4b = torch.randint(0, 256, (n_i4, k_i4 // 2 + 8), dtype=torch.uint8)[
                :, 4 : 4 + k_i4 // 2
            ].t()
            self.assertEqual(w_4b.data_ptr() % 4, 0)
            self.assertNotEqual(w_4b.data_ptr() % 16, 0)
            bk_i4_ok = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((256, k_i4), dtype=torch.bfloat16),
                    w_4b,
                    torch.empty((k_i4 // 64, n_i4), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_i4_ok.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_i4_ok.config_spec.tcgen05.prologue_raw_mode, "ldg")
            ast.parse(bk_i4_ok.to_code(bk_i4_ok.config_spec.default_config()))

            # 3. Cluster split-K prologue stage cap includes the DSMEM buffer.
            bk_csk = cpu_bind(
                k_gelu_a,
                (
                    torch.empty((128, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 128), dtype=torch.bfloat16),
                ),
            )
            st_csk = bk_csk.config_spec.tcgen05
            cap_no_csk = smem.max_ab_stages_that_fit(
                st_csk, bm=128, bn=128, bk=64, cluster_m=1, cluster_n=1
            )
            cap_with_csk = smem.max_ab_stages_that_fit(
                st_csk,
                bm=128,
                bn=128,
                bk=64,
                cluster_m=1,
                cluster_n=1,
                split_k_cluster_splits=2,
            )
            self.assertLessEqual(cap_with_csk, cap_no_csk)
            cfg_csk = dict(bk_csk.config_spec.default_config().config)
            cfg_csk.update(
                {
                    "block_sizes": [128, 128, 64],
                    "pid_type": "persistent_blocked",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_split_k": 2,
                    "tcgen05_split_k_cluster": True,
                    "tcgen05_ab_stages": cap_with_csk + 1,
                }
            )
            with self.assertRaises(InvalidConfig):
                bk_csk.config_spec.normalize(dict(cfg_csk), _fix_invalid=False)
            rep_csk = dict(cfg_csk)
            bk_csk.config_spec.normalize(rep_csk, _fix_invalid=True)
            self.assertLessEqual(rep_csk["tcgen05_ab_stages"], cap_with_csk)

    def test_mn_major_inplace_sw128_and_2cta_splitk_cpu(
        self,
    ) -> None:
        """CPU codegen + seed + repair checks for MN-major in-place SW128
        (MajorMode.MN) operand-A prologue with aligned MN-major compact_tma
        bool (zero-when-true and zero-when-false PTX fast paths) and sw128
        bf16 side-2D leaves, 2-CTA workspace split-K seeds, skinny-M swap_ab
        preservation, swapped tile declaration order in repair, and clean
        compact_tma fallback when 1-D MN vectors are present."""

        @helion.kernel(static_shapes=True)
        def _mn_with_vec(
            dy: torch.Tensor, scale: torch.Tensor, h: torch.Tensor
        ) -> torch.Tensor:
            k, m = dy.size()
            _, n = h.size()
            out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
            for tm, tn in hl.tile([m, n]):
                sc = scale[tm]
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    a = (dy[tk, tm] * sc[None, :]).to(dy.dtype).t()
                    acc = torch.addmm(acc, a, h[tk, tn])
                out[tm, tn] = acc.to(dy.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _mn_relu_skinny_a_nk_b(dy: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            k, m = dy.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    a = torch.relu(dy[tk, tm]).t()
                    acc = torch.addmm(acc, a, w[tn, tk].t())
                out[tm, tn] = acc.to(dy.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _mn_pinned_n512_splitk(
            dy: torch.Tensor, mask: torch.Tensor, h: torch.Tensor
        ) -> torch.Tensor:
            k, m = dy.size()
            _, n = h.size()
            out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
            for tm, tn in hl.tile([m, n], block_size=[None, 512]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    a = torch.where(mask[tk, tm], 0.0, dy[tk, tm]).to(dy.dtype).t()
                    acc = torch.addmm(acc, a, h[tk, tn])
                out[tm, tn] = acc.to(dy.dtype)
            return out

        with forbid_cuda_work(), gb300_target():
            # 1a. Large streaming decode (1x4096x4096 fp32 W = 64 MB):
            # 256-col TMEM-A + L2::evict_first + sk=8 ab in (2, 3) seeds.
            bk_big = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.float32),
                ),
            )
            sk8_seeds = [
                s
                for s in bk_big.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
                and s.config.get("tcgen05_split_k") == 8
                and s.config.get("tcgen05_ab_stages") in (2, 3)
            ]
            self.assertTrue(sk8_seeds)
            code_big = bk_big.to_code(sk8_seeds[0])
            ast.parse(code_big)
            self.assertIn("tcgen05_acc_tmem_cols = 256", code_big)
            self.assertIn(f"cache_policy=cutlass.Int64({0x12F0000000000000})", code_big)

            # 1b. Small decode (1x256x256 fp32 W = 256 KB < 16 MB):
            # 256-col TMEM-A still applies, L2::evict_first stays off.
            bk_small = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((1, 256), dtype=torch.bfloat16),
                    torch.empty((256, 256), dtype=torch.float32),
                ),
            )
            tmem_small = next(
                s
                for s in bk_small.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
            )
            code_small = bk_small.to_code(tmem_small)
            ast.parse(code_small)
            self.assertIn("tcgen05_acc_tmem_cols = 256", code_small)
            self.assertNotIn("cache_policy=", code_small)

            # 2a. MN-major in-place SW128 + bool compact_tma (zero_when_true) +
            # 2-CTA [128, 256] split_k=2 seed.
            bk_zt = cpu_bind(
                k_mn_mask_zero_true,
                (
                    torch.empty((8192, 2048), dtype=torch.bfloat16),
                    torch.empty((8192, 2048), dtype=torch.bool),
                    torch.empty((8192, 512), dtype=torch.bfloat16),
                ),
            )
            tc_zt = bk_zt.config_spec.tcgen05
            self.assertTrue(tc_zt.prologue_active)
            self.assertEqual(tc_zt.prologue_raw_mode, "inplace")
            self.assertTrue(tc_zt.prologue_is_mn_major)
            self.assertEqual(tc_zt.prologue_side_2d_modes, ("compact_tma",))
            sk2_2cta = [
                s
                for s in bk_zt.config_spec.compiler_seed_configs
                if s.config.get("block_sizes") == [128, 256, 64]
                and s.config.get("tcgen05_cta_group") == "two"
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_split_k") == 2
            ]
            self.assertTrue(sk2_2cta)
            code_zt = bk_zt.to_code(sk2_2cta[0])
            ast.parse(code_zt)
            self.assertIn("OperandMajorMode.MN", code_zt)
            self.assertIn("_cute_lds_v2_b32", code_zt)
            self.assertIn("_cute_mask_bool_zero_true_u4_b16", code_zt)

            # 2b. zero_when_false variant uses mask_bool_zero_false_u4_b16.
            bk_zf = cpu_bind(
                k_mn_mask_zero_false,
                (
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                    torch.empty((2048, 512), dtype=torch.bool),
                    torch.empty((2048, 256), dtype=torch.bfloat16),
                ),
            )
            code_zf = bk_zf.to_code(bk_zf.config_spec.compiler_seed_configs[0])
            ast.parse(code_zf)
            self.assertIn("_cute_mask_bool_zero_false_u4_b16", code_zf)

            # 2c. Aligned MN-major bf16 side-2D selects sw128 beside inplace,
            # and refuses TMEM-A both on the search surface and in normalize().
            bk_sw = cpu_bind(
                k_mn_mul_sw128,
                (
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                    torch.empty((2048, 256), dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(bk_sw.config_spec.tcgen05.prologue_raw_mode, "inplace")
            self.assertEqual(
                bk_sw.config_spec.tcgen05.prologue_side_2d_modes, ("sw128",)
            )
            code_sw = bk_sw.to_code(bk_sw.config_spec.compiler_seed_configs[0])
            ast.parse(code_sw)
            self.assertIn("OperandMajorMode.MN", code_sw)
            self.assertNotIn(
                "tcgen05_a_source",
                tc_surface.optional_fragments(
                    bk_sw.config_spec.tcgen05, for_search=True
                ),
            )
            self.assertFalse(
                any(
                    s.config.get("tcgen05_a_source") == "tmem"
                    for s in bk_sw.config_spec.compiler_seed_configs
                )
            )
            bad_tmem_sw = dict(bk_sw.config_spec.compiler_seed_configs[0].config)
            bad_tmem_sw["tcgen05_a_source"] = "tmem"
            with self.assertRaises(InvalidConfig):
                bk_sw.config_spec.normalize(dict(bad_tmem_sw), _fix_invalid=False)
            bk_sw.config_spec.normalize(bad_tmem_sw, _fix_invalid=True)
            self.assertEqual(bad_tmem_sw["tcgen05_a_source"], "smem")

            # 2d. Skinny-M (M=16) MN-major bf16 A stays compact_tma so swap_ab
            # stays enabled and emits tcgen05.
            bk_skm = cpu_bind(
                _mn_relu_skinny_a_nk_b,
                (
                    torch.empty((2048, 16), dtype=torch.bfloat16),
                    torch.empty((2048, 2048), dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(
                bk_skm.config_spec.tcgen05.prologue_raw_mode, "compact_tma"
            )
            self.assertTrue(bk_skm.config_spec.tcgen05.swap_ab)
            code_skm = bk_skm.to_code(bk_skm.config_spec.compiler_seed_configs[0])
            ast.parse(code_skm)
            self.assertIn("cute.nvgpu.tcgen05", code_skm)

            # 2e. N-first block-id order (matmul_block_ids=(1, 0, 2)) resolves
            # bm/bn via _matmul_config_view rather than fixed block_sizes[0]/[1]:
            # raw [256, 128, 64] on M=384, N=256 (BM=128, BN=256) admits 2-CTA
            # split_k=2, while raw [512, 256, 64] on M=512, N=512 (BN=512 wide_n)
            # refuses it; pinned-N block_size=[None, 512] also binds cleanly.
            st_zt = bk_zt.config_spec.tcgen05
            orig_ids = st_zt.matmul_block_ids
            orig_ext = st_zt.matmul_compile_time_static_extents
            try:
                st_zt.matmul_block_ids = (1, 0, 2)
                st_zt.matmul_compile_time_static_extents = (384, 256, 8192)
                nf_ok = dict(sk2_2cta[0].config)
                nf_ok["block_sizes"] = [256, 128, 64]
                bk_zt.config_spec.normalize(nf_ok, _fix_invalid=False)
                self.assertEqual(nf_ok["tcgen05_split_k"], 2)

                st_zt.matmul_compile_time_static_extents = (512, 512, 8192)
                nf_wide = dict(sk2_2cta[0].config)
                nf_wide.update(
                    {
                        "block_sizes": [512, 256, 64],
                        "tcgen05_cta_group": "auto",
                        "tcgen05_ab_stages": 3,
                    }
                )
                with self.assertRaises(helion.exc.InvalidConfig):
                    bk_zt.config_spec.normalize(dict(nf_wide), _fix_invalid=False)
                bk_zt.config_spec.normalize(nf_wide, _fix_invalid=True)
                self.assertEqual(nf_wide.get("tcgen05_split_k", 1), 1)
            finally:
                st_zt.matmul_block_ids = orig_ids
                st_zt.matmul_compile_time_static_extents = orig_ext

            bk_n512 = cpu_bind(
                _mn_pinned_n512_splitk,
                (
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                    torch.empty((2048, 512), dtype=torch.bool),
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_n512.config_spec.tcgen05.prologue_active)

            # 2f. MN-major prologue with 1-D MN vector cleanly stays compact_tma.
            bk_vec = cpu_bind(
                _mn_with_vec,
                (
                    torch.empty((2048, 512), dtype=torch.bfloat16),
                    torch.empty((512,), dtype=torch.bfloat16),
                    torch.empty((2048, 256), dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(
                bk_vec.config_spec.tcgen05.prologue_raw_mode, "compact_tma"
            )

    def test_prologue_soundness_and_normalizer_guards_cpu(self) -> None:
        """CPU regression coverage for operand-prologue soundness and config repair:
        1. Seeded accumulator + hoisted MN vector declines prologue (no 0.0 suppression);
        2. Misaligned base input takes ldg rather than inplace TensorMap;
        3. Fixed-K group_k smaller than block_size declines group-scale prologue;
        4. Runtime int scalar without proven int32 bounds declines prologue;
        5. Paired-K stage cap prices effective bk (2 * half_k);
        6. Explicit pid_type="xyz" bypasses persistent prologue normalization;
        7. cluster_n=2 on paired-K / dual-AB and cluster_m=4 are refused/repaired;
        8. Asymmetric nibble DAG referencing lo in both halves declines isomorphism."""
        bf = torch.bfloat16
        with forbid_cuda_work(), gb300_target():
            # 1. Seeded accumulator with hoisted MN vector declines prologue.
            @helion.kernel(static_shapes=True, backend="cute")
            def _seeded_rmsnorm_a(
                x: torch.Tensor,
                rstd: torch.Tensor,
                w: torch.Tensor,
                bias: torch.Tensor,
            ) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    rs = rstd[tm].to(torch.float32)
                    acc = bias[tm, tn].to(torch.float32)
                    for tk in hl.tile(k):
                        a = (x[tm, tk].to(torch.float32) * rs[:, None]).to(x.dtype)
                        acc = torch.addmm(acc, a, w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                return out

            bk_seed = cpu_bind(
                _seeded_rmsnorm_a,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512,), dtype=torch.float32),
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=torch.float32),
                ),
            )
            self.assertFalse(bk_seed.config_spec.tcgen05.prologue_active)

            # 2. Misaligned base input slice takes ldg (never inplace TMA).
            @helion.kernel(
                static_shapes=True,
                backend="cute",
                cute_stage_unaligned_operands=False,
            )
            def _relu_no_stage(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, torch.relu(x[tm, tk]), w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                return out

            x_mis = torch.empty((1024, 520), dtype=bf)[:, 1:513]
            bk_mis = cpu_bind(
                _relu_no_stage, (x_mis, torch.empty((512, 512), dtype=bf))
            )
            self.assertTrue(bk_mis.config_spec.tcgen05.prologue_active)
            self.assertEqual(bk_mis.config_spec.tcgen05.prologue_raw_mode, "ldg")

            # 3. Fixed-K group_k=64 smaller than block_size=128 declines prologue.
            @helion.kernel(static_shapes=True, backend="cute")
            def _small_group_fixed_k(
                x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
            ) -> torch.Tensor:
                m, k = x.size()
                n, _ = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k, block_size=128):
                        sc = s[tn, tk.begin // 64].to(torch.float32)
                        wt = (w[tn, tk].to(torch.float32) * sc[:, None]).to(x.dtype)
                        acc = torch.addmm(acc, x[tm, tk], wt.T)
                    out[tm, tn] = acc.to(x.dtype)
                return out

            bk_sg = cpu_bind(
                _small_group_fixed_k,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=torch.int8),
                    torch.empty((512, 8), dtype=bf),
                ),
            )
            self.assertFalse(bk_sg.config_spec.tcgen05.prologue_active)

            # 1b. Non-multiple-of-256 M on 2-CTA k_softmax_pv_a never falls back
            # to a scalar K loop reading zeroed hoisted outer nodes.
            bk_spv = cpu_bind(
                k_softmax_pv_a,
                (
                    torch.empty((4, 320, 512), dtype=bf),
                    torch.empty((4, 320, 1), dtype=torch.float32),
                    torch.empty((4, 320, 1), dtype=torch.float32),
                    torch.empty((4, 320, 1), dtype=torch.bool),
                    torch.empty((4, 512, 512), dtype=bf),
                ),
            )
            bad_2cta_cfg = helion.Config(
                block_sizes=[1, 256, 256, 64],
                pid_type="persistent_blocked",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
            )
            try:
                spv_code = bk_spv.to_code(bad_2cta_cfg)
            except (helion.exc.BackendUnsupported, helion.exc.InvalidConfig):
                pass
            else:
                # If lowering succeeded without prologue, hoisted mx/rcp loads
                # must remain materialized (not zeroed to cutlass.Float32(0.0)).
                self.assertIn("cute.nvgpu.tcgen05", spv_code)

            # 4. Runtime int64 scalar without proven int32 range declines prologue
            # (static_shapes=True keeps tensor extents static while threshold: int
            # is an unbacked SymInt; control with literal int fuses).
            @helion.kernel(static_shapes=True, backend="cute")
            def _runtime_int64_scalar(
                x: torch.Tensor, w: torch.Tensor, threshold: int
            ) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        a = x[tm, tk]
                        af = torch.where(a.to(torch.float32) < threshold, a, 0)
                        acc = torch.addmm(acc, af, w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                return out

            @helion.kernel(static_shapes=True, backend="cute")
            def _literal_int_scalar(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        a = x[tm, tk]
                        af = torch.where(a.to(torch.float32) < 5, a, 0)
                        acc = torch.addmm(acc, af, w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                return out

            bk_lit = cpu_bind(
                _literal_int_scalar,
                (torch.empty((512, 512), dtype=bf), torch.empty((512, 512), dtype=bf)),
            )
            self.assertTrue(bk_lit.config_spec.tcgen05.prologue_active)

            bk_i64 = cpu_bind(
                _runtime_int64_scalar,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=bf),
                    (1 << 32) + 1,
                ),
            )
            self.assertFalse(bk_i64.config_spec.tcgen05.prologue_active)

            # 5 & 7. Paired-K stage cap uses eff_bk = 2 * half_k on a valid 1-CTA
            # 128x128 tile (ab_stages=2 passes, ab_stages=6 fails SMEM cap & clamps
            # <= 3 under fix_invalid=True) and rejects cluster_n=2 / cluster_m=4.
            bk_pk = cpu_bind(
                k_paired_k_rope_qk,
                (
                    torch.empty((8, 512, 16, 128), dtype=bf),
                    torch.empty((512, 64), dtype=bf),
                    torch.empty((512, 64), dtype=bf),
                    torch.empty((8 * 16, 128, 512), dtype=bf),
                ),
            )
            self.assertTrue(bk_pk.config_spec.tcgen05.prologue_paired_k)
            pk_seed = dict(bk_pk.config_spec.compiler_seed_configs[0].config)
            pk_1cta_bs = [128, 128, 64]
            pk_ok_ab = helion.Config(
                **{
                    **pk_seed,
                    "block_sizes": list(pk_1cta_bs),
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": 2,
                }
            )
            bk_pk.config_spec.normalize(pk_ok_ab)
            self.assertEqual(pk_ok_ab.config.get("tcgen05_ab_stages"), 2)
            pk_over_ab = helion.Config(
                **{
                    **pk_seed,
                    "block_sizes": list(pk_1cta_bs),
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": 6,
                }
            )
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig, r"tcgen05_ab_stages|SMEM|stage"
            ):
                bk_pk.config_spec.normalize(pk_over_ab)
            pk_over_fix = {
                **pk_seed,
                "block_sizes": list(pk_1cta_bs),
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 6,
            }
            repair._normalize_prologue_config(
                bk_pk.config_spec.tcgen05, pk_over_fix, fix_invalid=True
            )
            self.assertLessEqual(pk_over_fix["tcgen05_ab_stages"], 3)
            pk_cn2 = helion.Config(
                **{**pk_seed, "tcgen05_cluster_m": 2, "tcgen05_cluster_n": 2}
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk_pk.config_spec.normalize(pk_cn2)
            pk_cm4 = helion.Config(
                **{**pk_seed, "tcgen05_cluster_m": 4, "tcgen05_cluster_n": 1}
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk_pk.config_spec.normalize(pk_cm4)
            pk_cn2_fix = dict(pk_seed, tcgen05_cluster_m=2, tcgen05_cluster_n=2)
            repair._normalize_prologue_config(
                bk_pk.config_spec.tcgen05, pk_cn2_fix, fix_invalid=True
            )
            self.assertEqual(pk_cn2_fix.get("tcgen05_cluster_n"), 1)

            # 6. Single-root atomic prologue kernel keeps explicit pid_type="xyz" unblocked.
            @helion.kernel(static_shapes=True, backend="cute")
            def _atomic_relu(
                x: torch.Tensor, w: torch.Tensor, counter: torch.Tensor
            ) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, torch.relu(x[tm, tk]), w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                    hl.atomic_add(counter, [0], 1)
                return out

            bk_at = cpu_bind(
                _atomic_relu,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=bf),
                    torch.zeros((1,), dtype=torch.int32),
                ),
            )
            self.assertTrue(bk_at.config_spec.tcgen05.prologue_active)
            xyz_cfg = helion.Config(block_sizes=[64, 64, 32], pid_type="xyz")
            bk_at.config_spec.normalize(xyz_cfg)
            self.assertEqual(xyz_cfg.config.get("pid_type"), "xyz")

            # 6b. Multi-root kernel declines operand prologue at both bind and codegen.
            @helion.kernel(static_shapes=True, backend="cute")
            def _multi_root_relu(
                x: torch.Tensor, w: torch.Tensor, y: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                z = torch.empty_like(y)
                for ti in hl.tile(y.size(0)):
                    z[ti] = y[ti] + 1.0
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, torch.relu(x[tm, tk]), w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                return out, z

            bk_mr = cpu_bind(
                _multi_root_relu,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512,), dtype=bf),
                ),
            )
            self.assertFalse(bk_mr.config_spec.tcgen05.prologue_active)
            mr_code = bk_mr.to_code(
                helion.Config(
                    block_sizes=[64, 128, 128, 64], pid_type="persistent_blocked"
                )
            )
            ast.parse(mr_code)
            self.assertNotIn("prologue_raw_full_mbar", mr_code)

            # 6c. Single-root kernel with a rolled root reduction (two RootGraphInfo
            # descriptors after build_codegen_graphs) keeps the operand prologue of
            # its candidate.  The search does not offer it: no tcgen05 config has
            # rows for row_sum[tm] = rs beside the matmul.
            @helion.kernel(static_shapes=True, backend="cute")
            def _rolled_root_relu(
                x: torch.Tensor, w: torch.Tensor, aux: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                row_sum = torch.empty([m], dtype=torch.float32, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    rs = aux[tm, :].to(torch.float32).sum(-1)
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk in hl.tile(k):
                        acc = torch.addmm(acc, torch.relu(x[tm, tk]), w[tk, tn])
                    out[tm, tn] = acc.to(x.dtype)
                    row_sum[tm] = rs
                return out, row_sum

            bk_rr = cpu_bind(
                _rolled_root_relu,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((512, 2048), dtype=bf),
                ),
            )
            self.assertFalse(bk_rr.config_spec.tcgen05.search_enabled)
            self.assertFalse(bk_rr.config_spec.tcgen05.multi_root_kernel)
            self.assertNotIn(
                "cute.gemm(", bk_rr.to_code(bk_rr.config_spec.default_config())
            )
            with bk_rr.env, bk_rr.host_function:
                rolled_graphs = bk_rr.host_function.device_ir.build_codegen_graphs(
                    helion.Config(
                        block_sizes=[128, 128, 64],
                        reduction_loops=[64],
                        pid_type="persistent_blocked",
                    )
                )
                self.assertGreaterEqual(
                    sum(isinstance(g, RootGraphInfo) for g in rolled_graphs), 2
                )
                addmm_nodes = [
                    n
                    for gi in rolled_graphs
                    for n in gi.graph.nodes
                    if n.op == "call_function"
                    and n.target is torch.ops.aten.addmm.default
                ]
                self.assertEqual(len(addmm_nodes), 1)
                rr_cand = analyze_cute_mma_node(addmm_nodes[0], graphs=rolled_graphs)
                self.assertIsNotNone(rr_cand)
                assert rr_cand is not None
                self.assertIsNotNone(rr_cand.operands.prologue)

            # 8. Asymmetric packed-int4 DAG referencing lo in both halves declines isomorphism.
            @helion.kernel(static_shapes=True, backend="cute")
            def _asym_nibble_mm(
                x: torch.Tensor, wq: torch.Tensor, s: torch.Tensor
            ) -> torch.Tensor:
                m, k = x.size()
                k_half, n = wq.size()
                g = k // s.size(0)
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    for tk_p in hl.tile(k_half, block_size=g // 2):
                        kb = tk_p.begin * 2
                        xb = x[tm, kb : kb + g]
                        wb = wq[tk_p, tn]
                        lo = (wb & 0xF).to(torch.float32)
                        hi = (wb >> 4).to(torch.float32)
                        sc = s[tk_p.id, tn].to(torch.float32)
                        lo_o = (lo - lo) * sc[None, :]
                        hi_o = (hi - lo) * sc[None, :]
                        wu = torch.stack([lo_o, hi_o], dim=1).reshape(
                            [tk_p.block_size * 2, tn.block_size]
                        )
                        acc = torch.addmm(acc, xb, wu.to(x.dtype))
                    out[tm, tn] = acc.to(x.dtype)
                return out

            bk_asym = cpu_bind(
                _asym_nibble_mm,
                (
                    torch.empty((512, 512), dtype=bf),
                    torch.empty((256, 512), dtype=torch.uint8),
                    torch.empty((4, 512), dtype=bf),
                ),
            )
            self.assertFalse(bk_asym.config_spec.tcgen05.prologue_active)

    def test_compact_tma_tmem_a_and_swapped_tmem_splitk_cpu(self) -> None:
        """CPU codegen + ConfigGeneration seed-survival checks for:
        1. K-major compact_tma (int8 -> bf16) -> TMEM-A + CLC survival;
        2. Swapped decode (M=16) and B-side widening (M=128) fp32 -> bf16
           TMEM-A + 1-CTA cluster split-K (M=48/96 stay plain, not stranded)."""

        @helion.kernel(static_shapes=True)
        def _int8_cast_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=w.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tk, tn])
                out[tm, tn] = acc.to(w.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _weight_cast_nk(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).T)
                out[tm, tn] = acc.to(x.dtype)
            return out

        with gb300_target():
            # 1. K-major compact_tma (int8 -> bf16) -> TMEM-A + CLC seed survival.
            bk1 = cpu_bind(
                _int8_cast_mm,
                (
                    torch.empty((8192, 4096), dtype=torch.int8),
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                ),
            )
            pairs1 = ConfigGeneration(bk1.config_spec).seed_flat_config_pairs()
            clc_tmem1 = [
                c
                for _, c in pairs1
                if c.config.get("tcgen05_a_source") == "tmem"
                and c.config.get("tcgen05_persistence_model") == "clc_persistent"
            ]
            self.assertTrue(clc_tmem1)
            c1 = bk1.to_code(clc_tmem1[0])
            ast.parse(c1)
            self.assertIn("alloc_smem(cutlass.Int8", c1)
            self.assertIn("cute.nvgpu.tcgen05.make_tmem_copy", c1)
            self.assertIn("tcgen05_tmem_a_pipe", c1)

            # 2. Swapped M=16 & B-side widening M in (64, 128) fp32 -> bf16 TMEM-A + cluster split-K.
            for m_val, k_val, max_ab in ((16, 4096, 6), (64, 4096, 4), (128, 4096, 3)):
                bk2 = cpu_bind(
                    _weight_cast_nk,
                    (
                        torch.empty((m_val, k_val), dtype=torch.bfloat16),
                        torch.empty((4096, k_val), dtype=torch.float32),
                    ),
                )
                self.assertTrue(bk2.config_spec.tcgen05.swap_ab)
                dc2 = bk2.config_spec.default_config()
                self.assertEqual(dc2.config.get("tcgen05_a_source"), "tmem")
                self.assertTrue(dc2.config.get("tcgen05_split_k_cluster"))
                self.assertLessEqual(dc2.config["tcgen05_ab_stages"], max_ab)
                c2 = bk2.to_code(dc2)
                ast.parse(c2)
                self.assertIn("if _ta_kt > tcgen05_split_k_tile_begin:", c2)
                self.assertIn("cute.nvgpu.tcgen05.make_tmem_copy", c2)
            # Non-power-of-two M in (33..127) (e.g. M=48, M=96) stays unswapped.
            for m_plain in (48, 96):
                bk2p = cpu_bind(
                    _weight_cast_nk,
                    (
                        torch.empty((m_plain, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                    ),
                )
                self.assertFalse(bk2p.config_spec.tcgen05.swap_ab)
            # Rank-2 row-major B keeps plain orientation (M-major swapped A is batched-only).
            bk2r = cpu_bind(
                k_gelu_a,
                (
                    torch.empty((16, 2048), dtype=torch.bfloat16),
                    torch.empty((2048, 2048), dtype=torch.bfloat16),
                ),
            )
            self.assertFalse(bk2r.config_spec.tcgen05.swap_ab)

            # 5. MN-major 8-bit compact_tma (int8 chan_kn decode) lowers to
            #    SW128 TMA + ldmatrix.m16n16.x2.trans.b8 -> tcgen05.st.16x256b.x2
            #    with bit-exact bf16 scale multiply in TMEM-A.
            @helion.kernel(static_shapes=True)
            def _mn8_chan_kn(
                x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
            ) -> torch.Tensor:
                m, k = x.size()
                _, n = w.size()
                out = torch.empty([m, n], dtype=x.dtype, device=x.device)
                for tm, tn in hl.tile([m, n]):
                    acc = hl.zeros([tm, tn], dtype=torch.float32)
                    sc = s[tn].to(torch.float32)
                    for tk in hl.tile(k):
                        wt = (w[tk, tn].to(torch.float32) * sc[None, :]).to(x.dtype)
                        acc = torch.addmm(acc, x[tm, tk], wt)
                    out[tm, tn] = acc.to(x.dtype)
                return out

            bk5 = cpu_bind(
                _mn8_chan_kn,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 14336), dtype=torch.int8),
                    torch.empty((14336,), dtype=torch.bfloat16),
                ),
            )
            tmem5 = [
                s
                for s in bk5.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
            ]
            self.assertTrue(tmem5)
            c5 = bk5.to_code(tmem5[0])
            ast.parse(c5)
            self.assertIn("_cute_ldsm_x2_trans_b8", c5)
            self.assertIn("_cute_tmem_st_16x256b_x2", c5)
            self.assertIn("_cute_i8x4_word_to_bf16x4", c5)
            # Verify 8-transform-warp MN-major 8-bit TMEM-A seed compiles cleanly.
            tmem5_xw8 = [
                s for s in tmem5 if s.config.get("tcgen05_prologue_xform_warps") == 8
            ]
            self.assertTrue(tmem5_xw8)
            c5_xw8 = bk5.to_code(tmem5_xw8[0])
            ast.parse(c5_xw8)
            self.assertIn("tcgen05_prologue_xform_step = cutlass.Int32(0)", c5_xw8)
            self.assertIn("_cute_ldsm_x2_trans_b8", c5_xw8)

    def test_group_scale_tmem_a_mn_decode_and_prefill_swap_cpu(self) -> None:
        """CPU codegen + ConfigGeneration checks for:
        1. MN-major compact_tma M=64 B-side swap_ab -> TMEM-A + cluster split-K
           (while fp16 MN-major M=64/1024 and fp16 MMA stay off MN-major TMEM-A,
           and MN-major + K-vector stays off TMEM-A without crashing);
        2. K-major int8 M in (64, 128) TMEM-A SMEM arena pricing + _cute_i8x16_to_bf16x16;
        3. Group-scaled int8 (kn & nk, g=128) decode & 2-CTA prefill TMEM-A +
           coalesced rmem group-scale preload (shuffle_sync on MN-major) + fixed-K
           cluster_m=2 survival through ConfigGeneration;
        4. Prefill M>=256 B-side widening swap_ab (fp32 weight_cast) -> 2-CTA TMEM-A."""

        @helion.kernel(static_shapes=True)
        def _chan_kn(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                sc = s[tn].to(torch.float32)
                for tk in hl.tile(k):
                    wt = (w[tk, tn].to(torch.float32) * sc[None, :]).to(x.dtype)
                    acc = torch.addmm(acc, x[tm, tk], wt)
                out[tm, tn] = acc.to(x.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _grp_kn_with_kvec(
            x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, bk_bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            g = k // s.size(0)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k, block_size=g):
                    sc = s[tk.id, tn].to(torch.float32)
                    bv = bk_bias[tk].to(torch.float32)
                    wt = (w[tk, tn].to(torch.float32) * sc[None, :] + bv[:, None]).to(
                        x.dtype
                    )
                    acc = torch.addmm(acc, x[tm, tk], wt)
                out[tm, tn] = acc.to(x.dtype)
            return out

        @helion.kernel(static_shapes=True)
        def _weight_cast_nk(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).T)
                out[tm, tn] = acc.to(x.dtype)
            return out

        with gb300_target():
            # 1. MN-major compact_tma M=64 swaps to side-A TMEM-A + cluster split-K.
            bk1 = cpu_bind(
                _chan_kn,
                (
                    torch.empty((64, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.int8),
                    torch.empty((4096,), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk1.config_spec.tcgen05.swap_ab)
            dc1 = bk1.config_spec.default_config()
            self.assertEqual(dc1.config.get("tcgen05_a_source"), "tmem")
            self.assertTrue(dc1.config.get("tcgen05_split_k_cluster"))
            c1 = bk1.to_code(dc1)
            ast.parse(c1)
            self.assertIn("_cute_ldsm_x2_trans_b8", c1)

            # fp16 MMA (bf16-only MN-major TMEM-A), 16-bit MN-major weights (not
            # 1-byte compact_tma), and MN-major + K-vector stay off MN-major TMEM-A.
            bk_fp16_mma = cpu_bind(
                k_grp_kn_b,
                (
                    torch.empty((16, 2048), dtype=torch.float16),
                    torch.empty((2048, 1024), dtype=torch.int8),
                    torch.empty((16, 1024), dtype=torch.float16),
                ),
            )
            self.assertNotEqual(
                bk_fp16_mma.config_spec.default_config().config.get("tcgen05_a_source"),
                "tmem",
            )
            for m_w16 in (64, 1024):
                bk_w16 = cpu_bind(
                    _chan_kn,
                    (
                        torch.empty((m_w16, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float16),
                        torch.empty((4096,), dtype=torch.bfloat16),
                    ),
                )
                self.assertFalse(bk_w16.config_spec.tcgen05.swap_ab)
            bk_kvec = cpu_bind(
                _grp_kn_with_kvec,
                (
                    torch.empty((16, 2048), dtype=torch.bfloat16),
                    torch.empty((2048, 1024), dtype=torch.int8),
                    torch.empty((16, 1024), dtype=torch.bfloat16),
                    torch.empty((2048,), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk_kvec.config_spec.tcgen05.prologue_has_k_vecs)
            dc_kv = bk_kvec.config_spec.default_config()
            self.assertNotEqual(dc_kv.config.get("tcgen05_a_source"), "tmem")
            ast.parse(bk_kvec.to_code(dc_kv))

            # 2. K-major int8 M in (64, 128) keeps TMEM-A + _cute_i8x16_to_bf16x16.
            for m_val, min_ab in ((64, 8), (128, 6)):
                bk2 = cpu_bind(
                    k_chan_nk_b,
                    (
                        torch.empty((m_val, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.int8),
                        torch.empty((4096,), dtype=torch.bfloat16),
                    ),
                )
                dc2 = bk2.config_spec.default_config()
                self.assertEqual(dc2.config.get("tcgen05_a_source"), "tmem")
                self.assertTrue(dc2.config.get("tcgen05_split_k_cluster"))
                self.assertGreaterEqual(dc2.config["tcgen05_ab_stages"], min_ab)
                c2 = bk2.to_code(dc2)
                ast.parse(c2)
                self.assertIn("_cute_i8x16_to_bf16x16", c2)

            # 3. Group-scaled int8 (kn & nk, g=128): MN-major & strided-group
            #    K-major rmem preload, group-contiguous K-major direct L1 read,
            #    and fixed-K 2-CTA prefill cm=2 survival.
            bk3_kn = cpu_bind(
                k_grp_kn_b,
                (
                    torch.empty((64, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.int8),
                    torch.empty((32, 4096), dtype=torch.bfloat16),
                ),
            )
            dc3_kn = bk3_kn.config_spec.default_config()
            self.assertEqual(dc3_kn.config.get("tcgen05_a_source"), "tmem")
            c3_kn = bk3_kn.to_code(dc3_kn)
            ast.parse(c3_kn)
            self.assertIn("cute.arch.shuffle_sync", c3_kn)
            self.assertIn("_ta_gbuf_0 = cute.make_rmem_tensor", c3_kn)

            bk3_nk = cpu_bind(
                k_grp_nk_b,
                (
                    torch.empty((16, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.int8),
                    torch.empty((4096, 32), dtype=torch.bfloat16),
                ),
            )
            dc3_nk = bk3_nk.config_spec.default_config()
            self.assertEqual(dc3_nk.config.get("tcgen05_a_source"), "tmem")
            c3_nk = bk3_nk.to_code(dc3_nk)
            ast.parse(c3_nk)
            self.assertIn("_cute_i8x16_to_bf16x16", c3_nk)
            # Group-contiguous s[N, K/g] reads directly from L1 without rmem spill.
            self.assertNotIn("_ta_kgbuf_0", c3_nk)

            # Strided-group K-major s[N, K/g] (from [K/g, N].t()) preloads into rmem.
            bk3_nk_strided = cpu_bind(
                k_grp_nk_b,
                (
                    torch.empty((16, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.int8),
                    torch.empty((32, 4096), dtype=torch.bfloat16).t(),
                ),
            )
            dc3_nks = bk3_nk_strided.config_spec.default_config()
            self.assertEqual(dc3_nks.config.get("tcgen05_a_source"), "tmem")
            c3_nks = bk3_nk_strided.to_code(dc3_nks)
            ast.parse(c3_nks)
            self.assertIn("_ta_kgbuf_0 = cute.make_rmem_tensor", c3_nks)

            bk3_pre = cpu_bind(
                k_grp_kn_b,
                (
                    torch.empty((4096, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.int8),
                    torch.empty((32, 4096), dtype=torch.bfloat16),
                ),
            )
            self.assertTrue(bk3_pre.config_spec.tcgen05.swap_ab)
            pairs3 = ConfigGeneration(bk3_pre.config_spec).seed_flat_config_pairs()
            self.assertTrue(
                any(
                    c.config.get("tcgen05_cluster_m") == 2
                    and c.config.get("tcgen05_a_source") == "tmem"
                    for _, c in pairs3
                )
            )
            dc3_pre = bk3_pre.config_spec.default_config()
            self.assertEqual(dc3_pre.config.get("tcgen05_cluster_m"), 2)
            self.assertEqual(dc3_pre.config.get("tcgen05_a_source"), "tmem")
            ast.parse(bk3_pre.to_code(dc3_pre))

            # 4. Prefill M>=256 B-side widening swap_ab (fp32 weight_cast) -> 2-CTA TMEM-A.
            bk4p = cpu_bind(
                _weight_cast_nk,
                (
                    torch.empty((1024, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.float32),
                ),
            )
            self.assertTrue(bk4p.config_spec.tcgen05.swap_ab)
            dc4p = bk4p.config_spec.default_config()
            self.assertEqual(dc4p.config.get("tcgen05_cluster_m"), 2)
            self.assertEqual(dc4p.config.get("tcgen05_a_source"), "tmem")
            c4p = bk4p.to_code(dc4p)
            ast.parse(c4p)
            self.assertIn("tcgen05_tmem_a_pipe", c4p)

    def test_packed_int4_tmem_a_decode_prefill_and_guards_cpu(self) -> None:
        """CPU codegen checks for packed int4 (i4sym / i4zp) TMEM-A:
        1. Decode g=128 (M=1, 16) uses bn=16, bk=128, 8-warp ping-pong,
           _cute_u4sym_x16_to_bf16x16 (plus exact _ta_zpoff on i4zp), and
           one-shot role scheduling at M=1 single-wave (no while loop);
        2. Decode g=64 keeps bk=64 (never promotes to bk=128 > g) on TMEM-A;
        3. Prefill M>=256 (including M=16384, N=14336 with 4*N >= M) swaps to
           side-A 2-CTA bk=64 TMEM-A;
        4. fp16 MMA packed int4 stays off bf16-only packed-int4 TMEM-A."""
        with gb300_target():
            # 1a. i4sym decode M=1 single-wave (N=14336, K=4096, g=128): bn=16,
            #     bk=128, xw=8, one-shot scheduler (no while loop), zero rmem spill.
            bk_s1 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((14336, 2048), dtype=torch.uint8).t(),
                    torch.empty((14336, 32), dtype=torch.bfloat16).t(),
                ),
            )
            self.assertTrue(bk_s1.config_spec.tcgen05.swap_ab)
            dc_s1 = bk_s1.config_spec.default_config()
            self.assertEqual(dc_s1.config["block_sizes"], [16, 128])
            self.assertEqual(dc_s1.config.get("tcgen05_a_source"), "tmem")
            self.assertEqual(dc_s1.config.get("tcgen05_prologue_xform_warps"), 8)
            c_s1 = bk_s1.to_code(dc_s1)
            ast.parse(c_s1)
            self.assertIn("_cute_u4sym_x16_to_bf16x16", c_s1)
            self.assertIn("tcgen05_tmem_a_i4_layout", c_s1)
            self.assertIn("(128, 64, ", c_s1)
            self.assertNotIn("while ", c_s1)
            self.assertNotIn("_ta_kgbuf_0", c_s1)

            # 1b. i4zp decode M=16 split-K (N=4096, K=14336, g=128): reuses s2f6x2
            #     with hoisted _ta_zpoff and cluster split-K.
            bk_z16 = cpu_bind(
                k_i4zp_b,
                (
                    torch.empty((16, 14336), dtype=torch.bfloat16),
                    torch.empty((4096, 7168), dtype=torch.uint8).t(),
                    torch.empty((4096, 112), dtype=torch.bfloat16).t(),
                    torch.empty((4096, 112), dtype=torch.uint8).t(),
                ),
            )
            dc_z16 = bk_z16.config_spec.default_config()
            self.assertEqual(dc_z16.config.get("tcgen05_a_source"), "tmem")
            self.assertTrue(dc_z16.config.get("tcgen05_split_k_cluster"))
            c_z16 = bk_z16.to_code(dc_z16)
            ast.parse(c_z16)
            self.assertIn("_cute_u4sym_x16_to_bf16x16", c_z16)
            self.assertIn("_ta_zpoff", c_z16)

            # 1c. Custom nibble DAG (k_i4_custom_b) at decode shape exercises
            #     the general emit_fx_dag packed-int4 TMEM-A branch.
            bk_cust = cpu_bind(
                k_i4_custom_b,
                (
                    torch.empty((16, 2048), dtype=torch.bfloat16),
                    torch.empty((1024, 1024), dtype=torch.uint8).t(),
                    torch.empty((1024, 16), dtype=torch.bfloat16).t(),
                ),
            )
            dc_cust = bk_cust.config_spec.default_config()
            self.assertEqual(dc_cust.config.get("tcgen05_a_source"), "tmem")
            c_cust = bk_cust.to_code(dc_cust)
            ast.parse(c_cust)
            self.assertIn("_cute_u4_x16_to_bf16x16_bias128", c_cust)

            # 2. g=64 packed int4 keeps bk=64 on TMEM-A (never falls off tcgen05).
            bk_g64 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((16, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 2048), dtype=torch.uint8).t(),
                    torch.empty((4096, 64), dtype=torch.bfloat16).t(),
                ),
            )
            dc_g64 = bk_g64.config_spec.default_config()
            self.assertEqual(dc_g64.config.get("tcgen05_a_source"), "tmem")
            c_g64 = bk_g64.to_code(dc_g64)
            ast.parse(c_g64)
            self.assertIn("tcgen05_ab_tma", c_g64)
            self.assertIn("(128, 32, ", c_g64)

            # 3. 2-CTA prefill M=16384, N=14336 swaps to side-A bk=64 TMEM-A.
            bk_pre = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((16384, 4096), dtype=torch.bfloat16),
                    torch.empty((14336, 2048), dtype=torch.uint8).t(),
                    torch.empty((14336, 32), dtype=torch.bfloat16).t(),
                ),
            )
            self.assertTrue(bk_pre.config_spec.tcgen05.swap_ab)
            dc_pre = bk_pre.config_spec.default_config()
            self.assertEqual(dc_pre.config.get("tcgen05_cluster_m"), 2)
            self.assertEqual(dc_pre.config.get("tcgen05_a_source"), "tmem")
            c_pre = bk_pre.to_code(dc_pre)
            ast.parse(c_pre)
            self.assertIn("tcgen05_tmem_a_i4_layout", c_pre)

            # 4. fp16 MMA packed int4 stays off bf16-only packed-int4 TMEM-A.
            bk_fp16 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((16, 2048), dtype=torch.float16),
                    torch.empty((1024, 1024), dtype=torch.uint8).t(),
                    torch.empty((1024, 16), dtype=torch.float16).t(),
                ),
            )
            self.assertNotEqual(
                bk_fp16.config_spec.default_config().config.get("tcgen05_a_source"),
                "tmem",
            )

            # 5. Multi-wave 2-CTA/SM occupancy emits _helion_cute_min_blocks_per_mp = 2
            # for both packed int4 (acc_stages=1) and non-narrow fp32 TMEM-A (acc_stages=2).
            bk_2cta_i4 = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((1, 1024), dtype=torch.bfloat16),
                    torch.empty((28672, 512), dtype=torch.uint8).t(),
                    torch.empty((28672, 8), dtype=torch.bfloat16).t(),
                ),
            )
            dc_2cta_i4 = bk_2cta_i4.config_spec.default_config()
            self.assertEqual(dc_2cta_i4.config.get("cute_min_blocks_per_mp"), 2)
            code_2cta_i4 = bk_2cta_i4.to_code(dc_2cta_i4)
            ast.parse(code_2cta_i4)
            self.assertIn("_helion_cute_min_blocks_per_mp = 2", code_2cta_i4)
            # Both the eight- and four-warp transforms must finish reading the
            # packed input before TMA can refill its shared-memory stage.
            for source in (c_s1, code_2cta_i4):
                self.assertLess(
                    source.index("cute.copy(_ta_dst_copy, _ta_rA,"),
                    source.index("tcgen05_tmem_a_pipe.consumer_release("),
                )

            bk_2cta_f32 = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((1, 1024), dtype=torch.bfloat16),
                    torch.empty((28672, 1024), dtype=torch.float32),
                ),
            )
            f32_2cta_seeds = [
                s
                for s in bk_2cta_f32.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_a_source") == "tmem"
                and s.config.get("cute_min_blocks_per_mp") == 2
            ]
            self.assertTrue(f32_2cta_seeds)
            self.assertEqual(f32_2cta_seeds[0].config.get("tcgen05_acc_stages"), 2)
            code_2cta_f32 = bk_2cta_f32.to_code(f32_2cta_seeds[0])
            ast.parse(code_2cta_f32)
            self.assertIn("_helion_cute_min_blocks_per_mp = 2", code_2cta_f32)

            # 6. Packed int4 L2::evict_first counts real 0.5B/elem bytes:
            # 1x4096x4096 = 8 MiB (< 16 MiB) omits cache_policy; 1x8192x4096 = 16 MiB emits it.
            bk_i4_8m = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 2048), dtype=torch.uint8).t(),
                    torch.empty((4096, 32), dtype=torch.bfloat16).t(),
                ),
            )
            code_i4_8m = bk_i4_8m.to_code(bk_i4_8m.config_spec.default_config())
            ast.parse(code_i4_8m)
            self.assertNotIn("cache_policy=", code_i4_8m)

            bk_i4_16m = cpu_bind(
                k_i4sym_b,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((8192, 2048), dtype=torch.uint8).t(),
                    torch.empty((8192, 32), dtype=torch.bfloat16).t(),
                ),
            )
            code_i4_16m = bk_i4_16m.to_code(bk_i4_16m.config_spec.default_config())
            ast.parse(code_i4_16m)
            self.assertIn("cache_policy=", code_i4_16m)

    @onlyBackends(["cute"])
    def test_two_groups_wait_on_an_odd_number_of_stages(self) -> None:
        """Two groups of warps write A to TMEM in turn. With 3 stages in shared
        memory, a stage passes from one group to the other."""
        n, k, group = 4096, 4096, 64
        x = torch.empty((16, k), dtype=torch.bfloat16)
        w = torch.empty((k, n), dtype=torch.int8)
        pairs = torch.empty((n, k // 2), dtype=torch.uint8).T
        s = torch.empty((k // group, n), dtype=torch.bfloat16)
        with gb300_target(), forbid_cuda_work():
            for kernel, stored in ((k_grp_kn_b, w), (k_i4sym_b, pairs)):
                bound = cpu_bind(kernel, (x, stored, s))
                seed = next(
                    seed.config
                    for seed in bound.config_spec.compiler_seed_configs
                    if seed.config.get("tcgen05_a_source") == "tmem"
                )
                for stages, waits in ((3, 1), (4, 0)):
                    with self.subTest(kernel=kernel.name, stages=stages):
                        code = bound.to_code(
                            helion.Config.from_dict(
                                {
                                    **seed,
                                    "tcgen05_ab_stages": stages,
                                    "tcgen05_prologue_xform_warps": 8,
                                }
                            )
                        )
                        self.assertEqual(
                            code.count("tmem_a_pipe.sync_object_empty.wait("), waits
                        )

    def test_simt_gemv_b_cast_prologue_admission_and_codegen(self) -> None:
        """Pure K-major fp32->bf16/fp16 B-cast prologues admit simt_gemv at M<=4
        while keeping tcgen05 prologues persistent and rejecting non-cast / MN-major
        / bias-epilogue / N-first-root prologues."""

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_scaled_nk(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], (w[tn, tk] * 2.0).to(x.dtype).t())
                out[tm, tn] = acc.to(x.dtype)
            return out

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_bias_nk(
            x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).t())
                out[tm, tn] = (acc + bias[None, tn]).to(x.dtype)
            return out

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_n_first(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n, _ = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tn, tm in hl.tile([n, m]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).t())
                out[tm, tn] = acc.to(x.dtype)
            return out

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_a_side(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=w.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tk, tn])
                out[tm, tn] = acc.to(w.dtype)
            return out

        @helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
        def k_cast_scaled_kn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], (w[tk, tn] * 2.0).to(x.dtype))
                out[tm, tn] = acc.to(x.dtype)
            return out

        with forbid_cuda_work(), gb300_target():
            # 1. Admitted: M=1 bf16 and M=3 fp16 K-major fp32->16b B-cast ([N, K]).
            bk1 = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((1, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.float32),
                ),
            )
            self.assertTrue(bk1.config_spec.tcgen05.simt_gemv_admitted)
            self.assertIn("flat", bk1.config_spec.allowed_pid_types)
            sg_seeds = [
                s
                for s in bk1.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            ]
            self.assertEqual([s.config["block_sizes"][1] for s in sg_seeds], [4, 8, 2])
            code1 = bk1.to_code(sg_seeds[0])
            ast.parse(code1)
            self.assertIn("griddepcontrol_wait()", code1)
            self.assertIn("load_v32b_l1_l2_evict_first as _cute_simt_gemv_ld_w", code1)
            ordered = bk1.to_code(
                helion.Config.from_dict({**sg_seeds[0].config, "cute_pdl": False})
            )
            self.assertIn("load_nc_l2_evict_first_32b as _cute_simt_gemv_ld_w", ordered)
            self.assertIn("load_v16b_l1_l2_evict_last as _cute_simt_gemv_ld_x", code1)
            self.assertIn("round_f32x2_to_bf16_f32x2 as _cute_simt_gemv_round2", code1)
            self.assertIn("bf16x4_to_f32x4 as _cute_simt_gemv_unpack4", code1)
            self.assertIn("unroll=2", code1)
            self.assertIn(
                "_gv_w_vtype = ir.VectorType.get([8], cutlass.Float32.mlir_type)", code1
            )
            self.assertIn("block=(32, 8, 1)", code1)
            self.assertIn("'aligned_bytes': {'x': 16, 'w': 32}", code1)
            self.assertIn("w.layout.stride[0]", code1)
            self.assertIn("1: 'cutlass.Float32'", code1)
            self.assertIn("'held_sizes': [[1, 4096], [4096, 4096], [1, 4096]]", code1)

            # FP16 M=1 K=4096 selects fp16 round/unpack PTX helpers; a 16B-only
            # aligned weight base falls back cleanly to 16B cooperative loads.
            bk1_f16 = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((1, 4096), dtype=torch.float16),
                    torch.empty((512, 4096), dtype=torch.float32),
                ),
            )
            s1_f16 = next(
                s
                for s in bk1_f16.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            code1_f16 = bk1_f16.to_code(s1_f16)
            ast.parse(code1_f16)
            self.assertIn(
                "round_f32x2_to_fp16_f32x2 as _cute_simt_gemv_round2", code1_f16
            )
            self.assertIn("fp16x4_to_f32x4 as _cute_simt_gemv_unpack4", code1_f16)

            w_align16 = torch.empty((512 * 4096 + 4,), dtype=torch.float32)[4:].view(
                512, 4096
            )
            bk1_a16 = cpu_bind(
                k_weight_cast_nk,
                (torch.empty((1, 4096), dtype=torch.bfloat16), w_align16),
            )
            s1_a16 = next(
                s
                for s in bk1_a16.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            code1_a16 = bk1_a16.to_code(s1_a16)
            ast.parse(code1_a16)
            self.assertIn(
                "load_v16b_l1_l2_evict_first as _cute_simt_gemv_ld_w", code1_a16
            )
            self.assertIn(
                "load_v8b_l1_l2_evict_last as _cute_simt_gemv_ld_x", code1_a16
            )
            self.assertIn("'aligned_bytes': {'x': 16, 'w': 16}", code1_a16)
            self.assertIn("block=(32, 8, 1)", code1_a16)

            # Strict validation passes simt_gemv flat, defaults an omitted
            # pid_type on tcgen05 to persistent, and leaves explicit tcgen05
            # flat alone (matching prior behavior); repair turns sampled
            # tcgen05 flat persistent and restores tcgen05 tile floors.
            strict_sg = dict(sg_seeds[0].config)
            bk1.config_spec.normalize(strict_sg, _fix_invalid=False)
            self.assertEqual(strict_sg["cute_matmul_family"], "simt_gemv")
            self.assertEqual(strict_sg["pid_type"], "flat")

            tc_seed_no_pid = dict(
                next(
                    s
                    for s in bk1.config_spec.compiler_seed_configs
                    if s.config.get("cute_matmul_family", "tcgen05") == "tcgen05"
                ).config
            )
            tc_seed_no_pid.pop("pid_type", None)
            bk1.config_spec.normalize(tc_seed_no_pid, _fix_invalid=False)
            self.assertTrue(str(tc_seed_no_pid["pid_type"]).startswith("persistent"))

            explicit_tc_flat: dict[str, object] = {
                "block_sizes": [1, 4, 128],
                "pid_type": "flat",
                "cute_matmul_family": "tcgen05",
            }
            strict_tc_flat = dict(explicit_tc_flat)
            bk1.config_spec.normalize(strict_tc_flat, _fix_invalid=False)
            self.assertEqual(strict_tc_flat["pid_type"], "flat")
            rep_tc = dict(explicit_tc_flat)
            bk1.config_spec.normalize(rep_tc, _fix_invalid=True)
            self.assertTrue(str(rep_tc["pid_type"]).startswith("persistent"))
            self.assertGreaterEqual(rep_tc["block_sizes"][0], 8)
            self.assertGreaterEqual(rep_tc["block_sizes"][1], 64)
            idem_tc = dict(rep_tc)
            bk1.config_spec.normalize(idem_tc, _fix_invalid=True)
            self.assertEqual(idem_tc, rep_tc)

            # ConfigGeneration round-trip keeps simt_gemv seeds and valid randoms.
            gen1 = ConfigGeneration(bk1.config_spec)
            def1 = gen1.default_flat_config_pair()
            assert def1 is not None
            self.assertTrue(str(def1[1].config["pid_type"]).startswith("persistent"))
            gen_sg = [
                c
                for _, c in gen1.seed_flat_config_pairs()
                if c.config.get("cute_matmul_family") == "simt_gemv"
            ]
            self.assertEqual(len(gen_sg), 3)
            rng_state = random.getstate()
            random.seed(0)
            try:
                for _ in range(24):
                    flat = gen1.random_flat()
                    cfg = gen1.unflatten(flat)
                    idem = dict(cfg.config)
                    bk1.config_spec.normalize(idem, _fix_invalid=True)
                    self.assertEqual(idem, cfg.config)
                    if cfg.config.get("cute_matmul_family") == "tcgen05":
                        self.assertTrue(
                            str(cfg.config["pid_type"]).startswith("persistent")
                        )
            finally:
                random.setstate(rng_state)

            bk3 = cpu_bind(
                k_weight_cast_nk,
                (
                    torch.empty((3, 1024), dtype=torch.float16),
                    torch.empty((512, 1024), dtype=torch.float32),
                ),
            )
            self.assertTrue(bk3.config_spec.tcgen05.simt_gemv_admitted)
            s3 = next(
                s
                for s in bk3.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            self.assertEqual(s3.config["block_sizes"][0], 4)
            code3 = bk3.to_code(s3)
            ast.parse(code3)
            self.assertIn("griddepcontrol_wait()", code3)
            self.assertIn(
                "load_v16b_l1_l2_evict_first as _cute_simt_gemv_ld16_evict_first", code3
            )
            self.assertIn("_gv_wv1 = _cute_simt_gemv_ld16_evict_first", code3)
            self.assertIn("block=(32, 4, 1)", code3)

            # 1b. Admitted column-major [K, N] FP32 weights (non-square
            # [1024, 256], 16B cooperative, rhs_n_stride_dim=1, w.layout.stride[1],
            # held_sizes=[1024, 256]), plus direct check of the unswapped
            # operands.swapped=False branch in simt_gemv_prologue_b_cast_facts.
            bk_col = cpu_bind(
                k_weight_cast_kn,
                (
                    torch.empty((1, 1024), dtype=torch.bfloat16),
                    torch.empty((256, 1024), dtype=torch.float32).t(),
                ),
            )
            self.assertTrue(bk_col.config_spec.tcgen05.swap_ab)
            self.assertTrue(bk_col.config_spec.tcgen05.simt_gemv_admitted)
            s_col = next(
                s
                for s in bk_col.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            )
            code_col = bk_col.to_code(s_col)
            ast.parse(code_col)
            self.assertIn("w.layout.stride[1]", code_col)
            self.assertIn(
                "load_v16b_l1_l2_evict_first as _cute_simt_gemv_ld_w", code_col
            )
            self.assertIn("load_v8b_l1_l2_evict_last as _cute_simt_gemv_ld_x", code_col)
            self.assertIn("block=(32, 8, 1)", code_col)
            self.assertIn(
                "'held_sizes': [[1, 1024], [1024, 256], [1, 256]]",
                code_col,
            )

            bk_unswapped = cpu_bind(
                k_weight_cast_kn,
                (
                    torch.empty((1, 1024), dtype=torch.bfloat16),
                    torch.empty((64, 1024), dtype=torch.float32).t(),
                ),
            )
            with bk_unswapped._env, bk_unswapped.host_function:
                unswapped_facts = None
                graphs_u = bk_unswapped.host_function.device_ir.graphs
                for gi in graphs_u:
                    for fx_node in gi.graph.nodes:
                        cand_u = analyze_cute_mma_node(
                            fx_node, graphs=graphs_u, allow_integer_casts=True
                        )
                        if cand_u is not None:
                            self.assertFalse(cand_u.operands.swapped)
                            unswapped_facts = simt_gemv_prologue_b_cast_facts(
                                cand_u.operands
                            )
                assert unswapped_facts is not None
                self.assertEqual(
                    (
                        unswapped_facts.orig_m,
                        unswapped_facts.orig_n,
                        unswapped_facts.orig_k,
                        unswapped_facts.rhs_n_stride_dim,
                    ),
                    (1, 64, 1024, 1),
                )

            # 2. Non-eligible prologues decline simt_gemv (including A-side
            # cast and scaled K-major B-cast across both N=64 and N=256) and
            # keep flat disallowed whenever persistent tcgen05 is enabled.
            for fn_rej, args_rej in (
                (
                    k_weight_cast_nk,
                    (
                        torch.empty((8, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                    ),
                ),
                (
                    k_weight_cast_kn,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                    ),
                ),
                (
                    k_cast_scaled_nk,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                    ),
                ),
                (
                    k_cast_a_side,
                    (
                        torch.empty((1, 4096), dtype=torch.float32),
                        torch.empty((64, 4096), dtype=torch.bfloat16).t(),
                    ),
                ),
                (
                    k_cast_a_side,
                    (
                        torch.empty((1, 4096), dtype=torch.float32),
                        torch.empty((256, 4096), dtype=torch.bfloat16).t(),
                    ),
                ),
                (
                    k_cast_scaled_kn,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((64, 4096), dtype=torch.float32).t(),
                    ),
                ),
                (
                    k_cast_scaled_kn,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((256, 4096), dtype=torch.float32).t(),
                    ),
                ),
                (
                    k_cast_bias_nk,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                        torch.empty((4096,), dtype=torch.bfloat16),
                    ),
                ),
                (
                    k_cast_n_first,
                    (
                        torch.empty((1, 4096), dtype=torch.bfloat16),
                        torch.empty((4096, 4096), dtype=torch.float32),
                    ),
                ),
            ):
                bk_rej = cpu_bind(fn_rej, args_rej)
                self.assertFalse(bk_rej.config_spec.tcgen05.simt_gemv_admitted)
                if bk_rej.config_spec.tcgen05.prologue_active and any(
                    p.startswith("persistent")
                    for p in bk_rej.config_spec.allowed_pid_types
                ):
                    self.assertNotIn("flat", bk_rej.config_spec.allowed_pid_types)


if __name__ == "__main__":
    unittest.main()
