"""CPU-only tests for tcgen05 packed f32x2 epilogue helpers, multi-step rowvec
staging, stride-0 expanded scalars, fp_contraction=False, and odd-N cluster guards."""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
import helion._compiler.cute.cute_epilogue as cute_epilogue
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_codegen import tcgen05_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


class TestCuteTcgen05EpiloguePackedF32x2(TestCase):
    @staticmethod
    def _compile_gb300_seed0(
        fn: object, args: tuple[object, ...], *, fast_math: bool = False
    ) -> str:
        with tcgen05_target(), patch_target_facts(num_sm=152):
            bound = helion.kernel(
                fn,  # type: ignore[arg-type]
                backend="cute",
                static_shapes=True,
                fast_math=fast_math,
            )._bind_isolated(args)
            seeds = bound.config_spec.autotune_seed_configs()
            assert seeds
            return bound.to_code(seeds[0].config)

    @onlyBackends(["cute"])
    def test_tcgen05_widened_unary_and_deep_chain_epilogues(self) -> None:
        """``exp2`` (with and without ``fast_math``), auxiliary ``rsqrt``, and
        acyclic chains past 32 ops fuse cleanly into tcgen05 TMA-store code."""
        a = torch.empty((256, 128), dtype=torch.bfloat16)
        w = torch.empty((128, 256), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)

        def mm_exp2(
            x: torch.Tensor, wt: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = acc + bias[tn].to(torch.float32)
                out[tm, tn] = torch.exp2(v * -0.5).to(x.dtype)
            return out

        code_exact = self._compile_gb300_seed0(mm_exp2, (a, w, b), fast_math=False)
        self.assertIn("tcgen05_tma_store", code_exact)
        self.assertIn("cute.math.exp2(", code_exact)
        self.assertNotIn("fastmath=True", code_exact)

        code_fast = self._compile_gb300_seed0(mm_exp2, (a, w, b), fast_math=True)
        self.assertIn("cute.math.exp2(", code_fast)
        self.assertIn("fastmath=True", code_fast)

        def mm_bn_rsqrt(
            x: torch.Tensor,
            wt: torch.Tensor,
            mean: torch.Tensor,
            var: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                inv = torch.rsqrt(var[tn].to(torch.float32) + 1e-5)
                out[tm, tn] = ((acc - mean[tn].to(torch.float32)) * inv).to(x.dtype)
            return out

        bn_code = self._compile_gb300_seed0(mm_bn_rsqrt, (a, w, b, b))
        self.assertIn("tcgen05_tma_store", bn_code)
        self.assertIn("cute.math.rsqrt(", bn_code)

        def mm_deep_fma(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = acc
                for _i in hl.static_range(40):
                    v = v * 1.0001 + 0.0001
                out[tm, tn] = v.to(x.dtype)
            return out

        deep_code = self._compile_gb300_seed0(mm_deep_fma, (a, w))
        self.assertIn("tcgen05_tma_store", deep_code)
        self.assertGreaterEqual(deep_code.count("* 1.0001"), 40)

    @onlyBackends(["cute"])
    def test_tcgen05_clamp_where_and_comparison_epilogues(self) -> None:
        """Scalar clamps, carrier-condition selects (leaky_relu, softplus, mish,
        selu), and trailing comparison-to-float casts fuse into tcgen05 TMA."""
        a = torch.empty((256, 128), dtype=torch.bfloat16)
        w = torch.empty((128, 256), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)

        def mm_act(
            x: torch.Tensor, wt: torch.Tensor, bias: torch.Tensor, kind: hl.constexpr
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = acc + bias[tn].to(torch.float32)
                if kind == "leaky":
                    out[tm, tn] = torch.nn.functional.leaky_relu(v, 0.01).to(x.dtype)
                elif kind == "hardswish":
                    out[tm, tn] = torch.nn.functional.hardswish(v).to(x.dtype)
                elif kind == "clamp":
                    out[tm, tn] = torch.clamp(v, -2.0, 2.0).to(x.dtype)
                elif kind == "softplus":
                    out[tm, tn] = torch.nn.functional.softplus(v).to(x.dtype)
                elif kind == "mish":
                    out[tm, tn] = torch.nn.functional.mish(v).to(x.dtype)
                elif kind == "selu":
                    out[tm, tn] = torch.where(
                        v > 0.0, v * 1.0507, torch.expm1(v) * 1.7581
                    ).to(x.dtype)
                elif kind == "cmp_trailing":
                    # Trailing cast directly from bool to store dtype (bf16).
                    out[tm, tn] = (v <= 0.0).to(x.dtype)
            return out

        for kind, expected_tok in (
            ("leaky", "cute.where("),
            ("hardswish", "cute.where("),
            ("clamp", "cute.where("),
            ("softplus", "_cute_log1p_exact_f32x2("),
            ("mish", "_cute_log1p_exact_f32x2("),
            ("selu", "cute.math.expm1("),
            ("cmp_trailing", "<= 0.0"),
        ):
            with self.subTest(kind=kind):
                src = self._compile_gb300_seed0(mm_act, (a, w, b, kind))
                self.assertIn("tcgen05_tma_store", src)
                self.assertIn(expected_tok, src)

    @onlyBackends(["cute"])
    @pytest.mark.usefixtures("products_stay")
    def test_tcgen05_stride0_expanded_scalar_and_guards(self) -> None:
        """Stride-0 expanded scalars hoist as ``tcgen05_scalar`` (no SMEM row
        stage); scalar clamps and boolean-destination stores refuse cleanly."""

        def mm_stride0(
            x: torch.Tensor, wt: torch.Tensor, st: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            s = st.expand(n)
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                out[tm, tn] = (acc * s[tn]).to(x.dtype)
            return out

        a = torch.empty((256, 128), dtype=torch.bfloat16)
        w = torch.empty((128, 256), dtype=torch.bfloat16)
        st = torch.empty((1,), dtype=torch.float32)
        code = self._compile_gb300_seed0(mm_stride0, (a, w, st))
        self.assertIn("tcgen05_tma_store", code)
        self.assertIn("tcgen05_scalar = cutlass.Float32(", code)
        self.assertIn(".iterator.load())", code)
        self.assertNotIn("tcgen05_aux_rowvec", code)

        def mm_scalar_clamp(
            x: torch.Tensor, wt: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                out[tm, tn] = (acc * torch.clamp(scale[()], min=0.0)).to(x.dtype)
            return out

        def mm_bool_out(
            x: torch.Tensor, wt: torch.Tensor, from_float: hl.constexpr
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=torch.bool, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                out[tm, tn] = (acc * 2.0).to(torch.bool) if from_float else acc <= 0.0
            return out

        with (
            self.subTest(case="bare_bool"),
            tcgen05_target(),
            patch_target_facts(num_sm=152),
        ):
            bound_refused = helion.kernel(
                mm_bool_out, backend="cute", static_shapes=True
            )._bind_isolated((a, w, False))
            seeds_refused = bound_refused.config_spec.autotune_seed_configs()
            self.assertTrue(seeds_refused)
            with self.assertRaises(exc.BackendUnsupported):
                bound_refused.to_code(seeds_refused[0].config)

        # Scalar-only extremum (torch.clamp on rank-0 scalar tensor) is now
        # supported via PointwiseLowering scalar fmax/fmin.
        with (
            self.subTest(case="scalar_clamp"),
            tcgen05_target(),
            patch_target_facts(num_sm=152),
        ):
            bound_clamp = helion.kernel(
                mm_scalar_clamp, backend="cute", static_shapes=True
            )._bind_isolated((a, w, torch.empty((), dtype=torch.float32)))
            seeds_clamp = bound_clamp.config_spec.autotune_seed_configs()
            self.assertTrue(seeds_clamp)
            code_clamp = bound_clamp.to_code(seeds_clamp[0].config)
            self.assertIn("tcgen05_tma_store", code_clamp)
            self.assertIn("cute.arch.fmax(", code_clamp)

        # Explicit float -> torch.bool terminal cast is now supported via uint8 TMA store.
        with (
            self.subTest(case="cast_to_bool"),
            tcgen05_target(),
            patch_target_facts(num_sm=152),
        ):
            bound_bool = helion.kernel(
                mm_bool_out, backend="cute", static_shapes=True
            )._bind_isolated((a, w, True))
            seeds_bool = bound_bool.config_spec.autotune_seed_configs()
            self.assertTrue(seeds_bool)
            code_bool = bound_bool.to_code(seeds_bool[0].config)
            self.assertIn("cutlass.Uint8", code_bool)

    @onlyBackends(["cute"])
    def test_tcgen05_cluster_n2_seed_guard_odd_n_and_n_edge(self) -> None:
        """Odd N-tile shapes (N=256) omit raw ``cluster_n=2`` seeds with
        ``block_n=256``, while even-tile N-edge shapes (N=1000) keep them for
        normalization down to ``cluster_n=1``."""

        def mm_bias(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                out[tm, tn] = (acc + b[tn].to(torch.float32)).to(x.dtype)
            return out

        for m, n, k in ((4096, 256, 64), (4096, 1000, 1024)):
            with (
                self.subTest(m=m, n=n, k=k),
                tcgen05_target(),
                patch_target_facts(num_sm=152),
            ):
                args = (
                    torch.empty((m, k), dtype=torch.bfloat16),
                    torch.empty((k, n), dtype=torch.bfloat16),
                    torch.empty((n,), dtype=torch.bfloat16),
                )
                bound = helion.kernel(
                    mm_bias, backend="cute", static_shapes=True
                )._bind_isolated(args)
                seeds = bound.config_spec.autotune_seed_configs()
                self.assertTrue(seeds)
                gen = bound.config_spec.create_config_generation()
                cn2_bn256 = [
                    s
                    for s in seeds
                    if s.config.get("tcgen05_cluster_n") == 2
                    and s.config.get("block_sizes", [0, 0])[1] == 256
                ]
                if n == 256:
                    # Odd N-tile count (cdiv(256, 256) == 1): omitted at seed time.
                    self.assertFalse(cn2_bn256)
                    rep = gen.unflatten(gen.flatten(seeds[0]))
                else:
                    # Even N-tile count (cdiv(1000, 256) == 4): kept raw and
                    # normalized to cluster_n=1 when outside N-edge multicast.
                    self.assertTrue(cn2_bn256)
                    rep = gen.unflatten(gen.flatten(cn2_bn256[0]))
                    self.assertEqual(rep.config["tcgen05_cluster_n"], 1)
                self.assertIn("cute.gemm(", bound.to_code(rep))

    @onlyBackends(["cute"])
    def test_tcgen05_packed_f32x2_helpers_and_multistep_rowvec_stage(self) -> None:
        """Packed f32x2 helpers cover tanh, gelu_tanh, silu (exact/exact_div/
        fast_math), carrier exp, and log1p; multi-step chains stage 16-bit
        FP32-widened rowvec bias in SMEM (including bn=192)."""
        self.assertEqual(
            cute_epilogue.tcgen05_rowvec_stage_copy_shape(
                epi_warp_count=4, bn=192, aux_extent=384
            ),
            (96, 2),
        )

        a = torch.empty((256, 128), dtype=torch.bfloat16)
        w = torch.empty((128, 256), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)

        def mm_act(
            x: torch.Tensor, wt: torch.Tensor, bias: torch.Tensor, kind: hl.constexpr
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = acc + bias[tn].to(torch.float32)
                if kind == "tanh":
                    out[tm, tn] = torch.tanh(v).to(x.dtype)
                elif kind == "gelu_tanh":
                    out[tm, tn] = torch.nn.functional.gelu(v, approximate="tanh").to(
                        x.dtype
                    )
                elif kind == "silu":
                    out[tm, tn] = torch.nn.functional.silu(v).to(x.dtype)
                elif kind == "exp":
                    out[tm, tn] = torch.exp(v).to(x.dtype)
                elif kind == "log1p":
                    out[tm, tn] = torch.log1p(v).to(x.dtype)
            return out

        for kind, helper in (
            ("tanh", "_cute_tanh_exact_f32x2("),
            ("gelu_tanh", "_cute_gelu_tanh_exact_f32x2("),
            ("silu", "_cute_silu_exact_f32x2("),
            ("exp", "_cute_exp_exact_f32x2("),
            ("log1p", "_cute_log1p_exact_f32x2("),
        ):
            with self.subTest(kind=kind):
                src = self._compile_gb300_seed0(mm_act, (a, w, b, kind))
                self.assertIn(helper, src)
                self.assertNotIn("fastmath=True", src)

        fast_gelu_tanh = self._compile_gb300_seed0(
            mm_act, (a, w, b, "gelu_tanh"), fast_math=True
        )
        self.assertIn("_cute_gelu_tanh_exact_f32x2(", fast_gelu_tanh)
        self.assertIn("fastmath=True", fast_gelu_tanh)

        with tcgen05_target(), patch_target_facts(num_sm=152):
            bound_exact_div = helion.kernel(
                mm_act,
                backend="cute",
                static_shapes=True,
                cute_exact_division=True,
            )._bind_isolated((a, w, b, "silu"))
            seeds_div = bound_exact_div.config_spec.autotune_seed_configs()
            self.assertIn(
                "exact_div=True", bound_exact_div.to_code(seeds_div[0].config)
            )

            # Multi-step chain with pre_acc_wait stages the 16-bit bias row as FP32.
            bound_bias = helion.kernel(
                mm_act, backend="cute", static_shapes=True
            )._bind_isolated((a, w, b, "tanh"))
            cfg = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_blocked",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_num_epi_warps=4,
                tcgen05_aux_load_placement="pre_acc_wait",
            )
            staged_src = bound_bias.to_code(cfg)
            self.assertIn("tcgen05_aux_rowvec_smem_layout_0", staged_src)
            self.assertIn("(cute.make_layout(128), cute.make_layout(32))", staged_src)

    @onlyBackends(["cute"])
    def test_tcgen05_fp_contraction_false_skips_fma_packed_helpers(self) -> None:
        """Settings.fp_contraction=False keeps separate-op gelu_tanh and silu
        templates instead of explicit fma_packed_f32x2 helpers."""

        def mm_act(
            x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, kind: hl.constexpr
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = wt.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
                v = acc + b[tn].to(torch.float32)
                if kind == "gelu_tanh":
                    y = torch.nn.functional.gelu(v, approximate="tanh")
                else:
                    y = torch.nn.functional.silu(v)
                out[tm, tn] = y.to(x.dtype)
            return out

        a = torch.empty((4096, 512), dtype=torch.bfloat16)
        w = torch.empty((512, 4096), dtype=torch.bfloat16)
        b = torch.empty((4096,), dtype=torch.bfloat16)
        with tcgen05_target(), patch_target_facts(num_sm=152):
            for kind, forbidden in (
                ("gelu_tanh", "_cute_gelu_tanh_exact_f32x2("),
                ("silu", "_cute_silu_exact_f32x2("),
            ):
                bound = helion.kernel(
                    mm_act,  # type: ignore[arg-type]
                    backend="cute",
                    static_shapes=True,
                    fp_contraction=False,
                )._bind_isolated((a, w, b, kind))
                seeds = bound.config_spec.autotune_seed_configs()
                self.assertTrue(seeds)
                code = bound.to_code(seeds[0].config)
                self.assertNotIn(forbidden, code)
            # With fast_math=True and fp_contraction=False, silu keeps the
            # fastmath helper (which emits no explicit FMA and matches
            # pointwise div.approx.ftz).
            bound_fast_silu = helion.kernel(
                mm_act,  # type: ignore[arg-type]
                backend="cute",
                static_shapes=True,
                fast_math=True,
                fp_contraction=False,
            )._bind_isolated((a, w, b, "silu"))
            fast_seeds = bound_fast_silu.config_spec.autotune_seed_configs()
            self.assertTrue(fast_seeds)
            self.assertIn(
                "_cute_silu_exact_f32x2(",
                bound_fast_silu.to_code(fast_seeds[0].config),
            )
