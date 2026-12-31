from __future__ import annotations

import os
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.cute.cute_mma import analyze_cute_mma_node
from helion._testing import TestCase
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _pad_n_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    v = w.size(0)
    vp = (v + 7) // 8 * 8
    out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, vp]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            wt = hl.load(w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None])
            acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _pad_n_mm_wrong_bound(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    v = w.size(0)
    vp = (v + 7) // 8 * 8
    out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, vp]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            wt = hl.load(
                w, [tile_n, tile_k], extra_mask=(tile_n.index < (v - 1))[:, None]
            )
            acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _pad_k_masked(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    kp = (k + 7) // 8 * 8
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kp):
            xt = hl.load(x, [tile_m, tile_k], extra_mask=(tile_k.index < k)[None, :])
            wt = hl.load(w, [tile_n, tile_k], extra_mask=(tile_k.index < k)[None, :])
            acc = torch.addmm(acc, xt, wt.T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _pad_n_mm_shifted_origin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    v = w.size(0)
    vp = (v + 7) // 8 * 8
    out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([0, 8], [m, vp]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            wt = hl.load(w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None])
            acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _pad_n_mm_multi_use(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    v = w.size(0)
    vp = (v + 7) // 8 * 8
    out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, vp]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        bias = hl.zeros([tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            wt = hl.load(w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None])
            acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
            bias = bias + wt.to(torch.float32).sum(dim=1)
        out[tile_m, tile_n] = (acc + bias[None, :]).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _plain_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _mma_candidates(bound: helion.runtime.kernel.BoundKernel) -> list[object]:
    found = []
    with bound._env, bound.host_function:
        for graph in bound.host_function.device_ir.graphs:
            for node in graph.graph.nodes:
                cand = analyze_cute_mma_node(
                    node, device_ir=bound.host_function.device_ir
                )
                if cand is not None:
                    found.append(cand)
    return found


class TestCuteTcgen05PaddedOperand(TestCase):
    def test_pad_n_mm_prefill_and_swapped_decode_admitted(self) -> None:
        with cpu_target():
            x = torch.empty((4096, 768), dtype=torch.bfloat16)
            w = torch.empty((50257, 768), dtype=torch.bfloat16)
            bound = cpu_bind(_pad_n_mm, (x, w))
            st = bound.config_spec.tcgen05
            self.assertTrue(st.search_enabled)
            self.assertTrue(st.matmul_operands_tma_provable)
            self.assertEqual(st.matmul_compile_time_static_extents, (4096, 50264, 768))
            cands = _mma_candidates(bound)
            self.assertEqual(len(cands), 1)
            self.assertTrue(cands[0].operands.has_padded_operand)
            self.assertEqual(cands[0].operands.rhs.padded_extent, (1, 50264))
            self.assertGreater(len(bound.config_spec.compiler_seed_configs), 0)

            # Swapped decode M=16 over padded vocab V=50257 (Vp=50264, not
            # divisible by 64 -> allowed_pid_types=('flat',)) gets flat 1-CTA
            # swapped seeds instead of zero seeds.
            x16 = torch.empty((16, 4096), dtype=torch.bfloat16)
            w16 = torch.empty((50257, 4096), dtype=torch.bfloat16)
            bound16 = cpu_bind(_pad_n_mm, (x16, w16))
            st16 = bound16.config_spec.tcgen05
            self.assertTrue(st16.search_enabled)
            self.assertTrue(st16.swap_ab)
            self.assertTrue(st16.matmul_operands_tma_provable)
            self.assertEqual(bound16.config_spec.allowed_pid_types, ("flat",))
            seeds16 = bound16.config_spec.compiler_seed_configs
            self.assertGreater(len(seeds16), 0)
            self.assertTrue(
                any(
                    s.config.get("pid_type") == "flat"
                    and s.config.get("tcgen05_cluster_m") == 1
                    and s.config.get("block_sizes") == [16, 64, 128]
                    for s in seeds16
                )
            )
            # Also verify plain matmul with M=16 and partial N=50264 gets the
            # same flat 1-CTA swapped seeds.
            bound_plain = cpu_bind(
                _plain_mm,
                (
                    torch.empty((16, 4096), dtype=torch.bfloat16),
                    torch.empty((50264, 4096), dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(bound_plain.config_spec.allowed_pid_types, ("flat",))
            self.assertGreater(len(bound_plain.config_spec.compiler_seed_configs), 0)

    def test_bounds_mask_soundness_rejections(self) -> None:
        with cpu_target():
            x = torch.empty((256, 128), dtype=torch.bfloat16)
            w = torch.empty((249, 128), dtype=torch.bfloat16)

            # Wrong bound (v - 1 != w.size(0)) must NOT be treated as TMA OOB.
            b_wrong = cpu_bind(_pad_n_mm_wrong_bound, (x, w))
            self.assertEqual(_mma_candidates(b_wrong), [])

            # Bounds mask on reduction axis K is declined.
            xk = torch.empty((256, 121), dtype=torch.bfloat16)
            wk = torch.empty((256, 121), dtype=torch.bfloat16)
            b_k = cpu_bind(_pad_k_masked, (xk, wk))
            self.assertEqual(_mma_candidates(b_k), [])

            # Non-zero loop origin is declined.
            b_shift = cpu_bind(_pad_n_mm_shifted_origin, (x, w))
            self.assertEqual(_mma_candidates(b_shift), [])

            # Multiple users of the masked load are declined.
            b_multi = cpu_bind(_pad_n_mm_multi_use, (x, w))
            self.assertEqual(_mma_candidates(b_multi), [])

            # Misaligned K stride (130 * 2 = 260 % 16 != 0) is rejected before
            # MMA planning so it keeps the masked hl.load path cleanly.
            x_mis = torch.empty((256, 130), dtype=torch.bfloat16)
            w_mis = torch.empty((249, 130), dtype=torch.bfloat16)
            b_mis = cpu_bind(_pad_n_mm, (x_mis, w_mis))
            self.assertEqual(_mma_candidates(b_mis), [])
            self.assertFalse(b_mis.config_spec.tcgen05.search_enabled)

    def test_bounds_mask_non_tma_paths_decline_and_render_masked(self) -> None:
        """Non-zero accumulator seeds, exact fp32, cute_flat_edge_tma=False,
        and non-tcgen05 warp tiles must decline TMA bounds-padding in both the
        specialized-MMA detectors and planner without dropping extra_mask."""

        @helion.kernel(static_shapes=True)
        def _pad_n_seeded(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            v = w.size(0)
            vp = (v + 7) // 8 * 8
            out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, vp]):
                acc = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
                for tile_k in hl.tile(k):
                    wt = hl.load(
                        w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None]
                    )
                    acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        @helion.kernel(static_shapes=True, dot_precision="ieee")
        def _pad_n_fp32_exact(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            v = w.size(0)
            vp = (v + 7) // 8 * 8
            out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, vp]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    wt = hl.load(
                        w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None]
                    )
                    acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        @helion.kernel(static_shapes=True, cute_flat_edge_tma=False)
        def _pad_n_no_flat_edge_tma(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            v = w.size(0)
            vp = (v + 7) // 8 * 8
            out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, vp]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    wt = hl.load(
                        w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None]
                    )
                    acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                out[tile_m, tile_n] = acc.to(out.dtype)
            return out

        with cpu_target():
            x = torch.empty((256, 128), dtype=torch.bfloat16)
            w = torch.empty((249, 128), dtype=torch.bfloat16)

            # Seeded accumulator must not enter tcgen05/universal scalar copy.
            b_seeded = cpu_bind(_pad_n_seeded, (x, w))
            code_seeded = b_seeded.to_triton_code(b_seeded.config_spec.default_config())
            self.assertNotIn("cute.nvgpu.tcgen05", code_seeded)
            self.assertRegex(code_seeded, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_seeded, r"for lane_\d+ in range\(")

            # Exact fp32 with cute_simt_mma=True must not raise
            # simt_owned_loop_declined.
            xf = torch.empty((128, 64), dtype=torch.float32)
            wf = torch.empty((121, 64), dtype=torch.float32)
            b_fp32 = cpu_bind(_pad_n_fp32_exact, (xf, wf))
            simt_cfg = helion.Config(
                **{
                    **b_fp32.config_spec.default_config().config,
                    "cute_simt_mma": True,
                }
            )
            code_fp32 = b_fp32.to_triton_code(simt_cfg)
            self.assertNotIn("cute.nvgpu.tcgen05", code_fp32)
            self.assertRegex(code_fp32, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_fp32, r"for lane_\d+ in range\(")

            # cute_flat_edge_tma=False must not emit mixed TMA+scalar OOB copy.
            b_no_tma = cpu_bind(_pad_n_no_flat_edge_tma, (x, w))
            code_no_tma = b_no_tma.to_triton_code(b_no_tma.config_spec.default_config())
            self.assertNotIn("cute.nvgpu.tcgen05", code_no_tma)
            self.assertRegex(code_no_tma, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_no_tma, r"for lane_\d+ in range\(")

            # Non-tcgen05 warp MMA (HELION_CUTE_MMA_IMPL=warp) with fixed small
            # tiles (16, 8, 16) must keep K lanes and render masked fallback.
            @helion.kernel(static_shapes=True)
            def _pad_n_fixed_small(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                m, k = x.size()
                v = w.size(0)
                vp = (v + 7) // 8 * 8
                out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
                for tile_m, tile_n in hl.tile([m, vp], block_size=[16, 8]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k, block_size=16):
                        wt = hl.load(
                            w, [tile_n, tile_k], extra_mask=(tile_n.index < v)[:, None]
                        )
                        acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
                    out[tile_m, tile_n] = acc.to(out.dtype)
                return out

            with mock.patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "warp"}):
                b_warp = cpu_bind(_pad_n_fixed_small, (x, w))
                code_warp = b_warp.to_triton_code(b_warp.config_spec.default_config())
            self.assertNotIn("cute.nvgpu.tcgen05", code_warp)
            self.assertRegex(code_warp, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_warp, r"for lane_\d+ in range\(")

            # Persistent one-CTA configs whose TMA schedule would drop to a
            # scalar fallback (N-edge + K-tail, or single partial K tile) must
            # decline before mma_mode removes K lanes and render the masked
            # generic lowering cleanly (matching pre-padded behavior).
            x_kt = torch.empty((4096, 4000), dtype=torch.bfloat16)
            w_kt = torch.empty((50257, 4000), dtype=torch.bfloat16)
            b_kt = cpu_bind(_pad_n_mm, (x_kt, w_kt))
            code_kt_def = b_kt.to_triton_code(b_kt.config_spec.default_config())
            self.assertTrue(code_kt_def)
            code_kt = b_kt.to_triton_code(
                helion.Config(
                    block_sizes=[128, 128, 128],
                    pid_type="persistent_blocked",
                    tcgen05_cluster_m=1,
                )
            )
            self.assertNotIn("cute.nvgpu.tcgen05", code_kt)
            self.assertRegex(code_kt, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_kt, r"for lane_\d+ in range\(")
            b_pk = cpu_bind(_pad_n_mm, (x, w))
            code_pk = b_pk.to_triton_code(
                helion.Config(
                    block_sizes=[128, 64, 256],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=1,
                    tcgen05_ab_stages=1,
                )
            )
            self.assertNotIn("cute.nvgpu.tcgen05", code_pk)
            self.assertRegex(code_pk, r"operator\.lt\(indices_\d+,")
            self.assertRegex(code_pk, r"for lane_\d+ in range\(")

            # Persistent one-CTA M-edge-only configs also drop TMA in the
            # planner and must decline before mma_mode removes K lanes.
            for m_sz, k_sz, bs in (
                (192, 512, [128, 64, 64]),
                (200, 128, [128, 128, 64]),
            ):
                b_me = cpu_bind(
                    _pad_n_mm,
                    (
                        torch.empty((m_sz, k_sz), dtype=torch.bfloat16),
                        torch.empty((249, k_sz), dtype=torch.bfloat16),
                    ),
                )
                code_me = b_me.to_triton_code(
                    helion.Config(
                        block_sizes=bs,
                        pid_type="persistent_blocked",
                        tcgen05_cluster_m=1,
                    )
                )
                self.assertNotIn("cute.nvgpu.tcgen05", code_me)
                self.assertRegex(code_me, r"operator\.lt\(indices_\d+,")
                self.assertRegex(code_me, r"for lane_\d+ in range\(")

            # Persistent 2x2 N-edge configs outside n_edge_cluster_schedule_config_supported
            # (bn=64 or non-default l2_groupings) must decline before mma_mode
            # instead of raising BackendUnsupported.
            for m_sz, v_sz, k_sz, cfg_kw in (
                (
                    512,
                    217,
                    128,
                    {
                        "block_sizes": [256, 64, 64],
                        "pid_type": "persistent_blocked",
                        "tcgen05_cluster_m": 2,
                        "tcgen05_cluster_n": 2,
                    },
                ),
                (
                    256,
                    441,
                    512,
                    {
                        "block_sizes": [256, 128, 64],
                        "pid_type": "persistent_interleaved",
                        "tcgen05_cluster_m": 2,
                        "tcgen05_cluster_n": 2,
                        "l2_groupings": [2],
                    },
                ),
            ):
                b_2x2 = cpu_bind(
                    _pad_n_mm,
                    (
                        torch.empty((m_sz, k_sz), dtype=torch.bfloat16),
                        torch.empty((v_sz, k_sz), dtype=torch.bfloat16),
                    ),
                )
                code_2x2 = b_2x2.to_triton_code(helion.Config(**cfg_kw))
                self.assertNotIn("cute.nvgpu.tcgen05", code_2x2)
                self.assertRegex(code_2x2, r"operator\.lt\(indices_\d+,")
                self.assertRegex(code_2x2, r"for lane_\d+ in range\(")


@pytest.mark.parametrize("bn", [8, 64])
def test_the_index_of_a_mask_adds_no_warps(bn: int) -> None:
    # The launch took 8 warps from the index of 8 columns. Six have a role, and the
    # kernel hung at the barrier where the threads of these six meet.
    args = (
        torch.empty(309, 480, dtype=torch.bfloat16),
        torch.empty(1001, 480, dtype=torch.bfloat16),
    )
    config = helion.Config(
        block_sizes=[128, bn, 64], loop_orders=[[0, 1]], pid_type="flat"
    )
    with gb300_target():
        code = cpu_bind(_pad_n_mm, args).to_code(config)
    assert "cute.nvgpu.tcgen05" in code
    assert "block=(32, 6, 1)" in code
