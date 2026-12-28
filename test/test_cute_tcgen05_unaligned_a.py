"""CPU codegen and SM100 GPU soundness tests for the boundary-masked
``tma_shifted`` unaligned-A ``tcgen05`` prologue."""

from __future__ import annotations

import gc
import unittest

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05.operand_prologue import TmaShiftedSpec
from helion._compiler.cute.tcgen05_config import surface as tcgen05_surface
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY,
)
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _unaligned_a_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _unaligned_a_gemm_relu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc).to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _unaligned_a_gemm_fp32_out(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _unaligned_a_gemm_reassigned_n(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    n = n + 8
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _unaligned_a_gemm_annassign_out(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out: torch.Tensor = out.to(torch.float32)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _unaligned_a_gemm_param_before_alias(
    x: torch.Tensor, w: torch.Tensor, m: int
) -> torch.Tensor:
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    m, k = x.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    autotune_effort="none",
    cute_stage_unaligned_operands=False,
)
def _unaligned_a_gemm_into_out(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


class TestCuteTcgen05TmaShiftedCPU(unittest.TestCase):
    def test_shifted_single_k_tile_uses_two_b_coordinates(self) -> None:
        with mock_cuda_unavailable(), cpu_target():
            a = torch.empty((256, 72), dtype=torch.bfloat16)[:, 1:65]
            b = torch.empty((64, 168), dtype=a.dtype)[:, :128]
            bound = cpu_bind(_unaligned_a_gemm, (a, b))
            code = bound.to_code(bound.config_spec.default_config())
            self.assertIn("cute.make_layout((tma_tensor_b.shape[0], 65)", code)
            self.assertIn(
                "cute.domain_offset((0, cutlass.Int32(-1)), tcgen05_tma_b_coords)",
                code,
            )
            # Contiguous rows of 125 start at every offset within a packet.
            # Groups of rows shift by 0 to 7, and 125 + 7 needs two tiles.
            a = torch.empty((4096, 125), dtype=a.dtype)
            b = torch.empty((125, 256), dtype=a.dtype)
            code = cpu_bind(_unaligned_a_gemm, (a, b)).to_code(
                helion.Config(block_sizes=[128, 128, 128])
            )
            self.assertIn("cute.make_layout((tma_tensor_b.shape[0], 132)", code)
            self.assertIn(
                "cute.domain_offset((0, -tcgen05_ts_dsh), tcgen05_tma_b_coords)", code
            )

    def test_tma_shifted_codegen_and_declines(self) -> None:
        bf = torch.bfloat16
        with mock_cuda_unavailable(), cpu_target():
            # 1. Contiguous odd-K (pad_k_mm shape): tma_shifted g=8, zero host staging.
            x_odd = torch.empty((4096, 4093), dtype=bf)
            w_odd = torch.empty((4093, 4096), dtype=bf)
            bk_odd = cpu_bind(_unaligned_a_gemm, (x_odd, w_odd))
            self.assertEqual(
                bk_odd.config_spec.tcgen05.prologue_raw_mode, "tma_shifted"
            )
            code_odd = bk_odd.to_code(bk_odd.config_spec.compiler_seed_configs[0])
            self.assertNotIn("_helion_stage_copy", code_odd)
            self.assertIn("_cute_mask_range_u4_b16", code_odd)
            self.assertIn("d_row_group", code_odd)
            self.assertIn("domain_offset", code_odd)

            # 2. Misaligned-base slice (slice_mm off=1, 3): tma_shifted g=1,
            #    and mode survives GC of the example inputs (cache-key residue).
            parent = torch.empty((2048, 1032), dtype=bf)
            w_sl = torch.empty((1024, 1024), dtype=bf)
            for off in (1, 3):
                a_mis = parent[:, off : off + 1024]
                bk_mis = cpu_bind(_unaligned_a_gemm, (a_mis, w_sl))
                self.assertEqual(
                    bk_mis.config_spec.tcgen05.prologue_raw_mode, "tma_shifted"
                )
                code_mis = bk_mis.to_code(bk_mis.config_spec.compiler_seed_configs[0])
                self.assertIn("_cute_mask_range_u4_b16", code_mis)
                self.assertIn("domain_offset", code_mis)
                self.assertNotIn("d_row_group", code_mis)

            tmp_parent = torch.empty((512, 1032), dtype=bf)
            tmp_a = tmp_parent[:, 1:1025]
            bk_gc = cpu_bind(_unaligned_a_gemm, (tmp_a, w_sl))
            del tmp_a, tmp_parent
            gc.collect()
            code_gc = bk_gc.to_code(bk_gc.config_spec.compiler_seed_configs[0])
            self.assertIn("_cute_mask_range_u4_b16", code_gc)

            # 3. Aligned slice (off=0): stays on plain TMA (zero regression).
            a_al = parent[:, 0:1024]
            bk_al = cpu_bind(_unaligned_a_gemm, (a_al, w_sl))
            self.assertEqual(bk_al.config_spec.tcgen05.prologue_raw_mode, "inplace")

            # 4. Non-plain epilogue and fp32 destination on odd-K both keep host
            #    staging (matching the matcher's 16-bit plain-store predicate).
            bk_relu = cpu_bind(_unaligned_a_gemm_relu, (x_odd, w_odd))
            code_relu = bk_relu.to_code(bk_relu.config_spec.default_config())
            self.assertIn("_helion_stage_copy", code_relu)
            bk_f32 = cpu_bind(_unaligned_a_gemm_fp32_out, (x_odd, w_odd))
            self.assertFalse(bk_f32.config_spec.tcgen05.prologue_active)
            code_f32 = bk_f32.to_code(bk_f32.config_spec.default_config())
            self.assertIn("_helion_stage_copy", code_f32)
            for reassigned_fn in (
                _unaligned_a_gemm_reassigned_n,
                _unaligned_a_gemm_annassign_out,
            ):
                bk_ra = cpu_bind(reassigned_fn, (x_odd, w_odd))
                self.assertFalse(bk_ra.config_spec.tcgen05.prologue_active)
                code_ra = bk_ra.to_code(bk_ra.config_spec.default_config())
                self.assertIn("_helion_stage_copy", code_ra)
            bk_pm = cpu_bind(_unaligned_a_gemm_param_before_alias, (x_odd, w_odd, 4104))
            self.assertFalse(bk_pm.config_spec.tcgen05.prologue_active)
            code_pm = bk_pm.to_code(bk_pm.config_spec.default_config())
            self.assertIn("_helion_stage_copy", code_pm)

            # 5. Non-plain output destinations (SIMT unaligned stride, col-major,
            #    or larger than GEMM) and non-contiguous odd strides decline
            #    tma_shifted cleanly.
            x_rg = torch.empty((2048, 1021), dtype=bf)
            w_rg = torch.empty((1021, 512), dtype=bf)
            for bad_out in (
                torch.empty((2048, 513), dtype=bf)[:, :512],
                torch.empty((512, 2048), dtype=bf).T,
                torch.empty((4096, 512), dtype=bf),
            ):
                bk_bad = cpu_bind(_unaligned_a_gemm_into_out, (x_rg, w_rg, bad_out))
                self.assertFalse(bk_bad.config_spec.tcgen05.prologue_active)

            x_nc = torch.empty((2048, 1025), dtype=bf)[:, :1021]
            bk_nc = helion.kernel(
                _unaligned_a_gemm.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
                cute_stage_unaligned_operands=False,
            )._bind_isolated((x_nc, w_rg))
            self.assertFalse(bk_nc.config_spec.tcgen05.prologue_active)

    def test_shifted_rows_use_tma_across_output_edges(self) -> None:
        with mock_cuda_unavailable(), cpu_target():
            for m, n, k, offset in (
                (64, 128, 1024, 1),
                (128, 256, 1024, 1),
                (256, 128, 1024, 1),
                (100, 512, 4096, 1),
                (200, 512, 4096, 1),
                (128, 384, 4096, 1),
                (320, 264, 1024, 1),
                (300, 264, 1000, 1),
                (300, 96, 1000, 1),
                (512, 136, 1024, 1),
                (300, 256, 1024, 1),
                (512, 384, 256, 1),
                (509, 384, 251, 3),
            ):
                stride = (k + offset + 7) // 8 * 8
                a = torch.empty((m, stride), dtype=torch.bfloat16)[
                    :, offset : offset + k
                ]
                b = torch.empty((k, n), dtype=a.dtype)
                bound = cpu_bind(_unaligned_a_gemm, (a, b))
                code = bound.to_code(bound.config_spec.default_config())
                self.assertIn("_cute_mask_range_u4_b16", code)
                self.assertIn(f"cute.domain_offset((0, cutlass.Int32(-{offset}))", code)
                self.assertIn(f"x.storage_offset() < {offset}", code)
                self.assertNotIn("_helion_stage_copy", code)
                self.assertNotIn("for _load_i", code)

    def test_shifted_rows_keep_the_prologue_on_partial_m_and_k(self) -> None:
        with gb300_target(), forbid_cuda_work():
            a = torch.empty((96, 96), dtype=torch.bfloat16)[:, 6:86]
            b = torch.empty((80, 600), dtype=a.dtype)[:, :592]
            bound = _unaligned_a_gemm_relu._bind_isolated((a, b))
            code = bound.to_code(bound.config_spec.default_config())
            self.assertIn("_cute_mask_range_u4_b16", code)
            self.assertIn("cute.gemm(", code)

    def test_shifted_and_precopied_seeds_share_a_binding(self) -> None:
        with gb300_target(), forbid_cuda_work():
            a = torch.empty((765, 4104), dtype=torch.float16)[:, 2:4098]
            b = torch.empty((4096, 184), dtype=a.dtype)[:, :172]
            bound = _unaligned_a_gemm._bind_isolated((a, b))
            default = bound.config_spec.default_config()
            shifted = bound.to_code(default)
            self.assertIn("_cute_mask_range_u4_b16", shifted)
            self.assertNotIn("_helion_stage_copy", shifted)
            key = "tcgen05_prologue_precopy"
            seeds = bound.config_spec.compiler_seed_configs
            self.assertEqual({seed.get(key) for seed in seeds}, {True, False})
            flat_seed = next(seed for seed in seeds if seed.get(key))
            self.assertEqual(flat_seed.block_sizes, [128, 8, 128])
            self.assertEqual(flat_seed.pid_type, "flat")
            copied = bound.to_code(flat_seed)
            self.assertIn("_helion_stage_copy", copied)
            self.assertIn("torch.empty((765, 4160)", copied)
            self.assertIn("_helion_cute_launches = 2", copied)
            self.assertNotIn("_helion_cute_launches", shifted)
            self.assertIn("cute.gemm(", copied)
            self.assertNotIn("_cute_mask_range_u4_b16", copied)
            # A saved flat config has no prologue knob. Reuse its old
            # staged MMA, or it emits a scalar loop over 128 K lanes.
            flat = helion.Config(block_sizes=[128, 8, 128], pid_type="flat")
            legacy = bound.to_code(flat)
            self.assertIn("_helion_stage_copy", legacy)
            self.assertIn("cute.gemm(", legacy)
            self.assertEqual(shifted, bound.to_code(default))

    def test_flat_fallback_keeps_the_original_input(self) -> None:
        with gb300_target(), forbid_cuda_work():
            a = torch.empty((1024, 1032), dtype=torch.float16)[:, 1:1025]
            b = torch.empty((1024, 512), dtype=a.dtype)
            bound = _unaligned_a_gemm._bind_isolated((a, b))
            flat = helion.Config(block_sizes=[256, 128, 64], pid_type="flat")
            code = bound.to_code(flat)
            self.assertNotIn("_helion_stage_copy", code)
            self.assertNotIn("_helion_cute_launches", code)
            self.assertIn("for lane_", code)

    def test_shifted_rows_require_space_for_the_prefix(self) -> None:
        with mock_cuda_unavailable(), cpu_target():
            dtype = torch.bfloat16
            data = bytearray(2 * 300 * 1008 + 16)
            start = -torch.frombuffer(data, dtype=dtype).data_ptr() % 16
            parent = torch.frombuffer(data, dtype=dtype, offset=start, count=300 * 1008)
            view = parent.view(300, 1008)[:, 1:1001]
            other = torch.frombuffer(
                data, dtype=dtype, offset=start + 2, count=300 * 1008
            )
            no_prefix = other.view(300, 1008)[:, :1000]
            self.assertEqual(view.data_ptr(), no_prefix.data_ptr())
            w = torch.empty((1000, 264), dtype=dtype)
            with_prefix = _unaligned_a_gemm.bind((view, w))
            without = _unaligned_a_gemm.bind((no_prefix, w))
            self.assertIsNot(with_prefix, without)
            self.assertIn(
                "_cute_mask_range_u4_b16",
                with_prefix.to_code(with_prefix.config_spec.default_config()),
            )
            self.assertIn(
                "_helion_stage_copy",
                without.to_code(without.config_spec.default_config()),
            )

    def test_shifted_rows_keep_staging_without_a_device_prologue(self) -> None:
        with mock_cuda_unavailable(), cpu_target():
            for m, n, k in ((32, 128, 8192), (8192, 256, 32), (256, 32, 1024)):
                a = torch.empty((m, k + 8), dtype=torch.bfloat16)[:, 1 : 1 + k]
                b = torch.empty((k, n), dtype=a.dtype)
                bound = cpu_bind(_unaligned_a_gemm, (a, b))
                code = bound.to_code(bound.config_spec.default_config())
                self.assertIn("_helion_stage_copy", code)
                self.assertIn("tcgen05_ab_tma", code)

    def test_tma_shifted_seeds_clc_epi32_and_hides_invalid_search_knobs(self) -> None:
        with cpu_target():
            x = torch.empty((8192, 4095), dtype=torch.bfloat16)
            w = torch.empty((4095, 4096), dtype=torch.bfloat16)
            bk = cpu_bind(_unaligned_a_gemm, (x, w))
            state = bk.config_spec._cute_tcgen05_config
            self.assertEqual(state.prologue_raw_mode, "tma_shifted")
            self.assertFalse(tcgen05_surface.fallback_cluster_search_enabled(state))
            frags = tcgen05_surface.optional_fragments(state, for_search=True)
            xw_frag = frags[TCGEN05_PROLOGUE_XFORM_WARPS_CONFIG_KEY]
            self.assertEqual(tuple(xw_frag.search_choices), (4,))
            clc_epi32 = [
                s
                for _flat, s in ConfigGeneration(
                    bk.config_spec
                ).seed_flat_config_pairs()
                if s.config.get("tcgen05_persistence_model") == "clc_persistent"
                and s.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
                and s.config.get("tcgen05_l2_swizzle_size") == 8
                and s.config.get("l2_groupings") == [1]
            ]
            self.assertEqual(len(clc_epi32), 1)
            self.assertEqual(clc_epi32[0].config.get("tcgen05_ab_stages"), 6)
            norm = dict(clc_epi32[0].config)
            bk.config_spec.normalize(norm, _fix_invalid=True)
            self.assertEqual(norm, clc_epi32[0].config)
            code = bk.to_code(clc_epi32[0])
            self.assertIn("PipelineClcFetchAsync", code)
            self.assertIn("mask_range_u4_b16", code)
            # Explicit non-(128, 32) epilogue subtile overrides (e.g. 128x64)
            # stay accepted on the validation surface (for_search=False).
            epi64_cfg = {
                "block_sizes": [256, 256, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 2,
                "tcgen05_c_stages": 2,
                "tcgen05_layout_strategy": "explicit_epi_tile",
                "tcgen05_layout_overrides_epi_tile_m": 128,
                "tcgen05_layout_overrides_epi_tile_n": 64,
                "tcgen05_layout_overrides_d_store_box_n": 64,
            }
            bk.config_spec.normalize(epi64_cfg, _fix_invalid=False)
            self.assertIn("mask_range_u4_b16", bk.to_code(helion.Config(**epi64_cfg)))

            for n_un in (384, 520):
                a_nb = torch.empty((2048, 1021), dtype=torch.bfloat16)
                b_nb = torch.empty((1021, n_un), dtype=torch.bfloat16)
                bk_nb = cpu_bind(_unaligned_a_gemm, (a_nb, b_nb))
                self.assertFalse(bk_nb.config_spec.tcgen05.prologue_active)
                code_nb = bk_nb.to_code(bk_nb.config_spec.default_config())
                self.assertIn("_helion_stage_copy_0_", code_nb)
                self.assertIn("tcgen05_ab_tma", code_nb)

            # Tight max_shift bound for row_group > 1 avoids an empty extra K tile
            # (e.g. K=122, gcd(122, 8)=2 -> row_group=4, max_shift=6, not 7).
            self.assertEqual(
                TmaShiftedSpec(row_group=4, k_extent=122, base_shift=0).max_shift, 6
            )
            self.assertEqual(
                TmaShiftedSpec(row_group=4, k_extent=122, base_shift=0).total_k_tiles(
                    64
                ),
                2,
            )


class TestCuteTcgen05TmaShiftedGPU(unittest.TestCase):
    @pytest.mark.cuda
    @skipIfNotCUDA()
    def test_shifted_and_precopied_seeds_mask_both_ends(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 requires SM100")
        for m, pitch, offset, k, n, rhs_pitch, dtype in (
            (765, 4104, 2, 4096, 172, 184, torch.float16),
            (300, 1008, 1, 1000, 264, 272, torch.bfloat16),
        ):
            a = torch.full((m, pitch), float("nan"), device=DEVICE, dtype=dtype)
            x = a[:, offset : offset + k].random_(-1, 2)
            w = torch.empty((k, rhs_pitch), device=DEVICE, dtype=dtype)[:, :n].random_(
                -1, 2
            )
            expected = (x.float() @ w.float()).to(dtype)
            bound = _unaligned_a_gemm.bind((x, w))
            for precopy in (True, False):
                seed = next(
                    cfg
                    for cfg in bound.config_spec.compiler_seed_configs
                    if cfg.get("tcgen05_prologue_precopy") is precopy
                )
                run = bound.compile_config(seed)
                torch.testing.assert_close(
                    run(x, w), expected, rtol=0, atol=0, check_stride=True
                )

    @pytest.mark.cuda
    @skipIfNotCUDA()
    def test_shifted_rows_clip_both_axes(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 requires SM100")
        # Exercise both 16-bit formats across the four store boundaries.
        # The explicit one-CTA config uses a 64-row MMA on M below 128.
        for dtype, m, n, k, shift in (
            (torch.bfloat16, 512, 384, 256, 1),  # N edge
            (torch.bfloat16, 509, 384, 251, 3),  # M, N and K edges
            (torch.float16, 95, 384, 251, 3),  # 64-row MMA, M edge
            (torch.float16, 92, 264, 1000, 7),  # 64-row MMA, both edges
        ):
            stride = (k + shift + 7) // 8 * 8
            x = torch.full((m + 3, stride), float("nan"), device=DEVICE, dtype=dtype)
            a = x[2:-1, shift : shift + k].random_(0, 3)
            b = torch.empty((k, n), device=DEVICE, dtype=dtype).random_(0, 3)
            bound = _unaligned_a_gemm.bind((a, b))
            if m < 128:
                cfg = helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="persistent_blocked",
                    tcgen05_cluster_m=1,
                    tcgen05_cluster_n=1,
                )
            else:
                cfg = bound.config_spec.default_config()
            code = bound.to_code(cfg)
            self.assertIn("_cute_mask_range_u4_b16", code)
            if m < 128:
                self.assertIn("'bm': 64", code)
            run = bound.compile_config(cfg)
            torch.testing.assert_close(
                run(a, b), (a.float() @ b.float()).to(dtype), rtol=0, atol=0
            )
            # Same pointer as a, but the storage starts at that pointer.
            storage = x.untyped_storage()[a.storage_offset() * x.element_size() :]
            no_prefix = x.new_empty(0).set_(storage, 0, a.shape, a.stride())
            self.assertEqual(no_prefix.data_ptr(), a.data_ptr())
            with self.assertRaisesRegex(RuntimeError, "aligned prefix"):
                run(no_prefix, b)
            with self.assertRaisesRegex(RuntimeError, "address residue"):
                run(x[2:-1, :k], b)

    @pytest.mark.cuda
    @skipIfNotCUDA()
    def test_tma_shifted_inf_nan_soundness(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 requires SM100")
        torch.manual_seed(0)
        # 1. Contiguous odd-K (pad_k_mm, g=8) with inf/NaN at BOTH heads and
        #    tails of adjacent rows (unmasked shift migration produces NaN).
        for dtype in (torch.bfloat16, torch.float16):
            m, k, n = 2048, 1021, 512
            x = torch.randn((m, k), device=DEVICE, dtype=dtype) * 0.25
            w = torch.randn((k, n), device=DEVICE, dtype=dtype) * 0.25
            poisoned = (1, 3, 6)
            for r in poisoned:
                x[r, 0] = float("inf")
                x[r, 1] = float("nan")
                x[r, k - 1] = float("-inf")
                x[r, k - 2] = float("nan")
            bk = helion.kernel(
                _unaligned_a_gemm.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ).bind((x, w))
            self.assertEqual(bk.config_spec.tcgen05.prologue_raw_mode, "tma_shifted")
            out = bk.compile_config(bk.config_spec.compiler_seed_configs[0])(x, w)
            ref = (x.float() @ w.float()).to(dtype)
            ok_rows = [r for r in range(m) if r not in poisoned]
            self.assertTrue(torch.isfinite(out[ok_rows]).all())
            torch.testing.assert_close(out[ok_rows], ref[ok_rows], atol=5e-2, rtol=2e-2)

        # 2. Misaligned-base slice (slice_mm, g=1) with inf/NaN in parent padding.
        for off in (1, 3):
            parent = (
                torch.randn((512, 1024 + 8), device=DEVICE, dtype=torch.bfloat16) * 0.25
            )
            parent[:, :off] = float("inf")
            parent[:, off + 1024 :] = float("nan")
            a_sl = parent[:, off : off + 1024]
            w_sl = torch.randn((1024, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
            bk_sl = helion.kernel(
                _unaligned_a_gemm.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ).bind((a_sl, w_sl))
            self.assertEqual(bk_sl.config_spec.tcgen05.prologue_raw_mode, "tma_shifted")
            out_sl = bk_sl.compile_config(bk_sl.config_spec.compiler_seed_configs[0])(
                a_sl, w_sl
            )
            ref_sl = (a_sl.float() @ w_sl.float()).to(torch.bfloat16)
            self.assertTrue(torch.isfinite(out_sl).all())
            torch.testing.assert_close(out_sl, ref_sl, atol=5e-2, rtol=2e-2)

        # 3. CLC-persistent + explicit (128, 32) epilogue subtile at ab_stages=6.
        x_clc = torch.randn((2048, 1023), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w_clc = torch.randn((1023, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
        bk_clc = helion.kernel(
            _unaligned_a_gemm.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
        ).bind((x_clc, w_clc))
        clc_seeds = [
            s
            for s in bk_clc.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
        ]
        self.assertTrue(clc_seeds, "expected clc_persistent epi32 seed for tma_shifted")
        self.assertEqual(clc_seeds[0].config.get("tcgen05_ab_stages"), 6)
        out_clc = bk_clc.compile_config(clc_seeds[0])(x_clc, w_clc)
        ref_clc = (x_clc.float() @ w_clc.float()).to(torch.bfloat16)
        torch.testing.assert_close(out_clc, ref_clc, atol=5e-2, rtol=2e-2)

    @pytest.mark.cuda
    @skipIfNotCUDA()
    def test_shifted_single_k_tile_keeps_the_last_term(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 requires SM100")
        for dtype, shift in ((torch.bfloat16, 1), (torch.float16, 7)):
            a = torch.zeros((256, 72), dtype=dtype, device=DEVICE)[
                :, shift : shift + 64
            ]
            b = torch.zeros((64, 168), dtype=dtype, device=DEVICE)[:, :128]
            a[:, -1] = 1
            b[-1, :] = 1
            bound = _unaligned_a_gemm.bind((a, b))
            cfg = bound.config_spec.default_config()
            self.assertEqual(cfg["block_sizes"][2], 64)
            out = bound.compile_config(cfg)(a, b)
            torch.testing.assert_close(out, a @ b, rtol=0, atol=0)
        a = torch.zeros((4096, 125), dtype=torch.bfloat16, device=DEVICE)
        b = torch.zeros((125, 256), dtype=a.dtype, device=DEVICE)
        a[:, -1] = 1
        b[-1, :] = 1
        cfg = helion.Config(block_sizes=[128, 128, 128])
        out = _unaligned_a_gemm.bind((a, b)).compile_config(cfg)(a, b)
        torch.testing.assert_close(out, a @ b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
