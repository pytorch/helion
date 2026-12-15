from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion._compiler.cute.pipeline_smem import Tcgen05PipelineSmemFacts
from helion._compiler.cute.pipeline_smem import prologue_extra_smem_bytes
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_config import smem as tcgen05_smem
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_operand_prologue_kernels import k_chan_nk_b
from helion._testing.cute_operand_prologue_kernels import k_dropout_bwd_a
from helion._testing.cute_operand_prologue_kernels import k_gelu_a
from helion._testing.cute_operand_prologue_kernels import k_grp_kn_b
from helion._testing.cute_operand_prologue_kernels import k_grp_nk_b
from helion._testing.cute_operand_prologue_kernels import k_i4sym_b
from helion._testing.cute_operand_prologue_kernels import k_i4zp_b
from helion._testing.cute_operand_prologue_kernels import k_swiglu_a

pytestmark = pytest.mark.cpu_only


def _coop_cfg(xform_warps: int = 8, ab_stages: int = 4) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_blocked",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_persistence_model="static_persistent",
        tcgen05_flat_role_coordinates=False,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_ab_stages=ab_stages,
        tcgen05_c_stages=2,
        tcgen05_prologue_xform_warps=xform_warps,
    )


def _wide_n_cfg(xform_warps: int = 8, ab_stages: int = 3) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 512, 64],
        pid_type="persistent_blocked",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_persistence_model="static_persistent",
        tcgen05_flat_role_coordinates=False,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=ab_stages,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_prologue_xform_warps=xform_warps,
    )


@onlyBackends(["cute"])
class TestCuteTcgen05PrologueSchedules(TestCase):
    def test_decode_swap_ab_and_persistent_split_k_codegen(self) -> None:
        with forbid_cuda_work(), gb300_target():
            w_nk_bf16 = torch.empty((2048, 2048), dtype=torch.bfloat16).t()
            w_nk_i8 = torch.empty((2048, 2048), dtype=torch.int8)
            w_kn_i8 = torch.empty((2048, 2048), dtype=torch.int8)
            s_chan = torch.empty((2048,), dtype=torch.float32)
            s_grp_nk = torch.empty((2048, 16), dtype=torch.float32)
            s_grp_kn = torch.empty((16, 2048), dtype=torch.float32)
            wq_t = torch.empty((2048, 1024), dtype=torch.uint8).t()
            s_i4 = torch.empty((16, 2048), dtype=torch.bfloat16)
            z_i4 = torch.empty((16, 2048), dtype=torch.bfloat16)

            cases = [
                (
                    "gelu_m1",
                    k_gelu_a,
                    (torch.empty((1, 2048), dtype=torch.bfloat16), w_nk_bf16),
                    "B",
                ),
                (
                    "gelu_m32",
                    k_gelu_a,
                    (torch.empty((32, 2048), dtype=torch.bfloat16), w_nk_bf16),
                    "B",
                ),
                (
                    "swiglu_m8",
                    k_swiglu_a,
                    (
                        torch.empty((8, 2048), dtype=torch.bfloat16),
                        torch.empty((8, 2048), dtype=torch.bfloat16),
                        w_nk_bf16,
                    ),
                    "B",
                ),
                (
                    "chan_nk_m1",
                    k_chan_nk_b,
                    (torch.empty((1, 2048), dtype=torch.bfloat16), w_nk_i8, s_chan),
                    "A",
                ),
                (
                    "grp_nk_m16",
                    k_grp_nk_b,
                    (torch.empty((16, 2048), dtype=torch.bfloat16), w_nk_i8, s_grp_nk),
                    "A",
                ),
                (
                    "grp_kn_m16",
                    k_grp_kn_b,
                    (torch.empty((16, 2048), dtype=torch.bfloat16), w_kn_i8, s_grp_kn),
                    "A",
                ),
                (
                    "i4sym_m8",
                    k_i4sym_b,
                    (torch.empty((8, 2048), dtype=torch.bfloat16), wq_t, s_i4),
                    "A",
                ),
                (
                    "i4zp_m16",
                    k_i4zp_b,
                    (torch.empty((16, 2048), dtype=torch.bfloat16), wq_t, s_i4, z_i4),
                    "A",
                ),
            ]
            for name, kernel, args, expected_side in cases:
                with self.subTest(case=name):
                    bk = cpu_bind(kernel, args)
                    state = bk.config_spec._cute_tcgen05_config
                    self.assertTrue(state.swap_ab, name)
                    self.assertTrue(state.prologue_active, name)
                    self.assertEqual(state.prologue_side, expected_side, name)
                    decode_seeds = tcgen05_seeds.swapped_decode_prologue_seed_configs(
                        state
                    )
                    self.assertTrue(decode_seeds, name)
                    self.assertGreater(
                        decode_seeds[0].config.get("tcgen05_split_k", 1), 1, name
                    )
                    code = bk.to_code(decode_seeds[0])
                    ast.parse(code)
                    if name in (
                        "chan_nk_m1",
                        "grp_nk_m16",
                        "grp_kn_m16",
                        "i4sym_m8",
                        "i4zp_m16",
                    ):
                        self.assertEqual(
                            decode_seeds[0].config.get("tcgen05_a_source"), "tmem", name
                        )
                        self.assertIn("tcgen05_tmem_a_pipe", code, name)
                    else:
                        self.assertIn("tcgen05_prologue_ready_mbar", code, name)
                    self.assertIn("tcgen05_split_k_tile_begin", code, name)
                    self.assertIn("tcgen05_split_k_tile_end", code, name)

    def test_decode_narrow_bn8_and_flat_split_k_refusal(self) -> None:
        with forbid_cuda_work(), gb300_target():
            w_nk = torch.empty((2048, 2048), dtype=torch.bfloat16).t()
            bk = cpu_bind(
                k_gelu_a, (torch.empty((8, 2048), dtype=torch.bfloat16), w_nk)
            )
            cfg_bn8 = helion.Config(
                block_sizes=[8, 64, 64],
                pid_type="persistent_blocked",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_persistence_model="static_persistent",
                tcgen05_flat_role_coordinates=False,
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_split_k=4,
                tcgen05_prologue_xform_warps=4,
            )
            code = bk.to_code(cfg_bn8)
            ast.parse(code)
            self.assertIn("tcgen05_prologue_ready_mbar", code)
            self.assertIn("tcgen05_split_k_tile_begin", code)

            # Flat pid_type + split_k > 1 is refused on prologue kernels.
            flat_cfg = helion.Config(
                block_sizes=[16, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_split_k=2,
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk.to_code(flat_cfg)

    def test_coop_n2_dsmem_forwarding_and_smem_pricing(self) -> None:
        with forbid_cuda_work(), gb300_target():
            x = torch.empty((1024, 1024), dtype=torch.bfloat16)
            u = torch.empty((1024, 1024), dtype=torch.bfloat16)
            keep = torch.empty((1024, 1024), dtype=torch.bool)
            w = torch.empty((1024, 1024), dtype=torch.bfloat16)
            for name, kernel, args in [
                ("gelu", k_gelu_a, (x, w)),
                ("swiglu", k_swiglu_a, (x, u, w)),
                ("dropout_bwd", k_dropout_bwd_a, (x, keep, w)),
            ]:
                with self.subTest(case=name):
                    bk = cpu_bind(kernel, args)
                    state = bk.config_spec._cute_tcgen05_config
                    self.assertTrue(state.prologue_can_coop_n2, name)
                    for xw in (4, 8):
                        code = bk.to_code(_coop_cfg(xform_warps=xw, ab_stages=4))
                        ast.parse(code)
                        self.assertIn("_cute_cpasync_bulk_s2cluster", code, name)
                        self.assertIn("tcgen05_prologue_coop_rx_mbar", code, name)
                        self.assertIn("tcgen05_prologue_coop_fwd_state", code, name)
                        self.assertIn("barrier_id=8", code, name)

            # Verify side-2D SMEM halves under coop_n=2 while adding 1 mbar/stage.
            facts_swiglu = Tcgen05PipelineSmemFacts(
                capacity_bytes=228 * 1024,
                input_dtype_bytes=2,
                output_dtype_bytes=2,
                prologue_active=True,
                prologue_side="A",
                prologue_raw_mode="inplace",
                prologue_raw_itemsize=2,
                prologue_side_2d_modes=("sw128",),
                prologue_side_2d_itemsizes=(2,),
            )
            c1_bytes = prologue_extra_smem_bytes(
                facts_swiglu, bm=256, bn=256, bk=64, ab_stages=4, cluster_m=2, coop_n=1
            )
            c2_bytes = prologue_extra_smem_bytes(
                facts_swiglu, bm=256, bn=256, bk=64, ab_stages=4, cluster_m=2, coop_n=2
            )
            self.assertLess(c2_bytes, c1_bytes)
            bk_sw = cpu_bind(k_swiglu_a, (x, u, w))
            st_sw = bk_sw.config_spec._cute_tcgen05_config
            cap_c1 = tcgen05_smem.max_ab_stages_that_fit(
                st_sw, bm=256, bn=256, bk=64, cluster_m=2, cluster_n=1
            )
            cap_c2 = tcgen05_smem.max_ab_stages_that_fit(
                st_sw, bm=256, bn=256, bk=64, cluster_m=2, cluster_n=2
            )
            self.assertGreaterEqual(cap_c2, cap_c1)

            # Explicit cta_group="two" + cluster (2, 2) must price coop_n=2
            # consistently across pipeline_smem_bytes / pair_ab_stage_fit.
            cfg_sw_c2 = {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_blocked",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_flat_role_coordinates": False,
                "tcgen05_cta_group": "two",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 2,
                "tcgen05_ab_stages": 6,
                "tcgen05_c_stages": 2,
                "tcgen05_prologue_xform_warps": 8,
            }
            fit_pair_c2 = tcgen05_smem.pair_ab_stage_fit(
                st_sw, cfg_sw_c2, bm=256, bn=128, bk=64, cluster_m=2
            )
            fit_pair_c1 = tcgen05_smem.pair_ab_stage_fit(
                st_sw,
                {**cfg_sw_c2, "tcgen05_cluster_n": 1},
                bm=256,
                bn=128,
                bk=64,
                cluster_m=2,
            )
            self.assertGreater(fit_pair_c2, fit_pair_c1)
            self.assertGreaterEqual(fit_pair_c2, 6)
            code_sw_c2 = bk_sw.to_code(helion.Config(**cfg_sw_c2))
            ast.parse(code_sw_c2)
            self.assertIn("_cute_cpasync_bulk_s2cluster", code_sw_c2)

    def test_wide_n2_whole_and_partial_trailing_n_codegen(self) -> None:
        with forbid_cuda_work(), gb300_target():
            x = torch.empty((1024, 1024), dtype=torch.bfloat16)
            for n_cols in (1024, 768):
                with self.subTest(n=n_cols):
                    w = torch.empty((1024, n_cols), dtype=torch.bfloat16)
                    bk = cpu_bind(k_gelu_a, (x, w))
                    state = bk.config_spec._cute_tcgen05_config
                    pro_seeds = tcgen05_seeds._prologue_seed_configs(state)
                    wide_seeds = [
                        s
                        for s in pro_seeds
                        if s.config.get("block_sizes", [0, 0, 0])[1] == 512
                    ]
                    self.assertTrue(
                        wide_seeds, f"expected wide_n=2 seed for N={n_cols}"
                    )
                    # Verify repair-mode normalization preserves block_n=512
                    # (autotuner seed & sample canonicalization path).
                    repaired = dict(wide_seeds[0].config)
                    bk.config_spec.normalize(repaired, _fix_invalid=True)
                    self.assertEqual(
                        repaired["block_sizes"][1],
                        512,
                        f"repair shrank wide_n=2 seed for N={n_cols}",
                    )
                    code = bk.to_code(_wide_n_cfg(xform_warps=8, ab_stages=3))
                    ast.parse(code)
                    self.assertIn("tcgen05_prologue_ready_mbar", code)
                    self.assertIn("tcgen05_nsub_sB", code)

            # Verify explicit bm=128 CtaGroup.TWO pair prologues stay admitted.
            x512 = torch.empty((512, 512), dtype=torch.bfloat16)
            w512 = torch.empty((512, 512), dtype=torch.bfloat16)
            bk512 = cpu_bind(k_gelu_a, (x512, w512))
            cfg_pair128 = helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="persistent_blocked",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_persistence_model="static_persistent",
                tcgen05_flat_role_coordinates=False,
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_prologue_xform_warps=4,
            )
            code128 = bk512.to_code(cfg_pair128)
            ast.parse(code128)
            self.assertIn("tcgen05_prologue_ready_mbar", code128)
            self.assertIn("CtaGroup.TWO", code128)


if __name__ == "__main__":
    unittest.main()
