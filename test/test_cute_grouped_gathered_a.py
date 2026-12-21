from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05GroupedWorklistHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_default import (
    CuteTcgen05DefaultTileHeuristic,
)
from helion._compiler.cute.tcgen05.grouped_a_producer import (
    grouped_a_producer_kind_supported,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_CPASYNC
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_GATHER4
from helion._testing import TestCase
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _gather_gmm_kernel(
    x: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    groups, columns, reduction = w.shape
    out = torch.empty([slots, columns], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        token = hl.load(idx, [rows], extra_mask=valid)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [token, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _masked_gather_gmm_kernel(
    x: torch.Tensor,
    sorted_e: torch.Tensor,
    sorted_idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    topk: hl.constexpr,
) -> torch.Tensor:
    slots = sorted_idx.size(0)
    groups, columns, reduction = w.shape
    out = torch.empty([slots, columns], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        expert = hl.load(sorted_e, [rows], extra_mask=valid)
        keep = valid & (expert < groups)
        slot = hl.load(sorted_idx, [rows], extra_mask=valid)
        token = torch.div(slot, topk, rounding_mode="floor")
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [token, inner], extra_mask=keep[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _segment_direct_gmm_kernel(
    a_packed: torch.Tensor,
    b_grouped: torch.Tensor,
    work_tile_metadata: torch.Tensor,
) -> torch.Tensor:
    m_total_aligned, k = a_packed.shape
    _, n, _ = b_grouped.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(m_total_aligned, n, dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [work_tile_metadata.size(0), 256, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = work_tile_metadata[work_id, 0]
        global_m_start = work_tile_metadata[work_id, 1]
        valid_m = work_tile_metadata[work_id, 2]
        store_m = work_tile_metadata[work_id, 3]
        local_m = tile_m.index
        row_index = global_m_start + local_m
        valid_rows = local_m < valid_m
        store_rows = local_m < store_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_blk = hl.load(
                a_packed,
                [row_index, tile_k],
                extra_mask=valid_rows[:, None],
            )
            acc = torch.addmm(acc, a_blk, b_grouped[group_id, tile_n, tile_k].T)
        hl.store(
            out,
            [row_index, tile_n],
            acc.to(out.dtype),
            extra_mask=store_rows[:, None],
        )
    return out


@helion.kernel(static_shapes=True)
def _segment_gathered_gmm_kernel(
    a_packed: torch.Tensor,
    idx: torch.Tensor,
    b_grouped: torch.Tensor,
    work_tile_metadata: torch.Tensor,
) -> torch.Tensor:
    m_total_aligned, k = a_packed.shape
    _, n, _ = b_grouped.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(m_total_aligned, n, dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [work_tile_metadata.size(0), 256, n],
        block_size=[1, block_m, block_n],
    ):
        work_id = work_tile.begin
        group_id = work_tile_metadata[work_id, 0]
        global_m_start = work_tile_metadata[work_id, 1]
        valid_m = work_tile_metadata[work_id, 2]
        store_m = work_tile_metadata[work_id, 3]
        local_m = tile_m.index
        row_index = global_m_start + local_m
        valid_rows = local_m < valid_m
        store_rows = local_m < store_m
        token = hl.load(idx, [row_index], extra_mask=valid_rows)
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_blk = hl.load(
                a_packed,
                [token, tile_k],
                extra_mask=valid_rows[:, None],
            )
            acc = torch.addmm(acc, a_blk, b_grouped[group_id, tile_n, tile_k].T)
        hl.store(
            out,
            [row_index, tile_n],
            acc.to(out.dtype),
            extra_mask=store_rows[:, None],
        )
    return out


@helion.kernel(static_shapes=True)
def _unheld_256_gather_gmm_kernel(
    x: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    reduction = x.size(1)
    groups, columns, _ = w.shape
    offs = offsets.clone()
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([slots, columns], dtype=x.dtype, device=x.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offs[group]
        extent = offs[group + 1] - offs[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        token = hl.load(idx, [rows], extra_mask=valid)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            left = hl.load(x, [token, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _gather_gmm_caller_out_kernel(
    x: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    groups, columns, reduction = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, columns], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            token = hl.load(idx, [rows], extra_mask=valid)
            left = hl.load(x, [token, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


class TestCuteGroupedGatheredACPU(TestCase):
    def test_producer_kind_validation(self) -> None:
        from helion._compiler.cute.device_state import Tcgen05Orientation

        self.assertTrue(
            grouped_a_producer_kind_supported(
                TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
                orientation=Tcgen05Orientation.MN,
                source_m_tile=256,
                cluster_m=2,
                bk=64,
                num_a_warps=8,
            )
        )
        self.assertTrue(
            grouped_a_producer_kind_supported(
                TCGEN05_GROUPED_A_PRODUCER_GATHER4,
                orientation=Tcgen05Orientation.NM,
                source_m_tile=32,
                cluster_m=1,
                bk=64,
                num_a_warps=0,
            )
        )
        self.assertFalse(
            grouped_a_producer_kind_supported(
                None,
                orientation=Tcgen05Orientation.MN,
                source_m_tile=256,
                cluster_m=2,
                bk=64,
                num_a_warps=0,
            )
        )
        self.assertFalse(
            grouped_a_producer_kind_supported(
                TCGEN05_GROUPED_A_PRODUCER_GATHER4,
                orientation=Tcgen05Orientation.NM,
                source_m_tile=32,
                cluster_m=1,
                bk=64,
                num_a_warps=4,
            )
        )

    def test_gather_gmm_seeds_and_codegen_mn_and_nm(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, k, K, N = 512, 8, 4, 512, 512
            S = T * k
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertGreater(len(seeds), 0)
            mn_cpa = [
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
            ]
            nm_g4 = [
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_orientation") != "mn"
                and s.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_GATHER4
            ]
            nm_cpa = [
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_orientation") != "mn"
                and s.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
            ]
            self.assertTrue(mn_cpa)
            self.assertTrue(nm_g4)
            self.assertTrue(nm_cpa)

            code_mn = bk.to_triton_code(mn_cpa[0])
            ast.parse(code_mn)
            self.assertIn("_helion_tc_gprod.cpasync_gather_tile", code_mn)
            self.assertIn("_helion_tc_gprod.cpasync_drain_tail", code_mn)
            self.assertIn("'a_cp_async': True", code_mn)
            self.assertIn(f"'gathered_lhs_rows': {T}", code_mn)

            # Wide-N (mma_n=512) + immutable-B + tight pigeonhole CLC seeds.
            wide_clc = [
                s
                for s in mn_cpa
                if s.get("tcgen05_grouped_worklist_mma_n") == 512
                and s.get("tcgen05_persistence_model") == "clc_persistent"
                and s.get("tcgen05_grouped_full_allocation_a") is True
            ]
            self.assertTrue(wide_clc)
            code_wide = bk.to_triton_code(wide_clc[0])
            ast.parse(code_wide)
            self.assertIn("_helion_tc_gprod.cpasync_drain_tail", code_wide)
            self.assertEqual(code_wide.count("update_tensormap"), 1)
            self.assertIn("cute.arch.grid_dim()[2]", code_wide)

            code_g4 = bk.to_triton_code(nm_g4[0])
            ast.parse(code_g4)
            self.assertIn("_helion_tc_gprod.gather4_load_tile_rows", code_g4)
            self.assertIn("_helion_tc_gprod.gather4_issue_k_stage", code_g4)
            self.assertIn("'gather4_operand': 'b'", code_g4)

            code_nm = bk.to_triton_code(nm_cpa[0])
            ast.parse(code_nm)
            self.assertIn("_helion_tc_gprod.cpasync_gather_tile", code_nm)
            self.assertIn("_helion_tc_gprod.cpasync_drain_tail", code_nm)
            self.assertIn("'b_cp_async': True", code_nm)

    def test_wide_n_imm_b_rank3_when_n_not_divisible_by_512(self) -> None:
        from helion.runtime.cute.launcher import (
            _tcgen05_grouped_device_split_total_clusters,
        )

        with gb300_target(), forbid_cuda_work():
            T, E, S, K, N = 512, 8, 2048, 512, 768
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            wide_clc = [
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_mma_n") == 512
                and s.get("tcgen05_persistence_model") == "clc_persistent"
                and s.get("tcgen05_grouped_full_allocation_a") is True
            ]
            self.assertTrue(wide_clc)
            code = bk.to_triton_code(wide_clc[0])
            ast.parse(code)
            # N=768 % 512 != 0 forces rank-3 immutable B so subtile 1 stays
            # inside its expert rather than crossing into expert e + 1.
            self.assertIn("'full_allocation_b_rank3': True", code)
            self.assertIn("'grouped_mailbox_clc': True", code)
            self.assertIn("'bn': 512", code)
            self.assertEqual(code.count("update_tensormap"), 1)
            # Tight pigeonhole CLC bound: ((2048 + 8*255) // 256) * ceil(768/512) = 15 * 2 = 30
            # (vs naive E * ceil(S/B) * n_clusters = 8 * 8 * 2 = 128).
            plan = {
                "kind": "tcgen05_grouped_static_persistent",
                "scheduler_mode": "device_group_search",
                "device_split_sizes": True,
                "device_layout_kind": "offsets",
                "group_count": E,
                "m_size": S,
                "n_size": N,
                "source_m_tile": 256,
                "bm": 256,
                "bn": 512,
                "bk": 64,
                "cluster_m": 2,
                "cluster_n": 1,
                "orientation": "mn",
                "grouped_mailbox_clc": True,
            }
            self.assertEqual(_tcgen05_grouped_device_split_total_clusters(plan), 30)

    def test_gather_caller_out_skips_mn_full_allocation_and_compiles(self) -> None:
        # Caller-provided `out` fails the fresh/guarded output check, so
        # mn_full_allocation_supported must be False and M,N seeds must compile
        # cleanly without carrying tcgen05_grouped_full_allocation_a=True.
        with gb300_target(), forbid_cuda_work():
            T, E, S, K, N = 512, 8, 2048, 512, 512
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            out = torch.empty((S, N), dtype=torch.bfloat16)
            bk = _gather_gmm_caller_out_kernel._bind_isolated((x, idx, w, offs, out))
            self.assertFalse(
                bk.config_spec.tcgen05.grouped_mn_full_allocation_supported
            )
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            mn_seeds = [
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            ]
            self.assertTrue(mn_seeds)
            for seed in mn_seeds[:4]:
                self.assertIsNot(seed.get("tcgen05_grouped_full_allocation_a"), True)
                ast.parse(bk.to_triton_code(seed))

    def test_cpasync_cp_lag_capped_by_k_tiles_times_mailbox_stages(self) -> None:
        # When K == bk (k_tiles == 1) and sched_stage_count == 1, capping
        # cp_lag <= k_tiles * sched_stage_count (1 instead of 2) prevents the
        # cross-tile cp.async producer from deadlocking on record t + 2.
        with gb300_target(), forbid_cuda_work():
            T, E, S, K, N = 256, 8, 1024, 64, 256
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            clc_1cta = next(
                s
                for s in seeds
                if s.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.get("tcgen05_cluster_m") == 1
                and s.get("tcgen05_persistence_model") == "clc_persistent"
            )
            cfg_1stage = helion.Config.from_dict(
                {
                    **clc_1cta.config,
                    "tcgen05_sched_stage_count": 1,
                    "tcgen05_ab_stages": 4,
                }
            )
            bk.config_spec.normalize(cfg_1stage.config, _fix_invalid=True)
            code = bk.to_triton_code(cfg_1stage)
            # cp_lag argument is 1 (not 2) when k_tiles=1 and sched_stage_count=1.
            self.assertRegex(
                code,
                r"cpasync_gather_tile\([^\n]*, 1, 128, 64, \d+, \d+, 1, False,",
            )

    def test_sparse_gather4_imm_w_wide_swz8_and_ekn_imm_b_rank3_cpu(self) -> None:
        with gb300_target(), forbid_cuda_work():
            # 1. Decode 1-CTA N,M gather4: immutable W (update_tensormap == 1),
            # sparse valid_groups preload, and ab_stages=8.
            T, E, S, K, N = 16, 16, 64, 256, 256
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.arange(0, S + 1, 4, dtype=torch.int32)
            bk_dec = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            dec_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_dec.env, bk_dec.host_function.device_ir
            )
            g4_dec = [
                s
                for s in dec_seeds
                if s.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
                and s.get("tcgen05_cluster_m") == 1
                and s.get("tcgen05_grouped_a_producer") == "gather4"
                and s.get("tcgen05_grouped_worklist_source_m_tile") in (8, 16, 32)
            ]
            self.assertTrue(g4_dec)
            self.assertIs(g4_dec[0].get("tcgen05_grouped_full_allocation_a"), True)
            self.assertEqual(g4_dec[0].get("tcgen05_ab_stages"), 8)
            code_dec = bk_dec.to_triton_code(g4_dec[0])
            self.assertIn("gather4_issue_k_stage", code_dec)
            self.assertIn("tcgen05_g4_vg", code_dec)
            self.assertEqual(code_dec.count("update_tensormap"), 1)

            # 2. Wide-N CLC seeds include l2_swizzle_size=8 for Zipf/skewed MoE.
            x_w = torch.empty((512, 512), dtype=torch.bfloat16)
            idx_w = torch.zeros((2048,), dtype=torch.int32)
            w_w = torch.empty((8, 1024, 512), dtype=torch.bfloat16)
            offs_w = torch.arange(0, 2049, 256, dtype=torch.int32)
            bk_w = _gather_gmm_kernel._bind_isolated((x_w, idx_w, w_w, offs_w))
            w_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_w.env, bk_w.host_function.device_ir
            )
            swz8_wide = [
                s
                for s in w_seeds
                if s.get("tcgen05_grouped_worklist_mma_n") == 512
                and s.get("tcgen05_persistence_model") == "clc_persistent"
                and s.get("tcgen05_l2_swizzle_size") == 8
            ]
            self.assertTrue(swz8_wide)
            ast.parse(bk_w.to_triton_code(swz8_wide[0]))

            # 3. MN-major (E, K, N).transpose(1, 2) gathered-A gets rank-3
            # immutable B (update_tensormap == 1).
            w_ekn = torch.empty((8, 512, 512), dtype=torch.bfloat16).transpose(1, 2)
            bk_ekn = _gather_gmm_kernel._bind_isolated((x_w, idx_w, w_ekn, offs_w))
            ekn_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_ekn.env, bk_ekn.host_function.device_ir
            )
            ekn_mn = [
                s
                for s in ekn_seeds
                if s.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.get("tcgen05_grouped_a_producer") == "cpasync"
                and s.get("tcgen05_grouped_full_allocation_a") is True
            ]
            self.assertTrue(ekn_mn)
            code_ekn = bk_ekn.to_triton_code(ekn_mn[0])
            self.assertIn("'full_allocation_b_rank3': True", code_ekn)
            self.assertEqual(code_ekn.count("update_tensormap"), 1)

            # 4. High group count + FP32 output: gather4 8-stage upgrade must
            # respect exact normalization SMEM footprint (not underprice FP32 C).
            @helion.kernel(static_shapes=True)
            def _gather_gmm_fp32_out(
                x_t: torch.Tensor,
                idx_t: torch.Tensor,
                w_t: torch.Tensor,
                offs_t: torch.Tensor,
            ) -> torch.Tensor:
                slots = idx_t.size(0)
                groups, cols, red = w_t.shape
                out_f = torch.empty(
                    [slots, cols], dtype=torch.float32, device=x_t.device
                )
                bm = hl.register_block_size(128)
                bn = hl.register_block_size(128)
                bk_s = hl.register_block_size(64)
                for g_t, r_t, c_t in hl.tile(
                    [groups, slots, cols], block_size=[1, bm, bn]
                ):
                    g = g_t.index.sum()
                    st = offs_t[g]
                    ex = offs_t[g + 1] - st
                    rows = st + r_t.index
                    valid = r_t.index < ex
                    acc = hl.zeros([r_t, c_t], dtype=torch.float32)
                    for kk in hl.tile(red, block_size=bk_s):
                        tok = hl.load(idx_t, [rows], extra_mask=valid)
                        lhs = hl.load(x_t, [tok, kk], extra_mask=valid[:, None])
                        acc = torch.addmm(acc, lhs, w_t[g, c_t, kk].T)
                    hl.store(out_f, [rows, c_t], acc, extra_mask=valid[:, None])
                return out_f

            x_f = torch.empty((16, 256), dtype=torch.bfloat16)
            idx_f = torch.zeros((2400,), dtype=torch.int32)
            w_f = torch.empty((2400, 256, 256), dtype=torch.bfloat16)
            offs_f = torch.arange(0, 2401, dtype=torch.int32)
            bk_f = _gather_gmm_fp32_out._bind_isolated((x_f, idx_f, w_f, offs_f))
            f_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_f.env, bk_f.host_function.device_ir
            )
            g4_32 = [
                s
                for s in f_seeds
                if s.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
                and s.get("tcgen05_cluster_m") == 1
                and s.get("tcgen05_grouped_a_producer") == "gather4"
                and s.get("tcgen05_grouped_worklist_source_m_tile") == 32
            ]
            self.assertTrue(g4_32)
            # Must not be promoted past the exact FP32-output SMEM limit.
            bk_f.config_spec.normalize(dict(g4_32[0].config), _fix_invalid=False)

    def test_masked_gather_gmm_seeds_and_codegen(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, k, K, N = 512, 16, 4, 512, 512
            S = T * k
            x = torch.empty((T, K), dtype=torch.bfloat16)
            se = torch.zeros((S,), dtype=torch.int32)
            si = torch.zeros((S,), dtype=torch.int64)
            w = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            bk = _masked_gather_gmm_kernel._bind_isolated((x, se, si, w, offs, k))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertGreater(len(seeds), 0)
            code = bk.to_triton_code(seeds[0])
            ast.parse(code)
            self.assertIn("_helion_tc_gprod.", code)
            self.assertIn(f"'gathered_lhs_rows': {T}", code)

    def test_segment_metadata_worklist_does_not_drop_gathered_a(self) -> None:
        from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist

        with gb300_target(), forbid_cuda_work():
            E, K, N = 8, 512, 512
            M = 2048
            a_packed = torch.empty((M, K), dtype=torch.bfloat16)
            idx = torch.zeros((M,), dtype=torch.int32)
            b_grouped = torch.empty((E, N, K), dtype=torch.bfloat16)
            meta = torch.zeros((16, 4), dtype=torch.int32)
            # Control: direct contiguous A on the 4-column segment-metadata
            # worklist is proven as a grouped worklist.
            bk_direct = _segment_direct_gmm_kernel._bind_isolated(
                (a_packed, b_grouped, meta)
            )
            with bk_direct.env, bk_direct.host_function:
                direct_analysis = analyze_tcgen05_grouped_worklist(
                    bk_direct.env,
                    bk_direct.host_function.device_ir,
                    bk_direct.config_spec.matmul_facts[0],
                )
            self.assertIsNotNone(direct_analysis)
            # Gathered A on the exact same segment-metadata worklist must NOT
            # be proven as a contiguous worklist (would silently drop idx).
            bk_gathered = _segment_gathered_gmm_kernel._bind_isolated(
                (a_packed, idx, b_grouped, meta)
            )
            with bk_gathered.env, bk_gathered.host_function:
                gathered_analysis = analyze_tcgen05_grouped_worklist(
                    bk_gathered.env,
                    bk_gathered.host_function.device_ir,
                    bk_gathered.config_spec.matmul_facts[0],
                )
            self.assertIsNone(gathered_analysis)
            gathered_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_gathered.env, bk_gathered.host_function.device_ir
            )
            self.assertEqual(gathered_seeds, [])

    def test_misaligned_gathered_a_is_refused_held_and_unheld(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            # BF16 A shifted by 1 element (2 bytes off 16-byte boundary).
            x_off = torch.empty((T * K + 1,), dtype=torch.bfloat16)[1:].view(T, K)
            # Held bind (128-row carrier) refuses misaligned gathered A.
            bk_held = _gather_gmm_kernel._bind_isolated((x_off, idx, w, offs))
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                    bk_held.env, bk_held.host_function.device_ir
                ),
                [],
            )
            # Unheld 256-row bind (host offsets.clone()) also refuses misaligned A.
            bk_unheld = _unheld_256_gather_gmm_kernel._bind_isolated(
                (x_off, idx, w, offs)
            )
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                    bk_unheld.env, bk_unheld.host_function.device_ir
                ),
                [],
            )

    def test_gather_double_edge_1cta_mn_leads_without_flat_fallback_or_w16_c7602(
        self,
    ) -> None:
        """On partial-M, partial-N gathered-A binds (e.g. S=4000, N=5760):
        1. ``ConfigGeneration`` opens at index 0 with 1-CTA M,N ``cpasync``
           (no flat dense seed that projects onto a scalar fallback);
        2. 1-CTA M,N double-edge worklists render cleanly without the SIMT
           double-edge refusal;
        3. ``cpasync`` with 16 warps on wide-N M,N ``smt=256`` is refused by
           normalization (preventing 24-warp ptxas C7602)."""
        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N, topk = 32, 1000, 4000, 2880, 5760, 4
            x = torch.empty((T, K), dtype=torch.bfloat16)
            se = torch.empty((S,), dtype=torch.int32)
            si = torch.empty((S,), dtype=torch.int32)
            w_log = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _masked_gather_gmm_kernel._bind_isolated(
                (x, se, si, w_log, offs, topk)
            )
            seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(seeds)
            first = seeds[0].config
            self.assertEqual(first.get("tcgen05_grouped_mode"), "worklist_nm")
            self.assertEqual(first.get("tcgen05_grouped_worklist_orientation"), "mn")
            self.assertEqual(first.get("tcgen05_cluster_m"), 1)
            self.assertEqual(first.get("tcgen05_grouped_worklist_source_m_tile"), 128)
            self.assertEqual(first.get("tcgen05_grouped_worklist_mma_n"), 256)
            self.assertEqual(
                first.get("tcgen05_grouped_a_producer"),
                TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
            )
            self.assertIn("cpasync_gather_tile", bk.to_triton_code(seeds[0]))
            # Every seed stays at <= 8 warps on M,N wide-N smt!=64.
            for s in seeds:
                d = s.config
                if (
                    d.get("tcgen05_grouped_worklist_orientation") == "mn"
                    and isinstance(d.get("tcgen05_grouped_worklist_mma_n"), int)
                    and d["tcgen05_grouped_worklist_mma_n"] >= 192
                    and d.get("tcgen05_grouped_worklist_source_m_tile") != 64
                ):
                    self.assertLessEqual(d.get("tcgen05_grouped_a_warps", 0), 8)
            # Explicit w=16 on M,N wide-N smt=256 cpasync raises InvalidConfig
            # specifically for the 24-warp register ceiling; the identical
            # config at warps=8 normalizes cleanly.
            valid_w8 = dict(
                next(
                    s.config
                    for s in seeds
                    if s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                    and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 256
                    and s.config.get("tcgen05_grouped_worklist_mma_n") == 256
                    and s.config.get("tcgen05_grouped_a_warps") == 8
                )
            )
            bk.config_spec.normalize(valid_w8, _fix_invalid=False)
            bad_w16 = dict(valid_w8)
            bad_w16["tcgen05_grouped_a_warps"] = 16
            with self.assertRaisesRegex(InvalidConfig, "register ceiling"):
                bk.config_spec.normalize(bad_w16, _fix_invalid=False)
            # gather4 is restricted to 1-CTA N,M: M,N and 2-CTA gather4 are
            # refused strictly and repaired to cpasync under _fix_invalid=True.
            for bad_overrides in (
                {
                    "tcgen05_grouped_worklist_orientation": "mn",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_grouped_worklist_source_m_tile": 64,
                    "tcgen05_grouped_a_producer": TCGEN05_GROUPED_A_PRODUCER_GATHER4,
                    "tcgen05_grouped_a_warps": 0,
                },
                {
                    "tcgen05_grouped_worklist_orientation": "nm",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_grouped_a_producer": TCGEN05_GROUPED_A_PRODUCER_GATHER4,
                    "tcgen05_grouped_a_warps": 0,
                },
            ):
                bad_g4 = dict(valid_w8) | bad_overrides
                with self.assertRaisesRegex(InvalidConfig, "1-CTA N,M"):
                    bk.config_spec.normalize(dict(bad_g4), _fix_invalid=False)
                repaired_g4 = dict(bad_g4)
                bk.config_spec.normalize(repaired_g4, _fix_invalid=True)
                self.assertEqual(
                    repaired_g4["tcgen05_grouped_a_producer"],
                    TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
                )

    def test_default_tile_heuristic_kept_when_worklist_not_offered(self) -> None:
        """A worklist-only grouped bind with no surviving worklist seeds
        (e.g. N=208, divisible by 16 for TMA but not by 32 for grouped
        worklists) keeps ``CuteTcgen05DefaultTileHeuristic`` eligible, retains
        its flat seeds in ``postprocess_seed_configs``, and preserves its
        non-worklist default."""
        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N = 8, 256, 512, 256, 208
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.empty((S,), dtype=torch.int32)
            w_log = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w_log, offs))
            self.assertTrue(bk.config_spec.tcgen05.has_worklist_only_grouped_feature)
            self.assertIsNone(
                CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(
                    bk.env, bk.host_function.device_ir
                )
            )
            self.assertTrue(
                CuteTcgen05DefaultTileHeuristic.is_eligible(
                    bk.env, bk.host_function.device_ir
                )
            )
            self.assertTrue(bk.config_spec.compiler_seed_configs)
            self.assertIsNone(
                bk.config_spec.default_config().config.get("tcgen05_grouped_mode")
            )

    def test_deep_k_decode_cpasync_emits_1cta_64x128_bk128_seed(self) -> None:
        """Deep-K decode gathered-A binds (small avg rows per group, K % 128 == 0,
        K-major W) seed compact 1-CTA M,N 64x128 BK=128 ab=4 cpasync configs
        (both static and CLC) when ``block_k`` allows 128, and omit them when
        ``block_k`` is capped at 64."""

        @helion.kernel(static_shapes=True)
        def _gather_gmm_bk128_kernel(
            x: torch.Tensor,
            idx: torch.Tensor,
            w: torch.Tensor,
            offsets: torch.Tensor,
        ) -> torch.Tensor:
            slots = idx.size(0)
            reduction = x.size(1)
            groups, columns, _ = w.shape
            block_m = hl.register_block_size(128)
            block_n = hl.register_block_size(128)
            block_k = hl.register_block_size(128)
            out = torch.empty([slots, columns], dtype=x.dtype, device=x.device)
            for group_tile, row_tile, col_tile in hl.tile(
                [groups, slots, columns], block_size=[1, block_m, block_n]
            ):
                group = group_tile.index.sum()
                start = offsets[group]
                extent = offsets[group + 1] - offsets[group]
                rows = start + row_tile.index
                valid = row_tile.index < extent
                token = hl.load(idx, [rows], extra_mask=valid)
                acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
                for inner in hl.tile(reduction, block_size=block_k):
                    left = hl.load(x, [token, inner], extra_mask=valid[:, None])
                    acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
                hl.store(
                    out,
                    [rows, col_tile],
                    acc.to(out.dtype),
                    extra_mask=valid[:, None],
                )
            return out

        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N = 32, 128, 1024, 7168, 4096
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.empty((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _gather_gmm_bk128_kernel._bind_isolated((x, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            bk128_seeds = [
                s
                for s in seeds
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_cluster_m") == 1
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 64
                and s.config.get("tcgen05_grouped_worklist_mma_n") == 128
                and s.config.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
                and isinstance(s.config.get("block_sizes"), list)
                and s.config["block_sizes"][2] == 128
            ]
            self.assertGreaterEqual(len(bk128_seeds), 2)
            self.assertEqual(
                {
                    s.config.get("tcgen05_persistence_model", "static_persistent")
                    for s in bk128_seeds
                },
                {"static_persistent", "clc_persistent"},
            )
            for s in bk128_seeds:
                self.assertEqual(s.config.get("tcgen05_ab_stages"), 4)
                self.assertTrue(s.config.get("tcgen05_grouped_full_allocation_a"))
            # Verify ConfigGeneration preserves the BK=128 decode seed.
            cg_seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
                if cfg.config.get("tcgen05_cluster_m") == 1
                and cfg.config.get("tcgen05_grouped_worklist_source_m_tile") == 64
                and cfg.config.get("tcgen05_grouped_worklist_mma_n") == 128
                and isinstance(cfg.config.get("block_sizes"), list)
                and cfg.config["block_sizes"][2] == 128
            ]
            self.assertTrue(cg_seeds)
            code = bk.to_triton_code(bk128_seeds[0])
            self.assertIn("cpasync_gather_tile", code)
            self.assertIn("_BLOCK_SIZE_2 = 128", code)

            # When block_k is capped at 64, BK=128 seeds must not be emitted.
            bk64 = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            seeds64 = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk64.env, bk64.host_function.device_ir
            )
            self.assertEqual(
                [
                    s
                    for s in seeds64
                    if isinstance(s.config.get("block_sizes"), list)
                    and len(s.config["block_sizes"]) > 2
                    and s.config["block_sizes"][2] == 128
                ],
                [],
            )

    def test_high_group_count_cpasync_256x256_emits_epi32_ab6_clc4_seed(self) -> None:
        """At E=128, default (128, 64) C-ring forces 256x256 cpasync to ab=5;
        the heuristic emits an explicit (128, 32) epi_tile ab=6 + 4-stage CLC
        seed that fits under 227 KiB and normalizes idempotently."""
        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N = 128, 16384, 131072, 768, 2048
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.empty((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            ab6_clc = [
                s
                for s in seeds
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 256
                and s.config.get("tcgen05_grouped_worklist_mma_n") == 256
                and s.config.get("tcgen05_ab_stages") == 6
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
                and s.config.get("tcgen05_sched_stage_count") == 4
                and s.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
            ]
            self.assertTrue(ab6_clc)
            repaired = dict(ab6_clc[0].config)
            bk.config_spec.normalize(repaired, _fix_invalid=True)
            self.assertEqual(repaired.get("tcgen05_ab_stages"), 6)
            self.assertEqual(repaired.get("tcgen05_sched_stage_count"), 4)
            repaired_twice = dict(repaired)
            bk.config_spec.normalize(repaired_twice, _fix_invalid=True)
            self.assertEqual(repaired, repaired_twice)
            # 2-CTA M,N cpasync uses a decoupled PipelineAsyncUmma for A
            # (with cluster-scope cross-CTA arrive/wait via wait_merged_ab_full),
            # scheduler-warp SMEM row-index pre-staging, and immutable full-tile
            # D TMA stores on interior M/N tiles.
            code = bk.to_triton_code(ab6_clc[0])
            self.assertIn("PipelineAsyncUmma.create(", code)
            self.assertIn("wait_merged_ab_full(tcgen05_gprod_a_pipeline,", code)
            self.assertIn("sched_preload_gathered_rows(", code)
            self.assertIn("cpasync_load_prestaged_rows(", code)
            self.assertIn("cpasync_gather_tile_prestaged(", code)
            self.assertIn("cpasync_drain_tail_decoupled(", code)
            self.assertIn("tcgen05_grouped_immut_full_d", code)
            self.assertNotIn("wait_merged_ab_full(tcgen05_ab_pipeline,", code)

            # E=32 with short K=512 also recovers epi32 ab=6 clc4 (plus c=3).
            E32, T32, S32, K32, N32 = 32, 4096, 32768, 512, 2048
            bk32 = _gather_gmm_kernel._bind_isolated(
                (
                    torch.empty((T32, K32), dtype=torch.bfloat16),
                    torch.empty((S32,), dtype=torch.int32),
                    torch.empty((E32, N32, K32), dtype=torch.bfloat16),
                    torch.empty((E32 + 1,), dtype=torch.int32),
                )
            )
            seeds32 = [
                cfg
                for _, cfg in ConfigGeneration(
                    bk32.config_spec
                ).seed_flat_config_pairs()
            ]
            ab6_clc_32 = [
                s
                for s in seeds32
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_cluster_m") == 2
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == 256
                and s.config.get("tcgen05_grouped_worklist_mma_n") == 256
                and s.config.get("tcgen05_ab_stages") == 6
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
                and s.config.get("tcgen05_sched_stage_count") == 4
                and s.config.get("tcgen05_layout_overrides_epi_tile_n") == 32
            ]
            self.assertTrue(ab6_clc_32)
            self.assertTrue(
                any(
                    s.config.get("tcgen05_c_stages") == 3
                    and s.config.get("tcgen05_grouped_a_warps") == 8
                    for s in ab6_clc_32
                )
            )
            self.assertTrue(
                any(
                    s.config.get("tcgen05_c_stages") == 3
                    and s.config.get("tcgen05_grouped_a_warps") == 4
                    for s in ab6_clc_32
                )
            )

    def test_gathered_a_admitted_under_int64_index_dtype_over_2e31_weights(
        self,
    ) -> None:
        """Grouped weights exceeding 2**31 elements (e.g. E=256, N=4096,
        K=7168) select torch.int64 index_dtype; narrow-carrier gathered-A still
        admits worklist_nm with Int64 per-group weight pointer offsets."""
        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N = 256, 16384, 131072, 7168, 4096
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.empty((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
            self.assertEqual(bk.env.index_dtype, torch.int64)
            seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(seeds)
            self.assertEqual(seeds[0].config.get("tcgen05_grouped_mode"), "worklist_nm")
            self.assertEqual(
                seeds[0].config.get("tcgen05_grouped_a_producer"),
                TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
            )
            code = bk.to_triton_code(seeds[0])
            self.assertIn("cpasync_gather_tile", code)
            self.assertIn("cutlass.Int64(", code)
            mn_clc_seeds = [
                s
                for s in seeds
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
            ]
            self.assertTrue(mn_clc_seeds)
            mn_code = bk.to_triton_code(mn_clc_seeds[0])
            self.assertIn("cpasync_gather_tile", mn_code)
            self.assertIn("cutlass.Int64(", mn_code)


@pytest.mark.cuda
class TestCuteGroupedGatheredAGPU(TestCase):
    def _run_gather_layout(self, layout: str) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(0)
        device = torch.device("cuda")
        E, S, T, K, N = 8, 2048, 512, 512, 512
        counts = torch.tensor(
            [0, 3, 0, 517, 128, 0, 1400, 0], dtype=torch.int32, device=device
        )
        offs = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts.cumsum(0, dtype=torch.int32),
            ]
        )
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.2
        idx = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        w_raw = (
            torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.2
            if layout == "enk"
            else torch.randn((E, K, N), dtype=torch.bfloat16, device=device) * 0.2
        )
        w_log = w_raw if layout == "enk" else w_raw.transpose(1, 2)
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            s = int(offs[g].item())
            e = int(offs[g + 1].item())
            if e > s:
                ref[s:e] = (x[idx[s:e].long()].float() @ w_log[g].float().T).to(
                    torch.bfloat16
                )
        bk = _gather_gmm_kernel._bind_isolated((x, idx, w_log, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        for pred in (
            lambda c: (
                c.get("tcgen05_grouped_worklist_orientation") == "mn"
                and c.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
            ),
            lambda c: (
                c.get("tcgen05_grouped_worklist_orientation") != "mn"
                and c.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_GATHER4
            ),
            lambda c: (
                c.get("tcgen05_grouped_worklist_orientation") != "mn"
                and c.get("tcgen05_grouped_a_producer")
                == TCGEN05_GROUPED_A_PRODUCER_CPASYNC
            ),
        ):
            matches = [c for c in seeds if pred(c)]
            self.assertTrue(matches)
            kfn = helion.kernel(
                _gather_gmm_kernel.fn, config=matches[0], static_shapes=True
            )
            got = kfn(x, idx, w_log, offs)
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_gather_enk_correctness(self) -> None:
        self._run_gather_layout("enk")

    def test_gather_ekn_correctness(self) -> None:
        self._run_gather_layout("ekn")

    def test_masked_gather_with_64bit_keep_bounds(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(0)
        device = torch.device("cuda")
        E, S, T, K, N = 8, 2048, 512, 512, 512
        counts = torch.tensor(
            [0, 3, 0, 517, 128, 0, 1400, 0], dtype=torch.int32, device=device
        )
        offs = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts.cumsum(0, dtype=torch.int32),
            ]
        )
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.2
        topk = 4
        si = torch.randint(0, T * topk, (S,), dtype=torch.int64, device=device)
        # Include both negative (-1, kept since -1 < E) and 2**32 (masked since
        # 2**32 >= E; narrowing to int32 before comparing would wrap 2**32 to 0).
        se = torch.randint(0, E + 2, (S,), dtype=torch.int64, device=device)
        se[1] = -1
        se[::17] = 1 << 32
        w_ekn = torch.randn((E, K, N), dtype=torch.bfloat16, device=device) * 0.2
        w_log = w_ekn.transpose(1, 2)
        ref_m = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            s = int(offs[g].item())
            e = int(offs[g + 1].item())
            if e > s:
                tok = torch.div(si[s:e], topk, rounding_mode="floor").long()
                a = torch.where((se[s:e] < E)[:, None], x[tok], 0)
                ref_m[s:e] = (a.float() @ w_log[g].float().T).to(torch.bfloat16)
        bk_m = _masked_gather_gmm_kernel._bind_isolated((x, se, si, w_log, offs, topk))
        seeds_m = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_m.env, bk_m.host_function.device_ir
        )
        for kind in (
            TCGEN05_GROUPED_A_PRODUCER_CPASYNC,
            TCGEN05_GROUPED_A_PRODUCER_GATHER4,
        ):
            matches = [
                c for c in seeds_m if c.get("tcgen05_grouped_a_producer") == kind
            ]
            self.assertTrue(matches)
            kfn = helion.kernel(
                _masked_gather_gmm_kernel.fn, config=matches[0], static_shapes=True
            )
            got = kfn(x, se, si, w_log, offs, topk)
            torch.testing.assert_close(got, ref_m, atol=2e-2, rtol=2e-2)

    def test_cpasync_wide_n_imm_b_and_clc_wraparound_correctness(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(17)
        device = torch.device("cuda")
        # N=768 (N % 512 != 0 -> rank-3 immutable B) with cross-tile cpasync
        # and tight pigeonhole CLC.
        T, E, S, K, N = 512, 8, 2048, 512, 768
        counts = torch.tensor(
            [0, 17, 513, 0, 256, 700, 12, 550], dtype=torch.int32, device=device
        )
        offs = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts.cumsum(0, dtype=torch.int32),
            ]
        )
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.2
        idx = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        w = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.2
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            s0, e0 = int(offs[g].item()), int(offs[g + 1].item())
            if e0 > s0:
                ref[s0:e0] = (x[idx[s0:e0].long()].float() @ w[g].float().T).to(
                    torch.bfloat16
                )
        bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        wide_clc = [
            s
            for s in seeds
            if s.get("tcgen05_grouped_worklist_mma_n") == 512
            and s.get("tcgen05_persistence_model") == "clc_persistent"
            and s.get("tcgen05_grouped_full_allocation_a") is True
            and s.get("tcgen05_l2_swizzle_size") == 8
        ]
        self.assertTrue(wide_clc)
        kfn = helion.kernel(
            _gather_gmm_kernel.fn, config=wide_clc[0], static_shapes=True
        )
        got = kfn(x, idx, w, offs)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

        # Also exercise non-monotonic/overlapping offsets where total real M
        # tiles (4 groups * 4 tiles = 16) exceed the tight pigeonhole grid_z
        # bound ((1024 + 8*255)//256 = 11 M-tiles), proving the grid_dim.z
        # wrap-around loop visits every real tile without dropping any.
        x_ov = torch.randn((256, K), dtype=torch.bfloat16, device=device) * 0.2
        idx_ov = torch.randint(0, 256, (1024,), dtype=torch.int32, device=device)
        w_ov = torch.randn((8, 512, K), dtype=torch.bfloat16, device=device) * 0.2
        # Identical weights across groups make overlapping writes deterministic
        # while exercising >1 wrap-around pass across grid_dim.z.
        w_ov[:] = w_ov[0:1]
        offs_wrap = torch.tensor(
            [0, 1024, 0, 1024, 0, 1024, 0, 1024, 1024], dtype=torch.int32, device=device
        )
        ref_ov = (x_ov[idx_ov.long()].float() @ w_ov[0].float().T).to(torch.bfloat16)
        bk_ov = _gather_gmm_kernel._bind_isolated((x_ov, idx_ov, w_ov, offs_wrap))
        seeds_ov = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_ov.env, bk_ov.host_function.device_ir
        )
        clc_ov = [
            s
            for s in seeds_ov
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_grouped_worklist_source_m_tile") == 256
            and s.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        self.assertTrue(clc_ov)
        got_ov = helion.kernel(
            _gather_gmm_kernel.fn, config=clc_ov[0], static_shapes=True
        )(x_ov, idx_ov, w_ov, offs_wrap)
        torch.testing.assert_close(got_ov, ref_ov, atol=2e-2, rtol=2e-2)

        # Verify K == bk (1 K-tile) with 1-stage CLC mailbox does not deadlock
        # (cp_lag capped to k_tiles * sched_stage_count = 1).
        x_k1 = torch.randn((256, 64), dtype=torch.bfloat16, device=device) * 0.2
        w_k1 = torch.randn((8, 256, 64), dtype=torch.bfloat16, device=device) * 0.2
        w_k1[:] = w_k1[0:1]
        ref_k1 = (x_k1[idx_ov.long()].float() @ w_k1[0].float().T).to(torch.bfloat16)
        bk_k1 = _gather_gmm_kernel._bind_isolated((x_k1, idx_ov, w_k1, offs_wrap))
        seeds_k1 = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_k1.env, bk_k1.host_function.device_ir
        )
        clc_1cta = next(
            s
            for s in seeds_k1
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_cluster_m") == 1
            and s.get("tcgen05_grouped_worklist_source_m_tile") == 128
            and s.get("tcgen05_persistence_model") == "clc_persistent"
        )
        cfg_k1 = helion.Config.from_dict(
            {
                **clc_1cta.config,
                "tcgen05_ab_stages": 4,
                "tcgen05_sched_stage_count": 1,
            }
        )
        bk_k1.config_spec.normalize(cfg_k1.config, _fix_invalid=True)
        got_k1 = helion.kernel(
            _gather_gmm_kernel.fn, config=cfg_k1, static_shapes=True
        )(x_k1, idx_ov, w_k1, offs_wrap)
        torch.testing.assert_close(got_k1, ref_k1, atol=2e-2, rtol=2e-2)

        def _eager_ref(
            x_t: torch.Tensor,
            idx_t: torch.Tensor,
            w_t: torch.Tensor,
            offs_t: torch.Tensor,
        ) -> torch.Tensor:
            out_r = torch.empty(
                (idx_t.shape[0], w_t.shape[1]), dtype=x_t.dtype, device=x_t.device
            )
            for g in range(w_t.shape[0]):
                s0, e0 = int(offs_t[g].item()), int(offs_t[g + 1].item())
                if s0 < e0:
                    out_r[s0:e0] = (
                        x_t[idx_t[s0:e0].long()].float() @ w_t[g].float().T
                    ).to(x_t.dtype)
            return out_r

        # Verify sparse gather4 (valid_groups == 0, 1, 2, 4) with 1-CTA N,M
        # immutable W + ab_stages=8 on skewed decode experts.
        counts_dec = torch.tensor(
            [0, 1, 0, 2, 0, 5, 0, 0, 3, 0, 1, 0, 13, 0, 7, 32],
            dtype=torch.int32,
            device=device,
        )
        offs_dec = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts_dec.cumsum(0, dtype=torch.int32),
            ]
        )
        S_dec = int(counts_dec.sum().item())
        x_dec = torch.randn((16, 256), dtype=torch.bfloat16, device=device) * 0.2
        idx_dec = torch.randint(0, 16, (S_dec,), dtype=torch.int32, device=device)
        w_dec = torch.randn((16, 256, 256), dtype=torch.bfloat16, device=device) * 0.2
        ref_dec = _eager_ref(x_dec, idx_dec, w_dec, offs_dec)
        bk_dec = _gather_gmm_kernel._bind_isolated((x_dec, idx_dec, w_dec, offs_dec))
        dec_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_dec.env, bk_dec.host_function.device_ir
        )
        g4_dec = next(
            s
            for s in dec_seeds
            if s.get("tcgen05_grouped_worklist_orientation", "nm") == "nm"
            and s.get("tcgen05_cluster_m") == 1
            and s.get("tcgen05_grouped_a_producer") == "gather4"
            and s.get("tcgen05_grouped_worklist_source_m_tile") in (8, 16, 32)
        )
        got_dec = helion.kernel(
            _gather_gmm_kernel.fn, config=g4_dec, static_shapes=True
        )(x_dec, idx_dec, w_dec, offs_dec)
        torch.testing.assert_close(got_dec, ref_dec, atol=2e-2, rtol=2e-2)

        # Verify MN-major (E, K, N).transpose(1, 2) gathered-A with immutable
        # rank-3 B on Blackwell hardware.
        w_ekn = (
            torch.randn((8, 256, 512), dtype=torch.bfloat16, device=device) * 0.2
        ).transpose(1, 2)
        x_ekn = torch.randn((256, 256), dtype=torch.bfloat16, device=device) * 0.2
        idx_ekn = torch.randint(0, 256, (1024,), dtype=torch.int32, device=device)
        counts_ekn = torch.tensor(
            [128, 0, 256, 64, 192, 0, 320, 64], dtype=torch.int32, device=device
        )
        offs_ekn = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts_ekn.cumsum(0, dtype=torch.int32),
            ]
        )
        ref_ekn = _eager_ref(x_ekn, idx_ekn, w_ekn, offs_ekn)
        bk_ekn = _gather_gmm_kernel._bind_isolated((x_ekn, idx_ekn, w_ekn, offs_ekn))
        ekn_seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_ekn.env, bk_ekn.host_function.device_ir
        )
        ekn_mn = next(
            s
            for s in ekn_seeds
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_grouped_a_producer") == "cpasync"
            and s.get("tcgen05_grouped_full_allocation_a") is True
        )
        got_ekn = helion.kernel(
            _gather_gmm_kernel.fn, config=ekn_mn, static_shapes=True
        )(x_ekn, idx_ekn, w_ekn, offs_ekn)
        torch.testing.assert_close(got_ekn, ref_ekn, atol=2e-2, rtol=2e-2)

    def test_cpasync_keep_bound_above_int32_max(self) -> None:
        """Keep bounds >= 2**31 with an int32 keep tensor must compare in Int64
        without overflowing Int32."""
        require_blackwell_tcgen05_runtime()
        device = torch.device("cuda")
        E, T, S, K, N = 4, 64, 256, 256, 256

        @helion.kernel(static_shapes=True)
        def _big_keep_kernel(
            x: torch.Tensor,
            se: torch.Tensor,
            si: torch.Tensor,
            w: torch.Tensor,
            offs: torch.Tensor,
        ) -> torch.Tensor:
            slots = si.size(0)
            reduction = x.size(1)
            groups, columns, _ = w.shape
            block_m = hl.register_block_size(128)
            block_n = hl.register_block_size(128)
            block_k = hl.register_block_size(64)
            out = torch.empty([slots, columns], dtype=x.dtype, device=x.device)
            for group_tile, row_tile, col_tile in hl.tile(
                [groups, slots, columns], block_size=[1, block_m, block_n]
            ):
                group = group_tile.index.sum()
                start = offs[group]
                extent = offs[group + 1] - start
                rows = start + row_tile.index
                valid = row_tile.index < extent
                slot = hl.load(si, [rows], extra_mask=valid)
                keep = valid & (hl.load(se, [rows], extra_mask=valid) < (1 << 31))
                acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
                for inner in hl.tile(reduction, block_size=block_k):
                    left = hl.load(x, [slot, inner], extra_mask=keep[:, None])
                    acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
                hl.store(
                    out,
                    [rows, col_tile],
                    acc.to(out.dtype),
                    extra_mask=valid[:, None],
                )
            return out

        x = torch.ones((T, K), dtype=torch.bfloat16, device=device) * 0.25
        w = torch.ones((E, N, K), dtype=torch.bfloat16, device=device) * 0.25
        si = torch.arange(S, dtype=torch.int32, device=device) % T
        se = torch.zeros((S,), dtype=torch.int32, device=device)
        offs = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device=device)
        ref = torch.full((S, N), K * 0.25 * 0.25, dtype=torch.bfloat16, device=device)
        bk = _big_keep_kernel._bind_isolated((x, se, si, w, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        cp_seed = next(
            s
            for s in seeds
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_grouped_a_producer") == "cpasync"
        )
        got = helion.kernel(_big_keep_kernel.fn, config=cp_seed, static_shapes=True)(
            x, se, si, w, offs
        )
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_decoupled_pre_rows_and_immut_full_d_partial_m_n_tails(self) -> None:
        """2-CTA M,N CLC cp.async (decoupled PipelineAsyncUmma + warp-6 SMEM
        pre_rows + full-tile immutable-D fast path) matches eager across full
        interior tiles, an empty expert, partial M-tails, and a partial N-tail
        (N=640 not divisible by 256)."""
        require_blackwell_tcgen05_runtime()
        device = torch.device("cuda")
        torch.manual_seed(7)
        E, T, K, N = 4, 512, 256, 640
        offs = torch.tensor([0, 311, 567, 567, 1024], dtype=torch.int32, device=device)
        S = int(offs[-1].item())
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.25
        idx = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        w = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.25
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            s0, s1 = int(offs[g].item()), int(offs[g + 1].item())
            if s1 > s0:
                ref[s0:s1] = (x[idx[s0:s1]].float() @ w[g].float().T).to(torch.bfloat16)

        bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        base_mn = next(
            s
            for s in seeds
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_grouped_a_producer") == "cpasync"
        )
        clc_dict = dict(base_mn.config)
        clc_dict.update(
            {
                "tcgen05_cluster_m": 2,
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 256,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "tcgen05_sched_stage_count": 4,
            }
        )
        bk.config_spec.normalize(clc_dict, _fix_invalid=True)
        clc_seed = helion.Config.from_dict(clc_dict)
        code = bk.to_triton_code(clc_seed)
        self.assertIn("PipelineAsyncUmma.create(", code)
        self.assertIn("sched_preload_gathered_rows(", code)
        self.assertIn("tcgen05_grouped_immut_full_d", code)
        got = helion.kernel(_gather_gmm_kernel.fn, config=clc_seed, static_shapes=True)(
            x, idx, w, offs
        )
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_cpasync_cluster_2x2_merged_pipeline_targets_pair_leader(self) -> None:
        """Static M,N cp.async with cluster_m=2, cluster_n=2 has two CTA pairs
        (leaders 0 and 2); it stays on the merged cluster-multicast ab_pipeline
        (not decoupled PipelineAsyncUmma) and arrives on each pair's leader
        rank without hanging rank 2."""
        require_blackwell_tcgen05_runtime()
        device = torch.device("cuda")
        torch.manual_seed(11)
        E, T, K, N = 4, 256, 64, 512
        offs = torch.tensor([0, 256, 512, 768, 1024], dtype=torch.int32, device=device)
        S = int(offs[-1].item())
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.25
        idx = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        w = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.25
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            s0, s1 = int(offs[g].item()), int(offs[g + 1].item())
            ref[s0:s1] = (x[idx[s0:s1]].float() @ w[g].float().T).to(torch.bfloat16)

        bk = _gather_gmm_kernel._bind_isolated((x, idx, w, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        base_mn = next(
            s
            for s in seeds
            if s.get("tcgen05_grouped_worklist_orientation") == "mn"
            and s.get("tcgen05_grouped_a_producer") == "cpasync"
        )
        c22 = dict(base_mn.config)
        c22.update(
            {
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 2,
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 256,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_warp_spec_scheduler_warps": 0,
            }
        )
        bk.config_spec.normalize(c22, _fix_invalid=True)
        cfg22 = helion.Config.from_dict(c22)
        self.assertEqual(cfg22.config.get("tcgen05_cluster_m"), 2)
        self.assertEqual(cfg22.config.get("tcgen05_cluster_n"), 2)
        code = bk.to_triton_code(cfg22)
        # cluster_n=2 stays on the merged cluster-multicast ab_pipeline (with
        # pair-leader arrive_merged_ab_full / wait_merged_ab_full); decoupled
        # PipelineAsyncUmma is restricted to cluster_n=1 where consumer_mask
        # matches a single CTA pair.
        self.assertNotIn("PipelineAsyncUmma.create(", code)
        self.assertIn("wait_merged_ab_full(tcgen05_ab_pipeline,", code)
        got = helion.kernel(_gather_gmm_kernel.fn, config=cfg22, static_shapes=True)(
            x, idx, w, offs
        )
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
