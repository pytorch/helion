from __future__ import annotations

import ast
import unittest

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05GroupedWorklistHeuristic,
)
from helion._compiler.cute.tcgen05.pointwise_epilogue import match_silu_div_node
from helion._compiler.cute.tcgen05_config import CuteTcgen05Config
from helion._compiler.cute.tcgen05_config import surface as tcgen05_surface
from helion._compiler.cute.tcgen05_config.repair import _normalize_grouped_a_producer
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_A_PRODUCER_LDST
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_OUTPUT_REGISTERS
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import ConfigSpec
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def _gather_scale_gmm_kernel(
    x: torch.Tensor,
    idx: torch.Tensor,
    s: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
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
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        token = hl.load(idx, [rows], extra_mask=valid)
        scale = hl.load(s, [rows], extra_mask=valid).to(torch.float32)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            raw = hl.load(x, [token, inner], extra_mask=valid[:, None])
            left = (raw.to(torch.float32) * scale[:, None]).to(x.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _slot_scale_gmm_kernel(
    x: torch.Tensor,
    sorted_idx: torch.Tensor,
    scores: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    topk: hl.constexpr,
) -> torch.Tensor:
    slots = sorted_idx.size(0)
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
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        slot = hl.load(sorted_idx, [rows], extra_mask=valid)
        token = torch.div(slot, topk, rounding_mode="floor")
        scale = hl.load(scores, [rows], extra_mask=valid).to(torch.float32)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            raw = hl.load(x, [token, inner], extra_mask=valid[:, None])
            left = (raw.to(torch.float32) * scale[:, None]).to(x.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _gather_fp8cvt_gmm_kernel(
    x8: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    reduction = x8.size(1)
    groups, columns, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([slots, columns], dtype=w.dtype, device=w.device)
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
            raw = hl.load(x8, [token, inner], extra_mask=valid[:, None])
            left = raw.to(torch.float32).to(torch.bfloat16)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _swiglu_down_gmm_kernel(
    gu: torch.Tensor,
    bias: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = gu.size(0)
    groups, hidden, inter = w.shape
    gu3 = gu.view(slots, inter, 2)
    bias3 = bias.view(groups, inter, 2)
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([slots, hidden], dtype=gu.dtype, device=gu.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, hidden], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(inter, block_size=block_k):
            g_raw = hl.load(gu3, [rows, inner, 0], extra_mask=valid[:, None])
            u_raw = hl.load(gu3, [rows, inner, 1], extra_mask=valid[:, None])
            hg = (
                g_raw.to(torch.float32)
                + bias3[group, inner, 0].to(torch.float32)[None, :]
            )
            hu = (
                u_raw.to(torch.float32)
                + bias3[group, inner, 1].to(torch.float32)[None, :]
            )
            gate = torch.clamp(hg, max=7.0).to(torch.bfloat16).to(torch.float32)
            up = torch.clamp(hu, min=-7.0, max=7.0).to(torch.bfloat16).to(torch.float32)
            left = ((up + 1.0) * (gate * torch.sigmoid(gate * 1.702))).to(gu.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _swiglu_down_3d_gmm_kernel(
    gu3: torch.Tensor,
    bias3: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = gu3.size(0)
    groups, hidden, inter = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([slots, hidden], dtype=gu3.dtype, device=gu3.device)
    for group_tile, row_tile, col_tile in hl.tile(
        [groups, slots, hidden], block_size=[1, block_m, block_n]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(inter, block_size=block_k):
            g_raw = hl.load(gu3, [rows, inner, 0], extra_mask=valid[:, None])
            u_raw = hl.load(gu3, [rows, inner, 1], extra_mask=valid[:, None])
            hg = (
                g_raw.to(torch.float32)
                + bias3[group, inner, 0].to(torch.float32)[None, :]
            )
            hu = (
                u_raw.to(torch.float32)
                + bias3[group, inner, 1].to(torch.float32)[None, :]
            )
            gate = torch.clamp(hg, max=7.0).to(torch.bfloat16).to(torch.float32)
            up = torch.clamp(hu, min=-7.0, max=7.0).to(torch.bfloat16).to(torch.float32)
            left = ((up + 1.0) * (gate * torch.sigmoid(gate * 1.702))).to(gu3.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _unheld_clone_prologue_kernel(
    x: torch.Tensor,
    idx: torch.Tensor,
    scores: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    reduction = x.size(1)
    groups, columns, _ = w.shape
    s = scores.clone()
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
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
        scale = hl.load(s, [rows], extra_mask=valid).to(torch.float32)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            raw = hl.load(x, [token, inner], extra_mask=valid[:, None])
            left = (raw.to(torch.float32) * scale[:, None]).to(x.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _keep_masked_bias_prologue_kernel(
    x: torch.Tensor,
    sorted_e: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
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
        start = offsets[group]
        extent = offsets[group + 1] - offsets[group]
        rows = start + row_tile.index
        valid = row_tile.index < extent
        token = hl.load(idx, [rows], extra_mask=valid)
        keep = valid & (hl.load(sorted_e, [rows], extra_mask=valid) < groups)
        acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
        for inner in hl.tile(reduction, block_size=block_k):
            raw = hl.load(x, [token, inner], extra_mask=keep[:, None])
            left = (raw.to(torch.float32) + 1.0).to(x.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True)
def _two_leaf_add_gmm_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    idx: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    slots = idx.size(0)
    reduction = x.size(1)
    groups, columns, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([slots, columns], dtype=w.dtype, device=w.device)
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
            a = hl.load(x, [token, inner], extra_mask=valid[:, None])
            b = hl.load(y, [token, inner], extra_mask=valid[:, None])
            left = (a.to(torch.float32) + b.to(torch.float32)).to(w.dtype)
            acc = torch.addmm(acc, left, w[group, col_tile, inner].T)
        hl.store(out, [rows, col_tile], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


class TestCuteGroupedPointwisePrologueCPU(TestCase):
    def test_all_four_prologue_families_codegen(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, k, K, N = 512, 8, 4, 512, 512
            S = T * k
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            s = torch.ones((S,), dtype=torch.float32)
            w_enk = torch.empty((E, N, K), dtype=torch.bfloat16)
            w_ekn = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)

            cases = [
                (
                    "gather_scale",
                    _gather_scale_gmm_kernel,
                    (torch.empty((T, K), dtype=torch.bfloat16), idx, s, w_enk, offs),
                    "ld_global_vec8_into(",
                    True,
                ),
                (
                    "slot_scale",
                    _slot_scale_gmm_kernel,
                    (
                        torch.empty((T, K), dtype=torch.bfloat16),
                        idx.to(torch.int64),
                        s,
                        w_ekn,
                        offs,
                        k,
                    ),
                    "ld_global_scalar(",
                    True,
                ),
                (
                    "gather_fp8cvt",
                    _gather_fp8cvt_gmm_kernel,
                    (torch.empty((T, K), dtype=torch.float8_e4m3fn), idx, w_enk, offs),
                    "cutlass.Float8E4M3FN",
                    True,
                ),
                (
                    "swiglu_down_enk",
                    _swiglu_down_gmm_kernel,
                    (
                        torch.empty((S, 2 * K), dtype=torch.bfloat16),
                        torch.empty((E, 2 * K), dtype=torch.bfloat16),
                        w_enk,
                        offs,
                    ),
                    "ld_global_vec16_into(",
                    True,
                ),
                (
                    "swiglu_down_3d_held",
                    _swiglu_down_3d_gmm_kernel,
                    (
                        torch.empty((S, K, 2), dtype=torch.bfloat16),
                        torch.empty((E, K, 2), dtype=torch.bfloat16),
                        w_enk,
                        offs,
                    ),
                    "ld_global_vec16_into(",
                    True,
                ),
                (
                    "swiglu_down_ekn",
                    _swiglu_down_gmm_kernel,
                    (
                        torch.empty((S, 2 * K), dtype=torch.bfloat16),
                        torch.empty((E, 2 * K), dtype=torch.bfloat16),
                        w_ekn,
                        offs,
                    ),
                    "ld_global_vec16_into(",
                    True,
                ),
            ]
            for label, kern, args, marker, expect_mn in cases:
                bk = kern._bind_isolated(args)
                seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                    bk.env, bk.host_function.device_ir
                )
                mn = [
                    c
                    for c in seeds
                    if c.get("tcgen05_grouped_worklist_orientation") == "mn"
                    and c.get("tcgen05_grouped_a_producer")
                    == TCGEN05_GROUPED_A_PRODUCER_LDST
                ]
                nm = [
                    c
                    for c in seeds
                    if c.get("tcgen05_grouped_worklist_orientation") != "mn"
                    and c.get("tcgen05_grouped_a_producer")
                    == TCGEN05_GROUPED_A_PRODUCER_LDST
                ]
                self.assertTrue(nm, msg=f"missing NM ldst seeds for {label}")
                code_nm = bk.to_triton_code(nm[0])
                ast.parse(code_nm)
                self.assertIn(marker, code_nm)
                self.assertTrue(
                    "st_shared_vec8_16b(" in code_nm
                    or "st_shared_rmem_vec8_16b(" in code_nm
                )
                self.assertIn("'b_cp_async': True", code_nm)
                self.assertIn("'a_prologue_aux_idxs':", code_nm)
                if expect_mn:
                    self.assertTrue(mn, msg=f"missing MN ldst seeds for {label}")
                    code_mn = bk.to_triton_code(mn[0])
                    ast.parse(code_mn)
                    self.assertIn(marker, code_mn)
                    self.assertIn("'a_cp_async': True", code_mn)

    def test_keep_masked_prologue_is_refused(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            se = torch.zeros((S,), dtype=torch.int32)
            x = torch.empty((T, K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk = _keep_masked_bias_prologue_kernel._bind_isolated((x, se, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertEqual(seeds, [])

    def test_misaligned_secondary_leaf_is_refused(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            x = torch.empty((T, K), dtype=torch.bfloat16)
            # Outer stride (K + 4) * 2 = 1032 bytes (% 16 == 8) -> odd rows misaligned for 16B loads.
            y = torch.empty((T, K + 4), dtype=torch.bfloat16)[:, :K]
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk = _two_leaf_add_gmm_kernel._bind_isolated((x, y, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertEqual(seeds, [])

    def test_mixed_dtype_two_leaf_primary_consistency(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            x8 = torch.empty((T, K), dtype=torch.float8_e4m3fn)
            y = torch.empty((T, K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk = _two_leaf_add_gmm_kernel._bind_isolated((x8, y, idx, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertTrue(seeds)
            code = bk.to_triton_code(seeds[0])
            ast.parse(code)
            self.assertIn("ld_global_vec8_into(", code)

    def test_offset_base_weights_view_is_refused(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            s = torch.ones((S,), dtype=torch.float32)
            x = torch.empty((T, K), dtype=torch.bfloat16)
            # Offset weights base by 1 bf16 element (2 bytes off 16-byte boundary).
            w_buf = torch.empty((E * N * K + 1,), dtype=torch.bfloat16)
            w_off = w_buf[1:].view(E, N, K)
            bk = _gather_scale_gmm_kernel._bind_isolated((x, idx, s, w_off, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertEqual(seeds, [])

    def test_wide_n_mn_ldst_warps_16_repaired_or_rejected(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        state = CuteTcgen05Config(ConfigSpec(backend=CuteBackend()))
        state.grouped_a_prologue_required = True
        cfg: dict[str, object] = {
            "tcgen05_grouped_mode": TCGEN05_GROUPED_MODE_WORKLIST_NM,
            "tcgen05_grouped_worklist_orientation": "mn",
            "tcgen05_grouped_worklist_mma_n": 256,
            "tcgen05_cluster_m": 2,
            "tcgen05_grouped_a_producer": TCGEN05_GROUPED_A_PRODUCER_LDST,
            "tcgen05_grouped_a_warps": 16,
        }
        with self.assertRaises(InvalidConfig):
            _normalize_grouped_a_producer(state, dict(cfg), fix_invalid=False)
        repaired = dict(cfg)
        _normalize_grouped_a_producer(state, repaired, fix_invalid=True)
        self.assertEqual(repaired["tcgen05_grouped_a_warps"], 8)

    def test_unheld_prologue_clone_is_refused(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            scores = torch.ones((S,), dtype=torch.float32)
            x = torch.empty((T, K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk = _unheld_clone_prologue_kernel._bind_isolated((x, idx, scores, w, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            self.assertEqual(seeds, [])

    def test_misaligned_fp8_a_base_is_refused(self) -> None:
        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 8, 512, 512
            S = 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            idx = torch.zeros((S,), dtype=torch.int32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            # FP8 A shifted by 8 bytes (8-byte aligned, NOT 16-byte aligned).
            x8_off = torch.empty((T * K + 8,), dtype=torch.float8_e4m3fn)[8:].view(T, K)
            bk_fp8 = _gather_fp8cvt_gmm_kernel._bind_isolated((x8_off, idx, w, offs))
            self.assertEqual(
                CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                    bk_fp8.env, bk_fp8.host_function.device_ir
                ),
                [],
            )

    def test_prologue_view_held_refuses_subclass_and_mode_launches(self) -> None:
        from torch.overrides import TorchFunctionMode

        from helion._compiler.cute import host_values
        from helion._compiler.cute.backend import CuteBackend
        from helion.exc import BackendUnsupported

        class _BiasSubclass(torch.Tensor):
            pass

        class _NoopMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                return func(*args, **(kwargs or {}))

        with gb300_target(), forbid_cuda_work():
            S, E, K, N = 2048, 8, 512, 512
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            gu = torch.empty((S, 2 * K), dtype=torch.bfloat16)
            bias = torch.empty((E, 2 * K), dtype=torch.bfloat16)
            w_ekn = torch.empty((E, K, N), dtype=torch.bfloat16).transpose(1, 2)
            bk = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w_ekn, offs))
            self.assertIsNotNone(host_values._call_check(bk))

            called = False

            def _stub(*args: object) -> None:
                nonlocal called
                called = True

            guarded = CuteBackend().guard_launches(bk, _stub)
            # 1. Plain call matching bound metadata reaches stub.
            guarded(gu, bias, w_ekn, offs)
            self.assertTrue(called)
            # 2. Subclass argument is refused before reaching stub.
            called = False
            bias_sub = bias.as_subclass(_BiasSubclass)
            with self.assertRaises(BackendUnsupported):
                guarded(gu, bias_sub, w_ekn, offs)
            self.assertFalse(called)
            # 3. Call under a TorchFunctionMode is refused before reaching stub.
            with _NoopMode(), self.assertRaises(BackendUnsupported):
                guarded(gu, bias, w_ekn, offs)
            self.assertFalse(called)

    def test_coop_and_wide_n_ldst_prologue_codegen_and_repair(self) -> None:
        with gb300_target(), forbid_cuda_work():
            S, E, K, N = 1024, 4, 512, 2048
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            gu = torch.empty((S, 2 * K), dtype=torch.bfloat16)
            bias = torch.empty((E, 2 * K), dtype=torch.bfloat16)
            w_enk = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w_enk, offs))
            seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk.env, bk.host_function.device_ir
            )
            for mma_n, cn, expect_coop, expect_wide in (
                (256, 2, True, False),
                (512, 1, False, True),
                (512, 2, True, True),
            ):
                cfg = next(
                    s
                    for s in seeds
                    if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                    and s.config.get("tcgen05_cluster_m") == 2
                    and s.config.get("tcgen05_grouped_worklist_mma_n") == mma_n
                    and s.config.get("tcgen05_cluster_n", 1) == cn
                    and s.config.get("tcgen05_grouped_a_warps") == 8
                )
                src = bk.to_triton_code(cfg)
                self.assertIn("cute.math.rcp(", src)
                # Interleaved (gate, up) SwiGLU lowers elementwise scalar ops
                # (no deinterleave_vec16_to_ssa / F32x2 vector unpack overhead).
                self.assertIn("cute.arch.fmin(", src)
                self.assertIn("cute.arch.fmax(", src)
                self.assertIn("st_shared_rmem_vec8_16b(", src)
                self.assertNotIn("deinterleave_vec16_to_ssa(", src)
                if expect_coop:
                    self.assertIn("cpasync_bulk_s2cluster", src)
                    self.assertIn("NamedBarrier(barrier_id=5,", src)
                    self.assertIn("tcgen05_gcoop_fwd_state", src)
                    self.assertIn("mcast_mode_mn=(0, 1)", src)
                else:
                    self.assertNotIn("cpasync_bulk_s2cluster", src)
                if expect_wide:
                    self.assertIn("tcgen05_nsub_sB", src)
                    self.assertIn("for _tcgen05_msub in cutlass.range(2", src)
                else:
                    self.assertNotIn("tcgen05_nsub_sB", src)

            # Partial-tail N where cdiv(N, 512) is even (e.g. N=2880 -> 6 tiles)
            # admits wide-N cluster_n=2; odd cdiv(N, 512) (N=1536 -> 3) does not.
            w_2880 = torch.empty((E, 2880, K), dtype=torch.bfloat16)
            bk_2880 = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w_2880, offs))
            seeds_2880 = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_2880.env, bk_2880.host_function.device_ir
            )
            wide_2880 = next(
                s
                for s in seeds_2880
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_grouped_worklist_mma_n") == 512
                and s.config.get("tcgen05_cluster_n", 1) == 2
            )
            self.assertIn("cpasync_bulk_s2cluster", bk_2880.to_triton_code(wide_2880))

            w_1536 = torch.empty((E, 1536, K), dtype=torch.bfloat16)
            bk_1536 = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w_1536, offs))
            seeds_1536 = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_1536.env, bk_1536.host_function.device_ir
            )
            self.assertFalse(
                any(
                    s.config.get("tcgen05_grouped_worklist_mma_n") == 512
                    and s.config.get("tcgen05_cluster_n", 1) == 2
                    for s in seeds_1536
                )
            )

            # Negative: mma_n=512 on 1-CTA or NM worklist is refused.
            bad_cfg = helion.Config(
                **{
                    **cfg.config,
                    "tcgen05_cluster_m": 1,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_grouped_worklist_source_m_tile": 128,
                    "tcgen05_grouped_worklist_mma_n": 512,
                }
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk.config_spec.normalize(bad_cfg)

            # Negative: mma_n=512 is also refused on gather4 and on plain TMA-A
            # (non-gather) worklists, and when block_k != 64.
            bad_g4 = helion.Config(
                **{
                    **cfg.config,
                    "tcgen05_grouped_a_producer": "gather4",
                    "tcgen05_grouped_a_warps": 0,
                    "tcgen05_grouped_worklist_mma_n": 512,
                }
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk.config_spec.normalize(bad_g4)

            @helion.kernel(static_shapes=True)
            def _plain_grouped_mm(
                a_in: torch.Tensor, w_in: torch.Tensor, offs_in: torch.Tensor
            ) -> torch.Tensor:
                slots = a_in.size(0)
                groups, n_dim, k_dim = w_in.shape
                bm = hl.register_block_size(128)
                bn = hl.register_block_size(128)
                bk_sz = hl.register_block_size(64)
                out = torch.empty([slots, n_dim], dtype=a_in.dtype, device=a_in.device)
                for g_t, m_t, n_t in hl.tile(
                    [groups, slots, n_dim], block_size=[1, bm, bn]
                ):
                    g = g_t.index.sum()
                    start = offs_in[g]
                    extent = offs_in[g + 1] - start
                    rows = start + m_t.index
                    valid = m_t.index < extent
                    acc = hl.zeros([m_t, n_t], dtype=torch.float32)
                    for k_t in hl.tile(k_dim, block_size=bk_sz):
                        acc = torch.addmm(
                            acc,
                            hl.load(a_in, [rows, k_t], extra_mask=valid[:, None]),
                            w_in[g, n_t, k_t].T,
                        )
                    hl.store(
                        out, [rows, n_t], acc.to(out.dtype), extra_mask=valid[:, None]
                    )
                return out

            bk_plain = _plain_grouped_mm._bind_isolated(
                (torch.empty((S, K), dtype=torch.bfloat16), w_enk, offs)
            )
            plain_mn = next(
                s
                for s in CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                    bk_plain.env, bk_plain.host_function.device_ir
                )
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_cluster_m") == 2
            )
            bad_plain_512 = helion.Config(
                **{**plain_mn.config, "tcgen05_grouped_worklist_mma_n": 512}
            )
            with self.assertRaises(helion.exc.InvalidConfig):
                bk_plain.config_spec.normalize(bad_plain_512)

    def test_silu_div_rejects_add_alpha_and_helper_alias_avoids_shadowing(self) -> None:
        # SMEM accounting counts wide-N second B ring, coop mbarriers, and
        # 1-CTA dual-B second tensormap (checked on register output staging to
        # inspect exact unpadded byte deltas).
        base_smem = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
        )
        wide_smem = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            n_subtile_count=2,
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
        )
        coop_smem = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            n_subtile_count=2,
            grouped_a_coop=True,
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
        )
        self.assertEqual(wide_smem - base_smem, 4 * 16384)
        # (96 bytes of barriers in front of rings that start at whole 128 bytes)
        self.assertEqual(coop_smem - wide_smem, 128)

        dual_1cta_base = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=128,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=1,
            orientation="mn",
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
        )
        dual_1cta_smem = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=128,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=1,
            orientation="mn",
            grouped_dual_b=True,
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
        )
        self.assertEqual(dual_1cta_smem - dual_1cta_base, 128)

        # M,N gathered/prologue worklists align smem_a to 1024 B (not 128 B).
        # At E=104 with wide-N + coop + ab=4 + 2 C stages, the 1024-byte A
        # alignment is what passes GB300's 232,448 B cap.
        smem_a128 = tcgen05_grouped_worklist_smem_bytes(
            group_count=104,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            n_subtile_count=2,
            grouped_a_coop=True,
            a_alignment=128,
        )
        smem_a1024 = tcgen05_grouped_worklist_smem_bytes(
            group_count=104,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=256,
            bk=64,
            dtype_bytes=2,
            ab_stages=4,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="mn",
            n_subtile_count=2,
            grouped_a_coop=True,
            a_alignment=1024,
        )
        self.assertEqual(smem_a128, 232196)
        self.assertEqual(smem_a1024, 232580)

        # Symmetrically, N,M gathered/prologue worklists align smem_b to 1024 B.
        # B starts behind the barriers and the two TensorMaps, at offset 384, and
        # with that alignment at 1024.
        smem_b128 = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=224,
            bn=128,
            bk=64,
            dtype_bytes=2,
            ab_stages=3,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="nm",
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
            b_alignment=128,
        )
        smem_b1024 = tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=224,
            bn=128,
            bk=64,
            dtype_bytes=2,
            ab_stages=3,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
            orientation="nm",
            output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
            b_alignment=1024,
        )
        self.assertGreater(smem_b1024, smem_b128)

        # match_silu_div_node must reject add(..., alpha=2) kwargs.
        g = torch.fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = torch.empty((128, 128), dtype=torch.float32)
        neg = g.call_function(torch.ops.aten.neg.default, (x,))
        exp = g.call_function(torch.ops.aten.exp.default, (neg,))
        add_alpha = g.call_function(torch.ops.aten.add.Tensor, (exp, 1.0), {"alpha": 2})
        div_bad = g.call_function(torch.ops.aten.div.Tensor, (x, add_alpha))
        div_bad.meta["val"] = torch.empty((128, 128), dtype=torch.float32)
        self.assertIsNone(match_silu_div_node(div_bad))

        # Wide-N (mma_n=512) + column-varying epilogue bias indexes columns via
        # (cta_tile_idx_n * 2 + _tcgen05_msub) * 256, AND a kernel named
        # ``flash_rt`` avoids shadowing ``_helion_flash_rt``.
        @helion.kernel(static_shapes=True)
        def flash_rt(
            x_in: torch.Tensor,
            tok_idx: torch.Tensor,
            w_in: torch.Tensor,
            out_bias: torch.Tensor,
            offs_in: torch.Tensor,
        ) -> torch.Tensor:
            slots = tok_idx.size(0)
            groups, n_dim, k_dim = w_in.shape
            bm = hl.register_block_size(128)
            bn = hl.register_block_size(128)
            bk_sz = hl.register_block_size(64)
            out = torch.empty([slots, n_dim], dtype=torch.bfloat16, device=x_in.device)
            for g_t, m_t, n_t in hl.tile(
                [groups, slots, n_dim], block_size=[1, bm, bn]
            ):
                g = g_t.index.sum()
                start = offs_in[g]
                extent = offs_in[g + 1] - start
                rows = start + m_t.index
                valid = m_t.index < extent
                t_rows = hl.load(tok_idx, [rows], extra_mask=valid)
                acc = hl.zeros([m_t, n_t], dtype=torch.float32)
                for k_t in hl.tile(k_dim, block_size=bk_sz):
                    a_raw = hl.load(x_in, [t_rows, k_t], extra_mask=valid[:, None])
                    a_t = (a_raw.to(torch.float32) * 0.5).to(torch.bfloat16)
                    acc = torch.addmm(acc, a_t, w_in[g, n_t, k_t].T)
                val = acc + out_bias[g, n_t].to(torch.float32)[None, :]
                hl.store(out, [rows, n_t], val.to(out.dtype), extra_mask=valid[:, None])
            return out

        with gb300_target(), forbid_cuda_work():
            T, E, K, N = 512, 4, 512, 2048
            S = 1024
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            ti = torch.zeros((S,), dtype=torch.int32)
            x_bf = torch.empty((T, K), dtype=torch.bfloat16)
            w_bf = torch.empty((E, N, K), dtype=torch.bfloat16)
            ob = torch.empty((E, N), dtype=torch.bfloat16)
            bk_fr = flash_rt._bind_isolated((x_bf, ti, w_bf, ob, offs))
            seeds_fr = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_fr.env, bk_fr.host_function.device_ir
            )
            wide_coop = next(
                s
                for s in seeds_fr
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_grouped_worklist_mma_n") == 512
                and s.config.get("tcgen05_cluster_n", 1) == 2
            )
            src_fr = bk_fr.to_triton_code(wide_coop)
            self.assertIn("_helion_flash_rt_mod.cpasync_bulk_s2cluster", src_fr)
            self.assertIn("cutlass.Int32(_tcgen05_msub)) * cutlass.Int32(256)", src_fr)
            self.assertIn("'resident_grid': True", src_fr)

            # Permuted block-size order (K at index 0) on wide-N normalizer.
            perm_wide_state = CuteTcgen05Config(bk_fr.env.config_spec)
            perm_wide_state.grouped_a_prologue_required = True
            perm_wide_state.matmul_block_ids = (1, 2, 0)
            perm_wide_ok: dict[str, object] = {
                "block_sizes": [64, 128, 128],
                "tcgen05_grouped_mode": TCGEN05_GROUPED_MODE_WORKLIST_NM,
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_cluster_m": 2,
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 512,
                "tcgen05_grouped_a_producer": "ldst",
                "tcgen05_grouped_a_warps": 8,
            }
            _normalize_grouped_a_producer(
                perm_wide_state, perm_wide_ok, fix_invalid=False
            )
            perm_wide_bad_k = {**perm_wide_ok, "block_sizes": [128, 128, 64]}
            with self.assertRaises(InvalidConfig):
                _normalize_grouped_a_producer(
                    perm_wide_state, perm_wide_bad_k, fix_invalid=False
                )

    def test_swiglu_partial_n_coop_seeds_survive_config_generation(self) -> None:
        """On partial-N even-tile-count shapes (e.g. N=2880 -> 6 tiles of 512),
        ``ConfigGeneration`` preserves ``cluster_n=2`` wide-N ``ldst`` seeds,
        renders deep N,M rings under ``prologue_view_held`` without raising
        ``BackendUnsupported``, and locks ``tcgen05_grouped_mode`` search
        choices to ``('worklist_nm',)``."""
        with forbid_cuda_work(), gb300_target():
            E, S, K, N = 32, 4000, 2880, 2880
            gu = torch.empty((S, 2 * K), dtype=torch.bfloat16)
            bias = torch.empty((E, 2 * K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w, offs))
            cg = ConfigGeneration(bk.config_spec)
            seeds = [cfg for _, cfg in cg.seed_flat_config_pairs()]
            cn2_wide = [
                cfg
                for cfg in seeds
                if cfg.config.get("tcgen05_cluster_n") == 2
                and cfg.config.get("tcgen05_grouped_worklist_mma_n") == 512
            ]
            self.assertTrue(cn2_wide)
            deep_nm = [
                cfg
                for cfg in seeds
                if cfg.config.get("tcgen05_grouped_worklist_orientation") == "nm"
                and int(cfg.config.get("tcgen05_ab_stages", 0))
                > TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
            ]
            # Deep N,M rings emitted under prologue_view_held must render
            # cleanly in codegen (consistent with analysis.index_reach_proven).
            self.assertTrue(deep_nm)
            self.assertIn("tcgen05_ab_pipeline", bk.to_triton_code(deep_nm[0]))
            gm_frag = tcgen05_surface.flat_fields(bk.config_spec._cute_tcgen05_config)[
                "tcgen05_grouped_mode"
            ]
            self.assertEqual(gm_frag.search_choices, ("worklist_nm",))

    def test_duplicate_slice_load_and_singleton_3d_decline(self) -> None:
        """Duplicate 3-D slice loads bind every FX leaf cleanly without KeyError,
        and a 3-D A with ``shape[2] == 1`` is declined at bind time."""

        @helion.kernel(static_shapes=True)
        def _dup_slice_prologue(
            gu: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
        ) -> torch.Tensor:
            groups, n_dim, k_dim = w.shape
            slots = gu.shape[0]
            gu3 = gu.view(slots, k_dim, 2)
            out = torch.empty((slots, n_dim), device=gu.device, dtype=gu.dtype)
            bm = hl.register_block_size(slots)
            bn = hl.register_block_size(n_dim)
            bk_s = hl.register_block_size(k_dim)
            for gt, mt, nt in hl.tile([groups, slots, n_dim], block_size=[1, bm, bn]):
                g = gt.index.sum()
                st = offs[g]
                ext = offs[g + 1] - st
                rows = st + mt.index
                valid = mt.index < ext
                acc = hl.zeros([mt, nt], dtype=torch.float32)
                for kt in hl.tile(k_dim, block_size=bk_s):
                    g0 = hl.load(gu3, [rows, kt, 0], extra_mask=valid[:, None]).float()
                    g0_dup = hl.load(
                        gu3, [rows, kt, 0], extra_mask=valid[:, None]
                    ).float()
                    u0 = hl.load(gu3, [rows, kt, 1], extra_mask=valid[:, None]).float()
                    a_t = ((g0 + g0_dup) * u0).to(torch.bfloat16)
                    acc = torch.addmm(acc, a_t, w[g, nt, kt].T)
                hl.store(out, [rows, nt], acc.to(out.dtype), extra_mask=valid[:, None])
            return out

        @helion.kernel(static_shapes=True)
        def _singleton_3d_prologue(
            x3: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
        ) -> torch.Tensor:
            groups, n_dim, k_dim = w.shape
            slots = x3.shape[0]
            out = torch.empty((slots, n_dim), device=x3.device, dtype=x3.dtype)
            bm = hl.register_block_size(slots)
            bn = hl.register_block_size(n_dim)
            bk_s = hl.register_block_size(k_dim)
            for gt, mt, nt in hl.tile([groups, slots, n_dim], block_size=[1, bm, bn]):
                g = gt.index.sum()
                st = offs[g]
                ext = offs[g + 1] - st
                rows = st + mt.index
                valid = mt.index < ext
                acc = hl.zeros([mt, nt], dtype=torch.float32)
                for kt in hl.tile(k_dim, block_size=bk_s):
                    v = hl.load(x3, [rows, kt, 0], extra_mask=valid[:, None]).float()
                    a_t = (v + 1.0).to(torch.bfloat16)
                    acc = torch.addmm(acc, a_t, w[g, nt, kt].T)
                hl.store(out, [rows, nt], acc.to(out.dtype), extra_mask=valid[:, None])
            return out

        with gb300_target(), forbid_cuda_work():
            E, S, K, N = 8, 2048, 512, 512
            offs = torch.arange(0, S + 1, S // E, dtype=torch.int32)
            gu = torch.empty((S, 2 * K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            bk_dup = _dup_slice_prologue._bind_isolated((gu, w, offs))
            seeds_dup = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
                bk_dup.env, bk_dup.host_function.device_ir
            )
            self.assertTrue(seeds_dup)
            src_dup = bk_dup.to_triton_code(seeds_dup[0])
            self.assertIn("ld_global_vec16_into", src_dup)

            x3 = torch.empty((S, K, 1), dtype=torch.bfloat16)
            bk_s1 = _singleton_3d_prologue._bind_isolated((x3, w, offs))
            self.assertFalse(bk_s1.config_spec.tcgen05.grouped_a_prologue_required)

    def test_prologue_decode_1cta_smt64_and_prefill_wide_cn1_seed_priority(
        self,
    ) -> None:
        """Decode ``a_prologue_required`` binds (``avg_rows <= 64``) lead
        ``ConfigGeneration`` with 1-CTA M,N ``source_m_tile=64`` ``ldst`` seeds
        (admitting ``num_a_warps=16`` on ``smt=64`` while refusing it on
        ``smt=256``), while prefill binds with ``N=1536`` lead with
        ``wide_cn1`` ``explicit_epi_tile (128, 32)``."""
        with forbid_cuda_work(), gb300_target():
            # Decode regime (16 rows/expert): 1-CTA M,N smt=64 w=16 leads.
            E, S, K, N = 32, 512, 2880, 2880
            gu = torch.empty((S, 2 * K), dtype=torch.bfloat16)
            bias = torch.empty((E, 2 * K), dtype=torch.bfloat16)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk_dec = _swiglu_down_gmm_kernel._bind_isolated((gu, bias, w, offs))
            dec_seeds = [
                cfg
                for _, cfg in ConfigGeneration(
                    bk_dec.config_spec
                ).seed_flat_config_pairs()
            ]
            smt64_w16 = next(
                (
                    (i, cfg)
                    for i, cfg in enumerate(dec_seeds[:4])
                    if cfg.config.get("tcgen05_cluster_m") == 1
                    and cfg.config.get("tcgen05_grouped_worklist_source_m_tile") == 64
                    and cfg.config.get("tcgen05_grouped_worklist_mma_n") == 256
                    and cfg.config.get("tcgen05_grouped_a_warps") == 16
                    and cfg.config["block_sizes"][2] == 64
                ),
                None,
            )
            self.assertIsNotNone(smt64_w16)
            assert smt64_w16 is not None
            bk_dec.config_spec.normalize(dict(smt64_w16[1].config), _fix_invalid=False)
            self.assertIn("tcgen05_ab_pipeline", bk_dec.to_triton_code(smt64_w16[1]))

            # Prefill regime (N=1536, 1024 rows/expert): wide_cn1 epi32 leads at index 0.
            E2, S2, K2, N2 = 128, 131072, 2048, 1536
            x2 = torch.empty((16384, K2), dtype=torch.bfloat16)
            idx2 = torch.empty((S2,), dtype=torch.int32)
            sc2 = torch.empty((S2,), dtype=torch.float32)
            w2 = torch.empty((E2, N2, K2), dtype=torch.bfloat16)
            offs2 = torch.empty((E2 + 1,), dtype=torch.int32)
            bk_pre = _gather_scale_gmm_kernel._bind_isolated((x2, idx2, sc2, w2, offs2))
            pre_seeds = [
                cfg
                for _, cfg in ConfigGeneration(
                    bk_pre.config_spec
                ).seed_flat_config_pairs()
            ]
            top = pre_seeds[0].config
            self.assertEqual(top.get("tcgen05_grouped_worklist_mma_n"), 512)
            self.assertEqual(top.get("tcgen05_cluster_n", 1), 1)
            self.assertEqual(top.get("tcgen05_layout_overrides_epi_tile_n"), 32)
            self.assertEqual(top.get("tcgen05_ab_stages"), 4)

    def test_plain_2d_pointwise_prologue_admitted_under_int64_index_dtype(
        self,
    ) -> None:
        """Plain 2-D pointwise-prologue kernels under 64-bit index_dtype (e.g.
        large MoE weight banks) admit ldst worklist_nm seeds, normalize
        idempotently, and render."""
        kernel_i64 = helion.kernel(
            _gather_scale_gmm_kernel.fn,
            static_shapes=True,
            index_dtype=torch.int64,
        )
        with forbid_cuda_work(), gb300_target():
            E, T, S, K, N = 8, 512, 2048, 512, 512
            x = torch.empty((T, K), dtype=torch.bfloat16)
            idx = torch.empty((S,), dtype=torch.int32)
            sc = torch.empty((S,), dtype=torch.float32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = kernel_i64._bind_isolated((x, idx, sc, w, offs))
            self.assertEqual(bk.env.index_dtype, torch.int64)
            seeds = [
                cfg
                for _, cfg in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            self.assertTrue(seeds)
            self.assertEqual(seeds[0].config.get("tcgen05_grouped_mode"), "worklist_nm")
            self.assertEqual(
                seeds[0].config.get("tcgen05_grouped_a_producer"),
                TCGEN05_GROUPED_A_PRODUCER_LDST,
            )
            repaired = dict(seeds[0].config)
            bk.config_spec.normalize(repaired, _fix_invalid=True)
            repaired_twice = dict(repaired)
            bk.config_spec.normalize(repaired_twice, _fix_invalid=True)
            self.assertEqual(repaired, repaired_twice)
            code = bk.to_triton_code(seeds[0])
            self.assertIn("cutlass.Int64(", code)
            mn_clc = [
                s
                for s in seeds
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_persistence_model") == "clc_persistent"
            ]
            self.assertTrue(mn_clc)
            self.assertIn("cutlass.Int64(", bk.to_triton_code(mn_clc[0]))
            # 2-D leaf buffers are pre-zeroed once per work tile before the
            # K-loop rather than via an inner-loop elif branch on slot_ok.
            self.assertIn(".fill(cutlass.BFloat16(0))", code)
            self.assertNotIn("elif tcgen05_gldst_slot_ok", code)
            self.assertIn("wait_merged_ab_full(", code)
            self.assertNotIn("tcgen05_ab_pipeline.consumer_try_wait(", code)

    def test_deep_k_decode_ldst_prologue_emits_1cta_64x128_bk128_aw16_seed(
        self,
    ) -> None:
        """Deep-K decode pointwise-prologue binds seed compact 1-CTA M,N 64x128
        BK=128 ab=4 aw=16 ldst configs (static + CLC) when ``block_k`` allows
        128, and omit them when ``block_k`` is capped at 64."""

        @helion.kernel(static_shapes=True)
        def _gather_scale_bk128_kernel(
            x: torch.Tensor,
            idx: torch.Tensor,
            s: torch.Tensor,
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
                scale = hl.load(s, [rows], extra_mask=valid).to(torch.float32)
                acc = hl.zeros([row_tile, col_tile], dtype=torch.float32)
                for inner in hl.tile(reduction, block_size=block_k):
                    raw = hl.load(x, [token, inner], extra_mask=valid[:, None])
                    left = (raw.to(torch.float32) * scale[:, None]).to(x.dtype)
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
            sc = torch.empty((S,), dtype=torch.float32)
            w = torch.empty((E, N, K), dtype=torch.bfloat16)
            offs = torch.empty((E + 1,), dtype=torch.int32)
            bk = _gather_scale_bk128_kernel._bind_isolated((x, idx, sc, w, offs))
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
                == TCGEN05_GROUPED_A_PRODUCER_LDST
                and s.config.get("tcgen05_grouped_a_warps") == 16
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
            code = bk.to_triton_code(bk128_seeds[0])
            self.assertIn("_BLOCK_SIZE_2 = 128", code)

            # When block_k is capped at 64, BK=128 seeds must not be emitted.
            bk64 = _gather_scale_gmm_kernel._bind_isolated((x, idx, sc, w, offs))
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


@pytest.mark.cuda
class TestCuteGroupedPointwisePrologueGPU(TestCase):
    @staticmethod
    def _make_offsets(device: torch.device) -> torch.Tensor:
        counts = torch.tensor(
            [0, 3, 0, 517, 128, 0, 1400, 0], dtype=torch.int32, device=device
        )
        return torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                counts.cumsum(0, dtype=torch.int32),
            ]
        )

    def _run_mn_and_nm(
        self,
        kern: helion.Kernel,
        args: tuple[object, ...],
        ref: torch.Tensor,
        *,
        run_mn: bool = True,
    ) -> None:
        bk = kern._bind_isolated(args)
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        preds = [
            lambda c: (
                c.get("tcgen05_grouped_worklist_orientation") != "mn"
                and c.get("tcgen05_cluster_m") == 1
            ),
        ]
        if run_mn:
            preds.insert(
                0, lambda c: c.get("tcgen05_grouped_worklist_orientation") == "mn"
            )
        for pred in preds:
            matches = [c for c in seeds if pred(c)]
            self.assertTrue(matches)
            kfn = helion.kernel(kern.fn, config=matches[0], static_shapes=True)
            got = kfn(*args)
            torch.testing.assert_close(got, ref, atol=5e-2, rtol=5e-2)

    def test_gather_scale_correctness(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(0)
        device = torch.device("cuda")
        E, S, T, K, N = 8, 2048, 512, 512, 512
        offs = self._make_offsets(device)
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.25
        idx32 = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        sc = torch.randn((S,), dtype=torch.float32, device=device) * 0.5
        w_enk = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.2
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            st, ed = int(offs[g].item()), int(offs[g + 1].item())
            if ed > st:
                a = (x[idx32[st:ed].long()].float() * sc[st:ed][:, None]).to(
                    torch.bfloat16
                )
                ref[st:ed] = (a.float() @ w_enk[g].float().T).to(torch.bfloat16)
        self._run_mn_and_nm(_gather_scale_gmm_kernel, (x, idx32, sc, w_enk, offs), ref)

    def test_slot_scale_correctness(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(1)
        device = torch.device("cuda")
        E, S, T, K, N = 8, 2048, 512, 512, 512
        offs = self._make_offsets(device)
        x = torch.randn((T, K), dtype=torch.bfloat16, device=device) * 0.25
        idx64 = torch.randint(0, T * 4, (S,), dtype=torch.int64, device=device)
        sc = torch.randn((S,), dtype=torch.float32, device=device) * 0.5
        w_ekn = (
            torch.randn((E, K, N), dtype=torch.bfloat16, device=device) * 0.2
        ).transpose(1, 2)
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            st, ed = int(offs[g].item()), int(offs[g + 1].item())
            if ed > st:
                tok = torch.div(idx64[st:ed], 4, rounding_mode="floor")
                a = (x[tok.long()].float() * sc[st:ed][:, None]).to(torch.bfloat16)
                ref[st:ed] = (a.float() @ w_ekn[g].float().T).to(torch.bfloat16)
        self._run_mn_and_nm(_slot_scale_gmm_kernel, (x, idx64, sc, w_ekn, offs, 4), ref)

    def test_gather_fp8cvt_correctness(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(2)
        device = torch.device("cuda")
        E, S, T, K, N = 8, 2048, 512, 512, 512
        offs = self._make_offsets(device)
        x8 = (torch.randn((T, K), dtype=torch.float32, device=device) * 0.5).to(
            torch.float8_e4m3fn
        )
        idx32 = torch.randint(0, T, (S,), dtype=torch.int32, device=device)
        w_enk = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) * 0.2
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            st, ed = int(offs[g].item()), int(offs[g + 1].item())
            if ed > st:
                a = x8[idx32[st:ed].long()].to(torch.float32).to(torch.bfloat16)
                ref[st:ed] = (a.float() @ w_enk[g].float().T).to(torch.bfloat16)
        self._run_mn_and_nm(_gather_fp8cvt_gmm_kernel, (x8, idx32, w_enk, offs), ref)

    def test_swiglu_down_correctness(self) -> None:
        require_blackwell_tcgen05_runtime()
        torch.manual_seed(3)
        device = torch.device("cuda")
        E, S, K, N = 8, 2048, 512, 512
        offs = self._make_offsets(device)
        gu = torch.randn((S, 2 * K), dtype=torch.bfloat16, device=device) * 0.5
        bias = torch.randn((E, 2 * K), dtype=torch.bfloat16, device=device) * 0.2
        w_ekn = (
            torch.randn((E, K, N), dtype=torch.bfloat16, device=device) * 0.2
        ).transpose(1, 2)
        gu3 = gu.view(S, K, 2)
        bias3 = bias.view(E, K, 2)
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            st, ed = int(offs[g].item()), int(offs[g + 1].item())
            if ed > st:
                hg = gu3[st:ed, :, 0].float() + bias3[g, :, 0].float()[None, :]
                hu = gu3[st:ed, :, 1].float() + bias3[g, :, 1].float()[None, :]
                gate = torch.clamp(hg, max=7.0).to(torch.bfloat16).to(torch.float32)
                up = (
                    torch.clamp(hu, min=-7.0, max=7.0)
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                a = ((up + 1.0) * (gate * torch.sigmoid(gate * 1.702))).to(
                    torch.bfloat16
                )
                ref[st:ed] = (a.float() @ w_ekn[g].float().T).to(torch.bfloat16)
        self._run_mn_and_nm(
            _swiglu_down_gmm_kernel, (gu, bias, w_ekn, offs), ref, run_mn=True
        )

    def test_coop_and_wide_n_swiglu_down_and_exact_math_gpu(self) -> None:
        require_blackwell_tcgen05_runtime()
        device = DEVICE
        E, K, N = 8, 512, 2048
        offs = self._make_offsets(device)
        S = int(offs[-1].item())
        torch.manual_seed(17)
        gu = torch.randn((S, 2 * K), dtype=torch.bfloat16, device=device) * 0.5
        bias = torch.randn((E, 2 * K), dtype=torch.bfloat16, device=device) * 0.1
        w = torch.randn((E, N, K), dtype=torch.bfloat16, device=device) / (K**0.5)
        gu3 = gu.view(S, K, 2)
        bias3 = bias.view(E, K, 2)
        ref = torch.empty((S, N), dtype=torch.bfloat16, device=device)
        for g in range(E):
            st, ed = int(offs[g].item()), int(offs[g + 1].item())
            if ed > st:
                hg = gu3[st:ed, :, 0].float() + bias3[g, :, 0].float()[None, :]
                hu = gu3[st:ed, :, 1].float() + bias3[g, :, 1].float()[None, :]
                gate = torch.clamp(hg, max=7.0).to(torch.bfloat16).to(torch.float32)
                up = (
                    torch.clamp(hu, min=-7.0, max=7.0)
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                a = ((up + 1.0) * (gate * torch.sigmoid(gate * 1.702))).to(
                    torch.bfloat16
                )
                ref[st:ed] = (a.float() @ w[g].float().T).to(torch.bfloat16)
        bk = _swiglu_down_gmm_kernel.bind((gu, bias, w, offs))
        seeds = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk.env, bk.host_function.device_ir
        )
        for mma_n, cn, cm, smt, aw in (
            (256, 2, 2, 256, 8),
            (512, 1, 2, 256, 8),
            (512, 2, 2, 256, 8),
            (256, 1, 1, 64, 16),
        ):
            cfg = next(
                s
                for s in seeds
                if s.config.get("tcgen05_grouped_worklist_orientation") == "mn"
                and s.config.get("tcgen05_cluster_m") == cm
                and s.config.get("tcgen05_grouped_worklist_source_m_tile") == smt
                and s.config.get("tcgen05_grouped_worklist_mma_n") == mma_n
                and s.config.get("tcgen05_cluster_n", 1) == cn
                and s.config.get("tcgen05_grouped_a_warps") == aw
            )
            kf = helion.kernel(
                _swiglu_down_gmm_kernel.fn, static_shapes=True, config=cfg
            )
            out = kf(gu, bias, w, offs)
            torch.testing.assert_close(out, ref, atol=0.05, rtol=0.05)

        # Verify short group-K aux tensors (shape[0] < group_count) decline
        # specialized grouped A-producer admission instead of reading OOB.
        short_bias3 = torch.empty((E - 1, K, 2), dtype=torch.bfloat16, device=device)
        gu3 = gu.view(S, K, 2)
        bk_short = _swiglu_down_3d_gmm_kernel._bind_isolated(
            (gu3, short_bias3, w, offs)
        )
        self.assertFalse(bk_short.config_spec.tcgen05.grouped_a_prologue_required)

        # Verify live slots whose gathered token is OOB (idx == x_rows) evaluate
        # the prologue DAG on zero-filled leaves (f(0) = 1.0 -> sum_k = 64),
        # matching ordinary CuTe's tensor_index_bounds_term masking.
        @helion.kernel(static_shapes=True)
        def _gathered_add1_gmm(
            x_t: torch.Tensor,
            idx_t: torch.Tensor,
            w_t: torch.Tensor,
            offs_t: torch.Tensor,
        ) -> torch.Tensor:
            slots = idx_t.size(0)
            groups, cols, red = w_t.shape
            out_t = torch.empty([slots, cols], dtype=x_t.dtype, device=x_t.device)
            bm = hl.register_block_size(128)
            bn = hl.register_block_size(128)
            bk_s = hl.register_block_size(64)
            for g_t, r_t, c_t in hl.tile([groups, slots, cols], block_size=[1, bm, bn]):
                g = g_t.index.sum()
                st = offs_t[g]
                ex = offs_t[g + 1] - st
                rows = st + r_t.index
                valid = r_t.index < ex
                acc = hl.zeros([r_t, c_t], dtype=torch.float32)
                for kk in hl.tile(red, block_size=bk_s):
                    tok = hl.load(idx_t, [rows], extra_mask=valid)
                    raw = hl.load(x_t, [tok, kk], extra_mask=valid[:, None])
                    lhs = (raw.float() + 1.0).to(x_t.dtype)
                    acc = torch.addmm(acc, lhs, w_t[g, c_t, kk].T)
                hl.store(
                    out_t, [rows, c_t], acc.to(out_t.dtype), extra_mask=valid[:, None]
                )
            return out_t

        x_oob = torch.zeros((192, 64), dtype=torch.bfloat16, device=device)
        idx_oob = torch.zeros((256,), dtype=torch.int32, device=device)
        idx_oob[0] = 192  # OOB token on live slot 0 -> leaf zero-filled, f(0) = 1.0
        w_oob = torch.ones((2, 256, 64), dtype=torch.bfloat16, device=device)
        offs_oob = torch.tensor([0, 128, 256], dtype=torch.int32, device=device)
        bk_oob = _gathered_add1_gmm.bind((x_oob, idx_oob, w_oob, offs_oob))
        seeds_oob = CuteTcgen05GroupedWorklistHeuristic._seed_configs(
            bk_oob.env, bk_oob.host_function.device_ir
        )
        ldst_cfg = next(
            s for s in seeds_oob if s.config.get("tcgen05_grouped_a_producer") == "ldst"
        )
        got_oob = helion.kernel(
            _gathered_add1_gmm.fn, static_shapes=True, config=ldst_cfg
        )(x_oob, idx_oob, w_oob, offs_oob)
        expected_row0 = torch.full((256,), 64.0, dtype=torch.bfloat16, device=device)
        torch.testing.assert_close(got_oob[0], expected_row0, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
