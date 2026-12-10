"""CPU tests for LdMatrix TMA-aux S2R, batched rowvec SMEM staging, and batched aux CLC."""

from __future__ import annotations

import random

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _scores_mask(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, sc: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc * sc + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        ).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_res_f32_out(a: torch.Tensor, b: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=torch.float32, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = acc + r[tile_l, tile_m, tile_n].to(torch.float32)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_rowvec_r3(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        bias = alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc + bias).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_rowvec_r3_two_out(
    q: torch.Tensor, kt: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = q.size()
    n = kt.size(2)
    out0 = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    out1 = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        out0[tile_l, tile_m, tile_n] = (
            acc + b0[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        ).to(q.dtype)
        out1[tile_l, tile_m, tile_n] = (acc + b1[tile_l, 0, tile_n][:, None, :]).to(
            q.dtype
        )
    return out0, out1


def test_tma_aux_ldmatrix_s2r_and_no_cta_membar() -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((192, 1024, 64), dtype=torch.bfloat16)
        kt = torch.empty((192, 1024, 64), dtype=torch.bfloat16).transpose(1, 2)
        mask = torch.empty((1024, 1024), dtype=torch.bfloat16)
        bound = _scores_mask._bind_isolated((q, kt, mask, 0.125))
        state = bound.config_spec.tcgen05
        assert surface._plain_clc_persistence_search_enabled(state)
        assert surface._clc_persistence_search_enabled(state)

        seeds = bound.config_spec.compiler_seed_configs
        clc_seeds = [
            s
            for s in seeds
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc_seeds
        # Batched aux CLC seeds sit at the front of autotune_seed_configs,
        # ahead of the rest of the search seeds.
        assert any(
            s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_aux_load_mode") == "epi_tma"
            for s in seeds[:4]
        )

        # Every batched aux CLC seed passes strict normalization and renders
        # LdMatrix8x8x16bOp S2R without fence_acq_rel_cta().
        for seed in clc_seeds:
            cfg = dict(seed.config)
            bound.config_spec.normalize(cfg, _fix_invalid=False)
            if cfg.get("tcgen05_aux_load_mode") == "epi_tma":
                assert repair.epi_tma_refusal(state, cfg) is None
        code = bound.to_code(
            next(
                s
                for s in clc_seeds
                if s.config.get("tcgen05_aux_load_mode") == "epi_tma"
            )
        )
        assert "LdMatrix8x8x16bOp" in code
        assert "fence_acq_rel_cta" not in code
        assert "cute.arch.fence_view_async_shared()" in code
        assert "cute.arch.sync_warp()" in code
        assert "tcgen05_aux_pipeline.consumer_release(" in code
        # No pre-S2R fence between consumer_wait and cute.copy(s2r).
        wait_pos = code.index("tcgen05_aux_pipeline.consumer_wait(")
        s2r_pos = code.index("tcgen05_aux_tile_0_tiled_copy_s2r,")
        assert "fence_view_async_shared" not in code[wait_pos:s2r_pos]

        # Mixed-dtype (bf16 aux -> fp32 output) keeps CopyUniversalOp so the
        # register fragment layout matches the fp32 r2s layout.
        a_m = torch.empty((8, 512, 64), dtype=torch.bfloat16)
        b_m = torch.empty((8, 512, 64), dtype=torch.bfloat16).transpose(1, 2)
        r_m = torch.empty((8, 512, 512), dtype=torch.bfloat16)
        bound_m = _bmm_res_f32_out._bind_isolated((a_m, b_m, r_m))
        cfg_m = dict(bound_m.config_spec.default_config().config) | {
            "block_sizes": [1, 256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "epi_tma",
            "tcgen05_aux_stages": 2,
        }
        bound_m.config_spec.normalize(cfg_m, _fix_invalid=False)
        code_m = bound_m.to_code(helion.Config(**cfg_m))
        assert "LdMatrix8x8x16bOp" not in code_m
        assert "CopyUniversalOp" in code_m
        assert "fence_acq_rel_cta" not in code_m


def test_batched_rowvec_smem_staging_and_clc_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        # Odd batch L=33 (132 > 74 pairs on GB300, multi-wave) tests both CLC
        # admission and that tcgen05_promoted_rowvec_epilogue reads the trailing
        # N extent (512), not host_val.shape[0] (33).
        q3 = torch.empty((33, 512, 128), dtype=torch.bfloat16)
        kt3 = torch.empty((33, 512, 128), dtype=torch.bfloat16).transpose(1, 2)
        alibi3 = torch.empty((33, 1, 512), dtype=torch.bfloat16)
        bound3 = _batched_rowvec_r3._bind_isolated((q3, kt3, alibi3))
        state3 = bound3.config_spec.tcgen05
        assert surface._plain_clc_persistence_search_enabled(state3)
        clc3 = [
            s
            for s in bound3.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc3
        assert clc3[0].config["tcgen05_aux_load_placement"] == "pre_acc_wait"
        assert clc3[0].config["tcgen05_c_stages"] == 4
        for seed in clc3:
            cfg = dict(seed.config)
            bound3.config_spec.normalize(cfg, _fix_invalid=False)
        code3 = bound3.to_code(clc3[0])
        assert "tcgen05_aux_rowvec_smem_0" in code3
        assert "alibi[cutlass.Int32(tile_offset_0), cutlass.Int32(0), None]" in code3
        assert (
            "tcgen05_store_epi_tile = (cute.make_layout(128), cute.make_layout(32))"
            in code3
        )

        # 32-bit rank-3 per-batch rowvec (L, 1, N) takes warp-private SMEM stage.
        alibi_f32 = torch.empty((33, 1, 512), dtype=torch.float32)
        bound_f32 = _batched_rowvec_r3._bind_isolated((q3, kt3, alibi_f32))
        clc_f32 = [
            s
            for s in bound_f32.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc_f32
        assert clc_f32[0].config["tcgen05_aux_load_placement"] == "pre_acc_wait"
        code_f32 = bound_f32.to_code(clc_f32[0])
        assert "tcgen05_aux_rowvec_smem_0" in code_f32
        assert "// cutlass.Int32(32)" in code_f32
        assert "alibi[cutlass.Int32(tile_offset_0), cutlass.Int32(0), None]" in code_f32

        # Unaligned leading batch stride stays listed in rowvec_aux_facts.rows
        # (so presence checks such as warp-groups refusals still see it), with
        # promoted=False and stageable=False so SMEM pricing and codegen agree
        # on the (128, 64) subtile and zero SMEM row stages.
        unaligned_bf16 = torch.empty((33, 1, 513), dtype=torch.bfloat16)[:, :, :512]
        bound_un_bf16 = _batched_rowvec_r3._bind_isolated((q3, kt3, unaligned_bf16))
        st_un_bf16 = bound_un_bf16.config_spec.tcgen05
        assert st_un_bf16.rowvec_aux_facts is not None
        assert len(st_un_bf16.rowvec_aux_facts.rows) == 1
        assert st_un_bf16.rowvec_aux_facts.rows[0].promoted is False
        assert st_un_bf16.rowvec_aux_facts.rows[0].stageable is False
        assert smem.epilogue_subtile(
            st_un_bf16, bm=256, bn=256, cluster_m=2, c_stages=2, stage_rows=True
        ) == (128, 64)
        cfg_un_bf16 = dict(bound_un_bf16.config_spec.default_config().config) | {
            "block_sizes": [1, 256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 4,
            "tcgen05_c_stages": 4,
            "tcgen05_aux_load_placement": "pre_acc_wait",
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_sched_stage_count": 4,
            "tcgen05_layout_strategy": "default",
            "tcgen05_layout_overrides_epi_tile_m": None,
            "tcgen05_layout_overrides_epi_tile_n": None,
            "tcgen05_layout_overrides_d_store_box_n": None,
            "indexing": ["tensor_descriptor"]
            * bound_un_bf16.config_spec.indexing.length,
        }
        if "tcgen05_flat_role_coordinates" in cfg_un_bf16:
            cfg_un_bf16["tcgen05_flat_role_coordinates"] = False
        bound_un_bf16.config_spec.normalize(cfg_un_bf16, _fix_invalid=False)
        code_un_bf16 = bound_un_bf16.to_code(helion.Config.from_dict(cfg_un_bf16))
        assert "tcgen05_aux_rowvec_smem_0" not in code_un_bf16
        assert (
            "tcgen05_store_epi_tile = (cute.make_layout(128), cute.make_layout(32))"
            not in code_un_bf16
        )

        unaligned_f32 = torch.empty((33, 1, 513), dtype=torch.float32)[:, :, :512]
        bound_un = _batched_rowvec_r3._bind_isolated((q3, kt3, unaligned_f32))
        assert bound_un.config_spec.tcgen05.rowvec_aux_facts is not None
        assert len(bound_un.config_spec.tcgen05.rowvec_aux_facts.rows) == 1
        assert bound_un.config_spec.tcgen05.rowvec_aux_facts.rows[0].stageable is False

        # Single unaligned fp32 rowvec keeps (128, 64) (not promoted, single aux).
        assert smem.epilogue_subtile(
            bound_un.config_spec.tcgen05,
            bm=256,
            bn=256,
            cluster_m=2,
            c_stages=2,
            stage_rows=True,
        ) == (128, 64)

        # Mixed-row two-output kernel (aligned bf16 + unaligned f32 row): both
        # rows remain listed and smem.epilogue_subtile mirrors cute_mma's
        # tcgen05_multi_aux_subtile (128, 32) narrowing for 2+ aux operands.
        bound_mix = _batched_rowvec_r3_two_out._bind_isolated(
            (q3, kt3, alibi3, unaligned_f32)
        )
        st_mix = bound_mix.config_spec.tcgen05
        assert st_mix.rowvec_aux_facts is not None
        assert len(st_mix.rowvec_aux_facts.rows) == 2
        assert st_mix.rowvec_aux_facts.rows[0].stageable is True
        assert st_mix.rowvec_aux_facts.rows[1].stageable is False
        assert smem.epilogue_subtile(
            st_mix, bm=256, bn=256, cluster_m=2, c_stages=2, stage_rows=True
        ) == (128, 32)

        # Non-power-of-two tile grid (768x768 = 3x3 pair tiles): swizzle seeds
        # round down to the largest legal power-of-two size (2, not 3).
        q768 = torch.empty((64, 768, 64), dtype=torch.bfloat16)
        kt768 = torch.empty((64, 768, 64), dtype=torch.bfloat16).transpose(1, 2)
        mask768 = torch.empty((768, 768), dtype=torch.bfloat16)
        bound768 = _scores_mask._bind_isolated((q768, kt768, mask768, 0.125))
        clc768 = [
            s
            for s in bound768.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc768
        swizzles768 = {s.config.get("tcgen05_l2_swizzle_size") for s in clc768}
        assert swizzles768 == {1, 2}
        for seed in clc768:
            cfg768 = dict(seed.config)
            bound768.config_spec.normalize(cfg768, _fix_invalid=False)


def test_batched_aux_clc_smem_budget_and_normalization_fuzz() -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((32, 2048, 128), dtype=torch.bfloat16)
        kt = torch.empty((32, 2048, 128), dtype=torch.bfloat16).transpose(1, 2)
        mask = torch.empty((2048, 2048), dtype=torch.bfloat16)
        bound = _scores_mask._bind_isolated((q, kt, mask, 0.088))
        spec = bound.config_spec
        state = spec.tcgen05
        clc_cfg = {
            "block_sizes": [1, 256, 256, 64],
            "pid_type": "persistent_interleaved",
            "indexing": ["tensor_descriptor"] * spec.indexing.length,
            "tcgen05_cta_group": "auto",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_sched_stage_count": 4,
            "tcgen05_aux_load_mode": "epi_tma",
            "tcgen05_aux_stages": 4,
            "tcgen05_c_stages": 4,
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
        }
        # epi_tma_ab_stage_limit prices the 4-stage CLC scheduler mailbox
        # beside the C and aux rings and clamps ab_stages from 6 down to 3.
        limit = smem.epi_tma_ab_stage_limit(state, clc_cfg)
        assert limit is not None and 1 <= limit <= 3

        # Randomized search-space repairs stay strict-valid and idempotent.
        rng = random.Random(19)
        base = dict(spec.default_config().config)
        for _ in range(80):
            cand = dict(base)
            cand["tcgen05_persistence_model"] = rng.choice(
                ["static_persistent", "clc_persistent"]
            )
            cand["tcgen05_strategy"] = rng.choice(
                ["role_local_monolithic", "role_local_with_scheduler"]
            )
            cand["tcgen05_warp_spec_scheduler_warps"] = rng.choice([0, 1])
            cand["tcgen05_warp_spec_c_input_warps"] = rng.choice([0, 1])
            cand["tcgen05_aux_load_mode"] = rng.choice(["simt", "epi_tma", "tma"])
            cand["tcgen05_aux_stages"] = rng.choice([2, 4])
            cand["tcgen05_c_stages"] = rng.choice([2, 4])
            cand["tcgen05_ab_stages"] = rng.choice([2, 3, 4, 5, 6])
            cand["tcgen05_cluster_n"] = rng.choice([1, 2])
            spec.normalize(cand, _fix_invalid=True)
            snap = dict(cand)
            spec.normalize(cand, _fix_invalid=False)
            assert cand == snap


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_rank3_res(a: torch.Tensor, b: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    _, _, n = b.size()
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc + res[tile_l, tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


def test_batched_clc_producer_tma_aux_stages_4_and_ldmatrix() -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((192, 1024, 64), dtype=torch.bfloat16)
        kt = torch.empty((192, 1024, 64), dtype=torch.bfloat16).transpose(1, 2)
        mask = torch.empty((1024, 1024), dtype=torch.bfloat16)
        bound = _scores_mask._bind_isolated((q, kt, mask, 0.125))
        seeds = bound.config_spec.compiler_seed_configs
        tma4_seeds = [
            s
            for s in seeds
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_aux_load_mode") == "tma"
            and s.config.get("tcgen05_aux_stages") == 4
            and s.config.get("tcgen05_warp_spec_c_input_warps") == 1
        ]
        assert tma4_seeds, "expected short-K batched CLC producer-warp tma s4 seed"
        for s in tma4_seeds:
            bound.config_spec.normalize(dict(s.config), _fix_invalid=False)
        code = bound.to_code(tma4_seeds[0])
        assert "LdMatrix8x8x16bOp" in code
        assert "tcgen05_aux_smem_0" in code

        # Exceeding SMEM with tma aux_stages=4 + ab_stages=6 must be refused.
        over = dict(tma4_seeds[0].config)
        over["tcgen05_ab_stages"] = 6
        over["tcgen05_c_stages"] = 4
        with pytest.raises(helion.exc.InvalidConfig):
            bound.config_spec.normalize(over, _fix_invalid=False)

        # Autotuner transfer_seed() (which normalizes with _fix_invalid=True)
        # must preserve tma, aux_stages=4, c_input_warps=1, and clc_persistent.
        gen = bound.config_spec.create_config_generation()
        transferred = gen.transfer_seed(tma4_seeds[0])
        assert transferred is not None
        _flat, transferred_cfg = transferred
        assert transferred_cfg.config.get("tcgen05_aux_load_mode") == "tma"
        assert transferred_cfg.config.get("tcgen05_aux_stages") == 4
        assert transferred_cfg.config.get("tcgen05_warp_spec_c_input_warps") == 1
        assert (
            transferred_cfg.config.get("tcgen05_persistence_model") == "clc_persistent"
        )

        # Direct C-store mode allocates no C ring: ab_stages=5 with tma
        # aux_stages=4 fits SMEM and must not be charged for a nonexistent C ring.
        direct_cfg = dict(tma4_seeds[0].config)
        direct_cfg["tcgen05_c_store_mode"] = "direct"
        direct_cfg["tcgen05_ab_stages"] = 5
        direct_cfg["tcgen05_c_stages"] = 2
        bound.config_spec.normalize(direct_cfg, _fix_invalid=False)

        # Short-K batched kernel whose only exact-shape aux operand is rank-3
        # has an empty producer ring (producer_ring_aux_itemsizes == ()) and
        # must NOT admit producer-warp ``tma`` on its surface or emit tma seeds.
        a3 = torch.empty((33, 512, 64), dtype=torch.bfloat16)
        b3 = torch.empty((33, 512, 64), dtype=torch.bfloat16).transpose(1, 2)
        r3 = torch.empty((33, 512, 512), dtype=torch.bfloat16)
        bound_r3 = _bmm_rank3_res._bind_isolated((a3, b3, r3))
        st_r3 = bound_r3.config_spec.tcgen05
        assert st_r3.rowvec_aux_facts is not None
        assert st_r3.rowvec_aux_facts.producer_ring_aux_itemsizes == ()
        assert not surface._batched_aux_tma_search_enabled(st_r3)
        mode_frags = surface.aux_load_mode_autotune_fragments(st_r3)
        mode_frag = mode_frags.get("tcgen05_aux_load_mode")
        assert mode_frag is None or "tma" not in mode_frag.choices
        assert not any(
            s.config.get("tcgen05_aux_load_mode") == "tma"
            for s in bound_r3.config_spec.compiler_seed_configs
        )
