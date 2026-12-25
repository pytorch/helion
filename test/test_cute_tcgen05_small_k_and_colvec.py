"""CPU tests for 16-bit column-vector pipeline SMEM facts and small-K
(``K in {16, 32}`` and 16-byte-aligned ``32 < K < 64``) tcgen05 seeds /
single-K-tile two-CTA TMA tails."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_constants import Tcgen05RowvecAuxRow
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.cpu_only,
]


@helion.kernel(backend="cute", static_shapes=True)
def _mm_sc_sr(
    x: torch.Tensor, wt: torch.Tensor, sc: torch.Tensor, sr_col: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        out[tm, tn] = (acc * sc[tn] * sr_col[tm, tn]).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_sr_only(
    x: torch.Tensor, wt: torch.Tensor, sr_col: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        out[tm, tn] = (acc * sr_col[tm, tn]).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_small_k_bias(
    x: torch.Tensor, w: torch.Tensor, sc: torch.Tensor, sh: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = torch.relu(acc * sc[tn] + sh[tn]).to(x.dtype)
    return out


def test_16bit_colvec_aux_gets_pipeline_smem_facts_and_paired_seeds() -> None:
    """16-bit GEMMs with a broadcast column operand (``sr[tm, None]``) receive
    ``pipeline_smem_facts`` (0 SMEM for the column) and paired-pipeline seeds."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        x = torch.empty((4096, 4096), dtype=torch.bfloat16)
        wt = torch.empty((4096, 4096), dtype=torch.bfloat16)
        sc = torch.empty((4096,), dtype=torch.float32)
        sr_col = torch.empty((4096, 1), dtype=torch.float32).expand(4096, 4096)

        b = _mm_sc_sr._bind_isolated((x, wt, sc, sr_col))
        facts = b.config_spec._cute_tcgen05_config.pipeline_smem_facts
        assert facts is not None
        assert facts.has_auxiliary_loads
        assert facts.rows == (Tcgen05RowvecAuxRow(itemsize=4, promoted=False),)
        seeds = b.config_spec.autotune_seed_configs()
        assert len(seeds) >= 10
        assert any(
            s.config["block_sizes"] == [256, 256, 64]
            and s.config.get("tcgen05_cluster_n") == 2
            for s in seeds
        )
        src = b.to_code(seeds[0])
        assert "CtaGroup.TWO" in src

        b_sr = _mm_sr_only._bind_isolated((x, wt, sr_col))
        f_sr = b_sr.config_spec._cute_tcgen05_config.pipeline_smem_facts
        assert f_sr is not None and f_sr.has_auxiliary_loads and f_sr.rows == ()


def test_small_k_seeds_and_two_cta_single_k_tile_codegen() -> None:
    """16-bit GEMMs with ``K in {16, 32}`` or 16-byte-aligned ``32 < K < 64``
    get small-K seeds and compile cleanly; ``K=40 < bk=64`` takes the
    persistent 2-CTA single-K-tile TMA tail path."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        # 1. K=16 (power-of-two <= 32): flat + persistent 1x1 [128, 32, 16] seeds.
        x16 = torch.empty((1024, 16), dtype=torch.bfloat16)
        w16 = torch.empty((16, 96), dtype=torch.bfloat16)
        sc16 = torch.empty((96,), dtype=torch.float32)
        sh16 = torch.empty((96,), dtype=torch.float32)
        b16 = _mm_small_k_bias._bind_isolated((x16, w16, sc16, sh16))
        seeds16 = b16.config_spec.autotune_seed_configs()
        assert any(
            s.config["block_sizes"] == [128, 32, 16] and s.config["pid_type"] == "flat"
            for s in seeds16
        )
        assert any(
            s.config["block_sizes"] == [128, 32, 16]
            and s.config["pid_type"] == "persistent_interleaved"
            for s in seeds16
        )
        for seed in seeds16:
            b16.to_code(seed)

        # 2. K=40 N-edge (25088x240x40): 2-CTA [256, 64, 64] single-K-tile TMA
        #    tail survives full autotuner ConfigGeneration canonicalization AND
        #    compiles with no host guard; random cluster_m=2 samples project
        #    onto [256, 64, 64] 2x1 and ragged 1-CTA persistent samples flatten.
        x40 = torch.empty((25088, 40), dtype=torch.bfloat16)
        w40 = torch.empty((40, 240), dtype=torch.bfloat16)
        sc40 = torch.empty((240,), dtype=torch.float32)
        sh40 = torch.empty((240,), dtype=torch.float32)
        b40 = _mm_small_k_bias._bind_isolated((x40, w40, sc40, sh40))
        seeds40 = b40.config_spec.autotune_seed_configs()
        two_cta_seeds = [
            s
            for s in seeds40
            if s.config["block_sizes"] == [256, 64, 64]
            and s.config.get("tcgen05_cluster_m") == 2
        ]
        assert two_cta_seeds
        with b40.env:
            gen40 = ConfigGeneration(b40.config_spec)
            _, canon40 = gen40.canonicalize_flat(gen40.flatten(two_cta_seeds[0]))
        assert canon40.config["block_sizes"] == [256, 64, 64]
        assert canon40.config.get("tcgen05_cluster_m") == 2
        assert canon40.config.get("tcgen05_cluster_n", 1) == 1
        assert canon40.config["pid_type"] == "persistent_interleaved"
        assert canon40.config.get("tcgen05_ab_stages") == 6
        src_two = b40.to_code(canon40)
        assert "CtaGroup.TWO" in src_two
        assert "tma_store_atom" in src_two
        assert "_helion_tcgen05_persistent_total_tiles" not in src_two
        # 1-CTA persistent K-tail on ragged N=240 flattens instead of hitting guard.
        one_cta_n240 = helion.Config(
            **{
                **b40.config_spec.default_config().config,
                "block_sizes": [128, 64, 32],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
            }
        )
        with b40.env:
            _, canon_1cta = gen40.canonicalize_flat(gen40.flatten(one_cta_n240))
        assert canon_1cta.config["pid_type"] == "flat"
        # 1-CTA persistent on ragged M even when bk divides K (10000x128x48,
        # bk=16) also flattens instead of dropping TMA and hitting host guard.
        x48 = torch.empty((10000, 48), dtype=torch.bfloat16)
        w48 = torch.empty((48, 128), dtype=torch.bfloat16)
        sc48 = torch.empty((128,), dtype=torch.float32)
        sh48 = torch.empty((128,), dtype=torch.float32)
        b48 = _mm_small_k_bias._bind_isolated((x48, w48, sc48, sh48))
        one_cta_m_ragged = helion.Config(
            **{
                **b48.config_spec.default_config().config,
                "block_sizes": [128, 64, 16],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
            }
        )
        with b48.env:
            gen48 = ConfigGeneration(b48.config_spec)
            _, canon48 = gen48.canonicalize_flat(gen48.flatten(one_cta_m_ragged))
        assert canon48.config["pid_type"] == "flat"

        # 3. K=40 static output tiles (8192x128x40): 2-CTA single-K-tile works too.
        x40s = torch.empty((8192, 40), dtype=torch.bfloat16)
        w40s = torch.empty((40, 128), dtype=torch.bfloat16)
        sc40s = torch.empty((128,), dtype=torch.float32)
        sh40s = torch.empty((128,), dtype=torch.float32)
        b40s = _mm_small_k_bias._bind_isolated((x40s, w40s, sc40s, sh40s))
        s40s = [
            s
            for s in b40s.config_spec.autotune_seed_configs()
            if s.config["block_sizes"] == [256, 64, 64]
            and s.config.get("tcgen05_cluster_m") == 2
        ]
        assert s40s
        with b40s.env:
            gen40s = ConfigGeneration(b40s.config_spec)
            _, canon40s = gen40s.canonicalize_flat(gen40s.flatten(s40s[0]))
        assert canon40s.config["block_sizes"] == [256, 64, 64]
        assert canon40s.config.get("tcgen05_cluster_m") == 2
        src40s = b40s.to_code(canon40s)
        assert "CtaGroup.TWO" in src40s
        assert "_helion_tcgen05_persistent_total_tiles" not in src40s

        # 4. Negative guards: unaligned K=20, unsupported K=24 (neither in
        #    {16, 32} nor > 32), and 1-CTA persistent on K=40 < bk=64.
        for bad_k in (20, 24):
            xb = torch.empty((512, bad_k), dtype=torch.bfloat16)
            wb = torch.empty((bad_k, 128), dtype=torch.bfloat16)
            bb = _mm_small_k_bias._bind_isolated((xb, wb, sc40s, sh40s))
            assert (
                tcgen05_seeds._small_k_seed_configs(bb.config_spec._cute_tcgen05_config)
                == []
            )
        cfg_1cta_k40 = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="post_acc_wait",
        )
        src_1cta_k40 = b40s.to_code(cfg_1cta_k40)
        assert "_helion_tcgen05_persistent_total_tiles" in src_1cta_k40


@pytest.mark.parametrize(
    "n,k,k_major,block_k",
    [
        (13, 16, True, 32),
        (8, 24, True, 32),
        # TMA cannot load rows of 34 bytes, so this tile stays.
        (8, 17, True, 16),
        (16, 16, True, 16),
        (8, 16, False, 16),
    ],
)
def test_short_k_narrow_rhs_default(
    n: int, k: int, k_major: bool, block_k: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((128, k), dtype=torch.bfloat16)
        wt = (
            torch.empty((n, k), dtype=x.dtype).T
            if k_major
            else torch.empty((k, n), dtype=x.dtype)
        )
        bound = plain_mm._bind_isolated((x, wt))
        config = bound.config_spec.default_config()
        assert config.block_sizes[2] == block_k
        assert "tcgen05_acc_pipeline" in bound.to_code(config)
