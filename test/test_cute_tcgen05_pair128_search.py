"""CPU checks of the 128-row CTA pairs (edge and one-wave families) on the search surface.

``tcgen05_cta_group="two"`` on ``block_m=128`` is the two-CTA tile cuBLAS-class
kernels run on ragged GEMMs below the 256-row pair's reach. The seeds and the
sampled pairs must survive search normalization (the cta_group validator and
the cluster_m=2 fixer used to project both onto the 256x256 pair), checked
here on fake SM100 targets (148 SMs; GB300's 152 for the one-wave family).
"""

from __future__ import annotations

import copy

import pytest
import torch

import helion
from helion._compiler.cute.pipeline_smem import TCGEN05_PAIRED_MAX_AB_STAGES
from helion._compiler.cute.pipeline_smem import TCGEN05_SMEM_AWARE_MAX_AB_STAGES
from helion._compiler.cute.pipeline_smem import Tcgen05PipelineSmemFacts
from helion._compiler.cute.pipeline_smem import max_pipeline_ab_stages
from helion._compiler.cute.pipeline_smem import paired_pipeline_max_ab_stages
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bind_split_k_gemm as _bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import sample_search_configs as _samples
from helion._testing.cute_dense_tcgen05 import sm100_target as _sm100_target
from helion._testing.cute_dense_tcgen05 import split_k_gemm_fp8 as _gemm_fp8
from helion._testing.cute_dense_tcgen05 import user_bound_mm
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.mark.parametrize("shape", ((1000, 1000, 1000), (777, 999, 555)))
def test_ragged_edge_family_keeps_its_128_row_pairs(shape) -> None:
    with _sm100_target():
        bound = _bind(*shape)
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert repair.plain_pair128_admitted(tcgen05)
        gen = ConfigGeneration(spec)
        # The seeds themselves, ahead of the small-grid default's promoted
        # copy of one of them.
        pair_seeds = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
        ]
        assert [seed.config["block_sizes"][:3] for seed in pair_seeds] == [
            [128, 128, 64],
            [128, 128, 128],
        ]
        for seed in pair_seeds:
            # and they reach the autotuner's population
            assert seed in spec.compiler_seed_configs
            _flat, normalized = gen.strict_config_pair(seed)
            assert normalized.config["block_sizes"] == seed.config["block_sizes"]
            assert normalized.config["tcgen05_cta_group"] == "two"
            assert normalized.config["tcgen05_cluster_m"] == 2
        # A sampled explicit pair on a tile the pair cannot run (an odd N
        # and K tile, one CTA) is projected onto the 128x128 pair instead of
        # being handed to the 256x256 projection.
        sample = copy.deepcopy(pair_seeds[0].config)
        sample.update(
            {
                "block_sizes": [128, 32, 32],
                "tcgen05_cluster_m": 1,
                "tcgen05_ab_stages": 2,
            }
        )
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["tcgen05_cta_group"] == "two"
        assert normalized["tcgen05_cluster_m"] == 2
        assert normalized["block_sizes"][:2] == [128, 128]
        assert normalized["block_sizes"][2] in (64, 128)
        assert normalized["pid_type"] == "persistent_interleaved"
        assert any(
            config.get("tcgen05_cta_group") == "two"
            and config["block_sizes"][:2] == [128, 128]
            for config in _samples(gen, 400)
        )


def test_a_sampled_edge_pair_takes_the_proofs_ring_depth() -> None:
    # The edge family's projection clamps a sampled 128x128 pair's ring to
    # its allocation proof: 13 stages for bf16 1000^3 (the coarse per-stage
    # model stops at 12).
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1000, 1000, 1000))
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert tcgen05.cluster_m2_search_constraints.allow_edge_k_tail_family
        (seed,) = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.config["block_sizes"][:3] == [128, 128, 64]
        ][:1]
        gen = ConfigGeneration(spec)
        sample = {**copy.deepcopy(seed.config), "tcgen05_ab_stages": 16}
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 128, 64]
        assert normalized["tcgen05_ab_stages"] == 13


def test_a_grid_of_256_row_pairs_keeps_the_pair_family_as_is() -> None:
    # 4096^3 fills the machine with 256-row pairs: the ragged 128-row pair
    # family is not admitted (its full-tile paired family has its own seeds).
    with _sm100_target():
        bound = _bind(4096, 4096, 4096)
        tcgen05 = bound.config_spec._cute_tcgen05_config
        assert not repair.plain_pair128_admitted(tcgen05)
        assert seeds._plain_edge_pair128_seed_configs(tcgen05, helion.Config()) == []


@helion.kernel(backend="cute", static_shapes=True)
def _bias_gemm(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n]).to(out.dtype)
    return out


def test_a_half_machine_of_256_row_pairs_keeps_the_edge_family_on_them() -> None:
    # 5000^3 is ragged (the edge family runs), but its 400 pairs of 256x256
    # put a CTA on every SM: the 128-row pair brings nothing and is not
    # admitted.
    with _sm100_target():
        bound = _bind(5000, 5000, 5000)
        tcgen05 = bound.config_spec._cute_tcgen05_config
        assert 2 in tcgen05.cluster_m_search_choices
        assert not repair.plain_pair128_admitted(tcgen05)


def test_fp8_and_auxiliary_epilogues_keep_the_256_row_pair() -> None:
    # A K tail keeps the 128-row pair for plain 16-bit GEMMs. fp8 keeps
    # the 256x256 pair count in the planner's work gate too (16 pairs at
    # 1000^3, under a quarter wave: no two-CTA search at all), while an
    # auxiliary epilogue is detected after planning, so the bf16 bias GEMM
    # is admitted to the edge family on the 128x128 count and runs the
    # family's 256x256 pairs.
    with _sm100_target():
        a = torch.empty(1000, 1000, dtype=torch.float8_e4m3fn)
        b = torch.empty(1000, 1000, dtype=torch.float8_e4m3fn).T
        fp8 = _gemm_fp8.bind((a, b)).config_spec._cute_tcgen05_config
        assert not repair.plain_pair128_admitted(fp8)
        assert fp8.cluster_m_search_choices == (1,)
        a = torch.empty(1000, 1000, dtype=torch.bfloat16)
        b = torch.empty(1000, 1000, dtype=torch.bfloat16)
        bias = torch.empty(1000, dtype=torch.bfloat16)
        aux = _bias_gemm.bind((a, b, bias)).config_spec
        assert aux.tcgen05.aux_kernel_detected
        assert not repair.plain_pair128_admitted(aux._cute_tcgen05_config)
        assert 2 in aux._cute_tcgen05_config.cluster_m_search_choices


def test_broadcast_edge_keeps_the_deep_clc_pair() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(1000, 1000, 1000)
        bias = torch.empty(1000, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        gen = ConfigGeneration(bound.config_spec)
        clc = [
            cfg
            for _, cfg in gen.seed_flat_config_pairs()
            if cfg.get("tcgen05_persistence_model") == "clc_persistent"
            and cfg["block_sizes"] == [256, 256, 64]
            and cfg["tcgen05_ab_stages"] == 6
        ]
        assert clc
        seed = clc[0]
        assert seed["tcgen05_cluster_m"] == 2
        assert seed["tcgen05_cluster_n"] == 1
        assert seed["tcgen05_warp_spec_c_input_warps"] == 0
        assert gen.unflatten(gen.flatten(seed)) == seed
        code = bound.to_code(seed)
        assert "CtaGroup.TWO" in code
        assert "PipelineClcFetchAsync.create" in code
        assert "make_tma_umma_pipeline(num_stages=6" in code


@helion.kernel(backend="cute", static_shapes=True)
def _bounded_edge_bias_mm(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, limit: int, depth: int
) -> torch.Tensor:
    m, k = a.shape
    n = b.size(1)
    bm = hl.register_block_size(16, limit)
    bn = hl.register_block_size(16, limit)
    bk = hl.register_block_size(depth, depth)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for i, j in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k, block_size=bk):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        out[i, j] = (acc + bias[j]).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("limit", "depth"),
    [(32, 64), (64, 64), (128, 64), (128, 128), (256, 64), (256, 128)],
)
def test_broadcast_edge_respects_registered_tiles(limit: int, depth: int) -> None:
    # A registered ceiling, unlike a compiler search cap, must hold
    # even when a CTA pair would otherwise use 256 rows or 256 columns.
    with gb300_target(), forbid_cuda_work():
        a, b, _ = bf16_mm_args(1000, 1000, 1000)
        bias = torch.empty(1000, dtype=a.dtype)
        bound = _bounded_edge_bias_mm._bind_isolated((a, b, bias, limit, depth))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        tiles = [spec.default_config().block_sizes]
        tiles.extend(cfg.block_sizes for cfg in spec.compiler_seed_configs)
        tiles.extend(cfg.block_sizes for _, cfg in gen.seed_flat_config_pairs())
        tiles.extend(cfg["block_sizes"] for cfg in _samples(gen, 8))
        assert all(m <= limit and n <= limit and k == depth for m, n, k in tiles)
        if limit == 64:
            assert "cute.gemm(" in bound.to_code(spec.default_config())
        if limit == 256:
            assert [256, 256, depth] in tiles


def test_a_sampled_pair_on_a_wide_tile_is_reset_to_auto() -> None:
    # The ragged edge family's explicit pair is the 128-row tile; a sampled
    # "two" on a 256-row tile is reset to ``auto`` (the family's own
    # 256x256 encoding) and repaired by the fixer body, as before the
    # 128-row pair was admitted.
    with _sm100_target():
        bound = _bind(1000, 1000, 1000)
        gen = ConfigGeneration(bound.config_spec)
        sample = dict(gen.unflatten(gen.random_flat()).config)
        sample.update(
            {
                "block_sizes": [256, 256, 64],
                "tcgen05_cta_group": "two",
                "tcgen05_cluster_m": 2,
                "pid_type": "persistent_interleaved",
            }
        )
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["tcgen05_cta_group"] == "auto"
        assert normalized["tcgen05_cluster_m"] == 2
        assert normalized["block_sizes"][:2] == [256, 256]


def test_one_wave_family_runs_128_row_pairs_at_its_deepest_ring() -> None:
    # bf16 1000x1024x4096 (M ragged, N and K whole) is a one-wave shape: 16
    # pairs of 256x256 against GB300's 76 SM pairs. Its 256x64 tiles and the
    # 128x128 pair both put 128 CTAs on the machine, but each CTA of the
    # 256x64 tile streams 128 + 32 operand rows per K step against 64 + 64
    # for the pair (10.2 us against 8.3, cuBLAS 7.75). The pair is seeded at
    # the deepest ring its allocation proof admits (13 stages: the coarse
    # per-stage model stops at 12, measured 8.5 us), and a sampled pair keeps
    # its 128-row tile, a K tile it runs and that depth.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1000, 1024, 4096))
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        constraints = tcgen05.cluster_m2_search_constraints
        assert constraints is not None and constraints.one_wave_only
        assert not constraints.allow_edge_k_tail_family
        assert repair.plain_pair128_admitted(tcgen05)
        pair_seeds = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        ]
        # (each with a twin on two A/B-load warps: test_cute_tcgen05_ab_load_warps)
        assert [
            seed.config["block_sizes"][:3]
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 2
        ] == [[128, 128, 64]]
        assert [
            (seed.config["block_sizes"][:3], seed.config["tcgen05_ab_stages"])
            for seed in pair_seeds
        ] == [([128, 128, 64], 13), ([128, 128, 128], 6)]
        gen = ConfigGeneration(spec)
        seed = pair_seeds[0]
        assert seed in spec.compiler_seed_configs
        _flat, normalized = gen.strict_config_pair(seed)
        assert normalized.config["block_sizes"][:3] == [128, 128, 64]
        assert normalized.config["tcgen05_ab_stages"] == 13
        sample = copy.deepcopy(seed.config)
        sample.update({"block_sizes": [128, 32, 32], "tcgen05_ab_stages": 16})
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        # (a 32-deep K tile the pair does not run: its 64-deep ring)
        assert normalized["tcgen05_cta_group"] == "two"
        assert normalized["block_sizes"][:3] == [128, 128, 64]
        assert normalized["tcgen05_ab_stages"] == 13
        # The autotune-off default promotes the seed
        # (``_small_grid_pair_default``); it ran the flat base default's
        # non-persistent 128x16x16 tile before (83 us against 8.3).
        default = spec.default_config().config
        assert default["tcgen05_cta_group"] == "two"
        assert default["block_sizes"][:3] == [128, 128, 64]
        assert default["tcgen05_ab_stages"] == 13
        # An N that 128 does not divide keeps the one-wave family's 256-row
        # tiles (the pair would clip a partial last N tile, which only the
        # edge family's pairs run).
        uneven = plain_mm_into._bind_isolated(bf16_mm_args(1000, 960, 4096))
        assert not repair.plain_pair128_admitted(
            uneven.config_spec._cute_tcgen05_config
        )
        # A sampled pair on a deeper K tile keeps its ring's K depth at the
        # pair's 64-deep tile (normalization sized it for the sample's own
        # tile: 128x128x256 asking for 10 stages arrives with 3).
        sample.update({"block_sizes": [128, 128, 256], "tcgen05_ab_stages": 10})
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 128, 64]
        assert normalized["tcgen05_ab_stages"] == 12
        # A K block size the user bounds below the pair's K tiles
        # (hl.register_block_size(32, 32)) keeps the family off the pair.
        x, y, _out = bf16_mm_args(1000, 1024, 4096)
        bounded = user_bound_mm._bind_isolated((x, y, 32))
        assert not repair.plain_pair128_admitted(
            bounded.config_spec._cute_tcgen05_config
        )
        # A whole-tile M leaves the 128x128 pair to the paired-pipeline
        # search, which seeds it; the one-wave family does not take it.
        whole = plain_mm_into._bind_isolated(bf16_mm_args(1024, 1024, 4096))
        whole_tcgen05 = whole.config_spec._cute_tcgen05_config
        assert not repair.plain_pair128_admitted(whole_tcgen05)
        assert any(
            seed.get("tcgen05_cta_group") == "two"
            and seed.config["block_sizes"][:3] == [128, 128, 64]
            for seed in seeds.autotune_seed_configs(whole_tcgen05)
        )


@pytest.mark.parametrize(
    ("m", "n", "k", "width", "depths"),
    (
        (1000, 1024, 2048, 128, {64: 13}),
        (1024, 1000, 640, 128, {64: 10, 128: 5}),
        (512, 1000, 1280, 64, {64: 16, 128: 8}),
        (512, 1000, 320, 64, {64: 5}),
        (128, 1000, 640, 64, {64: 10, 128: 5}),
    ),
)
def test_broadcast_edge_pair_survives_repair(m, n, k, width, depths) -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(m, n, k)
        bias = torch.empty(n, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        pairs = [
            seed
            for _, seed in gen.seed_flat_config_pairs()
            if seed.get("tcgen05_cta_group") == "two"
        ]
        assert {
            seed["block_sizes"][2]: seed["tcgen05_ab_stages"] for seed in pairs
        } == depths
        default = spec.default_config()
        assert default["block_sizes"] == [128, width, 64]
        assert default["tcgen05_cluster_m"] == 2
        for seed in pairs:
            assert seed["block_sizes"][:2] == [128, width]
            assert seed["tcgen05_aux_load_placement"] == "post_acc_wait"
            repaired = gen.unflatten(gen.flatten(seed))
            assert repaired["block_sizes"] == seed["block_sizes"]
            assert repaired["tcgen05_cluster_m"] == 2
            assert repaired["tcgen05_cta_group"] == "two"
            assert repaired["pid_type"] != "flat"
            assert repaired["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
            gen.strict_config_pair(repaired)


def test_bias_counts_the_clipped_pair_for_persistent_search() -> None:
    # 36 pairs of 256x64 fall below a quarter of 152 SMs. Clipping the
    # store at row 529 admits 60 pairs of 128x64 with the same bias load.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(529, 768, 2048)
        bias = torch.empty(768, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        gen = ConfigGeneration(bound.config_spec)
        seed = next(
            seed
            for _, seed in gen.seed_flat_config_pairs()
            if seed["block_sizes"] == [128, 64, 64]
            and seed.get("tcgen05_cta_group") == "two"
        )
        assert gen.unflatten(gen.flatten(seed)) == seed
        gen.strict_config_pair(seed)
        assert "CtaGroup.TWO" in bound.to_code(seed)
        assert bound.config_spec.default_config()["tcgen05_cluster_m"] == 2

        # Fewer rows than a quarter wave of pairs (3 * 12) run them too: only
        # a pair clips the last 17 of 273 rows.
        a, b, out = bf16_mm_args(273, 768, 2048)
        small = bias_mm_into._bind_isolated((a, b, bias, out)).config_spec
        assert surface.broadcast_edge_pair128_width(small.tcgen05) == 64
        assert small.default_config()["tcgen05_cluster_m"] == 2


def test_broadcast_edge_keeps_one_cta_with_explicit_pdl() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def pdl_bias_mm(
        a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
    ) -> None:
        hl.pdl_wait()
        for i, j in hl.tile(out.shape):
            acc = hl.zeros((i, j), dtype=torch.float32)
            for k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[i, k], b[k, j])
            out[i, j] = (acc + bias[j].float()).to(out.dtype)

    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(1000, 1024, 2048)
        bias = torch.empty(1024, dtype=a.dtype)
        bound = pdl_bias_mm._bind_isolated((a, b, bias, out))
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled and spec.has_explicit_pdl
        bound.to_code(spec.default_config())
        for _, seed in ConfigGeneration(spec).seed_flat_config_pairs():
            assert seed.get("tcgen05_cluster_m", 1) == 1


def test_broadcast_edge_pair_compares_resident_k() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(128, 1000, 640)
        bias = torch.empty(1000, dtype=a.dtype)
        state = bias_mm_into._bind_isolated((a, b, bias, out)).config_spec.tcgen05
        pf = state.pipeline_smem_facts
        assert pf is not None
        # At 96 KiB, six 64-deep stages and three 128-deep stages cover
        # the same K. At 80 KiB, five narrow stages cover more than two
        # wide ones. A ring that cannot fit even one stage gets no seed.
        for kib, depths in ((96, {64: 6, 128: 3}), (80, {64: 5}), (16, {})):
            state.pipeline_smem_facts = pf._replace(capacity_bytes=kib * 1024)
            assert {
                cfg["block_sizes"][2]: cfg["tcgen05_ab_stages"]
                for cfg in seeds._one_wave_seed_configs(state)
                if cfg.get("tcgen05_cta_group") == "two"
            } == depths


def test_broadcast_edge_preserves_the_sampled_pair_tile() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(512, 1000, 1280)
        bias = torch.empty(1000, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        for sampled, expected in (
            ([256, 128, 128], [256, 128, 128]),
            ([128, 256, 64], [128, 256, 64]),
            ([64, 32, 32], [128, 64, 64]),
            ([256, 128, 256], [256, 128, 256]),
        ):
            config = dict(spec.default_config().config)
            config.update(block_sizes=sampled, tcgen05_ab_stages=2)
            repair.fix_search_config(spec.tcgen05, config)
            assert config["block_sizes"] == expected
            repaired = gen.unflatten(gen.flatten(helion.Config(**config)))
            assert repaired["block_sizes"] == expected
            assert repaired["tcgen05_cta_group"] == "two"
            gen.strict_config_pair(repaired)
            if sampled[2] == 256:
                assert "_BLOCK_SIZE_2 = 256" in bound.to_code(repaired)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_bias_mm(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    bm = hl.register_block_size(128, 256)
    bn = hl.register_block_size(128, 256)
    bk = hl.register_block_size(64, 128)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for rows, cols in hl.tile((m, n), block_size=(bm, bn)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=bk):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (bias[cols].to(torch.float32) + acc).to(out.dtype)
    return out


def test_broadcast_edge_pair_respects_registered_n_and_k() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, _ = bf16_mm_args(512, 1000, 1280)
        bound = _bounded_bias_mm._bind_isolated(
            (a, b, torch.empty(1000, dtype=a.dtype))
        )
        spec = bound.config_spec
        assert surface.broadcast_edge_pair128_width(spec.tcgen05) == 128
        assert surface.paired_pipeline_search_enabled(spec.tcgen05)
        gen = ConfigGeneration(spec)
        for bk in (64, 128, 256):
            config = dict(spec.default_config().config)
            config.update(
                block_sizes=[256, 128, bk],
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=2,
            )
            repair.fix_search_config(spec.tcgen05, config)
            assert config["block_sizes"] == [256, 128, min(bk, 128)]
            assert config["tcgen05_cta_group"] == "two"
            _, normalized = gen.strict_config_pair(helion.Config(**config))
            if bk == 64:
                assert "CtaGroup.TWO" in bound.to_code(normalized)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _registered_k_bias_mm(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, low: int
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(low, 256)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (bias[cols].to(torch.float32) + acc).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("k", "low", "width"), [(320, 64, 128), (320, 128, None), (1280, 128, 128)]
)
def test_broadcast_edge_pair_keeps_a_registered_k_minimum(
    k: int, low: int, width: int | None
) -> None:
    # At K=320 normalizing a 64-deep step up to 128 would break the
    # whole-K loop. At K=1280 that registered minimum is itself legal.
    with gb300_target(), forbid_cuda_work():
        a, b, _ = bf16_mm_args(1024, 1000, k)
        bias = torch.empty(1000, dtype=a.dtype)
        bound = _registered_k_bias_mm._bind_isolated((a, b, bias, low))
        spec = bound.config_spec
        assert surface.broadcast_edge_pair128_width(spec.tcgen05) == width
        gen = ConfigGeneration(spec)
        configs = [spec.default_config().config, *_samples(gen, 40)]
        for config in configs:
            k_tile = config["block_sizes"][0]
            if config.get("tcgen05_cta_group") == "two":
                assert k_tile >= low
        gen.strict_config_pair(spec.default_config())
        if width is not None and low == 128:
            seed = next(
                candidate
                for _, candidate in gen.seed_flat_config_pairs()
                if candidate.get("tcgen05_cta_group") == "two"
            )
            assert seed["block_sizes"][0] == low
            assert "CtaGroup.TWO" in bound.to_code(seed)


def test_broadcast_edge_pair_needs_one_wave_and_tma_operands() -> None:
    with gb300_target(), forbid_cuda_work():
        # Two waves, a K tail and a byte stride TMA cannot represent.
        for m, n, k in ((2000, 2048, 1024), (512, 1000, 1000), (512, 1004, 640)):
            a, b, out = bf16_mm_args(m, n, k)
            bias = torch.empty(n, dtype=a.dtype)
            bound = bias_mm_into._bind_isolated((a, b, bias, out))
            assert (
                surface.broadcast_edge_pair128_width(bound.config_spec.tcgen05) is None
            )
        a, b, residual = bf16_mm_args(512, 1000, 1280)
        matrix = rank_two_aux._bind_isolated((a, b, residual))
        assert matrix.config_spec.tcgen05.non_broadcast_aux_kernel_detected
        assert surface.broadcast_edge_pair128_width(matrix.config_spec.tcgen05) is None


def test_one_wave_family_runs_the_64_wide_pair_on_a_half_empty_grid() -> None:
    # bf16 1500x384x384 (M and N ragged for the 256-row pair, whole K): 36
    # tiles of 256x64 sit under the quarter-wave gate (38 on GB300's 152
    # SMs), so the work is also counted in 128x64 pair tiles (72). The
    # 128x128 pair would put 72 CTAs on the machine, the 128x64 pair 144:
    # the seed and the autotune-off default take the 64-wide pair (2.69 us
    # against the flat one-CTA winner's 3.12; cuBLAS runs 72 pairs of the
    # swapped 128x64 tile in 2.55).
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1500, 384, 384))
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        constraints = tcgen05.cluster_m2_search_constraints
        assert constraints is not None and constraints.one_wave_only
        assert repair.plain_pair128_widths(tcgen05) == (128, 64)
        pair_seeds = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        ]
        # (each with a twin on two A/B-load warps: test_cute_tcgen05_ab_load_warps)
        assert [
            seed.config["block_sizes"][:3]
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 2
        ] == [[128, 64, 64]]
        assert [
            (seed.config["block_sizes"][:3], seed.config["tcgen05_ab_stages"])
            for seed in pair_seeds
        ] == [([128, 64, 64], 6), ([128, 64, 128], 3)]
        default = spec.default_config().config
        assert default["tcgen05_cta_group"] == "two"
        assert default["block_sizes"][:3] == [128, 64, 64]
        # A sampled pair keeps a width the family runs, and an N tile it
        # does not run takes the widest one.
        gen = ConfigGeneration(spec)
        seed = pair_seeds[0]
        normalized = gen.unflatten(gen.flatten(seed)).config
        assert normalized["block_sizes"][:3] == [128, 64, 64]
        sample = {**copy.deepcopy(seed.config), "block_sizes": [128, 32, 64]}
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["tcgen05_cta_group"] == "two"
        assert normalized["block_sizes"][:3] == [128, 128, 64]
        # This whole-K family keeps one N tile per pair: a sampled 2x2 cluster
        # on its 64-wide pair runs on 2x1 clusters (the edge K-tail family's
        # 2x2 was measured, not this one's).
        sample = {**copy.deepcopy(seed.config), "tcgen05_cluster_n": 2}
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 64, 64]
        assert normalized["tcgen05_cluster_n"] == 1
        # The 64-wide pair only where its grid fits one wave: bf16
        # 1000x1024x4096 has 64 pairs of 128x128 and would have 128 of
        # 128x64.
        wide = plain_mm_into._bind_isolated(bf16_mm_args(1000, 1024, 4096))
        assert repair.plain_pair128_widths(wide.config_spec._cute_tcgen05_config) == (
            128,
        )


def test_a_one_tile_grid_keeps_its_ab_ring_within_the_k_loop() -> None:
    # bf16 1500x384x384 on 72 pairs of 128x64x128: every CTA runs one tile
    # of three k-blocks, so a sampled seven-stage ring (168 KB, one CTA per
    # SM, no dependent-launch overlap) is the three-stage kernel (72 KB)
    # with four stages never written.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1500, 384, 384))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        seed, _deep_k = [
            seed
            for seed in seeds.autotune_seed_configs(spec._cute_tcgen05_config)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        ]
        sample = {
            **copy.deepcopy(seed.config),
            "block_sizes": [128, 64, 128],
            "tcgen05_ab_stages": 7,
        }
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 64, 128]
        assert normalized["tcgen05_ab_stages"] == 3
        # An L2 swizzle that pads the scheduler's layout keeps the ring: at
        # swizzle 4 the six N tiles take eight slots (96 for 72 clusters),
        # so 12 clusters walk to a second tile. Swizzle 2 pads no slot.
        for swizzle, stages in ((4, 7), (2, 3)):
            sample["tcgen05_l2_swizzle_size"] = swizzle
            normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
            assert normalized["tcgen05_l2_swizzle_size"] == swizzle
            assert normalized["tcgen05_ab_stages"] == stages
        # A grid with more tiles than CTAs keeps the ring: bf16
        # 4096x4096x128 on 256x256x64 pairs (256 tiles over GB300's 76
        # pairs, two k-blocks each) keeps four stages; the producer runs
        # ahead into the next tile's K loop.
        many = plain_mm_into._bind_isolated(bf16_mm_args(4096, 4096, 128))
        many_gen = ConfigGeneration(many.config_spec)
        sample = {
            **copy.deepcopy(seed.config),
            "block_sizes": [256, 256, 64],
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
        }
        normalized = many_gen.unflatten(
            many_gen.flatten(helion.Config(**sample))
        ).config
        assert normalized["tcgen05_ab_stages"] == 4


def test_reserved_sms_keep_the_ring_of_a_grid_that_loops() -> None:
    # With 32 SMs reserved (``persistent_reserved_sms``) the persistent
    # launch keeps 60 of GB300's 76 SM pairs: bf16 1500x384x384's 72 pairs
    # of 128x64x128 then run a second tile on 12 of them, whose producer
    # runs ahead into it, so a sampled seven-stage ring is not clamped.
    kernel = helion.kernel(
        plain_mm_into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        persistent_reserved_sms=32,
    )
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(bf16_mm_args(1500, 384, 384))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        seed, _deep_k = [
            seed
            for seed in seeds.autotune_seed_configs(spec._cute_tcgen05_config)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        ]
        sample = {
            **copy.deepcopy(seed.config),
            "block_sizes": [128, 64, 128],
            "tcgen05_ab_stages": 7,
        }
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 64, 128]
        assert normalized["tcgen05_ab_stages"] == 7


def test_a_one_tile_epi_tma_default_keeps_the_256_row_pair() -> None:
    # bf16 2048x2048x192 + residual: 64 pairs of 256x256x64, one tile per
    # CTA, three k-blocks. The default stages the residual through the
    # epilogue-issued ring beside the AB ring the one-tile cap leaves (the
    # whole K loop, under the ring's usual four-stage floor) instead of
    # moving to 128 pairs of 256x128, two waves.
    with gb300_target(), forbid_cuda_work():
        lhs, rhs, residual = (
            torch.empty(shape, dtype=torch.bfloat16)
            for shape in ((2048, 192), (192, 2048), (2048, 2048))
        )
        bound = rank_two_aux._bind_isolated((lhs, rhs, residual))
        default = bound.config_spec.default_config().config
    assert default["block_sizes"][:3] == [256, 256, 64]
    assert default["tcgen05_aux_load_mode"] == "epi_tma"
    assert default["tcgen05_ab_stages"] == 3


def test_a_cta_pair_ring_fills_shared_memory_to_seventeen_stages() -> None:
    # The bf16 128x64 pair (64 A rows and 32 B rows of 64 K per CTA, 12 KB a
    # stage) fits 17 stages beside its two C stages in GB300's 232448 bytes
    # (227632) and not 18 (239936): the plain pair's cap with 16-bit operands
    # is that fill.  The one-CTA model keeps 16 where 18 would fit (64x32 at
    # bk 64).
    facts = Tcgen05PipelineSmemFacts(2, 2, 232448)
    pair = {"bm": 128, "bn": 64, "bk": 64, "c_stages": 2, "acc_stages": 2}
    assert TCGEN05_PAIRED_MAX_AB_STAGES == 17
    cap = paired_pipeline_max_ab_stages(facts)
    assert max_pipeline_ab_stages(facts, max_stages=cap, **pair) == 17
    assert pipeline_smem_bytes(facts, ab_stages=17, **pair) <= 232448
    assert pipeline_smem_bytes(facts, ab_stages=18, **pair) > 232448
    # (fp8 pairs, unmeasured at 17, keep 16; so does every caller that does
    # not ask for the pair's cap)
    assert paired_pipeline_max_ab_stages(facts._replace(input_dtype_bytes=1)) == 16
    assert max_pipeline_ab_stages(facts, **pair) == 16
    one_cta = {"bm": 64, "bn": 32, "bk": 64, "c_stages": 2, "acc_stages": 2}
    assert max_pipeline_ab_stages(facts, cluster_m=1, max_stages=18, **one_cta) == 18
    assert (
        max_pipeline_ab_stages(facts, cluster_m=1, **one_cta)
        == TCGEN05_SMEM_AWARE_MAX_AB_STAGES
        == 16
    )


def test_a_normalized_ring_off_the_searched_range_still_encodes() -> None:
    # bf16 1000x512x2880 searches tcgen05_ab_stages over 1..12 plus the
    # 64-wide pair seed's 17. That seed with a sampled N tile of 128
    # normalizes to the 128x128 pair at its deepest ring, 13 stages: off
    # the range and not a seed. The pattern search walks its neighbors and
    # the surrogate encodes it (a full-effort autotune of this GEMM died on
    # "13 is not a compiler-seed integer value").
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(1000, 512, 2880))
        spec = bound.config_spec
        gen = ConfigGeneration(spec)
        (ab_index,), _ = gen._key_to_flat_indices["tcgen05_ab_stages"]
        fragment = gen.flat_spec[ab_index]
        assert (fragment.low, fragment.high) == (1, 12)
        (seed,) = [
            seed
            for seed in seeds.autotune_seed_configs(spec._cute_tcgen05_config)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        ]
        assert seed.config["block_sizes"][:3] == [128, 64, 64]
        assert seed.config["tcgen05_ab_stages"] == TCGEN05_PAIRED_MAX_AB_STAGES
        sample = {**copy.deepcopy(seed.config), "block_sizes": [128, 128, 64]}
        flat, config = gen.canonicalize_flat(gen.flatten(helion.Config(**sample)))
        assert config.config["tcgen05_cta_group"] == "two"
        assert config.config["tcgen05_ab_stages"] == 13
        gen.encode_config(flat)
        assert fragment.encode(13) == [13.0]
        assert fragment.pattern_neighbors(13) == [12, 11]


def _transposed_rr_args(m: int, n: int, k: int):
    """helion.inductor's transposed product of a bf16 [m, k] @ [k, n] with b
    stored [K, N] (``lowering/mm.py``): out.T = b.T @ a.T, b.T an M-major A,
    a.T a K-major B, the output column-major."""
    a = torch.empty(m, k, dtype=torch.bfloat16)
    b = torch.empty(k, n, dtype=torch.bfloat16)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    return b.T, a.T, out.T


def test_edge_family_runs_the_64_wide_pair_over_a_k_tail_on_a_half_empty_grid() -> None:
    # bf16 128x4096x1000 with b stored [K, N] (K = 15 x 64 + 40): the edge
    # K-tail family's 128x128 pairs count 32 tiles, under the quarter-wave
    # gate (38 on GB300's 152 SMs), but its 64-wide pairs put 64 pairs (128
    # CTAs) in one wave: the family admits them and seeds the pair, its
    # two-A/B-load-warp twin and its 2x2 cluster (A multicast across two
    # pairs), which the search keeps (cuBLAS: nvjet 64x64 2-CTA tiles in 2x2
    # clusters). GB300, of cuBLAS: the start pick (a one-CTA [64, 128, 64]
    # tile, 64 CTAs) 0.783, the 64-wide pair 0.76 and in a 2x2 cluster 1.017.
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(
            bf16_mm_args(128, 4096, 1000, rhs_k_major=False)
        )
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        constraints = tcgen05.cluster_m2_search_constraints
        assert constraints is not None and constraints.allow_edge_k_tail_family
        # (the 64-wide pair alone: the 128x128 pairs' 32 tiles sit under the
        # gate)
        assert repair.plain_pair128_widths(tcgen05) == (64,)
        narrow = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.config["block_sizes"][1] == 64
        ]
        assert [
            (
                seed.config["block_sizes"][:3],
                seed.get("tcgen05_warp_spec_ab_load_warps", 1),
                seed.get("tcgen05_cluster_n", 1),
            )
            for seed in narrow
        ] == [
            ([128, 64, 64], 1, 1),
            ([128, 64, 64], 2, 1),
            ([128, 64, 64], 2, 2),
            ([128, 64, 128], 1, 1),
            ([128, 64, 128], 2, 1),
            ([128, 64, 128], 2, 2),
        ]
        gen = ConfigGeneration(spec)
        for seed in narrow:
            assert seed in spec.compiler_seed_configs
            _flat, normalized = gen.strict_config_pair(seed)
            assert (
                normalized.config["block_sizes"][:3] == seed.config["block_sizes"][:3]
            )
            assert normalized.config["tcgen05_cluster_n"] == seed.get(
                "tcgen05_cluster_n", 1
            )
        # A sampled 128-wide pair is projected onto the 64-wide pair, its 2x2
        # cluster kept.
        sample = {**copy.deepcopy(narrow[2].config), "block_sizes": [128, 128, 64]}
        normalized = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert normalized["block_sizes"][:3] == [128, 64, 64]
        assert normalized["tcgen05_cluster_n"] == 2
        # The gate admits the family for its 64-wide pairs alone: no 256-row
        # pair seeds (the 256x256 edge seed and its 2x2 twin), and no sample
        # leaves the one-CTA tiles but for the 64-wide pair.
        assert constraints.edge_pair128_only
        assert not any(
            seed.config["block_sizes"][0] == 256
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cluster_m") == 2
        )
        for config in _samples(gen, 200):
            if config.get("tcgen05_cluster_m", 1) == 2:
                assert config["block_sizes"][:2] == [128, 64]
        # A bias row over a K tail runs no 128-row pair, so the search
        # stays under the gate, on one-CTA tiles.
        a, b, out = bf16_mm_args(128, 4096, 1000, rhs_k_major=False)
        bias = torch.randn(4096, dtype=torch.bfloat16)
        biased = bias_mm_into._bind_isolated((a, b, bias, out))
        assert biased.config_spec._cute_tcgen05_config.cluster_m_search_choices == (1,)
    with gb300_target(), forbid_cuda_work():
        # The transposed 128x2304x1000 (36 pairs of 128x64: 72 CTAs, a quarter
        # of the SMs and more) takes the 64-wide pair too, and its 2x2 cluster
        # over the column-major output, which the search keeps: of cuBLAS,
        # the start pick 0.793, the 64-wide pair 1.00 and in a 2x2 cluster
        # 1.02 with their operand prefetch.
        transposed = plain_mm_into._bind_isolated(_transposed_rr_args(128, 2304, 1000))
        spec = transposed.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert repair.plain_pair128_widths(tcgen05) == (64,)
        clusters = [
            seed
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("tcgen05_cluster_n", 1) == 2
        ]
        assert [seed.config["block_sizes"][:3] for seed in clusters] == [
            [128, 64, 64],
            [128, 64, 128],
        ]
        gen = ConfigGeneration(spec)
        for seed in clusters:
            _flat, normalized = gen.strict_config_pair(seed)
            assert normalized.config["tcgen05_cluster_n"] == 2
        normalized = gen.unflatten(gen.flatten(clusters[0])).config
        assert normalized["tcgen05_cluster_n"] == 2
        # The 2x2 renders over the column-major out.T, each CTA prefetching
        # its pair's share of the operand footprint.
        code = transposed.to_code(clusters[0])
        assert "cute.make_layout((2, 2, 1))" in code
        assert "tcgen05_l2_pf_rank_n * cutlass.Int32(32)" in code
        # 16 pairs of 128x64 (128x1024x1000: 32 CTAs) stay off the pairs.
        small = plain_mm_into._bind_isolated(_transposed_rr_args(128, 1024, 1000))
        assert small.config_spec._cute_tcgen05_config.cluster_m_search_choices == (1,)
        # One N tile of the 64-wide pair (the transposed 64x4096x1000: 32 pairs
        # of 128x64, N' = 64) takes the pair alone, without the 256x256 edge
        # seed: 0.928 (the one-CTA pick) -> 1.14 of cuBLAS with the prefetch.
        one_tile = plain_mm_into._bind_isolated(_transposed_rr_args(64, 4096, 1000))
        tcgen05 = one_tile.config_spec._cute_tcgen05_config
        assert repair.plain_pair128_widths(tcgen05) == (64,)
        assert sorted(
            seed.config["block_sizes"][:3]
            for seed in seeds.autotune_seed_configs(tcgen05)
            if seed.get("tcgen05_cluster_m") == 2
        ) == [[128, 64, 64], [128, 64, 64], [128, 64, 128], [128, 64, 128]]
        # An N of one 64-wide tile joins the family only where a wave of those
        # pairs fits: bf16 16384x64x1000 would take 128 pairs (256 CTAs).
        tall = plain_mm_into._bind_isolated(
            bf16_mm_args(16384, 64, 1000, rhs_k_major=False)
        )
        assert tall.config_spec._cute_tcgen05_config.cluster_m_search_choices == (1,)
        # A grid whose 64-wide pairs would take more than one wave keeps the
        # family's 128-wide pair alone (1000^2 x 1000: 8 x 16 = 128 pairs).
        wide = plain_mm_into._bind_isolated(bf16_mm_args(1000, 1024, 1000))
        assert repair.plain_pair128_widths(wide.config_spec._cute_tcgen05_config) == (
            128,
        )


@helion.kernel(backend="cute", static_shapes=True)
def _transposed_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    out_t = out.t()
    bt = b.t()
    at = a.t()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, bt[tile_n, tile_k], at[tile_k, tile_m])
        out_t[tile_n, tile_m] = acc.to(out_t.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _device_if_mm(
    a: torch.Tensor, b: torch.Tensor, limit: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin < limit[0]:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fixed_k_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=64):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _bounded_k_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.size()
    n = b.size(1)
    block_k = hl.register_block_size(16, 64)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _two_member_mm_into(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    y0: torch.Tensor,
    y1: torch.Tensor,
) -> None:
    m, k = x.size()
    n = w0.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            x_tile = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, x_tile, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, x_tile, w1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(y0.dtype)
        y1[tile_m, tile_n] = acc1.to(y1.dtype)


def test_unbatched_pair128_m_edge_admitted_and_seeded() -> None:
    # Transposed decode projections (64x4096 @ 4096x8256 and 64x4096 @
    # 4096x8200 -> 8256x64 and 8200x64 col-major outputs) have M % 128 != 0
    # and N = 64 with 16-byte-aligned output strides: the 128-row CTA pairs
    # clip M through TMA and match cuBLASLt's 64x64 2-CTA kernel.
    with gb300_target(), forbid_cuda_work():
        for n in (8256, 8200):
            a = torch.empty((64, 4096), dtype=torch.bfloat16)
            w = torch.empty((n, 4096), dtype=torch.bfloat16)
            bound = _transposed_mm._bind_isolated((a, w.t()))
            state = bound.config_spec._cute_tcgen05_config
            assert state.unbatched_pair128_m_edge
            assert surface.paired_pipeline_search_enabled(state)
            gen = ConfigGeneration(bound.config_spec)
            pair_seeds = [
                seed
                for seed in seeds.autotune_seed_configs(state)
                if seed.config.get("tcgen05_cluster_m") == 2
            ]
            assert {
                (tuple(seed.config["block_sizes"]), seed.config["tcgen05_ab_stages"])
                for seed in pair_seeds
            } == {
                ((128, 64, 64), 2),
                ((128, 64, 64), 17),
                ((128, 64, 128), 2),
                ((128, 64, 128), 8),
            }
            for seed in pair_seeds:
                _flat, norm = gen.strict_config_pair(seed)
                assert norm.config["tcgen05_cluster_m"] == 2
                assert norm.config["block_sizes"] == seed.config["block_sizes"]
            # Render one representative seed per shape (the deepest 64-deep pair).
            rep = next(
                seed
                for seed in pair_seeds
                if seed.config["block_sizes"] == [128, 64, 64]
                and seed.config["tcgen05_ab_stages"] == 17
            )
            code = bound.to_code(rep)
            assert "CtaGroup.TWO, (128, 64)" in code
            assert "tcgen05_tma_store_atom" in code
            # Default promotes the 128x64x64 ab=17 two-CTA pair.
            default = bound.config_spec.default_config().config
            assert default["block_sizes"] == [128, 64, 64]
            assert default["tcgen05_cluster_m"] == 2
            assert default["tcgen05_ab_stages"] == 17
            if n == 8200:
                for _ in range(50):
                    cfg = gen.random_config()
                    if cfg.config.get("tcgen05_cta_group") == "two":
                        assert cfg.config["block_sizes"][:2] == [128, 64]
                        assert cfg.config["tcgen05_cluster_m"] == 2
        # Non-16B-aligned col-major output (8204 * 2 = 16408 % 16 != 0) keeps
        # unbatched_pair128_m_edge off, preserves flat pid_types and 128-deep K
        # tiles (K = 576 = 9 x 64), and stays valid across random samples.
        a = torch.empty((64, 576), dtype=torch.bfloat16)
        w = torch.empty((8204, 576), dtype=torch.bfloat16)
        bound = _transposed_mm._bind_isolated((a, w.t()))
        state = bound.config_spec._cute_tcgen05_config
        assert not state.unbatched_pair128_m_edge
        assert not surface.paired_pipeline_search_enabled(state)
        assert state.allowed_pid_types == ("flat",)
        k_frag = facts._matmul_block_fragments(state)
        assert k_frag is not None and k_frag[2].high == 128
        assert bound.config_spec.default_config().config["tcgen05_cluster_m"] == 1
        gen = ConfigGeneration(bound.config_spec)
        for _ in range(50):
            cfg = gen.random_config()
            assert cfg.config["tcgen05_cluster_m"] == 1
        # Misaligned base pointer (storage_offset == 0, data_ptr % 16 == 2)
        # fails the bound TensorMap proof and preserves flat pid_types + K=128.
        a_m, b_m, _ = bf16_mm_args(8200, 64, 576)
        mis_out = torch.from_dlpack(
            torch.empty(8200 * 64 + 1, dtype=torch.bfloat16)[1:]
        ).view(8200, 64)
        assert mis_out.storage_offset() == 0 and mis_out.data_ptr() % 16 == 2
        mis_state = plain_mm_into._bind_isolated(
            (a_m, b_m, mis_out)
        ).config_spec._cute_tcgen05_config
        assert not mis_state.unbatched_pair128_m_edge
        assert not surface.paired_pipeline_search_enabled(mis_state)
        assert mis_state.allowed_pid_types == ("flat",)
        mis_k_frag = facts._matmul_block_fragments(mis_state)
        assert mis_k_frag is not None and mis_k_frag[2].high == 128
        # Same misaligned base pointer with fixed K (block_size=64) binds cleanly,
        # and with registered K bound (16, 64) preserves the 64 upper bound.
        fixed_k_state = _fixed_k_mm_into._bind_isolated(
            (a_m, b_m, mis_out)
        ).config_spec._cute_tcgen05_config
        assert not fixed_k_state.unbatched_pair128_m_edge
        assert fixed_k_state.allowed_pid_types == ("flat",)
        bounded_k_state = _bounded_k_mm_into._bind_isolated(
            (a_m, b_m, mis_out)
        ).config_spec._cute_tcgen05_config
        assert not bounded_k_state.unbatched_pair128_m_edge
        assert bounded_k_state.allowed_pid_types == ("flat",)
        bounded_k_frag = facts._matmul_block_fragments(bounded_k_state)
        assert bounded_k_frag is not None and bounded_k_frag[2].high == 64
        # Members loops (member_count > 1) keep unbatched_pair128_m_edge off
        # even with aligned or misaligned second-member outputs.
        w1_m = torch.empty((64, 576), dtype=torch.bfloat16).t()
        y0_m = torch.empty((8200, 64), dtype=torch.bfloat16)
        mem_state = _two_member_mm_into._bind_isolated(
            (a_m, b_m, w1_m, y0_m, mis_out)
        ).config_spec._cute_tcgen05_config
        assert mem_state.member_count == 2
        assert not mem_state.unbatched_pair128_m_edge
        # Wide-N M-edge with 128 < M < 256 (max_tcgen05_n >= 128) stays off.
        wide_state = plain_mm_into._bind_isolated(
            bf16_mm_args(200, 4096, 4096)
        ).config_spec._cute_tcgen05_config
        assert not wide_state.unbatched_pair128_m_edge
        assert not surface.paired_pipeline_search_enabled(wide_state)
        # Contraction under a device `if` stays off and renders its flat default.
        a_if = torch.empty((8200, 512), dtype=torch.bfloat16)
        b_if = torch.empty((64, 512), dtype=torch.bfloat16).t()
        lim = torch.empty((1,), dtype=torch.int32)
        if_bound = _device_if_mm._bind_isolated((a_if, b_if, lim))
        if_state = if_bound.config_spec._cute_tcgen05_config
        assert not if_state.unbatched_pair128_m_edge
        assert if_state.allowed_pid_types == ("flat",)
        if_bound.to_code(if_bound.config_spec.default_config())
        # Auxiliary epilogue and K tail keep unbatched_pair128_m_edge off.
        a, b, out = bf16_mm_args(8256, 64, 4096)
        bias = torch.empty((64,), dtype=torch.bfloat16)
        bias_state = bias_mm_into._bind_isolated(
            (a, b, bias, out)
        ).config_spec._cute_tcgen05_config
        assert not bias_state.unbatched_pair128_m_edge
        k_tail_state = plain_mm_into._bind_isolated(
            bf16_mm_args(8256, 64, 4000)
        ).config_spec._cute_tcgen05_config
        assert not k_tail_state.unbatched_pair128_m_edge


@pytest.mark.parametrize("m", (39200, 25088))
def test_a_tall_narrow_edge_runs_one_128_row_pair_across_n(m: int) -> None:
    # bf16 m x 176 x 192 (a 64 + 48 + 64 prepacked projection): an output
    # edge whose N one 256-wide pair tile covers, over two or more waves of
    # 128-row pair tiles. 39200 rows are ragged in every one-CTA tile height
    # and K = 128 + 64 is whole only in 64-deep tiles: the double-edge pair
    # shape took whole 128-deep K tiles alone, and the search ran flat
    # one-CTA tiles only. 25088 rows (196 tiles) are an N edge alone.
    with _sm100_target():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(m, 176, 192))
        spec = bound.config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert "persistent_interleaved" in tcgen05.allowed_pid_types
        assert repair.plain_pair128_widths(tcgen05) == (256,)
        (seed,) = seeds._narrow_n_stream_pair128_seed_configs(tcgen05)
        # (it reaches the autotuner's population, with the PDL knob the
        # compiler seeds carry)
        assert any(
            {key: value for key, value in compiler.config.items() if key != "cute_pdl"}
            == seed.config
            for compiler in spec.compiler_seed_configs
        )
        gen = ConfigGeneration(spec)
        _flat, normalized = gen.strict_config_pair(seed)
        assert normalized.config["block_sizes"] == [128, 256, 64]
        assert normalized.config["tcgen05_cta_group"] == "two"
        assert normalized.config["tcgen05_cluster_m"] == 2
        assert "CtaGroup.TWO" in bound.to_code(normalized)
        # A sampled pair on a one-CTA tile keeps the 128-row pair across N.
        sample = {
            **copy.deepcopy(seed.config),
            "block_sizes": [128, 64, 64],
            "tcgen05_cluster_m": 1,
        }
        projected = gen.unflatten(gen.flatten(helion.Config(**sample))).config
        assert projected["block_sizes"] == [128, 256, 64]
        assert projected["tcgen05_cta_group"] == "two"


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        # under two waves of 128-row pair tiles (8 of them)
        (1000, 176, 192),
        # an N two pair tiles wide
        (39200, 512, 192),
        # a K tail on the double edge: the edge + K-tail family's shape,
        # whose N is under its 256-column floor (flat tiles, as before)
        (39200, 176, 200),
        # whole in the paired pipeline's tiles (M in 128, N and K in 64):
        # the paired search repairs its own samples
        (25216, 128, 192),
    ],
)
def test_the_narrow_pair_stays_off_other_shapes(m: int, n: int, k: int) -> None:
    with _sm100_target():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(m, n, k))
        tcgen05 = bound.config_spec._cute_tcgen05_config
        assert repair.narrow_n_stream_pair128_width(tcgen05) is None
        assert seeds._narrow_n_stream_pair128_seed_configs(tcgen05) == []
        if k % 64:
            assert tcgen05.allowed_pid_types == ("flat",)


def test_an_auxiliary_epilogue_keeps_the_narrow_pair_off() -> None:
    # This multi-wave family requires a plain epilogue. The broadcast
    # pairs below the one-wave limit do not apply here.
    with _sm100_target():
        a, b, out = bf16_mm_args(39200, 176, 192)
        bias = torch.empty(176, dtype=torch.bfloat16)
        spec = bias_mm_into._bind_isolated((a, b, bias, out)).config_spec
        tcgen05 = spec._cute_tcgen05_config
        assert spec.tcgen05.aux_kernel_detected
        assert tcgen05.output_edge_persistent_admitted
        assert tcgen05.cluster_m2_search_constraints is not None
        assert "persistent_interleaved" in tcgen05.allowed_pid_types
        assert repair.narrow_n_stream_pair128_width(tcgen05) is None


def test_double_edge_uses_searchable_one_cta_heights() -> None:
    with gb300_target(), forbid_cuda_work():
        # A small grid can still use 64 rows. A full grid starts at
        # 128, so it needs the pair to cover the last 64 rows.
        for m, has_pair in ((320, False), (3008, True), (16320, True)):
            args = bf16_mm_args(m, 1000, 2048, rhs_k_major=False)
            spec = plain_mm_into._bind_isolated(args).config_spec
            assert (
                any(cfg.block_sizes[0] == 256 for cfg in spec.compiler_seed_configs)
                == has_pair
            )


def test_double_edge_under_device_if_keeps_a_flat_default() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, _ = bf16_mm_args(3008, 1000, 2048)
        limit = torch.empty((1,), dtype=torch.int32)
        bound = _device_if_mm._bind_isolated((a, b, limit))
        spec = bound.config_spec
        assert spec._cute_tcgen05_config.allowed_pid_types == ("flat",)
        bound.to_code(spec.default_config())


def test_double_edge_without_a_pair_restores_flat_tiles() -> None:
    with gb300_target(), forbid_cuda_work():
        # The grid fills the device but the narrow N excludes the pair.
        args = bf16_mm_args(16320, 200, 2112)
        state = plain_mm_into._bind_isolated(args).config_spec._cute_tcgen05_config
        assert state.cluster_m2_search_constraints is None
        assert state.allowed_pid_types == ("flat",)
        fragments = facts._matmul_block_fragments(state)
        assert fragments is not None
        assert fragments[0].high == fragments[2].high == 128


def test_double_edges_whole_in_64_deep_k_default_to_the_pairs() -> None:
    # The double edges newly admitted to the persistent pairs (K whole in
    # 64-deep tiles, an extent under the edge + K-tail family's floor) take
    # the pairs' autotune-off defaults: the 256-row pair at the aligned
    # width 192 over 39200 rows, the small grid's 128x64 pair over 2000.
    # 176 columns keep the flat default (no aligned width covers them).
    # GB300, CUDA graphs, the flat 128x16x16 default before -> the pair:
    # 39200x192x192 29.28 -> 6.71 us, 20000x192x192 15.87 -> 4.08,
    # 2000x192x192 3.65 -> 2.26.
    expected = {
        (39200, 192): ([256, 256, 64], 192),
        (2000, 192): ([128, 64, 64], 0),
        (39200, 176): ([128, 16, 16], 0),
    }
    with _sm100_target():
        for (m, n), (block_sizes, tile_n) in expected.items():
            bound = plain_mm_into._bind_isolated(bf16_mm_args(m, n, 192))
            config = bound.config_spec.default_config().config
            assert config["block_sizes"] == block_sizes, (m, n)
            assert config.get("tcgen05_tile_n", 0) == tile_n, (m, n)


def test_padded_n_cluster_masks_the_store_after_l2_grouping() -> None:
    # 6 x 11 output tiles. Group 4 moves scheduler column 7 to logical
    # column 11 on some rows, so only the decoded N is a valid store test.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(1408, 2648, 1000)
        bias = torch.empty(2648, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        gen = ConfigGeneration(bound.config_spec)
        config = next(
            cfg
            for _, cfg in gen.seed_flat_config_pairs()
            if cfg.get("tcgen05_cluster_n") == 2
        )
        assert gen.unflatten(gen.flatten(config)) == config
        code = bound.to_code(config)
    assert " * 2, 12, 1), (2, 2, 1))" in code
    checks = [line for line in code.splitlines() if "_full_tile = " in line]
    assert len(checks) == 7  # Six initial AB stages and the next issue.
    assert all("tile_offset_1 < cutlass.Int32(3072)" in line for line in checks)
    assert "pred=tcgen05_aux_rowvec" in code
    lines = code.splitlines()
    copy = next(
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("cute.copy(tcgen05_tma_store_atom,")
    )
    guard = lines[copy - 1]
    assert guard.strip() == "if tile_offset_1 < cutlass.Int32(2648):"
    indent = guard[: guard.index("if ")]
    assert lines[copy].startswith(indent + "    cute.copy(")
    assert lines[copy + 1] == indent + "tcgen05_c_pipeline.producer_commit()"


# The last pair holds 11, 22 or 6 of its 128 rows, under one, two or three full
# ones. The number of rows picks the tile, and the tensors that the epilogue loads
# pick the stages of its pipelines, so each value of either axis runs once.
@pytest.mark.parametrize(
    ("m", "epilogue"), [(139, "plain"), (278, "bias"), (390, "residual")]
)
def test_rows_that_no_one_cta_tile_divides_run_pairs(m: int, epilogue: str) -> None:
    # 278 x 768 is 36 pairs of 128 x 64, under a quarter of 152 SMs, so its
    # search had flat tiles only and its default was [128, 16, 16]. The TMA
    # store of a pair clips the last 22 rows.
    a, b, out = bf16_mm_args(m, 768, 3072)
    args, kernel = (a, b, out), plain_mm_into
    if epilogue == "bias":
        args, kernel = (a, b, torch.empty(768, dtype=a.dtype), out), bias_mm_into
    elif epilogue == "residual":
        args, kernel = (a, b, torch.empty_like(out)), rank_two_aux
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        default = spec.default_config()
        assert default["block_sizes"] == [128, 64, 64]
        assert default["tcgen05_cta_group"] == "two"
        assert "tcgen05_tma_store_atom" in bound.to_code(default)
        searched = [c for _, c in ConfigGeneration(spec).seed_flat_config_pairs()]
        pairs = [
            c["block_sizes"] for c in searched if c.get("tcgen05_cta_group") == "two"
        ]
        assert [128, 64, 64] in pairs and [128, 64, 128] in pairs


def test_whole_rows_and_rows_of_one_pair_keep_their_tiles() -> None:
    with gb300_target(), forbid_cuda_work():
        # Tiles of 64 or 128 rows cover 256 and 192. One row of pairs would
        # hold 127, which the flat tiles run as fast.
        for m in (256, 192, 127):
            spec = plain_mm_into._bind_isolated(bf16_mm_args(m, 768, 768)).config_spec
            assert spec._cute_tcgen05_config.cluster_m2_search_constraints is None
        # The rows of a batch are ragged as well.
        for m, choices in ((256, (1,)), (300, (1, 2))):
            a = torch.empty((2, m, 128), dtype=torch.bfloat16)
            b = torch.empty((2, 128, 256), dtype=torch.bfloat16)
            out = torch.empty((2, m, 256), dtype=torch.bfloat16)
            spec = plain_bmm_into._bind_isolated((a, b, out)).config_spec
            assert spec.tcgen05.cluster_m_search_choices == choices


def test_a_ragged_m_without_128_row_pairs_defaults_to_256_rows() -> None:
    # 530 x 1024 has only [256, 64, 64] pairs among its seeds: 48 of them
    # against 40 of 128 x 128. The default was the flat [128, 16, 16] tile.
    with gb300_target(), forbid_cuda_work():
        for m, n, tile in ((530, 1024, 64), (1000, 2048, 128), (3001, 320, 64)):
            bound = plain_mm_into._bind_isolated(bf16_mm_args(m, n, 1536))
            default = bound.config_spec.default_config()
            assert default["block_sizes"] == [256, tile, 64]
            assert "CtaGroup.TWO" in bound.to_code(default)
        # Whole rows keep the default they had.
        spec = plain_mm_into._bind_isolated(bf16_mm_args(512, 2048, 1536)).config_spec
        assert spec.default_config()["block_sizes"] == [128, 128, 64]
