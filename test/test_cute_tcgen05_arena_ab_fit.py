"""CPU checks of the AB ring a plain tcgen05 kernel takes beside its C ring.

Where no pipeline proof applies, the AB-only fit caps the ring: it keeps a
flat 28 KiB of a CTA's shared memory for everything else, whatever the
config's C ring. A plain kernel's two-deep ring of small subtiles needs
less, and ``smem.config_ab_stage_fit`` admits every further AB stage the modelled
arena still holds: the tenth stage of the 16-bit 256x64x64 pair (the bytes
of the tf32 256x64x32 pair, where it was measured). The fit depends only on
the shape facts, the operand width and the GB300 SMEM model.
"""

from __future__ import annotations

import pytest

import helion
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bind_bf16_mm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.autotuner.config_generation import ConfigGeneration

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_PAIR = {"bm": 256, "bn": 64, "bk": 64, "cluster_m": 2}


def _pair_config(ab_stages: int, c_stages: int, **changes: object) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 64, 64],
        pid_type="persistent_interleaved",
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=ab_stages,
        tcgen05_c_stages=c_stages,
        tcgen05_acc_stages=2,
        **changes,
    )


def test_a_shallow_c_ring_leaves_the_pair_a_tenth_ab_stage() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        state = bound.config_spec.tcgen05
        with bound.env:
            # 20 KiB a stage: ten are 1 KiB over the capacity less 28 KiB ...
            assert smem.max_ab_stages_that_fit(state, **_PAIR) == 9
            # ... and 221 484 B of 232 448 beside two (128, 32) C stages
            assert (
                smem.default_layout_smem_bytes(
                    state, **_PAIR, ab_stages=10, c_stages=2, stage_rows=False
                )
                == 221484
            )
            assert (
                smem.config_ab_stage_fit(state, {"tcgen05_c_stages": 2}, **_PAIR) == 10
            )
            # four C stages take the room back
            assert (
                smem.config_ab_stage_fit(state, {"tcgen05_c_stages": 4}, **_PAIR) == 9
            )
            # a tile whose AB-only fit is the arena's keeps it
            for c_stages in (2, 4):
                assert (
                    smem.config_ab_stage_fit(
                        state,
                        {"tcgen05_c_stages": c_stages},
                        bm=256,
                        bn=256,
                        bk=64,
                        cluster_m=2,
                    )
                    == 6
                )


@pytest.mark.parametrize(
    "changes",
    [
        {"tcgen05_c_store_mode": "direct"},
        {"tcgen05_split_k": 2},
        {"cute_split_k_workspace": True},
        {"tcgen05_tile_n": 224},
        {"tcgen05_layout_strategy": "explicit_epi_tile"},
        {"tcgen05_layout_overrides_epi_tile_n": 32},
        {"tcgen05_grouped_mode": "worklist_nm"},
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_a_config_the_arena_does_not_price_keeps_the_ab_only_fit(
    changes: dict[str, object],
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        with bound.env:
            assert (
                smem.config_ab_stage_fit(
                    bound.config_spec.tcgen05,
                    {"tcgen05_c_stages": 2, **changes},
                    **_PAIR,
                )
                == 9
            )


def test_a_kernel_with_an_auxiliary_operand_keeps_the_ab_only_fit() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(bias_mm_into, (1024, 1024, 1024))
        with bound.env:
            assert (
                smem.config_ab_stage_fit(
                    bound.config_spec.tcgen05, {"tcgen05_c_stages": 2}, **_PAIR
                )
                == 9
            )


def test_a_tile_that_renders_as_one_cta_keeps_the_ab_only_fit() -> None:
    # Codegen renders one CTA for a cluster on a tile under 128 rows, and for
    # one that M holds too few tiles for.  A stage of that CTA holds the
    # whole operand tile, twice the bytes the cluster's price assumes, so
    # the ring is not deepened past the AB-only fit.
    narrow = {"bm": 64, "bn": 256, "bk": 64, "cluster_m": 2}
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        state = bound.config_spec.tcgen05
        with bound.env:
            assert smem.max_ab_stages_that_fit(state, **narrow) == 9
            assert (
                smem.config_ab_stage_fit(state, {"tcgen05_c_stages": 2}, **narrow) == 9
            )
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_ab_stages"):
            bound.to_code(
                helion.Config(
                    block_sizes=[64, 256, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=10,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                )
            )
        # one 256-row tile over M
        bound = bind_bf16_mm(plain_mm_into, (256, 1024, 1024))
        with bound.env:
            assert (
                smem.config_ab_stage_fit(
                    bound.config_spec.tcgen05, {"tcgen05_c_stages": 2}, **_PAIR
                )
                == 9
            )


def test_a_cluster_off_the_pair_mma_keeps_the_ab_only_fit() -> None:
    # A 16-bit 128-row tile keeps its two-CTA cluster where M holds one, but
    # runs CtaGroup.ONE under ``tcgen05_cta_group="auto"``: each CTA holds
    # the whole operand tile, which the cluster's price halves, so the ring
    # is not deepened past the AB-only fit.
    tile = {"bm": 128, "bn": 32, "bk": 128, "cluster_m": 2}
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        state = bound.config_spec.tcgen05
        with bound.env:
            assert smem._renders_requested_cluster(state, bm=128, cluster_m=2)
            assert smem.max_ab_stages_that_fit(state, **tile) == 9
            assert smem.config_ab_stage_fit(state, {"tcgen05_c_stages": 2}, **tile) == 9


def test_the_tenth_stage_renders_and_the_eleventh_is_refused() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        source = bound.to_code(_pair_config(10, 2))
        assert (
            "make_smem_layout_a(tiled_mma, (256, 64, 64), cutlass.BFloat16, 10)"
            in source
        )
        assert "make_tma_umma_pipeline(num_stages=10," in source
        for ab_stages, c_stages in ((11, 2), (10, 4)):
            with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_ab_stages"):
                bound.to_code(_pair_config(ab_stages, c_stages))


@pytest.mark.parametrize(("c_stages", "ab_stages"), [(2, 10), (4, 9)])
def test_a_sampled_ring_is_clamped_to_what_its_c_ring_leaves(
    c_stages: int, ab_stages: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        spec = bound.config_spec
        with bound.env:
            sample = dict(_pair_config(12, c_stages).config)
            spec.normalize(sample, _fix_invalid=True)
    assert sample["block_sizes"] == [256, 64, 64]
    assert sample["tcgen05_cluster_m"] == 2
    assert sample["tcgen05_c_stages"] == c_stages
    assert sample["tcgen05_ab_stages"] == ab_stages


def test_the_one_wave_seed_takes_the_tenth_stage_and_reaches_the_search() -> None:
    # bf16 1024^3: 64 pairs of 256x64 fill GB300's SM pairs one tile each
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        with bound.env:
            one_wave = [
                dict(seed.config)
                for seed in seeds._one_wave_seed_configs(bound.config_spec.tcgen05)
            ]
            projected = [
                dict(config.config)
                for _, config in ConfigGeneration(
                    bound.config_spec
                ).seed_flat_config_pairs()
            ]
    rings = {
        (config["tcgen05_cluster_n"], config["tcgen05_ab_stages"])
        for config in one_wave
        if config["block_sizes"] == [256, 64, 64]
    }
    assert rings == {(1, 10), (2, 10)}
    # the one-CTA seed's AB-only fit is the arena's: unchanged
    assert {
        config["tcgen05_ab_stages"]
        for config in one_wave
        if config["block_sizes"] == [128, 64, 64]
    } == {8}
    assert {
        (config["tcgen05_cluster_n"], config["tcgen05_ab_stages"])
        for config in projected
        if config["block_sizes"] == [256, 64, 64]
        and config["tcgen05_cluster_m"] == 2
        and config["tcgen05_c_stages"] == 2
        and config["tcgen05_persistence_model"] == "static_persistent"
        and config["pid_type"] == "persistent_interleaved"
    } >= {(1, 10), (2, 10)}
