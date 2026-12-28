"""CPU checks of the half-K twins of the one-wave tcgen05 seeds.

A seed whose AB ring holds fewer stages than its K loop has k-blocks gets a
twin at half the K step, at the deepest ring that fits there, where that is
at least twice the seed's stages (``seeds._one_wave_seed_configs``,
``seeds._one_wave_pair_half_k_twins``): the search samples the half-K tile at
the seed's own depth, which is slower, and leaves it. The seeds depend only
on the shape facts, the operand width and the GB300 SMEM model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from helion._compiler.cute.tcgen05_config import seeds
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bind_bf16_mm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.autotuner.config_generation import ConfigGeneration

if TYPE_CHECKING:
    import helion
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _pair_tiles(bound: BoundKernel) -> list[tuple[int, str, int, int]]:
    """(K step, CTA group, cluster N, AB stages) of the paired-pipeline seeds
    on the 256x256 tile."""
    with bound.env:
        found = seeds._paired_pipeline_seed_configs(bound.config_spec.tcgen05)
    return [
        (
            seed.config["block_sizes"][2],
            seed.config["tcgen05_cta_group"],
            seed.config["tcgen05_cluster_n"],
            seed.config["tcgen05_ab_stages"],
        )
        for seed in found
        if seed.config["block_sizes"][:2] == [256, 256]
    ]


@pytest.mark.parametrize(
    ("kernel", "shape", "twins"),
    [
        # 64 tiles on GB300's 76 SM pairs: one K loop per pair
        (plain_mm_into, (2048, 2048, 2048), 1),
        # (one twin per placement of the bias load)
        (bias_mm_into, (1024, 4096, 1024), 2),
        # 256 tiles: the persistent walk keeps the 64-deep ring
        (bias_mm_into, (4096, 4096, 512), 0),
        # six 64-deep k-blocks: the ring of six holds the whole K loop
        (plain_mm_into, (2048, 2048, 384), 0),
    ],
    ids=["plain_2048", "bias_one_wave", "bias_four_waves", "short_k"],
)
def test_the_256_row_pair_gets_a_half_k_twin_over_one_wave(
    kernel: helion.Kernel, shape: tuple[int, int, int], twins: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        tiles = _pair_tiles(bind_bf16_mm(kernel, shape))
    # the explicit pair's deepest 64-deep ring ...
    assert (64, "two", 1, 6) in tiles
    # ... and its twin: the same 192 KiB in twelve 32-deep stages, asked for
    # the way the search samples the pair (the explicit pair proves its
    # allocations for 64-, 128- and 256-deep stages only). The row-bias pair
    # that stages the bias ahead of the accumulator wait is proven to five
    # 64-deep stages (160 KiB); its twin is the same twelve.
    assert [tile for tile in tiles if tile[0] == 32] == [(32, "auto", 1, 12)] * twins
    if kernel is bias_mm_into and twins:
        assert (64, "two", 1, 5) in tiles
    # no twin of the 128-deep seed: its half is the 64-deep seed
    assert [tile for tile in tiles if tile[0] == 64 and tile[1] == "auto"] == []


@pytest.mark.parametrize(
    ("kernel", "shape", "placements"),
    [
        (plain_mm_into, (2048, 2048, 2048), {None}),
        # (the twin of the five-stage seed holds more bytes than its seed:
        # the config layer keeps its twelve stages beside the staged bias)
        (bias_mm_into, (1024, 4096, 1024), {"pre_acc_wait", "post_acc_wait"}),
    ],
    ids=["plain", "bias"],
)
def test_the_pair_twin_reaches_the_search_as_seeded(
    kernel: helion.Kernel, shape: tuple[int, int, int], placements: set[str | None]
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(kernel, shape)
        with bound.env:
            projected = [
                dict(config.config)
                for _, config in ConfigGeneration(
                    bound.config_spec
                ).seed_flat_config_pairs()
            ]
    twins = [
        config
        for config in projected
        if config["block_sizes"] == [256, 256, 32] and config["tcgen05_ab_stages"] == 12
    ]
    assert {config.get("tcgen05_aux_load_placement") for config in twins} == placements
    assert all(
        config["tcgen05_cluster_m"] == 2
        and config["tcgen05_cluster_n"] == 1
        and config["tcgen05_persistence_model"] == "static_persistent"
        for config in twins
    )


def test_a_ring_cap_that_cuts_the_twin_short_leaves_the_seed_alone() -> None:
    # bf16 1024^3: the one-CTA 128x64x64 seed's ring of eight holds half of
    # the sixteen k-blocks, and sixteen 32-deep stages are past the one-CTA
    # surface's cap of twelve: fewer bytes in flight, no twin.
    with gb300_target(), forbid_cuda_work():
        bound = bind_bf16_mm(plain_mm_into, (1024, 1024, 1024))
        with bound.env:
            one_wave = [
                dict(seed.config)
                for seed in seeds._one_wave_seed_configs(bound.config_spec.tcgen05)
            ]
    rings = {
        (*config["block_sizes"], config["tcgen05_ab_stages"]) for config in one_wave
    }
    assert (128, 64, 64, 8) in rings
    assert not [ring for ring in rings if ring[2] != 64]
