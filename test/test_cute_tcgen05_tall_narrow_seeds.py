"""The persistent narrow one-CTA tiles the small-grid seeds give a tall GEMM
whose N one of their widths covers (``seeds._tall_narrow_n_tile``): the
transposed product of a decode projection, its weight's rows on M."""

from __future__ import annotations

from typing import cast

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _persistent(configs: list[helion.Config]) -> list[dict[str, object]]:
    return [
        dict(config.config)
        for config in configs
        if config.config.get("pid_type", "flat") != "flat"
    ]


def _cpu_spec(m: int, k: int, n: int):
    """``matmul``'s config spec over a weight [m, k] and tokens [n, k]
    (``b = x.t()``), bound for GB300 on CPU."""
    return matmul._bind_isolated(
        (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(n, k, dtype=torch.bfloat16).t(),
        )
    ).config_spec


def test_a_tall_narrow_gemm_gets_its_one_narrow_width() -> None:
    # bf16 28672x16x4096 (16 tokens through a 28672-row weight, computed
    # transposed): 224 standard 128x128 tiles fill the 148 SMs, so the
    # small-grid seeds used to stop here. Its 16-column tile now runs at 64
    # and 128 rows, at the deepest AB ring that fits, with the direct-store
    # twin; the search's repair keeps them persistent. (``cute_product_tile``
    # adds the 64-deep steps of K.)
    with gb300_target(), forbid_cuda_work():
        spec = _cpu_spec(28672, 4096, 16)
        seeds = _persistent(spec.compiler_seed_configs)
        for seed in seeds:
            spec.normalize(dict(seed))
        transferred = _persistent(
            [
                config
                for _flat, config in spec.create_config_generation().seed_flat_config_pairs()
            ]
        )
    tiles = {
        (
            tuple(seed["block_sizes"]),
            seed["tcgen05_ab_stages"],
            seed.get("tcgen05_c_store_mode"),
        )
        for seed in seeds
    }
    assert tiles == {
        ((64, 16, 128), 9, None),
        ((64, 16, 128), 9, "direct"),
        ((128, 16, 128), 5, None),
        ((128, 16, 128), 5, "direct"),
        ((64, 16, 64), 12, None),
        ((128, 16, 64), 11, None),
    }
    assert {
        (tuple(config["block_sizes"]), config["tcgen05_ab_stages"])
        for config in transferred
    } == {(tile, stages) for tile, stages, _mode in tiles}


def test_a_tall_short_k_ring_prefetches_the_next_tiles() -> None:
    # bf16 51200x64x256: two 128-deep K steps a tile, but the persistent
    # ring takes the next tiles' steps too, so it runs as deep as SMEM
    # holds rather than the K loop's two stages.
    with gb300_target(), forbid_cuda_work():
        seeds = _persistent(_cpu_spec(51200, 256, 64).compiler_seed_configs)
    # (the small-grid seeds' own signature: one CTA, no split)
    stages = {
        tuple(seed["block_sizes"]): seed["tcgen05_ab_stages"]
        for seed in seeds
        if seed["pid_type"] == "persistent_interleaved"
        and seed.get("tcgen05_cta_group") == "auto"
        and seed.get("tcgen05_cluster_m") == 1
        and seed.get("tcgen05_split_k") in (None, 1)
    }
    assert stages[(64, 64, 128)] == 6
    assert stages[(128, 64, 128)] == 4


def test_no_narrow_width_covers_a_wide_or_ragged_n() -> None:
    # No small-grid width (64 columns at most) covers 85 columns, nor 24 in
    # one whole tile: a tall GEMM gets no narrow tile of theirs. (The tiles of
    # ``cute_product_tile`` clip the 24 columns.)
    with gb300_target(), forbid_cuda_work():
        for n in (85, 24):
            state = _cpu_spec(51200, 256, n)._cute_tcgen05_config
            assert not [
                seed
                for seed in _persistent(tcgen05_seeds._small_grid_seed_configs(state))
                if cast("list[int]", seed["block_sizes"])[1] <= 64
            ]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_tall_narrow_tiles_match_torch() -> None:
    # 320 128-row tiles of 16 columns: a tall grid on GB300 (152 SMs) and
    # B200 (148), where every persistent CTA runs at least two 128-row
    # tiles, so the 128-row seeds keep their ring past the K loop
    # (``repair.one_tile_ab_stage_cap`` clamps a one-tile-per-CTA grid's)
    # and prefetch across tiles, as the 64-row ones do.
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    m, k, n = 320 * 128, 256, 16
    w = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    x = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16)
    bound = matmul.bind((w, x.t()))
    # (each height once: the direct-store twins differ only in the store)
    configs = [
        config
        for config in _persistent(
            [
                config
                for _flat, config in bound.config_spec.create_config_generation().seed_flat_config_pairs()
            ]
        )
        if config.get("tcgen05_c_store_mode") != "direct"
    ]
    assert {config["block_sizes"][0] for config in configs} == {64, 128}
    expected = (w.float() @ x.float().T).to(torch.bfloat16)
    for config in configs:
        out = bound.compile_config(helion.Config(**config))(w, x.t())
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
