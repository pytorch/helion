"""A tall 16-bit GEMM with N between 64 and 128 columns and TMA-aligned
rows (and no device ``if``) runs one N tile on the 128-wide carrier, on the
CTA pairs (``search_plan``'s tall narrow-N carrier,
``facts.narrow_n_pair_gemm``): the pair's TMA store clips the tile at N, its
seeds take the aligned width that covers N and the 128x128 stream pair, and
its default takes the aligned pair where 80, 96 or 112 columns cover N (a
wider N such as 120 starts from the 256x128 pair of ``cute_product_tile``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_product_tile import (
    CuteProductTileHeuristic,
)
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bias_mm_into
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


def _cpu_spec(m: int, k: int, n: int):
    """``matmul``'s config spec over a weight [n, k] (``b = w.t()``), bound
    for GB300 on CPU."""
    return matmul._bind_isolated(
        (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(n, k, dtype=torch.bfloat16).t(),
        )
    ).config_spec


def _n_tile_ceiling(spec) -> int:
    return spec.block_sizes[1]._fragment(spec).high


def test_a_tall_narrow_gemm_runs_one_pair_tile_across_n() -> None:
    # bf16 51200x88x256 (a detection head's 80 + 4 + 4 columns): the N tile
    # reaches the 128-wide carrier, the pairs are searched, the seeds hold
    # the 96-wide aligned pair and the narrow-N stream's 128x128 pair, and
    # the default is the aligned pair.
    with gb300_target(), forbid_cuda_work():
        spec = _cpu_spec(51200, 256, 88)
        state = spec._cute_tcgen05_config
        assert _n_tile_ceiling(spec) == 128
        assert state.cluster_m2_search_constraints is not None
        seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
        for seed in seeds:
            spec.normalize(dict(seed))
        default = dict(spec.default_config().config)
    pairs = {
        (tuple(seed["block_sizes"]), seed.get("tcgen05_tile_n"))
        for seed in seeds
        if seed.get("tcgen05_cluster_m") == 2
    }
    assert ((256, 128, 64), 96) in pairs
    assert ((128, 128, 64), None) in pairs
    assert default["block_sizes"] == [256, 128, 64]
    assert default["tcgen05_tile_n"] == 96
    assert default["tcgen05_cluster_m"] == 2


def test_a_short_or_unaligned_narrow_gemm_keeps_off_the_pairs() -> None:
    # 2048 rows fill no wave of 128-row pair tiles: the power-of-two floor's
    # 64-wide tiles. 85 columns are 170-byte rows no TMA store addresses:
    # the carrier on one CTA (the staged bulk store's), no pair. (The starting
    # configs of ``cute_product_tile`` count waves of their own.)
    with (
        gb300_target(),
        forbid_cuda_work(),
        patch.object(CuteProductTileHeuristic, "get_seed_configs", return_value=[]),
    ):
        for m, n, ceiling in ((2048, 88, 64), (51200, 85, 128)):
            spec = _cpu_spec(m, 256, n)
            assert _n_tile_ceiling(spec) == ceiling
            assert spec._cute_tcgen05_config.cluster_m2_search_constraints is None
            assert all(
                seed.config.get("tcgen05_cluster_m", 1) == 1
                for seed in spec.compiler_seed_configs
            )


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul_if(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.zeros([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin < m // 2:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_the_aligned_pair_default_needs_a_width_and_no_device_if() -> None:
    # 120 columns: no aligned width under 128 covers them (80, 96, 112), so
    # the pair has 128 (``cute_product_tile``). A contraction under a device
    # ``if`` compiles on the flat tile alone and keeps the base default, a
    # flat one-CTA tile.
    with gb300_target(), forbid_cuda_work():
        wide = dict(_cpu_spec(51200, 256, 120).default_config().config)
        flat = dict(
            matmul_if._bind_isolated(
                (
                    torch.empty(51200, 256, dtype=torch.bfloat16),
                    torch.empty(88, 256, dtype=torch.bfloat16).t(),
                )
            )
            .config_spec.default_config()
            .config
        )
    assert wide["block_sizes"] == [256, 128, 64]
    assert wide["tcgen05_cluster_m"] == 2
    assert not wide.get("tcgen05_tile_n")
    assert flat.get("tcgen05_cluster_m", 1) == 1
    assert flat.get("pid_type", "flat") == "flat"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_narrow_pair_tiles_match_torch() -> None:
    # 152 128-row tiles of 88 columns: a tall grid on GB300 (152 SMs) and
    # B200 (148). The default (the 96-wide aligned pair) and every pair seed.
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    m, k, n = 152 * 128, 256, 88
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16)
    bound = matmul.bind((a, w.t()))
    spec = bound.config_spec
    configs = [spec.default_config()] + [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_m") == 2
    ]
    assert len(configs) > 1
    # Fresh inputs per config so a recycled allocator buffer from any
    # earlier call holds a different product, never a passing one.
    for config in configs:
        a_run = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        out = bound.compile_config(config)(a_run, w.t())
        expected = (a_run.float() @ w.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
    # A bias row on the pair's clipped N tile: the extended epilogue keeps
    # the flat base default, and its pair seeds store through TMA.
    bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty(m, n, device=DEVICE, dtype=torch.bfloat16)
    bias_bound = bias_mm_into.bind((a, w.t(), bias, out))
    bias_pairs = [
        seed
        for seed in bias_bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_m") == 2
    ]
    assert bias_pairs
    bias_expected = (a.float() @ w.float().T + bias.float()).to(torch.bfloat16)
    for config in [bias_bound.config_spec.default_config(), *bias_pairs]:
        out.fill_(float("nan"))
        bias_bound.compile_config(config)(a, w.t(), bias, out)
        torch.testing.assert_close(out, bias_expected, atol=2e-2, rtol=2e-2)
