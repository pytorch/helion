"""The persistent one-CTA tiles the small-grid and one-wave seeds take over an
N no tile width divides (``seeds._small_grid_seed_configs``,
``seeds._one_wave_seed_configs``): whole tiles and a partial last N tile, where
the search keeps such a tile persistent (``seeds._persistent_n_edge_tile``): a
128-row tile on the partial-output TMA store, or a small grid's 64-row tile on
the predicated SIMT store (``smem.one_cta_small_grid_n_edge_shape``)."""

from __future__ import annotations

import pytest
import torch

import helion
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


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def matmul_bias(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(out.dtype)
    return out


def _edge_tiles(configs: list[helion.Config], n: int) -> list[dict[str, object]]:
    """The persistent configs among ``configs`` whose N tile leaves a
    partial last tile."""
    return [
        dict(config.config)
        for config in configs
        if config.config.get("pid_type", "flat") != "flat"
        and n % config.config["block_sizes"][1]
    ]


def _cpu_spec(m: int, k: int, n: int):
    """``matmul``'s config spec over an nn.Linear weight [n, k]
    (``b = w.t()``), bound for GB300 on CPU."""
    return matmul._bind_isolated(
        (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(n, k, dtype=torch.bfloat16).t(),
        )
    ).config_spec


def test_a_wide_member_beside_a_router_gets_persistent_narrow_tiles() -> None:
    # bf16 64x4096 into 8192 + 8 columns (a projection beside an 8-expert
    # router's logits): no width divides N = 8200. The one-wave seed runs 129
    # tiles of 64x64 at the deepest ring; the small-grid seeds run 16 to 64
    # columns, each with a partial last tile. The search's repair keeps
    # them persistent, and the small-grid default takes the 64x64x128 tile.
    with gb300_target(), forbid_cuda_work():
        spec = _cpu_spec(64, 4096, 8200)
        seeds = _edge_tiles(spec.compiler_seed_configs, 8200)
        for seed in seeds:
            spec.normalize(dict(seed))
        transferred = _edge_tiles(
            [
                config
                for _flat, config in spec.create_config_generation().seed_flat_config_pairs()
            ],
            8200,
        )
        default = dict(spec.default_config().config)
    tiles = {(tuple(seed["block_sizes"]), seed["tcgen05_ab_stages"]) for seed in seeds}
    assert ((64, 64, 64), 12) in tiles
    assert {(64, 16, 128), (64, 32, 128), (64, 64, 128)} <= {
        tile for tile, _stages in tiles
    }
    # (an N-edge tile keeps the normal store)
    assert all(seed.get("tcgen05_c_store_mode") != "direct" for seed in seeds)
    assert {
        (tuple(config["block_sizes"]), config["tcgen05_ab_stages"])
        for config in transferred
    } == tiles
    assert default["block_sizes"] == [64, 64, 128]
    assert default["pid_type"] in ("persistent_blocked", "persistent_interleaved")
    assert default["tcgen05_ab_stages"] == 6


def test_a_k_tail_or_an_epilogue_operand_keeps_whole_tiles() -> None:
    # The N-edge body takes K whole: K = 1000 has no 16-multiple packet, so
    # 64x1000 into 8200 gets no N-edge tile. A bias row is an epilogue
    # operand, which these seeds leave on whole tiles: the 64-row tiles
    # divide N = 4096, and no width divides 4104.
    with gb300_target(), forbid_cuda_work():
        assert not _edge_tiles(_cpu_spec(64, 1000, 8200).compiler_seed_configs, 8200)

        def bias_seeds(n: int) -> list[helion.Config]:
            return matmul_bias._bind_isolated(
                (
                    torch.empty(64, 4096, dtype=torch.bfloat16),
                    torch.empty(n, 4096, dtype=torch.bfloat16).t(),
                    torch.empty(n, dtype=torch.bfloat16),
                )
            ).config_spec.compiler_seed_configs

        assert any(
            seed.config.get("pid_type", "flat") != "flat" for seed in bias_seeds(4096)
        )
        assert all(
            seed.config.get("pid_type", "flat") == "flat" for seed in bias_seeds(4104)
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("m", "k", "n"), [(64, 1024, 1000), (128, 512, 8200)])
def test_the_partial_last_n_tile_matches_torch(m: int, k: int, n: int) -> None:
    # Every N-edge tile the search times, as its repair leaves it: 64-row
    # tiles on the SIMT store and (at 128 rows) the partial-output TMA store.
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    w = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16)
    bound = matmul.bind((a, w.t()))
    configs = _edge_tiles(
        [
            config
            for _flat, config in bound.config_spec.create_config_generation().seed_flat_config_pairs()
        ],
        n,
    )
    assert configs
    expected = (a.float() @ w.float().T).to(torch.bfloat16)
    for config in configs:
        out = bound.compile_config(helion.Config(**config))(a, w.t())
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
