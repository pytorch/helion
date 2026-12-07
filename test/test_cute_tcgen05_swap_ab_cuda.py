"""GPU checks of the swapped orientation for plain GEMMs and members loops
(``cute_mma.tcgen05_swap_ab_preferred``): ``y = x @ w.T`` (and shared-A
members loops over one token matrix) computed as ``y^T = w @ x^T``, the
weights' rows on the MMA's M side, must equal the product for every token
count the bind-time switch takes, across tile edges."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
import helion.language as hl

pytestmark = pytest.mark.cuda


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "m,n",
    [
        (1, 512),  # one token: the plain orientation's zero-filled tile
        (8, 512),  # the fewest tokens the swapped view takes
        (16, 1000),  # the weights' last MMA M tile is partial
        (24, 512),  # the tokens' last tile is partial
        (32, 1000),
        (48, 512),  # the most tokens the swapped view takes
        (64, 512),  # a whole 64-row MMA tile: the plain orientation
    ],
)
def test_swapped_gemm_matches_the_product(m, n):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(m, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16, generator=g) / 512**0.5
    bound = mm.bind((x, w))
    assert bound.config_spec.tcgen05.swap_ab == (8 <= m <= 48)
    configs = [bound.config_spec.default_config()]
    seeds = bound.config_spec.autotune_seed_configs()
    if seeds:
        configs.append(seeds[0])
    for config in configs:
        y = bound.compile_config(config)(x, w)
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_swapped_gemm_whole_tiles_store_through_the_transposed_tensor_map():
    # Two 16-token tiles over whole 128-row weight tiles store through the
    # TMA store's transposed TensorMap, on one CTA and on the CTA pair.
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(32, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w = (
        torch.randn(1024, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
        / 512**0.5
    )
    bound = mm.bind((x, w))
    assert bound.config_spec.tcgen05.swap_ab
    for block_n, cluster_m in ((128, 1), (256, 2)):
        config = helion.Config(
            block_sizes=[16, block_n, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=cluster_m,
            tcgen05_ab_stages=4,
        )
        assert "'d_transposed': True" in bound.to_code(config)
        y = bound.compile_config(config)(x, w)
        torch.testing.assert_close(
            y.float(), x.float() @ w.float().t(), atol=2e-2, rtol=2e-2
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_kn(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    "m,n",
    [
        (8, 512),  # min swapped M: bn=8 keeps bk >= 32
        (16, 1000),  # weights edge: CTA pair clips the last M tile
        (24, 512),  # non-power-of-two M: stays plain
        (32, 512),  # max swapped members M (one 32-column tile)
        (48, 512),  # above members swap threshold: stays plain
    ],
)
def test_swapped_members_match_their_gemms(m, n):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(m, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w0 = (
        torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16, generator=g) / 512**0.5
    )
    w1 = (
        torch.randn(n, 512, device=DEVICE, dtype=torch.bfloat16, generator=g) / 512**0.5
    )
    bound = members2.bind((x, w0, w1))
    assert bound.config_spec.tcgen05.swap_ab == (m in {8, 16, 32})
    configs = [bound.config_spec.default_config()]
    seeds = bound.config_spec.autotune_seed_configs()
    if seeds:
        configs.append(seeds[0])
    for config in configs:
        y0, y1 = bound.compile_config(config)(x, w0, w1)
        torch.testing.assert_close(
            y0.float(), x.float() @ w0.float().t(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            y1.float(), x.float() @ w1.float().t(), atol=2e-2, rtol=2e-2
        )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_swapped_members_with_k_contiguous_weights_match_their_gemms():
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(16, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w0 = (
        torch.randn(512, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
        / 512**0.5
    )
    w1 = (
        torch.randn(512, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
        / 512**0.5
    )
    bound = members2_kn.bind((x, w0.t(), w1.t()))
    assert bound.config_spec.tcgen05.swap_ab
    seed = bound.config_spec.autotune_seed_configs()[0]
    y0, y1 = bound.compile_config(seed)(x, w0.t(), w1.t())
    torch.testing.assert_close(
        y0.float(), x.float() @ w0.float().t(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        y1.float(), x.float() @ w1.float().t(), atol=2e-2, rtol=2e-2
    )
