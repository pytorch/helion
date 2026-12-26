"""int8 products summed on the BF16 tensor cores give the int32 result bit for bit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from helion._testing import DEVICE
from helion._testing.cute_int8_kernels import crumb_gemm
from helion._testing.cute_int8_kernels import crumb_reference
from helion._testing.cute_int8_kernels import int8_gemm
from helion._testing.cute_int8_kernels import int8_gemm_scaled
from helion._testing.cute_int8_kernels import int8_row_statistics

if TYPE_CHECKING:
    from collections.abc import Iterator

    import helion
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

M, N = 256, 192


def _int8(generator: torch.Generator, *shape: int, low: int = -128, high: int = 128):
    return torch.randint(
        low, high, shape, dtype=torch.int8, device=DEVICE, generator=generator
    )


def _operands(k: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Operands whose sums a rounded fp32 sum would get wrong."""
    generator = torch.Generator(DEVICE).manual_seed(0)
    yield _int8(generator, M, k), _int8(generator, k, N)
    # The greatest sum: 2**24 after 1,024 products, all of one sign.
    a = torch.full((M, k), -128, dtype=torch.int8, device=DEVICE)
    b = torch.full((k, N), -128, dtype=torch.int8, device=DEVICE)
    yield a, b
    # Products of -1, 0 and 1 on top of sums close to it, last and in between.
    a, b = a.clone(), b.clone()
    a[:, k - 40 :] = _int8(generator, M, 40, low=-1, high=2)
    b[k - 40 :] = _int8(generator, 40, N, low=-1, high=2)
    yield a, b
    order = torch.randperm(k, device=DEVICE, generator=generator)
    yield a[:, order], b[order]


def _configs(bound: BoundKernel) -> list[helion.Config]:
    """The default config and a seed of each tensor-core schedule."""
    found = {"default": bound.config_spec.default_config()}
    generation = bound.config_spec.create_config_generation()
    for _, config in generation.seed_flat_config_pairs():
        kind = (
            config.config.get("cute_collective_mma"),
            config.config.get("cute_collective_compute"),
            config.config.get("cute_collective_native_seeded"),
        )
        found.setdefault(str(kind), config)
    return list(found.values())


# 1,024 products fill what fp32 holds; 2,500 are cut into three ranges, the last
# of which no tile divides.
@pytest.mark.parametrize("k", [1024, 2500])
def test_int8_products_are_exact(k: int) -> None:
    operands = list(_operands(k))
    bound = int8_gemm.bind(operands[0])
    for config in _configs(bound):
        run = bound.compile_config(config, allow_print=False)
        for a, b in operands:
            want = (a.double() @ b.double()).to(torch.int32)
            assert torch.equal(run(a, b), want), config


def test_two_bit_weights_are_exact() -> None:
    generator = torch.Generator(DEVICE).manual_seed(1)
    q = 512
    a = _int8(generator, M, 4 * q)
    b = torch.randint(
        0, 256, (q, N), dtype=torch.uint8, device=DEVICE, generator=generator
    )
    a[0], b[:, 0] = -128, 255
    bound = crumb_gemm.bind((a, b))
    for config in _configs(bound):
        run = bound.compile_config(config, allow_print=False)
        assert torch.equal(run(a, b), crumb_reference(a, b)), config


def test_scaled_sums_round_like_the_int32_sums() -> None:
    generator = torch.Generator(DEVICE).manual_seed(2)
    a, b = _int8(generator, M, 1024), _int8(generator, 1024, N)
    scale = torch.rand(N, device=DEVICE, generator=generator) * 1e-3
    total = (a.double() @ b.double()).to(torch.int32)
    want = (total.float() * scale).round().clamp(-128, 127).to(torch.int8)
    bound = int8_gemm_scaled.bind((a, b, scale))
    for config in _configs(bound):
        run = bound.compile_config(config, allow_print=False)
        assert torch.equal(run(a, b, scale), want), config


@pytest.mark.parametrize("k", [1024, 2500])
def test_rows_reduced_over_the_lanes_count_every_range(k: int) -> None:
    generator = torch.Generator(DEVICE).manual_seed(3)
    a, b = _int8(generator, M, k), _int8(generator, k, 32)
    product = (a.double() @ b.double()).long()
    bound = int8_row_statistics.bind((a, b))
    run = bound.compile_config(bound.config_spec.default_config(), allow_print=False)
    total, largest, scaled = run(a, b)
    assert torch.equal(total, product.sum(-1))
    assert torch.equal(largest, product.amax(-1).to(torch.int32))
    torch.testing.assert_close(scaled, (product * 0.25).sum(-1).float())
