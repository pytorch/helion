"""Keep scalar loads and coordinates when the native MMA path declines."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

matmul_split_k = import_example("matmul_split_k").matmul_split_k

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

CUDA_DEVICE = "cuda"


def _config() -> helion.Config:
    return helion.Config(
        block_sizes=[64, 64, 32],
        num_threads=[2, 64, 1],
        split_k=16,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([a.size(0), a.size(1), b.size(2)], dtype=a.dtype, device=a.device)
    for i, m, n in hl.tile(out.size()):
        acc = hl.zeros([i, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[i, m, k], b[i, k, n])
        out[i, m, n] = acc.to(out.dtype)
    return out


# Threads for [i, m, n, k] of a [1, 32, 8, 16] tile, 0 for one each. Those of the
# first two go through 8 and 4 elements of K.
_K_LANES = ([1, 8, 0, 2], [1, 8, 0, 4])
_NO_K_LANES = ([1, 8, 0, 0], [1, 0, 0, 0])


@pytest.mark.parametrize("num_threads", [*_K_LANES, *_NO_K_LANES])
def test_a_batched_mma_stays_out_of_the_lanes_of_k(num_threads: list[int]) -> None:
    with gb300_target():
        a, b = (
            torch.empty(size, dtype=torch.bfloat16)
            for size in ((6, 32, 256), (6, 256, 24))
        )
        bound = _bmm._bind_isolated((a, b))
        code = bound.to_code(
            helion.Config(block_sizes=[1, 32, 8, 16], num_threads=num_threads)
        )
    assert ("cute.gemm(" in code) == (num_threads in _NO_K_LANES)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_threads", [*_K_LANES, *_NO_K_LANES])
def test_a_batched_product_is_added_once(num_threads: list[int]) -> None:
    generator = torch.Generator(device=CUDA_DEVICE).manual_seed(0)
    a, b = (
        torch.randint(-2, 3, size, device=CUDA_DEVICE, generator=generator).bfloat16()
        for size in ((6, 32, 256), (6, 256, 24))
    )
    bound = _bmm._bind_isolated((a, b))
    config = helion.Config(block_sizes=[1, 32, 8, 16], num_threads=num_threads)
    expected = (a.float() @ b.float()).bfloat16()
    assert torch.equal(bound.compile_config(config)(a, b), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_split_reduction_keeps_scalar_operand_loads(dtype: torch.dtype) -> None:
    kernel = helion.kernel(
        matmul_split_k.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with mock_cuda_unavailable(), cpu_target():
        bound = kernel._bind_isolated(
            (
                torch.empty((64, 1024), dtype=dtype),
                torch.empty((1024, 128), dtype=dtype),
            )
        )
        code = bound.to_code(_config())
    # The ordinary native-MMA matcher rejects the extra reduction grid axis.
    # Its fallback still needs both inputs and every output coordinate.
    assert "x.iterator" in code
    assert "y.iterator" in code
    assert "indices_0 =" in code
    assert "indices_1 =" in code
    assert "atomic_add(" in code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_split_reduction_fallback_tails(dtype: torch.dtype, bias: bool) -> None:
    generator = torch.Generator(device=CUDA_DEVICE).manual_seed(4701)
    x = (
        torch.randn((97, 530), device=CUDA_DEVICE, dtype=dtype, generator=generator)
        * 0.05
    )
    y = (
        torch.randn((530, 71), device=CUDA_DEVICE, dtype=dtype, generator=generator)
        * 0.05
    )
    b = torch.randn((71,), device=CUDA_DEVICE, dtype=dtype, generator=generator) * 0.05
    kernel = helion.kernel(
        matmul_split_k.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        config=_config(),
    )
    args = (x, y, lambda acc, tiles: acc + b[tiles[1]]) if bias else (x, y)

    def check() -> None:
        expected = x.float() @ y.float()
        if bias:
            expected += b.float()
        torch.testing.assert_close(
            kernel(*args), expected.to(dtype), atol=2e-3, rtol=1e-2
        )

    check()
    for _ in range(2):
        x.copy_(
            torch.randn(x.shape, device=CUDA_DEVICE, dtype=dtype, generator=generator)
            * 0.05
        )
        y.copy_(
            torch.randn(y.shape, device=CUDA_DEVICE, dtype=dtype, generator=generator)
            * 0.05
        )
        check()
