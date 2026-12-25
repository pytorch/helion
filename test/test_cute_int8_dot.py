from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute import exact_int8_products
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
import helion.language as hl


@pytest.fixture(autouse=True)
def _products_stay_int8(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests are of the int8 and int32 lowerings, on every target."""
    monkeypatch.setattr(exact_int8_products, "_TARGETS", ())


def _int8_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(0)
    out = torch.empty([m, n], dtype=torch.int32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


def _int8_full_k_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, _ = a.size()
    n = b.size(0)
    out = torch.empty([m, n], dtype=torch.int32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = hl.dot(a[tile_m, :], b[tile_n, :].T)
    return out


def _int8_seeded_matmul(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(0)
    out = torch.empty([m, n], dtype=torch.int32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = c[tile_m, tile_n]
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


def _int64_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, _ = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.int64, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.mm(a[tile_m, :], b[:, tile_n])
    return out


def _operands(m: int, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random int8 operands whose first two outputs need int32 accumulation:
    out[0, 0] = k * 128 * 128 and out[1, 1] = k * 127 * 127, whose odd partial
    sums an fp32 accumulator rounds once they pass 2**24."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=generator)
    b = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=generator)
    a[0], b[0], a[1], b[1] = -128, -128, 127, 127
    return a.to(DEVICE), b.to(DEVICE)


def _overflow_operands(m: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Operands whose dots' partial sums pass the int32 range and come back:
    2**17 products of 2**14 reach 2**31, the next 2**17 products of -16256
    end at 2**24.  A wrapping sum ends there; a saturating one clamps at
    2**31 - 1 and ends one below."""
    k = 2**18
    a = torch.full((m, k), -128, dtype=torch.int8, device=DEVICE)
    b = torch.full((n, k), -128, dtype=torch.int8, device=DEVICE)
    b[:, k // 2 :] = 127
    return a, b


def _reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.double() @ b.double().T).to(torch.int32)


def _run(fn, args, block_sizes):
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    config = helion.Config(block_sizes=block_sizes)
    code = kernel.bind(args).to_code(config)
    return code, kernel.bind(args).compile_config(config)(*args)


@skipIfNotCUDA()
@pytest.mark.parametrize("shape", [(128, 64, 4096), (65, 19, 100)])
def test_int8_dot_warp_mma(shape: tuple[int, int, int]) -> None:
    if not get_cute_mma_support().warp_f16bf16:
        pytest.skip("warp MMA is unavailable")
    a, b = _operands(*shape)
    code, out = _run(_int8_matmul, (a, b), [64, 8, 32])
    assert "_cute_warp_mma_s8()" in code
    assert ".make_fragment_A(" in code
    torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0)


@skipIfNotCUDA()
def test_int8_dot_warp_mma_wraps_like_torch() -> None:
    """The warp atom's int32 sums wrap: partial sums past 2**31 that come
    back into range end exact, as torch's int32 matmul does."""
    if not get_cute_mma_support().warp_f16bf16:
        pytest.skip("warp MMA is unavailable")
    a, b = _overflow_operands(64, 8)
    code, out = _run(_int8_matmul, (a, b), [64, 8, 32])
    assert "_cute_warp_mma_s8()" in code
    expected = torch.full((64, 8), 2**24, dtype=torch.int32, device=DEVICE)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipIfNotCUDA()
def test_int8_dot_scalar_sums_in_int32() -> None:
    a, b = _operands(64, 32, 4096)
    code, out = _run(_int8_matmul, (a, b), [32, 32, 16])
    assert "_cute_warp_mma_s8" not in code
    torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0)


@skipIfNotCUDA()
def test_int8_full_k_dot_sums_in_int32() -> None:
    a, b = _operands(32, 32, 2048)
    _, out = _run(_int8_full_k_matmul, (a, b), [16, 16])
    torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0)


@skipIfNotCUDA()
def test_int8_dot_without_a_warp_atom_takes_the_scalar_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A forced universal atom (whose FMA takes float types only) declines an
    # int8 dot to the scalar path, which sums in int32.
    monkeypatch.setenv("HELION_CUTE_MMA_IMPL", "universal")
    a, b = _operands(64, 32, 4096)
    code, out = _run(_int8_matmul, (a, b), [64, 8, 32])
    assert "MmaUniversalOp" not in code
    assert "_cute_warp_mma_s8" not in code
    torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0)


@skipIfNotCUDA()
def test_int8_dot_with_a_seeded_accumulator_takes_the_scalar_path() -> None:
    # A seeded accumulator moves the warp tile to the universal atom, which
    # has no int8 form: the scalar path sums in int32.
    a, b = _operands(64, 32, 4096)
    c = torch.randint(-(2**20), 2**20, (64, 32), dtype=torch.int32, device=DEVICE)
    code, out = _run(_int8_seeded_matmul, (a, b, c), [64, 8, 32])
    assert "MmaUniversalOp" not in code
    torch.testing.assert_close(out, c + _reference(a, b), rtol=0, atol=0)


@skipIfNotCUDA()
def test_int64_matmul_sums_in_int64() -> None:
    # Integers wider than int32 keep their dtype (2**32 * 4 ones).
    a = torch.full((16, 4), 2**32, dtype=torch.int64, device=DEVICE)
    b = torch.ones((4, 8), dtype=torch.int64, device=DEVICE)
    _, out = _run(_int64_matmul, (a, b), [16, 8])
    torch.testing.assert_close(out, torch.full_like(out, 2**34), rtol=0, atol=0)
