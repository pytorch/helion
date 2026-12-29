"""Conversions between fp32 and int64 on the device equal eager."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_cast_kernels import FOLDED_RANKS_CONFIG
from helion._testing.cute_cast_kernels import casts
from helion._testing.cute_cast_kernels import casts_reference
from helion._testing.cute_cast_kernels import folded_ranks
from helion._testing.cute_cast_kernels import masked
from helion._testing.cute_cast_kernels import masked_reference
from helion._testing.cute_cast_kernels import nearest
from helion._testing.cute_cast_kernels import nearest_2d
from helion._testing.cute_cast_kernels import nearest_2d_reference
from helion._testing.cute_cast_kernels import nearest_reference
from helion._testing.cute_cast_kernels import rounded
from helion._testing.cute_cast_kernels import rounded_reference
from helion._testing.cute_cast_kernels import shifted
from helion._testing.cute_cast_kernels import shifted_reference
from helion._testing.cute_cast_kernels import uniforms
from helion._testing.cute_cast_kernels import uniforms_reference
from helion._testing.cute_cast_kernels import window_mean
from helion._testing.cute_cast_kernels import window_mean_reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def _run(kernel, *args):
    bound = kernel.bind(args)
    return bound.compile_config(bound.config_spec.default_config())(*args)


@pytest.mark.parametrize("size", [37, 100, 333])
def test_a_resize_reads_the_elements_eager_reads(size: int) -> None:
    x = torch.randn(5, 100, device=DEVICE)
    assert torch.equal(_run(nearest, x, size), nearest_reference(x, size))


def test_a_resize_of_both_dimensions() -> None:
    x = torch.randn(20, 30, device=DEVICE)
    assert torch.equal(_run(nearest_2d, x, 50), nearest_2d_reference(x, 50))


def test_an_index_that_is_compared_and_read_as_a_number() -> None:
    x = torch.randn(50, device=DEVICE)
    got, want = _run(window_mean, x, 173), window_mean_reference(x, 173)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)


def test_an_index_from_a_tile_that_starts_past_zero() -> None:
    x = torch.zeros(64, device=DEVICE)
    for got, want in zip(
        _run(shifted, x, 8.0e7), shifted_reference(x, 8.0e7), strict=True
    ):
        assert torch.equal(got, want)


def test_values_outside_int32_and_nans_convert_as_in_eager() -> None:
    x = torch.randn(64, device=DEVICE) * 1e12
    x[:6] = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 2.0**31, -(2.0**31), 0.9]
    )
    n = torch.randint(-(2**62), 2**62, (64,), device=DEVICE)
    n[:4] = torch.tensor([2**31, -(2**31), 999, 2**33 + 5])
    for got, want in zip(_run(casts, x, n), casts_reference(x, n), strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_low_bits_convert_as_in_eager() -> None:
    x = torch.randint(-(2**62), 2**62, (64,), device=DEVICE)
    x[:6] = torch.tensor([0, -1, 2**31, 2**31 - 1, 2**32 - 1, -(2**63)])
    for got, want in zip(_run(masked, x), masked_reference(x), strict=True):
        assert torch.equal(got, want)


def test_values_that_round_past_their_exact_bounds() -> None:
    x = torch.tensor([6, 7], device=DEVICE)
    for got, want in zip(_run(rounded, x), rounded_reference(x), strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("seed", [7, -1])
def test_random_words_become_the_numbers_of_eager(seed: int) -> None:
    out = torch.empty(4096, 4, device=DEVICE)
    assert torch.equal(_run(uniforms, out, seed), uniforms_reference(out, seed))


def test_a_rank_folds_its_sign() -> None:
    x = torch.randn((5, 64), dtype=torch.bfloat16, device=DEVICE)
    # Ten distinct values above the noise, the greatest in the first columns: the
    # ranks are the columns 0, 7, ... 49, two of them below the ninth.
    x[:, ::7] = 17 - torch.arange(10, dtype=x.dtype, device=DEVICE)
    config = helion.Config.from_dict(FOLDED_RANKS_CONFIG)
    got = folded_ranks.bind((x, 8)).compile_config(config)(x, 8)
    offset = torch.arange(8, device=DEVICE) * 7 - 9
    want = torch.where(offset < 0, -offset - 1, offset)
    assert torch.equal(got, want.expand_as(got))
