"""MPS checks of the Metal row-carry seed (``row_carry_heuristic``): the
configs it plants for LayerNorm's and RMSNorm's backward kernels, launched
on this Mac's GPU, against float64."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.metal.row_carry_heuristic import MetalRowCarryHeuristic
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]

_layer_norm_bwd = import_example("layer_norm").layer_norm_bwd
_rms_norm_bwd = import_example("rms_norm").rms_norm_bwd


def _metal(kernel: helion.Kernel, config: helion.Config | None = None) -> helion.Kernel:
    return helion.kernel(
        kernel.fn,
        config=config,
        backend="metal",
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


def _seed(kernel: helion.Kernel, args: tuple[object, ...]) -> helion.Config:
    bound = _metal(kernel).bind(args)
    assert MetalRowCarryHeuristic.name in bound.config_spec.autotuner_heuristics
    (seed,) = heuristic_seeds(MetalRowCarryHeuristic, bound)
    assert seed.config["block_sizes"][1] == 1
    return seed


def _poison_pool(*numels: int) -> None:
    """Leave freed NaN blocks of each size in the MPS allocator's pool, which
    the next launch's outputs (``empty_like``, ``new_empty``) then land on, so
    an element no store reached stays NaN."""
    held = [
        torch.full((numel,), float("nan"), device=DEVICE)
        for numel in numels
        for _ in range(2)
    ]
    torch.mps.synchronize()
    del held


def _check(
    actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]
) -> None:
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu().double(), e, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("m, n", [(256, 2560), (100, 96)])
def test_layer_norm_bwd_seed_matches_float64(m: int, n: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(m, n)
    w = torch.rand(n)
    dy = 0.1 * torch.randn(m, n)
    mean = x.double().mean(-1)
    rstd = torch.rsqrt(x.double().var(-1, unbiased=False) + 1e-5)
    xhat = (x.double() - mean[:, None]) * rstd[:, None]
    wdy = w.double() * dy.double()
    c1 = (xhat * wdy).mean(-1, keepdim=True)
    c2 = wdy.mean(-1, keepdim=True)
    expected = (
        (wdy - (xhat * c1 + c2)) * rstd[:, None],
        (dy.double() * xhat).sum(0),
        dy.double().sum(0),
    )
    args = (
        *(t.to(DEVICE) for t in (dy, x, mean.float(), rstd.float(), w)),
        True,
    )
    seed = _seed(_layer_norm_bwd, args)
    programs = -(-m // seed.config["block_sizes"][0])
    _poison_pool(m * n, programs * n)
    _check(_metal(_layer_norm_bwd, seed)(*args), expected)


# rms_norm_bwd's mean over a row padded past its width is refused
# (``padded_twin``), so its rows are powers of two.
@pytest.mark.parametrize("m, n", [(256, 2048), (100, 128)])
def test_rms_norm_bwd_seed_matches_float64(m: int, n: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(m, n)
    w = torch.rand(n)
    dy = 0.1 * torch.randn(m, n)
    r = torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-6)
    wdy = w.double() * dy.double()
    expected = (
        wdy * r - x.double() * r**3 * (wdy * x.double()).mean(-1, keepdim=True),
        (x.double() * dy.double() * r).sum(0),
    )
    args = tuple(t.to(DEVICE) for t in (dy, x, w, r.float()))
    seed = _seed(_rms_norm_bwd, args)
    programs = -(-m // seed.config["block_sizes"][0])
    _poison_pool(m * n, programs * n)
    _check(_metal(_rms_norm_bwd, seed)(*args), expected)
