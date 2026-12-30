"""Numerics of register-MMA DAG pairs over tiles whose columns are not
contiguous (``MmaDagEmitterBase.pair_hi_address``), and of outputs whose layout
the host code picks."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_host_layouts import product_of_products
from helion._testing.cute_mma_dag_views import SUM_OF_VIEWS_CONFIG
from helion._testing.cute_mma_dag_views import sum_of_views_mm


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
def test_a_derived_operand_over_transposed_views_matches_torch() -> None:
    # B = x.t() + y.t(): with each pair's second element read from the next
    # K row instead of the next column, the product was off by up to 7.9.
    m, n, k = 64, 256, 96
    x = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE)
    y = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE)
    w = (torch.randn(n, k, device=DEVICE) / k**0.5).to(torch.bfloat16)
    out = torch.empty(m, n, dtype=torch.bfloat16, device=DEVICE)
    args = (x.t(), y.t(), w, out.t())
    bound = sum_of_views_mm.bind(args)
    with bound.env:
        config = bound.config_spec.normalized_config(
            helion.Config(**SUM_OF_VIEWS_CONFIG)
        )
    assert "_helion_mma_dag" in bound.to_code(config)
    bound.compile_config(config)(*args)
    expected = (x.float() + y.float()).to(torch.bfloat16).float() @ w.float().t()
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((8, 0))
@pytest.mark.parametrize("columns", [False, True])
def test_products_stored_in_a_layout_of_the_host_code(columns: bool) -> None:
    # Where the DAG is the default (B200, GB300), a layout by rows received the
    # elements of one by columns.
    g = torch.Generator(DEVICE).manual_seed(0)
    x, w0, w1 = (
        torch.randint(-1, 2, size, device=DEVICE, generator=g).bfloat16()
        for size in ((256, 64), (128, 64), (128, 64))
    )
    out = product_of_products(x, w0, w1, columns)
    assert out.stride() == ((1, 256) if columns else (128, 1))
    assert torch.equal(out, (x @ w0.t()) * (x @ w1.t()))
