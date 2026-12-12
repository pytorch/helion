"""int4_gemm's 1-row scalar contraction on MPS, whose float widenings of
the codes' bfloat conversions read the codes' floats
(``metal/exact_int_bf16.py``), against float64."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import bf16_conversions_unread
from helion._testing.metal import run_with_msl

DEVICE = "mps"

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs an MPS device"
    ),
]


def test_int4_gemm_one_row() -> None:
    kernel = helion.kernel(
        import_example("int4_gemm").matmul_bf16_int4.fn,
        backend="metal",
        static_shapes=True,
    )
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(1, 512, generator=generator).to(torch.bfloat16)
    b = torch.randint(-128, 128, (256, 96), generator=generator, dtype=torch.int8)
    # The codes in [-8, 7], low nibble first along K.
    lo = ((b.to(torch.int32) & 15) ^ 8) - 8
    hi = b.to(torch.int32) >> 4
    weight = torch.stack([lo, hi], dim=1).reshape(512, 96).double()
    ref = a.double() @ weight
    for config, lane in (
        (
            helion.Config(block_sizes=[8, 16, 16], metal_matmul="scalar", num_warps=8),
            "",
        ),
        (
            helion.Config(
                block_sizes=[8, 16, 64],
                metal_matmul="scalar",
                num_threads=[8, 1, 16],
                num_warps=4,
            ),
            "__lane0",
        ),
    ):
        out, _, msl = run_with_msl(kernel, (a.to(DEVICE), b.to(DEVICE)), config)
        # The products read the code's float, not its bfloat conversion's.
        assert f"* static_cast<float>(b_lo{lane}))" in msl
        assert bf16_conversions_unread(msl, f"b_lo{lane}")
        assert isinstance(out, torch.Tensor)
        torch.testing.assert_close(
            out.cpu().double(), ref, atol=1e-2 * ref.abs().max().item(), rtol=1e-2
        )
