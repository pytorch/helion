"""MPS checks of the 8-row and 8-column matmul tiles the Metal search reaches
(``MetalBackend.min_dot_search_size``): each matmul lowering at them, on
this Mac's GPU, against float64."""

from __future__ import annotations

from typing import cast
import unittest

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import attention_q_before_loop
from helion._testing.metal import run_with_msl

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]

F16 = torch.float16


def _close(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-2, rtol=2e-2)


class TestMetalDotSearchFloorMps(unittest.TestCase):
    def test_matmul_8_row_tiles(self) -> None:
        """13 rows (a tail) and 40 columns in 8-row tiles: the scalar and
        fragment lowerings at 8 x 8, MPP at 8 x 16 (``matmul2d`` needs one
        of M and N a multiple of 16)."""
        x = torch.randn(13, 48, device=DEVICE, dtype=F16)
        y = torch.randn(48, 40, device=DEVICE, dtype=F16)
        ref = x.cpu().double() @ y.cpu().double()
        for config in (
            helion.Config(block_sizes=[8, 8, 16], metal_matmul="scalar"),
            helion.Config(block_sizes=[8, 8, 16], metal_matmul="fragment", num_warps=1),
            helion.Config(block_sizes=[8, 16, 16], metal_matmul="mpp", num_warps=1),
            helion.Config(block_sizes=[8, 64, 16], metal_matmul="mpp", num_warps=4),
        ):
            with self.subTest(config=config):
                out, _, msl = run_with_msl(addmm_k_loop, (x, y), config)
                _close(cast("torch.Tensor", out), ref)
                if config["metal_matmul"] == "mpp":
                    self.assertRegex(msl, r"matmul2d_descriptor\(8, ")

    def test_attention_8_row_tiles(self) -> None:
        """Attention over 13 query rows (a tail) in 8-row tiles on each
        lowering, against float64; MPP's ops take 8 rows."""
        q, k, v = (torch.randn(2, 13, 64, device=DEVICE, dtype=F16) for _ in range(3))
        qd, kd, vd = (t.cpu().double() for t in (q, k, v))
        ref = torch.softmax(qd @ kd.transpose(1, 2), -1) @ vd
        for config in (
            helion.Config(block_sizes=[8, 16], metal_matmul="scalar"),
            helion.Config(block_sizes=[8, 16], metal_matmul="fragment", num_warps=1),
            helion.Config(block_sizes=[8, 16], metal_matmul="mpp", num_warps=1),
            helion.Config(block_sizes=[8, 64], metal_matmul="mpp", num_warps=4),
        ):
            with self.subTest(config=config):
                out, _, msl = run_with_msl(attention_q_before_loop, (q, k, v), config)
                _close(cast("torch.Tensor", out), ref)
                if config["metal_matmul"] == "mpp":
                    self.assertRegex(msl, r"matmul2d_descriptor\(8, ")


if __name__ == "__main__":
    unittest.main()
