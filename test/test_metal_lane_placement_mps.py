"""Lane-loop placement around Metal device loops on the GPU: a prologue loop
beside a lane loop over each thread's output columns, at lane counts of 1,
2 and 4 columns per thread, equals torch (``rint`` of an exact power-of-two
scale's quotients; the sums to fp32 rounding)."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
from helion._testing.metal import scaled_rint_matvec
from helion._testing.metal import slice_sum_beside_loop_sum
from helion._testing.metal import split_scaled_sum

DEVICE = "mps"

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


def _reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    s = x.abs().amax() / 128.0
    return (w.double() @ torch.round(x / s).double() * s.double()).float()


@_requires_mps
class TestLanePlacementMPS(unittest.TestCase):
    def test_column_lanes(self) -> None:
        x = torch.randn(1000, device=DEVICE) * 3.0
        w = torch.randn(72, 1000, device=DEVICE)
        expected = _reference(x.cpu(), w.cpu())
        for threads in (16, 8, 4):
            with self.subTest(columns_per_thread=16 // threads):
                config = helion.Config(
                    block_sizes=[32, 16], num_threads=[32, threads], num_warps=threads
                )
                out, _, msl = run_with_msl(scaled_rint_matvec, (x, w), config)
                if threads < 16:
                    self.assertIn("__lane", msl)
                torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-4)

    def test_loop_carry_starts_in_each_pass(self) -> None:
        """The device loop and its accumulator's start that a ':' slice's
        lane loop holds: each pass sums from zero."""
        x = torch.randn(64, 128, device=DEVICE)
        z = torch.randn(64, 8, device=DEVICE)
        out, _, _ = run_with_msl(
            slice_sum_beside_loop_sum, (x, z), helion.Config(block_sizes=[8, 4])
        )
        expected = x.cpu().sum(-1) + z.cpu().sum(-1)
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-4)

    def test_scale_after_split_loop(self) -> None:
        part = torch.randn(4, 6, 100, device=DEVICE)
        sx = torch.randn(6, device=DEVICE)
        config = helion.Config(block_sizes=[16, 64], num_warps=4)
        out, _, _ = run_with_msl(split_scaled_sum, (part, sx), config)
        expected = part.cpu().sum(0) * sx.cpu()[:, None]
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
