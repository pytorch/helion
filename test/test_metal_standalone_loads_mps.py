"""Masked loads that stand alone on the GPU: a row scale read under its
mask beside a row lane loop, at masked tail rows, equals torch."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import row_scaled_sums
from helion._testing.metal import run_with_msl

DEVICE = "mps"

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


@_requires_mps
class TestStandaloneLoadsMPS(unittest.TestCase):
    def test_row_scale_at_masked_rows(self) -> None:
        x = torch.randn(6, 100, device=DEVICE)
        s = torch.randn(6, device=DEVICE)
        config = helion.Config(block_sizes=[8, 32], num_threads=[4, 32], num_warps=4)
        out, _, msl = run_with_msl(row_scaled_sums, (x, s), config)
        self.assertIn("? s[", msl)
        torch.testing.assert_close(
            out.cpu(), (x.cpu() * s.cpu()[:, None]).sum(-1), rtol=1e-5, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
