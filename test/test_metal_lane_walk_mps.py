"""``metal_lane_walk`` on the GPU: a norm, residual add and second norm
whose rows walk in lanes, each thread holding its share across both
reductions, against torch rounding where the kernel does, at whole and
ragged lane counts and on full and partial threadgroups."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import lane_named_local
from helion._testing.metal import norm_add_norm
from helion._testing.metal import norm_add_norm_reference
from helion._testing.metal import run_with_msl

DEVICE = "mps"

# Metal kernels on macOS only: other backends' suites skip the module.
pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]
_requires_mps = unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires an Apple GPU",
)


@_requires_mps
class TestLaneWalkMPS(unittest.TestCase):
    def test_lane_copies_keep_apart_from_a_local_spelled_like_one(self) -> None:
        """lane_named_local's local keeps column 0 while the slice's lane
        copies run beside it."""
        x = torch.randn(16, 128, device=DEVICE)
        out, _, _ = run_with_msl(
            lane_named_local, (x,), helion.Config(block_sizes=[16])
        )
        expected = (x + x[:, :1]).sum(-1) + x[:, 0]
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-4)

    def test_norm_add_norm(self) -> None:
        """7 whole lanes on 1024 threads, 26 on 256, and 3 on 1024 with the
        last one all but one element masked; one row and several.  The walk
        sums each row in another order than torch, so a normed element may
        round one bfloat16 step apart; the residual takes that element's
        sign (x's times w1's), so the add never cancels and that step stays
        within bfloat16's tolerance of the sum and of the second norm."""
        gen = torch.Generator().manual_seed(0)
        for h, num_warps in ((6656, 32), (6656, 8), (2049, 32)):
            for rows in (1, 5):
                with self.subTest(h=h, num_warps=num_warps, rows=rows):
                    x = torch.randn(rows, h, generator=gen)
                    w1 = torch.randn(h, generator=gen)
                    res = (x * w1).sign() * torch.randn(rows, h, generator=gen).abs()
                    args = (
                        x.to(DEVICE, torch.bfloat16),
                        res.to(DEVICE, torch.bfloat16),
                        w1.to(DEVICE),
                        torch.randn(h, generator=gen).to(DEVICE),
                    )
                    config = helion.Config(
                        block_sizes=[1],
                        reduction_loops=[None],
                        num_warps=num_warps,
                        metal_lane_walk=True,
                    )
                    (h_out, n_out), _, msl = run_with_msl(
                        norm_add_norm, args, config, f"walk_{h}_{num_warps}"
                    )
                    self.assertNotIn("roffset", msl)
                    ref_h, ref_n = norm_add_norm_reference(*args)
                    torch.testing.assert_close(h_out, ref_h)
                    torch.testing.assert_close(n_out, ref_n)
