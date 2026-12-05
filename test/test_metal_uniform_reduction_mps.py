"""The uniform-operand collective (``group_uniform_*``) on an Apple GPU: a
reduction over two thread axes against a float64 reference, at each way the
collective folds its runs."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import run_with_msl
from helion._testing.metal_uniform import sums_in_loop
from helion._testing.metal_uniform import two_axis
from helion._testing.metal_uniform import two_axis_reference

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin", reason="Metal tests require macOS"),
    skipUnlessBackends(["metal"]),
]

#: (lanes L, groups G, group block, warps): runs of L lanes, G of them per row.
#: - 32 x 26 in a block of 32: a run is one SIMD group, 6 masked groups.
#: - 8 x 16: four runs share a SIMD group (the butterfly), then 4 slots.
#: - 64 x 4: a run spans two SIMD groups (one slot per run).
#: - 16 x 30 in a block of 32: two runs a SIMD group, 2 masked groups.
#: - 4 x 4: the whole group inside one SIMD group: the plain strided
#:   collective, whose butterfly already folds one copy per run.
LAYOUTS = (
    (32, 26, 32, 32),
    (8, 16, 16, 4),
    (64, 4, 4, 8),
    (16, 30, 32, 16),
    (4, 4, 4, 1),
)


@unittest.skipUnless(
    sys.platform == "darwin" and torch.backends.mps.is_available(),
    "requires a Metal GPU",
)
class TestUniformReductionNumerics(unittest.TestCase):
    def test_two_axis_reductions_match_reference(self) -> None:
        g = torch.Generator().manual_seed(0)
        for lanes, groups, block, warps in LAYOUTS:
            x = torch.randn(5, groups, lanes, generator=g).to("mps")
            config = helion.Config(block_sizes=[block], num_warps=warps)
            for op in ("sum", "amax", "amin", "prod"):
                with self.subTest(lanes=lanes, groups=groups, op=op):
                    out, _, msl = run_with_msl(
                        two_axis, (x, op), config, f"{lanes}_{groups}"
                    )
                    assert isinstance(out, torch.Tensor)
                    # Within one SIMD group the strided butterfly stays.
                    self.assertEqual("group_uniform_" in msl, lanes * groups > 32)
                    ref = two_axis_reference(x.cpu(), op)
                    if op in ("amax", "amin"):
                        torch.testing.assert_close(
                            out.cpu(), ref.float(), atol=0, rtol=0
                        )
                    else:
                        torch.testing.assert_close(
                            out.cpu().double(), ref, atol=0, rtol=1e-5
                        )

    def test_compensated_sum_in_a_loop_takes_the_uniform_pair(self) -> None:
        # A two-axis sum added to a loop-carried accumulator is compensated
        # (``defer_group_reductions``) and reduced by the uniform-run form of
        # its pair collective.
        g = torch.Generator().manual_seed(0)
        x = torch.randn(37, 300, 16, generator=g).to("mps")
        config = helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=16)
        out, _, msl = run_with_msl(sums_in_loop, (x,), config, "compensated")
        assert isinstance(out, torch.Tensor)
        self.assertIn("helion_red::group_uniform_sum_compensated(", msl)
        ref = x.cpu().double().sum((1, 2))
        torch.testing.assert_close(out.cpu().double(), ref, atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
