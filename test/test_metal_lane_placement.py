"""Lane-loop placement around Metal device loops, rendered on CPU without a
Metal device: a loop's ``tl.range`` iterator (``Backend.device_range_calls``)
and Metal's math calls (``MetalBackend.pure_device_calls``) don't pin the
loop, so a prologue loop no output column reads runs once, outside the lane
loop over each thread's columns, which jams into the main loop."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion._compiler.metal.backend import MetalBackend
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal import scaled_rint_matvec
from helion._testing.metal import slice_sum_beside_loop_sum
from helion._testing.metal import split_scaled_sum

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: 32 K lanes, 16 columns on 4 threads: a lane loop of four columns each.
COLUMN_LANES = helion.Config(block_sizes=[32, 16], num_threads=[32, 4], num_warps=4)


class TestLanePlacement(unittest.TestCase):
    def test_prologue_runs_once_beside_column_lanes(self) -> None:
        """The amax loop reads ``x`` once per K lane, outside the column
        lanes, and the main loop holds the four column copies."""
        x = torch.randn(1024)
        w = torch.randn(64, 1024)
        msl = render_msl(scaled_rint_matvec, (x, w), COLUMN_LANES)
        body = msl[msl.index("kernel void") :]
        loops = [m.start() for m in re.finditer(r"for \(int offset_", body)]
        self.assertEqual(len(loops), 2)
        prologue = body[loops[0] : body.index("group_max", loops[0])]
        main = body[loops[1] :]
        self.assertEqual(len(re.findall(r"x\[", prologue)), 1)
        self.assertNotIn("__lane", prologue)
        for lane in range(4):
            self.assertIn(f"acc__lane{lane}", main)
        self.assertIn("metal::rint", main)

    def test_loop_carry_starts_in_each_pass(self) -> None:
        """A device loop that a pinned reduction after it holds in a ':'
        slice's lane loop moves there with its accumulator's start: the nest
        is exact and renders (the parent refuses it), the start ahead of its
        loop. test_metal_lane_placement_mps.py checks the sums."""
        x, z = torch.randn(64, 128), torch.randn(64, 8)
        msl = render_msl(
            slice_sum_beside_loop_sum, (x, z), helion.Config(block_sizes=[8, 4])
        )
        body = msl[msl.index("kernel void") :]
        start = body.index("auto acc = float(0.0);")
        self.assertLess(start, body.index("for (int offset_0"))

    def test_load_after_loop_stays_after_it(self) -> None:
        """A row scale the column lanes read after the loop over the splits
        stays after that loop, in the column lane loop, rather than being
        hoisted above it and held in a register across it."""
        msl = render_msl(
            split_scaled_sum,
            (torch.randn(4, 6, 100), torch.randn(6)),
            helion.Config(block_sizes=[16, 64], num_warps=4),
        )
        body = msl[msl.index("for (int lane_1") :]
        self.assertGreater(body.index("sx["), body.index("for (int offset_2"))

    def test_metal_calls_and_loops(self) -> None:
        """The hooks name Metal's device-loop iterator and its math."""
        self.assertIn("tl.range", MetalBackend.device_range_calls.fget(None))
        pure = MetalBackend.pure_device_calls.fget(None)
        for name in (
            "metal.rint",
            "c10.metal.max",
            "metal.precise.sin",
            "_msl_global.metal.min",
        ):
            self.assertIn(name, pure)
        for name in ("metal.simd_sum", "metal.threadgroup_barrier", "c10.metal.rand"):
            self.assertNotIn(name, pure)


if __name__ == "__main__":
    unittest.main()
