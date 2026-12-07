"""A masked lane loop's consecutive loads and stores, four lanes per vector
access (``metal/lane_vectors.py``), on the GPU: rows of whole runs and a
ragged last run, rows one element off a vector (each such run falling back
to its lanes), halves, floats and integer outputs, and an RMSNorm's lane
stash.  Each is bitwise equal to torch where the math is exact."""

from __future__ import annotations

import sys
import unittest

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import lane_add_int_rows
from helion._testing.metal import lane_rms_norm
from helion._testing.metal import lane_scale_rows
from helion._testing.metal import lane_scale_rows_into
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

#: Four lanes on each of 256 threads.
LANES_4 = helion.Config(block_sizes=[1, 1024], num_threads=[0, 256], num_warps=8)


def _view(rows: int, cols: int, offset: int, dtype: torch.dtype) -> torch.Tensor:
    """A [rows, cols] view starting ``offset`` elements into each row of its
    storage, whose rows are a multiple of four elements apart: one element
    in, no row's runs are aligned to a vector; at 0, every row's are."""
    stride = -(-(cols + offset) // 4) * 4
    if dtype.is_floating_point:
        base = torch.randn(rows, stride, device=DEVICE, dtype=dtype)
    else:
        base = torch.zeros(rows, stride, device=DEVICE, dtype=dtype)
    return base[:, offset : offset + cols]


@_requires_mps
class TestLaneVectorsMPS(unittest.TestCase):
    def test_rows(self) -> None:
        """Rows of whole runs, a ragged last run, and rows one element off a
        vector, each masked by its tile, in halves and floats."""
        for dtype in (torch.float16, torch.float32):
            for h, offset in ((1000, 0), (1001, 0), (1000, 1)):
                with self.subTest(dtype=dtype, h=h, offset=offset):
                    x = _view(8, h, offset, dtype)
                    w = torch.randn(h, device=DEVICE, dtype=dtype)
                    out, _, msl = run_with_msl(lane_scale_rows, (x, w), LANES_4)
                    self.assertIn("_helion_vload4_selected(load_run, x", msl)
                    self.assertIn("_helion_vstore4(out", msl)
                    torch.testing.assert_close(out, x * w, rtol=0, atol=0)

    def test_integer_loads(self) -> None:
        """int32 rows loaded four at a time: aligned to a vector, with a
        ragged last run, and one element off a vector."""
        for h, offset in ((1000, 0), (1001, 0), (1000, 1)):
            with self.subTest(h=h, offset=offset):
                x = _view(8, h, offset, torch.int32)
                x.copy_(torch.randint(-99, 99, (8, h), device=DEVICE))
                w = torch.randint(-99, 99, (h,), device=DEVICE, dtype=torch.int32)
                out, _, msl = run_with_msl(lane_add_int_rows, (x, w), LANES_4)
                self.assertIn("_helion_vload4_selected(load_run, x", msl)
                torch.testing.assert_close(out, x + w, rtol=0, atol=0)

    def test_integer_rows(self) -> None:
        """Products truncated to int32 and int8, stored four at a time, into
        rows aligned to a vector and rows one element off one."""
        for dtype in (torch.int32, torch.int8):
            for offset in (0, 1):
                with self.subTest(dtype=dtype, offset=offset):
                    x = torch.randn(8, 1000, device=DEVICE, dtype=torch.float16) * 4
                    w = torch.randn(1000, device=DEVICE, dtype=torch.float16)
                    out = _view(8, 1000, offset, dtype)
                    result, _, msl = run_with_msl(
                        lane_scale_rows_into, (x, w, out), LANES_4
                    )
                    self.assertIn("_helion_vstore4(out", msl)
                    torch.testing.assert_close(
                        result, (x * w).to(dtype), rtol=0, atol=0
                    )

    def test_norm(self) -> None:
        """The reduction pass's vector loads into the lane stash and the
        store pass's, a row of 6656 halves over 512 threads."""
        x = torch.randn(9, 6656, device=DEVICE, dtype=torch.float16)
        w = torch.randn(6656, device=DEVICE, dtype=torch.float16)
        config = helion.Config(
            block_sizes=[1, 8192], num_threads=[0, 512], num_warps=16
        )
        out, _, msl = run_with_msl(lane_rms_norm, (x, w), config)
        self.assertIn("_helion_vstore4(out", msl)
        xf = x.float()
        expected = (
            w.float()
            * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).half()
        ).half()
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
