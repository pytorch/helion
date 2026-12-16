"""Lane loops whose index arithmetic folds (``metal/lane_index_fold.py``)
on the GPU: q6k_matmul's Q6_K kernel (``q6k_qmm``) at two rows, its matmul
form, on its scalar lowering at 8 and 16 positions a thread on one and two
SIMD groups.  The kernel accumulates in float32 and rounds its output to
fp16; the test matches a float64 reference of the same fp16-rounded weights
to within 2e-3.  ``test_metal_lane_index_fold`` checks that these configs'
lane loops fold."""

from __future__ import annotations

import sys
import unittest

from benchmarks.metal.manifest import Case
from benchmarks.metal.ops import q6k_matmul
from benchmarks.metal.ops._llm_kernels import q6k_qmm
import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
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
class TestQ6kScalarMPS(unittest.TestCase):
    def test_folded_lanes(self) -> None:
        # Two rows of x, 32 rows of weights over four super-blocks: one
        # 256-wide K tile is a super-block, a 512-wide one two of them.
        case = Case("q6k_matmul", 0, "", "float16", {"M": 2, "N": 32, "K": 1024})
        gen = torch.Generator().manual_seed(0)
        host = q6k_matmul.inputs(case, gen)
        x, w = host["x"], host["weight"]
        deq = q6k_matmul.dequantize(w, torch.float64).to(torch.float16)
        expected = x.double() @ deq.double().T
        args = (x.to(DEVICE), w.to(DEVICE))
        for block_k, threads in ((256, 32), (512, 32), (512, 64)):
            with self.subTest(block_k=block_k, threads=threads):
                config = helion.Config(
                    block_sizes=[1, 16, block_k],
                    metal_matmul="scalar",
                    num_threads=[1, 1, threads],
                    num_warps=threads // 32,
                )
                out, _, _ = run_with_msl(q6k_qmm, args, config)
                torch.testing.assert_close(
                    out.cpu().double(), expected, rtol=2e-3, atol=2e-3
                )


if __name__ == "__main__":
    unittest.main()
