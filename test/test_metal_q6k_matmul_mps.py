"""q6k_matmul's Helion kernel (``benchmarks/metal/ops/_llm_kernels.py``'s
``q6k_qmm``) on the GPU in its one-row mat-vec form: its products are exact
(a group's sum is scaled once), at a count of 64-weight units its tiles
divide and at one they don't.  ``test_metal_lane_index_fold_mps`` runs its
matmul form, from two rows, on the scalar lowering's thread layouts."""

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


def _inputs(m: int, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    case = Case("q6k_matmul", 0, "", "float16", {"M": m, "N": n, "K": k})
    host = q6k_matmul.inputs(case, torch.Generator().manual_seed(0))
    return host["x"], host["weight"]


@_requires_mps
class TestQ6kQmmMPS(unittest.TestCase):
    def test_one_row_products_are_exact(self) -> None:
        # d = 2**-13 * (1 + 2**-10), group 0's scale 63, centered codes 20
        # and 30 at positions 0 and 1 against x = 3 and -2: the exact sum is
        # 0.  Weights rounded to fp16 first (1261 and 1892 times 2**-13)
        # would give -2**-13.
        n, k = 16, 256
        weight = torch.zeros(n, 210, dtype=torch.uint8)
        weight[:, 208], weight[:, 209] = 0x01, 0x08
        weight[:, 192] = 63
        # code 52 = 3 << 4 | 4, code 62 = 3 << 4 | 14: low nibbles in ql,
        # high bit pairs in qh, each at its lane.
        weight[:, 0], weight[:, 1] = 4, 14
        weight[:, 128], weight[:, 129] = 3, 3
        x = torch.zeros(1, k, dtype=torch.float16)
        x[0, 0], x[0, 1] = 3, -2
        config = helion.Config(block_sizes=[4, 1, 16])
        out, _, _ = run_with_msl(q6k_qmm, (x.to(DEVICE), weight.to(DEVICE)), config)
        self.assertTrue(torch.equal(out.cpu(), torch.zeros(1, n, dtype=x.dtype)))

    def test_one_row_masked_tail(self) -> None:
        # 12 units of 64 weights in tiles of 8: the second tile holds 4.
        x, w = _inputs(1, 32, 768)
        expected = x.double() @ q6k_matmul.dequantize(w, torch.float64).T
        config = helion.Config(block_sizes=[8, 1, 2])
        out, _, _ = run_with_msl(q6k_qmm, (x.to(DEVICE), w.to(DEVICE)), config)
        torch.testing.assert_close(out.cpu().double(), expected, rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
