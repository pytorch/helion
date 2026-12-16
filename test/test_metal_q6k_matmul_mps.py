"""q6k_matmul's Helion kernel (``benchmarks/metal/ops/_llm_kernels.py``'s
``q6k_qmm``) on the GPU, at the precision of llama.cpp b13311's kernel for
each row count: at one row each group's sum of products scaled once, at a
count of 64-weight units its tiles divide and at one they don't; at 2 to 16
rows float32 weights; past 16 rows the weights and the activations rounded
to fp16.  ``test_metal_lane_index_fold_mps`` runs its two-row form on the
scalar lowering's thread layouts."""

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
    case = Case("q6k_matmul", 0, "", "float32", {"M": m, "N": n, "K": k})
    host = q6k_matmul.inputs(case, torch.Generator().manual_seed(0))
    return host["x"], host["weight"]


def _fp32_bound(x: torch.Tensor, w: torch.Tensor) -> tuple[float, float]:
    """The cell's fp32 bound for these inputs (``q6k_matmul.tolerance``'s up
    to 16 rows), at any row count."""
    return 0.0, 2.0**-23 * x.shape[1] ** 0.5 * q6k_matmul.magnitude(x, w)


def _run(x: torch.Tensor, w: torch.Tensor, config: helion.Config) -> torch.Tensor:
    out, _, _ = run_with_msl(q6k_qmm, (x.to(DEVICE), w.to(DEVICE)), config)
    assert isinstance(out, torch.Tensor)
    return out.cpu()


@_requires_mps
class TestQ6kQmmMPS(unittest.TestCase):
    def test_one_row_scales_each_group_sum(self) -> None:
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
        x = torch.zeros(1, k)
        x[0, 0], x[0, 1] = 3, -2
        out = _run(x, weight, helion.Config(block_sizes=[4, 1, 16]))
        self.assertTrue(torch.equal(out, torch.zeros(1, n)))

    def test_one_row_masked_tail(self) -> None:
        # 12 units of 64 weights in tiles of 8: the second tile holds 4.
        x, w = _inputs(1, 32, 768)
        out = _run(x, w, helion.Config(block_sizes=[8, 1, 2]))
        rtol, atol = q6k_matmul.tolerance(x, w)
        torch.testing.assert_close(
            out.double(), q6k_matmul.reference(x, w), rtol=rtol, atol=atol
        )

    def test_few_rows_multiply_float32_weights(self) -> None:
        """At 2 and 16 rows the kernel matches the float64 reference at
        fp32's bound, which weights rounded to half miss."""
        for m in (2, 16):
            with self.subTest(m=m):
                x, w = _inputs(m, 32, 512)
                rtol, atol = q6k_matmul.tolerance(x, w)
                bound = q6k_qmm.bind((x, w))
                out = _run(x, w, bound.config_spec.default_config())
                expected = q6k_matmul.reference(x, w)
                torch.testing.assert_close(out.double(), expected, rtol=rtol, atol=atol)
                half = q6k_matmul.dequantize(w, torch.float64).to(torch.float16)
                rounded = x.double() @ half.double().T
                with self.assertRaises(AssertionError):
                    torch.testing.assert_close(rounded, expected, rtol=rtol, atol=atol)

    def test_rows_past_16_round_to_half(self) -> None:
        """At 17 rows the kernel matches, at fp32's bound, the float64
        product of the weights and the activations rounded to fp16."""
        x, w = _inputs(17, 32, 512)
        bound = q6k_qmm.bind((x, w))
        out = _run(x, w, bound.config_spec.default_config())
        half = q6k_matmul.dequantize(w, torch.float64).to(torch.float16)
        expected = x.to(torch.float16).double() @ half.double().T
        rtol, atol = _fp32_bound(x, w)
        torch.testing.assert_close(out.double(), expected, rtol=rtol, atol=atol)


if __name__ == "__main__":
    unittest.main()
