"""A Metal kernel compiled again in the process, after other configs and
specializations, computes what it computed when compiled first, from the
same MSL (``BoundKernel._start_codegen``)."""

from __future__ import annotations

import torch

import helion
from helion._testing import TestCase
from helion._testing import skipUnlessBackends
from helion._testing.codegen_order import chunk_sums
from helion._testing.codegen_order import chunk_sums_reference
from helion._testing.metal import run_with_msl

DEVICE = "mps"


@skipUnlessBackends(["metal"])
class TestCodegenOrderMPS(TestCase):
    def test_compiled_again_computes_the_same(self) -> None:
        """At one column (the first render guards ``S == 1``) and at 300 (a
        tail chunk), the configs compiled in turn on one binding give the MSL
        and outputs each gets compiled first on a binding of its own, which
        match float64 sums."""
        configs = [
            helion.Config(block_sizes=[8, 16]),
            helion.Config(block_sizes=[4, 32]),
        ]
        for columns in (1, 300):
            with self.subTest(columns=columns):
                x = torch.randn(8, columns, device=DEVICE)
                kernel = helion.kernel(chunk_sums, backend="metal", static_shapes=False)
                firsts = []
                for config in configs:
                    # Each first compile on a binding of its own.
                    kernel.reset()
                    firsts.append(run_with_msl(kernel, (x, 64), config))
                kernel.reset()
                ref = chunk_sums_reference(x, 64)
                for out, _, _ in firsts:
                    torch.testing.assert_close(
                        out.cpu().double(), ref, rtol=1e-5, atol=1e-5
                    )
                for config, (out, _, msl) in zip(configs, firsts, strict=True):
                    again, _, msl_again = run_with_msl(kernel, (x, 64), config)
                    self.assertEqual(msl_again, msl)
                    torch.testing.assert_close(again, out, rtol=0, atol=0)
