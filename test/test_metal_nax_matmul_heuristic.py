"""The autotuner's seed for a large K-loop matmul on the M5's 16x16 atom
(``metal/nax_matmul_heuristic.py``), from CPU binds."""

from __future__ import annotations

from typing import TYPE_CHECKING
import unittest

import pytest
import torch

from helion._compiler.metal.nax_matmul_heuristic import MetalNaxMatmulHeuristic
from helion._testing import skipUnlessBackends
from helion._testing.metal import addmm_k_loop
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
from helion._testing.metal_fragment import fragment_atom
from helion._testing.metal_fragment import jagged_args
from helion._testing.metal_fragment import jagged_rows

if TYPE_CHECKING:
    import helion

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, pytest.mark.m5, skipUnlessBackends(["metal"])]

BF16 = torch.bfloat16


def _seeds(
    kernel: helion.Kernel, args: tuple[object, ...], nax: bool = True
) -> list[helion.Config]:
    kernel.reset()
    with fragment_atom(nax):
        return heuristic_seeds(MetalNaxMatmulHeuristic, kernel.bind(args))


class TestNaxMatmulHeuristic(unittest.TestCase):
    def test_plain(self) -> None:
        """A 512-square bfloat matmul: 32 x 32 per SIMD group over four, the
        column tile's loop ahead of the row tile's."""
        x, y = torch.randn(512, 512, dtype=BF16), torch.randn(512, 512, dtype=BF16)
        (seed,) = _seeds(addmm_k_loop, (x, y))
        self.assertEqual(seed.config["block_sizes"], [128, 32, 32])
        self.assertEqual(seed.config["metal_matmul"], "fragment")
        self.assertEqual(seed.config["metal_fragment_row_split"], 4)
        self.assertEqual(seed.config["num_warps"], 1)
        self.assertEqual(seed.config["loop_orders"], [[1, 0]])
        with fragment_atom(True):
            msl = render_msl(addmm_k_loop, (x, y), seed)
        self.assertIn("_nax_op.run(_nax_a, _nax_b, _nax_c);", msl)

    def test_jagged(self) -> None:
        """A jagged grouped GEMM's grid of (group, M tile, N tile): the N
        tile's dim, read by the columns' ``n_tile * block_n`` base, runs
        before the M tile's, the group's dim first."""
        args, _ = jagged_args((300, 212, 512), 256, 384, BF16, "cpu")
        (seed,) = _seeds(jagged_rows, args)
        self.assertEqual(seed.config["block_sizes"], [128, 32, 32])
        self.assertEqual(seed.config["loop_orders"], [[0, 2, 1]])
        with fragment_atom(True):
            msl = render_msl(jagged_rows, args, seed)
        self.assertIn("_nax_op.run(_nax_a, _nax_b, _nax_c);", msl)

    def test_no_seed(self) -> None:
        """No seed off the M5's atom, for 32-bit operands (the atom takes
        16-bit ones), or for a matmul under 256 rows or columns."""
        x, y = torch.randn(512, 512, dtype=BF16), torch.randn(512, 512, dtype=BF16)
        self.assertEqual(_seeds(addmm_k_loop, (x, y), nax=False), [])
        self.assertEqual(_seeds(addmm_k_loop, (x.float(), y.float())), [])
        self.assertEqual(_seeds(addmm_k_loop, (x[:64], y)), [])
        self.assertEqual(_seeds(addmm_k_loop, (x, y[:, :64].contiguous())), [])


if __name__ == "__main__":
    unittest.main()
