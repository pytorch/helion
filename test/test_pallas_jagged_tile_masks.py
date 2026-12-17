"""A jagged tile at two dims of a Pallas value is masked along both."""

from __future__ import annotations

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipUnlessPallas
import helion.language as hl


@helion.kernel(backend="pallas", static_shapes=True)
def sum_of_a_jagged_square(x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Each row's sum over its elements squared: the load's own mask."""
    rows = counts.size(0)
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        nnz = counts[tile_r]
        acc = hl.zeros([tile_r], dtype=x.dtype)
        for tile_k in hl.jagged_tile(nnz):
            acc = acc + x[tile_r, tile_k, tile_k].sum(dim=2).sum(dim=1)
        out[tile_r] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def sum_of_exp_of_a_jagged_square(
    x: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """The same behind a nonlinear op, which leaves the masking to the
    reduction: the mask of the reduction's operand."""
    rows = counts.size(0)
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        nnz = counts[tile_r]
        acc = hl.zeros([tile_r], dtype=x.dtype)
        for tile_k in hl.jagged_tile(nnz):
            acc = acc + torch.exp(x[tile_r, tile_k, tile_k]).sum(dim=2).sum(dim=1)
        out[tile_r] = acc
    return out


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasJaggedTileMasks(TestCase):
    """Rows of 0, 1, 9 and 16 elements, in one block of the jagged tile each
    (the block is as long as the dim), so a row adds one for every pair of
    its elements: its count squared.  The jagged tile's mask was laid along
    the first of its two dims for both, and a row added its count times
    the dim's 16."""

    COUNTS = (0, 1, 9, 16)

    def _check(self, kernel: helion.Kernel, fill: float) -> None:
        counts = torch.tensor(self.COUNTS, dtype=torch.int32, device=DEVICE)
        x = torch.full((4, 16, 16), fill, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(kernel, (x, counts), block_sizes=[4, 16])
        expected = torch.tensor(
            [float(count * count) for count in self.COUNTS], device=DEVICE
        )
        torch.testing.assert_close(result, expected)

    def test_a_load_through_a_jagged_tile_at_two_dims_is_masked_along_both(
        self,
    ) -> None:
        self._check(sum_of_a_jagged_square, 1.0)

    def test_a_value_with_a_jagged_tile_at_two_dims_is_masked_along_both(
        self,
    ) -> None:
        # exp(0) is 1 in the padding lanes too.
        self._check(sum_of_exp_of_a_jagged_square, 0.0)
