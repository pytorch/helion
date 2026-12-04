"""The thread axis a tile block's collective takes when the block is reduced
after its loop, beside threaded sibling loops and with no grid execution
plan (``reduction.exited_block_thread_axis``).  Binds CPU tensors only."""

from __future__ import annotations

import re
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def sibling_maxima(
    x: torch.Tensor, y: torch.Tensor, both: hl.constexpr
) -> torch.Tensor:
    """Row maxima over two threaded sibling loops: the first's reduced after
    its loop and read by the second, or (``both``) both reduced after the
    second."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.empty([m, k], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = torch.maximum(a, x[tile_m, tile_n])
        if both:
            b = hl.zeros([tile_m, block_k], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                b = torch.maximum(b, y[tile_m, tile_k])
            out[tile_m, 0] = a.amax(-1) + b.amax(-1)
        else:
            top = a.amax(-1)
            for tile_k in hl.tile(k, block_size=block_k):
                out[tile_m, tile_k] = y[tile_m, tile_k] - top[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def maxima_read_in_a_third_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Two sibling loops' row maxima, the second reduced inside a third
    threaded loop."""
    m, n = x.shape
    k = y.shape[1]
    j = z.shape[1]
    out = torch.empty([m, j], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    block_j = hl.register_block_size(j)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = torch.maximum(a, x[tile_m, tile_n])
        top = a.amax(-1)
        b = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            b = torch.maximum(b, y[tile_m, tile_k])
        for tile_j in hl.tile(j, block_size=block_j):
            out[tile_m, tile_j] = z[tile_m, tile_j] + top[:, None] - b.amax(-1)[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def loops_at_two_depths(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum carried over a loop, whose block a later loop also tiles
    nested inside another threaded loop, on another axis."""
    m, n = x.shape
    k = y.shape[1]
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    grid = torch.empty([m, k, n], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            a = a + x[tile_m, tile_n]
        for tile_k in hl.tile(k, block_size=block_k):
            for tile_n in hl.tile(n, block_size=block_n):
                grid[tile_m, tile_k, tile_n] = (
                    y[tile_m, tile_k][:, :, None] + x[tile_m, tile_n][:, None, :]
                )
        out[tile_m] = a.sum(-1)
    return out, grid


def _collectives(msl: str) -> list[str]:
    """Each ``helion_red::group_*`` call's axis and span."""
    return [
        ", ".join(call.split(", ")[-5:-3])
        for call in re.findall(r"helion_red::group_\w+\([^;]*", msl)
    ]


class TestReducedAfterItsLoop(unittest.TestCase):
    # Block ids: block_n 0, block_k 1, then tile_m.
    CONFIG = helion.Config(block_sizes=[2, 32, 32], num_threads=[2, 32, 32])

    def test_first_sibling(self) -> None:
        """The first loop's block, on the nesting level's first free axis.
        The combine spans its 2 threads, which the collective widens to the
        axis's 32 with the identity, so the sibling's threads read the row's
        maximum."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        msl = render_msl(sibling_maxima, (x, y, False), self.CONFIG)
        self.assertIn("auto indices_0 = (offset_0 + tid[1]);", msl)
        self.assertIn("auto indices_1 = (offset_1 + tid[1]);", msl)
        self.assertEqual(_collectives(msl), ["1, 2"])

    def test_both_siblings(self) -> None:
        """The second loop's block takes the nesting level's axis too, where
        the dispatcher's layout puts it on the next axis: it combines on the
        axis its loop recorded."""
        x, y = torch.randn(8, 64), torch.randn(8, 40)
        msl = render_msl(sibling_maxima, (x, y, True), self.CONFIG)
        self.assertEqual(_collectives(msl), ["1, 2", "1, 32"])

    def test_inside_a_later_loop(self) -> None:
        """Reduced inside a third threaded loop, which the active loops'
        axes would place one axis higher, the second block still combines on
        the axis its own loop recorded."""
        x, y, z = torch.randn(8, 64), torch.randn(8, 40), torch.randn(8, 24)
        config = helion.Config(block_sizes=[8, 8, 8, 4], num_threads=[8, 8, 8, 4])
        msl = render_msl(maxima_read_in_a_third_loop, (x, y, z), config)
        self.assertIn("auto indices_2 = (offset_2 + tid[1]);", msl)
        self.assertEqual(_collectives(msl), ["1, 8", "1, 8"])

    def test_loops_on_two_axes_refused(self) -> None:
        """Its loops gave the block two axes: neither is trusted."""
        x, y = torch.randn(4, 16), torch.randn(4, 8)
        config = helion.Config(block_sizes=[4, 4, 2], num_threads=[4, 4, 2])
        with self.assertRaisesRegex(exc.BackendUnsupported, "no layout plan"):
            render_msl(loops_at_two_depths, (x, y), config)


if __name__ == "__main__":
    unittest.main()
