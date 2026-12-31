"""Literal tile dims (``hl.zeros([tile_m, 64])``) beside tiles of that size.

Triton combines tile tensors by position.  CuTe holds every block id at one
coordinate per thread (and per lane iteration) and finds the block of a
literal dim by its size: the reduction block of that extent, never a tile,
whose block carries the loop's extent.  A literal dim that holds a tile's
elements (an element-wise op with a tile, a load through a tile whose block
size became a literal) must therefore stay away from the consumers that
find its block by size, and a literal carry cannot hold a device loop's
tile: each thread carried one scalar through the tile's lanes.  CuTe refuses
those (``cute/literal_dims.py``); literal dims that agree keep working.
"""

from __future__ import annotations

import unittest

import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import pairwise
import helion.language as hl


@helion.kernel(static_shapes=True)
def literal_carry_row_sum(x: torch.Tensor) -> torch.Tensor:
    """Column partials of 64-wide tiles in a literal carry, summed after."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 64], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=64):
            acc = acc + x[tile_m, tile_n]
        out[tile_m] = acc.sum(1)
    return out


@helion.kernel(static_shapes=True)
def literal_carry_tile_first(x: torch.Tensor) -> torch.Tensor:
    """``literal_carry_row_sum`` with the tile as the first operand."""
    m, n = x.shape
    out = torch.empty([m, 64], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 64], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=64):
            acc = x[tile_m, tile_n] + acc
        out[tile_m, :] = acc
    return out


@helion.kernel(static_shapes=True)
def tile_plus_slice(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A 64-wide tile plus a ``:`` slice of a 64-wide tensor."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, :]
    return out


@helion.kernel(static_shapes=True)
def row_sum_and_sums_of_copies(x: torch.Tensor) -> torch.Tensor:
    """Sums over two literal dims of a value that a rolled row sum is part of."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        value = x[tile_m, 0] + x[tile_m, :].sum(-1)
        out[tile_m] = value[:, None, None].expand(-1, 2, 2).sum(-1).sum(-1)
    return out


@helion.kernel(static_shapes=True)
def literal_store_into_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A literal-wide value stored through a 64-wide tile."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        out[tile_m, tile_n] = y[tile_m, :] + hl.zeros([tile_m, 64], dtype=x.dtype)
    return out


@helion.kernel(static_shapes=True)
def literal_carry_of_slices(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A literal carry updated with ``:`` slices of its width."""
    m, k = x.shape
    out = torch.empty([m, 64], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 64], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + y[tile_m, :] * x[tile_m, tile_k].sum(1, keepdim=True)
        out[tile_m, :] = acc
    return out


@helion.kernel(static_shapes=True)
def reshaped_tile_row_sum(x: torch.Tensor) -> torch.Tensor:
    """A 64-wide tile reshaped to a literal width (the tile's block size
    becomes the literal 64), then summed by the literal dim."""
    m, n = x.shape
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        rows = x[tile_m, tile_n].reshape([tile_m, 64])
        hl.atomic_add(out, [tile_m], rows.sum(1))
    return out


@helion.kernel(static_shapes=True)
def reshaped_tile_doubled(x: torch.Tensor) -> torch.Tensor:
    """A 64-wide tile reshaped to a literal width and stored through the
    tile."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        out[tile_m, tile_n] = x[tile_m, tile_n].reshape([tile_m, 64]) * 2
    return out


@helion.kernel(static_shapes=True)
def reshaped_tile_planes(x: torch.Tensor, through_tile: hl.constexpr) -> torch.Tensor:
    """The planes of ``x``, one per grid index, each a 64-wide tile reshaped
    to a literal width and stored through the tile or through ``:``."""
    m, p, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        for plane in hl.grid(p):
            doubled = x[tile_m, plane, tile_n].reshape([tile_m, 64]) * 2
            if through_tile:
                out[tile_m, plane, tile_n] = doubled
            else:
                out[tile_m, plane, :] = doubled
    return out


@helion.kernel(static_shapes=True)
def literal_carry_beside_grid_tile(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A literal carry holding a 64-wide grid tile through an inner loop."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        acc = hl.zeros([tile_m, 64], dtype=torch.float32)
        for tile_k in hl.tile(w.size(0)):
            acc = acc + x[tile_m, tile_n] * w[tile_k].sum()
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def tile_plus_constants(x: torch.Tensor) -> torch.Tensor:
    """A tile plus literal-wide values that are the same along the dim or an
    iota matched to the tile."""
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        # The literal-wide result of the first sum holds the tile's elements.
        shifted = hl.full([tile_m, 64], 1.0, dtype=x.dtype) + x[tile_m, tile_n]
        out[tile_m, tile_n] = shifted + hl.arange(64)[None, :].to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def reduced_windows(
    x: torch.Tensor, width: hl.constexpr, op: hl.constexpr
) -> torch.Tensor:
    """A reduction of every ``width`` columns. The rows of the tile are merged
    with its windows."""
    m, n = x.shape
    out = torch.empty([m, n // width], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        windows = tile_n.block_size // width
        t = x[tile_m, tile_n].reshape(tile_m.block_size * windows, width)
        reduced = t.sum(1) if op == "sum" else t.amax(1)
        column = tile_n.begin // width + hl.arange(windows)
        hl.store(
            out,
            [tile_m.index[:, None], column[None, :]],
            reduced.reshape(tile_m.block_size, windows),
        )
    return out


@helion.kernel(static_shapes=True)
def reduced_chunks(
    x: torch.Tensor, rows: hl.constexpr, op: hl.constexpr
) -> torch.Tensor:
    """``x`` reduced over every ``rows`` rows. A tile holds whole chunks."""
    m, n = x.shape
    out = torch.empty([m // rows, n], dtype=torch.float32, device=x.device)
    block_m = hl.register_block_size(rows, 4 * rows)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        parts = tile_m.block_size // rows
        chunks = x[tile_m, tile_n].view(parts, rows, tile_n)
        if op == "sum":
            value = chunks.sum(1)
        elif op == "amax":
            value = chunks.amax(1)
        else:
            value = chunks.argmax(1).to(torch.float32)
        out[tile_m.begin // rows + hl.arange(0, parts), tile_n] = value
    return out


@helion.kernel(static_shapes=True)
def product_chunk_sums(
    a: torch.Tensor, b: torch.Tensor, rows: hl.constexpr
) -> torch.Tensor:
    """``a @ b`` summed over every ``rows`` rows."""
    m, n = a.size(0), b.size(1)
    out = torch.empty([m // rows, n], dtype=torch.float32, device=a.device)
    block_m = hl.register_block_size(rows, 2 * rows)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        parts = tile_m.block_size // rows
        chunks = acc.view(parts, rows, tile_n)
        out[tile_m.begin // rows + hl.arange(0, parts), tile_n] = chunks.sum(1)
    return out


def _ints(*shape: int) -> torch.Tensor:
    # Integer values keep the sums exact in any order.
    return torch.randint(-4, 5, shape, device=DEVICE).to(torch.float32)


@onlyBackends(["triton", "cute"])
class TestLiteralDims(RefEagerTestBase, TestCase):
    def _assert_refused_on_cute(
        self,
        kernel: object,
        args: tuple[torch.Tensor, ...],
        expected: torch.Tensor,
        reason: str = "finds the block of a literal dim by its size",
    ) -> None:
        if _get_backend() == "cute" and not self._in_ref_eager_mode:
            with self.assertRaisesRegex(exc.BackendUnsupported, reason):
                code_and_output(kernel, args)
            return
        _code, result = code_and_output(kernel, args)
        torch.testing.assert_close(result, expected)

    def test_literal_carry_beside_device_loop_tile(self) -> None:
        # CuTe summed every column of a thread's lanes into one scalar and
        # reduced it across the rows.
        x = _ints(96, 640)
        reason = "loop carry .* holds block id 1's tile .* that tile's own loop"
        self._assert_refused_on_cute(literal_carry_row_sum, (x,), x.sum(1), reason)
        self._assert_refused_on_cute(
            literal_carry_tile_first, (x,), x.view(96, 10, 64).sum(1), reason
        )

    def test_literal_slice_beside_tile(self) -> None:
        # The ``:`` slice's reduction block walked all 64 columns beside
        # each element of the tile.
        x, y = _ints(96, 64), _ints(96, 64)
        self._assert_refused_on_cute(tile_plus_slice, (x, y), x + y)
        self._assert_refused_on_cute(literal_store_into_tile, (x, y), y)

    def test_tile_reshaped_to_literal_width(self) -> None:
        # The reshape made the tile's block size the literal 64 everywhere.
        # The sum still runs over the tile, not the reduction block of 64.
        x = _ints(96, 64)
        _code, result = code_and_output(reshaped_tile_row_sum, (x,))
        torch.testing.assert_close(result, x.sum(1))

    def test_reductions_over_the_chunks_of_a_tile(self) -> None:
        # The 16 rows of a chunk are the tile's. CuTe reduced them over a
        # block of 16 of its own, where each thread held one row of the tile
        # and the block's threads added that row 16 times.
        configs: dict[str, dict[str, object]] = {
            "default": {},
            "tile": {"block_sizes": [0, 16]},
            # A loop over the 16 rows in steps of 8 added the tile twice.
            "loop": {"block_sizes": [0, 4], "reduction_loops": [8]},
        }
        # Both widths around a warp, each operation and each way to reduce the
        # rows: 9 of the 27 combinations have all pairs.
        for rows, op, name in pairwise(
            rows=(16, 64, 128), op=("sum", "amax", "argmax"), config=tuple(configs)
        ):
            x = _ints(4 * rows, 64)
            chunks = x.view(4, rows, 64)
            config = dict(configs[name])
            if config:
                config["block_sizes"] = [rows, config["block_sizes"][1]]
            with self.subTest(rows=rows, op=op, config=name):
                _code, result = code_and_output(reduced_chunks, (x, rows, op), **config)
                if op == "sum":
                    expected = chunks.sum(1)
                elif op == "amax":
                    expected = chunks.amax(1)
                else:
                    # Equal values leave the row open.
                    result = chunks.gather(1, result[:, None].long())
                    expected = chunks.amax(1, keepdim=True)
                torch.testing.assert_close(result, expected)

    def test_reductions_over_the_windows_of_a_tile(self) -> None:
        # x[m, n].reshape(m.block_size * windows, 32) holds the columns of the
        # tile in its literal dim, too. The loop over 32 columns that another
        # config would run refused this one.
        x = _ints(48, 256)
        for width, op, rows in pairwise(
            width=(8, 32, 64), op=("sum", "amax"), rows=(1, 4)
        ):
            windows = x.view(48, -1, width)
            expected = windows.sum(2) if op == "sum" else windows.amax(2)
            with self.subTest(width=width, op=op, rows=rows):
                _code, result = code_and_output(
                    reduced_windows, (x, width, op), block_sizes=[rows, width]
                )
                torch.testing.assert_close(result, expected)

    def test_sums_over_the_chunks_of_a_product(self) -> None:
        for rows in (16, 128):
            a, b = _ints(4 * rows, 96), _ints(96, 64)
            expected = (a @ b).view(4, rows, 64).sum(1)
            with self.subTest(rows=rows):
                args = (a.bfloat16(), b.bfloat16(), rows)
                _code, result = code_and_output(product_chunk_sums, args)
                torch.testing.assert_close(result, expected)

    def test_tile_reshaped_to_literal_width_and_stored(self) -> None:
        # The store's index is still the tile.  CuTe looked for it by the
        # literal the block size had become, gave the tile no thread axis and
        # wrote the first column of each row's tile.
        x = _ints(96, 128)
        _code, result = code_and_output(reshaped_tile_doubled, (x,))
        torch.testing.assert_close(result, 2 * x)

    def test_scalar_index_beside_tile_of_literal_width(self) -> None:
        # A grid index keeps no dim of the loaded plane: the tile holds the
        # literal dim, as it does beside an integer.  CuTe gave the index a
        # holder and the dim none: it refused the store through the tile and
        # stored each tile's first element through ``:``.
        x = _ints(96, 4, 64)
        _code, result = code_and_output(reshaped_tile_planes, (x, True))
        torch.testing.assert_close(result, 2 * x)
        self._assert_refused_on_cute(reshaped_tile_planes, (x, False), 2 * x)

    def test_a_loop_that_no_root_runs_names_no_dim(self) -> None:
        # Only the row's sum rolls.  The analysis tried a loop for the copies
        # too, and left it with the graphs.  Its input has the name of the row's
        # sum in the rolled kernel, so CuTe took the copies for rows and refused
        # the kernel.
        x = torch.randint(-8, 9, (16, 64), device=DEVICE).to(torch.float32)
        for chunk in (None, 32):
            with self.subTest(chunk=chunk):
                _code, out = code_and_output(
                    row_sum_and_sums_of_copies,
                    (x,),
                    block_sizes=[16],
                    reduction_loops=[chunk],
                )
                torch.testing.assert_close(out, 4 * (x[:, 0] + x.sum(-1)))

    def test_agreeing_literal_dims(self) -> None:
        x, y = _ints(96, 640), _ints(96, 64)
        _code, result = code_and_output(literal_carry_of_slices, (x, y))
        torch.testing.assert_close(result, y * x.sum(1, keepdim=True))
        # The carry holds the grid tile, which the inner loop keeps.
        w = _ints(48)
        _code, result = code_and_output(literal_carry_beside_grid_tile, (x, w))
        torch.testing.assert_close(result, x * w.sum())
        x = _ints(96, 64)
        _code, result = code_and_output(tile_plus_constants, (x,))
        torch.testing.assert_close(
            result, x + 1.0 + torch.arange(64, device=DEVICE, dtype=x.dtype)
        )


if __name__ == "__main__":
    unittest.main()
