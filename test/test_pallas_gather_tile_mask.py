"""A Pallas gather masks its value by the tiles of its subscript and of its
index tensor, as every other load does."""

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
def sum_over_some_columns(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([idx.size(0)], dtype=table.dtype, device=table.device)
    for tile_m in hl.tile(idx.size(0)):
        acc = hl.zeros([tile_m], dtype=table.dtype)
        for tile_n in hl.tile(100):
            acc = acc + table[idx[tile_m], tile_n].sum(-1).to(table.dtype)
        out[tile_m] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def sum_over_some_indices(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([table.size(1)], dtype=table.dtype, device=table.device)
    for tile_n in hl.tile(table.size(1)):
        acc = hl.zeros([tile_n], dtype=table.dtype)
        for tile_m in hl.tile(100):
            acc = acc + table[idx[tile_m], tile_n].sum(0).to(table.dtype)
        out[tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def sum_over_the_indices(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([table.size(1)], dtype=table.dtype, device=table.device)
    for tile_n in hl.tile(table.size(1)):
        acc = hl.zeros([tile_n], dtype=table.dtype)
        for tile_m in hl.tile(idx.size(0)):
            acc = acc + table[idx[tile_m], tile_n].sum(0).to(table.dtype)
        out[tile_n] = acc
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def grid_sum_over_the_columns(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([idx.size(0)], dtype=table.dtype, device=table.device)
    for tile_m, tile_n in hl.tile([idx.size(0), table.size(1)]):
        out[tile_m] = table[idx[tile_m], tile_n].sum(-1).to(table.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def grid_sum_over_the_indices(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([table.size(1)], dtype=table.dtype, device=table.device)
    for tile_n, tile_m in hl.tile([table.size(1), idx.size(0)]):
        out[tile_n] = table[idx[tile_m], tile_n].sum(0).to(table.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def grid_sum_over_an_index_of_two_dims(
    table: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros([idx.size(0)], dtype=table.dtype, device=table.device)
    for tile_a, tile_b in hl.tile(idx.shape):
        out[tile_a] = table[idx[tile_a, tile_b]].sum(-1).to(table.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def grid_sum_behind_a_new_axis(table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([idx.size(0)], dtype=table.dtype, device=table.device)
    for tile_a, tile_b in hl.tile(idx.shape):
        out[tile_a] = table[idx[tile_a, tile_b], None].sum(-1).sum(-1).to(table.dtype)
    return out


def _tables() -> list[torch.Tensor]:
    """A float table goes through the one-hot product, an int32 table through
    the one-hot select."""
    table = torch.randn(64, 128, device=DEVICE)
    return [table, (table * 100).to(torch.int32)]


def _assert_equal(out: torch.Tensor, expected: torch.Tensor) -> None:
    if out.dtype.is_floating_point:
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(out, expected.to(out.dtype), rtol=0, atol=0)


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasGatherTileMask(TestCase):
    def test_tile_over_part_of_a_table_dim(self) -> None:
        """The column tile covers 100 of the table's 128 columns: the block
        holds the other 28, which are no part of the sum."""
        idx = torch.randint(0, 64, (128,), device=DEVICE, dtype=torch.int32)
        for table in _tables():
            expected = table[idx.long(), :100].sum(-1)
            for block in (128, 32):
                with self.subTest(dtype=table.dtype, block=block):
                    _, out = code_and_output(
                        sum_over_some_columns, (table, idx), block_sizes=[128, block]
                    )
                    _assert_equal(out, expected)

    def test_values_outside_the_tile_are_selected_away(self) -> None:
        """Non-finite values in the columns that the tile does not cover: a
        product with the mask would spread them over the sum."""
        idx = torch.randint(0, 64, (128,), device=DEVICE, dtype=torch.int32)
        table = torch.randn(64, 128, device=DEVICE)
        table[:, 110] = float("nan")
        table[:, 120] = float("inf")
        _, out = code_and_output(
            sum_over_some_columns, (table, idx), block_sizes=[128, 128]
        )
        _assert_equal(out, table[idx.long(), :100].sum(-1))

    def test_tile_over_part_of_the_index_tensor(self) -> None:
        """The index tile covers 100 of 128 indices.  Its load gives the index
        0 in the other lanes, which selects row 0 of the table."""
        idx = torch.randint(0, 64, (128,), device=DEVICE, dtype=torch.int32)
        for table in _tables():
            expected = table[idx[:100].long()].sum(0)
            for block in (128, 32):
                with self.subTest(dtype=table.dtype, block=block):
                    _, out = code_and_output(
                        sum_over_some_indices, (table, idx), block_sizes=[128, block]
                    )
                    _assert_equal(out, expected)

    def test_index_tensor_that_its_block_does_not_divide(self) -> None:
        """100 indices in blocks of 128 or 32: the lanes past the end of the
        index tensor are padding, which holds the index 0 as well.  The
        indices below zero count from the end of the table, as eager's."""
        idx = torch.randint(-64, 64, (100,), device=DEVICE, dtype=torch.int32)
        for table in _tables():
            expected = table[idx.long()].sum(0)
            for block in (128, 32):
                with self.subTest(dtype=table.dtype, block=block):
                    _, out = code_and_output(
                        sum_over_the_indices, (table, idx), block_sizes=[128, block]
                    )
                    _assert_equal(out, expected)

    def test_index_tensor_tiled_by_the_grid(self) -> None:
        """One grid tile of 128 over 100 indices: the mask has the block's
        lanes, and so has the gathered value."""
        idx = torch.randint(0, 64, (100,), device=DEVICE, dtype=torch.int32)
        for table in _tables():
            with self.subTest(dtype=table.dtype):
                _, rows = code_and_output(
                    grid_sum_over_the_columns, (table, idx), block_sizes=[128, 128]
                )
                _assert_equal(rows, table[idx.long()].sum(-1))
                _, columns = code_and_output(
                    grid_sum_over_the_indices, (table, idx), block_sizes=[128, 128]
                )
                _assert_equal(columns, table[idx.long()].sum(0))

    def test_index_tensor_of_two_dims(self) -> None:
        """Each dim of the index tensor that is a tile brings its mask: here
        the second, 100 of a block of 128.  A ``None`` behind the index
        tensor adds its unit axis behind the select."""
        idx = torch.randint(0, 64, (128, 100), device=DEVICE, dtype=torch.int32)
        for table in (
            torch.randn(64, device=DEVICE),
            torch.arange(64, dtype=torch.int32, device=DEVICE),
        ):
            expected = table[idx.long()].sum(-1)
            for kernel in (
                grid_sum_over_an_index_of_two_dims,
                grid_sum_behind_a_new_axis,
            ):
                with self.subTest(dtype=table.dtype, kernel=kernel.__name__):
                    _, out = code_and_output(
                        kernel, (table, idx), block_sizes=[32, 128]
                    )
                    _assert_equal(out, expected)
