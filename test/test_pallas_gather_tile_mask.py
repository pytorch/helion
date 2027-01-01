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


@helion.kernel(backend="pallas", static_shapes=True)
def rows_through_a_slice(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.grid(-x.size(0), 0):
        out[i : i + 1, :, :] = x[i : i + 1, :, :] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_slice_across_zero(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for p in hl.grid(1):
        i = p - 2
        out[i : i + 3, :, :] = x[i : i + 3, :, :] + 1.0
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_slice_into_a_range(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for p in hl.grid(5):
        i = p - 6
        out[hl.arange(i, i + 1)] = x[i : i + 1]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_reciprocal_through_a_clipped_start(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for p in hl.grid(1):
        b = p - 7
        out[b : b + 2] = 1.0 / x[b : b + 2]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_reciprocal_through_a_clipped_stop(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for p in hl.grid(1):
        b = p + 5
        out[b : b + 2] = 1.0 / x[b : b + 2]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_range_store_over_a_flattened_tile(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for a, b in hl.tile([8, 128]):
        out[hl.arange(2), a, b] = x[:, a, b]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_gather_over_a_flattened_tile(
    x: torch.Tensor, out: torch.Tensor, n: int
) -> torch.Tensor:
    for a, b in hl.tile([8, n]):
        out[:, a, b] = x[hl.arange(2), a, b]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_gather_through_an_inner_tile_under_a_flattened_tile(
    table: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for a, b in hl.tile([table.size(0), table.size(1)]):
        for t in hl.tile(ids.size(0)):
            out[a, b] = table[a, b, ids[t]].sum(-1)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_gather_beside_an_inner_tile_under_a_flattened_tile(
    table: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for a, b in hl.tile([table.size(2), table.size(3)]):
        for t in hl.tile(31):
            out[:, t, a, b] = table[hl.arange(2), t, a, b]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_store_through_an_inner_tile_under_a_flattened_tile(
    ids: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for a, b in hl.tile([out.size(1), out.size(2)]):
        for t in hl.tile(ids.size(0)):
            out[ids[t], a, b] = v[t, a, b]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def a_clipped_slice_into_a_range(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for p in hl.grid(1):
        b = p - 7
        out[hl.arange(b + 1, b + 3)] = x[b : b + 2]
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

    def test_a_slice_is_pythons_slice(self) -> None:
        """``x[i:i + n]`` with a bound that the device code computes, which the
        device IR makes ``hl.arange(i, i + n)``, takes the rows of Python's
        slice, not the index tensor of the test above: its bounds count from
        the end each on its own, so ``x[-6:-5]`` to ``x[-2:-1]`` are rows 0 to
        4, ``x[-1:0]`` and ``x[-2:1]`` are empty and leave their rows
        untouched, and an explicit ``hl.arange`` beside it is an index tensor
        again.  ``1.0 / x[b:b + 2]`` stored through a slice that Python clips,
        ``[-7:-5]`` (row 0) and ``[5:7]`` (row 5), stores eager's value in
        that row. The position past the stop names no destination row.  The inputs are
        made on the host and copied to the device for each launch."""
        x = torch.randn(6, 8, 128)
        out = torch.randn(6, 8, 128)
        rows = out.clone()
        rows[:5] = x[:5] + 1.0
        v = torch.randn(6)
        w = torch.randn(6)
        into_a_range = w.clone()
        into_a_range[:5] = v[:5]
        start_clipped = w.clone()
        start_clipped[0] = 1.0 / v[0]
        stop_clipped = w.clone()
        stop_clipped[5] = 1.0 / v[5]
        cases = (
            (rows_through_a_slice, (x, out), rows),
            (a_slice_across_zero, (x, out), out),
            (a_slice_into_a_range, (v, w), into_a_range),
            (a_reciprocal_through_a_clipped_start, (v, w), start_clipped),
            (a_reciprocal_through_a_clipped_stop, (v, w), stop_clipped),
        )
        # These kernels hold a root ``hl.grid`` and no inner loop, and their
        # generated code is the same under the three loop types: each runs
        # once with its default config, and the first under each loop type.
        runs = [(kernel, args, expected, None) for kernel, args, expected in cases]
        runs += [(*cases[0], loop) for loop in ("unroll", "fori_loop", "emit_pipeline")]
        for kernel, args, expected, loop_type in runs:
            options = {} if loop_type is None else {"pallas_loop_type": loop_type}
            with self.subTest(kernel=kernel.__name__, pallas_loop_type=loop_type):
                _, result = code_and_output(
                    kernel, tuple(a.clone().to(DEVICE) for a in args), **options
                )
                _assert_equal(result.cpu(), expected)

    def test_a_range_store_over_a_flattened_tile(self) -> None:
        """A store through an index tensor under a flattened loop.  The value
        keeps each tile's dim, as a flattened loop flattens the grid only, and
        the select of the lanes that name a row is laid out by the value's
        rank."""
        x = torch.randn(2, 8, 128)
        out = torch.randn(2, 8, 128)
        _, result = code_and_output(
            a_range_store_over_a_flattened_tile,
            (x.clone().to(DEVICE), out.clone().to(DEVICE)),
            block_sizes=[8, 128],
            flatten_loops=[True],
        )
        _assert_equal(result.cpu(), x)

    def test_a_gather_over_a_flattened_tile(self) -> None:
        """A gather retains separate row and column masks for a tail."""
        x = torch.randn(2, 8, 128)
        out = torch.randn(2, 8, 128)
        for n, grouping in ((128, 0), (100, 0), (100, 1)):
            expected = out.clone()
            expected[:, :, :n] = x[:, :, :n]
            _, result = code_and_output(
                a_gather_over_a_flattened_tile,
                (x.clone().to(DEVICE), out.clone().to(DEVICE), n),
                block_sizes=[8, 128],
                flatten_loops=[True],
                pallas_worklist_grouping=grouping,
            )
            _assert_equal(result.cpu(), expected)

    def test_a_gather_through_an_inner_tile_under_a_flattened_tile(self) -> None:
        """A gather under a flattened outer tile keeps the term of its inner
        index tile: the padding lane past the 31 indices holds 0, which would
        add a 32nd one to each sum."""
        ids = torch.tensor([i % 4 for i in range(31)], dtype=torch.int32)
        _, result = code_and_output(
            a_gather_through_an_inner_tile_under_a_flattened_tile,
            (
                torch.ones(8, 128, 4).to(DEVICE),
                ids.to(DEVICE),
                torch.zeros(8, 128).to(DEVICE),
            ),
            block_sizes=[8, 128, 32],
            flatten_loops=[True],
            pallas_loop_type="unroll",
        )
        _assert_equal(result.cpu(), torch.full((8, 128), 31.0))

    def test_a_gather_beside_an_inner_tile_under_a_flattened_tile(self) -> None:
        """A gather whose inner tile indexes the table beside an index tensor,
        under a flattened outer tile: the inner tile's term is laid out by the
        value's rank, (1, 32, 1, 1) for a (2, 32, 8, 128) value.  The store
        preserves the existing last row."""
        table = torch.randn(2, 32, 8, 128)
        out = torch.randn_like(table)
        expected = out.clone()
        expected[:, :31] = table[:, :31]
        _, result = code_and_output(
            a_gather_beside_an_inner_tile_under_a_flattened_tile,
            (table.clone().to(DEVICE), out.to(DEVICE)),
            block_sizes=[8, 128, 32],
            flatten_loops=[True],
            pallas_loop_type="unroll",
        )
        _assert_equal(result.cpu(), expected)

    def test_a_store_through_an_inner_tile_under_a_flattened_tile(self) -> None:
        """A store through an inner index tile under a flattened outer tile
        lays the inner tile's term out by the value's rank: ``expand_str``
        groups the flattened tiles' dims, which the value keeps apart."""
        out = torch.zeros(2, 8, 128)
        out[0] = 1.0
        _, result = code_and_output(
            a_store_through_an_inner_tile_under_a_flattened_tile,
            (
                torch.ones(63, dtype=torch.int32).to(DEVICE),
                torch.ones(63, 8, 128).to(DEVICE),
                out.clone().to(DEVICE),
            ),
            block_sizes=[8, 128, 32],
            flatten_loops=[True],
            pallas_loop_type="unroll",
        )
        _assert_equal(result.cpu(), torch.ones(2, 8, 128))

    def test_a_clipped_slice_broadcasts_a_single_row(self) -> None:
        x = torch.arange(6, dtype=torch.float32) - 8
        out = torch.randn(6)
        expected = out.clone()
        expected[:2] = x[-7:-5]
        for loop_type in ("unroll", "fori_loop", "emit_pipeline"):
            with self.subTest(pallas_loop_type=loop_type):
                _, result = code_and_output(
                    a_clipped_slice_into_a_range,
                    (x.clone().to(DEVICE), out.clone().to(DEVICE)),
                    pallas_loop_type=loop_type,
                )
                _assert_equal(result.cpu(), expected)

    def test_clipped_slice_reductions(self) -> None:
        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def reduce(x, start: int):
            sums = torch.zeros([1], dtype=x.dtype, device=x.device)
            means = torch.zeros_like(sums)
            maxima = torch.zeros_like(sums)
            minima = torch.zeros_like(sums)
            for p in hl.grid(1):
                b = p + start
                data = x[b : b + 4] + 1
                sums[p] = data.sum()
                means[p] = data.mean()
                maxima[p] = data.amax()
                minima[p] = (-data).amin()
            return sums, means, maxima, minima

        x = torch.arange(6, dtype=torch.float32, device=DEVICE) - 10
        for start in (-9, -8, -6, 1, 3, 5):
            v = x[start : start + 4] + 1
            expected = (v.sum(), v.mean(), v.amax(), (-v).amin())
            torch.testing.assert_close(
                reduce(x, start), tuple(s.reshape(1) for s in expected)
            )

    def test_clipped_slice_through_views(self) -> None:
        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def reduce(x, start: int):
            maxima = torch.empty(8, dtype=x.dtype, device=x.device)
            means = torch.empty_like(maxima)
            flat = torch.empty(1, dtype=x.dtype, device=x.device)
            rows = torch.empty(4, dtype=x.dtype, device=x.device)
            cols = torch.empty_like(rows)
            for p in hl.grid(1):
                b = p + start
                data = x[b : b + 4, :]
                transposed = data.permute(1, 0)
                maxima[:] = transposed.amax(1)
                means[:] = data.view(-1, 8).mean(0)
                flat[p] = transposed.reshape(-1).mean()
                rows[:] = transposed.reshape(4, -1).mean(1)
                cols[:] = torch.reshape(transposed, (-1, 4)).mean(0)
            return maxima, means, flat, rows, cols

        x = torch.arange(48, device=DEVICE, dtype=torch.float32).reshape(6, 8) - 50
        for start in (3, 1, 5, -9):
            data = x[start : start + 4]
            torch.testing.assert_close(
                reduce(x, start),
                (
                    data.amax(0),
                    data.mean(0),
                    data.mean().reshape(1),
                    data.T.reshape(4, -1).mean(1),
                    data.T.reshape(-1, 4).mean(0),
                ),
            )

    def test_clipped_slice_unsqueeze_and_expand(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def reduce(x, start: int):
            maxima = torch.empty(1, dtype=x.dtype, device=x.device)
            means = torch.empty(8, dtype=x.dtype, device=x.device)
            for p in hl.grid(1):
                b = p + start
                row = x[b : b + 4].unsqueeze(0)
                maxima[:] = row.amax(-1)
                means[:] = row.expand(8, -1).mean(1)
            return maxima, means

        x = torch.arange(6, device=DEVICE, dtype=torch.float32) - 10
        for start in (3, 5):
            data = x[start : start + 4]
            _, result = code_and_output(reduce, (x, start))
            torch.testing.assert_close(
                result, (data.amax().reshape(1), data.mean().expand(8))
            )

    def test_clipped_slice_through_singleton_reductions(self) -> None:
        @helion.kernel(
            backend="pallas", static_shapes=True, config=helion.Config(block_sizes=[])
        )
        def reduce(x, start: int):
            out = torch.empty(5, dtype=x.dtype, device=x.device)
            for p in hl.grid(1):
                b = p + start
                data = x[b : b + 4]
                col = data.unsqueeze(-1)
                out[0] = col.sum(-1).amax(0)
                out[1] = data.unsqueeze(0).mean(0).amax(0)
                out[2] = col.amax(-1).amax(0)
                out[3] = col.prod(-1).amax(0)
                out[4] = col.sum(-1, keepdim=True).amax(0)[0]
            return out

        x = torch.arange(6, dtype=torch.float32, device=DEVICE) - 10
        for start in (3, 5, 1):
            torch.testing.assert_close(
                reduce(x, start), x[start : start + 4].amax().expand(5)
            )

    def test_clipped_slice_with_fixed_width_operand(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def broadcast(x, v):
            out = torch.empty_like(v)
            for p in hl.grid(1):
                b = p - 7
                out[:, :] = x[:, b : b + 2] + v[:, :]
            return out

        x = torch.randn(8, 6, device=DEVICE)
        v = torch.randn(8, 2, device=DEVICE)
        _, result = code_and_output(broadcast, (x, v))
        torch.testing.assert_close(result, x[:, :1] + v)

    def test_empty_slice_sum_and_mean(self) -> None:
        @helion.kernel(backend="pallas", static_shapes=True)
        def reduce(x):
            out = torch.empty(4, dtype=x.dtype, device=x.device)
            for p in hl.grid(1):
                b = p - 1
                data = x[b : b + 2] + 1
                out[p] = data.sum()
                out[p + 1] = data.mean()
                # A traced width of one is a pointwise op in Inductor.
                single = x[b : b + 1] + 1
                out[p + 2] = single.sum()
                out[p + 3] = single.mean()
            return out

        x = torch.ones(6, device=DEVICE)
        _, result = code_and_output(reduce, (x,))
        torch.testing.assert_close(
            result.cpu(), torch.tensor([0.0, float("nan")] * 2), equal_nan=True
        )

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
