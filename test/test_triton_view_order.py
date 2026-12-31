"""Views and cats of literal dims that Triton holds in more lanes than they have elements.

The generated code runs in Triton's CPU interpreter.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch
from torch.utils._sympy.functions import FloorDiv

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.view_order import MOST_REGROUPED_LANES
from helion._compiler.view_order import Regrouped
from helion._compiler.view_order import order_of_views
from helion._compiler.view_order import regrouped_literals
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
from helion._utils import next_power_of_2
from helion._utils import triton_is_available
import helion.language as hl
from helion.language._rounded_ops import _div_rn
from helion.language.distributed_ops import wait_async_remote_copy
from helion.language.distributed_ops import wait_recv_async_remote_copy
from helion.language.distributed_ops import wait_send_async_remote_copy

pytestmark = [
    pytest.mark.cpu_only,
    # The kernels name their backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]


def _split_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = torch.stack([a, b, c, d, e, f])
        split = rows.reshape(2, 3, tile)
        merged = split.transpose(0, 1).reshape(6, tile)
        out[0, tile] = split.sum(0).amax(0)
        out[1, tile] = merged.sum(0)
        out[2, tile] = merged.reshape(2, 3, tile).amax(1).sum(0)
        large = (rows > 5).reshape(2, 3, tile)
        out[3, tile] = torch.where(large, 1.0, 0.0).sum(0).amax(0)
    return out


def _split_rows_expected(x: torch.Tensor) -> list[torch.Tensor]:
    split = x[:, :6].reshape(-1, 2, 3)
    merged = split.transpose(1, 2).reshape(-1, 2, 3)
    large = (split > 5).float()
    return [
        split.sum(1).amax(1),
        merged.sum((1, 2)),
        merged.amax(2).sum(1),
        large.sum(1).amax(1),
    ]


def _cat_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]])
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]])
        rows = torch.cat([upper, lower])
        out[0, tile] = rows.sum(0)
        out[1, tile] = rows.reshape(3, 2, tile).amax(1).sum(0)
        out[2, tile] = rows.reshape(2, 3, tile).amax(1).sum(0)
    return out


def _cat_rows_expected(x: torch.Tensor) -> list[torch.Tensor]:
    rows = x[:, :6]
    return [
        rows.sum(1),
        rows.reshape(-1, 3, 2).amax(2).sum(1),
        rows.reshape(-1, 2, 3).amax(2).sum(1),
    ]


def _split_between_other_dims(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, :], x[tile, :] * 2, x[tile, :] + 1
        rows = torch.stack([a, b, c, a * 3, b - c, c * 5], 1)
        split = rows.reshape(tile, 2, 3, a.size(1))
        out[0, tile] = split.sum(2).amax(1).sum(1)
        out[1, tile] = split.amax(2).sum(1).amax(1)
    return out


def _split_between_other_dims_expected(x: torch.Tensor) -> list[torch.Tensor]:
    a, b, c = x, x * 2, x + 1
    split = torch.stack([a, b, c, a * 3, b - c, c * 5], 1).reshape(len(x), 2, 3, -1)
    return [split.sum(2).amax(1).sum(1), split.amax(2).sum(1).amax(1)]


def _cat_as_many_rows_as_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]])
        both = torch.cat([rows, rows + 1])
        out[0, tile] = both.sum(0) + x[tile, :].amax(1)
    return out


def _cat_as_many_rows_as_columns_expected(x: torch.Tensor) -> list[torch.Tensor]:
    return [2 * x[:, :3].sum(1) + 3 + x.amax(1)]


def _split_rows_beside_their_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = torch.stack([a, b, c, d, e, f], 1)
        split = rows.reshape(tile, 2, 3)
        # A loop over the six rows would have the view inside.
        products = split[:, :, :, None] * rows[:, None, None, :]
        out[0, tile] = products.sum(3).sum(2).amax(1)
    return out


def _split_rows_beside_their_sum_expected(x: torch.Tensor) -> list[torch.Tensor]:
    rows = x[:, :6]
    return [(rows.reshape(-1, 2, 3).sum(2) * rows.sum(1, keepdim=True)).amax(1)]


def _split_half_tiles(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = torch.stack([a, b, c, d, e, f], 1)
        halves = (-rows.reshape(tile, 2, 3)).reshape(2 * tile.block_size, 3)
        out[0, tile] = halves.amax(1).reshape(tile, 2).sum(1)
        out[1, tile] = halves.reshape(tile, 6).amax(1)
    return out


def _split_half_tiles_expected(x: torch.Tensor) -> list[torch.Tensor]:
    rows = -x[:, :6]
    return [rows.reshape(-1, 2, 3).amax(2).sum(1), rows.amax(1)]


def _split_and_squeeze(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        row = x[tile, hl.arange(6)]
        split = row.reshape(tile, 1, 2, 1, 3)
        out[0, tile] = split.squeeze(1).squeeze(2).amax(2).sum(1)
        out[1, tile] = split.squeeze((1, 3)).sum(1).amax(1)
        out[2, tile] = split.squeeze().amax(2).sum(1)
    return out


def _split_and_squeeze_expected(x: torch.Tensor) -> list[torch.Tensor]:
    split = x[:, :6].reshape(-1, 2, 3)
    return [split.amax(2).sum(1), split.sum(1).amax(1), split.amax(2).sum(1)]


def _split_into_half_tiles(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        half = tile.block_size // 2
        largest = torch.stack([a, b, c, d, e, f], 1).reshape(half, 3, 4).amax(1)
        out[0, tile] = largest.reshape(tile, 2).sum(1)
        largest = torch.stack([a, b, c, d, e, f]).reshape(4, 3, half).amax(1)
        out[1, tile] = largest.reshape(2, tile).sum(0)
    return out


def _split_into_half_tiles_expected(x: torch.Tensor) -> list[torch.Tensor]:
    # Both views join elements of two rows of a tile.
    tiles = x[:, :6].reshape(-1, 4, 6)
    ahead = tiles.reshape(-1, 2, 3, 4).amax(2).reshape(-1, 2).sum(1)
    behind = tiles.transpose(1, 2).reshape(-1, 4, 3, 2).amax(2)
    return [ahead, behind.reshape(-1, 2, 4).sum(1).flatten()]


def _split_behind_a_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a = x[tile, :]
        rows = torch.stack([a, a * 2, a + 1, -a, a * 3, a - 4], 2)
        halves = rows.reshape(tile, a.size(1), 2, 3).amax(3)
        out[0, tile] = halves.sum(1).amax(1)
    return out


def _split_behind_a_slice_expected(x: torch.Tensor) -> list[torch.Tensor]:
    rows = torch.stack([x, x * 2, x + 1, -x, x * 3, x - 4], 2)
    return [rows.reshape(len(x), -1, 2, 3).amax(3).sum(1).amax(1)]


def _split_twelve_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c, d = x[tile, 0], x[tile, 1], x[tile, 2], x[tile, 3]
        rows = torch.stack([a, b, c, d, a * 2, -b, c + 1, d, a - 3, b, -c, d * 3])
        halves = rows.reshape(2, 3, 2 * tile.block_size).amax(1).sum(0)
        out[0, tile] = halves.reshape(2, tile).amax(0)
    return out


def _split_twelve_rows_expected(x: torch.Tensor) -> list[torch.Tensor]:
    a, b, c, d = x[:, :4].unbind(1)
    rows = torch.stack([a, b, c, d, a * 2, -b, c + 1, d, a - 3, b, -c, d * 3])
    return [rows.reshape(2, 3, 2, -1).amax(1).sum(0).amax(0)]


def _split_beside_an_unreduced_dim(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        row, more = x[tile, hl.arange(10)], x[tile, hl.arange(15)]
        rows = torch.stack([row, row * 2, row + 1, -row, row * 3, row - 4], 1)
        # Nothing reduces a dim of ten, but it has 16 lanes.
        split = rows.reshape(tile, 2, 3, 2, 5)
        out[0, tile] = split.amax(4).sum(3).amax(2).sum(1)
        # 15 have 16 lanes, and as 3 x 5 they have 4 x 8.
        both = torch.stack([more, more * 2, more + 1, -more, more * 3, more - 4], 2)
        split = both.reshape(tile, 3, 5, 2, 3)
        out[1, tile] = split.amax(4).sum(3).amax(2).sum(1)
    return out


def _split_beside_an_unreduced_dim_expected(x: torch.Tensor) -> list[torch.Tensor]:
    row = x[:, :10]
    rows = torch.stack([row, row * 2, row + 1, -row, row * 3, row - 4], 1)
    more = x[:, :15]
    both = torch.stack([more, more * 2, more + 1, -more, more * 3, more - 4], 2)
    splits = [rows.reshape(-1, 2, 3, 2, 5), both.reshape(-1, 3, 5, 2, 3)]
    return [split.amax(4).sum(3).amax(2).sum(1) for split in splits]


def _split_a_range(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([1, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        columns = hl.arange(15)
        pairs = torch.stack([x[tile, columns], -x[tile, columns]], 2)
        out[0, tile] = pairs.reshape(tile, 5, 6).amax(1).sum(1)
    return out


def _split_a_range_expected(x: torch.Tensor) -> list[torch.Tensor]:
    pairs = torch.stack([x[:, :15], -x[:, :15]], 2)
    return [pairs.reshape(-1, 5, 6).amax(1).sum(1)]


def _bound(kernel, x: torch.Tensor, **options):
    return helion.kernel(
        kernel, backend="triton", autotune_effort="none", **options
    )._bind_isolated((x,))


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("kernel", "expected"),
    [
        (_split_rows, _split_rows_expected),
        (_cat_rows, _cat_rows_expected),
        (_split_between_other_dims, _split_between_other_dims_expected),
        (_split_rows_beside_their_sum, _split_rows_beside_their_sum_expected),
        (_split_half_tiles, _split_half_tiles_expected),
        (_split_into_half_tiles, _split_into_half_tiles_expected),
        (_split_behind_a_slice, _split_behind_a_slice_expected),
        (_split_twelve_rows, _split_twelve_rows_expected),
        (_split_and_squeeze, _split_and_squeeze_expected),
        (_split_beside_an_unreduced_dim, _split_beside_an_unreduced_dim_expected),
        (_split_a_range, _split_a_range_expected),
        (_cat_as_many_rows_as_columns, _cat_as_many_rows_as_columns_expected),
    ],
)
def test_the_elements_keep_their_order(kernel, expected, tmp_path, monkeypatch) -> None:
    # (The cat of six rows is as long as a slice of six columns.)
    columns = 6 if kernel is _cat_as_many_rows_as_columns else 15
    x = (torch.arange(8 * columns) * 7 % 23 - 9).view(8, columns).float()
    bound = _bound(kernel, x, static_shapes=True)
    spec = bound.config_spec
    # The slot is that of a slice, which has a loop, or else of a dim that a view merges,
    # that is reduced where it is split, or that a view has split off, which have none.
    chunks = [None if loop.pinned else 4 for loop in spec.reduction_loops]
    slices = kernel in (_split_between_other_dims, _split_behind_a_slice)
    assert chunks == ([4] if slices else [None])
    config = spec.normalized_config(helion.Config(reduction_loops=[4] * len(chunks)))
    assert config.reduction_loops == chunks
    code = bound.to_code(config)
    assert "tl.split(" in code
    actual = interpret_triton_selection(code, (x,), tmp_path / "split.py", monkeypatch)
    torch.testing.assert_close(actual, torch.stack(expected(x)), rtol=0, atol=0)


def _split_beside_a_long_fill(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        fill = hl.full([tile, 2048], 1.0)
        rows = torch.stack([fill] * 6, 2).reshape(tile, 2048, 2, 3)
        out[tile] = rows.amax(1).amax(2).amax(1)
    return out


def _split_beside_a_slice_of_six(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        largest = rows.reshape(tile, 2, 3).amax(2).amax(1)
        out[tile] = largest + x[tile, :].amax(1)
    return out


def _split_rows_beside_their_largest(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        # Each chunk takes its own rows of the stack.
        largest = (rows * 2).amax(1)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_rows_added_up_40_times(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        # Each value reads the one before twice: 2^40 ways to the stack.
        for _ in hl.static_range(40):
            rows = rows * 0.5 + rows * 0.5
        largest = x[tile, :].amax(1)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_rows_of_a_loop_and_a_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        for step in range(3):
            rows = rows * 2 - step
        if x[0, 0] < 0:
            rows = rows + 1
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_the_means_of_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        columns = x[tile, hl.arange(4)]
        rows = torch.stack([columns, -columns, columns * 2] * 2, 1).mean(2)
        rows = rows.view(torch.int32).view(torch.float32)
        rows = torch.where(rows > 0, rows, 1.5)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_rows_that_a_while_loop_doubles(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        trips = hl.zeros([tile])
        while (trips < 2).any():
            rows = rows * 2
            trips = trips + 1
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_quotients(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        rows = _div_rn(rows, rows * 0 + 3)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_rows_with_sorted_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        a = x[tile, hl.arange(4)]
        rows = torch.stack([a, -a, a * 2, a + 1, a * 3, a - 4], 1)
        rows = torch.topk(torch.sort(rows, dim=2).values, 3, dim=2).values.sum(2)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_beside_six_other_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 3], x[tile, 4], x[tile, 5]
        largest = torch.stack([a, b, c, a * 2, b + 1, -c], 1).amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_six_columns_beside_six_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 3], x[tile, 4], x[tile, 5]
        largest = torch.stack([a, b, c, a * 2, b + 1, -c], 1).amax(1)
        columns = x[tile, hl.arange(6)]
        out[tile] = largest + columns.reshape(tile, 2, 3).amax(2).amax(1)
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("kernel", "length"),
    [
        (_split_beside_a_long_fill, 2048),
        (_split_beside_a_slice_of_six, 6),
        (_split_rows_beside_their_largest, 6),
        (_split_beside_six_other_rows, 6),
        (_split_rows_added_up_40_times, 6),
        (_split_rows_of_a_loop_and_a_branch, 6),
        (_split_the_means_of_rows, 6),
        (_split_rows_with_sorted_columns, 6),
        (_split_rows_that_a_while_loop_doubles, 6),
        (_split_quotients, 6),
        (_split_six_columns_beside_six_rows, 6),
    ],
)
def test_the_other_dims_of_a_view_keep_their_loops(
    kernel, length, tmp_path, monkeypatch
) -> None:
    # In one piece they could be too large for a block.
    x = (torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float()
    bound = _bound(kernel, x, static_shapes=True)
    spec = bound.config_spec
    chunks = [4 if loop.size_hint == length else None for loop in spec.reduction_loops]
    assert 4 in chunks
    config = spec.normalized_config(helion.Config(reduction_loops=chunks))
    assert config.reduction_loops == chunks
    code = bound.to_code(config)
    actual = interpret_triton_selection(code, (x,), tmp_path / "loop.py", monkeypatch)
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _split_sums_times_an_argument(x: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        sums = x[tile, hl.arange(6)].reshape(tile, 2, 3).sum(2)
        out[tile] = torch.add(sums * scale, sums, alpha=scale).sum(1)
    return out


def _split_sums_over_a_size(x: torch.Tensor, scale: float) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        sums = x[tile, hl.arange(6)].reshape(tile, 2, 3).sum(2)
        out[tile] = (sums / x.size(1) + scale).sum(1)
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    "kernel", [_split_sums_times_an_argument, _split_sums_over_a_size]
)
def test_numbers_between_the_sums_that_are_not_known(
    kernel, static_shapes, tmp_path, monkeypatch
) -> None:
    args = ((torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float(), 0.5)
    bound = helion.kernel(
        kernel, backend="triton", autotune_effort="none", static_shapes=static_shapes
    )._bind_isolated(args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.reshape(" in code and "tl.split(" not in code
    actual = interpret_triton_selection(code, args, tmp_path / "sums.py", monkeypatch)
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*args)
    torch.testing.assert_close(actual, expected)


def _split_sums_over_as_much_as_a_tensor_says(
    x: torch.Tensor, end: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = hl.zeros([tile])
        for part in hl.tile(end[0], block_size=4):
            a = x[tile, part]
            rows = torch.stack([a, -a, a * 2] * 2, 1).sum(2)
            split = rows.reshape(tile, 2, 3)
            largest = largest + rows.amax(1) + split.amax(2).sum(1)
        out[tile] = largest
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_a_view_of_sums_over_a_tile_of_unknown_length(tmp_path, monkeypatch) -> None:
    x = (torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float()
    kernel, args = _split_sums_over_as_much_as_a_tensor_says, (x, torch.tensor([6]))
    bound = helion.kernel(
        kernel, backend="triton", autotune_effort="none", static_shapes=True
    )._bind_isolated(args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.split(" in code
    actual = interpret_triton_selection(code, args, tmp_path / "sums.py", monkeypatch)
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _split_gelus(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        rows = torch.nn.functional.gelu(rows)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


def _split_joined_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        rows = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        first, second = hl.split(torch.stack([rows, rows * 2], 2))
        rows = hl.join(second, first).sum(2)
        out[tile] = largest + rows.reshape(tile, 2, 3).amax(2).amax(1)
    return out


@skipIfRefEager("reads the generated source")
@pytest.mark.parametrize("kernel", [_split_gelus, _split_joined_columns])
def test_functions_that_the_interpreter_lacks_keep_the_loop(kernel) -> None:
    bound = _bound(kernel, torch.zeros(8, 6), static_shapes=True)
    spec = bound.config_spec
    assert [loop.pinned for loop in spec.reduction_loops] == [False]
    config = spec.normalized_config(helion.Config(reduction_loops=[4]))
    # The view's own splits: ``hl.split`` is a ``tl.split``, too.
    assert "[_BLOCK_SIZE_0, 2, 2, 2]" in bound.to_code(config)


def _split_an_expanded_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        # In a loop over the slice of six, this has the lanes of a chunk.
        row = x[tile, 0][:, None].expand(-1, 6)
        split = torch.stack([row, -row], 1).reshape(tile, 4, 3)
        out[tile] = split.amax(2).sum(1) + x[tile, :].amax(1)
    return out


def _split_a_filled_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        row = hl.full([tile, 6], 2.0, dtype=x.dtype) * x[tile, 0][:, None]
        split = torch.stack([row, -row], 1).reshape(tile, 4, 3)
        out[tile] = split.amax(2).sum(1) + x[tile, :].amax(1)
    return out


def _split_a_row_at_filled_places(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8], dtype=x.dtype, device=x.device)
    for tile in hl.tile(8, block_size=4):
        a = x[tile.index]
        largest = torch.stack([a, a * 2, a + 1, -a, a * 3, a - 4], 1).amax(1)
        row = x[hl.full([tile, 6], 2, dtype=torch.int64) + 6 * tile.index[:, None]]
        split = torch.stack([row, -row], 1).reshape(tile, 4, 3)
        out[tile] = largest + split.amax(2).sum(1)
    return out


def _split_a_row_of_sorted_fills(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        a, b = x[tile, 0][:, None], x[tile, 1][:, None]
        pairs = torch.stack([a.expand(-1, 6), b.expand(-1, 6)], 2)
        row = torch.sort(pairs, dim=2).values
        split = torch.stack([row, -row], 1).reshape(tile, 4, 3, 2)
        out[tile] = largest + split.amax(3).amax(2).sum(1)
    return out


def _split_a_row_made_of_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        a = x[tile, hl.arange(4)]
        row = _read(torch.stack([a, -a, a * 2, a + 1, a * 3, a - 4], 1))
        out[tile] = largest + row.reshape(tile, 2, 3).amax(2).sum(1)
    return out


def _split_a_row_of_empty_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        row = torch.stack([x[tile, 6:]] * 6, 1).sum(2)
        split = torch.stack([row, -row], 1).reshape(tile, 4, 3)
        out[tile] = largest + split.amax(2).sum(1)
    return out


def _split_a_row_that_a_branch_fills(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        row = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        if x[0, 0] < 0:
            row = hl.full([tile, 6], 2.0, dtype=x.dtype) * x[tile, 0][:, None]
        out[tile] = largest + row.reshape(tile, 2, 3).amax(2).sum(1)
    return out


def _split_a_row_that_a_loop_adds_a_fill_to(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        largest = x[tile, :].amax(1)
        row = torch.stack([x[tile, 0], -x[tile, 1], x[tile, 2]] * 2, 1)
        fill = hl.full([tile, 6], 2.0, dtype=x.dtype) * x[tile, 0][:, None]
        for _ in range(3):
            row = row + fill
        out[tile] = largest + row.reshape(tile, 2, 3).amax(2).sum(1)
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    "kernel",
    [
        _split_an_expanded_row,
        _split_a_filled_row,
        _split_a_row_at_filled_places,
        _split_a_row_of_empty_sums,
        _split_a_row_of_sorted_fills,
        _split_a_row_that_a_branch_fills,
        _split_a_row_that_a_loop_adds_a_fill_to,
    ],
)
def test_a_split_dim_with_the_lanes_of_a_chunk_has_no_loop(
    kernel, tmp_path, monkeypatch
) -> None:
    x = (torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float()
    if kernel is _split_a_row_at_filled_places:
        x = x.flatten()
    bound = _bound(kernel, x, static_shapes=True)
    spec = bound.config_spec
    assert [loop.pinned for loop in spec.reduction_loops] == [True]
    config = spec.normalized_config(helion.Config(reduction_loops=[4]))
    code = bound.to_code(config)
    actual = interpret_triton_selection(code, (x,), tmp_path / "row.py", monkeypatch)
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    "reader",
    [
        lambda rows: torch.cat([rows, -rows * 2], 2).amax(2),
        lambda rows: rows.view_as(rows).amax(2),
        lambda rows: rows.sum(2) + torch.full_like(rows.sum(2), 2.0),
        lambda rows: rows.amax(2).unsqueeze(1).squeeze(1),
        lambda rows: rows.amax(2).unsqueeze(1).squeeze(),
        lambda rows: rows.amax(2).unsqueeze(1).squeeze((1, -1)),
        lambda rows: rows.sum(2, keepdim=True).sum(2),
        lambda rows: (rows - rows.sum(2, keepdim=True)).amax(2),
        lambda rows: rows.amax(2)[:, :, None].sum(2),
        lambda rows: rows.argmax(2).float(),
        lambda rows: rows.argmin(2).float(),
    ],
)
def test_a_split_dim_behind_an_op_that_prints_its_shape_has_no_loop(
    reader, tmp_path, monkeypatch
) -> None:
    # In a loop, each prints the six rows with the lanes of a chunk.
    monkeypatch.setitem(globals(), "_read", reader)
    x = (torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float()
    kernel = _split_a_row_made_of_columns
    bound = _bound(kernel, x, static_shapes=True)
    spec = bound.config_spec
    assert [loop.pinned for loop in spec.reduction_loops] == [True]
    code = bound.to_code(spec.normalized_config(helion.Config(reduction_loops=[4])))
    actual = interpret_triton_selection(code, (x,), tmp_path / "row.py", monkeypatch)
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _grow_ahead_of_a_group_that_shrinks(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile, 0]
        five = torch.stack([a, a * 2, a, a + 1, -a], 1)
        rows = torch.stack([torch.stack([five, five, five * 2], 1)] * 15, 1)
        largest = rows.reshape(tile, 3, 5, 15).amax(3).amax(2)
        out[tile] = largest.amax(1)
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_no_step_between_has_more_lanes_than_the_shapes(tmp_path, monkeypatch) -> None:
    x = torch.arange(8).float()[:, None]
    bound = _bound(_grow_ahead_of_a_group_that_shrinks, x, static_shapes=True)
    code = bound.to_code(bound.config_spec.default_config())
    actual = interpret_triton_selection(code, (x,), tmp_path / "big.py", monkeypatch)
    torch.testing.assert_close(actual, 4 * x[:, 0].clamp(min=0.5), rtol=0, atol=0)
    bound = _bound(
        _grow_ahead_of_a_group_that_shrinks, torch.zeros(2048, 1), static_shapes=True
    )
    config = bound.config_spec.normalized_config(helion.Config(block_sizes=[2048]))
    large = bound.to_code(config)
    # Both shapes have 2^20 lanes, the most that a block may have.
    lanes = [
        math.prod(size.value for size in node.args[1].elts[1:])
        for node in ast.walk(ast.parse(large))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "tl.reshape"
        and all(isinstance(size, ast.Constant) for size in node.args[1].elts[1:])
    ]
    assert "_BLOCK_SIZE_0 = tl.constexpr(2048)" in large
    assert lanes and max(lanes) == 512


def _read(rows: torch.Tensor, *factors: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("a test puts its reader here")


def _place_of_the_largest(rows: torch.Tensor) -> torch.Tensor:
    # A lane without an element holds a 0, the least number that a uint8 has.
    return (rows * rows).to(torch.uint8).argmax(1).to(torch.float32)


def _whole_numbers_of_the_sums(rows: torch.Tensor) -> torch.Tensor:
    return (rows * 0.375).sum(2).sum(1, dtype=torch.int32).to(torch.float32)


def _sums_in_fp16(rows: torch.Tensor) -> torch.Tensor:
    # Three elements add up to 56000 at most, and the first four lanes to 87500: an inf.
    return (rows * 3500).to(torch.float16).sum(2).sum(1).to(torch.float32)


def _sums_cast_to_fp16(rows: torch.Tensor) -> torch.Tensor:
    return (rows * 3500).sum(2).to(torch.float16).sum(1).to(torch.float32)


def _sums_cast_to_bf16(rows: torch.Tensor) -> torch.Tensor:
    return (rows * 100).sum(2).to(torch.bfloat16).sum(1).to(torch.float32)


def _sums_cast_to_float8(rows: torch.Tensor) -> torch.Tensor:
    # (torch knows no common type of a float8 and another.)
    return rows.sum(2).to(torch.float8_e4m3fn).to(torch.float32).sum(1)


def _wide_sums_beside_sums_in_fp16(rows: torch.Tensor) -> torch.Tensor:
    narrow = (rows * 3500).sum(2, dtype=torch.float16)
    return (rows.sum(2) + narrow).sum(1)


def _sums_in_bf16_cast_to_fp16(rows: torch.Tensor) -> torch.Tensor:
    sums = (rows * 3500).to(torch.bfloat16).sum(2)
    return sums.to(torch.float16).sum(1).to(torch.float32)


def _sums_that_wrap_cast_to_double(rows: torch.Tensor) -> torch.Tensor:
    return (rows * 2**27).sum(2, dtype=torch.int32).double().sum(1).float()


def _an_infinite_share(rows: torch.Tensor) -> torch.Tensor:
    sums = (rows * rows).sum(2)
    return torch.add(sums, sums, alpha=math.inf).sum(1)


def _sums_doubled_140_times(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    for _ in hl.static_range(140):
        sums = sums + sums
    return sums.sum(1)


def _largest_of_the_rows_and_their_sum(rows: torch.Tensor) -> torch.Tensor:
    largest = (rows * 2).reshape(rows.size(0), 6).amax(1)
    return largest + rows.sum(2).sum(1)


def _largest_of_the_rows_behind_three_views(rows: torch.Tensor) -> torch.Tensor:
    pairs = (rows * 2).reshape(rows.size(0), 3, 2)
    return (pairs + 0).reshape(rows.size(0), 6).amax(1) + rows.sum(2).sum(1)


def _largest_of_the_pairs_and_the_sum(rows: torch.Tensor) -> torch.Tensor:
    # Six rows as ``[3, 2]`` have each element in its lane, whatever is in between.
    pairs = (rows * 2).reshape(rows.size(0), 3, 2)
    return pairs.amax(2).sum(1) + rows.sum(2).sum(1)


def _largest_behind_a_new_dim(rows: torch.Tensor) -> torch.Tensor:
    six = rows.unsqueeze(1).reshape(rows.size(0), 6)
    return six.amax(1) + rows.sum(2).sum(1)


def _largest_of_the_scaled_rows(rows, first, _) -> torch.Tensor:
    # The factor is the same for all of the six.
    six = (rows * first[:, None]).reshape(rows.size(0), 6)
    return six.amax(1) + rows.sum(2).sum(1)


def _largest_of_the_pairs_of_the_halves_and_the_sum(rows: torch.Tensor) -> torch.Tensor:
    # As ``[2, 3]`` they have not.
    halves = rows.reshape(rows.size(0), 2, 3) * 2
    pairs = halves.reshape(rows.size(0), 3, 2)
    return pairs.amax(2).sum(1) + rows.sum(1) + halves.sum(2).sum(1)


def _largest_of_the_turned_rows_and_their_sum(rows: torch.Tensor) -> torch.Tensor:
    return rows.mT.reshape(rows.size(0), 6).amax(1) + rows.sum(2).sum(1)


def _largest_of_each_half_and_the_sum(rows: torch.Tensor) -> torch.Tensor:
    halves = (rows * 2).reshape(rows.size(0), 2, 3)
    return halves.amax(2).sum(1) + rows.sum(1)


def _largest_of_each_pair_and_the_sum(rows: torch.Tensor) -> torch.Tensor:
    pairs = (rows * 2).reshape(rows.size(0), 3, 2)
    return pairs.amax(2).sum(1) + rows.sum(1)


def _largest_of_the_rows_and_of_each_half(rows: torch.Tensor) -> torch.Tensor:
    largest = (rows * 2).reshape(rows.size(0), 6).amax(1)
    return largest + rows.amax(2).sum(1)


def _copies_of_the_sums(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    copies = torch.stack([sums, sums], 2).sum(2)
    more = rows.sum(2, keepdim=True).expand(-1, -1, 4).sum(2)
    other = sums.unsqueeze(1).expand(-1, 2, -1).sum(1)
    return (copies + more + other).sum(1)


def _copies_of_the_rows(rows: torch.Tensor) -> torch.Tensor:
    return rows[:, None].expand(-1, 2, -1, -1).sum(3).sum(2).sum(1)


def _sizes_of_rows_stacked_with_others(rows, _, others) -> torch.Tensor:
    others = torch.stack([others, others * 2, -others], 2)
    return torch.stack([rows, others], 3).sum(3).abs().sum(2).sum(1)


def _sums_of_as_many_copies_as_the_tile_is_long(rows: torch.Tensor) -> torch.Tensor:
    return rows.sum(2)[:, :, None].expand(-1, -1, rows.size(0)).sum(2).sum(1)


def _three_times_as_many_copies_as_the_tile_is_long(rows: torch.Tensor) -> torch.Tensor:
    return (_sums_of_as_many_copies_as_the_tile_is_long(rows) * 0) + (
        rows.sum(2)[:, :, None].expand(-1, -1, rows.size(0)).sum(2) * 3
    ).sum(1)


def _three_times_as_many_copies_in_one_row(rows: torch.Tensor) -> torch.Tensor:
    # The dim of the copies is merged with that of the sums on the way.
    count = rows.size(0)
    copies = rows.sum(2)[:, :, None].expand(-1, -1, count)
    row = copies.reshape(count, 2 * count) * 3
    return row.reshape(count, 2, count).sum(2).sum(1)


def _three_times_as_many_copies_beside_columns(rows: torch.Tensor) -> torch.Tensor:
    # The dim of the copies is merged with the four columns on the way.
    count = rows.size(0)
    copies = rows.sum(3).squeeze(1)[:, :, :, None].expand(-1, -1, -1, count)
    row = copies.reshape(count, 2, 4 * count) * 3
    return row.reshape(count, 2, 4, count).sum(3).sum(2).sum(1)


def _three_times_as_many_copies_in_a_dim_of_one(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(3)
    return (sums.expand(-1, rows.size(0), -1, -1) * 3).sum(1).sum(1).sum(1)


def _three_times_as_many_copies_by_an_addition(rows: torch.Tensor) -> torch.Tensor:
    # ``[tile, 1, 2, 4] + [1, tile, 1, 1]``
    others = rows.sum(3).sum(3).sum(2).squeeze(1)
    more = rows.sum(3) + others[None, :, None, None]
    return (more * 3).sum(1).sum(1).sum(1)


def _three_times_the_sums_under_a_new_shape(rows: torch.Tensor) -> torch.Tensor:
    # The slice is as long as in the view, so its elements are no copies.
    sums = rows.sum(2).unsqueeze(1).squeeze(1)
    return (sums * 3).sum(2).sum(1)


def _sums_beside_the_tile_and_the_columns(rows: torch.Tensor) -> torch.Tensor:
    # The -1 reads the size of the partial sums.
    sums = rows.sum(3).squeeze(1).permute(1, 0, 2)
    return sums.reshape(2, -1).sum(1).sum(0)[None]


def _sums_in_a_dim_of_their_own(rows: torch.Tensor) -> torch.Tensor:
    two = (hl.arange(1) + 2)[:, None, None]
    return (rows.sum(2) * two).sum(2).sum(1).sum(0)[None]


def _weighted_copies_of_the_sums_as_one_row(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    eight = torch.stack([sums, sums], 1).reshape(rows.size(0), 8)
    return (eight * (hl.arange(8) + 1)).sum(1)


def _weighted_sums_as_two_rows(rows: torch.Tensor) -> torch.Tensor:
    pairs = rows.sum(2).reshape(rows.size(0), 2, 2)
    return (pairs * (hl.arange(2) + 1)[None, None, :]).sum(2).sum(1)


def _weighted_sums_beside_their_copies(rows: torch.Tensor) -> torch.Tensor:
    copies = rows.sum(2)[:, :, None].expand(-1, -1, 2)
    weights = (hl.arange(2) + 1)[None, :, None]
    return (torch.cat([copies, copies * 2], 2) * weights).sum(2).sum(1)


def _sums_in_a_row_with_their_doubles(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    return torch.cat([sums, sums * 2], 1).sum(1)


def _sums_as_two_rows_and_as_one(rows: torch.Tensor) -> torch.Tensor:
    # Six in eight lanes, and as [2, 3] in 2 x 4
    sums = rows.sum(2)
    return sums.reshape(rows.size(0), 2, 3).sum(2).sum(1) + sums.sum(1)


def _sums_of_copies_as_two_rows(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    return torch.stack([sums, sums], 1).reshape(rows.size(0), 6).sum(1)


def _rows_and_then_sums_added_again(rows: torch.Tensor) -> torch.Tensor:
    more = rows
    for _ in hl.static_range(2):
        more = more + rows * 2
    sums = total = more.sum(2)
    for _ in hl.static_range(2):
        total = total + sums * 2
    return total.sum(1)


def _sums_in_bf16_and_then_in_fp16(rows: torch.Tensor) -> torch.Tensor:
    return rows.to(torch.bfloat16).sum(2).to(torch.float16).sum(1).float()


def _sums_in_bf16_as_a_sum_in_fp16(rows: torch.Tensor) -> torch.Tensor:
    return rows.to(torch.bfloat16).sum(2).sum(1, dtype=torch.float16).float()


def _sums_of_many_copies(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.sum(2)
    for _ in hl.static_range(12):
        sums = sums.unsqueeze(2).expand(-1, -1, 1024).sum(2)
    return (sums * 128.0).sum(1)


def _largest_of_copies_of_the_rows(rows: torch.Tensor) -> torch.Tensor:
    # Twelve elements in a dim of the view: not the six rows again
    twice = rows.reshape(rows.size(0), 2, 1, 3).expand(-1, -1, 2, -1) * 2
    return twice.reshape(rows.size(0), 2, 6).amax(2).sum(1) + rows.sum(2).sum(1)


def _sums_with_dims_of_one_element(rows: torch.Tensor) -> torch.Tensor:
    sums = rows.reshape(rows.size(0), 1, 2, 3).sum(3)
    sums = sums.reshape(rows.size(0), 2, 1).unsqueeze(1).squeeze(3).squeeze(1)
    return sums.sum(1)


def _larger_of_the_sums_and_their_doubles(rows: torch.Tensor) -> torch.Tensor:
    return torch.stack([rows.sum(2), rows.sum(2) * 2], 2).amax(2).sum(1)


def _sums_stacked_with_others(rows, _, others) -> torch.Tensor:
    return torch.stack([rows.sum(2), others], 2).sum(2).sum(1)


def _rows_stacked_with_others(rows, _, others) -> torch.Tensor:
    pairs = others[:, :, None].expand(-1, -1, 3)
    return torch.stack([rows, pairs], 3).sum(3).sum(2).sum(1)


def _sums_where_a_row_says_so(rows, first, _) -> torch.Tensor:
    return torch.where(first > 0, rows.sum(2), 1.0).sum(1)


def _sums_where_a_group_says_so(rows, _, others) -> torch.Tensor:
    return torch.where(others > 0, rows.sum(2), 1.0).sum(1)


def _sums_that_wrap(rows: torch.Tensor) -> torch.Tensor:
    # In int64, a multiple of 2**32 more or less for each partial sum that wraps
    return (rows * 2**27).sum(2, dtype=torch.int32).sum(1).to(torch.float32)


def _merge_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]], 1)
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]], 1)
        out[tile] = _read(torch.stack([upper, lower], 1).reshape(tile, 6))
    return out


def _merge_weighted_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]], 1)
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]], 1)
        rows = torch.stack([upper, lower], 1).reshape(tile, 6)
        out[tile] = _read(rows * x[tile, hl.arange(6)])
    return out


def _split_rows_once(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        out[tile] = _read(torch.stack([a, b, c, d, e, f], 1).reshape(tile, 2, 3))
    return out


def _split_rows_with_a_new_dim(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = x[tile, hl.arange(6)].reshape(tile, 2, 3)
        out[tile] = _read(rows[:, :, None].sum(3).sum(2).sum(1))
    return out


def _split_rows_under_new_names(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = x[tile, hl.arange(6)].reshape(tile, 2, 3)
        more = rows
        for _ in hl.static_range(2):
            more = more + rows
        out[tile] = _read(more.sum(2).sum(1))
    return out


def _split_rows_of_a_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a = x[tile, :]
        rows = torch.stack([a, a * 2, -a, a * 4, a * 3, a], 1)
        out[tile] = _read(rows.reshape(tile, 2, 3, -1))
    return out


def _split_rows_and_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a = x[tile, hl.arange(6)]
        rows = torch.stack([a, a * 2, -a, a * 4, a * 3, a], 1)
        out[tile] = _read(rows.reshape(tile, 2, 3, 2, 3))
    return out


def _nine_rows_as_three(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = torch.stack([a, b, c, d, e, f, a * 2, b * 3, -c], 1)
        out[tile] = _read(rows.reshape(tile, 3, 3))
    return out


def _twelve_rows_as_four(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = [a, b, c, d, e, f, a * 2, b * 2, c * 2, d * 2, e * 2, f * 2]
        out[tile] = _read(torch.stack(rows, 1).reshape(tile, 4, 3))
    return out


def _eighteen_rows_as_six(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = [a, b, c, d, e, f, a * 2, b * 2, c * 2, d * 2, e * 2, f * 2]
        rows += [a * 3, b * 3, c * 3, d * 3, e * 3, f * 3]
        out[tile] = _read(torch.stack(rows, 1).reshape(tile, 6, 3))
    return out


def _split_and_merge_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        pairs = _read(torch.stack([a, b, c, d, e, f], 1).reshape(tile, 2, 3).sum(2))
        upper, lower = torch.stack([a, b, c], 1), torch.stack([d, e, f], 1)
        merged = torch.stack([upper, lower], 1).reshape(tile, 6)
        out[tile] = pairs + merged.sum(1)
    return out


def _split_rows_beside_factors(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, 0], x[tile, 1], x[tile, 2]
        d, e, f = x[tile, 3], x[tile, 4], x[tile, 5]
        rows = torch.stack([a, b, c, d, e, f], 1).reshape(tile, 2, 3)
        out[tile] = _read(rows, a[:, None], torch.stack([b, c], 1))
    return out


def _split_rows_of_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a = x[tile, hl.arange(4)]
        rows = torch.stack([a, a * 2, -a, a * 4, a * 3, a], 1)
        out[tile] = _read(rows.reshape(tile, 1, 2, 3, 4))
    return out


def _two_rows_as_three(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]], 1)
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]], 1)
        # The last of the six is in lane 6 of 2 x 4, which is row 3 of 4 x 2.
        out[tile] = _read(torch.stack([upper, lower], 1).reshape(tile, 3, 2))
    return out


def _two_rows_as_halves(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]])
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]])
        # The 2 of the result is in a dim with the tile, which no sum here takes.
        halves = torch.stack([upper, lower]).reshape(3, 2 * tile.block_size)
        out[tile] = _read(halves).reshape(2, tile).amax(0)
    return out


def _two_tiles_in_a_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = x[tile, hl.arange(6)]
        pairs = _read(rows.reshape(tile.block_size // 2, 12))
        out[tile] = pairs[:, None].expand(-1, 2).reshape(tile)
    return out


def _merge_more_lanes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = x[tile, hl.arange(5)]
        # 3 x 5 have 4 x 8 lanes, and 15 have 16.
        out[tile] = _read(torch.stack([rows, rows * 2, -rows], 1).reshape(tile, 15))
    return out


def _merge_beside_as_many(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        row = x[tile, hl.arange(6)]
        split = torch.stack([row[:, None, :], row[:, None, :] * 2, -row[:, None, :]], 2)
        both = torch.stack([split, split * 3], 1).reshape(tile, 6, 6)
        out[tile] = both.sum(2).amax(1) + _read(row)
    return out


@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("kernel", "reader", "in_order"),
    # A reader each for what may and what may not stand ahead of the sums, between them
    # and beside them, and a view each for which sum may be the first one.
    [
        (_merge_rows, lambda rows: rows.sum(1), False),
        (_merge_rows, lambda rows: rows.sum(1) + (rows * 2).abs().mean(1), False),
        (_merge_rows, lambda rows: (rows + 1).sum(1), True),
        (_merge_rows, lambda rows: rows.sum(1) + rows.amax(1), True),
        (_merge_weighted_rows, lambda rows: rows.sum(1), True),
        (_merge_rows, _place_of_the_largest, True),
        (_merge_rows, lambda rows: torch.tril(rows).sum(1), True),
        (_merge_rows, lambda rows: rows.sum(0, keepdim=True).amax(1), True),
        (_split_rows_once, lambda rows: rows.sum(2).sum(1), False),
        (_split_rows_once, lambda rows: (rows * rows).sum((1, 2)), False),
        (_split_rows_once, lambda rows: rows.sum(2, True).sum(1).sum(1), False),
        (_split_rows_once, lambda rows: rows.mean(2).mean(1), False),
        (_split_rows_once, lambda rows: (rows * rows + rows).sum((1, 2)), False),
        (_split_rows_once, lambda rows: rows.sum(2).double().sum(1).float(), False),
        (_split_rows_once, lambda rows: rows.sum(2).sum(1) + rows.sum(2).amax(1), True),
        (_split_rows_once, lambda rows: (-rows.sum(2) / 4).sum(1), False),
        (_split_rows_once, lambda rows: (rows > 0).sum((1, 2)).float(), True),
        (_split_rows_once, lambda rows: rows.sum(1).sum(1), True),
        (_split_rows_once, _whole_numbers_of_the_sums, True),
        (_split_rows_once, _sums_in_fp16, True),
        (_split_rows_once, _sums_cast_to_fp16, True),
        (_split_rows_once, _sums_cast_to_bf16, True),
        (_split_rows_once, _sums_cast_to_float8, True),
        (_split_rows_once, _sums_that_wrap, True),
        (_split_rows_once, _sums_that_wrap_cast_to_double, True),
        (_split_rows_once, _wide_sums_beside_sums_in_fp16, True),
        (_split_rows_once, _sums_in_bf16_cast_to_fp16, True),
        (_split_rows_once, _an_infinite_share, True),
        (
            _split_rows_once,
            lambda rows: (rows.sum(2) * 0.4).long().sum(1).float(),
            True,
        ),
        (_split_rows_once, lambda rows: rows.bfloat16().sum(2).sum(1).float(), False),
        (_split_rows_once, lambda rows: rows.int().sum((1, 2)).float(), False),
        (_split_rows_once, lambda rows: (2 - rows.sum(2)).sum(1), False),
        (_split_rows_once, lambda rows: (rows.sum(2) + rows.sum(2) * 2).sum(1), False),
        (_split_rows_once, lambda rows: (rows.sum(2, True) + rows).sum((1, 2)), True),
        (_split_rows_once, lambda rows: (rows.sum(2) / 0.0).sum(1), True),
        (_split_rows_once, lambda rows: (rows.sum(2) / 1e-310).sum(1), True),
        (_split_rows_once, lambda rows: (rows.sum(2) * 1e39).sum(1), True),
        (_split_rows_once, lambda rows: (rows.sum(2) * 1e38 * 10).sum(1), True),
        (_split_rows_once, lambda rows: (rows.sum(2) * 1e-45 * 1e45).sum(1), True),
        (_split_rows_once, lambda rows: (rows.sum(2) * 0.0).sum(1), False),
        (_split_rows_once, _sums_doubled_140_times, True),
        (_split_rows_once, lambda rows: rows.transpose(1, 2).sum(1).sum(1), False),
        (_split_rows_once, lambda rows: rows.transpose(1, 2).sum(2).sum(1), True),
        (_split_rows_once, lambda rows: rows.sum(2).transpose(0, 1).sum(0), False),
        # A view back to the six rows, whose elements are in their lanes again
        (_split_rows_once, _largest_of_the_rows_and_their_sum, False),
        (_split_rows_once, _largest_of_the_rows_and_of_each_half, True),
        (_split_rows_once, _largest_of_the_rows_behind_three_views, False),
        (_split_rows_once, _largest_of_the_pairs_and_the_sum, False),
        (_split_rows_once, _largest_behind_a_new_dim, False),
        (_split_rows_beside_factors, _largest_of_the_scaled_rows, False),
        (_merge_rows, _largest_of_the_pairs_of_the_halves_and_the_sum, True),
        (_split_rows_once, _largest_of_the_turned_rows_and_their_sum, True),
        (_merge_rows, _largest_of_each_half_and_the_sum, False),
        (_merge_rows, _largest_of_each_pair_and_the_sum, True),
        (_split_rows_beside_factors, lambda v, w, _: (v.sum(2) * w).sum(1), False),
        (_split_rows_beside_factors, lambda v, w, _: (w * v.sum(2)).sum(1), False),
        (
            _split_rows_beside_factors,
            lambda v, w, _: (v.sum(2) / (w + 20)).sum(1),
            False,
        ),
        (
            _split_rows_beside_factors,
            lambda v, w, _: (w / (v.sum(2) + 99)).sum(1),
            True,
        ),
        (_split_rows_beside_factors, lambda v, _, w: (v.sum(2) * w).sum(1), True),
        # Dims that are added, taken out or moved on the way
        (_split_rows_once, _copies_of_the_sums, False),
        # (The mask ahead of the first sum leaves out elements.)
        (_split_rows_once, _copies_of_the_rows, True),
        (_split_rows_once, _sums_with_dims_of_one_element, False),
        (_split_rows_once, lambda rows: rows.sum(2).clone().sum(1), False),
        (_split_rows_once, _sums_of_many_copies, True),
        (_split_rows_once, _largest_of_copies_of_the_rows, True),
        (_split_rows_with_a_new_dim, lambda sums: sums, False),
        (
            _twelve_rows_as_four,
            lambda v: -v.sum(2).expand(2, -1, -1).sum(0).sum(1),
            False,
        ),
        (_split_rows_beside_factors, _sizes_of_rows_stacked_with_others, True),
        (_nine_rows_as_three, lambda rows: (rows + rows.mT).sum(2).sum(1), True),
        (_split_rows_and_columns, lambda z: z.sum(2).sum(1).amax(2).sum(1), True),
        (_split_rows_once, _sums_in_a_dim_of_their_own, False),
        (_split_rows_once, _sums_of_as_many_copies_as_the_tile_is_long, False),
        (_split_rows_once, _three_times_as_many_copies_as_the_tile_is_long, True),
        (_split_rows_once, _three_times_as_many_copies_in_one_row, True),
        (_split_rows_of_columns, _three_times_as_many_copies_beside_columns, True),
        (_split_rows_of_columns, _three_times_as_many_copies_in_a_dim_of_one, True),
        (_split_rows_of_columns, _three_times_as_many_copies_by_an_addition, True),
        (_split_rows_of_a_slice, lambda z: (z.sum(2) * 3).sum(2).sum(1), False),
        (_split_rows_of_a_slice, _three_times_the_sums_under_a_new_shape, False),
        (_split_rows_once, lambda rows: hl.cumsum(rows.sum(2), dim=1).sum(1), True),
        (_split_rows_of_a_slice, lambda z: z.sum(2).sum(2).sum(1), False),
        (_split_rows_under_new_names, lambda sums: sums, False),
        (_split_rows_once, lambda rows: hl.cumsum(rows, dim=2).sum(2).sum(1), True),
        # Partial sums that a view or a cat puts elsewhere
        (_twelve_rows_as_four, _weighted_copies_of_the_sums_as_one_row, True),
        (_twelve_rows_as_four, _weighted_sums_as_two_rows, True),
        (_split_rows_once, _weighted_sums_beside_their_copies, True),
        (_split_rows_once, _sums_in_a_row_with_their_doubles, False),
        (_split_rows_of_columns, lambda z: z.sum(3).reshape(-1, 8).sum(1), False),
        (_split_rows_of_columns, _sums_beside_the_tile_and_the_columns, False),
        # (The mask of the six leaves out the last one, which is in lane 6.)
        (_nine_rows_as_three, _sums_of_copies_as_two_rows, True),
        (_eighteen_rows_as_six, _sums_as_two_rows_and_as_one, True),
        (_split_rows_once, lambda rows: rows.sum(2).reshape(-1).amax(0)[None], True),
        (_split_rows_once, _larger_of_the_sums_and_their_doubles, True),
        (_split_rows_beside_factors, _sums_stacked_with_others, False),
        (_split_rows_beside_factors, _rows_stacked_with_others, True),
        (_split_rows_once, lambda v: v[:, :, None].sum(3).sum(2).sum(1), False),
        (_split_rows_of_columns, lambda z: z.mean(1).sum(2).sum(1).sum(1), True),
        (_split_rows_of_columns, lambda z: z.sum(3).sum(1).sum((1, 2)), False),
        (_split_rows_beside_factors, _sums_where_a_row_says_so, False),
        (_split_rows_beside_factors, _sums_where_a_group_says_so, True),
        (_split_rows_once, lambda v: (v.sum(2) * (hl.arange(2) + 1)).sum(1), True),
        (_split_rows_once, _rows_and_then_sums_added_again, False),
        (_split_rows_once, lambda v: (v.sum(1) / 3).sum(1), True),
        (_split_rows_once, _sums_in_bf16_and_then_in_fp16, True),
        (_split_rows_once, _sums_in_bf16_as_a_sum_in_fp16, True),
        (_split_rows_once, lambda rows: (rows.int().sum(2) * 3).sum(1).float(), False),
        (_split_rows_once, lambda rows: (rows.sum(2) * math.inf).sum(1), True),
        # The mean takes out the 1, so that the 4 comes in the place of the 3.
        (_split_rows_of_columns, lambda z: z.sum(3).mean(1).sum(2).amax(1), True),
        (_split_rows_of_columns, lambda z: z.sum(3).sum(2).amax((1, 2)), False),
        (_split_rows_once, lambda rows: (rows + 1).sum(2).sum(1), True),
        (_split_rows_once, lambda rows: rows.sum(2).relu().sum(1), True),
        (_split_rows_once, lambda rows: rows.sum(2).amax(1), True),
        (_split_rows_once, lambda rows: rows.amax(2).sum(1), True),
        (_two_rows_as_three, lambda rows: rows.sum(2).sum(1), True),
        (_two_rows_as_three, lambda rows: rows.sum(1).sum(1), False),
        (_two_rows_as_three, lambda rows: rows.sum(1, True).sum(2).sum(1), False),
        (_two_rows_as_halves, lambda rows: rows.sum(0), True),
        (_two_tiles_in_a_row, lambda rows: rows.sum(1), False),
        (_two_tiles_in_a_row, lambda rows: rows.amax(1), True),
        (_merge_more_lanes, lambda rows: rows.sum(1), True),
        (_split_and_merge_rows, lambda rows: rows.amax(1), True),
        (_split_and_merge_rows, lambda rows: rows.sum(1), False),
        (_merge_beside_as_many, lambda rows: rows.sum(1), True),
    ],
)
def test_rows_that_are_only_added_up_stay_in_their_lanes(
    kernel, reader, in_order, tmp_path, monkeypatch
) -> None:
    monkeypatch.setitem(globals(), "_read", reader)
    x = (torch.arange(8 * 6) * 7 % 23 - 9).view(8, 6).float()
    expected = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(x)
    bound = _bound(kernel, x, static_shapes=True)
    code = bound.to_code(bound.config_spec.default_config())
    assert ("tl.split(" in code) == in_order
    actual = interpret_triton_selection(code, (x,), tmp_path / "merged.py", monkeypatch)
    torch.testing.assert_close(actual, expected, equal_nan=True)


def _split_rows_in_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        columns = [
            x[tile, 0],
            x[tile, 1],
            x[tile, 2],
            x[tile, 3],
            x[tile, 4],
            x[tile, 5],
        ]
        rows = torch.stack(columns, 1).reshape(tile, 2, 3)
        out[tile] = rows.flip(2).sum(2).sum(1)
    return out


@skipIfRefEager("reads the device IR")
def test_a_function_that_moves_elements_needs_them_in_order() -> None:
    # Nothing lowers the flip yet, and no mask of the compiler follows it.
    bound = _bound(_split_rows_in_reverse, torch.zeros(8, 6), static_shapes=True)
    assert bound.env.views_in_order


def _rows_of_a_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a = x[tile, :]
        rows = torch.stack([a, a * 2], 2).reshape(tile, 2, a.size(1))
        out[tile] = rows.amax(2).sum(1)
    return out


def _rows_of_a_slice_beside_others(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        a, b, c = x[tile, :], x[tile, 0], x[tile, 1]
        rows = torch.stack([a, a * 2], 2).reshape(tile, 2, a.size(1))
        split = torch.stack([b, c, b + c, b, c, b], 1).reshape(tile, 2, 3)
        out[tile] = rows.amax(2).sum(1) + split.amax(2).sum(1)
    return out


def _many_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        rows = torch.stack([x[tile, 0]] * 150, 1)
        out[tile] = rows.reshape(tile, 2, 75).amax(2).sum(1)
    return out


@skipIfRefEager("reads the generated source")
@pytest.mark.parametrize(
    "kernel", [_rows_of_a_slice, _rows_of_a_slice_beside_others, _many_rows]
)
def test_all_views_of_a_kernel_or_none_put_the_elements_in_order(kernel) -> None:
    # KNOWN_GAPS.md, view-of-a-slice-in-the-order-of-its-lanes
    bound = _bound(kernel, torch.zeros(8, 12), static_shapes=True)
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.reshape(" in code and "tl.split(" not in code


def _split_rows_in_one_of_two_loops(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = x[tile, hl.arange(6)].reshape(tile, 2, 3).amax(2).sum(1)
    for tile in hl.tile(x.size(0), block_size=4):
        out[1, tile] = x[tile, 0] * 2
    return out


def _split_rows_ahead_of_a_barrier(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = x[tile, hl.arange(6)].reshape(tile, 2, 3).amax(2).sum(1)
    hl.barrier()
    return out


def _split_rows_behind_a_barrier(x: torch.Tensor) -> torch.Tensor:
    twice = torch.empty_like(x)
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        twice[tile, :] = x[tile, :] * 2
    hl.barrier()
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = twice[tile, hl.arange(6)].reshape(tile, 2, 3).amax(2).sum(1)
    return out


@skipIfRefEager("reads the generated source")
@pytest.mark.parametrize(
    ("kernel", "in_order"),
    [
        (_split_rows_in_one_of_two_loops, True),
        (_split_rows_behind_a_barrier, False),
        (_split_rows_ahead_of_a_barrier, False),
    ],
)
def test_root_loops_that_wait_keep_the_order_of_the_lanes(kernel, in_order) -> None:
    # KNOWN_GAPS.md, view-in-root-loops-that-wait-for-each-other
    bound = _bound(kernel, torch.zeros(8, 12), static_shapes=True)
    code = bound.to_code(bound.config_spec.default_config())
    assert "tl.reshape(" in code and ("tl.split(" in code) == in_order
    # A saved config with a loop over a dim of the view keeps it only there.
    pinned = any(loop.pinned for loop in bound.config_spec.reduction_loops)
    assert pinned == in_order


def _sum_and_largest_of_a_cat(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        upper = torch.stack([x[tile, 0], x[tile, 1], x[tile, 2]])
        lower = torch.stack([x[tile, 3], x[tile, 4], x[tile, 5]])
        rows = torch.cat([upper, lower], 0)
        out[tile] = rows.sum(0) + rows.amax(0)
    return out


@skipIfRefEager("reads the config space")
def test_a_dim_without_a_loop_offers_nothing_for_one() -> None:
    # Its two reductions would fuse in a loop that no config can roll.
    overrides = {"reduction_loops": [None]}
    bound = _bound(
        _sum_and_largest_of_a_cat,
        torch.zeros(8, 6),
        static_shapes=True,
        autotune_config_overrides=overrides,
    )
    (loop,) = bound.config_spec.reduction_loops
    assert loop.pinned and not loop.override_persistent
    assert not bound.config_spec.reduction_fusion_available


def _store_beside_a_view(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, total = torch.empty_like(x), x.new_empty([x.size(0)])
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile, :] = x[tile, :] * 2
        total[tile] = x[tile, hl.arange(6)].reshape(tile, 2, 3).amax(2).sum(1)
    return out, total


@skipIfRefEager("reads the generated source")
def test_a_store_that_is_split_along_a_slice_beside_a_view() -> None:
    kernel = helion.kernel(
        _store_beside_a_view,
        backend="triton",
        static_shapes=True,
        autotune_effort="none",
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.zeros(8, 64),))
        spec = bound.config_spec
        indexing = ["tensor_descriptor"] * spec.indexing.length
        config = helion.Config(indexing=indexing, epilogue_subtile=2)
        code = bound.to_code(spec.normalized_config(config))
    # Two halves of 32 columns, and the eight lanes of the six elements of the view
    assert "out_desc.store([tl.cast(offset_0, tl.int32), tl.cast(32, tl.int32)]" in code
    assert "[_BLOCK_SIZE_0, 2, 2, 2]" in code


def _held(shape: tuple[int, ...]) -> torch.Tensor:
    """The numbers of the elements of ``shape`` in the lanes that hold them, else -1."""
    lanes = torch.full([next_power_of_2(size) for size in shape], -1)
    lanes[tuple(map(slice, shape))] = torch.arange(math.prod(shape)).view(shape)
    return lanes.flatten()


def _shapes(count: int) -> list[tuple[int, ...]]:
    sizes = [size for size in range(1, count + 1) if count % size == 0]
    return [
        shape
        for rank in (1, 2, 3)
        for shape in itertools.product(sizes, repeat=rank)
        if math.prod(shape) == count
    ]


def test_every_lane_takes_its_element() -> None:
    # Every pair of shapes of up to three dims and 24 elements.
    tile, row = sympy.Symbol("tile", integer=True), sympy.Symbol("row", integer=True)
    env = SimpleNamespace(
        known_equal=operator.eq,
        get_block_id={tile: 0, row: 1}.get,
        block_sizes=[SimpleNamespace(reduction=False), SimpleNamespace(reduction=True)],
        backend=SimpleNamespace(static_rdim_size=next_power_of_2),
    )

    def groups(source, result) -> list[tuple] | None:
        found = regrouped_literals(source, result)
        return found if found is None else [(g.source, g.result) for g in found]

    with patch.object(CompileEnvironment, "current", return_value=env):
        for count in range(1, 25):
            for source, result in itertools.product(_shapes(count), repeat=2):
                before, after = _held(source), _held(result)
                in_order = len(before) == len(after) and bool(
                    ((before == after) | (after < 0)).all()
                )
                assert (not groups(source, result)) == in_order, (source, result)
                everything = range(len(source)), range(len(result))
                group = Regrouped(*everything, [], [*source], [*result], [])
                lanes = group.lanes()
                assert group.held() == (len(before), len(after))
                # A lane without an element takes one without an element, if there is any.
                assert before[lanes][after >= 0].equal(after[after >= 0])
                spare = before[lanes][after < 0]
                assert before.min() >= 0 or (spare < 0).all(), (source, result)

        # A tile stays where it is, also where a view splits it or merges a part into it.
        assert groups([tile, 6], [tile, 2, 3]) == [([6], [2, 3])]
        assert groups([tile, 6], [2 * tile, 3]) == [([6], [2, 3])]
        assert groups([4 * tile, 3], [2 * tile, 6]) == [([4, 3], [2, 6])]
        assert groups([6, tile], [2, 3 * tile]) == [([6], [2, 3])]
        split = [6, tile // 4, 4, 3, 2]
        assert groups([2, 3, tile, 6], split) == [([2, 3], [6])]
        # The last dims are found ahead of those between.
        split = [tile // 4, 4, 2, 3, 2, 5]
        assert groups([tile, 6, 10], split) == [([6], [2, 3]), ([10], [2, 5])]
        # Sizes that are computed: ``rows.reshape(tile, -1, 3)``
        assert groups([tile, 6], [tile, sympy.Integer(2), 3]) == [([6], [2, 3])]
        # Parts of a tile, as parts of the same size
        for half in (FloorDiv(tile, 2), tile / 2):
            assert groups([tile, 6], [half, 3, 4]) == [([2, 6], [3, 4])]
            assert groups([6, tile], [4, 3, half]) == [([6, 2], [4, 3])]
            assert groups([half, 12], [tile, 6]) == [([12], [2, 6])]
            assert groups([3, half, 4], [3, tile, 2]) == []
        # With a tile of 16, 2 * (tile // 6) is 4, and tile // 3 is 5.
        sixth = FloorDiv(tile, 6)
        (part,) = regrouped_literals([2 * sixth, 6], [4 * sixth, 3])
        assert part[2:] == ([sixth], [2, 6], [4, 3], [])
        # As many elements at some sizes only: 60 with a tile of 16
        assert groups([2 * FloorDiv(tile, 3), 6], [10 * sixth, 3]) is None
        # With a tile of 16 this is [2, 2, 16] as [16, 2, 2], which moves nothing.
        assert groups([sixth, 2, tile], [tile, 2, sixth]) == []
        assert groups([sixth, 6, tile], [tile, 6, sixth]) is None
        # A tile that is first in one shape and last in the other
        assert groups([tile, 6], [3, 2 * tile]) is None
        # A slice may stand ahead, but not behind: its spare lanes would be in between.
        assert groups([row, 6], [2 * row, 3]) == [([6], [2, 3])]
        assert groups([6, row], [2, 3 * row]) is None
        # A slice of seven, 3 x 14 as 7 x 6: a half of it is no whole number.
        assert groups([FloorDiv(row, 2), 14], [row, 6]) is None
        # A tile or a slice between the others
        assert groups([2, tile, 3], [2 * tile, 3]) == []
        assert groups([2, tile, 3], [6, tile]) is None
        assert groups([tile, row, 2], [tile, 2 * row]) == []
        assert groups([tile, 2, row], [tile, 2 * row]) is None
        assert groups([tile, 2, row], [tile, row, 2]) is None
        # The limit is on all the lanes of a group: 9 x 11 have 16 x 16.
        most = MOST_REGROUPED_LANES
        assert groups([most - 2], [2, most // 2 - 1])
        assert groups([most + 2], [2, most // 2 + 1]) is None
        assert groups([99], [9, 11]) is None
        assert groups([9, 11], [99]) is None
        assert order_of_views([]) == (False, set())
        env.resolve_block_id = lambda size: None
        graph = torch.fx.Graph()
        rows, view = graph.placeholder("rows"), torch.ops.aten.view.default
        rows.meta["val"] = torch.empty(6)
        split = graph.call_function(view, (rows, [2, 3]))
        split.meta["val"] = torch.empty(2, 3)
        graph.output(split)
        for codegen, name, in_order in (
            ("triton", "triton", True),
            ("triton", "gluon", True),
            ("triton", "tileir", False),
            ("cute", "cute", False),
        ):
            env.codegen_name, env.backend.name = codegen, name
            views = order_of_views([SimpleNamespace(graph=graph)])
            assert views == (in_order, set())
        env.codegen_name, env.backend.name = "triton", "triton"
        for target, in_order in (
            (hl.remote_barrier, False),
            (wait_async_remote_copy, False),
            (wait_recv_async_remote_copy, False),
            (wait_send_async_remote_copy, True),
        ):
            with graph.inserting_before(split):
                nodes = [
                    graph.call_function(op, ())
                    for op in (hl.make_async_remote_copy, target)
                ]
            # Only programs that wait for others keep the order of the lanes.
            views = order_of_views([SimpleNamespace(graph=graph)])
            assert views == (in_order, set())
            for node in nodes:
                graph.erase_node(node)


def _columns_as_two_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        out[tile] = x[tile, hl.arange(6).reshape(2, 3)].amax(2).sum(1)
    return out


@skipIfRefEager("reads the generated source")
def test_the_lanes_of_a_view_without_other_dims_are_no_scalars() -> None:
    # Gluon, which shares the lowering, does not join scalars.
    bound = _bound(_columns_as_two_rows, torch.zeros(8, 6), static_shapes=True)
    code = bound.to_code(bound.config_spec.default_config())
    assert "[1, 2, 2, 2]" in code
