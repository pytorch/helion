"""Halves of ``hl.split`` that loops and branches give to a variable, under CuTe,
without a GPU: the kernels render on the CPU, and the ones that compile run
thread by thread against eager PyTorch.

A half has no lanes of its own: every thread holds the element at a coordinate
of the row that was split.  A variable has the coordinate that all values given
to it have, and what reads it is judged as if it read a half itself.  Where the
values have different ones the read is refused."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import BooleanFragment
from helion.autotuner import IntegerFragment
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders generated code"),
]


@helion.kernel(static_shapes=True)
def either_half(x: torch.Tensor, flag: int) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        if flag > 0:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        else:
            _, a = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_changed_three_times(x: torch.Tensor, flag: int) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if flag > 0:
            a = a + 1
        for _ in range(2):
            a = a * 2 + b
        step = hl.full([], 0, dtype=torch.int32)
        while step < 2:
            a = a - 3
            step = step + 1
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def products_added_to_zeros(x: torch.Tensor) -> torch.Tensor:
    """``total`` starts as one value everywhere, which has any coordinate.  The
    ``:`` of the store is addressed by the one that it has behind the loop."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        total = hl.zeros([tile, h])
        for _ in range(2):
            a, b = hl.split(x[tile, :].reshape([tile, h, 2]))
            total = total + a * b
        out[tile, :] = total
    return out


@helion.kernel(static_shapes=True)
def scatter_of_halves(p: torch.Tensor, q: torch.Tensor, flag: int) -> torch.Tensor:
    """Index and value have the same coordinate, whichever arm gave them."""
    d = p.size(0)
    out = p.new_zeros([d // 2])
    for tile in hl.tile(d):
        half = tile.block_size // 2
        if flag > 0:
            index, value = hl.split(p[tile].reshape([2, half]).permute(1, 0))
        else:
            index, value = hl.split(q[tile].reshape([2, half]).permute(1, 0))
        out[index] = value
    return out


@helion.kernel(static_shapes=True)
def half_from_an_arm_not_taken(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """With ``use_half=False``, and as the last pass of a loop is no other's first."""
    use_half = hl.register_tunable("use_half", helion.autotuner.BooleanFragment())
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        total = row[tile, :]
        if use_half:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        # One pass.
        for _i, _j in hl.grid([0, 0], [2, 1], [2, True]):
            total = total + a
            a, _high = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = total
    return out


@helion.kernel(static_shapes=True)
def half_under_a_test_of_its_row(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """``row[tile, :1]`` has one element in each row, which every thread holds."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, b = hl.split(x[tile, :].reshape([tile, h, 2]))
        if row[tile, 0][:, None] > 20:
            a = a + b
        if row[tile, 1] > 40:
            a = a * 2
        if row[0, 0] > 0:
            a = a - 1
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_read_in_an_arm_not_taken(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """``kept`` has different lanes, but nothing reads it with ``use_half=False``."""
    use_half = hl.register_tunable("use_half", helion.autotuner.BooleanFragment())
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        kept = row[tile, :]
        total = row[tile, :]
        if row[0, 0] > 0:
            kept, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if use_half:
            total = total + kept
        out[tile, :] = total
    return out


@helion.kernel(static_shapes=True)
def half_of_one_row_under_a_test_of_rows(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    """The test decides for the rows, which the half does not have."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([2, n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[0, :].reshape([h, 2]))
        if flags[tile] > 0:
            hl.store(out, [0, tile, slice(None)], a)
            a = a + 1
        hl.store(out, [1, tile, slice(None)], a)
    return out


@helion.kernel(static_shapes=True)
def half_under_a_test_of_a_row(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    """The thread that holds element ``k`` of a half tests another one of ``row``."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if row[tile, :] > 30:
            a = a + 100
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_stored_under_a_test_of_a_row(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if row[tile, :] > 30:
            out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_changed_while_a_row_says_so(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        steps = hl.zeros([tile, h])
        while steps < row[tile, :]:
            a = a + 1
            steps = steps + 1
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def constant_that_a_row_chooses(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        total = hl.zeros([tile, h])
        if row[tile, :] > 30:
            total = hl.full([tile, h], 1.0)
        a, b = hl.split(x[tile, :].reshape([tile, h, 2]))
        out[tile, :] = total + a * b
    return out


@helion.kernel(static_shapes=True)
def half_under_a_widened_test_of_rows(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    """All columns of a row have the decision of the row."""
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        if (flags[tile] > 0)[:, None].expand(tile.block_size, h):
            a, _ = hl.split(x[0, :].reshape([h, 2]))
            hl.store(out, [tile, slice(None)], a)
    return out


@helion.kernel(static_shapes=True)
def half_under_a_test_of_widened_rows(
    x: torch.Tensor, flags: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        wide = flags[tile][:, None].expand(tile.block_size, h)
        if flag > 0:
            wide = 1 - wide
        if wide > 0:
            a, _ = hl.split(x[0, :].reshape([h, 2]))
            hl.store(out, [tile, slice(None)], a)
    return out


@helion.kernel(static_shapes=True)
def half_under_a_permuted_test_of_rows(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        if (flags[tile] > 0)[None, :].expand(h, tile.block_size).permute(1, 0):
            a, _ = hl.split(x[0, :].reshape([h, 2]))
            hl.store(out, [tile, slice(None)], a)
    return out


@helion.kernel(static_shapes=True)
def half_or_a_constant_of_torch(
    p: torch.Tensor, q: torch.Tensor, flag: int
) -> torch.Tensor:
    d = p.size(0)
    out = p.new_empty([2, d // 2])
    for tile in hl.tile(d):
        half = tile.block_size // 2
        if flag > 0:
            index, value = hl.split(p[tile].reshape([2, half]).permute(1, 0))
        else:
            index, _low = hl.split(q[tile].reshape([2, half]).permute(1, 0))
            value = torch.full_like(index, 7)
        total = torch.zeros_like(index)
        for _ in range(2):
            total = total + index
        out[0, index] = value
        out[1, index] = total
    return out


@helion.kernel(static_shapes=True)
def half_read_in_a_loop_with_no_pass(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        if flag > 0:
            a, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        for _ in hl.grid(False):
            out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def halves_added_in_an_arm(x: torch.Tensor) -> torch.Tensor:
    """An arm and a loop that split a half of their own and add it to one from ahead."""
    n, d = x.shape
    h = d // 2
    use_second = hl.register_tunable("use_second", BooleanFragment())
    trips = hl.register_tunable("trips", IntegerFragment(0, 2, 2))
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        if use_second:
            _high, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            a = a + b
        else:
            _high, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            a = a - b
        for _ in hl.grid(trips):
            _high, b = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            a = a + b
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_read_as_often_as_a_tunable_says(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    trips = hl.register_tunable("trips", IntegerFragment(0, 2, 2))
    more_trips = hl.register_tunable("more_trips", IntegerFragment(0, 2, 2))
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        if flag > 0:
            a, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        for _i, _j in hl.grid([trips, tile.begin + 1]):
            out[tile, :] = a
        for _ in hl.grid(tile.begin, tile.begin + more_trips):
            out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_added_beside_a_rolled_sum(
    x: torch.Tensor, row: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        step = hl.full([], 0, dtype=torch.int32)
        while step < 2:
            a, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            out[tile, :] = a + row[tile, :] + weights[tile, :].sum(-1)[:, None]
            step = step + 1
    return out


@helion.kernel(static_shapes=True)
def half_from_a_loop_that_runs(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    """Nothing shows ``row`` behind the first loop, and no half behind the second."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([2, n, h])
    for tile in hl.tile(n):
        a, b = row[tile, :], row[tile, :]
        for _ in hl.grid(2):
            a, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        for _ in hl.grid(0):
            b, _low = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[0, tile, :] = a
        out[1, tile, :] = b
    return out


@helion.kernel(static_shapes=True)
def half_and_number_given_back(
    p: torch.Tensor, q: torch.Tensor, flag: int
) -> torch.Tensor:
    """The number is each thread's own, but nothing reads it beside a half."""
    d = p.size(0)
    out = p.new_zeros([2, d // 2])
    for tile in hl.tile(d):
        half = tile.block_size // 2
        places = tile.begin // 2 + hl.arange(half)
        more = hl.full([], 0, dtype=torch.int32)
        if flag > 0:
            index, value = hl.split(p[tile].reshape([2, half]).permute(1, 0))
            if p[places] > 1:
                more = hl.full([], 100, dtype=torch.int32)
        else:
            index, value = hl.split(q[tile].reshape([2, half]).permute(1, 0))
        out[0, index] = value
        out[1, places] = more
    return out


@helion.kernel(static_shapes=True)
def half_changed_as_often_as_a_row_says(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        count = hl.full([], 0, dtype=torch.int32)
        if row[tile, :] > 30:
            count = hl.full([], 3, dtype=torch.int32)
        for _ in hl.grid(count):
            a = a + 1
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def widened_number_that_a_row_chooses(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        more = hl.zeros([tile, 1])
        if row[tile, :] > 30:
            more = hl.full([tile, 1], 100.0)
        out[tile, :] = a + more.expand(tile.block_size, h)
    return out


@helion.kernel(static_shapes=True)
def filled_with_a_number_that_a_row_chooses(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    """``total`` is no constant, which would have the coordinate of the half."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        more = hl.full([], 0.0)
        if row[tile, :] > 30:
            more = hl.full([], 100.0)
        total = hl.full([tile, h], more)
        if flag > 0:
            total = a
        out[tile, :] = total + a
    return out


@helion.kernel(static_shapes=True)
def float_that_a_row_chooses(
    x: torch.Tensor, row: torch.Tensor, scale: float
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        more = scale - 2.0
        if row[tile, :] > 30:
            more = scale + 98.0
        out[tile, :] = a + more
    return out


@helion.kernel(static_shapes=True)
def number_that_a_row_chooses(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    """Each thread has the ``more`` of its element of ``row``, not of its half."""
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        more = hl.full([], 0.0)
        if row[tile, :] > 30:
            more = hl.full([], 1.0)
        out[tile, :] = a + more * 100
    return out


@helion.kernel(static_shapes=True)
def half_changed_as_a_number_says(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        more = hl.zeros([tile, 1])
        if row[tile, :] > 30:
            more = hl.full([tile, 1], 1.0)
        if more * 2 > 0:
            a = a + 100
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_from_a_branch(x: torch.Tensor, row: torch.Tensor, flag: int) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        if flag > 0:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = a
    return out


@helion.kernel(static_shapes=True)
def half_from_the_pass_before(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        total = row[tile, :]
        for _ in range(2):
            total = total + a
            a, _high = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = total
    return out


@helion.kernel(static_shapes=True)
def half_from_the_pass_before_counting_down(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        total = row[tile, :]
        for _ in hl.grid(2, 0, -1):
            total = total + a
            a, _high = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        out[tile, :] = total
    return out


@helion.kernel(static_shapes=True)
def half_tested_by_a_branch(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        keep = row[tile, :] > 0
        if flag > 0:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            keep = a > 0
        if keep:
            out[tile, :] = row[tile, :]
    return out


@helion.kernel(static_shapes=True)
def half_tested_by_a_loop(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_zeros([n, h])
    for tile in hl.tile(n):
        a = row[tile, :]
        steps = hl.zeros([tile, h], dtype=torch.int32)
        while (a > 0) & (steps < 2):
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
            steps = steps + 1
        out[tile, :] = steps.to(torch.float32)
    return out


@helion.kernel(static_shapes=True)
def merged_half_reduced(x: torch.Tensor, row: torch.Tensor, flag: int) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([n, h])
    for tile in hl.tile(n):
        total = hl.zeros([tile, h])
        if flag > 0:
            total, _ = hl.split(x[tile, :].reshape([tile, h, 2]))
        out[tile, :] = total - total.amax(-1, keepdim=True)
    return out


@helion.kernel(static_shapes=True)
def halves_of_pairs_added(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """The thread that holds element ``k`` of ``row``'s part holds pair ``k``."""
    n, d = x.shape
    out = x.new_empty([n, d // 2])
    for rows, tile in hl.tile([n, d]):
        half = tile.block_size // 2
        places = tile.begin // 2 + hl.arange(half)
        total = row[rows, places]
        for _ in range(3):
            a, b = hl.split(x[rows, tile].reshape([rows, half, 2]))
            total = total + a * b
        out[rows, places] = total
    return out


@helion.kernel(static_shapes=True)
def halves_of_the_row_added(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    """The thread that holds element ``k`` of a half holds none of ``row``'s part."""
    n, d = x.shape
    out = x.new_empty([n, d // 2])
    for rows, tile in hl.tile([n, d]):
        half = tile.block_size // 2
        places = tile.begin // 2 + hl.arange(half)
        total = row[rows, places]
        for _ in range(3):
            a, b = hl.split(x[rows, tile].reshape([rows, 2, half]).permute(0, 2, 1))
            total = total + a * b
        out[rows, places] = total
    return out


@helion.kernel(static_shapes=True)
def view_of_a_merged_half(
    x: torch.Tensor, row: torch.Tensor, flag: int
) -> torch.Tensor:
    n, d = x.shape
    h = d // 2
    out = x.new_empty([h, n])
    for tile in hl.tile(n):
        a = row[tile, :]
        if flag > 0:
            a, _ = hl.split(x[tile, :].reshape([tile, 2, h]).permute(0, 2, 1))
        turned = a.permute(1, 0)
        if flag > 1:
            turned = turned + 1
        out[:, tile] = turned
    return out


def _code(kernel: Kernel[object], args: tuple[object, ...], **config: object) -> str:
    kernel.reset()
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        sizes = [8] * len(bound.config_spec.block_sizes)
        return bound.to_code(helion.Config(block_sizes=sizes, **config))


def _rows() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randperm(8 * 16, generator=torch.Generator().manual_seed(0))
    return x.view(8, 16).float() - 64, torch.arange(64.0).view(8, 8) + 1


# One axis: each kernel gives a variable its coordinate in another way.
@pytest.mark.parametrize(
    "name",
    [
        "either_half",
        "half_changed_three_times",
        "products_added_to_zeros",
        "scatter_of_halves",
        "half_from_an_arm_not_taken",
        "halves_of_pairs_added",
        "half_under_a_test_of_its_row",
        "half_read_in_an_arm_not_taken",
        "half_of_one_row_under_a_test_of_rows",
        "half_under_a_widened_test_of_rows",
        "half_under_a_test_of_widened_rows",
        "half_under_a_permuted_test_of_rows",
        "half_or_a_constant_of_torch",
        "half_read_in_a_loop_with_no_pass",
        "half_from_a_loop_that_runs",
        "half_and_number_given_back",
    ],
)
def test_a_variable_has_the_coordinate_of_all_its_values(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, row = _rows()
    low, high = x.chunk(2, dim=1)
    p = torch.tensor([2, 0, 3, 1, 10, 11, 12, 13], dtype=torch.int32)
    q = torch.tensor([1, 3, 0, 2, 20, 21, 22, 23], dtype=torch.int32)
    changed = [((low + flag) * 2 + high) * 2 + high - 6 for flag in (0, 1)]
    tested = x[:, ::2] + torch.where(row[:, :1] > 20, x[:, 1::2], 0)
    tested = torch.where(row[:, 1:2] > 40, tested * 2, tested)
    flags, low_even = torch.arange(8.0) % 2, x[:1, ::2]
    cases: dict[str, list[tuple[tuple[object, ...], torch.Tensor]]] = {
        "either_half": [((x, 0), high), ((x, 1), low)],
        "half_changed_three_times": [((x, flag), changed[flag]) for flag in (0, 1)],
        "products_added_to_zeros": [((x,), x[:, ::2] * x[:, 1::2] * 2)],
        "scatter_of_halves": [
            ((p, q, flag), s[4:][s[:4].argsort()]) for flag, s in enumerate((q, p))
        ],
        "half_from_an_arm_not_taken": [((x, row), row * 2)],
        "halves_of_pairs_added": [((x, row), row + x[:, ::2] * x[:, 1::2] * 3)],
        "half_under_a_test_of_its_row": [((x, row), tested - 1)],
        "half_read_in_an_arm_not_taken": [((x, row), row)],
        "half_of_one_row_under_a_test_of_rows": [
            (
                (x, flags),
                torch.stack([low_even * flags[:, None], low_even + flags[:, None]]),
            )
        ],
        "half_under_a_widened_test_of_rows": [((x, flags), low_even * flags[:, None])],
        "half_under_a_test_of_widened_rows": [
            ((x, flags, 0), low_even * flags[:, None]),
            ((x, flags, 1), low_even * (1 - flags)[:, None]),
        ],
        "half_under_a_permuted_test_of_rows": [((x, flags), low_even * flags[:, None])],
        "half_or_a_constant_of_torch": [
            ((p, q, 0), torch.stack([q[:4] * 0 + 7, torch.arange(4) * 2])),
            ((p, q, 1), torch.stack([p[4:][p[:4].argsort()], torch.arange(4) * 2])),
        ],
        "half_read_in_a_loop_with_no_pass": [((x, row, 1), row * 0)],
        "half_from_a_loop_that_runs": [((x, row, 0), torch.stack([x[:, :8], row]))],
        "half_and_number_given_back": [
            ((p, q, 0), torch.stack([q[4:][q[:4].argsort()], q[:4] * 0])),
            ((p, q, 1), torch.stack([p[4:][p[:4].argsort()], (p[:4] > 1) * 100])),
        ],
    }
    config = {"use_half": False} if name.endswith("not_taken") else {}
    code = _code(globals()[name], cases[name][0][0], **config)
    for args, expected in cases[name]:
        out = run_on_cpu("cute", code, args, tmp_path, monkeypatch)
        assert torch.equal(out, expected), (args[-1], out, expected)


# One axis: each kernel reads a half by other lanes in another way.
@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("half_from_a_branch", "store reads .* different lanes"),
        ("half_from_the_pass_before", "add.Tensor reads .* different lanes"),
        (
            "half_from_the_pass_before_counting_down",
            "add.Tensor reads .* different lanes",
        ),
        ("half_under_a_test_of_a_row", "reads .* different lanes"),
        ("half_stored_under_a_test_of_a_row", "store reads .* different lanes"),
        ("half_changed_while_a_row_says_so", "reads .* different lanes"),
        ("number_that_a_row_chooses", "add.Tensor reads a, a half .* beside mul"),
        ("widened_number_that_a_row_chooses", "reads a, a half .* beside expand"),
        ("filled_with_a_number_that_a_row_chooses", "a half of hl.split, beside"),
        ("half_changed_as_often_as_a_row_says", "add.Tensor reads .* different lanes"),
        ("half_changed_as_a_number_says", "add.Tensor reads .* different lanes"),
        ("constant_that_a_row_chooses", "add.Tensor reads"),
        ("halves_of_the_row_added", "add.Tensor reads .* different lanes"),
        ("view_of_a_merged_half", "permute.default reads .* different lanes"),
        ("half_tested_by_a_branch", "_if reads .* different lanes"),
        ("half_tested_by_a_loop", "reads .* different lanes"),
        ("merged_half_reduced", "a reduction or matmul reads .* by block coordinates"),
    ],
)
def test_a_read_by_other_lanes_is_refused(name: str, message: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match=message):
        _code(globals()[name], (*_rows(), 1))


def test_a_float_that_a_row_chooses_is_refused_beside_a_half() -> None:
    with pytest.raises(exc.BackendUnsupported, match="a, a half .* beside _phi"):
        _code(float_that_a_row_chooses, (*_rows(), 2.0))


def test_halves_that_an_arm_or_a_loop_splits_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the config rules out is generated too, and reads nothing."""
    x, _row = _rows()
    a, b = x[:, :8], x[:, 8:]
    for use_second, trips in ((False, 0), (True, 0), (False, 2), (True, 2)):
        args = (x,)
        code = _code(halves_added_in_an_arm, args, use_second=use_second, trips=trips)
        expected = a + b * ((1 if use_second else -1) + trips)
        path = tmp_path / f"{use_second}{trips}"
        path.mkdir()
        assert torch.equal(run_on_cpu("cute", code, args, path, monkeypatch), expected)


def test_a_loop_with_no_pass_by_a_tunable_reads_nothing() -> None:
    args = (*_rows(), 1)
    _code(half_read_as_often_as_a_tunable_says, args, trips=0, more_trips=0)
    for trips, more_trips in ((2, 0), (0, 2)):
        with pytest.raises(
            exc.BackendUnsupported, match="store reads .* different lanes"
        ):
            _code(
                half_read_as_often_as_a_tunable_says,
                args,
                trips=trips,
                more_trips=more_trips,
            )


@pytest.mark.parametrize("chunk", [None, 8])
def test_a_loop_with_a_rolled_reduction_is_checked(chunk: int | None) -> None:
    """The body of the loop has two graph ids once its reduction is rolled."""
    args = (*_rows(), torch.ones(8, 32))
    with pytest.raises(exc.BackendUnsupported, match="different lane coordinates"):
        _code(half_added_beside_a_rolled_sum, args, reduction_loops=[chunk])
