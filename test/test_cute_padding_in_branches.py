"""Tiles that end ahead of their threads, in a branch or loop on an element
(``cute/loop_lengths.py``, ``elements_beside_dims``).

A thread past the end of a tile has no element and loads a zero.  Where that passes the
test of a branch, a store without a dim of the tile was made all the same.
"""

from __future__ import annotations

import functools
import itertools
import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


@helion.kernel(**_KERNEL)
def _in_a_branch(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
    return a


@helion.kernel(**_KERNEL)
def _behind_else(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] >= 50:
                out[i, c] = 7
            else:
                a[i, 0] = 4
    return a


@helion.kernel(**_KERNEL)
def _in_two_branches(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                if x[i, 5] == 5:
                    a[i, 0] = 4
    return a


@helion.kernel(**_KERNEL)
def _whole_rows(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, :] = 4
    return a


@helion.kernel(**_KERNEL)
def _every_other_element(a, ids, x, out, y):
    # A loop of the thread stores them.
    for _ in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                y[0:8:2] = 4
    return a


@helion.kernel(**_KERNEL)
def _the_range_of_a_tile(a, ids, x, out, y):
    for t in hl.tile(4):
        for c in hl.tile(13):
            if ids[c] < 50:
                y[hl.arange(t.begin * 2, t.begin * 2 + t.block_size * 2)] = 4
    return a


@helion.kernel(**_KERNEL)
def _two_rows_of_a_tile(a, ids, x, out, y):
    for t, n in hl.tile([1, 13]):
        for c in hl.tile(13):
            if ids[c] < 50:
                rows = torch.stack([x[t, n], x[t, n] + 1], dim=1)
                a[t.begin * 2 : t.begin * 2 + t.block_size * 2, n] = rows.reshape(
                    t.block_size * 2, n.block_size
                )
    return a


@helion.kernel(**_KERNEL)
def _in_a_loop(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            for _ in hl.grid(100 - ids[c]):
                a[i, 0] = 4
    return a


@helion.kernel(**_KERNEL)
def _in_a_while_loop(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            while step < 100:
                a[i, 0] = 4
                step = step + 50
    return a


@helion.kernel(**_KERNEL)
def _in_a_root_tile(a, ids, x, out, y):
    for i, c in hl.tile([3, 13]):
        if ids[c] < 50:
            a[i, 0] = 4
    return a


@helion.kernel(**_KERNEL)
def _with_a_value_for_each_element(a, ids, x, out, y):
    # Its dim names the tile, and the place that is stored has none.
    for i, c in hl.tile([3, 13]):
        if ids[c] < 50:
            fours = torch.full([i, c], 4, dtype=a.dtype, device=a.device)
            hl.store(a, [i.index[:, None], 0], fours)
    return a


@helion.kernel(**_KERNEL)
def _under_an_extra_mask(a, ids, x, out, y):
    for i, c in hl.tile([3, 13]):
        fours = torch.full([i, c], 4, dtype=a.dtype, device=a.device)
        passes = (ids[c] < 50)[None, :]
        hl.store(a, [i.index[:, None], 0], fours, extra_mask=passes)
    return a


@helion.kernel(**_KERNEL)
def _at_the_begin_of_the_tile(a, ids, x, out, y):
    # A number that names the tile, but no element of it.
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, c.begin] = 4
    return a


@helion.kernel(**_KERNEL)
def _at_the_number_of_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, c.id] = 4
    return a


@helion.kernel(**_KERNEL)
def _with_a_load(a, ids, x, out, y):
    # The load needs the mask, too: with the store of another thread it takes a barrier,
    # and none can stand in the branch.
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
                out[i, c] = a[i, 0]
    return a


@helion.kernel(**_KERNEL)
def _with_a_load_from_the_end_of_the_row(a, ids, x, out, y):
    # The last one of 13 columns has two names.
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 12] = 4
                out[i, c] = a[i, -1]
    return a


@helion.kernel(**_KERNEL)
def _on_an_element_of_the_stored_tensor(a, ids, x, out, y):
    # The load decides on that of ``x`` as well.
    for i in hl.grid(3):
        for c in hl.tile(13):
            out[i, c] = ids[c]
        for c in hl.tile(13):
            if out[i, c] < 50:
                out[i, 1] = x[i, 5]
    return a


@helion.kernel(**_KERNEL)
def _beside_a_sum_on_the_stored_tensor(a, ids, x, out, y):
    # The sum needs all threads. Whatever is stored, those without an element take the
    # branch with a zero for ``a[i, c]``.
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
            if a[i, c] < 50:
                out[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _beside_a_sum_on_a_place_of_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
            if a[i, 12 - c.index] < 50:
                out[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _with_a_load_at_the_place_that_is_stored(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
                out[i, c] = x[i, a[i, 0] * 3 - 7]
    return a


@helion.kernel(**_KERNEL)
def _at_a_place_that_a_branch_makes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            place = hl.zeros([], dtype=torch.int32)
            if ids[c] < 50:
                place = place + 3
            out[i, place] = 7
    return a


@helion.kernel(**_KERNEL)
def _a_value_that_a_branch_makes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            value = hl.zeros([], dtype=torch.int32) + 7
            if ids[c] == 0:
                value = value + 1
            out[i, 0] = value
    return a


@helion.kernel(**_KERNEL)
def _in_a_tile_that_begins_at_an_element(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            for near in hl.tile(ids[c] // 25, ids[c] // 25 + 2):
                a[i, near] = 4
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one(a, ids, x, out, y):
    # Halves of zero never come to one: such a thread stayed in the loop, and the launch
    # did not end.
    for i in hl.grid(3):
        for c in hl.tile(13):
            left, steps = ids[c], c.index * 0
            while left != 1:
                left, steps = left // 2, steps + 1
            out[i, c] = steps
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one_beside_a_sum(a, ids, x, out, y):
    # The sum needs all threads, but the loop below it does not decide on it.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c] // 101
            while step < 1:
                a[i, 0] = (x[i, c] + step).sum(-1)
                step = step + 1
            left, steps = ids[c], c.index * 0
            while left != 1:
                left, steps = left // 2, steps + 1
            out[i, c] = steps
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one_beside_a_value_behind_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            if ids[c] < 101:
                value = x[i, 5]
            left, steps = ids[c], c.index * 0
            while left != 1:
                left, steps = left // 2, steps + 1
            out[i, c] = steps
        for d in hl.tile(16):
            y[d.index // 2] = value
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one_in_a_branch(a, ids, x, out, y):
    # The loop is on no element of the tile, but the branch around it is: with 100 for
    # all of them no element comes to the loop, which would halve a zero then.
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                left, steps = 100 - ids[0], c.index * 0
                while left != 1:
                    left, steps = left // 2, steps + 1
                out[i, c] = steps
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one_with_loads(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            left, total = ids[c], c.index * 0
            place = hl.zeros([], dtype=torch.int32)
            while left != 1:
                left, place = left // 2, place + 1
                total = total + x[i, place]
            out[i, c] = total
    return a


@helion.kernel(**_KERNEL)
def _halve_to_the_place_of_a_load(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            left, steps = ids[c], c.index * 0
            while left != 1:
                left, steps = left // 2, steps + 1
            out[i, c] = x[i, steps]
    return a


@helion.kernel(**_KERNEL)
def _a_value_that_nobody_reads_behind_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
                value = a[i, 0]
            out[i, c] = value * 0
    return a


@helion.kernel(**_KERNEL)
def _a_value_that_a_while_loop_stores_behind_the_tile(a, ids, x, out, y):
    # A barrier stands ahead of the load, so all threads have what the elements store.
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            step = ids[c]
            while step < 50:
                a[i, 0] = 4
                step = step + 50
            value = a[i, 0]
        for d in hl.tile(16):
            y[d.index // 2] = value
    return a


_HALVINGS = (
    _halve_to_one,
    _halve_to_one_with_loads,
    _halve_to_the_place_of_a_load,
    _halve_to_one_beside_a_sum,
    _halve_to_one_beside_a_value_behind_the_tile,
    _halve_to_one_in_a_branch,
)


def _arguments(first: int, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    """``a``, ``ids`` with ``first`` and hundreds, ``x``, which counts, ``out`` and ``y``."""
    ids = torch.full((13,), 100, dtype=torch.int32, device=device)
    ids[0] = first
    a = torch.zeros(3, 13, dtype=torch.int32, device=device)
    out = torch.zeros(3, 13, dtype=torch.int32, device=device)
    x = torch.arange(13, dtype=torch.int32, device=device).expand(3, 13).clone()
    return a, ids, x, out, torch.zeros(8, dtype=torch.int32, device=device)


def _expected(kernel: object, first: int) -> dict[str, torch.Tensor]:
    """``a``, ``out`` and ``y`` behind ``kernel``."""
    a, _ids, _x, out, y = _arguments(first)
    passes = first < 50
    if kernel in {
        _in_a_branch,
        _behind_else,
        _in_two_branches,
        _in_a_loop,
        _in_a_while_loop,
        _in_a_root_tile,
        _with_a_value_for_each_element,
        _under_an_extra_mask,
        _at_the_begin_of_the_tile,
        _at_the_number_of_the_tile,
        _with_a_load,
        _beside_a_sum_on_the_stored_tensor,
        _beside_a_sum_on_a_place_of_the_tile,
        _with_a_load_at_the_place_that_is_stored,
        _a_value_that_nobody_reads_behind_the_tile,
        _a_value_that_a_while_loop_stores_behind_the_tile,
    }:
        a[:, 0] = 4 * passes
    if kernel is _whole_rows:
        a[:] = 4 * passes
    elif kernel is _every_other_element:
        y[::2] = 4 * passes
    elif kernel is _the_range_of_a_tile:
        y[:] = 4 * passes
    elif kernel is _two_rows_of_a_tile and passes:
        a[:2] = torch.arange(13) + torch.arange(2)[:, None]
    elif kernel is _a_value_that_a_while_loop_stores_behind_the_tile:
        y[:] = 4 * passes
    elif kernel is _behind_else:
        out[:, int(passes) :] = 7
    elif kernel is _with_a_load:
        out[:, 0] = 4 * passes
    elif kernel is _with_a_load_from_the_end_of_the_row:
        a[:, 12] = 4 * passes
        out[:, 0] = 4 * passes
    elif kernel in {
        _beside_a_sum_on_the_stored_tensor,
        _beside_a_sum_on_a_place_of_the_tile,
    }:
        out[:, 0] = sum(range(13))
    elif kernel is _with_a_load_at_the_place_that_is_stored:
        out[:, 0] = 5 * passes
    elif kernel is _on_an_element_of_the_stored_tensor:
        out[:] = 100
        out[:, 0] = first
        if passes:
            out[:, 1] = 5
    elif kernel is _at_a_place_that_a_branch_makes:
        out[:, 0] = 7
        out[:, 3] = 7 * passes
    elif kernel is _a_value_that_a_branch_makes:
        out[:, 0] = 7
    elif kernel is _in_a_tile_that_begins_at_an_element:
        a[:, 4:6] = 4
        a[:, first // 25 : first // 25 + 2] = 4
    elif kernel is _halve_to_one_in_a_branch:
        out[:, 0] = 5 * passes  # (51, 25, 12, 6, 3, 1)
    elif kernel is _halve_to_one_with_loads:
        out[:] = sum(range(7))  # (Six halvings.)
        out[:, 0] = sum(range(first.bit_length()))
    elif kernel in _HALVINGS:
        out[:] = 6
        out[:, 0] = first.bit_length() - 1
        if kernel is _halve_to_one_beside_a_sum:
            a[:, 0] = sum(range(13))
        elif kernel is _halve_to_one_beside_a_value_behind_the_tile:
            y[:] = 5
    return {"a": a, "out": out, "y": y}


# One kernel for each way in which an element decides on an access, for each of the paths
# that lower it, and for a loop, also beside what needs all threads.
_KERNELS = [
    _in_a_branch,
    _behind_else,
    _in_two_branches,
    _whole_rows,
    _every_other_element,
    _the_range_of_a_tile,
    _two_rows_of_a_tile,
    _in_a_loop,
    _in_a_while_loop,
    _in_a_root_tile,
    _with_a_value_for_each_element,
    _under_an_extra_mask,
    _at_the_begin_of_the_tile,
    _at_the_number_of_the_tile,
    _with_a_load,
    _with_a_load_from_the_end_of_the_row,
    _on_an_element_of_the_stored_tensor,
    _beside_a_sum_on_the_stored_tensor,
    _beside_a_sum_on_a_place_of_the_tile,
    _with_a_load_at_the_place_that_is_stored,
    _at_a_place_that_a_branch_makes,
    _a_value_that_a_branch_makes,
    _in_a_tile_that_begins_at_an_element,
    _a_value_that_nobody_reads_behind_the_tile,
    _a_value_that_a_while_loop_stores_behind_the_tile,
    *_HALVINGS,
]


@functools.cache
def _code(kernel: helion.Kernel, *, lanes: bool = False) -> str:
    """The code of ``kernel``, with ``lanes`` for four elements of ``c`` on each thread."""
    bound = cpu_bind(kernel, _arguments(100))
    (config,) = kernel.configs or [bound.config_spec.default_config()]
    if lanes:
        config = helion.Config(block_sizes=[16], num_threads=[4])
    return bound.to_code(config)


def _check(kernel: object, first: int, arguments: tuple[torch.Tensor, ...]) -> None:
    a, _ids, _x, out, y = arguments
    got = {"a": a, "out": out, "y": y}
    for name, expected in _expected(kernel, first).items():
        assert torch.equal(got[name].cpu(), expected), (name, got[name])


@pytest.mark.parametrize("kernel", _KERNELS)
def test_a_thread_without_an_element_changes_nothing(kernel: helion.Kernel) -> None:
    """The mask of the tile stands beside an access that has no dim of it::

    if v_1:
        if mask_1:
            (a.iterator + ...).store(cutlass.Int32(4))
    """
    code = _code(kernel)
    if kernel in _HALVINGS:
        # Without it the launch would not end.
        *_, start, step = re.findall(r"while_cond\w* = (.*)", code)
        assert start.startswith("mask_") and step.startswith("mask_")
    # No element passes the test, or one does.
    for first, reverse in itertools.product((100, 49), (False, True)):
        arguments = _arguments(first)
        execute_thread_program(code, arguments, reverse_threads=reverse)
        _check(kernel, first, arguments)


@pytest.mark.parametrize(
    "kernel",
    [
        _in_a_branch,
        _every_other_element,
        _with_a_load,
        _in_a_while_loop,
        _halve_to_one,
        _halve_to_the_place_of_a_load,
    ],
)
def test_a_lane_without_an_element_changes_nothing(kernel: helion.Kernel) -> None:
    """The mask is another one for each lane of a thread."""
    code = _code(kernel, lanes=True)
    assert re.search(r"\n +for lane_1 in range\(4\):", code)
    # A halving without it does not end.
    for condition in re.findall(r"while_cond\w* = (.*)", code):
        assert kernel not in _HALVINGS or "mask_1 and " in condition
    for first, reverse in itertools.product((100, 49), (False, True)):
        arguments = _arguments(first)
        execute_thread_program(code, arguments, reverse_threads=reverse)
        _check(kernel, first, arguments)


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _KERNELS)
def test_cuda_a_thread_without_an_element_changes_nothing(
    kernel: helion.Kernel,
) -> None:
    for first in (100, 49):
        arguments = _arguments(first, DEVICE)
        kernel(*arguments)
        _check(kernel, first, arguments)


@helion.kernel(**_KERNEL)
def _sum_in_a_while_loop(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            while step < 1:
                a[i, 0] = (x[i, c] + step).sum(-1)
                step = step + 1
    return a


@helion.kernel(**_KERNEL)
def _sum_of_values_from_ahead_of_a_while_loop(a, ids, x, out, y):
    # (What decides on a load in the loop stays for another reason, see below.)
    for i in hl.grid(3):
        for c in hl.tile(13):
            step, value = ids[c], x[i, c]
            while step < 1:
                a[i, 0] = (value + step).sum(-1)
                step = step + 1
    return a


@helion.kernel(**_KERNEL)
def _sum_in_a_branch_on_a_stored_value(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 1] = 4
                if a[i, 1] == 4:
                    a[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _sum_in_a_branch_on_what_a_while_loop_stored(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                step = ids[c]
                while step < 1:
                    a[i, 1] = 4
                    step = step + 1
                if a[i, 1] == 4:
                    a[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _a_value_behind_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            step = ids[c]
            while step < 1:
                value = x[i, 5]
                step = step + 1
        for d in hl.tile(16):
            y[d.index // 2] = value
    return a


@helion.kernel(**_KERNEL)
def _a_stored_value_behind_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 5
                value = a[i, 0]
        for d in hl.tile(16):
            y[d.index // 2] = value
    return a


@helion.kernel(**_KERNEL)
def _a_value_stored_twice_behind_the_tile(a, ids, x, out, y):
    for i in hl.grid(3):
        value = hl.zeros([], dtype=torch.int32)
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 5
                x[i, 0] = a[i, 0]
                value = x[i, 0]
        for d in hl.tile(16):
            y[d.index // 2] = value
    return a


@helion.kernel(**_KERNEL)
def _a_place_that_a_while_loop_makes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            place = hl.zeros([], dtype=torch.int32) - 5000
            while step < 1:
                step, place = step + 1, place + 5005
            out[i, c] = x[i, place]
    return a


@helion.kernel(**_KERNEL)
def _a_place_that_a_load_gives(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
                out[i, c] = x[i, a[i, 0] * 3 - 7]
    return a


@helion.kernel(**_KERNEL)
def _in_a_branch_on_what_a_while_loop_makes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step, rounds = ids[c], c.index * 0
            while step < 1:
                step, rounds = step + 1, rounds + 1
            out[i, c] = 5
            if rounds == 0:
                out[i, c] = x[i, 5000]
    return a


@helion.kernel(**_KERNEL)
def _in_the_condition_of_a_while_loop(a, ids, x, out, y):
    # A thread that stays out of the second loop makes this load once, too.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            place = hl.zeros([], dtype=torch.int32) - 5000
            while step < 1:
                step, place = step + 1, place + 5005
            left = ids[c] + 5
            while left < x[i, place]:
                left = left + 1
            out[i, c] = left
    return a


@helion.kernel(
    **_KERNEL,
    config=helion.Config(block_sizes=[16], num_threads=[16, 1], reduction_loops=[8]),
)
def _in_a_rolled_sum_in_a_condition(a, ids, x, out, y):
    # Each thread runs the loop over the chunks of the sum, which is 78 in each row.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step, row = ids[c], hl.zeros([], dtype=torch.int32) - 5000
            while step < 1:
                step, row = step + 1, row + 5001
            total = hl.zeros([], dtype=torch.int64) + 78
            while total < x[row, :].sum(-1):
                total = total + 1
            out[i, c] = total.to(torch.int32) - 73
    return a


@helion.kernel(**_KERNEL)
def _in_a_condition_that_comes_again(a, ids, x, out, y):
    # The first loop leaves the place of this load for the next round.
    for i in hl.grid(3):
        for c in hl.tile(13):
            place = hl.zeros([], dtype=torch.int32)
            for _ in hl.grid(2):
                step = ids[c]
                while step + x[i, place] < 1:
                    step, place = step + 1, place + 1
                place = (place - 1) * 5000
            out[i, c] = place + 5
    return a


@helion.kernel(**_KERNEL)
def _in_a_condition_that_no_element_comes_to_again(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            found = c.index * 0
            for near in hl.grid(2):
                step = ids[c]
                if found == 0:
                    while step + x[i, near * 5000] < 1:
                        step = step + 1
                    found = step
            out[i, c] = found + 4
    return a


@helion.kernel(**_KERNEL)
def _packed_values_behind_a_while_loop(a, ids, x, out, y):
    packed = x.view(torch.bfloat16)
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            place = hl.zeros([], dtype=torch.int32) - 5000
            while step < 1:
                step, place = step + 1, place + 5001
            values = hl.load_bfloat16_x16_to_float16(packed, place)
            out[i, c] = values[2].to(torch.int32)
    return a


@helion.kernel(**_KERNEL)
def _rounds_that_a_while_loop_makes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            rounds = hl.zeros([], dtype=torch.int32) + 5000
            while step < 1:
                step, rounds = step + 1, rounds - 4996
            total = hl.zeros([], dtype=torch.int32) - 1
            for near in hl.grid(rounds):
                total = total + x[i, near]
            out[i, c] = total  # -1 + 0 + 1 + 2 + 3
    return a


@helion.kernel(**_KERNEL, config=helion.Config(block_sizes=[16], num_threads=[0, 1]))
def _rounds_in_int64(a, ids, x, out, y):
    # Ahead of a loop with a ``gather`` a check that its bounds fit Int32 ends the launch.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            rounds = hl.zeros([], dtype=torch.int64) + 2**40
            while step < 1:
                step, rounds = step + 1, rounds - (2**40 - 4)
            total = hl.zeros([], dtype=torch.int32) - 1
            for near in hl.tile(rounds, block_size=1):
                value = x[i, :].gather(0, near.index.to(torch.int64))
                total = total + value.sum(-1).to(torch.int32)
            out[i, c] = total
    return a


@helion.kernel(**_KERNEL)
def _rounds_without_a_load(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            rounds = hl.zeros([], dtype=torch.int32) + 2**30
            while step < 1:
                step, rounds = step + 1, rounds - (2**30 - 4)
            total = hl.zeros([], dtype=torch.int32) + 1
            for _ in hl.grid(rounds):
                total = total + 1
            out[i, c] = total
    return a


@helion.kernel(**_KERNEL, config=helion.Config(block_sizes=[16], num_threads=[0, 1]))
def _two_rounds_from_an_int64(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            begin = hl.zeros([], dtype=torch.int64) + 2**40
            while step < 1:
                step, begin = step + 1, begin - (2**40 - 2)
            total = hl.zeros([], dtype=torch.int32)
            for near in hl.tile(begin, begin + 2, block_size=1):
                value = x[i, :].gather(0, near.index.to(torch.int64))
                total = total + value.sum(-1).to(torch.int32)
            out[i, c] = total  # 2 + 3
    return a


@helion.kernel(**_KERNEL)
def _two_rounds_with_a_barrier(a, ids, x, out, y):
    # The threads 13 to 15 come to the barrier as often as the others.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step = ids[c]
            begin = hl.zeros([], dtype=torch.int32) + 5000
            while step < 1:
                step, begin = step + 1, begin - 4998
            total = c.index * 0
            for near in hl.grid(begin, begin + 2):
                out[i, c] = total + x[i, near]
                total = out[i, 12 - c.index]
            out[i, c] = total
    return a


@helion.kernel(**_KERNEL)
def _the_same_on_all_threads(a, ids, x, out, y):
    # The threads 13 to 15 take part in the largest number, and have it as well.
    for i in hl.grid(3):
        for c in hl.tile(13):
            step, rounds = ids[c], c.index * 0
            while step < 5:
                step, rounds = step + 1, rounds + 1
            most = rounds.amax(-1)
            a[i, 0] = x[i, most]
            total = c.index * 0
            for _ in hl.grid(most):
                out[i, c] = total + 1
                total = out[i, 12 - c.index]
            out[i, c] = total * a[i, 0] // 5
    return a


@helion.kernel(**_KERNEL)
def _rounds_in_a_branch_that_no_element_takes(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            step, found = ids[c], c.index * 0
            while step < 1:
                step, found = step + 1, found + 1
            total = c.index * 0 + 5
            if found == 0:
                for _ in hl.grid(2**30):
                    total = total + 1
            out[i, c] = total
    return a


@helion.kernel(**_KERNEL)
def _two_stores_beside_a_sum(a, ids, x, out, y):
    # No barrier may stand between the two stores of ``y[i]``, as threads could skip it and
    # wait in the sum. With the mask on the second store alone, the threads 13 to 15 could
    # make the first one behind the second one of the others.
    for i in hl.grid(8):
        for c in hl.tile(13):
            y[i] = 4
            if ids[c] < 50:
                y[i] = 5
            if ids[c] > 60:
                out[0, i] = x[0, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_stores_of_two_types_beside_a_sum(a, ids, x, out, y):
    # The bits of the two fives differ, so it matters which one comes last.
    floats = y.view(torch.float32)
    for i in hl.grid(8):
        for c in hl.tile(13):
            floats[i] = 5
            if ids[c] < 50:
                y[i] = 5
            if ids[c] > 60:
                out[0, i] = x[0, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_stores_around_one_at_a_loaded_place(a, ids, x, out, y):
    # The 4 stays without the mask, as it may meet the first 5.  For that the second 5,
    # which it does meet, has to stay without it, too.
    pairs = y.view(4, 2)
    for i in hl.grid(4):
        for c in hl.tile(13):
            pairs[i, 1] = 5
            if ids[c] < 200:
                pairs[i, x[0, 0]] = 4
            if ids[c] < 50:
                pairs[i, 0] = 5
            if ids[c] > 60:
                out[0, i] = x[0, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_stores_beside_a_loaded_length(a, ids, x, out, y):
    for i in hl.grid(8):
        for c in hl.tile(13):
            y[i] = 4
            step = ids[c]
            while step < 1:
                step = step + 1
                y[i] = 5
            for z in hl.grid(a[0, i]):
                out[0, c] = z
        a[0, i] = 1
    return a


@helion.kernel(**_KERNEL)
def _a_store_in_two_tiles_of_a_branch(a, ids, x, out, y):
    # As in the next one, where no barrier can stand in the branch.
    for i in hl.grid(8):
        for d in hl.tile(4, block_size=4):
            if ids[d] < 50:
                for c, _e in hl.tile([13, 2], block_size=[8, 2]):
                    if ids[c] < 50:
                        y[i] = c.begin // 8 + 4
    return a


@helion.kernel(**_KERNEL)
def _a_store_in_two_tiles_of_a_branch_beside_a_sum(a, ids, x, out, y):
    for i in hl.grid(8):
        for d in hl.tile(4, block_size=4):
            if ids[d] < 50:
                for c, _e in hl.tile([13, 2], block_size=[8, 2]):
                    if ids[c] < 50:
                        y[i] = c.begin // 8 + 4
            if ids[d] > 60:
                out[0, i] = x[0, d].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_stores_beside_one_that_keeps_its_code(a, ids, x, out, y):
    # The store of the 7 has no mask, as ``last`` is read behind the tile.
    for i in hl.grid(8):
        last = hl.zeros([], dtype=torch.int32)
        for c, _d in hl.tile([13, 4], block_size=[16, 4]):
            y[i] = 4
            if ids[c] < 50:
                y[i] = 5
                a[0, i] = 7
                last = a[0, i]
            out[0, i] = a[0, i]
        out[1, i] = last
    return a


@helion.kernel(**_KERNEL, config=helion.Config(block_sizes=[8]))
def _a_store_in_two_tiles_beside_a_sum(a, ids, x, out, y):
    # The threads 5 to 7 make the store in the first tile, but not in the second one.
    for i in hl.grid(8):
        for c in hl.tile(13):
            if ids[c] < 50:
                y[i] = c.begin // 8 + 4
            if ids[c] > 60:
                out[0, i] = x[0, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_stores_in_a_branch_on_another_tile(a, ids, x, out, y):
    # No barrier can stand in a branch that threads may skip.
    for i in hl.grid(8):
        for c, d in hl.tile([13, 4], block_size=[16, 4]):
            if ids[d] < 50:
                y[i] = 4
                if ids[c] < 50:
                    y[i] = 5
    return a


@helion.kernel(**_KERNEL)
def _two_stores_in_a_loop_on_another_tile(a, ids, x, out, y):
    for i in hl.grid(8):
        for c, d in hl.tile([13, 4], block_size=[16, 4]):
            for _ in hl.grid(ids[d] + 1):
                y[i] = 4
                for _ in hl.grid(ids[c] + 1):
                    y[i] = 5
    return a


@helion.kernel(**_KERNEL)
def _a_store_and_a_load_in_a_branch_on_another_tile(a, ids, x, out, y):
    for i in hl.grid(8):
        for c, d in hl.tile([13, 4], block_size=[16, 4]):
            y[i] = 5
            if ids[d] < 50:
                if ids[c] < 50:
                    a[0, i] = 5
                if a[0, i] == 0:
                    y[i] = 7
    return a


@helion.kernel(**_KERNEL)
def _two_stores_ahead_of_one_that_keeps_its_code(a, ids, x, out, y):
    # The store of the 7 has no mask, as ``last`` is read behind the tile.  A barrier for
    # the load ahead of it would make that of a thread without an element the last one.
    for i in hl.grid(8):
        last = hl.zeros([], dtype=torch.int32)
        for c, _d in hl.tile([13, 4], block_size=[16, 4]):
            y[i] = 4
            if ids[c] < 50:
                y[i] = 5
            out[0, i] = a[0, i]
            if ids[c] < 50:
                a[0, i] = 7
            if ids[c] < 50:
                last = a[0, i]
        out[1, i] = last
    return a


@helion.kernel(**_KERNEL)
def _two_stores_in_a_loop_ahead_of_one_that_keeps_its_code(a, ids, x, out, y):
    # The same where the two stores stand in a loop of their own.
    for i in hl.grid(8):
        last = hl.zeros([], dtype=torch.int32)
        for c, _d in hl.tile([13, 4], block_size=[16, 4]):
            for j in hl.grid(i, i + 1):
                y[j] = 4
                if ids[c] < 50:
                    y[j] = 5
            out[0, i] = a[0, i]
            if ids[c] < 50:
                a[0, i] = 7
            if ids[c] < 50:
                last = a[0, i]
        out[1, i] = last
    return a


@pytest.mark.parametrize(
    "kernel",
    [
        _sum_in_a_while_loop,
        _sum_of_values_from_ahead_of_a_while_loop,
        _sum_in_a_branch_on_a_stored_value,
        _sum_in_a_branch_on_what_a_while_loop_stored,
        _a_value_behind_the_tile,
        _a_stored_value_behind_the_tile,
        _a_value_stored_twice_behind_the_tile,
        _two_stores_beside_a_sum,
        _two_stores_of_two_types_beside_a_sum,
        _two_stores_around_one_at_a_loaded_place,
        _two_stores_beside_a_loaded_length,
        _a_store_in_two_tiles_beside_a_sum,
        _two_stores_in_a_branch_on_another_tile,
        _two_stores_in_a_loop_on_another_tile,
        _a_store_in_two_tiles_of_a_branch,
        _a_store_in_two_tiles_of_a_branch_beside_a_sum,
        _a_store_and_a_load_in_a_branch_on_another_tile,
        _two_stores_beside_one_that_keeps_its_code,
        _two_stores_ahead_of_one_that_keeps_its_code,
        _two_stores_in_a_loop_ahead_of_one_that_keeps_its_code,
    ],
)
def test_threads_that_a_kernel_needs_stay(kernel: helion.Kernel) -> None:
    """Every element passes the test, and so does the zero of a thread without one.

    With the mask on the ``while`` loop, the warp's sum would wait for the threads 13 to
    15, and these would have no ``value`` for ``y``.  With it on the store of ``a[i, 0]``
    alone they would load what another thread stores, and the kernel would be refused.
    With it on the later one of two stores, such a thread would make the older one alone,
    and could make it last, as no barrier stands between the two.  And with it on a store
    ahead of a load, it could load what no thread has stored yet.
    """
    for reverse in (False, True):
        a, ids, x, _out, y = arguments = _arguments(0)
        ids.zero_()
        execute_thread_program(_code(kernel), arguments, reverse_threads=reverse)
        if kernel.name.startswith("_sum_"):
            assert torch.equal(a[:, 0], x.sum(-1).to(torch.int32))
        else:
            assert (y == 5).all()


_ROUNDS = [
    _rounds_that_a_while_loop_makes,
    _rounds_in_int64,
    _rounds_without_a_load,
    _rounds_in_a_branch_that_no_element_takes,
]
# One kernel for each way in which such a loop or load decides: on the place of a load, on
# a branch or a condition around it, and on where a loop begins and how often it runs.
_LOADS_AND_ROUNDS = [
    _a_place_that_a_while_loop_makes,
    _a_place_that_a_load_gives,
    _in_a_branch_on_what_a_while_loop_makes,
    _in_the_condition_of_a_while_loop,
    _in_a_rolled_sum_in_a_condition,
    _in_a_condition_that_comes_again,
    _in_a_condition_that_no_element_comes_to_again,
    _two_rounds_from_an_int64,
    _two_rounds_with_a_barrier,
    _the_same_on_all_threads,
    *_ROUNDS,
]


@pytest.mark.parametrize("kernel", _LOADS_AND_ROUNDS)
def test_what_a_masked_loop_or_load_decides_on_takes_the_mask(
    kernel: helion.Kernel,
) -> None:
    """Every element passes the test. Out of the ``while`` loop, or with a zero for
    ``a[i, 0]``, the threads 13 to 15 come to another place, branch or number of rounds
    than the elements. They would load outside of ``x``, on which the thread model
    raises, or run 2**30 rounds."""
    codes = [_code(kernel)]
    if kernel in {_a_place_that_a_while_loop_makes, _rounds_that_a_while_loop_makes}:
        codes.append(_code(kernel, lanes=True))
    for code in codes:
        assert kernel not in _ROUNDS or re.search(
            r"\n +bound\w* = .* if \(?mask_1\)? else ", code
        )
        _a, ids, _x, out, _y = arguments = _arguments(0)
        ids.zero_()
        execute_thread_program(code, arguments)
        assert (out == 5).all()


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", _LOADS_AND_ROUNDS)
def test_cuda_what_a_masked_loop_or_load_decides_on(kernel: helion.Kernel) -> None:
    _a, ids, _x, out, _y = arguments = _arguments(0, DEVICE)
    ids.zero_()
    kernel(*arguments)
    assert (out == 5).all()


@helion.kernel(**_KERNEL)
def _packed_values_beside_a_store(a, ids, x, out, y):
    # As in ``_with_a_load``: without the mask the kernel would be refused.
    packed = a.view(torch.bfloat16)
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
                values = hl.load_bfloat16_x16_to_float16(packed, ids[0] * 0 + i)
                out[i, c] = values[2].to(torch.int32)
    return a


@helion.kernel(**_KERNEL)
def _packed_values_of_the_tensor_itself(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i * 16] = 4.0
                values = hl.load_bfloat16_x16_to_float16(a, ids[0] * 0 + i)
                out[i, c] = values[0].to(torch.int32)
    return a


def test_a_packed_load_of_the_tensor_itself_takes_the_mask() -> None:
    arguments = (torch.zeros(48, dtype=torch.bfloat16), *_arguments(100)[1:])
    bound = cpu_bind(_packed_values_of_the_tensor_itself, arguments)
    code = bound.to_code(bound.config_spec.default_config())
    loads = re.findall(r"bf16_qword\w* = (.*)", code)
    assert len(loads) == 4 and all(" if mask_" in load for load in loads)


@pytest.mark.parametrize(
    "kernel", [_packed_values_behind_a_while_loop, _packed_values_beside_a_store]
)
def test_packed_loads_take_the_mask_too(kernel: helion.Kernel) -> None:
    loads = re.findall(r"bf16_qword\w* = (.*)", _code(kernel))
    assert len(loads) == 4 and all(" if mask_" in load for load in loads)


@helion.kernel(**_KERNEL)
def _halve_while_a_load_says_so(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            left, place = ids[c], hl.zeros([], dtype=torch.int32)
            while x[i, place] < left:
                left, place = left // 2, place + 1
            out[i, c] = left
    return a


@helion.kernel(**_KERNEL)
def _halve_to_one_and_go_back(a, ids, x, out, y):
    # The first loop decides on the place of the load, and the second one is around it.
    for i in hl.grid(3):
        for c in hl.tile(13):
            left, place = ids[c], hl.zeros([], dtype=torch.int32)
            while left != 1:
                left, place = left // 2, place + 1
            while place != 0:
                left, place = left + x[i, place], place - 1
            out[i, c] = left
    return a


@pytest.mark.parametrize(
    "kernel",
    [_halve_to_one_with_loads, _halve_while_a_load_says_so, _halve_to_one_and_go_back],
)
def test_a_load_in_a_masked_loop_takes_no_mask(kernel: helion.Kernel) -> None:
    """The threads that stay out of the loop make none of the loads in its body, and that
    of its condition once, where it stood before."""
    code = _code(kernel)
    assert "while_cond = mask_1 and " in code
    loads = re.findall(r"^ +load\w* = (\(x\.iterator.*)", code, re.MULTILINE)
    assert loads and not any("mask" in load for load in loads)


@helion.kernel(**_KERNEL)
def _without_an_end(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                while True:
                    pass
            out[i, c] = ids[c]
    return a


def test_a_while_loop_without_an_end_that_no_element_comes_to() -> None:
    code = _code(_without_an_end)
    assert re.findall(r"while_cond\w* = (.*)", code) == ["mask_1 and True"] * 2
    _a, ids, _x, out, _y = arguments = _arguments(100)
    execute_thread_program(code, arguments)
    assert (out == ids).all()


@helion.kernel(**_KERNEL)
def _beside_a_load_of_another_place_in_a_loop(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                for _ in hl.grid(2):
                    a[i, 1] = a[i, 0] + 4
    return a


@helion.kernel(**_KERNEL)
def _beside_a_load_that_reads_it_back(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 1] = a[i, 0] + 4
                y[i] = a[i, 1]
    return a


@pytest.mark.parametrize(
    "kernel",
    [_beside_a_load_of_another_place_in_a_loop, _beside_a_load_that_reads_it_back],
)
def test_a_load_of_another_place_takes_no_mask(kernel: helion.Kernel) -> None:
    """``a[i, 0]`` has none of the elements that the store writes.  With the mask each thread
    would have a value of its own, and so the two stores of ``a[i, 1]`` would race."""
    code = _code(kernel)
    (load,) = re.findall(r"^ +load_1 = (\(a\.iterator.*)", code, re.MULTILINE)
    assert "mask" not in load
    for first, reverse in itertools.product((100, 49), (False, True)):
        a, *_ = arguments = _arguments(first)
        execute_thread_program(code, arguments, reverse_threads=reverse)
        assert (a[:, 1] == (4 if first < 50 else 0)).all()


@helion.kernel(**_KERNEL)
def _beside_a_load_of_another_column(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            out[i, 1] = a[i, 0]
            if ids[c] < 50:
                a[i, 1] = 4
            if ids[c] < 200:
                out[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _beside_a_sum_in_rounds_of_another_dim(a, ids, x, out, y):
    for i in hl.grid(3):
        for c, d in hl.tile([13, 8], block_size=[16, 4]):
            if ids[c] < 50:
                a[i, 0] = d.begin + 4
            if ids[c] > 200:
                out[i, d] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _a_flag_in_two_tiles_beside_a_sum(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13, block_size=8):
            if ids[c] < 50:
                a[i, 0] = 4
            if ids[c] > 200:
                out[i, 0] = x[i, c].sum(-1)
    return a


@pytest.mark.parametrize(
    "kernel",
    [
        _beside_a_sum_in_rounds_of_another_dim,
        _a_flag_in_two_tiles_beside_a_sum,
    ],
)
def test_a_store_that_needs_no_order_takes_the_mask(kernel: helion.Kernel) -> None:
    """No barrier can stand in these kernels.  The dim ``d`` has two tiles, but the same
    three threads have no element of ``c`` in both.  And a flag has the same value
    whoever sets it last."""
    a, *_ = arguments = _arguments(100)
    execute_thread_program(_code(kernel), arguments)
    assert not a.any()


@helion.kernel(**_KERNEL)
def _two_zeros_beside_a_sum(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            a[i, 0] = 0.0
            if ids[c] < 50:
                a[i, 0] = -0.0
            if ids[c] < 200:
                out[i, 0] = x[i, c].sum(-1)
    return a


def test_two_zeros_are_no_flag() -> None:
    """Each thread ends with the negative one.  With the mask on it, a thread past the end
    would make the positive one alone, and maybe last."""

    def arguments() -> tuple[torch.Tensor, ...]:
        _a, ids, *rest = _arguments(0)
        return torch.ones(3, 2), ids.zero_(), *rest

    bound = cpu_bind(_two_zeros_beside_a_sum, arguments())
    code = bound.to_code(bound.config_spec.default_config())
    for reverse in (False, True):
        a, *rest = arguments()
        execute_thread_program(code, (a, *rest), reverse_threads=reverse)
        assert torch.signbit(a[:, 0]).all()


@helion.kernel(**_KERNEL)
def _beside_a_load_through_a_pointer(a, ids, x, out, pointers):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 0] = 4
            if ids[c] < 200:
                member = hl.stacktensor_like(x, pointers[0].to(torch.uint64))
                out[i, 0] = member[i, c].sum(-1)
    return a


def test_a_store_beside_a_load_through_a_pointer_takes_the_mask() -> None:
    """Nothing tells the two apart.  But the load has the mask of the tile from its own
    dim, so a thread without an element makes neither."""
    a, ids, x, out, _y = _arguments(0)
    pointers = torch.tensor([x.data_ptr()])
    bound = cpu_bind(_beside_a_load_through_a_pointer, (a, ids, x, out, pointers))
    code = bound.to_code(bound.config_spec.default_config())
    ahead = code[: code.index(".store(cutlass.Int32(4))")].splitlines()
    assert ahead[-2].strip() == "if mask_1:", code


@helion.kernel(**_KERNEL)
def _two_names_of_one_element(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            a[i, None, 0, 1] = 6
            if ids[c] < 50:
                a[i, 0, 1, None] = 9
            if ids[c] < 200:
                out[i, 0] = x[i, c].sum(-1)
    return a


@helion.kernel(**_KERNEL)
def _two_columns_of_an_expanded_row(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            a[i, 0, 0] = 6
            if ids[c] < 50:
                a[i, 0, 1] = 9
            if ids[c] < 200:
                out[i, 0] = x[i, c].sum(-1)
    return a


@pytest.mark.parametrize(
    ("kernel", "columns"),
    [(_two_names_of_one_element, 2), (_two_columns_of_an_expanded_row, 1)],
)
def test_two_names_of_one_element_meet(kernel: helion.Kernel, columns: int) -> None:
    """``None`` takes no dim: both stores are to ``a[i, 0, 1]``.  And the columns of a row
    that ``expand`` made are one element.

    No barrier can stand between the stores beside this sum.  With the mask on the 9, a
    thread past the end would make the 6 alone, and maybe last.
    """

    def arguments() -> tuple[torch.Tensor, ...]:
        _a, ids, *rest = _arguments(0)
        a = torch.zeros(3, 2, columns, dtype=torch.int32).expand(3, 2, 2)
        return a, ids.zero_(), *rest

    bound = cpu_bind(kernel, arguments())
    code = bound.to_code(bound.config_spec.default_config())
    for reverse in (False, True):
        a, *rest = arguments()
        execute_thread_program(code, (a, *rest), reverse_threads=reverse)
        assert (a[:, 0, 1] == 9).all()


def test_a_store_beside_a_load_of_another_column_takes_the_mask() -> None:
    """No barrier can stand beside the sum, and none has to: the load is of ``a[i, 0]``."""
    for reverse in (False, True):
        a, *_ = arguments = _arguments(100)
        code = _code(_beside_a_load_of_another_column)
        execute_thread_program(code, arguments, reverse_threads=reverse)
        assert not a.any()


@helion.kernel(**_KERNEL)
def _in_a_while_loop_that_each_thread_runs_alike(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            for _ in hl.grid(ids[c] - 98):
                n = ids[3] - 100
                while n < 2:
                    a[i, 1], n = a[i, 0] + 4, n + 1
    return a


@helion.kernel(**_KERNEL)
def _in_such_a_while_loop_between_two_root_loops(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 2] = 5
    for i in hl.grid(3):
        for c in hl.tile(13):
            for _ in hl.grid(ids[c] - 98):
                n = ids[3] - 100
                while n < 2:
                    a[i, 1], n = a[i, 0] + 4, n + 1
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 3] = 6
    return a


@helion.kernel(**_KERNEL)
def _two_tiles_of_a_branch_between_two_root_loops(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 2] = 5
    for i in hl.grid(3):
        for d in hl.tile(4, block_size=4):
            if ids[d] < 200:
                for c, _e in hl.tile([13, 2], block_size=[8, 2]):
                    if ids[c] < 200:
                        a[i, 1] = c.begin // 8 + 3
    for i in hl.grid(3):
        for c in hl.tile(13):
            if ids[c] < 50:
                a[i, 3] = 6
    return a


@pytest.mark.parametrize(
    "kernel",
    [
        _in_a_while_loop_that_each_thread_runs_alike,
        _in_such_a_while_loop_between_two_root_loops,
        _two_tiles_of_a_branch_between_two_root_loops,
    ],
)
def test_a_root_loop_that_is_refused_with_the_masks_goes_without(kernel) -> None:
    """The barrier pass takes ``n`` for another value on each thread if the mask is in the
    condition, and no barrier can stand in the outer loop, which has another length on each.
    The stores in the other root loops keep their masks.

    while_cond = mask_1 and n < 2
    """
    code = _code(kernel)
    assert not any("mask" in test for test in re.findall(r"while_cond\w* = (.*)", code))
    a, *_ = arguments = _arguments(100)
    execute_thread_program(code, arguments)
    assert a[:, 1].tolist() == [4] * 3
    assert not a[:, 2:].any()


@helion.kernel(**_KERNEL)
def _sums_in_place(a, ids, x, out, y):
    for i in hl.grid(3):
        for c in hl.tile(13):
            total = hl.zeros([], dtype=torch.int32)
            for near in hl.grid(c.index):
                total = total + a[i, near]
            a[i, c] = total
    return a


def test_a_load_beside_a_store_at_the_tile_itself_takes_no_mask() -> None:
    # (The mask of each load can cost half the speed of such a loop.)
    (load,) = re.findall(
        r"^ +load\w* = (\(a\.iterator.*)", _code(_sums_in_place), re.MULTILINE
    )
    assert "mask" not in load
