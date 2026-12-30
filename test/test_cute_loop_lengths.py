"""Loops that the threads of a CTA run a different number of times (``cute/loop_lengths.py``)."""

from __future__ import annotations

import ast
import functools

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_model import execute_thread_program
from helion.autotuner import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_KERNEL = {"backend": "cute", "static_shapes": True, "autotune_effort": "none"}


def _arguments(row: int = 8) -> tuple[torch.Tensor, ...]:
    """``a``, whose rows begin ``row`` elements apart, ``ids``, ``x`` and ``out``."""
    ids = torch.tensor([3, 1, 0, 2, 1, 3, 2, 0], dtype=torch.int32)
    x = (torch.arange(64, dtype=torch.int32) * 7 % 11).view(8, 8)
    a = torch.zeros(64, dtype=torch.int32).as_strided((8, 8), (row, 1))
    return a, ids, x, torch.zeros_like(x)


@functools.cache
def _code(
    kernel: object,
    sizes: tuple[int, ...] | None = None,
    *,
    threads: tuple[int, ...] | None = None,
    tiles: int = 1,
    row: int = 8,
) -> str:
    """The code with ``tiles`` tiles in a block, and tiles of eight elements unless ``sizes`` says so."""
    bound = cpu_bind(kernel, _arguments(row))
    default = bound.config_spec.default_config().config
    config = {
        **default,
        "block_sizes": list(sizes or [8] * len(default["block_sizes"])),
    }
    if threads:
        config["num_threads"] = list(threads)
    if tiles > 1:
        config["cute_tiles_per_block"] = tiles
    return bound.to_code(helion.Config(**config))


def _barriers_inside(code: str, kind: type[ast.For | ast.If], depth: int) -> int:
    """The barriers under at least ``depth`` nested statements of ``kind``."""

    def count(node: ast.AST, around: int) -> int:
        if isinstance(node, ast.Call):
            return ast.unparse(node) == "cute.arch.sync_threads()" and around >= depth
        around += isinstance(node, kind)
        return sum(count(child, around) for child in ast.iter_child_nodes(node))

    return count(ast.parse(code), 0)


def _exchange(a, ids, x, out, i, c):
    """Another thread stores the element that is loaded: that takes a barrier."""
    hl.store(a, [i, c], hl.load(x, [i, c]))
    hl.store(out, [i, c], hl.load(a, [i, hl.load(ids, [i])]).expand(c))


# Loops that every thread runs equally often.


@helion.kernel(**_KERNEL)
def _the_length_of_the_row(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            for _ in hl.grid((ids[i.begin] + 1) * 2):
                _exchange(a, ids, x, out, i.begin, c)
    return out


@helion.kernel(**_KERNEL)
def _the_largest_of_the_tile(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(x[i, c].amax(-1)):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_branch_on_the_row(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = ids[i] + 1
            if ids[i] > 1:
                n = n + 1
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _three_beside_each_element(a, ids, x, out):
    # Another range on each thread, and three iterations on all of them.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(c.index - 1, c.index + 2):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _two_from_a_loaded_place(a, ids, x, out):
    # Nothing writes ``ids``, so both loads of it give a thread the same.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c] * 3, 2 + ids[c] * 3):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _two_from_a_place_that_is_chosen_twice(a, ids, x, out):
    # Each one is a tensor of its own, made with keyword arguments.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(
                torch.where(c.index > 3, ids[i], 1) - 1,
                torch.where(c.index > 3, ids[i], 1) + 1,
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_sum_with_a_tunable_that_is_computed_twice(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            h = hl.register_tunable("h", EnumFragment(choices=(-0.5, 0.1)))
            row = x[i, :]
            value = x[i, c].to(torch.float32)
            low = torch.where(c.index > 3, value, h + 0.3 + row.size(0))
            high = torch.where(c.index > 3, value, h + 0.3 + x.size(1))
            for _ in hl.grid(
                (low > 7.8).to(torch.int32), (high > 7.8).to(torch.int32) + 1
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _two_rows_of_each_element(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(c.index * 2, (c.index + 1).to(torch.int64) * 2):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_sum_of_many_equal_values(a, ids, x, out):
    # The begin holds the index 2 ** 24 times, and the end does too.
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = c.index
            for _ in range(24):
                n = n + n
            for _ in hl.grid(n, n + 2):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_length_of_the_row_for_each_element(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(hl.full([c], ids[i], dtype=torch.int32)):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_length_of_the_row_through_assembly(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            length = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [ids[i].expand(c)], torch.int32, True, 1
            )
            for _ in hl.grid(length):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_length_from_an_assembly_with_two_results(a, ids, x, out):
    # All threads of a block read one number for it.
    read = "mov.b32 $0, $2; mov.u32 $1, %ctaid.x;"
    kinds = (torch.int32, torch.int32)
    for i in hl.grid(8):
        for c in hl.tile(8):
            length, block = hl.inline_asm_elementwise(
                read, "=r,=r,r", [ids[i].expand(c)], kinds, True, 1
            )
            for _ in hl.grid(length + block):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_iterations_of_another_loop(a, ids, x, out):
    # It begins elsewhere on each thread and adds three on all of them.
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = ids[i]
            for _ in hl.grid(c.index - 1, c.index + 2):
                n = n + 1
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_size_and_the_number_of_tiles(a, ids, x, out):
    # The outer loop has two tiles of two elements on every thread, from another place on.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for t in hl.tile(c.index, c.index + 4, block_size=2):
                size = hl.full([c], t.block_size, dtype=torch.int32)
                for _ in hl.grid(size * t.count):
                    _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _one_iteration_around_a_tile(a, ids, x, out):
    # No later iteration sees the length that thread 1 leaves.
    for i in hl.grid(8):
        n = ids[i] + 1
        for _ in hl.grid(0, 1, 1):
            for _ in hl.grid(1, 0, -1):
                for c in hl.tile(8):
                    for _ in hl.grid(n):
                        _exchange(a, ids, x, out, i, c)
                    if c.index == 1:
                        n = n + 2
    return out


@helion.kernel(**_KERNEL)
def _an_old_count(a, ids, x, out):
    # The leader of the tile counts and tells the others.
    count = torch.zeros_like(ids)
    for i in hl.grid(8):
        count[i] = 1
        for c in hl.tile(8):
            for _ in hl.grid(hl.atomic_add(count, [i], 1)):
                _exchange(a, ids, x, out, i, c)
    return out


# Loops that some threads run more often than others.


@helion.kernel(**_KERNEL)
def _a_branch_on_the_element(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = ids[i] * 0
            if c.index == 1:
                n = n + 2
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_loaded_element(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_masked_load(a, ids, x, out):
    # The length of the row, and none where the mask of the element is false.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(hl.load(ids, [i], extra_mask=c.index > 3)):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _one_place_that_changes(a, ids, x, out):
    # Another thread can store the element between the two loads.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(a[i, ids[c]], a[i, ids[c]] + 2):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_index_in_steps(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(0, c.index, 2):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_while_on_the_index(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = ids[i] * 0
            while n < c.index:
                n = n + 1
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_loop_of_another_length(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            n = ids[i] * 0
            for _ in hl.grid(ids[c]):
                n = n + 1
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_later_tile(a, ids, x, out):
    # The first tile has the length of the row, the next one another on thread 1.
    for i in hl.grid(8):
        n = ids[i]
        for c in hl.tile(8):
            for _ in hl.grid(n):
                _exchange(a, ids, x, out, i, c)
            if c.index == 1:
                n = n + 2
    return out


@helion.kernel(**_KERNEL)
def _a_later_iteration_of_a_loop_down(a, ids, x, out):
    # The step is -2, so the loop around the tile has three iterations.
    for i in hl.grid(8):
        n = ids[i]
        for _ in hl.grid(4, -1, -2):
            for c in hl.tile(8):
                for _ in hl.grid(n):
                    _exchange(a, ids, x, out, i, c)
                if c.index == 1:
                    n = n + 2
    return out


@helion.kernel(**_KERNEL)
def _two_views_of_one_tensor(a, ids, x, out):
    # The barrier pass takes both names for one tensor and compares the subscripts.
    ahead = a[:, 1:]
    for i in hl.grid(8):
        for c in hl.tile(7):
            for _ in hl.grid(ids[c]):
                a[i, c] = x[i, c]
                out[i, c] = ahead[i, c]
    return out


@helion.kernel(**_KERNEL)
def _the_sign_of_a_zero(a, ids, x, out):
    # The bounds differ by it on the first four threads only.
    for i in hl.grid(8):
        for c in hl.tile(8):
            value = x[i, c].to(torch.float32)
            low = torch.where(c.index > 3, value, 0.0).view(torch.int32)
            high = torch.where(c.index > 3, value, -0.0).view(torch.int32)
            for _ in hl.grid((low < 0).to(torch.int32), (high < 0).to(torch.int32) + 1):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_sum_with_a_tunable_in_two_orders(a, ids, x, out):
    # For a row of 8, -0.5 + 0.3 + 8 is 7.8, and -0.5 + (0.3 + 8) is the next double.
    for i in hl.grid(8):
        for c in hl.tile(8):
            h = hl.register_tunable("h", EnumFragment(choices=(-0.5, 0.1)))
            row = x[i, :]
            value = x[i, c].to(torch.float64)
            low = torch.where(c.index > 3, value, h + 0.3 + row.size(0))
            high = torch.where(c.index > 3, value, h + (0.3 + x.size(1)))
            for _ in hl.grid(
                (low > 7.8).to(torch.int32), (high > 7.8).to(torch.int32) + 1
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_rounded_sum_beside_a_grid_index(a, ids, x, out):
    # For h = -0.5 the rounded sum is 4.0, but the code has i + h + 4.0: 3.5 in row 0.
    for i in hl.grid(8):
        for c in hl.tile(8):
            h = hl.register_tunable("h", EnumFragment(choices=(-0.5, 0.1)))
            rounded = (h + 9007199254740992.0) - 9007199254740988.0
            value = x[i, c].to(torch.float64)
            low = torch.where(c.index > 3, value, i + rounded)
            high = torch.where(c.index > 3, value, i + 4.0)
            for _ in hl.grid(
                (low > 3.75).to(torch.int32), (high > 3.75).to(torch.int32) + 1
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**{**_KERNEL, "static_shapes": False})
def _two_numbers_of_the_host_with_one_name(a, ids, x, out):
    # For 8 columns 3.500000238418579 and 3.5 in fp32, but one number in 15 digits.
    p = x.size(1) / 2.2857142078633235
    q = x.size(1) / 2.285714207863324
    for i in hl.grid(8):
        for c in hl.tile(8):
            value = x[i, c].to(torch.float32)
            low = torch.where(c.index > 3, value, p)
            high = torch.where(c.index > 3, value, q)
            for _ in hl.grid(
                (low > 3.5).to(torch.int32), (high > 3.5).to(torch.int32) + 1
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _two_numbers_of_a_row_with_one_name(a, ids, x, out):
    # The same two numbers.  A nested loop reads them through a slice, so that they are
    # known only when the size of the row is.
    for i in hl.grid(8):
        for c in hl.tile(8):
            size = x[i, :].size(0)
            both = slice(size / 2.2857142078633235, size / 2.285714207863324)
            for _ in hl.grid(ids[i]):
                value = x[i, c].to(torch.float32)
                low = torch.where(c.index > 3, value, getattr(both, "start"))  # noqa: B009
                high = torch.where(c.index > 3, value, getattr(both, "stop"))  # noqa: B009
                for _ in hl.grid(
                    (low > 3.5).to(torch.int32), (high > 3.5).to(torch.int32) + 1
                ):
                    _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _two_types_of_one_number(a, ids, x, out):
    # In float16 2049 is 2048.
    for i in hl.grid(8):
        for c in hl.tile(8):
            low = torch.scalar_tensor(2049, dtype=torch.float16).to(torch.int32)
            high = torch.scalar_tensor(2049, dtype=torch.float32).to(torch.int32)
            for _ in hl.grid(
                torch.where(c.index > 3, ids[i], low),
                torch.where(c.index > 3, ids[i], high) + 1,
            ):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_place_of_a_tile(a, ids, x, out):
    # The outer loop has two iterations on every thread, from another place on.
    for i in hl.grid(8):
        for c in hl.tile(8):
            for t in hl.tile(c.index, c.index + 4, block_size=2):
                for _ in hl.grid(t.begin):
                    _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _a_ticket_of_each_thread(a, ids, x, out):
    count = torch.zeros_like(ids)
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(hl.atomic_add(count, [ids[i][None]], 1)):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_largest_of_a_ticket_and_three_more(a, ids, x, out):
    # The maximum goes over four numbers of each thread, not over the threads.
    count = torch.zeros_like(ids)
    for i in hl.grid(8):
        for c in hl.tile(8):
            ticket = hl.atomic_add(count, [ids[i][None]], 1)
            for _ in hl.grid((ticket + hl.arange(4, dtype=torch.int32)).amax(-1)):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _an_old_maximum(a, ids, x, out):
    # Every thread takes its own part in the maximum.
    count = torch.zeros_like(ids)
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(hl.atomic_max(count, [i], x[i, c])):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _an_old_maximum_of_equal_values(a, ids, x, out):
    # One thread gets zero, the others what it left.
    count = torch.zeros_like(ids)
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(hl.atomic_max(count, [i], ids[i].expand(c))):
                _exchange(a, ids, x, out, i, c)
    return out


@helion.kernel(**_KERNEL)
def _the_number_of_the_thread(a, ids, x, out):
    read = "mov.u32 $0, %tid.x;"
    for i in hl.grid(8):
        for c in hl.tile(8):
            thread = hl.inline_asm_elementwise(read, "=r", [], torch.int32, True, 1)
            for _ in hl.grid(thread):
                _exchange(a, ids, x, out, i, c)
    return out


# One kernel for each way in which a length is the same on all threads.
@pytest.mark.parametrize(
    "kernel",
    [
        _the_length_of_the_row,
        _the_largest_of_the_tile,
        _a_branch_on_the_row,
        _three_beside_each_element,
        _two_from_a_loaded_place,
        _two_from_a_place_that_is_chosen_twice,
        _a_sum_with_a_tunable_that_is_computed_twice,
        _two_rows_of_each_element,
        _a_sum_of_many_equal_values,
        _the_length_of_the_row_for_each_element,
        _the_length_of_the_row_through_assembly,
        _the_length_from_an_assembly_with_two_results,
        _the_iterations_of_another_loop,
        _the_size_and_the_number_of_tiles,
        _one_iteration_around_a_tile,
        _an_old_count,
    ],
)
def test_a_loop_that_all_threads_run_equally_often_keeps_its_barrier(kernel) -> None:
    code = _code(kernel)
    assert _barriers_inside(code, ast.For, 2), code


def test_the_threads_of_such_a_loop_meet_at_its_barriers() -> None:
    # The model fails if a thread waits at a barrier that another one does not reach.
    for kernel in (
        _the_length_of_the_row,
        _the_largest_of_the_tile,
        _a_branch_on_the_row,
        _three_beside_each_element,
        _two_from_a_loaded_place,
        _two_from_a_place_that_is_chosen_twice,
        _a_sum_with_a_tunable_that_is_computed_twice,
        _two_rows_of_each_element,
        _the_iterations_of_another_loop,
        _the_size_and_the_number_of_tiles,
        _one_iteration_around_a_tile,
    ):
        arguments = _arguments()
        _a, ids, x, _out = arguments
        run = execute_thread_program(_code(kernel), arguments)
        expected = x.gather(1, ids[:, None].long()).expand(8, 8)
        assert torch.equal(run.result, expected), kernel.name


# One kernel for each way in which a thread's own element can decide a length.
@pytest.mark.parametrize(
    "kernel",
    [
        _a_branch_on_the_element,
        _a_loaded_element,
        _a_masked_load,
        _one_place_that_changes,
        _the_index_in_steps,
        _a_while_on_the_index,
        _a_loop_of_another_length,
        _a_later_iteration_of_a_loop_down,
        _two_views_of_one_tensor,
        _the_sign_of_a_zero,
        _a_sum_with_a_tunable_in_two_orders,
        _a_rounded_sum_beside_a_grid_index,
        _two_numbers_of_the_host_with_one_name,
        _two_numbers_of_a_row_with_one_name,
        _two_types_of_one_number,
        _the_place_of_a_tile,
        _a_ticket_of_each_thread,
        _the_largest_of_a_ticket_and_three_more,
        _an_old_maximum,
        _an_old_maximum_of_equal_values,
        _the_number_of_the_thread,
    ],
)
def test_a_barrier_in_a_loop_that_a_thread_may_skip_is_refused(kernel) -> None:
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel)


def test_a_length_that_a_tile_leaves_for_the_next_one() -> None:
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(_a_later_tile, (4,))
    # A tile of all eight elements is the only one.
    code = _code(_a_later_tile, (8,))
    assert _barriers_inside(code, ast.For, 2), code


@helion.kernel(**_KERNEL)
def _a_sum_over_two_warps(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            total = x[i, 0].to(torch.int64) * 0
            for _ in hl.grid(ids[c]):
                total = total + x[:, :].sum((0, 1))
            out[i, c] = total
    return out


@helion.kernel(**_KERNEL)
def _a_scan_over_two_warps(a, ids, x, out):
    values, sums = x.view(64), out.view(64)
    for c in hl.tile(64):
        for _ in hl.grid(values[c]):
            sums[c] = torch.cumsum(values[c], -1, dtype=torch.int32)
    return out


@helion.kernel(**_KERNEL)
def _a_sum_of_two_elements_on_each_thread(a, ids, x, out):
    # The threads add up their own elements first, in a loop that is split later.
    flat = x.view(64)
    for i in hl.grid(8):
        for c in hl.tile(8):
            total = x[i, 0].to(torch.int64) * 0
            for _ in hl.grid(ids[c]):
                for k in hl.tile(64):
                    total = total + flat[k].sum(-1)
            out[i, c] = total
    return out


# The kernel, and its block sizes and threads if they are not the default.
@pytest.mark.parametrize(
    ("kernel", "sizes", "threads"),
    [
        (_a_sum_over_two_warps, None, None),
        (_a_scan_over_two_warps, (64,), None),
        (_a_sum_of_two_elements_on_each_thread, (8, 64), (8, 32)),
    ],
)
def test_a_lowering_with_a_barrier_of_its_own_is_refused_in_such_a_loop(
    kernel, sizes, threads
) -> None:
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel, sizes, threads=threads)


@helion.kernel(**_KERNEL)
def _an_old_value_from_the_leader(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                out[i, c] = x[i, c] + hl.atomic_add(a, [i, 0], 1)
    return out


@helion.kernel(**_KERNEL)
def _an_acquire_and_release(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                hl.atomic_add(a, [i, 0], 1, sem="acq_rel")
    return a


@helion.kernel(**_KERNEL)
def _an_old_value_of_each_thread(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                out[i, c] = x[i, c] + hl.atomic_add(a, [i, ids[i][None]], 1)
    return out


@helion.kernel(**_KERNEL)
def _a_maximum_and_an_add(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                hl.atomic_max(a, [i, 0], x[i, c])
                hl.atomic_add(a, [i, 0], 1)
    return a


@pytest.mark.parametrize(
    "kernel", [_an_old_value_from_the_leader, _an_acquire_and_release]
)
def test_an_atomic_with_barriers_around_it_is_refused_in_such_a_loop(kernel) -> None:
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel)


@helion.kernel(**_KERNEL)
def _two_halves_of_one_tensor(a, ids, x, out):
    # In a branch the walk over the accesses orders no two tensors on CuTe.
    left, right = a[:, :4], a[:, 4:]
    for i in hl.grid(8):
        for c in hl.tile(4):
            for _ in hl.grid(ids[c]):
                if x[i, c] > 3:
                    left[i, c] = x[i, c]
                    out[i, c] = right[i, c]
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        _an_old_value_of_each_thread,
        _a_maximum_and_an_add,
        _two_halves_of_one_tensor,
    ],
)
def test_such_a_loop_that_needs_no_barrier_has_none(kernel) -> None:
    code = _code(kernel)
    assert not _barriers_inside(code, ast.For, 2), code


def _store_a_row_and_load_the_next(a, ids, x, out):
    for c in hl.tile(8):
        for _ in hl.grid(ids[c]):
            a[1, c] = x[0, c]
            out[0, c] = a[2, c]
    return out


def test_rows_that_may_overlap_need_a_barrier_that_their_subscripts_do_not_show() -> (
    None
):
    kernel = helion.kernel(**_KERNEL)(_store_a_row_and_load_the_next)
    code = _code(kernel)
    assert not _barriers_inside(code, ast.For, 1), code
    # The last element of a row is the first one of the next.
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel, row=7)
    # Only the launch knows where the rows lie.
    any_shape = helion.kernel(**{**_KERNEL, "static_shapes": False})
    with pytest.raises(exc.BackendUnsupported, match="static_shapes=True can rule"):
        _code(any_shape(_store_a_row_and_load_the_next))


@helion.kernel(**_KERNEL)
def _a_length_from_a_tile_of_two_dims(a, ids, x, out):
    for i, c in hl.tile([8, 8]):
        for _ in hl.grid(ids[i]):
            a[i, c] = x[i, c]
            out[i, c] = a[i, 7 - c.index]
    return out


def test_a_tile_with_one_element_for_all_threads_gives_one_length() -> None:
    kernel = _a_length_from_a_tile_of_two_dims
    code = _code(kernel, (1, 8))
    assert _barriers_inside(code, ast.For, 1), code
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel, (2, 8))


@helion.kernel(**_KERNEL)
def _a_branch_on_the_place_of_the_tile(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            if ids[i.begin] > 1:
                _exchange(a, ids, x, out, i.begin, c)
    return out


@helion.kernel(**_KERNEL)
def _a_maximum_for_each_tile(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            for _ in hl.grid(x[i.begin, c].amax(-1)):
                _exchange(a, ids, x, out, i.begin, c)
    return out


# With four tiles to a CTA, each has threads of its own.
@pytest.mark.parametrize(
    ("kernel", "kind"),
    [
        (_the_length_of_the_row, ast.For),
        (_a_maximum_for_each_tile, ast.For),
        (_a_branch_on_the_place_of_the_tile, ast.If),
    ],
)
def test_the_tiles_that_a_cta_runs_side_by_side_differ(kernel, kind) -> None:
    code = _code(kernel)
    assert _barriers_inside(code, kind, 1), code
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel, tiles=4)


@helion.kernel(**_KERNEL)
def _a_sum_in_a_branch_on_the_tile(a, ids, x, out):
    values = x.view(64)
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(64):
            if ids[i.begin] > 1:
                out[i.begin, 0] = values[c].sum(-1)
    return out


@helion.kernel(**_KERNEL)
def _a_maximum_in_a_while_on_the_tile(a, ids, x, out):
    values = x.view(64)
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(64):
            n = ids[i.begin]
            while n > 0:
                out[i.begin, 0] = values[c].amax(-1)
                n = n - 1
    return out


@helion.kernel(**_KERNEL)
def _a_sum_in_a_branch_on_the_thread(a, ids, x, out):
    # Along x lie the tiles, and the threads of a tile along y.
    read = "mov.u32 $0, %tid.x;"
    values = x.view(64)
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(64):
            thread = hl.inline_asm_elementwise(read, "=r", [], torch.int32, True, 1)
            if thread == 0:
                out[i.begin, 0] = values[c].sum(-1)
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        _a_sum_in_a_branch_on_the_tile,
        _a_maximum_in_a_while_on_the_tile,
        _a_sum_in_a_branch_on_the_thread,
    ],
)
def test_two_warps_combine_the_values_of_a_tile_only_if_all_of_them_do(kernel) -> None:
    # Four tiles with 16 threads each: one tile lies in two warps, between the others.
    with pytest.raises(exc.BackendUnsupported, match="that some threads may skip"):
        _code(kernel, (64,), threads=(16,), tiles=4)


@helion.kernel(**_KERNEL)
def _as_many_iterations_as_tiles(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            for _ in hl.grid(i.count):
                _exchange(a, ids, x, out, i.begin, c)
    return out


def test_the_number_of_tiles_is_the_same_for_all_of_them() -> None:
    kernel = _as_many_iterations_as_tiles
    code = _code(kernel, tiles=4)
    assert _barriers_inside(code, ast.For, 1), code
    arguments = _arguments()
    _a, ids, x, _out = arguments
    run = execute_thread_program(code, arguments)
    assert torch.equal(run.result, x.gather(1, ids[:, None].long()).expand(8, 8))


@helion.kernel(**_KERNEL)
def _three_iterations_on_each_tile(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            n, total = ids[i] * 0, x[i, c] * 0
            while n < 3:
                n, total = n + 1, total + x[i, c].amax(-1)
            out[i, c] = total
    return out


def test_a_count_that_begins_at_zero_is_the_same_for_all_tiles() -> None:
    # The maximum over a tile in two warps brings a barrier.
    arguments = _arguments()
    x = arguments[2]
    with cpu_target():
        code = _code(_three_iterations_on_each_tile, threads=(8,), tiles=8)
    run = execute_thread_program(code, arguments)
    assert torch.equal(run.result, 3 * x.amax(1, keepdim=True).expand(8, 8))


@helion.kernel(**_KERNEL)
def _a_tunable_of_two_types(a, ids, x, out):
    # The loop makes the pass follow the kernel's values, the product among them.
    for i in hl.grid(8):
        n = hl.register_tunable("n", EnumFragment(choices=(True, 2)))
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                out[i, c] = x[i, c] * n
    return out


def test_a_tunable_that_is_a_bool_or_a_number_compiles() -> None:
    bound = cpu_bind(_a_tunable_of_two_types, _arguments())
    default = bound.config_spec.default_config().config
    for n in (True, 2):
        code = bound.to_code(helion.Config(**{**default, "n": n}))
        assert "store" in code


@helion.kernel(**_KERNEL)
def _two_nests_that_share_their_sizes(a, ids, x, out):
    # Each size is that of an outer loop once, and once that of a loop over its tiles.
    p, q = hl.register_block_size(8), hl.register_block_size(8)
    for _ in hl.grid(1):
        for r in hl.tile(8, block_size=p):
            for s in hl.tile(r.count, block_size=q):
                a[r, s] = x[r, s]
        for u in hl.tile(8, block_size=q):
            for v in hl.tile(u.count, block_size=p):
                out[u, v] = x[u, v]
    return out


def test_loops_as_long_as_the_number_of_tiles_of_one_another() -> None:
    code = _code(_two_nests_that_share_their_sizes, (1, 4))
    assert "sync_threads" not in code, code


@helion.kernel(**_KERNEL)
def _a_byte_as_bool(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            true = x[i, c].to(torch.uint8).view(torch.bool)
            out[i, c] = torch.where(true, 1, 0)
    return out


@helion.kernel(**_KERNEL)
def _a_byte_as_bool_in_an_uneven_loop(a, ids, x, out):
    for i in hl.tile(8, block_size=1):
        for c in hl.tile(8):
            for _ in hl.grid(ids[c]):
                true = x[i, c].to(torch.uint8).view(torch.bool)
                out[i, c] = torch.where(true, 1, 0)
    return out


@pytest.mark.parametrize(
    ("kernel", "tiles", "barriers"),
    [
        (_a_byte_as_bool, 1, 1),
        # The memory between the two types would be that of one tile.
        (_a_byte_as_bool, 4, 0),
        (_a_byte_as_bool_in_an_uneven_loop, 1, 0),
    ],
)
def test_a_byte_as_bool_takes_a_barrier_only_where_all_threads_meet(
    kernel: helion.Kernel, tiles: int, barriers: int
) -> None:
    code = _code(kernel, tiles=tiles)
    assert code.count("cute.arch.sync_threads()") == barriers, code
    assert ("view_dtype_smem" in code) == bool(barriers), code


@helion.kernel(**_KERNEL)
def _the_byte_of_a_comparison(a, ids, x, out):
    for i in hl.grid(8):
        for c in hl.tile(8):
            out[i, c] = (x[i, c] > 3).view(torch.int8).to(torch.int32)
    return out


def test_the_view_of_a_bool_is_refused() -> None:
    # ``cute.arch.alloc_smem`` fails for the type: the launch raised a TypeError.
    with pytest.raises(exc.BackendUnsupported, match="view.dtype of a bool"):
        _code(_the_byte_of_a_comparison)
