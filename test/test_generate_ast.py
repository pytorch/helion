from __future__ import annotations

from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING
import unittest

import pytest
import torch
from torch._inductor import config as inductor_config
from torch.overrides import TorchFunctionMode

import helion
from helion import exc
from helion._compiler.generate_ast import host_expressions_as_written
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import _bound_test_config
from helion._testing import code_and_output
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfLowVRAM
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl
from helion.runtime.kernel import OutputCodeOptions
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable

datadir = Path(__file__).parent / "data"
basic_kernels = import_path(datadir / "basic_kernels.py")
host_scale = 3
host_mode = "scale"


@helion.kernel
def cast_after_div(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(ref)
    for tile in helion.language.tile(out.size()):
        a = x[tile].to(torch.float32)
        p = a / (1 + torch.exp(-a))
        out[tile] = p.to(ref.dtype)
    return out


def _global_statement(x: torch.Tensor) -> torch.Tensor:
    global host_scale
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * host_scale
    return out


def _global_bound(x: torch.Tensor) -> torch.Tensor:
    global host_scale
    host_scale = 5
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * host_scale
    return out


def _global_in_a_dead_branch(x: torch.Tensor) -> torch.Tensor:
    if False:
        global host_scale
    host_scale = 5
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * host_scale
    return out


def _global_in_a_dead_device_branch(
    x: torch.Tensor, enabled: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if enabled:
            global host_scale
            host_scale = 5
        out[tile] = x[tile] * host_scale
    return out


def _dict_with_unpacked_entries(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """``x * 3 + 1``, with the dict built in host code or in the device loop."""
    defaults = {"scale": 3, "offset": 0}
    override = {"scale": 3}
    host_options = {**defaults, "offset": 1}
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if form == "host":
            options = host_options
        elif form == "device_first":
            options = {**defaults, "offset": 1}
        else:
            options = {"scale": 7, "offset": 1, **override}
        out[tile] = x[tile] * options["scale"] + options["offset"]
    return out


def _dict_entries_in_order(x: torch.Tensor) -> torch.Tensor:
    """``x * 100 + (x + 1)``: Python evaluates the entries of a dict in
    order, each key before its value, so ``before`` holds ``x`` as it was
    and the entry whose key adds one holds ``x`` after that."""
    x = x.clone()
    out = torch.empty_like(x)

    def add_one(tile):
        x[tile] += 1
        return "after"

    for tile in hl.tile(x.size(0)):
        entries = {"before": x[tile], add_one(tile): x[tile]}
        out[tile] = entries["before"] * 100 + entries["after"]
    return out


def _host_dict_key_before_value(x: torch.Tensor) -> torch.Tensor:
    """``x + 2``: the key of the host dict's entry binds ``n`` before the
    entry's value reads it."""
    out = torch.empty_like(x)
    n = 1
    options = {(n := 2): n}
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + options[2]
    return out


def _runtime_number_in_a_device_comprehension(
    x: torch.Tensor, n: int, form: hl.constexpr
) -> torch.Tensor:
    """``x`` times a number that only the run knows, read as an element of a
    comprehension in the device loop: ``factor``, which is 2 or 3 by a
    tensor's value; the integer argument ``n``; the tile's block size."""
    factor = 2
    if x.sum() > 1000000:
        factor = 3
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if form == "branch":
            numbers = [factor for _ in (0,)]
        elif form == "argument":
            numbers = [n for _ in (0,)]
        else:
            numbers = [tile.block_size for _ in (0,)]
        out[tile] = x[tile] * numbers[0]
    return out


def _no_items() -> tuple[int, ...]:
    return ()


def _skipped_local(x, enabled: hl.constexpr, form: hl.constexpr):
    out = torch.empty_like(x)
    if enabled:
        host_scale = 5
        len = 5  # noqa: A001 - an unbound local shadows the builtin
    for tile in hl.tile(x.size(0)):
        if form == "builtin":
            out[tile] = x[tile] * len((1, 2))
        else:
            out[tile] = x[tile] * host_scale
    return out


def _skipped_loop_target(x):
    out = torch.empty_like(x)
    for host_scale in ():
        out.fill_(host_scale)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * host_scale
    return out


def _skipped_in_nested_function(x, enabled: hl.constexpr):
    def scale(value):
        if enabled:
            host_scale = 4
        return value * host_scale

    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = scale(x[tile])
    return out


def _local_in_skipped_expressions(x, enabled: hl.constexpr):
    if enabled:
        host_scale = 4
    use_scale = enabled and host_scale > 0
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * (host_scale if use_scale else 2)
    return out


def _message_that_assigns(x, out, n: int):
    assert n > 0, (out := x)  # noqa: RUF018 -- the assignment is the point
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 * x[tile]
    return out


def _message_in_a_branch(x, out, n: int):
    scale = 2
    if n > 0:
        assert n > 1, (scale := 3)  # noqa: RUF018 -- the assignment is the point
    for tile in hl.tile(x.size(0)):
        out[tile] = scale * x[tile]
    return out


def _message_through_a_function(x, out, n: int):
    def describe(value):
        for _ in range(2):
            pass
        return "small"

    limit = None
    if n > 0:
        limit = 2
        assert n > 1, describe(limit := 2)
    assert limit, "no limit"
    assert n > 0, (why := describe(x))
    assert n < 9, why
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 * x[tile]
    return out


def _message_that_passes_a_name_on(x, out, n: int):
    def describe(value):
        for _ in range(2):
            pass
        return "small"

    assert n > 0, describe(out := x)  # noqa: RUF018 -- the assignment is the point
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 * x[tile]
    return out


_untraceable = object()


def _message_that_is_never_typed(x, out, n: int):
    assert n > 0, [lambda: (_untraceable := 1) for _ in ()]
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 * x[tile]
    return out


def _assertion_in_a_function(x, out, n: int):
    scale = 2

    def check(value):
        assert value > 0, "not positive"
        if value > 1:
            scale = "large"  # a local of ``check``
        return scale

    check(n)
    for tile in hl.tile(x.size(0)):
        out[tile] = scale * x[tile]
    return out


def _message_that_the_next_one_reads(x, out, n: int):
    assert n > 0, (why := "small")
    assert n < 9, why
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 * x[tile]
    return out


def _caught_message_that_assigns(x, out, n: int):
    scale = 3
    caught = False
    try:
        assert n > 5, (scale := 2)  # noqa: RUF018 -- the assignment is the point
    except AssertionError:
        caught = True
    assert caught or scale == 3
    for tile in hl.tile(x.size(0)):
        out[tile] = scale * x[tile]
    return out


def _comprehension_target_is_private(x):
    out = torch.empty_like(x)
    items = [host_scale + 1 for host_scale in (1, 2)]
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * host_scale + len(items)
    return out


def _empty_tuples_in_sums(x: torch.Tensor) -> torch.Tensor:
    """``x + 5``: the lengths of two tuples that a call's empty tuple is
    added to."""
    empty: list[int] = []
    pair, triple = (2, 3), (2, 3, 4)
    two = len(pair + tuple(empty))
    three = len(triple + _no_items())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + (two + three)
    return out


def _length_of_a_copy(x: torch.Tensor, items: tuple[int, ...]) -> torch.Tensor:
    """``x`` plus the number of positive items after the first: the length
    of a call's result whose items only the run knows."""
    kept = [c for c in items if c > 0]
    n = len(list(kept[1:]))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def _tile_loop_in_a_function_that_device_code_calls(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)

    def add_one(row):
        for cols in hl.tile(x.size(1)):
            out[row, cols] = x[row, cols] + 1

    for row in hl.grid(x.size(0)):
        add_one(row)
    return out


def _grid_loop_in_a_function_that_device_code_calls(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x[:, 0])

    def total(value, rows):
        for col in hl.grid(x.size(1)):
            value = value + x[rows, col]
        return value

    for rows in hl.tile(x.size(0)):
        out[rows] = total(x[rows, 0] * 0, rows)
    return out


def _jagged_tile_loop_in_a_function_that_device_code_calls(
    x: torch.Tensor,
) -> torch.Tensor:
    out = torch.zeros_like(x[:, 0])

    def total(value, rows, lengths):
        for cols in hl.jagged_tile(lengths):
            mask = cols.index[None, :] < lengths[:, None]
            loaded = hl.load(
                x, [rows.index[:, None], cols.index[None, :]], extra_mask=mask
            )
            value = value + loaded.sum(dim=-1)
        return value

    for rows in hl.tile(x.size(0)):
        lengths = x[rows, 0].to(torch.int64) % 4
        out[rows] = total(x[rows, 0] * 0, rows, lengths)
    return out


def _consume_box(box):
    return sum(box[0])


def _bind_and_interpret(fn, *args: object) -> tuple[str, torch.Tensor | None]:
    """The code generated for ``fn`` bound on the CPU and, for Triton, what
    it computes when it runs through Triton's CPU interpreter."""
    with cpu_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
        code = bound.to_code(bound.config_spec.default_config())
    if bound.settings.backend != "triton":
        return code, None
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        result = interpret_triton_selection(
            code, args, Path(tmp) / "kernel.py", monkeypatch
        )
    assert isinstance(result, torch.Tensor)
    return code, result


def _statements(code: str) -> list[str]:
    """The lines of generated code without the comments, which quote the
    kernel's source."""
    return [line for line in code.splitlines() if not line.lstrip().startswith("#")]


def _loop_over_nothing(
    x: torch.Tensor, nothing: tuple[torch.Tensor, ...], form: hl.constexpr
) -> torch.Tensor:
    """``x * 2`` in Python: a loop over a sequence without elements runs
    nothing."""
    out = torch.empty_like(x)
    factor = 2
    if form == "range":
        for _ in range(0):
            factor = 3
    elif form == "shape":
        for size in x.shape[1:]:
            factor = factor * size
    elif form == "display":
        for _ in ():
            factor = 3
    elif form == "argument":
        for _ in nothing:
            factor = 3
    elif form == "comprehension":
        factor += len([1 for _ in nothing])
    elif form == "else":
        factor = 1
        for _ in nothing:
            factor = 5
        else:
            factor = factor + 1
    elif form == "branch":
        if x.sum() > 1000000:  # not taken
            factor = 3
            for _ in nothing:
                pass
    elif form == "else in a branch":
        if x.sum() > 1000000:  # not taken
            factor = 3
            for _ in nothing:
                factor = 5
            else:
                factor = factor + 1
    elif form == "loop in a loop":
        if x.sum() < 1000000:  # taken
            factor = 1
            for _ in range(1):
                for _ in nothing:
                    pass
                factor = 2
    for tile in hl.tile(x.size(0)):
        acc = x[tile] * factor
        if form == "device loop":
            for value in nothing:
                acc = acc + value[tile]
        elif form == "device comprehension":
            acc = acc + sum([value[tile] for value in nothing])
        out[tile] = acc
    return out


def _static_ranges_without_steps(
    x: torch.Tensor, empty: torch.Tensor, n: hl.constexpr, loops: hl.constexpr
) -> torch.Tensor:
    """``x[:, 0] + 1`` plus the even columns of ``x``, with ``n`` 0, ``empty``
    of no element and an even number of columns: no ``hl.static_range``
    takes a step, whether ``loops`` writes them or not."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        acc = x[tile, 0] + 1
        if loops:
            for _ in hl.static_range(n):  # around a reduction
                acc = acc + x[tile, :].sum(-1)
            for _ in hl.static_range(n):  # around a store
                out[tile] = x[tile, 1]
            for _ in hl.static_range(n):  # around a device loop
                for cols in hl.tile(x.size(1)):
                    acc = acc + x[tile, cols].sum(-1)
            for i in hl.static_range(2):  # in a static range that takes steps
                for _ in hl.static_range(n):
                    acc = acc + x[tile, i]
            for _ in hl.static_range(empty.size(0)):  # bound by a dim of size 0
                acc = acc * 2
            for _ in hl.static_range(x.size(1) % 2):  # an odd first column
                acc = acc + x[tile, 0]
        for pair in hl.grid(x.size(1) // 2):  # then the column pairs
            acc = acc + x[tile, 2 * pair]
        out[tile] = acc
    return out


def _add_in_place(
    items: list[torch.Tensor] | dict[str, torch.Tensor], x: torch.Tensor
) -> None:
    if isinstance(items, list):
        items.append(x)
    else:
        items["x"] = x


def _loop_over_a_container_a_call_fills(
    x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """``x * 3`` in Python: the call adds ``x`` to the empty list or dict
    before the loop reads it."""
    out = torch.empty_like(x)
    if form == "dict":
        items = {}
    else:
        items = []
    _add_in_place(items, x)
    factor = 2
    if form != "device loop":
        factor += len([1 for _ in items])
    for tile in hl.tile(x.size(0)):
        acc = x[tile] * factor
        if form == "device loop":
            for item in items:
                acc = acc + item[tile]
        out[tile] = acc
    return out


def _loop_over_a_selected_item(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """``x * 2`` in Python: the item that the index selects is empty at
    ``i = 0`` and has one element at ``i = 1``."""
    out = torch.empty_like(x)
    groups = ((), (1,))
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for i in hl.static_range(2):
            if form == "loop":
                for _ in groups[i]:
                    acc = acc + x[tile]
            elif form == "static range":
                for _ in hl.static_range(len(groups[i])):
                    acc = acc + x[tile]
            elif form == "comprehension":
                acc = acc + len([1 for _ in groups[i]]) * x[tile]
        out[tile] = acc
    return out


def _generator_over_nothing(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """``x * 3`` in Python: a generator object is true, with elements or
    without."""
    out = torch.empty_like(x)
    factor = 3
    if form == "host":
        factor = 3 if (1 for _ in ()) else 2
    for tile in hl.tile(x.size(0)):
        acc = x[tile] * factor
        if form == "device":
            acc = acc + sum(x[tile] for _ in hl.static_range(0))
            empty = (i for i in ())
            for i in empty:
                acc = acc + i
        out[tile] = acc
    return out


def _loop_over_a_slice_of_run_time_contents(x: torch.Tensor) -> torch.Tensor:
    """``x * 7`` in Python: the slice holds 2 and 3."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = 2
    for item in kept[1:]:
        factor = factor + item
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _loop_over_no_survivor(x: torch.Tensor) -> torch.Tensor:
    """``x * 2``: the sequence has no element when the kernel runs, and the
    compiler holds it for one of run-time contents."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2) if x.sum() > 1000000]
    for _ in kept:
        pass
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * 2
    return out


def _max_of_a_slice_of_run_time_contents(x: torch.Tensor) -> torch.Tensor:
    """``x * 3`` in Python: the slice holds 2 and 3."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = max(kept[1:])
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _min_of_a_slice_of_run_time_contents(x: torch.Tensor) -> torch.Tensor:
    """``x * 2`` in Python: the slice holds 2 and 3."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = min(kept[1:])
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _len_with_two_arguments_of_a_slice_of_run_time_contents(
    x: torch.Tensor,
) -> torch.Tensor:
    """Python raises ``TypeError``, whatever the slice holds."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = len(kept[1:], 0)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _max_with_a_key_of_a_slice_of_run_time_contents(
    x: torch.Tensor,
) -> torch.Tensor:
    """Python raises ``TypeError`` for the key, on the slice's 2 and 3; the
    stand-in holds nothing to call the key for."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = max(kept[1:], key=5)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _max_of_a_sequence_known_to_be_empty(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``ValueError``: the slice holds nothing in every run."""
    out = torch.empty_like(x)
    sizes = (1, 2, 3)
    factor = max(sizes[3:])
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _max_with_a_key_that_is_no_function(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``TypeError``: the list holds elements, and the key is
    called for them."""
    out = torch.empty_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = max(kept, key=5)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * factor
    return out


def _device_loop_with_else(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    """``(x + 3) * 2`` over a tuple and ``(x + 3) * 10`` over a range, in
    Python: a loop without ``break`` runs its ``else`` block."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        if form == "tuple":
            for v in (1, 2):
                acc = acc + v
            else:
                acc = acc * 2
        else:
            for _ in range(3):
                acc = acc + 1
            else:
                acc = acc * 10
        out[tile] = acc
    return out


def _device_loop_with_else_in_a_branch_that_never_runs(
    x: torch.Tensor,
) -> torch.Tensor:
    """``x + 3``.  The lowering unrolls the outer loop with each value and
    drops the branch; type propagation types it once, for both."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for value in (1, 2):
            if value == 3:
                for inner in (1, 2):
                    acc = acc + inner
                else:
                    acc = acc * 2
            acc = acc + value
        out[tile] = acc
    return out


def _append_five(items: list[int]) -> None:
    items.append(5)


def _set_key_b(entries: dict[str, int]) -> None:
    entries["b"] = 5


def _clear(items: list[int]) -> None:
    items.clear()


def _call_adds_an_item_to_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """``x + 2`` in Python: the list holds two items after the call."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1]
        _append_five(items)
        out[tile] = x[tile] + len(items)
    return out


def _call_adds_a_key_to_a_dict_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """``x + 2`` in Python: the dict holds two keys after the call."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        entries = {"a": 1}
        _set_key_b(entries)
        out[tile] = x[tile] + len(entries)
    return out


def _call_clears_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """``x``: the list is empty after the call."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1, 2]
        _clear(items)
        out[tile] = x[tile] + len(items)
    return out


def _index_past_the_end_of_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``: the list holds two items and no call
    changes it."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        acc = x[tile]
        for i in hl.static_range(3):
            acc = acc + items[i]
        out[tile] = acc
    return out


def _index_past_the_end_of_a_tuple_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``, as for the list."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = (x[tile], x[tile])
        acc = x[tile]
        for i in hl.static_range(3):
            acc = acc + items[i]
        out[tile] = acc
    return out


def _last_item_of_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """``x + 2``: a call reads the list, and the last item is read by a
    negative index."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1, 2]
        out[tile] = x[tile] + len(items) - items[-2] + items[-1] - 1
    return out


def _remove_key_a(entries: dict[str, int]) -> None:
    entries.pop("a")


def _index_before_the_start_of_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``: the third read is ``items[-3]`` of two
    items."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1, 2]
        acc = x[tile]
        for i in hl.static_range(3):
            acc = acc + items[-i - 1]
        out[tile] = acc
    return out


def _assignment_past_the_end_of_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``: the list has no third item to assign."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        for i in hl.static_range(3):
            items[i] = x[tile] + 1
        out[tile] = items[0] + items[1]
    return out


def _assignment_by_a_literal_past_the_end_of_a_list(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``.  The index is a literal, so type
    propagation comes to it before the lowering does."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        items[2] = x[tile] + 1
        out[tile] = items[0] + items[1]
    return out


def _item_of_a_list_that_a_call_cleared(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``IndexError``: the list is empty after the call."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1, 2]
        _clear(items)
        out[tile] = x[tile] + items[0]
    return out


def _key_that_a_call_removed_from_a_dict(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``KeyError``: the call removes the key."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        entries = {"a": 1, "b": 2}
        _remove_key_a(entries)
        out[tile] = x[tile] + entries["a"]
    return out


def _string_index_of_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``TypeError``: a list takes no string for an index."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [1, 2]
        out[tile] = x[tile] + items["a"]
    return out


def _assignment_by_a_string_index_of_a_list(x: torch.Tensor) -> torch.Tensor:
    """Python raises ``TypeError``, as for the read."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        items["a"] = x[tile] + 1
        out[tile] = items[0]
    return out


def _assignments_within_a_list_of_device_code(x: torch.Tensor) -> torch.Tensor:
    """``x * 2 + 1``: both items are assigned, the second by a negative
    index."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        for i in hl.static_range(2):
            items[-i] = x[tile] + i
        out[tile] = items[0] + items[1]
    return out


def _index_of_an_item_that_a_host_call_added(x: torch.Tensor) -> torch.Tensor:
    """``x + 8`` in Python: the list holds 1, 2 and 5 after the call."""
    out = torch.zeros_like(x)
    items = [1, 2]
    _append_five(items)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for i in hl.static_range(3):
            acc = acc + items[i]
        out[tile] = acc
    return out


def _item_of_a_slice_of_run_time_contents(x: torch.Tensor) -> torch.Tensor:
    """``x + 3`` in Python: the slice holds 2 and 3."""
    out = torch.zeros_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    factor = kept[1:][1]
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + factor
    return out


def _assignment_into_a_list_of_run_time_contents(x: torch.Tensor) -> torch.Tensor:
    """``x + 7`` in Python: the list holds three items when the kernel
    runs.  The compiler holds a stand-in for its contents."""
    out = torch.zeros_like(x)
    kept = [item for item in (1, 2, 3) if x.sum() > 0]
    kept[2] = 7
    factor = kept[2]
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + factor
    return out


def _code_typing_skips_for_the_first_item(
    x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """``x * 2`` in Python: the item that the index selects is empty at
    ``i = 0`` and has one element at ``i = 1``. The second step needs
    annotations the first one does not."""
    out = torch.empty_like(x)
    groups = ((), (1,))
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        if form == "dict comprehension":
            for i in hl.static_range(2):
                acc = acc + len({0: x[tile] for _ in groups[i]}) * x[tile]  # noqa: B035
        elif form == "branch":
            for i in hl.static_range(2):
                if groups[i]:
                    acc = acc + x[tile]
        elif form == "store in a branch":
            for i in hl.static_range(2):
                if groups[i]:
                    out[tile] = acc + acc
        elif form == "unpacking store in a branch":
            for i in hl.static_range(2):
                if groups[i]:
                    out[tile], acc = acc + acc, acc
        elif form == "subscript in a branch":
            for i in hl.static_range(2):
                if groups[i]:
                    acc = acc + acc[None].sum(0)
        elif form == "host tensor in a branch":
            held = x
            for i in hl.static_range(2):
                if groups[i]:
                    acc = acc + held[tile]
        elif form == "items in a branch":
            pair = (acc, {"x": acc})
            for i in hl.static_range(2):
                if groups[i]:
                    acc = pair[0] + pair[1]["x"]
        elif form == "dict comprehension of a constant":
            for i in hl.static_range(2):
                acc = acc + len({0: 1 for _ in groups[i]}) * x[tile]  # noqa: B035
        elif form == "dict comprehension of its target":
            for i in hl.static_range(2):
                acc = acc + len({0: g for g in groups[i]}) * x[tile]  # noqa: B035
        elif form == "branch of the loop's own values":
            for i in hl.static_range(2):
                if groups[i]:
                    acc = acc + acc
        if form not in ("store in a branch", "unpacking store in a branch"):
            out[tile] = acc
    return out


def _truth_of_a_generator(
    x: torch.Tensor, flag: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """``x + 2`` in Python for the forms that test a generator at each of
    the two steps, as ``"reference"`` adds 1 at each: a generator object is
    true, with elements or without.  The item that the index selects has
    one element at ``i = 0`` and none at ``i = 1``. The other forms
    test values that are not generators (``EXPECTED_TRUTH``)."""
    out = torch.empty_like(x)
    groups = ((1,), ())

    def same(value):
        return value

    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        for i in hl.static_range(2):
            if form == "reference":
                acc = acc + 1
            elif form == "if":
                if (1 for _ in groups[i]):
                    acc = acc + 1
            elif form == "conditional expression":
                acc = acc + (1 if (1 for _ in groups[i]) else 0)
            elif form == "name":
                g = (1 for _ in groups[i])
                if g:
                    acc = acc + 1
            elif form == "tuple":
                pair = ((1 for _ in groups[i]), 0)
                if pair[0]:
                    acc = acc + 1
            elif form == "not":
                acc = acc + (0 if not (1 for _ in groups[i]) else 1)
            elif form == "bool":
                acc = acc + (1 if bool(1 for _ in groups[i]) else 0)
            elif form == "starred bool":
                acc = acc + (1 if bool(*((1 for _ in groups[i]),)) else 0)
            elif form == "any":
                acc = acc + (1 if any(((1 for _ in groups[i]),)) else 0)
            elif form == "or":
                value = (1 for _ in groups[i]) or ()  # noqa: SIM222
                if value:
                    acc = acc + 1
            elif form == "and":
                value = (7,) and (1 for _ in groups[i])
                if value:
                    acc = acc + 1
            elif form == "tuple from or":
                pair = ((1 for _ in groups[i]),) or ()  # noqa: SIM222
                if pair[0]:
                    acc = acc + 1
            elif form == "conditional value":
                value = (1 for _ in groups[i]) if form else ()
                if value:
                    acc = acc + 1
            elif form == "function":
                if same(1 for _ in groups[i]):
                    acc = acc + 1
            elif form == "tuple of it":
                if tuple(1 for _ in groups[i]):
                    acc = acc + 1
            elif form == "callable by index":
                if (bool, any)[i](0 for _ in (1,)):
                    acc = acc + 1
            elif form == "rebound in a branch":
                g = (1 for _ in groups[i])
                if flag[0] > 0:
                    g = flag[0] < 0
                else:
                    g = flag[0] < 0
                if g:
                    acc = acc + 1
            elif form == "item left by a pop":
                items = [(1 for _ in groups[i]), ()]
                list.pop(items, 0)
                if items[0]:
                    acc = acc + 1
            elif form == "None elements":
                acc = acc + len(tuple(None for _ in groups[i]))
        out[tile] = acc
    return out


def _identity_of_a_generator(
    x: torch.Tensor, flag: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """``x`` plus what ``EXPECTED_IDENTITY`` gives for the form: a
    generator object is itself and no other value for ``is``."""
    out = torch.empty_like(x)
    groups = ((1,), (), ())
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        g = (1 for _ in (1,))
        if form == "add 1":
            acc = acc + 1
        elif form == "generator is itself":
            if g is g:
                acc = acc + 1
        elif form == "generator is not its tuple":
            if g is tuple(g):
                acc = acc + 1
        elif form == "two names of one generator in a branch":
            for i in hl.static_range(1, 3):
                h = (1 for _ in groups[i])
                alias = h
                if flag[0] > 0:
                    acc = acc + (1 if h is alias else 0)
        out[tile] = acc
    return out


def _item_assignment_to_a_comprehension(
    x: torch.Tensor, form: hl.constexpr
) -> torch.Tensor:
    """``x + 2`` in Python for the list comprehension; a generator takes no
    item assignment (``TypeError``)."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if form == "list comprehension":
            values = [1 for _ in (1,)]
        else:
            values = (1 for _ in (1,))
        alias = values
        alias[0] = 2
        out[tile] = x[tile] + values[0]
    return out


def _comprehension_comparisons(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile]
        values = [1 for _ in (1,)]
        if values == (1,):
            acc = acc + 1
        if values == [1]:
            acc = acc + 2
        if values != (1,):
            acc = acc + 4
        if values != [1]:
            acc = acc + 8
        g = (None for _ in (1,))
        alias = g
        if g == (None,):
            acc = acc + 16
        if g == alias:
            acc = acc + 32
        if g != (None for _ in (1,)):
            acc = acc + 64
        if g == [None]:
            acc = acc + 128
        if (g,) == (alias,):
            acc = acc + 256
        out[tile] = acc
    return out


EXPECTED_IDENTITY = {
    "generator is itself": 1,
    "generator is not its tuple": 0,
}


EXPECTED_TRUTH = {
    # ``tuple(g)`` is true where it has elements, at ``i = 0``
    "tuple of it": 1,
    # ``bool(g)`` at ``i = 0``; ``any`` of the elements, ``(0,)``, at ``i = 1``
    "callable by index": 1,
    # a tensor that holds False
    "rebound in a branch": 0,
    # the empty tuple that the pop leaves first
    "item left by a pop": 0,
    # one element, None, at ``i = 0``
    "None elements": 1,
}


@onlyBackends(["triton", "cute"])
class TestGenerateAst(RefEagerTestBase, TestCase):
    def test_add1d(self):
        args = (torch.randn([4096], device=DEVICE), torch.randn([4096], device=DEVICE))
        code, result = code_and_output(basic_kernels.add, args, block_size=1024)
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add2d(self):
        args = (
            torch.randn([100, 500], device=DEVICE),
            torch.randn([100, 500], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[1024, 1], flatten_loop=True
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add2d_loop_order(self):
        args = (
            torch.randn([100, 500], device=DEVICE),
            torch.randn([100, 500], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add,
            args,
            block_sizes=[1024, 1],
            flatten_loops=[True],
            loop_order=(1, 0),
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add3d(self):
        args = (
            torch.randn([100, 500, 10], device=DEVICE),
            torch.randn([100, 500, 10], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[1024, 1, 1], flatten_loop=True
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add3d_xy_grid(self):
        args = (
            torch.randn([100, 500, 10], device=DEVICE),
            torch.randn([100, 500, 10], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[16, 16, 16], pid_type="xyz"
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add2d_xyz_l2_grouping(self):
        args = (
            torch.randn([64, 128], device=DEVICE),
            torch.randn([64, 128], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add,
            args,
            block_sizes=[16, 16],
            l2_groupings=[8],
            pid_type="xyz",
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_add3d_reorder(self):
        args = (
            torch.randn([100, 500, 10], device=DEVICE),
            torch.randn([100, 500, 10], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add,
            args,
            block_sizes=[1024, 1, 1],
            flatten_loop=True,
            loop_order=(2, 0, 1),
        )
        torch.testing.assert_close(result, args[0] + args[1])

    @skipIfLowVRAM(
        "Test requires sufficient free VRAM for [512, 512, 512] tensors",
        required_bytes=3 * 1024**3,
    )
    def test_add_tilend0(self):
        args = (
            torch.randn([512, 512, 512], device=DEVICE),
            torch.randn([512, 512, 512], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[8, 16, 32], loop_order=(0, 1, 2)
        )
        torch.testing.assert_close(result, args[0] + args[1])

    @skipIfLowVRAM(
        "Test requires sufficient free VRAM for [512, 512, 512] tensors",
        required_bytes=3 * 1024**3,
    )
    def test_add_tilend1(self):
        args = (
            torch.randn([512, 512, 512], device=DEVICE),
            torch.randn([512, 512, 512], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[8, 16, 32], loop_order=(2, 1, 0)
        )
        torch.testing.assert_close(result, args[0] + args[1])

    @skipIfLowVRAM(
        "Test requires sufficient free VRAM for [512, 512, 512] tensors",
        required_bytes=3 * 1024**3,
    )
    def test_add_tilend2(self):
        args = (
            torch.randn([512, 512, 512], device=DEVICE),
            torch.randn([512, 512, 512], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add, args, block_sizes=[1, 32, 32], loop_order=(0, 1, 2)
        )
        torch.testing.assert_close(result, args[0] + args[1])

    @skipIfLowVRAM(
        "Test requires sufficient free VRAM for [512, 512, 512] tensors",
        required_bytes=3 * 1024**3,
    )
    def test_add_tilend3(self):
        args = (
            torch.randn([512, 512, 512], device=DEVICE),
            torch.randn([512, 512, 512], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.add,
            args,
            block_sizes=[1, 32, 1],
            loop_order=(0, 2, 1),
            num_warps=8,
            num_stages=1,
        )
        torch.testing.assert_close(result, args[0] + args[1])

    def test_torch_ops_pointwise(self):
        args = (
            torch.randn([1024], device=DEVICE),
            torch.randn([1024], device=DEVICE),
        )
        code, result = code_and_output(
            basic_kernels.torch_ops_pointwise,
            args,
            block_size=128,
        )
        torch.testing.assert_close(
            result, torch.sigmoid(torch.add(torch.sin(args[0]), torch.cos(args[1])))
        )

    def test_hl_zeros_usage(self):
        args = (torch.randn([512, 512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.hl_zeros_usage,
            args,
            block_sizes=[32, 32],
        )
        torch.testing.assert_close(result, args[0] * 2)

    def test_hl_full_usage(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.hl_full_usage,
            args,
            block_size=128,
        )
        torch.testing.assert_close(result, args[0] * 2 + 1)

    def test_hl_zeros_flat(self):
        args = (torch.randn([512, 512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.hl_zeros_usage,
            args,
            block_sizes=[128, 1],
            flatten_loops=[True],
        )
        torch.testing.assert_close(result, args[0] * 2)

    def test_torch_empty_no_device(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.torch_empty_no_device,
            args,
            block_size=128,
        )
        torch.testing.assert_close(result, args[0])

    def test_torch_zeros_no_device(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.torch_zeros_no_device,
            args,
            block_size=128,
        )
        torch.testing.assert_close(result, args[0] * 2)

    def test_torch_full_no_device(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.torch_full_no_device,
            args,
            block_size=128,
        )
        torch.testing.assert_close(result, args[0] * 2 + 1)

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_torch_empty_no_device_injects_device(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.torch_empty_no_device,
            args,
            block_size=128,
        )
        self.assertIn("x.device", code)
        torch.testing.assert_close(result, args[0])

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_promote_types_of_bound_dtypes_is_a_literal(self):
        """A binding's dtypes are fixed, so its host code names what
        ``torch.promote_types`` returns for them instead of computing it
        before every launch under no torch function mode; another pair of
        dtypes is another binding.  An
        export, which whoever loads it may call with other dtypes, keeps the
        call.  So does a call on anything but the dtypes the binding fixes."""

        @helion.kernel
        def promoted(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                x.size(), dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
            )
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @helion.kernel
        def promoted_behind_a_call(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                x.size(),
                dtype=torch.promote_types(x.clone().dtype, y.dtype),
                device=x.device,
            )
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @helion.kernel
        def promoted_from_a_local(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            wide = y.dtype
            out = torch.empty(
                x.size(), dtype=torch.promote_types(x.dtype, wide), device=x.device
            )
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        @helion.kernel
        def promoted_with_a_constant(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                x.size(),
                dtype=torch.promote_types(x.dtype, torch.float32),
                device=x.device,
            )
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        def host_line(code: str) -> str:
            host = [
                line
                for line in code.splitlines()
                if "torch.empty(" in line and not line.lstrip().startswith("#")
            ]
            self.assertEqual(len(host), 1)
            return host[0]

        call = "dtype=torch.promote_types(x.dtype, y.dtype)"
        for x_dtype, y_dtype, expected in (
            (torch.float16, torch.float32, "torch.float32"),
            (torch.float32, torch.float64, "torch.float64"),
        ):
            with self.subTest(x_dtype=x_dtype, y_dtype=y_dtype):
                args = (
                    torch.randn([512], device=DEVICE, dtype=x_dtype),
                    torch.randn([512], device=DEVICE, dtype=y_dtype),
                )
                code, result = code_and_output(promoted, args, block_size=128)
                # (the call stays for a launch under a torch function mode:
                # ``TestPromotedDtypeUnderFunctionModes``)
                self.assertIn(
                    f"dtype={expected} if not "
                    "torch._C._is_torch_function_mode_enabled() "
                    "else torch.promote_types(x.dtype, y.dtype),",
                    host_line(code),
                )
                self.assertEqual(result.dtype, torch.promote_types(x_dtype, y_dtype))
                torch.testing.assert_close(
                    result, args[0].to(result.dtype) + args[1].to(result.dtype)
                )
                # the source of an export keeps the kernel's expression
                bound = promoted.bind(args)
                config = _bound_test_config(bound, block_size=128)
                with host_expressions_as_written():
                    self.assertIn(call, host_line(bound.to_code(config)))
                # so does every source of a binding that an AOT cache holds
                # to its export, whose dispatcher checks no dtype
                held = promoted._bind_isolated(args)
                held.env.input_dtypes_enforced = False
                self.assertIn(call, host_line(held.to_code(config)))
                if _get_backend() == "triton":
                    standalone = bound.to_code(
                        config, options=OutputCodeOptions(allow_helion_deps=False)
                    )
                    self.assertIn(f"out = torch.empty(x.size(), {call}", standalone)

        args = (
            torch.randn([512], device=DEVICE, dtype=torch.float16),
            torch.randn([512], device=DEVICE, dtype=torch.float32),
        )
        for kernel, expected in (
            # an operand that calls something, and one that is a local name
            # (whose value need not be one the binding keys), keep the call
            (
                promoted_behind_a_call,
                "dtype=torch.promote_types(x.clone().dtype, y.dtype)",
            ),
            (promoted_from_a_local, "dtype=torch.promote_types(x.dtype, wide)"),
            # only an argument tensor's dtype is read as fixed
            (
                promoted_with_a_constant,
                "dtype=torch.promote_types(x.dtype, torch.float32)",
            ),
        ):
            with self.subTest(kernel=kernel.name):
                code, result = code_and_output(kernel, args, block_size=128)
                self.assertIn(expected, host_line(code))
                self.assertEqual(result.dtype, torch.float32)

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_torch_empty_with_device_no_duplicate(self):
        args = (torch.randn([512], device=DEVICE),)
        code, result = code_and_output(
            basic_kernels.torch_empty_with_device,
            args,
            block_size=128,
        )
        torch.testing.assert_close(result, args[0])
        # device= already present in user code, should not inject a second one
        non_comment_lines = [
            line for line in code.splitlines() if not line.strip().startswith("#")
        ]
        self.assertEqual("\n".join(non_comment_lines).count("device="), 1)

    def test_inplace_mul(self):
        args = (torch.randn([512, 512], device=DEVICE), 4)
        eager_result = args[0] * args[1]
        code, result = code_and_output(
            basic_kernels.inplace_mul,
            args,
            block_size=[128, 1],
            flatten_loop=True,
        )
        torch.testing.assert_close(result, eager_result)

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_final_cast_enforced_for_to_dtype(self):
        x = torch.randn([1024], device=DEVICE, dtype=torch.bfloat16)
        ref = torch.empty_like(x)
        code, result = code_and_output(cast_after_div, (x, ref), block_size=256)
        if _get_backend() != "cute":
            self.assertIn("tl.cast", code)
            self.assertIn("tl.bfloat16", code)
        else:
            self.assertIn("cutlass.BFloat16", code)

    def test_sigmoid_scalar_autocast(self):
        @helion.kernel(
            config=helion.Config(
                block_sizes=[32],
                indexing="block_ptr",
            ),
            static_shapes=True,
        )
        def se_block_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)

            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :]
                sigmoid_result = torch.sigmoid(x_tile @ w[:, :])
                acc = 2.0 * x_tile * sigmoid_result
                out[tile_m, :] = acc.to(x.dtype)

            return out

        m, n = 4096, 128
        dtype = torch.bfloat16

        x = torch.randn(m, n, device=DEVICE, dtype=dtype)
        w = torch.randn(n, n, device=DEVICE, dtype=dtype)

        code, result = code_and_output(se_block_fwd, (x, w))
        if _get_backend() == "cute":
            self.assertIn("cute.gemm", code)
            self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
            self.assertNotIn("dot_serial_result", code)
        x_fp32 = x.to(torch.float32)
        w_fp32 = w.to(torch.float32)
        expected = (2.0 * x_fp32 * torch.sigmoid(x_fp32 @ w_fp32)).to(dtype)

        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-1)

    def test_fast_sigmoid(self):
        @helion.kernel(
            config=helion.Config(
                block_sizes=[32],
                indexing="block_ptr",
            ),
            static_shapes=True,
            fast_math=True,
        )
        def se_block_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)

            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :]
                sigmoid_result = torch.sigmoid(x_tile @ w[:, :])
                acc = 2.0 * x_tile * sigmoid_result
                out[tile_m, :] = acc.to(x.dtype)

            return out

        m, n = 4096, 128
        dtype = torch.bfloat16

        x = torch.randn(m, n, device=DEVICE, dtype=dtype)
        w = torch.randn(n, n, device=DEVICE, dtype=dtype)

        code, result = code_and_output(se_block_fwd, (x, w))
        if _get_backend() == "triton":
            self.assertIn("fast_dividef", code)
            self.assertIn("fast_expf", code)
        elif _get_backend() == "cute":
            self.assertIn("cute.gemm", code)
            self.assertIn("cute.nvgpu.warp.MmaF16BF16Op", code)
            self.assertNotIn("dot_serial_result", code)

        x_fp32 = x.to(torch.float32)
        w_fp32 = w.to(torch.float32)
        expected = (2.0 * x_fp32 * torch.sigmoid(x_fp32 @ w_fp32)).to(dtype)

        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-1)

    @skipIfRefEager("codegen pins")
    def test_fast_math_division(self):
        """``fast_math`` lowers plain fp32 (and upcast half-precision) divisions to
        the approximate ``fast_dividef`` on the Triton backend; without the
        setting and for fp64 the division stays the default ``/``, and a
        rounding-mode division is ``tl.div_rn`` with or without it."""

        def div_kernel(x: torch.Tensor, y: torch.Tensor, s: float) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                quot = x[tile_m, :] / (y[tile_m, :] + 2.0)
                out[tile_m, :] = ((quot / 4.0) / s).to(x.dtype)
            return out

        def trunc_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = torch.div(
                    x[tile_m, :], y[tile_m, :], rounding_mode="trunc"
                )
            return out

        def int_div_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] / y[tile_m, :]
            return out

        def kernel(fn, *, fast_math):
            return helion.kernel(
                config=helion.Config(block_sizes=[32]),
                static_shapes=True,
                fast_math=fast_math,
            )(fn)

        tensor_division = re.compile(r"= \w+ / \w+\b")
        for dtype, tol in (
            (torch.float32, 1e-5),
            (torch.float16, 1e-2),
            (torch.bfloat16, 1e-2),
        ):
            x = torch.randn(256, 64, device=DEVICE, dtype=dtype)
            y = torch.rand(256, 64, device=DEVICE, dtype=dtype)
            expected = (((x.float() / (y.float() + 2.0)) / 4.0) / 1.5).to(dtype)
            code, result = code_and_output(
                kernel(div_kernel, fast_math=True), (x, y, 1.5)
            )
            if _get_backend() == "triton":
                # The two tensor-valued divisions (tensor / tensor, tensor / float
                # argument) go through fast_dividef on fp32 operands with no cast
                # back; the division by the constant 4.0 is already a multiply.
                self.assertEqual(code.count("fast_dividef("), 2)
                self.assertNotRegex(code, tensor_division)
                self.assertNotIn("tl.cast(fast_dividef", code)
            torch.testing.assert_close(result, expected, atol=tol, rtol=tol)
            code, result = code_and_output(
                kernel(div_kernel, fast_math=False), (x, y, 1.5)
            )
            self.assertNotIn("fast_dividef", code)
            torch.testing.assert_close(result, expected, atol=tol, rtol=tol)

        # fp64 keeps the exact division under the setting
        x = torch.randn(256, 64, device=DEVICE, dtype=torch.float64)
        y = torch.rand(256, 64, device=DEVICE, dtype=torch.float64)
        code, result = code_and_output(kernel(div_kernel, fast_math=True), (x, y, 1.5))
        self.assertNotIn("fast_dividef", code)
        torch.testing.assert_close(result, ((x / (y + 2.0)) / 4.0) / 1.5)

        # integer true division is promoted to fp32 first and takes the fast form
        xi = torch.randint(-50, 50, (256, 64), device=DEVICE, dtype=torch.int32)
        yi = torch.randint(1, 9, (256, 64), device=DEVICE, dtype=torch.int32)
        code, result = code_and_output(kernel(int_div_kernel, fast_math=True), (xi, yi))
        if _get_backend() == "triton":
            self.assertEqual(code.count("fast_dividef("), 1)
        torch.testing.assert_close(result, xi / yi, atol=1e-5, rtol=1e-5)

        # A rounding-mode division takes the correctly rounded quotient with
        # or without the setting (test_rounded_division.py), so truncation
        # gives eager's value.  The CuTe backend does not lower rounding-mode
        # divisions at all.
        if _get_backend() != "triton":
            return
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(256, 64, device=DEVICE, dtype=dtype) * 8
            y = (torch.rand(256, 64, device=DEVICE, dtype=dtype) + 0.5).to(dtype)
            code, result = code_and_output(kernel(trunc_kernel, fast_math=True), (x, y))
            self.assertNotIn("fast_dividef", code)
            self.assertIn("tl.div_rn(", code)
            _, default_result = code_and_output(
                kernel(trunc_kernel, fast_math=False), (x, y)
            )
            torch.testing.assert_close(result, default_result, atol=0, rtol=0)
            torch.testing.assert_close(
                result, torch.div(x, y, rounding_mode="trunc"), atol=0, rtol=0
            )

    @skipIfRefEager("codegen pins")
    @skipIfTileIR("fast_expf is Triton-only; TileIR keeps Inductor's exp")
    def test_fast_math_exp(self):
        """``fast_math`` lowers fp32 (and upcast half-precision) ``torch.exp``
        to ``fast_expf``, the hardware exponential, on the Triton backend;
        without the setting it is ``libdevice.exp``, under Inductor's own
        ``use_fast_math`` too, and fp64 keeps ``tl_math.exp``.  Results in
        the normal range stay within a relative error of 5e-6 over [-87, 88]
        (the error of ``x * log2(e)``, which ``tl_math.exp`` has too).  The
        ones whose exact value is below 2**-127 (a margin under the normal
        range's 2**-126 for that error) are 0 on NVIDIA and AMD GPUs, whose
        hardware exponentials flush them, and a subnormal or 0 on other
        devices: Intel XPU's ``fast_expf`` can keep the subnormal."""

        def exp_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.exp(x[tile])
            return out

        def kernel(*, fast_math: bool) -> helion.Kernel:
            return helion.kernel(
                config=helion.Config(block_sizes=[256]),
                static_shapes=True,
                fast_math=fast_math,
            )(exp_kernel)

        triton = _get_backend() == "triton"
        x = torch.linspace(-110.0, 88.0, 65536, device=DEVICE)
        expected = torch.exp(x.double())
        code, result = code_and_output(kernel(fast_math=True), (x,))
        if triton:
            self.assertIn("fast_expf(", code)
            self.assertNotIn("tl_math.exp(", code)
        tiny = torch.finfo(torch.float32).tiny
        normal = expected >= tiny
        torch.testing.assert_close(
            result[normal].double(), expected[normal], rtol=5e-6, atol=0
        )
        if triton:
            below = result[expected < 2.0**-127]
            if DEVICE.type == "cuda":
                # ex2.approx.ftz.f32 on NVIDIA GPUs, v_exp_f32 on AMD GPUs.
                self.assertEqual(below.abs().max().item(), 0.0)
            else:
                self.assertTrue(bool(((below >= 0) & (below < tiny)).all()))
        code, result = code_and_output(kernel(fast_math=False), (x,))
        self.assertNotIn("fast_expf", code)
        torch.testing.assert_close(result, torch.exp(x))
        # Inductor's own use_fast_math (TORCHINDUCTOR_USE_FAST_MATH) is not
        # the kernel's setting.
        with inductor_config.patch(use_fast_math=True):
            code = (
                kernel(fast_math=False)
                .bind((x,))
                .to_code(helion.Config(block_sizes=[256]))
            )
        self.assertNotIn("fast_expf", code)
        if triton:
            self.assertIn("libdevice.exp(", code)
            self.assertNotIn("tl_math.exp(", code)
        for dtype, tol in ((torch.bfloat16, 1e-2), (torch.float64, 1e-12)):
            xs = torch.linspace(-20.0, 20.0, 4096, device=DEVICE, dtype=dtype)
            code, result = code_and_output(kernel(fast_math=True), (xs,))
            if triton:
                self.assertEqual("fast_expf(" in code, dtype is not torch.float64)
            torch.testing.assert_close(result, torch.exp(xs), atol=0, rtol=tol)

    @skipIfRefEager("codegen pins")
    def test_fast_math_exp2(self):
        """``fast_math`` lowers ``torch.exp2`` to the hardware ``tl.exp2``
        on the Triton backend (16-bit operands computed in fp32); without the
        setting it stays ``libdevice.exp2``, under Inductor's own
        ``use_fast_math`` too.  Results in the normal range match eager's."""

        def exp2_kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.exp2(x[tile] - 1.0)
            return out

        def kernel(*, fast_math):
            return helion.kernel(
                config=helion.Config(block_sizes=[128]),
                static_shapes=True,
                fast_math=fast_math,
            )(exp2_kernel)

        triton = _get_backend() == "triton"
        for dtype, fast_math, tol in (
            (torch.float32, True, 1e-6),
            (torch.float32, False, 1e-6),
            (torch.bfloat16, True, 1e-2),
            (torch.float64, True, 1e-12),
        ):
            # exp2 of [-101, 99] stays in the normal fp32 range: below it
            # (2**-126) the hardware form flushes results to zero on NVIDIA
            # and AMD GPUs, where eager keeps the subnormal.
            x = (torch.rand(1024, device=DEVICE) * 200 - 100).to(dtype)
            code, result = code_and_output(kernel(fast_math=fast_math), (x,))
            if triton:
                if fast_math:
                    self.assertIn("tl.exp2(", code)
                    self.assertNotIn("libdevice.exp2", code)
                else:
                    self.assertIn("libdevice.exp2(", code)
                    self.assertNotIn("tl.exp2(", code)
            torch.testing.assert_close(
                result, torch.exp2(x - 1.0), atol=0, rtol=tol, msg=str(dtype)
            )
        # Inductor's own use_fast_math (TORCHINDUCTOR_USE_FAST_MATH) is not
        # the kernel's setting.
        x = torch.rand(1024, device=DEVICE) * 200 - 100
        with inductor_config.patch(use_fast_math=True):
            code = (
                kernel(fast_math=False)
                .bind((x,))
                .to_code(helion.Config(block_sizes=[128]))
            )
        self.assertNotIn("tl.exp2(", code)
        if triton:
            self.assertIn("libdevice.exp2(", code)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestStatementsWithListsOfOtherThings(RefEagerTestDisabled, TestCase):
    """Statements whose syntax tree has a list that holds no nodes: the None
    key of a dict's ``**`` entry, the names of a ``global`` statement.
    Generating the wrapper took every item of a list for a node, and the
    device lowering took the None for a key."""

    def _compile(self, fn, *args: object) -> tuple[str, torch.Tensor | None]:
        return _bind_and_interpret(fn, *args)

    def test_dict_with_unpacked_entries(self):
        x = torch.arange(8.0)
        for form in ("host", "device_first", "device_last"):
            with self.subTest(form=form):
                _, result = self._compile(_dict_with_unpacked_entries, x, form)
                if result is not None:
                    torch.testing.assert_close(result, x * 3 + 1, rtol=0, atol=0)

    def test_dict_entries_are_evaluated_in_order(self):
        x = torch.arange(8.0)
        _, result = self._compile(_dict_entries_in_order, x)
        if result is not None:
            torch.testing.assert_close(result, x * 100 + (x + 1), rtol=0, atol=0)

    def test_host_dict_types_a_key_before_its_value(self):
        """The kernel is compiled from the types of a host dict's entries:
        typed value first, ``{(n := 2): n}`` held the 1 that ``n`` was."""
        x = torch.arange(8.0)
        python = helion.kernel(
            _host_dict_key_before_value, ref_mode=helion.RefMode.EAGER
        )(x)
        torch.testing.assert_close(python, x + 2, rtol=0, atol=0)
        _, result = self._compile(_host_dict_key_before_value, x)
        if result is not None:
            torch.testing.assert_close(result, python, rtol=0, atol=0)

    def test_global_statement_in_host_code_is_refused(self):
        """The wrapper is another module than the kernel's: it reads that
        module's globals through it and binds names of its own.  The
        statement holds for the whole function, also from a branch that is
        never taken."""
        x = torch.arange(8.0)
        for fn in (_global_statement, _global_bound, _global_in_a_dead_branch):
            with (
                self.subTest(kernel=fn.__name__),
                self.assertRaisesRegex(exc.StatementNotSupported, "Global"),
            ):
                self._compile(fn, x)

    def test_global_statement_in_a_dead_device_branch_compiles(self):
        """The lowering drops the branch with the statement, as before."""
        x = torch.arange(8.0)
        code, result = self._compile(_global_in_a_dead_device_branch, x, False)
        # The wrapper reads the global of the kernel's module.
        self.assertIn("_source_module.host_scale", code)
        if result is not None:
            torch.testing.assert_close(result, x * 3, rtol=0, atol=0)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestRunTimeNumbersInDeviceComprehensions(RefEagerTestDisabled, TestCase):
    """An element of a comprehension in a device loop that is a symbolic
    integer was replaced by ``int()`` of it.  For a number that only the
    run knows that is no value of the run: the first call's argument, the
    placeholder of a number merged over a branch (8192), the hint of a
    block size (64)."""

    def test_merged_over_a_branch(self):
        x = torch.arange(8.0)
        code, result = _bind_and_interpret(
            _runtime_number_in_a_device_comprehension, x, 5, "branch"
        )
        self.assertNotIn("8192", code)
        if result is not None:
            torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_integer_argument(self):
        """Bound with 5, the kernel serves a call with 7: integer arguments
        are keyed by their type."""
        x = torch.arange(8.0)
        fn = _runtime_number_in_a_device_comprehension
        with cpu_target():
            bound = cpu_bind(helion.kernel(fn, static_shapes=True), (x, 5, "argument"))
            code = bound.to_code(bound.config_spec.default_config())
        self.assertIn(", n", code.split("def _helion")[1].split(":")[0])
        if bound.settings.backend == "triton":
            with (
                tempfile.TemporaryDirectory() as tmp,
                pytest.MonkeyPatch.context() as monkeypatch,
            ):
                result = interpret_triton_selection(
                    code, (x, 7, "argument"), Path(tmp) / "kernel.py", monkeypatch
                )
            torch.testing.assert_close(result, x * 7, rtol=0, atol=0)

    def test_block_size(self):
        x = torch.arange(8.0)
        code, result = _bind_and_interpret(
            _runtime_number_in_a_device_comprehension, x, 5, "block_size"
        )
        self.assertNotIn("64", code)
        if result is not None:
            torch.testing.assert_close(result, x * 8, rtol=0, atol=0)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestHostCallsThatReturnNoItems(RefEagerTestDisabled, TestCase):
    """The wrapper writes a host call whose result is a list of block sizes
    as that list.  A call typed as a sequence WITHOUT items was taken for
    one, since ``all`` over no items is true, and written as ``[]``: a tuple
    became a list, and a call whose items only the run knows became an empty
    one."""

    def _statements(self, code: str) -> str:
        """``code`` without its comments, which quote the kernel's source."""
        lines = code.splitlines()
        return "\n".join(line for line in lines if not line.lstrip().startswith("#"))

    def test_an_empty_tuple_stays_a_tuple(self):
        x = torch.arange(8.0)
        code, result = _bind_and_interpret(_empty_tuples_in_sums, x)
        statements = self._statements(code)
        self.assertIn("len(pair + tuple(empty))", statements)
        self.assertIn("_no_items())", statements)
        if result is not None:
            torch.testing.assert_close(result, x + 5, rtol=0, atol=0)

    def test_length_of_a_call_on_a_filtered_slice(self):
        """Bound with three positive items, the kernel serves a call with
        one."""
        x = torch.arange(8.0)
        with cpu_target():
            bound = cpu_bind(
                helion.kernel(_length_of_a_copy, static_shapes=True), (x, (1, 2, 3))
            )
            code = bound.to_code(bound.config_spec.default_config())
        self.assertIn("n = len(list(kept[1:]))", self._statements(code))
        if bound.settings.backend == "triton":
            for items, expected in (((1, 2, 3), 2), ((1, -2, -3), 0)):
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    pytest.MonkeyPatch.context() as monkeypatch,
                ):
                    result = interpret_triton_selection(
                        code, (x, items), Path(tmp) / "kernel.py", monkeypatch
                    )
                torch.testing.assert_close(result, x + expected, rtol=0, atol=0)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestLexicalBindings(RefEagerTestDisabled, TestCase):
    def test_conditional_registrations_keep_saved_block_order(self):
        @helion.kernel(static_shapes=True)
        def apply(x, enabled: hl.constexpr):
            width = (
                hl.register_block_size(1, 64)
                if enabled
                else hl.register_block_size(1, 32)
            )
            for t in hl.tile(x.size(0), block_size=width):
                x[t] = t.begin
            return x

        x = torch.ones(64)
        with cpu_target():
            for enabled, programs in ((True, 16), (False, 2)):
                bound = cpu_bind(apply, (x, enabled))
                grids = []
                host = load_host_function(
                    bound,
                    helion.Config(block_sizes=[4, 32]),
                    lambda kernel, grid, *a, grids=grids, **kw: grids.append(grid),
                )
                host(x, enabled)
                self.assertEqual(grids, [(programs,)])

    def test_host_short_circuit_uses_current_global(self):
        @helion.kernel(static_shapes=True)
        def apply(x):
            factor = 2
            shift = 4
            _update = (host_mode == "scale") and (factor := 3)
            _copy = (host_mode == "copy") and (shift := 5)
            for t in hl.tile(x.size(0)):
                x[t] = x[t] * factor + shift
            return x

        x = torch.ones(8)
        with cpu_target(), pytest.MonkeyPatch.context() as patch:
            bound = cpu_bind(apply, (x,))
            values = []
            host = load_host_function(
                bound,
                bound.config_spec.default_config(),
                lambda kernel, grid, *args, **kw: values.append(
                    sorted(v for v in args if type(v) is int)
                ),
            )
            host(x)
            patch.setitem(globals(), "host_mode", "copy")
            host(x)
            self.assertEqual(values, [[3, 4], [2, 5]])

    def test_skipped_writes_join_each_operand_and_enclosing_locals(self):
        @helion.kernel(static_shapes=True)
        def apply(x, enabled: hl.constexpr):
            factor = 2
            shift = 2
            if enabled:
                _nested = (host_mode == "copy") and (factor := 3)
            _chain = (host_mode == "copy") and (shift := 0) and (shift := 2)
            for t in hl.tile(x.size(0)):
                x[t] = x[t] * factor + shift
            return x

        x = torch.ones(8)
        with cpu_target(), pytest.MonkeyPatch.context() as patch:
            bound = cpu_bind(apply, (x, True))
            values = []
            host = load_host_function(
                bound,
                bound.config_spec.default_config(),
                lambda kernel, grid, *args, **kw: values.append(
                    sorted(v for v in args if type(v) is int)
                ),
            )
            host(x, True)
            patch.setitem(globals(), "host_mode", "copy")
            host(x, True)
            self.assertEqual(values, [[2, 2], [0, 3]])

    def test_unbound_local_shadows_global_or_builtin(self):
        x = torch.ones(8)
        for fn, args, name in (
            (_skipped_local, (x, False, "branch"), "host_scale"),
            (_skipped_loop_target, (x,), "host_scale"),
            (_skipped_in_nested_function, (x, False), "host_scale"),
            (_skipped_local, (x, False, "builtin"), "len"),
        ):
            with (
                self.subTest(kernel=fn.__name__, name=name),
                cpu_target(),
                self.assertRaisesRegex(exc.UndefinedVariable, name),
            ):
                cpu_bind(helion.kernel(fn, static_shapes=True), args)

    def test_unbound_local_in_unreached_expression(self):
        x = torch.arange(8.0)
        for enabled in (False, "", ()):
            with self.subTest(enabled=enabled):
                _, result = _bind_and_interpret(
                    _local_in_skipped_expressions, x, enabled
                )
                if result is not None:
                    torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_the_message_of_an_assertion_leaves_the_names_alone(self):
        # The kernel stores into ``out``, and gets the scale of a call that goes on
        # behind an assertion that failed.
        for kernel, argument in (
            (_message_that_assigns, " out,"),
            (_message_in_a_branch, " out,"),
            (_message_through_a_function, " out,"),
            (_message_that_passes_a_name_on, " out,"),
            (_message_that_is_never_typed, " out,"),
            (_assertion_in_a_function, " out,"),
            (_message_that_the_next_one_reads, " out,"),
            (_caught_message_that_assigns, " scale,"),
        ):
            x = torch.arange(8.0)
            code, result = _bind_and_interpret(kernel, x, x * 0, 3)
            (launch,) = (
                line
                for line in _statements(code)
                if "_launcher(" in line and "def " not in line
            )
            assert argument in launch, (kernel, launch)
            if result is not None:
                torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_short_circuit_cannot_introduce_a_binding(self):
        @helion.kernel(static_shapes=True)
        def apply(x, enabled: hl.constexpr, use_and: hl.constexpr):
            if enabled:
                missing = 4
            if use_and:
                _ignored = enabled and (factor := 3) and missing
            else:
                _ignored = not enabled or (factor := 3) or missing
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] * factor
            return out

        for use_and in (False, True):
            with (
                self.subTest(use_and=use_and),
                cpu_target(),
                self.assertRaisesRegex(exc.UndefinedVariable, "factor"),
            ):
                cpu_bind(apply, (torch.ones(8), False, use_and))

    def test_skipped_assignments_do_not_leak_from_expressions(self):
        def apply(x, enabled: hl.constexpr):
            if enabled:
                missing = 4
            factor = 2
            _unused = ((factor := 3) + missing) if enabled else 0
            _skipped = enabled and ((factor := 5) + missing)
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t] * factor
            return out

        x = torch.arange(8.0)
        _, result = _bind_and_interpret(apply, x, False)
        if result is not None:
            torch.testing.assert_close(result, x * 2)

    def test_comprehension_target_does_not_shadow_global(self):
        x = torch.arange(8.0)
        _, result = _bind_and_interpret(_comprehension_target_is_private, x)
        if result is not None:
            torch.testing.assert_close(result, x * 3 + 2, rtol=0, atol=0)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestLoopsOverNothing(RefEagerTestDisabled, TestCase):
    """The body of a loop is typed with the type of an element of its
    sequence.  A sequence known to have no element (``hl.static_range(0)``)
    has none to type it with, and the loop takes no step: it was refused
    (an InternalError, ``reduce() of empty iterable``, before that)."""

    def test_loop_over_a_sequence_without_elements_takes_no_step(self):
        """In host code and in device code, for a ``for`` statement and
        for a comprehension.  In a branch that does not run, and in a host
        loop, the names keep what Python gives them: the loop's scope
        closes, and its ``else`` block runs as the statements after it."""
        x = torch.arange(8.0)
        fn = _loop_over_nothing
        for form in (
            "range",
            "shape",
            "display",
            "argument",
            "comprehension",
            "device loop",
            "device comprehension",
            "else",
            "branch",
            "else in a branch",
            "loop in a loop",
        ):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, (), form)
                torch.testing.assert_close(python, x * 2, rtol=0, atol=0)
                _, result = _bind_and_interpret(fn, x, (), form)
                if result is not None:
                    torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_static_range_without_steps_compiles_to_nothing(self):
        """``hl.static_range(0)`` around a reduction, a store, a device
        loop, in a static range that takes steps, bound by a dim of size 0,
        and before an ``hl.grid``: the code is that of the kernel without
        these loops."""
        x = torch.arange(32.0).reshape(8, 4)
        empty = torch.empty(0)
        fn = _static_ranges_without_steps
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, empty, 0, True)
        expected = 2 * x[:, 0] + 1 + x[:, 2]
        torch.testing.assert_close(python, expected, rtol=0, atol=0)
        statements = {}
        for loops in (True, False):
            with cpu_target():
                bound = cpu_bind(
                    helion.kernel(fn, static_shapes=True), (x, empty, 0, loops)
                )
                code = bound.to_code(bound.config_spec.default_config())
            # Without the comments, which quote the kernel's source.
            statements[loops] = [
                line for line in code.splitlines() if not line.lstrip().startswith("#")
            ]
        self.assertEqual(statements[True], statements[False])

    def test_loop_over_an_empty_list_or_dict_is_refused(self):
        """A call that adds to a list or a dict in place runs on stand-ins
        when the kernel is typed, and the type keeps the container empty
        (KNOWN_GAPS.md, container-changed-in-place).  A loop or a
        comprehension over an empty list or dict stays refused, since the
        run may give it elements."""
        x = torch.arange(8.0)
        fn = _loop_over_a_container_a_call_fills
        for form in ("comprehension", "dict", "device loop"):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, form)
                torch.testing.assert_close(python, x * 3, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.TypeInferenceError,
                        "^Iteration over .* is not supported: it has no "
                        "elements, but a call may add some in place",
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x, form))

    def test_loop_over_an_item_that_a_static_index_selects(self):
        x = torch.arange(8.0)
        fn = _loop_over_a_selected_item
        for form in ("loop", "static range", "comprehension"):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, form)
                torch.testing.assert_close(python, x * 2, rtol=0, atol=0)
                _, result = _bind_and_interpret(fn, x, form)
                if result is not None:
                    torch.testing.assert_close(result, python)

    def test_generator_expression_over_nothing(self):
        x = torch.arange(8.0)
        fn = _generator_over_nothing
        for form in ("host", "device"):
            python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, form)
            torch.testing.assert_close(python, x * 3, rtol=0, atol=0)
        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.TypeInferenceError,
                r"^Iteration over SequenceType\(\(\)\) in a generator "
                "expression is not supported: it has no elements",
            ),
        ):
            cpu_bind(helion.kernel(fn, static_shapes=True), (x, "host"))
        _, result = _bind_and_interpret(fn, x, "device")
        if result is not None:
            torch.testing.assert_close(result, x * 3)

    def test_loop_over_a_slice_of_run_time_contents_is_refused(self):
        """A slice of a sequence whose contents only the run knows keeps no
        element type, and may hold elements: the error does not call it
        empty."""
        x = torch.arange(8.0)
        fn = _loop_over_a_slice_of_run_time_contents
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x * 7, rtol=0, atol=0)
        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.TypeInferenceError,
                "^Iteration over .* is not supported: "
                "the type of its elements is not known",
            ),
        ):
            cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_loop_over_run_time_contents_without_a_survivor_compiles(self):
        """A sequence whose contents only the run knows has an element
        type; that the run leaves it empty is no reason to refuse it."""
        x = torch.arange(8.0)
        fn = _loop_over_no_survivor
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x * 2, rtol=0, atol=0)
        _, result = _bind_and_interpret(fn, x)
        if result is not None:
            torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_call_on_a_slice_of_run_time_contents_names_the_stand_in(self):
        """A host call runs on the compiler's stand-in for such a slice,
        which holds nothing.  What the call raises there (``max() iterable
        argument is empty``) need not be true of the values the kernel
        runs with, so the error says what the call ran on.  It keeps what
        the call raised: a call that Python fails as well for its number
        of arguments shows that; one that Python fails for an argument
        that the stand-in never reaches (the ``key`` of ``max``) shows the
        stand-in's error, with the same note."""
        x = torch.arange(8.0)
        note = r" \(the call ran on a stand-in for .* that holds no elements: "
        for fn, python, text in (
            (
                _max_of_a_slice_of_run_time_contents,
                x * 3,
                r"ValueError: max\(\) (arg|iterable argument) is (an )?empty",
            ),
            (
                _min_of_a_slice_of_run_time_contents,
                x * 2,
                r"ValueError: min\(\) (arg|iterable argument) is (an )?empty",
            ),
            (
                _len_with_two_arguments_of_a_slice_of_run_time_contents,
                TypeError,
                r"TypeError: len\(\) takes exactly one argument \(2 given\)",
            ),
            (
                _max_with_a_key_of_a_slice_of_run_time_contents,
                TypeError,
                r"ValueError: max\(\) (arg|iterable argument) is (an )?empty",
            ),
        ):
            with self.subTest(kernel=fn.__name__):
                reference = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)
                if isinstance(python, torch.Tensor):
                    torch.testing.assert_close(reference(x), python, rtol=0, atol=0)
                else:
                    with self.assertRaises(python):
                        reference(x)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(exc.TorchOpTracingError, text + note),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_call_that_fails_on_known_contents_says_nothing_of_a_stand_in(self):
        """The note is for a stand-in that holds nothing: not for a sequence
        that is empty in every run, nor for a list of run-time contents
        whose stand-in holds elements."""
        x = torch.arange(8.0)
        for fn, error, text in (
            (
                _max_of_a_sequence_known_to_be_empty,
                ValueError,
                r"max\(\) (arg|iterable argument) is (an )?empty",
            ),
            (
                _max_with_a_key_that_is_no_function,
                TypeError,
                "'int' object is not callable",
            ),
        ):
            with self.subTest(kernel=fn.__name__):
                with self.assertRaises(error):
                    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(exc.TorchOpTracingError, text) as caught,
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))
                self.assertNotIn("stand-in", str(caught.exception))


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestContainersThatACallChangesInDeviceCode(RefEagerTestDisabled, TestCase):
    """The lowering keeps a record of where the items of a list, tuple or
    dict that device code builds come from, as the container was built.  A
    call that adds an item in place does not reach the record, and looking
    the item up ended in an InternalError (``IndexError: list index out of
    range``, ``KeyError`` for a dict)."""

    def test_item_that_a_call_added_is_refused(self):
        x = torch.arange(8.0)
        for fn, expected, kind in (
            (_call_adds_an_item_to_a_list_of_device_code, x + 2, "list"),
            (_call_adds_a_key_to_a_dict_of_device_code, x + 2, "dict"),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.StatementNotSupported,
                        f"an item that a call added to a {kind} built in device code",
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_items_that_the_record_holds_are_found_as_before(self):
        """A list that a call made shorter (every item that is left has its
        place in the record) and an item read by a negative index: such
        kernels compiled before and do now."""
        x = torch.arange(8.0)
        for fn, expected in (
            (_call_clears_a_list_of_device_code, x),
            (_last_item_of_a_list_of_device_code, x + 2),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                _, result = _bind_and_interpret(fn, x)
                if result is not None:
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestItemThatAContainerOfDeviceCodeDoesNotHave(RefEagerTestDisabled, TestCase):
    """A subscript of a list, tuple or dict in device code is evaluated when
    the kernel is compiled, on the container as the compiler holds it.  For
    an index or a key that the container does not hold there, type
    propagation raises ``TypeInferenceError`` with Python's text when the
    index is a literal that is read; the other forms ended in an
    InternalError, and so did an index of the wrong type.  In the first
    two tests Python raises the same error.  The compiler's container can
    be behind Python's (an item that a host call added) or a stand-in for
    contents that only the run knows (the last test).

    The first two kernels of the first test are also the guard of the
    refusal above: an index past the end of a list or a tuple that no call
    changed gets the container's error, not "an item that a call added"."""

    def test_missing_item_is_reported_with_pythons_text_and_the_statement(self):
        x = torch.arange(8.0)
        for fn, error, text, statement in (
            (
                _index_past_the_end_of_a_list_of_device_code,
                IndexError,
                "IndexError: list index out of range",
                "acc = acc + items[i]",
            ),
            (
                _index_past_the_end_of_a_tuple_of_device_code,
                IndexError,
                "IndexError: tuple index out of range",
                "acc = acc + items[i]",
            ),
            (
                _index_before_the_start_of_a_list_of_device_code,
                IndexError,
                "IndexError: list index out of range",
                "acc = acc + items[-i - 1]",
            ),
            (
                _assignment_past_the_end_of_a_list_of_device_code,
                IndexError,
                "IndexError: list assignment index out of range",
                "items[i] = x[tile] + 1",
            ),
            (
                _assignment_by_a_literal_past_the_end_of_a_list,
                IndexError,
                "IndexError: list assignment index out of range",
                "items[2] = x[tile] + 1",
            ),
            (
                _item_of_a_list_that_a_call_cleared,
                IndexError,
                "IndexError: list index out of range",
                "out[tile] = x[tile] + items[0]",
            ),
            (
                _key_that_a_call_removed_from_a_dict,
                KeyError,
                "KeyError: 'a'",
                'out[tile] = x[tile] + entries["a"]',
            ),
        ):
            with self.subTest(kernel=fn.__name__):
                with self.assertRaises(error):
                    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.TypeInferenceError, re.escape(text)
                    ) as caught,
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))
                self.assertIn(statement, str(caught.exception))

    def test_index_of_the_wrong_type_is_reported_with_pythons_text(self):
        x = torch.arange(8.0)
        for fn in (
            _string_index_of_a_list_of_device_code,
            _assignment_by_a_string_index_of_a_list,
        ):
            with self.subTest(kernel=fn.__name__):
                with self.assertRaises(TypeError):
                    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.TypeInferenceError,
                        "TypeError: list indices must be integers",
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_assignments_within_the_list_compile_as_before(self):
        x = torch.arange(8.0)
        fn = _assignments_within_a_list_of_device_code
        expected = x * 2 + 1
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, expected, rtol=0, atol=0)
        _, result = _bind_and_interpret(fn, x)
        if result is not None:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_item_that_a_host_call_added_gets_the_error_of_a_literal_index(self):
        """KNOWN_GAPS.md, container-changed-in-place: a call that changes a
        container in place does not reach the compiler's copy of it.  The
        index is in range in Python; the compiler evaluates it on the list
        as it was built, and the kernel ends in the error that a literal
        index of that list gets (it ended in an InternalError)."""
        x = torch.arange(8.0)
        fn = _index_of_an_item_that_a_host_call_added
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x + 8, rtol=0, atol=0)
        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.TypeInferenceError, "IndexError: list index out of range"
            ) as caught,
        ):
            cpu_bind(helion.kernel(fn, static_shapes=True), (x,))
        self.assertNotIn("stand-in", str(caught.exception))

    def test_subscript_of_run_time_contents_names_the_stand_in(self):
        """The compiler holds a stand-in for a list whose contents are known
        when the kernel runs: one item here, and none for a slice of it.  A
        subscript past the stand-in is refused (the assignment ended in an
        InternalError, the read in ``TypeInferenceError: IndexError: list
        index out of range``), and Python has the item: the error says that
        the subscript ran on a stand-in."""
        x = torch.arange(8.0)
        for fn, expected, text in (
            (
                _assignment_into_a_list_of_run_time_contents,
                x + 7,
                "IndexError: list assignment index out of range",
            ),
            (
                _item_of_a_slice_of_run_time_contents,
                x + 3,
                "IndexError: list index out of range",
            ),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.TypeInferenceError,
                        re.escape(f"{text} (the subscript ran on a stand-in for"),
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestElseBlockOfALoop(RefEagerTestDisabled, TestCase):
    """In device code the lowering has no ``else`` block for a loop over a
    sequence or a range, and asserted that."""

    def test_else_block_that_the_lowering_never_reaches_compiles(self):
        """The refusal is the lowering's: a loop with an ``else`` block in
        a branch that it drops, when it unrolls the loop around it, has
        always compiled."""
        x = torch.arange(8.0)
        fn = _device_loop_with_else_in_a_branch_that_never_runs
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x + 3, rtol=0, atol=0)
        _, result = _bind_and_interpret(fn, x)
        if result is not None:
            torch.testing.assert_close(result, x + 3, rtol=0, atol=0)

    def test_device_loop_with_an_else_block_is_refused(self):
        """In device code the lowering has no ``else`` block for a loop
        over a sequence or a range, as for ``hl.tile`` and ``hl.grid``
        loops, which are refused with one: such a loop ended in an
        assertion and is refused with an error of Helion's own."""
        x = torch.arange(8.0)
        fn = _device_loop_with_else
        for form, expected in (("tuple", (x + 3) * 2), ("range", (x + 3) * 10)):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, form)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(exc.StatementNotSupported, "for ... else"),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x, form))


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestDeviceLoopInANestedFunction(RefEagerTestDisabled, TestCase):
    """A function that the kernel defines, with an ``hl.tile`` or
    ``hl.grid`` loop in it, is refused when host code calls it
    (``NestedGridLoop``).  Called from a device loop it got past type
    propagation, and generating the host code of its ``def``, where the
    loop has no form, ended in an assertion (``Expected loop type:
    LoopType.DEVICE``); with an ``hl.jagged_tile`` loop it ended in
    ``NotInsideKernel``, which asks for the kernel's decorator."""

    def test_call_from_device_code_is_refused(self):
        x = torch.arange(32.0).reshape(8, 4)
        for fn in (
            _tile_loop_in_a_function_that_device_code_calls,
            _grid_loop_in_a_function_that_device_code_calls,
            _jagged_tile_loop_in_a_function_that_device_code_calls,
        ):
            with (
                self.subTest(kernel=fn.__name__),
                self.assertRaises(exc.NestedGridLoop),
            ):
                _bind_and_interpret(fn, x)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestItemThatAStaticIndexSelects(RefEagerTestDisabled, TestCase):
    def test_static_step_skips_invalid_operands(self):
        def apply(x):
            out = torch.empty_like(x)
            groups = ((1,), ())
            for t in hl.tile(x.size(0)):
                acc = x[t]
                for i in hl.static_range(2):
                    acc = acc + (groups[i][0] if groups[i] else 0)
                    acc = acc + sum(groups[i][0] if groups[i] else 0 for _ in (1, 2))
                    if groups[i] and groups[i][0]:
                        acc = acc + 2
                    if not groups[i] or groups[i][0]:
                        acc = acc + 3
                out[t] = acc
            return out

        x = torch.arange(8.0)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, x + 11)

    def test_static_step_skips_computed_calls(self):
        def apply(x):
            out = torch.empty_like(x)
            groups = ((1,), ())
            for t in hl.tile(x.size(0)):
                acc = x[t]
                for i in hl.static_range(1, -1, -1):
                    acc = acc + ((min, max)[1](groups[i][0], 0) if groups[i] else 0)
                    if groups[i] and (min, max)[groups[i][0]](1, 0):
                        acc = acc + 2
                    if 0 < len(groups[i]) < (min, max)[1](groups[i][0], 2):
                        acc = acc + 4
                out[t] = acc
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_code_that_only_a_later_iteration_reaches_is_typed(self):
        x = torch.arange(8.0)
        fn = _code_typing_skips_for_the_first_item
        for form in (
            "dict comprehension",
            "branch",
            "store in a branch",
            "unpacking store in a branch",
            "subscript in a branch",
            "host tensor in a branch",
            "dict comprehension of a constant",
            "dict comprehension of its target",
            "branch of the loop's own values",
            "items in a branch",
        ):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, form)
                torch.testing.assert_close(python, x * 2, rtol=0, atol=0)
                _, result = _bind_and_interpret(fn, x, form)
                if result is not None:
                    torch.testing.assert_close(result, x * 2, rtol=0, atol=0)

    def test_generator_expression_is_true(self):
        """A generator expression over an item that is empty at ``i = 1``,
        tested directly, through a name, a tuple, ``not``, ``bool()`` with
        and without a starred argument, ``any()``, ``not in``, ``or`` and
        ``and``, a tuple that ``or`` gives, a conditional expression's value
        and a function: the device code took the truth, or the equality, of
        the empty tuple there, where a generator object is true and equals
        only itself.  Each form gives the code of the
        kernel that adds 1 at each step.  Values that are not generators
        keep their truth: ``tuple(g)``, ``any`` of a generator's elements,
        a name that a branch on the device binds to a tensor, the item that
        a pop moves to the front, and the tuple of ``None`` elements, which
        lost its elements before."""
        x = torch.arange(8.0)
        flag = torch.ones(1)
        fn = _truth_of_a_generator
        reference, _ = _bind_and_interpret(fn, x, flag, "reference")
        for form in (
            "if",
            "conditional expression",
            "name",
            "tuple",
            "not",
            "bool",
            "starred bool",
            "any",
            "or",
            "and",
            "tuple from or",
            "conditional value",
            "function",
        ):
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, flag, form)
                torch.testing.assert_close(python, x + 2, rtol=0, atol=0)
                code, result = _bind_and_interpret(fn, x, flag, form)
                self.assertEqual(_statements(code), _statements(reference))
                if result is not None:
                    torch.testing.assert_close(result, x + 2, rtol=0, atol=0)
        for form, added in EXPECTED_TRUTH.items():
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, flag, form)
                torch.testing.assert_close(python, x + added, rtol=0, atol=0)
                _, result = _bind_and_interpret(fn, x, flag, form)
                if result is not None:
                    torch.testing.assert_close(result, x + added, rtol=0, atol=0)

    def test_generator_is_itself(self):
        """A generator is itself and no other value for ``is``: not its
        tuple, and one generator where a branch on the device lifts two
        names of it (an empty generator was the empty tuple, and one with
        elements two copies).  The first two forms give the code of the
        kernel that adds what Python adds, on both backends."""
        x = torch.arange(8.0)
        flag = torch.ones(1)
        fn = _identity_of_a_generator
        references = {
            added: _statements(
                _bind_and_interpret(fn, x, flag, "add 1" if added else "none")[0]
            )
            for added in (0, 1)
        }
        for form, added in EXPECTED_IDENTITY.items():
            with self.subTest(form=form):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, flag, form)
                torch.testing.assert_close(python, x + added, rtol=0, atol=0)
                code, result = _bind_and_interpret(fn, x, flag, form)
                self.assertEqual(_statements(code), references[added])
                if result is not None:
                    torch.testing.assert_close(result, x + added, rtol=0, atol=0)
        form = "two names of one generator in a branch"
        with self.subTest(form=form):
            python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, flag, form)
            torch.testing.assert_close(python, x + 2, rtol=0, atol=0)
            _, result = _bind_and_interpret(fn, x, flag, form)
            if result is not None:
                torch.testing.assert_close(result, x + 2, rtol=0, atol=0)

    def test_item_assignment_to_a_comprehension_value(self):
        x = torch.arange(8.0)
        fn = _item_assignment_to_a_comprehension
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(
            x, "list comprehension"
        )
        torch.testing.assert_close(python, x + 2)
        _, result = _bind_and_interpret(fn, x, "list comprehension")
        if result is not None:
            torch.testing.assert_close(result, python)
        with self.assertRaises(TypeError):
            helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, "generator")
        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.TypeInferenceError, "does not support item assignment"
            ),
        ):
            cpu_bind(helion.kernel(fn, static_shapes=True), (x, "generator"))

    def test_comprehension_item_can_change_type_through_alias(self):
        def apply(x):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                values = [None for _ in (1,)]
                alias = values
                alias[0] = x[tile]
                out[tile] = values[0] + 1
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_comprehension_comparisons(self):
        x = torch.arange(8.0)
        fn = _comprehension_comparisons
        python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x + 358)
        _, result = _bind_and_interpret(fn, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_generator_scopes_and_lifted_elements(self):
        def apply(x):
            def terms(factor):
                return (factor * i for i in (1, 2))

            def scaled(g):
                total = sum(g)
                v = 2
                return total * v

            out = torch.empty_like(x)
            groups = ((1,), ())
            for t in hl.tile(x.size(0)):
                v = x[t] + 1
                acc = scaled(v * k for k in (1, 2)) + sum(terms(3))
                # The common type can reach only one arm. Both need annotations.
                acc = acc + sum(x[t] if groups[i] else x[t] * 2 for i in (0, 1))
                first = (v * k for k in (1, 2))
                second = (a * 2 for a in first)
                alias = second
                if x[1] > 0:
                    if alias == second:
                        acc = acc + sum(second)
                else:
                    acc = acc + sum(alias) + 1
                out[t] = acc
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_materialized_generator_compatibility(self):
        # Existing kernels can read this materialized sequence. See
        # generator-expression-evaluated-where-it-is-written in KNOWN_GAPS.md.
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                g = (i for i in (7, 8))
                out[t] = x[t] + len(g) + g[0]
            return out

        x = torch.arange(8.0)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, x + 9)

    def test_materialized_generator_requires_a_common_element_type(self):
        # A generator must not gain support for heterogeneous inputs while
        # each runtime trip would consume the materialized elements again.
        def apply(x, mixed_inputs: hl.constexpr):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                if mixed_inputs:
                    g = (x[t] for _ in (x[t], 1))
                else:
                    g = (x[t] if k else 1 for k in (0, 1))
                acc = x[t]
                for _ in range(2):
                    acc = acc + sum(g)
                out[t] = acc
            return out

        for mixed_inputs in (True, False):
            with (
                self.subTest(mixed_inputs=mixed_inputs),
                cpu_target(),
                self.assertRaisesRegex(exc.TypeInferenceError, "Can't combine types"),
            ):
                cpu_bind(
                    helion.kernel(apply, static_shapes=True),
                    (torch.ones(8), mixed_inputs),
                )

    def test_materialized_generator_requires_common_enclosing_types(self):
        def apply(x, form: hl.constexpr):
            def terms(item, idx, t):
                return (v[t] if idx == 0 else v for v in (item,))

            out = torch.empty_like(x)
            heterogeneous = (x, 1)
            for t in hl.tile(x.size(0)):
                acc = x[t]
                if form == "consume" or form == "starred":
                    g = (x[t] for _ in (1, 2))
                    held = (g,)
                    values = [
                        (heterogeneous[i][t] if i == 0 else heterogeneous[i])
                        + (sum(*held) if form == "starred" else sum(g))
                        for i in (0, 1)
                    ]
                    acc = sum(values)
                elif form == "boxed" or form == "positional" or form == "keyword":
                    # A Python helper reads inside its argument without
                    # the compiler visiting the expression for the item.
                    g = (x[t] for _ in (1, 2))
                    args = ((g,),)
                    kwargs = {"box": [g]}
                    values = [
                        (heterogeneous[i][t] if i == 0 else heterogeneous[i])
                        + (
                            _consume_box(*args)
                            if form == "positional"
                            else _consume_box(**kwargs)
                            if form == "keyword"
                            else _consume_box(args[0])
                        )
                        for i in (0, 1)
                    ]
                    acc = sum(values)
                elif form == "nested":
                    g = (x[t] for _ in (1, 2))
                    held = (g,)
                    i = 0
                    while i < 2:
                        j = i
                        while j < 2:
                            j += 1
                            item = heterogeneous[i]
                            acc = acc + (item[t] if i == 0 else item) + sum(*held)
                        i += 1
                else:
                    for idx in hl.static_range(2):
                        item = heterogeneous[idx]
                        if form == "direct":
                            acc = acc + sum(v[t] if idx == 0 else v for v in (item,))
                        else:
                            g = terms(item, idx, t)
                            acc = acc + sum(g) + sum(g)
                out[t] = acc
            return out

        x = torch.arange(8.0)
        eager = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)
        for form, factor in (
            ("create", 2),
            ("consume", 3),
            ("starred", 3),
            ("boxed", 3),
            ("positional", 3),
            ("keyword", 3),
            ("nested", 5),
        ):
            # The old common index check prevents replaying a materialized
            # generator, whether it was made inside or outside the loop.
            torch.testing.assert_close(eager(x, form), x * factor + 1)
            with (
                self.subTest(form=form),
                cpu_target(),
                self.assertRaisesRegex(exc.TypeInferenceError, "non-literal index"),
            ):
                cpu_bind(helion.kernel(apply, static_shapes=True), (x, form))
        _, direct = _bind_and_interpret(apply, x, "direct")
        if direct is not None:
            torch.testing.assert_close(direct, eager(x, "direct"))

    def test_comprehension_target_shadows_host_name(self):
        def apply(x):
            i = 7
            host_items = (3, 4)
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                total = sum([i + 1 for i in (1, 2)])
                total = total + sum(i for i in host_items)
                out[t] = x[t] + total + {i: i + 1 for i in (1, 2)}[1] + i
            return out

        x = torch.arange(8.0)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, x + 21)

    def test_materialized_generator_keeps_host_binding_check(self):
        def apply(x):
            i = 7
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                g = (x[t] for i in (1, 2))
                acc = x[t]
                for _ in range(2):
                    acc = acc + sum(g)
                out[t] = acc + i
            return out

        # Admitting this generator would replay both values on the second
        # trip, giving 5*x + 7 where Python gives 3*x + 7.
        x = torch.ones(8)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        torch.testing.assert_close(python, x * 3 + 7)
        with (
            cpu_target(),
            self.assertRaisesRegex(exc.CannotModifyHostVariableOnDevice, "'i'"),
        ):
            cpu_bind(helion.kernel(apply, static_shapes=True), (x,))

    def test_generator_keeps_checks_on_nested_comprehensions(self):
        def apply(x, shadow: hl.constexpr):
            i = 7
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                if shadow:
                    g = (x[t] for _ in [i + 1 for i in (1, 2)])
                else:
                    g = (x[t] for _ in [1 for _ in (x[t], 2)])
                acc = x[t]
                for _ in range(2):
                    acc = acc + sum(g)
                out[t] = acc + i
            return out

        for shadow, error in (
            (True, exc.CannotModifyHostVariableOnDevice),
            (False, exc.TypeInferenceError),
        ):
            with self.subTest(shadow=shadow), cpu_target(), self.assertRaises(error):
                cpu_bind(
                    helion.kernel(apply, static_shapes=True), (torch.ones(8), shadow)
                )

    def test_generator_keeps_a_shared_helper_body(self):
        def apply(x):
            def double(value):
                return value + value

            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                g = (double(x[t].int()) + double(x[t]) for _ in (1, 2))
                acc = x[t]
                for _ in range(2):
                    acc = acc + sum(g)
                out[t] = acc
            return out

        with cpu_target(), self.assertRaises(exc.ControlFlowTensorMismatch):
            cpu_bind(helion.kernel(apply, static_shapes=True), (torch.ones(8),))

    def test_generator_shared_helper_body_reads_both_arms(self):
        def apply(x):
            groups = ((1,), ())

            def inner(t):
                acc = x[t]
                for i in hl.static_range(2):
                    acc = acc + (x[t] if groups[i] else 2 * x[t])
                return acc

            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = sum(inner(t) for _ in (1,))
            return out

        x = torch.ones(8)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, 4 * x)

    def test_comprehension_assignment_expressions(self):
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                i = 7
                last = 0
                values = [(last := last + i) for i in (1, 2)]
                mapping = {i: (last := last + i) for i in (1, 2)}
                if last == 6:
                    out[t] = x[t] + i + sum(values) + mapping[1] + last
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_assignment_expressions_in_calls_and_indices(self):
        def apply(x):
            out = torch.zeros_like(x)
            for t in hl.tile(x.size(0)):
                v = x[t]
                result = v.sub(v := v * 2)
                index = 0
                value = x[(index := index + 1)]
                out[(index := index + 1)] = value
                out[(index := index + 1)] += 1
                if index < 1 < (index := 5):
                    index = 6
                if index == 3:
                    out[t] = result + value + index
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_longer_sequence_at_second_device_call(self):
        def apply(x):
            def add(items, z, t):
                for item in items:
                    z = z + item[t].reshape(-1)
                return z

            out = torch.empty_like(x)
            column = x[:, None]
            for t in hl.tile(x.size(0)):
                value = add((column, column), x[t], t)
                # The new step has a 1-D input. Reusing a previously
                # padded subscript would give it an extra trailing slice.
                out[t] = add((column, column, x), value, t)
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_computed_callee_and_different_names_for_one_helper(self):
        def apply(x):
            def double(v):
                return v + v

            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                alias = double
                i = 0
                value = (min, max)[(i := i + 1)](2, 3 + i)
                a = (double, alias)[(i := i - 1)](x[t] + i)
                b = (alias,)[0](x[t].to(torch.int32))
                out[t] = a + b + value + i
            return out

        x = torch.arange(8.0) + 0.5
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_computed_loop_callee_precedes_bounds_and_body(self):
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                i = 0
                acc = x[t]
                for _ in (range, range)[(i := i + 1)](i + 1):
                    acc = acc + 1
                for _ in (hl.grid, hl.grid)[(i := i - 1)](2):
                    acc = acc + i + 1
                v = x[t] + 1.0
                # Capture the new tensor as an input to the loop body.
                for _ in (range, range)[(v := v + 1.0) is None](2):
                    acc = acc + v
                out[t] = acc + i
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_static_indices_local_to_runtime_branches(self):
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                v = x[t]
                pairs = enumerate(i for i in (7, 8))
                if x[1] > 0:
                    for i, k in pairs:
                        v = v + i * k
                else:
                    for i, k in pairs:
                        v = v + 2 * i * k
                out[t] = v
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)

    def test_generator_assignment_waits_for_lazy_evaluation_support(self):
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                last = 0
                g = ((last := last + i) for i in (1, 2))
                out[t] = x[t] + last + sum(g)
            return out

        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.StatementNotSupported, "assignment expression in a device generator"
            ),
        ):
            cpu_bind(helion.kernel(apply, static_shapes=True), (torch.ones(8),))

    def test_held_augmented_assignment_uses_receiver_dtype(self):
        def apply(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                e = x[t].to(torch.bfloat16)
                acc = x[t]
                for v in (e, e):
                    e += x[t].float()
                    if e.dtype == torch.float32:
                        acc = acc + 2
                    else:
                        acc = acc + x[t] + v.float()
                out[t] = acc
            return out

        def invalid(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                e = x[t].to(torch.int32)
                for v in (e, e):
                    e += 0.5
                    out[t] = v
            return out

        x = torch.arange(8.0)
        python = helion.kernel(apply, ref_mode=helion.RefMode.EAGER)(x)
        _, result = _bind_and_interpret(apply, x)
        if result is not None:
            torch.testing.assert_close(result, python)
        with self.assertRaises(RuntimeError):
            helion.kernel(invalid, ref_mode=helion.RefMode.EAGER)(x)
        with (
            cpu_target(),
            self.assertRaisesRegex(exc.TypeInferenceError, "Cannot cast"),
        ):
            cpu_bind(helion.kernel(invalid, static_shapes=True), (x,))


def _promoted_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        x.size(), dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


def _promoted_copy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        y.size(), dtype=torch.promote_types(x.dtype, y.dtype), device=y.device
    )
    for tile in hl.tile(out.size()):
        out[tile] = y[tile]
    return out


class _WidePromotion(TorchFunctionMode):
    """Answers ``torch.promote_types`` with float64 and passes every other
    call on."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.promote_types:
            return torch.float64
        return func(*args, **(kwargs or {}))


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
class TestPromotedDtypeUnderFunctionModes(RefEagerTestDisabled, TestCase):
    """Host code names the dtype that ``torch.promote_types`` returns for
    the binding's dtypes (``generate_ast._name_promoted_dtypes``).  PyTorch
    hands that call to the active torch function modes, and no key of a
    binding holds them, so the name stands for the function's own answer
    and for a launch under no mode alone.  Naming the dtype outright took
    the call from a mode at the launch, and named a mode's answer at the
    trace for the launches under none."""

    def _host_dtype(
        self,
        fn: Callable[..., torch.Tensor] = _promoted_sum,
        x_dtype: torch.dtype = torch.float16,
        *,
        traced_under: TorchFunctionMode | None = None,
    ) -> str:
        """The ``dtype=`` expression of the kernel's host statement."""
        x = torch.empty(8, dtype=x_dtype)
        y = torch.empty(8, dtype=torch.float32)
        with cpu_target():
            if traced_under is None:
                bound = cpu_bind(helion.kernel(fn), (x, y))
            else:
                with traced_under:
                    bound = cpu_bind(helion.kernel(fn), (x, y))
            code = bound.to_code(bound.config_spec.default_config())
        (line,) = [
            line
            for line in code.splitlines()
            if "torch.empty(" in line and not line.lstrip().startswith("#")
        ]
        match = re.fullmatch(
            r"\s*out = torch\.empty\(\w\.size\(\), dtype=(.*), device=\w\.device\)",
            line,
        )
        assert match is not None, line
        return match.group(1)

    def test_a_mode_at_the_launch_answers_the_call(self):
        dtype = self._host_dtype()
        self.assertEqual(
            dtype,
            "torch.float32 if not torch._C._is_torch_function_mode_enabled() "
            "else torch.promote_types(x.dtype, y.dtype)",
        )
        names = {
            "torch": torch,
            "x": torch.empty(8, dtype=torch.float16),
            "y": torch.empty(8, dtype=torch.float32),
        }
        self.assertIs(eval(dtype, names), torch.float32)
        with _WidePromotion():
            self.assertIs(eval(dtype, names), torch.float64)
        # a stock ``torch.device`` context is a function mode too: the call
        # runs, and returns what the name says
        with torch.device("cpu"):
            self.assertIs(eval(dtype, names), torch.float32)

    def test_a_call_of_the_programs_own_around_the_name_stays_its_own(self):
        """A host function may bind the name of a builtin (``min = ...``)
        and call it around a promotion that is named.  The rebuilt call
        stays the program's: without its mark the name would be read as
        the builtin (``_host_builtins.min``), and ``min`` of these arguments
        raises.  The call that names its ``device`` stays under the name;
        the wrapper hands the other one to ``_helion_factory_call``, which
        calls the name it is given."""

        def shadowed(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, int]:
            min = abs  # noqa: A001
            low = min(
                -4 if torch.promote_types(x.dtype, y.dtype) == torch.float32 else -5
            )
            min = torch.empty  # noqa: A001
            out = min(
                x.size(),
                dtype=torch.promote_types(x.dtype, y.dtype),
                device=x.device,
            )
            for tile in hl.tile(x.size(0)):
                out[tile] = x[tile] + y[tile]
            return out, low

        x = torch.empty(8, dtype=torch.float16)
        y = torch.empty(8, dtype=torch.float32)
        with cpu_target():
            bound = cpu_bind(helion.kernel(shadowed), (x, y))
            code = bound.to_code(bound.config_spec.default_config())
        named = (
            "torch.float32 if not torch._C._is_torch_function_mode_enabled() "
            "else torch.promote_types(x.dtype, y.dtype)"
        )
        self.assertIn(
            f"low = _helion_factory_call(min, -4 if ({named}) == torch.float32 else -5)",
            code,
        )
        self.assertIn(f"min(x.size(), dtype={named}, device=x.device)", code)
        self.assertNotIn("_host_builtins.min(", code)

    def test_a_trace_under_a_mode_that_answers_otherwise_keeps_the_call(self):
        self.assertEqual(
            self._host_dtype(traced_under=_WidePromotion()),
            "torch.promote_types(x.dtype, y.dtype)",
        )

    def test_a_mode_that_answers_for_a_pair_the_function_refuses_keeps_the_call(self):
        """``torch.promote_types`` raises for FP8 beside another type, so
        only a mode can have typed such a call: the kernel renders with the
        statement as written."""
        with self.assertRaisesRegex(RuntimeError, "Float8"):
            torch.promote_types(torch.float8_e4m3fn, torch.float32)
        self.assertEqual(
            self._host_dtype(
                _promoted_copy, torch.float8_e4m3fn, traced_under=_WidePromotion()
            ),
            "torch.promote_types(x.dtype, y.dtype)",
        )


if __name__ == "__main__":
    unittest.main()
