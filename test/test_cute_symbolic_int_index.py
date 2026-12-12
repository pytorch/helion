"""A symbolic int as a scalar index of a CuTe subscript.

An int that the kernel takes as an argument, or that a host statement
computes from one, is negative only when the kernel runs.  Inside its dim
it counts from the dim's end, as a Python int in that place does: the
resolver selects ``i + size`` for it.  So are the coordinates of a loop
whose begin may be negative (``hl.grid(-2, 0)``, ``hl.tile(begin, end)`` of
int arguments).  The coordinates of a loop that starts at 0 or above are
never negative and keep their expression.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

# The generated code depends on the function, the settings and the tensors'
# layouts, not on the int the kernel is called with: each kernel is bound
# and rendered once per such key, and the cases that differ in the int run
# that one code.
_SOURCES: dict[tuple[object, ...], str] = {}


def _source(
    fn: Callable[..., torch.Tensor], args: tuple[object, ...], static: bool
) -> str:
    """The CuTe code of ``fn`` at its default config, bound on the CPU."""
    key = (
        fn,
        static,
        tuple(tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor)),
    )
    if key not in _SOURCES:
        with cpu_target():
            bound = cpu_bind(
                helion.kernel(fn, backend="cute", static_shapes=static), args
            )
            _SOURCES[key] = bound.to_code(bound.config_spec.default_config())
    return _SOURCES[key]


def _row_loaded_at_an_int(x: torch.Tensor, out: torch.Tensor, i: int) -> torch.Tensor:
    for tile_n in hl.tile(x.size(1)):
        out[tile_n] = x[i, tile_n]
    return out


def _column_loaded_at_a_host_int(
    x: torch.Tensor, out: torch.Tensor, i: int
) -> torch.Tensor:
    j = i - 1
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, j]
    return out


def _rows_stored_at_two_ints(
    x: torch.Tensor, out: torch.Tensor, i: int, j: int
) -> torch.Tensor:
    for tile_n in hl.tile(x.size(1)):
        out[i, tile_n] = x[0, tile_n]
        out[j, tile_n] = x[1, tile_n]
    return out


def _row_added_at_an_int(x: torch.Tensor, out: torch.Tensor, i: int) -> torch.Tensor:
    for tile_n in hl.tile(x.size(1)):
        hl.atomic_add(out, [i, tile_n], x[0, tile_n])
    return out


def _row_loaded_at_a_tiles_begin(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m.begin, tile_n] = x[tile_m.begin, tile_n]
    return out


# The select as the code spells it: the index from the end where it is
# negative and inside its dim, the index itself elsewhere.
_SELECT = re.compile(
    r"index_\d+ = \((\w+) if \1 \+ \S+ < 0 else \1 \+ \S+\) if \1 < 0 else \1\n"
)


# The entry in the first dim (an argument) and in the last (a host
# statement's `i - 1`); the two ends of the negative range and a
# non-negative value; static and dynamic shapes, which spell the size as a
# number and as the tensor's.
@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    ("fn", "value", "where"),
    [
        (_row_loaded_at_an_int, -1, 3),
        (_row_loaded_at_an_int, -4, 0),
        (_row_loaded_at_an_int, 2, 2),
        (_column_loaded_at_a_host_int, -1, (slice(None), 15)),
        (_column_loaded_at_a_host_int, -16, (slice(None), 0)),
    ],
)
def test_a_load_at_a_negative_symbolic_int_counts_from_the_end(
    fn: Callable[..., torch.Tensor], value: int, where: object, static: bool
) -> None:
    x = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    expected = x[where]
    host = fn is _column_loaded_at_a_host_int
    args = (x, torch.zeros(expected.shape), value + 1 if host else value)
    code = _source(fn, args, static)
    assert _SELECT.search(code), code
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("static", [True, False])
def test_a_store_at_a_negative_symbolic_int_counts_from_the_end(static: bool) -> None:
    """Rows -1 and -2 of two are rows 1 and 0: every element is stored once."""
    x = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    args = (x, torch.zeros(2, 16), -1, -2)
    code = _source(_rows_stored_at_two_ints, args, static)
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, x[[1, 0]])


def test_an_atomic_at_a_symbolic_int_takes_the_selected_index() -> None:
    args = (torch.zeros(4, 16), torch.zeros(4, 16), -1)
    code = _source(_row_added_at_an_int, args, True)
    select = _SELECT.search(code)
    assert select, code
    name = select.group(0).split(" = ")[0]
    assert re.search(rf"cute\.arch\.atomic_add\([^\n]*\({name}, ", code), code


def _rows_loaded_in_loops_from_zero_or_above(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_n in hl.tile(x.size(1)):
        for i in hl.grid(0, 2):
            out[i, tile_n] = x[i, tile_n]
        for own in hl.tile(2, x.size(0), block_size=2):
            out[own.begin, tile_n] = x[own.id + 1, tile_n]
    return out


@pytest.mark.parametrize(
    "fn", [_row_loaded_at_a_tiles_begin, _rows_loaded_in_loops_from_zero_or_above]
)
def test_the_coordinates_of_a_loop_from_zero_or_above_get_no_select(
    fn: Callable[..., torch.Tensor],
) -> None:
    args = (torch.zeros(4, 16), torch.zeros(4, 16))
    code = _source(fn, args, False)
    assert not _SELECT.search(code), code


def _rows_in_a_grid_from_minus_two(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i in hl.grid(-2, 0):
        for tile_n in hl.tile(x.size(1)):
            out[i + 2, tile_n] = x[i, tile_n]
            out[i, tile_n] = x[i + 1, tile_n]
    return out


@pytest.mark.parametrize("static", [True, False])
def test_the_index_of_a_grid_that_starts_below_zero_counts_from_the_end(
    static: bool,
) -> None:
    """``hl.grid`` takes a begin of either sign: in ``hl.grid(-2, 0)`` the
    entries ``i`` and ``i + 1`` are the rows -2, -1 and -1, 0 of four."""
    x = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    args = (x, torch.zeros(4, 16))
    code = _source(_rows_in_a_grid_from_minus_two, args, static)
    assert _SELECT.search(code), code
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, x[[2, 3, 3, 0]])


def _rows_at_the_id_of_a_tile_between_two_ints(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    for own in hl.tile(begin, end, block_size=2):
        for tile_n in hl.tile(x.size(1)):
            out[own.id, tile_n] = x[own.begin, tile_n]
    return out


# One code for a loop below 0, for one that crosses it and for one that
# starts at 0: the bounds are known when the kernel runs, and an int argument
# that is 0 at the call that compiles the kernel is not taken for the
# literal.  The ids -2, -1 and -1, 0 are the rows 0, 1 and 1, 0 of two; the
# ids 0, 1 are the rows 0, 1.
@pytest.mark.parametrize(
    ("begin", "end", "source"), [(-4, 0, [4, 6]), (-2, 2, [0, 6]), (0, 4, [0, 2])]
)
def test_a_store_at_the_id_of_a_tile_below_zero_counts_from_the_end(
    begin: int, end: int, source: list[int]
) -> None:
    """A store through ``tile.id`` is guarded by its own bounds, which let a
    non-negative id through alone: the id of a loop that may start below 0
    is inside its dim from ``-size``, and counts from the end."""
    x = torch.randn(8, 16, generator=torch.Generator().manual_seed(0))
    args = (x, torch.zeros(2, 16), begin, end)
    code = _source(_rows_at_the_id_of_a_tile_between_two_ints, args, False)
    assert _SELECT.search(code), code
    assert re.search(r"// _BLOCK_SIZE_\d+ >= -", code), code
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, x[source])
