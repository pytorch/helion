"""The rule that keeps a rewritten TensorMap as long as the device's fetch window."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from helion._compiler.cute.tensormap_fetch_window import fetch_window_elements
from helion._compiler.cute.tensormap_fetch_window import fetch_window_rows
from helion._compiler.cute.tensormap_fetch_window import row_shift_expr
from helion._compiler.cute.tensormap_fetch_window import window_overrun_expr

pytestmark = pytest.mark.cpu_only


def test_the_window_is_two_to_the_17_bytes() -> None:
    # Measured with two-byte and with four-byte elements.
    assert fetch_window_elements(2) == 1 << 16
    assert fetch_window_elements(4) == 1 << 15
    # Not measured: the same byte count.
    assert fetch_window_elements(1) == 1 << 17


def test_the_window_is_counted_in_whole_rows() -> None:
    # 2**16 two-byte elements are 18.3 rows of 3584 and 10.7 rows of 6144.
    assert fetch_window_rows(2, 3584, 1 << 20) == 19
    assert fetch_window_rows(2, 6144, 1 << 20) == 11
    assert fetch_window_rows(2, 256, 1 << 16) == 256
    # An operand smaller than the window cannot hold it.
    assert fetch_window_rows(2, 256, (1 << 16) - 1) is None
    # 2**17 bytes of four-byte elements are 128 rows of 256.
    assert fetch_window_rows(4, 256, 128 * 256) == 128
    assert fetch_window_rows(4, 256, 127 * 256) is None


def test_the_shift_holds_the_window_without_leaving_the_operand() -> None:
    statement = row_shift_expr(19, "rows", "start")
    assert statement == (
        "min(max(cutlass.Int32(19) - rows, cutlass.Int32(0)), cutlass.Int32(start))"
    )
    scope = {"cutlass": SimpleNamespace(Int32=int)}
    # (group rows, rows in front of the group) -> the shift
    for rows, start, shift in (
        (5, 2043, 14),  # a short last group: 19 rows end at its last row
        (5, 3, 3),  # no more than the rows in front of it
        (5, 0, 0),  # the operand's first group keeps its own rows
        (19, 100, 0),  # a group as long as the window
        (4000, 100, 0),
    ):
        assert eval(statement, scope | {"rows": rows, "start": start}) == shift
        assert rows + shift >= min(19, rows + start)


def test_a_base_inside_a_row_can_put_the_window_behind_the_operand() -> None:
    # 2**17 bytes are 32768 four-byte elements.
    statement = window_overrun_expr(4, "base", 40960)
    assert statement == (
        "cutlass.Int64(base) + cutlass.Int64(32768) > cutlass.Int64(40960)"
    )
    scope = {"cutlass": SimpleNamespace(Int64=int)}
    # The operand's first element: the window is the operand's own memory.
    assert not eval(statement, scope | {"base": 0})
    # The last base the window fits behind, and the first it does not.
    assert not eval(statement, scope | {"base": 40960 - 32768})
    assert eval(statement, scope | {"base": 40960 - 32768 + 1})
