"""CPU tests: a Python conversion of a bool that compares a loop symbol.

A grid index and a tile's begin, end, id and count are symbols that a device
loop makes, and a comparison of one is a symbolic bool.  A Python conversion
of that bool runs while the kernel is traced, on the symbol's hint, which is
a placeholder: ``int(b)``, torch's own ``int(bool)`` where the bool stands in
``+``, ``-`` or ``*``, and ``bool(b)``, in the kernel's code and in a Python
function that the kernel calls with the bool, the symbol or the tile
(``sum``, ``any``, an ``if`` in a helper).  The kernel then computed with one
result in every tile; that is an error now.  The comparison itself, its
``not``, an ``if`` on it and its use beside a tensor are traced and stay as
they were, and so does a bool of anything but a loop symbol.
"""

from __future__ import annotations

import math
import operator
import sys
import traceback
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import sympy
import torch
from torch._inductor.codegen.triton import texpr
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import TruncToInt

import helion
from helion import exc
from helion._compiler import type_info
from helion._compiler.variable_origin import GridOrigin
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("binds kernels and reads their generated code"),
]


def _begin_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == 0) + 1)
    return out


def _one_minus_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (1 - (tile.begin == 0))
    return out


def _three_times_end(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (3 * (tile.end == x.size(0)))
    return out


def _int_of_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.begin == 0)
    return out


def _float_of_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + float(tile.begin == 0)
    return out


def _bool_of_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + bool(tile.begin == 0)
    return out


def _grid_index_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[0, i] = x[i] + ((i == 0) + 1)
    return out


def _not_begin_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((not (tile.begin == 0)) + 1)  # noqa: SIM201
    return out


def _id_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.id == 0) + 1)
    return out


def _count_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.count > 100) + 1)
    return out


def _begin_and_size_plus_one(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    # The bool names a loop symbol and a size.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == x.size(0) - 4) + 1)
    return out


def _begin_and_argument_plus_one(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == n) + 1)
    return out


def _same_in_every_tile_plus_one(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    # True in every tile and at the hint: the one kind of kernel that computed
    # the right number before and is refused.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin >= 0) + 1)
    return out


def _sum_of_bools(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + sum((tile.begin == 0, tile.end == x.size(0)))
    return out


def _sym_int_of_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + torch.sym_int(tile.begin == 0)
    return out


def _operator_add(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + operator.add(tile.begin == 0, 1)
    return out


def _any_of_bools(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + any((tile.begin == 0, tile.end == x.size(0)))
    return out


def _all_of_bools(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + all((tile.begin == 0, tile.end == 4))
    return out


def _operator_truth(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + operator.truth(tile.begin == 0)
    return out


def _pick(flag: bool) -> int:
    if flag:
        return 2
    return 1


def _helper_tests_the_bool(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _pick(tile.begin == 0)
    return out


def _choose(value: torch.Tensor, flag: bool) -> torch.Tensor:
    if flag:
        return value + 1
    return value - 1


def _helper_tests_the_bool_beside_a_tensor(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = _choose(x[tile], tile.begin == 0)
    return out


def _begin_in_a_tuple(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin == 0) in (True, 2))
    return out


def _begin_in_numbers(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    # The membership test makes the comparison itself, from the symbol.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + (tile.begin in (0, 4))
    return out


def _is_zero(begin: int) -> int:
    return int(begin == 0)


def _helper_compares_the_symbol(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    # The helper is given the symbol and makes the comparison itself.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _is_zero(tile.begin)
    return out


def _starts_at_zero(tile: hl.Tile) -> int:
    if tile.begin == 0:
        return 2
    return 1


def _helper_compares_the_tiles_begin(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _starts_at_zero(tile)
    return out


def _begin_in_a_pair(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    # Python's ``==`` of two sequences makes the comparison of each pair of
    # items itself, from the symbol, and takes its truth.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.begin, 1) == (0, 1))
    return out


def _bool_in_a_list(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ([tile.begin == 0] == [True])
    return out


def _int_of_the_symbol(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.begin)
    return out


def _int_of_an_expression(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.end - tile.begin + n)
    return out


def _int_of_a_floor_quotient(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.begin // 2)
    return out


def _int_of_a_float(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.begin * 1.5)
    return out


def _float_of_a_quotient(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + float(tile.id / 2)
    return out


def _bool_of_a_float(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + bool(tile.begin / 2)
    return out


def _root_of_a_float(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    # ``math.sqrt`` takes ``float()`` of its argument.
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + math.sqrt(tile.end * 1.5)
    return out


def _int_of_a_grid_indexes_float(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[0, i] = x[i] + int(i * 1.5)
    return out


def _int_of_the_count(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + int(tile.count)
    return out


def _int_of_a_grid_index(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        out[0, i] = x[i] + int(i)
    return out


def _to_int(value: int) -> int:
    return int(value)


def _helper_converts_the_symbol(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _to_int(tile.begin)
    return out


def _begin_of(tile: hl.Tile) -> int:
    return int(tile.begin)


def _helper_converts_the_tiles_begin(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _begin_of(tile)
    return out


def _args(n: int = 9) -> tuple[torch.Tensor, torch.Tensor, int]:
    return torch.full((11, 16), -7.0), torch.arange(16, dtype=torch.float32), n


def _triton_code(function: Callable[..., torch.Tensor]) -> str:
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _args())
        return bound.to_code(helion.Config(block_sizes=[4]))


def _inductors_rounding(
    rounding: type[sympy.Function], operand: str, *, integer: bool = False
) -> str:
    """The text that the installed Inductor prints for ``rounding`` of
    ``operand`` to a kernel's index type: a call of its helper where it has
    one, a libdevice call where it has none, and the operand alone where
    PyTorch's rounding function gives an integer operand back."""
    # `texpr` and `V.set_kernel_handler` are Inductor's own and no public
    # API: checked with PyTorch 2.13.0 (Triton 3.7.1), 2.14.1 (3.8.0) and
    # 2.16 (3.9.0).  A PyTorch that moves or renames them breaks this helper.
    symbol = sympy.Symbol("rounded_operand", integer=True if integer else None)
    # (Newer Inductor reads ``index_dtype_or_placeholder``; older, ``index_dtype``.)
    kernel = SimpleNamespace(
        index_dtype="tl.int64", index_dtype_or_placeholder="tl.int64"
    )
    with V.set_kernel_handler(kernel):
        return texpr(rounding(symbol)).replace("rounded_operand", operand)


def _stops_at(error: Exception, call: str) -> bool:
    """Whether Triton's CPU interpreter stopped inside the generated line
    that holds ``call``.  ``error`` is the interpreter's: it wraps whatever
    a kernel's code raises, and that exception's traceback names the line."""
    cause = error.__cause__
    if cause is None:
        return False
    return any(
        call in (frame.line or "")
        for frame in traceback.extract_tb(cause.__traceback__)
    )


# Each operator and conversion that takes the bool as a number or as a truth
# value, each function that reaches such a conversion by another way (through
# `int(bool)`: sum, torch.sym_int, operator.add; through `bool()`: any, all,
# operator.truth, a helper's `if` with and without a tensor, `in` of the bool
# and of the symbol, `==` of two sequences that hold the symbol or the bool),
# each kind of loop symbol, and a bool that names a loop symbol beside
# another symbol.
@pytest.mark.parametrize(
    ("function", "what"),
    [
        (_begin_plus_one, "Add"),
        (_one_minus_begin, "Sub"),
        (_three_times_end, "Mult"),
        (_int_of_begin, "int()"),
        (_float_of_begin, "float()"),
        (_bool_of_begin, "bool()"),
        (_grid_index_plus_one, "Add"),
        (_not_begin_plus_one, "Add"),
        (_id_plus_one, "Add"),
        (_count_plus_one, "Add"),
        (_begin_and_size_plus_one, "Add"),
        (_begin_and_argument_plus_one, "Add"),
        (_same_in_every_tile_plus_one, "Add"),
        (_sum_of_bools, "sum()"),
        (_sym_int_of_begin, "sym_int()"),
        (_operator_add, "add()"),
        (_any_of_bools, "any()"),
        (_all_of_bools, "all()"),
        (_operator_truth, "truth()"),
        (_helper_tests_the_bool, "_pick()"),
        (_helper_tests_the_bool_beside_a_tensor, "_choose()"),
        (_begin_in_a_tuple, "In"),
        (_begin_in_numbers, "In"),
        (_helper_compares_the_symbol, "_is_zero()"),
        (_helper_compares_the_tiles_begin, "_starts_at_zero()"),
        (_begin_in_a_pair, "Eq"),
        (_bool_in_a_list, "Eq"),
    ],
)
def test_a_python_conversion_of_a_loop_symbol_bool_is_refused(
    function: Callable[..., torch.Tensor], what: str
) -> None:
    """Binding the kernel names the operation and what to write instead, and
    torch's conversions are torch's own again after the refused call."""
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable(), pytest.raises(exc.TypeInferenceError) as refusal:
        cpu_bind(kernel, _args())
    message = str(refusal.value)
    assert message.startswith(
        f"{what} not supported on a bool that compares a loop symbol"
    )
    assert "in device code" in message
    assert "with an `if` on the comparison" in message
    assert _conversions() == _TORCHS_CONVERSIONS


# Each conversion that takes the number's value (``int()``, ``float()``,
# ``bool()``, a function that takes one of them), of an integer and of a
# float, and each kind of loop symbol (a tile's begin, end, id and count, a
# grid index).
@pytest.mark.parametrize(
    ("function", "what"),
    [
        (_int_of_the_symbol, "int()"),
        (_int_of_an_expression, "int()"),
        (_int_of_a_floor_quotient, "int()"),
        (_int_of_the_count, "int()"),
        (_int_of_a_grid_index, "int()"),
        (_helper_converts_the_symbol, "_to_int()"),
        (_helper_converts_the_tiles_begin, "_begin_of()"),
        (_int_of_a_float, "int()"),
        (_float_of_a_quotient, "float()"),
        (_bool_of_a_float, "bool()"),
        (_root_of_a_float, "sqrt()"),
        (_int_of_a_grid_indexes_float, "int()"),
    ],
)
def test_a_python_number_of_a_loop_symbol_is_refused(
    function: Callable[..., torch.Tensor], what: str
) -> None:
    """``int()`` of a loop symbol, and ``int()``, ``float()`` and ``bool()``
    of a number computed from one, ran on the symbol's placeholder: the
    kernel added 8192 in every tile, where the tile begins at 0 too
    (12288 for ``int(tile.begin * 1.5)``), and ``int()`` of a grid index
    made the index itself 8192, in the load and in the store."""
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable(), pytest.raises(exc.TypeInferenceError) as refusal:
        cpu_bind(kernel, _args())
    message = str(refusal.value)
    assert message.startswith(
        f"{what} not supported on a number computed from a loop symbol"
    )
    assert "in device code" in message
    assert "Compute with the symbolic number itself" in message
    assert _conversions() == _TORCHS_CONVERSIONS


def _conversions() -> tuple[object, ...]:
    return (
        torch.SymBool.__int__,
        torch.SymBool.__bool__,
        torch.SymInt.__int__,
        torch.SymFloat.__float__,
        torch.SymFloat.__bool__,
    )


_TORCHS_CONVERSIONS = _conversions()


def _scale(value: torch.Tensor, flag: bool) -> torch.Tensor:
    return 1 * value * flag


def _twice_plus_one(begin: int) -> int:
    return begin * 2 + 1


def _traced_uses(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first = tile.begin == 0
        out[0, tile] = x[tile] + first
        out[1, tile] = x[tile] + (not first)
        out[2, tile] = x[tile] * first
        if first:
            out[3, tile] = x[tile] + 1
        else:
            out[3, tile] = x[tile] - 1
        # Calls that take the bool beside a tensor, or keep it symbolic.
        out[4, tile] = torch.add(x[tile], first)
        out[5, tile] = x[tile] + torch.full_like(x[tile], first)
        out[6, tile] = x[tile].masked_fill(x[tile] > 5, first)
        out[7, tile] = _scale(x[tile], first)
        out[8, tile] = x[tile] + torch.sym_ite(first, 2, 1)
        # A membership test that converts no bool: the keys are compared.
        out[9, tile] = x[tile] + ("first" in {"first": first})
        # A helper that is given the symbol and compares nothing.
        out[10, tile] = x[tile] + _twice_plus_one(tile.begin)
    return out


def test_the_traced_uses_of_a_loop_symbol_bool_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The comparison as a value, its ``not``, its use beside a tensor, an
    ``if`` on it and the calls that trace it follow each tile, and torch's two
    conversions are torch's own again after the calls that returned."""
    code = _triton_code(_traced_uses)
    assert _conversions() == _TORCHS_CONVERSIONS
    assert "eq = offset_0 == 0" in code
    out, x, n = _args()
    interpret_triton_selection(
        code, (out, x, n), tmp_path / "traced_uses.py", monkeypatch
    )
    first = (torch.arange(16) // 4 == 0).to(torch.float32)
    expected = torch.stack(
        [
            x + first,
            x + (1 - first),
            x * first,
            torch.where(first > 0, x + 1, x - 1),
            x + first,
            x + first,
            torch.where(x > 5, first, x),
            x * first,
            x + (first + 1),
            x + 1,
            x + (torch.arange(16) // 4 * 4 * 2 + 1),
        ]
    )
    torch.testing.assert_close(out, expected)


def _combine_with_a_mask(mask: torch.Tensor, flag: bool) -> tuple[torch.Tensor, ...]:
    # Elementwise operations that take the bool as a scalar operand beside a
    # bool tensor.  For `&`, `|`, `^` and `==` PyTorch's reference converts
    # the scalar with `bool()` to compute their metadata, which the window
    # refused; `!=` and `torch.where` (a `scalar_tensor` and `where.self`)
    # took other paths and traced before.  The operations themselves are
    # traced.
    return (
        mask & flag,
        mask | flag,
        mask ^ flag,
        mask == flag,
        mask != flag,
        torch.where(mask, flag, False),
    )


def _bool_beside_a_mask_in_a_helper(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        both, either, one, same, differ, picked = _combine_with_a_mask(
            x[tile] < 2, tile.begin == 0
        )
        out[0, tile] = x[tile] + both
        out[1, tile] = x[tile] + either
        out[2, tile] = x[tile] + one
        out[3, tile] = x[tile] + same
        out[4, tile] = x[tile] + differ
        out[5, tile] = x[tile] + picked
    return out


def test_a_helper_combines_a_loop_symbol_bool_with_a_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function that the kernel calls may combine the bool with a bool
    tensor by an elementwise operation (``mask & (row < rows)``): the bool
    stays symbolic and follows each tile, as it does in the kernel's own
    code, and is not refused as a conversion."""
    code = _triton_code(_bool_beside_a_mask_in_a_helper)
    assert _conversions() == _TORCHS_CONVERSIONS
    out, x, n = _args()
    interpret_triton_selection(
        code, (out, x, n), tmp_path / "bool_beside_a_mask.py", monkeypatch
    )
    first = torch.arange(16) // 4 == 0
    small = x < 2
    expected = torch.full((11, 16), -7.0)
    for row, value in enumerate(
        (
            small & first,
            small | first,
            small ^ first,
            small == first,
            small != first,
            small & first,
        )
    ):
        expected[row] = x + value
    torch.testing.assert_close(out, expected)


def test_a_nested_window_restores_the_one_around_it() -> None:
    """torch's conversions are replaced for the window only: a nested window
    whose body raises restores the outer one, and the outer one torch's
    own.  (The tests above check the calls of a kernel.)"""
    torchs = _conversions()
    assert torchs == _TORCHS_CONVERSIONS
    refused = type_info._loop_symbol_bool_conversions_refused
    with refused("outer()"):
        outer = _conversions()
        assert not set(outer) & set(torchs)
        with pytest.raises(ZeroDivisionError), refused("inner()"):
            assert not set(_conversions()) & set(outer)
            raise ZeroDivisionError
        assert _conversions() == outer
    assert _conversions() == torchs


def _symbolic_numbers(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # What keeps a loop symbol symbolic.
        out[0, tile] = x[tile] + round(tile.begin)
        out[1, tile] = x[tile] + torch.sym_int(tile.begin)
        out[2, tile] = x[tile] + max(tile.begin, 3)
        # A ``==`` of two sequences that no comparison of the symbol decides:
        # another pair of items is unequal, or each item is one object.
        out[3, tile] = x[tile] + ((tile.begin, 2) == (0, 1))
        out[4, tile] = x[tile] + ((tile.begin, 1) == (tile.begin, 1))
        # Numbers of no loop symbol.
        out[5, tile] = x[tile] + int(n) + int(x.size(0)) + int(3.7)
        # A float of a loop symbol that stays symbolic.
        out[6, tile] = x[tile] + tile.begin * 1.5
        out[7, tile] = x[tile] + math.trunc(tile.begin / 8)
    return out


def _truncated_begin(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + math.trunc(tile.begin)
    return out


def test_numbers_that_stay_symbolic_or_name_no_loop_symbol_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal is of Python's ``int()``, ``float()`` and ``bool()`` of a
    loop symbol's number only: what keeps the number symbolic follows each
    tile, an integer or a float, a comparison of sequences that the symbol
    does not decide is Python's, and ``int()`` of an argument, of a size
    and of a Python number are what they were.

    ``math.trunc`` of the symbol itself has a kernel of its own: the
    truncation of an integer is the integer where the installed PyTorch
    gives it back, and a libdevice call where it keeps the truncation, which
    only Triton's compiler runs.  Its code is read on every build; its
    values are compared where Triton's CPU interpreter runs that code."""
    code = _triton_code(_symbolic_numbers)
    assert _conversions() == _TORCHS_CONVERSIONS
    out, x, n = _args()
    interpret_triton_selection(
        code, (out, x, n), tmp_path / "symbolic_numbers.py", monkeypatch
    )
    begin = (torch.arange(16) // 4 * 4).to(torch.float32)
    expected = torch.stack(
        [
            x + begin,
            x + begin,
            x + begin.clamp(min=3),
            x,
            x + 1,
            x + n + 16 + 3,
            x + begin * 1.5,
            x + torch.trunc(begin / 8),
        ]
    )
    torch.testing.assert_close(out[:8], expected)

    truncated = _triton_code(_truncated_begin)
    rounding = _inductors_rounding(TruncToInt, "offset_0", integer=True)
    assert rounding in truncated
    assert "8192" not in truncated
    # Taken here and not at the module's top: the module is collected where
    # no Triton is installed (the TPU and pallas-interpret jobs).
    from triton.runtime.errors import InterpreterError

    out, x, n = _args()
    try:
        interpret_triton_selection(
            truncated, (out, x, n), tmp_path / "truncated_begin.py", monkeypatch
        )
    except InterpreterError as error:
        # Only the libdevice call's own failure is a build that cannot run
        # the code; any other error of the interpreter is the test's.
        if "libdevice." not in rounding or not _stops_at(error, rounding):
            raise
        pytest.skip(
            "Triton's CPU interpreter runs no libdevice call, which the "
            "installed Inductor prints for the truncation of an integer"
        )
    torch.testing.assert_close(out[0], x + begin)


def _floor_of_a_float(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + math.floor(tile.begin * 1.5)
    return out


def test_the_floor_of_a_loop_symbols_float_is_rounded_in_each_tile() -> None:
    """``math.floor`` of a float of a loop symbol, the spelling beside the
    refused ``int()``, stays symbolic: the kernel rounds the float of its
    own tile's offset, and the placeholder's floor is nowhere in its code.
    (The rounding is a library call, and Triton's CPU interpreter runs none
    by itself: the test reads the code, for the call that the installed
    Inductor prints.)"""
    code = _triton_code(_floor_of_a_float)
    operand = "1.5 * (offset_0 + 0.0)"
    floor = _inductors_rounding(FloorToInt, operand)
    call = floor.split(operand)[0]
    rounded = [line for line in code.splitlines() if call in line]
    assert len(rounded) == 1
    assert floor in rounded[0]
    assert "8192" not in code
    assert str(math.floor(8192 * 1.5)) not in code


def _begin_ahead_of_the_deciding_pair(
    out: torch.Tensor, x: torch.Tensor, n: int
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        # 8192 is the placeholder of a loop symbol where the kernel is traced.
        flag = (tile.begin, 2) == (8192, 1)
        out[0, tile] = x[tile] + flag + tile.begin
        other = [tile.begin, tile.end, 2] == [8192, 8192, 1]
        out[1, tile] = x[tile] + other + tile.end
    return out


def test_a_sequence_comparison_that_a_plain_pair_decides_asks_no_other_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sequences with a pair of plain values that differ are unequal
    whatever a symbol is.  Python asks ``==`` of the pairs ahead of that one
    all the same and takes ``bool()`` of each answer: of ``tile.begin ==
    8192`` at the loop symbol's placeholder, where it is true, after which
    the kernel took the symbol for 8192 in every tile (``+ tile.begin``
    added 8192).  The comparison's answer is returned without asking."""
    code = _triton_code(_begin_ahead_of_the_deciding_pair)
    statements = [
        line for line in code.splitlines() if not line.lstrip().startswith("#")
    ]
    assert not any("8192" in line for line in statements)
    assert _conversions() == _TORCHS_CONVERSIONS
    out, x, n = _args()
    interpret_triton_selection(
        code, (out, x, n), tmp_path / "deciding_pair.py", monkeypatch
    )
    begin = (torch.arange(16) // 4 * 4).to(torch.float32)
    torch.testing.assert_close(out[:2], torch.stack([x + begin, x + begin + 4]))


_FOREIGN_BOOLS: list[torch.SymBool] = []


def _counts_foreign_bools(value: torch.Tensor, flag: bool) -> torch.Tensor:
    # ``flag`` is not converted: it puts this call inside the refusal's window.
    return value + sum(int(foreign) for foreign in _FOREIGN_BOOLS) + all(_FOREIGN_BOOLS)


def _converts_foreign_bools(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = _counts_foreign_bools(x[tile], tile.begin == 0)
    return out


def test_a_bool_of_another_trace_converts_as_torch_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside the window, a bool of another shape environment goes to torch's
    own conversion, also when its symbol has the name of a loop symbol of the
    kernel being compiled."""
    foreign_env = ShapeEnv()
    foreign = []
    for _ in range(8):
        size = foreign_env.create_unbacked_symint()
        torch._check(size >= 0)
        foreign.append(size >= 0)
    monkeypatch.setattr(sys.modules[__name__], "_FOREIGN_BOOLS", foreign)
    kernel = helion.kernel(
        _converts_foreign_bools, backend="triton", autotune_effort="none"
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _args())
        code = bound.to_code(helion.Config(block_sizes=[4]))
    loop_symbols = {
        str(symbol)
        for symbol, info in bound.host_function.expr_to_origin.items()
        if isinstance(info.origin, GridOrigin)
    }
    foreign_symbols = {
        str(symbol) for value in foreign for symbol in value._sympy_().free_symbols
    }
    assert loop_symbols & foreign_symbols
    out, x, n = _args()
    interpret_triton_selection(
        code, (out, x, n), tmp_path / "foreign_bools.py", monkeypatch
    )
    torch.testing.assert_close(out[0], x + 9)


def _argument_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((n > 5) + 1)
    return out


def _size_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((x.size(0) > 8) + 1)
    return out


def _block_size_plus_one(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ((tile.block_size > 2) + 1)
    return out


def _argument_in_a_helper(out: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + _pick(n > 5) + any((n > 5, n > 7))
    return out


@pytest.mark.parametrize(
    "function",
    [_argument_plus_one, _size_plus_one, _block_size_plus_one, _argument_in_a_helper],
)
def test_a_bool_of_no_loop_symbol_is_not_refused(
    function: Callable[..., torch.Tensor],
) -> None:
    """The refusal names loop symbols only: a conversion of a comparison of
    an argument, of a size or of a block size binds as before."""
    assert "tl.store(" in _triton_code(function)
