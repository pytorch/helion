"""How Triton types a symbolic integer among an integer operation's operands.

To the user's program a loop's index and an int argument are Python ints.  In
Triton's code the index has the kernel's index type, and an int argument the
type that Triton reads from its value at the launch.  KNOWN_GAPS.md lists what
follows from that where the two readings differ; these tests hold what the
code does today, so that a change of it shows.  Each runs the generated source
in Triton's CPU interpreter, where the root grid's index and an int argument
have their types as on a device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("executes generated source through Triton's CPU interpreter"),
]

_X = [5, -3, 7]
_Y = [4, 100, 9]
_BIG = 2**63 + 5


def _signs_at_the_root(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Two operations that read the sign of an element beside the root
    grid's index: at ``x`` of -3 a maximum taken unsigned keeps the product,
    and an unsigned comparison is false."""
    for j in hl.grid(x.size(0)):
        out[0, j] = torch.maximum(x[j] * j, y[j])
        out[1, j] = (x[j] < j).to(out.dtype)
    return out


def _division_at_the_root(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A floor division of an element by the root grid's index plus one."""
    for j in hl.grid(x.size(0)):
        out[j] = x[j] // (j + 1)
    return out


def _eager_signs(x: torch.Tensor, y: torch.Tensor) -> list[list[int]]:
    """Eager's rows of the two operations, each element with its own Python
    int."""
    out = torch.zeros(2, x.numel(), dtype=torch.int64)
    for j in range(x.numel()):
        out[0, j] = torch.maximum(x[j] * j, y[j])
        out[1, j] = (x[j] < j).to(out.dtype)
    return out.tolist()


def _values_from_the_root_index(out: torch.Tensor, m: int) -> torch.Tensor:
    """Symbolic integers that the kernel computes from the root grid's
    index; the first goes below zero."""
    for j in hl.grid(out.size(1)):
        out[0, j] = m - 2 * j
        out[1, j] = m // (j + 1)
    return out


def _triton_code(fn: object, args: tuple[object, ...], index_dtype: torch.dtype) -> str:
    kernel = helion.kernel(
        fn,
        backend="triton",
        autotune_effort="none",
        static_shapes=True,
        index_dtype=index_dtype,
    )
    with mock_cuda_unavailable():
        bound = kernel.bind(args)
        return bound.to_code(bound.config_spec.default_config())


def _signs(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[list[int]], list[list[int]]]:
    """The kernel's rows of the two operations and eager's."""
    x, y = torch.tensor(_X), torch.tensor(_Y)
    out = torch.zeros(2, 3, dtype=torch.int64)
    code = _triton_code(_signs_at_the_root, (x, y, out), index_dtype)
    interpret_triton_selection(code, (x, y, out), tmp_path / "root.py", monkeypatch)
    return out.tolist(), _eager_signs(x, y)


def _division(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    """The kernel's quotients of ``_X`` by the root grid's index plus one."""
    x = torch.tensor(_X)
    out = torch.zeros(3, dtype=torch.int64)
    code = _triton_code(_division_at_the_root, (x, out), index_dtype)
    interpret_triton_selection(code, (x, out), tmp_path / "division.py", monkeypatch)
    return out.tolist()


# UInt8, UInt16 and UInt32 promote beside an Int64 element to Int64: eager's
# values.
@pytest.mark.parametrize("index_dtype", [torch.uint8, torch.uint16, torch.uint32])
def test_signs_beside_a_root_index_of_32_bits_or_fewer_are_eagers(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got, eager = _signs(index_dtype, tmp_path, monkeypatch)
    assert got == eager


# KNOWN_GAPS.md, integer-operation-with-an-unsigned-index-is-typed-unsigned:
# the pin of what the code does.  An Int64 and a UInt64 promote to UInt64, so
# the element of -3 is read as 2**64 - 3 by the maximum and the comparison.
# The floor division is not pinned under UInt64: what it does there depends
# on the build of PyTorch that lowers it (the entry has both).
def test_signs_beside_a_uint64_root_index_are_read_unsigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got, eager = _signs(torch.uint64, tmp_path, monkeypatch)
    assert got == [[4, -3, 14], [0, 0, 0]]
    assert eager == [[4, 100, 14], [0, 1, 0]]


@pytest.mark.parametrize("index_dtype", [torch.uint8, torch.uint16])
def test_a_floor_division_by_a_uint8_or_uint16_root_index_is_eagers(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quotients = _division(index_dtype, tmp_path, monkeypatch)
    assert quotients == [5, -2, 2]
    assert quotients == [int(torch.tensor(v) // (j + 1)) for j, v in enumerate(_X)]


# The same entry: Triton refuses `//` of an Int64 and a UInt32.
def test_a_floor_division_by_a_uint32_root_index_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triton.runtime.errors import InterpreterError

    with pytest.raises(InterpreterError, match="different signedness"):
        _division(torch.uint32, tmp_path, monkeypatch)


# UInt8 and UInt16: the root grid's index is computed with in a signed type
# that holds it, and the integers are Python's.
@pytest.mark.parametrize("index_dtype", [torch.uint8, torch.uint16])
def test_integers_computed_from_a_uint8_or_uint16_root_index_are_pythons(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = torch.zeros(2, 3, dtype=torch.int64)
    code = _triton_code(_values_from_the_root_index, (out, 3), index_dtype)
    interpret_triton_selection(code, (out, 3), tmp_path / "values.py", monkeypatch)
    assert out.tolist() == [
        [3 - 2 * j for j in range(3)],
        [3 // (j + 1) for j in range(3)],
    ]


# KNOWN_GAPS.md, computed-integer-below-zero-beside-an-unsigned-index: the pin
# of what the code does.  The computed integer has the index's type, and
# Triton refuses the number below zero beside it.
@pytest.mark.parametrize("index_dtype", [torch.uint32, torch.uint64])
def test_a_computed_integer_below_zero_is_refused_under_uint32_and_uint64(
    index_dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from triton.runtime.errors import InterpreterError

    out = torch.zeros(2, 3, dtype=torch.int64)
    code = _triton_code(_values_from_the_root_index, (out, 3), index_dtype)
    with pytest.raises(InterpreterError, match="negative scalar"):
        interpret_triton_selection(code, (out, 3), tmp_path / "wide.py", monkeypatch)


def _beside_an_index_no_int64_holds(
    xf: torch.Tensor,
    xi: torch.Tensor,
    xn: torch.Tensor,
    fout: torch.Tensor,
    iout: torch.Tensor,
) -> torch.Tensor:
    """One program at an index of 2**63 + 5; every access is at a constant
    element."""
    for i in hl.grid(2**63 + 5, 2**63 + 6):
        fout[0] = xf[0] * i
        fout[1] = xf[0] * (i + 1)
        iout[0] = (xi[0] < i).to(iout.dtype)
        iout[1] = (xn[0] < i).to(iout.dtype)
        iout[2] = (xn[1] < i).to(iout.dtype)
    return fout


# An index from 2**63 is what a UInt64 index type is for, and every reader
# takes it as the unsigned value.  A float product is eager's.  Eager wraps
# the Python int into the tensor's dtype before it compares: into an Int64,
# where it is below zero, and into an Int32, where it is 5.  The comparisons
# are the pin of the same entry of KNOWN_GAPS.md as the UInt64 rows above.
def test_an_index_from_2_to_the_63_is_read_unsigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xf, xi = torch.tensor([1.5]), torch.tensor([3])
    xn = torch.tensor([3, 7], dtype=torch.int32)
    fout, iout = torch.zeros(2), torch.zeros(3, dtype=torch.int64)
    args = (xf, xi, xn, fout, iout)
    code = _triton_code(_beside_an_index_no_int64_holds, args, torch.uint64)
    interpret_triton_selection(code, args, tmp_path / "big.py", monkeypatch)
    assert fout.tolist() == [float(xf[0] * _BIG), float(xf[0] * (_BIG + 1))]
    assert iout.tolist() == [1, 1, 1]
    assert [int(xi[0] < _BIG), int(xn[0] < _BIG), int(xn[1] < _BIG)] == [0, 1, 0]


def _with_int_arguments(
    xf: torch.Tensor,
    xi: torch.Tensor,
    fout: torch.Tensor,
    iout: torch.Tensor,
    n: int,
    m: int,
) -> torch.Tensor:
    for _ in hl.grid(1):
        fout[0] = xf[0] + (n + n)
        iout[0] = xi[0] + (n + n)
        iout[1] = (xi[0] < m).to(iout.dtype)
    return fout


# KNOWN_GAPS.md, int-argument-typed-by-its-value-on-triton: the pin of what
# the code does, under the default index type.  An argument of 2**30 is an
# Int32 to Triton and its sum wraps; one of 2**63 + 5 is a UInt64 and the
# comparison beside an Int64 element is unsigned.
def test_an_int_argument_is_computed_with_in_the_type_of_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xf, xi = torch.tensor([0.5]), torch.tensor([3])
    fout, iout = torch.zeros(1), torch.zeros(2, dtype=torch.int64)
    n = 2**30
    args = (xf, xi, fout, iout, n, _BIG)
    code = _triton_code(_with_int_arguments, args, torch.int32)
    interpret_triton_selection(code, args, tmp_path / "arguments.py", monkeypatch)
    assert fout.tolist() == [float(xf[0] + (n + n - 2**32))]
    assert iout.tolist() == [3 + n + n - 2**32, 1]
    assert float(xf[0] + (n + n)) == 2147483648.0
    assert [int(xi[0] + (n + n)), int(xi[0] < _BIG)] == [2147483651, 0]


def _products_stored_wide(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for j in hl.grid(x.size(0)):
        out[j] = x[j] * j
    return out


# KNOWN_GAPS.md, integer-element-with-a-symbolic-int-computed-in-int64: the
# pin of what the code does, under the default index type.  Eager wraps in
# the tensor's dtype: an Int8 element of 100 times 2 is -56.
def test_an_int8_element_times_an_index_is_computed_in_int64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.tensor([5, -3, 100], dtype=torch.int8)
    out = torch.zeros(3, dtype=torch.int64)
    code = _triton_code(_products_stored_wide, (x, out), torch.int32)
    interpret_triton_selection(code, (x, out), tmp_path / "wide.py", monkeypatch)
    assert out.tolist() == [0, -3, 200]
    assert [int(x[j] * j) for j in range(3)] == [0, -3, -56]


def _shifted_index_product(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    for tile in hl.tile(begin, end):
        out[tile] = x[tile] * tile.index
    return out


# KNOWN_GAPS.md, tile-index-traced-narrower-than-widened-root: the pin of
# what the code does, under the default index type.  A tile over a
# range that does not begin at zero has Int64 coordinates, and the product
# of an Int32 tile with its index is computed in them: an Int32 product, and
# reference mode, have -4.
def test_a_shifted_tiles_index_times_a_tile_is_computed_in_int64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.tensor([1, 1, 5, -3, 2**31 - 1, 1], dtype=torch.int32)
    out = torch.zeros(6, dtype=torch.int64)
    args = (x, out, 2, 5)
    code = _triton_code(_shifted_index_product, args, torch.int32)
    interpret_triton_selection(code, args, tmp_path / "shifted.py", monkeypatch)
    assert out.tolist() == [0, 0, 10, -9, 8589934588, 0]
    assert int((x * torch.arange(6, dtype=torch.int32))[4]) == -4


def _doubled_index_and_lane(
    doubled: torch.Tensor, lane: torch.Tensor, start: int, stop: int
) -> torch.Tensor:
    for tile in hl.tile(start, stop, block_size=4):
        doubled[tile.index & 7] = tile.index * 2
        lane[tile.index & 7] = tile.index - tile.begin
    return doubled


# The same entry: the pin of its narrowed rows.  The six coordinates from
# 2**40 - 3 are held in Int64; the product with a number is converted to the
# index type and keeps its low 32 bits, and `tile.begin` is converted before
# the difference, which is the coordinate plus 3 in the first tile and minus
# 1 in the second where Python has the offset in the tile.
def test_a_wide_tiles_index_times_a_number_keeps_its_low_32_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doubled = torch.full((8,), 99, dtype=torch.int64)
    lane = torch.full((8,), 99, dtype=torch.int64)
    args = (doubled, lane, 2**40 - 3, 2**40 + 3)
    code = _triton_code(_doubled_index_and_lane, args, torch.int32)
    interpret_triton_selection(code, args, tmp_path / "wide.py", monkeypatch)
    assert doubled.tolist() == [0, 2, 4, 99, 99, -6, -4, -2]
    wide = 2**40
    assert lane.tolist() == [wide + 3, wide, wide + 1, 99, 99, wide, wide + 1, wide + 2]
