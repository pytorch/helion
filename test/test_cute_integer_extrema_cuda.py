"""GPU tests: the maxima and minima of negated integers that a CuTe reduction
accumulates one element after another equal eager's.  ptxas (CUDA 13.3)
loses one operand's negation when it fuses a chain of int32 or int16 extrema,
so their rows returned the extremum of a mix of negated and plain values; the
reduction now compares int32 and int16 through unsigned keys.  Int8 keeps its
signed chain, which is right as ptxas compiles it today: its cases are here
so that a toolchain that breaks it fails a test.  The extrema of one
expression are a chain as well: the maximum and the minimum of a register
region lost a negation the same way.

Two tests are about bool tensors instead: the elementwise maximum of two
bools is their or and the minimum their and, and a register region reads its
bool inputs as Booleans.

The tests from the clamp of uint64 elements by a number on are about unsigned
elements: a clamp by a number compares as eager does, also when its operand
is another operation's value or its bound a number of the loop; an atomic
reads a host vector as unsigned; and they order, divide, shift, convert and
sort as unsigned numbers, behind a stack tensor and where the leader of an
atomic hands its value on as well, with values in both halves of the dtype's
range (``test/test_cute_unsigned_values.py`` has the generated code).  Eager
has no CUDA kernel for most uint64 and uint32 operations, so their references
are numpy's."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.integer_extremum_kernels import LOOPED
from helion._testing.integer_extremum_kernels import ONE_THREAD
from helion._testing.integer_extremum_kernels import ONE_WARP
from helion._testing.integer_extremum_kernels import SEQUENCE
from helion._testing.integer_extremum_kernels import SEQUENCE_FOUR_WARPS
from helion._testing.integer_extremum_kernels import TWO_WARPS
from helion._testing.integer_extremum_kernels import adversarial_rows
from helion._testing.integer_extremum_kernels import bool_extrema
from helion._testing.integer_extremum_kernels import clamps_by_numbers_and_tensors
from helion._testing.integer_extremum_kernels import clamps_of_computed_values
from helion._testing.integer_extremum_kernels import register_bool_extrema
from helion._testing.integer_extremum_kernels import register_maxima_of_negated
from helion._testing.integer_extremum_kernels import register_minima_of_negated
from helion._testing.integer_extremum_kernels import row_argmin_of_negated
from helion._testing.integer_extremum_kernels import row_maxima_of_negated
from helion._testing.integer_extremum_kernels import row_minima_of_negated
from helion._testing.integer_extremum_kernels import rows_minus_maxima_of_negated
from helion._testing.integer_extremum_kernels import whole_row_maxima_of_negated
from helion._testing.integer_extremum_kernels import whole_row_minima_of_negated
from helion._testing.unsigned_value_kernels import CROSS_WARP
from helion._testing.unsigned_value_kernels import ROW_FRAGMENTS
from helion._testing.unsigned_value_kernels import SERIAL_RESCAN
from helion._testing.unsigned_value_kernels import arange_maxima_into
from helion._testing.unsigned_value_kernels import column_maxima_as_int16
from helion._testing.unsigned_value_kernels import column_maxima_through_uint32
from helion._testing.unsigned_value_kernels import converted_and_filled_rows
from helion._testing.unsigned_value_kernels import converted_and_stored
from helion._testing.unsigned_value_kernels import converted_column_sums
from helion._testing.unsigned_value_kernels import converted_rows
from helion._testing.unsigned_value_kernels import converted_split_halves
from helion._testing.unsigned_value_kernels import filled_with_an_element
from helion._testing.unsigned_value_kernels import gathered_after_a_scalar_index
from helion._testing.unsigned_value_kernels import gathered_rows_as_int64
from helion._testing.unsigned_value_kernels import largest_pair_sums_into
from helion._testing.unsigned_value_kernels import masked_adds_into
from helion._testing.unsigned_value_kernels import packed_zero_bytes
from helion._testing.unsigned_value_kernels import row_sums_into
from helion._testing.unsigned_value_kernels import tile_maxima_into
from helion._testing.unsigned_value_kernels import unsigned_arange_maxima
from helion._testing.unsigned_value_kernels import unsigned_column_maxima
from helion._testing.unsigned_value_kernels import unsigned_elementwise
from helion._testing.unsigned_value_kernels import unsigned_from_floats
from helion._testing.unsigned_value_kernels import unsigned_leader_compare
from helion._testing.unsigned_value_kernels import unsigned_row_extrema
from helion._testing.unsigned_value_kernels import unsigned_row_gather
from helion._testing.unsigned_value_kernels import unsigned_row_lookup
from helion._testing.unsigned_value_kernels import unsigned_row_sort
from helion._testing.unsigned_value_kernels import unsigned_row_topk
from helion._testing.unsigned_value_kernels import unsigned_rows_input
from helion._testing.unsigned_value_kernels import unsigned_stack_copy
from helion._testing.unsigned_value_kernels import unsigned_stack_halves
from helion._testing.unsigned_value_kernels import unsigned_values

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import Kernel

_LAYOUTS = {
    "one_warp": ONE_WARP,
    "two_warps": TWO_WARPS,
    "one_thread": ONE_THREAD,
    "looped": LOOPED,
    "sequence": SEQUENCE,
    "sequence_four_warps": SEQUENCE_FOUR_WARPS,
}


@functools.cache
def _with_layout(kernel: Kernel[Any], layout: str) -> Kernel[Any]:
    """``kernel`` pinned to a layout; compiled once per process and shape."""
    return helion.kernel(
        kernel.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(dict(_LAYOUTS[layout])),
    )


# Ten cases, two axes.  The dtype decides the form: int32 and int16 each
# compare through keys of their own width (their rows were wrong), int8
# keeps its signed chain (right today, and watched here), uint8 and int64
# the plain extremum.  The maximum and the minimum are separate reductions.
# Each case runs four columns per thread on one warp and on two (which
# combine through shared memory), sixteen columns on one thread, and 250
# columns, whose last tile is masked.
@pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.int16, torch.int8, torch.uint8, torch.int64],
    ids=str,
)
def test_lane_accumulated_extrema_of_negated_integers_equal_eager(
    dtype: torch.dtype, op: str
) -> None:
    x = adversarial_rows(dtype, DEVICE)
    info = torch.iinfo(dtype)
    if op == "max":
        kernel, start, reduce = row_maxima_of_negated, info.min, torch.amax
    else:
        kernel, start, reduce = row_minima_of_negated, info.max, torch.amin
    expected = reduce(-x, dim=-1)
    for layout in ("one_warp", "two_warps", "one_thread"):
        assert torch.equal(_with_layout(kernel, layout)(x, start), expected), layout
    masked = x[:, :250].contiguous()
    assert torch.equal(
        _with_layout(kernel, "one_warp")(masked, start), reduce(-masked, dim=-1)
    )


@pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int16, torch.int8], ids=str)
def test_loop_accumulated_extrema_of_negated_integers_equal_eager(
    dtype: torch.dtype, op: str
) -> None:
    """A reduction loop's accumulate: int32 compared through keys already,
    int16 rows were wrong, int8 keeps its signed chain."""
    x = adversarial_rows(dtype, DEVICE)
    if op == "max":
        kernel, reduce = whole_row_maxima_of_negated, torch.amax
    else:
        kernel, reduce = whole_row_minima_of_negated, torch.amin
    assert torch.equal(_with_layout(kernel, "looped")(x), reduce(-x, dim=-1))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int16, torch.int8], ids=str)
def test_sequence_accumulated_maxima_of_negated_integers_equal_eager(
    dtype: torch.dtype,
) -> None:
    """The ordered lowering of a tile's reductions accumulates eight columns
    per thread: int32 and int16 rows were wrong there too, int8 keeps its
    signed chain."""
    x = adversarial_rows(dtype, DEVICE)
    top = torch.amax(-x, dim=-1).to(torch.float32)
    expected = x.to(torch.float32) - top[:, None]
    out = _with_layout(rows_minus_maxima_of_negated, "sequence")(x)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int16, torch.int8], ids=str)
def test_an_argmin_of_negated_integers_equals_eager(dtype: torch.dtype) -> None:
    """An argmin's lanes accumulate the minimum of its values first: with an
    int32 or int16 minimum that lost a negation, no element or the wrong one
    held it."""
    x = adversarial_rows(dtype, DEVICE)
    highest = torch.iinfo(dtype).max
    expected = torch.argmin(-x, dim=-1)
    for layout in ("one_warp", "one_thread"):
        out = _with_layout(row_argmin_of_negated, layout)(x, highest)
        assert torch.equal(out, expected), layout


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint32, torch.int32], ids=str)
def test_sequence_maxima_combine_across_four_warps(dtype: torch.dtype) -> None:
    """The ordered lowering on four warps combines the warps' partials from
    shared memory: an unsigned maximum did not compile there (its partials
    read back signed), and an int32 one accumulates through keys first.
    torch negates no uint32, so every reference is taken in int64 with the
    dtype's wrap-around."""
    x = adversarial_rows(dtype, DEVICE)
    info = torch.iinfo(dtype)
    span = info.max - info.min + 1
    negated = (-x.to(torch.int64) - info.min) % span + info.min
    top = negated.amax(dim=-1).to(torch.float32)
    expected = x.to(torch.float32) - top[:, None]
    out = _with_layout(rows_minus_maxima_of_negated, "sequence_four_warps")(x)
    assert torch.equal(out, expected)


def test_the_extrema_of_two_bools_equal_eager() -> None:
    """``torch.maximum``, ``torch.minimum``, ``torch.fmax``, ``torch.fmin``
    and a clamp by a tensor from below and from above, of bools: the DSL's
    extremum orders one-bit values as signed ones, True below False, so each
    returned the other extremum (where the operands differ)."""
    position = torch.arange(72, device=DEVICE)
    x, y = position % 3 == 0, position % 2 == 0
    expected = torch.stack(
        [
            torch.maximum(x, y),
            torch.minimum(x, y),
            torch.fmax(x, y),
            torch.fmin(x, y),
            torch.clamp(x, min=y),
            torch.clamp(x, max=y),
        ]
    )
    assert torch.equal(bool_extrema(x, y), expected)


def test_the_extrema_of_a_bool_register_region_equal_eager() -> None:
    """Three bool ``[16, 4, 8]`` tensors, the second with its groups swapped
    in pairs: a register region, which did not compile over bool tensors (it
    stored the raw bytes it read into Boolean registers)."""
    position = torch.arange(16 * 4 * 8, device=DEVICE).reshape(16, 4, 8)
    a, b, c = position % 3 == 0, position % 2 == 0, position % 5 == 0
    peer = b[:, torch.arange(4, device=DEVICE) ^ 1, :]
    expected = torch.maximum(torch.minimum(a, peer), c)
    assert torch.equal(register_bool_extrema(a, b, c), expected)


@pytest.mark.parametrize(
    ("kernel", "extremum"),
    [
        (register_maxima_of_negated, torch.maximum),
        (register_minima_of_negated, torch.minimum),
    ],
    ids=["maximum", "minimum"],
)
def test_register_extrema_of_negated_int32_equal_eager(
    kernel: Kernel[Any], extremum: Any
) -> None:
    """The extrema of three negated rows of a register region (16 rows of
    four groups of eight elements; the second operand's groups are swapped
    in pairs) are those of a register program: an int32 maximum or minimum
    lost a negation there too."""
    x = adversarial_rows(torch.int32, DEVICE)
    a, b, c = (
        x[:, 32 * part : 32 * part + 32].reshape(16, 4, 8).contiguous()
        for part in range(3)
    )
    peer = b[:, torch.arange(4, device=DEVICE) ^ 1, :]
    expected = extremum(extremum(-a, -peer), -c)
    assert torch.equal(kernel(a, b, c), expected)


def test_a_clamp_of_uint64_elements_by_a_number_equals_eager() -> None:
    """Eager compares the number of a clamp as the number it is.  The clamp
    by a number that is not below zero, a literal or a run-time one, is the
    unsigned extremum: equal to eager for every element.  A lower bound
    below zero changes no element in eager; the kernel keeps the Int64
    comparison it had while a uint64 element was a signed register, which
    is eager's result for the elements below 2**63 (with the register
    unsigned and the number converted, -5 would be 2**64 - 5 and replace
    every one), and replaces the ones from 2**63 up that are below the
    number's 64 bits (``KNOWN_GAPS.md``,
    ``clamp-bound-not-a-python-integer``).  An upper bound after it makes
    those right again.  A bound that is a tensor is converted by eager too,
    and its clamp equals eager for every element."""
    half = 2**63
    values = [*range(8), 100, 200, 232, 250, 251, 252, half - 1, 5, 1000]
    values += [half, half + 5, 2**64 - 6, 2**64 - 5, 2**64 - 1]
    x = torch.tensor(values, dtype=torch.uint64)
    below = torch.tensor([value < half for value in values])
    everywhere = torch.ones_like(below)
    for low, high in ((-5, 1000), (7, 100), (0, 2**62)):
        bounds = torch.tensor([low, 0, 0, 0], dtype=torch.int64)
        bound = bounds[0]
        expected = torch.stack(
            [
                torch.clamp_min(x, low),
                torch.clamp_max(x, high),
                torch.clamp(x, low, high),
                torch.clamp_min(x, -5),
                torch.clamp(x, -5, 1000),
                torch.clamp_min(x, bound),
                torch.maximum(x, bound),
                torch.clamp_max(x, bound),
            ]
        )
        device_bounds = bounds.to(DEVICE)
        clamped = clamps_by_numbers_and_tensors(x.to(DEVICE), device_bounds, low, high)
        clamped = clamped.cpu()
        # The rows whose only bound is a number below zero.
        compared = [below if low < 0 else everywhere, *[everywhere] * 7]
        compared[3] = below
        for row, elements in enumerate(compared):
            assert torch.equal(clamped[row, elements], expected[row, elements]), (
                row,
                low,
                high,
            )
        # What the kept comparison gets wrong: the elements from 2**63 up
        # that are below 2**64 - 5.
        assert clamped[3, ~below].tolist() == [2**64 - 5] * 4 + [2**64 - 1]


def test_uint64_values_that_other_operations_make_are_clamped_as_eager_does() -> None:
    """A maximum, a select on a compare and a minimum of uint64 elements are
    unsigned now, so what they hand to a clamp by a number can be a value
    from 2**63 up where it was the other operand: the clamp by a number
    that is not below zero, zero included, has to be right for such a value
    (while both comparisons were signed, the two errors cancelled).  A
    number that the loop computes, ``tile.begin - 5``, is an Int32 there:
    converted through Int64 it is a number below zero in the first two
    tiles, whose elements are small and large ones, and the clamp's lower
    bound from the third tile on; a select takes its 64 bits."""
    half = 2**63
    x, y = unsigned_values(torch.uint64)
    first = [0, 5, half + 5, 2**64 - 6, 3, 100, half, 2**64 - 1]
    x = np.concatenate([np.array(first, dtype=np.uint64), x])
    y = np.concatenate([np.array(first[::-1], dtype=np.uint64), y])
    larger, smaller = np.maximum(x, y), np.minimum(x, y)
    low = np.arange(len(x)) // 4 * 4 - 5
    bits = low.astype(np.int64).astype(np.uint64)
    raised = np.where(low <= 0, x, np.maximum(x, bits))
    expected = np.stack(
        [
            np.minimum(larger, np.uint64(5)),
            np.minimum(larger, np.uint64(1000)),
            np.maximum(smaller, np.uint64(3)),
            np.minimum(raised, np.uint64(7)),
            raised,
            x,
            np.where(x > 3, x, bits),
        ]
    )
    device_x = torch.from_numpy(x).to(DEVICE)
    device_y = torch.from_numpy(y).to(DEVICE)
    clamped = clamps_of_computed_values(device_x, device_y, 1000).cpu().numpy()
    exact = [0, 1, 2, 3, 5, 6]
    assert np.array_equal(clamped[exact], expected[exact])
    # ``clamp_min`` by the number below zero alone: the elements below 2**63.
    compared = (low >= 0) | (x < half)
    assert np.array_equal(clamped[4, compared], expected[4, compared])
    assert list(np.flatnonzero(~compared)) == [2, 3, 6, 7]


@pytest.mark.parametrize("dtype", [torch.uint64, torch.uint32], ids=str)
def test_an_atomic_maximum_reads_a_host_vector_as_unsigned(dtype: torch.dtype) -> None:
    """An atomic over an ``hl.arange`` index reads its value, a host vector,
    one element an entry.  Read raw, the element was a signed number, and
    the DSL takes the signed maximum for a signed operand: an element from
    the middle of the range up lost against the zero it is compared with."""
    x, _ = unsigned_values(dtype)
    x = x[:18]
    maxima = unsigned_arange_maxima(torch.from_numpy(x).to(DEVICE))
    expected = np.zeros(2 * len(x), dtype=x.dtype)
    expected[::2] = x
    assert np.array_equal(maxima.cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_a_float_converts_to_uint64_as_the_number_it_is(dtype: torch.dtype) -> None:
    """A float of 2**63 or more is a uint64 value: converted with ``.to``
    or stored into a uint64 tensor it is that value, as eager converts it on
    the device.  (A conversion to uint64 goes through Int64 for the signed
    integers' sake; a float's does not.)"""
    values = [
        0.0,
        0.5,
        3.7,
        1e6,
        2.0**40,
        2.0**62,
        2.0**63,
        2.0**63 * 1.5,
        2.0**63 * 1.75,
    ]
    x = torch.tensor(values, dtype=dtype, device=DEVICE)
    converted = unsigned_from_floats(x)
    expected = x.to(torch.uint64)
    assert expected[-3:].cpu().tolist() == [2**63, 3 * 2**62, 7 * 2**61]
    assert torch.equal(converted, torch.stack([expected, expected]))


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        (torch.int32, torch.uint64),
        (torch.uint32, torch.uint64),
        (torch.float64, torch.uint64),
        (torch.int8, torch.uint32),
        (torch.int16, torch.uint32),
    ],
    ids=lambda dtype: str(dtype).removeprefix("torch."),
)
def test_elements_and_whole_rows_convert_to_an_unsigned_dtype_as_eager_converts_them(
    dtype: torch.dtype, target: torch.dtype
) -> None:
    """Elements that a tile converts and stores, fills with one and takes as
    the operand of an atomic, rows that a grid loop converts, and rows that
    it fills with an element: the pointwise lowering, ``hl.full``, the
    atomics, a register program and a computed fragment each convert with
    code of their own.  A signed integer below zero keeps its sign when the
    unsigned dtype is wider (an int32 of -5 is ``2**64 - 5``, an int8 of -5
    is ``2**32 - 5``), a uint32 of 2**31 or more stays the number it is, and
    a float of 2**63 or more is the uint64 value it is."""
    wrap = 1 << torch.iinfo(target).bits
    if dtype.is_floating_point:
        values = [0.5, 3.7, 2.0**40, 2.0**62, 2.0**63, 2.0**63 * 1.5, 1e6, 7.0]
        first = [0, 3, 2**40, 2**62, 2**63, 3 * 2**62, 10**6, 7]
    elif dtype.is_signed:
        half = 1 << (torch.iinfo(dtype).bits - 1)
        values = [-5, -1, 0, 7, -half, half - 1, -2, 3]
        first = [value % wrap for value in values]
    else:
        values = [5, 1, 0, 2**31 - 1, 2**31, 2**31 + 5, 2**32 - 6, 2**32 - 1]
        first = values
    x = torch.tensor(values * 4, dtype=dtype, device=DEVICE).reshape(2, 4, 4)
    fills = torch.tensor([values[0], values[4]], dtype=dtype, device=DEVICE)
    like = torch.empty(1, dtype=target, device=DEVICE)
    expected = x.to(target)
    assert expected.reshape(-1)[:8].cpu().tolist() == first
    flat = expected.reshape(-1)
    stored = converted_and_stored(x.reshape(-1), like)
    assert torch.equal(stored, torch.stack([flat, flat]))
    assert torch.equal(converted_rows(x, like), expected)
    filled = fills.to(target)[:, None, None].expand(2, 4, 4)
    both = converted_and_filled_rows(x, fills, like)
    assert torch.equal(both, torch.stack([expected, filled]))
    fill = filled_with_an_element(fills, like)
    assert fill.cpu().tolist() == [first[4]] * 16
    maxima = tile_maxima_into(torch.full_like(flat, 3), x.reshape(-1))
    assert np.array_equal(maxima.cpu().numpy(), np.maximum(flat.cpu().numpy(), 3))
    # An add that skips the zeros of a select (the unsigned sum wraps).
    mask = torch.arange(32, device=DEVICE).reshape(4, 8) % 3 != 0
    sums = masked_adds_into(
        torch.full_like(flat, 7).reshape(4, 8), x.reshape(4, 8), mask
    )
    kept = np.where(mask.cpu().numpy(), flat.cpu().numpy().reshape(4, 8), 0)
    assert np.array_equal(sums.cpu().numpy(), kept + kept.dtype.type(7))


@functools.cache
def _serial_column_sums() -> Kernel[Any]:
    """``converted_column_sums`` pinned to the scan's serial fallback."""
    return helion.kernel(
        converted_column_sums.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(dict(SERIAL_RESCAN)),
    )


@pytest.mark.parametrize(
    ("dtype", "target"),
    [
        (torch.int32, torch.uint64),
        (torch.int8, torch.uint64),
        (torch.int8, torch.uint32),
        (torch.int16, torch.uint32),
        (torch.float64, torch.uint64),
    ],
    ids=lambda dtype: str(dtype).removeprefix("torch."),
)
def test_a_scan_a_sum_and_a_split_convert_to_an_unsigned_dtype_as_eager_converts(
    dtype: torch.dtype, target: torch.dtype
) -> None:
    """The serial fallback of a scan (it re-reads the load behind
    ``x.to(dtype)``), the reduction of a register program (it converts the
    summands of ``sum(dtype=...)``) and ``hl.split`` (it re-reads the load
    behind its halves) each convert with code of their own.  A signed
    integer below zero keeps its sign in a wider unsigned dtype: a running
    sum that starts at an int32 of -5 starts at ``2**64 - 5``, where the
    direct conversion gave 4294967291, and an int8 of -5 in a half is
    ``2**32 - 5``, not 251.  A float of 2**63 or more is the uint64 value
    it is."""
    numpy_dtype = np.dtype(f"uint{torch.iinfo(target).bits}")
    if dtype.is_floating_point:
        cycle = [0.5, 3.7, 2.0**40, 2.0**62, 2.0**63, 2.0**63 * 1.5, 1e6, 7.0]
    else:
        low = torch.iinfo(dtype).min
        cycle = [-5, 3, -1, low, 7, low + 1, -100, 0]

    def rows(*shape: int) -> torch.Tensor:
        count = int(np.prod(shape))
        values = [cycle[i % len(cycle)] for i in range(count)]
        return torch.tensor(values, dtype=dtype, device=DEVICE).reshape(shape)

    def converted(x: torch.Tensor) -> np.ndarray:
        return x.to(target).cpu().numpy()

    like = torch.empty(1, dtype=target, device=DEVICE)
    x = rows(8, 16)
    if not dtype.is_floating_point:
        # Eager's conversion of the first element, -5.
        assert int(converted(x)[0, 0]) == (1 << torch.iinfo(target).bits) - 5
    sums = _serial_column_sums()(x, like)
    expected = np.cumsum(converted(x), axis=0, dtype=numpy_dtype)
    assert np.array_equal(sums.cpu().numpy(), expected)
    x = rows(2, 4, 4)
    totals = row_sums_into(x, like)
    expected = converted(x).sum(-1, keepdims=True, dtype=numpy_dtype)
    assert np.array_equal(totals.cpu().numpy(), expected)
    x = rows(16, 8)
    halves = converted_split_halves(x, like)
    assert np.array_equal(halves.cpu().numpy(), converted(x)[:, ::2])


@functools.cache
def _scan_lowering_of(kernel: Kernel[Any], scan: str) -> Kernel[Any]:
    """A kernel of running column maxima in one of the scan's lowerings."""
    if scan == "default":
        return kernel
    return helion.kernel(
        kernel.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(dict(_SCANS[scan])),
    )


@pytest.mark.parametrize("stream", [torch.uint64, torch.uint32], ids=str)
def test_a_scan_converts_an_int16_result_of_its_function_as_eager_converts_it(
    stream: torch.dtype,
) -> None:
    """A scan whose function returns int16 for an unsigned stream: each
    result goes back to the stream's dtype as eager converts it, so a
    running maximum of -5 is ``2**64 - 5`` in a uint64 stream (the direct
    conversion gave 65531), in the two parallel lowerings and in the
    serial fallback."""
    numpy_dtype = np.dtype(f"uint{torch.iinfo(stream).bits}")
    cycle = [-5, 3, -1, -32768, 7, -32767, -100, 0]
    # Two columns across warps: a uint32 scan across warps is refused for a
    # tile at a dim of one element.
    for scan, shape in (
        ("default", (8, 16)),
        ("serial_rescan", (8, 16)),
        ("cross_warp", (128, 2)),
    ):
        count = shape[0] * shape[1]
        signed = np.array([cycle[i % 8] + i // 8 for i in range(count)], dtype=np.int16)
        signed = signed.reshape(shape)
        x = torch.from_numpy(signed).to(DEVICE).to(stream)
        maxima = _scan_lowering_of(column_maxima_as_int16, scan)(x)
        expected = np.maximum.accumulate(signed, axis=0).astype(np.int64)
        assert np.array_equal(maxima.cpu().numpy(), expected.astype(numpy_dtype)), scan


def test_a_scan_converts_inside_its_function_as_eager_converts() -> None:
    """A conversion that a scan's function writes: the running maximum of
    int8 values, converted to uint32 inside the function, is ``2**32 - 5``
    for -5 (the conversion without the operand's dtype gave 251), in the two
    parallel lowerings and in the serial fallback.  The first row is the
    stream's own, which no call of the function has seen."""
    cycle = [-5, 3, -1, -128, 7, -127, -100, 0]
    for scan, shape in (
        ("default", (8, 16)),
        ("serial_rescan", (8, 16)),
        ("cross_warp", (128, 1)),
    ):
        count = shape[0] * shape[1]
        numbers = [max(cycle[i % 8] + i // 8 - 10, -128) for i in range(count)]
        signed = np.array(numbers, dtype=np.int64).reshape(shape)
        x = torch.from_numpy(signed).to(DEVICE)
        maxima = _scan_lowering_of(column_maxima_through_uint32, scan)(x)
        larger = np.maximum.accumulate(signed.astype(np.int8), axis=0)
        expected = larger.astype(np.uint32).astype(np.int64)
        expected[0] = signed[0]
        assert np.array_equal(maxima.cpu().numpy(), expected), scan


@pytest.mark.parametrize(
    ("dtype", "target"),
    [(torch.int32, torch.uint64), (torch.int8, torch.uint32)],
    ids=lambda dtype: str(dtype).removeprefix("torch."),
)
def test_a_row_fragments_sum_converts_to_an_unsigned_dtype_as_eager_converts(
    dtype: torch.dtype, target: torch.dtype
) -> None:
    """The two largest elements of a row, as signed integers below zero,
    summed in a wider unsigned dtype: the row fragment's reduction converts
    each (-5 and -7 sum to ``2**64 - 12``, where the direct conversion of
    each gave 8589934580)."""
    numbers = np.array(
        [
            [-5, -100, -7, -9],
            [-1, -3, -2, -8],
            [3, -4, -6, -50],
            [-120, -121, -122, -123],
            [7, 5, -1, -2],
        ]
    )
    x = torch.from_numpy(numbers).to(torch.float32).to(DEVICE)
    via = torch.empty(1, dtype=dtype, device=DEVICE)
    like = torch.empty(1, dtype=target, device=DEVICE)
    bound = largest_pair_sums_into._bind_isolated((x, via, like))
    config = bound.config_spec.default_config()
    config.config.update(ROW_FRAGMENTS)
    assert "row_reduce" in bound.to_code(config)
    sums = bound.compile_config(config)(x, via, like)
    largest = np.sort(numbers, axis=-1)[:, -2:].sum(-1, keepdims=True)
    numpy_dtype = np.dtype(f"uint{torch.iinfo(target).bits}")
    assert np.array_equal(sums.cpu().numpy(), largest.astype(numpy_dtype))


# A signed and an unsigned dtype of one width in both directions (the cast to
# the vector's dtype that took the unsigned maximum for an int32 target, and
# the signed maximum that an int64 vector took into a uint64 target), and
# narrower vectors of both kinds, whose operand had another width than the
# target's element: for a uint64 and for a uint32 target, whose signed
# vectors the DSL would zero-extend.
@pytest.mark.parametrize(
    ("target", "vector"),
    [
        (torch.int32, torch.uint32),
        (torch.uint32, torch.int32),
        (torch.uint64, torch.int64),
        (torch.int64, torch.uint64),
        (torch.uint64, torch.uint32),
        (torch.uint64, torch.int32),
        (torch.uint32, torch.int8),
        (torch.uint32, torch.int16),
    ],
    ids=lambda dtype: str(dtype).removeprefix("torch."),
)
def test_an_atomic_maximum_converts_a_host_vector_to_the_targets_dtype(
    target: torch.dtype, vector: torch.dtype
) -> None:
    """The reference converts an atomic's operand to the target's dtype
    before it compares.  So does the element of a host vector that an atomic
    over an ``hl.arange`` index takes: a uint32 of 2**31 is ``-2**31`` for an
    int32 target and loses against 3, an int64 of -1 is ``2**64 - 1`` for a
    uint64 target and wins, and an int8 of -1 is ``2**32 - 1`` for a uint32
    target and wins."""
    half = 1 << (torch.iinfo(vector).bits - 1)
    values = [0, 1, 5, 100, half - 1]
    values += [-1, -5, -half] if vector.is_signed else [half, half + 5, 2 * half - 1]
    x = np.array(values, dtype=str(vector).removeprefix("torch."))
    target_dtype = np.dtype(str(target).removeprefix("torch."))
    expected = np.full(2 * len(values), 3, dtype=target_dtype)
    expected[::2] = np.maximum(expected[::2], x.astype(target_dtype))
    out = torch.full([2 * len(values)], 3, dtype=target, device=DEVICE)
    maxima = arange_maxima_into(out, torch.from_numpy(x).to(DEVICE))
    assert np.array_equal(maxima.cpu().numpy(), expected)


_UNSIGNED = [torch.uint64, torch.uint32, torch.uint8]
_SCANS = {"serial_rescan": SERIAL_RESCAN, "cross_warp": CROSS_WARP}


@functools.cache
def _column_maxima(dtype: torch.dtype, scan: str) -> Kernel[Any]:
    """``unsigned_column_maxima`` pinned to one of the scan's lowerings."""
    return helion.kernel(
        unsigned_column_maxima.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(dict(_SCANS[scan])),
    )


@pytest.mark.parametrize("dtype", _UNSIGNED, ids=str)
def test_unsigned_elements_order_divide_shift_and_convert_as_unsigned(
    dtype: torch.dtype,
) -> None:
    """Compares, extrema, a clamp by tensors, a select, floor division,
    remainder, right shifts and the conversion to fp64 of unsigned elements.
    A uint64 element was a signed register: every one of these was wrong
    for the elements of 2**63 and above (uint32 and uint8 were right, and
    are here so that they stay so)."""
    a, b = unsigned_values(dtype)
    scalar = a.dtype.type
    ordered, values, floats = unsigned_elementwise(
        torch.from_numpy(a).to(DEVICE), torch.from_numpy(b).to(DEVICE)
    )
    divisor = b | scalar(1)
    assert np.array_equal(
        ordered.cpu().numpy(), np.stack([a > b, a >= b, a < b, a <= b, a > scalar(5)])
    )
    expected = [
        np.maximum(a, b),
        np.minimum(a, b),
        np.clip(a, b >> scalar(1), b),
        np.where(a > b, a, b),
        a // divisor,
        a % divisor,
        a >> scalar(1),
        a >> (b & scalar(7)),
    ]
    assert np.array_equal(values.cpu().numpy(), np.stack(expected))
    assert np.array_equal(floats.cpu().numpy(), a.astype(np.float64))


@pytest.mark.parametrize("dtype", _UNSIGNED, ids=str)
def test_unsigned_rows_reduce_sort_and_gather_as_unsigned(dtype: torch.dtype) -> None:
    """The extrema of a row and their positions, a sort, a top-k, a gather,
    rows through a loaded index, and a running maximum that re-reads its
    column or exchanges warp totals through shared memory.  The uint64
    extrema, sort, top-k and scans ordered the upper half of the range below
    the lower one; a sort, a top-k, a gather and such scans of a uint32 or
    uint8 tensor did not compile (the DSL refused the join of a signed
    element read with an unsigned zero).  The gathered elements are stored
    as they are and converted to int64, which shows a read that is taken as
    signed (a uint8 of 200 as -56)."""
    rows = unsigned_rows_input(dtype)
    x = torch.from_numpy(rows).to(DEVICE)
    extrema, positions = unsigned_row_extrema(x)
    assert np.array_equal(extrema.cpu().numpy(), np.stack([rows.max(-1), rows.min(-1)]))
    assert np.array_equal(
        positions.cpu().numpy(), np.stack([rows.argmax(-1), rows.argmin(-1)])
    )
    ascending = np.sort(rows, -1)
    assert np.array_equal(unsigned_row_sort(x).cpu().numpy(), ascending)
    assert np.array_equal(unsigned_row_topk(x).cpu().numpy(), ascending[:, :-4:-1])
    index = (5 * np.arange(16)[None, :] + np.arange(8)[:, None]) % 16
    gathered = unsigned_row_gather(x, torch.from_numpy(index).to(DEVICE))
    taken = np.take_along_axis(rows, index, 1)
    assert np.array_equal(gathered.cpu().numpy(), taken)
    widened = gathered_rows_as_int64(x, torch.from_numpy(index).to(DEVICE))
    assert np.array_equal(widened.cpu().numpy(), taken.astype(np.int64))
    # The same after a scalar index: the rows of each of two blocks, gathered
    # along the block's first dim.
    blocks = rows.reshape(2, 4, 16)
    block_index = (np.arange(16)[None, None, :] + np.arange(4)[None, :, None]) % 4
    block_index = np.broadcast_to(block_index, blocks.shape).copy()
    gathered = gathered_after_a_scalar_index(
        torch.from_numpy(blocks.copy()).to(DEVICE),
        torch.from_numpy(block_index).to(DEVICE),
    )
    taken = np.take_along_axis(blocks, block_index, 1)
    assert np.array_equal(gathered.cpu().numpy(), taken)
    picked = (3 * np.arange(8) + 1) % 8
    looked_up = unsigned_row_lookup(x, torch.from_numpy(picked).to(DEVICE))
    assert np.array_equal(looked_up.cpu().numpy(), rows[picked])
    rescan = _column_maxima(dtype, "serial_rescan")
    assert np.array_equal(rescan(x).cpu().numpy(), np.maximum.accumulate(rows, 0))
    # Every other row a new maximum, passing the middle of the range in the
    # third of the four warps.
    step = rows.dtype.itemsize * 8 - 7
    ramp = [row << step if row % 2 == 0 else 3 for row in range(128)]
    # Two columns: an unsigned scan across warps is refused for a tile at
    # a dim of one element.
    column = np.repeat(np.array(ramp, dtype=rows.dtype).reshape(128, 1), 2, 1)
    running = _column_maxima(dtype, "cross_warp")(torch.from_numpy(column).to(DEVICE))
    assert np.array_equal(running.cpu().numpy(), np.maximum.accumulate(column, 0))


def test_the_bytes_of_a_packed_fp4_tensor_are_looked_up_and_copied() -> None:
    """A ``float4_e2m1fn_x2`` tensor's bytes pack two values each; a gather,
    rows through a loaded index and the elements of a stack tensor move
    them as they are.  The rows here, 16 bytes wide, are read with the
    dtype's scalar load, a ``Uint8`` without a cast; the gather's read and
    the stack tensor's element are cast to ``Uint8``, without which the DSL
    refuses the join of the signed read with the ``Uint8`` zero of the
    masked lanes."""
    rows = unsigned_rows_input(torch.uint8)
    x = torch.from_numpy(rows).to(DEVICE).view(torch.float4_e2m1fn_x2)
    index = (5 * np.arange(16)[None, :] + np.arange(8)[:, None]) % 16
    gathered = unsigned_row_gather(x, torch.from_numpy(index).to(DEVICE))
    assert gathered.dtype is torch.float4_e2m1fn_x2
    taken = np.take_along_axis(rows, index, 1)
    assert np.array_equal(gathered.view(torch.uint8).cpu().numpy(), taken)
    picked = (3 * np.arange(8) + 1) % 8
    looked_up = unsigned_row_lookup(x, torch.from_numpy(picked).to(DEVICE))
    assert looked_up.dtype is torch.float4_e2m1fn_x2
    assert np.array_equal(looked_up.view(torch.uint8).cpu().numpy(), rows[picked])
    # The rows again, each through its address in a stack tensor.
    held = [x[row].contiguous() for row in range(3)]
    dev_ptrs = torch.as_tensor(
        [tensor.data_ptr() for tensor in held], device=DEVICE, dtype=torch.uint64
    )
    copied = unsigned_stack_copy(held[0], dev_ptrs)
    assert np.array_equal(copied.view(torch.uint8).cpu().numpy(), rows[:3])


def test_zero_bytes_of_a_packed_fp4_tensor_are_written() -> None:
    """Zero is the one number with a byte of two fp4 values: a ``where`` or
    a ``masked_fill`` with it, a tensor of zeros, ``hl.zeros`` and a store of
    it write zero bytes beside the bytes that a load moves."""
    rows = unsigned_rows_input(torch.uint8)
    x = torch.from_numpy(rows).to(DEVICE).view(torch.float4_e2m1fn_x2)
    mask = (np.arange(16)[None, :] + np.arange(8)[:, None]) % 3 != 0
    out = packed_zero_bytes(x, torch.from_numpy(mask).to(DEVICE))
    assert out.dtype is torch.float4_e2m1fn_x2
    assert np.count_nonzero(rows[mask]) and np.count_nonzero(rows[~mask])
    kept = np.where(mask, rows, 0)
    filled = np.where(mask, 0, rows)
    expected = np.stack([kept, filled, kept, kept, np.zeros_like(rows)])
    assert np.array_equal(out.view(torch.uint8).cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", _UNSIGNED, ids=str)
def test_the_elements_of_an_unsigned_stack_tensor_shift_as_unsigned(
    dtype: torch.dtype,
) -> None:
    """A stack tensor's element is read through a pointer made from an entry
    of the pointer table: without its cast a masked uint64 load did not
    compile against its unsigned zero."""
    values, other = unsigned_values(dtype)
    vectors = [values, other, values[::-1].copy()]
    kernel = unsigned_stack_halves
    if dtype is not torch.uint64:
        # Four vectors, and tiles of 8 of their 72 elements, so that no read
        # of the stack tensor is masked: a masked load of a uint8 or uint32
        # member that the kernel computes on does not compile (KNOWN_GAPS.md,
        # cute-raw-unsigned-member-joins-use-the-native-carrier).
        vectors.append(other[::-1].copy())
        kernel = helion.kernel(
            unsigned_stack_halves.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(block_sizes=[8]),
        )
    held = [torch.from_numpy(vector).to(DEVICE) for vector in vectors]
    dev_ptrs = torch.as_tensor(
        [tensor.data_ptr() for tensor in held], device=DEVICE, dtype=torch.uint64
    )
    halves = kernel(held[0], dev_ptrs)
    assert np.array_equal(
        halves.cpu().numpy(), np.stack(vectors) >> values.dtype.type(1)
    )


@pytest.mark.parametrize("dtype", [torch.uint64, torch.uint32], ids=str)
def test_a_value_handed_to_a_row_by_its_leader_compares_as_unsigned(
    dtype: torch.dtype,
) -> None:
    """One thread of each row adds to the row's cell and hands the previous
    value to the others through shared memory: read back from there it was a
    signed number.  (An atomic of bytes does not compile.)"""
    rows = unsigned_rows_input(dtype)
    before = rows[::-1, 3].copy()
    cells = torch.from_numpy(before.copy()).to(DEVICE)
    above = unsigned_leader_compare(cells, torch.from_numpy(rows).to(DEVICE))
    assert np.array_equal(above.cpu().numpy(), (before >> 1)[:, None] > rows)
    assert np.array_equal(cells.cpu().numpy(), before + rows[:, 0])
