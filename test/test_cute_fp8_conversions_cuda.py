"""GPU tests: a ``float8_e4m3fn`` or ``float8_e5m2`` value that a CuTe
kernel converts to another dtype is eager's (``test/test_cute_fp8_conversions.py``
has the generated code).

Every byte of each dtype is converted to every other dtype, with ``.to`` and
by a store, and compared with eager on the device; the lowerings that
convert with code of their own, and a value that the kernel converted to
the fp8 dtype itself, follow.

An element is compared where eager's result is defined.  Eager converts a
float to an integer with C's cast, which is undefined for a NaN, an infinity
and a value outside the integer's range, and for a negative value to an
unsigned integer; to uint8 alone it converts through int64 and narrows
(torch's ``TypeCast.h``), so every finite value has a result there (-1.0 is
255).  A NaN is a NaN in both, whatever its bits.  (One test of uint8 compares
infinities, NaNs and values past int64 as well: generated code finds the byte
in 32 bits, and has to give the one that this GPU's conversion to int64 gives.)"""

from __future__ import annotations

import pytest
import torch

from helion._testing import DEVICE
from helion._testing.fp8_conversion_kernels import FLOAT32_NUMBERS
from helion._testing.fp8_conversion_kernels import FLOAT64_NUMBERS
from helion._testing.fp8_conversion_kernels import FP8_DTYPES
from helion._testing.fp8_conversion_kernels import FP8_NUMBERS
from helion._testing.fp8_conversion_kernels import KEPT_DOUBLES
from helion._testing.fp8_conversion_kernels import TARGETS
from helion._testing.fp8_conversion_kernels import converted_to_fp8
from helion._testing.fp8_conversion_kernels import every_byte
from helion._testing.fp8_conversion_kernels import float32_numbers_converted
from helion._testing.fp8_conversion_kernels import float64_numbers_converted
from helion._testing.fp8_conversion_kernels import fp8_converted
from helion._testing.fp8_conversion_kernels import fp8_converted_twice
from helion._testing.fp8_conversion_kernels import fp8_stored
from helion._testing.fp8_conversion_kernels import fp8_ties
from helion._testing.fp8_conversion_kernels import infinities_converted
from helion._testing.fp8_conversion_kernels import kept_doubles_converted
from helion._testing.fp8_conversion_kernels import number_converted_twice
from helion._testing.fp8_conversion_kernels import numbers_converted
from helion._testing.fp8_conversion_kernels import numbers_past_the_largest
from helion._testing.fp8_conversion_kernels import outputs
from helion._testing.fp8_conversion_kernels import target_dtype
from helion._testing.unsigned_value_kernels import arange_maxima_into
from helion._testing.unsigned_value_kernels import converted_and_filled_rows
from helion._testing.unsigned_value_kernels import converted_and_stored
from helion._testing.unsigned_value_kernels import converted_rows
from helion._testing.unsigned_value_kernels import converted_split_halves
from helion._testing.unsigned_value_kernels import filled_with_an_element
from helion._testing.unsigned_value_kernels import masked_adds_into
from helion._testing.unsigned_value_kernels import tile_maxima_into

_E4M3FN = torch.float8_e4m3fn
_E5M2 = torch.float8_e5m2
_KERNELS = {"to": fp8_converted, "store": fp8_stored}


# The whole numbers that C's cast of a float gives an integer dtype; every
# fp8 value lies inside the 32- and 64-bit ones.
_RANGES = {
    torch.int8: (-128, 127),
    torch.int16: (-32768, 32767),
    torch.int32: (-(2**31), 2**31 - 1),
    torch.int64: (-(2**31), 2**31 - 1),
    torch.uint32: (0, 2**31 - 1),
    torch.uint64: (0, 2**31 - 1),
}


def _defined(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The elements of the float32 ``values`` whose conversion to ``dtype``
    eager defines."""
    if dtype.is_floating_point or dtype is torch.bool:
        return torch.ones_like(values, dtype=torch.bool)
    finite = torch.isfinite(values)
    if dtype is torch.uint8:
        return finite
    whole = values.trunc()
    low, high = _RANGES[dtype]
    return finite & (whole >= low) & (whole <= high)


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    """The bytes of each element, a row an element (eager on a device has
    no compare for every dtype here)."""
    flat = tensor.contiguous().flatten()
    return flat.view(torch.uint8).view(flat.numel(), tensor.element_size())


def _is_nan(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.flatten()
    if not tensor.dtype.is_floating_point:
        return torch.zeros(flat.numel(), dtype=torch.bool, device=tensor.device)
    return flat.to(torch.float64).isnan()


def _assert_converted(
    out: torch.Tensor, source: torch.Tensor, dtype: torch.dtype
) -> None:
    """``out`` holds the bytes of eager's ``source.to(dtype)`` in every
    element that eager defines; a NaN is one in both."""
    assert out.dtype is dtype
    expected = source.to(dtype)
    same = (_bytes(out) == _bytes(expected)).all(dim=1)
    same |= _is_nan(out) & _is_nan(expected)
    defined = _defined(source.to(torch.float32).flatten(), dtype)
    wrong = (defined & ~same).nonzero().flatten().tolist()
    assert not wrong, (
        f"{source.dtype} -> {dtype}: {len(wrong)} of {int(defined.sum())} elements; "
        f"first {source.flatten()[wrong[0]].to(torch.float32).item()!r}: bytes "
        f"{_bytes(out)[wrong[0]].tolist()}, eager {_bytes(expected)[wrong[0]].tolist()}"
    )


@pytest.mark.parametrize("source", FP8_DTYPES, ids=str)
@pytest.mark.parametrize("form", ["to", "store"])
def test_every_byte_converts_to_every_dtype_as_eager_converts_it(
    source: torch.dtype, form: str
) -> None:
    """Every byte of an fp8 dtype converted to each of thirteen dtypes, with
    ``.to`` and by a store.  A loaded ``float8_e4m3fn`` element is a byte to
    the thread, whose number is not the element's value; a ``float8_e5m2``
    value has no direct conversion to a bool, an integer or the other fp8
    dtype."""
    y = every_byte(source, DEVICE)
    converted = outputs(source, 256, DEVICE)
    _KERNELS[form](y, *converted)
    for target, out in zip(TARGETS, converted, strict=True):
        _assert_converted(out, y, target_dtype(source, target))
    # uint8 is compared in every finite byte: the negative ones too.
    negative = y.to(torch.float32) <= -1
    assert int(negative.sum()) > 60
    assert bool((converted[TARGETS.index("uint8")][negative] != 0).any())


@pytest.mark.parametrize("through", FP8_DTYPES, ids=str)
def test_a_value_converted_to_an_fp8_dtype_converts_again(
    through: torch.dtype,
) -> None:
    """``x.to(fp8).to(dtype)``: the fp8 value is the kernel's own, which the
    backend holds as the dtype and not as a byte, in the lowering whose
    ``float8_e4m3fn`` values are bytes otherwise."""
    x = torch.tensor(
        [-300.0, -17.0, -2.5, -1.0, -0.3, -0.0, 0.0, 0.3, 1.0, 2.5, 17.0, 100.0, 300.0],
        device=DEVICE,
    ).repeat(5)[:64]
    like = torch.empty(1, dtype=through, device=DEVICE)
    for dtype in (torch.float32, torch.int32, torch.uint8):
        out = torch.zeros(64, dtype=dtype, device=DEVICE)
        fp8_converted_twice(x, like, out)
        _assert_converted(out, x.to(through), dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int32], ids=str)
def test_the_lowerings_with_a_conversion_of_their_own_convert_as_eager_does(
    dtype: torch.dtype,
) -> None:
    """``hl.full``'s element, a tile atomic's operand, the re-read of
    ``hl.split``, a register program, a computed fragment and an atomic
    over an ``hl.arange`` index, each with ``float8_e4m3fn`` elements: the
    first three hold the element's byte and the last three a value of the
    dtype, to float32 as to an integer."""
    like = torch.empty(1, dtype=dtype, device=DEVICE)
    # 64 and 128 finite values: the two NaN bytes are odd.
    quarter = every_byte(_E4M3FN, DEVICE)[::4].contiguous()
    half = every_byte(_E4M3FN, DEVICE)[::2].contiguous()
    low = torch.full([64], -1000, dtype=dtype, device=DEVICE)

    fills = quarter[20:24].contiguous()
    filled = filled_with_an_element(fills, like)
    _assert_converted(filled, fills[1].expand(16), dtype)

    maxima = tile_maxima_into(low.clone(), quarter)
    assert torch.equal(maxima, torch.maximum(low, quarter.to(dtype)))

    rows = half.reshape(8, 16)
    _assert_converted(converted_split_halves(rows, like), rows[:, 0::2], dtype)

    cube = quarter.reshape(4, 4, 4)
    _assert_converted(converted_rows(cube, like), cube, dtype)

    both = converted_and_filled_rows(cube, fills, like)
    _assert_converted(both[0], cube, dtype)
    _assert_converted(both[1], fills[:, None, None].expand(4, 4, 4), dtype)

    vector = quarter[:16].contiguous()
    spread = arange_maxima_into(low[:32].clone(), vector)
    expected = low[:32].clone()
    expected[0::2] = torch.maximum(expected[0::2], vector.to(dtype))
    assert torch.equal(spread, expected)


def test_a_relaxed_atomic_add_converts_the_fp8_operand_it_keeps() -> None:
    """``hl.atomic_add(out, i, torch.where(mask, v, 0))`` into an int32
    tensor adds ``v`` itself under the mask: the kept operand is a loaded
    ``float8_e4m3fn`` byte."""
    rows = every_byte(_E4M3FN, DEVICE)[::2].contiguous().reshape(8, 16)
    mask = (torch.arange(128, device=DEVICE) % 3 != 0).reshape(8, 16)
    out = torch.full([8, 16], 5, dtype=torch.int32, device=DEVICE)
    added = masked_adds_into(out.clone(), rows, mask)
    assert torch.equal(added, out + torch.where(mask, rows.to(torch.int32), 0))


def test_float8_e5m2_elements_convert_to_an_integer_in_every_lowering() -> None:
    """A ``float8_e5m2`` value converted to an integer, which takes its fp32
    value in every lowering: a register program, ``hl.full``'s element and
    a tile atomic's operand stand for them."""
    like = torch.empty(1, dtype=torch.int32, device=DEVICE)
    # Bytes 0 to 0x78 in steps of two are finite, and so are their values
    # with the sign bit.
    finite = torch.cat(
        [
            every_byte(_E5M2, DEVICE)[0:0x78:4],
            every_byte(_E5M2, DEVICE)[0x80:0xF8:4],
        ]
    ).contiguous()
    assert finite.numel() == 60 and bool(torch.isfinite(finite.to(torch.float32)).all())
    cube = torch.cat([finite, finite[:4]]).reshape(4, 4, 4)
    _assert_converted(converted_rows(cube, like), cube, torch.int32)
    fills = finite[26:30].contiguous()
    _assert_converted(
        filled_with_an_element(fills, like), fills[1].expand(16), torch.int32
    )
    low = torch.full([60], -100000, dtype=torch.int32, device=DEVICE)
    maxima = tile_maxima_into(low.clone(), finite)
    assert torch.equal(maxima, torch.maximum(low, finite.to(torch.int32)))


# float64 values beyond the halfway points: the zeros, the smallest float64
# values, a NaN, and per dtype the values around and past its largest finite
# one, past float32 too.  ``float8_e4m3fn`` has 448.0 for them; from 61440
# on, halfway to the 65536 of the next exponent, ``float8_e5m2`` has an
# infinity.
_PAST = [1e30, 3.5e38, 1e300, float("inf")]
_EDGES = {
    _E4M3FN: [448.0, 449.0, 463.99999999999994, 464.0, 464.00000000000006, 480.0],
    _E5M2: [57344.0, 59000.0, 61439.99999999999, 61440.0, 61440.00000000001, 65536.0],
}


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_float64_value_is_rounded_once_into_an_fp8_dtype(
    dtype: torch.dtype,
) -> None:
    """Eager rounds a float64 value to an fp8 dtype once.  Rounded to fp32
    first, a value next to the halfway point of two fp8 values is that
    point and then the even neighbour, whichever side it was on:
    -431.99999999999994 is -416.0 as a ``float8_e4m3fn``, and -448.0 when
    rounded twice.  With ``.to``, by a store, converted on to float32 and
    int32, and in the lowerings that convert with code of their own."""
    edges = (*_EDGES[dtype], *_PAST)
    small = [0.0, 5e-324, 1e-300]
    signed = [sign * value for value in (*small, *edges) for sign in (1.0, -1.0)]
    ties = fp8_ties(dtype, DEVICE)
    extra = torch.tensor([*signed, float("nan")], dtype=torch.float64, device=DEVICE)
    x = torch.cat([ties, extra]).contiguous()
    # Rounding twice is wrong for hundreds of these values.
    twice = x.to(torch.float32).to(dtype).view(torch.uint8)
    assert int((twice != x.to(dtype).view(torch.uint8)).sum()) > 200

    converted = torch.zeros(x.numel(), dtype=torch.uint8, device=DEVICE).view(dtype)
    stored = converted.clone()
    converted_to_fp8(x, converted, stored)
    _assert_converted(converted, x, dtype)
    _assert_converted(stored, x, dtype)

    like = torch.empty(1, dtype=dtype, device=DEVICE)
    for target in (torch.float32, torch.int32):
        out = torch.zeros(x.numel(), dtype=target, device=DEVICE)
        fp8_converted_twice(x, like, out)
        _assert_converted(out, x.to(dtype), target)

    # The values next above the halfway points, 64 and 128 of them.
    halfway = (ties.numel() - 1) // 6
    above = ties[halfway : halfway + 128].contiguous()
    cube = above[:64].reshape(4, 4, 4)
    _assert_converted(converted_rows(cube, like), cube, dtype)
    fills = above[60:64].contiguous()
    both = converted_and_filled_rows(cube, fills, like)
    _assert_converted(both[0], cube, dtype)
    _assert_converted(both[1], fills[:, None, None].expand(4, 4, 4), dtype)
    _assert_converted(filled_with_an_element(fills, like), fills[1].expand(16), dtype)
    rows = above.reshape(8, 16)
    _assert_converted(converted_split_halves(rows, like), rows[:, 0::2], dtype)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64], ids=str
)
def test_a_float_converts_to_uint8_as_eager_does(dtype: torch.dtype) -> None:
    """Eager converts a float to uint8 through int64 and keeps the low
    byte: -1.0 is 255 and 65536.0 is 0.  The DSL's own conversion is 0 for
    a value of -1 or less and 255 for one of 65536 or more."""
    values = [-70000.0, -65537.0, -65536.0, -32769.0, -300.0, -257.0, -256.0]
    values += [-255.5, -128.0, -2.5, -1.5, -1.0, -0.75, -0.0, 0.0, 0.9, 1.0, 127.6]
    values += [255.0, 255.9, 256.0, 300.0, 65535.0, 65536.0, 65537.0, 70000.0]
    values += [1e9, -1e9, 2.0**40, -(2.0**40), 2.0**62, -(2.0**62)]
    x = torch.tensor(values, dtype=torch.float64, device=DEVICE).to(dtype)
    # float16 holds no value past 65504: those are infinities, which eager
    # does not define.
    x = x[torch.isfinite(x)]
    x = torch.cat([x, x, x, x])[:64].contiguous()
    assert x.numel() == 64
    expected = x.to(torch.uint8)
    assert bool((expected[x <= -1] != 0).any())

    like = torch.empty(1, dtype=torch.uint8, device=DEVICE)
    both = converted_and_stored(x, like)
    _assert_converted(both[0], x, torch.uint8)
    _assert_converted(both[1], x, torch.uint8)
    cube = x.reshape(4, 4, 4)
    _assert_converted(converted_rows(cube, like), cube, torch.uint8)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str
)
def test_floats_of_every_magnitude_convert_to_uint8(dtype: torch.dtype) -> None:
    """The low byte of the int64 value, found in 32 bits (``_float_to_uint8_text``): every
    16-bit float, and float32 numbers of every exponent.  Those that int64 does not hold
    are compared too: the same GPU converts them in both."""
    if dtype is torch.float32:
        # A step of an odd number of bit patterns, for all the low bits as well.
        bits = torch.arange(1 << 20, device=DEVICE) * 4093
        # The infinities, and 2**63 and its negative.
        special = [0x7F800000, 0xFF800000, 0x5F000000, 0xDF000000]
        bits = torch.cat((bits, torch.tensor(special, device=DEVICE)))
        x = (bits - (bits >= 2**31) * 2**32).to(torch.int32).view(dtype)
    else:
        bits = torch.arange(-(1 << 15), 1 << 15, device=DEVICE)
        x = bits.to(torch.int16).view(dtype)
    assert x.isinf().sum() == 2 and x.isnan().any()
    like = torch.empty(1, dtype=torch.uint8, device=DEVICE)
    for converted in converted_and_stored(x, like):
        torch.testing.assert_close(converted, x.to(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize(
    "source", [torch.int32, torch.int8, torch.uint8, torch.bool], ids=str
)
def test_an_integer_becomes_an_fp8_value_in_a_register_program(
    source: torch.dtype,
) -> None:
    """A register program and a computed fragment convert an integer or a
    bool to an fp8 dtype through fp32, as the pointwise lowering does (the
    direct conversion does not compile)."""
    numbers = torch.arange(-320, 320, 10, device=DEVICE)
    alternating = (numbers // 10) % 2 == 0
    x = alternating if source is torch.bool else numbers.to(source)
    cube = x.reshape(4, 4, 4)
    fills = x[20:24].contiguous()
    for dtype in FP8_DTYPES:
        like = torch.empty(1, dtype=dtype, device=DEVICE)
        _assert_converted(converted_rows(cube, like), cube, dtype)
        both = converted_and_filled_rows(cube, fills, like)
        _assert_converted(both[0], cube, dtype)
        _assert_converted(both[1], fills[:, None, None].expand(4, 4, 4), dtype)


@pytest.mark.parametrize("through", FP8_DTYPES, ids=str)
def test_a_number_written_for_an_fp8_dtype_converts_as_the_dtype_holds_it(
    through: torch.dtype,
) -> None:
    """The DSL holds a number that the kernel writes as a Python double
    until it emits IR: 1.9 written as a ``float8_e5m2`` value is 2.0, and
    an int32 made of it is 2, where the double is 1.  Each number is
    converted as the fp8 dtype holds it."""
    held = torch.tensor(FP8_NUMBERS, dtype=torch.float64, device=DEVICE).to(through)
    assert held.to(torch.float64).tolist() != list(FP8_NUMBERS)
    like = torch.empty(1, dtype=through, device=DEVICE)
    outs = [
        torch.zeros(8, 3, dtype=dtype, device=DEVICE)
        for dtype in (torch.float32, torch.float64, torch.int32, torch.uint8)
    ]
    numbers_converted(like, *outs)
    for out in outs:
        assert torch.equal(out, held.to(out.dtype).expand(8, 3)), out.dtype


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_float64_number_is_rounded_once_into_an_fp8_dtype(
    dtype: torch.dtype,
) -> None:
    """A float64 number that the kernel writes takes the conversion of a
    loaded float64 value: one rounding beside a tie (-431.99999999999994),
    the dtype's largest value or an infinity past it."""
    numbers = torch.tensor(FLOAT64_NUMBERS, dtype=torch.float64, device=DEVICE)
    expected = numbers.to(dtype).view(torch.uint8).expand(8, 4)
    out = torch.zeros(8, 4, dtype=torch.uint8, device=DEVICE).view(dtype)
    float64_numbers_converted(out)
    assert torch.equal(out.view(torch.uint8), expected)


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_float32_number_past_the_largest_value_is_converted_as_a_tensors(
    dtype: torch.dtype,
) -> None:
    """A float32 number that the kernel writes, converted to an fp8 dtype:
    past the largest value, ``float8_e4m3fn`` has that value (448.0), as it
    has for a loaded element, and ``float8_e5m2`` an infinity.  The DSL's
    own conversion of the constant is a NaN for ``float8_e4m3fn``, which has
    no infinity."""
    numbers = torch.tensor(FLOAT32_NUMBERS, dtype=torch.float32, device=DEVICE)
    expected = numbers.to(dtype).view(torch.uint8).expand(8, 4)
    out = torch.zeros(8, 4, dtype=torch.uint8, device=DEVICE).view(dtype)
    float32_numbers_converted(out)
    assert torch.equal(out.view(torch.uint8), expected)


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_number_past_the_largest_value_is_what_eager_converts_it_to(
    dtype: torch.dtype,
) -> None:
    """100000 that the kernel writes for an fp8 dtype another way than as a
    float tile converted: a fill of the dtype, the store of a number, an
    int32 number and a reciprocal root converted, and the fill converted
    on to float32.  ``float8_e4m3fn`` has its largest value, 448.0, with
    the number's sign, and ``float8_e5m2`` an infinity."""
    past = [
        torch.tensor([100000.0], dtype=torch.float64, device=DEVICE).to(dtype),
        torch.tensor([-100000.0], dtype=torch.float64, device=DEVICE).to(dtype),
        torch.tensor([100000], dtype=torch.int32, device=DEVICE).to(dtype),
        (torch.tensor([1e-10], dtype=torch.float32, device=DEVICE) ** -0.5).to(dtype),
    ]
    expected = torch.cat([value.view(torch.uint8) for value in past]).expand(8, 4)
    out = torch.zeros(8, 4, dtype=torch.uint8, device=DEVICE).view(dtype)
    as_float32 = torch.zeros(8, dtype=torch.float32, device=DEVICE)
    numbers_past_the_largest(out, as_float32)
    assert torch.equal(out.view(torch.uint8), expected)
    assert torch.equal(as_float32, past[0].to(torch.float32).expand(8))


@pytest.mark.parametrize("through", FP8_DTYPES, ids=str)
def test_a_number_converted_to_an_fp8_dtype_converts_again_as_that_value(
    through: torch.dtype,
) -> None:
    """1.95, a float32 number, converted to an fp8 dtype is 2.0, and an
    int32 made of that is 2.  The DSL converts a number itself and keeps
    the double, of which the int32 was 1."""
    number = torch.full([8], 1.95, dtype=torch.float32, device=DEVICE)
    expected = number.to(through).to(torch.int32)
    assert expected.tolist() == [2] * 8
    out = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    number_converted_twice(torch.empty(1, dtype=through, device=DEVICE), out)
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "source", [torch.int32, torch.int64, torch.uint32, torch.uint64], ids=str
)
def test_an_integer_of_61440_or_more_is_an_infinity_in_a_register_program(
    source: torch.dtype,
) -> None:
    """A register program converts an integer to ``float8_e5m2`` with the
    infinity that eager has from 61440 on, where the instruction alone has
    57344, the largest finite value; and to ``float8_e4m3fn``, whose
    largest value both have."""
    edges = torch.tensor(
        [
            0,
            1,
            448,
            449,
            57343,
            57344,
            57345,
            59391,
            59392,
            61439,
            61440,
            61441,
            65535,
            65536,
            100000,
            2**31 - 1,
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    if source.is_signed:
        numbers = torch.cat([edges, -edges, edges // 3, -(edges // 3)])
    else:
        numbers = torch.cat([edges, edges // 3, edges // 7, edges * 2])
    cube = numbers.to(source).reshape(4, 4, 4)
    for dtype in FP8_DTYPES:
        like = torch.empty(1, dtype=dtype, device=DEVICE)
        _assert_converted(converted_rows(cube, like), cube, dtype)


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_kept_double_converts_as_the_float32_tensor_that_eager_has(
    dtype: torch.dtype,
) -> None:
    """The numbers of an expression with a reciprocal root keep the DSL's
    doubles; eager has float32 tensors.  1.12500001 is 1.125 there, a tie
    that ``float8_e5m2`` rounds to 1.0 (1.25 from the double), 1.06250001
    is 1.0625, a tie of two ``float8_e4m3fn`` values, and 61439.9999 is
    61440.0, the infinity of ``float8_e5m2`` (57344.0 from the double)."""
    numbers = torch.tensor(KEPT_DOUBLES, dtype=torch.float32, device=DEVICE)
    root = torch.ones(3, dtype=torch.float32, device=DEVICE) ** -0.5
    expected = (root * numbers).to(dtype).view(torch.uint8).expand(8, 3)
    out = torch.zeros(8, 3, dtype=torch.uint8, device=DEVICE).view(dtype)
    kept_doubles_converted(out)
    assert torch.equal(out.view(torch.uint8), expected)


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_an_infinity_that_the_kernel_writes_converts_as_eager_converts_it(
    dtype: torch.dtype,
) -> None:
    """An infinite float32 number: ``float8_e4m3fn``, which has no
    infinity, holds 448.0 with its sign (the DSL's constant of it is a
    NaN), and ``float8_e5m2`` the infinity."""
    infinities = torch.tensor([float("inf"), float("-inf")], device=DEVICE)
    expected = infinities.to(dtype).view(torch.uint8).expand(8, 2)
    out = torch.zeros(8, 2, dtype=torch.uint8, device=DEVICE).view(dtype)
    infinities_converted(out)
    assert torch.equal(out.view(torch.uint8), expected)
