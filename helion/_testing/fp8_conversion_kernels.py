"""Kernels of the CuTe fp8 conversion tests, shared by the CPU module (the
text of each conversion) and the CUDA module (its values)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# The dtypes that an fp8 element is converted to, in the order of the
# kernels' output arguments; "fp8" stands for the other fp8 dtype.  (A uint16
# tensor is declined at launch.)
TARGETS = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "fp8",
)
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def target_dtype(source: torch.dtype, target: str) -> torch.dtype:
    """The torch dtype of ``target`` for an element of ``source``."""
    if target == "fp8":
        other = set(FP8_DTYPES) - {source}
        return other.pop()
    return getattr(torch, target)


def every_byte(dtype: torch.dtype, device: torch.device | str = "cpu") -> torch.Tensor:
    """The 256 values of the one-byte ``dtype``, each once."""
    return torch.arange(256, dtype=torch.uint8, device=device).view(dtype)


def outputs(
    source: torch.dtype, count: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, ...]:
    """A tensor of ``count`` zeros for each of ``TARGETS``."""
    return tuple(
        torch.zeros(count, dtype=target_dtype(source, target), device=device)
        for target in TARGETS
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def fp8_converted(
    y: torch.Tensor,
    as_bool: torch.Tensor,
    as_int8: torch.Tensor,
    as_int16: torch.Tensor,
    as_int32: torch.Tensor,
    as_int64: torch.Tensor,
    as_uint8: torch.Tensor,
    as_uint32: torch.Tensor,
    as_uint64: torch.Tensor,
    as_float16: torch.Tensor,
    as_bfloat16: torch.Tensor,
    as_float32: torch.Tensor,
    as_float64: torch.Tensor,
    as_fp8: torch.Tensor,
) -> torch.Tensor:
    """Each element of the fp8 tensor ``y`` converted to every other dtype
    with ``.to``."""
    for tile in hl.tile(y.size(0)):
        value = y[tile]
        as_bool[tile] = value.to(as_bool.dtype)
        as_int8[tile] = value.to(as_int8.dtype)
        as_int16[tile] = value.to(as_int16.dtype)
        as_int32[tile] = value.to(as_int32.dtype)
        as_int64[tile] = value.to(as_int64.dtype)
        as_uint8[tile] = value.to(as_uint8.dtype)
        as_uint32[tile] = value.to(as_uint32.dtype)
        as_uint64[tile] = value.to(as_uint64.dtype)
        as_float16[tile] = value.to(as_float16.dtype)
        as_bfloat16[tile] = value.to(as_bfloat16.dtype)
        as_float32[tile] = value.to(as_float32.dtype)
        as_float64[tile] = value.to(as_float64.dtype)
        as_fp8[tile] = value.to(as_fp8.dtype)
    return as_fp8


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def fp8_stored(
    y: torch.Tensor,
    as_bool: torch.Tensor,
    as_int8: torch.Tensor,
    as_int16: torch.Tensor,
    as_int32: torch.Tensor,
    as_int64: torch.Tensor,
    as_uint8: torch.Tensor,
    as_uint32: torch.Tensor,
    as_uint64: torch.Tensor,
    as_float16: torch.Tensor,
    as_bfloat16: torch.Tensor,
    as_float32: torch.Tensor,
    as_float64: torch.Tensor,
    as_fp8: torch.Tensor,
) -> torch.Tensor:
    """The same conversions, each made by the store into a tensor of the
    other dtype."""
    for tile in hl.tile(y.size(0)):
        value = y[tile]
        as_bool[tile] = value
        as_int8[tile] = value
        as_int16[tile] = value
        as_int32[tile] = value
        as_int64[tile] = value
        as_uint8[tile] = value
        as_uint32[tile] = value
        as_uint64[tile] = value
        as_float16[tile] = value
        as_bfloat16[tile] = value
        as_float32[tile] = value
        as_float64[tile] = value
        as_fp8[tile] = value
    return as_fp8


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def fp8_converted_twice(
    x: torch.Tensor, through: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The elements of ``x`` as values of ``through``'s fp8 dtype, and those
    as values of ``out``'s dtype: the fp8 value is one that the kernel
    computes, which the backend holds as the dtype and not as a byte."""
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(through.dtype).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def converted_to_fp8(
    x: torch.Tensor, converted: torch.Tensor, stored: torch.Tensor
) -> torch.Tensor:
    """The elements of ``x`` as values of the fp8 dtype of ``converted`` and
    ``stored``: converted, and stored as they are."""
    for tile in hl.tile(x.size(0)):
        converted[tile] = x[tile].to(converted.dtype)
        stored[tile] = x[tile]
    return converted


# Numbers that a kernel writes for an fp8 dtype, which holds another value:
# 0.3 is 0.3125 in both dtypes, 1.9 is 1.875 as a ``float8_e4m3fn`` and 2.0 as
# a ``float8_e5m2``, -1.4 is -1.375 and -1.5.
FP8_NUMBERS = (0.3, 1.9, -1.4)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def numbers_converted(
    through: torch.Tensor,
    as_float32: torch.Tensor,
    as_float64: torch.Tensor,
    as_int32: torch.Tensor,
    as_uint8: torch.Tensor,
) -> torch.Tensor:
    """The three ``FP8_NUMBERS``, written as values of ``through``'s fp8
    dtype and converted on: a column of each output per number.  The values
    are the fp8 dtype's, not the numbers'."""
    for tile in hl.tile(as_float32.size(0)):
        low = hl.full([tile], 0.3, dtype=through.dtype)
        as_float32[tile, 0] = low.to(torch.float32)
        as_float64[tile, 0] = low.to(torch.float64)
        as_int32[tile, 0] = low.to(torch.int32)
        as_uint8[tile, 0] = low.to(torch.uint8)
        middle = hl.full([tile], 1.9, dtype=through.dtype)
        as_float32[tile, 1] = middle.to(torch.float32)
        as_float64[tile, 1] = middle.to(torch.float64)
        as_int32[tile, 1] = middle.to(torch.int32)
        as_uint8[tile, 1] = middle.to(torch.uint8)
        negative = hl.full([tile], -1.4, dtype=through.dtype)
        as_float32[tile, 2] = negative.to(torch.float32)
        as_float64[tile, 2] = negative.to(torch.float64)
        as_int32[tile, 2] = negative.to(torch.int32)
        as_uint8[tile, 2] = negative.to(torch.uint8)
    return as_float32


# float64 numbers that a kernel converts to an fp8 dtype: next to the halfway
# point of -416.0 and -448.0, past the largest finite value of each dtype,
# and 61440, from where eager has an infinity of ``float8_e5m2``.
FLOAT64_NUMBERS = (-431.99999999999994, 1000.0, 61440.0, -1e6)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def float64_numbers_converted(out: torch.Tensor) -> torch.Tensor:
    """The four ``FLOAT64_NUMBERS``, written as float64 values and converted
    to ``out``'s fp8 dtype: a column per number."""
    for tile in hl.tile(out.size(0)):
        dtype = out.dtype
        out[tile, 0] = hl.full([tile], -431.99999999999994, dtype=torch.float64).to(
            dtype
        )
        out[tile, 1] = hl.full([tile], 1000.0, dtype=torch.float64).to(dtype)
        out[tile, 2] = hl.full([tile], 61440.0, dtype=torch.float64).to(dtype)
        out[tile, 3] = hl.full([tile], -1e6, dtype=torch.float64).to(dtype)
    return out


# float32 numbers that a kernel converts to an fp8 dtype: past the largest
# finite value of each dtype (448.0 in ``float8_e4m3fn``, which has no
# infinity; an infinity in ``float8_e5m2``), and inside both.
FLOAT32_NUMBERS = (1000.0, -1e6, 1.1, -300.0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def float32_numbers_converted(out: torch.Tensor) -> torch.Tensor:
    """The four ``FLOAT32_NUMBERS``, written as float32 values and converted
    to ``out``'s fp8 dtype: a column per number."""
    for tile in hl.tile(out.size(0)):
        dtype = out.dtype
        out[tile, 0] = hl.full([tile], 1000.0, dtype=torch.float32).to(dtype)
        out[tile, 1] = hl.full([tile], -1e6, dtype=torch.float32).to(dtype)
        out[tile, 2] = hl.full([tile], 1.1, dtype=torch.float32).to(dtype)
        out[tile, 3] = hl.full([tile], -300.0, dtype=torch.float32).to(dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def infinities_converted(out: torch.Tensor) -> torch.Tensor:
    """An infinity that the kernel writes as a float32 number, and the one
    that it computes of it, converted to ``out``'s fp8 dtype: a column
    each."""
    for tile in hl.tile(out.size(0)):
        infinity = hl.full([tile], float("inf"), dtype=torch.float32)
        out[tile, 0] = infinity.to(out.dtype)
        out[tile, 1] = (-infinity).to(out.dtype)
    return out


# Numbers of an expression with a reciprocal root, whose fills keep the DSL's
# doubles: each is a double that float32 rounds onto another value, which
# eager then converts.  1.12500001 is 1.125 in float32, a tie of two
# ``float8_e5m2`` values; 1.06250001 is 1.0625, a tie of two ``float8_e4m3fn``
# values; 61439.9999 is 61440.0, from where ``float8_e5m2`` has an infinity.
KEPT_DOUBLES = (1.12500001, 1.06250001, 61439.9999)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def kept_doubles_converted(out: torch.Tensor) -> torch.Tensor:
    """The three ``KEPT_DOUBLES`` times the reciprocal root of 1.0, in
    float32, converted to ``out``'s fp8 dtype: a column per number."""
    for tile in hl.tile(out.size(0)):
        root = hl.full([tile], 1.0, dtype=torch.float32) ** -0.5
        first = root * hl.full([tile], 1.12500001, dtype=torch.float32)
        out[tile, 0] = first.to(out.dtype)
        second = root * hl.full([tile], 1.06250001, dtype=torch.float32)
        out[tile, 1] = second.to(out.dtype)
        third = root * hl.full([tile], 61439.9999, dtype=torch.float32)
        out[tile, 2] = third.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def number_converted_twice(through: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """1.95, a float32 number, converted to ``through``'s fp8 dtype, which
    holds 2.0, and that to ``out``'s dtype."""
    for tile in hl.tile(out.size(0)):
        number = hl.full([tile], 1.95, dtype=torch.float32)
        out[tile] = number.to(through.dtype).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def numbers_past_the_largest(
    out: torch.Tensor, as_float32: torch.Tensor
) -> torch.Tensor:
    """Numbers past the largest finite value of ``out``'s fp8 dtype that
    the kernel writes another way than as a float tile converted, a column
    each: a fill of the dtype, the store of a number, an int32 number and
    the reciprocal root of a number (1e-10 ** -0.5 is 100000.0) converted
    to the dtype; and the fill converted on, to ``as_float32``."""
    for tile in hl.tile(out.size(0)):
        filled = hl.full([tile], 100000.0, dtype=out.dtype)
        out[tile, 0] = filled
        out[tile, 1] = -100000.0
        out[tile, 2] = hl.full([tile], 100000, dtype=torch.int32).to(out.dtype)
        root = hl.full([tile], 1e-10, dtype=torch.float32) ** -0.5
        out[tile, 3] = root.to(out.dtype)
        as_float32[tile] = filled.to(torch.float32)
    return out


def fp8_ties(dtype: torch.dtype, device: torch.device | str = "cpu") -> torch.Tensor:
    """float64 values at which a conversion to the fp8 ``dtype`` rounds one
    way or the other: every value halfway between two neighbouring finite
    values of the dtype, the float64 values next to each on both sides, the
    values a float32 step from it (which float32 holds, and the halfway
    value's neighbours in float64 round to it), and the finite values of the
    dtype themselves."""
    every = every_byte(dtype).to(torch.float64)
    finite = every[torch.isfinite(every)].unique()
    halfway = (finite[:-1] + finite[1:]) / 2
    as_float32 = halfway.to(torch.float32)
    beside = [
        torch.nextafter(halfway, torch.full_like(halfway, bound))
        for bound in (float("inf"), float("-inf"))
    ]
    a_float32_step = [
        torch.nextafter(as_float32, torch.full_like(as_float32, bound)).to(
            torch.float64
        )
        for bound in (float("inf"), float("-inf"))
    ]
    return torch.cat([halfway, *beside, *a_float32_step, finite]).to(device)
