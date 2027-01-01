"""Kernels over host scalars, with what Python computes for each.

A kernel's ``float`` and ``int`` arguments, and the values Python computes
from them, are scalars of device code.  Each kernel here has a twin that
computes the same rows in Python, for the tests that run it on the CPU
(``test_host_scalar_expressions.py``) and on a GPU (``test_misc.py``).
"""

from __future__ import annotations

import math

import sympy
import torch

import helion.language as hl

# Float arguments that float32 holds exactly, on both sides of the values the
# kernels compare with: a kernel reads its float argument as a float32.
FLOAT_ARGUMENTS = (1.5, -1.5, 2.5, 0.75, 3.0, -0.25)
# Float32 subnormals, which libdevice's float32 floor and ceiling flush to
# zero on a GPU: the floor of the first is -1 and the ceiling of the others 1.
SUBNORMAL_ARGUMENTS = (-(2.0**-149), 2.0**-149, 2.0**-130)
# Whole floats that an int32 does not hold.
LARGE_WHOLE_ARGUMENTS = (4294967296.0, -2147483648.0, 3.0e10)
# Whole floats that an int64 does not hold.  Eager adds the Python integer
# of the first (a uint64) and refuses the others'.
BEYOND_INT64_ARGUMENTS = (1.5 * 2.0**63, -1.5 * 2.0**63, 2.0**65)
# Floats that float32 rounds to a whole number: the host rounds the float64
# argument (2 for the ceiling of the first), the kernel reads its float32.
# The floor of twice the last is an integer that only a uint64 holds.
HOST_ROUNDED_ARGUMENTS = (1.0 + 2.0**-30, -3.0 - 2.0**-30, 2.5, 0.75 * 2.0**63)
# A float argument and a divisor for values that the host computes as
# floats: float32 rounds the first two to 1.0, for which the kernel's own
# floor of the quotient is 1 where the host has 0, and its ceiling 1 where
# the host has 2.
HOST_FLOAT_ARGUMENTS = (
    (1.0 - 2.0**-30, 1.0),
    (1.0 + 2.0**-30, 1.0),
    (7.0, 0.1),
    (2.5, 1.0),
)
# Floats that round to zero, some from below it: Python's integer 0 is +0.0
# as a float, where a float rounding of -0.25 is -0.0.
ZERO_ROUNDED_ARGUMENTS = (-0.25, -0.0, 0.25, -0.5)
# Halves, which ``round`` takes to the even neighbour, and values beside them.
HALFWAY_ARGUMENTS = (0.5, 1.5, 2.5, -0.5, -2.5, 0.75, -0.25, 3.0)


def pytorch_drops(rounding: type[sympy.Function]) -> bool:
    """Whether the installed PyTorch takes ``rounding`` (``FloorToInt``,
    ``CeilToInt`` or ``TruncToInt``) of a symbol declared an integer for the
    symbol.  Where it does, a kernel with that rounding of a float argument
    compiled on CuTe, Pallas and Metal, with the unrounded argument, and is
    rounded now; where it keeps the rounding, the kernel ended in the error
    of Inductor's Triton text there and is refused by name.  The PyTorch
    builds that CI installs differ in this, so a test asks."""
    return not isinstance(rounding(sympy.Symbol("n", integer=True)), rounding)


def float_floor_rows(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + s // r
    return out


def device_quotient_rows(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] + s + math.trunc(s / (tile.begin + 1))
    return out


def rounded_scalar_rows(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = (
            x[tile, :] + math.floor(s) + math.ceil(s) + math.trunc(s) + torch.sym_int(s)
        )
    return out


def rounded_and_compared(x: torch.Tensor, s: float) -> torch.Tensor:
    """Roundings of a float argument and of host values computed from it,
    and its comparisons with a number that has a fraction."""
    out = torch.empty([9, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + math.floor(s)
        out[1, tile] = x[tile] + math.ceil(s)
        out[2, tile] = x[tile] + math.trunc(s)
        out[3, tile] = x[tile] + torch.sym_int(s)
        # ``-s`` and ``s * 2.0`` are values the host computes and passes in.
        out[4, tile] = x[tile] + math.floor(-s)
        out[5, tile] = x[tile] + math.ceil(s * 2.0)
        out[6, tile] = x[tile] + (s == 1.5)
        out[7, tile] = x[tile] + (s != 1.5)
        out[8, tile] = x[tile] + (math.floor(s) > 1)
    return out


def rounded_and_compared_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    rows = [
        math.floor(s),
        math.ceil(s),
        math.trunc(s),
        int(s),
        math.floor(-s),
        math.ceil(s * 2.0),
        s == 1.5,
        s != 1.5,
        math.floor(s) > 1,
    ]
    return torch.tensor(rows, dtype=x.dtype, device=x.device)[:, None] + x


def rounded_to_the_nearest(x: torch.Tensor, s: float) -> torch.Tensor:
    """``round(s)``: the nearest integer, the even one of two."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + round(s)
    return out


def rounded_to_the_nearest_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    return x + _number(x, round(s))


def index_bound_and_condition(
    x: torch.Tensor, y: torch.Tensor, s: float
) -> torch.Tensor:
    """A rounded float argument as an index and as a loop's bound, and a
    comparison of the argument as a condition."""
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + y[math.ceil(s)]
        total = x[tile] * 0.0
        for _ in hl.grid(math.ceil(s)):
            total = total + x[tile]
        out[1, tile] = total
        if s == 1.5:
            out[2, tile] = x[tile] + 1.0
        else:
            out[2, tile] = x[tile] - 1.0
    return out


def index_bound_and_condition_in_python(
    x: torch.Tensor, y: torch.Tensor, s: float
) -> torch.Tensor:
    return torch.stack(
        [x + y[math.ceil(s)], x * math.ceil(s), x + 1.0 if s == 1.5 else x - 1.0]
    )


def extent_of_a_rounded_argument(x: torch.Tensor, s: float) -> torch.Tensor:
    """A top-level loop over a rounded float argument: the host computes the
    launch grid."""
    out = torch.zeros_like(x)
    for i in hl.grid(math.ceil(s)):
        out[i] = x[i] + 1.0
    return out


def extent_of_a_rounded_argument_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[: math.ceil(s)] = x[: math.ceil(s)] + 1.0
    return out


def _number(x: torch.Tensor, value: float) -> torch.Tensor:
    # A Python integer of any size, as the float it is to a float tensor:
    # eager itself refuses one from 2**64.
    return torch.tensor(float(value), dtype=x.dtype, device=x.device)


def rounded_for_floats(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """One rounding of float arguments where a float takes it: a stored
    value, ``torch.where``'s number, an operand, the rounding of a
    remainder, and ``masked_fill``'s number, which PyTorch converts with
    ``torch.sym_float``."""
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = math.ceil(s)
        out[1, tile] = torch.where(x[tile] > 1, x[tile], math.floor(s))
        out[2, tile] = x[tile] * math.trunc(s)
        out[3, tile] = x[tile] + math.floor(s % r)
        out[4, tile] = x[tile].masked_fill(x[tile] < 1, math.ceil(s))
    return out


def rounded_for_floats_in_python(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    return torch.stack(
        [
            torch.zeros_like(x) + _number(x, math.ceil(s)),
            torch.where(x > 1, x, _number(x, math.floor(s))),
            x * _number(x, math.trunc(s)),
            x + _number(x, math.floor(s % r)),
            torch.where(x < 1, _number(x, math.ceil(s)), x),
        ]
    )


def rounded_stored_and_inverted(x: torch.Tensor, s: float) -> torch.Tensor:
    """The floor, the ceiling and the truncation of a float argument stored,
    and the reciprocal of a tensor filled with each: both show the sign of
    a zero."""
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = math.floor(s)
        out[1, tile] = math.ceil(s)
        out[2, tile] = math.trunc(s)
        out[3, tile] = torch.reciprocal(hl.full([tile], math.floor(s), x.dtype))
        out[4, tile] = torch.reciprocal(hl.full([tile], math.ceil(s), x.dtype))
        out[5, tile] = torch.reciprocal(hl.full([tile], math.trunc(s), x.dtype))
    return out


def rounded_stored_and_inverted_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    rows = [
        torch.zeros_like(x) + _number(x, rounded)
        for rounded in (math.floor(s), math.ceil(s), math.trunc(s))
    ]
    return torch.stack([*rows, *(torch.reciprocal(row) for row in rows)])


def nearest_stored_and_inverted(x: torch.Tensor, s: float) -> torch.Tensor:
    """``round`` of a float argument stored, and the reciprocal of a tensor
    filled with it.  A kernel of its own: a backend without a Triton module
    refuses ``round``."""
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = round(s)
        out[1, tile] = torch.reciprocal(hl.full([tile], round(s), x.dtype))
    return out


def nearest_stored_and_inverted_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    row = torch.zeros_like(x) + _number(x, round(s))
    return torch.stack([row, torch.reciprocal(row)])


def rounded_into_integers(x: torch.Tensor, s: float) -> torch.Tensor:
    """Each rounding of a float argument stored into a tensor of integers."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = math.floor(s)
        out[1, tile] = math.ceil(s)
        out[2, tile] = math.trunc(s)
        out[3, tile] = round(s)
    return out


def rounding_arithmetic_into_integers(x: torch.Tensor, s: float) -> torch.Tensor:
    """Integer arithmetic over a rounding of a float argument, stored into a
    tensor of integers."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = math.floor(s) + 1
    return out


def floor_added(x: torch.Tensor, s: float) -> torch.Tensor:
    """The floor of a float argument as the operand of an atomic sum."""
    out = x.clone()
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], math.floor(s))
    return out


def host_floor_into_integers(x: torch.Tensor, s: float) -> torch.Tensor:
    """The floor that a host statement computes, stored into a tensor of
    integers and given to an atomic sum there: the host's integer."""
    floor = math.floor(s)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = floor
        hl.atomic_add(out, [tile], floor)
    return out


def host_floor_into_integers_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    return torch.zeros_like(x) + 2 * math.floor(s)


def rounded_by_the_host(x: torch.Tensor, s: float) -> torch.Tensor:
    """Roundings that host statements compute, taken by floats in the
    kernel: the kernel takes the host's numbers."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    ceiling = math.ceil(s)
    floor = math.floor(s * 2.0)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + ceiling
        out[1, tile] = floor
        out[2, tile] = torch.where(x[tile] > 1, x[tile], ceiling)
        # PyTorch converts the number with ``torch.sym_float``.
        out[3, tile] = x[tile].masked_fill(x[tile] < 1, ceiling)
    return out


def rounded_by_the_host_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    ceiling = _number(x, math.ceil(s))
    return torch.stack(
        [
            x + ceiling,
            torch.zeros_like(x) + _number(x, math.floor(s * 2.0)),
            torch.where(x > 1, x, ceiling),
            torch.where(x < 1, ceiling, x),
        ]
    )


def floats_computed_by_the_host(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """Floats that host statements compute from a rounding, taken by floats
    in the kernel: the host's numbers, which are arguments of the kernel."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    quotient = s // r
    ceiling = float(math.ceil(s))
    for tile in hl.tile(x.size(0)):
        out[0, tile] = quotient
        out[1, tile] = x[tile] + quotient
        out[2, tile] = torch.where(x[tile] > 1, x[tile], ceiling)
        out[3, tile] = x[tile].masked_fill(x[tile] < 1, ceiling)
    return out


def floats_computed_by_the_host_in_python(
    x: torch.Tensor, s: float, r: float
) -> torch.Tensor:
    quotient = _number(x, s // r)
    ceiling = _number(x, float(math.ceil(s)))
    return torch.stack(
        [
            torch.zeros_like(x) + quotient,
            x + quotient,
            torch.where(x > 1, x, ceiling),
            torch.where(x < 1, ceiling, x),
        ]
    )


def rounded_into_a_compare_and_swap(x: torch.Tensor, s: float) -> torch.Tensor:
    """One rounding of a float argument as the new value of a
    compare-and-swap, and as its expected value."""
    out = torch.zeros([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        hl.atomic_cas(out, [0, tile], 0.0, math.floor(s))
        hl.atomic_add(out, [1, tile], math.ceil(s))
        hl.atomic_cas(out, [1, tile], math.ceil(s), 7.0)
    return out


def rounded_into_a_compare_and_swap_in_python(
    x: torch.Tensor, s: float
) -> torch.Tensor:
    swapped = torch.zeros_like(x) + _number(x, math.floor(s))
    return torch.stack([swapped, torch.full_like(x, 7.0)])


def rounded_into_an_atomic(x: torch.Tensor, s: float) -> torch.Tensor:
    """One rounding of a float argument as an atomic's value."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile], math.floor(s))
    return out


def rounded_into_an_atomic_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    return torch.zeros_like(x) + _number(x, math.floor(s))


def rounded_for_integers(x: torch.Tensor, xi: torch.Tensor, s: float) -> torch.Tensor:
    """One rounding of a float argument where an integer takes it, an
    integer tensor's operand, and integer arithmetic over it, which is an
    integer to a float tensor too."""
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = xi[tile] + math.trunc(s)
        out[1, tile] = x[tile] + (math.floor(s) + 1)
    return out


def rounded_for_integers_in_python(
    x: torch.Tensor, xi: torch.Tensor, s: float
) -> torch.Tensor:
    return torch.stack([(xi + math.trunc(s)).to(x.dtype), x + (math.floor(s) + 1)])


def floor_of_an_int_quotient(x: torch.Tensor, n: int) -> torch.Tensor:
    """The floor of an expression of an ``int`` argument."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(n / 2)
    return out


def quotient_rounded_to_a_decimal(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """``round(q, 1)`` of a quotient of float arguments."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + round(s / r, 1)
    return out


def power_of_arguments(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """``s ** r`` of float arguments."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s**r
    return out


def power_computed_by_the_host(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """``s ** r`` in a host statement above the device loop, read in a
    branch of it: the host computes the power, and the kernel takes its
    number as an argument."""
    out = torch.empty_like(x)
    power = s**r
    for tile in hl.tile(x.size(0)):
        if x[0] > 1:
            out[tile] = x[tile] + power
        else:
            out[tile] = x[tile] - power
    return out


def power_computed_by_the_host_in_python(
    x: torch.Tensor, s: float, r: float
) -> torch.Tensor:
    power = s**r
    return x + power if x[0] > 1 else x - power


def power_of_integer_arguments(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """``n ** m`` of int arguments."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n**m
    return out


def square_of_an_integer_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    """``n ** 2`` of an int argument."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n**2
    return out


def signed_arithmetic_beside_a_float(
    x: torch.Tensor, s: float, r: float, n: int, m: int
) -> torch.Tensor:
    """Remainders and a floor division, which Metal's printer computes in
    signed 64-bit integers, in expressions that hold a float argument."""
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + s % r
        out[1, tile] = x[tile] + math.floor(s) % m
        out[2, tile] = x[tile] + ((n // m) + s)
    return out


def floor_of_a_quotient(x: torch.Tensor, s: float) -> torch.Tensor:
    """``//`` of float scalars, which PyTorch writes as the floor of their
    quotient."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + s // 0.1
    return out


def floored_quotient(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(s / r)
    return out


def truncated_quotient(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """``math.trunc`` of a quotient of float scalars: the float32 quotient
    of 0.7 and 0.1 is 7.0, where Python's is below it and truncates to 6."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.trunc(s / r)
    return out


def ceiling_of_a_quotient(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.ceil(s / r)
    return out


def rounded_quotient(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + round(s / r)
    return out


def truncated_quotient_plus_one(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    """The quotient below the top of the rounding's operand: float32 has 8
    for 0.7 and 0.1, where Python has 7."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.trunc(s / r + 1)
    return out


def floor_of_an_int_times_a_float(x: torch.Tensor, s: float, n: int) -> torch.Tensor:
    """The float64 product of 100000 and the float32 0.7 is below 70000,
    which Python's product is."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(n * s)
    return out


def nearest_integer_of_a_float(x: torch.Tensor, s: float) -> torch.Tensor:
    """The float32 of 1.4999999999 is 1.5, which rounds to 2; Python has
    1."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + round(s)
    return out


def floor_of_an_int_quotient_plus_one(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """A float32 quotient of ints does not hold ``2**24 + 1``."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(n / m + 1)
    return out


# Roundings of a scalar that a backend without a Triton module refuses:
# each was Inductor's Triton text there, and would read a float32 argument
# or divide in float32.  A kernel, its scalar arguments, and the name of
# the expression in the refusal.
REFUSED_ROUNDINGS = (
    (floored_quotient, (0.7, 0.1), "FloorToInt"),
    (truncated_quotient, (0.7, 0.1), "TruncToInt"),
    (ceiling_of_a_quotient, (0.7, 0.1), "CeilToInt"),
    (rounded_quotient, (0.7, 0.1), "RoundToInt"),
    (truncated_quotient_plus_one, (0.7, 0.1), "TruncToInt"),
    (floor_of_an_int_times_a_float, (0.7, 100000), "FloorToInt"),
    (nearest_integer_of_a_float, (1.4999999999,), "RoundToInt"),
    (floor_of_an_int_quotient_plus_one, (2**24 + 1, 1), "FloorToInt"),
)


# Float arguments to round to one and two decimal places: ten times the
# float32 0.85 is 8.5 in float32, a tie the number itself is not.
DECIMAL_ARGUMENTS = (0.85, 1.25, 0.72, -3.37, 0.25, 2.675, 0.001, 123.456)


def rounded_to_a_decimal(x: torch.Tensor, s: float) -> torch.Tensor:
    """``round(s, n)``: to one and two places, to a place no float32 has a
    digit at, and to one far above every float32."""
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] + round(s, 1)
        out[1, tile] = x[tile] + round(s, 2)
        out[2, tile] = x[tile] + round(s, 400)
        out[3, tile] = x[tile] + round(s, -400)
    return out


def rounded_to_a_decimal_in_python(x: torch.Tensor, s: float) -> torch.Tensor:
    """Python's decimals of the float32 the kernel reads."""
    s = torch.tensor(s, dtype=torch.float32).item()
    rows = [round(s, 1), round(s, 2), round(s, 400), round(s, -400)]
    return torch.tensor(rows, dtype=x.dtype, device=x.device)[:, None] + x


def min_of_float_scalars(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + min(s, r)
    return out


def max_of_a_float_and_an_int(x: torch.Tensor, s: float, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + max(s, n)
    return out


def floor_of_a_min_of_float_scalars(
    x: torch.Tensor, s: float, r: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.floor(min(s, r))
    return out


def min_and_max_of_int_scalars(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + min(n, m) + max(n, 5)
    return out


def truncated_int_quotient(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.trunc(n / m)
    return out


def truncated_float_remainder(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + math.trunc(s % r)
    return out


# Include negative divisors, ties and integer operands which cannot first
# be rounded to fp32 or even to fp64 without changing the quotient.
QUOTIENT_ARGUMENTS = (
    (-7, 3),
    (7, -3),
    (7, 3),
    (3, 2),
    (-5, 2),
    (2**24 + 1, 1),
    (2**31 - 1, 1),
    (2**54 - 1, 2),
    (2**53 + 1, 3),
    (2**53, 2**53 + 1),
)


def integer_quotient_readers(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """Each integer conversion, and a double consumer of the same quotient."""
    out = torch.empty((13, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        q = n / m
        out[0, tile] = x[tile] * q
        out[1, tile] = math.floor(n / m)
        out[2, tile] = math.ceil(q)
        out[3, tile] = math.trunc(n / m)
        out[4, tile] = torch.sym_int(q)
        out[5, tile] = int(n / m)
        out[6, tile] = round(q)
        out[7, tile] = (n / m + 9007199254740992.0) - 9007199254740992.0
        out[8, tile] = n // m
        out[9, tile] = q > 16777216
        out[10, tile] = math.floor(q) + 1
        out[11, tile] = float(q)
        out[12, tile] = bool(q - 3.5)
    return out


def integer_quotient_readers_in_python(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    q = n / m
    values = [
        q,
        math.floor(q),
        math.ceil(q),
        math.trunc(q),
        int(q),
        int(q),
        round(q),
        (q + 9007199254740992.0) - 9007199254740992.0,
        n // m,
        q > 16777216,
        math.floor(q) + 1,
        float(q),
        bool(q - 3.5),
    ]
    result = (
        torch.tensor(values, dtype=x.dtype, device=x.device)[:, None]
        .expand(-1, x.size(0))
        .clone()
    )
    result[0] *= x
    return result


def float_divmod_readers(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    out = torch.empty((5, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = s // 0.1
        out[1, tile] = s // r
        out[2, tile] = math.floor(s / r)
        out[3, tile] = math.trunc(s % r)
        out[4, tile] = torch.sym_int(s % r)
    return out


def float_divmod_readers_in_python(x: torch.Tensor, s: float, r: float) -> torch.Tensor:
    values = [s // 0.1, s // r, math.floor(s / r), math.trunc(s % r), int(s % r)]
    return torch.tensor(values, dtype=x.dtype, device=x.device)[:, None].expand(
        -1, x.size(0)
    )


def compare_quotient(
    x: torch.Tensor, n: int, m: int, s: float, r: float
) -> torch.Tensor:
    out = torch.empty((5, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = n / m == s
        out[1, tile] = n / m == 7 / 3
        out[2, tile] = math.floor(n / m - s)
        out[3, tile] = n / m == s / r
        out[4, tile] = n / m == s / r
    return out


def negative_block_quotient(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((6, x.size(0)), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = x[tile] + int((-tile.block_size) / 3)
        out[1, tile] = x[tile] + int((-tile.block_size - 1) / 3)
        out[2, tile] = x[tile] + int((tile.block_size - 9) / 3)
        out[3, tile] = x[tile] + int(-abs(9 - tile.block_size) / 3)
        out[4, tile] = x[tile] + int(-max(tile.block_size + 1, 3) / 3)
        out[5, tile] = x[tile] + int((-(tile.block_size**2) - 1) / 3)
    return out


def conditional_quotient(x: torch.Tensor, n: int, m: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[0] > 0:
            out[tile] = x[tile] + math.trunc(n / m)
        else:
            out[tile] = x[tile]
    return out
