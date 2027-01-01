"""A number that CuTe converts to a 16-bit dtype: a tunable as a scalar
operand or as a fill's value, and a fill's literal, read by a 16-bit operation
that is computed in fp32.

A tunable is a constant of the config: a ``cutlass.Constexpr`` parameter of
the kernel, a Python number when the kernel is traced.  The DSL converts a
number by giving it the type and keeping its double, so the conversion to
the 16-bit dtype and back that an operation computed in fp32 makes of its
operands read the double, where eager rounds a scalar operand to the
tensor's dtype (``torch.fmod(x_fp16, 0.7)`` divides by 0.7001953125).  The
backend rounds the number when the kernel is traced, where it converts it to
the dtype: as an operand and as the value of a fill.  The kernel's first
statements round the tunable, by a Python function that the trace calls,
and bind the number once, before the loops, so each use stays the
conversion of a name, and the number is a value of the kernel and no Python
number that the DSL folds.  The host function and the kernel's parameters
are those of a kernel that rounds nothing.  A fill's literal
(``torch.full_like(x, 0.7)``) is such a number too, and is written rounded.

The tests read generated code, bound on the CPU;
``test_cute_scalar_float_operands.py`` holds the GPU check against eager.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import struct
from types import SimpleNamespace
import warnings

import pytest
import torch

import helion
from helion._compiler.cute import handler_ops
from helion._compiler.cute.dtypes import constant_bits
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import power_expression
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated source"),
]


def _by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], e)
    return out


def _by_fills_of_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.fmod(u, torch.full_like(u, e))
        out[1, tile] = torch.fmod(u, hl.full([tile], e, dtype=x.dtype))
    return out


def _by_fills_of_a_literal(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.fmod(u, torch.full_like(u, 0.7))
        out[1, tile] = torch.fmod(u, hl.full([tile], 0.7, dtype=x.dtype))
        # Every float dtype holds 0.5 and 3.
        out[2, tile] = torch.fmod(u, torch.full_like(u, 0.5))
        out[3, tile] = torch.fmod(u, torch.full_like(u, 3))
    return out


def _fill_near_a_tie(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        # 1 + 2**-11 + 2**-40.
        out[tile] = torch.full_like(x[tile], 1.0004882812509095)
    return out


def _lanes_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for lane in hl.static_range(8):
            acc = acc + torch.fmod(x[tile, lane], e).to(torch.float32)
        out[tile] = acc
    return out


def _fragment_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[batch, :, :] = torch.fmod(u, e)
    return out


def _fragment_by_fills(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = torch.fmod(u, torch.full_like(u, 0.7))
        out[1, batch, :, :] = torch.fmod(u, torch.full_like(u, e))
    return out


def _by_an_argument(x: torch.Tensor, e: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], e)
    return out


def _stored_scalars(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        out[0, tile] = 0.7
        # 1 + 2**-11 + 2**-40.
        out[1, tile] = 1.0004882812509095
        # Every float dtype holds 0.5 and 3.
        out[2, tile] = 0.5
        out[3, tile] = 3
        out[4, tile] = e
    return out


def _named_as_the_rounded_constant(
    x: torch.Tensor, e_fp16: float
) -> tuple[torch.Tensor, float]:
    out = torch.empty_like(x)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], e)
    return out, e_fp16


def _by_a_tunable_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
        u = x[tile]
        out[0, tile] = torch.fmod(u, e)
        out[1, tile] = torch.fmod(u, e * 3)
        out[2, tile] = torch.fmod(u, torch.full_like(u, e))
        out[3, tile] = torch.fmod(u, hl.full([tile], e, dtype=x.dtype))
        out[4, tile] = e
    return out


def _interpolated_by_a_tunable(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.lerp(x[tile], y[tile], e)
    return out


def _by_a_block_size(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = tile.block_size
        out[1, tile] = x[tile] + torch.full_like(x[tile], tile.block_size)
    return out


def _by_ints_past_a_double(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.full_like(u, 2**62 + 2**38 + 1)
        out[1, tile] = torch.full_like(u, 2**62 + 2**54 + 2**38 + 1)
        out[2, tile] = torch.full_like(u, 2**63 + 2**39 + 1)
        out[3, tile] = torch.full_like(u, e)
        out[4, tile] = 2**62 + 2**38 + 1
        # A double holds this one: in fp32 it is the middle of two bf16
        # numbers.
        out[5, tile] = torch.full_like(u, 2**30 + 2**22 + 1)
    return out


def _by_an_int_tunable(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    flags = torch.empty([x.size(0)], dtype=torch.bool, device=x.device)
    e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = u + e
        out[1, tile] = u * e
        out[2, tile] = e
        flags[tile] = u == e
    return out, flags


def _by_an_int_tunable_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
        u = x[tile]
        out[0, tile] = u + e
        out[1, tile] = u * e
    return out


def _masked_integer_constants(x: torch.Tensor) -> torch.Tensor:
    e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    h = e + 1
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = u.masked_fill(u > 0, e)
        out[1, tile] = u.masked_fill(u < 0, h)
        out[2, tile] = u.masked_fill(u == 0, 2**62 + 2**38 + 1)
        out[3, tile] = u * (2**31 + 129)
        out[4, tile] = u.masked_fill(u > 1, e + 2)
    return out


def test_masked_fill_keeps_the_integer_until_conversion() -> None:
    body = _body(_masked_integer_constants, torch.empty(64))
    for name in ("e", "h"):
        assert _bound_in_the_kernel(f"{name}_fp32", torch.float32, name) in body
        assert f" = cutlass.Float32({name}_fp32)" in body
    assert " + 0.0" not in body
    assert body.count(f"cutlass.Float32({float(2**62 + 2**39)!r})") == 2
    assert f" = {float(2**31 + 256)!r}" in body


def test_masked_fill_rounds_the_integer_with_fp8_inputs() -> None:
    def apply(x):
        e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
        out = torch.empty_like(x, dtype=torch.float32)
        for tile in hl.tile(x.size(0)):
            u = x[tile].float()
            out[tile] = u.masked_fill(u > 0, e)
        return out

    body = _body(apply, torch.empty(64, dtype=torch.float8_e4m3fn))
    assert _bound_in_the_kernel("e_fp32", torch.float32) in body, body
    assert "cutlass.Float32(e_fp32)" in body


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_integer_literal_is_rounded_before_16_bit_arithmetic(
    dtype: torch.dtype,
) -> None:
    def apply(x):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + (2**31 + 129)
        return out

    # CUDA reads the scalar in fp32. For bf16 x = -2**31, the result
    # is 256, whereas a double addition would leave 129.
    with cuda_metadata_trace():
        body = _body(apply, torch.empty(64, dtype=dtype))
    assert f" = {float(2**31 + 256)!r}" in body, body
    assert str(2**31 + 129) not in body


def _a_fill_compared_and_widened(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    flags = torch.empty([x.size(0)], dtype=torch.bool, device=x.device)
    wide = torch.empty([x.size(0)], dtype=torch.float64, device=x.device)
    e = hl.register_tunable("tiny", EnumFragment((-0.0, 0.5)))
    for tile in hl.tile(x.size(0)):
        w = torch.full_like(x[tile], e)
        flags[tile] = w == 0.0
        wide[tile] = w.double()
    return flags, wide


def _zeros_and_infinities(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = -1e-46
        out[1, tile] = torch.copysign(u, torch.full_like(u, -1e-46))
        out[2, tile] = u / torch.where(u > 0, u, 1e39)
        out[3, tile] = u / torch.scalar_tensor(1e39, dtype=x.dtype, device=x.device)
        out[4, tile] = 1.0 / torch.full_like(u, 1e-46)
        out[5, tile] = torch.sign(torch.full_like(u, -0.0))
    return out


def _numbers_divided_by_a_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        z = hl.register_tunable("z", EnumFragment((0.0, 2.0)))
        out[0, tile] = 1.0 / torch.full_like(u, 0.0)
        out[1, tile] = 1.0 / torch.full_like(u, z)
        out[2, tile] = torch.full_like(u, 1.0) % hl.zeros([tile], dtype=x.dtype)
        out[3, tile] = 1.0 / (torch.full_like(u, 1.0) - 1.0)
        out[4, tile] = 1.0 / -torch.zeros_like(u)
        # The device's operations, as they were.
        out[5, tile] = u / torch.full_like(u, 0.0)
        out[6, tile] = torch.zeros_like(u) + u
        out[7, tile] = torch.full_like(u, 1.0) / torch.full_like(u, 4.0)
    return out


def _zeros_behind_an_operation(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty([14, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # A conversion, a copy and a view of the zero.
        out[0, tile] = 1.0 / torch.zeros_like(u).double().to(x.dtype)
        out[1, tile] = 1.0 / (-torch.zeros_like(u)).clone()
        out[2, tile] = torch.full_like(u, 1.0) % torch.zeros_like(u).view(-1)
        # A power of it, and the reciprocal that a power's lowering takes.
        out[3, tile] = 1.0 / (torch.zeros_like(u) ** 2)
        out[4, tile] = torch.zeros_like(u) ** -1
        out[5, tile] = torch.zeros_like(u) ** p
        # ``abs``, a comparison, a remainder, an integer.
        out[6, tile] = 1.0 / torch.abs(-torch.zeros_like(u))
        out[7, tile] = 1.0 / torch.sign(torch.zeros_like(u))
        out[8, tile] = 1.0 / torch.fmod(-torch.zeros_like(u), torch.full_like(u, 1.0))
        out[9, tile] = 1.0 / torch.zeros_like(u, dtype=torch.int32)
        out[10, tile] = 1.0 / torch.full_like(u, 0.4).to(torch.int32)
        # A quotient of numbers inside an operation that reads the tensor.
        out[11, tile] = torch.addcdiv(u, torch.full_like(u, 1.0), torch.zeros_like(u))
        # The device's operations, as they were.
        out[12, tile] = u / torch.zeros_like(u).clone()
        out[13, tile] = 1.0 / (torch.full_like(u, 4.0).double() ** 2).to(x.dtype)
    return out


def _integers_behind_a_division(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Divisors that are no zero to the DSL: its integers stay integers
        # (2**53 + 1 is odd), it converts an integer beside a float ahead of
        # a comparison (equal here), and an Int32 product wraps (2**30 * 6
        # is -2**31, whose remainder by 3 is 1).
        big = torch.full_like(u, 2**53 + 1, dtype=torch.int64)
        out[0, tile] = 1.0 / torch.fmod(big, 2).float()
        doubled = torch.full_like(u, 2.0**53, dtype=torch.float32)
        out[1, tile] = 1.0 / (doubled == 2**53 + 1).float()
        wrapped = torch.full_like(u, 2**30, dtype=torch.int32) * 6
        out[2, tile] = 1.0 / torch.remainder(wrapped, 3).float()
        out[3, tile] = 1.0 / (-torch.full_like(u, -(2**31), dtype=torch.int32)).float()
        # Zeros to it: a remainder, the int32 minimum's by -1, and sums that
        # wrap to zero in an 8-bit dtype.
        out[4, tile] = 1.0 / torch.fmod(torch.full_like(u, 6, dtype=torch.int64), 3)
        smallest = torch.full_like(u, -(2**31), dtype=torch.int32)
        out[5, tile] = 1.0 / torch.fmod(smallest, -1).float()
        out[6, tile] = 1.0 / (torch.full_like(u, 200, dtype=torch.uint8) + 56).float()
        out[7, tile] = 1.0 / (torch.full_like(u, 127, dtype=torch.int8) + 1 + 128)
    return out


def _remainders_of_two_numbers(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([14, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Python's remainder has the divisor's sign, the device's the
        # dividend's: 0.5 and -1.5, -0.5 and 1.5, 2 and -1.
        out[0, tile] = torch.fmod(torch.full_like(u, -7.5), 2.0)
        out[1, tile] = torch.fmod(torch.full_like(u, 7.5), torch.full_like(u, -2.0))
        sevens = torch.full_like(u, -7, dtype=torch.int64)
        out[2, tile] = torch.fmod(sevens, 3)
        # The truncating division and ``torch.remainder`` are written
        # with the remainder: -2 (Python's remainder gave -3) and 0.5.
        out[3, tile] = torch.div(sevens, 3, rounding_mode="trunc")
        out[4, tile] = torch.remainder(torch.full_like(u, -7.5), 2.0)
        # A zero remainder has the dividend's sign: -0.0 for -6.0 by 3.0.
        out[5, tile] = torch.fmod(torch.full_like(u, -6.0), 3.0)
        # Operands of one sign, and a tensor's elements, whose ``%`` is the
        # device's.
        out[6, tile] = torch.fmod(torch.full_like(u, 7.5), 2.0)
        out[7, tile] = torch.fmod(u, 2.0)
        # A dividend far below a divisor of the other sign: Python's
        # remainder is the divisor (their sum, rounded), the device's the
        # dividend, and ``torch.remainder``'s the divisor.
        small = torch.full_like(u, -1e-30)
        out[8, tile] = torch.fmod(small, 1.0)
        out[9, tile] = torch.remainder(small, 1.0)
        # Operands that no binary float holds: fp32's -0.1 by 3.0, and
        # ``torch.remainder``'s one sum in fp32.
        tenth = torch.full_like(u, -0.1)
        out[10, tile] = torch.fmod(tenth, 3.0)
        out[11, tile] = torch.remainder(tenth, 3.0)
        # A 0-dim fp64 tensor does not promote the fp32 fill: eager rounds
        # it to fp32, where 1.0 + 2**-24 is 1.0 and the remainder a zero
        # (in fp64 it is 1.0).  An fp64 fill does promote it.
        beside_one = torch.full(
            (), 1.0 + 2.0**-24, dtype=torch.float64, device=x.device
        )
        out[12, tile] = torch.fmod(torch.full_like(u, 1.0), beside_one)
        wide = torch.full_like(u, 1.0 + 2.0**-24, dtype=torch.float64)
        out[13, tile] = torch.fmod(torch.full_like(u, 1.0), wide)
    return out


def _results_of_number_operations(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([4, x.size(0)], dtype=torch.float32, device=x.device)
    wide = torch.empty([2, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # fp16's 0.7001953125 times 3.0 is 2.1005859375, which fp16 rounds
        # to 2.1015625; with fp16's 0.300048828125 it sums to
        # 1.000244140625, fp16's 1.0; its reciprocal is fp16's 1.427734375.
        half = torch.full_like(u, 0.7, dtype=torch.float16)
        out[0, tile] = (half * 3.0).float()
        out[1, tile] = (half + torch.full_like(u, 0.3, dtype=torch.float16)).float()
        out[2, tile] = (1.0 / half).float()
        # A tensor's elements are the device's to round.
        out[3, tile] = (u.half() * 3.0).float()
        # fp32's 0.7 times fp32's 0.3 (the number is rounded beside the
        # fill), rounded to fp32; and the difference with 5.3 before the
        # product reads it.
        single = torch.full_like(u, 0.7)
        wide[0, tile] = (single * 0.3).double()
        wide[1, tile] = ((single - 5.3) * 3.0).double()
    return out, wide


def _sixteen_bit_results_at_a_midpoint(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Each fp32 result is the midpoint of two fp16 numbers, and the
        # result in doubles is beside it: the product with an fp32 number
        # (1 + 2**-11 - 2**-21), the product with a number that fp32 rounds
        # (to 7500.5478515625), and the quotient, a product with the number's
        # fp32 reciprocal.
        near = torch.full_like(u, 1.0009765625, dtype=torch.float16)
        out[0, tile] = (near * 1.0004878044128418).float()
        small = torch.full_like(u, 0.08062744140625, dtype=torch.float16)
        out[1, tile] = (small * 7500.54765625).float()
        part = torch.full_like(u, 74.375, dtype=torch.float16)
        out[2, tile] = (part / 3.916084051132202).float()
        # A conversion: the double is beside the midpoint that its fp32
        # number is.
        beside = torch.full_like(u, 3.6865234076976776, dtype=torch.float64)
        out[3, tile] = beside.half().float()
    return out


def _powers_of_a_number(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([5, x.size(0)], dtype=torch.float32, device=x.device)
    wide = torch.empty([3, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Eager multiplies these rows out, each product rounded in the
        # dtype: bf16's 4.3125 squared is 18.625 and that times 4.3125 is
        # 80.5; bf16's 3.703125 squared is 13.6875, whose reciprocal is
        # 0.0732421875; fp32's 1.7 by two fp32 products.
        out[0, tile] = (torch.full_like(u, 4.3, dtype=torch.bfloat16) ** 3).float()
        out[1, tile] = (torch.full_like(u, 3.7, dtype=torch.bfloat16) ** -2).float()
        out[2, tile] = torch.full_like(u, 1.7) ** 3
        # Any other integer is eager's ``pow``, rounded once, which the
        # device computes: bf16's 5.3125 to the fourth is 796.0, where the
        # square of its square is 800.0.
        brain = torch.full_like(u, 5.3, dtype=torch.bfloat16)
        out[3, tile] = (brain**4).float()
        # A tensor's elements are the device's to multiply.
        out[4, tile] = (u.to(torch.bfloat16) ** 3).float()
        # The row of -0.5 is the reciprocal square root's kernel, which the
        # compiler would compute for a constant, as 1 / sqrt(x).
        wide[0, tile] = torch.full_like(u, 5.3, dtype=torch.float64) ** -0.5
        wide[1, tile] = (torch.full_like(u, 5.3) ** -0.5).double()
        wide[2, tile] = torch.rsqrt(torch.full_like(u, 5.3, dtype=torch.float64))
    return out, wide


def _products_with_a_root_of_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # One expression of numbers: the root, the product with it, and
        # the sum that reads the root's fill.
        base = torch.full_like(u, 5.3)
        out[0, tile] = (base**-0.5) * 3.0
        out[1, tile] = base + 0.3
        # Another expression, and a 16-bit root.
        out[2, tile] = torch.full_like(u, 0.7) * 0.3
        brain = torch.full_like(u, 5.3, dtype=torch.bfloat16)
        out[3, tile] = (brain**-0.5).float()
    return out


def _a_root_in_a_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # One expression of numbers in two graphs: the fill ahead of the
        # branch, the root and the product in the branch's graph.
        base = torch.full_like(u, 0.7)
        if tile.begin < 32:
            out[0, tile] = (base**-0.5) * 3.0
        else:
            out[0, tile] = u
        # A fill that a branch reads with no root.
        other = torch.full_like(u, 0.7)
        if tile.begin < 32:
            out[1, tile] = other * 0.3
        else:
            out[1, tile] = u
    return out


def _a_root_in_a_nested_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        # The fill stands in the outer loop's graph and the root two graphs
        # in, in a branch of the inner loop.
        base = torch.full([], 0.7, dtype=x.dtype, device=x.device)
        for inner in hl.tile(x.size(1)):
            cell = x[tile, inner]
            if inner.begin < 32:
                out[tile, inner] = ((base**-0.5) * torch.ones_like(cell)) * 3.0
            else:
                out[tile, inner] = cell
    return out


def _numbers_beside_a_value(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        # The mean of a tile is a value of the kernel, and so is a function
        # of a fill, which the DSL does not compute itself.
        mean_sq = torch.mean(row * row, dim=-1, keepdim=True)
        root = torch.sqrt(torch.full_like(mean_sq, 2.0))
        out[tile, :] = row * torch.rsqrt(mean_sq + 1e-6) + root * 0.3
    return out


def _a_fill_that_its_sums_share(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        doubled = torch.full_like(x[tile], 0.75)
        shared = torch.full_like(x[tile], 0.75)
        for _ in hl.static_range(30):
            # One name read twice in the text, and one node read by two.
            doubled = doubled + doubled
            shared = (shared + shared) + (shared - 1.0)
        out[tile] = doubled + shared
    return out


def _numbers_that_stay_the_hosts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wide = torch.empty([2, x.size(0)], dtype=torch.float64, device=x.device)
    whole = torch.empty([1, x.size(0)], dtype=torch.int32, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Functions of a constant, which the compiler computes itself.
        wide[0, tile] = torch.rsqrt(torch.full_like(u, 5.3, dtype=torch.float64))
        wide[1, tile] = torch.exp(torch.full_like(u, 5.3, dtype=torch.float64))
        # A float that int32 does not hold.
        whole[0, tile] = torch.full_like(u, 1e30).to(torch.int32)
    return wide, whole


def _fills_converted_to_a_16_bit_dtype(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    halves = torch.empty([3, x.size(0)], dtype=torch.float16, device=x.device)
    brains = torch.empty([1, x.size(0)], dtype=torch.bfloat16, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The fill is the DSL's constant, whose conversion would keep the
        # double: 0.7, where fp16 holds 0.7001953125 and bf16 0.69921875.
        fill = torch.full_like(u, 0.7)
        halves[0, tile] = 1.0 / fill.half()
        halves[1, tile] = 1.0 / torch.full_like(u, 0.7, dtype=torch.float64).half()
        brains[0, tile] = 1.0 / fill.to(torch.bfloat16)
        # A tensor's elements are the device's to convert.
        halves[2, tile] = 1.0 / u.half()
    return halves, brains


def _zero_fills_and_an_inner_loop(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([3, m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        one = torch.full_like(x[tile_m, 0], 1.0)
        zero = torch.zeros_like(x[tile_m, 0])
        total = hl.zeros([tile_m], dtype=x.dtype)
        count = hl.zeros([tile_m], dtype=x.dtype)
        read = torch.zeros_like(x[tile_m, 0])
        for tile_n in hl.tile(n):
            total = total + x[tile_m, tile_n].sum(-1)
            # ``count`` is a fill of zero in the kernel's text up to here,
            # and what the loop carries from here on.
            read = read + one / (count + 1.0) + 1.0 / zero
            count = count + 2.0
        out[0, tile_m] = total / count
        out[1, tile_m] = one / count
        out[2, tile_m] = read
    return out


def _zero_fill_that_a_later_loop_assigns(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([2, m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        zero = torch.zeros_like(x[tile_m, 0])
        read = torch.zeros_like(x[tile_m, 0])
        for _first in hl.tile(n):
            # The loop reads the fill: the loop below assigns the name.
            read = read + 1.0 / zero
        for _second in hl.tile(n):
            zero = zero + 2.0
        out[0, tile_m] = read
        out[1, tile_m] = 1.0 / zero
    return out


def _fragment_truncated_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    n = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = torch.div(u, e, rounding_mode="trunc")
        out[1, batch, :, :] = torch.div(u, n, rounding_mode="trunc")
        out[2, batch, :, :] = torch.fmod(u, e)
    return out


def _fragment_int_operands(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    n = hl.register_tunable("big", EnumFragment((2**31 + 129, 3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = n - u
        out[1, batch, :, :] = u + n
        out[2, batch, :, :] = torch.sub(u, n)
    return out


def _fragment_stored_scalars(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("scale", EnumFragment((0.7, 1.3)))
    n = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = e
        out[1, batch, :, :] = n
        out[2, batch, :, :] = 2**62 + 2**38 + 1
        # A statement over the elements makes the loop a computed fragment.
        out[3, batch, :, :] = u + 1.0
    return out


def _in_tiles_that_the_host_sizes(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    out = torch.empty_like(x)
    foo = hl.register_tunable("foo", PowerOfTwoFragment(16, 256))
    low = min(foo, 100)
    for tile in hl.tile([n], block_size=[min(foo, 128)]):
        out[tile] = x[tile] * low
    return out


def _truncated_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, 1.3)))
    n = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.div(u, e, rounding_mode="trunc")
        out[1, tile] = torch.div(u, n, rounding_mode="trunc")
        out[2, tile] = torch.div(u, torch.full_like(u, e), rounding_mode="trunc")
    return out


_ROUNDS = "_cute_constant_bits("
_IMPORT = (
    "from helion._compiler.cute.dtypes import constant_bits as _cute_constant_bits\n"
)


def _bound_in_the_kernel(name: str, dtype: torch.dtype, constant: str = "e") -> str:
    """The kernel's statement that binds ``name`` to the tunable
    ``constant``, rounded to ``dtype`` while the kernel is traced: the bits
    of the result, an fp32 number, bit-cast."""
    bits = f"{_ROUNDS}{constant}, {str(dtype).removeprefix('torch.')!r})"
    return f"    {name} = cutlass.Int32({bits}).bitcast(cutlass.Float32)\n"


def _code(fn: object, *args: object) -> str:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


def _body(fn: object, *args: object) -> str:
    return kernel_body(_code(fn, *args))


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_tunable_is_rounded_to_the_16_bit_dtype(
    dtype: torch.dtype, narrow: str
) -> None:
    name = "e_fp16" if dtype == torch.float16 else "e_bf16"
    code = _code(_by_a_tunable, torch.empty(64, dtype=dtype))
    # The host function and the kernel's parameters are those of a kernel
    # that rounds nothing: the kernel takes the tunable, and no call of it
    # computes anything for the conversion.
    assert "    e = 0.7\n" in code
    assert "_launcher(_helion__by_a_tunable, (2,), x, out, e, " in code
    assert "def _helion__by_a_tunable(x, out, e: cutlass.Constexpr):" in code
    assert code.count(_ROUNDS) == 1
    assert _IMPORT in code
    # The kernel rounds the number first, once, while it is traced, and
    # converts the name where the number is read.
    body = kernel_body(code)
    bound = _bound_in_the_kernel(name, dtype)
    assert body.count(bound) == 1
    assert body.index(bound) < body.index("thread_idx")
    assert body.count(".bitcast(") == 1
    assert f"v_1 = cutlass.{narrow}({name})" in body
    assert "v_2 = cutlass.Float32(v_1)" in body
    assert "torch." not in body
    # A fill with the tunable is such a conversion too, of torch.full_like
    # and of hl.full: the one bound name serves both.
    code = _code(_by_fills_of_a_tunable, torch.empty(64, dtype=dtype))
    assert code.count(_ROUNDS) == 1
    body = kernel_body(code)
    assert body.count(bound) == 1
    assert body.count(f" = cutlass.{narrow}({name})") == 2
    assert f"cutlass.{narrow}(e)" not in body


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_fill_literal_is_rounded_to_the_16_bit_dtype(
    dtype: torch.dtype, narrow: str
) -> None:
    body = _body(_by_fills_of_a_literal, torch.empty(64, dtype=dtype))
    held = torch.tensor(0.7, dtype=dtype).item()
    assert held != 0.7
    assert body.count(f" = cutlass.{narrow}({held!r})") == 2
    assert f"cutlass.{narrow}(0.7)" not in body
    # A literal that the dtype holds is written as it was, an integer too.
    assert f" = cutlass.{narrow}(0.5)" in body
    assert f" = cutlass.{narrow}(3)" in body


def test_a_fill_literal_is_rounded_as_eager_rounds_it() -> None:
    """The kernel's text holds the number that eager's fill holds, whatever
    the installed torch's conversion is.  This literal is just above the
    middle of two fp16 numbers, by less than fp32 tells: one rounding of
    the double goes up (1.0009765625), and a conversion through fp32, which
    older torch versions make, meets the middle and goes to the even
    neighbor (1.0)."""
    literal = 1.0 + 2.0**-11 + 2.0**-40
    assert repr(literal) == "1.0004882812509095"
    held = torch.full([2], literal, dtype=torch.float16)[0].item()
    assert held in (1.0, 1.0009765625)
    body = _body(_fill_near_a_tie, torch.empty(64, dtype=torch.float16))
    assert f" = cutlass.Float16({held!r})" in body
    assert "1.0004882812509095" not in body


def test_an_argument_and_an_fp32_operation_keep_their_conversion() -> None:
    """An argument of the kernel is a value of the DSL, which converts it
    when the kernel runs, and an fp32 operation converts a tunable once.
    So does an fp32 store, which no operation reads wider or folds: its
    literal and its tunable keep the DSL's conversion."""
    narrow = _code(_by_an_argument, torch.empty(64, dtype=torch.float16), 0.7)
    assert "v_1 = cutlass.Float16(e)" in narrow
    assert "_cute_constant_bits" not in narrow
    assert "_cute_constant_bits" not in _code(_by_a_tunable, torch.empty(64))
    code = _code(_stored_scalars, torch.empty(64))
    assert "_cute_constant_bits" not in code
    stores = [line for line in code.splitlines() if ".store(" in line]
    assert [line.rsplit(".store(", 1)[1] for line in stores] == [
        "cutlass.Float32(0.7))",
        "cutlass.Float32(1.0004882812509095))",
        "cutlass.Float32(0.5))",
        "cutlass.Float32(3))",
        "cutlass.Float32(e))",
    ]


def test_an_fp32_fill_holds_the_fp32_number() -> None:
    """A fill is a tensor of its dtype.  The DSL folds arithmetic on a
    fill's number in Python doubles (``1.0 - cutlass.Float32(1.7)`` is
    ``Float32(-0.7)``), and an fp64 operation reads the double, so an fp32
    fill is rounded as a 16-bit one is: a literal when the kernel is
    compiled, a tunable when it is traced.  ``torch.lerp`` fills a
    tensor with a scalar weight and takes ``1 - weight`` of it.  An fp64
    fill holds the Python number."""
    x = torch.empty(64)
    code = _code(_by_fills_of_a_tunable, x)
    rounded = _bound_in_the_kernel("e_fp32", torch.float32)
    assert rounded in code
    assert kernel_body(code).count(" = cutlass.Float32(e_fp32)") == 2
    body = _body(_by_fills_of_a_literal, x)
    held = torch.tensor(0.7).item()
    assert held != 0.7
    assert body.count(f" = cutlass.Float32({held!r})") == 2
    assert " = cutlass.Float32(0.5)" in body
    assert " = cutlass.Float32(3)" in body
    code = _code(_interpolated_by_a_tunable, x, x)
    assert rounded in code
    body = kernel_body(code)
    assert " = cutlass.Float32(e_fp32)" in body
    assert "cutlass.Float32(e)" not in body
    # The computed fragment's fills, of a literal and of a tunable.
    body = _body(_fragment_by_fills, torch.empty([3, 16, 16]))
    assert f" = cutlass.Float32({held!r})" in body
    assert " = cutlass.Float32(e_fp32)" in body
    wide = torch.empty(64, dtype=torch.float64)
    assert "_cute_constant_bits" not in _code(_by_fills_of_a_tunable, wide)
    assert " = cutlass.Float64(0.7)" in _body(_by_fills_of_a_literal, wide)


def test_a_lane_loop_by_a_tunable_keeps_its_vector_load() -> None:
    """The passes that merge the loads of a lane loop prove its statements
    pure from the calls they know.  The conversion of the rounded tunable is
    the conversion of a name, as the tunable's was, and the bit-cast that
    binds the name stands before the loops: the eight loads are one vector
    load, as without the rounding."""
    body = _body(_lanes_by_a_tunable, torch.empty([1024, 8], dtype=torch.float16))
    bound = _bound_in_the_kernel("e_fp16", torch.float16)
    assert body.count(bound) == 1
    assert body.index(bound) < body.index(".load(")
    assert body.count(_ROUNDS) == 1
    assert body.count(" = cutlass.Float16(e_fp16)") == 8
    assert body.count(".load(") == 1
    assert body.count("ir.VectorType") == 1


def test_a_fill_literal_is_rounded_under_a_cuda_default_device() -> None:
    """The literal is rounded on the CPU and outside the compiler's fake
    tensor mode: under a CUDA default device a tensor made while the kernel
    is compiled is a fake one, whose value is a symbol."""
    x = torch.empty(64, dtype=torch.float16)
    with torch.device("cuda:0"):
        body = _body(_by_fills_of_a_literal, x)
    assert body.count(" = cutlass.Float16(0.7001953125)") == 2


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_computed_fragment_rounds_its_scalars(
    dtype: torch.dtype, narrow: str
) -> None:
    """A statement over whole dimensions is lowered by the computed
    fragment, which converts a scalar operand and a fill's value itself."""
    name = "e_fp16" if dtype == torch.float16 else "e_bf16"
    x = torch.empty([3, 16, 16], dtype=dtype)
    held = torch.tensor(0.7, dtype=dtype).item()
    body = _body(_fragment_by_a_tunable, x)
    assert f" = cutlass.{narrow}({name})" in body
    assert f"cutlass.{narrow}(e)" not in body
    body = _body(_fragment_by_fills, x)
    assert f" = cutlass.{narrow}({held!r})" in body
    assert f" = cutlass.{narrow}({name})" in body
    assert f"cutlass.{narrow}(0.7)" not in body
    assert f"cutlass.{narrow}(e)" not in body


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_stored_scalar_is_rounded_as_a_fills_is(
    dtype: torch.dtype, narrow: str
) -> None:
    """``out[tile] = 0.7`` converts its scalar as a fill converts its value:
    a literal is written as eager stores it, and a tunable is the name that
    the kernel binds to the rounded number."""
    name = "e_fp16" if dtype == torch.float16 else "e_bf16"
    code = _code(_stored_scalars, torch.empty(64, dtype=dtype))
    held = torch.tensor(0.7, dtype=dtype).item()
    near_a_tie = torch.full([2], 1.0004882812509095, dtype=dtype)[0].item()
    stores = [line for line in code.splitlines() if ".store(" in line]
    assert [line.rsplit(".store(", 1)[1] for line in stores] == [
        f"cutlass.{narrow}({held!r}))",
        f"cutlass.{narrow}({near_a_tie!r}))",
        f"cutlass.{narrow}(0.5))",
        f"cutlass.{narrow}(3))",
        f"cutlass.{narrow}({name}))",
    ]
    assert _bound_in_the_kernel(name, dtype) in code


def test_the_rounded_constants_name_is_new_to_the_users_function() -> None:
    """The kernel binds the rounded constant to a name of its own.  A name
    that the user's function has, an argument here, is not it."""
    x = torch.empty(64, dtype=torch.float16)
    code = _code(_named_as_the_rounded_constant, x, 123.0)
    assert "    e_fp16 = " not in code
    assert code.rstrip().endswith("    return (out, e_fp16)")
    body = kernel_body(code)
    assert _bound_in_the_kernel("e_fp16_1", torch.float16) in body
    assert "v_1 = cutlass.Float16(e_fp16_1)" in body


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_tunable_of_the_device_loop_is_rounded_as_a_literal_is(
    dtype: torch.dtype, narrow: str
) -> None:
    """A tunable registered in the device loop is the config's number in
    the kernel's text, known when the kernel is compiled.  It is written as
    a tensor of the dtype holds it wherever it is converted: an operand,
    which a pointwise operation first loads into a name, a number computed
    from it, the two fills and a store.  The host function rounds nothing."""
    code = _code(_by_a_tunable_of_the_loop, torch.empty(64, dtype=dtype))
    assert "torch.mul" not in code
    assert "def _helion__by_a_tunable_of_the_loop(x, out):" in code
    body = kernel_body(code)
    held = torch.tensor(0.7, dtype=dtype).item()
    tripled = torch.tensor(0.7 * 3, dtype=dtype).item()
    assert body.count(f"cutlass.{narrow}({held!r})") == 4
    assert body.count(f"cutlass.{narrow}({tripled!r})") == 1
    assert "0.7)" not in body
    assert "2.0999999999999996)" not in body


def test_a_block_size_keeps_the_conversion_of_its_name() -> None:
    """A block size is a constant that the host code writes as a number,
    known when the kernel is compiled, and a 16-bit dtype holds it: its
    store and its fill convert the name, with no argument or host statement
    of their own."""
    for dtype, narrow in ((torch.float16, "Float16"), (torch.bfloat16, "BFloat16")):
        code = _code(_by_a_block_size, torch.empty(64, dtype=dtype))
        assert "torch.mul" not in code
        assert "def _helion__by_a_block_size(out, x):" in code
        assert kernel_body(code).count(f"cutlass.{narrow}(_BLOCK_SIZE_0)") == 2


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.float16, "Float16"), (torch.bfloat16, "BFloat16")],
    ids=["float16", "bfloat16"],
)
def test_a_literal_that_rounds_to_a_zero_or_an_infinity(
    dtype: torch.dtype, narrow: str
) -> None:
    """-1e-46 rounds to a negative zero, which the DSL's constants do not
    tell from the positive one: it is written as the backend writes that
    zero, by its bits.  1e39 is beyond the dtype's range: eager's
    ``torch.where`` and ``torch.scalar_tensor`` hold an infinity, and so
    does the kernel's text, for an operation that reads the value in fp32.
    So are the zero that 1e-46 rounds to and the infinity: values of the
    kernel, where the DSL would fold ``1.0 / 0.0`` in Python, which
    raises.  A fill of the literal -0.0, which the dtype holds, is written
    by its bits as well: as a constant of the DSL it gave its sign to the
    0.0 that ``torch.sign`` computes from it."""
    body = _body(_zeros_and_infinities, torch.empty(64, dtype=dtype))

    def written(bits: int) -> str:
        return f"cutlass.{narrow}(cutlass.Int32({bits}).bitcast(cutlass.Float32))"

    assert body.count(written(-(2**31))) == 3
    assert body.count(written(0x7F800000)) == 2
    assert body.count(written(0)) == 1
    assert "-0.0" not in body
    assert "1e-46" not in body
    assert "float(" not in body
    assert "1e+39" not in body


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
def test_numbers_are_divided_by_a_zero_on_the_device(dtype: torch.dtype) -> None:
    """A fill of a number that its dtype holds is the DSL's constant, and
    the DSL computes a division or a remainder of two numbers itself when
    it traces the kernel, in Python, which raises for a zero divisor:
    ``1.0 / torch.full_like(x, 0.0)`` did not compile.  Such a divisor is
    written by its bits where the division reads it, a value of the kernel:
    a zero that is a literal, a tunable of the loop, ``hl.zeros`` or
    computed from fills, with its sign.  The fills keep their text, and so
    do the operations that compiled: a tensor's elements by a fill of
    zero, a sum with one, and the quotient of two other numbers."""
    body = _body(_numbers_divided_by_a_zero, torch.empty(64, dtype=dtype))
    zero = "cutlass.Int32(0).bitcast(cutlass.Float32)"
    negative = "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
    assert body.count(f" / {zero}\n") == 3
    assert body.count(f" % {zero}\n") == 1
    # The negation's result is a number too, -0.0, written by its bits where
    # the negation computes it (``number_result_in_dtype``): the division
    # reads that value.
    (negated,) = re.findall(
        rf"^ +(\w+) = cutlass\.B?Float\d+\({re.escape(negative)}\)$", body, re.MULTILINE
    )
    assert re.search(rf"^ +v_\d+ = v_\d+ / {negated}$", body, re.MULTILINE)
    assert body.count(".bitcast(") == 5
    assert re.search(r"^ +v_\d+ = u / full_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = full_\d+ \+ u$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = full_\d+ / full_\d+$", body, re.MULTILINE)


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    ids=["fp16", "bf16", "fp32", "fp64"],
)
def test_a_zero_behind_an_operation_is_divided_by_on_the_device(
    dtype: torch.dtype,
) -> None:
    """The DSL computes more than a quotient of two fills itself when it
    traces the kernel: a conversion, a copy or a view of a number, a power
    of one that multiplies or divides, its ``abs``, a comparison
    (``torch.sign``), a remainder and an integer are numbers to it too, and
    a division of numbers by such a zero raised as the plain one did.  The
    zero is written by its bits there as well, with its sign: the sign of
    ``fmod(-0.0, 1.0)`` is the dividend's.  A power by a scalar divides in
    the reciprocal rows of its own table, whatever its exponent is, and
    ``torch.addcdiv`` its second tensor by its third beside a tensor of the
    kernel.  A quotient that an fp64 operation reads is an fp64 value."""
    body = _body(_zeros_behind_an_operation, torch.empty(64, dtype=dtype), 2.0)
    zero = "cutlass.Int32(0).bitcast(cutlass.Float32)"
    negative = "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
    # Eager's CPU kernel has no table for an fp16 power by a scalar value
    # (``_only_pow``), and the kernel bound here no reciprocal rows.
    table = 0 if dtype == torch.float16 else 2
    # A negation's result at fp16, bf16 or fp32 is -0.0 by its bits where
    # the negation computes it (the result of an operation of numbers is
    # written as its dtype holds it): its ``abs`` is then the device's, and
    # the quotient by that divides by a value.  An fp64 constant holds every
    # number, and the division writes its zero.
    narrow = dtype != torch.float64
    assert body.count(zero) == 9 + table - narrow
    assert body.count(negative) == 2 + narrow
    assert body.count(".bitcast(") == 11 + table
    assert len(re.findall(rf" % (?:cutlass\.Float64\()?{re.escape(zero)}", body)) == 1
    # The two quotients by an integer zero are fp32's, the default dtype.
    wide = 9 + table if dtype == torch.float64 else 0
    assert body.count("cutlass.Float64(cutlass.Int32(") == wide
    # The operations that compiled keep their text: a tensor's elements by
    # the zero, and the quotient by a power that is no zero.
    assert re.search(r"^ +v_\d+ = u / full_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = v_\d+ / v_\d+$", body, re.MULTILINE)


def test_an_integer_that_is_no_zero_to_the_dsl_is_divided_by_as_it_is() -> None:
    """The zero that the device divides by stands for a divisor that is
    zero to the DSL, with the types that the DSL gives its constants: an
    Int64 remainder is an integer's (2**53 + 1 is odd; its double is even),
    an integer beside a float is compared as a float, and an Int32 product
    wraps.  Those quotients keep their text.  A remainder that is zero and
    a sum that wraps to zero are divided by on the device."""
    body = _body(_integers_behind_a_division, torch.empty(64))
    zero = "cutlass.Int32(0).bitcast(cutlass.Float32)"
    assert body.count(zero) == body.count(".bitcast(") == 4
    quotients = re.findall(r"^ +v_\d+ = v_\d+ / (.*)$", body, re.MULTILINE)
    assert [divisor == zero for divisor in quotients] == [False] * 4 + [True] * 4


# One text an operation of the reader and a kind of operands: Python
# numbers and the DSL's constants of each width and signedness, at the values
# where Python's arithmetic on the numbers alone is another one (past 2**53,
# at a type's bounds, operands of two signs).
_TRACED_TEXTS = [
    "cutlass.Int64(9007199254740993) % 2",
    "cutlass.Int64(9007199254740993) % cutlass.Int64(2)",
    "cutlass.Int64(-7) % 3",
    "cutlass.Int64(-7) // 2",
    "cutlass.Int32(1073741824) * 6",
    "(cutlass.Int32(1073741824) * 6) % 3",
    "cutlass.Int32(-2147483648) % -1",
    "-cutlass.Int32(-2147483648)",
    "abs(cutlass.Int32(-2147483648))",
    "-cutlass.Uint8(1)",
    "cutlass.Uint8(200) + cutlass.Uint8(56)",
    "cutlass.Uint8(200) + cutlass.Int8(100)",
    "cutlass.Uint32(5) - cutlass.Int32(7)",
    "cutlass.Int32(7) - cutlass.Uint64(9)",
    "cutlass.Int8(127) + cutlass.Int8(1) + cutlass.Int8(-128)",
    "cutlass.Int64(9223372036854775807) + 1",
    "cutlass.Int8(300)",
    "cutlass.Uint8(-1)",
    "cutlass.Int32(cutlass.Int64(4294967301))",
    "cutlass.Int32(3.7)",
    "cutlass.Int32(-3.7)",
    "cutlass.Int32(1) << 33",
    "cutlass.Int32(-8) >> 1",
    "cutlass.Int32(5) & cutlass.Int64(9007199254740993)",
    "cutlass.Int64(9007199254740993) == cutlass.Float64(9007199254740992.0)",
    "operator.eq(cutlass.Float32(9007199254740992.0), 9007199254740993)",
    "9007199254740993 == 9007199254740992.0",
    "cutlass.Int64(9007199254740993) - cutlass.Float64(9007199254740992.0)",
    "cutlass.Int64(9007199254740993) / cutlass.Int64(3)",
    "cutlass.Int64(7) / 2",
    "cutlass.Float32(cutlass.Int64(9007199254740993))",
    "cutlass.Int64(cutlass.Float32(9007199254740993))",
    "cutlass.Float32(0.1) + cutlass.Float32(0.2)",
    "cutlass.Float16(0.7) + cutlass.BFloat16(0.1)",
    "cutlass.Float32(-7.5) % cutlass.Float32(2.0)",
    "cutlass.Float32(-0.0) % cutlass.Float32(1.0)",
    "cutlass.Float32(0.0) % -1.0",
    "-(cutlass.Float32(-6.0) % 3.0)",
    "cutlass.Float32(-7.5) // 2.0",
    "cutlass.Int32(-7) % cutlass.Float32(2.5)",
    "2.5 % cutlass.Int32(2)",
    "3 - cutlass.Int32(5)",
    "cutlass.Boolean(True) + cutlass.Boolean(True)",
    "cutlass.Boolean(True) + 1",
    "cutlass.Boolean(True) & cutlass.Boolean(False)",
    "cutlass.Boolean(True) / cutlass.Boolean(True)",
    "cutlass.Boolean(0.5)",
    "abs(cutlass.Boolean(True))",
    "cutlass.Uint64(18446744073709551615) > cutlass.Int64(-1)",
    "_cute_python_mod(-7, 3)",
    "_cute_python_mod(cutlass.Uint8(7), cutlass.Uint8(3))",
    # No number: Python or the DSL raises, or the DSL builds code (the
    # helper's remainder in a signed type, which an Int32 beside a Uint8 is).
    "_cute_python_mod(cutlass.Uint8(7), 3)",
    "cutlass.Uint64(18446744073709551615) + cutlass.Int64(1)",
    "cutlass.Int64(4611686018427387904) * 4",
    "cutlass.Int32(7) << -3",
    "cutlass.Int64(7) % 0",
    "cutlass.Float32(1.0) / cutlass.Float32(0.0)",
    "-cutlass.Boolean(True)",
    "~cutlass.Int32(-1)",
    "_cute_python_mod(cutlass.Int64(-7), cutlass.Int64(3))",
    "_cute_python_mod(cutlass.Float32(7.0), 3)",
]


def test_the_reader_has_the_number_that_the_dsl_computes() -> None:
    """``traced_number`` reads the kernel's text for the number that the DSL
    computes itself when it traces the kernel.  Each text is evaluated by
    the DSL here, whose constant holds that number, and read: the two are
    the same number, or the DSL has none (it raises, or builds the kernel's
    code) and neither has the reader."""
    cutlass = pytest.importorskip("cutlass")
    from helion._compiler.cute.handler_ops import traced_number
    from helion._compiler.cute.integer_helpers import python_mod

    scope = {"cutlass": cutlass, "operator": operator, "_cute_python_mod": python_mod}
    numbers = 0
    for text in _TRACED_TEXTS:
        read = traced_number(ast.parse(text, mode="eval").body, None)  # type: ignore[arg-type]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                computed = eval(text, scope)
        except Exception:
            assert read is None, text
            continue
        payload = getattr(computed, "value", computed)
        assert isinstance(payload, (bool, int, float)), text
        numbers += 1
        assert read == payload, text
        assert isinstance(read, float) == isinstance(payload, float), text
        assert math.copysign(1.0, read) == math.copysign(1.0, payload), text
    assert numbers == 51


def test_a_remainder_of_two_numbers_is_written_as_the_devices() -> None:
    """``%`` is the device's remainder for values of the kernel, C's, with
    the dividend's sign.  Of two numbers the DSL computes Python's, with the
    divisor's, on the doubles of its constants.  A remainder of two floats
    is written as its number: ``fmod`` of the operands as fp32 holds them,
    which is exact, and for ``torch.remainder`` the one sum that it adds, in
    fp32; a negative zero by its bits.  No text of Python's ``%`` gives
    these: it adds the divisor to a remainder of the other sign and rounds
    the sum.  Of two integers, which do not round, the text subtracts the
    divisor.  A tensor's elements keep the plain ``%``."""
    body = _body(_remainders_of_two_numbers, torch.empty(64))
    negative_zero = r"cutlass\.Int32\(-2147483648\)\.bitcast\(cutlass\.Float32\)"
    numbers = re.findall(
        rf"^ +v_\d+ = cutlass\.Float32\((-?[\d.e+-]+|{negative_zero})\)$",
        body,
        re.MULTILINE,
    )
    expected = [
        (torch.fmod, -7.5, 2.0),
        (torch.fmod, 7.5, -2.0),
        (torch.remainder, -7.5, 2.0),
        (torch.fmod, -6.0, 3.0),
        (torch.fmod, 7.5, 2.0),
        (torch.fmod, -1e-30, 1.0),
        (torch.remainder, -1e-30, 1.0),
        (torch.fmod, -0.1, 3.0),
        (torch.remainder, -0.1, 3.0),
    ]
    # Eager's numbers, of fp32 tensors.
    eager = [
        fn(torch.full((1,), a), torch.full((1,), b)).item() for fn, a, b in expected
    ]
    assert eager == [
        -1.5,
        1.5,
        0.5,
        0.0,
        1.5,
        -1.0000000031710769e-30,
        1.0,
        -0.10000000149011612,
        2.9000000953674316,
    ]
    assert math.copysign(1.0, eager[3]) == -1.0
    assert numbers[3] == "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
    written = [float(text) for text in numbers[:3] + numbers[4:9]]
    assert written == eager[:3] + eager[4:]
    # A 0-dim fp64 tensor does not promote the fp32 fill: the node computes
    # in fp32 (``division_dtype``), the conversion of 1.0 + 2**-24 is fp32's
    # 1.0 and the remainder a zero.  Beside an fp64 fill the node computes
    # in fp64, and the remainder is 1.0.
    assert numbers[9:] == ["1.0", "0.0"]
    assert re.search(r"^ +v_\d+ = cutlass\.Float64\(1\.0\)$", body, re.MULTILINE)
    one = torch.full((1,), 1.0)
    beside_one = torch.full((), 1.0 + 2.0**-24, dtype=torch.float64)
    assert torch.fmod(one, beside_one).item() == 0.0
    assert torch.fmod(one, beside_one.reshape(1)).item() == 1.0
    # Python's remainder of the small dividend is the divisor, and less the
    # divisor a zero.
    assert -1e-30 % 1.0 == 1.0
    remainders = re.findall(r"^ +v_\d+ = (.* % .*)$", body, re.MULTILINE)
    shapes = [re.sub(r"\b[A-Za-z_]\w*\b", "n", text) for text in remainders]
    # The two of the integer -7 by 3, and the tensor's.
    assert shapes == ["n % n - n", "n % n - n", "n % n"]
    cutlass = pytest.importorskip("cutlass")
    assert (cutlass.Int64(-7) % 3 - 3).value == -1
    assert torch.fmod(torch.full((1,), -7), 3).item() == -1


def test_the_result_of_an_operation_of_numbers_is_its_dtypes_number() -> None:
    """The DSL computes an operation of numbers alone in doubles, and its
    constant keeps the double under any float type: a 16-bit or fp32 result
    was rounded where a store read it, and a conversion, another operation
    or a wider dtype read the double.  The result of a pointwise operation
    that reads numbers alone is written as its dtype holds it, also where
    no cast stands behind it (a sum of two fills), and a float that it
    reads as an fp32 operand is fp32's number.  A tensor's elements are the
    device's to compute."""
    body = _body(_results_of_number_operations, torch.empty(64))
    results = dict(
        re.findall(r"^ +(mul|add|reciprocal|sub) = (.*)$", body, re.MULTILINE)
    )
    half = torch.full((1,), 0.7, dtype=torch.float16)
    third = torch.full((1,), 0.3, dtype=torch.float16)
    assert results["mul"] == f"cutlass.Float16({(half * 3.0).item()})"
    assert results["add"] == f"cutlass.Float16({(half + third).item()})"
    assert results["reciprocal"] == f"cutlass.Float16({(1.0 / half).item()})"
    assert ((half * 3.0).item(), (half + third).item()) == (2.1015625, 1.0)
    assert re.search(r"^ +mul_\d+ = cutlass\.Float16\(v_\d+\)$", body, re.MULTILINE)
    single = torch.full((1,), 0.7)
    assert f" = {torch.tensor(0.3).item()}\n" in body
    assert f" = cutlass.Float32({(single * 0.3).item()})\n" in body
    assert results["sub"] == f"cutlass.Float32({(single - 5.3).item()})"


def test_a_16_bit_result_of_numbers_is_computed_in_fp32() -> None:
    """Eager's CUDA kernels compute a 16-bit sum, difference, product or
    quotient with a number in fp32, read the number in fp32 (a quotient
    multiplies by its fp32 reciprocal) and convert the fp32 result: two
    roundings.  The DSL computes numbers in doubles, and one rounding of
    that double is another number where the fp32 result is a midpoint of
    two numbers of the dtype.  So the number is written as fp32 holds it
    and the result is rounded through fp32. A conversion follows the
    installed torch's cast from the source dtype."""
    with cpu_render_target(fake_device_sm_count=148):
        body = _body(_sixteen_bit_results_at_a_midpoint, torch.empty(64))
    results = re.findall(r"^ +(?:mul|mul_1|div) = (.*)$", body, re.MULTILINE)
    assert results == [
        "cutlass.Float16(1.001953125)",
        "cutlass.Float16(605.0)",
        "cutlass.Float16(19.0)",
    ]
    # A single rounding of each double gives the lower neighbor. Use
    # binary16 directly since older torch casts doubles through fp32.
    near, small, part = 1.0009765625, 0.08062744140625, 74.375
    for double, held in (
        (near * 1.0004878044128418, 1.0009765625),
        (small * 7500.54765625, 604.5),
        (part / 3.916084051132202, 18.984375),
    ):
        assert struct.unpack("e", struct.pack("e", double))[0] == held
    # The numbers: fp32's 7500.54765625, and the fp32 reciprocal.
    assert " = 7500.5478515625\n" in body
    reciprocal = (1.0 / torch.tensor(3.916084051132202)).item()
    assert f" = {reciprocal}\n" in body
    assert reciprocal != 1.0 / 3.916084051132202
    # The conversion: 3.685546875 from the double, 3.6875 through fp32.
    beside = torch.tensor(3.6865234076976776, dtype=torch.float64)
    assert struct.unpack("e", struct.pack("e", beside.item()))[0] == 3.685546875
    assert beside.float().half().item() == 3.6875
    converted = beside.half().item()
    assert converted in (3.685546875, 3.6875)
    assert f" = cutlass.Float16({converted!r})\n" in body


def test_a_power_of_a_number_multiplies_as_eager_does() -> None:
    """A power that eager multiplies out (``x ** 2``, ``x ** 3``,
    ``x ** -2``) is several of eager's operations in one node, each product
    rounded in the dtype.  The DSL multiplies its constants in doubles and
    the node's result is rounded once, so each product of such a row of a
    number is written as the dtype holds it; a conversion between two steps
    would write the double.  Any other integer power is eager's ``pow``,
    which the device computes, in fp32 for a 16-bit base, rounded once: no
    products.  A tensor's elements are the device's to multiply."""
    body = _body(_powers_of_a_number, torch.empty(64))
    brain = torch.full((1,), 4.3, dtype=torch.bfloat16)
    square, cube = (brain * brain).item(), (brain**3).item()
    assert (square, cube) == (18.625, 80.5)
    assert (brain.double() ** 3).to(torch.bfloat16).item() == 80.0
    assert f" = cutlass.BFloat16({square})\n" in body
    assert f" = cutlass.BFloat16({cube})\n" in body
    other = torch.full((1,), 3.7, dtype=torch.bfloat16)
    square, power = (other * other).item(), (other**-2).item()
    assert (square, power) == (13.6875, 0.0732421875)
    assert (other.double() ** -2).to(torch.bfloat16).item() == 0.07275390625
    assert f" = cutlass.BFloat16({square})\n" in body
    assert f" = cutlass.BFloat16({power})\n" in body
    single = torch.full((1,), 1.7)
    square, cube = (single * single).item(), (single**3).item()
    assert cube == 4.913000106811523
    assert (single.double() ** 3).float().item() == 4.913000583648682
    assert f" = cutlass.Float32({square})\n" in body
    assert f" = cutlass.Float32({cube})\n" in body
    # The fourth power: the device's ``pow`` of the base in fp32, converted
    # to the dtype (796.0 in eager; the square of the square is 800.0).
    brain = torch.full((1,), 5.3, dtype=torch.bfloat16)
    assert (brain**4).item() == 796.0
    assert ((brain * brain) * (brain * brain)).item() == 800.0
    assert not re.search(r"^ +v_\d+ = brain \* brain$", body, re.MULTILINE)
    widened = re.search(r"^ +(v_\d+) = cutlass\.Float32\(brain\)$", body, re.MULTILINE)
    assert widened is not None
    power = re.search(
        rf"^ +(v_\d+) = (cutlass\.Float32\({widened.group(1)}\) \*\* .*)$",
        body,
        re.MULTILINE,
    )
    assert power is not None
    exponent = re.search(r"\(cutlass\.Float32\((v_\d+)\) \+", power.group(2))
    assert exponent is not None
    assert power.group(2) == power_expression(widened.group(1), exponent.group(1))
    assert f" = cutlass.BFloat16({power.group(1)})\n" in body
    # The tensor's elements: products of values.
    assert len(re.findall(r"^ +v_\d+ = v_\d+ \* v_\d+$", body, re.MULTILINE)) == 2


def test_an_expression_with_the_reciprocal_root_of_a_number_keeps_its_doubles() -> None:
    """A power by -0.5 is the reciprocal square root's kernel,
    ``cute.math.rsqrt``, which the device computes for a value of the
    kernel.  Of an fp32 or fp64 constant the compiler computes it, on the
    host, as ``1 / sqrt(x)``, two roundings, and eager's fp32 root is the
    device's, which is not the nearest fp32: no statement gives eager's
    number.  So an expression of numbers with such a root is left as the
    DSL computes it, as it was: its fill keeps the double, the row is
    Python's power, and nothing of it is rounded before a store or a
    conversion reads it.  Another expression of the kernel is rounded as
    every operation of numbers is, and ``torch.rsqrt`` of a number stays
    the compiler's."""
    body = _body(_powers_of_a_number, torch.empty(64))
    assert (5.3**-0.5, 1.0 / math.sqrt(5.3)) == (
        0.43437224276306935,
        0.4343722427630694,
    )
    # The fp32 fill of the root's expression keeps 5.3, and both rows are
    # the power's two statements.
    single = torch.tensor(5.3).item()
    assert single == 5.300000190734863
    assert re.search(r"^ +full_\d+ = cutlass\.Float32\(5\.3\)$", body, re.MULTILINE)
    assert f"cutlass.Float32({single})" not in body
    assert len(re.findall(r"^ +v_\d+ = -0\.5$", body, re.MULTILINE)) == 2
    powers = re.findall(r"^ +v_\d+ = full_\d+ \*\* v_\d+$", body, re.MULTILINE)
    assert len(powers) == 2
    # No root is written as a number.
    for root in (5.3**-0.5, single**-0.5, torch.tensor(single**-0.5).item()):
        assert f"({root})" not in body
    # The fills of the other expressions are rounded as before.
    assert " = cutlass.BFloat16(5.3125)\n" in body
    assert f" = cutlass.Float32({torch.tensor(1.7).item()})\n" in body
    assert body.count("cute.math.rsqrt(") == 1


def test_a_product_with_the_reciprocal_root_of_a_number_is_the_doubles() -> None:
    """``(torch.full_like(x, 5.3) ** -0.5) * 3.0``: with the root as the
    nearest fp32 the fp32 product was 1.303116798400879, an ulp above
    eager's 1.3031166791915894, which the doubles' product is when the
    store rounds it.  The whole expression is left to the DSL: no fill, no
    operand and no result of it is rounded, a fill that it shares with
    another operation included."""
    body = _body(_products_with_a_root_of_a_number, torch.empty(64))
    eager = 1.3031166791915894
    assert torch.tensor(5.3**-0.5 * 3.0).item() == eager
    nearest = torch.tensor(torch.tensor(5.3).item() ** -0.5)
    assert (nearest * 3.0).item() == 1.303116798400879
    assert f"({eager})" not in body
    assert "(1.303116798400879)" not in body
    # The expression: the fill's double, the power, the product, and the
    # sum that reads the same fill; 0.3 stays the double beside it.
    assert re.search(r"^ +base = cutlass\.Float32\(5\.3\)$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = base \*\* v_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = v_\d+ \* v_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = 0\.3$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = base \+ v_\d+$", body, re.MULTILINE)
    # Another expression of the kernel: its fill, its number and its result
    # are fp32's.
    other = torch.tensor(0.7)
    assert f" = cutlass.Float32({other.item()})\n" in body
    assert f" = {torch.tensor(0.3).item()}\n" in body
    assert f" = cutlass.Float32({(other * 0.3).item()})\n" in body
    # A 16-bit root is the device's.
    assert body.count("cute.math.rsqrt(") == 1


def test_a_root_of_a_number_keeps_the_fill_ahead_of_its_branch_or_loop() -> None:
    """The expression of a reciprocal root of a number does not end at a
    graph.  ``base = torch.full_like(u, 0.7)`` ahead of a branch whose arm
    stores ``(base ** -0.5) * 3.0``: the branch's graph holds the root and
    the product, and the fill stands in the loop's graph.  With the fill
    written as fp32's 0.699999988079071 and the branch left to the DSL, the
    doubles' product of that number was 3.585685968399048, where eager, and
    the doubles' product of 0.7, is 3.5856857299804688.  So the fill keeps
    its double too, through the argument of the branch's graph, and through
    a loop's and a branch's, two graphs out.  A fill that a branch reads
    with no root is rounded as every number is."""
    body = _body(_a_root_in_a_branch, torch.empty(64))
    single = torch.tensor(0.7).item()
    assert single == 0.699999988079071
    assert torch.tensor(0.7**-0.5 * 3.0).item() == 3.5856857299804688
    assert torch.tensor(single**-0.5 * 3.0).item() == 3.585685968399048
    # The root's fill keeps 0.7; its branch holds the power and the product.
    assert re.search(r"^ +base = cutlass\.Float32\(0\.7\)$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = base \*\* v_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = 3\.0$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = v_\d+ \* v_\d+$", body, re.MULTILINE)
    # The other fill, its number and its result in a branch are fp32's.
    other = torch.tensor(0.7)
    assert f"    other = cutlass.Float32({single})\n" in body
    assert f" = {torch.tensor(0.3).item()}\n" in body
    assert f" = cutlass.Float32({(other * 0.3).item()})\n" in body
    assert body.count(f"({single})") == 1
    # The fill in the outer loop's graph, the root in a branch of the inner
    # loop: the loop's copy of the fill is the fill.
    body = _body(_a_root_in_a_nested_loop, torch.empty(8, 64))
    assert re.search(r"^ +base = cutlass\.Float32\(0\.7\)$", body, re.MULTILINE)
    assert re.search(r"^ +base_copy_\d+ = base$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = base_copy_\d+ \*\* v_\d+$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = 3\.0$", body, re.MULTILINE)
    assert f"({single})" not in body


def test_a_number_beside_a_value_of_the_kernel_keeps_its_text() -> None:
    """Beside a value of the kernel the DSL converts a number to the value's
    type itself, so the number keeps its text: only a node whose inputs are
    all numbers in the kernel's text has its operands and result written as
    the dtype holds them.  The mean of a tile is a value though its node's
    own arguments are numbers (the reduction that it divides stands in a
    keyword's list), and so is a function of a fill, which the DSL does not
    compute."""
    body = _body(_numbers_beside_a_value, torch.empty(64, 32))
    assert re.search(r"^ +v_\d+ = 1e-06$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = 0\.3$", body, re.MULTILINE)
    assert f"{torch.tensor(1e-6).item()}" not in body
    assert f"{torch.tensor(0.3).item()}" not in body


def test_the_proofs_of_numbers_read_a_shared_value_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``doubled = doubled + doubled``, thirty times: every sum reads the
    name below it twice in the kernel's text, and its fp32 result is exact,
    so no step is written as a literal.  ``shared = (shared + shared) +
    (shared - 1.0)``: two nodes read the value below them.  The result of
    every pointwise node asks whether the node reads numbers alone and which
    number its text is: a walk of every path takes 2 ** 30 steps (the
    compiler hangs).  Each node and each name is read once: the steps are
    counted, so that a walk of paths fails here."""
    asked: list[object] = []
    read: list[str] = []
    a_number, bound_once = handler_ops._a_number_when_traced, handler_ops._bound_once

    def counted_node(value: object, device_function: object) -> bool:
        asked.append(value)
        assert len(asked) <= 5000, "the graph proof follows every path to a node"
        return a_number(value, device_function)  # pyrefly: ignore [bad-argument-type]

    def counted_name(name: str, device_function: object) -> ast.AST | None:
        read.append(name)
        assert len(read) <= 50000, "the text's fold follows every path to a name"
        return bound_once(name, device_function)  # pyrefly: ignore [bad-argument-type]

    monkeypatch.setattr(handler_ops, "_a_number_when_traced", counted_node)
    monkeypatch.setattr(handler_ops, "_bound_once", counted_name)
    body = _body(_a_fill_that_its_sums_share, torch.empty(64))
    # The thirty sums of one name, unrolled.
    doubles = re.findall(r"^ +\w+ = (\w+) \+ (\w+)$", body, re.MULTILINE)
    assert sum(a == b for a, b in doubles) >= 30
    assert asked
    assert read


def test_a_fill_converted_to_a_16_bit_dtype_is_the_dtypes_number() -> None:
    """``torch.full_like(x, 0.7).half()`` is the fill's constant to the
    DSL, whose ``Float16`` of it would keep the double: ``1.0 / `` it
    divided by 0.7, where eager divides by fp16's 0.7001953125.  The
    conversion of a pointwise operation that reads numbers alone is written
    as the number that the dtype holds; a tensor's elements keep the DSL's
    conversion, the device's."""
    body = _body(_fills_converted_to_a_16_bit_dtype, torch.empty(64))
    half = torch.full((1,), 0.7).half().item()
    brain = torch.full((1,), 0.7).to(torch.bfloat16).item()
    assert (half, brain) == (0.7001953125, 0.69921875)
    converted = re.findall(
        r"^ +v_\d+ = (cutlass\.B?Float16\(.*\))$", body, re.MULTILINE
    )
    assert converted == [
        f"cutlass.Float16({half})",
        f"cutlass.Float16({half})",
        f"cutlass.BFloat16({brain})",
        "cutlass.Float16(u)",
    ]


def test_an_operation_of_numbers_alone_is_pythons() -> None:
    """KNOWN_GAPS.md, cute-operations-of-numbers-alone-are-pythons: what no
    statement of the backend computes for numbers alone.  A ``cute.math``
    function of a constant is the compiler's to compute, on the host: the
    reciprocal square root as ``1 / sqrt(x)``, two roundings, where eager's
    is the device's.  A float fill beyond an integer dtype's range is the
    DSL's to convert."""
    body = _body(_numbers_that_stay_the_hosts, torch.empty(64))
    functions = re.findall(
        r"^ +v_\d+ = (cute\.math\.\w+)\((?:cutlass\.Float64\()?(\w+)\)+$",
        body,
        re.MULTILINE,
    )
    assert [name for name, _ in functions] == ["cute.math.rsqrt", "cute.math.exp"]
    for _, fill in functions:
        assert f"    {fill} = cutlass.Float64(5.3)\n" in body
    # The host's quotient, and the root that CUDA eager has for the fp64 5.3.
    assert (1.0 / math.sqrt(5.3), 5.3**-0.5) == (
        0.4343722427630694,
        0.43437224276306935,
    )
    (fill,) = re.findall(r"^ +v_\d+ = cutlass\.Int32\((\w+)\)$", body, re.MULTILINE)
    assert f"    {fill} = cutlass.Float32(1.0000000150474662e+30)\n" in body


def test_a_fill_that_a_loop_carries_is_no_number_to_divide_by() -> None:
    """``count = hl.zeros(...)`` ahead of a loop that adds to it is a fill
    of zero in the kernel's text, and after the loop, and inside it, the
    value that the loop carries: the divisor of ``total / count`` and of
    ``one / count`` is that value, and their text is as it was (as a zero
    it gave an infinity for every element).  The graph tells the two
    apart: the fill is the node itself, the carried value a node of the
    loop's.  A fill that the loop only reads is the number inside it too,
    and ``1.0 / zero`` there divides by the zero's bits."""
    body = _body(_zero_fills_and_an_inner_loop, torch.empty(64, 96))
    assert re.search(r"^ +v_\d+ = total / count$", body, re.MULTILINE)
    assert re.search(r"^ +v_\d+ = one / count$", body, re.MULTILINE)
    assert body.count(".bitcast(") == 1
    assert body.count(" / cutlass.Int32(0).bitcast(cutlass.Float32)\n") == 1


def test_a_fill_that_a_later_loop_assigns_is_the_number_in_a_loop_that_reads() -> None:
    """A second loop assigns the fill's name.  The first loop only reads
    the name: inside it the fill is the number, and ``1.0 / zero`` there
    divides by the zero's bits (the DSL would divide the two numbers
    itself, and raise).  Behind the second loop the name holds what that
    loop left, a value of the kernel, and its quotient keeps its text."""
    body = _body(_zero_fill_that_a_later_loop_assigns, torch.empty(64, 96))
    assert body.count(".bitcast(") == 1
    assert body.count(" / cutlass.Int32(0).bitcast(cutlass.Float32)\n") == 1
    assert re.search(r"^ +v_\d+ = v_\d+ / zero$", body, re.MULTILINE)


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["fp16", "bf16", "fp32"],
)
def test_the_traced_kernel_rounds_as_a_tensor_of_the_dtype_does(
    dtype: torch.dtype,
) -> None:
    """What the kernel's statement calls while it is traced returns the
    bits, an int32, of the number a tensor of the dtype holds: an infinity
    beyond its range, and a negative zero with its sign, which the Python
    number -0.0 does not keep in the DSL's constants."""
    name = str(dtype).removeprefix("torch.")
    assert _bound_in_the_kernel("e", dtype).count(f"{_ROUNDS}e, {name!r})") == 1

    def rounded(e: float) -> float:
        bits = constant_bits(e, name)
        assert type(bits) is int
        assert -(2**31) <= bits < 2**31
        return torch.tensor(bits, dtype=torch.int32).view(torch.float32).item()

    for e in (0.7, -1.3, 1e39, -1e39, 3, 0.0, 1e-46, True, -1e-46, -0.0):
        held = torch.tensor(e, dtype=dtype).item()
        assert rounded(e) == held
        assert math.copysign(1.0, rounded(e)) == math.copysign(1.0, held)
    assert math.copysign(1.0, rounded(-0.0)) == -1.0
    assert math.isnan(rounded(math.nan))
    # A float just above the middle of two fp16 numbers, and of two bf16
    # numbers, by less than fp32 tells: the number eager's fill holds,
    # which a conversion through fp32 is not in every torch version.
    for e in (1.0 + 2.0**-11 + 2.0**-40, 1.0 + 2.0**-8 + 2.0**-40):
        assert rounded(e) == torch.full((2,), e, dtype=dtype)[0].item()
    # An int is the number eager's fill of a tensor holds, read as an
    # integer scalar: one that a double does not hold (fp16 holds none of
    # them), and one that a double holds and that is the middle of two bf16
    # numbers in fp32.
    for e in _INTS_PAST_A_DOUBLE:
        if dtype == torch.float16:
            assert rounded(e) == math.copysign(math.inf, e)
        else:
            assert rounded(e) == torch.full((2,), e, dtype=dtype)[0].item()
    if dtype != torch.float16:
        within = 2**30 + 2**22 + 1
        assert rounded(within) == torch.full((2,), within, dtype=dtype)[0].item()


# 2**62 + 2**38 + 1 is 2**62 + 2**39 in fp32, and its double, 2**62 + 2**38,
# is the middle of two fp32 values: rounded once more it is 2**62.  The
# second is such a middle for bf16 once fp32 holds it, and only uint64
# holds the last.
_INTS_PAST_A_DOUBLE = (
    2**62 + 2**38 + 1,
    -(2**62 + 2**38 + 1),
    2**62 + 2**54 + 2**38 + 1,
    2**63 + 2**39 + 1,
)


@pytest.mark.parametrize(
    ("dtype", "narrow"),
    [(torch.bfloat16, "BFloat16"), (torch.float32, "Float32")],
    ids=["bf16", "fp32"],
)
def test_an_int_that_a_double_does_not_hold_is_rounded_once(
    dtype: torch.dtype, narrow: str
) -> None:
    """Eager reads an int as an integer scalar and rounds it once, where
    ``torch.tensor(n, dtype=...)`` and the DSL's cast of the number round
    its double.  A fill's literal is the number eager's fill holds, and the
    traced kernel computes a tunable's."""
    once = torch.full((2,), 2**62 + 2**38 + 1, dtype=torch.float32)[0].item()
    assert once == 2.0**62 + 2.0**39
    assert torch.tensor(2**62 + 2**38 + 1, dtype=torch.float32).item() == 2.0**62
    code = _code(_by_ints_past_a_double, torch.empty(64, dtype=dtype))
    body = kernel_body(code)
    literals = (
        2**62 + 2**38 + 1,
        2**62 + 2**54 + 2**38 + 1,
        2**63 + 2**39 + 1,
        2**30 + 2**22 + 1,
    )
    for literal in literals:
        held = torch.full((2,), literal, dtype=dtype)[0].item()
        assert f" = cutlass.{narrow}({held!r})" in body
        assert str(literal) not in body
    if dtype == torch.bfloat16:
        # Through fp32, as eager reads an integer scalar: the middle of two
        # bf16 numbers, which goes to the even one.
        assert " = cutlass.BFloat16(1073741824.0)" in body
    suffix = "bf16" if dtype == torch.bfloat16 else "fp32"
    assert _bound_in_the_kernel(f"e_{suffix}", dtype) in body
    assert f" = cutlass.{narrow}(e_{suffix})" in body
    # A direct store of such an int, an fp32 one too: the DSL's cast of a
    # Python int rounds its double.
    held = torch.full((2,), 2**62 + 2**38 + 1, dtype=dtype)[0].item()
    assert f".store(cutlass.{narrow}({held!r}))" in body


@pytest.mark.parametrize(
    ("dtype", "narrow", "suffix"),
    [
        (torch.float16, "Float16", "fp16"),
        (torch.bfloat16, "BFloat16", "bf16"),
        (torch.float32, "Float32", "fp32"),
    ],
    ids=["fp16", "bf16", "fp32"],
)
def test_an_int_tunable_is_rounded_as_an_integer_scalar(
    dtype: torch.dtype, narrow: str, suffix: str
) -> None:
    """An int constant of the config is a Python int when the kernel is
    traced, and the DSL's cast of it rounds its double.  Eager reads the
    int as an integer scalar: the kernel rounds it for an fp32 operand,
    comparison and store as well, and for the fp32 scalar that a 16-bit
    operation computes with.  The kernel takes the int itself, as a kernel
    that rounds nothing does."""
    code = _code(_by_an_int_tunable, torch.empty(64, dtype=dtype))
    body = kernel_body(code)
    signature = "def _helion__by_an_int_tunable(x, out, flags, e: cutlass.Constexpr):"
    assert signature in code
    assert "_launcher(_helion__by_an_int_tunable, (2,), x, out, flags, e, " in code
    assert _bound_in_the_kernel("e_fp32", torch.float32) in body
    assert "(e)" not in body
    if dtype == torch.float32:
        assert body.count("cutlass.Float32(e_fp32)") == 4
        assert code.count(_ROUNDS) == 1
    else:
        # The sum and the product are computed in fp32; the comparison and
        # the store convert to the tensor's dtype.
        assert body.count(" = cutlass.Float32(e_fp32)") == 2
        assert _bound_in_the_kernel(f"e_{suffix}", dtype) in body
        assert body.count(f"cutlass.{narrow}(e_{suffix})") == 2
        assert code.count(_ROUNDS) == 2
    # A float tunable in an fp32 operation is the DSL's to convert, and an
    # fp64 operation reads the int's double, as eager does.
    assert _ROUNDS not in _code(_by_a_tunable, torch.empty(64))
    wide = torch.empty(64, dtype=torch.float64)
    assert _ROUNDS not in _code(_by_an_int_tunable, wide)
    # Registered in the device loop, the int is a number of the kernel's
    # text: the scalar of a 16-bit operation is written rounded once.
    body = _body(_by_an_int_tunable_of_the_loop, torch.empty(64, dtype=dtype))
    once = torch.full((2,), 2**62 + 2**38 + 1, dtype=torch.float32)[0].item()
    assert body.count(f" = cutlass.Float32({once!r})") == 2
    assert str(2**62 + 2**38 + 1) not in body


@pytest.mark.parametrize(
    ("dtype", "narrow", "suffix"),
    [
        (torch.float16, "Float16", "fp16"),
        (torch.bfloat16, "BFloat16", "bf16"),
        (torch.float32, "Float32", "fp32"),
    ],
    ids=["fp16", "bf16", "fp32"],
)
def test_a_rounded_tunable_is_a_value_of_the_kernel(
    dtype: torch.dtype, narrow: str, suffix: str
) -> None:
    """The DSL folds arithmetic on a Python number when it traces the
    kernel, in doubles, and its constants do not tell -0.0 from 0.0.  A
    comparison of a fill with 0.0 and its fp64 widening read the bound
    name, a value that the kernel bit-casts: the kernel has no float
    constant of the tunable."""
    code = _code(_a_fill_compared_and_widened, torch.empty(64, dtype=dtype))
    name = f"e_{suffix}"
    signature = "def _helion__a_fill_compared_and_widened(flags, wide, e: "
    assert signature in code
    body = kernel_body(code)
    assert body.count(_bound_in_the_kernel(name, dtype)) == 1
    assert body.count(f"w = cutlass.{narrow}({name})") == 1
    assert "operator.eq(w, " in body
    assert "cutlass.Float64(w)" in body
    assert "(e)" not in body


@pytest.mark.parametrize(
    ("dtype", "narrow", "suffix"),
    [(torch.float16, "Float16", "fp16"), (torch.bfloat16, "BFloat16", "bf16")],
    ids=["float16", "bfloat16"],
)
def test_the_divisor_of_a_truncated_quotient_is_not_rounded_to_the_dtype(
    dtype: torch.dtype, narrow: str, suffix: str
) -> None:
    """Eager truncates the product of the tensor and the reciprocal of the
    scalar's fp32 number: the scalar that divides is no value of the 16-bit
    dtype.  A float tunable keeps the DSL's conversion there, which reads
    its double, and an int one is the fp32 number that eager reads.  A
    fill that divides is a tensor of the dtype.

    This is the text of a kernel bound for the CPU, as it is here.  Traced
    for a CUDA device, a truncating division of a 16-bit tensor by a tunable
    is one of fp32 operands whose truncated value is rounded once
    (``_truncates_a_host_scalar_division``): the float tunable divides there
    as ``cutlass.Float32(e)``."""
    code = _code(_truncated_by_a_tunable, torch.empty(64, dtype=dtype))
    body = kernel_body(code)
    division = "cute.math.div(cutlass.Float32(u), cutlass.Float32({}), "
    assert f"v_0 = cutlass.{narrow}(e)" in body
    assert division.format("v_0") in body
    assert "v_3 = cutlass.Float32(n_fp32)" in body
    assert division.format("v_3") in body
    assert _bound_in_the_kernel("n_fp32", torch.float32, constant="n") in body
    assert f"full = cutlass.{narrow}(e_{suffix})" in body
    assert body.count("cute.math.trunc(") == 3
    # A computed fragment converts its scalars itself, and reads the
    # divisor in the same way; the scalar of its remainder is rounded.
    body = _body(
        _fragment_truncated_by_a_tunable, torch.empty([3, 16, 16], dtype=dtype)
    )
    assert body.count(f" = cutlass.{narrow}(e)") == 1
    assert body.count(" = cutlass.Float32(n_fp32)") == 1
    assert body.count(f" = cutlass.{narrow}(e_{suffix})") == 1
    assert f"n_{suffix}" not in body
    assert body.count("cute.math.trunc(") == 2


@pytest.mark.parametrize(
    ("dtype", "narrow", "suffix"),
    [
        (torch.float16, "Float16", "fp16"),
        (torch.bfloat16, "BFloat16", "bf16"),
        (torch.float32, "Float32", "fp32"),
    ],
    ids=["float16", "bfloat16", "float32"],
)
def test_a_computed_fragment_converts_a_stored_scalar_and_an_int_operand(
    dtype: torch.dtype, narrow: str, suffix: str
) -> None:
    """A statement over whole dimensions stores a scalar, and reads an int
    beside a 16-bit tensor, as a tile's statement does.  The fragment wrote
    the store with the DSL's cast, which reads a number's double (an int
    past a double was another fp32 number), and handed the DSL the int
    operand itself, which then computed the 16-bit operation wider:
    ``n - u`` was 129.0 for ``u = 2**31`` and ``n = 2**31 + 129``, where
    eager, in fp32, has 256.0."""
    x = torch.empty([3, 16, 16], dtype=dtype)
    body = _body(_fragment_stored_scalars, x)
    stored = f".store(cutlass.{narrow}({{}}))"
    # A float tunable is the dtype's number; an fp32 store of a float is
    # read by nothing wider and keeps the DSL's cast.
    assert stored.format("e" if dtype == torch.float32 else f"e_{suffix}") in body
    # An int tunable and an int literal are integer scalars, rounded once.
    assert stored.format(f"n_{suffix}") in body
    assert _bound_in_the_kernel(f"n_{suffix}", dtype, constant="n") in body
    # What a tensor of the dtype holds of the int: an integer scalar,
    # converted in fp32 (an infinity in fp16).
    held = torch.tensor(2**62 + 2**38 + 1).to(torch.float32).to(dtype).item()
    literal = (
        "cutlass.Int32(2139095040).bitcast(cutlass.Float32)"
        if dtype == torch.float16
        else repr(held)
    )
    assert stored.format(literal) in body
    assert stored.format("n") not in body
    assert "4611686293305294849" not in body
    # A store through 16-byte packets converts the scalar of each lane the
    # same way.
    kernel = helion.kernel(
        _fragment_stored_scalars,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with cpu_target():
        bound = cpu_bind(kernel, (x,))
        config = bound.config_spec.default_config()
        config.config.update(cute_fragment_vector_io=True)
        packets = kernel_body(bound.to_code(config))
    lane = f"[1] = cutlass.{narrow}({{}})\n"
    assert lane.format(f"n_{suffix}") in packets
    assert lane.format(literal) in packets
    assert lane.format("n") not in packets
    # The int operand of a 16-bit operation is its fp32 number, cast before
    # the operation; an fp32 operation's is rounded by ``to_dtype`` already.
    body = _body(_fragment_int_operands, x)
    assert body.count(" = cutlass.Float32(n_fp32)") == 3
    assert _bound_in_the_kernel("n_fp32", torch.float32, constant="n") in body
    assert " - n\n" not in body
    assert " + n\n" not in body
    assert "n - " not in body.replace("fragment_", "")


def test_a_launch_axis_that_the_host_sizes_keeps_its_threads() -> None:
    """A launch axis whose size is a host value (a block size computed from
    a tunable) is launched with a thread an element only when no helper of
    the body combines threads.  The call that rounds a constant runs in the
    trace, and is no such helper: the kernel is launched as it is without
    the rounding."""
    code = _code(_in_tiles_that_the_host_sizes, torch.empty(1000))
    assert "    _BLOCK_SIZE_0 = min(128, foo)\n" in code
    assert "block=_cute_checked_block_dims((_BLOCK_SIZE_0, 1, 1))" in code
    body = kernel_body(code)
    assert _bound_in_the_kernel("low_fp32", torch.float32, constant="low") in body
    assert "cutlass.Float32(low_fp32)" in body


def test_loop_carried_grid_coordinate_is_not_a_traced_number() -> None:
    body = ast.parse("row = pid; pid = row + 1").body
    fn = SimpleNamespace(codegen=SimpleNamespace(statements_stack=[[], body]))
    row = ast.parse("row", mode="eval").body
    assert handler_ops.traced_number(row, fn) is None  # type: ignore[arg-type]
