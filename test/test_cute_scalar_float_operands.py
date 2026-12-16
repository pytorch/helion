"""A Python-float host scalar (a SymFloat such as ``1.0 / n``) in CuTe math.

The DSL types ``n + 0.0`` (an Int shape argument converted to float) as
Float64, so the scalar used to turn float32 tensor math into Float64: a loop
carry changed type (``TYPE_UNSTABLE_JOIN``) and comparisons ran in double.
Torch rounds such a scalar to the op's float32 math, and keeps it in double
for float64 math.

A tunable is a Python number when the DSL traces the kernel.  The DSL
converted it to a 16-bit type without rounding it, so a 16-bit operation that
is computed in fp32 read its double, where torch rounds a scalar operand, and
the value of a fill, to the tensor's dtype.  A fill's literal was converted
the same way.
"""

from __future__ import annotations

import math

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl


@helion.kernel(static_shapes=False, autotune_effort="none")
def scalar_carry(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        total = hl.zeros([], dtype=x.dtype)
        for _ in hl.tile(n, block_size=16):
            total = total + 1.0 / n
        out[tile_m] = x[tile_m, 0] + total
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def row_carry(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=x.dtype)
        for tile_n in hl.tile(n, block_size=16):
            acc = acc + x[tile_m, tile_n].sum(-1) * (1.0 / n) + 1.0 / (n + 3)
        out[tile_m] = acc
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def above_scalar(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = torch.where(
            x[tile_m, tile_n] > 1.0 / (n - 61), 1.0, 0.0
        ).to(x.dtype)
    return out


@helion.kernel(autotune_effort="none")
def modulus_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    # A value that the host computes from a tunable is a constant of the
    # config too, as is the product below.
    m = e + e
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.remainder(u, e)
        out[1, tile] = u % e
        out[2, tile] = torch.fmod(u, e)
        out[3, tile] = torch.fmod(u, m)
        out[4, tile] = torch.fmod(u, e * 3)
        # A fill with the tunable holds it as a tensor of the dtype does.
        out[5, tile] = torch.fmod(u, torch.full_like(u, e))
        out[6, tile] = torch.fmod(u, hl.full([tile], e, dtype=x.dtype))
    return out


@helion.kernel(autotune_effort="none")
def modulus_by_a_tunable_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        # Registered where the device loop runs, the tunable is the config's
        # number in the kernel's text.
        e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
        u = x[tile]
        out[0, tile] = torch.remainder(u, e)
        out[1, tile] = torch.fmod(u, e)
        out[2, tile] = torch.fmod(u, e * 3)
        out[3, tile] = torch.fmod(u, torch.full_like(u, e))
        out[4, tile] = torch.fmod(u, hl.full([tile], e, dtype=x.dtype))
        out[5, tile] = e
    return out


@helion.kernel(autotune_effort="none")
def zeros_infinities_and_a_block_size(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # 1e-46 rounds to a zero: a value of the kernel, which the DSL does
        # not divide by in Python.
        out[6, tile] = 1.0 / torch.full_like(u, 1e-46)
        # The sign of a zero is a positive zero, of a fill of -0.0 too.
        out[7, tile] = torch.sign(torch.full_like(u, -0.0))
        # -1e-46 rounds to a negative zero and 1e39 is beyond the range, in
        # every dtype here.
        out[0, tile] = -1e-46
        out[1, tile] = torch.copysign(u, torch.full_like(u, -1e-46))
        halves = torch.full_like(u, 2.0)
        out[2, tile] = u / torch.where(u > 0, halves, 1e39)
        out[3, tile] = u / torch.scalar_tensor(1e39, dtype=x.dtype, device=x.device)
        out[4, tile] = tile.block_size
        out[5, tile] = u + torch.full_like(u, tile.block_size)
    return out


@helion.kernel(autotune_effort="none")
def by_a_tunable_beyond_the_range(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    # 70000.0 is beyond fp16's range: the kernel rounds it, and its double,
    # to an infinity.
    e = hl.register_tunable("beyond", EnumFragment((70000.0, 0.5)))
    m = e + e
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.fmod(u, e)
        out[1, tile] = torch.fmod(u, m)
        out[2, tile] = torch.remainder(u, e)
        out[3, tile] = torch.where(u < e, u, -u)
    return out


@helion.kernel(autotune_effort="none")
def by_a_tunable_that_rounds_to_a_negative_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    # -1e-46 rounds to a negative zero in every dtype here.  The select's
    # 0.0 makes the kernel hold a positive zero of the dtype as well.
    e = hl.register_tunable("tiny", EnumFragment((-1e-46, 0.5)))
    m = e + e
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        w = torch.full_like(u, e)
        out[0, tile] = w
        out[1, tile] = torch.where(u > 0, u, 0.0) * w
        out[2, tile] = u * hl.full([tile], m, dtype=x.dtype)
        out[3, tile] = torch.copysign(u, w)
    return out


@helion.kernel(autotune_effort="none")
def a_zero_fill_compared_and_widened(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    flags = torch.empty([2, x.size(0)], dtype=torch.bool, device=x.device)
    wide = torch.empty([4, x.size(0)], dtype=torch.float64, device=x.device)
    e = hl.register_tunable("tiny", EnumFragment((-0.0, -1e-46, 0.0, 0.5)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        w = torch.full_like(u, e)
        flags[0, tile] = w == 0.0
        flags[1, tile] = w < 0.0
        wide[0, tile] = w.double()
        wide[1, tile] = 1.0 - w.double()
        wide[2, tile] = (u * w).double()
        wide[3, tile] = (1.0 / w).double()
    return flags, wide


@helion.kernel(autotune_effort="none")
def fills_of_a_tunable_near_a_tie(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    # Just above the middle of two fp16 numbers, and of two bf16 numbers,
    # by less than fp32 tells.
    e = hl.register_tunable(
        "tie", EnumFragment((1.0 + 2.0**-11 + 2.0**-40, 1.0 + 2.0**-8 + 2.0**-40))
    )
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.full_like(u, e)
        out[1, tile] = torch.fmod(u, e)
        out[2, tile] = torch.where(u > 0, u, e)
        out[3, tile] = e
    return out


@helion.kernel(autotune_effort="none")
def by_a_tunable_and_its_negative(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("factor", EnumFragment((2.0, -2.0, 0.7, 0.70001)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.remainder(u, e)
        out[1, tile] = torch.full_like(u, e)
        out[2, tile] = u * e
    return out


@helion.kernel(autotune_effort="none")
def truncated_by_a_tunable(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    n = hl.register_tunable("big", EnumFragment((2**31 + 129, 3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.div(u, e, rounding_mode="trunc")
        out[1, tile] = torch.div(u, n, rounding_mode="trunc")
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def truncated_in_a_fragment(x: torch.Tensor) -> torch.Tensor:
    # Statements over whole dimensions: the computed fragment converts the
    # divisor itself.
    out = torch.empty([2, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    n = hl.register_tunable("big", EnumFragment((2**31 + 129, 3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = torch.div(u, e, rounding_mode="trunc")
        out[1, batch, :, :] = torch.div(u, n, rounding_mode="trunc")
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def scalars_in_a_fragment(x: torch.Tensor) -> torch.Tensor:
    # Statements over whole dimensions: the computed fragment stores a
    # scalar and reads an int operand as a tile's statement does.
    out = torch.empty([6, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("scale", EnumFragment((0.7, -1.3)))
    n = hl.register_tunable("big", EnumFragment((2**31 + 129, 3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = n - u
        out[1, batch, :, :] = u + n
        out[2, batch, :, :] = torch.sub(u, n)
        out[3, batch, :, :] = e
        out[4, batch, :, :] = n
        out[5, batch, :, :] = 2**30 + 2**22 + 1
    return out


@helion.kernel(autotune_effort="none")
def by_an_int_tunable(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    flags = torch.empty([2, x.size(0)], dtype=torch.bool, device=x.device)
    e = hl.register_tunable(
        "big", EnumFragment((2**62 + 2**38 + 1, 2**62 + 2**54 + 2**38 + 1, 3))
    )
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = u + e
        out[1, tile] = u * e
        out[2, tile] = e - u
        out[3, tile] = torch.fmod(u, e)
        out[4, tile] = torch.where(u > 0, u, e)
        out[5, tile] = e
        flags[0, tile] = u == e
        flags[1, tile] = u < e
    return out, flags


@helion.kernel(autotune_effort="none")
def fills_of_ints_past_a_double(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 3)))
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.full_like(u, 2**62 + 2**38 + 1)
        out[1, tile] = torch.full_like(u, 2**62 + 2**54 + 2**38 + 1)
        out[2, tile] = torch.full_like(u, 2**63 + 2**39 + 1)
        out[3, tile] = torch.full_like(u, e)
        out[4, tile] = u * hl.full([tile], e, dtype=x.dtype)
        out[5, tile] = 2**62 + 2**38 + 1
        out[6, tile] = torch.full_like(u, 2**30 + 2**22 + 1)
    return out


@helion.kernel(autotune_effort="none")
def stored_scalars(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    f = hl.register_tunable("other", EnumFragment((-1.3, 0.7)))
    for tile in hl.tile(x.size(0)):
        out[0, tile] = 0.7
        # 1 + 2**-11 + 2**-40.
        out[1, tile] = 1.0004882812509095
        out[2, tile] = 0.5
        out[3, tile] = 3
        out[4, tile] = e
        out[5, tile] = f
    return out


@helion.kernel(autotune_effort="none")
def named_as_the_rounded_constant(
    x: torch.Tensor, e_fp16: float
) -> tuple[torch.Tensor, float]:
    out = torch.empty_like(x)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.fmod(x[tile], e)
    return out, e_fp16


@helion.kernel(autotune_effort="none")
def modulus_by_fills(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        out[0, tile] = torch.fmod(u, torch.full_like(u, 0.7))
        out[1, tile] = u % torch.full_like(u, -1.3)
        out[2, tile] = torch.remainder(torch.full_like(u, 0.7), u)
        out[3, tile] = torch.fmod(u, hl.full([tile], 0.7, dtype=x.dtype))
        out[4, tile] = u // torch.full_like(u, 0.7)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def modulus_in_a_fragment(x: torch.Tensor) -> torch.Tensor:
    # Statements over whole dimensions: the computed fragment lowers them,
    # with conversions of its own.
    out = torch.empty([3, x.size(0), 16, 16], dtype=x.dtype, device=x.device)
    e = hl.register_tunable("divisor", EnumFragment((0.7, -1.3)))
    for batch in hl.tile(x.size(0), block_size=1):
        u = x[batch, :, :]
        out[0, batch, :, :] = torch.fmod(u, e)
        out[1, batch, :, :] = torch.fmod(u, torch.full_like(u, 0.7))
        out[2, batch, :, :] = torch.fmod(u, torch.full_like(u, e))
    return out


def _row_carry_reference(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    acc = torch.zeros(m, dtype=x.dtype, device=x.device)
    for start in range(0, n, 16):
        acc = acc + x[:, start : start + 16].sum(-1) * (1.0 / n) + 1.0 / (n + 3)
    return acc


@helion.kernel(autotune_effort="none")
def numbers_divided_by_a_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The DSL would compute each of these itself, in Python, which
        # raises for a zero divisor: the device divides by the zero.
        out[0, tile] = 1.0 / torch.full_like(u, 0.0)
        out[1, tile] = -1.0 / torch.zeros_like(u)
        out[2, tile] = torch.full_like(u, 0.0) / hl.zeros([tile], dtype=x.dtype)
        out[3, tile] = torch.fmod(torch.full_like(u, 1.0), torch.full_like(u, 0.0))
        out[4, tile] = torch.full_like(u, 1.0) % torch.full_like(u, 0.0)
        out[5, tile] = torch.full_like(u, 1.0) // torch.full_like(u, 0.0)
        out[6, tile] = 1.0 / (torch.full_like(u, 1.0) - 1.0)
        out[7, tile] = 1.0 / -torch.full_like(u, 0.0)
    return out


@helion.kernel(autotune_effort="none")
def zeros_behind_an_operation(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty([14, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The DSL computes each divisor itself, a zero, and would divide by
        # it in Python: the device divides.
        out[0, tile] = 1.0 / torch.zeros_like(u).double().to(x.dtype)
        out[1, tile] = 1.0 / (-torch.zeros_like(u)).clone()
        out[2, tile] = torch.full_like(u, 1.0) % torch.zeros_like(u).view(-1)
        out[3, tile] = 1.0 / (torch.zeros_like(u) ** 2)
        out[4, tile] = torch.zeros_like(u) ** -1
        out[5, tile] = torch.zeros_like(u) ** p
        out[6, tile] = 1.0 / torch.abs(-torch.zeros_like(u))
        out[7, tile] = 1.0 / torch.sign(torch.zeros_like(u))
        out[8, tile] = 1.0 / torch.fmod(-torch.zeros_like(u), torch.full_like(u, 1.0))
        out[9, tile] = 1.0 / torch.zeros_like(u, dtype=torch.int32)
        out[10, tile] = 1.0 / torch.full_like(u, 0.4).to(torch.int32)
        out[11, tile] = torch.addcdiv(u, torch.full_like(u, 1.0), torch.zeros_like(u))
        # The device's operations, as they were.
        out[12, tile] = u / torch.zeros_like(u).clone()
        out[13, tile] = 1.0 / (torch.full_like(u, 4.0).double() ** 2).to(x.dtype)
    return out


@helion.kernel(autotune_effort="none")
def remainders_of_two_numbers(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([14, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The DSL computes a remainder of two numbers itself, in Python,
        # with the divisor's sign: the kernel's is the device's.
        out[0, tile] = torch.fmod(torch.full_like(u, -7.5), 2.0)
        out[1, tile] = torch.fmod(torch.full_like(u, 7.5), torch.full_like(u, -2.0))
        sevens = torch.full_like(u, -7, dtype=torch.int64)
        out[2, tile] = torch.fmod(sevens, 3)
        out[3, tile] = torch.div(sevens, 3, rounding_mode="trunc")
        out[4, tile] = torch.remainder(torch.full_like(u, -7.5), 2.0)
        out[5, tile] = torch.fmod(torch.full_like(u, -6.0), 3.0)
        out[6, tile] = torch.fmod(torch.full_like(u, 7.5), 2.0)
        # The floor of a fill of -0.0 keeps its sign, at fp64 too.
        out[7, tile] = torch.floor_divide(torch.full_like(u, -0.0), 1.0)
        # A dividend far below a divisor of the other sign, and operands
        # that no binary float holds: Python's remainder adds the divisor
        # and rounds the sum, which no text of it takes back.
        small = torch.full_like(u, -1e-30)
        out[8, tile] = torch.fmod(small, 1.0)
        out[9, tile] = torch.remainder(small, 1.0)
        out[10, tile] = torch.fmod(torch.full_like(u, 1e-30), torch.full_like(u, -1.0))
        tenth = torch.full_like(u, -0.1)
        out[11, tile] = torch.fmod(tenth, 3.0)
        out[12, tile] = tenth % 3.0
        # The float floor division takes its remainder out first.
        out[13, tile] = small // 1.0
    return out


@helion.kernel(autotune_effort="none")
def fills_converted_to_a_16_bit_dtype(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    halves = torch.empty([2, x.size(0)], dtype=torch.float16, device=x.device)
    brains = torch.empty([1, x.size(0)], dtype=torch.bfloat16, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The DSL's conversion of the fill's constant would keep the double.
        fill = torch.full_like(u, 0.7)
        halves[0, tile] = 1.0 / fill.half()
        halves[1, tile] = 1.0 / torch.full_like(u, 0.7, dtype=torch.float64).half()
        brains[0, tile] = 1.0 / fill.to(torch.bfloat16)
    return halves, brains


@helion.kernel(autotune_effort="none")
def remainders_beside_a_0_dim_tensor(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # A 0-dim fp64 tensor does not promote an fp32 one of more dims:
        # eager rounds it to fp32, where 1.0 + 2**-24 is 1.0.
        fill = torch.full_like(u, 2.5)
        scalar = torch.full((), 1.0 + 2.0**-24, dtype=torch.float64, device=x.device)
        out[0, tile] = torch.fmod(fill, scalar)
        out[1, tile] = torch.remainder(-fill, scalar)
        out[2, tile] = fill // scalar
        out[3, tile] = torch.div(fill, scalar, rounding_mode="trunc")
        # An fp64 fill of more dims does promote it: fp64's remainder.
        wide = torch.full_like(u, 1.0 + 2.0**-24, dtype=torch.float64)
        out[4, tile] = torch.fmod(fill, wide)
    return out


@helion.kernel(autotune_effort="none")
def results_of_number_operations(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([8, x.size(0)], dtype=torch.float32, device=x.device)
    wide = torch.empty([3, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The DSL computes these in doubles: what reads the result takes
        # the number that the result's dtype holds.
        half = torch.full_like(u, 0.7, dtype=torch.float16)
        third = torch.full_like(u, 0.3, dtype=torch.float16)
        out[0, tile] = (half * 3.0).float()
        out[1, tile] = (half + third).float()
        out[2, tile] = (1.0 / half).float()
        out[3, tile] = ((half + third) / 2).float()
        # Eager computes a 16-bit operation in fp32, its scalar in fp32, and
        # converts the fp32 result.  Each fp32 result here is the midpoint
        # of two fp16 numbers, and the double is beside it: the product with
        # an fp32 number, with a number that fp32 rounds, and the quotient,
        # a product with the number's fp32 reciprocal.
        near = torch.full_like(u, 1.0009765625, dtype=torch.float16)
        out[4, tile] = ((near * 1.0004878044128418) * 2.5).float()
        small = torch.full_like(u, 0.08062744140625, dtype=torch.float16)
        out[5, tile] = (small * 7500.54765625).float()
        part = torch.full_like(u, 74.375, dtype=torch.float16)
        out[6, tile] = (part / 3.916084051132202).float()
        # A conversion is of the number that it reads, once: the double is
        # beside a midpoint that its fp32 number is.
        beside = torch.full_like(u, 3.6865234076976776, dtype=torch.float64)
        out[7, tile] = beside.half().float()
        # An fp32 result, and the fp32 number beside an fp32 fill.
        wide[0, tile] = (torch.full_like(u, 0.7) * 0.3).double()
        wide[1, tile] = ((torch.full_like(u, 1.7) - 5.3) * 3.0).double()
        wide[2, tile] = (torch.full_like(u, 0.7, dtype=torch.bfloat16) * 3.0).double()
    return out, wide


@helion.kernel(autotune_effort="none")
def powers_of_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=torch.float64, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # Eager multiplies these rows out and rounds each product in the
        # dtype; the DSL multiplies the doubles of its constants.
        out[0, tile] = torch.full_like(u, 5.3, dtype=torch.float16) ** 3
        out[1, tile] = torch.full_like(u, 2.9, dtype=torch.float16) ** -2
        out[2, tile] = torch.full_like(u, 3.7, dtype=torch.bfloat16) ** -2
        out[3, tile] = torch.full_like(u, 1.7) ** 3
        out[4, tile] = torch.full_like(u, 0.1) ** -2
        # Any other integer is eager's ``pow``, rounded once.
        out[5, tile] = torch.full_like(u, 5.3, dtype=torch.bfloat16) ** 4
        # The row of -0.5 is the reciprocal square root's kernel.
        out[6, tile] = torch.full_like(u, 5.3, dtype=torch.float64) ** -0.5
        out[7, tile] = torch.full_like(u, 0.7, dtype=torch.float64) ** -0.5
    return out


@helion.kernel(autotune_effort="none")
def products_with_a_root_of_a_number(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # The fp32 root of a number in a power, read by a product: the whole
        # expression is computed in doubles and rounded by the store.  The
        # base is a fill, a 0-dim tensor and a fill of a fill.
        out[0, tile] = (torch.full_like(u, 5.3) ** -0.5) * 3.0
        point = torch.full((), 5.3, dtype=torch.float32, device=u.device)
        out[1, tile] = ((point**-0.5) * torch.ones_like(u)) * 3.0
        out[2, tile] = (torch.full_like(torch.zeros_like(u), 5.3) ** -0.5) * 3.0
        out[3, tile] = (torch.full_like(u, 0.7) ** -0.5) * 3.0
    return out


@helion.kernel(autotune_effort="none")
def roots_of_a_fill_ahead_of_them(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        # A 0-dim fill in the outer loop's graph, which a root reads two
        # graphs in: in a branch of the inner loop.
        point = torch.full((), 0.7, dtype=x.dtype, device=x.device)
        for inner in hl.tile(x.size(1), block_size=64):
            cell = x[tile, inner]
            # A fill ahead of the branch whose graph holds its root.
            base = torch.full_like(cell, 0.7)
            if inner.begin < 64:
                out[tile, inner] = (base**-0.5) * 3.0
            else:
                out[tile, inner] = ((point**-0.5) * torch.ones_like(cell)) * 3.0
    return out


@helion.kernel(autotune_effort="none")
def integers_behind_a_division(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        u = x[tile]
        # No zeros to the DSL, which keeps an integer an integer, converts
        # one beside a float ahead of a comparison and wraps an Int32.
        big = torch.full_like(u, 2**53 + 1, dtype=torch.int64)
        out[0, tile] = 1.0 / torch.fmod(big, 2).float()
        doubled = torch.full_like(u, 2.0**53, dtype=torch.float32)
        out[1, tile] = 1.0 / (doubled == 2**53 + 1).float()
        wrapped = torch.full_like(u, 2**30, dtype=torch.int32) * 6
        out[2, tile] = 1.0 / torch.remainder(wrapped, 3).float()
        out[3, tile] = 1.0 / (-torch.full_like(u, -(2**31), dtype=torch.int32)).float()
        # Zeros to it, which the device divides by.
        out[4, tile] = 1.0 / torch.fmod(torch.full_like(u, 6, dtype=torch.int64), 3)
        smallest = torch.full_like(u, -(2**31), dtype=torch.int32)
        out[5, tile] = 1.0 / torch.fmod(smallest, -1).float()
        out[6, tile] = 1.0 / (torch.full_like(u, 200, dtype=torch.uint8) + 56).float()
        out[7, tile] = 1.0 / (torch.full_like(u, 127, dtype=torch.int8) + 1 + 128)
    return out


@helion.kernel(autotune_effort="none", static_shapes=True)
def zero_fills_and_an_inner_loop(x: torch.Tensor) -> torch.Tensor:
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
            # ``count`` is the value that the loop carries, not the fill of
            # zero that the kernel's text has ahead of the loop.
            read = read + one / (count + 1.0) + 1.0 / zero
            count = count + 2.0
        out[0, tile_m] = total / count
        out[1, tile_m] = one / count
        out[2, tile_m] = read
    return out


@onlyBackends(["cute"])
class TestCuteScalarFloatOperands(TestCase):
    def test_float_carries_keep_their_dtype(self) -> None:
        """``total + 1.0 / n`` keeps a float32 (or float64) carry's type, and
        each step rounds the scalar like torch does."""
        torch.manual_seed(0)
        for dtype in (torch.float32, torch.float64):
            x = torch.randn(64, 64, device=DEVICE, dtype=dtype)
            with self.subTest(dtype=dtype):
                _, out = code_and_output(scalar_carry, (x,))
                total = torch.zeros((), dtype=dtype, device=DEVICE)
                for _ in range(64 // 16):
                    total = total + 1.0 / 64
                torch.testing.assert_close(out, x[:, 0] + total, rtol=0, atol=0)
                _, out = code_and_output(row_carry, (x,))
                torch.testing.assert_close(out, _row_carry_reference(x), rtol=0, atol=0)

    def test_comparison_rounds_the_scalar_to_float32(self) -> None:
        """``x > 1.0 / 3`` on float32 ``x`` compares against the scalar
        rounded to float32, so float32(1/3) is not above it; in float64 the
        scalar keeps its double value."""
        for dtype in (torch.float32, torch.float64):
            x = torch.full((64, 64), 1.0 / 3, device=DEVICE, dtype=dtype)
            x[:, 1::2] = torch.nextafter(x[:, 1::2], torch.ones_like(x[:, 1::2]))
            with self.subTest(dtype=dtype):
                _, out = code_and_output(above_scalar, (x,))
                expected = torch.where(x > 1.0 / 3, 1.0, 0.0).to(dtype)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_a_tunable_is_rounded_to_a_16_bit_dtype(self) -> None:
        # torch.fmod(x_fp16, 0.7) divides by fp16's 0.7001953125.  With the
        # tunable's double the fmods differed from eager's in most elements.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for e in (0.7, -1.3):
                with self.subTest(dtype=str(dtype), divisor=e):
                    x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
                    _, result = code_and_output(
                        modulus_by_a_tunable, (x,), block_size=1024, divisor=e
                    )
                    expected = torch.stack(
                        [
                            torch.remainder(x, e),
                            x % e,
                            torch.fmod(x, e),
                            torch.fmod(x, e + e),
                            torch.fmod(x, e * 3),
                            torch.fmod(x, torch.full_like(x, e)),
                            torch.fmod(x, torch.full_like(x, e)),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(result), torch.signbit(expected))
                    )

    def test_a_tunable_of_the_device_loop_is_rounded_to_a_16_bit_dtype(self) -> None:
        # A tunable registered in the device loop is a number of the kernel's
        # text: as an operand it was loaded into a name, whose conversion
        # kept the double.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for e in (0.7, -1.3):
                with self.subTest(dtype=str(dtype), divisor=e):
                    x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
                    _, result = code_and_output(
                        modulus_by_a_tunable_of_the_loop,
                        (x,),
                        block_size=1024,
                        divisor=e,
                    )
                    expected = torch.stack(
                        [
                            torch.remainder(x, e),
                            torch.fmod(x, e),
                            torch.fmod(x, e * 3),
                            torch.fmod(x, torch.full_like(x, e)),
                            torch.fmod(x, torch.full_like(x, e)),
                            torch.full_like(x, e),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(result), torch.signbit(expected))
                    )

    @skipIfRefEager(
        "a scalar beyond the dtype's range is an infinity here; CUDA eager raises"
    )
    def test_a_scalar_that_rounds_to_a_zero_or_an_infinity_matches_eager(self) -> None:
        # A literal that rounds to a negative zero keeps its sign, and a
        # block size is the number it is.  One beyond the dtype's range is
        # an infinity: what eager's torch.where and torch.scalar_tensor hold
        # on the CPU (on the device eager refuses the scalar).
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
                _, result = code_and_output(
                    zeros_infinities_and_a_block_size, (x,), block_size=1024
                )
                beyond = float("inf")
                expected = torch.stack(
                    [
                        torch.full_like(x, -1e-46),
                        torch.copysign(x, torch.full_like(x, -1e-46)),
                        x / torch.where(x > 0, torch.full_like(x, 2.0), beyond),
                        x / beyond,
                        torch.full_like(x, 1024),
                        x + torch.full_like(x, 1024),
                        1.0 / torch.full_like(x, 1e-46),
                        torch.sign(torch.full_like(x, -0.0)),
                    ]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                self.assertTrue(
                    torch.equal(torch.signbit(result), torch.signbit(expected))
                )

    def test_numbers_divided_by_a_zero_match_eager(self) -> None:
        # A division or a remainder of fills and numbers by a zero: eager's
        # infinities and NaNs, with the sign of the zero.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(1024, device=DEVICE) * 4).to(dtype)
                _, result = code_and_output(numbers_divided_by_a_zero, (x,))
                zeros, ones = torch.zeros_like(x), torch.ones_like(x)
                expected = torch.stack(
                    [
                        1.0 / zeros,
                        -1.0 / zeros,
                        zeros / zeros,
                        torch.fmod(ones, zeros),
                        ones % zeros,
                        ones // zeros,
                        1.0 / (ones - 1.0),
                        1.0 / -zeros,
                    ]
                )
                torch.testing.assert_close(
                    result, expected, rtol=0, atol=0, equal_nan=True
                )

    def test_numbers_divided_by_a_zero_behind_an_operation_match_eager(self) -> None:
        # A zero that a conversion, a copy, a view, a power, abs, a
        # comparison, a remainder or an integer gives, under a division or a
        # remainder of numbers, in a power's own reciprocal and in addcdiv:
        # eager's infinities and NaNs, with the sign of the zero.
        dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        for dtype, p in ((dtype, p) for dtype in dtypes for p in (2.0, -1.0)):
            with self.subTest(dtype=str(dtype), p=p):
                x = (torch.randn(1024, device=DEVICE) * 4).to(dtype)
                _, result = code_and_output(zeros_behind_an_operation, (x, p))
                zero, one = torch.zeros_like(x), torch.ones_like(x)
                integers = torch.zeros_like(x, dtype=torch.int32)
                expected = torch.stack(
                    [
                        1.0 / zero.double().to(dtype),
                        1.0 / (-zero).clone(),
                        one % zero.view(-1),
                        1.0 / (zero**2),
                        zero**-1,
                        zero**p,
                        1.0 / torch.abs(-zero),
                        1.0 / torch.sign(zero),
                        1.0 / torch.fmod(-zero, one),
                        (1.0 / integers).to(dtype),
                        (1.0 / torch.full_like(x, 0.4).to(torch.int32)).to(dtype),
                        torch.addcdiv(x, one, zero),
                        x / zero.clone(),
                        1.0 / (torch.full_like(x, 4.0).double() ** 2).to(dtype),
                    ]
                )
                torch.testing.assert_close(
                    result, expected, rtol=0, atol=0, equal_nan=True
                )
                self.assertTrue(
                    torch.equal(
                        torch.signbit(result) | result.isnan(),
                        torch.signbit(expected) | expected.isnan(),
                    )
                )

    def test_remainders_of_two_numbers_match_eager(self) -> None:
        # -1.5, 1.5, -1 and the truncated -2, the remainder 0.5, -0.0 for
        # -6.0 by 3.0, and -0.0 for the floor of -0.0: Python's remainder
        # gave 0.5, -0.5, 2 and -3, and +0.0 twice.  Then the small dividend
        # itself, the divisor 1.0 for ``torch.remainder``, the dtype's -0.1
        # and its sum with 3.0, and a floor of -1: Python's remainder gave
        # 1.0 and -1.0, and 2.9 for the ``fmod``.
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=str(dtype)):
                x = torch.randn(1024, device=DEVICE, dtype=dtype)
                _, result = code_and_output(remainders_of_two_numbers, (x,))
                sevens = torch.full_like(x, -7, dtype=torch.int64)
                small = torch.full_like(x, -1e-30)
                tenth = torch.full_like(x, -0.1)
                expected = torch.stack(
                    [
                        torch.fmod(torch.full_like(x, -7.5), 2.0),
                        torch.fmod(torch.full_like(x, 7.5), torch.full_like(x, -2.0)),
                        torch.fmod(sevens, 3).to(dtype),
                        torch.div(sevens, 3, rounding_mode="trunc").to(dtype),
                        torch.remainder(torch.full_like(x, -7.5), 2.0),
                        torch.fmod(torch.full_like(x, -6.0), 3.0),
                        torch.fmod(torch.full_like(x, 7.5), 2.0),
                        torch.floor_divide(torch.full_like(x, -0.0), 1.0),
                        torch.fmod(small, 1.0),
                        torch.remainder(small, 1.0),
                        torch.fmod(torch.full_like(x, 1e-30), torch.full_like(x, -1.0)),
                        torch.fmod(tenth, 3.0),
                        tenth % 3.0,
                        small // 1.0,
                    ]
                )
                values = [-1.5, 1.5, -1.0, -2.0, 0.5, -0.0, 1.5, -0.0]
                self.assertEqual(expected[:8, 0].tolist(), values)
                self.assertEqual(expected[8, 0].item(), small[0].item())
                self.assertEqual(expected[9, 0].item(), 1.0)
                self.assertEqual(expected[10, 0].item(), -small[0].item())
                self.assertEqual(expected[11, 0].item(), tenth[0].item())
                self.assertEqual(expected[13, 0].item(), -1.0)
                self.assertTrue(torch.equal(result, expected))
                self.assertTrue(
                    torch.equal(torch.signbit(result), torch.signbit(expected))
                )

    def test_numbers_divided_by_an_integer_match_eager(self) -> None:
        # The divisor is the number that the DSL computes, with its types:
        # 2**53 + 1 is odd (its double is even), the fp32 fill equals the
        # integer once the DSL has converted it, and an Int32 product wraps.
        # None of them is a zero: 1.0, 1.0, 1.0 and -2**-31.  The other four
        # are zeros, and eager's quotients are infinities.
        x = torch.randn(1024, device=DEVICE)
        _, result = code_and_output(integers_behind_a_division, (x,))
        one, inf = torch.ones_like(x), torch.full_like(x, math.inf)
        big = torch.full_like(x, 2**53 + 1, dtype=torch.int64)
        wrapped = torch.full_like(x, 2**30, dtype=torch.int32) * 6
        smallest = torch.full_like(x, -(2**31), dtype=torch.int32)
        expected = torch.stack(
            [
                1.0 / torch.fmod(big, 2).float(),
                1.0 / (torch.full_like(x, 2.0**53) == 2**53 + 1).float(),
                1.0 / torch.remainder(wrapped, 3).float(),
                1.0 / (-smallest).float(),
                1.0 / torch.fmod(torch.full_like(x, 6, dtype=torch.int64), 3),
                1.0 / torch.fmod(smallest, -1).float(),
                1.0 / (torch.full_like(x, 200, dtype=torch.uint8) + 56).float(),
                1.0 / (torch.full_like(x, 127, dtype=torch.int8) + 1 + 128),
            ]
        )
        self.assertTrue(torch.equal(expected[:3], torch.stack([one, one, one])))
        self.assertTrue(torch.equal(expected[4:], torch.stack([inf] * 4)))
        self.assertTrue(torch.equal(result, expected))

    def test_fills_converted_to_a_16_bit_dtype_match_eager(self) -> None:
        # The reciprocal of fp16's 0.7001953125 and of bf16's 0.69921875,
        # in the dtype: 1 / 0.7 rounded to fp16 is 1.4287109375.
        x = torch.randn(1024, device=DEVICE)
        _, (halves, brains) = code_and_output(fills_converted_to_a_16_bit_dtype, (x,))
        fill = torch.full_like(x, 0.7)
        expected = torch.stack(
            [
                1.0 / fill.half(),
                1.0 / torch.full_like(x, 0.7, dtype=torch.float64).half(),
            ]
        )
        self.assertEqual(expected[:, 0].tolist(), [1.427734375, 1.427734375])
        self.assertTrue(torch.equal(halves, expected))
        expected = (1.0 / fill.to(torch.bfloat16))[None]
        self.assertEqual(expected[0, 0].item(), 1.4296875)
        self.assertTrue(torch.equal(brains, expected))

    def test_remainders_beside_a_0_dim_fp64_tensor_match_eager(self) -> None:
        # The node computes in fp32 beside a 0-dim fp64 tensor: 0.5, 0.5 and
        # the quotients 2.0 (in fp64 the remainders are 0.49999988...).
        # Beside an fp64 fill it computes in fp64.
        x = torch.randn(1024, device=DEVICE)
        _, result = code_and_output(remainders_beside_a_0_dim_tensor, (x,))
        fill = torch.full_like(x, 2.5)
        scalar = torch.full((), 1.0 + 2.0**-24, dtype=torch.float64, device=DEVICE)
        wide = torch.full_like(x, 1.0 + 2.0**-24, dtype=torch.float64)
        expected = torch.stack(
            [
                torch.fmod(fill, scalar).double(),
                torch.remainder(-fill, scalar).double(),
                (fill // scalar).double(),
                torch.div(fill, scalar, rounding_mode="trunc").double(),
                torch.fmod(fill, wide),
            ]
        )
        self.assertEqual(expected[:4, 0].tolist(), [0.5, 0.5, 2.0, 2.0])
        self.assertEqual(expected[4, 0].item(), 2.5 - 2.0 * (1.0 + 2.0**-24))
        self.assertTrue(torch.equal(result, expected))

    def test_results_of_number_operations_match_eager_where_they_are_read(self) -> None:
        # fp16's 0.7001953125 times 3.0 is 2.1015625 in fp16 (the double is
        # 2.1005859375), its sum with fp16's 0.3 is 1.0, its reciprocal
        # 1.427734375; fp32's 0.7 times fp32's 0.3, in fp32.
        x = torch.randn(1024, device=DEVICE)
        _, (out, wide) = code_and_output(results_of_number_operations, (x,))
        half = torch.full_like(x, 0.7, dtype=torch.float16)
        third = torch.full_like(x, 0.3, dtype=torch.float16)

        def full(value: float) -> torch.Tensor:
            return torch.full_like(x, value, dtype=torch.float16)

        expected = torch.stack(
            [
                (half * 3.0).float(),
                (half + third).float(),
                (1.0 / half).float(),
                ((half + third) / 2).float(),
                ((full(1.0009765625) * 1.0004878044128418) * 2.5).float(),
                (full(0.08062744140625) * 7500.54765625).float(),
                (full(74.375) / 3.916084051132202).float(),
                torch.full_like(x, 3.6865234076976776, dtype=torch.float64)
                .half()
                .float(),
            ]
        )
        self.assertEqual(expected[:3, 0].tolist(), [2.1015625, 1.0, 1.427734375])
        # One rounding of the doubles is 2.501953125, 604.5 and 18.984375;
        # the converted double through fp32 would be 3.6875.
        self.assertEqual(
            expected[4:, 0].tolist(), [2.50390625, 605.0, 19.0, 3.685546875]
        )
        self.assertTrue(torch.equal(out, expected))
        expected = torch.stack(
            [
                (torch.full_like(x, 0.7) * 0.3).double(),
                ((torch.full_like(x, 1.7) - 5.3) * 3.0).double(),
                (torch.full_like(x, 0.7, dtype=torch.bfloat16) * 3.0).double(),
            ]
        )
        self.assertEqual(expected[0, 0].item(), 0.21000000834465027)
        self.assertTrue(torch.equal(wide, expected))

    def test_a_product_with_the_root_of_a_number_matches_eager(self) -> None:
        # Eager's fp32 root of 5.3 is the device's, 0.434372216463089, and
        # its product with 3.0 is 1.3031166791915894.  The nearest fp32 root
        # times 3.0 is 1.303116798400879; the doubles' product, rounded
        # once, is eager's.
        x = torch.randn(1024, device=DEVICE)
        _, result = code_and_output(products_with_a_root_of_a_number, (x,))
        point = torch.full((), 5.3, dtype=torch.float32, device=DEVICE)
        expected = torch.stack(
            [
                (torch.full_like(x, 5.3) ** -0.5) * 3.0,
                ((point**-0.5) * torch.ones_like(x)) * 3.0,
                (torch.full_like(torch.zeros_like(x), 5.3) ** -0.5) * 3.0,
                (torch.full_like(x, 0.7) ** -0.5) * 3.0,
            ]
        )
        self.assertEqual(expected[:3, 0].tolist(), [1.3031166791915894] * 3)
        self.assertTrue(torch.equal(result, expected))

    def test_a_root_in_a_branch_or_a_nested_loop_matches_eager(self) -> None:
        # The fill ahead of a branch or a loop whose graph holds its root
        # belongs to the root's expression.  Written as fp32's
        # 0.699999988079071 beside a branch that is computed in doubles, the
        # product with 3.0 was 3.585685968399048 for eager's
        # 3.5856857299804688, which the doubles of 0.7 give.
        x = torch.randn(4, 128, device=DEVICE)
        _, result = code_and_output(roots_of_a_fill_ahead_of_them, (x,))
        expected = (torch.full_like(x, 0.7) ** -0.5) * 3.0
        self.assertEqual(expected[0, 0].item(), 3.5856857299804688)
        self.assertTrue(torch.equal(result, expected))

    def test_powers_of_a_number_match_eager(self) -> None:
        # fp16's 5.30078125 cubed by its two products is 148.875 (149.0 from
        # the double), bf16's 3.703125 to the power -2 the reciprocal of
        # bf16's 13.6875, fp32's 1.7 cubed 4.913000106811523 (...583648682
        # once), and bf16's 5.3125 to the fourth eager's ``pow``, 796.0.
        x = torch.randn(1024, device=DEVICE)
        _, result = code_and_output(powers_of_a_number, (x,))
        expected = torch.stack(
            [
                (torch.full_like(x, 5.3, dtype=torch.float16) ** 3).double(),
                (torch.full_like(x, 2.9, dtype=torch.float16) ** -2).double(),
                (torch.full_like(x, 3.7, dtype=torch.bfloat16) ** -2).double(),
                (torch.full_like(x, 1.7) ** 3).double(),
                (torch.full_like(x, 0.1) ** -2).double(),
                (torch.full_like(x, 5.3, dtype=torch.bfloat16) ** 4).double(),
                torch.full_like(x, 5.3, dtype=torch.float64) ** -0.5,
                torch.full_like(x, 0.7, dtype=torch.float64) ** -0.5,
            ]
        )
        self.assertEqual(
            expected[:6, 0].tolist(),
            [
                148.875,
                0.11883544921875,
                0.0732421875,
                4.913000106811523,
                99.99999237060547,
                796.0,
            ],
        )
        self.assertTrue(torch.equal(result, expected))

    @skipIfRefEager("the carried count is the number of tiles of the config's blocks")
    def test_a_fill_that_a_loop_carries_divides_as_the_loop_left_it(self) -> None:
        # Three tiles of the inner loop: the carried count is 6 after it,
        # and no zero.  A fill of zero that the loop only reads divides the
        # one inside it: an infinity.
        x = torch.rand(64, 96, device=DEVICE) + 0.5
        _, result = code_and_output(
            zero_fills_and_an_inner_loop, (x,), block_sizes=[32, 32]
        )
        torch.testing.assert_close(result[0], x.sum(-1) / 6.0, rtol=1e-5, atol=0)
        torch.testing.assert_close(
            result[1], torch.full_like(x[:, 0], 1.0 / 6.0), rtol=1e-6, atol=0
        )
        self.assertTrue(bool(torch.isposinf(result[2]).all()))

    def test_a_tunable_beyond_fp16s_range_is_an_infinity(self) -> None:
        # The kernel rounds the tunable to the infinity that eager's scalar
        # is.
        x = (torch.randn(4096, device=DEVICE) * 4).to(torch.float16)
        _, result = code_and_output(
            by_a_tunable_beyond_the_range, (x,), block_size=1024, beyond=70000.0
        )
        expected = torch.stack(
            [
                torch.fmod(x, 70000.0),
                torch.fmod(x, 140000.0),
                torch.remainder(x, 70000.0),
                torch.where(x < 70000.0, x, -x),
            ]
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_tunable_that_rounds_to_a_negative_zero_keeps_its_sign(self) -> None:
        # The kernel bit-casts the bits of such a constant: as the Python
        # number -0.0 it took the sign of the kernel's other zero.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
                _, result = code_and_output(
                    by_a_tunable_that_rounds_to_a_negative_zero,
                    (x,),
                    block_size=1024,
                    tiny=-1e-46,
                )
                w = torch.full_like(x, -1e-46)
                expected = torch.stack(
                    [
                        w,
                        torch.where(x > 0, x, 0.0) * w,
                        x * torch.full_like(x, -2e-46),
                        torch.copysign(x, w),
                    ]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                self.assertTrue(
                    torch.equal(torch.signbit(result), torch.signbit(expected))
                )

    def test_a_zero_fill_of_a_tunable_is_a_zero_of_the_dtype(self) -> None:
        # The fill is a value of the kernel, not a Python number that the
        # DSL folds: one that is, or rounds to, a negative zero equals 0.0,
        # is not below it, widens to a negative zero of fp64, and divides
        # to a negative infinity.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for e in (-0.0, -1e-46, 0.0):
                with self.subTest(dtype=str(dtype), tiny=e):
                    x = (torch.randn(256, device=DEVICE) * 4).to(dtype)
                    _, (flags, wide) = code_and_output(
                        a_zero_fill_compared_and_widened, (x,), block_size=64, tiny=e
                    )
                    w = torch.full_like(x, e)
                    self.assertTrue(
                        torch.equal(flags, torch.stack([w == 0.0, w < 0.0]))
                    )
                    expected = torch.stack(
                        [
                            w.double(),
                            1.0 - w.double(),
                            (x * w).double(),
                            (1.0 / w).double(),
                        ]
                    )
                    torch.testing.assert_close(wide, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(wide), torch.signbit(expected))
                    )

    def test_a_tunable_near_a_tie_is_the_number_eager_holds(self) -> None:
        # Eager converts a float to a 16-bit dtype in its own way (older
        # versions through fp32, where such a number meets the middle and
        # goes to the even neighbor; one rounding of the double goes up):
        # the kernel asks eager when it is traced.
        for dtype in (torch.float16, torch.bfloat16):
            for e in (1.0 + 2.0**-11 + 2.0**-40, 1.0 + 2.0**-8 + 2.0**-40):
                with self.subTest(dtype=str(dtype), tie=e):
                    x = (torch.randn(256, device=DEVICE) * 4).to(dtype)
                    _, result = code_and_output(
                        fills_of_a_tunable_near_a_tie, (x,), block_size=64, tie=e
                    )
                    held = torch.full_like(x, e)
                    expected = torch.stack(
                        [held, torch.fmod(x, e), torch.where(x > 0, x, e), held]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_two_values_of_a_tunable_are_two_kernels(self) -> None:
        # The bits of 2.0 and of -2.0 are 2**30 and -(2**30), and the DSL
        # names a kernel's device function after its constants without
        # their sign.  Each config launches the kernel of its own number,
        # the first again after the second.  0.7 and 0.70001 are one fp16
        # number, the same bits, and two fp32 numbers.
        for dtype in (torch.float16, torch.float32):
            x = (torch.randn(256, device=DEVICE) * 4).to(dtype)
            for e in (2.0, -2.0, 2.0, 0.7, 0.70001, 0.7):
                with self.subTest(dtype=str(dtype), factor=e):
                    _, result = code_and_output(
                        by_a_tunable_and_its_negative, (x,), block_size=64, factor=e
                    )
                    expected = torch.stack(
                        [torch.remainder(x, e), torch.full_like(x, e), x * e]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_truncated_quotient_divides_by_the_fp32_scalar(self) -> None:
        # Eager truncates the product of the tensor and the reciprocal of
        # the scalar's fp32 number.  The scalar is not rounded to the 16-bit
        # dtype, where 0.7 is 0.7001953125 (48.3125 / 0.7 truncates to 69,
        # by the rounded divisor to 68) and 2**31 + 129 is an infinity in
        # fp16 and 2**31 in bf16.
        for dtype in (torch.float16, torch.bfloat16):
            for e in (0.7, -1.3):
                with self.subTest(dtype=str(dtype), divisor=e):
                    x = torch.arange(1, 4000, device=DEVICE) * 0.0625
                    large = torch.tensor([2.0**31, float("inf")], device=DEVICE)
                    x = torch.cat([x, large]).to(dtype)
                    _, result = code_and_output(
                        truncated_by_a_tunable,
                        (x,),
                        block_size=64,
                        divisor=e,
                        big=2**31 + 129,
                    )
                    expected = torch.stack(
                        [
                            torch.div(x, e, rounding_mode="trunc"),
                            torch.div(x, 2**31 + 129, rounding_mode="trunc"),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    # A computed fragment divides by the same scalars.
                    planes = x[:768].reshape(3, 16, 16).clone()
                    planes[2, 15, 14:] = large.to(dtype)
                    _, result = code_and_output(
                        truncated_in_a_fragment,
                        (planes,),
                        divisor=e,
                        big=2**31 + 129,
                    )
                    expected = torch.stack(
                        [
                            torch.div(planes, e, rounding_mode="trunc"),
                            torch.div(planes, 2**31 + 129, rounding_mode="trunc"),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_fragment_stores_a_scalar_and_reads_an_int_as_a_tile_does(self) -> None:
        # A statement over whole dimensions.  An int beside a 16-bit tensor
        # is its fp32 number in an fp32 operation: ``n - u`` for
        # ``u = 2**31`` and ``n = 2**31 + 129`` is 256.0 (the fragment
        # handed the DSL the int, which subtracted wider: 129.0).  A stored
        # int is an integer scalar, rounded once: 2**62 + 2**38 + 1 is
        # 2**62 + 2**39 in fp32 (2**62 through its double), and
        # 2**30 + 2**22 + 1, which a double holds, is in fp32 the middle of
        # two bf16 numbers.
        values = [
            1.0,
            -2.0,
            0.5,
            3.0,
            2.0**31,
            2.0**31 + 256.0,
            2.0**62,
            2.0**62 + 2.0**39,
        ]
        for dtype in (torch.bfloat16, torch.float32):
            for n in (2**31 + 129, 2**62 + 2**38 + 1):
                with self.subTest(dtype=str(dtype), big=n):
                    x = torch.tensor(values, dtype=torch.float64, device=DEVICE)
                    x = x.to(dtype).repeat(96).reshape(3, 16, 16)
                    _, result = code_and_output(
                        scalars_in_a_fragment, (x,), scale=0.7, big=n
                    )
                    expected = torch.stack(
                        [
                            n - x,
                            x + n,
                            torch.sub(x, n),
                            torch.full_like(x, 0.7),
                            torch.full_like(x, n),
                            torch.full_like(x, 2**30 + 2**22 + 1),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_an_int_tunable_is_read_as_an_integer_scalar(self) -> None:
        # Eager reads an int beside a float tensor as an integer scalar and
        # rounds it once: 2**62 + 2**38 + 1 is 2**62 + 2**39 in fp32, where
        # the int's double, rounded once more, is 2**62.  A 16-bit
        # operation computes with that fp32 scalar.  The second int is such
        # a middle for bf16 once fp32 holds it.
        values = [1.0, -2.0, 0.5, 3.0, 2.0**62, 2.0**62 + 2.0**39, 2.0**62 + 2.0**55]
        for dtype in (torch.bfloat16, torch.float32):
            for e in (2**62 + 2**38 + 1, 2**62 + 2**54 + 2**38 + 1):
                with self.subTest(dtype=str(dtype), big=e):
                    x = torch.tensor(values, dtype=torch.float64, device=DEVICE)
                    x = x.to(dtype).repeat(32)
                    _, (result, flags) = code_and_output(
                        by_an_int_tunable, (x,), block_size=32, big=e
                    )
                    expected = torch.stack(
                        [
                            x + e,
                            x * e,
                            e - x,
                            torch.fmod(x, e),
                            torch.where(x > 0, x, e),
                            torch.full_like(x, e),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(torch.equal(flags, torch.stack([x == e, x < e])))

    def test_a_fill_of_an_int_past_a_doubles_precision_is_eagers(self) -> None:
        # Eager reads an int as an integer scalar and rounds it once:
        # 2**62 + 2**38 + 1 is 2**62 + 2**39 in fp32.  Its double lies in
        # the middle of two fp32 values, and rounded once more it is 2**62.
        # The second literal is such a middle for bf16 once fp32 holds it,
        # and only uint64 holds the third.  (fp16 holds none of them: eager
        # refuses the fill.)
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = torch.tensor([1.0, -2.0, 0.5, 3.0], device=DEVICE).to(dtype)
                x = x.repeat(64)
                _, result = code_and_output(
                    fills_of_ints_past_a_double,
                    (x,),
                    block_size=64,
                    big=2**62 + 2**38 + 1,
                )
                big = torch.full_like(x, 2**62 + 2**38 + 1)
                expected = torch.stack(
                    [
                        big,
                        torch.full_like(x, 2**62 + 2**54 + 2**38 + 1),
                        torch.full_like(x, 2**63 + 2**39 + 1),
                        big,
                        x * big,
                        big,
                        # A double holds it; in fp32 it is the middle of
                        # two bf16 numbers.
                        torch.full_like(x, 2**30 + 2**22 + 1),
                    ]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
        fp32 = torch.full([2], 2**62 + 2**38 + 1, dtype=torch.float32, device=DEVICE)
        self.assertEqual(fp32[0].item(), 2.0**62 + 2.0**39)

    def test_a_computed_fragment_rounds_its_scalars_to_a_16_bit_dtype(self) -> None:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for e in (0.7, -1.3):
                with self.subTest(dtype=str(dtype), divisor=e):
                    x = (torch.randn([4, 16, 16], device=DEVICE) * 4).to(dtype)
                    _, result = code_and_output(modulus_in_a_fragment, (x,), divisor=e)
                    expected = torch.stack(
                        [
                            torch.fmod(x, e),
                            torch.fmod(x, torch.full_like(x, 0.7)),
                            torch.fmod(x, torch.full_like(x, e)),
                        ]
                    )
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    self.assertTrue(
                        torch.equal(torch.signbit(result), torch.signbit(expected))
                    )

    def test_a_stored_scalar_is_rounded_to_a_16_bit_dtype(self) -> None:
        # out[tile] = v stores what eager's out[...] = v stores: a Python
        # float as the installed torch converts it to the dtype (1 + 2**-11
        # + 2**-40 is 1.0 in fp16 through fp32, as older versions convert,
        # and 1.0009765625 by one rounding of the double).
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = torch.zeros(64, dtype=dtype, device=DEVICE)
                _, result = code_and_output(
                    stored_scalars, (x,), block_size=32, divisor=0.7, other=-1.3
                )
                expected = torch.empty_like(result)
                for row, value in enumerate(
                    (0.7, 1.0004882812509095, 0.5, 3, 0.7, -1.3)
                ):
                    expected[row] = value
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_an_argument_named_as_the_rounded_constant_keeps_its_value(self) -> None:
        # The kernel binds the rounded tunable to a name of its own: an
        # argument named as that name would be is returned as given.
        x = (torch.randn(256, device=DEVICE) * 4).to(torch.float16)
        _, (result, returned) = code_and_output(
            named_as_the_rounded_constant, (x, 123.0), block_size=64
        )
        self.assertEqual(returned, 123.0)
        torch.testing.assert_close(result, torch.fmod(x, 0.7), rtol=0, atol=0)

    def test_a_fill_literal_is_rounded_to_a_16_bit_dtype(self) -> None:
        # torch.full_like(x_fp16, 0.7) holds 0.7001953125.  The fill kept the
        # literal's double for an operation that reads it in fp32.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=str(dtype)):
                x = (torch.randn(4096, device=DEVICE) * 4).to(dtype)
                # A zero divisor of the remainder is a NaN in both.
                x[x == 0] = 1.0
                _, result = code_and_output(modulus_by_fills, (x,), block_size=1024)
                expected = torch.stack(
                    [
                        torch.fmod(x, torch.full_like(x, 0.7)),
                        x % torch.full_like(x, -1.3),
                        torch.remainder(torch.full_like(x, 0.7), x),
                        torch.fmod(x, torch.full_like(x, 0.7)),
                        x // torch.full_like(x, 0.7),
                    ]
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                self.assertTrue(
                    torch.equal(torch.signbit(result), torch.signbit(expected))
                )
