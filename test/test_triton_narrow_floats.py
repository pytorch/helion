"""Tests and compares of narrow floats on the Triton backend.

``libdevice.isnan``, ``libdevice.isinf`` and ``libdevice.signbit`` take an
fp32 or an fp64 value.  Helion keeps a 16-bit or an 8-bit float at its own
width, so ``torch.isnan`` and ``torch.isinf`` of one did not compile, neither
did an operation that is made of them (``torch.fmax``, ``torch.nan_to_num``,
``torch.angle``), and ``torch.signbit`` of a 16-bit float was ``x < 0``, which
is False for -0.0 and for a NaN with its sign set.  Triton compiles no compare
of two fp8 values either.  Such a value is tested, and fp8 values are
compared, in fp32, which holds each of them exactly.  A packed fp4 tensor is
bound as its bytes, none of which holds a NaN: ``torch.isnan`` of one compares
each byte with itself.

Triton converts an fp8 value to and from fp16, bf16 and fp32.  A conversion
between an fp8 dtype and a bool, an integer, fp64 or the other fp8 dtype did
not compile: it goes through fp32, an fp64 value rounded to odd on the way so
that it is rounded once, as eager rounds it.  Two conversions that compiled
had other values than eager's: a float past the largest finite value of
``float8_e5m2`` became that value and not an infinity, and the infinities and
the NaNs of ``float8_e5m2`` became finite bfloat16 values.

Triton's conversion of a float to uint8 is 0 for -1.0 or less and 255 for
65536.0 or more.  Eager converts through int64 and keeps the low byte, and
so does the kernel: for an fp8 value, and for a float16, bfloat16, float32
or float64 value as well.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import functools
import math
import os
import re
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
from packaging.version import Version
import pytest
import torch
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import _compat
from helion._compiler.ast_extension import expr_from_string
from helion._compiler.backend import Backend
from helion._compiler.inductor_lowering import GenerateASTFromInductor
from helion._compiler.triton.backend import TritonBackend
from helion._compiler.triton.backend import TritonHandlerOpOverrides
from helion._compiler.triton.overrides import compared_fp8_number
from helion._compiler.triton.overrides import stored_fp8_number
from helion._testing import DEVICE
from helion._testing import is_cuda
from helion._testing import is_xpu
from helion._testing import onlyOn
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import load_generated_module
from helion._testing.triton_codegen import interpret_triton_kernel
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner import EnumFragment
import helion.language as hl
from helion.runtime.ref_mode import is_ref_mode_enabled

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton"])]

_READS_CODE = skipIfRefEagerMark("reads generated code, which ref mode does not build")
# A device test of what the compiled kernel returns, where eager, which ref
# mode runs in the kernel's place, returns another value or has no such
# operation.
_EAGER_ORDERS_ZEROS = skipIfRefEagerMark(
    "holds the kernel's zero of two zeros of opposite sign; eager on the device"
    " returns +0.0"
)
_EAGER_HAS_NO_ORDERED_FP8_COMPARE = skipIfRefEagerMark(
    "eager raises for an ordered compare of fp8 tensors"
)
_EAGER_HAS_NO_FP8_ISPOSINF = skipIfRefEagerMark(
    "eager raises for torch.isposinf of an fp8 tensor"
)
_EAGER_SIGN_OF_A_NAN = skipIfRefEagerMark(
    "eager's sign of a float16 NaN depends on the build; the kernel reads the bit"
)

_HALVES = [torch.float16, torch.bfloat16]
_FP8 = [torch.float8_e4m3fn, torch.float8_e5m2]
# What is tested in fp32: isnan and isinf of the two 16-bit floats and of the
# two fp8 dtypes that Triton holds as floats.  signbit of a 16-bit float reads
# its bit (eager has no signbit for an fp8 dtype).
_IN_FP32 = [
    *((dtype, test) for test in ("isnan", "isinf") for dtype in (*_HALVES, *_FP8)),
]
# What is tested as before: the three tests of the floats that libdevice has
# a form for, and signbit of an fp8 dtype and of an integer.
_AS_BEFORE = [
    *(
        (dtype, test)
        for test in ("isnan", "isinf", "signbit")
        for dtype in (torch.float32, torch.float64)
    ),
    (torch.float8_e4m3fn, "signbit"),
    (torch.int32, "signbit"),
]
# The six compares, in the order of the rows that ``_compare_each`` writes:
# the handler's name and the operator in the code.
_COMPARES = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}


def _case_id(case: object) -> str:
    return str(case).removeprefix("torch.")


@helion.kernel(static_shapes=True, autotune_effort="none")
def _is_nan(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.isnan(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _is_inf(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.isinf(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _sign_bit(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.signbit(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _is_inf_of_a_quotient(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.isinf(x[tile, :] / y[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _is_finite(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.isfinite(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fmax(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.fmax(x[tile, :], y[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _nan_to_num(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.nan_to_num(x[tile, :], nan=0.0, posinf=1.0, neginf=-1.0)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _angle(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.angle(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _remainder(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.remainder(x[tile, :], y[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _compare_each(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The six compares of two tensors, a row of ``out`` each, in the order
    of ``_COMPARES``."""
    for tile in hl.tile(x.size(0)):
        out[0, tile, :] = x[tile, :] == y[tile, :]
        out[1, tile, :] = x[tile, :] != y[tile, :]
        out[2, tile, :] = x[tile, :] < y[tile, :]
        out[3, tile, :] = x[tile, :] <= y[tile, :]
        out[4, tile, :] = x[tile, :] > y[tile, :]
        out[5, tile, :] = x[tile, :] >= y[tile, :]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _compare_with_numbers(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compares of a tensor with a number: 0.3, which no fp8 dtype holds, on
    either side, and 1e9, which is beyond the values of both."""
    for tile in hl.tile(x.size(0)):
        out[0, tile, :] = x[tile, :] == 0.3
        out[1, tile, :] = x[tile, :] != 0.3
        out[2, tile, :] = x[tile, :] > 0.3
        out[3, tile, :] = 0.3 >= x[tile, :]  # noqa: SIM300
        out[4, tile, :] = x[tile, :] == 1e9
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _is_pos_inf(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile, :] = torch.isposinf(x[tile, :])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _convert(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``x`` converted to the dtype of ``out``: with ``.to`` in the first
    row, by the store in the second."""
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile].to(out.dtype)
        out[1, tile] = x[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _convert_each(
    flags: torch.Tensor,
    bytes_: torch.Tensor,
    shorts: torch.Tensor,
    longs: torch.Tensor,
    halves: torch.Tensor,
    brains: torch.Tensor,
    singles: torch.Tensor,
    doubles: torch.Tensor,
    others: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Each operand converted to the fp8 dtype of ``out``, a row each: the
    ninth by the store, and in the tenth a compare of the ninth."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = flags[tile].to(out.dtype)
        out[1, tile] = bytes_[tile].to(out.dtype)
        out[2, tile] = shorts[tile].to(out.dtype)
        out[3, tile] = longs[tile].to(out.dtype)
        out[4, tile] = halves[tile].to(out.dtype)
        out[5, tile] = brains[tile].to(out.dtype)
        out[6, tile] = singles[tile].to(out.dtype)
        out[7, tile] = doubles[tile].to(out.dtype)
        out[8, tile] = others[tile]
        out[9, tile] = (others[tile] == 2).to(out.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _convert_from(
    x: torch.Tensor,
    flags: torch.Tensor,
    bytes_: torch.Tensor,
    shorts: torch.Tensor,
    longs: torch.Tensor,
    brains: torch.Tensor,
    doubles: torch.Tensor,
    others: torch.Tensor,
) -> torch.Tensor:
    """The fp8 ``x`` converted to the dtype of each other tensor; the last
    one by the store."""
    for tile in hl.tile(x.size(0)):
        flags[tile] = x[tile].to(flags.dtype)
        bytes_[tile] = x[tile].to(bytes_.dtype)
        shorts[tile] = x[tile].to(shorts.dtype)
        longs[tile] = x[tile].to(longs.dtype)
        brains[tile] = x[tile].to(brains.dtype)
        doubles[tile] = x[tile].to(doubles.dtype)
        others[tile] = x[tile]
    return others


@helion.kernel(static_shapes=True, autotune_effort="none")
def _convert_to_uint8(
    halves: torch.Tensor,
    brains: torch.Tensor,
    singles: torch.Tensor,
    doubles: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Each float operand converted to the uint8 of ``out``: a row each
    with ``.to``, then a row each by the store."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = halves[tile].to(out.dtype)
        out[1, tile] = brains[tile].to(out.dtype)
        out[2, tile] = singles[tile].to(out.dtype)
        out[3, tile] = doubles[tile].to(out.dtype)
        out[4, tile] = halves[tile]
        out[5, tile] = brains[tile]
        out[6, tile] = singles[tile]
        out[7, tile] = doubles[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_integers(out: torch.Tensor) -> torch.Tensor:
    """Integers that the kernel writes, a row each, all within the finite
    values of both fp8 dtypes; neither dtype holds 17."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = 0
        out[1, tile] = 2
        out[2, tile] = 17
        out[3, tile] = -448
        out[4, tile] = True
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_negative_zero(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = -0.0
    return out


@functools.cache
def _keeps_the_sign_of_a_written_zero() -> bool:
    """Whether the installed Triton stores -0.0 for a -0.0 that a kernel
    writes, in a float32 tensor.  One that builds a constant that equals 0
    without its sign stores +0.0, in every float dtype (KNOWN_GAPS.md,
    ``written-negative-zero-is-positive-zero-under-triton-3-7-and-3-8``)."""
    out = _store_negative_zero(torch.ones(64, device=DEVICE))
    return bool(torch.signbit(out).all())


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_floats(out: torch.Tensor) -> torch.Tensor:
    """The floats of ``_WRITTEN_FLOATS``, written, a row each."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = 0.3
        out[1, tile] = 1.1
        out[2, tile] = 1.0625000000009663
        out[3, tile] = 1.18749999999892
        out[4, tile] = 1.1250000000010232
        out[5, tile] = 1.3749999999987494
        out[6, tile] = -0.0
        out[7, tile] = 448.0
        out[8, tile] = -1e-100
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_infinities(out: torch.Tensor, scale: float) -> torch.Tensor:
    """The two infinities, written, and a float argument, a row each."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = float("inf")
        out[1, tile] = float("-inf")
        out[2, tile] = scale
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_larger_integers(out: torch.Tensor) -> torch.Tensor:
    """449 is past ``float8_e4m3fn``; 57344 is the largest finite value of
    ``float8_e5m2`` and 57345 is past it."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = 449
        out[1, tile] = 57344
        out[2, tile] = 57345
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill(x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Numbers that fill a tile of the fp8 dtype of ``x``, or stand beside
    one in ``torch.where``, a row each: 0.3 and 300.0, which neither fp8
    dtype holds; ``_BESIDE_A_TIE``; the integer 17; 0.5 and 0, which both
    dtypes hold; and a NaN of either sign."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], 0.3, dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], 1.0625000000009663)
        out[2, tile] = torch.where(flags[tile], 17, x[tile])
        out[3, tile] = torch.where(flags[tile], x[tile], 300.0)
        out[4, tile] = hl.full([tile], 0.5, dtype=x.dtype)
        out[5, tile] = torch.full_like(x[tile], 0)
        out[6, tile] = hl.full([tile], float("nan"), dtype=x.dtype)
        out[7, tile] = torch.full_like(x[tile], -float("nan"))
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_past(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """449.0 is past ``float8_e4m3fn`` and within ``float8_e5m2``; 1e9 is
    past both."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], 449.0, dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], 1e9)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_with_an_argument(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor, scale: float
) -> torch.Tensor:
    """A float argument that fills a tile of the fp8 dtype of ``x``, or
    stands beside one in ``torch.where``, a row each."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], scale, dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], scale)
        out[2, tile] = torch.where(flags[tile], scale, x[tile])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_beside_the_largest(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Numbers that lie past the largest finite value of an fp8 dtype by
    less than half an fp32 step, so that fp32 rounds them onto it:
    448.00000000000006 is past ``float8_e4m3fn`` and within
    ``float8_e5m2``; -57344.000000001 is past both."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = torch.where(flags[tile], 448.00000000000006, x[tile])
        out[1, tile] = torch.full_like(x[tile], -57344.000000001)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_with_a_value(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, count: int
) -> torch.Tensor:
    """Values that are no written number and no float and fill a tile of
    the fp8 dtype of ``x``, a row each: an element of ``y``, and a
    comparison of an int argument."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], y[0], dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], count > 2)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_with_a_quotient(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The quotient of two elements of the 16-bit ``y``, which the kernel
    holds in fp32 until what reads it casts it, fills a tile of the dtype
    of ``x``."""
    for tile in hl.tile(out.size(0)):
        out[tile] = hl.full([tile], y[0] / y[1], dtype=x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_rounded_to_negative_zero(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = torch.full_like(x[tile], -1e-09)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_rounded_by_fp32_to_negative_zero(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Fills of a tile of the fp8 dtype of ``x``, a row each, with -1e-100
    and -1e-46, which fp32 rounds to -0.0."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], -1e-100, dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], -1e-46)
        out[2, tile] = torch.where(flags[tile], x[tile], -1e-100)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _sum_over_a_zero_fill(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Sums over a fill of the fp8 dtype of ``x`` with a zero, in a tile of
    the three elements of ``x`` that a block of four holds, a row each: of
    -0.0, and of 1e-9, which either fp8 dtype rounds to 0.0."""
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = torch.full_like(x[tile], -0.0).float().sum()
        out[1, tile] = hl.full([tile], 1e-09, dtype=x.dtype).float().sum()
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_with_a_rounding(
    x: torch.Tensor, out: torch.Tensor, scale: float
) -> torch.Tensor:
    """Roundings of a float argument to an integer that fill a tile of the
    fp8 dtype of ``x``, a row each."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = hl.full([tile], torch.sym_int(scale), dtype=x.dtype)
        out[1, tile] = torch.full_like(x[tile], math.floor(scale))
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_with_an_int_argument(
    x: torch.Tensor, out: torch.Tensor, count: int
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = hl.full([tile], count, dtype=x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _sum_over_a_fill(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Sums over a fill of the fp8 dtype of ``x`` less the fill's number,
    in a tile of the three elements of ``x`` that a block of four holds, a
    row each: of 17, which neither fp8 dtype holds, in two forms, and of
    16, which both hold."""
    for tile in hl.tile(x.size(0), block_size=4):
        out[0, tile] = (torch.full_like(x[tile], 17).float() - 17).sum()
        out[1, tile] = (hl.full([tile], 17, dtype=x.dtype).float() - 17).sum()
        out[2, tile] = (hl.full([tile], 16, dtype=x.dtype).float() - 16).sum()
    return out


_TESTS = {"isnan": _is_nan, "isinf": _is_inf, "signbit": _sign_bit}


def _every_value(
    dtype: torch.dtype, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Every value of a one-byte or a 16-bit dtype once, as a matrix."""
    if dtype.itemsize == 1:
        values = torch.arange(256, dtype=torch.uint8, device=device)
        return values.view(dtype).reshape(16, 16)
    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    return bits.view(dtype).reshape(256, 256)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _to_fp8e5(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(torch.float8_e5m2)
    return out


@functools.cache
def _triton_rounds_fp8e5_ties_to_even() -> bool:
    """Whether Triton converts a float16 tie of two ``float8_e5m2`` values
    to the even one on this GPU, as eager does: 1.125 to 1.0, not 1.25.
    Below CUDA capability 8.9, Triton releases before 3.9 emulate the
    conversion by adding half a unit to the bits, which rounds a tie away
    from zero (KNOWN_GAPS.md, fp8-conversions-before-triton-3-9).  A Helion
    kernel probes it: it lowers the conversion to the same ``tl.cast`` as
    the kernels under test."""
    x = torch.full((16,), 1.125, dtype=torch.float16, device=DEVICE)
    out = torch.empty(16, dtype=torch.float8_e5m2, device=DEVICE)
    return bool((_to_fp8e5(x, out).float() == 1.0).all())


def _skip_without_fp8e4nv(dtype: torch.dtype) -> None:
    """Triton has ``fp8e4nv``, its type for ``float8_e4m3fn``, from CUDA
    capability 8.9 on; ``fp8e5``, for ``float8_e5m2``, has no such bound.
    Non-CUDA platforms (e.g., XPU) do not run the CUDA capability query."""
    if (
        dtype == torch.float8_e4m3fn
        and is_cuda()
        and torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("Triton's fp8e4nv needs CUDA capability 8.9")


def _skip_xpu_before_triton_3_9_e4m3fn(dtype: torch.dtype, reason: str) -> None:
    """Skip XPU ``float8_e4m3fn`` cases whose Triton-XPU < 3.9 lowering differs
    from eager."""
    if (
        dtype == torch.float8_e4m3fn
        and is_xpu()
        and _compat.get_triton_version() < Version("3.9")
    ):
        pytest.skip(reason)


def _every_pair(
    dtype: torch.dtype, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every pair of values of a one-byte dtype once: a value per row in the
    first matrix and per column in the second."""
    byte = torch.arange(256, dtype=torch.uint8, device=device)
    x = byte.reshape(256, 1).expand(256, 256).contiguous().view(dtype)
    y = byte.reshape(1, 256).expand(256, 256).contiguous().view(dtype)
    return x, y


def _eager(
    test: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
) -> torch.Tensor:
    """Eager's ``test`` of ``x``.  For an fp8 dtype it is the test of the
    values in float32, which holds each of them: eager's own test of the fp8
    tensor is the same wherever the installed PyTorch has one for the dtype
    on the tensor's device, and some builds have none."""
    if x.dtype not in _FP8:
        return test(x)
    of_the_values = test(x.to(torch.float32))
    try:
        own = test(x)
    except NotImplementedError:
        return of_the_values
    assert torch.equal(own, of_the_values)
    return of_the_values


def _skip_where_pytorch_has_no_isfinite(dtype: torch.dtype) -> None:
    """Some PyTorch builds raise for ``torch.isfinite`` of a ``float8_e4m3fn``
    tensor before they decompose it, in a kernel's trace as in eager: no
    kernel can be made of it there."""
    try:
        torch.isfinite(torch.zeros(1, dtype=dtype))
    except NotImplementedError as error:
        pytest.skip(f"this PyTorch has no torch.isfinite of this dtype: {error}")


def _skip_reference_mode_without(
    operation: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor
) -> None:
    """Reference mode runs a kernel's statements in eager, on the tensor's
    device: where the installed PyTorch has no ``operation`` for the dtype
    there, the kernel cannot run in that mode."""
    if os.environ.get("HELION_INTERPRET") != "1":
        return
    try:
        operation(x[:1])
    except NotImplementedError as error:
        pytest.skip(f"reference mode runs the kernel in eager, which raises: {error}")


def _flags(x: torch.Tensor, rows: int | None = None) -> torch.Tensor:
    """The output of a test of ``x``, or of ``rows`` compares of it."""
    shape = x.size() if rows is None else (rows, *x.size())
    return torch.zeros(shape, dtype=torch.bool, device=x.device)


def _code(kernel: Kernel[torch.Tensor], *arguments: torch.Tensor) -> str:
    bound = cpu_bind(kernel, arguments)
    return bound.to_code(bound.config_spec.default_config())


def _in_fp32(code: str) -> dict[str, str]:
    """The conversions to fp32 in the code, by the name each is assigned to.
    A value that is cast under its own name is none:
    ``debug_dtype_asserts`` writes ``load = tl.cast(load, tl.float32)`` after
    a float32 node."""
    conversions = re.findall(
        r"^\s*(\w+) = (tl\.cast\((.+), tl\.float32\))$", code, re.MULTILINE
    )
    return {name: cast for name, cast, operand in conversions if operand != name}


def _widened(operand: str, dtype: torch.dtype) -> str:
    """The conversion to fp32 in which ``operand`` of ``dtype`` is tested.
    A 16-bit value is rounded to its dtype first: a quotient of two 16-bit
    tensors is held in fp32 until what reads it casts it."""
    if dtype in _HALVES:
        name = str(dtype).removeprefix("torch.")
        operand = f"tl.cast({operand}, tl.{name})"
    return f"tl.cast({operand}, tl.float32)"


def _tested(code: str, test: str) -> list[str]:
    """What each ``libdevice.<test>`` of the code is given: the load itself,
    or the conversion to fp32 that its operand is assigned."""
    widened = _in_fp32(code)
    operands = re.findall(rf"libdevice\.{test}\((\w+)\)", code)
    return [widened.get(operand, operand) for operand in operands]


def _compares(code: str) -> list[tuple[str, str, str]]:
    """Each compare of two values in the code, in its order: the operator,
    and what it is given: a value as it is named, or the conversion to fp32
    that the operand is assigned."""
    widened = _in_fp32(code)
    compares = re.findall(
        r"^\s*\w+ = (\w+) (==|!=|<=|>=|<|>) (\w+)$", code, re.MULTILINE
    )
    return [
        (operator, widened.get(a, a), widened.get(b, b)) for a, operator, b in compares
    ]


def _constants(code: str) -> dict[str, tuple[str, str]]:
    """The scalar constants of the code, by the name each is assigned to:
    the value and the type as they are written."""
    constants = re.findall(
        r"^\s*(\w+) = tl\.full\(\[\], (.+), (tl\.\w+)\)$", code, re.MULTILINE
    )
    return {name: (value, kind) for name, value, kind in constants}


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16)


def _same(result: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Per element of two 16-bit float tensors: the same bit pattern, so that
    a zero is the same only as the zero of its sign, or a NaN where the other
    has one (which NaN an operation returns is not compared)."""
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    return (_bits(result) == _bits(expected)) | (result.isnan() & expected.isnan())


def _eager_angle(x: torch.Tensor) -> torch.Tensor:
    """Eager's ``torch.angle`` of a 16-bit float tensor: the angle of its
    values in float32, which holds each of them, in the tensor's dtype.
    Eager's own angle of the 16-bit tensor is the same wherever the installed
    PyTorch has one on the tensor's device, and some builds have none."""
    of_the_values = torch.angle(x.to(torch.float32)).to(x.dtype)
    try:
        own = torch.angle(x)
    except NotImplementedError:
        return of_the_values
    assert bool(_same(own, of_the_values).all())
    return of_the_values


def _same_bytes(result: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Per element of two tensors of one dtype: the same bytes, or a NaN in
    both (which NaN a conversion returns is not compared)."""
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    pair = [t.contiguous().view(torch.uint8) for t in (result, expected)]
    same = (pair[0] == pair[1]).view(*result.shape, result.element_size()).all(-1)
    if result.dtype.is_floating_point:
        wide = result.dtype in (torch.float32, torch.float64)
        a, b = (t if wide else t.to(torch.float32) for t in (result, expected))
        same |= a.isnan() & b.isnan()
    return same


def _tl(dtype: torch.dtype) -> str:
    """Triton's name of a dtype."""
    names = {
        torch.bool: "int1",
        torch.float8_e4m3fn: "float8e4nv",
        torch.float8_e5m2: "float8e5",
    }
    return f"tl.{names.get(dtype) or _case_id(dtype)}"


def _expanded(code: str, values: list[str]) -> list[str]:
    """Each of ``values``, names of the code, as one expression of its
    load: each name that the code assigns is replaced by what it is
    assigned."""
    assigned = dict(re.findall(r"^\s*(v_\d+) = (.+)$", code, re.MULTILINE))

    def written(text: str) -> str:
        return re.sub(r"\bv_\d+\b", lambda name: written(assigned[name.group()]), text)

    return [re.sub(r"\bload_\d+\b", "load", written(value)) for value in values]


def _stored(code: str) -> list[str]:
    """What each store of the code stores, as one expression of its load."""
    stored = re.findall(r"^\s*tl\.store\(.+, (v_\d+), \w+\)$", code, re.MULTILINE)
    return _expanded(code, stored)


# The fp32 value of a load, and the fp32 value that an fp64 load is rounded
# to odd in: the nearest fp32 value's bits, one down where that value is
# past the load, with the last bit set where it is not the load.
_WIDENED = "tl.cast(load, tl.float32)"
_ROUNDED_TO_ODD = (
    f"tl.cast(tl.cast({_WIDENED}, tl.int32, bitcast=True)"
    f" - tl.cast(tl.abs(tl.cast({_WIDENED}, tl.float64)) > tl.abs(load), tl.int32)"
    f" | tl.cast(tl.cast({_WIDENED}, tl.float64) != load, tl.int32),"
    " tl.float32, bitcast=True)"
)


def _fp8_of(widened: str, dtype: torch.dtype) -> str:
    """The conversion of the fp32 value ``widened`` to an fp8 dtype as the
    code writes it: Triton's, and for ``float8_e5m2`` the infinity's byte
    (124, with the sign 252) in its place from 61440 on."""
    converted = f"tl.cast({widened}, {_tl(dtype)})"
    if dtype != torch.float8_e5m2:
        return converted
    bits = (
        f"tl.where(tl.abs({widened}) >= 61440.0, "
        f"tl.where({widened} < 0, 252, 124), "
        f"tl.cast({converted}, tl.uint8, bitcast=True))"
    )
    return f"tl.cast(tl.cast({bits}, tl.uint8), tl.float8e5, bitcast=True)"


# The length of the operands of ``_convert_each``: every 16-bit value once.
_LENGTH = 65536
# 1.0625 * (1 + 2**-40): an fp64 number just past the tie of the
# ``float8_e4m3fn`` values 1.0 and 1.125, which fp32 rounds to the tie.
_BESIDE_A_TIE = 1.0625000000009663
# Whether the installed PyTorch converts a float64 to an fp8 dtype with one
# rounding.  PyTorch 2.13 and 2.14 convert it through fp32, which rounds the
# number beside a tie to the tie, and the tie to its even neighbour.
_EAGER_ROUNDS_ONCE = (
    torch.tensor(_BESIDE_A_TIE, dtype=torch.float64)
    .to(torch.float8_e4m3fn)
    .to(torch.float32)
    .item()
    == 1.125
)
# The floats that ``_store_floats`` writes, all within the finite values of
# both fp8 dtypes: 0.3 and 1.1, which neither holds; four numbers a 2**-40th
# beside a tie, on the side of the tie's odd neighbour (in
# ``float8_e4m3fn`` past 1.0625 and before 1.1875, in ``float8_e5m2`` past
# 1.125 and before 1.375), each of which fp32 rounds to the tie; -0.0;
# 448.0, the largest finite value of ``float8_e4m3fn``; and -1e-100, which
# both dtypes round to -0.0.
_WRITTEN_FLOATS = (
    0.3,
    1.1,
    _BESIDE_A_TIE,
    1.18749999999892,
    1.1250000000010232,
    1.3749999999987494,
    -0.0,
    448.0,
    -1e-100,
)


def _doubles(device: torch.device | str) -> torch.Tensor:
    """fp64 values for a conversion to an fp8 dtype.  For both fp8 dtypes:
    every finite value; every tie of two adjacent ones, and of the largest
    one with the value that would follow it; and beside each tie the fp64
    values a 2**-40th of it away, which are nearer to the tie than to any
    other fp32 value, so that the nearest fp32 value of each is the tie.
    Then infinities, a NaN and values past both dtypes."""
    values = []
    for dtype in _FP8:
        every = _every_value(dtype, device).reshape(-1).to(torch.float64)
        finite = every[every.isfinite()].unique()
        after = 2 * finite[-1:] - finite[-2:-1]
        ties = (torch.cat([finite[1:], after]) + finite) / 2
        ties = torch.cat([-ties[-1:], ties])
        values += [finite, ties, ties * (1 + 2.0**-40), ties * (1 - 2.0**-40)]
    infinity = float("inf")
    past = [infinity, -infinity, float("nan"), 1e300, -1e300, 61439.99, -61439.99]
    values.append(torch.tensor(past, dtype=torch.float64, device=device))
    one = torch.cat(values)
    return one.repeat(-(-_LENGTH // one.numel()))[:_LENGTH]


def _rounded_once(doubles: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The fp64 ``doubles`` of ``_doubles`` converted to the fp8 ``dtype``
    with one rounding, without eager's conversion of a float64 (PyTorch 2.13
    and 2.14 convert it through fp32: ``_EAGER_ROUNDS_ONCE``).  A double
    that fp32 holds is converted from fp32, which is one rounding.  One that
    fp32 does not hold is converted from the fp32 value that follows its
    nearest one on the double's side: the nearest one may be a tie of two
    values of the dtype, and the one that follows it is on the double's side
    of that tie.  (No double of ``_doubles`` has a tie there: beside a tie,
    its nearest fp32 value is the tie.)"""
    nearest = doubles.to(torch.float32)
    held = nearest.to(torch.float64)
    side = torch.where(doubles > held, math.inf, -math.inf).to(torch.float32)
    following = torch.nextafter(nearest, side)
    return torch.where(held == doubles, nearest, following).to(dtype)


def _longs(device: torch.device | str) -> torch.Tensor:
    """int64 values for a conversion to an fp8 dtype: every integer from
    -2048 to 63487, which is past the largest finite value of both dtypes
    and past the first value that ``float8_e5m2`` rounds to an infinity,
    with integers past 2**24 and the dtype's extremes in the first places."""
    values = torch.arange(-2048, _LENGTH - 2048, dtype=torch.int64, device=device)
    info = torch.iinfo(torch.int64)
    first = [
        2**24 + 1,
        -(2**24) - 1,
        2**31,
        -(2**31) - 1,
        2**62 + 1,
        info.max,
        info.min,
    ]
    values[: len(first)] = torch.tensor(first, dtype=torch.int64, device=device)
    return values


def _wide_floats(device: torch.device | str) -> torch.Tensor:
    """fp64 values for a conversion to uint8: every integer from -1024 to
    1023 and each plus 0.75; the integers around 65536; the odd integers
    that follow 2**24, which fp32 does not hold; powers of two up to 2**62,
    each with the integer below it, and their negatives; the least int64
    value and the largest fp64 value below 2**63.  Then values that int64
    does not hold, which eager's conversion is not defined for: 2**63,
    1e30, the infinities and a NaN."""
    whole = torch.arange(-1024, 1024, dtype=torch.float64, device=device)
    around = torch.arange(65280, 66048, dtype=torch.float64, device=device)
    odd = 2.0**24 + 1 + 2 * torch.arange(256, dtype=torch.float64, device=device)
    powers = 2.0 ** torch.arange(8, 63, dtype=torch.float64, device=device)
    infinity = float("inf")
    ends = [-(2.0**63), 2.0**63 - 1024, 2.0**63, 1e30, -1e30, infinity, -infinity]
    ends.append(float("nan"))
    one = torch.cat(
        [
            whole,
            whole + 0.75,
            around,
            odd,
            powers,
            powers - 1,
            -powers,
            1 - powers,
            torch.tensor(ends, dtype=torch.float64, device=device),
        ]
    )
    return one.repeat(-(-_LENGTH // one.numel()))[:_LENGTH]


def _held_by_int64(values: torch.Tensor) -> torch.Tensor:
    """Per float: finite and a value of int64 once its fraction is dropped,
    which is where eager's conversion of it to uint8 is defined."""
    wide = values.to(torch.float64)
    return wide.isfinite() & (wide >= -(2.0**63)) & (wide < 2.0**63)


@_READS_CODE
@pytest.mark.cpu_render
def test_isnan_of_packed_fp4_bytes_is_false_for_every_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test of a byte is the byte compared with itself, not
    ``libdevice.isnan``; in Triton's CPU interpreter it is False for every
    byte value, as in eager."""
    x = _every_value(torch.float4_e2m1fn_x2)
    code = _code(_is_nan, x, _flags(x))
    assert "libdevice.isnan" not in code
    flags = interpret_triton_selection(
        code, (x, _flags(x)), tmp_path / "is_nan.py", monkeypatch
    )
    assert isinstance(flags, torch.Tensor)
    assert torch.equal(flags, torch.isnan(x))
    assert not flags.any()


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize(("dtype", "test"), _IN_FP32, ids=_case_id)
def test_a_narrow_float_is_tested_in_fp32(dtype: torch.dtype, test: str) -> None:
    x = _every_value(dtype)
    code = _code(_TESTS[test], x, _flags(x))
    assert _tested(code, test) == [_widened("load", dtype)]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_the_sign_of_a_16_bit_float_is_its_bit(dtype: torch.dtype) -> None:
    """Rounded to its dtype first, as a test in fp32 is: a GPU's conversion
    of a float16 NaN to fp32 is the canonical NaN, whose sign is not set."""
    x = _every_value(dtype)
    code = _code(_sign_bit, x, _flags(x))
    name = str(dtype).removeprefix("torch.")
    assert f"tl.cast(load, tl.{name}).to(tl.int16, bitcast=True) < 0" in code
    assert "libdevice.signbit" not in code


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_a_16_bit_quotient_is_rounded_before_it_is_tested(dtype: torch.dtype) -> None:
    """The quotient of two 16-bit tensors is an fp32 value until what reads
    it casts it: the test casts it to its dtype, as eager has it, and then
    to fp32."""
    x = _every_value(dtype)
    code = _code(_is_inf_of_a_quotient, x, x, _flags(x))
    assert "v_0 = load / load_1" in code
    assert _tested(code, "isinf") == [_widened("v_0", dtype)]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_an_operation_made_of_the_tests_tests_in_fp32(dtype: torch.dtype) -> None:
    """``torch.fmax`` asks whether its second operand is a NaN, and
    ``torch.nan_to_num`` and ``torch.angle`` whether their operand is: of
    16-bit floats, in fp32.  ``torch.angle`` asks for the sign of its operand
    as well, its bit, where the installed PyTorch's angle reads the sign bit
    (eager's angle of -0.0 is pi there; where it compares with zero it is
    0.0, and the kernel has that compare and no sign)."""
    x = _every_value(dtype)
    code = _code(_fmax, x, x, torch.empty_like(x))
    assert _tested(code, "isnan") == [_widened("load_1", dtype)]
    code = _code(_nan_to_num, x, torch.empty_like(x))
    assert _tested(code, "isnan") == [_widened("load", dtype)]
    code = _code(_angle, x, torch.empty_like(x))
    assert _tested(code, "isnan") == [_widened("load", dtype)]
    reads_the_sign_bit = torch.angle(torch.tensor(-0.0, dtype=dtype)).item() != 0.0
    name = str(dtype).removeprefix("torch.")
    the_bit = f"tl.cast(load, tl.{name}).to(tl.int16, bitcast=True) < 0"
    assert (the_bit in code) == reads_the_sign_bit
    assert "libdevice.signbit" not in code


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize(("dtype", "test"), _AS_BEFORE, ids=_case_id)
def test_another_dtype_is_tested_as_before(dtype: torch.dtype, test: str) -> None:
    x = torch.zeros(16, 16, dtype=torch.uint8).view(dtype)
    code = _code(_TESTS[test], x, _flags(x))
    assert _tested(code, test) == ["load"]


@_READS_CODE
@pytest.mark.cpu_render
def test_isnan_of_the_float32_operand_of_a_mixed_fmax_is_tested_as_before() -> None:
    """``torch.fmax`` of a float16 and a float32 tensor asks whether the
    float32 one is a NaN: the load itself."""
    x = torch.zeros(16, 16, dtype=torch.float16)
    y = torch.zeros(16, 16, dtype=torch.float32)
    code = _code(_fmax, x, y, torch.empty_like(y))
    assert _tested(code, "isnan") == ["load_1"]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_remainder_of_16_bit_floats_converts_only_its_loads(dtype: torch.dtype) -> None:
    """``torch.remainder`` asks for the signs of a remainder and a divisor
    that it already holds in fp32: they are not converted again, and the
    only conversions to fp32 in its code are those of the two loads."""
    x = torch.ones(16, 16, dtype=dtype)
    code = _code(_remainder, x, x, torch.empty_like(x))
    converted = re.findall(r"= tl\.cast\((\w+), tl\.float32\)$", code, re.MULTILINE)
    assert sorted(converted) == ["load", "load_1"]
    assert len(re.findall(r"libdevice\.signbit\(", code)) == 2


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_fp8_values_are_compared_in_fp32(dtype: torch.dtype) -> None:
    """Each of the six compares of two fp8 tensors compares the conversions
    of its two loads."""
    x = _every_value(dtype)
    code = _code(_compare_each, x, x, _flags(x, rows=6))
    loads = iter(["load", *(f"load_{number}" for number in range(1, 12))])
    assert _compares(code) == [
        (
            operator,
            f"tl.cast({next(loads)}, tl.float32)",
            f"tl.cast({next(loads)}, tl.float32)",
        )
        for operator in _COMPARES.values()
    ]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_number_compared_with_an_fp8_value_is_what_eager_converts_it_to(
    dtype: torch.dtype,
) -> None:
    """0.3 is written as the fp32 constant 0.3125, and 1e9 as the value that
    the dtype saturates to; ``0.3 >= x`` is ``x <= 0.3``."""
    x = _every_value(dtype)
    code = _code(_compare_with_numbers, x, _flags(x, rows=5))
    large = "448.0" if dtype is torch.float8_e4m3fn else "float('inf')"
    constants = _constants(code)
    assert list(constants.values()) == [
        *[("0.3125", "tl.float32")] * 4,
        (large, "tl.float32"),
    ]
    operators = ["==", "!=", ">", "<=", "=="]
    loads = ["load", "load_1", "load_2", "load_3", "load_4"]
    assert _compares(code) == [
        (operator, f"tl.cast({load}, tl.float32)", f"tl.cast({constant}, tl.float32)")
        for operator, load, constant in zip(operators, loads, constants, strict=True)
    ]


@_READS_CODE
@pytest.mark.cpu_render
def test_the_number_is_converted_on_the_cpu_under_another_default_device() -> None:
    """The code of a bound kernel has the same constants when it is made
    under a default device that holds no values."""
    x = _every_value(torch.float8_e4m3fn)
    bound = cpu_bind(_compare_with_numbers, (x, _flags(x, rows=5)))
    with torch.device("meta"):
        code = bound.to_code(bound.config_spec.default_config())
    assert list(_constants(code).values()) == [
        *[("0.3125", "tl.float32")] * 4,
        ("448.0", "tl.float32"),
    ]


def _record_other_objects(bound: BoundKernel[torch.Tensor]) -> None:
    """Replace the operation that the tracer recorded for each node of a
    bound kernel by another object with the same schema, which is what
    ``copy.copy`` makes of an operation where ``OpOverload`` has no
    ``__copy__``."""
    for info in bound.host_function.device_ir.graphs:
        for node in info.graph.nodes:
            written = node.meta.get("original_aten")
            if isinstance(written, torch._ops.OpOverload):
                twin = object.__new__(type(written))
                twin.__dict__.update(written.__dict__)
                node.meta["original_aten"] = twin


@_READS_CODE
@pytest.mark.cpu_render
def test_a_written_compare_is_known_by_the_schema_of_what_the_tracer_recorded() -> None:
    """The tracer records a copy of the operation that the author called.
    Under a PyTorch whose copy of an operation is another object, the
    recorded ``aten.eq.Scalar`` is not the node's target, and the compare is
    the author's all the same: its number is written as eager converts it.
    ``torch.isposinf``, whose recorded operation has another schema, keeps
    its constant."""
    x = _every_value(torch.float8_e4m3fn)
    bound = cpu_bind(_compare_with_numbers, (x, _flags(x, rows=5)))
    _record_other_objects(bound)
    code = bound.to_code(bound.config_spec.default_config())
    assert list(_constants(code).values()) == [
        *[("0.3125", "tl.float32")] * 4,
        ("448.0", "tl.float32"),
    ]
    y = _every_value(torch.float8_e5m2)
    bound = cpu_bind(_is_pos_inf, (y, _flags(y)))
    _record_other_objects(bound)
    code = bound.to_code(bound.config_spec.default_config())
    assert list(_constants(code).values()) == [("float('inf')", "tl.float8e5")]


@_READS_CODE
@pytest.mark.cpu_render
def test_the_number_of_a_compare_that_a_decomposition_wrote_is_as_before() -> None:
    """``torch.isposinf`` is ``x == inf``, and means an infinity: it stays a
    constant of the fp8 dtype, which ``float8_e5m2`` holds, and is converted
    with the load."""
    x = _every_value(torch.float8_e5m2)
    code = _code(_is_pos_inf, x, _flags(x))
    constants = _constants(code)
    assert list(constants.values()) == [("float('inf')", "tl.float8e5")]
    (constant,) = constants
    assert _compares(code) == [
        ("==", "tl.cast(load, tl.float32)", f"tl.cast({constant}, tl.float32)")
    ]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", [*_HALVES, torch.float32], ids=_case_id)
def test_wider_floats_are_compared_as_before(dtype: torch.dtype) -> None:
    x = torch.zeros(16, 16, dtype=dtype)
    code = _code(_compare_each, x, x, _flags(x, rows=6))
    loads = iter(["load", *(f"load_{number}" for number in range(1, 12))])
    assert _compares(code) == [
        (operator, next(loads), next(loads)) for operator in _COMPARES.values()
    ]
    code = _code(_compare_with_numbers, x, _flags(x, rows=5))
    constants = _constants(code)
    assert {kind for _, kind in constants.values()} == {f"tl.{_case_id(dtype)}"}
    loads = ["load", "load_1", "load_2", "load_3", "load_4"]
    assert [(a, b) for _, a, b in _compares(code)] == list(
        zip(loads, constants, strict=True)
    )


@_READS_CODE
@pytest.mark.cpu_render
def test_interpreted_bfloat16_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every pair, including opposite zeros, equal NaN words, and in a
    # mixed comparison a value between two consecutive bf16 numbers.
    tiny = 2.0**-133
    numbers = [-math.inf, -2, -1, -tiny, -0.0, 0.0, tiny, 1, math.inf, math.nan]
    values = torch.tensor(numbers, dtype=torch.bfloat16)
    x = values.expand(values.numel(), -1).contiguous()
    y = x.T.contiguous()
    for other in (y, y.float() + 2.0**-10):
        args = (x, other, _flags(x, 6))
        actual = interpret_triton_selection(
            _code(_compare_each, *args),
            args,
            tmp_path / f"{other.dtype}.py",
            monkeypatch,
        )
        expected = [getattr(torch, op)(x, other) for op in _COMPARES]
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual, torch.stack(expected))


@_READS_CODE
@pytest.mark.cpu_render
def test_interpreted_bfloat16_widening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the default launcher under TRITON_INTERPRET. Each bf16 word
    occupies the high half of an fp32 word, even for subnormals and NaNs."""
    from triton.runtime.interpreter import interpreter_builder

    x = _every_value(torch.bfloat16).flatten()
    out = torch.empty((2, x.numel()), dtype=torch.float32)
    path = tmp_path / "widen.py"
    path.write_text(_code(_convert, x, out))
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    cast = interpreter_builder.cast_impl
    got = load_generated_module(path)._convert(x, out)
    assert interpreter_builder.cast_impl == cast
    expected = x.view(torch.int16).int() << 16
    assert torch.equal(got.view(torch.int32), expected.expand_as(got))


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.int32, torch.uint64, torch.float16, torch.float64],
    ids=_case_id,
)
def test_interpreted_bfloat16_cast_and_store(
    dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both an explicit cast and an implicit store must convert the number."""
    if dtype == torch.uint64:
        values = [0, 1, 255, 257, 259, 2**63, 3 * 2**62, 2**64 - 1]
    elif dtype.is_floating_point:
        values = [-0.0, 1, -1.5, 1 + 2**-8, -259, 2.0**-133, math.inf, -math.inf]
    else:
        values = [0, 1, -1, 257, -259, 65535, -(2**31), 2**31 - 1]
    x = torch.tensor(values, dtype=dtype)
    out = torch.empty(2, x.numel(), dtype=torch.bfloat16)
    got = interpret_triton_selection(
        _code(_convert, x, out), (x, out), tmp_path / "to_bf16.py", monkeypatch
    )
    assert isinstance(got, torch.Tensor)
    assert torch.equal(
        got.view(torch.int16), x.bfloat16().view(torch.int16).expand_as(got)
    )


def test_interpreted_bfloat16_direct_casts() -> None:
    """Some frontends route bf16 through fp32 before calling the builder.
    Exercise direct casts too, including the signed and unsigned paths."""
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle
    from triton.runtime.interpreter import interpreter_builder as builder

    from helion.runtime.triton.launcher import _interpret_bfloat16

    x = torch.tensor([-0.0, 1.5, -2.75, 0.125, 255], dtype=torch.bfloat16)
    src = TensorHandle(x.view(torch.uint16).numpy(), tl.bfloat16)
    with _interpret_bfloat16():
        for ty, dtype in (
            (tl.int1, torch.bool),
            (tl.int32, torch.int32),
            (tl.uint8, torch.uint8),
            (tl.float16, torch.float16),
            (tl.float64, torch.float64),
        ):
            got = builder.cast_impl(src, ty)
            assert got.dtype == ty
            assert torch.equal(torch.from_numpy(got.data), x.to(dtype))
        bits = builder.create_bitcast(src, tl.uint16)
        assert torch.equal(torch.from_numpy(bits.data), x.view(torch.uint16))

        # Direct Triton casts round once. Some eager versions round large
        # integers through fp32, landing exactly on a bf16 midpoint instead.
        # Walk away from zero across the first midpoint past each base.
        for ty, dtype, base, half, delta in (
            (tl.int32, torch.int32, -(2**24), -(2**16), -1),
            (tl.uint64, torch.uint64, 2**63, 2**55, 1),
            (tl.float64, torch.float64, 1.0, 2.0**-8, 2.0**-40),
        ):
            mid = base + half
            values = torch.tensor([mid - delta, mid, mid + delta], dtype=dtype)
            words = builder.cast_impl(TensorHandle(values.numpy(), ty), tl.bfloat16)
            expected = [base, base, base + 2 * half]
            assert (
                torch.from_numpy(words.data).view(torch.bfloat16).tolist() == expected
            )


def test_interpreted_bfloat16_rounding() -> None:
    """Newer builders route both conversions through cast_impl with a mode."""
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle
    from triton.runtime.interpreter import _ir
    from triton.runtime.interpreter import interpreter_builder as builder

    from helion.runtime.triton.launcher import _interpret_bfloat16

    # Halfway between adjacent bf16 values, with an odd low bit below the tie.
    x = np.array([1 + 3 * 2**-8, -1 - 3 * 2**-8], dtype=np.float32)
    src = TensorHandle(x, tl.float32)
    with _interpret_bfloat16():
        nearest = builder.create_fp_trunc(src, tl.bfloat16)
        truncated = builder.create_fp_to_fp(src, tl.bfloat16, _ir.ROUNDING_MODE.RTZ)
    assert nearest.dtype == truncated.dtype == tl.bfloat16
    assert nearest.data.tolist() == [0x3F82, 0xBF82]
    assert truncated.data.tolist() == [0x3F81, 0xBF81]


def test_interpreted_bfloat16_builder_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise TileIR's extra arguments even on Triton with the older API."""
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle
    from triton.runtime.interpreter import _ir
    from triton.runtime.interpreter import interpreter_builder as builder

    from helion.runtime.triton.launcher import _interpret_bfloat16

    binary, cast = Mock(), Mock()
    monkeypatch.setattr(builder, "binary_op", binary)
    monkeypatch.setattr(builder, "cast_impl", cast)
    x = TensorHandle(np.array([-1.0, 1 + 3 * 2**-8], dtype=np.float32), tl.float32)
    with _interpret_bfloat16():
        a = builder.cast_impl(x, tl.bfloat16, _ir.ROUNDING_MODE.RTNE)
        assert a.data.tolist() == [0xBF80, 0x3F82]
        pred = builder.binary_op(a, builder.get_bf16(0), np.less, tl.int1)
        assert pred.dtype == tl.int1
        assert pred.data.tolist() == [True, False]
        binary.assert_not_called()
        cast.assert_not_called()

        # Non-bf16 comparisons and casts still need the original builder's
        # result type and rounding. RTZ must never take our nearest-even path.
        assert (
            builder.binary_op(x, x, np.equal, ret_type=tl.int1) is binary.return_value
        )
        binary.assert_called_once_with(x, x, np.equal, tl.int1)
        for dst, mode in (
            (tl.float16, _ir.ROUNDING_MODE.RTNE),
            (tl.bfloat16, _ir.ROUNDING_MODE.RTZ),
        ):
            assert builder.cast_impl(x, dst, rounding_mode=mode) is cast.return_value
            cast.assert_called_with(x, dst, mode)

        # An fp8 byte encodes a float. Only Triton knows how to decode it.
        fp8 = TensorHandle(np.array([0x38], dtype=np.uint8), tl.float8e4nv)
        assert builder.cast_impl(fp8, tl.bfloat16) is cast.return_value
        cast.assert_called_with(fp8, tl.bfloat16)
        assert (
            builder.cast_impl(a, tl.float8e4nv, _ir.ROUNDING_MODE.RTNE)
            is cast.return_value
        )
        cast.assert_called_with(a, tl.float8e4nv, _ir.ROUNDING_MODE.RTNE)


def test_interpreted_bfloat16_arithmetic() -> None:
    """Check physical bf16 operands without the compiler's fp32 load promotion."""
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle
    from triton.runtime.interpreter import interpreter_builder as builder

    from helion.runtime.triton.launcher import _interpret_bfloat16

    x = torch.tensor([-2, 1, -0.0, 2.0**-133, -3, 1.5], dtype=torch.bfloat16)
    y = torch.tensor([1, 2.0**-8, -0.0, 2, -4, -2], dtype=torch.bfloat16)
    a = TensorHandle(x.view(torch.uint16).numpy(), tl.bfloat16)
    b = TensorHandle(y.view(torch.uint16).numpy(), tl.bfloat16)
    with _interpret_bfloat16():
        for result, expected in (
            # Triton 3.8+ delegates create_fneg to this operation. The
            # 3.7 interpreter also has unary_op but lacks create_fneg.
            (builder.unary_op(a, np.negative), -x),
            (builder.create_fadd(a, b), x + y),
            (builder.create_fsub(a, b), x - y),
            (builder.create_fmul(a, b), x * y),
            (builder.create_maximumf(a, b), torch.maximum(x, y)),
        ):
            assert result.dtype == tl.bfloat16
            assert torch.equal(
                torch.from_numpy(result.data), expected.view(torch.uint16)
            )


def test_interpreted_bfloat16_fma_and_dot() -> None:
    """The same bf16 operands give a bf16 fma and an fp32 dot."""
    import triton
    import triton.language as tl

    @triton.jit
    def products(x, y, fused, acc):
        i = tl.arange(0, 16)
        offsets = i[:, None] * 16 + i[None, :]
        a = tl.load(x + offsets)
        b = tl.load(y + offsets)
        tl.store(fused + offsets, tl.fma(a, b, a))
        tl.store(acc + offsets, tl.dot(a, b, tl.load(acc + offsets)))

    x = torch.ones(16, 16, dtype=torch.bfloat16)
    y = torch.ones_like(x)
    # Cancellation exposes any rounding of the product before the add.
    x[0, 0] = -1.5
    y[0, 0] = -1 - 2**-7
    fused = torch.empty_like(x)
    acc = torch.zeros(16, 16, dtype=torch.float32)
    acc[0, 0] = 2**-10
    expected = x.float() @ y.float() + acc
    interpret_triton_kernel(products, (1,), x, y, fused, acc)
    assert torch.equal(fused, (x.float() * y.float() + x.float()).bfloat16())
    assert torch.equal(acc, expected)


@pytest.mark.parametrize("missing", [False, True])
def test_interpreted_bfloat16_constant_scope(
    monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """Check constants in both host modes, including cleanup on error."""
    from triton.runtime.interpreter import InterpreterBuilder
    from triton.runtime.interpreter import interpreter_builder as builder

    from helion.runtime.triton.launcher import _interpret_bfloat16

    if missing:
        monkeypatch.delattr(InterpreterBuilder, "get_bf16", raising=False)
    constant = getattr(builder, "get_bf16", None)
    cast, binary, unary = builder.cast_impl, builder.binary_op, builder.unary_op
    fma, dot = builder.create_fma, builder.create_dot

    def check(flush: bool) -> None:
        if not torch.set_flush_denormal(flush) and flush:
            return
        with pytest.raises(RuntimeError, match="launch failed"), _interpret_bfloat16():
            # Even and odd ties, exponent carry, zero sign and subnormals.
            values = [1 + 2**-8, 1 + 3 * 2**-8, 2 - 2**-8, -0.0, 2**-133, -3 * 2**-133]
            words = [builder.get_bf16(value).data.item() for value in values]
            assert words == [0x3F80, 0x3F82, 0x4000, 0x8000, 1, 0x8003]
            # Halving a subnormal puts the product halfway between -1
            # and -2 units of the least subnormal.
            product = builder.create_fmul(
                builder.get_bf16(-3 * 2**-133), builder.get_bf16(0.5)
            )
            assert product.data.item() == 0x8002
            # A tiny negative addend breaks a midpoint tie even when the
            # sum in fp64 would be indistinguishable from the product.
            result = builder.create_fma(
                builder.get_bf16(1.5),
                builder.get_bf16(1 + 2**-7),
                builder.get_bf16(-(2**-133)),
            )
            assert result.data.item() == 0x3FC1
            raise RuntimeError("launch failed")
        assert getattr(builder, "get_bf16", None) == constant
        assert (builder.cast_impl, builder.binary_op) == (cast, binary)
        assert builder.unary_op == unary
        assert (builder.create_fma, builder.create_dot) == (fma, dot)

    # The worker's denormal setting ends with its thread.
    with ThreadPoolExecutor(max_workers=1) as worker:
        for flush in (False, True):
            worker.submit(check, flush).result()


def _converted(source: torch.dtype, target: torch.dtype) -> list[str]:
    """What the two stores of ``_convert`` store for a tensor of ``source``
    and an output of ``target``."""
    x = torch.zeros(64 * source.itemsize, dtype=torch.uint8).view(source)
    out = torch.zeros(2 * 64 * target.itemsize, dtype=torch.uint8).view(target)
    return _stored(_code(_convert, x, out.reshape(2, 64)))


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_conversion_that_triton_lacks_goes_through_fp32(dtype: torch.dtype) -> None:
    """Triton refuses to convert a bool or an integer to an fp8 dtype and
    an fp8 value to one of them, and its compiler fails on a conversion
    between the two fp8 dtypes.  Each is the conversion to fp32, which
    holds every fp8 value and every integer that an fp8 dtype can tell from
    its neighbours, and Triton's conversion of the fp32 value.  To uint8
    the fp32 value goes through int64, as eager's does: a negative value
    keeps its low byte, where Triton's cast of the fp32 value gives 0."""
    (other,) = set(_FP8) - {dtype}
    for source in (torch.bool, torch.int8, torch.int64, torch.uint8, torch.uint64):
        assert _converted(source, dtype) == [_fp8_of(_WIDENED, dtype)] * 2, source
        through = f"tl.cast({_WIDENED}, {_tl(source)})"
        if source == torch.uint8:
            through = f"tl.cast(tl.cast({_WIDENED}, tl.int64), tl.uint8)"
        assert _converted(dtype, source) == [through] * 2, source
    assert _converted(other, dtype) == [_fp8_of(_WIDENED, dtype)] * 2
    through = f"tl.cast({_WIDENED}, tl.float64)"
    assert _converted(dtype, torch.float64) == [through] * 2


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_an_fp64_value_is_rounded_to_odd_on_its_way_to_fp8(dtype: torch.dtype) -> None:
    """Triton's compiler fails on a conversion of an fp64 value to an fp8
    dtype.  Eager rounds the value once.  The nearest fp32 value of one that
    lies beside a tie of two fp8 values is the tie, whichever side the value
    is on, so the fp32 value it goes through is the one toward zero with its
    last bit set where the value is not that one."""
    assert _converted(torch.float64, dtype) == [_fp8_of(_ROUNDED_TO_ODD, dtype)] * 2


@_READS_CODE
@pytest.mark.cpu_render
def test_a_float_past_float8_e5m2_becomes_an_infinity() -> None:
    """Triton's conversion of a float to ``float8_e5m2`` gives the largest
    finite value, 57344, for every value past it, an infinity included.
    Eager rounds: from 61440 on, the tie of 57344 and 65536, the result is
    an infinity.  The byte of the infinity replaces Triton's from there on,
    for every dtype that is converted to ``float8_e5m2``; Triton's
    conversion to ``float8_e4m3fn``, whose largest value eager gives as
    well, stays the one cast it was."""
    e4m3, e5m2 = _FP8
    for source in (*_HALVES, torch.float32):
        assert _converted(source, e5m2) == [_fp8_of(_WIDENED, e5m2)] * 2, source
        assert _converted(source, e4m3) == ["tl.cast(load, tl.float8e4nv)"] * 2, source


@_READS_CODE
@pytest.mark.cpu_render
def test_triton_converts_an_fp8_value_to_a_wider_float_itself() -> None:
    """Triton's conversion of an fp8 value to fp16, to fp32 and, for
    ``float8_e4m3fn``, to bf16 is the one cast it was.  Its conversion of
    ``float8_e5m2`` to bf16 turns the infinities and the NaNs into finite
    values: that one goes through fp32."""
    e4m3, e5m2 = _FP8
    for source in _FP8:
        for target in (torch.float16, torch.float32):
            direct = f"tl.cast(load, {_tl(target)})"
            assert _converted(source, target) == [direct] * 2, (source, target)
    assert _converted(e4m3, torch.bfloat16) == ["tl.cast(load, tl.bfloat16)"] * 2
    through = f"tl.cast({_WIDENED}, tl.bfloat16)"
    assert _converted(e5m2, torch.bfloat16) == [through] * 2


@_READS_CODE
@pytest.mark.cpu_render
def test_a_float_converted_to_uint8_goes_through_int64() -> None:
    """Triton's cast of a float to uint8 is 0 for -1.0 or less and 255 for
    65536.0 or more.  Eager converts through int64 and keeps the low byte:
    -1.0 is 255 and 65536.0 is 0.  So does the code, for a float16, a
    bfloat16, a float32 and a float64 value; the float64 value is converted
    to int64 itself, not through fp32, which does not hold each of its
    integers.  A conversion to another integer dtype stays Triton's cast:
    eager's is C's there, which is undefined outside the dtype."""
    through = "tl.cast(tl.cast(load, tl.int64), tl.uint8)"
    as_before = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint16)
    for source in (*_HALVES, torch.float32, torch.float64):
        assert _converted(source, torch.uint8) == [through] * 2, source
        for target in as_before:
            direct = f"tl.cast(load, {_tl(target)})"
            assert _converted(source, target) == [direct] * 2, (source, target)
    # An integer converted to uint8 keeps its low byte in Triton's cast.
    for source in (torch.int8, torch.int32, torch.int64):
        assert _converted(source, torch.uint8) == ["tl.cast(load, tl.uint8)"] * 2


def _negative_zero_by_its_bits() -> str:
    """The backend's literal of a negative zero, which is its bits
    (``TritonBackend.scalar_literal_expr``), as the generated code prints
    it: the hexadecimal number as a decimal one."""
    return ast.unparse(ast.parse(TritonBackend().scalar_literal_expr(-0.0)))


def _negative_zeros_as_numbers(code: str) -> str:
    """The code with ``-0.0`` for the backend's literal of a negative zero."""
    return code.replace(_negative_zero_by_its_bits(), "-0.0")


def _stored_numbers(code: str) -> list[str]:
    """The numbers that the stores of the code store, as they are written;
    a negative zero that the backend writes by its literal, as ``-0.0``."""
    code = _negative_zeros_as_numbers(code)
    return re.findall(r"^\s*tl\.store\(.+, (-?[\w.]+), \w+\)$", code, re.MULTILINE)


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_an_integer_written_for_an_fp8_tensor_is_stored_as_a_float(
    dtype: torch.dtype,
) -> None:
    """Triton converts a float that it stores into an fp8 tensor and refuses
    an integer.  An integer that the kernel writes within the dtype's finite
    values is written as the float that eager stores for it: the value of
    the dtype that the integer converts to (16.0 for 17)."""
    out = torch.zeros(5 * 64, dtype=torch.uint8).view(dtype).reshape(5, 64)
    code = _code(_store_integers, out)
    assert _stored_numbers(code) == ["0.0", "2.0", "16.0", "-448.0", "1.0"]
    expected = out.clone()
    for row, number in enumerate((0, 2, 17, -448, True)):
        expected[row, :] = number
    stored = expected.to(torch.float32)[:, 0].tolist()
    assert [float(text) for text in _stored_numbers(code)] == stored


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_float_written_for_an_fp8_tensor_is_rounded_once(dtype: torch.dtype) -> None:
    """Triton converts a float that it stores into an fp8 tensor through
    fp32, which rounds a number beside a tie of two values of the dtype to
    the tie, and the tie to its even neighbour.  A float that the kernel
    writes within the dtype's finite values is written as the value that
    the installed eager stores for it: rounded once, but under a PyTorch
    that converts a float64 through fp32 itself (``_EAGER_ROUNDS_ONCE``).
    A negative zero among those values is written by the backend's literal,
    its bits, where the number is not a zero: -1e-100, which the dtype
    rounds to -0.0.  The written -0.0 stays as it is written, as every
    other written -0.0 does (KNOWN_GAPS.md,
    ``written-negative-zero-is-positive-zero-under-triton-3-7-and-3-8``)."""
    out = torch.zeros(9 * 64, dtype=torch.uint8).view(dtype).reshape(9, 64)
    code = _code(_store_floats, out)
    expected = out.clone()
    for row, number in enumerate(_WRITTEN_FLOATS):
        expected[row, :] = number
    stored = expected.to(torch.float32)[:, 0].tolist()
    numbers = _stored_numbers(code)
    assert [float(text) for text in numbers] == stored
    assert [row for row, text in enumerate(numbers) if text == "-0.0"] == [6, 8]
    stores = re.findall(r"^\s*tl\.store\(.+\)$", code, re.MULTILINE)
    assert len(stores) == len(_WRITTEN_FLOATS)
    by_its_bits = _negative_zero_by_its_bits()
    assert re.search(r", -0\.0, \w+\)$", stores[6])
    assert [row for row, text in enumerate(stores) if by_its_bits in text] == [8]
    # Through fp32 the two numbers beside a tie of this dtype are the tie,
    # which is rounded to its even neighbour, and the others are the same.
    singles = torch.tensor(_WRITTEN_FLOATS, dtype=torch.float32)
    rounded_twice = singles.to(dtype).to(torch.float32).tolist()
    if not _EAGER_ROUNDS_ONCE:
        assert stored == rounded_twice
        return
    written = {
        torch.float8_e4m3fn: "0.3125 1.125 1.125 1.125 1.125 1.375 -0.0 448.0 -0.0",
        torch.float8_e5m2: "0.3125 1.0 1.0 1.25 1.25 1.25 -0.0 448.0 -0.0",
    }
    assert numbers == written[dtype].split()
    beside = [2, 3] if dtype == torch.float8_e4m3fn else [4, 5]
    rows = range(len(stored))
    assert [row for row in rows if rounded_twice[row] != stored[row]] == beside


@_READS_CODE
@pytest.mark.cpu_render
def test_a_float_stored_into_float8_e5m2_is_an_infinity_from_61440_on() -> None:
    """Triton's store converts a float number as its cast converts a
    tensor's elements: into ``float8_e5m2`` an infinity is the largest
    finite value, where eager stores the infinity.  A float number that is
    not written within the dtype's finite values, an infinity or a float
    argument, is stored as an element is converted: Triton's value, and the
    byte of the infinity from 61440 on.  The store into ``float8_e4m3fn``,
    which has no infinity, is as it was."""
    e4m3, e5m2 = (
        torch.zeros(3 * 64, dtype=torch.uint8).view(dtype).reshape(3, 64)
        for dtype in _FP8
    )
    code = _code(_store_infinities, e5m2, 2.5)
    for number in ("1e309", "-1e309", "scale"):
        stored = _fp8_of(number, torch.float8_e5m2)
        assert code.count(f", {stored}, None)") == 1, number
    assert _stored_numbers(code) == []
    numbers = _stored_numbers(_code(_store_infinities, e4m3, 2.5))
    assert numbers == ["1e309", "-1e309", "scale"]


@_READS_CODE
@pytest.mark.cpu_render
def test_an_integer_past_an_fp8_dtype_is_stored_as_it_is_written() -> None:
    """Eager refuses to store an integer past the dtype's largest finite
    value (448 and 57344), so no float stands for it: the integer stays in
    the code, which Triton does not compile.  PyTorch 2.13 and 2.14 store
    the largest value for such an integer; the code is the same there."""
    e4m3, e5m2 = (
        torch.zeros(3 * 64, dtype=torch.uint8).view(dtype).reshape(3, 64)
        for dtype in _FP8
    )
    numbers = _stored_numbers(_code(_store_larger_integers, e4m3))
    assert numbers == ["449", "57344", "57345"]
    numbers = _stored_numbers(_code(_store_larger_integers, e5m2))
    assert numbers == ["448.0", "57344.0", "57345"]
    # PyTorch 2.13 and 2.14 store the dtype's largest value for them.
    for tensor, row, number in ((e4m3, 0, 449), (e5m2, 2, 57345)):
        try:
            tensor[row, :] = number
        except RuntimeError as error:
            assert "without overflow" in str(error)
        else:
            largest = torch.finfo(tensor.dtype).max
            assert tensor[row, 0].to(torch.float32).item() == largest


def test_which_numbers_the_backend_writes_as_floats_for_an_fp8_tensor() -> None:
    """An int, a bool or a float within the finite values of
    ``float8_e4m3fn`` or ``float8_e5m2``: the value of the dtype that the
    number is rounded to, once.  Not one past them, an infinity or a NaN, a
    number that is not written in the kernel (a symbolic number stands for
    an argument), or a number stored into a tensor of another dtype."""
    e4m3, e5m2 = _FP8
    assert stored_fp8_number(2, e4m3) == 2.0
    assert stored_fp8_number(17, e4m3) == 16.0
    assert stored_fp8_number(-448, e4m3) == -448.0
    assert stored_fp8_number(True, e5m2) == 1.0
    assert stored_fp8_number(449, e5m2) == 448.0
    assert stored_fp8_number(57344, e5m2) == 57344.0
    assert stored_fp8_number(2.0, e4m3) == 2.0
    assert stored_fp8_number(0.3, e5m2) == 0.3125
    assert stored_fp8_number(448.0, e4m3) == 448.0
    # 1.0625 is the tie of 1.0 and 1.125, and fp32 does not tell the number
    # beside it from the tie: the value is the installed eager's.
    beside = 1.125 if _EAGER_ROUNDS_ONCE else 1.0
    assert stored_fp8_number(_BESIDE_A_TIE, e4m3) == beside
    assert torch.tensor(_BESIDE_A_TIE, dtype=torch.float32).item() == 1.0625
    # -0.0, and a number that the dtype rounds to it.
    for number in (-0.0, -1e-100):
        zero = stored_fp8_number(number, e4m3)
        assert zero == 0.0
        assert math.copysign(1.0, zero) == -1.0
    infinity = float("inf")
    for value, dtype in [
        (449, e4m3),
        (-449, e4m3),
        (57345, e5m2),
        (2**70, e5m2),
        (448.0000001, e4m3),
        (1e9, e5m2),
        (infinity, e5m2),
        (-infinity, e4m3),
        (float("nan"), e4m3),
        (None, e4m3),
        (2, torch.float8_e8m0fnu),
        (2, torch.float16),
        (0.3, torch.float16),
        (2, torch.int32),
    ]:
        assert stored_fp8_number(value, dtype) is None, (value, dtype)
    shape_env = ShapeEnv()
    symbol = shape_env.create_unbacked_symint()
    assert stored_fp8_number(symbol, e4m3) is None
    assert stored_fp8_number(shape_env.create_unbacked_symfloat(), e4m3) is None
    # The conversion is the host's: on the CPU, whatever the default device.
    with torch.device("meta"):
        assert stored_fp8_number(17, e4m3) == 16.0


class _Handler:
    """What ``TritonHandlerOpOverrides`` asks of the handler for a float test
    and for a compare, with values and results as text."""

    def _to_ast(self, x: str) -> ast.AST:
        return expr_from_string(x)

    def _lift(self, expr: ast.AST) -> str:
        return ast.unparse(expr)

    def _create_cast_expr(self, x: str | ast.AST, dtype: torch.dtype) -> ast.AST:
        text = ast.unparse(x) if isinstance(x, ast.AST) else x
        return expr_from_string(f"cast({text}, {dtype})")

    def _default(self, name: str, args: tuple[str, ...], kwargs: object) -> str:
        return f"{name}({', '.join(args)})"


def _tensor_node(graph: torch.fx.Graph, name: str, dtype: torch.dtype) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = torch.zeros(8, dtype=torch.uint8).view(dtype)
    return node


def test_only_the_node_of_a_test_names_the_dtype_it_tests() -> None:
    """``torch.isnan``, ``torch.isinf`` and ``torch.signbit`` name the dtype
    of the tensor they test, each for its own test.  Another node names
    none, whatever it takes: ``torch.remainder`` and floor division ask for
    tests of values of their own."""
    graph = torch.fx.Graph()
    half = _tensor_node(graph, "half", torch.float16)
    packed = _tensor_node(graph, "packed", torch.float4_e2m1fn_x2)
    aten = torch.ops.aten
    tests = ("isnan", "isinf", "signbit")
    # The node, and the test whose dtype it names.
    cases = [
        (aten.isnan.default, (half,), "isnan"),
        (aten.isinf.default, (half,), "isinf"),
        (aten.signbit.default, (half,), "signbit"),
        (aten.isnan.default, (packed,), "isnan"),
        (aten.remainder.Tensor, (half, half), None),
        (aten.floor_divide.default, (half, half), None),
        (aten.fmax.default, (half, half), None),
        (aten.clone.default, (packed,), None),
    ]
    for target, operands, named in cases:
        with V.set_current_node(graph.call_function(target, operands)):
            for test in tests:
                expected = operands[0].meta["val"].dtype if test == named else None
                found = GenerateASTFromInductor.tested_dtype(test)
                assert found is expected, (target, test)


def test_only_the_node_of_a_compare_names_the_dtypes_it_compares() -> None:
    """A compare of two tensors, or of a tensor and a number, names the
    dtypes of its tensors, for its own compare.  Another node names none,
    whatever it takes."""
    graph = torch.fx.Graph()
    e4m3 = _tensor_node(graph, "e4m3", torch.float8_e4m3fn)
    e5m2 = _tensor_node(graph, "e5m2", torch.float8_e5m2)
    single = _tensor_node(graph, "single", torch.float32)
    aten = torch.ops.aten
    # The node, the compare whose dtypes it names, and those dtypes.
    cases = [
        (aten.eq.Tensor, (e4m3, e4m3), "eq", {torch.float8_e4m3fn}),
        (aten.lt.Tensor, (e5m2, e5m2), "lt", {torch.float8_e5m2}),
        (aten.ge.Scalar, (e4m3, 0.5), "ge", {torch.float8_e4m3fn}),
        (aten.ne.Tensor, (e4m3, single), "ne", {torch.float8_e4m3fn, torch.float32}),
        (aten.maximum.default, (e4m3, e4m3), None, set()),
        (aten.isnan.default, (e4m3,), None, set()),
    ]
    for target, operands, named, dtypes in cases:
        with V.set_current_node(graph.call_function(target, operands)):
            for compare in _COMPARES:
                expected = frozenset(dtypes) if compare == named else frozenset()
                found = GenerateASTFromInductor.compared_dtypes(compare)
                assert found == expected, (target, compare)


def test_which_number_of_a_compare_is_written_as_eager_converts_it() -> None:
    """The number that a compare the kernel's author wrote compares an fp8
    tensor with: the fp32 value of eager's conversion to the dtype, which
    rounds and saturates.  Not the number of a compare that a decomposition
    wrote (the node's ``original_aten`` is another operation, or is not
    recorded), of another node, or beside a tensor of another dtype."""
    graph = torch.fx.Graph()
    e4m3, e5m2 = torch.float8_e4m3fn, torch.float8_e5m2
    tensors = {
        dtype: _tensor_node(graph, _case_id(dtype), dtype)
        for dtype in (e4m3, e5m2, torch.float16)
    }
    aten = torch.ops.aten

    def written(
        target: object,
        tensor: torch.dtype,
        value: float,
        dtype: torch.dtype,
        original: object = "the target",
    ) -> float | None:
        node = graph.call_function(target, (tensors[tensor], value))  # type: ignore[arg-type]
        if original is not None:
            node.meta["original_aten"] = (
                target if original == "the target" else original
            )
        with V.set_current_node(node):
            return compared_fp8_number(value, dtype)

    infinity = float("inf")
    assert written(aten.eq.Scalar, e4m3, 0.3, e4m3) == 0.3125
    assert written(aten.gt.Scalar, e5m2, 0.3, e5m2) == 0.3125
    assert written(aten.le.Scalar, e4m3, 17, e4m3) == 16.0
    assert written(aten.ne.Scalar, e4m3, 1e9, e4m3) == 448.0
    assert written(aten.lt.Scalar, e4m3, -infinity, e4m3) == -448.0
    assert written(aten.ge.Scalar, e5m2, 1e9, e5m2) == infinity
    nan = written(aten.ne.Scalar, e4m3, float("nan"), e4m3)
    assert nan is not None
    assert math.isnan(nan)
    # torch.isposinf and torch.isneginf of a float8_e4m3fn tensor, and a node
    # of unknown origin.
    assert written(aten.eq.Scalar, e4m3, infinity, e4m3, aten.isposinf.default) is None
    assert written(aten.eq.Scalar, e4m3, -infinity, e4m3, aten.isneginf.default) is None
    assert written(aten.eq.Scalar, e4m3, 0.3, e4m3, None) is None
    # Another operation, a wider tensor, a constant of another dtype.
    assert written(aten.add.Tensor, e4m3, 0.3, e4m3) is None
    assert written(aten.eq.Tensor, e4m3, 0.3, e4m3) is None
    assert written(aten.eq.Scalar, torch.float16, 0.3, torch.float16) is None
    assert written(aten.eq.Scalar, torch.float16, 0.3, e4m3) is None
    assert written(aten.eq.Scalar, e4m3, 0.3, e5m2) is None
    assert compared_fp8_number(0.3, e4m3) is None
    # The conversion is the host's: on the CPU, whatever the default device.
    with torch.device("meta"):
        assert written(aten.eq.Scalar, e4m3, 0.3, e4m3) == 0.3125


def test_which_dtypes_the_backend_tests_another_way() -> None:
    """By the dtype that the node of a test names: the conversion to fp32
    for ``isnan`` and ``isinf`` of the 16-bit floats, rounded to their dtype
    first, and of the two fp8 dtypes; the sign bit of a 16-bit float, rounded
    to its dtype first, for ``signbit``; the byte compare
    for ``isnan`` of packed fp4
    bytes, not for ``isinf`` or ``signbit`` of them (eager has neither for
    the dtype); Inductor's own test for a wider float, for an integer and
    where no dtype is named."""
    overrides = TritonHandlerOpOverrides()
    handler = _Handler()
    halves = set(_HALVES)
    in_fp32 = {
        "isnan": halves | set(_FP8),
        "isinf": halves | set(_FP8),
        "signbit": halves,
    }
    dtypes = [*_HALVES, *_FP8, torch.float4_e2m1fn_x2, torch.float32, torch.float64]
    for test, widened in in_fp32.items():
        for dtype in [*dtypes, torch.int32, torch.bool, None]:
            answer = overrides.float_test(handler, test, "v", dtype)  # type: ignore[arg-type]
            if dtype in widened:
                tested = f"cast(v, {dtype})" if dtype in halves else "v"
                expected = f"{test}(cast({tested}, torch.float32))"
                if test == "signbit":
                    expected = f"{tested}.to(tl.int16, bitcast=True) < 0"
                assert answer == expected, (test, dtype)
            elif test == "isnan" and dtype is torch.float4_e2m1fn_x2:
                assert answer == "v != v"
            else:
                assert answer is None, (test, dtype)


def test_which_compares_the_backend_converts_to_fp32() -> None:
    """Those of a node whose tensors are all of an fp8 dtype.  Inductor's own
    compare where a tensor of the node is of another dtype (eager has no
    promotion for an fp8 dtype and raises), for wider floats, for the packed
    fp4 bytes and where no dtype is named."""
    overrides = TritonHandlerOpOverrides()
    handler = _Handler()
    e4m3, e5m2 = _FP8
    as_before = [
        set(),
        {torch.float32},
        {e4m3, torch.float32},
        {e5m2, torch.float16},
        {torch.float16},
        {torch.float4_e2m1fn_x2},
        {torch.int32},
    ]
    for compare in _COMPARES:
        for dtype in _FP8:
            answer = overrides.compare(handler, compare, "a", "b", frozenset({dtype}))  # type: ignore[arg-type]
            expected = f"{compare}(cast(a, torch.float32), cast(b, torch.float32))"
            assert answer == expected, (compare, dtype)
        for dtypes in as_before:
            answer = overrides.compare(handler, compare, "a", "b", frozenset(dtypes))  # type: ignore[arg-type]
            assert answer is None, (compare, dtypes)


def test_which_conversions_of_an_fp8_dtype_the_backend_writes() -> None:
    """Every conversion between one of the two fp8 dtypes that Triton holds
    as floats and a bool, an integer, fp64 or the other fp8 dtype; every
    conversion to ``float8_e5m2``; and ``float8_e5m2`` to bf16.  Triton's
    own cast for the others, for a conversion that names no source dtype,
    and where the other dtype is complex or one that Triton does not hold
    as a float (``float8_e8m0fnu`` and the packed fp4 bytes)."""
    overrides = TritonHandlerOpOverrides()
    handler = _Handler()
    e4m3, e5m2 = _FP8
    integers = [
        torch.bool,
        *(
            getattr(torch, f"{sign}int{bits}")
            for sign in ("", "u")
            for bits in (8, 16, 32, 64)
        ),
    ]
    floats = [*_HALVES, torch.float32]
    as_before = [torch.float8_e8m0fnu, torch.float4_e2m1fn_x2, torch.complex64]

    def answer(source: torch.dtype | None, target: torch.dtype) -> str | None:
        return overrides.to_dtype(handler, "v", target, source)  # type: ignore[arg-type]

    widened = "cast(v, torch.float32)"
    for fp8, other in ((e4m3, e5m2), (e5m2, e4m3)):
        for dtype in [*integers, torch.float64]:
            through = widened
            if dtype == torch.uint8:
                through = f"cast({widened}, torch.int64)"
            assert answer(fp8, dtype) == f"cast({through}, {dtype})", (fp8, dtype)
        for dtype in [*integers, torch.float64, other]:
            assert answer(dtype, fp8) is not None, (dtype, fp8)
        for dtype in [None, fp8, *as_before]:
            assert answer(dtype, fp8) is None, (dtype, fp8)
        for dtype in [fp8, *as_before, torch.float16, torch.float32]:
            assert answer(fp8, dtype) is None, (fp8, dtype)
    for dtype in [*integers, e5m2]:
        assert answer(dtype, e4m3) == f"cast({widened}, {e4m3})", dtype
    for dtype in floats:
        assert answer(dtype, e4m3) is None, dtype
        assert answer(dtype, e5m2) is not None, dtype
    assert answer(e4m3, torch.bfloat16) is None
    assert answer(e5m2, torch.bfloat16) == f"cast({widened}, {torch.bfloat16})"
    # No fp8 dtype on either side.
    assert answer(torch.int32, torch.float16) is None
    assert answer(torch.float64, torch.float32) is None
    assert answer(torch.float8_e8m0fnu, torch.int32) is None


def _filled(code: str) -> list[str]:
    """The numbers of the fp8 fills of the code, as they are written."""
    return re.findall(
        r"= tl\.full\(\[.*?\], (-?[\w.]+), tl\.float8e\w+\)$", code, re.MULTILINE
    )


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_number_that_fills_an_fp8_tile_is_the_dtypes_value(
    dtype: torch.dtype,
) -> None:
    """Triton compiles a constant of an fp8 dtype only for a value that the
    dtype holds: ``hl.full([tile], 0.3, dtype=...)``, ``torch.full_like``
    and a number beside an fp8 tile in ``torch.where`` did not compile for
    another number.  Eager fills with the value of the dtype that the
    number converts to, rounded once, and that value is written (the
    installed eager's: a PyTorch that converts a float64 through fp32
    fills with the twice-rounded one, ``_EAGER_ROUNDS_ONCE``).  A number
    that the dtype holds stays as it is written.  A NaN is written as the
    byte that eager fills with, 127 or with its sign 255: Triton compiles
    no NaN constant of ``float8_e4m3fn``, and its NaN constant of
    ``float8_e5m2`` is another byte."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    out = torch.zeros(8 * 64, dtype=torch.uint8).view(dtype).reshape(8, 64)
    flags = torch.zeros(64, dtype=torch.bool)
    # The second number is beside the tie of 1.0 and 1.125.
    beside = "1.125" if _EAGER_ROUNDS_ONCE else "1.0"
    written = {
        torch.float8_e4m3fn: f"0.3125 {beside} 16.0 288.0 0.5 0",
        torch.float8_e5m2: "0.3125 1.0 16.0 320.0 0.5 0",
    }
    code = _code(_fill, x, flags, out)
    assert _filled(code) == written[dtype].split()
    for bits in (127, 255):
        byte = f"tl.full([], {bits}, tl.uint8).to({_tl(dtype)}, bitcast=True)"
        assert code.count(f"{byte}, {_tl(dtype)})") == 1, bits
    assert "float('nan')" not in code
    expected = [
        torch.full((1,), 0.3, dtype=dtype),
        torch.full_like(x[:1], _BESIDE_A_TIE),
        torch.where(flags[:1] == 0, 17, x[:1]),
        torch.where(flags[:1], x[:1], 300.0),
    ]
    values = [row.to(torch.float32).item() for row in expected]
    assert [float(text) for text in written[dtype].split()[:4]] == values


@_READS_CODE
@pytest.mark.cpu_render
def test_a_fill_with_a_number_past_an_fp8_dtype_is_refused() -> None:
    """Eager refuses to fill an fp8 tensor with a number past the dtype's
    largest finite value, so no value stands for it, and the kernel is
    refused by name.  The number is compared as it is written: Triton
    rounds a number to fp32 before it converts it, which puts
    448.00000000000006 onto 448.0, and such a kernel compiled and filled
    with the largest value; with any other number past the dtype it
    failed in Triton's compiler."""
    e4m3, e5m2 = (torch.zeros(64, dtype=torch.uint8).view(dtype) for dtype in _FP8)
    flags = torch.zeros(64, dtype=torch.bool)
    out = torch.zeros(2 * 64, dtype=torch.uint8).view(e4m3.dtype).reshape(2, 64)
    refusal = "a fill of a {} tensor with {}, which is past the largest finite"
    # The first number of each kernel that is past the dtype of the row.
    for kernel, arguments, past in [
        (_fill_past, (e4m3, out), "449.0"),
        (_fill_past, (e5m2, out.view(e5m2.dtype)), "1000000000.0"),
        (_fill_beside_the_largest, (e4m3, flags, out), "448.00000000000006"),
        (
            _fill_beside_the_largest,
            (e5m2, flags, out.view(e5m2.dtype)),
            "-57344.000000001",
        ),
    ]:
        match = re.escape(refusal.format(arguments[0].dtype, past))
        with pytest.raises(helion.exc.BackendUnsupported, match=match):
            _code(kernel, *arguments)
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.full((2,), 449.0, dtype=e4m3.dtype)
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.full_like(e5m2, 1e9)
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.full_like(e4m3, 448.00000000000006)
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.full((2,), -57344.000000001, dtype=e5m2.dtype)


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_value_that_fills_an_fp8_tile_is_converted_as_an_element_is(
    dtype: torch.dtype,
) -> None:
    """Triton's fill converts its value with the cast of its compiler,
    which makes an infinity the largest finite value of ``float8_e5m2`` and
    is no conversion of a bool (such a kernel did not compile).  An element
    of a float16, bfloat16 or float32 tensor that fills a tile, and a
    comparison, are converted as the elements of a tensor are converted to
    the dtype; a 16-bit element is cast to its own dtype first, since a
    value that the kernel computed may be held in fp32."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    out = torch.zeros(2 * 64, dtype=torch.uint8).view(dtype).reshape(2, 64)
    comparison = _fp8_of("tl.cast(gt, tl.float32)", dtype)
    for source in (*_HALVES, torch.float32, dtype):
        y = torch.zeros(4 * source.itemsize, dtype=torch.uint8).view(source)
        code = _code(_fill_with_a_value, x, y, out, 3)
        element = f"tl.cast(load, {_tl(source)})" if source in _HALVES else "load"
        if dtype == torch.float8_e5m2 and source != dtype:
            element = _fp8_of(f"tl.cast({element}, tl.float32)", dtype)
        assert _expanded(code, _filled(code)) == [element, comparison], source
        assert "gt = count > 2" in code


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_an_element_that_triton_does_not_convert_is_refused(
    dtype: torch.dtype,
) -> None:
    """Triton converts no float64, bool or integer value and no value of
    the other fp8 dtype to an fp8 dtype: a kernel that fills a tile with
    such an element did not compile.  Converted as a tensor's elements
    are, an element past the dtype would fill with a value where eager's
    fill refuses the number, so the kernel is refused by name."""
    (other,) = set(_FP8) - {dtype}
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    out = torch.zeros(2 * 64, dtype=torch.uint8).view(dtype).reshape(2, 64)
    for source in (torch.float64, torch.int32, torch.uint8, torch.bool, other):
        y = torch.zeros(4 * source.itemsize, dtype=torch.uint8).view(source)
        refusal = f"a fill of a {dtype} tensor with an element of a {source} tensor"
        with pytest.raises(helion.exc.BackendUnsupported, match=re.escape(refusal)):
            _code(_fill_with_a_value, x, y, out, 3)


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_16_bit_quotient_that_fills_an_fp8_tile_is_rounded_first(
    dtype: torch.dtype,
) -> None:
    """The quotient of two float16 tensors is held in fp32 until what reads
    it casts it.  The fill reads it: converted from fp32, a quotient that
    float16 rounds to a tie of two values of the fp8 dtype fills with the
    tie's other neighbour.  It is cast to float16 before it is converted."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    y = torch.zeros(4, dtype=torch.float16)
    quotient = "tl.cast(load / load, tl.float16)"
    if dtype == torch.float8_e5m2:
        quotient = _fp8_of(f"tl.cast({quotient}, tl.float32)", dtype)
    code = _code(_fill_with_a_quotient, x, y, x.clone())
    assert _expanded(code, _filled(code)) == [quotient]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize(
    ("dtype", "source"),
    [
        (torch.float32, torch.float16),
        (torch.float64, torch.float16),
        (torch.int32, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16),
        (torch.float16, torch.float16),
    ],
    ids=_case_id,
)
def test_a_16_bit_quotient_that_fills_a_tile_of_another_dtype_is_rounded_first(
    dtype: torch.dtype, source: torch.dtype
) -> None:
    """The fill of a tile of any dtype reads the quotient that the kernel
    holds in fp32.  From it a float32 tile would hold a number that is no
    value of the 16-bit dtype, and an int32 tile the integer below a
    quotient that the dtype rounds up to one.  The quotient is cast to its
    dtype first; into a tile of that dtype the fill's own conversion is the
    rounding."""
    x = torch.zeros(64, dtype=dtype)
    y = torch.zeros(4, dtype=source)
    quotient = "load / load"
    if source != dtype:
        quotient = f"tl.cast({quotient}, {_tl(source)})"
    code = _code(_fill_with_a_quotient, x, y, x.clone())
    # An integer tile is filled by a helper of the runtime.
    filled = re.findall(
        r"= (?:tl\.|helion_triton_helpers\.integer_)full\(\[.*?\], (\w+), tl\.\w+\)$",
        code,
        re.MULTILINE,
    )
    assert _expanded(code, filled) == [quotient]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_fill_that_the_dtype_rounds_to_negative_zero_is_refused(
    dtype: torch.dtype,
) -> None:
    """A sum over lanes that all hold -0.0 is -0.0 under Triton where
    eager's is +0.0 (KNOWN_GAPS.md,
    ``sum-of-negative-zeros-is-negative-zero``).  A fill with a negative
    number that the fp8 dtype rounds to -0.0 and fp32 does not (-1e-9) did
    not compile; written as the dtype's value it would reach that sum, so
    it is refused by name."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    refusal = f"a fill of a {dtype} tensor with -1e-09, which the dtype rounds to -0.0"
    with pytest.raises(helion.exc.BackendUnsupported, match=re.escape(refusal)):
        _code(_fill_rounded_to_negative_zero, x, x.clone())


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_fill_that_fp32_rounds_to_negative_zero_stays_as_it_is_written(
    dtype: torch.dtype,
) -> None:
    """Triton makes the constant of a fill from the number's fp32 value: a
    fill of an fp8 tile with a negative number that fp32 rounds to -0.0
    (-1e-100, -1e-46) compiled and held -0.0, which is eager's value.  The
    number stays as it is written."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    out = torch.zeros(3 * 64, dtype=torch.uint8).view(dtype).reshape(3, 64)
    flags = torch.zeros(64, dtype=torch.bool)
    code = _code(_fill_rounded_by_fp32_to_negative_zero, x, flags, out)
    fills = re.findall(
        r"= tl\.full\(\[.*?\], (\S+), tl\.float8e\w+\)$", code, re.MULTILINE
    )
    assert fills == ["-1e-100", "-1e-46", "-1e-100"]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_sum_over_a_zero_fill_keeps_its_mask(dtype: torch.dtype) -> None:
    """The mask analysis knows what a fill holds only where the dtype holds
    the number exactly, and takes no -0.0 for the +0.0 of a sum's masked
    lane: the sum over a fill of -0.0, and over a fill of 1e-9, which is
    written as the dtype's 0.0, keep their masks."""
    x = torch.zeros(3, dtype=torch.uint8).view(dtype)
    code = _code(_sum_over_a_zero_fill, x, torch.zeros((2, 3), dtype=torch.float32))
    assert _filled(code) == ["-0.0", "0.0"]
    assert _masked_sums(code) == [True, True]


@_READS_CODE
@skipIfTileIR(
    "TileIR rounds no float scalar as a float (KNOWN_GAPS.md, "
    "float-scalar-rounding-without-libdevice): its fill takes the integer "
    "rounding, which no fp8 conversion takes (integer-number-stored-into-an-"
    "fp8-tensor)"
)
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_rounding_that_fills_an_fp8_tile_is_converted_as_an_fp64_element_is(
    dtype: torch.dtype,
) -> None:
    """A rounding of a float scalar to an integer that fills a float tile
    is the float rounding, which Triton computes in fp64, and Triton's
    compiler fails on a conversion of an fp64 value to an fp8 dtype: such
    a kernel did not compile.  The rounding is converted as an fp64
    element is, rounded to odd on its way through fp32."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    out = torch.zeros(2 * 64, dtype=torch.uint8).view(dtype).reshape(2, 64)
    code = _code(_fill_with_a_rounding, x, out, 2.5)
    rounded = "libdevice.{}(tl.cast(scale, tl.float64)) + 0.0"
    converted = _fp8_of(_ROUNDED_TO_ODD, dtype)
    assert _expanded(code, _filled(code)) == [
        converted.replace("load", rounded.format("trunc")),
        converted.replace("load", rounded.format("floor")),
    ]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_an_int_argument_that_fills_an_fp8_tile_is_written_as_it_is(
    dtype: torch.dtype,
) -> None:
    """Triton converts no integer to an fp8 dtype: a kernel that fills an
    fp8 tile with an int argument does not compile, as one that stores the
    argument does not.  The argument stays in the code as it is."""
    x = torch.zeros(64, dtype=torch.uint8).view(dtype)
    code = _code(_fill_with_an_int_argument, x, x.clone(), 3)
    assert _filled(code) == ["count"]


def _masked_sums(code: str) -> list[bool]:
    """Whether each sum of the code is over a value that a mask made."""
    summed = re.findall(r"tl\.sum\((\w+)\.to\(", code)
    return [name.startswith("_mask_to") for name in summed]


@_READS_CODE
@pytest.mark.cpu_render
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_sum_over_an_fp8_fill_is_masked_where_the_dtype_rounds_the_number(
    dtype: torch.dtype,
) -> None:
    """A reduction over a tile needs no mask where the lanes past the
    tile's extent hold its identity, which the mask analysis works out from
    what a fill holds.  A fill of an fp8 dtype with 17 holds 16.0: the
    lanes of ``fill - 17`` hold -1.0 and the sum keeps its mask.  Taken to
    hold 17, the fill had 0.0 there and the sum of three elements in a
    block of four was -4.0.  A fill with 16 holds 16, and its sum needs no
    mask."""
    x = torch.zeros(3, dtype=torch.uint8).view(dtype)
    code = _code(_sum_over_a_fill, x, torch.zeros((3, 3), dtype=torch.float32))
    assert _filled(code) == ["16.0", "16.0", "16"]
    assert _masked_sums(code) == [True, True, False]


@_READS_CODE
@pytest.mark.cpu_render
def test_a_float_argument_that_fills_float8_e5m2_is_an_infinity_from_61440_on() -> None:
    """Triton's fill converts a float as its cast converts an element: into
    ``float8_e5m2`` an infinity is the largest finite value, where eager
    fills with the infinity.  A float argument that fills a ``float8_e5m2``
    tile, or stands beside one in ``torch.where``, is converted as an
    element is: Triton's value, and the byte of the infinity from 61440 on.
    The fill of ``float8_e4m3fn``, which has no infinity, is as it was."""
    e4m3, e5m2 = (torch.zeros(64, dtype=torch.uint8).view(dtype) for dtype in _FP8)
    flags = torch.zeros(64, dtype=torch.bool)
    out = torch.zeros(3 * 64, dtype=torch.uint8).view(e5m2.dtype).reshape(3, 64)
    code = _code(_fill_with_an_argument, e5m2, flags, out, 2.5)
    converted = _fp8_of("scale", torch.float8_e5m2)
    assert code.count(f"{converted}, tl.float8e5)") == 3
    assert _filled(code) == []
    out = out.view(e4m3.dtype)
    code = _code(_fill_with_an_argument, e4m3, flags, out, 2.5)
    assert _filled(code) == ["scale", "scale", "scale"]


def test_which_scalars_the_backend_fills_another_way() -> None:
    """A float scalar that is not a written number, for ``float8_e5m2``:
    the conversion of an element, with the infinity's byte from 61440 on.
    The value itself: a float scalar for every other dtype; an int scalar,
    which Triton converts to no fp8 dtype; a 0-d tensor of the fill's
    dtype; every value for a dtype that is no fp8; and from the base
    backend.  A 0-d tensor of a dtype that Triton converts to no fp8 dtype
    is refused."""
    e4m3, e5m2 = _FP8
    backend = TritonBackend()
    shape_env = ShapeEnv()
    a_float = shape_env.create_unbacked_symfloat()
    an_int = shape_env.create_unbacked_symint()
    scale = expr_from_string("scale")

    def filled(traced: object, dtype: torch.dtype) -> ast.AST:
        # No statement is made for these values, so no codegen is asked.
        return backend.filled_scalar_expr(None, scale, traced, dtype)  # type: ignore[arg-type]

    assert ast.unparse(filled(a_float, e5m2)) == _fp8_of("scale", e5m2)
    for dtype in (e4m3, torch.float16, torch.float32, torch.int32):
        assert filled(a_float, dtype) is scale, dtype
    for dtype in (e4m3, e5m2, torch.float32, torch.int32):
        assert filled(an_int, dtype) is scale, dtype
        assert filled(torch.zeros((), dtype=dtype), dtype) is scale, dtype
    assert filled(torch.zeros((), dtype=torch.float64), torch.float32) is scale
    for source in (torch.float64, torch.int32, torch.bool):
        with pytest.raises(helion.exc.BackendUnsupported, match="with an element"):
            filled(torch.zeros((), dtype=source), e4m3)
    with pytest.raises(helion.exc.BackendUnsupported, match="with an element"):
        filled(torch.zeros((), dtype=e4m3), e5m2)
    base = Backend.filled_scalar_expr(backend, None, scale, a_float, e5m2)  # type: ignore[arg-type]
    assert base is scale


def test_which_fills_the_backend_writes_another_number_for() -> None:
    """A number within the finite values of ``float8_e4m3fn`` or
    ``float8_e5m2`` that the dtype does not hold: the value that eager
    fills with; and for a NaN the byte that eager fills with.  The number
    as it is written (None) where the dtype holds it, for an infinity of
    ``float8_e5m2`` and for another dtype; and from the base backend,
    which the other backends inherit, always.  A number past the dtype,
    as it is written, is refused; ``float8_e4m3fn`` has no infinity.

    A negative number that the fp8 dtype rounds to -0.0 stays as it is
    written where fp32 rounds it to -0.0 too (-1e-100, -1e-46): Triton
    makes the constant from the fp32 value, and filled -0.0 with it before.
    Where fp32 holds another value (-1e-45, the smallest fp32 value; -1e-9)
    it is refused: Triton did not compile it.  -0.0 itself stays as it is
    written, for every dtype."""
    e4m3, e5m2 = _FP8
    backend = TritonBackend()
    assert backend.filled_number_expr(0.3, e4m3) == "0.3125"
    assert backend.filled_number_expr(17, e5m2) == "16.0"
    # Beside the tie of 1.0 and 1.125: the installed eager's value.
    beside = "1.125" if _EAGER_ROUNDS_ONCE else "1.0"
    assert backend.filled_number_expr(_BESIDE_A_TIE, e4m3) == beside
    assert backend.filled_number_expr(300.0, e5m2) == "320.0"
    for value, dtype in [
        (0.5, e4m3),
        (0, e4m3),
        (True, e5m2),
        (448.0, e4m3),
        (-57344.0, e5m2),
        (float("inf"), e5m2),
        (-float("inf"), e5m2),
        (-0.0, e4m3),
        (-0.0, e5m2),
        (-1e-100, e4m3),
        (-1e-100, e5m2),
        (-1e-46, e4m3),
        (-1e-46, e5m2),
        (449.0, torch.float16),
        (0.3, torch.float16),
        (0.3, torch.float32),
        (-0.0, torch.float32),
        (-1e-100, torch.float32),
        (17, torch.int32),
    ]:
        assert backend.filled_number_expr(value, dtype) is None, (value, dtype)
    nan = float("nan")
    byte = "tl.full([], {}, tl.uint8).to(tl.{}, bitcast=True)"
    assert backend.filled_number_expr(nan, e4m3) == byte.format(127, "float8e4nv")
    assert backend.filled_number_expr(-nan, e4m3) == byte.format(255, "float8e4nv")
    assert backend.filled_number_expr(nan, e5m2) == byte.format(127, "float8e5")
    assert backend.filled_number_expr(-nan, e5m2) == byte.format(255, "float8e5")
    assert backend.filled_number_expr(nan, torch.float32) is None
    assert backend.filled_number_expr(nan, torch.float8_e8m0fnu) is None
    assert Backend.filled_number_expr(backend, 0.3, e4m3) is None
    assert Backend.filled_number_expr(backend, 449.0, e4m3) is None
    assert backend.filled_number_expr(1e-9, e4m3) == "0.0"
    assert backend.filled_number_expr(1e-100, e4m3) == "0.0"
    for value, dtype in [
        (-1e-9, e4m3),
        (-1e-9, e5m2),
        (-0.0005, e4m3),
        (-1e-45, e4m3),
        (-1e-45, e5m2),
    ]:
        with pytest.raises(helion.exc.BackendUnsupported, match="rounds to -0.0"):
            backend.filled_number_expr(value, dtype)
    for value, dtype in [
        (449.0, e4m3),
        (449, e4m3),
        (10**400, e4m3),
        (-(10**400), e5m2),
        (448.00000000000006, e4m3),
        (-1e9, e4m3),
        (float("inf"), e4m3),
        (57345, e5m2),
        (-57344.000000001, e5m2),
        (1e9, e5m2),
    ]:
        with pytest.raises(helion.exc.BackendUnsupported, match="past the largest"):
            backend.filled_number_expr(value, dtype)


def test_which_floats_the_backend_converts_to_uint8_through_int64() -> None:
    """A float16, bfloat16, float32 or float64 value, converted to int64
    itself.  Triton's own cast for a float converted to another integer
    dtype or to a bool, for an integer or a bool converted to uint8, for a
    conversion that names no source dtype, and for a source that Triton
    does not hold as a float."""
    overrides = TritonHandlerOpOverrides()
    handler = _Handler()

    def answer(source: torch.dtype | None, target: torch.dtype) -> str | None:
        return overrides.to_dtype(handler, "v", target, source)  # type: ignore[arg-type]

    through = f"cast(cast(v, {torch.int64}), {torch.uint8})"
    others = [torch.bool, torch.int8, torch.int16, torch.int64, torch.uint16]
    for dtype in [*_HALVES, torch.float32, torch.float64]:
        assert answer(dtype, torch.uint8) == through, dtype
        for target in [*others, torch.uint32, torch.uint64]:
            assert answer(dtype, target) is None, (dtype, target)
    as_before = [
        None,
        *others,
        torch.uint8,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
        torch.complex64,
    ]
    for dtype in as_before:
        assert answer(dtype, torch.uint8) is None, dtype


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize(("dtype", "test"), _IN_FP32, ids=_case_id)
def test_the_test_of_every_narrow_float_value_equals_eager(
    dtype: torch.dtype, test: str
) -> None:
    _skip_without_fp8e4nv(dtype)
    if test == "isnan":
        _skip_xpu_before_triton_3_9_e4m3fn(
            dtype, "Triton-XPU < 3.9 float8_e4m3fn isnan differs from eager"
        )
    x = _every_value(dtype, DEVICE)
    _skip_reference_mode_without(getattr(torch, test), x)
    flags = _TESTS[test](x, _flags(x))
    assert torch.equal(flags, _eager(getattr(torch, test), x))


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@_EAGER_SIGN_OF_A_NAN
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_the_sign_of_every_16_bit_float_value_is_its_bit(dtype: torch.dtype) -> None:
    """Eager's sign is the bit as well, but for a float16 NaN with its sign
    set: eager's CUDA kernel converted it to fp32 before PyTorch 2.17, which
    drops that sign (1,023 patterns; measured on a B200 under 2.16 and
    2.17)."""
    x = _every_value(dtype, DEVICE)
    flags = _sign_bit(x, _flags(x))
    bits = x.view(torch.int16) < 0
    assert torch.equal(flags, bits)
    agrees = _eager(torch.signbit, x) == bits
    if dtype is torch.float16:
        agrees |= torch.isnan(x)
    assert bool(agrees.all())


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_isinf_of_a_16_bit_quotient_equals_eager(dtype: torch.dtype) -> None:
    """The largest value over one half is an infinity of the dtype.  For
    float16 the quotient is the finite 131008 in fp32, where the kernel
    holds it until it is cast."""
    x = torch.ones([16, 16], dtype=dtype, device=DEVICE)
    x[:, 0::2] = torch.finfo(dtype).max
    y = torch.full([16, 16], 0.5, dtype=dtype, device=DEVICE)
    expected = torch.isinf(x / y)
    assert expected[:, 0::2].all()
    assert not expected[:, 1::2].any()
    assert torch.equal(_is_inf_of_a_quotient(x, y, _flags(x)), expected)


@_EAGER_ORDERS_ZEROS
@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_fmax_of_every_16_bit_value_and_each_special_value_equals_eager(
    dtype: torch.dtype,
) -> None:
    """Every value against a NaN, the infinities, the zeros, the largest and
    the lowest value and a subnormal, in both operand orders.

    Of two zeros of opposite sign the kernel returns its second operand, as
    the float32 kernel does and as eager does on the CPU; eager on the device
    returns +0.0 (KNOWN_GAPS.md, sign-of-zero-from-extrema-of-opposite-zeros)."""
    limits = torch.finfo(dtype)
    special = torch.tensor(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -0.0,
            limits.max,
            limits.min,
            limits.smallest_normal / 4,
        ],
        dtype=dtype,
        device=DEVICE,
    )
    x = _every_value(dtype, DEVICE).reshape(1, 65536).expand(8, 65536).contiguous()
    y = special.reshape(8, 1).expand(8, 65536).contiguous()
    for a, b in ((x, y), (y, x)):
        result = _fmax(a, b, torch.empty_like(a))
        opposite_zeros = (a == 0) & (b == 0) & (a.signbit() != b.signbit())
        assert int(opposite_zeros.sum()) == 2
        assert bool((_same(result, torch.fmax(a, b)) | opposite_zeros).all())
        assert torch.equal(_bits(result)[opposite_zeros], _bits(b)[opposite_zeros])


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_nan_to_num_of_every_16_bit_value_equals_eager(dtype: torch.dtype) -> None:
    x = _every_value(dtype, DEVICE)
    expected = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    assert bool(_same(_nan_to_num(x, torch.empty_like(x)), expected).all())


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_angle_of_every_16_bit_value_equals_eager(dtype: torch.dtype) -> None:
    """Pi for a negative value, 0.0 for another, a NaN for a NaN of either
    sign.  -0.0 is negative for a PyTorch whose ``torch.angle`` reads the
    sign bit and is not for one that compares with 0: the installed eager
    says which, on the CPU, where every build has the 16-bit angle."""
    x = _every_value(dtype, DEVICE)
    _skip_reference_mode_without(torch.angle, x)
    result = _angle(x, torch.empty_like(x))
    assert bool(_same(result, _eager_angle(x)).all())
    values = result.flatten()
    negative_one = torch.tensor([-1.0], dtype=dtype)
    assert values[int(_bits(negative_one)) & 0xFFFF] > 3
    negative_zero = torch.tensor([-0.0], dtype=dtype)
    at_negative_zero = values[int(_bits(negative_zero)) & 0xFFFF]
    assert bool(at_negative_zero > 3) == bool(torch.angle(negative_zero) > 3)


@pytest.mark.cuda
# PyTorch 2.13 XPU lacks compare_eq_ne_xpu for packed Float4_e2m1fn_x2.
@skipIfNotCUDA()
def test_isnan_of_packed_fp4_bytes_equals_eager_on_the_device() -> None:
    x = _every_value(torch.float4_e2m1fn_x2, DEVICE)
    flags = _is_nan(x, _flags(x))
    assert torch.equal(flags, torch.isnan(x))
    assert not flags.any()


@_EAGER_HAS_NO_ORDERED_FP8_COMPARE
@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_each_compare_of_every_pair_of_fp8_values_is_that_of_their_values(
    dtype: torch.dtype,
) -> None:
    """Against the compare of the fp32 values of the two bytes, which the
    conversion gives exactly.  Eager has ``==`` and ``!=`` for an fp8 dtype,
    with the same results, and no ordered compare."""
    _skip_without_fp8e4nv(dtype)
    _skip_xpu_before_triton_3_9_e4m3fn(
        dtype, "Triton-XPU < 3.9 float8_e4m3fn comparisons differ from eager"
    )
    x, y = _every_pair(dtype, DEVICE)
    a, b = x.to(torch.float32), y.to(torch.float32)
    expected = torch.stack([a == b, a != b, a < b, a <= b, a > b, a >= b])
    assert torch.equal(expected[0], x == y)
    assert torch.equal(expected[1], x != y)
    assert torch.equal(_compare_each(x, y, _flags(x, rows=6)), expected)


@_EAGER_HAS_NO_ORDERED_FP8_COMPARE
@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_number_is_compared_with_every_fp8_value_as_eager_converts_it(
    dtype: torch.dtype,
) -> None:
    """Eager's ``==`` and ``!=`` compare with the value of the dtype that the
    number converts to: with 0.3125 for 0.3, and for 1e9 with 448.0 or an
    infinity, each true for one byte.  The ordered compares, which eager
    does not have, compare with the same value."""
    _skip_without_fp8e4nv(dtype)
    _skip_xpu_before_triton_3_9_e4m3fn(
        dtype, "Triton-XPU < 3.9 float8_e4m3fn scalar comparisons differ from eager"
    )
    x = _every_value(dtype, DEVICE)
    a = x.to(torch.float32)
    third = torch.tensor(0.3, dtype=torch.float64).to(dtype).to(torch.float32)
    assert third.item() == 0.3125
    expected = torch.stack(
        [x == 0.3, x != 0.3, a > third.item(), a <= third.item(), x == 1e9]
    )
    assert int(expected[0].sum()) == 1
    assert int(expected[4].sum()) == 1
    assert torch.equal(_compare_with_numbers(x, _flags(x, rows=5)), expected)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_the_number_is_converted_on_the_cpu_under_a_cuda_default_device() -> None:
    """With the device as PyTorch's default device the number is the same,
    and its conversion allocates nothing on the device."""
    graph = torch.fx.Graph()
    tensor = _tensor_node(graph, "e4m3", torch.float8_e4m3fn)
    node = graph.call_function(torch.ops.aten.eq.Scalar, (tensor, 0.3))
    node.meta["original_aten"] = node.target
    with torch.device(DEVICE), V.set_current_node(node):
        assert torch.empty(1).is_cuda
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.max_memory_allocated()
        assert compared_fp8_number(0.3, torch.float8_e4m3fn) == 0.3125
        assert torch.cuda.max_memory_allocated() == allocated


@_EAGER_HAS_NO_FP8_ISPOSINF
@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
def test_isposinf_of_every_float8_e5m2_value_is_that_of_its_value() -> None:
    """Eager has no ``torch.isposinf`` for an fp8 dtype; the kernel compares
    with the infinity that the dtype holds."""
    x = _every_value(torch.float8_e5m2, DEVICE)
    expected = torch.isposinf(x.to(torch.float32))
    assert int(expected.sum()) == 1
    assert torch.equal(_is_pos_inf(x, _flags(x)), expected)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_isfinite_of_every_fp8_value_equals_eager(dtype: torch.dtype) -> None:
    """``torch.isfinite`` is made of compares, which did not compile."""
    _skip_without_fp8e4nv(dtype)
    _skip_where_pytorch_has_no_isfinite(dtype)
    x = _every_value(dtype, DEVICE)
    _skip_reference_mode_without(torch.isfinite, x)
    assert torch.equal(_is_finite(x, _flags(x)), _eager(torch.isfinite, x))


def _bytes_as(dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """A tensor of zeros of ``dtype`` on the device, made of its bytes."""
    count = math.prod(shape) * dtype.itemsize
    return torch.zeros(count, dtype=torch.uint8, device=DEVICE).view(dtype).view(shape)


@pytest.mark.cuda
# Triton-XPU 3.7.2 float16-to-fp8 conversion row differs from eager.
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_value_converted_to_an_fp8_dtype_equals_eager(dtype: torch.dtype) -> None:
    """A row per source: a bool, every uint8 and int16 value, int64 values
    through and past the dtype's range, every float16 and bfloat16 value,
    float32 and float64 values at and beside every tie of the dtype, every
    value of the other fp8 dtype (converted by the store), and a compare
    of that tensor.  The bool, the integers, float64 and the other fp8
    dtype did not compile.  For ``float8_e5m2`` a float past the largest
    finite value was that value where eager has an infinity."""
    _skip_without_fp8e4nv(torch.float8_e4m3fn)
    (other,) = set(_FP8) - {dtype}
    count = torch.arange(_LENGTH, device=DEVICE)
    doubles = _doubles(DEVICE)
    others = (count % 256).to(torch.uint8).view(other)
    operands = (
        count % 2 == 1,
        (count % 256).to(torch.uint8),
        torch.arange(-32768, 32768, dtype=torch.int16, device=DEVICE),
        _longs(DEVICE),
        _every_value(torch.float16, DEVICE).reshape(-1),
        _every_value(torch.bfloat16, DEVICE).reshape(-1),
        doubles.to(torch.float32),
        doubles,
        others,
    )
    expected = _bytes_as(dtype, (10, _LENGTH))
    for row, operand in enumerate(operands):
        expected[row] = operand.to(dtype)
    expected[9] = (others == 2).to(dtype)
    # The float64 row holds values that are another fp8 value once they are
    # rounded to float32, and the rows of wide values hold ones past the
    # largest finite value of the dtype.  The kernel rounds a float64 once,
    # under every PyTorch: where eager converts it through fp32 itself, the
    # row is compared with the once-rounded values and not with eager's.
    # In reference mode the statements are eager's, and so is the row.
    rounded_twice = doubles.to(torch.float32).to(dtype)
    rounded_once = _rounded_once(doubles, dtype)
    assert not _same_bytes(rounded_once, rounded_twice).all()
    if _EAGER_ROUNDS_ONCE:
        assert _same_bytes(expected[7], rounded_once).all()
    elif not is_ref_mode_enabled(_convert_each.settings):
        expected[7] = rounded_once
    largest = _every_value(dtype, DEVICE).to(torch.float32)
    largest = largest[largest.isfinite()].max()
    for row in (3, 4, 5, 6, 7):
        assert (operands[row].to(torch.float64) > largest.item()).any(), row
    result = _convert_each(*operands, _bytes_as(dtype, (10, _LENGTH)))
    for row in range(10):
        assert _same_bytes(result[row], expected[row]).all(), row


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_every_fp8_value_converted_to_another_dtype_equals_eager(
    dtype: torch.dtype,
) -> None:
    """To a bool, to integers, to bfloat16, to float64 and, by the store, to
    the other fp8 dtype.  None compiled but the conversion to bfloat16, in
    which the infinities and the NaNs of ``float8_e5m2`` were finite values.
    To uint8 every finite value is compared: eager converts through int64
    and keeps the low byte, so -1.0 is 255 and 448.0 is 192.  A signed
    integer dtype is compared in the values that it holds: eager converts
    to it with C's cast, which is undefined for a value outside the dtype,
    and differs between the CPU and the device there.  So is its cast of a
    NaN and of an infinity, to every integer dtype."""
    _skip_without_fp8e4nv(torch.float8_e4m3fn)
    _skip_xpu_before_triton_3_9_e4m3fn(
        dtype,
        "Triton-XPU < 3.9 float8_e4m3fn to bfloat16 conversion differs from eager",
    )
    (other,) = set(_FP8) - {dtype}
    x = _every_value(dtype, DEVICE).reshape(-1)
    targets = (
        torch.bool,
        torch.uint8,
        torch.int16,
        torch.int64,
        torch.bfloat16,
        torch.float64,
        other,
    )
    outs = [_bytes_as(target, (256,)) for target in targets]
    _convert_from(x, *outs)
    values = x.to(torch.float32)
    for target, out in zip(targets, outs, strict=True):
        same = _same_bytes(out, x.to(target))
        if not target.is_floating_point and target != torch.bool:
            held = values.isfinite()
            if target != torch.uint8:
                info = torch.iinfo(target)
                low, high = float(info.min) - 1, float(info.max) + 1
                held &= (values > low) & (values < high)
            else:
                assert (values[held] < 0).any()
                assert (values[held] > 255).any()
            assert held.any()
            assert not held.all()
            same |= ~held
        assert same.all(), target


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
def test_a_float_converted_to_uint8_equals_eager() -> None:
    """Every float16 and bfloat16 value, and float32 and float64 values
    below 0, through the dtype, around 65536 and up to the ends of int64,
    with ``.to`` and by the store.  Each finite value that int64 holds is
    compared: eager converts it through int64 and keeps the low byte.
    Triton's cast gave 0 for -1.0 or less and 255 for 65536.0 or more.  A
    float64 value is not converted through float32: 2**24 + 1 keeps its
    low byte, 1."""
    doubles = _wide_floats(DEVICE)
    operands = (
        _every_value(torch.float16, DEVICE).reshape(-1),
        _every_value(torch.bfloat16, DEVICE).reshape(-1),
        doubles.to(torch.float32),
        doubles,
    )
    out = torch.zeros(8, _LENGTH, dtype=torch.uint8, device=DEVICE)
    result = _convert_to_uint8(*operands, out)
    for row, operand in enumerate(operands):
        held = _held_by_int64(operand)
        values = operand.to(torch.float64)[held]
        assert not held.all(), row
        assert (values <= -1).any(), row
        # No float16 value is as large as 65536.
        past = bool((values >= 65536).any())
        assert past == (operand.dtype != torch.float16), row
        expected = operand.to(torch.uint8)[held]
        assert torch.equal(result[row][held], expected), row
        assert torch.equal(result[row + 4][held], expected), row
    held = _held_by_int64(doubles)
    through_single = doubles.to(torch.float32).to(torch.uint8)
    assert not torch.equal(through_single[held], doubles.to(torch.uint8)[held])


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_an_integer_stored_into_an_fp8_tensor_equals_eager(dtype: torch.dtype) -> None:
    """The integers that the kernel writes within the dtype's finite values,
    17 among them, which the dtype rounds, against eager's assignment of
    each to a row.  The kernel did not compile."""
    _skip_without_fp8e4nv(dtype)
    expected = _bytes_as(dtype, (5, 64))
    for row, number in enumerate((0, 2, 17, -448, True)):
        expected[row, :] = number
    result = _store_integers(_bytes_as(dtype, (5, 64)))
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_float_stored_into_an_fp8_tensor_equals_eager(dtype: torch.dtype) -> None:
    """The floats that the kernel writes within the dtype's finite values,
    two of them beside a tie of two values of a dtype, against eager's
    assignment of each to a row.  Triton's conversion of the number through
    fp32 stored the tie's even neighbour for those.  The bytes are compared,
    so the sign of the two negative zeros is: -1e-100, which the dtype
    rounds to -0.0, is eager's byte under every Triton; the written -0.0 is
    what the installed Triton stores for a written -0.0, which a control
    kernel tells."""
    _skip_without_fp8e4nv(dtype)
    expected = _bytes_as(dtype, (9, 64))
    for row, number in enumerate(_WRITTEN_FLOATS):
        expected[row, :] = number
    assert expected.view(torch.uint8)[[6, 8]].eq(0x80).all()
    # KNOWN_GAPS.md,
    # written-negative-zero-is-positive-zero-under-triton-3-7-and-3-8: the
    # written -0.0 keeps the text that it has on `main`, and a Triton that
    # builds a constant equal to 0 without its sign stores +0.0 for it.
    if not _keeps_the_sign_of_a_written_zero():
        expected[_WRITTEN_FLOATS.index(-0.0), :] = 0.0
    result = _store_floats(_bytes_as(dtype, (9, 64)))
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
def test_an_infinity_stored_into_a_float8_e5m2_tensor_equals_eager() -> None:
    """The two infinities, written, and a float argument that is an
    infinity of either sign or 2.5, against eager's assignment of each to a
    row.  Triton's store gave 57344, the largest finite value, for an
    infinity."""
    dtype = torch.float8_e5m2
    infinity = float("inf")
    for scale in (infinity, -infinity, 2.5):
        expected = _bytes_as(dtype, (3, 64))
        for row, number in enumerate((infinity, -infinity, scale)):
            expected[row, :] = number
        result = _store_infinities(_bytes_as(dtype, (3, 64)), scale)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8)), scale
    assert expected.to(torch.float32)[:2, 0].tolist() == [infinity, -infinity]


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_number_that_fills_an_fp8_tile_equals_eager(dtype: torch.dtype) -> None:
    """``hl.full``, ``torch.full_like`` and a number beside every value of
    the dtype in ``torch.where``, with numbers that the dtype does not hold
    and with two that it holds, against eager.  The kernel did not compile:
    Triton refused each of its four statements with a number that the
    dtype does not hold, and for ``float8_e4m3fn`` the two with a NaN.  A
    NaN is compared by its byte: eager fills with 127, and with 255 for a
    NaN with its sign set."""
    _skip_without_fp8e4nv(dtype)
    x = _every_value(dtype, DEVICE).reshape(-1)
    flags = torch.arange(256, device=DEVICE) % 2 == 0
    expected = _bytes_as(dtype, (8, 256))
    expected[0] = torch.full((256,), 0.3, dtype=dtype, device=DEVICE)
    expected[1] = torch.full_like(x, _BESIDE_A_TIE)
    expected[2] = torch.where(flags, 17, x)
    expected[3] = torch.where(flags, x, 300.0)
    expected[4] = torch.full((256,), 0.5, dtype=dtype, device=DEVICE)
    expected[5] = torch.full_like(x, 0)
    expected[6] = torch.full((256,), float("nan"), dtype=dtype, device=DEVICE)
    expected[7] = torch.full_like(x, -float("nan"))
    not_a_number = expected[6:].view(torch.uint8)
    assert not_a_number[:, 0].tolist() == [127, 255]
    result = _fill(x, flags, _bytes_as(dtype, (8, 256)))
    for row in range(6):
        assert _same_bytes(result[row], expected[row]).all(), row
    assert torch.equal(result[6:].view(torch.uint8), not_a_number)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_fill_that_fp32_rounds_to_negative_zero_equals_eager(
    dtype: torch.dtype,
) -> None:
    """``hl.full``, ``torch.full_like`` and the number beside every value
    of the dtype in ``torch.where``, with negative numbers that fp32 rounds
    to -0.0, against eager by their bytes: 0x80 in every filled element."""
    _skip_without_fp8e4nv(dtype)
    x = _every_value(dtype, DEVICE).reshape(-1)
    flags = torch.arange(256, device=DEVICE) % 2 == 0
    expected = _bytes_as(dtype, (3, 256))
    expected[0] = torch.full((256,), -1e-100, dtype=dtype, device=DEVICE)
    expected[1] = torch.full_like(x, -1e-46)
    expected[2] = torch.where(flags, x, -1e-100)
    filled = expected.view(torch.uint8)
    assert filled[:2].eq(0x80).all() and filled[2, ~flags].eq(0x80).all()
    result = _fill_rounded_by_fp32_to_negative_zero(
        x, flags, _bytes_as(dtype, (3, 256))
    )
    assert torch.equal(result.view(torch.uint8), filled)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_float_argument_that_fills_an_fp8_tile_equals_eager(
    dtype: torch.dtype,
) -> None:
    """``hl.full``, ``torch.full_like`` and the argument beside every value
    of the dtype in ``torch.where``, against eager: for 2.5, and for
    ``float8_e5m2`` for the two infinities, which Triton's fill made the
    largest finite value.  Eager refuses an infinity for ``float8_e4m3fn``."""
    _skip_without_fp8e4nv(dtype)
    x = _every_value(dtype, DEVICE).reshape(-1)
    flags = torch.arange(256, device=DEVICE) % 2 == 0
    infinity = float("inf")
    scales = (2.5, infinity, -infinity) if dtype == torch.float8_e5m2 else (2.5,)
    for scale in scales:
        expected = _bytes_as(dtype, (3, 256))
        expected[0] = torch.full((256,), scale, dtype=dtype, device=DEVICE)
        expected[1] = torch.full_like(x, scale)
        expected[2] = torch.where(flags, scale, x)
        assert expected[0].to(torch.float32)[0].item() == scale
        result = _fill_with_an_argument(x, flags, _bytes_as(dtype, (3, 256)), scale)
        for row in range(3):
            assert _same_bytes(result[row], expected[row]).all(), (scale, row)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_value_that_fills_an_fp8_tile_equals_eager(dtype: torch.dtype) -> None:
    """``hl.full`` with an element of a float16, a bfloat16 and a float32
    tensor and of a tensor of the dtype, and ``torch.full_like`` with a
    comparison, against eager's fill with the element and with True.  For
    ``float8_e5m2`` also an infinity, which Triton's fill made the largest
    finite value; eager refuses an infinity for ``float8_e4m3fn``."""
    _skip_without_fp8e4nv(dtype)
    x = _every_value(dtype, DEVICE).reshape(-1)
    infinity = float("inf")
    elements = [
        (torch.float16, 0.3),
        (torch.bfloat16, 0.3),
        (torch.float32, 0.3),
        (dtype, 2.5),
    ]
    if dtype == torch.float8_e5m2:
        elements += [(torch.float16, infinity), (torch.float32, -infinity)]
    for source, value in elements:
        y = torch.full((4,), value, dtype=torch.float64, device=DEVICE).to(source)
        expected = _bytes_as(dtype, (2, 256))
        expected[0] = torch.full((256,), y[0], dtype=dtype, device=DEVICE)
        expected[1] = torch.full_like(x, True)
        result = _fill_with_a_value(x, y, _bytes_as(dtype, (2, 256)), 3)
        for row in range(2):
            assert _same_bytes(result[row], expected[row]).all(), (source, value, row)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_16_bit_quotient_that_fills_an_fp8_tile_equals_eager(
    dtype: torch.dtype,
) -> None:
    """A float16 quotient that float16 rounds to a tie of two values of
    the fp8 dtype (1087 / 1023 to 1.0625, 1151 / 1023 to 1.125): eager
    fills with the even neighbour, 1.0.  From the fp32 quotient, which lies
    above the tie, the fill was the other neighbour."""
    _skip_without_fp8e4nv(dtype)
    dividend = 1151.0 if dtype == torch.float8_e5m2 else 1087.0
    x = torch.zeros(256, dtype=torch.uint8, device=DEVICE).view(dtype)
    y = torch.tensor([dividend, 1023.0], dtype=torch.float16, device=DEVICE)
    expected = torch.full((256,), y[0] / y[1], dtype=dtype, device=DEVICE)
    assert expected.to(torch.float32)[0].item() == 1.0
    assert (y[0].float() / y[1].float()).to(dtype).to(torch.float32).item() != 1.0
    # KNOWN_GAPS.md, fp8-conversions-before-triton-3-9: a Triton that rounds
    # a float8_e5m2 tie away from zero fills with 1.25.
    if dtype == torch.float8_e5m2 and not _triton_rounds_fp8e5_ties_to_even():
        expected.fill_(1.25)
    result = _fill_with_a_quotient(x, y, _bytes_as(dtype, (256,)))
    assert _same_bytes(result, expected).all()


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize(
    ("dtype", "source"),
    [
        (torch.float32, torch.float16),
        (torch.float64, torch.float16),
        (torch.int32, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16),
    ],
    ids=_case_id,
)
def test_a_16_bit_quotient_that_fills_a_tile_of_another_dtype_equals_eager(
    dtype: torch.dtype, source: torch.dtype
) -> None:
    """2047 / 682.5 is 2.99927 in fp32 and 3.0 in float16; 255 / 85.5 is
    2.98246 in fp32 and 2.984375 in bfloat16.  Eager fills with the 16-bit
    value, 3 for the int32 tile.  From the fp32 quotient the fill was the
    fp32 number, and 2 for the int32 tile."""
    operands = [2047.0, 682.5] if source == torch.float16 else [255.0, 85.5]
    x = torch.zeros(256, dtype=dtype, device=DEVICE)
    y = torch.tensor(operands, dtype=source, device=DEVICE)
    expected = torch.full((256,), y[0] / y[1], dtype=dtype, device=DEVICE)
    unrounded = y[0].float() / y[1].float()
    assert not torch.equal(expected, torch.full_like(expected, unrounded))
    result = _fill_with_a_quotient(x, y, torch.zeros_like(x))
    assert torch.equal(result, expected)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_sum_over_a_zero_fill_in_a_padded_tile_is_positive_zero(
    dtype: torch.dtype,
) -> None:
    """The sums of ``_sum_over_a_zero_fill`` against eager, with their
    signs: +0.0 for three elements of -0.0, as for three of 0.0.  Without
    its mask the sum of the fill of -0.0 was -0.0."""
    _skip_without_fp8e4nv(dtype)
    x = torch.zeros(3, dtype=torch.uint8, device=DEVICE).view(dtype)
    expected = torch.ones((2, 3), dtype=torch.float32, device=DEVICE)
    expected[0] = torch.full_like(x, -0.0).float().sum()
    expected[1] = torch.full((3,), 1e-09, dtype=dtype, device=DEVICE).float().sum()
    assert not torch.signbit(expected).any()
    result = _sum_over_a_zero_fill(x, torch.ones_like(expected))
    assert torch.equal(result, expected)
    assert not torch.signbit(result).any()


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_rounding_that_fills_an_fp8_tile_equals_eager(dtype: torch.dtype) -> None:
    """``torch.sym_int`` and ``math.floor`` of a float argument that fill a
    tile, against eager's fill with the integer: of 2.5; of 17.9 and -17.9,
    whose roundings neither fp8 dtype holds; and of -0.25, which truncates
    to 0."""
    _skip_without_fp8e4nv(dtype)
    # math.floor(-17.9) is -18, the tie of float8_e5m2's -16 and -20.
    # KNOWN_GAPS.md, fp8-conversions-before-triton-3-9: a Triton that rounds
    # the tie away from zero fills with -20, where eager fills -16.
    tie_rounds_away = (
        dtype == torch.float8_e5m2 and not _triton_rounds_fp8e5_ties_to_even()
    )
    x = _every_value(dtype, DEVICE).reshape(-1)
    for scale in (2.5, 17.9, -17.9, -0.25):
        expected = _bytes_as(dtype, (2, 256))
        expected[0] = torch.full((256,), math.trunc(scale), dtype=dtype, device=DEVICE)
        expected[1] = torch.full_like(x, math.floor(scale))
        if tie_rounds_away and scale == -17.9:
            expected[1] = torch.full_like(x, -20.0)
        result = _fill_with_a_rounding(x, _bytes_as(dtype, (2, 256)), scale)
        for row in range(2):
            assert _same_bytes(result[row], expected[row]).all(), (scale, row)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _to_e5m2_from_each_source(
    singles: torch.Tensor,
    halves: torch.Tensor,
    brains: torch.Tensor,
    doubles: torch.Tensor,
    ints: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Each kind of value that a kernel converts to ``float8_e5m2`` below
    compute capability 8.9, a row each: elements of float32, float16,
    bfloat16, float64 and int32 tensors, a fill with a float argument, the
    store of one, and the stores of a written NaN of each sign and of a
    written number past fp32's range, which Triton holds as an fp64 value.
    (A ``float8_e4m3fn`` tensor, which converts through float32 too,
    compiles from 8.9 on only; a written number within the dtype's finite
    values is rounded on the host, ``stored_fp8_number``.)"""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = singles[tile].to(out.dtype)
        out[1, tile] = halves[tile].to(out.dtype)
        out[2, tile] = brains[tile].to(out.dtype)
        out[3, tile] = doubles[tile].to(out.dtype)
        out[4, tile] = ints[tile].to(out.dtype)
        out[5, tile] = hl.full([tile], scale, dtype=out.dtype)
        out[6, tile] = scale
        out[7, tile] = float("nan")
        out[8, tile] = -float("nan")
        out[9, tile] = 1e100
    return out


# The rows of ``_to_e5m2_from_each_source``, each a conversion.
_E5M2_SOURCES = 10


def _tritons_casts_to_e5m2(code: str) -> list[str]:
    """The operands of Triton's casts to ``fp8e5`` in ``code``:
    ``tl.cast(x, tl.float8e5)`` without ``bitcast``, but for a value cast
    under its own name (``v = tl.cast(v, tl.float8e5)``, which
    ``debug_dtype_asserts`` writes after a node of the dtype)."""

    def cast(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "tl.cast"
            and len(node.args) == 2
            and ast.unparse(node.args[1]) == "tl.float8e5"
            and not node.keywords
        )

    tree = ast.parse(code)
    own = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and cast(node.value)
        and ast.unparse(node.targets[0]) == ast.unparse(node.value.args[0])
    }
    return [
        ast.unparse(node.args[0])
        for node in ast.walk(tree)
        if cast(node) and id(node) not in own
    ]


def _e5m2_ties(device: torch.device | str) -> torch.Tensor:
    """Every finite ``float8_e5m2`` value, the midpoints of each two
    neighbours (each a tie, which eager rounds to the even neighbour),
    beside each midpoint its two float32 neighbours and the float64 values
    that float32 rounds onto it, and the values at the ends of a conversion
    through fp16: a NaN, the infinities, 61440 (eager's first infinity) and
    the float32 below it, numbers beyond fp16's range, which a truncation
    to fp16 makes its largest finite value, and numbers below its
    subnormals, which it makes a zero; as float64."""
    values = _every_value(torch.float8_e5m2, device).reshape(-1).double()
    finite = values[values.isfinite()].unique()
    middles = (finite[:-1] + finite[1:]) / 2
    singles = middles.float()
    beside = [
        torch.nextafter(singles, torch.full_like(singles, -math.inf)).double(),
        torch.nextafter(singles, torch.full_like(singles, math.inf)).double(),
        middles - middles.abs() * 2.0**-30,
        middles + middles.abs() * 2.0**-30,
    ]
    ends = torch.tensor(
        [math.nan, math.inf, 61440.0, 61439.99609375, 65520.0, 1e10, 2.0**-26],
        dtype=torch.float64,
        device=device,
    )
    return torch.cat([finite, middles, *beside, ends, -ends])


def _e5m2_sources(device: torch.device | str) -> tuple[torch.Tensor, ...]:
    """The tensors that ``_to_e5m2_from_each_source`` converts:
    ``_e5m2_ties`` in float32, float16, bfloat16 and float64, and as int32
    the integers that are ties of the dtype (9, 18, 36, ... and their
    negatives) and their neighbours, repeated to the same length."""
    ties = _e5m2_ties(device)
    whole = 2 ** torch.arange(3, 16, device=device) * 9 // 8
    zero_one = torch.tensor([0, 1], device=device)
    integers = torch.cat([whole, -whole, whole + 1, zero_one])
    integers = integers.repeat(-(-ties.numel() // integers.numel()))
    return (
        ties.float(),
        ties.half(),
        ties.bfloat16(),
        ties,
        integers[: ties.numel()].int(),
    )


def _assert_each_source_converted(
    result: torch.Tensor,
    sources: tuple[torch.Tensor, ...],
    scale: float,
    *,
    nan_bytes: bool = False,
) -> None:
    """``result`` of ``_to_e5m2_from_each_source`` on ``sources`` and
    ``scale`` against eager's conversions, row by row.  The float64 row is
    against its value rounded once: PyTorch 2.13 and 2.14 convert a float64
    through fp32, which rounds the values beside a tie twice
    (``_EAGER_ROUNDS_ONCE``).  The numbers are against their fp32 values
    converted: 1e100 and a float argument past the dtype are an infinity,
    where eager refuses to fill with them and, except under PyTorch 2.13
    and 2.14, to store them (KNOWN_GAPS.md,
    integer-number-stored-into-an-fp8-tensor).  ``_same_bytes`` takes any
    NaN for a NaN; with ``nan_bytes`` a NaN is eager's byte as well, 0x7F
    or 0xFF by the sign of the NaN converted."""
    length, device = sources[0].numel(), sources[0].device
    numbers = [
        torch.tensor(number, dtype=torch.float32, device=device).expand(length)
        for number in (scale, scale, math.nan, -math.nan, 1e100)
    ]
    expected = [source.to(torch.float8_e5m2) for source in (*sources, *numbers)]
    # ``_rounded_once`` keeps no NaN's sign: a NaN stays eager's.
    once = _rounded_once(sources[3], torch.float8_e5m2).view(torch.uint8)
    eager = expected[3].view(torch.uint8)
    expected[3] = torch.where(sources[3].isnan(), eager, once).view(torch.float8_e5m2)
    for row, (source, wanted) in enumerate(
        zip((*sources, *numbers), expected, strict=True)
    ):
        differ = ~_same_bytes(result[row], wanted)
        if nan_bytes:
            differ |= result[row].view(torch.uint8) != wanted.view(torch.uint8)
        assert not differ.any(), (scale, row, source[differ][:6].tolist())


@_READS_CODE
@pytest.mark.parametrize(
    ("capability", "triton", "ties_away"),
    [
        ((8, 6), "3.7.1", True),
        ((8, 6), "3.8.0", True),
        ((8, 6), "3.9.0", False),
        ((8, 9), "3.7.1", False),
        ((10, 0), "3.8.0", False),
    ],
)
def test_a_conversion_to_e5m2_is_rounded_in_the_kernel_where_triton_rounds_ties_away(
    capability: tuple[int, int],
    triton: str,
    ties_away: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Below compute capability 8.9 Triton converts fp32 to ``fp8e5`` in
    software, which before Triton 3.9 rounds a tie away from zero (1.125 to
    1.25, where eager has 1.0): there each conversion of
    ``_to_e5m2_from_each_source`` is made in the kernel, through the fp16
    value truncated with a sticky bit, and none is Triton's cast.  With
    Triton 3.9 and from 8.9 on each is Triton's cast, and so it is under
    TileIR, whose compiler is not Triton's.  (A conversion of a value that
    is already of the dtype, ``v = tl.cast(v, tl.float8e5)``, which
    ``debug_dtype_asserts`` writes, is none.)  The modelled NVIDIA target
    stays in place through the code generation, which reads it."""
    monkeypatch.setattr(_compat, "get_triton_version", lambda: Version(triton))
    arguments = (
        torch.zeros(64, dtype=torch.float32),
        torch.zeros(64, dtype=torch.float16),
        torch.zeros(64, dtype=torch.bfloat16),
        torch.zeros(64, dtype=torch.float64),
        torch.zeros(64, dtype=torch.int32),
        torch.empty(_E5M2_SOURCES, 64, dtype=torch.float8_e5m2),
        1.125,
    )
    with patch_target_facts(capability=capability, is_hip=False):
        bound = cpu_bind(_to_e5m2_from_each_source, arguments, capability=capability)
        code = bound.to_code(bound.config_spec.default_config())
    rounded_here = ties_away and bound.env.backend.uses_triton_compiler
    rounded = code.count("fp_downcast_rounding='rtz'")
    assert rounded == (_E5M2_SOURCES if rounded_here else 0)
    casts = _tritons_casts_to_e5m2(code)
    assert len(casts) == (0 if rounded_here else _E5M2_SOURCES), casts


@_READS_CODE
@skipIfTileIR("TileIR's compiler is not Triton's: it makes no conversion in the kernel")
@pytest.mark.cpu_render
# The interpreter casts with numpy, which warns of a cast that overflows to
# an infinity: the kernel has such casts, of 1e100 to fp32 among them.
@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
def test_the_conversion_to_e5m2_made_in_the_kernel_equals_eager_in_the_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The code of ``_to_e5m2_from_each_source`` for compute capability 8.6
    under Triton 3.7.1, where each conversion to ``float8_e5m2`` is made in
    the kernel, run in Triton's CPU interpreter: each row is eager's
    conversion of ``_e5m2_sources`` and of the arguments 1.125, -18.0 and a
    NaN of either sign (``_assert_each_source_converted``), and a NaN of
    either sign, in the inputs, the argument or written, is the dtype's NaN
    of that sign, byte for byte (the written ``float("nan")`` 0x7F, as
    eager stores it).  The conversion made in the kernel is a truncation to
    fp16 and integer arithmetic; Triton's own cast is the interpreter's
    there, which does not round as a GPU does."""
    monkeypatch.setattr(_compat, "get_triton_version", lambda: Version("3.7.1"))
    sources = _e5m2_sources("cpu")
    nans = sources[0][sources[0].isnan()]
    assert sorted(torch.signbit(nans).tolist()) == [False, True]
    out = torch.zeros(_E5M2_SOURCES, sources[0].numel(), dtype=torch.uint8)
    arguments = (*sources, out.view(torch.float8_e5m2), 1.125)
    with patch_target_facts(capability=(8, 6), is_hip=False):
        bound = cpu_bind(_to_e5m2_from_each_source, arguments, capability=(8, 6))
        code = bound.to_code(bound.config_spec.default_config())
    assert code.count("fp_downcast_rounding='rtz'") == _E5M2_SOURCES
    for index, scale in enumerate((1.125, -18.0, math.nan, -math.nan)):
        out = torch.zeros(_E5M2_SOURCES, sources[0].numel(), dtype=torch.uint8)
        result = interpret_triton_selection(
            code,
            (*sources, out.view(torch.float8_e5m2), scale),
            tmp_path / f"each_source_{index}.py",
            monkeypatch,
        )
        assert isinstance(result, torch.Tensor)
        _assert_each_source_converted(result, sources, scale, nan_bytes=True)


@_READS_CODE
@pytest.mark.cpu_render
def test_a_written_nan_stored_by_a_kernel_named_float_is_eagers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store of a written NaN writes the NaN by its bits, with no name
    that a kernel's own could shadow. The generated module exports the
    kernel under its name, here ``float``. Run in Triton's
    CPU interpreter, the store writes eager's positive NaN."""

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def float(out: torch.Tensor) -> torch.Tensor:  # noqa: A001 - the kernel's name
        for tile in hl.tile(out.size(0)):
            out[tile] = math.nan
        return out

    out = torch.zeros(64, dtype=torch.float32)
    code = _code(float, out)
    result = interpret_triton_selection(
        code, (out,), tmp_path / "named_float.py", monkeypatch
    )
    assert isinstance(result, torch.Tensor)
    assert result.view(torch.int32).unique().tolist() == [0x7FC00000]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_a_float_tunable(out: torch.Tensor) -> torch.Tensor:
    """A float tunable stored and filled into ``out``, a row each.  Triton
    holds each of its choices, outside fp32's normal range, as an fp64
    constant."""
    number = hl.register_tunable("number", EnumFragment((-1e-40, 1e100)))
    for tile in hl.tile(out.size(1)):
        out[0, tile] = number
        out[1, tile] = hl.full([tile], number, dtype=out.dtype)
    return out


@_READS_CODE
@skipIfTileIR("TileIR's compiler is not Triton's: it makes no conversion in the kernel")
@pytest.mark.cpu_render
# As above: numpy warns of the cast of 1e100 to fp32, an infinity.
@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize("number", [-1e-40, 1e100])
def test_a_float_tunable_converted_to_e5m2_in_the_kernel_is_converted_from_fp32(
    number: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversion to ``float8_e5m2`` made in the kernel (sm_86 under
    Triton 3.7.1) reads fp32 bits, and Triton holds a tunable's value
    outside fp32's normal range as an fp64 constant: the value is converted
    to fp32 first.  In Triton's CPU interpreter -1e-40 is stored and filled
    as -0.0, eager's conversion, and 1e100 as an infinity, fp32's value
    converted (KNOWN_GAPS.md, integer-number-stored-into-an-fp8-tensor)."""
    monkeypatch.setattr(_compat, "get_triton_version", lambda: Version("3.7.1"))
    out = torch.zeros(2, 64, dtype=torch.uint8)
    with patch_target_facts(capability=(8, 6), is_hip=False):
        bound = cpu_bind(
            _store_a_float_tunable, (out.view(torch.float8_e5m2),), capability=(8, 6)
        )
        config = {**dict(bound.config_spec.default_config()), "number": number}
        code = bound.to_code(helion.Config(**config))
    assert code.count("fp_downcast_rounding='rtz'") == 2
    result = interpret_triton_selection(
        code, (out.view(torch.float8_e5m2),), tmp_path / "tunable.py", monkeypatch
    )
    assert isinstance(result, torch.Tensor)
    single = torch.tensor(number, dtype=torch.float32)
    wanted = single.to(torch.float8_e5m2).view(torch.uint8).item()
    assert result.view(torch.uint8).unique().tolist() == [wanted]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_written_nans(out: torch.Tensor) -> torch.Tensor:
    """A written NaN of each sign, stored, a row each."""
    for tile in hl.tile(out.size(1)):
        out[0, tile] = float("nan")
        out[1, tile] = -float("nan")
    return out


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=_case_id
)
def test_a_written_nan_is_stored_with_its_own_sign(dtype: torch.dtype) -> None:
    """Helion's unparser writes a NaN constant as ``(1e309-1e309)``, which
    Python evaluates on x86 to a NaN with its sign bit set: a written
    ``float("nan")`` was stored as a negative NaN (0xFFC00000 in float32),
    where eager stores a positive one.  The store writes the NaN of the
    written sign, byte for byte as eager's assignment.  Eager's conversion
    to bfloat16 makes every NaN 0x7FC0, so a negative NaN is only a NaN
    there (which NaN a conversion returns is not compared)."""
    result = _store_written_nans(torch.zeros(2, 64, dtype=dtype, device=DEVICE))
    expected = torch.zeros(2, 64, dtype=dtype, device=DEVICE)
    expected[0] = float("nan")
    expected[1] = -float("nan")
    bits = torch.int32 if dtype.itemsize == 4 else torch.int16
    rows = 1 if dtype == torch.bfloat16 else 2
    assert torch.equal(result[:rows].view(bits), expected[:rows].view(bits))
    assert result[1].isnan().all()


@skipIfRefEagerMark(
    "compares the kernel's conversions with eager's: ref mode runs eager, "
    "which refuses to fill with -1e10 and rounds a float64 twice under "
    "PyTorch 2.13 and 2.14"
)
@pytest.mark.cuda
# Triton-XPU 3.7.2 float8_e5m2 tie-conversion differs from eager.
@skipIfNotCUDA()
def test_each_kind_of_value_converted_to_e5m2_equals_eager_at_the_ties() -> None:
    """``_to_e5m2_from_each_source`` against eager's conversions
    (``_assert_each_source_converted``) of ``_e5m2_sources`` and of float
    arguments, filled and stored: ties (1.125, -18.0, 7.5 * 2**-13), a NaN
    and a number past fp16's range (-1e10)."""
    sources = _e5m2_sources(DEVICE)
    for scale in (1.125, -18.0, 7.5 * 2.0**-13, math.nan, -1e10):
        out = _bytes_as(torch.float8_e5m2, (_E5M2_SOURCES, sources[0].numel()))
        result = _to_e5m2_from_each_source(*sources, out, scale)
        _assert_each_source_converted(result, sources, scale)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_sum_over_an_fp8_fill_in_a_padded_tile_equals_eager(
    dtype: torch.dtype,
) -> None:
    """The sums of ``_sum_over_a_fill`` against eager: three elements of
    16.0 - 17, and of 16 - 16.  Without its mask the sum took the fourth
    lane of the block as well: -4.0."""
    _skip_without_fp8e4nv(dtype)
    x = torch.zeros(3, dtype=torch.uint8, device=DEVICE).view(dtype)
    expected = torch.zeros((3, 3), dtype=torch.float32, device=DEVICE)
    expected[0] = (torch.full_like(x, 17).float() - 17).sum()
    expected[1] = (torch.full((3,), 17, dtype=dtype, device=DEVICE).float() - 17).sum()
    expected[2] = (torch.full((3,), 16, dtype=dtype, device=DEVICE).float() - 16).sum()
    assert expected[:, 0].tolist() == [-3.0, -3.0, 0.0]
    result = _sum_over_a_fill(x, torch.zeros_like(expected))
    assert torch.equal(result, expected)
