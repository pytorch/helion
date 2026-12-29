"""Truncating and flooring float division needs the correctly rounded quotient.

The Triton and CuTe backends compile an fp32 ``/`` to ``div.full.f32`` (a
reciprocal and a multiply, within 2 ulp), which gives 33 / 33 just below 1:
truncated or floored, that is 0.  A quotient its node rounds to an integer is
``div.rn`` instead (``GenerateASTFromInductor.truediv`` and ``div_rn``), and
so is ``addcdiv``'s without ``fast_math``, and a statistic's sum over its
count (``torch.mean``, ``torch.var``): ptxas contracts the product inside
``div.full`` into a subtract that centres on the mean, so a row of one value
was not centred to zero.

Floor division is eager's algorithm, which divides the dividend less its
remainder (``inductor_lowering_extra._floor_divide_float``): flooring the
rounded quotient ``a / b`` is one too high where the exact quotient lies just
below a whole number, as that of 1 by 0.1 does.
"""

from __future__ import annotations

from contextlib import ExitStack
import functools
import os
from pathlib import Path
import re
import tempfile
import typing
from typing import Any
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._compiler.backend import FloorDivision
from helion._compiler.flydsl.backend import FlyDSLBackend
from helion._compiler.inductor_lowering import GenerateASTFromInductor
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing import skipIfCute
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import device_inputs
from helion._testing.cute_thread_program import run_cute_thread_program
from helion._testing.floor_division import floor_division_operands
from helion._testing.floor_division import floor_divisions
from helion._testing.floor_division import same_floats
from helion._testing.triton_codegen import interpret_triton_kernel
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl
from helion.runtime.settings import _get_backend

# The source checks bind on CPU; the tests that compare results with eager's
# are marked cuda and run in the GPU lane.
pytestmark = pytest.mark.cpu_only

# How each backend spells the round-to-nearest division, the approximate
# division of ``fast_math``, and a quotient rounded to fp16 and widened again.
DIV_RN = {
    "triton": "tl.div_rn(",
    "cute": "rounding=cute.math.RoundingMode.NEAREST_EVEN",
}
FAST_DIVISION = {"triton": "fast_dividef(", "cute": "approx=True"}
# A truncated or floored float64 quotient: ``/`` is correctly rounded there.
# CuTe spells it as a call, which ``fast_math``'s reciprocal hoist leaves.
FLOAT64_QUOTIENT = {
    "triton": r" = \w+ / \w+\n",
    "cute": r" = cute\.math\.div\(cutlass\.Float64\(\w+\), cutlass\.Float64\(\w+\)\)\n",
}
ROUNDED_TO_FP16 = {
    "triton": ", tl.float16), tl.float32)",
    "cute": "cutlass.Float32(cutlass.Float16(",
}
# The exact remainder floor division takes out of its dividend, and a cast
# to fp16 (CuTe's store spells one more).
FMOD = {"triton": "libdevice.fmod(", "cute": " % "}
TO_FP16 = {"triton": ", tl.float16)", "cute": "cutlass.Float16("}
# A float32 value (group 1) that is truncated (group 3) and then rounded to
# a 16-bit dtype, which ``{dtype}`` names: the product of a value (group 2)
# and a number, or the correctly rounded quotient of a value (group 2) by
# the scalar kernel argument ``divisor`` read as a float32.  And a value
# widened to float32.
TRUNCATED_THEN_ROUNDED = {
    "triton": (
        r"(v_\d+) = {value}\n"
        r"\s+(v_\d+) = libdevice\.trunc\(\1\)\n"
        r"\s+v_\d+ = tl\.cast\(\3, tl\.{dtype}\)\n"
    ),
    "cute": (
        r"(v_\d+) = {value}\n"
        r"\s+(v_\d+) = cute\.math\.trunc\(\1\)\n"
        r"\s+v_\d+ = cutlass\.{dtype}\(\3\)\n"
    ),
}
PRODUCT = r"(v_\d+) \* v_\d+"
QUOTIENT_BY_THE_SCALAR = {
    "triton": (
        r"tl\.div_rn\(tl\.cast\((v_\d+), tl\.float32\), "
        r"tl\.cast\(divisor, tl\.float32\)\)"
    ),
    "cute": (
        r"cute\.math\.div\(cutlass\.Float32\((v_\d+)\), "
        r"cutlass\.Float32\(divisor\), "
        r"rounding=cute\.math\.RoundingMode\.NEAREST_EVEN\)"
    ),
}
WIDENED = {
    "triton": r"tl\.cast\((?:load|quotient)(?:_\d+)?, tl\.float32\)\n",
    "cute": r"cutlass\.Float32\((?:load|quotient)(?:_\d+)?\)\n",
}


def _truncated(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], y[tile], rounding_mode="trunc")
    return out


def _floored(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], y[tile], rounding_mode="floor")
    return out


def _floor_divided(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // y[tile]
    return out


def _plain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] / y[tile]
    return out


def _read_quotient(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([3, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        q = x[tile] / y[tile]
        out[0, tile] = q
        out[1, tile] = q - q
        out[2, tile] = q * y[tile].float()
    return out


def _quotient_case(
    dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # A half overflow must be visible to the subtraction. For either
    # dtype a wider store and an fp32 product must see the rounded quotient.
    x = torch.tensor([65504, 1, 3, 11], dtype=dtype, device=device).repeat(16)
    y = torch.tensor([0.5, 3, 7, 13], dtype=dtype, device=device).repeat(16)
    q = x / y
    return x, y, torch.stack([q, q - q, q * y.float()])


def _truncated_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        quotient = x[tile]
        quotient.div_(y[tile], rounding_mode="trunc")
        out[tile] = quotient
    return out


def _floored_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        quotient = x[tile]
        quotient.div_(y[tile], rounding_mode="floor")
        out[tile] = quotient
    return out


def _floor_divided_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        quotient = x[tile]
        quotient.floor_divide_(y[tile])
        out[tile] = quotient
    return out


def _floor_divided_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, :] = x[tile, :] // y[tile, :]
    return out


def _divided_in_place(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        quotient = x[tile]
        quotient.div_(y[tile])
        out[tile] = quotient
    return out


def _truncated_by_a_scalar(x: torch.Tensor, divisor: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], divisor, rounding_mode="trunc")
    return out


def _truncated_by_a_scalar_then_added(x: torch.Tensor, divisor: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], divisor, rounding_mode="trunc") + x[tile]
    return out


def _elements_truncated_by_a_scalar(x: torch.Tensor, divisor: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i] = torch.div(x[i], divisor, rounding_mode="trunc") + x[i]
    return out


def _floor_divided_by_a_literal(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // 0.1
    return out


def _floor_divided_by_a_tiny_literal(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // 1e-40
    return out


def _floor_divided_by_an_int(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // 4611686293305294849
    return out


def _an_int_floor_divided(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 4611686293305294849 // x[tile]
    return out


def _a_bf16_tie_floor_divided(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 1077936129 // x[tile]
    return out


def _a_uint64_floor_divided(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 18446743523953737727 // x[tile]
    return out


def _truncated_by_numbers(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.div(x[tile], 4611686293305294849, rounding_mode="trunc")
        out[1, tile] = torch.div(x[tile], 16777217, rounding_mode="trunc")
        out[2, tile] = torch.div(x[tile], 3.0000001, rounding_mode="trunc")
        out[3, tile] = torch.div(x[tile], 7, rounding_mode="trunc")
        out[4, tile] = torch.div(x[tile], 41, rounding_mode="trunc")
    return out


def _ints_truncated(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = torch.div(4611686293305294849, x[tile], rounding_mode="trunc")
        out[1, tile] = torch.div(1077936129, x[tile], rounding_mode="trunc")
    return out


def _truncated_by_a_number_then_added(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.div(x[tile], 7, rounding_mode="trunc") + y[tile]
    return out


def _truncated_by_xpu_numbers(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.div(v, 41, rounding_mode="trunc").float()
        out[1, tile] = torch.div(v, 0.1, rounding_mode="trunc").float()
        out[2, tile] = torch.div(v, 65, rounding_mode="trunc").float()
        out[3, tile] = torch.div(v, 7, rounding_mode="trunc").float()
    return out


def _floor_divided_by_a_scalar(x: torch.Tensor, divisor: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] // divisor
    return out


def _addcdiv(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.addcdiv(x[tile], a[tile], b[tile], value=0.5)
    return out


def _centred(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        out[tile, :] = row - torch.mean(row, dim=-1, keepdim=True)
    return out


def _variance(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.var(x[tile, :], dim=-1)
    return out


def _variance_and_mean(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :]
        var, mean = torch.var_mean(row, dim=-1, keepdim=True, correction=0)
        out[tile, :] = (row - mean) * torch.rsqrt(var + 1e-5)
    return out


def _layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """The statements of the better-benchmark LayerNorm ports
    (``var_mean_da5aa7a47091``): a two-pass variance in fp32."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        centered = row - torch.mean(row, dim=-1, keepdim=True)
        var = torch.mean(centered * centered, dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + 1e-12)
        y = y * weight[None, :].to(torch.float32) + bias[None, :].to(torch.float32)
        out[tile, :] = y.to(out.dtype)
    return out


def _constant_rows(columns: int, dtype: torch.dtype) -> torch.Tensor:
    """256 rows of ``columns`` elements, each row one bf16 value: every
    partial sum of a row is exact in fp32, in any order."""
    values = torch.linspace(-12.4, 12.4, 256, device=DEVICE).to(torch.bfloat16)
    return values.to(dtype)[:, None].expand(256, columns).contiguous()


def _eager_cuda(
    x: torch.Tensor | float, y: torch.Tensor | float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x // y`` of ``dtype`` operands as eager's CUDA kernel computes it,
    from eager on the CPU, and the elements that holds for.

    The CUDA kernel computes a 16-bit dtype in float32, reads a scalar
    divisor as a float32 and a scalar dividend in the dtype, and rounds to
    the dtype twice: the floored quotient, then its step to the nearest
    whole number.  That is one rounding of the float32 result while the
    dtype holds every whole number: below 2048 in fp16, 256 in bf16.
    Eager's CPU kernels for a 16-bit dtype compute other values (two
    tensors: every step in the dtype).  (For a scalar divisor the CUDA
    kernel also multiplies by its reciprocal, which shows from a quotient of
    2**21 on in float32; these operands have none.)
    """
    if dtype in (torch.float32, torch.float64):
        expected = x // y
        return expected, torch.ones_like(expected, dtype=torch.bool)
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=dtype)
    if isinstance(y, torch.Tensor):
        y = y.to(torch.float32)
    quotient = x.to(torch.float32) // y
    exact = quotient.abs() < 2 / torch.finfo(dtype).eps
    return quotient.to(dtype), exact | ~quotient.isfinite()


@functools.cache
def _multiples() -> tuple[torch.Tensor, torch.Tensor]:
    """``q * b`` and ``b`` for every factor pair up to 128, a third of the
    products negated: each quotient is exactly ``q`` or ``-q``."""
    factor = torch.arange(1, 129, device=DEVICE, dtype=torch.float32)
    q, b = torch.meshgrid(factor, factor, indexing="ij")
    x, y = (q * b).reshape(-1), b.reshape(-1).contiguous()
    sign = torch.where(torch.arange(x.numel(), device=DEVICE) % 3 == 0, -1.0, 1.0)
    return (x * sign).contiguous(), y


@functools.cache
def _addcdiv_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(1 << 14, device=DEVICE, generator=generator)
    a = torch.randn(1 << 14, device=DEVICE, generator=generator)
    b = torch.rand(1 << 14, device=DEVICE, generator=generator) + 0.5
    return x, a, b


@functools.cache
def _every_value(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Every value of the 16-bit ``dtype`` (its 65536 bit patterns) and a
    permutation of them."""
    patterns = torch.arange(1 << 16, device=DEVICE)
    shuffled = (patterns * 40503 + 12345) % (1 << 16)
    x, y = ((p - (1 << 15)).to(torch.int16).view(dtype) for p in (patterns, shuffled))
    return x, y


def _same_bits(out: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Where two 16-bit float tensors hold the same bits, or a NaN each."""
    same = out.view(torch.int16) == expected.view(torch.int16)
    return same | (out.isnan() & expected.isnan())


@functools.cache
def _run(fn: Any, dtype: torch.dtype = torch.float32) -> tuple[str, torch.Tensor]:
    """``fn``'s generated code and its result, compiled once per module."""
    operands = _addcdiv_operands() if fn is _addcdiv else _multiples()
    args = tuple(operand.to(dtype) for operand in operands)
    return code_and_output(helion.kernel(fn, static_shapes=True), args)


# ``debug_dtype_asserts`` (``HELION_DEBUG_DTYPE_ASSERTS=1``, which one CI job
# exports for the whole suite) writes after a node of the Triton code a cast
# of its value to the node's dtype, under the value's own name, and an assert
# of that dtype: ``load = tl.cast(load, tl.float32)`` after a float32 load.
# The two statements together are the setting's alone.
_DEBUG_DTYPE_ASSERT = re.compile(
    r"^[ \t]*(\w+) = tl\.cast\(\1, (tl\.\w+)\)\n"
    r"[ \t]*tl\.static_assert\(\1\.dtype == \2\)\n",
    re.MULTILINE,
)


@functools.cache
def _render(
    fn: Any,
    dtype: torch.dtype = torch.float32,
    divisor_dtype: torch.dtype | None = None,
    traced_on_cuda: bool = False,
    **settings: object,
) -> str:
    """``fn``'s generated code for a dividend of ``dtype`` and a divisor of
    ``divisor_dtype`` (the same dtype by default), or for the one ``[rows,
    7]`` tensor of ``dtype`` that a statistic's kernel takes, bound on CPU,
    once per module.  ``traced_on_cuda`` traces the inputs as ``cuda:0``
    tensors, as the kernels of a host number are.  The code is the kernel's
    with or without ``debug_dtype_asserts``: the statements that the setting
    adds (``_DEBUG_DTYPE_ASSERT``) are left out, so that a cast that is
    counted or looked for is one that the lowering wrote."""
    x = torch.ones(64, dtype=dtype)
    y = torch.ones(64, dtype=divisor_dtype or dtype)
    args: tuple[object, ...] = (x, y)
    if fn in (
        _truncated_by_a_scalar,
        _truncated_by_a_scalar_then_added,
        _elements_truncated_by_a_scalar,
        _floor_divided_by_a_scalar,
    ):
        args = (x, 3.0)
    if fn in (_centred, _variance, _variance_and_mean):
        args = (torch.ones(8, 7, dtype=dtype),)
    with ExitStack() as stack:
        if traced_on_cuda or fn in (
            _addcdiv,
            _truncated_by_numbers,
            _truncated_by_a_number_then_added,
        ):
            # Inductor takes addcdiv's div_rn path, and multiplies by the
            # reciprocal of a host divisor, on a CUDA device only: the
            # inputs are traced as ``cuda:0`` tensors, still without a CUDA
            # context (``cpu_render_target`` re-homes them for CuTe).
            if fn is _addcdiv:
                args = (x, x, y)
            stack.enter_context(cpu_render_target(fake_device_sm_count=148))
            stack.enter_context(device_inputs(TritonBackend))
        else:
            stack.enter_context(cpu_render_target())
        bound = cpu_bind(helion.kernel(fn, static_shapes=True, **settings), args)
        code = bound.to_code(bound.config_spec.default_config())
        return _DEBUG_DTYPE_ASSERT.sub("", code)


def _run_on_cpu(code: str, args: tuple[object, ...]) -> torch.Tensor:
    if _get_backend() == "cute":
        result = run_cute_thread_program(code, args)
    else:
        with (
            tempfile.TemporaryDirectory() as directory,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            result = interpret_triton_selection(
                code, args, Path(directory) / "division.py", monkeypatch, libdevice=True
            )
    assert isinstance(result, torch.Tensor)
    return result


def _floor_divisions_on_the_cpu(
    x: torch.Tensor, y: torch.Tensor, arguments: list[float]
) -> list[torch.Tensor]:
    """The rows of ``floor_divisions`` for each scalar argument, from the
    generated code run on the CPU: the Triton backend's in Triton's
    interpreter, with libdevice's flush of subnormals, and the CuTe
    backend's as its per-thread program."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(floor_divisions, static_shapes=True), (x, y, arguments[0])
        )
        code = bound.to_code(bound.config_spec.default_config())
    return [_run_on_cpu(code, (x, y, argument)) for argument in arguments]


@functools.cache
def _triton_interpreter_runs_inductors_minimum() -> bool:
    """Whether Triton's CPU interpreter runs the float minimum that the
    installed Inductor prints, which the floor division's code holds for
    the magnitudes of its operands.  Inductor's printer says which: Triton's
    own ``tl.minimum(a, b, tl.PropagateNan.ALL)``, or, from the Inductor of
    PyTorch 2.13, its helper ``triton_helpers.minimum(a, b)``, the same
    NaN-propagating minimum on a device.  The helper's ``mask |= a != a`` is
    what the interpreter of Triton 3.7 cannot compute when ``a`` is a scalar
    (a division with a scalar dividend): it ors a bool array with a float
    one.  The helper is run once, with a scalar, to ask."""
    from torch._inductor.codegen.triton import TritonOverrides
    from torch._inductor.runtime import triton_helpers
    import triton
    import triton.language as tl
    from triton.runtime.errors import InterpreterError

    if "triton_helpers.minimum(" not in TritonOverrides.minimum("a", "b"):
        return True

    @triton.jit
    def minimum_of_a_scalar(pointer, scalar):
        offsets = tl.arange(0, 4)
        values = tl.load(pointer + offsets)
        tl.store(pointer + offsets, triton_helpers.minimum(scalar, values))

    try:
        interpret_triton_kernel(minimum_of_a_scalar, (1,), torch.ones(4), 0.5)
    except InterpreterError:
        return False
    return True


def _skip_unless_the_interpreter_runs_the_minimum(
    test: typing.Callable[[Any], None],
) -> typing.Callable[[Any], None]:
    """Skip a test that runs the floor division's Triton code in Triton's
    interpreter where that interpreter cannot run the code's minimum."""

    @functools.wraps(test)
    def run(self: Any) -> None:
        if (
            _get_backend() == "triton"
            and not _triton_interpreter_runs_inductors_minimum()
        ):
            self.skipTest(
                "Triton's CPU interpreter cannot run the minimum helper that "
                "the installed Inductor prints (triton_helpers.minimum)"
            )
        test(self)

    return run


@onlyBackends(["triton", "cute"])
@skipIfTileIR("TileIR keeps `/` for a rounded quotient (tl.div_rn was not tried there)")
class TestRoundedDivision(TestCase):
    @pytest.mark.cuda
    def test_true_division_rounds_before_another_op_on_device(self) -> None:
        kernel = helion.kernel(_read_quotient, static_shapes=True)
        for dtype in (torch.float16, torch.bfloat16):
            x, y, expected = _quotient_case(dtype, DEVICE)
            _, result = code_and_output(kernel, (x, y))
            torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)

    @skipIfRefEager("runs the generated code")
    def test_true_division_rounds_before_another_op_reads_it(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            x, y, expected = _quotient_case(dtype, torch.device("cpu"))
            code = _render(_read_quotient, dtype)
            result = _run_on_cpu(code, (x, y))
            torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)

    @pytest.mark.cuda
    def test_multiples_divide_to_their_factor(self) -> None:
        x, y = _multiples()
        for fn, mode in (
            (_truncated, "trunc"),
            (_floored, "floor"),
            (_floor_divided, "floor"),
        ):
            _, out = _run(fn)
            torch.testing.assert_close(
                out, torch.div(x, y, rounding_mode=mode), rtol=0, atol=0
            )

    @pytest.mark.cuda
    def test_a_16_bit_quotient_truncates_as_eager_does(self) -> None:
        # The products past 2048 are not fp16 values, so their quotients are
        # not whole: eager rounds each to its dtype before truncating it
        # (2.9998 is 3 in fp16), and truncating the fp32 quotient gave 2.
        # XPU eager does not round an fp16 quotient, and neither does the
        # kernel there (test_an_fp16_quotient_is_not_rounded_on_xpu).
        for dtype in (torch.float16, torch.bfloat16):
            x, y = (operand.to(dtype) for operand in _multiples())
            _, out = _run(_truncated, dtype)
            torch.testing.assert_close(
                out, torch.div(x, y, rounding_mode="trunc"), rtol=0, atol=0
            )

    @skipIfCute("XPU kernels are Triton's")
    @skipIfRefEager("checks the generated code")
    def test_an_fp16_quotient_is_not_rounded_on_xpu(self) -> None:
        # XPU eager's fp16 kernel truncates the unrounded quotient (2144 / 65
        # is 32 there, and 33 where 32.98 is rounded to fp16 first); its bf16
        # kernel rounds first, as on CUDA.  Rendered for an XPU device
        # without one.
        for dtype, cast in (
            (torch.float16, "tl.float16"),
            (torch.bfloat16, "tl.bfloat16"),
        ):
            operand = torch.ones(64, dtype=dtype)
            with cpu_render_target():
                bound = cpu_bind(
                    helion.kernel(_truncated, static_shapes=True), (operand, operand)
                )
                with patch.object(bound.env, "device", torch.device("xpu")):
                    code = bound.to_code(bound.config_spec.default_config())
            self.assertIn("tl.div_rn(", code)
            rounded = f", {cast}), tl.float32)" in code
            self.assertEqual(rounded, dtype == torch.bfloat16)

    @pytest.mark.cuda
    @skipIfCute("XPU kernels are Triton's")
    @unittest.skipUnless(DEVICE.type == "xpu", "compare with XPU eager")
    def test_xpu_scalar_truncation_matches_eager(self) -> None:
        kernel = helion.kernel(_truncated_by_xpu_numbers, static_shapes=True)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.tensor([41, 1, -2144, 1800, 14344], dtype=dtype, device=DEVICE)
            _, result = code_and_output(kernel, (x,))
            expected = torch.stack(
                [
                    torch.div(x, d, rounding_mode="trunc").float()
                    for d in (41, 0.1, 65, 7)
                ]
            )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfCute("XPU kernels are Triton's")
    @skipIfRefEager("runs the generated code")
    def test_xpu_scalar_truncation_computes_in_float32(self) -> None:
        # XPU switched to direct division in 2.16. 41 * reciprocal(41)
        # is below one, bf16(0.1) changes 1 / 0.1, and rounding -2144 / 65
        # to half before truncation gives -33. Reading as float32 exposes
        # a missing final rounding (1800 / 7 in bf16).
        installed = _compat.requires_torch_version
        for dtype, direct in (
            (torch.float16, False),
            (torch.bfloat16, False),
            (torch.float16, True),
            (torch.bfloat16, True),
        ):

            def version(minimum: str, direct: bool = direct) -> bool:
                return direct if minimum == "2.16" else installed(minimum)

            x = torch.tensor([41, 1, -2144, 1800, 14344], dtype=dtype)
            with (
                cpu_render_target(),
                patch.object(_compat, "requires_torch_version", version),
            ):
                bound = cpu_bind(
                    helion.kernel(_truncated_by_xpu_numbers, static_shapes=True), (x,)
                )
                with patch.object(bound.env, "device", torch.device("xpu")):
                    code = bound.to_code(bound.config_spec.default_config())
            self.assertEqual(code.count("tl.div_rn("), 4 if direct else 0, code)
            result = _run_on_cpu(code, (x,))
            divisors = torch.tensor([41, 0.1, 65, 7], dtype=torch.float32)[:, None]
            quotients = (
                x.float() / divisors if direct else x.float() * divisors.reciprocal()
            )
            expected = quotients.trunc().to(dtype).float()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @pytest.mark.cuda
    def test_addcdiv_divides_as_eager_does(self) -> None:
        """Inductor's ``addcdiv`` asks for ``div_rn`` so that its quotient
        rounds as eager's before the multiply-add; with ``/`` 14% of fp32
        results differed, by up to 0.6%."""
        x, a, b = _addcdiv_operands()
        _, out = _run(_addcdiv)
        torch.testing.assert_close(
            out, torch.addcdiv(x, a, b, value=0.5), rtol=0, atol=0
        )

    @skipIfRefEager("checks the generated code")
    @unittest.skipUnless(
        torch.backends.cuda.is_built(),
        "traces addcdiv on a fake CUDA device, which this torch build lacks",
    )
    def test_addcdiv_quotient_is_div_rn_without_fast_math(self) -> None:
        self.assertIn(DIV_RN[_get_backend()], _render(_addcdiv))
        # Nothing rounds addcdiv's quotient to an integer, so ``fast_math``
        # leaves it the backend's ``/``.
        self.assertNotIn(DIV_RN[_get_backend()], _render(_addcdiv, fast_math=True))

    @skipIfRefEager("checks the generated code")
    def test_a_statistic_divides_its_sum_by_the_count_with_div_rn(self) -> None:
        division = DIV_RN[_get_backend()]
        # The mean; the mean and the variance of ``torch.var``.
        self.assertEqual(_render(_centred).count(division), 1)
        self.assertEqual(_render(_variance).count(division), 2)
        # ``torch.var_mean`` divides its variance at a node of two tensors.
        self.assertEqual(_render(_variance_and_mean).count(division), 2)
        # A 16-bit mean is computed in fp32; a float64 ``/`` is correctly
        # rounded already; ``fast_math`` keeps the backend's ``/``.
        self.assertIn(division, _render(_centred, torch.bfloat16))
        self.assertNotIn(division, _render(_centred, torch.float64))
        self.assertNotIn(division, _render(_centred, fast_math=True))
        self.assertNotIn(division, _render(_variance, fast_math=True))

    @skipIfRefEager("checks the generated code")
    def test_a_quotient_that_stays_a_division_asks_inductor_for_no_div_rn(
        self,
    ) -> None:
        """PyTorch before 2.12 has no ``div_rn`` among Inductor's op
        overrides.  A quotient that a lowering asks to be rounded and that
        keeps ``/`` (a float64 one, a statistic's or ``addcdiv``'s under
        ``fast_math``) is the handler's own ``truediv``."""
        default = GenerateASTFromInductor._default

        def without_div_rn(
            handler: GenerateASTFromInductor,
            name: str,
            args: tuple[object, ...],
            kwargs: dict[str, object],
        ) -> str:
            self.assertNotEqual(name, "div_rn")
            return default(handler, name, args, kwargs)

        division = DIV_RN[_get_backend()]
        with patch.object(GenerateASTFromInductor, "_default", without_div_rn):
            for fn, dtype, settings in (
                (_centred, torch.float64, {}),
                (_variance_and_mean, torch.float64, {}),
                (_centred, torch.float32, {"fast_math": True}),
                (_variance_and_mean, torch.float32, {"fast_math": True}),
            ):
                code = _render.__wrapped__(fn, dtype, **settings)
                self.assertNotIn(division, code, (fn.__name__, dtype, settings))
            for fn, settings in (
                (_floored_in_place, {"divisor_dtype": torch.float64}),
                (_addcdiv, {"fast_math": True}),
            ):
                code = _render.__wrapped__(fn, **settings)
                self.assertNotIn(division, code, (fn.__name__, settings))

    @pytest.mark.cuda
    @skipIfRefEager(
        "eager's torch.mean multiplies by the count's reciprocal on a CUDA "
        "device, which leaves most of these rows uncentred"
    )
    def test_a_row_of_one_value_is_centred_to_zero(self) -> None:
        """1000 is no power of two, and the product with its rounded
        reciprocal is not the row's value for 172 of these 256 values: the
        kernel's statements run by eager leave those rows uncentred.  The
        difference from the mean was ``-c * 2**-24.3`` in every row on both
        backends (the product fused into the subtract)."""
        x = _constant_rows(1000, torch.float32)
        _, out = code_and_output(helion.kernel(_centred, static_shapes=True), (x,))
        torch.testing.assert_close(out, torch.zeros_like(x), rtol=0, atol=0)

    @pytest.mark.cuda
    def test_a_layer_norm_of_constant_rows_is_its_bias(self) -> None:
        """The better-benchmark audit's ``rows_constant_exact``: eager's
        ``var_mean`` of a constant row is the constant and 0, so the output
        is the bias.  With the mean a fused ``sum * RN(1 / 768)`` the
        centred row was ``-c * 2**-25`` and its variance ``c**2 * 2**-50``
        beside an epsilon of 1e-12: the output was off by up to 4.6 on CuTe
        (the audited ports by up to 1.5).  On Triton these statements
        returned the bias before as well."""
        x = _constant_rows(768, torch.bfloat16)
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        weight, bias = (
            (4 * torch.randn(768, device=DEVICE, generator=generator)).to(x.dtype)
            for _ in range(2)
        )
        kernel = helion.kernel(_layer_norm, static_shapes=True)
        _, out = code_and_output(kernel, (x, weight, bias))
        var, mean = torch.var_mean(x.float(), dim=-1, keepdim=True, correction=0)
        expected = ((x.float() - mean) * torch.rsqrt(var + 1e-12) * weight + bias).to(
            x.dtype
        )
        torch.testing.assert_close(expected, bias.expand_as(x), rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfRefEager("checks the generated code")
    def test_the_quotient_is_div_rn(self) -> None:
        for fn, dtype in (
            (_truncated, torch.float32),
            (_truncated, torch.float16),
            (_floored, torch.float32),
            (_floor_divided, torch.float32),
        ):
            self.assertIn(DIV_RN[_get_backend()], _render(fn, dtype))
        # A plain quotient keeps the backend's ``/``.
        self.assertNotIn(DIV_RN[_get_backend()], _render(_plain))

    @skipIfRefEager("checks the generated code")
    def test_floor_division_divides_the_dividend_less_its_remainder(self) -> None:
        for fn in (
            _floored,
            _floor_divided,
            _floored_in_place,
            _floor_divided_in_place,
        ):
            code = _render(fn)
            self.assertIn(FMOD[_get_backend()], code)
            self.assertEqual(code.count(DIV_RN[_get_backend()]), 1)
            # Inductor's lowering floored ``a / b`` and patched the
            # infinities, which the remainder takes care of.
            self.assertNotIn("isinf", code)
        # Whole numbers divide as before.
        integers = _render(_floor_divided, torch.int32)
        self.assertNotIn(FMOD[_get_backend()], integers)
        self.assertNotIn(DIV_RN[_get_backend()], integers)

    @skipIfRefEager("checks the generated code")
    def test_tiny_operands_are_scaled_where_the_remainder_flushes_them(self) -> None:
        # With Triton's flush-to-zero option, ``libdevice.fmod`` takes
        # a subnormal float32 for zero: both operands are scaled by 2**64
        # when either is tiny.  No fp16 value is a subnormal float32, but a
        # host scalar beside an fp16 tensor may be one (a literal says so
        # itself), and a float64 is not flushed.
        for fn, dtype, scaled in (
            (_floor_divided, torch.float32, True),
            (_floor_divided, torch.bfloat16, True),
            (_floor_divided, torch.float16, False),
            (_floor_divided, torch.float64, False),
            (_floor_divided_by_a_scalar, torch.float16, True),
            (_floor_divided_by_a_literal, torch.float16, False),
            (_floor_divided_by_a_tiny_literal, torch.float16, True),
            (_floor_divided_by_a_literal, torch.float32, True),
            (_floor_divided_by_a_scalar, torch.float64, False),
        ):
            code = _render(fn, dtype)
            with self.subTest(fn=fn.__name__, dtype=dtype):
                self.assertEqual(
                    f", {2.0**64}," in code, scaled and _get_backend() == "triton"
                )

    @skipIfCute("Other backends' code is rendered once, under the Triton backend")
    @skipIfRefEager("checks the generated code")
    def test_a_backend_without_a_remainder_keeps_inductors_lowering(self) -> None:
        # FlyDSL's op handler inherits Triton's ``libdevice.fmod`` text, a
        # name that its modules do not have, and TileIR's compiler fails on
        # ``libdevice.fmod`` and ``libdevice.copysign``
        # (``FloorDivision.INDUCTOR``).  Their floor division stays the
        # floor of the rounded quotient: KNOWN_GAPS.md,
        # float-floor-division-on-pallas-tileir-flydsl.  Rendered without
        # FlyDSL's package or TileIR's driver, which selecting the backends
        # asks for.  FlyDSL refuses debug_dtype_asserts (they are Triton
        # checks), which the dtype-asserts job turns on for every kernel;
        # TileIR's code is Triton's and takes them.
        rows = torch.ones(4, 64)
        with patch.object(FlyDSLBackend, "validate_environment", lambda self: None):
            bound = cpu_bind(
                helion.kernel(
                    _floor_divided_rows, backend="flydsl", debug_dtype_asserts=False
                ),
                (rows, rows),
            )
            flydsl = bound.to_code(bound.config_spec.default_config())
        with patch.dict(os.environ, {"ENABLE_TILE": "1"}):
            bound = cpu_bind(
                helion.kernel(_floor_divided, backend="tileir"), (rows[0], rows[0])
            )
            tileir = bound.to_code(bound.config_spec.default_config())
        for code, floored in (
            (flydsl, r" = fmath\.floor\(\w+\)\n"),
            (tileir, r" = libdevice\.floor\(\w+\)\n"),
        ):
            self.assertNotIn("fmod", code)
            self.assertNotIn("copysign", code)
            self.assertRegex(code, floored)

    @skipIfCute("Other backends' code is rendered once, under the Triton backend")
    @skipIfRefEager("checks the generated code")
    def test_metal_divides_by_a_host_scalar_and_rounds_once(self) -> None:
        # Eager's kernel on Metal (``c10::metal::div_floor``) divides by a
        # host scalar, where CUDA's multiplies by its reciprocal, and rounds
        # a 16-bit result once, at the output, where CUDA's rounds twice.
        # Metal refuses debug_dtype_asserts (they are Triton checks), which
        # the dtype-asserts job turns on for every kernel.
        for dtype, casts in ((torch.float32, 0), (torch.float16, 1)):
            operand = torch.ones(64, dtype=dtype)
            bound = cpu_bind(
                helion.kernel(
                    _floor_divided_by_a_literal,
                    backend="metal",
                    debug_dtype_asserts=False,
                ),
                (operand, operand),
            )
            code = bound.to_code(bound.config_spec.default_config())
            self.assertIn(" = metal.fmod(", code)
            # The sign of a zero quotient: an op that the Metal handler has
            # of its own, for the Inductor that has none (PyTorch 2.14).
            self.assertIn(" = metal.copysign(", code)
            self.assertRegex(code, r" = \w+ / \w+\n")
            self.assertNotIn(" = 10.0\n", code)
            self.assertNotRegex(code, r" = v_\d+ \* ")
            self.assertEqual(code.count("static_cast(half, "), casts)

    @skipIfRefEager("checks the generated code")
    def test_floor_division_by_a_host_scalar_multiplies_by_its_reciprocal(
        self,
    ) -> None:
        # Eager's kernel for a host scalar reads it as a float32, next to a
        # 16-bit tensor too (0.1 is 0.09998 in fp16), and multiplies by its
        # reciprocal.
        for dtype, divisor, reciprocal in (
            (torch.float32, "0.10000000149011612", "10.0"),
            (torch.float16, "0.10000000149011612", "10.0"),
            (torch.float64, "0.1", "10.0"),
        ):
            code = _render(_floor_divided_by_a_literal, dtype)
            self.assertIn(FMOD[_get_backend()], code)
            self.assertNotIn(DIV_RN[_get_backend()], code)
            for constant in (divisor, reciprocal):
                self.assertRegex(code, rf"[ ,]{re.escape(constant)}[,\n]")
        # A scalar argument's reciprocal is the one division, an exact one.
        code = _render(_floor_divided_by_a_scalar)
        self.assertIn(FMOD[_get_backend()], code)
        self.assertEqual(code.count(DIV_RN[_get_backend()]), 1)

    @skipIfRefEager("checks the generated code")
    def test_a_host_divisor_is_read_on_the_cpu_whatever_the_default_device(
        self,
    ) -> None:
        # The lowering computes the reciprocal of a host divisor with a tensor
        # of its own.  That tensor is a CPU one: with ``meta`` for PyTorch's
        # default device it held no number, and the kernel did not bind.
        x = torch.ones(64)
        kernel = helion.kernel(_floor_divided_by_a_literal, static_shapes=True)
        with torch.device("meta"), cpu_render_target():
            bound = cpu_bind(kernel, (x, x))
            code = bound.to_code(bound.config_spec.default_config())
        self.assertRegex(code, r"[ ,]10\.0[,\n]")

    @skipIfRefEager("checks the generated code")
    def test_an_int_literal_is_read_as_an_integer_scalar(self) -> None:
        # Eager reads an int as an integer scalar, an int64 or a uint64:
        # rounded once to float32 (to float64 beside a float64 tensor) and,
        # for a dividend, which the CUDA kernel reads in the tensor's dtype,
        # from there to a 16-bit dtype.  The int's double is another number
        # where it lies in the middle of two values:
        #   2**62 + 2**38 + 1  float32 2**62 + 2**39; from its double 2**62
        #   2**30 + 2**22 + 1  float32 2**30 + 2**22 and so bfloat16 2**30;
        #                      from its double 2**30 + 2**23
        #   2**64 - 2**39 - 1  float32 2**64 - 2**40; from its double 2**64
        for fn, dtype, read, from_double in (
            (_floor_divided_by_an_int, torch.float32, 2.0**62 + 2.0**39, 2.0**62),
            (_floor_divided_by_an_int, torch.bfloat16, 2.0**62 + 2.0**39, 2.0**62),
            (_floor_divided_by_an_int, torch.float64, 2.0**62 + 2.0**38, None),
            (_an_int_floor_divided, torch.float32, 2.0**62 + 2.0**39, 2.0**62),
            (_a_bf16_tie_floor_divided, torch.bfloat16, 2.0**30, 2.0**30 + 2.0**23),
            (_a_uint64_floor_divided, torch.float32, 2.0**64 - 2.0**40, None),
        ):
            code = _render(fn, dtype)
            constants = [read]
            if fn is _floor_divided_by_an_int:
                # The quotient by a host scalar is a product with the
                # reciprocal of the number as it is read.
                work = torch.float64 if dtype == torch.float64 else torch.float32
                constants.append((1 / torch.tensor(read, dtype=work)).item())
            with self.subTest(fn=fn.__name__, dtype=dtype):
                for constant in constants:
                    self.assertRegex(code, rf"[ ,]{re.escape(repr(constant))}[,\n]")
                if from_double is not None:
                    self.assertNotIn(repr(from_double), code)
        if _get_backend() == "triton":
            # Where the remainder flushes subnormals, a scalar dividend
            # below 2**64 is scaled by 2**64 beside a tiny divisor, as the
            # divisor is: 2**64 - 2**40 is one, its double's 2**64 is not.
            code = _render(_a_uint64_floor_divided, torch.float32)
            (up,) = re.findall(
                rf"(v_\d+) = tl\.full\(\[\], {re.escape(repr(2.0**64))},", code
            )
            self.assertEqual(len(re.findall(rf" \* {up}\n", code)), 2)

    @skipIfRefEager("checks the generated code")
    def test_a_truncating_quotient_divides_by_the_number_float32_holds(self) -> None:
        # Eager's CUDA kernel multiplies by 1.0f / float32(b); Inductor by the
        # reciprocal of the number as it stands, which is another float32
        # where float32 does not hold the number.  Beside a 16-bit tensor
        # the divisor is a float32 too.
        divisors = (
            (4611686293305294849, 2.0**62 + 2.0**39),
            (16777217, 16777216.0),
            (3.0000001, 3.0),
        )
        for dtype in (torch.float32, torch.bfloat16):
            code = _render(_truncated_by_numbers, dtype)
            for number, held in divisors:
                self.assertRegex(code, rf"[ ,]{re.escape(repr(1.0 / held))}[,\n]")
                self.assertNotIn(repr(1.0 / number), code)
            # A number float32 holds is handed on as it is.
            self.assertRegex(code, rf"[ ,]{re.escape(repr(1.0 / 7))}[,\n]")
        # A float64 quotient divides by the number as the double it is.
        code = _render(_truncated_by_numbers, torch.float64)
        for number, _ in divisors:
            self.assertRegex(code, rf"[ ,]{re.escape(repr(1.0 / number))}[,\n]")
        # An int dividend is read in the tensor's dtype, through float32:
        # 2**62 + 2**38 + 1 is 2**62 + 2**39 in float32, and 2**30 + 2**22 +
        # 1 is 2**30 in bfloat16.
        for dtype, dividends in (
            (torch.float32, (2.0**62 + 2.0**39, 2.0**30 + 2.0**22)),
            (torch.bfloat16, (2.0**62, 2.0**30)),
        ):
            code = _render(_ints_truncated, dtype)
            for dividend in dividends:
                self.assertRegex(code, rf"[ ,]{re.escape(repr(dividend))}[,\n]")

    @skipIfRefEager("checks the generated code")
    def test_a_16_bit_quotient_by_a_number_is_truncated_in_float32(self) -> None:
        # Eager's CUDA kernel truncates the float32 product of the dividend
        # and the number's reciprocal and returns that in the dtype: it
        # rounds once, after it has truncated.  Rounded to the dtype first,
        # a product of 2.9998 is 3 (and Triton's trunc takes no 16-bit
        # value, so that did not compile); left in float32, a 257 that the
        # next operation reads is not bfloat16's 256.
        backend = _get_backend()
        for dtype, names in (
            (torch.bfloat16, {"triton": "bfloat16", "cute": "BFloat16"}),
            (torch.float16, {"triton": "float16", "cute": "Float16"}),
        ):
            pattern = TRUNCATED_THEN_ROUNDED[backend].format(
                value=PRODUCT, dtype=names[backend]
            )
            for fn, quotients in (
                (_truncated_by_numbers, 5),
                (_truncated_by_a_number_then_added, 1),
            ):
                code = _render(fn, dtype)
                found = re.findall(pattern, code)
                self.assertEqual(len(found), quotients, code)
                for _, factor, truncated in found:
                    # The dividend is widened, and nothing but the rounding
                    # reads the truncated float32.
                    self.assertRegex(code, rf"\s{factor} = {WIDENED[backend]}")
                    self.assertEqual(len(re.findall(rf"\b{truncated}\b", code)), 2)
        # A float32 quotient needs neither step, and a tensor divisor keeps
        # its lowering: eager's kernel for two tensors rounds the quotient
        # to the dtype before it truncates it.
        code = _render(_truncated_by_a_number_then_added, torch.float32)
        self.assertNotRegex(code, WIDENED[backend])
        code = _render(_truncated, torch.bfloat16, traced_on_cuda=True)
        self.assertNotRegex(code, rf" = {WIDENED[backend]}")
        self.assertIn(DIV_RN[backend], code)

    @skipIfRefEager("checks the generated code")
    def test_a_16_bit_quotient_by_a_scalar_argument_is_divided_in_float32(
        self,
    ) -> None:
        # A scalar kernel argument is eager's host scalar as a Python number
        # is: read as a float32, with the float32 value rounded once it is
        # truncated.  Inductor reads the scalar in the tensor's dtype (0.1
        # is another number in bfloat16) and leaves the truncated float32
        # to the next operation.  The quotient stays the correctly rounded
        # one, where eager multiplies by the reciprocal.
        backend = _get_backend()
        for dtype, names in (
            (torch.bfloat16, {"triton": "bfloat16", "cute": "BFloat16"}),
            (torch.float16, {"triton": "float16", "cute": "Float16"}),
        ):
            pattern = TRUNCATED_THEN_ROUNDED[backend].format(
                value=QUOTIENT_BY_THE_SCALAR[backend], dtype=names[backend]
            )
            # In a tile loop, read by a sum, and for single elements, whose
            # quotient Inductor returns in float32 (two 0-dim operands).
            for fn in (
                _truncated_by_a_scalar,
                _truncated_by_a_scalar_then_added,
                _elements_truncated_by_a_scalar,
            ):
                code = _render(fn, dtype, traced_on_cuda=True)
                found = re.findall(pattern, code)
                self.assertEqual(len(found), 1, code)
                ((_, dividend, truncated),) = found
                self.assertRegex(code, rf"\s{dividend} = {WIDENED[backend]}")
                self.assertEqual(len(re.findall(rf"\b{truncated}\b", code)), 2)
        # A float32 or a float64 quotient by a scalar argument keeps the
        # text it had, and so does a 16-bit one traced on the CPU.
        for code in (
            _render(_truncated_by_a_scalar, torch.float32, traced_on_cuda=True),
            _render(_truncated_by_a_scalar, torch.float64, traced_on_cuda=True),
            _render(_truncated_by_a_scalar, torch.bfloat16),
        ):
            self.assertNotRegex(code, rf" = {WIDENED[backend]}")
        code = _render(_truncated_by_a_scalar, torch.float32, traced_on_cuda=True)
        self.assertIn(DIV_RN[backend], code)

    @pytest.mark.cuda
    @skipIfNotCUDA()
    def test_a_16_bit_quotient_by_a_number_truncates_as_eager_does(self) -> None:
        # Every value of the dtype, stored and read by a sum: 2**62 + 2**38
        # + 1 and 16777217 are numbers float32 does not hold, 3.0000001 is
        # float32's 3, the quotient by 7 is a whole number float32 holds
        # and the dtype does not (257 for 1800, a tie in bfloat16), and
        # eager's product with the reciprocal of 41 truncates 41 to 0 (41 *
        # RN(1 / 41) is below 1): by a Python number the kernel's value is
        # that product, on a CUDA device.
        numbers = (4611686293305294849, 16777217, 3.0000001, 7, 41)
        for dtype in (torch.bfloat16, torch.float16):
            x, y = _every_value(dtype)
            for fn, expected in (
                (
                    _truncated_by_numbers,
                    torch.stack(
                        [torch.div(x, n, rounding_mode="trunc") for n in numbers]
                    ),
                ),
                (
                    _truncated_by_a_number_then_added,
                    torch.div(x, 7, rounding_mode="trunc") + y,
                ),
            ):
                _, out = code_and_output(helion.kernel(fn, static_shapes=True), (x, y))
                wrong = int((~_same_bits(out, expected)).sum())
                self.assertEqual(wrong, 0, (fn.__name__, dtype))

    @pytest.mark.cuda
    @skipIfNotCUDA()
    @skipIfRefEager(
        "the compiled quotient is the rounded one; reference mode's is eager's product"
    )
    def test_a_16_bit_quotient_by_a_scalar_argument_is_the_rounded_quotient(
        self,
    ) -> None:
        # Every value of the dtype.  The kernel's value is the correctly
        # rounded float32 quotient by the scalar as a float32, truncated,
        # and rounded once to the dtype before a sum reads it.  For 0.1
        # (another number in the dtype) and 7.0 (257 for 1800) that is
        # eager's value; for 0.3 and 41.0 eager's product with the
        # reciprocal truncates some elements to another whole number (41 *
        # RN(1 / 41) is below 1).  One kernel a form, launched with each
        # scalar.
        for dtype in (torch.bfloat16, torch.float16):
            x, _ = _every_value(dtype)
            for fn in (
                _truncated_by_a_scalar,
                _truncated_by_a_scalar_then_added,
                _elements_truncated_by_a_scalar,
            ):
                kernel = helion.kernel(fn, static_shapes=True)
                for scalar, eagers in (
                    (0.1, True),
                    (7.0, True),
                    (0.3, False),
                    (41.0, False),
                ):
                    out = output_only(kernel, (x, scalar))
                    divisor = torch.tensor(scalar, dtype=torch.float32, device=DEVICE)
                    references = [torch.trunc(x.to(torch.float32) / divisor).to(dtype)]
                    if eagers:
                        references.append(torch.div(x, scalar, rounding_mode="trunc"))
                    for expected in references:
                        if fn is not _truncated_by_a_scalar:
                            expected = expected + x
                        wrong = int((~_same_bits(out, expected)).sum())
                        self.assertEqual(wrong, 0, (fn.__name__, dtype, scalar))

    @skipIfRefEager("checks the generated code")
    def test_a_16_bit_floor_division_rounds_where_eagers_kernel_does(self) -> None:
        # Eager's kernel computes a 16-bit dtype in float32 and rounds to it
        # the floored quotient and the whole number above that; the result
        # is the third value in the dtype.  Nothing else is: not the
        # remainder's steps, and not the scalar form's product.
        casts = 3 + (_get_backend() == "cute")
        for fn in (_floor_divided, _floor_divided_by_a_literal):
            code = _render(fn, torch.float16)
            self.assertEqual(code.count(TO_FP16[_get_backend()]), casts)

    @skipIfRefEager("runs the generated code")
    @_skip_unless_the_interpreter_runs_the_minimum
    def test_floor_division_is_eagers_on_the_cpu(self) -> None:
        """The generated code, run on the CPU, against what eager's CUDA
        kernel computes (``_eager_cuda``): the Triton backend's in Triton's
        interpreter, the CuTe backend's as its per-thread program.
        ``test_cute_division_cuda.py`` runs both on a GPU against eager."""
        dtypes = [torch.float32, torch.float64, torch.float16, torch.bfloat16]
        # A kernel's scalar argument is a float32.  The reciprocal of this
        # subnormal one is an infinity, and so is eager's quotient of every
        # dividend that is not below it; the others' are NaNs.  Triton's
        # libdevice, and the interpreter's, take a subnormal for zero.
        argument = torch.tensor(0.1, dtype=torch.float32).item()
        subnormal = torch.tensor(1e-40, dtype=torch.float32).item()
        for dtype in dtypes:
            x, y = floor_division_operands(dtype, large_quotients=False, count=256)
            got, by_subnormal = _floor_divisions_on_the_cpu(x, y, [argument, subnormal])
            forms = ((x, y), (x, 0.1), (x, argument), (0.7, y), (x, y))
            for quotient, (dividend, divisor) in zip(got, forms, strict=True):
                expected, known = _eager_cuda(dividend, divisor, dtype)
                with self.subTest(dtype=dtype, divisor=divisor):
                    self.assertTrue(bool(same_floats(quotient, expected)[known].all()))
                    self.assertGreater(int(known.sum()), known.numel() // 3)
            if dtype == torch.float64:
                # Not a subnormal there, nor is its reciprocal an infinity.
                continue
            dividend = x.to(torch.float32)
            expected = torch.where(
                dividend.isfinite() & (dividend.abs() >= subnormal),
                torch.copysign(torch.tensor(float("inf")), dividend),
                float("nan"),
            ).to(dtype)
            with self.subTest(dtype=dtype, divisor=subnormal):
                self.assertTrue(bool(same_floats(by_subnormal[2], expected).all()))

    @skipIfCute("the plain form is run once, as Triton code")
    @skipIfRefEager("runs the generated code")
    @_skip_unless_the_interpreter_runs_the_minimum
    def test_the_plain_eager_form_is_eagers_cpu_kernel(self) -> None:
        """``FloorDivision.EAGER``, the form of the Metal backend, printed
        by the Triton backend and run in Triton's interpreter.  For
        float32 and float64 it is eager's CPU kernel bit
        for bit, large quotients by a host scalar included, which CUDA's
        product with the reciprocal gets differently.  For fp16 it is that
        algorithm in float32 with one rounding, Metal's kernel by its
        source: the quotients past 2048 show CUDA's two."""
        argument = torch.tensor(0.1, dtype=torch.float32).item()
        for dtype in (torch.float32, torch.float64, torch.float16):
            x, y = floor_division_operands(dtype, large_quotients=True, count=256)
            with patch.object(
                TritonBackend, "float_floor_division", FloorDivision.EAGER
            ):
                (got,) = _floor_divisions_on_the_cpu(x, y, [argument])
            wide = torch.float32 if dtype == torch.float16 else dtype
            a, b = x.to(wide), y.to(wide)
            expected = (
                a // b,
                a // 0.1,
                a // argument,
                0.7 // b,
                a.clone().floor_divide_(b),
            )
            for form, (quotient, eager) in enumerate(zip(got, expected, strict=True)):
                with self.subTest(dtype=dtype, form=form):
                    self.assertTrue(bool(same_floats(quotient, eager.to(dtype)).all()))
            if dtype != torch.float64:
                # CUDA's kernel differs on these operands.
                (cuda,) = _floor_divisions_on_the_cpu(x, y, [argument])
                self.assertFalse(
                    bool(same_floats(cuda[1], expected[1].to(dtype)).all())
                )

    @skipIfRefEager("checks the generated code")
    def test_a_16_bit_quotient_is_rounded_where_eager_rounds_it(self) -> None:
        # Eager's tensor-by-tensor kernel divides in the dtype, so the
        # quotient is rounded to it before it is truncated.  With a host
        # scalar for a divisor it truncates an fp32 product: rounding that
        # quotient first gave 3 for 1999 / 666.5 in fp16, where eager has 2.
        self.assertIn(
            ROUNDED_TO_FP16[_get_backend()], _render(_truncated, torch.float16)
        )
        scalar = _render(_truncated_by_a_scalar, torch.float16)
        self.assertIn(DIV_RN[_get_backend()], scalar)
        self.assertNotIn(ROUNDED_TO_FP16[_get_backend()], scalar)
        # A float32 divisor promotes an in-place fp16 division to fp32.
        mixed = _render(_truncated_in_place, torch.float16, torch.float32)
        self.assertIn(DIV_RN[_get_backend()], mixed)
        self.assertNotIn(ROUNDED_TO_FP16[_get_backend()], mixed)

    @skipIfRefEager("checks the generated code")
    def test_a_float64_divisor_divides_in_float64(self) -> None:
        # ``x.div_(y)`` keeps the dtype of ``x``, but a float64 ``y`` promotes
        # the division: its operands must not be narrowed to fp32 for
        # ``tl.div_rn``, and float64 ``/`` is correctly rounded already.
        for fn in (_truncated_in_place, _floored_in_place):
            self.assertIn(DIV_RN[_get_backend()], _render(fn))
            code = _render(fn, divisor_dtype=torch.float64)
            self.assertNotIn(DIV_RN[_get_backend()], code)
            self.assertRegex(code, FLOAT64_QUOTIENT[_get_backend()])
        # Nor for the approximate division of ``fast_math``.
        self.assertIn(
            FAST_DIVISION[_get_backend()], _render(_divided_in_place, fast_math=True)
        )
        code = _render(_divided_in_place, divisor_dtype=torch.float64, fast_math=True)
        self.assertNotIn(FAST_DIVISION[_get_backend()], code)
        self.assertRegex(code, r" = \w+ / \w+\n")

    @skipIfRefEager("checks the generated code")
    def test_fast_math_keeps_the_rounded_quotient(self) -> None:
        # ``fast_math`` approximates a plain quotient only: one that is then
        # truncated or floored is still correctly rounded.
        for fn in (_truncated, _floored, _floor_divided):
            self.assertIn(DIV_RN[_get_backend()], _render(fn, fast_math=True))


if __name__ == "__main__":
    unittest.main()
