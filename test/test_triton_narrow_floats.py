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
"""

from __future__ import annotations

import ast
import math
import os
import re
from typing import TYPE_CHECKING

import pytest
import torch
from torch._inductor.virtualized import V

import helion
from helion._compiler.ast_extension import expr_from_string
from helion._compiler.inductor_lowering import GenerateASTFromInductor
from helion._compiler.triton.backend import TritonHandlerOpOverrides
from helion._compiler.triton.overrides import compared_fp8_number
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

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


def _skip_without_fp8e4nv(dtype: torch.dtype) -> None:
    """Triton has ``fp8e4nv``, its type for ``float8_e4m3fn``, from CUDA
    capability 8.9 on; ``fp8e5``, for ``float8_e5m2``, has no such bound."""
    if dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Triton's fp8e4nv needs CUDA capability 8.9")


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


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("dtype", "test"), _IN_FP32, ids=_case_id)
def test_the_test_of_every_narrow_float_value_equals_eager(
    dtype: torch.dtype, test: str
) -> None:
    _skip_without_fp8e4nv(dtype)
    x = _every_value(dtype, DEVICE)
    _skip_reference_mode_without(getattr(torch, test), x)
    flags = _TESTS[test](x, _flags(x))
    assert torch.equal(flags, _eager(getattr(torch, test), x))


@pytest.mark.cuda
@skipIfNotCUDA()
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
@skipIfNotCUDA()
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
@skipIfNotCUDA()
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
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _HALVES, ids=_case_id)
def test_nan_to_num_of_every_16_bit_value_equals_eager(dtype: torch.dtype) -> None:
    x = _every_value(dtype, DEVICE)
    expected = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    assert bool(_same(_nan_to_num(x, torch.empty_like(x)), expected).all())


@pytest.mark.cuda
@skipIfNotCUDA()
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
@skipIfNotCUDA()
def test_isnan_of_packed_fp4_bytes_equals_eager_on_the_device() -> None:
    x = _every_value(torch.float4_e2m1fn_x2, DEVICE)
    flags = _is_nan(x, _flags(x))
    assert torch.equal(flags, torch.isnan(x))
    assert not flags.any()


@_EAGER_HAS_NO_ORDERED_FP8_COMPARE
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_each_compare_of_every_pair_of_fp8_values_is_that_of_their_values(
    dtype: torch.dtype,
) -> None:
    """Against the compare of the fp32 values of the two bytes, which the
    conversion gives exactly.  Eager has ``==`` and ``!=`` for an fp8 dtype,
    with the same results, and no ordered compare."""
    _skip_without_fp8e4nv(dtype)
    x, y = _every_pair(dtype, DEVICE)
    a, b = x.to(torch.float32), y.to(torch.float32)
    expected = torch.stack([a == b, a != b, a < b, a <= b, a > b, a >= b])
    assert torch.equal(expected[0], x == y)
    assert torch.equal(expected[1], x != y)
    assert torch.equal(_compare_each(x, y, _flags(x, rows=6)), expected)


@_EAGER_HAS_NO_ORDERED_FP8_COMPARE
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_a_number_is_compared_with_every_fp8_value_as_eager_converts_it(
    dtype: torch.dtype,
) -> None:
    """Eager's ``==`` and ``!=`` compare with the value of the dtype that the
    number converts to: with 0.3125 for 0.3, and for 1e9 with 448.0 or an
    infinity, each true for one byte.  The ordered compares, which eager
    does not have, compare with the same value."""
    _skip_without_fp8e4nv(dtype)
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
@skipIfNotCUDA()
def test_isposinf_of_every_float8_e5m2_value_is_that_of_its_value() -> None:
    """Eager has no ``torch.isposinf`` for an fp8 dtype; the kernel compares
    with the infinity that the dtype holds."""
    x = _every_value(torch.float8_e5m2, DEVICE)
    expected = torch.isposinf(x.to(torch.float32))
    assert int(expected.sum()) == 1
    assert torch.equal(_is_pos_inf(x, _flags(x)), expected)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", _FP8, ids=_case_id)
def test_isfinite_of_every_fp8_value_equals_eager(dtype: torch.dtype) -> None:
    """``torch.isfinite`` is made of compares, which did not compile."""
    _skip_without_fp8e4nv(dtype)
    _skip_where_pytorch_has_no_isfinite(dtype)
    x = _every_value(dtype, DEVICE)
    _skip_reference_mode_without(torch.isfinite, x)
    assert torch.equal(_is_finite(x, _flags(x)), _eager(torch.isfinite, x))
