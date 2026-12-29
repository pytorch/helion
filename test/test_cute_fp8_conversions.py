"""CPU tests: a ``float8_e4m3fn`` or ``float8_e5m2`` value that the CuTe
backend converts to another dtype goes through its fp32 value.

The DSL's ``cutlass.<Type>(value)`` is no conversion of such a value but in
one case, a value that it holds as its dtype converted to a wider float.  A
thread that loads a ``float8_e4m3fn`` element itself holds the element's
byte, of which the DSL's conversion took the number (0.001953125, the byte
0x01, became 1); and neither the DSL nor NVVM converts a value of either
dtype to a bool, to an integer or to the other dtype.  ``cute_cast_text``,
which every lowering that knows what it converts asks, takes the value's
fp32 first: the decode of a byte where the lowering's value can be one (the
pointwise lowering: ``.to``, a store's conversion, ``hl.full``'s element, a
tile atomic's operand, the re-read of ``hl.split``), the DSL's own
conversion of a value that it holds as the dtype (a register program, a
computed fragment, an atomic over an ``hl.arange`` index).

The values are compared on a GPU in
``test/test_cute_fp8_conversions_cuda.py``.
"""

from __future__ import annotations

import ast
import functools
import re

import pytest
import torch

from helion._compiler.cute.dtypes import cute_cast_text
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.fp8_conversion_kernels import FP8_DTYPES
from helion._testing.fp8_conversion_kernels import FP8_NUMBERS
from helion._testing.fp8_conversion_kernels import TARGETS
from helion._testing.fp8_conversion_kernels import converted_to_fp8
from helion._testing.fp8_conversion_kernels import every_byte
from helion._testing.fp8_conversion_kernels import float32_numbers_converted
from helion._testing.fp8_conversion_kernels import fp8_converted
from helion._testing.fp8_conversion_kernels import fp8_converted_twice
from helion._testing.fp8_conversion_kernels import fp8_stored
from helion._testing.fp8_conversion_kernels import infinities_converted
from helion._testing.fp8_conversion_kernels import kept_doubles_converted
from helion._testing.fp8_conversion_kernels import numbers_converted
from helion._testing.fp8_conversion_kernels import numbers_past_the_largest
from helion._testing.fp8_conversion_kernels import outputs
from helion._testing.unsigned_value_kernels import arange_maxima_into
from helion._testing.unsigned_value_kernels import converted_and_filled_rows
from helion._testing.unsigned_value_kernels import converted_and_stored
from helion._testing.unsigned_value_kernels import converted_rows
from helion._testing.unsigned_value_kernels import converted_split_halves
from helion._testing.unsigned_value_kernels import filled_with_an_element
from helion._testing.unsigned_value_kernels import masked_adds_into
from helion._testing.unsigned_value_kernels import tile_maxima_into

pytestmark = pytest.mark.cpu_only

_DECODE = "_cute_fp8e4m3fn_to_float32"
_E4M3FN = torch.float8_e4m3fn
_E5M2 = torch.float8_e5m2
# How generated code spells each target of ``TARGETS``; "fp8" is the other
# fp8 dtype.
_TYPES = {
    "bool": "Boolean",
    "int8": "Int8",
    "int16": "Int16",
    "int32": "Int32",
    "int64": "Int64",
    "uint8": "Uint8",
    "uint32": "Uint32",
    "uint64": "Uint64",
    "float16": "Float16",
    "bfloat16": "BFloat16",
    "float32": "Float32",
    "float64": "Float64",
}
_WIDER_FLOATS = ("Float16", "BFloat16", "Float32", "Float64")


def _device_function(code: str) -> str:
    return "def _helion_" + code.split("def _helion_", 1)[1].split("\ndef ", 1)[0]


@functools.cache
def _conversions(kernel_name: str, source: torch.dtype) -> list[str]:
    """What the pointwise kernel assigns to ``v_0`` .. ``v_12``, the
    thirteen converted values in the order of ``TARGETS``."""
    kernel = {"to": fp8_converted, "store": fp8_stored}[kernel_name]
    with cpu_render_target():
        bound = cpu_bind(kernel, (every_byte(source), *outputs(source, 256)))
        code = _device_function(bound.to_code(bound.config_spec.default_config()))
    values = re.findall(r"^ +v_\d+ = (.*)$", code, re.MULTILINE)
    assert len(values) == len(TARGETS), code
    return values


def _site(kernel: object, args: tuple[torch.Tensor, ...]) -> str:
    with cpu_render_target():
        bound = cpu_bind(kernel, args)  # pyrefly: ignore[bad-argument-type]
        return _device_function(bound.to_code(bound.config_spec.default_config()))


def _spelled(text: str) -> str:
    """The expression ``text`` as generated code has it."""
    return ast.unparse(ast.parse(text, mode="eval"))


def _in_32_bits(name: str) -> str:
    """The low byte of the int64 value of a variable that float32 holds."""
    fp32 = f"cutlass.Float32({name})"
    return (
        f"cutlass.Uint8(cutlass.Int32({fp32})) if cute.math.abs({fp32}) < 2147483648.0 "
        f"else cutlass.Uint8(255) if {fp32} >= 9.223372036854776e+18 else cutlass.Uint8(0)"
    )


def test_an_fp8_value_converts_through_its_fp32_value() -> None:
    """``cute_cast_text``, told that its value is of an fp8 dtype."""
    f32 = "cutlass.Float32"
    e4 = e5 = "v"
    for source, byte, type_name, text in (
        # A value that can be a loaded byte: the decode, for every target.
        (_E4M3FN, True, f32, f"{_DECODE}(v)"),
        (_E4M3FN, True, "cutlass.Float16", f"cutlass.Float16({_DECODE}(v))"),
        (_E4M3FN, True, "cutlass.Int32", f"cutlass.Int32({_DECODE}(v))"),
        (_E4M3FN, True, "cutlass.Boolean", f"cutlass.Boolean({_DECODE}(v))"),
        (_E4M3FN, True, "cutlass.Float8E5M2", f"cutlass.Float8E5M2({_DECODE}(v))"),
        # To uint8 through Int64, as eager; to uint64 directly, as a float.
        (_E4M3FN, True, "cutlass.Uint8", f"cutlass.Uint8(cutlass.Int64({_DECODE}(v)))"),
        (_E4M3FN, True, "cutlass.Uint64", f"cutlass.Uint64({_DECODE}(v))"),
        # A value that the DSL holds as the dtype: its own conversion to a
        # wider float, and through fp32 to anything else.
        (_E4M3FN, False, f32, f"{f32}({e4})"),
        (_E4M3FN, False, "cutlass.BFloat16", f"cutlass.BFloat16({e4})"),
        (_E4M3FN, False, "cutlass.Int32", f"cutlass.Int32({f32}({e4}))"),
        (_E4M3FN, False, "cutlass.Uint8", f"cutlass.Uint8(cutlass.Int64({f32}({e4})))"),
        # Every float8_e5m2 value is one, with ``byte`` or without.
        (_E5M2, True, f32, f"{f32}({e5})"),
        (_E5M2, True, "cutlass.Float64", f"cutlass.Float64({e5})"),
        (_E5M2, True, "cutlass.Int8", f"cutlass.Int8({f32}({e5}))"),
        (_E5M2, False, "cutlass.Boolean", f"cutlass.Boolean({f32}({e5}))"),
        (_E5M2, False, "cutlass.Uint8", f"cutlass.Uint8(cutlass.Int64({f32}({e5})))"),
        (_E5M2, False, "cutlass.Float8E4M3FN", f"cutlass.Float8E4M3FN({f32}({e5}))"),
        # Not converted here: a value to its own type, and to the one-byte
        # scale dtype, which nothing computes with.
        (_E4M3FN, True, "cutlass.Float8E4M3FN", "cutlass.Float8E4M3FN(v)"),
        (_E5M2, False, "cutlass.Float8E5M2", "cutlass.Float8E5M2(v)"),
        (_E4M3FN, True, "cutlass.Float8E8M0FNU", "cutlass.Float8E8M0FNU(v)"),
    ):
        assert cute_cast_text("v", type_name, source, byte=byte) == text


def test_a_float_converts_to_uint8_as_through_int64() -> None:
    """Eager converts a float to uint8 through int64 and keeps the low
    byte: -1.0 is 255 and 65536.0 is 0.  The DSL's ``cutlass.Uint8(value)``
    is 0 for a value of -1 or less and 255 for one of 65536 or more.

    A variable that float32 holds takes no 64-bit conversion.  That reads it in
    the arms of a condition, where no thread may be alone in a warp's sum."""
    for source in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        for value in ("v", "register_input[3]", "total(v)", "v + w", "x[i]", "{v}"):
            text = f"cutlass.Uint8(cutlass.Int64({value}))"
            if source is not torch.float64 and value in ("v", "register_input[3]"):
                text = _in_32_bits(value)
            assert _spelled(cute_cast_text(value, "cutlass.Uint8", source)) == text
        # No other target takes the route.
        assert cute_cast_text("v", "cutlass.Int8", source) == "cutlass.Int8(v)"
        assert cute_cast_text("v", "cutlass.Uint32", source) == "cutlass.Uint32(v)"
    # A value whose dtype the caller does not know, and the one-byte scale
    # dtype, keep the direct text.
    assert cute_cast_text("v", "cutlass.Uint8") == "cutlass.Uint8(v)"
    direct = cute_cast_text("v", "cutlass.Uint8", torch.float8_e8m0fnu)
    assert direct == "cutlass.Uint8(v)"

    like = torch.empty(1, dtype=torch.uint8)
    for dtype, converted in (
        (torch.float32, _in_32_bits("{}")),
        (torch.float64, "cutlass.Uint8(cutlass.Int64({}))"),
    ):
        code = _site(converted_and_stored, (torch.empty(64, dtype=dtype), like))
        for load in ("load", "load_1"):
            assert f" = {converted.replace('{}', load)}\n" in code, code
        rows = torch.empty(4, 4, 4, dtype=dtype)
        program = _site(converted_rows, (rows, like))
        for register in range(4):
            element = f"register_input[{register}]"
            assert converted.replace("{}", element) in program, program


@pytest.mark.parametrize("kernel_name", ["to", "store"])
def test_a_loaded_float8_e4m3fn_element_is_decoded_for_every_dtype(
    kernel_name: str,
) -> None:
    """``.to`` and the conversion of a store: each of the thirteen values is
    made of the decode of the loaded byte, which was the fp32 conversion's
    alone."""
    for target, value in zip(TARGETS, _conversions(kernel_name, _E4M3FN), strict=True):
        decoded = f"{_DECODE}(value)"
        if target == "float32":
            assert value == decoded
        elif target == "uint8":
            assert value == f"cutlass.Uint8(cutlass.Int64({decoded}))"
        elif target == "fp8":
            assert value == f"cutlass.Float8E5M2({decoded})"
        else:
            assert value == f"cutlass.{_TYPES[target]}({decoded})"


@pytest.mark.parametrize("kernel_name", ["to", "store"])
def test_a_float8_e5m2_element_converts_through_float32_but_to_a_float(
    kernel_name: str,
) -> None:
    """A wider float is the DSL's own conversion of the value; a bool, an
    integer and ``float8_e4m3fn`` take the value's fp32, where NVVM has no
    conversion."""
    for target, value in zip(TARGETS, _conversions(kernel_name, _E5M2), strict=True):
        widened = "cutlass.Float32(value)"
        if target == "fp8":
            assert value == f"cutlass.Float8E4M3FN({widened})"
        elif _TYPES[target] in _WIDER_FLOATS:
            assert value == f"cutlass.{_TYPES[target]}(value)"
        elif target == "uint8":
            assert value == f"cutlass.Uint8(cutlass.Int64({widened}))"
        else:
            assert value == f"cutlass.{_TYPES[target]}({widened})"


def test_the_pointwise_lowerings_with_a_conversion_of_their_own_decode_the_byte() -> (
    None
):
    """``hl.full``'s element, the operand of a tile's atomic, the operand
    that a relaxed atomic add keeps of a select, and the re-read of
    ``hl.split`` each convert a loaded ``float8_e4m3fn`` byte themselves:
    to fp32 as to an integer, through the decode."""
    vector = torch.empty(64, dtype=_E4M3FN)
    rows = torch.empty(8, 16, dtype=_E4M3FN)
    for like, converted in (
        (torch.empty(1), f"{_DECODE}(load)"),
        (torch.empty(1, dtype=torch.int32), f"cutlass.Int32({_DECODE}(load))"),
    ):
        fill = _site(filled_with_an_element, (torch.empty(4, dtype=_E4M3FN), like))
        assert f" = {converted}\n" in fill, fill
        atomic = _site(tile_maxima_into, (torch.empty(64, dtype=like.dtype), vector))
        assert f"val={converted}, " in atomic, atomic
        split = _site(converted_split_halves, (rows, like))
        (half,) = re.findall(r"^ +split_lo = (.*)$", split, re.MULTILINE)
        # The re-read stands where the load's name stood.
        reread = converted[: converted.index("load)")] + "cute.arch.load("
        assert half.startswith(reread), split
    # The kept operand of ``atomic_add(out, i, torch.where(mask, v, 0))``.
    kept = _site(
        masked_adds_into,
        (
            torch.empty(8, 16, dtype=torch.int32),
            rows,
            torch.empty(8, 16, dtype=torch.bool),
        ),
    )
    assert f"val=cutlass.Int32({_DECODE}(v)), " in kept, kept


def test_a_value_held_as_its_dtype_is_converted_by_the_dsl() -> None:
    """A register program, a computed fragment and an atomic over an
    ``hl.arange`` index read a ``float8_e4m3fn`` element through the DSL,
    as a value of the dtype: its conversion to fp32 is the DSL's, the text
    it had, and an integer takes that fp32.  No such lowering calls the
    decode, which is the byte's."""
    rows = torch.empty(4, 4, 4, dtype=_E4M3FN)
    fills = torch.empty(4, dtype=_E4M3FN)
    fp32 = r"cutlass\.Float32\({value}\)"
    for like, pattern in (
        (torch.empty(1), fp32),
        (torch.empty(1, dtype=torch.int32), rf"cutlass\.Int32\({fp32}\)"),
    ):
        program = _site(converted_rows, (rows, like))
        found = re.findall(pattern.format(value=r"register_input\[\d\]"), program)
        assert len(found) == 4, program
        fragment = _site(converted_and_filled_rows, (rows, fills, like))
        assert re.search(pattern.format(value=r"v_\d+"), fragment), fragment
        atomic = _site(
            arange_maxima_into,
            (torch.empty(32, dtype=like.dtype), torch.empty(16, dtype=_E4M3FN)),
        )
        operand = pattern.format(value=r"x\[_tensor_index_i\]")
        assert re.search(rf"val={operand}, ", atomic), atomic
        for code in (program, fragment, atomic):
            assert _DECODE not in code, code


@pytest.mark.parametrize("through", FP8_DTYPES, ids=str)
def test_a_value_converted_to_an_fp8_dtype_converts_again(
    through: torch.dtype,
) -> None:
    """``x.to(fp8).to(dtype)``: the pointwise lowering holds the fp8 value
    that it computed as the dtype, and converts it by the text of a loaded
    one.  The decode takes a value of the dtype as well as a byte (the
    values: the CUDA module)."""
    for target, value in (
        (torch.float32, "{fp32}"),
        (torch.int32, "cutlass.Int32({fp32})"),
        (torch.uint8, "cutlass.Uint8(cutlass.Int64({fp32}))"),
    ):
        code = _site(
            fp8_converted_twice,
            (
                torch.empty(64),
                torch.empty(1, dtype=through),
                torch.empty(64, dtype=target),
            ),
        )
        (name,) = re.findall(
            rf"^ +(\w+) = cutlass\.{'Float8E4M3FN' if through is _E4M3FN else 'Float8E5M2'}\(",
            code,
            re.MULTILINE,
        )
        if through is _E4M3FN:
            fp32 = f"{_DECODE}({name})"
        else:
            fp32 = f"cutlass.Float32({name})"
        assert f" = {value.format(fp32=fp32)}\n" in code, code


def _rounded_to_odd(value: str) -> str:
    """The fp32 value of the float64 ``value`` rounded to odd, as generated
    code spells it: the nearest fp32 value is read back from its bits, which
    emits it (the DSL holds a float64 literal unrounded until then)."""
    bits = f"cutlass.Float32({value}).bitcast(cutlass.Int32)"
    back = f"cutlass.Float64({bits}.bitcast(cutlass.Float32))"
    return (
        f"({bits} - cutlass.Int32(abs({back}) > abs({value}))"
        f" | cutlass.Int32({back} != {value})).bitcast(cutlass.Float32)"
    )


def test_a_float64_value_is_rounded_to_odd_before_an_fp8_type() -> None:
    """Eager rounds a float64 value to an fp8 dtype once.  The DSL rounds it
    to fp32 and that to the fp8 type, which beside a tie of two fp8 values
    is the other neighbour: -431.99999999999994 was -448.0 as a
    ``float8_e4m3fn`` and is -416.0.  ``cute_cast_text`` rounds the value to
    odd in fp32 first, as eager does: the fp32 value toward zero, with its
    last bit set when the value is not that."""
    bits = "cutlass.Float32(v).bitcast(cutlass.Int32)"
    back = f"cutlass.Float64({bits}.bitcast(cutlass.Float32))"
    odd = (
        f"(({bits} - cutlass.Int32(abs({back}) > abs(v)))"
        f" | cutlass.Int32({back} != v)).bitcast(cutlass.Float32)"
    )
    text = cute_cast_text("v", "cutlass.Float8E4M3FN", torch.float64)
    assert text == f"cutlass.Float8E4M3FN({odd})"
    # A narrower source is one rounding as it is, and so is a float64 value
    # into another type.
    for source in (torch.float32, torch.float16, torch.bfloat16, None):
        direct = cute_cast_text("v", "cutlass.Float8E4M3FN", source)
        assert direct == "cutlass.Float8E4M3FN(v)"
    for type_name in ("cutlass.Float16", "cutlass.Float32", "cutlass.Float8E8M0FNU"):
        assert cute_cast_text("v", type_name, torch.float64) == f"{type_name}(v)"


def test_an_integer_becomes_an_fp8_value_through_fp32() -> None:
    """MLIR folds the conversion of an integer to a float into a conversion
    to an 8-bit float that follows it, which NVVM does not compile for a
    bool or an Int32 and reads as the bits of an 8-bit integer.  0.0 added
    in fp32 stops the fold: the pointwise lowering's text, and a register
    program's since it asks ``cute_cast_text``."""
    as_float32 = "(cutlass.Float32(v) + cutlass.Float32(0.0))"
    for source in (torch.bool, torch.int8, torch.uint8, torch.int32, torch.uint64):
        text = cute_cast_text("v", "cutlass.Float8E4M3FN", source)
        assert text == f"cutlass.Float8E4M3FN({as_float32})"
    rows = torch.empty(4, 4, 4, dtype=torch.int32)
    for dtype in FP8_DTYPES:
        name = "Float8E4M3FN" if dtype is _E4M3FN else "Float8E5M2"
        program = _site(converted_rows, (rows, torch.empty(1, dtype=dtype)))
        found = re.findall(
            rf"cutlass\.{name}\(cutlass\.Float32\(register_input\[\d\]\)"
            r" \+ cutlass\.Float32\(0\.0\)\)",
            program,
        )
        assert len(found) == 4, program


def test_a_float64_value_of_61440_or_more_is_an_infinity_of_float8_e5m2() -> None:
    """Eager rounds a value of 61440 or more to the infinity of
    ``float8_e5m2``: 61440 is halfway between 57344, the dtype's largest
    finite value, and the 65536 of the next exponent.  The instruction that
    converts the rounded fp32 value saturates at 57344
    (``cvt.rn.satfinite.e5m2x2.f32``), for an infinity too, where the DSL's
    own conversion of a float64 number that the kernel writes is the
    infinity: the conversion from float64 selects the infinity, a constant
    of the dtype.  A NaN compares with nothing and takes the conversion.

    An integer that a register program converts has the select too, on the
    integer: that conversion did not compile, so its text is new as well.
    No other conversion has it: a float16, bfloat16 or float32 value's, and
    an integer's in the pointwise lowering, is the DSL's, which the packed
    stores of fp8 rows recognize by its text (KNOWN_GAPS.md,
    ``cute-conversions-of-fp8-tensors``)."""
    plus, minus = (f"cutlass.Float8E5M2(float('{sign}inf'))" for sign in ("", "-"))
    name = "cutlass.Float8E5M2"
    rounded = cute_cast_text("v", "cutlass.Float8E4M3FN", torch.float64)
    once = rounded.replace("Float8E4M3FN", "Float8E5M2", 1)
    assert cute_cast_text("v", name, torch.float64) == (
        f"({plus} if v >= 61440 else ({minus} if v <= -61440 else {once}))"
    )
    for source in (torch.float16, torch.bfloat16, torch.float32, None, _E4M3FN):
        assert "inf" not in cute_cast_text("v", name, source)
    assert "inf" not in rounded
    # An integer dtype that holds 61440: a signed one on both sides.
    through = f"{name}((cutlass.Float32(v) + cutlass.Float32(0.0)))"
    for source in (torch.int32, torch.int64):
        assert cute_cast_text("v", name, source) == (
            f"({plus} if v >= 61440 else ({minus} if v <= -61440 else {through}))"
        )
    for source in (torch.uint32, torch.uint64):
        assert cute_cast_text("v", name, source) == (
            f"({plus} if v >= 61440 else {through})"
        )
    for source in (torch.bool, torch.int8, torch.int16, torch.uint8):
        assert cute_cast_text("v", name, source) == through

    out = torch.empty(64, dtype=_E5M2)
    code = _site(converted_to_fp8, (torch.empty(64, dtype=torch.float64), out, out))
    assert code.count(f" = {plus} if load") == 2, code
    assert code.count(f" else {minus} if load") == 2, code
    like = torch.empty(1, dtype=_E5M2)
    rows = torch.empty(4, 4, 4, dtype=torch.int32)
    program = _site(converted_rows, (rows, like))
    assert (
        len(re.findall(rf"{re.escape(plus)} if register_input\[\d\] >= 61440", program))
        == 4
    )
    # The pointwise lowering keeps its conversions.
    for dtype in (torch.float32, torch.int32):
        code = _site(converted_to_fp8, (torch.empty(64, dtype=dtype), out, out))
        assert "inf" not in code, code


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_every_lowering_rounds_a_float64_source_once(dtype: torch.dtype) -> None:
    """``.to`` and a store's conversion, a value converted on, ``hl.full``'s
    element, the re-read of ``hl.split``, a register program and a computed
    fragment: each converts a float64 value to the fp8 type from its fp32
    value rounded to odd, and a float32 value as it did."""
    name = "Float8E4M3FN" if dtype is _E4M3FN else "Float8E5M2"
    like = torch.empty(1, dtype=dtype)
    vector = torch.empty(64, dtype=dtype)

    def rounded(code: str) -> list[str]:
        """The operands of the float64 values that ``code`` rounds to odd."""
        found = re.findall(
            rf"cutlass\.{name}\(\(cutlass\.Float32\(([^()]+(?:\[[^\]]*\])?)\)"
            r"\.bitcast\(cutlass\.Int32\) - ",
            code,
        )
        for value in found:
            assert f"cutlass.{name}({_rounded_to_odd(value)})" in code, code
        return found

    x = torch.empty(64, dtype=torch.float64)
    assert len(rounded(_site(converted_to_fp8, (x, vector, vector)))) == 2
    assert not rounded(_site(converted_to_fp8, (torch.empty(64), vector, vector)))
    for target in (torch.float32, torch.int32):
        out = torch.empty(64, dtype=target)
        assert len(rounded(_site(fp8_converted_twice, (x, like, out)))) == 1
    fills = torch.empty(4, dtype=torch.float64)
    assert len(rounded(_site(filled_with_an_element, (fills, like)))) == 1
    halves = torch.empty(8, 16, dtype=torch.float64)
    assert rounded(_site(converted_split_halves, (halves, like)))
    rows = torch.empty(4, 4, 4, dtype=torch.float64)
    assert len(rounded(_site(converted_rows, (rows, like)))) == 4
    assert rounded(_site(converted_and_filled_rows, (rows, fills, like)))


@pytest.mark.parametrize("through", FP8_DTYPES, ids=str)
def test_a_number_written_for_an_fp8_dtype_is_written_as_the_dtype_holds_it(
    through: torch.dtype,
) -> None:
    """The DSL holds a number that the kernel writes as a Python double
    until it emits IR, and a conversion of it passes that double on: 1.9
    written as a ``float8_e5m2`` value is 2.0, and converted to an int32 it
    was the double's 1.  A literal that a tensor of the dtype is filled with
    is rounded when the kernel is compiled, as eager rounds it
    (``fill_literal_in_dtype``), so its conversions keep the text of a value
    of the kernel.  The values: the CUDA module."""
    name = "Float8E4M3FN" if through is _E4M3FN else "Float8E5M2"
    outs = [
        torch.empty(8, 3, dtype=dtype)
        for dtype in (torch.float32, torch.float64, torch.int32, torch.uint8)
    ]
    code = _site(numbers_converted, (torch.empty(1, dtype=through), *outs))
    fills = re.findall(rf"^ +(\w+) = cutlass\.{name}\(([-\d.]+)\)$", code, re.MULTILINE)
    held = torch.tensor(FP8_NUMBERS, dtype=torch.float64).to(through)
    assert [float(number) for _name, number in fills] == held.double().tolist(), code
    assert held.double().tolist() != list(FP8_NUMBERS)
    for fill, _number in fills:
        if through is _E4M3FN:
            fp32 = f"{_DECODE}({fill})"
            fp64 = f"cutlass.Float64({fp32})"
        else:
            fp32 = f"cutlass.Float32({fill})"
            fp64 = f"cutlass.Float64({fill})"
        for converted in (
            fp32,
            fp64,
            f"cutlass.Int32({fp32})",
            f"cutlass.Uint8(cutlass.Int64({fp32}))",
        ):
            assert f" = {converted}\n" in code, (converted, code)
    assert ".ir_value()" not in code, code


def _emitted_number_as(dtype: torch.dtype, number: str) -> str:
    """How generated code converts ``number``, a float32 number of the
    kernel, to the fp8 ``dtype``: the number emitted in float32, which
    rounds it as a float32 tensor holds it, and that value converted by the
    instruction; to ``float8_e5m2`` with the select of the infinity that
    eager has from 61440 on, where the instruction has the largest finite
    value."""
    emitted = f"cutlass.Float32({number}).ir_value()"
    if dtype is _E4M3FN:
        return f"cutlass.Float8E4M3FN({emitted})"
    value = f"cutlass.Float32({emitted})"
    plus, minus = (f"cutlass.Float8E5M2(float('{sign}inf'))" for sign in ("", "-"))
    return (
        f"{plus} if {value} >= 61440 else {minus} if {value} <= -61440"
        f" else cutlass.Float8E5M2({value})"
    )


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_number_that_the_kernel_converts_to_an_fp8_dtype_is_emitted(
    dtype: torch.dtype,
) -> None:
    """A float32 number that the kernel converts to an fp8 dtype is a
    constant to the DSL, which converts it itself and keeps the result as
    the double: to a NaN past the largest value of ``float8_e4m3fn``
    (448.0), a dtype with no infinity, where eager, and the instruction
    that converts a loaded value, have 448.0.  The pointwise lowering emits
    the number in float32 and converts that value (``_emitted_number_as``).
    A value that the kernel loads keeps the direct text."""
    name = "Float8E4M3FN" if dtype is _E4M3FN else "Float8E5M2"
    code = _site(float32_numbers_converted, (torch.empty(8, 4, dtype=dtype),))
    fills = re.findall(r"^ +(\w+) = cutlass\.Float32\([-\d.e+]+\)$", code, re.MULTILINE)
    assert len(fills) == 4, code
    for fill in fills:
        assert f" = {_emitted_number_as(dtype, fill)}\n" in code, (fill, code)
    vector = torch.empty(64, dtype=dtype)
    loaded = _site(converted_to_fp8, (torch.empty(64), vector, vector))
    assert loaded.count(f" = cutlass.{name}(load") == 2, loaded
    assert ".ir_value()" not in loaded, loaded


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_a_kept_double_is_rounded_to_float32_before_an_fp8_dtype(
    dtype: torch.dtype,
) -> None:
    """The numbers of an expression with a reciprocal root keep the DSL's
    doubles up to a conversion.  1.12500001 is 1.125 as a float32, a tie of
    two ``float8_e5m2`` values that eager rounds to 1.0; converted from the
    double it was 1.25.  The conversion emits the number in float32 first,
    for both dtypes (the values: the CUDA module)."""
    code = _site(kept_doubles_converted, (torch.empty(8, 3, dtype=dtype),))
    products = re.findall(r"^ +(\w+) = \w+ \* \w+$", code, re.MULTILINE)
    assert len(products) == 3, code
    for product in products:
        assert f" = {_emitted_number_as(dtype, product)}\n" in code, (product, code)


def test_a_number_past_the_largest_value_is_what_the_dtype_holds() -> None:
    """The other ways a number of the kernel becomes an fp8 value, with
    100000, which is past both dtypes.  A literal that the dtype is filled
    with, or that is stored, is written as the dtype holds it: 448.0 with
    its sign for ``float8_e4m3fn``, and for ``float8_e5m2`` the infinity,
    as a Python number, whose constant the DSL makes.  An integer number,
    and the result of an expression that keeps the DSL's doubles (a
    reciprocal root), is emitted as a float32 number is."""
    for dtype, filled, stored in (
        (_E4M3FN, "448.0", "-448.0"),
        (_E5M2, "float('inf')", "float('-inf')"),
    ):
        name = "Float8E4M3FN" if dtype is _E4M3FN else "Float8E5M2"
        out = torch.empty(8, 4, dtype=dtype)
        code = _site(numbers_past_the_largest, (out, torch.empty(8)))
        assert f" = cutlass.{name}({filled})\n" in code, code
        assert f"cutlass.{name}({stored})" in code, code
        assert "100000.0)" not in code, code
        (integer,) = re.findall(
            r"^ +(\w+) = cutlass\.Int32\(100000\)$", code, re.MULTILINE
        )
        (root,) = re.findall(r"^ +(\w+) = \w+ \*\* \w+$", code, re.MULTILINE)
        for number in (integer, root):
            assert f" = {_emitted_number_as(dtype, number)}\n" in code, (number, code)


@pytest.mark.parametrize("dtype", FP8_DTYPES, ids=str)
def test_an_infinity_that_the_kernel_writes_is_emitted_too(
    dtype: torch.dtype,
) -> None:
    """The backend writes an infinity of the kernel as ``float('inf')``,
    which the DSL holds as a Python number like any other: its
    ``float8_e4m3fn`` constant is a NaN, where eager has 448.0 with the
    infinity's sign.  The conversion counts it among the numbers and emits
    it (the values: the CUDA module)."""
    code = _site(infinities_converted, (torch.empty(8, 2, dtype=dtype),))
    (fill,) = re.findall(
        r"^ +(\w+) = cutlass\.Float32\(float\('inf'\)\)$", code, re.MULTILINE
    )
    (negated,) = re.findall(rf"^ +(\w+) = -{fill}$", code, re.MULTILINE)
    for number in (fill, negated):
        assert f" = {_emitted_number_as(dtype, number)}\n" in code, (number, code)
