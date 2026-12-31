"""The value of a fill: ``hl.full``, ``torch.full`` and ``torch.full_like``
(``aten.full``), and the number beside a tensor in ``torch.where``
(``aten.scalar_tensor``).

One place for the two things that the lowerings of these ask about the
value: the expression that the generated code fills with, and what the mask
analysis takes the lanes of the filled tensor to hold."""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING

import torch

from .ast_extension import expr_from_string
from .compile_environment import CompileEnvironment

if TYPE_CHECKING:
    from collections.abc import Callable

    from .helper_function import CodegenInterface


def fill_value_ast(
    cg: CodegenInterface,
    traced: object,
    value: object,
    dtype: torch.dtype,
    written: Callable[[bool | float], str],
) -> ast.AST:
    """The expression of the value that fills a tensor of ``dtype``.

    ``traced`` is what the tracer holds for the value: a number written in
    the kernel, a symbolic scalar (an argument, or an expression of
    arguments and sizes) or a 0-d tensor.  ``value`` is that number, or the
    expression of a value that is no number.  ``written`` gives the text of
    a number for which the backend has no other
    (``Backend.filled_number_expr``)."""
    backend = CompileEnvironment.current().backend
    if dtype.is_floating_point:
        # One rounding of float scalars to an integer is the float rounding
        # for a float dtype, with no integer in between.
        text = cg.device_function.float_rounding_expr(traced, value)
        if text is not None:
            return backend.filled_scalar_expr(
                cg, expr_from_string(text), traced, dtype, rounded=True
            )
    if isinstance(value, (int, float, bool)):
        text = backend.filled_number_expr(value, dtype)
        return expr_from_string(written(value) if text is None else text)
    assert isinstance(value, ast.AST), value
    return backend.filled_scalar_expr(cg, value, traced, dtype)


def fill_masked_value(value: object, dtype: torch.dtype) -> float | bool | None:
    """What the mask analysis takes every lane of a ``dtype`` tensor filled
    with ``value`` to hold, the lanes past a tile's extent included; None is
    "not known", for which a reduction keeps its mask.

    Known is a number written in the kernel that the dtype holds exactly:
    the tensor then holds that number on every backend.  A number that the
    dtype rounds, wraps or truncates (2049 in float16, 17 in an fp8 dtype,
    -1 in uint8, 2.7 in int32) is not known: the tensor holds another one.
    Nor is a NaN, which the analysis cannot compare and which is no
    reduction's identity; nor -0.0, which the analysis would take for the
    +0.0 that a masked lane of a sum holds; nor a value that is no written
    number.  An infinity stays known, held or not: the analysis keeps the
    mask of a matrix product's operand that it knows not to be finite."""
    if not isinstance(value, (int, float, bool)):
        return None
    if isinstance(value, float):
        if math.isnan(value) or (value == 0 and math.copysign(1.0, value) < 0):
            return None
        if math.isinf(value):
            return value
    return value if _holds_exactly(dtype, value) else None


# The float dtypes whose values the CPU converts to and from float64.
_FLOATS = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    }
)


def compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype in which the device computes: fp32 for 8-bit and 16-bit floats."""
    return torch.float32 if dtype.itemsize < 4 else dtype


def number_on_device(number: float, dtype: torch.dtype) -> float | None:
    """What a tensor of ``dtype`` holds for a number that Python computed.

    None if the device may hold something else. ``torch.exp(w + 100)`` is
    2.7e43 at w = 0 in Python and inf in fp32. A subnormal number may be flushed
    to 0, and then ``torch.log(torch.exp(w - 100))`` is -inf."""
    if number == 0 or not math.isfinite(number) or not dtype.is_floating_point:
        return number
    if dtype not in _FLOATS:
        return None
    # On the CPU, whatever the default device is.
    held = torch.tensor(number, dtype=torch.float64, device="cpu").to(dtype).item()
    smallest = torch.finfo(compute_dtype(dtype)).tiny
    known = math.isfinite(held) and (held == 0 or abs(held) >= smallest)
    return held if known else None


def _holds_exactly(dtype: torch.dtype, value: bool | float) -> bool:
    """Whether a tensor of ``dtype`` holds the finite number ``value``."""
    if dtype == torch.bool:
        return value in (0, 1)
    if not dtype.is_floating_point and not dtype.is_complex:
        limits = torch.iinfo(dtype)
        return value == int(value) and limits.min <= value <= limits.max
    if dtype not in _FLOATS or abs(value) > torch.finfo(dtype).max:
        return False
    # On the CPU, whatever the default device is.
    number = torch.tensor(float(value), dtype=torch.float64, device="cpu")
    return number.to(dtype).to(torch.float64).item() == value
