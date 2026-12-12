"""Run a generated CuTe kernel's per-thread program on the CPU.

For checking the values a pointwise float kernel computes without a GPU: the
generated module runs as Python, once for every thread of every block, with
numpy scalars standing in for the DSL's.  Each operation rounds as its
dtype does (``numpy.float32`` arithmetic is IEEE single precision), a number
literal takes the type of the value it meets, and ``%`` is C's ``fmod``, as
the DSL's is, for every float the kernel loads, converts or computes
(``_dsl_scalar``).  Only what such a kernel uses is modelled; any other name
fails.
"""

from __future__ import annotations

import ast
import itertools
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable


def _operation(function: Callable[..., object]) -> Callable[..., object]:
    """``function`` of numpy floats, on this module's scalars and returning
    one."""

    def method(*operands: object) -> object:
        return _scalar(function(*map(_numpy_float, operands)))

    return method


def _reflected(function: Callable[..., object]) -> Callable[..., object]:
    return _operation(lambda right, left: function(left, right))


def _dsl_scalar(base: type) -> type:
    """``base``, a numpy float type, as the DSL's scalar of that width:
    ``%`` is C's ``fmod`` where Python's and numpy's is the floored
    remainder, and the result of an operation is such a scalar again, so
    that its ``%`` is ``fmod`` too."""

    class Scalar(base):
        __add__ = _operation(operator.add)
        __radd__ = _reflected(operator.add)
        __sub__ = _operation(operator.sub)
        __rsub__ = _reflected(operator.sub)
        __mul__ = _operation(operator.mul)
        __rmul__ = _reflected(operator.mul)
        __truediv__ = _operation(operator.truediv)
        __rtruediv__ = _reflected(operator.truediv)
        __mod__ = _operation(np.fmod)
        __rmod__ = _reflected(np.fmod)
        __neg__ = _operation(operator.neg)
        __abs__ = _operation(operator.abs)

    return Scalar


_Float16 = _dsl_scalar(np.float16)
_Float32 = _dsl_scalar(np.float32)
_Float64 = _dsl_scalar(np.float64)
_SCALARS: dict[type, type] = {
    np.float16: _Float16,
    np.float32: _Float32,
    np.float64: _Float64,
}


def _numpy_float(value: object) -> object:
    """A scalar of this module as the numpy float it extends."""
    for base, scalar in _SCALARS.items():
        if type(value) is scalar:
            return base(value)
    return value


def _scalar(value: object) -> object:
    """A numpy float as this module's scalar of its width; any other value
    (a comparison's) as it is."""
    scalar = _SCALARS.get(type(value))
    return value if scalar is None else scalar(value)


def _bfloat16(value: object) -> object:
    """``value`` rounded to bfloat16, held in a float32."""
    rounded = torch.tensor(float(value), dtype=torch.float32).to(torch.bfloat16)  # pyrefly: ignore [bad-argument-type]
    return _Float32(rounded.to(torch.float32).item())


_SCALAR_TYPES: dict[torch.dtype, Callable[..., object]] = {
    torch.float16: _Float16,
    torch.bfloat16: _bfloat16,
    torch.float32: _Float32,
    torch.float64: _Float64,
}


class _Pointer:
    """An element of a contiguous tensor's storage."""

    def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
        assert tensor.is_contiguous()
        self.tensor, self.offset = tensor, offset

    def __add__(self, offset: object) -> _Pointer:
        return _Pointer(self.tensor, self.offset + int(offset))  # pyrefly: ignore [bad-argument-type]

    def load(self) -> object:
        value = self.tensor.reshape(-1)[self.offset].item()
        return _SCALAR_TYPES[self.tensor.dtype](value)

    def store(self, value: object) -> None:
        self.tensor.reshape(-1)[self.offset] = float(value)  # pyrefly: ignore [bad-argument-type]


def run_cute_thread_program(source: str, inputs: tuple[object, ...]) -> object:
    """The result of the generated CuTe module ``source`` on CPU ``inputs``:
    its host function runs, and its launcher calls the kernel for every
    thread of every block."""
    position: dict[str, tuple[int, ...]] = {"block": (0, 0, 0), "thread": (0, 0, 0)}

    def launcher(
        kernel: Callable[..., None],
        grid: tuple[int, ...],
        *arguments: object,
        block: tuple[int, ...],
    ) -> None:
        operands = [
            SimpleNamespace(
                iterator=_Pointer(argument),
                layout=SimpleNamespace(stride=argument.stride()),
            )
            if isinstance(argument, torch.Tensor)
            else argument
            for argument in arguments
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            position["block"] = (*cta, 0, 0)[:3]
            for thread in itertools.product(*(range(size) for size in block)):
                position["thread"] = thread
                kernel(*operands)

    math = SimpleNamespace(
        RoundingMode=SimpleNamespace(NEAREST_EVEN="rn"),
        copysign=_operation(np.copysign),
        # The IEEE quotient, the one rounding these kernels ask for.
        div=lambda a, b, rounding=None: operator.truediv(a, b),
        floor=_operation(np.floor),
        trunc=_operation(np.trunc),
    )
    namespace: dict[str, object] = {
        "torch": torch,
        "operator": operator,
        "cutlass": SimpleNamespace(
            Int32=int,
            Int64=int,
            Float16=_Float16,
            BFloat16=_bfloat16,
            Float32=_Float32,
            Float64=_Float64,
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: position["block"],
                thread_idx=lambda: position["thread"],
            ),
            math=math,
        ),
        "_cute_copysign": _operation(np.copysign),
        "_default_cute_launcher": launcher,
    }
    body: list[ast.stmt] = []
    for statement in ast.parse(source).body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(statement, ast.FunctionDef):
            statement.decorator_list = []
        body.append(statement)
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, "<cute-thread-program>", "exec"), namespace)
    host = next(
        statement.name
        for statement in reversed(body)
        if isinstance(statement, ast.FunctionDef)
    )
    with np.errstate(all="ignore"):
        return namespace[host](*inputs)  # pyrefly: ignore [not-callable]
