"""``torch.sub`` scaled by a scalar kernel argument, where no tensor operand
has a symbolic size.

PyTorch computes the metadata of a subtraction with ``torch._refs.sub`` (a
C++ copy of it in newer builds), which scales by ``alpha`` unless ``alpha``
is 1 and guards on that comparison.  A kernel's scalar argument is symbolic
and cannot answer it.  Operands with a symbolic size (a tile, a slice) take
a path that does not read ``alpha``; the elements of an ``hl.grid`` loop, a
reduced value and a tensor of static shape raised
``GuardOnDataDependentSymNode: ... Ne(zuf0, 1.0)`` in type propagation.
Helion's fake tensor mode asks for that metadata with a number in
``alpha``'s place (``create_fake_tensor_mode``); the traced operation keeps
the argument, and is lowered as the subtraction of tiles is.
"""

from __future__ import annotations

from contextlib import ExitStack
import functools
import re
from typing import Any

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion import exc
from helion._compiler import backend_registry
from helion._compiler.fake_tensor import create_fake_tensor_mode
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl

pytestmark = pytest.mark.cpu_only

# The tests of generated statements name those of two backends.
two_backends = skipUnlessBackends(["cute", "triton"])
# Ref mode runs a kernel's Python and compiles nothing.
compiled = skipIfRefEagerMark("binds a compiled kernel")


def _differences_of_elements(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        out[0, i] = torch.sub(x[i], y[i], alpha=scale)
        out[1, i] = x[i].sub(y[i], alpha=scale)
        out[2, i] = torch.rsub(x[i], y[i], alpha=scale)
        out[3, i] = torch.sub(x[i], 2.5, alpha=scale)
    return out


def _difference_of_an_element_in_place(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        value = x[i] + 0
        value.sub_(y[i], alpha=scale)
        out[i] = value
    return out


def _difference_of_a_reduced_value(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + torch.sub(x[tile].sum(), y[0], alpha=scale)
    return out


def _difference_ahead_of_the_loop(
    x: torch.Tensor, y: torch.Tensor, scale: float
) -> torch.Tensor:
    difference = torch.sub(x, y, alpha=scale)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = difference[tile]
    return out


FMA = {"triton": "tl.fma(", "cute": "cute.math.fma("}
ROUNDED = {
    ("triton", torch.float16): r"tl\.cast\(\w+, tl\.float16\)",
    ("triton", torch.bfloat16): r"tl\.cast\(\w+, tl\.bfloat16\)",
    ("cute", torch.float16): r"cutlass\.Float16\(\w+\)",
    ("cute", torch.bfloat16): r"cutlass\.BFloat16\(\w+\)",
}


# ``debug_dtype_asserts`` (``HELION_DEBUG_DTYPE_ASSERTS=1``, which one CI job
# exports for the whole suite) writes after a node of the Triton code a cast
# of its value to the node's dtype, under the value's own name, and an assert
# of that dtype: ``load = tl.cast(load, tl.float16)`` after a float16 load.
# The two statements together are the setting's alone.
_DEBUG_DTYPE_ASSERT = re.compile(
    r"^[ \t]*(\w+) = tl\.cast\(\1, (tl\.\w+)\)\n"
    r"[ \t]*tl\.static_assert\(\1\.dtype == \2\)\n",
    re.MULTILINE,
)


def _backend() -> str:
    # The name of the lowering the backend prints: TileIR prints Triton's.
    return backend_registry.get_backend(helion.Settings().backend).codegen_name


@functools.cache
def _statements(
    fn: Any, dtype: torch.dtype, scale: float = 0.3, cuda: bool = True
) -> list[str]:
    """The assignments of ``fn``'s device function, bound on the CPU; ``cuda``
    traces the tensors as cuda:0, the device whose lowerings a kernel gets.
    They are the kernel's with or without ``debug_dtype_asserts``: the
    statements that the setting adds (``_DEBUG_DTYPE_ASSERT``) are left out,
    so that a cast that is counted is one that the lowering wrote."""
    kernel = helion.kernel(
        fn,
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[exc.TensorOperationInWrapper],
    )
    operands = (torch.ones(64, dtype=dtype), torch.ones(64, dtype=dtype), scale)
    with ExitStack() as stack:
        stack.enter_context(cpu_target())
        if cuda:
            stack.enter_context(cuda_metadata_trace())
        bound = cpu_bind(kernel, operands)
        code = bound.to_code(bound.config_spec.default_config())
    code = _DEBUG_DTYPE_ASSERT.sub("", code)
    body = code.split("def _helion_")[1].split("\ndef ")[0]
    lines = [line.strip() for line in body.splitlines()]
    return [
        line for line in lines if re.match(r"\w+ = ", line) and "# src[" not in line
    ]


def _products_and_differences(statements: list[str]) -> list[str]:
    """The statements that multiply or subtract two of the kernel's values:
    what a subtraction that is no fma is made of."""
    value = r"(?:v_\d+|load(?:_\d+)?|scale)"
    return [
        line
        for line in statements
        if re.fullmatch(rf"\w+ = {value} [*-] {value}", line)
    ]


@two_backends
@compiled
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_difference_of_elements_scaled_by_an_argument_is_one_fma(
    dtype: torch.dtype,
) -> None:
    # torch.sub, the method, torch.rsub and a number for the subtrahend: each
    # is eager's fma of the negated argument, as for tiles.
    statements = _statements(_differences_of_elements, dtype)
    assert sum(FMA[_backend()] in line for line in statements) == 4, statements
    assert not _products_and_differences(statements), statements


@two_backends
@compiled
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_16_bit_difference_of_elements_is_the_fp32_fma_rounded_once(
    dtype: torch.dtype,
) -> None:
    # Inductor promotes the argument with the elements, as a 0-dim fp32
    # tensor: the difference was an fp32 product and difference of 0-dim
    # operands, which nothing rounded.  Rounded to the dtype it is compound.
    statements = _statements(_differences_of_elements, dtype)
    assert sum(FMA[_backend()] in line for line in statements) == 4, statements
    assert not _products_and_differences(statements), statements
    rounded = [
        line
        for line in statements
        if re.fullmatch(rf"\w+ = {ROUNDED[_backend(), dtype]}", line)
    ]
    assert len(rounded) == 4, statements
    # The in-place method compiled (its metadata has no comparison), to
    # that fp32 product and difference.
    statements = _statements(_difference_of_an_element_in_place, dtype)
    assert sum(FMA[_backend()] in line for line in statements) == 1, statements
    assert not _products_and_differences(statements), statements


@two_backends
@compiled
def test_a_kernel_traced_for_another_device_rounds_the_difference_only() -> None:
    # No lowering is asked again there: Inductor's stays, and scales by the
    # argument as it is ...
    converted = {"triton": "(scale, tl.bfloat16)", "cute": "BFloat16(scale)"}
    statements = _statements(_differences_of_elements, torch.bfloat16, cuda=False)
    assert not any(converted[_backend()] in line for line in statements), statements
    # ... which makes an fp32 difference of 0-dim operands: the lowering
    # rounds each of the four to the dtype, the node's.
    rounded = [
        line
        for line in statements
        if re.fullmatch(rf"v_\d+ = {ROUNDED[_backend(), torch.bfloat16]}", line)
    ]
    assert len(rounded) == 4, statements


@two_backends
@compiled
def test_a_reduced_value_and_a_static_tensor_take_an_argument() -> None:
    statements = _statements(_difference_of_a_reduced_value, torch.float32)
    assert sum(FMA[_backend()] in line for line in statements) == 1, statements
    # Ahead of the loop the subtraction is the host's: the kernel compiles.
    _statements(_difference_ahead_of_the_loop, torch.float32)


@compiled
def test_a_float_argument_next_to_integer_elements_is_still_an_error() -> None:
    # PyTorch checks alpha's type where it applies it; eager does whatever
    # the value is.  The number in the argument's place keeps the check.
    with pytest.raises(exc.TorchOpTracingError, match="alpha argument of type"):
        _statements(_differences_of_elements, torch.int32)


def test_the_fake_tensor_mode_answers_for_a_symbolic_alpha() -> None:
    shape_env = ShapeEnv()
    mode = create_fake_tensor_mode(shape_env)
    scale = shape_env.create_unbacked_symfloat()
    count = shape_env.create_unbacked_symint()
    with mode:
        x = torch.empty((), dtype=torch.bfloat16)
        y = torch.empty((), dtype=torch.float32)
        for alpha in (scale, count):
            assert torch.sub(x, y, alpha=alpha).dtype == torch.float32
            assert torch.rsub(x, y, alpha=alpha).dtype == torch.float32
            assert torch.sub(x, 2.5, alpha=alpha).dtype == torch.bfloat16
            # aten.rsub.Scalar, which takes alpha by position.
            assert torch.rsub(x, 2.5, alpha=alpha).dtype == torch.bfloat16
            # aten.sub.Scalar, which PyTorch computes as sub.Tensor: the
            # mode has no entry for it.
            assert torch.ops.aten.sub.Scalar(x, 2.5, alpha).dtype == torch.bfloat16
            # PyTorch's path for a symbolic integer gives up on operands
            # that broadcast against each other, and compares it with 1 too.
            column, row = torch.empty(4, 1), torch.empty(1, 8)
            assert torch.sub(column, row, alpha=alpha).shape == (4, 8)
        # Constant operands fold with the number PyTorch is asked with,
        # which is not the argument's value.
        one, two = torch.tensor(1.0), torch.tensor(2.0)
        assert torch.sub(one, two, alpha=2.0).constant is not None
        assert torch.sub(one, two, alpha=scale).constant is None
