"""The index of a lone root ``hl.grid`` in an expression and as a value.

A root ``hl.grid`` over one dim that is its kernel's only loop is laid out
by the flattened strategy, whose ``offsets`` variable counts the loop's
iterations from 0; the index is ``begin + offsets * step``.  The entry
``x[i]`` takes the index, and so does ``i`` in an expression or stored as a
value: ``offsets`` there is right from 0 with a step of 1 only, and has
neither the begin nor the step otherwise.

These tests are the CPU lane's guard of that behavior: with ``offsets``
handed out for every axis, five of the six fail; the sixth, a grid from 0,
is their control.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i + 0] = x[i] + i
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_two(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0) - 2, dtype=x.dtype, device=x.device)
    for i in hl.grid(2, x.size(0)):
        out[i - 2] = x[i] + i
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _from_an_argument(x: torch.Tensor, begin: int) -> torch.Tensor:
    out = torch.empty(x.size(0) - begin, dtype=x.dtype, device=x.device)
    for i in hl.grid(begin, x.size(0)):
        out[i - begin] = x[i] + i
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _every_second_from_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0) - 1) // 2, dtype=x.dtype, device=x.device)
    for i in hl.grid(1, x.size(0), 2):
        out[(i - 1) // 2] = x[i] + i
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _every_second_from_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0) - 1) // 2, dtype=x.dtype, device=x.device)
    for i in hl.grid(0, x.size(0) - 1, 2):
        out[i // 2] = x[i] + i
    return out


def _code(kernel: helion.Kernel, args: tuple[object, ...]) -> str:
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


# The loops over nine elements, as Python's ranges.  The stepped ones have
# four iterations.
_LOOPS = [
    (_from_zero, (), range(9)),
    (_from_two, (), range(2, 9)),
    (_from_an_argument, (3,), range(3, 9)),
    (_every_second_from_one, (), range(1, 9, 2)),
    (_every_second_from_zero, (), range(0, 8, 2)),
]


@pytest.mark.parametrize(("kernel", "extra", "indices"), _LOOPS)
def test_a_lone_root_grid_index_is_its_element(
    kernel: helion.Kernel, extra: tuple[int, ...], indices: range
) -> None:
    """Every thread of every block runs the generated code: the store's
    place and the value it adds are the loop's index, with the begin and the
    step, as the entry of the load is."""
    x = torch.arange(9, dtype=torch.float32) * 10.0
    args = (x, *extra)
    result, _blocks = execute_pointwise_thread_program(_code(kernel, args), args)
    elements = torch.tensor(list(indices))
    torch.testing.assert_close(result, x[elements] + elements, rtol=0, atol=0)


# The CPU run above executes the generated code with Python ints.  The DSL
# types it: a loop's coordinate is an Int32 there, and an int argument and a
# dynamic size are Int64.  So each loop is also compiled and launched.  Both
# axes are needed: every loop is another form of begin and step, and under
# dynamic shapes the size in its bound is an Int64 where static shapes have
# a literal.
_NATIVE = [(*loop, static) for static in (True, False) for loop in _LOOPS]


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("kernel", "extra", "indices", "static_shapes"), _NATIVE)
def test_cuda_a_lone_root_grid_index_compiles_and_is_its_element(
    kernel: helion.Kernel, extra: tuple[int, ...], indices: range, static_shapes: bool
) -> None:
    native = helion.kernel(
        kernel.fn,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
    )
    x = torch.arange(9, dtype=torch.float32, device=DEVICE) * 10.0
    result = native(x, *extra)
    elements = torch.tensor(list(indices), device=DEVICE)
    torch.testing.assert_close(result, x[elements] + elements, rtol=0, atol=0)


def test_a_grid_from_zero_keeps_its_code() -> None:
    """Where the index is the offsets variable itself, the expression and
    the value name it as they did; with a begin they name the index."""
    x = torch.arange(9, dtype=torch.float32)
    plain = _code(_from_zero, (x,))
    assert "indices_0 = offsets_0\n" in plain
    assert re.search(r"cutlass\.Float32\(offsets_0\)", plain), plain
    shifted = _code(_from_two, (x,))
    assert "indices_0 = 2 + offsets_0\n" in shifted
    assert re.search(r"cutlass\.Float32\(indices_0\)", shifted), shifted
    assert not re.search(r"cutlass\.Float32\(offsets_0\)", shifted), shifted
