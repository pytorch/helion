"""A loop between int arguments is compiled for every call.

A bound kernel is keyed by its tensors, not by the values of its int
arguments: the kernel compiled at the first call runs every later one.  A
strategy that compares a loop's begin with 0 gets the first call's answer,
and a kernel bound at ``(0, 4)`` had no ``begin``: called at ``(2, 6)`` it
wrote ``out[0:6]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import onlyOn
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
from helion._testing.int_arguments import int_argument_asks
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _tiles_between(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    for tile in hl.tile(begin, end, block_size=2):
        out[tile] = x[tile] + 1.0
    return out


def _elements_between(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    for i in hl.grid(begin, end):
        out[i] = x[i] + 1.0
    return out


def _cells_between(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    """Two dims, the first one's begin from an argument."""
    for i, j in hl.grid([begin, 0], [end, x.size(1)]):
        out[i, j] = x[i, j] + 1.0
    return out


def _columns_of_tiles_between(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    """The loop between the arguments inside another one."""
    for j in hl.grid(x.size(1)):
        for tile in hl.tile(begin, end, block_size=2):
            out[tile, j] = x[tile, j] + 1.0
    return out


def _elements_from_begin(
    x: torch.Tensor, out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    """``out`` holds the range's four elements from its start: every call
    writes all of it."""
    for i in hl.grid(begin, end):
        out[i - begin] = x[i] + 1.0
    return out


def _tensors(fn: object) -> tuple[torch.Tensor, torch.Tensor]:
    """An ``x`` and a zeroed ``out``: 8 elements, or 8 rows of 4 for the
    loops with a second dim."""
    if fn is _elements_from_begin:
        return torch.arange(8, dtype=torch.float32), torch.zeros(4)
    if fn in (_tiles_between, _elements_between):
        return torch.arange(8, dtype=torch.float32), torch.zeros(8)
    return torch.arange(32, dtype=torch.float32).reshape(8, 4), torch.zeros(8, 4)


def _code(fn: object, begin: int, end: int, *, static_shapes: bool) -> str:
    kernel = helion.kernel(fn, autotune_effort="none", static_shapes=static_shapes)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (*_tensors(fn), begin, end))
        code = bound.to_code(bound.config_spec.default_config())
    assert int_argument_asks(bound) == []
    return code


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEagerMark("reads generated code")
@pytest.mark.parametrize(
    "fn",
    [_tiles_between, _elements_between, _cells_between, _columns_of_tiles_between],
)
@pytest.mark.parametrize("static_shapes", [True, False])
def test_a_loop_between_int_arguments_has_one_code_for_every_first_call(
    fn: object, static_shapes: bool
) -> None:
    """The compiler asks neither argument for its value, and a first call
    that starts at 0 compiles the code that one starting at 2 or below 0
    compiles: the kernel takes ``begin``."""
    at_zero = _code(fn, 0, 4, static_shapes=static_shapes)
    assert at_zero == _code(fn, 2, 6, static_shapes=static_shapes)
    assert at_zero == _code(fn, -2, 2, static_shapes=static_shapes)
    (signature,) = [
        line for line in at_zero.splitlines() if line.startswith("def _helion_")
    ]
    assert "begin" in signature, signature


def _elements_from_a_tensor(
    x: torch.Tensor, out: torch.Tensor, begin: torch.Tensor, end: int
) -> torch.Tensor:
    for i in hl.grid(begin, end):
        out[i] = x[i] + 1.0
    return out


def _views_of_eight() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A target buffer of 24 that holds -7, and views of 8 inside it and
    inside a source buffer of 24."""
    source = torch.arange(24, dtype=torch.float32)
    target = torch.full((24,), -7.0)
    return target, source[8:16], target[8:16]


def _code_from_a_tensor() -> str:
    """The code of ``_elements_from_a_tensor``, rendered once for the module.
    Its begin is a tensor's element and its end an int argument: no value
    of either is part of the bound kernel's key, and the ranges of the test
    below differ only in what this one code is run with."""
    if not _CODE_FROM_A_TENSOR:
        kernel = helion.kernel(
            _elements_from_a_tensor,
            backend="triton",
            autotune_effort="none",
            static_shapes=False,
        )
        _target, x, out = _views_of_eight()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, (x, out, torch.tensor(0), 4))
            _CODE_FROM_A_TENSOR.append(
                bound.to_code(bound.config_spec.default_config())
            )
    return _CODE_FROM_A_TENSOR[0]


_CODE_FROM_A_TENSOR: list[str] = []


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize("begin", [-2, 2])
def test_the_index_of_a_grid_from_a_tensors_element_counts_from_the_end(
    begin: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root grid whose begin is a 0-d tensor: the begin's sign is known
    only when the kernel runs, and an index below 0 counts from the end of
    its dim, as any loop index does.  The tensors are views of 8 inside
    buffers of 24, compared whole: the range's four elements are written
    and no other."""
    target, x, out = _views_of_eight()
    args = (x, out, torch.tensor(begin), begin + 4)
    code = _code_from_a_tensor()
    # The loop's count is known when the kernel runs: a persistent launch,
    # whose host code asks for the device's SM count.
    monkeypatch.setattr(helion.runtime, "get_num_sm", lambda device: 1)
    interpret_triton_selection(code, args, tmp_path / "tensor_begin.py", monkeypatch)
    expected = torch.full((24,), -7.0)
    for i in range(begin, begin + 4):
        expected[8:16][i] = x[i] + 1.0
    torch.testing.assert_close(target, expected, rtol=0, atol=0)


def _code_bound_at_zero(fn: object, backend: str) -> str:
    """The code of the kernel bound at ``(0, 4)``, rendered once for the
    module for each kernel and backend: the cases of a test differ in the
    later call that this one code runs."""
    key = (fn, backend)
    if key not in _CODE_BOUND_AT_ZERO:
        kernel = helion.kernel(
            fn, backend=backend, autotune_effort="none", static_shapes=False
        )
        with (
            mock_cuda_unavailable(),
            patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False),
        ):
            bound = kernel.bind((*_tensors(fn), 0, 4))
            code = bound.to_code(bound.config_spec.default_config())
            # The later calls are this bound kernel's: no int is part of
            # its key.
            for begin, end in ((2, 6), (-2, 2)):
                assert kernel.bind((*_tensors(fn), begin, end)) is bound
        _CODE_BOUND_AT_ZERO[key] = code
    return _CODE_BOUND_AT_ZERO[key]


_CODE_BOUND_AT_ZERO: dict[tuple[object, str], str] = {}


# (2, 6): the range of another begin.  (-2, 2) for the grid: its index counts
# from the end below 0, which takes the select that a begin proven to be 0
# does not get.
@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("fn", "begin", "end"),
    [
        (_tiles_between, 2, 6),
        (_elements_between, 2, 6),
        (_elements_between, -2, 2),
    ],
)
def test_a_kernel_bound_at_a_begin_of_zero_runs_a_later_begin(
    fn: object,
    begin: int,
    end: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tensors are views of 8 inside buffers of 24, compared whole: the
    elements of the later call's range are written and no other."""
    code = _code_bound_at_zero(fn, "triton")
    source = torch.arange(24, dtype=torch.float32)
    target = torch.full((24,), -7.0)
    x, out = source[8:16], target[8:16]
    interpret_triton_selection(
        code, (x, out, begin, end), tmp_path / "later_begin.py", monkeypatch
    )
    expected = torch.full((24,), -7.0)
    for i in range(begin, end):
        expected[8:16][i] = x[i] + 1.0
    torch.testing.assert_close(target, expected, rtol=0, atol=0)


@skipUnlessBackends(["cute"])
@skipIfRefEagerMark("executes generated source on the CPU model")
def test_a_cute_kernel_bound_at_a_begin_of_zero_runs_a_later_begin() -> None:
    """Every thread of the launch on the CPU: the four elements from 2 are
    stored once each (the kernel without ``begin`` ran six from 0)."""
    code = _code_bound_at_zero(_elements_from_begin, "cute")
    x, out = _tensors(_elements_from_begin)
    result, _ = execute_pointwise_thread_program(code, (x, out, 2, 6))
    torch.testing.assert_close(result, x[2:6] + 1.0, rtol=0, atol=0)


@pytest.mark.cuda
@onlyOn(["cuda", "xpu"])
@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("fn", [_tiles_between, _elements_between])
def test_later_calls_with_another_begin_on_a_device(fn: object) -> None:
    """One kernel called at ``(0, 4)``, ``(2, 6)`` and ``(4, 8)``: each call
    writes its own range of 8 elements, inside the tensor."""
    kernel = helion.kernel(fn, autotune_effort="none", static_shapes=False)
    x = torch.arange(8, dtype=torch.float32, device=DEVICE)
    for begin, end in ((0, 4), (2, 6), (4, 8)):
        out = torch.zeros(8, device=DEVICE)
        kernel(x, out, begin, end)
        expected = torch.zeros(8, device=DEVICE)
        expected[begin:end] = x[begin:end] + 1.0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
