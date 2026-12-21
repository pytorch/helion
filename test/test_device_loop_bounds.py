"""A loop inside a root loop written with a ``torch.Size`` or another tuple:
``hl.tile(w.size())``, a tuple of begins, a grid with a tuple of steps; and
one whose end is written as ``None``, an end left out.

The generated code runs on the CPU: Triton's in its interpreter, CuTe's once
per block and thread of its launch.  ``TestLoops`` in ``test_loops.py`` runs
the same kernels compiled.
"""

from __future__ import annotations

import ast
import functools
import itertools
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.device_loop_bound_kernels import LOOPS_OVER_A_SIZE
from helion._testing.device_loop_bound_kernels import (
    grid_over_a_size_with_a_none_end_and_steps,
)
from helion._testing.device_loop_bound_kernels import grid_over_a_size_with_steps
from helion._testing.device_loop_bound_kernels import (
    grid_over_lists_with_a_list_of_steps,
)
from helion._testing.device_loop_bound_kernels import (
    grid_over_lists_with_a_tuple_of_steps,
)
from helion._testing.device_loop_bound_kernels import loop_args
from helion._testing.device_loop_bound_kernels import loop_expected
from helion._testing.device_loop_bound_kernels import tiles_over_a_size
from helion._testing.device_loop_bound_kernels import tiles_over_a_size_with_a_none_end
from helion._testing.triton_codegen import interpret_triton_selection

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion._testing.device_loop_bound_kernels import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton", "cute"])]

_BLOCK_SIZES = dict(LOOPS_OVER_A_SIZE)
_generates_code = skipIfRefEagerMark(
    "runs generated code, which reference mode does not produce"
)


@functools.cache
def _code(fn: Kernel) -> str:
    """The code of ``fn`` for the inputs of ``loop_args``, generated once."""
    with cpu_render_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), loop_args(fn, "cpu"))
        return bound.to_code(helion.Config(block_sizes=_BLOCK_SIZES[fn]))


def _run_on_threads(source: str, inputs: tuple[torch.Tensor, ...]) -> None:
    """Run a CuTe module's scalar code once per block and thread of its
    launch, on CPU tensors: a load or store outside its tensor asserts."""
    current = {"block": (0, 0, 0), "thread": (0, 0, 0)}

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor, self.offset = tensor, offset

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + offset)

        def load(self) -> float:
            assert 0 <= self.offset < self.tensor.numel()
            return self.tensor.view(-1)[self.offset].item()

        def store(self, value: float) -> None:
            assert 0 <= self.offset < self.tensor.numel()
            self.tensor.view(-1)[self.offset] = value

    def launch(
        kernel: Callable[..., None],
        grid: tuple[int, ...],
        *args: torch.Tensor,
        block: tuple[int, ...],
    ) -> None:
        tensors = [
            SimpleNamespace(
                iterator=Pointer(arg), layout=SimpleNamespace(stride=arg.stride())
            )
            for arg in args
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            current["block"] = (*cta, *((0,) * (3 - len(cta))))
            for thread in itertools.product(*(range(size) for size in block)):
                current["thread"] = thread
                kernel(*tensors)

    body = [
        node
        for node in ast.parse(source).body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for node in body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    namespace: dict[str, object] = {
        "cutlass": SimpleNamespace(Int32=int, Float32=float),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: current["block"],
                thread_idx=lambda: current["thread"],
            )
        ),
        "_default_cute_launcher": launch,
    }
    exec(
        compile(ast.Module(body=body, type_ignores=[]), "<cute threads>", "exec"),
        namespace,
    )
    host = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    wrapper = namespace[host]
    assert callable(wrapper)
    wrapper(*inputs)


@_generates_code
@pytest.mark.parametrize("fn", list(_BLOCK_SIZES), ids=lambda fn: fn.__name__)
def test_a_loop_over_a_size_or_a_tuple_computes_eagers_values(
    fn: Kernel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only lists compiled: a torch.Size or another tuple as a bound ended in
    # an assertion of the strategy that generates the loop.  A tuple of steps
    # beside lists compiled and was left off the loop, which then stepped by
    # its block size: on CuTe, whose block runs on threads, the grid wrote
    # every element, 5040 instead of 1260.
    x, w, out = loop_args(fn, "cpu")
    if _get_backend() == "cute":
        _run_on_threads(_code(fn), (x, w, out))
    else:
        interpret_triton_selection(
            _code(fn), (x, w, out), tmp_path / "kernel.py", monkeypatch
        )
    torch.testing.assert_close(out, loop_expected(fn, x, w), rtol=0, atol=0)


def _statements(fn: Kernel) -> list[str]:
    """The code of ``fn`` without its comments and its own name."""
    return [
        line.replace(fn.__name__, "kernel")
        for line in _code(fn).splitlines()
        if not line.lstrip().startswith("#")
    ]


@_generates_code
def test_a_tuple_of_steps_generates_the_code_of_a_list_of_steps() -> None:
    assert _statements(grid_over_lists_with_a_tuple_of_steps) == _statements(
        grid_over_lists_with_a_list_of_steps
    )


@_generates_code
def test_an_end_written_as_none_generates_the_code_of_its_twin() -> None:
    # `hl.tile(w.size(), None)` is `hl.tile(w.size())`, and
    # `hl.grid(w.size(), None, (2, 2))` is the grid of begins of 0.  The end
    # was taken for the end and the loop's code generation, which asks for a
    # list, failed on the `None`.
    assert _statements(tiles_over_a_size_with_a_none_end) == _statements(
        tiles_over_a_size
    )
    assert _statements(grid_over_a_size_with_a_none_end_and_steps) == _statements(
        grid_over_a_size_with_steps
    )


# Reference mode has no backend: one of the two CPU lanes runs these.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("fn", list(_BLOCK_SIZES), ids=lambda fn: fn.__name__)
def test_reference_mode_takes_a_size_or_a_tuple(fn: Kernel) -> None:
    # Reference mode's tile took two tuples for scalars and yielded one tile
    # where the loop unpacks two.
    x, w, out = loop_args(fn, "cpu")
    reference = helion.kernel(fn, ref_mode=helion.RefMode.EAGER, static_shapes=True)
    torch.testing.assert_close(
        reference(x, w, out), loop_expected(fn, x, w), rtol=0, atol=0
    )
