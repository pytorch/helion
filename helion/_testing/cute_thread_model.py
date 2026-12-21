"""Run generated CuTe scalar code thread by thread on the CPU.

Cutlass scalars are Python numbers, every launched CTA and thread runs in
turn, and nothing is compiled.  ``cute.arch.sync_threads()`` is a barrier
(every thread of a CTA runs up to it before one passes it), the CTAs can
run in reverse launch order, and the values stored per element are
returned: a program that is free of races between CTAs has one result in
both orders, and a pointwise one stores every element once.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable


class ThreadProgramRun(NamedTuple):
    result: object
    #: The values stored per element, by ``(storage address, element)``.
    stored: dict[tuple[int, int], list[float]]
    #: ``(grid, block)`` of every launch.
    launches: list[tuple[tuple[int, ...], tuple[int, ...]]]


class _Barriers(ast.NodeTransformer):
    """``cute.arch.sync_threads()`` as a statement becomes ``yield``."""

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "sync_threads"
        ):
            return ast.copy_location(ast.Expr(ast.Yield(value=None)), node)
        return node


def execute_thread_program(
    source: str, inputs: tuple[object, ...], *, reverse_ctas: bool = False
) -> ThreadProgramRun:
    """Call the wrapper of ``source`` with ``inputs``, running the kernel
    for every launched CTA and thread in turn."""
    stored: dict[tuple[int, int], list[float]] = {}
    current: dict[str, tuple[int, ...]] = {"block": (0, 0, 0), "thread": (0, 0, 0)}
    launches: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class Pointer:
        def __init__(self, tensor: torch.Tensor, offset: int = 0) -> None:
            self.tensor, self.offset = tensor, int(offset)

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.tensor, self.offset + int(offset))

        def _element(self) -> tuple[torch.Tensor, int]:
            tensor = self.tensor
            storage = tensor.as_strided(
                (tensor.untyped_storage().nbytes() // tensor.element_size(),),
                (1,),
                storage_offset=0,
            )
            offset = int(tensor.storage_offset()) + self.offset
            assert 0 <= offset < storage.numel()
            return storage, offset

        def load(self) -> object:
            storage, offset = self._element()
            return storage[offset].item()

        def store(self, value: float) -> None:
            storage, offset = self._element()
            key = (self.tensor.untyped_storage().data_ptr(), offset)
            stored.setdefault(key, []).append(float(value))
            storage[offset] = value

    def launcher(
        function: Callable[..., Any],
        grid: tuple[int, ...],
        *arguments: object,
        block: tuple[int, ...],
    ) -> None:
        launches.append((tuple(grid), tuple(block)))
        args = [
            SimpleNamespace(
                iterator=Pointer(arg), layout=SimpleNamespace(stride=arg.stride())
            )
            if isinstance(arg, torch.Tensor)
            else arg
            for arg in arguments
        ]
        ctas = list(itertools.product(*(range(size) for size in grid)))
        if reverse_ctas:
            ctas.reverse()
        threads = list(itertools.product(*(range(size) for size in block)))
        for cta in ctas:
            current["block"] = (*cta, *((0,) * (3 - len(cta))))
            if not inspect.isgeneratorfunction(function):
                for thread in threads:
                    current["thread"] = thread
                    function(*args)
                continue
            running = [(thread, function(*args)) for thread in threads]
            while running:
                waiting = []
                for thread, generator in running:
                    current["thread"] = thread
                    try:
                        next(generator)
                    except StopIteration:
                        continue
                    waiting.append((thread, generator))
                running = waiting

    body: list[ast.stmt] = []
    for node in _Barriers().visit(ast.parse(source)).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
        body.append(node)
    namespace: dict[str, Any] = {
        "torch": torch,
        "operator": operator,
        "_cute_python_mod": operator.mod,
        "cutlass": SimpleNamespace(Int32=int, Int64=int, Float32=float, Boolean=bool),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                block_idx=lambda: current["block"],
                thread_idx=lambda: current["thread"],
            )
        ),
        "_default_cute_launcher": launcher,
        "_next_power_of_2": lambda value: 1 << (value - 1).bit_length(),
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            "<cute-thread-model>",
            "exec",
        ),
        namespace,
    )
    wrapper = next(
        node.name for node in reversed(body) if isinstance(node, ast.FunctionDef)
    )
    result = namespace[wrapper](*inputs)
    return ThreadProgramRun(result, stored, launches)
