"""Run generated CuTe code of scalar lanes on the CPU.

A kernel whose statements compute one element per thread (no vector lanes,
no cross-thread reduction, no shared memory) is plain Python over the DSL's
scalars once ``cutlass`` and ``cute`` are stood in for: the kernel is called
once per thread of each block, as the launch would run it.

The stand-ins are Python's own numbers: ``cutlass.Float32`` is ``float``, so
the arithmetic is in double precision until a store, and the integer
types are ``int``, which does not wrap. They tell which element a statement reads
and writes, and are no check of rounding or overflow.  A vector load
(``cute.arch.load``, which CuTe's default config makes of two columns of an
even row stride) and ``cute.arch.sync_threads`` are not stood in for.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._prims_common import compute_required_storage_length

from .._compiler.output_header import SOURCE_MODULE

if TYPE_CHECKING:
    from collections.abc import Callable


def run_scalar_threads(source: str, inputs: tuple[object, ...]) -> object:
    """The result of the host function of the generated module ``source``
    on ``inputs`` (CPU tensors and scalars), with its kernel run thread by
    thread."""

    class Pointer:
        def __init__(self, flat: torch.Tensor, offset: int = 0) -> None:
            self.flat, self.offset = flat, offset

        def __add__(self, offset: int) -> Pointer:
            return Pointer(self.flat, self.offset + int(offset))

        def load(self) -> float:
            return self.flat[self.offset].item()

        def store(self, value: float) -> None:
            self.flat[self.offset] = value

    def tensor_arg(tensor: torch.Tensor) -> SimpleNamespace:
        # Generated offsets already include the layout strides. Address
        # storage in unit steps from the view's own first element.
        strides = tensor.stride()
        span = compute_required_storage_length(tensor.shape, strides, 0)
        return SimpleNamespace(
            iterator=Pointer(tensor.as_strided((span,), (1,))),
            layout=SimpleNamespace(stride=strides),
        )

    current: dict[str, tuple[int, ...]] = {"block": (0, 0, 0), "thread": (0, 0, 0)}

    def maximum(left: float, right: float, *, propagate_nan: bool) -> float:
        if math.isnan(left):
            return left if propagate_nan else right
        if math.isnan(right):
            return right if propagate_nan else left
        return max(left, right)

    def launcher(
        kernel: Callable[..., None],
        grid: tuple[int, ...],
        *args: object,
        block: tuple[int, int, int],
    ) -> None:
        tensors = [
            tensor_arg(arg) if isinstance(arg, torch.Tensor) else arg for arg in args
        ]
        for cta in itertools.product(*(range(size) for size in grid)):
            current["block"] = (*cta, 0, 0)[:3]
            for thread in itertools.product(*(range(size) for size in block[::-1])):
                current["thread"] = thread[::-1]
                kernel(*tensors)

    def inline_asm(*args: object, asm: str, **kwargs: object) -> None:
        if asm == "mov.u32 $0, 0; trap;":
            raise ArithmeticError("device trap")
        raise NotImplementedError(asm)

    tree = ast.parse(source)
    # The stand-ins replace the DSL imports. A global tensor is read
    # from the kernel's actual source module by the generated wrapper.
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
        or isinstance(node, ast.Import)
        and any(
            name.asname == SOURCE_MODULE or name.name in ("builtins", "math")
            for name in node.names
        )
    ]
    scope: dict[str, object] = {
        "torch": torch,
        "operator": operator,
        "cutlass": SimpleNamespace(
            Int32=int, Int64=int, Float32=float, Float64=float, Boolean=bool
        ),
        "cute": SimpleNamespace(
            kernel=lambda function: function,
            math=SimpleNamespace(
                max=maximum,
                ceil=math.ceil,
                floor=math.floor,
                trunc=math.trunc,
                roundeven=round,
            ),
            arch=SimpleNamespace(
                block_idx=lambda: current["block"],
                thread_idx=lambda: current["thread"],
            ),
        ),
        "_cute_lane_value": lambda value, *lanes: value,
        "_default_cute_launcher": launcher,
        "_cute_inline_asm_elementwise": inline_asm,
        "_cute_join_cast": lambda value, like, exact=False: value,
        "_cute_python_mod": operator.mod,
    }
    exec(compile(tree, "<generated CuTe>", "exec"), scope)
    wrapper = next(
        node.name for node in reversed(tree.body) if isinstance(node, ast.FunctionDef)
    )
    return cast("Callable[..., object]", scope[wrapper])(*inputs)
