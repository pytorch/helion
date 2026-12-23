"""CPU observations of compiled bindings without invoking a device launcher."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..runtime.kernel import BoundKernel


def observe_compiled_binding(bound: BoundKernel, *args: object) -> BoundKernel:
    # Keep real graph construction and generated-host syntax checks while
    # replacing only native execution for eager, direct and prepared calls.
    ast.parse(bound.to_code())
    bound._run = lambda *unused: bound
    return bound


def scalar_additions(bound: BoundKernel) -> list[object]:
    host_function = bound.host_function
    assert host_function is not None
    return [
        node.args[1]
        for graph in host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is torch.ops.aten.add.Tensor
    ]


def assert_scalar_addition(bound: BoundKernel, expected: float) -> None:
    assert scalar_additions(bound) == [expected]
    ast.parse(bound.to_code())


class _DispatchesItsStrides(torch.Tensor):
    @classmethod
    def __torch_dispatch__(cls, *args: object, **kwargs: object) -> tuple[int]:
        return (1,)


def tensor_that_dispatches_its_strides(elements: int) -> torch.Tensor:
    """A tensor of the class ``torch.Tensor`` that asks Python for its
    strides: made of a class with a ``__torch_dispatch__`` and strides of
    its own, and assigned the class ``torch.Tensor`` afterwards, it keeps
    the dispatch key of the tensor that it was made as.  Asked for its
    strides it calls a torch dispatch mode, and raises where none is on
    the stack."""
    tensor = torch.Tensor._make_wrapper_subclass(
        _DispatchesItsStrides,
        (elements,),
        dtype=torch.float32,
        dispatch_sizes_strides_policy="strides",
    )
    object.__setattr__(tensor, "__class__", torch.Tensor)
    return tensor
