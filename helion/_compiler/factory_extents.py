"""Check which row kernels can share a logical extent between factory
tensors and full slices. A matmul, explicit range, atomic or opaque call
can rely on the old padded literal or its reduction-loop slot.
"""

from __future__ import annotations

import ast
import inspect
from typing import TYPE_CHECKING

import torch

from ..language.creation_ops import full
from ..language.creation_ops import zeros
from ..language.loops import grid
from ..language.loops import tile
from .ast_extension import ExtendedAST
from .ast_extension import LoopType
from .type_info import CallableType
from .type_info import SequenceType
from .type_info import TensorAttributeType
from .type_info import TensorType

if TYPE_CHECKING:
    from .host_function import HostFunction

# The language calls of the nest itself: its loops and its accumulators.
_NEST_CALLS = (tile, grid, zeros, full)
# Python's own functions, which compute on host values.
_PYTHON_MODULES = frozenset({"builtins", "math"})
# What the nest computes its rows with, by the names torch gives the
# operations as functions and as tensor methods: elementwise math, reductions
# over a dim and tensor factories.  The list is closed, because the operation
# decides and not its spelling: a matrix product is ``@``, ``torch.mm``,
# ``Tensor.mm``, ``torch.addmm`` or ``torch.baddbmm``, and an index tensor
# ``hl.arange`` or ``torch.arange``.  Any call outside the list keeps the
# padded literal for the whole kernel, which is what its lowering reads.
_ELEMENTWISE = (
    "abs",
    "add",
    "clamp",
    "cos",
    "div",
    "erf",
    "exp",
    "log",
    "log1p",
    "maximum",
    "minimum",
    "mul",
    "neg",
    "pow",
    "reciprocal",
    "rsqrt",
    "sigmoid",
    "sign",
    "sin",
    "sqrt",
    "square",
    "sub",
    "tanh",
    "where",
)
_REDUCTIONS = ("amax", "amin", "mean", "prod", "sum")
_FACTORIES = (
    "empty",
    "empty_like",
    "full",
    "full_like",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
)
_TORCH_FUNCTIONS = tuple(
    getattr(torch, name) for name in (*_ELEMENTWISE, *_REDUCTIONS, *_FACTORIES)
)
# The methods add a tensor's own factories, its casts and its metadata.
_TENSOR_METHODS = frozenset(
    {
        *_ELEMENTWISE,
        *_REDUCTIONS,
        "new_empty",
        "new_full",
        "new_ones",
        "new_zeros",
        "to",
        "type",
        "float",
        "half",
        "double",
        "size",
        "numel",
        "dim",
    }
)


def _nest_function(function: object) -> bool:
    """Whether the nest may call ``function``: one of its own language calls
    (``_NEST_CALLS``), a torch function of the list, or a Python function."""
    if any(function is allowed for allowed in (*_NEST_CALLS, *_TORCH_FUNCTIONS)):
        return True
    module = inspect.getmodule(function)
    return module is not None and module.__name__ in _PYTHON_MODULES


def _nest_method(name: str) -> bool:
    """Whether the nest may call the tensor method ``name``."""
    return name in _TENSOR_METHODS


_STATISTICS = ("mean", "var", "std", "var_mean", "std_mean")
_STATISTIC_FUNCTIONS = tuple(getattr(torch, name) for name in _STATISTICS)


def single_grid(host_function: HostFunction) -> ast.For | None:
    """The only top-level grid, if the kernel has exactly one."""
    roots = [
        statement
        for statement in host_function.body
        if isinstance(statement, ast.For)
        and isinstance(statement, ExtendedAST)
        and statement._loop_type is LoopType.GRID
    ]
    if len(roots) != 1:
        return None
    return roots[0]


def factory_extent_calls(root: ast.For, *, statistics: bool) -> bool:
    """Check every typed call in the grid, including methods saved under
    aliases. With statistics=True, also admit variance and standard
    deviation and require a reduction that reads the logical count.
    """
    found_statistics = False
    for node in ast.walk(root):
        if isinstance(node, ast.MatMult):
            return False
        if statistics and isinstance(node, ExtendedAST):
            info = node._type_info
            # Multiple static axes can resolve to one loop variable.
            # The roller counts occurrences across all outputs of a
            # call (including both results of var_mean). Keep the saved
            # slot even when we cannot distinguish their extents.
            outputs = (
                info.element_types
                if isinstance(info, SequenceType) and isinstance(node, ast.Call)
                else (info,)
            )
            if (
                sum(
                    isinstance(d, int) and d > 1
                    for output in outputs
                    if isinstance(output, TensorType) and output.origin.is_device()
                    for d in output.fake_value.shape
                )
                > 1
            ):
                return False
            if isinstance(node, ast.Attribute) and node.attr in (
                "size",
                "numel",
                "shape",
            ):
                # A joined size is symbolic during tracing. Code that
                # branches on a factory size or uses it to form another
                # shape still needs the literal. Input metadata is stable.
                owner = node.value
                if not (
                    isinstance(owner, ExtendedAST)
                    and isinstance(owner._type_info, TensorType)
                    and owner._type_info.origin.is_host()
                ):
                    return False
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not isinstance(function, ExtendedAST):
            return False
        callee = function._type_info
        if callee is None:
            continue
        if isinstance(callee, TensorAttributeType):
            if statistics and callee.attr() in _STATISTICS:
                found_statistics = True
            elif not _nest_method(callee.attr()):
                return False
        elif isinstance(callee, CallableType):
            if statistics and (callee.value is len or callee.value is getattr):
                return False
            if statistics and any(callee.value is op for op in _STATISTIC_FUNCTIONS):
                found_statistics = True
            elif not _nest_function(callee.value):
                return False
        else:
            return False
    return found_statistics or not statistics
