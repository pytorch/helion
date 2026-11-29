"""The kernels whose padded factory extents device IR joins to their slices.

A padded factory tensor splits a row's feature axis into two block ids
(``Backend.joins_factory_extents``): the full slices' dim, pinned to the
factory's power of two, and the dim of the reductions over the pinned values.
The resident reduction family (``resident_reductions``) owns the axis as one
dim, as it does when the row's length is a power of two.  Other lowerings
read the pinned literal: the operands of a matmul, an ``arange``'s
subscripts and the local buffers of atomics are typed by it.  The join is
therefore offered only to the loop nest that family schedules, and only when
every call in it is of the closed list below.
"""

from __future__ import annotations

import ast
import inspect
from typing import TYPE_CHECKING

import torch

from ...language.creation_ops import full
from ...language.creation_ops import zeros
from ...language.loops import grid
from ...language.loops import tile
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..type_info import CallableType
from ..type_info import TensorAttributeType

if TYPE_CHECKING:
    from ..host_function import HostFunction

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


def serial_row_nest(host_function: HostFunction) -> bool:
    """Whether the kernel's device code is one root loop that holds one
    nested loop as a statement of its own, a ``for`` loop over ``hl.tile``
    or ``hl.grid``, and calls nothing but the loops' tiles and the functions
    and tensor methods of the list above.

    This is what the typed host AST shows of the nest the resident reduction
    heuristic plans (``cute_resident_reductions``: a coarse tile over a
    serial row loop, no matmul, no other loop); device IR does not exist yet
    when the answer is needed.  A callee is read from its type, so a method
    that the kernel saved under a name is the method.  A call without a type
    is in the branch of a constant ``if`` that type propagation skipped
    (``TypePropagation.visit_If``), which device IR does not trace either:
    it is not part of the nest.
    """
    roots = [
        statement
        for statement in host_function.body
        if isinstance(statement, ast.For)
        and isinstance(statement, ExtendedAST)
        and statement._loop_type is LoopType.GRID
    ]
    if len(roots) != 1:
        return False
    (root,) = roots
    loops = [
        node
        for node in ast.walk(root)
        if isinstance(node, (ast.For, ast.While)) and node is not root
    ]
    if len(loops) != 1 or not any(loops[0] is statement for statement in root.body):
        return False
    # The row loop is a tile or grid loop of the language.  The resident
    # family plans no ``while`` loop, and a ``for`` over a Python sequence,
    # which type propagation marks as a device loop too, is unrolled before
    # that family sees it.
    (row_loop,) = loops
    if not (
        isinstance(row_loop, ast.For)
        and isinstance(row_loop, ExtendedAST)
        and row_loop._loop_type is LoopType.DEVICE
        and isinstance(iterable := row_loop.iter, ast.Call)
        and isinstance(iterable.func, ExtendedAST)
        and isinstance(callee := iterable.func._type_info, CallableType)
        and any(callee.value is loop for loop in (tile, grid))
    ):
        return False
    for node in ast.walk(root):
        if isinstance(node, ast.MatMult):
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
            if not _nest_method(callee.attr()):
                return False
        elif not isinstance(callee, CallableType) or not _nest_function(callee.value):
            return False
    return True
