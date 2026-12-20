"""The kernels whose padded factory extents device IR joins to their slices.

A padded factory tensor splits a row's feature axis into two block ids
(``Backend.joins_factory_extents``): the full slices' dim, pinned to the
factory's power of two, and the dim of the reductions over the pinned values.
The resident reduction family (``resident_reductions``) owns the axis as one
dim, as it does when the row's length is a power of two.  Other lowerings
read the pinned literal: the operands of a matmul, an ``arange``'s
subscripts and the local buffers of atomics are typed by it.  The join is
therefore offered only to the loop nest that family schedules, and only when
every call in it is admitted by ``factory_extent_calls``.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ...language.loops import grid
from ...language.loops import tile
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..factory_extents import factory_extent_calls
from ..factory_extents import single_grid
from ..type_info import CallableType

if TYPE_CHECKING:
    from ..host_function import HostFunction


def serial_row_nest(host_function: HostFunction) -> bool:
    """Whether the kernel's device code is one root loop that holds one
    nested loop as a statement of its own, a ``for`` loop over ``hl.tile``
    or ``hl.grid``, and calls nothing but the loops' tiles and the functions
    and tensor methods admitted by ``factory_extent_calls``.

    This is what the typed host AST shows of the nest the resident reduction
    heuristic plans (``cute_resident_reductions``: a coarse tile over a
    serial row loop, no matmul, no other loop); device IR does not exist yet
    when the answer is needed.  A callee is read from its type, so a method
    that the kernel saved under a name is the method.  A call without a type
    is in the branch of a constant ``if`` that type propagation skipped
    (``TypePropagation.visit_If``), which device IR does not trace either:
    it is not part of the nest.
    """
    root = single_grid(host_function)
    if root is None:
        return False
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
    return factory_extent_calls(root, statistics=False)
