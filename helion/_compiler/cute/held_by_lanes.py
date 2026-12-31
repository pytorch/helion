"""Which stores each lane of a thread runs for elements of its own.

A thread with several elements of a row runs its body once for each, in a loop over its
lanes.  Two stores of such a body::

    x[row, :4] = 0
    x[row, :4] = x[row, 4:]

Each lane of ``x[row, :]`` would run the first one for the same elements, so
``lane_loops/placement.py`` moves it out of the loop.  The second is one of the lanes if
they hold the elements of ``x[row, 4:]``.
"""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language._tracing_ops import _host_tensor
from ...language.matmul_ops import MATMUL_FACT_ID_META
from ...language.memory_ops import store
from ...language.reduce_ops import _reduce
from ..compile_environment import CompileEnvironment
from ..device_ir import control_flow_child_graph_ids
from ..indexing_strategy import SubscriptIndexing
from ..inductor_lowering import ReductionLowering
from .cute_reshape import _resolve_dim_block_id
from .dependence import Dependence
from .emitters.memory_access import _matching_block_ids

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch.fx import Node

    from ..inductor_lowering import CodegenState
    from .scan_ops import CuteSerialAxis

_NONE: frozenset[bool] = frozenset()


def is_reduction(node: Node) -> bool:
    """Whether ``node`` folds a dim away: by a sum, an argmax, an ``hl.reduce`` or a
    matmul."""
    return (
        isinstance(node.meta.get("lowering"), ReductionLowering)
        or MATMUL_FACT_ID_META in node.meta
        or node.target
        in (_reduce, torch.ops.aten.argmax.default, torch.ops.aten.argmin.default)
    )


def repeated_sizes(write: Node) -> list[object]:
    """The sizes of the dims along which ``write`` stores one element of its value again
    and again: the row's in ``out[row, :] = value`` with a top-1 ``value``."""
    env = CompileEnvironment.current()
    held = cast("Node", write.args[2]).meta["val"].shape
    stored = SubscriptIndexing.node_shape(write)
    sizes = itertools.zip_longest(reversed(held), reversed(stored), fillvalue=1)
    return [
        to
        for size, to in sizes
        if env.known_equal(size, 1) and not env.known_equal(to, 1)
    ]


class HeldByLanes(Dependence[bool]):
    """The values of which each lane along ``axis`` has one of its own: the elements of
    the row, those of a top-k of it, and what is computed from them."""

    def __init__(self, state: CodegenState, axis: CuteSerialAxis) -> None:
        root = state.codegen.current_root_graph_info
        assert root is not None
        super().__init__(state.codegen.codegen_graphs, [root.graph_id])
        self._state = state
        self._env = CompileEnvironment.current()
        self._block_id = self._env.canonical_block_id(axis.block_id)
        values = ((node, node.meta.get("val")) for node in self._nodes)
        self._along = {
            node
            for node, value in values
            if isinstance(value, torch.Tensor)
            and node.target is not _host_tensor
            and self._goes_along(value.shape)
        }
        self._solve()

    def writes(self, write: Node) -> bool:
        """Whether the lanes run the store or atomic ``write`` for elements of their own."""
        return self._goes_along(SubscriptIndexing.node_shape(write)) or bool(
            self._of((*write.args[1:], *write.kwargs.values()))
        )

    def picked(self, write: Node) -> int | None:
        """``k`` if ``write`` stores what a top-k picks along the lanes: those that hold
        the elements store them.  Not so a top-1 for a whole row."""
        value: object = write.args[2] if write.target is store else None
        while isinstance(value, torch.fx.Node):
            if value.target is torch.ops.aten.topk.default:
                row, k = value.args[:2]
                assert isinstance(row, torch.fx.Node) and isinstance(k, int)
                shape = row.meta["val"]
                block_id = _resolve_dim_block_id(
                    self._state.codegen, shape, shape.ndim - 1
                )
                if (
                    block_id is None
                    or self._env.canonical_block_id(block_id) != self._block_id
                    or (k == 1 and self._goes_along(repeated_sizes(write)))
                ):
                    return None
                return k
            value = value.args[0] if value.args else None
        return None

    def _goes_along(self, sizes: Iterable[object]) -> bool:
        """Whether a dim of one of the ``sizes`` holds the elements of the lanes."""
        return any(
            self._env.canonical_block_id(block_id) == self._block_id
            for size in sizes
            for block_id in _matching_block_ids(self._env, size)
        )

    def _number(
        self, value: torch.SymInt | torch.SymFloat | torch.SymBool
    ) -> frozenset[bool]:
        return _NONE

    def _node(self, node: Node) -> frozenset[bool]:
        if node in self._along:
            return frozenset({True})
        if node.op == "output" or node.target is _host_tensor or is_reduction(node):
            return _NONE
        if node.op == "placeholder":
            return self._input(node)
        source = node.args[0] if node.args else None
        if node.target is operator.getitem and isinstance(source, torch.fx.Node):
            if control_flow_child_graph_ids(source):
                return self._result(source, cast("int", node.args[1]))
        return self._of((*node.args, *node.kwargs.values()))
