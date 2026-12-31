"""What the values of a kernel depend on, read from the traced graphs.

A value depends on what its operands do, and on what decides whether or how often it
is computed, the test of a branch or the length of a loop::

    n = ids[i] * 0
    if c.index == 1:  # which value ``n`` has behind it depends on the index
        n = n + 2

``Dependence`` follows the branches and loops.  What the other operations add is up to
the subclass: whether a value depends on the tile of one loop (``store_order.py``), on
which elements (``loop_lengths.py``), or whether each lane of a thread has one of its own
(``held_by_lanes.py``).
"""

from __future__ import annotations

import collections
import operator
from typing import TYPE_CHECKING
from typing import Generic
from typing import TypeVar
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ..device_ir import IfGraphInfo
from ..device_ir import control_flow_child_graph_ids
from ..rebound_dims import VIEW_TARGETS

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo

T = TypeVar("T")

# Operations whose first argument gives the value; the others are sizes or dims.
SAME_VALUE = frozenset(
    {
        _tracing_ops._new_var,
        _tracing_ops._mask_to,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.unsqueeze.default,
    }
)
# The same values in other dims, in the same order.
RESHAPES = VIEW_TARGETS | {
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
}
# Operations whose second argument is one number for all elements.
FULL = frozenset({creation_ops.full, torch.ops.aten.full.default})
# ``operator.add`` gives the index of an epilogue's piece of a tile.
_ELEMENTWISE = frozenset(
    {
        operator.add,
        _tracing_ops._and,
        _tracing_ops._or,
        _tracing_ops._not,
        _tracing_ops._phi,
        torch.ops.prims.convert_element_type.default,
    }
)


def is_elementwise(target: object) -> bool:
    """Whether the operation ``target`` works on the elements that lie at one position."""
    return target in _ELEMENTWISE or (
        isinstance(target, torch._ops.OpOverload) and torch.Tag.pointwise in target.tags
    )


def long_dims(value: object) -> list[object]:
    """The sizes of the dims of ``value`` that are not one."""
    assert isinstance(value, torch.Tensor)
    sizes = [
        _tracing_ops._val_to_sympy(size) if isinstance(size, torch.SymInt) else size
        for size in value.shape
    ]
    return [size for size in sizes if size != 1]


class Dependence(Generic[T]):
    """What each value in the graphs that ``roots`` run depends on, as a set.

    A subclass gives ``_node`` and ``_number``, and calls ``_solve`` at the end of its
    ``__init__``.
    """

    def __init__(self, graphs: Sequence[GraphInfo], roots: Iterable[int]) -> None:
        self._graphs = {info.graph_id: info for info in reversed(graphs)}
        # The calls that run each graph: reduction rolling copies an ``if`` into each
        # loop that it makes, and all copies run the same branches.
        self._calls: dict[torch.fx.Graph, list[torch.fx.Node]] = (
            collections.defaultdict(list)
        )
        pending = list(roots)
        self._ids = {self._graphs[root].graph: root for root in pending}
        self._nodes: list[torch.fx.Node] = []
        while pending:
            graph = self._graphs[pending.pop()].graph
            self._nodes.extend(graph.nodes)
            for node in graph.nodes:
                for child in control_flow_child_graph_ids(node):
                    inner = self._graphs[child].graph
                    self._calls[inner].append(node)
                    if inner not in self._ids:
                        self._ids[inner] = child
                        pending.append(child)
        self._known: dict[torch.fx.Node, frozenset[T]] = {}

    def _solve(self) -> None:
        """Find the least solution: the value of a loop's variable depends on what the iterations make of it."""
        self._known = dict.fromkeys(self._nodes, frozenset())
        changed = True
        while changed:
            changed = False
            for node in self._nodes:
                found = self._known[node] | self._node(node)
                if found != self._known[node]:
                    self._known[node] = found
                    changed = True

    def _node(self, node: torch.fx.Node) -> frozenset[T]:
        """What the value of ``node`` depends on, by ``_known``."""
        raise NotImplementedError

    def _number(
        self, value: torch.SymInt | torch.SymFloat | torch.SymBool
    ) -> frozenset[T]:
        """What a symbolic number depends on."""
        raise NotImplementedError

    def _of(self, value: object) -> frozenset[T]:
        """What ``value``, an argument of a node, depends on."""
        if isinstance(value, torch.fx.Node):
            return self._known[value]
        if isinstance(value, slice):
            return self._of((value.start, value.stop, value.step))
        if isinstance(value, (list, tuple)):
            return frozenset().union(*map(self._of, value))
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return self._number(value)
        return frozenset()

    def _control(self, call: torch.fx.Node) -> frozenset[T]:
        """The dependence of a branch's test, or of the bounds or condition of a loop."""
        if call.target is _tracing_ops._if:
            return self._of(call.args[0])
        if call.target is _tracing_ops._while_loop:
            return self._outputs(cast("int", call.args[0]))
        return self._of((*call.args[1:3], *call.args[4:]))

    def _outputs(self, graph_id: int, index: int | None = None) -> frozenset[T]:
        """The dependence of output ``index`` of a graph, or of all of them."""
        (output,) = self._graphs[graph_id].graph.find_nodes(op="output")
        values = cast("Sequence[object]", output.args[0])
        return self._of(values if index is None else values[index])

    def _result(self, call: torch.fx.Node, index: int) -> frozenset[T]:
        """The dependence of result ``index`` of a branch or loop: what a side or the last iteration leaves, and which one that is."""
        found = self._control(call)
        if call.target is not _tracing_ops._if:
            body = 1 if call.target is _tracing_ops._while_loop else 0
            return found | self._outputs(cast("int", call.args[body]), index)
        info = self._graphs[cast("int", call.args[1])]
        assert isinstance(info, IfGraphInfo)
        source = info.result_source(call, index)
        if isinstance(source, tuple):
            return found | self._outputs(*source)
        return found | self._of(source)

    def _updates(self, call: torch.fx.Node, initial: object) -> frozenset[T]:
        """The dependence of what the iterations of the loop ``call`` make of ``initial``, a value from ahead of it."""
        body = 1 if call.target is _tracing_ops._while_loop else 0
        return frozenset().union(
            *(
                self._outputs(cast("int", call.args[body]), cast("int", user.args[1]))
                for user in call.users
                if user.target is operator.getitem
                and any(
                    phi.target is _tracing_ops._phi and phi.args[0] is initial
                    for phi in user.users
                )
            )
        )

    def _outer(self, call: torch.fx.Node, node: torch.fx.Node) -> object:
        """What ``call`` hands over for ``node``, an input of a graph that it runs."""
        position = list(node.graph.find_nodes(op="placeholder")).index(node)
        if call.target is _tracing_ops._while_loop:
            slot = 2
        elif call.target is _tracing_ops._if and self._ids[node.graph] == call.args[2]:
            slot = 4
        else:
            slot = 3
        return cast("Sequence[object]", call.args[slot])[position]

    def _input(self, node: torch.fx.Node) -> frozenset[T]:
        """The dependence of an input of a graph: of what the calls hand over, and of what the iterations of a loop make of it."""
        found: frozenset[T] = frozenset()
        for call in self._calls[node.graph]:
            outer = self._outer(call, node)
            found |= self._of(outer)
            if call.target is not _tracing_ops._if:
                found |= self._updates(call, outer)
        return found
