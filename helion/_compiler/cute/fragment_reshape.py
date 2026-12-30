"""Logical factors of a reshape of a rectangular fragment.

The trace has the same width for a literal eight and for the size of a
six-column load. Only the typed call distinguishes those requests. Neither
the shape of the destination nor the other input of a dot determines them.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from ... import exc
from ...language import _tracing_ops
from ...language import creation_ops
from ..ast_extension import ExtendedAST
from ..device_ir import IfGraphInfo
from ..device_ir import control_flow_calls
from ..type_info import CallableType
from ..type_info import LiteralType
from ..type_info import SequenceType
from ..type_info import SymIntType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ..variable_origin import AttributeOrigin
from ..variable_origin import DeviceOrigin
from ..variable_origin import GetItemOrigin

if TYPE_CHECKING:
    from ..device_ir import GraphInfo
    from ..source_location import SourceLocation
    from ..type_info import TypeInfo
    from ..variable_origin import Origin


RESHAPES = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)


def _type(expr: ast.expr) -> TypeInfo | None:
    return expr._type_info if isinstance(expr, ExtendedAST) else None


class PhysicalViewRequired(exc.Base):
    """Regenerate the kernel without changing the layout at this site."""

    def __init__(self, site: SourceLocation) -> None:
        super().__init__(site)
        self.site = site


def _value_inputs(graphs: list[GraphInfo]) -> dict[Node, list[Node]]:
    """Follow individual captures, results and loop carries across calls."""
    inputs = {
        n: n.all_input_nodes for g in graphs for n in g.graph.nodes if n.op != "output"
    }
    by_id = {g.graph_id: g for g in graphs}
    for info in graphs:
        for call in control_flow_calls(info.graph):
            # The captures do not meet simply because they enter one call.
            inputs[call] = []
            if call.target is _tracing_ops._if:
                slots = ((1, 3), (2, 4))
                then = cast("IfGraphInfo", by_id[cast("int", call.args[1])])
                outputs = then.result_nodes(call, by_id.__getitem__)
            else:
                is_while = call.target is _tracing_ops._while_loop
                slots = ((0, 2), (1, 2)) if is_while else ((0, 3),)
                body = by_id[cast("int", call.args[1 if is_while else 0])]
                outputs = cast("list[object]", body.graph.output_node().args[0])
            carries: dict[Node, list[Node]] = defaultdict(list)
            for item in call.users:
                if item.target is not operator.getitem:
                    continue
                result = outputs[cast("int", item.args[1])]
                inputs[item] = [result] if isinstance(result, Node) else []
                if call.target is _tracing_ops._if:
                    continue
                for phi in item.users:
                    if phi.target is _tracing_ops._phi and phi.args[1] is item:
                        carries[cast("Node", phi.args[0])].append(item)
            for graph_slot, arg_slot in slots:
                graph = by_id[cast("int", call.args[graph_slot])].graph
                captures = cast("list[Node]", call.args[arg_slot])
                params = graph.find_nodes(op="placeholder")
                for param, source in zip(params, captures, strict=True):
                    inputs[param] = [source, *carries[source]]
    return inputs


def physical_view_users(
    graphs: list[GraphInfo], views: list[Node], pending: list[Node]
) -> set[Node]:
    """Keep connected views in one coordinate system.

    Walk forward from views, then both ways inside that set. This includes
    both operands of a dot and the input of a later opaque view, without
    changing another use of the same original load.
    """
    inputs = _value_inputs(graphs)
    users: dict[Node, list[Node]] = defaultdict(list)
    for target, sources in inputs.items():
        for source in sources:
            users[source].append(target)
    dependent: set[Node] = set()
    while views:
        node = views.pop()
        if node not in dependent:
            dependent.add(node)
            views.extend(users[node])
    physical = set()
    while pending:
        node = pending.pop()
        if node in dependent and node not in physical:
            physical.add(node)
            pending.extend(inputs[node])
            pending.extend(users[node])
    return physical


class ReshapeArguments:
    def __init__(self, body: list[ast.stmt]) -> None:
        # Rewrites can copy locations. Never pick one of several definitions.
        self.sites: dict[SourceLocation, ast.expr | None] = {}
        for stmt in body:
            for expr in ast.walk(stmt):
                if isinstance(expr, ast.expr) and isinstance(expr, ExtendedAST):
                    loc = expr._location
                    self.sites[loc] = None if loc in self.sites else expr

    def _site(self, origin: Origin) -> ast.expr | None:
        if isinstance(origin, DeviceOrigin):
            return self.sites.get(origin.location)
        return None

    def _constant(self, info: TypeInfo | None) -> int | None:
        if not isinstance(info, LiteralType) or type(info.value) is not int:
            return None
        expr = self._site(info.origin)
        if info.origin.is_host() or isinstance(expr, ast.Constant):
            return info.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.operand, ast.Constant):
            return info.value
        return None

    def _indexed_extent(self, origin: Origin, dim: int) -> int | None:
        """Read a Cartesian range length even if the load is dead in FX."""
        expr = self._site(origin)
        if not isinstance(expr, ast.Subscript) or not isinstance(
            result := _type(expr), TensorType
        ):
            return None
        index = _type(expr.slice)
        if isinstance(index, SequenceType) and not index.contents_exact:
            return None
        items = index.element_types if isinstance(index, SequenceType) else (index,)
        axes = []
        for item in items:
            if isinstance(item, TensorType) and item.fake_value.ndim == 1:
                axes.append(item)
            elif not isinstance(item, SymIntType) and self._constant(item) is None:
                return None
        if len(axes) != result.fake_value.ndim or not -len(axes) <= dim < len(axes):
            return None
        # A gathered index or a factory may itself be padded. Its typed
        # length is a capacity. Use only the actual argument of arange.
        call = self._site(axes[dim].origin)
        if (
            isinstance(call, ast.Call)
            and isinstance(fn := _type(call.func), CallableType)
            and (fn.value is creation_ops.arange or fn.value is torch.arange)
            and len(call.args) == 1
            and all(kw.arg in ("dtype", "device") for kw in call.keywords)
        ):
            return self._constant(_type(call.args[0]))
        return None

    def call(self, node: Node) -> tuple[TensorType, list[ast.expr]] | None:
        """The input and shape arguments of a direct reshape or view."""
        site = self.sites.get(node.meta["location"])
        if not isinstance(site, ast.Call):
            return None
        callee = _type(site.func)
        if isinstance(callee, TensorAttributeType) and callee.attr() in (
            "view",
            "reshape",
        ):
            tensor, args = callee.tensor, site.args
        elif (
            isinstance(callee, CallableType)
            and callee.value is torch.reshape
            and site.args
            and isinstance(first := _type(site.args[0]), TensorType)
        ):
            tensor, args = first, site.args[1:]
        else:
            return None
        if not args:
            args = [kw.value for kw in site.keywords if kw.arg in ("shape", "size")]
        return tensor, args

    def _arguments(
        self, node: Node, live: tuple[int | str, ...] | None
    ) -> list[int | None] | None:
        call = self.call(node)
        if call is None:
            return None
        tensor, args = call

        def extent(origin: Origin, dim: int, physical: int) -> int | None:
            if origin.is_host():
                return physical
            if origin != tensor.origin:
                return self._indexed_extent(origin, dim)
            if live is None or not -len(live) <= dim < len(live):
                return None
            length = live[dim]
            return length if isinstance(length, int) else None

        def factor(info: TypeInfo | None) -> int | None:
            if not isinstance(info, LiteralType) or type(info.value) is not int:
                return None
            origin = info.origin
            if isinstance(origin, GetItemOrigin) and isinstance(origin.key, int):
                base = origin.value
                if isinstance(base, AttributeOrigin) and base.key == "shape":
                    return extent(base.value, origin.key, info.value)
            expr = self._site(origin)
            if (
                isinstance(expr, ast.Call)
                and isinstance(attr := _type(expr.func), TensorAttributeType)
                and attr.attr() == "size"
            ):
                axes = expr.args or [
                    kw.value for kw in expr.keywords if kw.arg == "dim"
                ]
                if (
                    len(axes) == 1
                    and (dim := self._constant(_type(axes[0]))) is not None
                ):
                    return extent(attr.tensor.origin, dim, info.value)
            return self._constant(info)

        arguments: list[TypeInfo | None] = []
        for arg in args:
            info = _type(arg.value if isinstance(arg, ast.Starred) else arg)
            if isinstance(info, SequenceType) and info.contents_exact:
                arguments.extend(info.element_types)
            else:
                arguments.append(info)
        traced = node.meta["val"].shape
        if len(arguments) != len(traced):
            return None
        # A fixed width equal to a tile size can trace as the tile symbol.
        # Its consumers will apply the tile's tail mask to that axis, so
        # they cannot use a view that moves the tail elsewhere.
        for arg_type, size in zip(arguments, traced, strict=True):
            if (
                isinstance(arg_type, LiteralType)
                and type(arg_type.value) is int
                and arg_type.value != -1
                and (not isinstance(size, int) or arg_type.value != size)
            ):
                return None
        factors = [factor(arg_type) for arg_type in arguments]
        return factors if sum(f in (None, -1) for f in factors) <= 1 else None

    def shape(
        self,
        node: Node,
        shape: tuple[int, ...],
        live: tuple[int | str, ...] | None,
        source: tuple[int, ...],
    ) -> tuple[int | str, ...] | None:
        """Solve for one factor from the live element count, within capacity."""
        factors = self._arguments(node, live)
        # A fully specified physical view maps every lane, including the
        # padding of a partial tile. Keep its original coordinate recipe.
        if factors == list(shape):
            return shape
        if factors is None or live is None:
            return None
        target: list[int | str] = list(shape)
        unknown = None
        divisor = 1
        for i, size in enumerate(factors):
            if size is None or size == -1:
                unknown = i
            elif 0 < size <= shape[i]:
                target[i] = size
                divisor *= size
            else:
                return None
        count = math.prod(s for s in live if isinstance(s, int))
        tiles = [s for s in live if isinstance(s, str)]
        if unknown is None:
            return tuple(target) if not tiles and divisor == count else None
        maximum = math.prod(
            size if isinstance(size, int) else capacity
            for size, capacity in zip(live, source, strict=True)
        )
        if maximum > shape[unknown] * divisor:
            return None
        if tiles:
            elements = " * ".join([str(count), *(f"({tile})" for tile in tiles)])
            # Preserve the prefix bound in the same form as a tile load.
            # A second view can then use the proof after a permutation.
            target[unknown] = f"min({shape[unknown]}, ({elements}) // {divisor})"
        elif count % divisor:
            return None
        else:
            target[unknown] = count // divisor
        return tuple(target)
