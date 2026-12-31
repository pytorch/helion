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
from typing import NamedTuple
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
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import TypeAlias

    import sympy

    from ..device_ir import GraphInfo
    from ..source_location import SourceLocation
    from ..type_info import TypeInfo
    from ..variable_origin import Origin

    LogicalShape: TypeAlias = tuple[sympy.Expr, ...]
    # A length is an expression where it depends on the tile.
    Length: TypeAlias = int | str
    LengthsAt: TypeAlias = Callable[[SourceLocation], tuple[Length | None, ...] | None]
    Extent: TypeAlias = Callable[[Origin, int, int | None], Length | None]


RESHAPES = (
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
)
# The operations that lay the elements of an axis out again behind its padding.
LAYOUTS = (*RESHAPES, torch.ops.aten.repeat.default)


def _type(expr: ast.expr) -> TypeInfo | None:
    return expr._type_info if isinstance(expr, ExtendedAST) else None


class PhysicalViewRequired(exc.Base):
    """Regenerate the kernel without changing the layout at this site."""

    def __init__(self, site: SourceLocation) -> None:
        super().__init__(site)
        self.site = site


def value_inputs(graphs: list[GraphInfo]) -> dict[Node, list[Node]]:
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
                    # (A rolled reduction can copy a call: the graph has two then.)
                    inputs[param] = [*inputs[param], source, *carries[source]]
    return inputs


def crossing_shapes(
    graphs: list[GraphInfo],
    proved: dict[Node, LogicalShape],
    infer: Callable[[Node, dict[Node, LogicalShape]], LogicalShape | None],
    reshaped: Callable[
        [Node, LogicalShape, dict[Node, LogicalShape]], LogicalShape | None
    ],
) -> dict[Node, LogicalShape]:
    """``proved``, with the logical shapes of what enters or leaves a loop or a branch.

    Such a value has one source or several: the value that is captured, the one that
    an iteration hands to the next, the results of both arms. It takes the shape of a
    source that has one, and loses it again where another source has none or a
    different one, until all of them agree. A reshape or a repeat that is still to be
    emitted has the shape that it will get (``reshaped``).
    """
    known = dict(proved)

    def arriving(node: Node, source: Node) -> LogicalShape | None:
        shape = infer(source, known)
        if shape is None or node.target not in LAYOUTS:
            return shape
        return reshaped(node, shape, known)

    crossing = {
        # (The sizes of a view can be nodes as well.)
        node: sources[:1] if node.target in LAYOUTS else sources
        for node, sources in value_inputs(graphs).items()
        if sources
        and node not in proved
        and (
            node.target is _tracing_ops._phi
            or node.target in LAYOUTS
            or sources != node.all_input_nodes
        )
    }
    before = -1
    while before != len(known):
        before = len(known)
        for node, sources in crossing.items():
            for source in () if node in known else sources:
                # (A captured scalar has the shape ``()``.)
                if (shape := arriving(node, source)) is not None:
                    known[node] = shape
                    break
    before = -1
    while before != len(known):
        before = len(known)
        for node, sources in crossing.items():
            if node in known and any(
                arriving(node, source) != known[node] for source in sources
            ):
                del known[node]
    return known


def physical_view_users(
    graphs: list[GraphInfo], views: list[Node], pending: list[Node]
) -> set[Node]:
    """Keep connected views in one coordinate system.

    Walk forward from views, then both ways inside that set. This includes
    both operands of a dot and the input of a later opaque view, without
    changing another use of the same original load.
    """
    inputs = value_inputs(graphs)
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


_ARITHMETIC = (
    (ast.Add, operator.add),
    (ast.Sub, operator.sub),
    (ast.Mult, operator.mul),
    (ast.FloorDiv, operator.floordiv),
    (ast.Mod, operator.mod),
)
# The functions that lay a tensor out again, by the name of the method.
_FUNCTIONS = (
    (torch.reshape, "reshape"),
    (torch.flatten, "flatten"),
    (torch.ravel, "ravel"),
    (torch.unflatten, "unflatten"),
    (torch.repeat_interleave, "repeat_interleave"),
)


class ReshapeCall(NamedTuple):
    """A call that gives the ``dims`` of ``tensor`` the ``sizes``, or those of another
    tensor. The other dims stay. Without sizes the dims become one."""

    tensor: TensorType | None
    dims: range
    sizes: list[ast.expr] | TensorType | None


def evaluated(text: str, names: Mapping[str, int]) -> int | None:
    """The value of a length for some values of the names in it."""

    def value(node: ast.expr) -> int | None:
        match node:
            case ast.Constant(value=int() as number):
                return number
            case ast.Name(id=name):
                return names.get(name)
            case ast.Call(func=ast.Name(id="min"), args=args):
                operands = [value(arg) for arg in args]
                return None if None in operands else min(cast("list[int]", operands))
            case ast.BinOp(left=left, op=op, right=right):
                return _applied(op, value(left), value(right))
        return None

    return value(ast.parse(text, mode="eval").body)


def _applied(op: ast.operator, left: int | None, right: int | None) -> int | None:
    apply = next((fn for kind, fn in _ARITHMETIC if isinstance(op, kind)), None)
    if apply is None or left is None or right is None:
        return None
    if right == 0 and apply in (operator.floordiv, operator.mod):
        return None
    return apply(left, right)


def element_count(lengths: Sequence[Length]) -> Length:
    """The number of elements in the lanes that are live."""
    count = math.prod(size for size in lengths if isinstance(size, int))
    tiles = [f"({size})" for size in lengths if isinstance(size, str)]
    return " * ".join([str(count), *tiles]) if tiles else count


class ReshapeArguments:
    def __init__(
        self, body: list[ast.stmt], tile_values: Callable[[str], set[int] | None]
    ) -> None:
        # The values of an expression in all tiles of the loops around it.
        self.tile_values = tile_values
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

    def _size_of(self, origin: Origin) -> tuple[Origin, int] | None:
        """The tensor and its dim whose size the kernel's text reads."""
        if isinstance(origin, GetItemOrigin):
            if (
                isinstance(origin.key, int)
                and isinstance(base := origin.value, AttributeOrigin)
                and base.key == "shape"
            ):
                return base.value, origin.key
            return None
        match self._site(origin):
            case ast.Call(func=func, args=args, keywords=keywords):
                size = _type(func)
                axes = args or [kw.value for kw in keywords if kw.arg == "dim"]
                if (
                    isinstance(size, TensorAttributeType)
                    and size.attr() == "size"
                    and len(axes) == 1
                    and (dim := self._constant(_type(axes[0]))) is not None
                ):
                    return size.tensor.origin, dim
        return None

    def _constant(
        self, info: TypeInfo | None, extent: Extent | None = None
    ) -> int | None:
        """The number that the kernel's text gives. With ``extent`` it can be computed
        from the sizes of tensors too: they have the live lengths then."""
        if not isinstance(info, LiteralType) or type(info.value) is not int:
            return None
        origin = info.origin
        if origin.is_host():
            return info.value
        match self._site(origin):
            case ast.Constant():
                return info.value
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                number = self._constant(_type(operand), extent)
                return None if number is None else -number
            case ast.BinOp(left=left, op=op, right=right):
                a, b = (self._constant(_type(side), extent) for side in (left, right))
                return _applied(op, a, b)
        read = self._size_of(origin) if extent is not None else None
        size = extent(*read, info.value) if extent and read else None
        return size if isinstance(size, int) else None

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

    def call(self, node: Node) -> ReshapeCall | None:
        """The arguments of a direct reshape. A helper can hide them."""
        if len(cast("list[object]", node.args[1])) == 1:
            # Whoever makes the call, the only axis takes all elements.
            source = cast("Node", node.args[0]).meta["val"]
            return ReshapeCall(None, range(source.ndim), None)
        site = self.sites.get(node.meta["location"])
        if not isinstance(site, ast.Call):
            return None
        callee = _type(site.func)
        args = [*site.args]
        named = {kw.arg: kw.value for kw in site.keywords}
        name: str | None = None
        tensor: TypeInfo | None = None
        if isinstance(callee, TensorAttributeType):
            name, tensor = callee.attr(), callee.tensor
        elif isinstance(callee, CallableType):
            name = next((n for fn, n in _FUNCTIONS if callee.value is fn), None)
            first = args.pop(0) if args else named.get("input")
            tensor = None if first is None else _type(first)
        if not isinstance(tensor, TensorType):
            return None
        rank = tensor.fake_value.ndim

        def dim(position: int, key: str, default: int | None) -> int | None:
            expr = args[position] if position < len(args) else named.get(key)
            value = default if expr is None else self._constant(_type(expr))
            return None if value is None or not rank else value % rank

        match name:
            case "view" | "reshape":
                sizes = args or [named[k] for k in ("shape", "size") if k in named]
                return ReshapeCall(tensor, range(rank), sizes)
            case "view_as" | "reshape_as":
                other = args[0] if args else named.get("other")
                like = None if other is None else _type(other)
                if isinstance(like, TensorType):
                    return ReshapeCall(tensor, range(rank), like)
            case "flatten" | "ravel":
                start, end = dim(0, "start_dim", 0), dim(1, "end_dim", -1)
                if start is not None and end is not None:
                    return ReshapeCall(tensor, range(start, end + 1), None)
            case "repeat_interleave":
                # The copies are a dim behind that of the elements at first.
                start = dim(1, "dim", None)
                if start is not None:
                    return ReshapeCall(None, range(start, start + 2), None)
            case "unflatten":
                start = dim(0, "dim", None)
                sizes = args[1:] or [named[k] for k in ("sizes",) if k in named]
                if start is not None:
                    return ReshapeCall(tensor, range(start, start + 1), sizes)
        return None

    def _factors(
        self,
        call: ReshapeCall,
        traced: Sequence[int | torch.SymInt],
        live: tuple[Length, ...] | None,
        lengths: LengthsAt,
    ) -> list[Length | None] | None:
        tensor = call.tensor
        if call.sizes is None or tensor is None:
            return [-1]

        def extent(origin: Origin, dim: int, physical: int | None) -> Length | None:
            if origin.is_host():
                return physical
            if origin == tensor.origin:
                sizes = live
            elif isinstance(origin, AttributeOrigin) and origin.key == "T":
                return extent(origin.value, -1 - dim, physical)
            elif (length := self._indexed_extent(origin, dim)) is not None:
                return length
            else:
                # Nothing is known of a definition that a rewrite copied.
                unique = self._site(origin) is not None
                sizes = (
                    lengths(cast("DeviceOrigin", origin).location) if unique else None
                )
            if sizes is None or not -len(sizes) <= dim < len(sizes):
                return None
            return sizes[dim]

        def length(info: TypeInfo | None) -> Length | None:
            if isinstance(info, SymIntType):
                read = self._size_of(info.origin)
                return extent(*read, None) if read is not None else None
            return self._constant(info, extent)

        if isinstance(call.sizes, TensorType):
            origin = call.sizes.origin
            result = [
                extent(origin, i, size if isinstance(size, int) else None)
                for i, size in enumerate(traced)
            ]
            return result if result.count(None) <= 1 else None

        arguments: list[TypeInfo | None] = []
        for arg in call.sizes:
            info = _type(arg.value if isinstance(arg, ast.Starred) else arg)
            if isinstance(info, SequenceType) and info.contents_exact:
                arguments.extend(info.element_types)
            else:
                arguments.append(info)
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
        factors = [length(arg_type) for arg_type in arguments]
        return factors if sum(f in (None, -1) for f in factors) <= 1 else None

    def shape(
        self,
        node: Node,
        shape: tuple[int, ...],
        live: tuple[Length, ...] | None,
        source: tuple[int, ...],
        lengths: LengthsAt,
    ) -> tuple[Length, ...] | None:
        """The live lengths of the reshaped value. One of its new sizes can be open: it
        follows from the number of live elements, within the capacity. ``lengths`` has
        those of the tensor that an expression makes, by its location."""
        call = self.call(node)
        if call is None:
            return None
        first, after = call.dims.start, len(source) - call.dims.stop
        end = len(shape) - after
        traced = node.meta["val"].shape[first:end]
        factors = self._factors(call, traced, live, lengths)
        if factors is None:
            return None
        if live is not None:
            solved = self._solve(
                factors,
                shape[first:end],
                live[first : call.dims.stop],
                source[first : call.dims.stop],
            )
            if solved is not None:
                return (*live[:first], *solved, *live[call.dims.stop :])
        # A fully specified physical view maps every lane, including the
        # padding of a partial tile. Keep its original coordinate recipe.
        if factors == list(shape[first:end]):
            return shape
        # With padding behind the last row alone, the lanes in order are the
        # elements in order.
        in_order = live is not None and live[1:] == source[1:] and first == 0
        return shape if in_order and factors[1:] == list(shape[1:end]) else None

    def _solve(
        self,
        factors: list[Length | None],
        shape: tuple[int, ...],
        live: tuple[Length, ...],
        source: tuple[int, ...],
    ) -> tuple[Length, ...] | None:
        target: list[Length] = list(shape)
        known: list[Length] = []
        unknown = None
        for i, size in enumerate(factors):
            if size is None or size == -1:
                unknown = i
            elif isinstance(size, str) or 0 < size <= shape[i]:
                target[i] = size
                known.append(size)
            else:
                return None
        elements, divisor = element_count(live), element_count(known)
        if unknown is None:
            left = self.tile_values(f"({elements}) - ({divisor})")
            return tuple(target) if left == {0} else None
        # (A partial tile may not split evenly: nine rows leave the second tile of
        # eight one element, and half a pair.)
        counts = self.tile_values(f"({elements}) // ({divisor})")
        count = math.prod(size for size in live if isinstance(size, int))
        if counts is not None:
            left = self.tile_values(f"({elements}) % ({divisor})")
            if left != {0} or max(counts) > shape[unknown]:
                return None
        else:
            # The range of the loop is not known. Each row of a tile has to split.
            most = math.prod(
                size if isinstance(size, int) else capacity
                for size, capacity in zip(live, source, strict=True)
            )
            if (
                isinstance(divisor, str)
                or count % divisor
                or most > shape[unknown] * divisor
            ):
                return None
        tiles = [size for size in live if isinstance(size, str)]
        if (
            len(tiles) == 1
            and divisor == count
            and tiles[0].startswith(f"min({shape[unknown]}, ")
        ):
            # The rows of the tile itself.
            target[unknown] = tiles[0]
        elif counts is not None and len(counts) == 1:
            target[unknown] = counts.pop()
        else:
            # Preserve the prefix bound in the same form as a tile load.
            # A second view can then use the proof after a permutation.
            rows = elements if divisor == 1 else f"({elements}) // ({divisor})"
            target[unknown] = f"min({shape[unknown]}, {rows})"
        return tuple(target)
