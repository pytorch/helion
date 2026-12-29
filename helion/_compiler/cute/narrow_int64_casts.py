"""Compute an int64 index in int32 where a float feeds it and its value fits.

PyTorch indexes with int64, so a kernel that computes where to read writes
``(tile.index * scale).to(torch.int64)``.  ``cvt.s64.f32`` and ``cvt.f32.s64``
run on the fp64 unit.  A GB300 has almost none of it, and the two conversions
then cost a resize more than its loads and stores do; the int32 conversions run
on every lane.

:class:`_Ranges` bounds each value by the tile extents, constants, dtypes and
clamps it comes from.  An int64 value that a float feeds and that fits int32 gets
an int32 twin, computed by the same operations, and the loads, stores and
comparisons that read the value read its twin.  An int64 value that becomes fp32
goes through int32 whatever feeds it.  Outside int32 the two widths differ:
``cvt`` clamps to the range of its result, and maps a NaN to 0 in int32 and to
the least integer in int64.  A bound therefore also says that the value is no
NaN, and a value without one keeps its 64 bits.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node
from torch.fx.node import map_arg

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..compile_environment import CompileEnvironment
from .flat_gather_lane import tile_index_interval

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch.fx.node import Argument

    from ..device_ir import DeviceIR

# The least and the greatest value.  A value that may be a NaN has none.
_Range = tuple[float, float]

_INT32 = torch.iinfo(torch.int32)
_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_CONVERT = torch.ops.prims.convert_element_type.default
_UNCHANGED = frozenset(
    {
        _tracing_ops._new_var,
        view_ops.subscript,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
    }
)
# Results that are exact in int32 when they and their operands fit it.
_ARITHMETIC = _UNCHANGED | {
    torch.ops.aten.abs.default,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.clamp_max.default,
    torch.ops.aten.clamp_min.default,
    torch.ops.aten.maximum.default,
    torch.ops.aten.minimum.default,
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.neg.default,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.where.self,
}
_MASKS = (torch.ops.aten.bitwise_and.Scalar, torch.ops.aten.bitwise_and.Tensor)
_COMPARISONS = frozenset(
    getattr(getattr(torch.ops.aten, name), overload)
    for name in ("eq", "ge", "gt", "le", "lt", "ne")
    for overload in ("Scalar", "Tensor")
)
# Operations whose fp32 result converts an int64 operand on the way in.
_PROMOTING = frozenset(
    {
        _CONVERT,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.sub.Tensor,
    }
)


def _dtype(value: object) -> torch.dtype | None:
    if not isinstance(value, Node):
        return None
    tensor = value.meta.get("val")
    return tensor.dtype if isinstance(tensor, torch.Tensor) else None


class _Ranges:
    """The range of every node of a graph, in graph order."""

    def __init__(self, graph: torch.fx.Graph, device_ir: DeviceIR) -> None:
        self.env = CompileEnvironment.current()
        self.shifted = device_ir.noncanonical_task_origin_block_ids
        self.known: dict[Node, _Range | None] = {}
        for node in graph.nodes:
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor):
                self.known[node] = self._stored(self._result(node), value.dtype)

    def of(self, value: object) -> _Range | None:
        if isinstance(value, Node):
            return self.known.get(value)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return value, value
        return None

    def fits_int32(self, value: object) -> bool:
        bounds = self.of(value)
        return bounds is not None and _INT32.min <= bounds[0] <= bounds[1] <= _INT32.max

    @staticmethod
    def _stored(bounds: _Range | None, dtype: torch.dtype) -> _Range | None:
        """``bounds`` after the rounding or wrapping of a value in ``dtype``."""
        if dtype == torch.bool:
            return 0, 1
        if dtype.is_floating_point:
            info = torch.finfo(dtype)
            if bounds is None:
                return None
            # A quotient is within 2 ulp of the exact one, any other result
            # within one.
            low, high = (
                bound + sign * (4 * abs(bound) * info.eps + info.tiny)
                for bound, sign in zip(bounds, (-1, 1), strict=True)
            )
            return (low, high) if -info.max <= low and high <= info.max else None
        limits = torch.iinfo(dtype)
        if bounds is not None and limits.min <= bounds[0] <= bounds[1] <= limits.max:
            return bounds
        return limits.min, limits.max

    def _result(self, node: Node) -> _Range | None:
        """The range of ``node``, whose operands have its dtype, exactly computed."""
        target = node.target
        dtype = node.meta["val"].dtype
        if target is tile_ops.tile_index:
            # Lanes past the extent compute values that nothing reads.
            return tile_index_interval(self.env, self.shifted, node.meta["val"])
        if target is creation_ops.full:
            fill = self.of(node.args[1])
            if fill is None or dtype.is_floating_point:
                return fill
            return math.trunc(fill[0]), math.trunc(fill[1])
        if target is torch.ops.prims.iota.default:
            length, start = node.args[0], node.kwargs.get("start")
            step = node.kwargs.get("step")
            if not (
                isinstance(length, int)
                and isinstance(start, int)
                and isinstance(step, int)
            ):
                return None
            last = start + (length - 1) * step
            return min(start, last), max(start, last)
        if node.op != "call_function" or not node.args or node.kwargs:
            return None
        ranges = [self.of(arg) for arg in node.args]
        if dtype.is_floating_point:
            # An operand of another dtype, or a number, is rounded to this one.
            ranges = [self._stored(bounds, dtype) for bounds in ranges]
        first = ranges[0]
        if target in _UNCHANGED:
            return first
        if target in _MASKS:
            mask = ranges[1]
            return None if mask is None or mask[0] < 0 else (0, mask[1])
        if target is torch.ops.aten.where.self:
            if ranges[1] is None or ranges[2] is None:
                return None
            return min(ranges[1][0], ranges[2][0]), max(ranges[1][1], ranges[2][1])
        if first is None:
            return None
        low, high = first
        if target is _CONVERT:
            source = node.args[0]
            assert isinstance(source, Node)
            if (
                source.meta["val"].dtype.is_floating_point
                and not dtype.is_floating_point
            ):
                return math.trunc(low), math.trunc(high)
            return first
        if target is torch.ops.aten.neg.default:
            return -high, -low
        if target is torch.ops.aten.abs.default:
            return max(low, -high, 0), max(-low, high)
        if target is torch.ops.aten.floor.default:
            return math.floor(low), math.floor(high)
        if target is torch.ops.aten.ceil.default:
            return math.ceil(low), math.ceil(high)
        if target in (torch.ops.aten.round.default, torch.ops.aten.trunc.default):
            return math.floor(low), math.ceil(high)
        if len(ranges) != 2 or ranges[1] is None:
            return None
        other_low, other_high = ranges[1]
        if target is torch.ops.aten.add.Tensor:
            return low + other_low, high + other_high
        if target is torch.ops.aten.sub.Tensor:
            return low - other_high, high - other_low
        if target is torch.ops.aten.mul.Tensor:
            corners = [a * b for a in first for b in (other_low, other_high)]
            return min(corners), max(corners)
        if target is torch.ops.aten.div.Tensor and not other_low <= 0 <= other_high:
            corners = [a / b for a in first for b in (other_low, other_high)]
            return min(corners), max(corners)
        if target in (torch.ops.aten.clamp_min.default, torch.ops.aten.maximum.default):
            return max(low, other_low), max(high, other_high)
        if target in (torch.ops.aten.clamp_max.default, torch.ops.aten.minimum.default):
            return min(low, other_low), min(high, other_high)
        return None


class _Twins:
    """The int64 values of a graph that int32 arithmetic can compute."""

    def __init__(self, graph: torch.fx.Graph, device_ir: DeviceIR) -> None:
        self.graph = graph
        self.ranges = _Ranges(graph, device_ir)
        self.made: dict[Node, Node] = {}
        # Whether a float feeds the value, for each that can have a twin.
        self.from_float: dict[Node, bool] = {}
        for node in graph.nodes:
            if _dtype(node) == torch.int64 and self.ranges.fits_int32(node):
                sources = self._sources(node)
                if sources is not None:
                    self.from_float[node] = any(sources)

    def _sources(self, node: Node) -> list[bool] | None:
        """Whether a float feeds each operand; None without int32 arithmetic."""
        if node.target is _CONVERT:
            dtype = _dtype(node.args[0])
            # (The range of an int64 result with a float operand is that of the
            # operand, truncated: it fits as well.)
            return None if dtype in (torch.int64, torch.float64) else [dtype in _FLOATS]
        if node.target not in _ARITHMETIC or node.kwargs:
            return None
        return self._operands(node)

    def _operands(self, node: Node) -> list[bool] | None:
        result = []
        for arg in node.args:
            if _dtype(arg) == torch.int64:
                if arg not in self.from_float:
                    return None
                result.append(self.from_float[arg])
            elif isinstance(arg, (Node, int)) and not self.ranges.fits_int32(arg):
                return None
        return result

    def twin(self, value: Argument) -> Argument:
        """``value`` in int32, computed where the int64 one is."""
        if not isinstance(value, Node) or _dtype(value) != torch.int64:
            return value
        pending = [value]
        while pending:
            node = pending[-1]
            wide = (
                [arg for arg in node.args if _dtype(arg) == torch.int64]
                if node.target is not _CONVERT
                else []
            )
            missing = [cast("Node", arg) for arg in wide if arg not in self.made]
            if node not in self.made and missing:
                pending += missing
                continue
            pending.pop()
            if node not in self.made:
                self.made[node] = self._make(node)
        return self.made[value]

    def _make(self, node: Node) -> Node:
        """The twin of ``node``, whose int64 operands have theirs."""
        if node.target is not _CONVERT:
            args = tuple(
                self.made[cast("Node", arg)] if _dtype(arg) == torch.int64 else arg
                for arg in node.args
            )
            return self.insert(node, node.target, args)
        source = node.args[0]
        if _dtype(source) == torch.int32:
            return cast("Node", source)
        return self.insert(node, _CONVERT, (source, torch.int32))

    def insert(self, node: Node, target: object, args: tuple[Argument, ...]) -> Node:
        """``target(*args)`` ahead of ``node``, with the source of ``node``."""
        function = cast("Callable[..., object]", target)
        with self.graph.inserting_before(node):
            result = self.graph.call_function(function, args)
        values = map_arg(args, lambda arg: arg.meta["val"])
        result.meta = {
            **{k: node.meta[k] for k in ("location", "stack_trace") if k in node.meta},
            "val": function(*values),
        }
        return result

    def _float_feeds(self, value: Argument) -> bool:
        return isinstance(value, Node) and self.from_float.get(value, False)

    def read(self, node: Node) -> None:
        """Let ``node`` read twins where they give it the same operands."""
        if node.target in (memory_ops.load, memory_ops.store):
            indices = cast("Sequence[Argument]", node.args[1])
            if any(map(self._float_feeds, indices)):
                twins = [
                    self.twin(index) if self._float_feeds(index) else index
                    for index in indices
                ]
                node.update_arg(1, twins)
        elif node.target in _COMPARISONS:
            operands = self._operands(node)
            if operands is not None and any(operands):
                node.args = tuple(self.twin(arg) for arg in node.args)
        elif node.target in _PROMOTING and _dtype(node) == torch.float32:
            for position, arg in enumerate(node.args):
                if arg in self.from_float:
                    node.update_arg(position, self.twin(arg))
                elif _dtype(arg) == torch.int64 and self.ranges.fits_int32(arg):
                    node.update_arg(
                        position, self.insert(node, _CONVERT, (arg, torch.int32))
                    )


def narrow_int64_casts(device_ir: DeviceIR) -> None:
    """Replace the conversions between fp32 and int64 that the ranges allow."""
    for info in device_ir.graphs:
        graph = info.graph
        if not any(
            {_dtype(node), *map(_dtype, node.all_input_nodes)}
            >= {torch.int64, torch.float32}
            for node in graph.nodes
        ):
            continue
        twins = _Twins(graph, device_ir)
        nodes = list(graph.nodes)
        for node in nodes:
            twins.read(node)
        for node in reversed(nodes):
            if not twins.from_float.get(node):
                continue
            if not node.users:
                graph.erase_node(node)
            elif node.target is _CONVERT:
                # A store of the value, or another reader, wants all 64 bits.
                node.update_arg(0, twins.twin(node))
