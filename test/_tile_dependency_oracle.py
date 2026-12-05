"""A test oracle for tile dependency analysis (enumeration lives only here).

At one concrete instance (sizes at their hints or at a runtime binding's
values, block sizes from a config) it evaluates each memory access's own FX
index graph for every task, giving the BYTES the task touches: element
``(storage_offset + sum(index * stride)) * itemsize`` covers ``itemsize``
bytes, with the runtime strides of the tensors the kernel actually receives.
It then checks the compiler against that truth:

- ``unsound``: a consumer task's relation (``items_by_key``) misses a producer
  task whose bytes it overlaps (``keys_by_item`` likewise, transposed);
- ``unpaired``: the keys are not the converse of the items;
- ``must``: a region the compiler calls exact (``AllocationRegion``) differs
  from the union of the root's footprints;
- ``missing_edge``: two roots touch common bytes of an allocation (one of them
  writing) with no dependency path ordering them.

Values the evaluator does not model raise ``Skip`` (the check is then
reported as skipped, never as passing).  Explicit masks are not evaluated: the
truth is the masked access's tile, a superset.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable

import numpy as np
import sympy
import torch
from torch.utils._sympy.functions import CeilDiv
from torch.utils._sympy.functions import CleanDiv
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Mod
from torch.utils._sympy.functions import ModularIndexing
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import Where

from helion._compiler import tile_dependency as td
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.device_ir import _root_phases
from helion._compiler.host_function import HostFunction

if TYPE_CHECKING:
    import helion

_MAX_TASKS = 1 << 16


class Skip(Exception):
    """No truth at this instance (a value the oracle does not model)."""


class _DataDependent(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Finding:
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}"


@dataclasses.dataclass
class Report:
    findings: list[Finding] = dataclasses.field(default_factory=list)
    relations: int = 0
    regions: int = 0
    edges: int = 0
    skipped: list[str] = dataclasses.field(default_factory=list)

    def kinds(self) -> set[str]:
        return {finding.kind for finding in self.findings}

    def assert_sound(self, *, allow: tuple[str, ...] = (), skips: int = 0) -> None:
        bad = [str(f) for f in self.findings if f.kind not in allow]
        assert not bad, "\n".join(bad)
        assert len(self.skipped) <= skips, "\n".join(self.skipped)


# ------------------------------------------------------------------- values


def evaluate(expression: object, env: dict[sympy.Symbol, Any]) -> Any:
    """An integer expression over numpy coordinate arrays, floor semantics."""
    expression = sympy.sympify(expression)
    if expression.is_Integer:
        return int(expression)
    if expression.is_Symbol:
        if expression not in env:
            raise Skip(f"no value for {expression}")
        return env[expression]
    func = expression.func
    if func in (sympy.floor, sympy.ceiling):
        numerator, denominator = sympy.fraction(sympy.together(expression.args[0]))
        n, d = evaluate(numerator, env), evaluate(denominator, env)
        return np.floor_divide(n, d) if func is sympy.floor else -np.floor_divide(-n, d)
    if expression.is_Rational:
        raise Skip(f"rational {expression}")
    args = [evaluate(argument, env) for argument in expression.args]
    if func is sympy.Add:
        return sum(args[1:], args[0])
    if func is sympy.Mul:
        return math.prod(args[1:], start=args[0])
    if func is sympy.Pow and isinstance(args[1], int) and args[1] >= 0:
        return args[0] ** args[1]
    if func in (FloorDiv, CleanDiv):
        return np.floor_divide(args[0], args[1])
    if func is CeilDiv:
        return -np.floor_divide(-args[0], args[1])
    if func in (PythonMod, Mod, sympy.Mod):
        return np.mod(args[0], args[1])
    if func is ModularIndexing:
        return np.mod(np.floor_divide(args[0], args[1]), args[2])
    if func is Where:
        return np.where(args[0], args[1], args[2])
    if func in (sympy.Min, sympy.Max):
        reduce = np.minimum if func is sympy.Min else np.maximum
        result = args[0]
        for argument in args[1:]:
            result = reduce(result, argument)
        return result
    if func is sympy.Abs:
        return np.abs(args[0])
    raise Skip(f"expression head {func.__name__}")


def instance_values(
    bound: Any, runtime_args: tuple[object, ...] | None = None
) -> tuple[dict[sympy.Symbol, int], dict[str, torch.Tensor]]:
    """Every size symbol's value and the runtime tensor of each argument name.

    Hints are the binding's example; ``runtime_args`` (a call the binding may
    serve, e.g. an expanded view under dynamic shapes) overrides the symbols
    its fake arguments' sizes are and supplies the arguments' real layouts.
    """
    env = bound.env
    hints = {}
    shape_env = env.shape_env
    values = (
        shape_env.backed_var_to_val
        if hasattr(shape_env, "backed_var_to_val")
        else shape_env.var_to_val
    )
    for symbol, value in values.items():
        try:
            hints[symbol] = int(value)
        except TypeError:
            continue
    names = list(inspect.signature(bound.kernel.fn).parameters)
    runtime: dict[str, torch.Tensor] = {}
    for name, fake, arg in zip(
        names, bound.fake_args, runtime_args or (), strict=False
    ):
        if not isinstance(arg, torch.Tensor) or not isinstance(fake, torch.Tensor):
            continue
        runtime[name] = arg
        for fake_size, size in zip(fake.size(), arg.size(), strict=True):
            if isinstance(fake_size, torch.SymInt):
                expression = fake_size._sympy_()
                if expression.is_Symbol:
                    hints[expression] = int(size)
    return hints, runtime


def integer(value: object, hints: dict[sympy.Symbol, int]) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        value = value._sympy_()
    result = evaluate(value, hints)
    if not isinstance(result, (int, np.integer)):
        raise Skip(f"{value} is no integer")
    return int(result)


@dataclasses.dataclass(frozen=True)
class Points:
    """Every task of a coordinate domain at the instance, row-major over its axes."""

    axes: tuple[int, ...]
    coordinates: dict[int, np.ndarray]
    count: int
    block_sizes: dict[int, int]

    @staticmethod
    def of(domain: td.CoordinateDomain, hints: dict[sympy.Symbol, int]) -> Points:
        counts = [integer(count, hints) for _axis, count in domain.axis_counts_items]
        total = math.prod(counts)
        if total > _MAX_TASKS:
            raise Skip(f"a domain of {total} tasks")
        grids = np.meshgrid(
            *(np.arange(c, dtype=np.int64) for c in counts), indexing="ij"
        )
        return Points(
            tuple(domain.axis_order),
            {
                axis: grid.reshape(-1)
                for axis, grid in zip(domain.axis_order, grids, strict=True)
            },
            total,
            {axis: int(block) for axis, block in domain.block_sizes_items},
        )

    def symbols(self) -> dict[sympy.Symbol, np.ndarray]:
        return {
            td.coordinate_axis_symbol(axis): values
            for axis, values in self.coordinates.items()
        }


def relation_matrix(
    relation: td.CoordinateRelation,
    source: Points,
    target: Points,
    hints: dict[sympy.Symbol, int],
) -> np.ndarray:
    """[source tasks, target tasks]: the pairs a CoordinateRelation holds."""
    env: dict[sympy.Symbol, Any] = {**hints, **source.symbols()}
    result = np.zeros((source.count, target.count), bool)
    for piece in relation.pieces:
        guard = np.ones(source.count, bool)
        for axis, begin, end, step in piece.source_bounds_items:
            values = source.coordinates.get(axis, np.zeros(source.count, np.int64))
            lower = evaluate(begin, env)
            guard &= (values >= lower) & (values < evaluate(end, env))
            guard &= (values - lower) % step == 0
        pairs = np.broadcast_to(guard[:, None], result.shape).copy()
        for axis, begin, end, step in piece.target_ranges:
            values = target.coordinates.get(axis, np.zeros(target.count, np.int64))
            lower = np.broadcast_to(np.asarray(evaluate(begin, env)), (source.count,))
            upper = np.broadcast_to(np.asarray(evaluate(end, env)), (source.count,))
            pairs &= (values[None, :] >= lower[:, None]) & (
                values[None, :] < upper[:, None]
            )
            if step != 1:
                pairs &= (values[None, :] - lower[:, None]) % step == 0
        result |= pairs
    return result


# ------------------------------------------------------------------- footprints


@dataclasses.dataclass
class _Value:
    """One value per task: ``values`` of shape (tasks, *shape); ``mask`` the
    lanes inside their loops (None: all)."""

    values: np.ndarray
    mask: np.ndarray | None = None


def _aligned(array: np.ndarray, rank: int) -> np.ndarray:
    """Unit dims after the task axis so the trailing dims right-align."""
    extra = rank - (array.ndim - 1)
    if extra <= 0:
        return array
    return array.reshape(array.shape[0], *([1] * extra), *array.shape[1:])


def _combine(function: Callable[..., np.ndarray], *operands: _Value) -> _Value:
    rank = max(operand.values.ndim for operand in operands) - 1
    values = function(*(_aligned(operand.values, rank) for operand in operands))
    mask = None
    for operand in operands:
        if operand.mask is not None:
            part = _aligned(operand.mask, rank)
            mask = part if mask is None else mask & part
    return _Value(values, mask)


_ATEN = torch.ops.aten
_BINARY: dict[object, Callable[..., np.ndarray]] = {
    _ATEN.add.Tensor: np.add,
    _ATEN.add.Scalar: np.add,
    _ATEN.sub.Tensor: np.subtract,
    _ATEN.sub.Scalar: np.subtract,
    _ATEN.mul.Tensor: np.multiply,
    _ATEN.mul.Scalar: np.multiply,
    _ATEN.floor_divide.default: np.floor_divide,
    _ATEN.floor_divide.Scalar: np.floor_divide,
    _ATEN.remainder.Scalar: np.mod,
    _ATEN.remainder.Tensor: np.mod,
    _ATEN.minimum.default: np.minimum,
    _ATEN.maximum.default: np.maximum,
    _ATEN.bitwise_and.Tensor: np.bitwise_and,
    _ATEN.bitwise_and.Scalar: np.bitwise_and,
    _ATEN.lt.Tensor: np.less,
    _ATEN.lt.Scalar: np.less,
    _ATEN.le.Scalar: np.less_equal,
    _ATEN.gt.Scalar: np.greater,
    _ATEN.ge.Scalar: np.greater_equal,
    _ATEN.ge.Tensor: np.greater_equal,
    _ATEN.eq.Scalar: np.equal,
    _ATEN.eq.Tensor: np.equal,
    _ATEN.logical_and.default: np.logical_and,
}
_SCALAR: dict[object, Callable[..., np.ndarray]] = {
    operator.add: np.add,
    operator.sub: np.subtract,
    operator.mul: np.multiply,
    operator.floordiv: np.floor_divide,
    operator.mod: np.mod,
}
_PASS_THROUGH = (
    "convert_element_type",
    "_to_copy",
    "clone",
    "alias",
    "detach",
    "_new_var",
    "lift_fresh_copy",
)
_DATA = ("_reduce", "reduce", "amin", "amax", "sum", "getitem", "argmax", "argmin")


class _Evaluator:
    """The values of one access's index graph for every task of a domain."""

    def __init__(
        self,
        points: Points,
        hints: dict[sympy.Symbol, int],
        block_size: Callable[[int], int],
    ) -> None:
        self.host = HostFunction.current()
        self.env = CompileEnvironment.current()
        self.points = points
        self.hints = hints
        self.block_size = block_size
        self.cache: dict[torch.fx.Node, _Value] = {}
        self.graph_info = {info.graph: info for info in self.host.device_ir.graphs}

    def constant(self, value: int) -> _Value:
        return _Value(np.full(self.points.count, int(value), np.int64))

    def block(self, block_id: int) -> int:
        return self.points.block_sizes.get(block_id) or self.block_size(block_id)

    def extent(self, block_id: int) -> int | None:
        size = self.env.block_sizes[block_id].size
        if isinstance(size, (int, torch.SymInt)):
            return integer(size, self.hints)
        return None

    def size(self, size: object) -> int:
        """A tensor dim: a block's variable is its configured size."""
        if isinstance(size, torch.SymInt):
            block_id = self.env.get_block_id(size)
            if block_id is not None:
                return self.block(block_id)
        return integer(size, self.hints)

    def coordinate(self, block_id: int) -> np.ndarray:
        if block_id in self.points.coordinates:
            return self.points.coordinates[block_id]
        extent = self.extent(block_id)
        if extent is not None and extent <= self.block(block_id):
            return np.zeros(self.points.count, np.int64)
        raise Skip(f"block {block_id} is outside the task domain")

    def tile_index(self, block_id: int) -> _Value:
        lanes = np.arange(self.block(block_id), dtype=np.int64)
        values = self.coordinate(block_id)[:, None] * self.block(block_id) + lanes
        extent = self.extent(block_id)
        return _Value(values, None if extent is None else values < extent)

    def scalar(self, value: object) -> _Value:
        """A SymInt with no FX producer: its expression over origins."""
        if isinstance(value, (int, np.integer)):
            return self.constant(int(value))
        expression = value._sympy_() if isinstance(value, torch.SymInt) else value
        env: dict[sympy.Symbol, Any] = dict(self.hints)
        for symbol in sympy.sympify(expression).free_symbols:
            origin = getattr(self.host.expr_to_origin.get(symbol), "origin", None)
            kind = type(origin).__name__
            if kind in ("GridOrigin", "TileBeginOrigin", "TileIdOrigin"):
                coordinate = self.coordinate(origin.block_id)
                env[symbol] = (
                    coordinate
                    if kind == "TileIdOrigin"
                    else coordinate * self.block(origin.block_id)
                )
            elif kind == "BlockSizeOrigin":
                env[symbol] = self.block(origin.block_id)
            elif (block_id := self.env.get_block_id(symbol)) is not None:
                env[symbol] = self.block(block_id)
        result = np.asarray(evaluate(expression, env), np.int64)
        return _Value(np.broadcast_to(result, (self.points.count,)).copy())

    def value(self, item: object) -> _Value:
        if isinstance(item, torch.fx.Node):
            if item not in self.cache:
                self.cache[item] = self._node(item)
            return self.cache[item]
        if isinstance(item, (int, torch.SymInt)) and not isinstance(item, bool):
            return self.scalar(item)
        raise Skip(f"a constant {type(item).__name__}")

    def _node(self, node: torch.fx.Node) -> _Value:
        from helion.language import memory_ops
        from helion.language import tile_ops

        target = node.target
        name = getattr(target, "__name__", str(target))
        base_name = name.split(".")[0]
        val = node.meta.get("val")
        if node.op == "placeholder":
            info = self.graph_info.get(node.graph)
            if info is None or not hasattr(info, "placeholder_to_outer_arg"):
                if isinstance(val, (int, torch.SymInt)):
                    return self.scalar(val)
                raise Skip("a placeholder without an outer argument")
            return self.value(info.placeholder_to_outer_arg(node))
        if target is memory_ops.load and not _reads_memory(node.args[0]):
            # A device value's subscript (``tile.index[:, None]``) is a view.
            return self._subscript(node.args[0], node.args[1])
        if target is memory_ops.load or base_name in _DATA:
            raise _DataDependent(node.name)
        if name == "_get_symnode":
            return self.scalar(val)
        if target in (
            tile_ops.tile_begin,
            tile_ops.tile_index,
            tile_ops.tile_end,
            tile_ops.tile_id,
            tile_ops.tile_block_size,
        ):
            block_id = self.env.resolve_block_id(node.args[0].meta.get("val"))
            if block_id is None:
                raise Skip(f"no block for {node.name}")
            if target is tile_ops.tile_index:
                return self.tile_index(block_id)
            if target is tile_ops.tile_block_size:
                return self.constant(self.block(block_id))
            coordinate = self.coordinate(block_id)
            if target is tile_ops.tile_id:
                return _Value(coordinate.copy())
            begin = coordinate * self.block(block_id)
            if target is tile_ops.tile_begin:
                return _Value(begin)
            extent = self.extent(block_id)
            end = begin + self.block(block_id)
            return _Value(end if extent is None else np.minimum(end, extent))
        if isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool):
            if target in _SCALAR and len(node.args) == 2:
                return _combine(_SCALAR[target], *map(self.value, node.args))
            if name in ("sym_min", "sym_max"):
                function = np.minimum if name == "sym_min" else np.maximum
                return _combine(function, *map(self.value, node.args))
            if name == "_new_var":
                return self.value(node.args[0])
            return self.scalar(val)
        if not isinstance(val, torch.Tensor):
            raise Skip(f"a non-tensor node {name}")
        if val.dtype.is_floating_point or val.dtype.is_complex:
            raise Skip(f"an index of dtype {val.dtype}")
        if target in _BINARY:
            if node.kwargs.get("alpha", 1) != 1:
                raise Skip("alpha")
            return _combine(_BINARY[target], *map(self.value, node.args[:2]))
        if (
            target is _ATEN.div.Tensor_mode
            and node.kwargs.get("rounding_mode") == "floor"
        ):
            return _combine(np.floor_divide, *map(self.value, node.args[:2]))
        if target is _ATEN.neg.default:
            operand = self.value(node.args[0])
            return _Value(-operand.values, operand.mask)
        if target is torch.ops.prims.iota.default:
            length = node.args[0]
            count = (
                length if isinstance(length, int) else int(self.value(length).values[0])
            )
            lanes = int(node.kwargs.get("start", 0)) + int(
                node.kwargs.get("step", 1)
            ) * np.arange(count, dtype=np.int64)
            return _Value(np.broadcast_to(lanes, (self.points.count, count)).copy())
        if target is _ATEN.unsqueeze.default:
            operand = self.value(node.args[0])
            rank = operand.values.ndim - 1
            dim = node.args[1] + (rank + 1 if node.args[1] < 0 else 0)
            mask = operand.mask
            if mask is not None:
                mask = np.expand_dims(_aligned(mask, rank), dim + 1)
            return _Value(np.expand_dims(operand.values, dim + 1), mask)
        if target is _ATEN.expand.default:
            return self.value(node.args[0])
        if target in (
            _ATEN.view.default,
            _ATEN.reshape.default,
            _ATEN._unsafe_view.default,
            _ATEN.squeeze.dim,
            _ATEN.squeeze.default,
            _ATEN.permute.default,
        ):
            operand = self.value(node.args[0])
            full = np.broadcast_to(operand.values, operand.values.shape)
            mask = (
                None
                if operand.mask is None
                else np.broadcast_to(_aligned(operand.mask, full.ndim - 1), full.shape)
            )
            if target is _ATEN.permute.default:
                order = [0, *(dim + 1 for dim in node.args[1])]
                return _Value(
                    full.transpose(order),
                    None if mask is None else mask.transpose(order),
                )
            shape = [self.size(size) for size in val.shape]
            try:
                return _Value(
                    full.reshape(self.points.count, *shape),
                    None if mask is None else mask.reshape(self.points.count, *shape),
                )
            except ValueError as error:
                raise Skip(f"reshape: {error}") from None
        if base_name in _PASS_THROUGH or base_name == "scalar_tensor":
            return self.value(node.args[0])
        if target in (
            _ATEN.where.self,
            _ATEN.where.ScalarSelf,
            _ATEN.where.ScalarOther,
        ):
            return _combine(
                lambda c, a, b: np.where(c.astype(bool), a, b),
                *map(self.value, node.args[:3]),
            )
        if target in (
            _ATEN.clamp.default,
            _ATEN.clamp_min.default,
            _ATEN.clamp_max.default,
        ):
            operand = self.value(node.args[0])
            low = node.args[1] if len(node.args) > 1 else node.kwargs.get("min")
            high = node.args[2] if len(node.args) > 2 else node.kwargs.get("max")
            if target is _ATEN.clamp_max.default:
                low, high = None, node.args[1]
            values = operand.values
            if low is not None:
                values = np.maximum(values, int(low))
            if high is not None:
                values = np.minimum(values, int(high))
            return _Value(values, operand.mask)
        if name == "subscript":
            return self._subscript(*node.args[:2])
        if base_name == "full":
            shape = [self.size(size) for size in val.shape]
            fill = self.value(node.args[1]).values.reshape(-1, *([1] * len(shape)))
            return _Value(np.broadcast_to(fill, (self.points.count, *shape)).copy())
        raise Skip(f"op {name}")

    def _subscript(self, base: object, entries: list[object]) -> _Value:
        if not all(e is None or e == slice(None) for e in entries):
            raise Skip("a subscript with indices")
        operand = self.value(base)
        values, mask = operand.values, operand.mask
        for position, entry in enumerate(entries, start=1):
            if entry is None:
                values = np.expand_dims(values, position)
                if mask is not None:
                    mask = np.expand_dims(_aligned(mask, values.ndim - 2), position)
        return _Value(values, mask)


def _reads_memory(tensor: object) -> bool:
    """A load of a host tensor (else of a device value)."""
    from helion.language import _tracing_ops

    return not (
        isinstance(tensor, torch.fx.Node)
        and tensor.op == "call_function"
        and tensor.target is not _tracing_ops._host_tensor
    )


@dataclasses.dataclass(frozen=True)
class Layout:
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    itemsize: int


def access_layout(
    access: td.TileAccess,
    hints: dict[sympy.Symbol, int],
    runtime: dict[str, torch.Tensor],
) -> Layout:
    """The access's view at the instance: a runtime argument's own layout."""
    tensor = runtime.get(access.tensor_name or "")
    itemsize = access.dtype.itemsize if access.dtype is not None else 1
    if tensor is not None and tensor.dim() == len(access.tensor_shape):
        return Layout(
            tuple(tensor.size()),
            tuple(tensor.stride()),
            tensor.storage_offset(),
            itemsize,
        )
    return Layout(
        tuple(integer(v, hints) for v in access.tensor_shape),
        tuple(integer(v, hints) for v in access.tensor_strides),
        integer(access.storage_offset, hints),
        itemsize,
    )


def _entry_values(evaluator: _Evaluator, entry: object, size: int) -> _Value | None:
    """One subscript entry's indices per task (None: the whole dimension)."""
    count = evaluator.points.count
    if isinstance(entry, slice):
        if entry.step not in (None, 1):
            raise Skip("a strided slice")

        def bound(item: object, default: int) -> int:
            if item is None:
                return default
            value = int(evaluator.value(item).values[0])
            return max(0, min(size, value if value >= 0 else size + value))

        lanes = np.arange(
            bound(entry.start, 0), bound(entry.stop, size), dtype=np.int64
        )
        return _Value(np.broadcast_to(lanes, (count, lanes.size)).copy())
    value = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else entry
    if isinstance(value, torch.SymInt):
        block_id = evaluator.env.get_block_id(value)
        if (
            block_id is not None
            and evaluator.env.block_sizes[block_id].var._sympy_() == value._sympy_()
        ):
            # A tile used as an index is its lanes, not its begin.
            return evaluator.tile_index(block_id)
    try:
        return evaluator.value(entry)
    except _DataDependent:
        return None


def task_bytes(
    access: td.TileAccess,
    points: Points,
    layout: Layout,
    hints: dict[sympy.Symbol, int],
    block_size: Callable[[int], int],
) -> list[np.ndarray]:
    """Per task, the sorted bytes of the allocation the access touches."""
    host = HostFunction.current()
    node = list(host.device_ir.graphs[access.graph_id].graph.nodes)[
        access.graph_node_index
    ]
    index = node.args[1]
    if not isinstance(index, (list, tuple)):
        index = [index]
    evaluator = _Evaluator(points, hints, block_size)
    entries = [entry for entry in index if entry is not None]
    if len(entries) != len(layout.shape):
        raise Skip("an index whose entries are not one per dimension")
    fakes = [e.meta.get("val") if isinstance(e, torch.fx.Node) else e for e in entries]
    group = evaluator.env.tensor_indexer_broadcast_group(fakes)
    grouped = (
        set()
        if group is None or all(t.ndim == 1 for t in group[1])
        else set(range(group[0], group[0] + len(group[1])))
    )
    # Factors combine as Cartesian sums; one broadcast group is one factor.
    factors: list[tuple[np.ndarray, np.ndarray]] = []  # (tasks x lanes values, mask)
    members: list[tuple[_Value, int, int]] = []  # (value, stride, size)
    for position, (entry, size, stride) in enumerate(
        zip(entries, layout.shape, layout.strides, strict=True)
    ):
        value = _entry_values(evaluator, entry, size)
        if value is None:
            # A data-dependent index may take any value: a factor of its own.
            value = _Value(
                np.broadcast_to(np.arange(size, dtype=np.int64), (points.count, size))
            )
        elif position in grouped:
            members.append((value, stride, size))
            continue
        flat = np.broadcast_to(value.values, value.values.shape).reshape(
            points.count, -1
        )
        mask = (
            np.ones_like(flat, bool)
            if value.mask is None
            else np.broadcast_to(
                _aligned(value.mask, value.values.ndim - 1), value.values.shape
            ).reshape(points.count, -1)
        )
        factors.append((flat * stride, mask & (flat >= 0) & (flat < size)))
    if members:
        rank = max(value.values.ndim for value, _stride, _size in members) - 1
        total = sum(
            _aligned(value.values, rank) * stride for value, stride, _size in members
        )
        mask = np.ones(np.shape(total), bool)
        for value, _stride, size in members:
            aligned = _aligned(value.values, rank)
            mask = mask & (aligned >= 0) & (aligned < size)
            if value.mask is not None:
                mask = mask & _aligned(value.mask, rank)
        shape = np.broadcast_shapes(np.shape(total), mask.shape)
        factors.append(
            (
                np.broadcast_to(total, shape).reshape(points.count, -1),
                np.broadcast_to(mask, shape).reshape(points.count, -1),
            )
        )
    result = []
    lanes = np.arange(layout.itemsize, dtype=np.int64)
    for task in range(points.count):
        addresses = np.array([layout.offset], np.int64)
        for values, mask in factors:
            addresses = np.unique(
                (addresses[:, None] + values[task][mask[task]][None, :]).reshape(-1)
            )
        result.append(
            np.unique((addresses[:, None] * layout.itemsize + lanes).reshape(-1))
        )
    return result


def overlap_matrix(rows: list[np.ndarray], columns: list[np.ndarray]) -> np.ndarray:
    """[rows, columns]: whether two byte sets intersect."""
    result = np.zeros((len(rows), len(columns)), bool)
    if not columns:
        return result
    flat = np.concatenate(columns)
    owner = np.concatenate(
        [np.full(column.size, j, np.int64) for j, column in enumerate(columns)]
    )
    order = np.argsort(flat, kind="stable")
    flat, owner = flat[order], owner[order]
    for i, row in enumerate(rows):
        left = np.searchsorted(flat, row, side="left")
        right = np.searchsorted(flat, row, side="right")
        for lo, hi in zip(left[right > left], right[right > left], strict=True):
            result[i, owner[lo:hi]] = True
    return result


# ------------------------------------------------------------------- checks


def _axis_geometry(bound: Any, config: helion.Config) -> dict[int, tuple[object, int]]:
    """(task count, block size) of every block with a size, from ``config``."""
    geometry: dict[int, tuple[object, int]] = {}
    for block_id, info in enumerate(bound.env.block_sizes):
        if not isinstance(info.size, (int, torch.SymInt)):
            continue
        try:
            block = info.from_config_int(config)
        except Exception:
            continue
        size = sympy.sympify(
            info.size._sympy_() if isinstance(info.size, torch.SymInt) else info.size
        )
        geometry[block_id] = (
            sympy.ceiling(size / block)
            if size.free_symbols
            else -(-int(size) // block),
            block,
        )
    return geometry


def check(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    *,
    runtime_args: tuple[object, ...] | None = None,
) -> Report:
    """Bind ``kernel`` to ``args`` and check its dependency graph and every
    dependency's incidence at the instance (``runtime_args``: a call the
    binding serves, by default ``args``)."""
    bound = kernel.bind(args)
    host = bound.host_function
    graph = host.device_ir.tile_dependency_graph
    report = Report()
    if graph is None:
        return report
    hints, runtime = instance_values(bound, runtime_args or args)
    with bound.env, host:
        geometry = _axis_geometry(bound, config)

        def block_size(block_id: int) -> int:
            if block_id in geometry:
                return geometry[block_id][1]
            raise Skip(f"no block size for block {block_id}")

        root_domains, site_domains = td.instantiate_coordinate_domains(
            graph, axis_geometry=geometry
        )
        oracle = _Oracle(graph, hints, runtime, block_size, report)
        oracle.check_regions(root_domains, site_domains)
        oracle.check_edges(
            root_domains,
            site_domains,
            _root_phases(host.device_ir.phases, len(graph.task_families)),
        )
        if all(domain is not None for domain in root_domains):
            relations = td.instantiate_symbolic_dependencies(
                graph,
                root_domains=root_domains,
                site_domains=site_domains,
                prove_nonnegative=bound.env.known_nonnegative,
            )
            for relation in relations:
                oracle.check_relation(relation, root_domains, site_domains)
    return report


class _Oracle:
    def __init__(
        self,
        graph: td.TileDependencyGraph,
        hints: dict[sympy.Symbol, int],
        runtime: dict[str, torch.Tensor],
        block_size: Callable[[int], int],
        report: Report,
    ) -> None:
        self.graph = graph
        self.hints = hints
        self.runtime = runtime
        self.block_size = block_size
        self.report = report
        self.bytes_cache: dict[tuple[int, int | None], list[np.ndarray]] = {}

    def name(self, access: td.TileAccess) -> str:
        return f"{access.tensor_name} {access.kind} (root {access.root}, access {access.access_id})"

    def domain(
        self,
        access: td.TileAccess,
        site_id: int | None,
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
    ) -> td.CoordinateDomain | None:
        return root_domains[access.root] if site_id is None else site_domains[site_id]

    def footprints(
        self, access: td.TileAccess, site_id: int | None, domain: td.CoordinateDomain
    ) -> tuple[Points, list[np.ndarray]]:
        points = Points.of(domain, self.hints)
        key = (access.access_id, site_id)
        if key not in self.bytes_cache:
            layout = access_layout(access, self.hints, self.runtime)
            self.bytes_cache[key] = task_bytes(
                access, points, layout, self.hints, self.block_size
            )
        return points, self.bytes_cache[key]

    def union(
        self,
        access: td.TileAccess,
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
    ) -> np.ndarray:
        parts = []
        for site_id in self.graph.site_ids_by_access[access.access_id] or (None,):
            domain = self.domain(access, site_id, root_domains, site_domains)
            if domain is None:
                raise Skip(f"no domain for {self.name(access)}")
            parts.extend(self.footprints(access, site_id, domain)[1])
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)

    def attempt(self, what: str, run: Callable[[], None]) -> None:
        try:
            run()
        except Skip as skip:
            self.report.skipped.append(f"{what}: {skip}")

    def check_relation(
        self,
        relation: td.TileDependencyRelation,
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
    ) -> None:
        dependency = next(
            d
            for edge in self.graph.edges
            for d in edge.access_dependencies
            if d.dependency_id == relation.dependency_id
        )
        producer = self.graph.accesses[dependency.producer_access_id]
        consumer = self.graph.accesses[dependency.consumer_access_id]
        what = f"{self.name(producer)} -> {self.name(consumer)}"
        incidence = relation.incidence
        if incidence is None:
            return

        def run() -> None:
            producer_domain = self.domain(
                producer, relation.producer_site_id, root_domains, site_domains
            )
            consumer_domain = self.domain(
                consumer, relation.consumer_site_id, root_domains, site_domains
            )
            assert producer_domain is not None and consumer_domain is not None
            producer_points, producer_bytes = self.footprints(
                producer, relation.producer_site_id, producer_domain
            )
            consumer_points, consumer_bytes = self.footprints(
                consumer, relation.consumer_site_id, consumer_domain
            )
            truth = overlap_matrix(consumer_bytes, producer_bytes)
            items = relation_matrix(
                incidence.items_by_key, consumer_points, producer_points, self.hints
            )
            self.report.relations += 1
            if missing := int((truth & ~items).sum()):
                self.report.findings.append(
                    Finding("unsound", f"{what}: items miss {missing} task pairs")
                )
            if incidence.keys_by_item is None:
                return
            keys = relation_matrix(
                incidence.keys_by_item, producer_points, consumer_points, self.hints
            )
            if missing := int((truth.T & ~keys).sum()):
                self.report.findings.append(
                    Finding("unsound", f"{what}: keys miss {missing} task pairs")
                )
            if (keys != items.T).any():
                self.report.findings.append(
                    Finding(
                        "unpaired",
                        f"{what}: keys and items differ in {int((keys != items.T).sum())} pairs",
                    )
                )

        self.attempt(what, run)

    def check_regions(
        self,
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
    ) -> None:
        """A region called exact equals the root's footprint union."""
        for access in self.graph.accesses:
            region = td._access_region(access, self.graph.task_families[access.root])
            if not (region.is_exact_contiguous or region.coordinates_are_exact):
                continue
            if region.address_interval is None or region.layout is None:
                continue

            def run(
                access: td.TileAccess = access, region: td.AllocationRegion = region
            ) -> None:
                layout = access_layout(access, self.hints, self.runtime)
                if region.coordinates_are_exact:
                    elements = np.array([layout.offset], np.int64)
                    for (begin, end), stride in zip(
                        region.coordinate_bounds, region.layout[1], strict=True
                    ):
                        elements = (
                            elements[:, None] + np.arange(begin, end) * stride
                        ).reshape(-1)
                else:
                    elements = np.arange(*region.address_interval)
                claimed = np.unique(
                    (
                        elements[:, None] * layout.itemsize + np.arange(layout.itemsize)
                    ).reshape(-1)
                )
                truth = self.union(access, root_domains, site_domains)
                self.report.regions += 1
                if not np.array_equal(claimed, truth):
                    self.report.findings.append(
                        Finding(
                            "must",
                            f"{self.name(access)}: exact region has {claimed.size} bytes, "
                            f"the root touches {truth.size}",
                        )
                    )

            self.attempt(f"region of {self.name(access)}", run)

    def check_edges(
        self,
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
        phases: tuple[int, ...],
    ) -> None:
        """Roots touching common bytes, one writing, are ordered by a path of
        dependencies (or by an explicit phase barrier)."""
        successors: dict[int, set[int]] = {}
        for edge in self.graph.edges:
            successors.setdefault(edge.producer_root, set()).add(edge.consumer_root)

        def ordered(first: int, second: int) -> bool:
            frontier, seen = [first], {first}
            while frontier:
                root = frontier.pop()
                if root == second:
                    return True
                for nxt in successors.get(root, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
            return False

        for first, second in itertools.combinations(self.graph.accesses, 2):
            if first.root > second.root:
                first, second = second, first
            if (
                first.root == second.root
                or first.allocation_id != second.allocation_id
                or first.allocation_id < 0
                or "store" not in (first.kind, second.kind)
                # A hint load waits for earlier writes; later writes need not wait.
                or (first.kind == "load" and first.hint)
                or phases[first.root] != phases[second.root]
                or ordered(first.root, second.root)
            ):
                continue

            def run(
                first: td.TileAccess = first, second: td.TileAccess = second
            ) -> None:
                common = np.intersect1d(
                    self.union(first, root_domains, site_domains),
                    self.union(second, root_domains, site_domains),
                )
                self.report.edges += 1
                if common.size:
                    self.report.findings.append(
                        Finding(
                            "missing_edge",
                            f"{self.name(first)} and {self.name(second)} share "
                            f"{common.size} bytes with no dependency path",
                        )
                    )

            self.attempt(f"edge {self.name(first)} / {self.name(second)}", run)
