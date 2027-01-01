# pyrefly: ignore-errors
# (It evaluates FX graphs, whose node arguments are untyped.)
"""A test oracle for tile dependency analysis (enumeration lives only here).

At one concrete instance (sizes at their hints or at a runtime call's values,
block sizes from a config) it evaluates each memory access's own FX index
graph for every task, giving the BYTES the task touches: element
``(storage_offset + sum(index * stride)) * itemsize`` covers ``itemsize``
bytes, with the layouts of the tensors the call passes, in the storage the
call gives them (arguments that share one are one buffer, whatever the
compiler's allocations).  Loops start at their begin; an index tensor's lanes
run where codegen's tile masks keep them, and explicit masks built from
indices are evaluated.  It then checks the compiler against that truth:

- ``unsound``: a relation (a consumer task's ``items_by_key``, a producer
  task's ``keys_by_item``) misses a task whose bytes overlap;
- ``unpaired``: the keys are not the converse of the items;
- ``domain``: a relation is not over its endpoints' domains;
- ``count``: ``count_by_key`` is not each key's number of items;
- ``grouped``: ``grouped_items`` does not order each key's items
  contiguously (keys in order, for one key axis);
- ``must``: a region the compiler calls exact is not the root's bytes;
- ``may``: a region's coordinate box or address interval misses some;
- ``unordered``: two tasks of different roots touch common bytes, one
  writing, with no chain of relations ordering them.

Guards are not evaluated: an access's bytes are those it touches when it
runs, the contract of regions and relations.  The ordering check is the
transitive closure, in root order, of every relation and explicit
``hl.barrier()`` phase (implicit dependency stages are one persistent
schedule, not barriers).  A failed relation is a root barrier (all to all);
earlier hops act for whole root tasks, the last one only from a wait at or
before the later access (the relation check sees nested sites exactly).  It
assumes the scheduler's contract that a task waits and publishes on every
execution: a guarded write kills the writes it covers like any other, which
holds because a task whose writes supersede another root's keeps its waits
ahead of its guard and publishes whether or not the guard holds
(test_a_killing_guarded_task_waits_before_its_guard).

A relation that equals the truth is ``exact``, else a ``superset``; a failed
one (``incidence`` None) is listed with its reason.  What the oracle cannot
check (no graph or domain, a value it does not model, the exact bytes of a
data-dependent index or mask) is recorded in ``Report.unchecked`` with the
reason, never counted as passing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from unittest import mock

import numpy as np
import sympy
import torch
from torch.utils._sympy import functions as torch_sympy

from .._compiler import tile_dependency as td
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.device_ir import _root_loop_begin_and_step
from .._compiler.device_ir import _root_phases
from .._compiler.device_ir import control_flow_parent_ids
from .._compiler.device_ir_analysis import tile_access_effect
from .._compiler.host_function import HostFunction
from .._compiler.loop_dependency_checker import memory_effects
from .._compiler.loop_dependency_checker import target_tensor

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    import helion
    from helion._compiler.loop_dependency_checker import MemoryEffect
    from helion.runtime.kernel import BoundKernel

_MAX_TASKS = 1 << 16
_MAX_ORDER_TASKS = 1 << 12
_MAX_REGION_ELEMENTS = 1 << 22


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
    exact: int = 0
    superset: int = 0
    failures: list[str] = dataclasses.field(default_factory=list)
    regions: int = 0  # exact regions compared
    contained: int = 0  # regions checked to contain the root's bytes
    ordered: int = 0  # access pairs whose task order was checked
    unchecked: list[str] = dataclasses.field(default_factory=list)

    @property
    def precision(self) -> tuple[int, int, int]:
        """(exact, superset, failed) relations."""
        return self.exact, self.superset, len(self.failures)

    def kinds(self) -> set[str]:
        return {finding.kind for finding in self.findings}

    def assert_sound(
        self, *, allow: tuple[str, ...] = (), unchecked: tuple[str, ...] = ()
    ) -> None:
        """No findings (but ``allow``ed kinds), nothing unchecked but for the
        listed reasons (substrings)."""
        bad = [str(f) for f in self.findings if f.kind not in allow]
        assert not bad, "\n".join(bad)
        unexpected = [
            item
            for item in self.unchecked
            if not any(reason in item for reason in unchecked)
        ]
        assert not unexpected, "\n".join(unexpected)


# ------------------------------------------------------------------- values


def evaluate(expression: object, env: dict[sympy.Symbol, Any]) -> Any:  # noqa: ANN401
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
    if func in (torch_sympy.FloorDiv, torch_sympy.CleanDiv):
        return np.floor_divide(args[0], args[1])
    if func is torch_sympy.CeilDiv:
        return -np.floor_divide(-args[0], args[1])
    if func in (torch_sympy.PythonMod, torch_sympy.Mod, sympy.Mod):
        return np.mod(args[0], args[1])
    if func is torch_sympy.ModularIndexing:
        return np.mod(np.floor_divide(args[0], args[1]), args[2])
    if func is torch_sympy.Where:
        return np.where(args[0], args[1], args[2])
    if func in (sympy.Min, sympy.Max, torch_sympy.Min, torch_sympy.Max):
        reduce = np.minimum if func in (sympy.Min, torch_sympy.Min) else np.maximum
        result = args[0]
        for argument in args[1:]:
            result = reduce(result, argument)
        return result
    if func is sympy.Abs:
        return np.abs(args[0])
    raise Skip(f"expression head {func.__name__}")


@dataclasses.dataclass(frozen=True)
class _Runtime:
    """The tensors of a call, by the binding's fake argument they bind."""

    by_fake: dict[int, torch.Tensor]
    # The call differs from the binding's example: a view of an input the
    # kernel takes on the host has no runtime layout the oracle can derive.
    differs: bool
    # Per input's fake storage, its arguments' call storages (``_cdata``) and
    # their element offsets in it less their fakes'.
    input_storages: dict[object, set[tuple[int, int]]]


def instance_values(
    bound: BoundKernel,
    args: tuple[object, ...],
    runtime_args: tuple[object, ...] | None = None,
) -> tuple[dict[sympy.Symbol, int], _Runtime]:
    """Every size symbol's value and the call's tensors.

    Hints are the binding's example; ``runtime_args`` (a call the binding may
    serve, e.g. an expanded view under dynamic shapes) overrides the symbols
    its fake arguments' sizes and ints are and supplies the arguments' real
    layouts.
    """
    shape_env = bound.env.shape_env
    values = (
        shape_env.backed_var_to_val
        if hasattr(shape_env, "backed_var_to_val")
        else shape_env.var_to_val
    )
    hints = {}
    for symbol, value in values.items():
        try:
            hints[symbol] = int(value)
        except TypeError:
            continue
    by_fake: dict[int, torch.Tensor] = {}
    storages: dict[object, set[tuple[int, int]]] = {}
    for fake, arg in zip(bound.fake_args, runtime_args or args, strict=False):
        if isinstance(fake, torch.SymInt) and isinstance(arg, int):
            if (expression := fake._sympy_()).is_Symbol:
                hints[expression] = arg
            continue
        if not isinstance(arg, torch.Tensor) or not isinstance(fake, torch.Tensor):
            continue
        by_fake[id(fake)] = arg
        storages.setdefault(fake.untyped_storage(), set()).add(
            (
                arg.untyped_storage()._cdata,
                arg.storage_offset() - integer(fake.storage_offset(), hints),
            )
        )
        for fake_size, size in zip(fake.size(), arg.size(), strict=True):
            if isinstance(fake_size, torch.SymInt):
                expression = fake_size._sympy_()
                if expression.is_Symbol:
                    hints[expression] = int(size)
    return hints, _Runtime(by_fake, runtime_args is not None, storages)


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
    counts: tuple[int, ...]
    coordinates: dict[int, np.ndarray]
    count: int
    block_sizes: dict[int, int]

    @staticmethod
    def of(domain: td.CoordinateDomain, hints: dict[sympy.Symbol, int]) -> Points:
        counts = tuple(
            integer(count, hints) for _axis, count in domain.axis_counts_items
        )
        total = math.prod(counts)
        if total > _MAX_TASKS:
            raise Skip(f"a domain of {total} tasks")
        grids = np.meshgrid(
            *(np.arange(c, dtype=np.int64) for c in counts), indexing="ij"
        )
        return Points(
            tuple(domain.axis_order),
            counts,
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

    def index_in(self, outer: Points) -> np.ndarray:
        """Each task's index among ``outer``'s tasks (its coordinates there)."""
        index = np.zeros(self.count, np.int64)
        for axis, count in zip(outer.axes, outer.counts, strict=True):
            values = self.coordinates.get(axis)
            if values is None:
                if count != 1:
                    raise Skip(f"axis {axis} of the root is not the site's")
                values = np.zeros(self.count, np.int64)
            index = index * count + values
        return index


def _axis_values(points: Points, axis: int) -> np.ndarray:
    assert axis in points.coordinates, f"axis {axis} is not the domain's"
    return points.coordinates[axis]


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
        guard = _guard(piece, source, env)
        pairs = np.broadcast_to(guard[:, None], result.shape).copy()
        for axis, begin, end, step in piece.target_ranges:
            values = _axis_values(target, axis)
            lower = np.broadcast_to(np.asarray(evaluate(begin, env)), (source.count,))
            upper = np.broadcast_to(np.asarray(evaluate(end, env)), (source.count,))
            pairs &= (values[None, :] >= lower[:, None]) & (
                values[None, :] < upper[:, None]
            )
            if step != 1:
                pairs &= (values[None, :] - lower[:, None]) % step == 0
        result |= pairs
    return result


def _guard(
    piece: td._CoordinateRelationPiece, source: Points, env: dict[sympy.Symbol, Any]
) -> np.ndarray:
    guard = np.ones(source.count, bool)
    for axis, begin, end, step in piece.source_bounds_items:
        values = _axis_values(source, axis)
        lower = evaluate(begin, env)
        guard &= (values >= lower) & (values < evaluate(end, env))
        guard &= (values - lower) % step == 0
    return guard


def value_map(
    relation: td.CoordinateRelation, source: Points, hints: dict[sympy.Symbol, int]
) -> np.ndarray | None:
    """The one value a value map gives each source task (None: not one each)."""
    env: dict[sympy.Symbol, Any] = {**hints, **source.symbols()}
    result = np.zeros(source.count, np.int64)
    covered = np.zeros(source.count, np.int64)
    for piece in relation.pieces:
        guard = _guard(piece, source, env)
        ((_axis, begin, end, _step),) = piece.target_ranges
        lower = np.broadcast_to(np.asarray(evaluate(begin, env)), (source.count,))
        upper = np.broadcast_to(np.asarray(evaluate(end, env)), (source.count,))
        if (upper - lower != 1)[guard].any():
            return None
        result[guard] = lower[guard]
        covered += guard
    return result if (covered == 1).all() else None


# ------------------------------------------------------------------- footprints


@dataclasses.dataclass
class _Value:
    """One value per task: ``values`` of shape (tasks, *shape); ``mask`` the
    lanes inside their loops (None: all; at an access, the lanes it runs);
    ``past``, at an access, the lanes it runs past a loop's end."""

    values: np.ndarray
    mask: np.ndarray | None = None
    past: np.ndarray | None = None


def _aligned(array: np.ndarray, rank: int) -> np.ndarray:
    """Unit dims after the task axis so the trailing dims right-align."""
    extra = rank - (array.ndim - 1)
    if extra <= 0:
        return array
    return array.reshape(array.shape[0], *([1] * extra), *array.shape[1:])


def _full(value: _Value) -> tuple[np.ndarray, np.ndarray]:
    """The values and the lanes inside their loops, both at the values' shape."""
    values = np.broadcast_to(value.values, value.values.shape)
    if value.mask is None:
        return values, np.ones(values.shape, bool)
    mask = _aligned(value.mask, values.ndim - 1)
    shape = np.broadcast_shapes(values.shape, mask.shape)
    return np.broadcast_to(values, shape), np.broadcast_to(mask, shape)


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
    _ATEN.__rshift__.Scalar: np.right_shift,
    _ATEN.__rshift__.Tensor: np.right_shift,
    _ATEN.bitwise_right_shift.Tensor_Scalar: np.right_shift,
    _ATEN.bitwise_right_shift.Tensor: np.right_shift,
    _ATEN.lt.Tensor: np.less,
    _ATEN.lt.Scalar: np.less,
    _ATEN.le.Scalar: np.less_equal,
    _ATEN.le.Tensor: np.less_equal,
    _ATEN.gt.Scalar: np.greater,
    _ATEN.gt.Tensor: np.greater,
    _ATEN.ge.Scalar: np.greater_equal,
    _ATEN.ge.Tensor: np.greater_equal,
    _ATEN.eq.Scalar: np.equal,
    _ATEN.eq.Tensor: np.equal,
    _ATEN.ne.Scalar: np.not_equal,
    _ATEN.ne.Tensor: np.not_equal,
    _ATEN.logical_and.default: np.logical_and,
    _ATEN.logical_or.default: np.logical_or,
}
_SCALAR: dict[object, Callable[..., np.ndarray]] = {
    operator.add: np.add,
    operator.sub: np.subtract,
    operator.mul: np.multiply,
    operator.floordiv: np.floor_divide,
    operator.mod: np.mod,
    operator.lt: np.less,
    operator.le: np.less_equal,
    operator.gt: np.greater,
    operator.ge: np.greater_equal,
}
_PASS_THROUGH = ("clone", "alias", "detach", "_new_var", "lift_fresh_copy")
_CASTS = ("convert_element_type", "_to_copy")
_DATA = ("_reduce", "reduce", "amin", "amax", "sum", "getitem", "argmax", "argmin")


def _loop_bounds(
    host: HostFunction, graph: td.TileDependencyGraph
) -> dict[int, tuple[object, object | None]]:
    """(begin, end) of each loop that does not start at 0 or steps (end None:
    the begin plus the block's size); a stepped loop maps to None."""
    from ..language import _tracing_ops

    device_ir = host.device_ir
    result: dict[int, Any] = {}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                _tracing_ops._for_loop,
                _tracing_ops._for_loop_step,
            ):
                continue
            loop = device_ir.graphs[node.args[0]]
            steps = (
                node.args[4]
                if node.target is _tracing_ops._for_loop_step
                else [None] * len(loop.block_ids)
            )
            for block_id, begin, end, step in zip(
                loop.block_ids, node.args[1], node.args[2], steps, strict=True
            ):
                result[block_id] = (begin, end) if step in (None, 1) else None
    for phase in device_ir.phases:
        for root, node in zip(phase.roots, phase.root_nodes, strict=True):
            block_ids = device_ir.grid_block_ids[root]
            if not set(block_ids) & graph.noncanonical_axes:
                continue
            bounds = _root_loop_begin_and_step(node.iter)
            if bounds is None or bounds[1] is not None:
                result.update(dict.fromkeys(block_ids))
                continue
            if bounds[0] is None:
                continue
            info = bounds[0]._type_info
            begins = [info] if len(block_ids) == 1 else info.unpack()
            for block_id, begin in zip(block_ids, begins, strict=True):
                result[block_id] = (begin.proxy(), None)
    return result


class _Evaluator:
    """The values of one access's index graph for every task of a domain."""

    def __init__(
        self,
        points: Points,
        hints: dict[sympy.Symbol, int],
        block_size: Callable[[int], int],
        loops: dict[int, tuple[object, object | None] | None],
        masks: frozenset[int] | None = None,
    ) -> None:
        self.host = HostFunction.current()
        self.env = CompileEnvironment.current()
        self.points = points
        self.hints = hints
        self.block_size = block_size
        self.loops = loops
        # The blocks whose loops run around the access (``td.loop_blocks``):
        # codegen masks the index positions they size (``_tile_masked``).
        self.masks = masks
        self.cache: dict[torch.fx.Node, _Value] = {}
        self.graph_info = {info.graph: info for info in self.host.device_ir.graphs}
        self.carried = td.loop_carried(self.host.device_ir.graphs)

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
        if not isinstance(size, torch.SymInt):
            return integer(size, self.hints)
        expression = size._sympy_()
        values = dict(self.hints)
        for symbol in expression.free_symbols:
            if (block_id := self.env.get_block_id(symbol)) is not None:
                values[symbol] = self.block(block_id)
        return integer(expression, values)

    def per_task(self, value: object) -> np.ndarray:
        result = self.value(value).values
        if result.shape != (self.points.count,):
            raise Skip("a loop bound with lanes")
        return result

    def bounds(self, block_id: int) -> tuple[np.ndarray, np.ndarray | None]:
        """A loop's begin and end per task (end None: unbounded)."""
        if block_id not in self.loops:
            begin = np.zeros(self.points.count, np.int64)
            extent = self.extent(block_id)
            return begin, None if extent is None else begin + extent
        entry = self.loops[block_id]
        if entry is None:
            raise Skip(f"block {block_id}'s loop steps or hides its begin")
        begin = self.per_task(entry[0])
        if entry[1] is not None:
            return begin, self.per_task(entry[1])
        extent = self.extent(block_id)
        return begin, None if extent is None else begin + extent

    def coordinate(self, block_id: int) -> np.ndarray:
        if block_id in self.points.coordinates:
            return self.points.coordinates[block_id]
        extent = self.extent(block_id)
        if extent is not None and extent <= self.block(block_id):
            return np.zeros(self.points.count, np.int64)
        raise Skip(f"block {block_id} is outside the task domain")

    def tile_begin(self, block_id: int) -> np.ndarray:
        return self.bounds(block_id)[0] + self.coordinate(block_id) * self.block(
            block_id
        )

    def tile_index(self, block_id: int) -> _Value:
        """Every lane's index, past the loop's end too (the lanes inside it
        its mask; an access runs the lanes its own masks keep)."""
        lanes = np.arange(self.block(block_id), dtype=np.int64)
        values = self.tile_begin(block_id)[:, None] + lanes
        end = self.bounds(block_id)[1]
        return _Value(values, None if end is None else values < end[:, None])

    def scalar(self, value: object) -> _Value:
        """A SymInt with no FX producer: its expression over origins."""
        if isinstance(value, (int, np.integer)):
            return self.constant(int(value))
        expression = value._sympy_() if isinstance(value, torch.SymInt) else value
        env: dict[sympy.Symbol, Any] = dict(self.hints)
        for symbol in sympy.sympify(expression).free_symbols:
            origin = getattr(self.host.expr_to_origin.get(symbol), "origin", None)
            kind = type(origin).__name__
            if kind in ("GridOrigin", "TileBeginOrigin"):
                env[symbol] = self.tile_begin(origin.block_id)
            elif kind == "TileIdOrigin":
                env[symbol] = self.tile_begin(origin.block_id) // self.block(
                    origin.block_id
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
                self.cache[item] = self._wrapped(item, self._node(item))
            return self.cache[item]
        if isinstance(item, (int, torch.SymInt)) and not isinstance(item, bool):
            return self.scalar(item)
        raise Skip(f"a constant {type(item).__name__}")

    def _wrapped(self, node: torch.fx.Node, value: _Value) -> _Value:
        """``value`` in ``node``'s integer dtype (a scalar's, the index
        dtype), wrapped as the device's integers wrap."""
        val = node.meta.get("val")
        dtype = val.dtype if isinstance(val, torch.Tensor) else self.env.index_dtype
        if dtype is torch.bool or dtype.is_floating_point or dtype.itemsize == 8:
            return value
        info = torch.iinfo(dtype)
        span = info.max - info.min + 1
        return _Value((value.values - info.min) % span + info.min, value.mask)

    def _node(self, node: torch.fx.Node) -> _Value:
        from ..language import _tracing_ops
        from ..language import memory_ops
        from ..language import tile_ops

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
            outer = info.placeholder_to_outer_arg(node)
            if outer in self.carried.get(info.graph_id, ()):
                raise _DataDependent(node.name)
            return self.value(outer)
        if target is memory_ops.load and not _reads_memory(node.args[0]):
            # A device value's subscript (``tile.index[:, None]``) is a view.
            return self._subscript(node.args[0], node.args[1])
        if target in (memory_ops.load, _tracing_ops._host_tensor) or base_name in _DATA:
            # A host tensor as a value is a coordinate its op loads.
            raise _DataDependent(node.name)
        if name == "_get_symnode":
            return self.scalar(val)
        if target in (
            tile_ops.tile_begin,
            tile_ops.tile_index,
            tile_ops.tile_end,
            tile_ops.tile_id,
            tile_ops.tile_block_size,
            tile_ops.tile_count,
        ):
            block_id = self.env.resolve_block_id(node.args[0].meta.get("val"))
            if block_id is None:
                raise Skip(f"no block for {node.name}")
            if target is tile_ops.tile_index:
                return self.tile_index(block_id)
            if target is tile_ops.tile_block_size:
                return self.constant(self.block(block_id))
            if target is tile_ops.tile_count:
                first, end = self.bounds(block_id)
                if end is None:
                    raise Skip(f"no end for {node.name}")
                return _Value(-((first - end) // self.block(block_id)))
            begin = self.tile_begin(block_id)
            if target is tile_ops.tile_id:
                return _Value(begin // self.block(block_id))
            if target is tile_ops.tile_begin:
                return _Value(begin)
            end = self.bounds(block_id)[1]
            begin = begin + self.block(block_id)
            return _Value(begin if end is None else np.minimum(begin, end))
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
        if target in (_ATEN.neg.default, _ATEN.logical_not.default):
            operand = self.value(node.args[0])
            function = np.negative if target is _ATEN.neg.default else np.logical_not
            return _Value(function(operand.values), operand.mask)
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
            values, mask = _full(self.value(node.args[0]))
            if target is _ATEN.permute.default:
                order = [0, *(dim + 1 for dim in node.args[1])]
                return _Value(values.transpose(order), mask.transpose(order))
            shape = [self.size(size) for size in val.shape]
            try:
                return _Value(
                    values.reshape(self.points.count, *shape),
                    mask.reshape(self.points.count, *shape),
                )
            except ValueError as error:
                raise Skip(f"reshape: {error}") from None
        if base_name in _CASTS:
            dtype = node.kwargs.get(
                "dtype", node.args[1] if len(node.args) > 1 else None
            )
            if dtype is torch.bool:
                operand = self.value(node.args[0])
                return _Value((operand.values != 0).astype(np.int64), operand.mask)
            return self.value(node.args[0])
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

            def bound(item: object) -> np.ndarray | int:
                if isinstance(item, int):
                    return item
                found = self.value(item).values
                return found.reshape(-1, *([1] * (values.ndim - 1)))

            if low is not None:
                values = np.maximum(values, bound(low))
            if high is not None:
                values = np.minimum(values, bound(high))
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
    from ..language import _tracing_ops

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
    # Of the allocation, which an opaque op may touch anywhere.
    storage_bytes: int


def _access_node(access: td.TileAccess) -> torch.fx.Node:
    graph = HostFunction.current().device_ir.graphs[access.graph_id].graph
    return list(graph.nodes)[access.graph_node_index]


def _access_effect(access: td.TileAccess) -> MemoryEffect:
    """The memory effect of its op the access is (by its id, of several)."""
    node = _access_node(access)
    effects = memory_effects(node)
    return (
        effects[0] if len(effects) == 1 else tile_access_effect(node, access.access_id)
    )


def _access_tensor(access: td.TileAccess) -> torch.Tensor | None:
    """The tensor the access names (an SSA copy's source), None if unknown."""
    fake = target_tensor(_access_effect(access).target)
    return (
        None if fake is None else HostFunction.current().compiler_state.ssa_source(fake)
    )


def access_layout(
    access: td.TileAccess, hints: dict[sympy.Symbol, int], runtime: _Runtime
) -> Layout:
    """The access's view at the instance: the call's tensor when the view is
    an argument itself, else its fake layout at the instance's sizes."""
    if access.owner_rank is not None:
        raise Skip("a peer view (other ranks' accesses are not modelled)")
    fake = _access_tensor(access)
    if fake is None:
        raise Skip("an access without one tensor")
    itemsize = fake.dtype.itemsize
    tensor = runtime.by_fake.get(id(fake))
    if tensor is not None:
        return Layout(
            tuple(tensor.size()),
            tuple(tensor.stride()),
            tensor.storage_offset(),
            itemsize,
            tensor.untyped_storage().nbytes(),
        )
    shifts = {
        shift for _, shift in runtime.input_storages.get(fake.untyped_storage(), ())
    }
    if shifts and (runtime.differs or len(shifts) > 1):
        raise Skip("a view of an input whose call layout differs")
    return Layout(
        tuple(integer(v, hints) for v in fake.size()),
        tuple(integer(v, hints) for v in fake.stride()),
        integer(fake.storage_offset(), hints) + next(iter(shifts), 0),
        itemsize,
        integer(fake.untyped_storage().nbytes(), hints),
    )


def _entry_values(
    evaluator: _Evaluator,
    entry: object,
    size: int,
    positions: tuple[object, ...] | None = None,
) -> _Value | None:
    """One subscript entry's indices per task (None: data-dependent), its
    lanes where codegen's tile masks on the output positions its dims take
    (``positions``: ``td.index_position_sizes``) keep them."""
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
            return _tile_masked(evaluator, evaluator.tile_index(block_id), (value,))
    try:
        found = evaluator.value(entry)
    except _DataDependent:
        return None
    fake = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else None
    if not isinstance(fake, torch.Tensor):
        # A scalar below zero counts from the end, as the bound of a slice above.
        values = found.values
        counted = np.where(values < 0, values + size, values)
        return dataclasses.replace(found, values=counted)
    return _tile_masked(evaluator, found, positions or tuple(fake.size()))


def _tile_masked(
    evaluator: _Evaluator, found: _Value, positions: tuple[object, ...]
) -> _Value:
    """An index's values ``found`` (right-aligned to output positions of
    sizes ``positions``) under codegen's tile masks: a lane runs while,
    along each position the block of a loop around the access sizes, the
    tile's begin plus it is below the loop's end (whatever lanes the values'
    loops have; those past an end are the result's ``past``)."""
    values, inside = (_aligned(array, len(positions)) for array in _full(found))
    lanes = np.ones(values.shape, bool)
    env = evaluator.env
    for axis in range(-len(positions), 0):
        size = positions[axis]
        block_id = env.get_block_id(size) if isinstance(size, torch.SymInt) else None
        info = None if block_id is None else env.block_sizes[block_id]
        if info is None or info.reduction or info.var._sympy_() != size._sympy_():
            continue
        if evaluator.masks is None:
            raise Skip("no loops known around the access")
        if (
            env.canonical_block_id(block_id) not in evaluator.masks
            or (end := evaluator.bounds(block_id)[1]) is None
        ):
            continue
        count = evaluator.block(block_id)
        live = evaluator.tile_begin(block_id)[:, None] + np.arange(count)
        shape = [evaluator.points.count] + [1] * len(positions)
        shape[axis] = count
        lanes = lanes & (live < end[:, None]).reshape(shape)
    return _Value(values, lanes, lanes & ~inside)


@dataclasses.dataclass(frozen=True)
class Footprints:
    """Per task of ``points``, the sorted bytes an access touches when it runs
    (a guard is not evaluated: regions and relations describe an access that
    runs); ``exact`` False: a superset (a data-dependent index or mask)."""

    points: Points
    bytes: list[np.ndarray]
    exact: bool


def task_bytes(
    access: td.TileAccess,
    points: Points,
    layout: Layout,
    evaluator: _Evaluator,
) -> tuple[list[np.ndarray], bool]:
    """Per task, the sorted bytes of the allocation the access touches, and
    whether they are exact (not a data-dependent superset)."""
    node = _access_node(access)
    if (group := _flat_group_bytes().get(node.target)) is not None:
        return _flat_bytes(node, points, layout, evaluator, group)
    reach = _access_effect(access).reach
    if reach == "opaque":
        # Through the pointer it is given, any byte of the allocation.
        return [np.arange(layout.storage_bytes, dtype=np.int64)] * points.count, False
    if reach == "coordinate":
        # The one element of the rank-zero tensor the subscript loads.
        element = layout.offset * layout.itemsize + np.arange(layout.itemsize)
        return [element.astype(np.int64)] * points.count, True
    index = node.args[1]
    if not isinstance(index, (list, tuple)):
        index = [index]
    entries = [entry for entry in index if entry is not None]
    if len(entries) != len(layout.shape):
        raise Skip("an index whose entries are not one per dimension")
    fakes = [e.meta.get("val") if isinstance(e, torch.fx.Node) else e for e in entries]
    sizes = [
        size
        for entry, size in zip(index, td.index_position_sizes(index), strict=True)
        if entry is not None
    ]
    group = evaluator.env.tensor_indexer_broadcast_group(fakes)
    grouped = (
        set()
        if group is None or all(t.ndim == 1 for t in group[1])
        else set(range(group[0], group[0] + len(group[1])))
    )
    exact = True
    # The terms (values, lanes inside their loops, stride, size) of each output
    # position: one per entry, the members of a broadcast group sharing one.
    positions: list[list[tuple[np.ndarray, np.ndarray, int, int, object]]] = []
    group_position = None
    dimension = 0
    for entry in index:
        if entry is None:
            unit = np.zeros((points.count, 1), np.int64)
            positions.append([(unit, unit == 0, 0, 1, None)])
            continue
        size, stride = layout.shape[dimension], layout.strides[dimension]
        value = _entry_values(evaluator, entry, size, sizes[dimension])
        term_group = dimension in grouped
        if value is None:
            # A data-dependent index may take any value of its dimension.
            exact, term_group = False, False
            lanes = np.arange(size, dtype=np.int64)
            value = _Value(np.broadcast_to(lanes, (points.count, size)))
        term = (*_full(value), stride, size, value.past)
        if term_group and group_position is not None:
            positions[group_position].append(term)
        else:
            group_position = len(positions) if term_group else group_position
            positions.append([term])
        dimension += 1
    factors = [_factor(terms) for terms in positions]
    mask = _explicit_mask(node)
    if mask is not None:
        try:
            if not exact:
                raise _DataDependent("index")
            factors = [_masked(factors, _full(evaluator.value(mask)))]
        except _DataDependent:
            # Lanes outside their dimension may be the ones the mask drops.
            exact = False
            factors = [(v, valid & inside, inside) for v, valid, inside in factors]
    flat = []
    for values, valid, inside in factors:
        if (outside := valid & ~inside).any():
            # In-bounds indexing is the language's contract: the oracle misread.
            raise Skip(
                f"an unmasked lane indexes outside its dimension ({values[outside][0]})"
            )
        flat.append((values.reshape(points.count, -1), valid.reshape(points.count, -1)))
    result = []
    lanes = np.arange(layout.itemsize, dtype=np.int64)
    for task in range(points.count):
        addresses = np.array([layout.offset], np.int64)
        for values, valid in flat:
            addresses = np.unique(
                (addresses[:, None] + values[task][valid[task]][None, :]).reshape(-1)
            )
        # Sorted, distinct element offsets give sorted, distinct bytes: the
        # bytes of one element end below the next element's.
        result.append((addresses[:, None] * layout.itemsize + lanes).reshape(-1))
    return result, exact


def _flat_group_bytes() -> dict[object, int]:
    """The packed loads, by the bytes of the group an offset counts (from the
    tensor's first element)."""
    from ..language import quantized_ops

    return {
        quantized_ops.load_bfloat16_x16_to_float16: 32,
        quantized_ops.load_float4_e2m1fn_x16_to_float16: 8,
    }


def _flat_bytes(
    node: torch.fx.Node,
    points: Points,
    layout: Layout,
    evaluator: _Evaluator,
    group: int,
) -> tuple[list[np.ndarray], bool]:
    """``task_bytes`` of a packed load: each offset's group of ``group``
    bytes, where its lane and its mask (if any) hold."""
    try:
        values, valid = _full(evaluator.value(node.args[1]))
        mask = node.args[2] if len(node.args) > 2 else None
        if mask is not None:
            kept, lanes = _full(evaluator.value(mask))
            values, valid, kept, lanes = np.broadcast_arrays(values, valid, kept, lanes)
            valid = valid & kept.astype(bool) & lanes
    except _DataDependent:
        whole = math.prod(layout.shape) * layout.itemsize
        span = np.arange(whole, dtype=np.int64) + layout.offset * layout.itemsize
        return [span] * points.count, False
    lanes = np.arange(group, dtype=np.int64)
    result = []
    for task in range(points.count):
        starts = layout.offset * layout.itemsize + group * values[task][valid[task]]
        result.append(np.unique((starts[:, None] + lanes).reshape(-1)))
    return result, True


def _factor(
    terms: list[tuple[np.ndarray, np.ndarray, int, int, object]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One output position's address term, the lanes the access runs, and
    those the language keeps inside their dimensions (a lane past a loop's
    end has no such contract: its address is what it is)."""
    rank = max(values.ndim for values, _valid, _stride, _size, _past in terms) - 1
    total, valid, inside = 0, True, True
    for values, lanes, stride, size, past in terms:
        values = _aligned(values, rank)
        total = total + values * stride
        valid = valid & _aligned(lanes, rank)
        kept = (values >= 0) & (values < size)
        if past is not None:
            kept = kept | _aligned(np.asarray(past), rank)
        inside = inside & kept
    return np.broadcast_arrays(total, valid, inside)


def _explicit_mask(node: torch.fx.Node) -> object:
    from ..language import memory_ops

    position = 2 if node.target is memory_ops.load else 3
    if node.target not in (memory_ops.load, memory_ops.store):
        return None
    if len(node.args) > position:
        return node.args[position]
    return node.kwargs.get("extra_mask")


def _masked(
    factors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    mask: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The factors over consecutive output dims as one, keeping the lanes an
    evaluated explicit mask (right-aligned to them) keeps."""
    rank = sum(values.ndim - 1 for values, _valid, _inside in factors)
    total, valid, inside, position = 0, True, True, 0
    for values, lanes, in_bounds in factors:
        own = values.ndim - 1
        shape = (len(values), *([1] * position), *values.shape[1:])
        shape = (*shape, *([1] * (rank - position - own)))
        total = total + values.reshape(shape)
        valid = valid & lanes.reshape(shape)
        inside = inside & in_bounds.reshape(shape)
        position += own
    values, lanes = mask
    if values.ndim - 1 > rank:
        raise Skip("a mask of more dims than its access")
    try:
        return np.broadcast_arrays(
            total, valid & _aligned(values.astype(bool) & lanes, rank), inside
        )
    except ValueError as error:
        raise Skip(f"a mask that does not broadcast to its access: {error}") from None


def _read_only(values: np.ndarray) -> np.ndarray:
    """``values``, marked read-only: the checker caches and shares it."""
    values.flags.writeable = False
    return values


def _union(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """The sorted union of sorted, duplicate-free byte arrays (what
    ``task_bytes`` gives per point), as ``np.unique`` of their concatenation
    computes it: one array is returned as it is, the same array given again
    (``task_bytes`` repeats one for every point) counts once, and the rest
    are merged by a stable sort, which runs in about linear time over a few
    sorted runs where ``np.unique``'s sort does not."""
    distinct = list({id(array): array for array in arrays}.values())
    if not distinct:
        return np.zeros(0, np.int64)
    if len(distinct) == 1:
        return distinct[0]
    merged = np.concatenate(distinct)
    merged.sort(kind="stable")
    keep = np.empty(merged.size, bool)
    keep[:1] = True
    np.not_equal(merged[1:], merged[:-1], out=keep[1:])
    return merged[keep]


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


def _axis_geometry(
    bound: BoundKernel, config: helion.Config
) -> dict[int, tuple[object, int]]:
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


def uniform_config(
    kernel: helion.Kernel, args: tuple[object, ...], block_size: int = 16
) -> helion.Config:
    """The default config with every searched block size ``block_size`` (a
    kernel's explicit sizes kept)."""
    import helion

    config = kernel.bind(args).config_spec.default_config().config
    config["block_sizes"] = [block_size] * len(config.get("block_sizes", []))
    return helion.Config(**config)


@contextlib.contextmanager
def coarsened(rung: int) -> Iterator[None]:
    """Relations on a coarser rung of the scheduler's ladder
    (``td.coarser_incidence``) while active."""
    instantiate = td.instantiate_symbolic_dependencies

    def relations(
        graph: td.TileDependencyGraph, **kwargs: object
    ) -> tuple[td.TileDependencyRelation, ...]:
        roots = kwargs["root_domains"]
        return tuple(
            dataclasses.replace(
                relation,
                incidence=td.coarser_incidence(
                    relation.incidence,
                    rung,
                    consumer_root=roots[relation.consumer_root],
                    producer_root=roots[relation.producer_root],
                )
                or relation.incidence,
            )
            if relation.incidence is not None
            else relation
            for relation in instantiate(graph, **kwargs)
        )

    with mock.patch.object(td, "instantiate_symbolic_dependencies", relations):
        yield


def check(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    *,
    runtime_args: tuple[object, ...] | None = None,
) -> Report:
    """Bind ``kernel`` to ``args`` and check its dependency graph, every
    dependency's incidence and the order of every overlapping pair of tasks at
    the instance (``runtime_args``: a call the binding serves, by default
    ``args``)."""
    bound = kernel.bind(args)
    host = bound.host_function
    graph = host.device_ir.tile_dependency_graph
    report = Report()
    if graph is None:
        report.unchecked.append("no tile dependency graph")
        return report
    hints, runtime = instance_values(bound, args, runtime_args)
    with bound.env, host:
        geometry = _axis_geometry(bound, config)

        def block_size(block_id: int) -> int:
            if block_id in geometry:
                return geometry[block_id][1]
            raise Skip(f"no block size for block {block_id}")

        root_domains, site_domains = td.instantiate_coordinate_domains(
            graph, axis_geometry=geometry
        )
        oracle = _Oracle(
            graph,
            hints,
            runtime,
            block_size,
            report,
            _loop_bounds(host, graph),
            root_domains,
            site_domains,
        )
        oracle.check_regions()
        missing = [root for root, d in enumerate(root_domains) if d is None]
        if missing:
            report.unchecked.append(f"no domain for roots {missing}")
            return report
        relations = td.instantiate_symbolic_dependencies(
            graph,
            root_domains=root_domains,
            site_domains=site_domains,
            prove_nonnegative=bound.env.known_nonnegative,
        )
        for relation in relations:
            oracle.check_relation(relation)
        # A megakernel's graph is built without phases (it keeps what an
        # hl.barrier() separates), so it is checked as one phase; otherwise
        # explicit hl.barrier() phases order roots.
        phases = (
            (0,) * len(root_domains)
            if host.device_ir.implicit_dependency_starts
            else _root_phases(host.device_ir.phases, len(root_domains))
        )
        oracle.check_order(relations, phases)
    return report


class _Oracle:
    def __init__(
        self,
        graph: td.TileDependencyGraph,
        hints: dict[sympy.Symbol, int],
        runtime: _Runtime,
        block_size: Callable[[int], int],
        report: Report,
        loops: dict[int, Any],
        root_domains: tuple[td.CoordinateDomain | None, ...],
        site_domains: tuple[td.CoordinateDomain | None, ...],
    ) -> None:
        self.graph = graph
        self.hints = hints
        self.runtime = runtime
        self.block_size = block_size
        self.report = report
        self.loops = loops
        self.root_domains = root_domains
        self.site_domains = site_domains
        self.cache: dict[tuple[int, int | None], Footprints] = {}
        # Per (access, site) and per access: the byte sets of each root task.
        # check_order reads them once per pair of accesses.
        self.site_bytes: dict[tuple[int, int | None], list[np.ndarray]] = {}
        self.all_site_bytes: dict[int, tuple[list[np.ndarray], bool]] = {}
        self.parents = control_flow_parent_ids(HostFunction.current().device_ir.graphs)

    def name(self, access: td.TileAccess) -> str:
        return f"{access.tensor_name} {access.kind} (root {access.root}, access {access.access_id})"

    def storage(self, access: td.TileAccess) -> object:
        """What the access's bytes are offsets in at the call: its argument's
        storage (arguments the compiler keeps apart may share one), else its
        allocation."""
        fake = _access_tensor(access)
        calls = {
            storage
            for storage, _ in self.runtime.input_storages.get(
                None if fake is None else fake.untyped_storage(), ()
            )
        }
        if len(calls) > 1:
            raise Skip("a view of inputs in different storages")
        return ("input", *calls) if calls else access.allocation_id

    def attempt(self, what: str, run: Callable[[], None]) -> None:
        try:
            run()
        except Skip as skip:
            self.report.unchecked.append(f"{what}: {skip}")

    def domain(self, access: td.TileAccess, site_id: int | None) -> td.CoordinateDomain:
        domain = (
            self.root_domains[access.root]
            if site_id is None
            else self.site_domains[site_id]
        )
        if domain is None:
            raise Skip(f"no domain for site {site_id} of {self.name(access)}")
        return domain

    def footprints(self, access: td.TileAccess, site_id: int | None) -> Footprints:
        key = (access.access_id, site_id)
        if key not in self.cache:
            points = Points.of(self.domain(access, site_id), self.hints)
            graphs = HostFunction.current().device_ir.graphs
            masks = td.loop_blocks(graphs, access.graph_id, self.parents)
            evaluator = _Evaluator(
                points, self.hints, self.block_size, self.loops, masks
            )
            layout = access_layout(access, self.hints, self.runtime)
            self.cache[key] = Footprints(
                points, *task_bytes(access, points, layout, evaluator)
            )
        return self.cache[key]

    def sites(self, access: td.TileAccess) -> tuple[int | None, ...]:
        return self.graph.site_ids_by_access[access.access_id] or (None,)

    def site_root_bytes(
        self, access: td.TileAccess, site_id: int | None
    ) -> list[np.ndarray]:
        """Per task of the access's root, its bytes at one site (read-only
        arrays, computed once)."""
        key = (access.access_id, site_id)
        if key not in self.site_bytes:
            root = Points.of(self.domain(access, None), self.hints)
            footprints = self.footprints(access, site_id)
            parts: list[list[np.ndarray]] = [[] for _ in range(root.count)]
            for task, values in zip(
                footprints.points.index_in(root), footprints.bytes, strict=True
            ):
                parts[task].append(values)
            self.site_bytes[key] = [_read_only(_union(p)) for p in parts]
        return self.site_bytes[key]

    def root_bytes(self, access: td.TileAccess) -> tuple[list[np.ndarray], bool]:
        """Per task of the access's root, its bytes over every site (read-only
        arrays, computed once)."""
        if access.access_id not in self.all_site_bytes:
            sites = self.sites(access)
            per_site = [self.site_root_bytes(access, site_id) for site_id in sites]
            self.all_site_bytes[access.access_id] = (
                [_read_only(_union(task)) for task in zip(*per_site, strict=True)],
                all(self.footprints(access, site_id).exact for site_id in sites),
            )
        return self.all_site_bytes[access.access_id]

    def check_relation(self, relation: td.TileDependencyRelation) -> None:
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
            self.report.failures.append(f"{what}: {relation.failure}")
            return

        def run() -> None:
            produced = self.footprints(producer, relation.producer_site_id)
            consumed = self.footprints(consumer, relation.consumer_site_id)
            domains = (
                self.domain(consumer, relation.consumer_site_id),
                self.domain(producer, relation.producer_site_id),
            )
            if (
                incidence.items_by_key.source_domain,
                incidence.items_by_key.target_domain,
            ) != domains or (
                incidence.keys_by_item is not None
                and (
                    incidence.keys_by_item.target_domain,
                    incidence.keys_by_item.source_domain,
                )
                != domains
            ):
                self.report.findings.append(
                    Finding("domain", f"{what}: not over its sites' domains")
                )
                return
            truth = overlap_matrix(consumed.bytes, produced.bytes)
            items = relation_matrix(
                incidence.items_by_key, consumed.points, produced.points, self.hints
            )
            if missing := int((truth & ~items).sum()):
                self.report.findings.append(
                    Finding("unsound", f"{what}: items miss {missing} task pairs")
                )
            if produced.exact and consumed.exact and (items == truth).all():
                self.report.exact += 1
            else:
                self.report.superset += 1
            if incidence.keys_by_item is not None:
                keys = relation_matrix(
                    incidence.keys_by_item,
                    produced.points,
                    consumed.points,
                    self.hints,
                )
                if missing := int((truth.T & ~keys).sum()):
                    self.report.findings.append(
                        Finding("unsound", f"{what}: keys miss {missing} task pairs")
                    )
                if differ := int((keys != items.T).sum()):
                    self.report.findings.append(
                        Finding(
                            "unpaired",
                            f"{what}: keys and items differ in {differ} pairs",
                        )
                    )
            self.check_counts(what, incidence, items, consumed.points, produced.points)
            ordered = incidence.with_key_major_order()
            if ordered is not incidence:
                self.check_counts(
                    f"{what} (key-major)",
                    ordered,
                    items,
                    consumed.points,
                    produced.points,
                )

        self.attempt(what, run)

    def check_counts(
        self,
        what: str,
        incidence: td.Incidence,
        items: np.ndarray,
        keys: Points,
        tasks: Points,
    ) -> None:
        """``count_by_key`` is each key's fan-in; ``grouped_items`` lists each
        key's items contiguously (in key order, for one key axis)."""
        fan_in = items.sum(axis=1)
        if incidence.count_by_key is not None:
            counts = value_map(incidence.count_by_key, keys, self.hints)
            if counts is None or not np.array_equal(counts, fan_in):
                shown = None if counts is None else sorted(set(counts.tolist()))
                self.report.findings.append(
                    Finding(
                        "count",
                        f"{what}: count_by_key {shown} vs fan-in {sorted(set(fan_in.tolist()))}",
                    )
                )
        order = incidence.grouped_items
        if order is None:
            return
        ordinals = Points.of(order.tasks_by_ordinal.source_domain, self.hints)
        forward = relation_matrix(order.tasks_by_ordinal, ordinals, tasks, self.hints)
        inverse = relation_matrix(order.ordinal_by_task, tasks, ordinals, self.hints)
        problem = None
        if not (
            (forward.sum(axis=0) == 1).all()
            and (forward.sum(axis=1) == 1).all()
            and np.array_equal(inverse, forward.T)
        ):
            problem = "its order is no bijection with its inverse"
        else:
            ordinal_of = forward.argmax(axis=0)
            spans = []
            for key in range(keys.count):
                held = np.sort(ordinal_of[items[key]])
                if held.size and held[-1] - held[0] + 1 != held.size:
                    problem = f"key {key}'s items are not contiguous"
                    break
                if held.size:
                    spans.append((int(held[0]), int(held[-1]) + 1))
            if problem is None and len(keys.axes) == 1 and spans != sorted(spans):
                problem = "keys are out of order"
            if problem is None and any(
                a[1] > b[0]
                for a, b in zip(sorted(spans), sorted(spans)[1:], strict=False)
            ):
                problem = "keys share items"
        if problem is not None:
            self.report.findings.append(Finding("grouped", f"{what}: {problem}"))

    def check_regions(self) -> None:
        """Every region contains the root's bytes; one called exact is them."""
        for access in self.graph.accesses:
            region = td._access_region(access, self.graph.task_families[access.root])
            if region.layout is None:
                continue
            self.attempt(
                f"region of {self.name(access)}",
                lambda access=access, region=region: self.check_region(access, region),
            )

    def check_region(self, access: td.TileAccess, region: td.AllocationRegion) -> None:
        _shape, strides, offset = region.layout
        bounds = [(int(begin), int(end)) for begin, end in region.coordinate_bounds]
        if (
            math.prod(max(0, end - begin) for begin, end in bounds)
            > _MAX_REGION_ELEMENTS
        ):
            raise Skip("a region too large to enumerate")
        itemsize = access.dtype.itemsize if access.dtype is not None else 1
        lanes = np.arange(itemsize, dtype=np.int64)

        def as_bytes(elements: np.ndarray) -> np.ndarray:
            return np.unique((elements[:, None] * itemsize + lanes).reshape(-1))

        elements = np.array([int(offset)], np.int64)
        for (begin, end), stride in zip(bounds, strides, strict=True):
            elements = (
                elements[:, None] + np.arange(begin, end, dtype=np.int64) * int(stride)
            ).reshape(-1)
        box = as_bytes(elements)
        interval = (
            None
            if region.address_interval is None
            else as_bytes(np.arange(*map(int, region.address_interval), dtype=np.int64))
        )
        per_task, exact = self.root_bytes(access)
        truth = _union(per_task)
        self.report.contained += 1
        for claim, claimed in (("coordinate box", box), ("address interval", interval)):
            if claimed is not None and (
                missing := np.setdiff1d(truth, claimed, assume_unique=True).size
            ):
                self.report.findings.append(
                    Finding(
                        "may",
                        f"{self.name(access)}: its {claim} misses {missing} bytes",
                    )
                )
        claims = [
            claimed
            for claimed, made in (
                (box, region.coordinates_are_exact),
                (interval, region.is_exact_contiguous),
            )
            if made
        ]
        if not claims:
            return
        if not exact:
            raise Skip("the exact bytes of a data-dependent index or mask")
        self.report.regions += 1
        for claimed in claims:
            if not np.array_equal(claimed, truth):
                self.report.findings.append(
                    Finding(
                        "must",
                        f"{self.name(access)}: exact region has {claimed.size} bytes, "
                        f"the root touches {truth.size}",
                    )
                )

    def position(self, site_id: int | None) -> int:
        """A site's place in its root task's program order: execution sites
        are numbered in pre-order, and root-level ones come first."""
        if site_id is None or self.graph.execution_sites[site_id].is_root:
            return -1
        return site_id

    def check_order(
        self, relations: tuple[td.TileDependencyRelation, ...], phases: tuple[int, ...]
    ) -> None:
        """Tasks of different roots touching common bytes, one writing, are
        ordered by a chain of relations (or explicit phases) whose last wait in
        the later task sits at or before the later access."""
        roots = [Points.of(domain, self.hints) for domain in self.root_domains]
        if any(points.count > _MAX_ORDER_TASKS for points in roots):
            self.report.unchecked.append("order: a root of too many tasks")
            return
        # (producer root, consumer root) -> consumer position -> task pairs.
        direct: dict[tuple[int, int], dict[int, np.ndarray]] = {}

        def edge(first: int, second: int, position: int) -> np.ndarray:
            shape = (roots[first].count, roots[second].count)
            by_position = direct.setdefault((first, second), {})
            return by_position.setdefault(position, np.zeros(shape, bool))

        for relation in relations:
            pairs = edge(
                relation.producer_root,
                relation.consumer_root,
                self.position(relation.consumer_site_id),
            )
            if relation.incidence is None:
                pairs[:] = True
                continue
            consumer = self.graph.accesses[relation.consumer_access_id]
            dependency = next(
                d
                for e in self.graph.edges
                for d in e.access_dependencies
                if d.dependency_id == relation.dependency_id
            )
            producer = self.graph.accesses[dependency.producer_access_id]
            try:
                keys = Points.of(
                    self.domain(consumer, relation.consumer_site_id), self.hints
                )
                items = Points.of(
                    self.domain(producer, relation.producer_site_id), self.hints
                )
                consumer_task, producer_task = np.nonzero(
                    relation_matrix(
                        relation.incidence.items_by_key, keys, items, self.hints
                    )
                )
                pairs[
                    items.index_in(roots[relation.producer_root])[producer_task],
                    keys.index_in(roots[relation.consumer_root])[consumer_task],
                ] = True
            except Skip as skip:
                self.report.unchecked.append(f"order: {skip}")
                return
        for first in range(len(roots)):
            for second in range(first + 1, len(roots)):
                if phases[first] != phases[second]:
                    edge(first, second, -1)[:] = True

        def closure(first: int, second: int, limit: int | None) -> np.ndarray:
            # Float products (BLAS) count paths exactly enough to be > 0.
            total = np.zeros((roots[first].count, roots[second].count), np.float32)
            for middle in range(first, second):
                for position, pairs in direct.get((middle, second), {}).items():
                    if limit is None or position <= limit:
                        total += reach[first, middle].astype(np.float32) @ pairs
            return total > 0

        # Earlier hops at root-task granularity; the last one is checked per
        # access position (check_pair).
        reach: dict[tuple[int, int], np.ndarray] = {}
        for first in range(len(roots)):
            reach[first, first] = np.eye(roots[first].count, dtype=bool)
            for second in range(first + 1, len(roots)):
                reach[first, second] = closure(first, second, None)
        accesses = self.graph.accesses
        storages: dict[int, object] = {}
        for access in accesses:
            self.attempt(
                f"storage of {self.name(access)}",
                lambda access=access: storages.__setitem__(
                    access.access_id, self.storage(access)
                ),
            )
        for earlier in accesses:
            for later in accesses:
                storage = storages.get(earlier.access_id)
                if (
                    earlier.root >= later.root
                    or storage is None
                    or storage != storages.get(later.access_id)
                    or (isinstance(storage, int) and storage < 0)
                    or "store" not in (earlier.kind, later.kind)
                    # A hint load waits for earlier writes; later writes need not wait.
                    or (earlier.kind == "load" and earlier.hint)
                ):
                    continue
                self.attempt(
                    f"order {self.name(earlier)} / {self.name(later)}",
                    lambda first=earlier, second=later: self.check_pair(
                        first, second, closure
                    ),
                )

    def check_pair(
        self,
        earlier: td.TileAccess,
        later: td.TileAccess,
        closure: Callable[[int, int, int | None], np.ndarray],
    ) -> None:
        produced = self.root_bytes(earlier)[0]
        self.report.ordered += 1
        for site_id in self.sites(later):
            truth = overlap_matrix(produced, self.site_root_bytes(later, site_id))
            reach = closure(earlier.root, later.root, self.position(site_id))
            if missing := int((truth & ~reach).sum()):
                self.report.findings.append(
                    Finding(
                        "unordered",
                        f"{self.name(earlier)} -> {self.name(later)}: {missing} "
                        "overlapping task pairs with no chain of relations",
                    )
                )
