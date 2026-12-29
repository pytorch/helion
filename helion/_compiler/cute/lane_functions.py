"""Exact values of integer expressions of a warp's lane and row.

``warp_gather`` admits a gather whose index, and a store whose subscript, is
an integer expression of the lane's tile index, the row's tile index and
constants, such as ``lane.index % 8``, ``lane.index - lane.index % 8``,
``2 * (row.index % 16)[:, None] + (lane.index % 8 // 4)[None, :]`` or, in a
subscript, ``row.index[:, None] + (lane.index // 8 * span)[None, :]``.
This module evaluates such an expression's FX producers at every lane of
the warp, and at every row of the row tile's range when the expression
reads the row, with exact integers (``numpy.int64``) and PyTorch's
semantics: ``//`` floors and ``%`` takes the divisor's sign, as CuTe's
``//`` (``arith.floordivsi``) and ``_cute_python_mod`` compute them.  An
expression of anything else (a loaded or computed value, a float, an
unsigned dtype, a size that is not a constant) has no value here, and
neither has one with an intermediate outside its dtype or the kernel's
coordinate type, so no wrapped value is compared or stored.

Each value also records the tile that each of its dims follows: ``LANE``,
``ROW``, or ``None`` for a dim along which the value does not vary: a dim
of one element, any dim of a constant (``hl.full([1, 32], k)``,
``hl.full([1, row.block_size], k)``), or such a dim broadcast to any
size.  The CuTe code computes one value per thread, reading a tile's index
as the thread's coordinate and passing a view's operand through; eager
PyTorch places values by their dims.  The two agree when every dim along
which the value varies follows the tile whose size it has.  An expression
that moves one tile's index to the other's dim (``lane.index[:, None]``
expanded over two tiles of 32) is exchanged between threads
(``rebound_dims.renamed_tile_dims``) and has no value here.

A Python number or a 0-d tensor operand that does not fit the dtype in
which eager computes the operation has no value either: eager and the CuTe
code convert it first, wrapping it (``x_int8 % 200`` divides by -56).
"""

from __future__ import annotations

import dataclasses
import operator
from typing import TYPE_CHECKING
from typing import Callable

import numpy as np
import sympy
import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from .dtypes import promotion_operand
from .fragment_vector_io import static_int
from .fragment_vector_io import static_strides

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment

LANE = "lane"
ROW = "row"
Dims = tuple["str | None", ...]

# Rows times 32 lanes evaluated at most: a row tile of more than 65,536 rows
# keeps the refusal of lane-chosen stores and of gather indices of the row.
MAX_GRID_POINTS = 2**21
# Magnitudes refused before an int64 operation could wrap.
_MAGNITUDE = 2**62
_DTYPES = (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64)

aten = torch.ops.aten
_CONVERT = torch.ops.prims.convert_element_type.default
_ARITHMETIC: dict[object, tuple[str, Callable[..., np.ndarray]]] = {
    aten.add.Tensor: ("add", operator.add),
    aten.add.Scalar: ("add", operator.add),
    aten.sub.Tensor: ("add", operator.sub),
    aten.sub.Scalar: ("add", operator.sub),
    aten.mul.Tensor: ("mul", operator.mul),
    aten.mul.Scalar: ("mul", operator.mul),
    aten.floor_divide.default: ("div", np.floor_divide),
    aten.remainder.Scalar: ("rem", np.remainder),
    aten.remainder.Tensor: ("rem", np.remainder),
    aten.bitwise_and.Tensor: ("bits", np.bitwise_and),
    aten.bitwise_and.Scalar: ("bits", np.bitwise_and),
    aten.bitwise_or.Tensor: ("bits", np.bitwise_or),
    aten.bitwise_or.Scalar: ("bits", np.bitwise_or),
    aten.bitwise_xor.Tensor: ("bits", np.bitwise_xor),
    aten.bitwise_xor.Scalar: ("bits", np.bitwise_xor),
    aten.logical_and.default: ("bool", np.logical_and),
    aten.logical_or.default: ("bool", np.logical_or),
    aten.eq.Tensor: ("compare", np.equal),
    aten.eq.Scalar: ("compare", np.equal),
    aten.ne.Tensor: ("compare", np.not_equal),
    aten.ne.Scalar: ("compare", np.not_equal),
    aten.lt.Tensor: ("compare", np.less),
    aten.lt.Scalar: ("compare", np.less),
    aten.le.Tensor: ("compare", np.less_equal),
    aten.le.Scalar: ("compare", np.less_equal),
    aten.gt.Tensor: ("compare", np.greater),
    aten.gt.Scalar: ("compare", np.greater),
    aten.ge.Tensor: ("compare", np.greater_equal),
    aten.ge.Scalar: ("compare", np.greater_equal),
}
_NEGATIONS = (aten.neg.default, aten.bitwise_not.default, aten.logical_not.default)
_CONJUNCTIONS = (aten.bitwise_and.Tensor, aten.logical_and.default)


@dataclasses.dataclass(frozen=True)
class LaneValue:
    """``value`` broadcasts to ``[rows, 32]``: element ``[r, l]`` is what the
    thread of row ``r`` and lane ``l`` computes.  ``dims`` names the tile
    that each logical dim of the tensor follows."""

    value: np.ndarray
    dims: Dims


def merge_dims(a: Dims, b: Dims) -> Dims | None:
    """The dims of a broadcast of ``a`` and ``b``, aligned from the right;
    ``None`` when a dim would follow both tiles."""
    width = max(len(a), len(b))
    a = (None,) * (width - len(a)) + a
    b = (None,) * (width - len(b)) + b
    merged: list[str | None] = []
    for x, y in zip(a, b, strict=True):
        if x is not None and y is not None and x != y:
            return None
        merged.append(x if x is not None else y)
    return tuple(merged)


def _magnitude(value: np.ndarray) -> int:
    """The largest absolute value, exactly (``np.abs`` keeps ``INT64_MIN``
    negative)."""
    if not value.size:
        return 0
    return max(abs(int(np.min(value))), abs(int(np.max(value))))


class LaneGrid:
    """Evaluates the FX nodes of a root whose lane tile covers the 32 lanes
    of a warp, at the row tile's index values ``rows`` (``None``: nothing
    evaluated may read the row)."""

    def __init__(
        self,
        env: CompileEnvironment,
        lane: int,
        row: int,
        rows: np.ndarray | None,
    ) -> None:
        self.env = env
        self.lane = lane
        self.row = row
        self.rows = rows
        self.shape = (1 if rows is None else len(rows), 32)
        self.coordinates = torch.iinfo(env.backend.tile_index_dtype(env.index_dtype))
        self.memo: dict[Node, LaneValue | None] = {}

    def threads(self) -> np.ndarray:
        """Each thread's number, ``[rows, 32]``."""
        return np.arange(self.shape[0] * 32, dtype=np.int64).reshape(self.shape)

    def tile(self, block: int | None) -> LaneValue | None:
        """The index of the lane or the row tile."""
        if block == self.lane:
            return LaneValue(np.arange(32, dtype=np.int64)[None, :], (LANE,))
        if block == self.row and self.rows is not None:
            return LaneValue(self.rows[:, None], (ROW,))
        return None

    def size_dim(self, size: object) -> str | None:
        """The tile whose size a dim of ``size`` elements has: ``None`` for
        one element or a size neither tile has."""
        if isinstance(size, Node):
            size = size.meta.get("val")
        if static_int(size) == 1:
            return None
        block = self.env.resolve_block_id(size)
        if block == self.lane:
            return LANE
        if block == self.row:
            return ROW
        return None

    def constant(self, value: object) -> int | None:
        if type(value) is int:
            return value
        if isinstance(value, torch.SymInt):
            known = static_int(value)
            if known is not None:
                return known
            # Module globals and closure constants of the definition.
            expr = value.node.expr
            if isinstance(expr, sympy.Expr):
                expr = self.env.definition_constants(expr)
                if isinstance(expr, sympy.Integer):
                    return int(expr)
        return None

    def integer(self, value: int) -> LaneValue | None:
        """A Python integer that fits the coordinates (so int64 as well)."""
        if not self.coordinates.min <= value <= self.coordinates.max:
            return None
        return LaneValue(np.array(value, dtype=np.int64), ())

    def value(self, node: object) -> LaneValue | None:
        if type(node) is bool:
            return LaneValue(np.array(node), ())
        if type(node) is int:
            return self.integer(node)
        if not isinstance(node, Node):
            return None
        if node not in self.memo:
            self.memo[node] = self.evaluate(node)
        return self.memo[node]

    def held(self, value: LaneValue, dtype: torch.dtype) -> LaneValue | None:
        """``value`` when each element fits ``dtype`` and the coordinates."""
        if value.value.dtype == np.bool_ or not value.value.size:
            return value
        low = max(self.coordinates.min, torch.iinfo(dtype).min)
        high = min(self.coordinates.max, torch.iinfo(dtype).max)
        if int(np.min(value.value)) < low or int(np.max(value.value)) > high:
            return None
        return value

    def evaluate(self, node: Node) -> LaneValue | None:
        target, args = node.target, node.args
        val = node.meta.get("val")
        if target is _tracing_ops._get_symnode:
            constant = self.constant(val)
            return None if constant is None else self.integer(constant)
        if not isinstance(val, torch.Tensor) or val.dtype not in _DTYPES:
            return None
        first = args[0] if args else None
        if target is tile_ops.tile_index:
            if not isinstance(first, Node):
                return None
            return self.tile(self.env.resolve_block_id(first.meta.get("val")))
        if target in (creation_ops.full, aten.full.default):
            fill = args[1]
            if not isinstance(first, (list, tuple)) or not isinstance(fill, int):
                return None
            # A constant varies along no dim, whatever its size: none of its
            # dims follows a tile (``hl.full([1, row.block_size], k)``).
            dims = (None,) * len(first)
            if val.dtype == torch.bool:
                return LaneValue(np.array(bool(fill)), dims)
            # A bool fill of an integer dtype is 0 or 1.
            filled = self.integer(int(fill))
            if filled is None:
                return None
            return self.held(LaneValue(filled.value, dims), val.dtype)
        if target is _CONVERT:
            operand = self.value(first)
            if operand is None or args[1] not in _DTYPES:
                return None
            if val.dtype == torch.bool:
                return LaneValue(np.not_equal(operand.value, 0), operand.dims)
            converted = LaneValue(operand.value.astype(np.int64), operand.dims)
            return self.held(converted, val.dtype)
        if target is view_ops.subscript or (
            # A subscript of a tile's index tensor traces as a load of it.
            target is memory_ops.load
            and isinstance(first, Node)
            and first.target is not _tracing_ops._host_tensor
            and len(args) >= 3
            and args[2] is None
        ):
            return self.subscript(self.value(first), args[1], val)
        if target is aten.unsqueeze.default:
            operand = self.value(first)
            if operand is None or type(args[1]) is not int:
                return None
            dims = list(operand.dims)
            dims.insert(args[1] % (len(dims) + 1), None)
            return self.shaped(operand.value, dims, val)
        if target is aten.expand.default:
            return self.expand(self.value(first), args[1], val)
        return self.arithmetic(node, val)

    def shaped(
        self, value: np.ndarray, dims: Sequence[str | None], val: torch.Tensor
    ) -> LaneValue | None:
        return LaneValue(value, tuple(dims)) if len(dims) == val.ndim else None

    def subscript(
        self, operand: LaneValue | None, entries: object, val: torch.Tensor
    ) -> LaneValue | None:
        """Unit dims inserted and full slices: each full slice keeps the next
        dim of the operand."""
        if operand is None or not isinstance(entries, (list, tuple)):
            return None
        rest = list(operand.dims)
        dims: list[str | None] = []
        for entry in entries:
            if entry is None:
                dims.append(None)
            elif isinstance(entry, slice) and entry == slice(None) and rest:
                dims.append(rest.pop(0))
            else:
                return None
        return self.shaped(operand.value, [*dims, *rest], val)

    def expand(
        self, operand: LaneValue | None, sizes: object, val: torch.Tensor
    ) -> LaneValue | None:
        if (
            operand is None
            or not isinstance(sizes, (list, tuple))
            or len(sizes) < len(operand.dims)
        ):
            return None
        lead = len(sizes) - len(operand.dims)
        dims: list[str | None] = []
        for i, size in enumerate(sizes):
            old = operand.dims[i - lead] if i >= lead else None
            # A dim along which the value varies stays with its tile.
            if old is not None and size != -1 and self.size_dim(size) != old:
                return None
            # One along which it does not, kept (-1) or broadcast to any
            # size, follows none.
            dims.append(old)
        return self.shaped(operand.value, dims, val)

    def arithmetic(self, node: Node, val: torch.Tensor) -> LaneValue | None:
        target, args, kwargs = node.target, node.args, dict(node.kwargs)
        if target in _NEGATIONS:
            operand = self.value(args[0]) if len(args) == 1 and not kwargs else None
            if operand is None:
                return None
            if operand.value.dtype == np.bool_:
                if target is aten.neg.default:
                    return None
                return LaneValue(~operand.value, operand.dims)
            if target is aten.logical_not.default:
                return LaneValue(np.equal(operand.value, 0), operand.dims)
            if target is aten.neg.default and _magnitude(operand.value) >= _MAGNITUDE:
                return None
            negated = -operand.value if target is aten.neg.default else ~operand.value
            return self.held(LaneValue(negated, operand.dims), val.dtype)
        if (
            target is aten.div.Tensor_mode
            and kwargs.pop("rounding_mode", None) == "floor"
        ):
            kind, op = "div", np.floor_divide
        elif target in _ARITHMETIC:
            kind, op = _ARITHMETIC[target]
        else:
            return None
        if kwargs or len(args) != 2:
            return None
        a, b = self.value(args[0]), self.value(args[1])
        if a is None or b is None:
            return None
        dims = merge_dims(a.dims, b.dims)
        if dims is None or len(dims) != val.ndim:
            return None
        # Eager first converts both operands to the dtype it computes in,
        # which a Python number or a 0-d tensor need not fit: it wraps
        # (``x_int8 % 200`` divides by -56), and has no value here.
        left, right = promotion_operand(args[0]), promotion_operand(args[1])
        if left is None or right is None:
            return None
        computed = torch.result_type(left, right)
        if computed != torch.bool and (
            computed not in _DTYPES
            or self.held(a, computed) is None
            or self.held(b, computed) is None
        ):
            return None
        booleans = (a.value.dtype == np.bool_) + (b.value.dtype == np.bool_)
        if kind in ("compare", "bool") or (kind == "bits" and booleans == 2):
            return LaneValue(op(a.value, b.value), dims)
        if booleans:
            return None
        x, y = _magnitude(a.value), _magnitude(b.value)
        if kind in ("div", "rem") and np.any(b.value == 0):
            return None
        # ``INT64_MIN // -1`` overflows, so a dividend of that magnitude is
        # refused.  ``%`` refuses either operand of that magnitude, which
        # is conservative: ``INT64_MIN % -1`` is 0 in eager and in the CuTe
        # code (``python_mod``).
        bound = {
            "add": x + y,
            "mul": x * y,
            "div": x,
            "rem": max(x, y),
            "bits": 2 * max(x, y),
        }
        if bound[kind] >= _MAGNITUDE:
            return None
        return self.held(LaneValue(op(a.value, b.value), dims), val.dtype)

    def may_hold(self, mask: object, dims: Dims) -> np.ndarray | None:
        """Where ``mask`` may be true, ``[rows, 32]``: exact where it is a
        function of the lane and the row, true wherever it reads anything
        else, so a superset of the threads it lets through.  ``None`` when an
        exact part has a dim that does not follow ``dims``."""
        if mask is None or mask is True:
            return np.ones(self.shape, dtype=np.bool_)
        exact = self.value(mask)
        if exact is not None and exact.value.dtype == np.bool_:
            if merge_dims(exact.dims, dims) != dims:
                return None
            return np.broadcast_to(exact.value, self.shape)
        if isinstance(mask, Node) and mask.target in _CONJUNCTIONS and not mask.kwargs:
            left, right = (self.may_hold(arg, dims) for arg in mask.args)
            if left is None or right is None:
                return None
            return left & right
        return np.ones(self.shape, dtype=np.bool_)


def reads_tile(node: object, env: CompileEnvironment, block: int) -> bool:
    """Whether ``node``'s producers read the index of tile ``block``."""
    seen: set[Node] = set()
    pending: list[object] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, (list, tuple)):
            pending.extend(current)
            continue
        if not isinstance(current, Node) or current in seen:
            continue
        seen.add(current)
        first = current.args[0] if current.args else None
        if (
            current.target is tile_ops.tile_index
            and isinstance(first, Node)
            and env.resolve_block_id(first.meta.get("val")) == block
        ):
            return True
        if current.target is not _tracing_ops._host_tensor:
            pending.extend(current.args)
    return False


def row_values(
    env: CompileEnvironment, begin: object, end: object
) -> np.ndarray | None:
    """The row tile's index values, when its range is constant and short
    enough to evaluate (``MAX_GRID_POINTS``)."""
    bounds: list[int] = []
    for bound in (begin, end):
        if bound is None:
            return None
        expr = env.definition_constants(sympy.sympify(bound))
        if not isinstance(expr, sympy.Integer):
            return None
        bounds.append(int(expr))
    first, stop = bounds
    if not 0 < stop - first <= MAX_GRID_POINTS // 32:
        return None
    return np.arange(first, stop, dtype=np.int64)


def store_writes(
    grid: LaneGrid, store: Node
) -> tuple[torch.Tensor, np.ndarray, np.ndarray] | None:
    """The tensor a store writes, the element of its storage that each thread
    writes (``[rows, 32]`` offsets), and where the thread may write.

    The subscript's dims stand as Helion lays them out: a tile along a dim
    of its own, and so each of several one-dimensional index tensors
    (``tensor_indexers_are_cartesian``), other index tensors broadcast
    together where the first of them stands
    (``tensor_indexer_broadcast_group``).  Every dim of more than one
    element follows one tile, and no tile two dims.  Every index of a thread
    that may write is inside its dim (eager PyTorch raises for an index past
    the dim and wraps a negative one, where the CuTe code writes outside the
    tensor), and the offset the CuTe code adds to the tensor's pointer fits
    the kernel's coordinate type.  Otherwise, and for a slice or a 0-d index
    tensor, the store has no evaluation."""
    env = grid.env
    target, indexes = store.args[:2]
    mask = store.args[3] if len(store.args) > 3 else None
    if not isinstance(target, Node) or not isinstance(indexes, (list, tuple)):
        return None
    tensor = target.meta.get("val")
    if not isinstance(tensor, torch.Tensor) or len(indexes) != tensor.ndim:
        return None
    strides = static_strides(env, tensor)
    offset = static_int(tensor.storage_offset())
    extents = [static_int(size) for size in tensor.shape]
    if strides is None or offset is None or None in extents:
        return None
    values: list[LaneValue] = []
    fakes: list[object] = []
    for entry in indexes:
        if isinstance(entry, Node) and entry.target is _tracing_ops._get_symnode:
            value = grid.tile(env.resolve_block_id(entry.meta.get("val")))
            fakes.append(None)
        elif type(entry) is int:
            value = grid.value(entry)
            fakes.append(entry)
        elif isinstance(entry, Node) and isinstance(
            fake := entry.meta.get("val"), torch.Tensor
        ):
            value = grid.value(entry) if fake.ndim else None
            fakes.append(fake)
        else:
            return None
        if value is None or value.value.dtype == np.bool_:
            return None
        values.append(value)
    group = env.tensor_indexer_broadcast_group(fakes)
    # Several 1-D index tensors run along a dim each, as without a group
    # (``tensor_indexers_are_cartesian``).
    if group is not None and env.tensor_indexers_are_cartesian(group[1]):
        group = None
    shared: Dims | None = ()
    if group is not None:
        for value, fake in zip(values, fakes, strict=True):
            if isinstance(fake, torch.Tensor):
                shared = merge_dims(shared, value.dims) if shared is not None else None
    out_dims: list[str | None] = []
    for position, (value, fake) in enumerate(zip(values, fakes, strict=True)):
        if group is not None and isinstance(fake, torch.Tensor):
            if shared is None:
                return None
            if position == group[0]:
                out_dims.extend(shared)
        elif type(fake) is not int:
            if len(value.dims) != 1:
                return None
            out_dims.extend(value.dims)
    labelled = [dim for dim in out_dims if dim is not None]
    if len(labelled) != len(set(labelled)):
        return None
    # A dim of the subscript that follows no tile has one element: each
    # thread writes the element of its own coordinates.  A constant index's
    # dim of more than one element (``hl.zeros([1, 32])``), which follows
    # no tile, may stand beside a tile's dim in the broadcast, not alone.
    for value, fake in zip(values, fakes, strict=True):
        if isinstance(fake, torch.Tensor):
            dims = value.dims if group is None or shared is None else shared
            placed = dims[len(dims) - fake.ndim :]
            if any(
                dim is None and static_int(size) != 1
                for dim, size in zip(placed, fake.shape, strict=True)
            ):
                return None
    active = grid.may_hold(mask, tuple(out_dims))
    if active is None:
        return None
    relative = np.array(0, dtype=np.int64)
    bound = 0
    for value, stride, extent in zip(values, strides, extents, strict=True):
        assert extent is not None
        if np.any(active & ((value.value < 0) | (value.value >= extent))):
            return None
        bound += _magnitude(value.value) * abs(stride)
        if bound >= _MAGNITUDE:
            return None
        relative = relative + value.value * stride
    relative = np.broadcast_to(relative, grid.shape)
    written = relative[active]
    if written.size and (
        int(written.min()) < grid.coordinates.min
        or int(written.max()) > grid.coordinates.max
    ):
        return None
    return tensor, relative + offset, active


def owned_writes(grid: LaneGrid, lane_chosen: list[Node], nodes: list[Node]) -> bool:
    """Whether, in every storage that a store of ``lane_chosen`` writes, no
    element is written by two threads, counting every store of ``nodes`` to
    it, and nothing else in ``nodes`` (a load, any other use) touches it.

    A thread may write one element twice: stores keep its program order.
    No read of such a storage means no write can race one.  The storages
    are those of the kernel's tensors: arguments that alias one another
    are taken as distinct, as elsewhere in Helion.  A tensor that the host
    code selects touches every storage that it can have at a launch
    (``tensor_storage_alternatives``).  A counted store goes into the
    storage of an argument or of an allocation of the host code
    (``tensor_storage_is_compiler_allocated``) whose provenance no opaque
    host call discarded (``tensor_storage_provenance``), so not through a
    selection, whose storage is the trace's own: an opaque call may return
    a view of any storage that exists when it runs, and discards the
    provenance of those it knows, so a tensor that it may have returned
    can alias only a storage that such a store does not write.  No store
    is counted once the host code points a tensor at another storage
    (``host_changed_tensor_storage``).  The stores into one storage go
    through one tensor: the traced storage offset of an argument need not
    be its launch's, and a view of any storage may be placed by a host
    value read at the trace (an ``as_strided`` of it), so the traced
    offsets of two views need not place them as the launch does; one
    tensor's addresses all move alike."""
    env = grid.env
    if env.host_changed_tensor_storage:
        return False

    inputs = {tensor.untyped_storage(): None for tensor in env.input_sources}

    def unplaced(tensor: torch.Tensor) -> bool:
        # A selection's storage, which the trace makes up, is neither.
        return env.tensor_storage_provenance(tensor) is None or not (
            env.tensor_storage_is_compiler_allocated(tensor)
            or tensor.untyped_storage() in inputs
            and not env.tensor_may_select_storage(tensor)
        )

    writes: dict[Node, tuple[torch.Tensor, np.ndarray, np.ndarray]] = {}
    for store in lane_chosen:
        found = store_writes(grid, store)
        if found is None or unplaced(found[0]):
            return False
        writes[store] = found
    storages = {tensor.untyped_storage(): None for tensor, _, _ in writes.values()}

    def written(node: Node) -> bool:
        tensor = node.meta.get("val")
        return (
            node.target is _tracing_ops._host_tensor
            and isinstance(tensor, torch.Tensor)
            and any(
                storage in storages
                for storage in env.tensor_storage_alternatives(tensor)
            )
        )

    for node in nodes:
        for used in node.all_input_nodes:
            if not written(used):
                continue
            if node.target is not memory_ops.store or node.args[0] is not used:
                return False
            if node not in writes:
                found = store_writes(grid, node)
                if found is None or unplaced(found[0]):
                    return False
                writes[node] = found
    threads = grid.threads()
    for storage in storages:
        stored = [
            write for write in writes.values() if write[0].untyped_storage() == storage
        ]
        if len({id(tensor) for tensor, _, _ in stored}) > 1:
            return False
        flat = np.concatenate([address[active] for _, address, active in stored])
        by = np.concatenate([threads[active] for _, _, active in stored])
        order = np.lexsort((by, flat))
        flat, by = flat[order], by[order]
        if np.any((flat[1:] == flat[:-1]) & (by[1:] != by[:-1])):
            return False
    return True
