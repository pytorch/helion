"""Split a flattened gather index into a lane-invariant row term and a tile lane.

``hl.load(x_flat, [(starts[:, None] + tile_k.index[None, :])[:, :, None] * M
+ tile_m.index[None, None, :]])`` gathers rows of a flattened 2-D tensor: the
index tensor is ``X + tile_m.index`` where ``X`` is broadcast along the
``tile_m`` dimension and the tile term is broadcast along every other one.
Along ``tile_m`` the gathered addresses are contiguous (the tile index has
unit coefficient), so a vector of V consecutive lanes is one V-wide packet
whenever ``X`` is a multiple of V elements and the tensor's base is aligned.

The generic lowering lifts the whole index tensor into one scalar per lane,
which hides the tile term from the address analyses: the V-loop sink
(``cute/sink_vector_loops.py``) widens a load only when the vectorized
block's own per-element index variable appears in the pointer.  The load
lowering uses :func:`match_flat_gather_lane` to emit the pointer as
``base + X * stride + tile_index * stride`` instead, with the same value
modulo the index width.

The matcher reads the top add of the index only.  The same sum written
with the tile index first, ``tile_m.index[None, None, :] + a + b``, traces
to the chain ``(tile_m.index + a) + b``, which has no node for ``X = a +
b``: before the graphs are lowered, :func:`reassociate_flat_gather_lanes`
rewrites each load and store index of a stride-1 dim that is such a chain,
with a row of whole packets by factors the binding fixes, into ``(a + b) +
tile_m.index``, the form every caller of the matcher reads.  A lane inside
a narrower add of the chain (the int32 ``160 + tile_x.index`` of an int64
sum by a loaded index) joins it where no partial sum of that add can wrap
(:class:`_PrefixBounds`).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING
from typing import cast

import sympy
import torch
from torch._dynamo.source import LocalSource
from torch.fx import Node

from ..._compat import shape_env_size_hint
from ..._utils import eval_guard_source
from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..compile_environment import CompileEnvironment
from .analysis.match_common import node_tensor
from .gathered_bounds import _adds_unit_dims
from .gathered_bounds import outer_value

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Hashable
    from collections.abc import Sequence

    from torch.fx.node import Argument

    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo

_INTEGER_DTYPES = frozenset(
    {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64}
)
_PASSTHROUGH_TARGETS = (
    _tracing_ops._new_var,
    torch.ops.aten.unsqueeze.default,
    torch.ops.prims.convert_element_type.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
)
_ADD_TARGETS = (operator.add, torch.ops.aten.add.Tensor)
_SUB_TARGETS = (operator.sub, torch.ops.aten.sub.Tensor)
_MUL_TARGETS = (operator.mul, torch.ops.aten.mul.Tensor)


@dataclass(frozen=True)
class FlatGatherLaneSplit:
    """``index = row + tile_index(lane_block_id)`` broadcast along ``lane_dim``."""

    row: Node
    lane_block_id: int
    lane_dim: int


def _is_broadcast_subscript(subscripts: object) -> bool:
    return isinstance(subscripts, (list, tuple)) and all(
        item is None or (isinstance(item, slice) and item == slice(None))
        for item in subscripts
    )


def _is_broadcast_view(node: Node, *, tile_index_loads: bool = True) -> bool:
    if node.target is view_ops.subscript:
        return _is_broadcast_subscript(node.args[1])
    if node.target is memory_ops.load:
        # ``tile.index[:, None]`` of a root grid tile, in the root graph or
        # in a device loop under it: subscripting that index traces to an
        # unmasked ``hl.load`` of the ``tile_index`` node, not to
        # ``view_ops.subscript`` (as a device loop's own tile index does).
        # Only that operand: a load of a tensor reads memory.
        operand = node.args[0]
        return (
            tile_index_loads
            and isinstance(operand, Node)
            and operand.target is tile_ops.tile_index
            and len(node.args) >= 2
            and _is_broadcast_subscript(node.args[1])
            and all(arg is None for arg in node.args[2:])
            and not any(value is not None for value in node.kwargs.values())
        )
    return node.target in _PASSTHROUGH_TARGETS


def _block_id_of_size(env: CompileEnvironment, size: object) -> int | None:
    """The block whose size symbol ``size`` is (no host-function context needed:
    the autotuner heuristics ask outside codegen)."""
    if not isinstance(size, torch.SymInt):
        return None
    expr = size._sympy_()
    for block_id, info in enumerate(env.block_sizes):
        var = info.var
        if isinstance(var, torch.SymInt) and var._sympy_() == expr:
            return block_id
    return None


def _tile_index_block(
    node: object,
    env: CompileEnvironment,
    *,
    tile_index_loads: bool = True,
    graphs: Sequence[GraphInfo] = (),
) -> int | None:
    """The block id of a (broadcast view of a) bare ``tile_index`` node;
    ``tile_index_loads`` and ``graphs`` as for :func:`match_flat_gather_lane`."""
    current = outer_value(node, graphs)
    while isinstance(current, Node) and current.op == "call_function":
        if current.target is tile_ops.tile_index:
            value = node_tensor(current)
            if value is None or value.ndim != 1:
                return None
            return _block_id_of_size(env, value.shape[0])
        if not _is_broadcast_view(current, tile_index_loads=tile_index_loads):
            return None
        current = outer_value(current.args[0], graphs)
    return None


def _keeps_index_values(node: object, graphs: Sequence[GraphInfo] = ()) -> bool:
    """Whether the views between ``node`` and the ``tile_index`` under it
    keep every index value: a dtype conversion among them must be to an
    integer dtype that holds every value of the one it converts (``int32``
    to ``int64``), not one that can wrap an index (``int32`` to ``uint8``).
    An index is not negative, so the dtypes' largest values decide."""
    current = outer_value(node, graphs)
    while isinstance(current, Node) and current.target is not tile_ops.tile_index:
        if current.target is torch.ops.prims.convert_element_type.default:
            source = node_tensor(current.args[0])
            converted = node_tensor(current)
            if (
                source is None
                or converted is None
                or source.dtype not in _INTEGER_DTYPES
                or converted.dtype not in _INTEGER_DTYPES
                or torch.iinfo(converted.dtype).max < torch.iinfo(source.dtype).max
            ):
                return False
        current = outer_value(current.args[0], graphs)
    return True


def _scalar(value: object) -> int | torch.SymInt | None:
    """The integer scalar ``value`` stands for: an int, or a node whose value
    is one (``_get_symnode``, ``sym_size.int``)."""
    if type(value) is int:
        return value
    if isinstance(value, Node):
        scalar = value.meta.get("val")
        if isinstance(scalar, (int, torch.SymInt)) and not isinstance(scalar, bool):
            return scalar
    return None


def _input_metadata_symbols(env: CompileEnvironment) -> set[sympy.Basic]:
    """The symbols of the input tensors' sizes and strides."""
    symbols: set[sympy.Basic] = set()
    for tensor in env.input_sources:
        for value in (*tensor.shape, *tensor.stride()):
            if isinstance(value, torch.SymInt):
                symbols.update(value._sympy_().free_symbols)
    return symbols


def _static_int(
    value: object, env: CompileEnvironment, *, hints: bool = False
) -> int | None:
    """``value`` as a static int: specialized symbols resolve; with ``hints``
    any symbol takes its size hint (a seed heuristic that will specialize the
    bound kernel on the input metadata may read it that way)."""
    scalar = _scalar(value)
    if scalar is None:
        return None
    if isinstance(scalar, int):
        return scalar
    resolved = env.specialize_expr(sympy.sympify(scalar))
    if isinstance(resolved, sympy.Integer):
        return int(resolved)
    if hints and scalar._sympy_().free_symbols <= _input_metadata_symbols(env):
        return int(shape_env_size_hint(env.shape_env, scalar._sympy_()))
    return None


def match_flat_gather_lane(
    index: object,
    env: CompileEnvironment,
    *,
    tile_index_loads: bool = True,
    broadcast_terms: bool = True,
    graphs: Sequence[GraphInfo] = (),
) -> FlatGatherLaneSplit | None:
    """Match an integer index tensor ``row + tile_index(block)``.

    The tile term must be the bare ``tile_index`` of a block (through
    broadcasting views only) whose extent is the only non-unit dimension of
    the term, and ``row`` must be a size-1 broadcast along that dimension, so
    the lane coordinate enters the index with unit coefficient and the rest
    of the index does not change with the lane.  Anything else (a scaled or
    shifted lane term, a lane term inside a product, a second occurrence of
    the lane, a lane term converted to a dtype that can wrap it) returns
    None: callers address the lane with the block's own index.  Without
    ``tile_index_loads`` the views of the tile term are view subscripts
    only, not the ``hl.load`` a root grid tile's ``tile.index[:, None]``
    traces to.  Without ``broadcast_terms`` both terms must have the
    index's rank, where the add otherwise broadcasts a term of lower rank
    from the right.  With ``graphs``, those being lowered, an input of a
    rolled reduction's loop graph is the value it stands for: the tile index
    of ``x_flat[1024 * hl.arange(m)[:, None] + tile_n.index]`` in a sum over
    its rows, traced ahead of the loop.
    """
    if not isinstance(index, Node) or index.op != "call_function":
        return None
    if index.target not in _ADD_TARGETS or len(index.args) != 2:
        return None
    if index.kwargs.get("alpha", 1) != 1 or set(index.kwargs) - {"alpha"}:
        return None
    index_value = node_tensor(index)
    if index_value is None or index_value.dtype not in _INTEGER_DTYPES:
        return None
    for lane_term, row in (index.args, index.args[::-1]):
        block_id = _tile_index_block(
            lane_term, env, tile_index_loads=tile_index_loads, graphs=graphs
        )
        if (
            block_id is None
            or not isinstance(row, Node)
            or not _keeps_index_values(lane_term, graphs)
        ):
            continue
        lane_value = node_tensor(lane_term)
        row_value = node_tensor(row)
        if lane_value is None or row_value is None:
            continue
        if row_value.dtype not in _INTEGER_DTYPES:
            continue
        ndim = index_value.ndim
        if lane_value.ndim > ndim or row_value.ndim > ndim:
            continue
        if not broadcast_terms and (lane_value.ndim, row_value.ndim) != (ndim, ndim):
            continue
        # The add broadcasts its operands from the right: a 1-D tile index
        # beside a [tile_z, tile_y, tile_r, 1] row varies along the last dim
        # (helion.inductor's flat subscripts add the innermost tile's index
        # unreshaped, HelionKernel.flat_subscript()).
        lane_dim = _lane_dim(lane_value, ndim)
        if lane_dim is None or not _is_one(_aligned_shape(row_value, ndim)[lane_dim]):
            continue
        return FlatGatherLaneSplit(row=row, lane_block_id=block_id, lane_dim=lane_dim)
    return None


def _add_operands(node: object, dtype: torch.dtype) -> tuple[object, object] | None:
    """The operands of ``node`` when it adds two values (``alpha`` 1) into
    an integer tensor of ``dtype``; None otherwise."""
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target not in _ADD_TARGETS
        or len(node.args) != 2
        or node.kwargs.get("alpha", 1) != 1
        or set(node.kwargs) - {"alpha"}
    ):
        return None
    value = node_tensor(node)
    if value is None or value.dtype is not dtype:
        return None
    return node.args[0], node.args[1]


def _is_one(size: object) -> bool:
    return isinstance(size, int) and size == 1


def _aligned_shape(value: torch.Tensor, ndim: int) -> tuple[int | torch.SymInt, ...]:
    """``value``'s shape padded on the left to ``ndim`` dims, as an add
    broadcasts it."""
    return (1,) * (ndim - value.ndim) + tuple(value.shape)


def _lane_dim(value: torch.Tensor, ndim: int) -> int | None:
    """The one dim of ``value``'s shape aligned to ``ndim`` dims
    (``_aligned_shape``) whose extent is not 1, or None."""
    dims = [
        dim for dim, size in enumerate(_aligned_shape(value, ndim)) if not _is_one(size)
    ]
    return dims[0] if len(dims) == 1 else None


def _broadcast_shape(
    left: Sequence[int | torch.SymInt], right: Sequence[int | torch.SymInt]
) -> list[int | torch.SymInt] | None:
    """The shape an add of values of shapes ``left`` and ``right`` has, or
    None where two sizes are not plainly equal."""
    ndim = max(len(left), len(right))
    shape: list[int | torch.SymInt] = []
    for a, b in zip(
        (1,) * (ndim - len(left)) + tuple(left),
        (1,) * (ndim - len(right)) + tuple(right),
        strict=True,
    ):
        if _is_one(a):
            shape.append(b)
        elif (
            _is_one(b)
            or a is b
            or (isinstance(a, int) and isinstance(b, int) and a == b)
            or (
                isinstance(a, torch.SymInt)
                and isinstance(b, torch.SymInt)
                and a._sympy_() == b._sympy_()
            )
        ):
            shape.append(a)
        else:
            return None
    return shape


@dataclass(frozen=True)
class _AddChain:
    """An integer add chain at a load or store index
    (:func:`_flat_gather_chain`)."""

    # The terms, left to right, each with the add it is an operand of.
    terms: list[tuple[object, Node]]
    # The adds, the chain's root first.
    adds: list[Node]
    # The position in ``terms`` of the lane term.
    lane: int


# The most terms a chain :func:`_flat_gather_chain` reads may hold.  A chain
# reaches an add it uses twice twice, ``t + t``, so k doublings of a value
# would give 2**k terms; a longer chain keeps its order.
_MAX_CHAIN_TERMS = 64

# An interval of integers: its least and its greatest value.
_Interval = tuple[int, int]
# How many operations deep :class:`_PrefixBounds` reads a value.
_MAX_BOUND_DEPTH = 64
_BOUNDED_ARITHMETIC = (
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.mul.Tensor,
)
_BOUNDED_DIVISIONS = (torch.ops.aten.div.Tensor_mode, torch.ops.aten.remainder.Scalar)


def _holds_values_of(dtype: torch.dtype, wider: torch.dtype) -> bool:
    """Whether the integer dtype ``wider`` holds every value of ``dtype``."""
    narrow, wide = torch.iinfo(dtype), torch.iinfo(wider)
    return wide.min <= narrow.min and narrow.max <= wide.max


def _is_lane_term(term: object, env: CompileEnvironment) -> bool:
    """Whether ``term`` is a bare tile index, through views that keep its
    values: a term the matcher may take for the lane."""
    return _tile_index_block(term, env) is not None and _keeps_index_values(term)


class _PrefixBounds:
    """The interval of an integer value of a traced graph on every lane the
    masks of the tiles it reads admit, for the narrower adds of an index's
    add chain (:func:`_flat_gather_chain`).

    A tile's index lies in ``[0, extent)`` on each lane its mask admits (on
    every lane, where the strategy elides the mask because none reaches the
    extent) when every loop over its block starts at 0
    (``DeviceIR.noncanonical_task_origin_block_ids`` names each block a loop
    starts elsewhere or strides over) and the block's extent is static.  The
    operations are those ``gathered_bounds._interval`` reads at codegen, read
    here before the graphs are lowered: constants and specialized sizes;
    views that keep a value's elements and the dim of each tile it reads
    (``None`` / ``:`` subscripts, unit dims added, ``_new_var``, a root
    tile's ``tile.index[:, None]`` load) and integer conversions; ``+``,
    ``-`` and ``*``; ``//`` and ``%`` of a nonnegative value by a positive
    constant.  Every node's interval lies inside its own dtype, so no step
    of it wraps.  Anything else has no interval: a loaded value, an ``int``
    argument, a dynamic size, a tile that starts elsewhere or has a dynamic
    or data-dependent extent.  The results are memoized, so a graph's chains
    are read in time linear in its nodes."""

    def __init__(self, env: CompileEnvironment, noncanonical: Collection[int]) -> None:
        self._env = env
        self._noncanonical = noncanonical
        self._intervals: dict[Node, _Interval | None] = {}
        self._lanes: dict[Node, bool] = {}

    def flattens(self, node: object, dtype: torch.dtype) -> torch.dtype | None:
        """The dtype of ``node`` where it is an add of an integer dtype that
        ``dtype`` holds and is not, with a lane term among the terms of its
        adds (:meth:`_holds_lane`), and an interval: no partial sum of it
        and no term leaves its dtype on a lane the masks of its tiles admit,
        so its terms summed in ``dtype`` give its value there.  None
        otherwise."""
        value = node_tensor(node)
        if (
            value is None
            or value.dtype is dtype
            or value.dtype not in _INTEGER_DTYPES
            or not _holds_values_of(value.dtype, dtype)
            or _add_operands(node, value.dtype) is None
        ):
            return None
        assert isinstance(node, Node)
        if not self._holds_lane(node) or self.interval(node) is None:
            return None
        return value.dtype

    def _holds_lane(self, node: Node) -> bool:
        """Whether a lane term is an operand of the integer add ``node`` or,
        through adds of its dtype or narrower ones, a term of it.  Walked
        with an explicit stack and memoized per add, so a chain of adds of
        any depth takes time linear in its adds and no Python recursion."""
        stack: list[tuple[Node, bool]] = [(node, False)]
        while stack:
            add, expanded = stack.pop()
            if add in self._lanes:
                continue
            value = node_tensor(add)
            assert value is not None
            operands = _add_operands(add, value.dtype) or ()
            inner_adds = [
                operand
                for operand in operands
                if isinstance(operand, Node)
                and (inner := node_tensor(operand)) is not None
                and inner.dtype in _INTEGER_DTYPES
                and _holds_values_of(inner.dtype, value.dtype)
                and _add_operands(operand, inner.dtype) is not None
            ]
            if not expanded:
                # The adds below first; the graph is acyclic.
                stack.append((add, True))
                stack.extend(
                    (operand, False)
                    for operand in inner_adds
                    if operand not in self._lanes
                )
                continue
            self._lanes[add] = any(
                _is_lane_term(operand, self._env) for operand in operands
            ) or any(self._lanes[operand] for operand in inner_adds)
        return self._lanes[node]

    def interval(self, value: object, depth: int = 0) -> _Interval | None:
        """The interval of the integer ``value`` (a node or an int) on every
        lane the masks of the tiles it reads admit; None where unknown."""
        if (constant := _static_int(value, self._env)) is not None:
            return constant, constant
        # A chain of 70 adds (``y + 1 + ... + 1``) passes the depth bound.
        if (
            not isinstance(value, Node)
            or value.op != "call_function"
            or depth > _MAX_BOUND_DEPTH
        ):
            return None
        if value not in self._intervals:
            # Memoized by node alone: a node first reached deep enough that
            # its own operands pass ``_MAX_BOUND_DEPTH`` keeps its None for
            # later, shallower reads too.  That only declines more chains.
            self._intervals[value] = self._node_interval(value, depth)
        return self._intervals[value]

    def _node_interval(self, node: Node, depth: int) -> _Interval | None:
        value = node_tensor(node)
        # ``(y * 0.5).to(torch.int64)``: a float value bounds no index.
        if value is None or value.dtype not in _INTEGER_DTYPES:
            return None
        info = torch.iinfo(value.dtype)
        target, args = node.target, node.args
        result: _Interval | None = None
        if target is tile_ops.tile_index:
            result = tile_index_interval(self._env, self._noncanonical, value)
        elif (
            _adds_unit_dims(node)
            if target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
            else _is_broadcast_view(node)
        ):
            # Each element of the operand, where each tile's dim takes it; a
            # conversion keeps the values its dtype holds (checked below).
            result = self.interval(args[0], depth + 1)
        elif (
            target in _BOUNDED_DIVISIONS
            and len(args) == 2
            and type(divisor := args[1]) is int
            and 0 < divisor <= info.max
            and node.kwargs
            == (
                {"rounding_mode": "floor"}
                if target is torch.ops.aten.div.Tensor_mode
                else {}
            )
        ):
            # Of a nonnegative dividend, where floor and truncating division
            # and Python's and C's remainder agree.
            dividend = self.interval(args[0], depth + 1)
            if dividend is not None and dividend[0] >= 0:
                low, high = dividend
                # ``y // 4`` over [0, 3] is [0, 0]; ``y % 64`` keeps [0, 3],
                # ``y % 3`` may wrap and spans [0, 2].
                if target is torch.ops.aten.div.Tensor_mode:
                    result = low // divisor, high // divisor
                elif high - low < divisor and low % divisor <= high % divisor:
                    result = low % divisor, high % divisor
                else:
                    result = 0, divisor - 1
        elif (
            target in _BOUNDED_ARITHMETIC
            and len(args) == 2
            and (
                not node.kwargs
                or (
                    target is not torch.ops.aten.mul.Tensor
                    and node.kwargs == {"alpha": 1}
                )
            )
        ):
            left = self.interval(args[0], depth + 1)
            right = self.interval(args[1], depth + 1)
            # Each operand converts exactly to the result's dtype (a constant
            # an int32 add takes must be an int32).
            if (
                left is not None
                and right is not None
                and info.min <= min(left[0], right[0])
                and max(left[1], right[1]) <= info.max
            ):
                if target is torch.ops.aten.add.Tensor:
                    result = left[0] + right[0], left[1] + right[1]
                elif target is torch.ops.aten.sub.Tensor:
                    result = left[0] - right[1], left[1] - right[0]
                else:
                    products = [a * b for a in left for b in right]
                    result = min(products), max(products)
        if result is None or result[0] < info.min or result[1] > info.max:
            return None
        return result


def tile_index_interval(
    env: CompileEnvironment, noncanonical: Collection[int], value: torch.Tensor
) -> _Interval | None:
    """``[0, extent)`` for the index of a tile (``value``) every loop over
    whose block starts at 0 (none is in ``noncanonical``), over a static extent."""
    if value.ndim != 1 or not isinstance(size := value.shape[0], torch.SymInt):
        return None
    expr = size._sympy_()
    # Blocks of one size symbol (a reduction dim allocated over an active
    # tile's range, a block size fixed to another one's) are one tile
    # here: the widest extent bounds the one whose index this is.
    extents: list[int] = []
    for block_id, info in enumerate(env.block_sizes):
        if not (isinstance(info.var, torch.SymInt) and info.var._sympy_() == expr):
            continue
        extent = info.size
        if isinstance(extent, torch.SymInt):
            resolved = env.specialize_expr(sympy.sympify(extent))
            extent = int(resolved) if isinstance(resolved, sympy.Integer) else None
        if block_id in noncanonical or not isinstance(extent, int) or extent < 1:
            return None
        extents.append(extent)
    return (0, max(extents) - 1) if extents else None


def _mentions(value: object, node: Node) -> bool:
    """Whether the argument ``value`` holds ``node``."""
    if value is node:
        return True
    if isinstance(value, slice):
        value = (value.start, value.stop, value.step)
    if isinstance(value, dict):
        value = tuple(value.values())
    return isinstance(value, (list, tuple)) and any(
        _mentions(item, node) for item in value
    )


def _read_as_address(index: Node) -> bool:
    """Whether every use of ``index`` is an entry of a load's or store's
    subscript, the access's address alone: not its value, its mask or an
    argument of a nested graph."""
    for user in index.users:
        if (
            user.op != "call_function"
            or user.target not in (memory_ops.load, memory_ops.store)
            or len(user.args) < 2
            or not isinstance(subscript := user.args[1], (list, tuple))
            or _mentions([item for item in subscript if item is not index], index)
            or _mentions((user.args[0], *user.args[2:], user.kwargs), index)
        ):
            return False
    return True


def _chain_terms(
    root: Node, bounds: _PrefixBounds | None
) -> tuple[list[tuple[object, Node]], list[Node], bool] | None:
    """The terms of the integer add chain at ``root``, left to right, each
    with the add that took it; its adds, ``root`` first; and whether it
    reads through a narrower add.  The chain's adds are those of ``root``'s
    dtype and, with ``bounds``, each narrower add they take that ``bounds``
    flattens (:meth:`_PrefixBounds.flattens`), with the adds of its own
    dtype under it.  None past ``_MAX_CHAIN_TERMS`` terms."""
    root_value = node_tensor(root)
    assert root_value is not None
    root_operands = _add_operands(root, root_value.dtype)
    assert root_operands is not None
    terms: list[tuple[object, Node]] = []
    adds = [root]
    narrowed = False
    # Each operand with the add that took it and that add's dtype.
    pending: list[tuple[object, Node, torch.dtype]] = [
        (operand, root, root_value.dtype) for operand in reversed(root_operands)
    ]
    while pending:
        # Each pending operand holds at least one term.
        if len(terms) + len(pending) > _MAX_CHAIN_TERMS:
            return None
        node, parent, dtype = pending.pop()
        operands = _add_operands(node, dtype)
        if (
            operands is None
            and bounds is not None
            and (narrower := bounds.flattens(node, dtype)) is not None
        ):
            operands = _add_operands(node, narrower)
            dtype = narrower
            narrowed = True
        if operands is None:
            terms.append((node, parent))
            continue
        assert isinstance(node, Node)
        adds.append(node)
        pending.extend((operand, node, dtype) for operand in reversed(operands))
    return terms, adds, narrowed


def _terms_fit(terms: list[tuple[object, Node]], root_value: torch.Tensor) -> bool:
    """Whether each term is a scalar or an integer tensor of no more dims
    than the root, whose dtype holds all its values."""
    for term, _ in terms:
        value = node_tensor(term)
        if value is not None:
            if (
                value.dtype not in _INTEGER_DTYPES
                or not _holds_values_of(value.dtype, root_value.dtype)
                or value.ndim > root_value.ndim
            ):
                return False
        elif _scalar(term) is None:
            return False
    return True


def _lane_positions(
    terms: list[tuple[object, Node]], ndim: int, env: CompileEnvironment
) -> list[int]:
    """The positions of the terms the matcher would take for the lane beside
    the sum of the others: a lane term along a dim on which every other term
    has size 1, with a tensor among the others."""
    lanes: list[int] = []
    for position, (term, _) in enumerate(terms):
        lane_value = node_tensor(term)
        if lane_value is None or not _is_lane_term(term, env):
            continue
        lane_dim = _lane_dim(lane_value, ndim)
        if lane_dim is None:
            continue
        others = [
            value
            for index, (other, _) in enumerate(terms)
            if index != position and (value := node_tensor(other)) is not None
        ]
        if others and all(
            _is_one(_aligned_shape(value, ndim)[lane_dim]) for value in others
        ):
            lanes.append(position)
    return lanes


def _flat_gather_chain(
    root: Node,
    env: CompileEnvironment,
    vec_width: int,
    bounds: _PrefixBounds,
) -> _AddChain | None:
    """The integer add chain at ``root`` when ``root`` is not
    :func:`match_flat_gather_lane`'s form but the chain holds one term the
    matcher would take for the lane beside the sum of the others: a bare
    tile index (through views that keep its values) along a dim on which
    every other term has size 1, with a tensor among the others, each of
    the others a proven multiple of ``vec_width`` (:func:`row_is_multiple_of`).
    A chain with two such terms (``tile_y.index[:, None] + tile_x.index +
    64 * z``) has no lane: each one's row would hold the other, a bare
    index.  The multiples are proven before the binding records the input
    metadata and ``int`` argument facts, so only factors it fixes count
    (constants and specialized sizes): a size or an ``int`` argument
    scaling a term keeps the chain's order, as nothing proves its row whole
    packets here.

    Every add of the chain has the root's dtype, so the sum is one of a
    single integer width and any order of its terms gives the same value
    (adds wrap modulo the width).  A tensor term may be narrower where the
    root's dtype holds all its values: a loaded index is int64 beside int32
    tile indices (``tile_x.index + 160 * tmp0 + 20480 * z`` adds in int64
    from its first add).  The rewritten row starts with a dimensioned term
    of the root's width, which the chain's other terms then join (one of
    them at least), so each add keeps that width and each narrower term
    joins converted exactly, as in the chain: a 0-dim term does not promote
    a dimensioned one of its category (an int64 scalar load added to an
    int32 tile term adds in int32), so it cannot start the row, and the
    rewrite declines where any planned add would promote to another dtype
    than the root's.  An add of a narrower width is one term: moved out of
    it, its operands would add in the wider width, which differs where the
    narrower sum wraps.

    Where the chain holds no lane otherwise, a narrower add with a lane term
    among its terms (the int32 ``160 + tile_x.index`` that starts an int64
    sum by a loaded index, as a printer orders it, or ``x + 8 * y`` before
    ``16 * tmp0``) is read through when ``bounds`` gives it an interval
    (:class:`_PrefixBounds`): on a lane the masks of its tiles admit no
    partial sum or term of it leaves its dtype, so its terms summed in the
    root's width give its value.  On a lane those masks turn off it may
    wrap, and the rewritten index differ from the chain, so only an index
    read as the address of loads and stores alone is read so
    (:func:`_read_as_address`): an access's mask holds the masks of the
    tiles whose sizes are dims of its index (``_cute_combined_mask``; the
    ``index < size`` terms ``gathered_bounds.proven_gather_positions``
    drops rely on it too), and each tile the add reads is one, its views
    keeping their tiles' dims, so no access reads what such a lane
    addresses.  A chain of more than ``_MAX_CHAIN_TERMS`` terms is left as
    it is.  None for anything else."""
    root_value = node_tensor(root)
    if root_value is None or root_value.dtype not in _INTEGER_DTYPES:
        return None
    dtype = root_value.dtype
    if (
        _add_operands(root, dtype) is None
        or match_flat_gather_lane(root, env) is not None
    ):
        return None
    chain = _chain_terms(root, None)
    if chain is None or not _terms_fit(chain[0], root_value):
        return None
    terms, adds, _ = chain
    lanes = _lane_positions(terms, root_value.ndim, env)
    if not lanes and _read_as_address(root):
        # Only where the chain's own terms hold no lane: one a narrower add
        # hides would be a second lane beside it.
        narrowed = _chain_terms(root, bounds)
        if narrowed is not None and narrowed[2] and _terms_fit(narrowed[0], root_value):
            terms, adds, _ = narrowed
            lanes = _lane_positions(terms, root_value.ndim, env)
    if len(lanes) != 1:
        return None
    (lane,) = lanes
    row = [term for index, (term, _) in enumerate(terms) if index != lane]
    if not any(
        (value := node_tensor(term)) is not None
        and value.dtype is dtype
        and value.ndim >= 1
        for term in row
    ) or not all(row_is_multiple_of(term, vec_width, env) for term in row):
        return None
    return _AddChain(terms, adds, lane)


# An operand of a planned add: an existing value, or the result of an earlier
# planned add (its position in the plan).
_Operand = tuple[str, object]


def _reassociate(graph: torch.fx.Graph, root: Node, chain: _AddChain) -> Node | None:
    """Rewrite ``root`` into ``row + lane`` (:func:`reassociate_flat_gather_lanes`)
    and return the node that replaces it; None, leaving the graph as it was,
    where an add's shape is not plain."""
    from ..merge_reduction_dims import _source_meta

    order = {node: index for index, node in enumerate(graph.nodes)}
    like = node_tensor(root)
    assert like is not None
    lane = chain.terms[chain.lane][0]
    plan: list[tuple[Node, _Operand, _Operand]] = []
    row: _Operand | None = None
    # The terms before the row's first dimensioned term of the root's width:
    # each joins the row after it, so that every add has that width (a 0-dim
    # tensor does not promote a dimensioned one of its category, so an int64
    # scalar load would add to an int32 term in int32).
    deferred: list[object] = []
    anchor: Node | None = None
    for index, (term, parent) in enumerate(chain.terms):
        if index == chain.lane:
            continue
        # The add that took the term comes after its definition, a scalar
        # node's (``y.size(1)``) included.
        if anchor is None or order[parent] > order[anchor]:
            anchor = parent
        if row is None and (
            (value := node_tensor(term)) is None
            or value.dtype is not like.dtype
            or value.ndim == 0
        ):
            deferred.append(term)
            continue
        if row is None:
            row = ("value", term)
            for item in deferred:
                plan.append((anchor, row, ("value", item)))
                row = ("plan", len(plan) - 1)
        else:
            plan.append((anchor, row, ("value", term)))
            row = ("plan", len(plan) - 1)
    assert row is not None
    plan.append((root, row, ("value", lane)))
    shapes: list[list[int | torch.SymInt]] = []

    def shape_of(operand: _Operand) -> Sequence[int | torch.SymInt]:
        kind, value = operand
        if kind == "plan":
            assert isinstance(value, int)
            return shapes[value]
        tensor = node_tensor(value)
        return () if tensor is None else tuple(tensor.shape)

    def dtype_probe(operand: _Operand) -> torch.Tensor | int:
        # What type promotion reads of an operand: its dtype and whether it
        # has dims (a plan's result has the root's dtype, checked below).
        kind, value = operand
        if kind == "plan":
            assert isinstance(value, int)
            return torch.empty(
                [1] * len(shapes[value]), dtype=like.dtype, device="meta"
            )
        tensor = node_tensor(value)
        if tensor is None:
            return 1
        return torch.empty([1] * tensor.ndim, dtype=tensor.dtype, device="meta")

    for _, left, right in plan:
        shape = _broadcast_shape(shape_of(left), shape_of(right))
        if shape is None:
            return None
        if torch.result_type(dtype_probe(left), dtype_probe(right)) is not like.dtype:
            return None
        shapes.append(shape)
    built: list[Node] = []

    def operand_value(operand: _Operand) -> Argument:
        kind, value = operand
        if kind == "plan":
            assert isinstance(value, int)
            return built[value]
        return cast("Argument", value)

    for (anchor_node, left, right), shape in zip(plan, shapes, strict=True):
        with graph.inserting_before(anchor_node):
            node = graph.call_function(
                cast("Callable[..., object]", root.target),
                (operand_value(left), operand_value(right)),
            )
        node.meta = {
            **_source_meta(anchor_node.meta),
            **{
                key: anchor_node.meta[key]
                for key in ("original_aten",)
                if key in anchor_node.meta
            },
            "val": like.new_empty(shape),
        }
        built.append(node)
    root.replace_all_uses_with(built[-1])
    # In reverse graph order an add's users in the chain go before it: one
    # the chain reaches twice or through two others ((x + a) + (a + c)) is
    # erased once none of them uses it.
    for add in sorted(set(chain.adds), key=order.__getitem__, reverse=True):
        if not add.users:
            graph.erase_node(add)
    return built[-1]


def reassociate_flat_gather_lanes(
    graph: torch.fx.Graph, device_ir: DeviceIR
) -> dict[Node, Node]:
    """Rewrite each load and store index of a graph of ``device_ir`` that adds
    a flat gather's lane term inside an integer add chain into ``row +
    lane``; return each rewritten index with the node that replaces it.  A
    nested graph's ``node_args`` hold the indices it captures: the caller
    remaps them, as ``graph_cse.cse_device_ir`` does.

    ``x_flat[tile_x.index + 160 * a + 1120 * b]`` traces to ``((tile_x.index
    + 160 * a) + 1120 * b)``, which :func:`match_flat_gather_lane` does not
    split: no node holds the row ``160 * a + 1120 * b``.  The other terms are
    summed in their order into new nodes, each placed before the last add
    that took one of its terms, and the lane is added last, in place of the
    chain's root: the graph ``x_flat[(160 * a + 1120 * b) + tile_x.index]``
    traces to.  The chain's adds have one integer dtype
    (:func:`_flat_gather_chain`), so the sum is the same in every order.
    The terms before the first tensor term of that width, scalars and
    narrower tensors, join it as its right operands in their order
    (``-64 + 128 * b`` traces to ``add(128 * b, -64)``), so each new add
    keeps the width too.  The adds the rewrite leaves without users are
    erased; one used elsewhere stays.  A narrower add that holds the lane
    (``160 + tile_x.index`` in int32 before an int64 ``32 * tmp0``) gives
    the chain its terms where the tiles' loops in ``device_ir`` bound its
    partial sums inside its dtype (:class:`_PrefixBounds`): ``in1[160 +
    tile_x.index + 32 * tmp0]`` is rewritten into ``in1[(32 * tmp0 + 160) +
    tile_x.index]``.

    Only an index on a tensor's stride-1 dim moves, with a row of whole
    packets: every other term must be a multiple, by factors the binding
    fixes, of the elements of one 16-byte packet of the tensor, the row
    every caller of the matcher needs before it reads the lane as packets.
    The lane is exposed where packets form: an index of another dim (the
    span index of a view of spans, ``x_spans[(-16) + tile_x.index + 160 *
    y, :]``) has none to gain, and another chain (``-4 + tile_x.index + 364
    * y`` of bf16, ``tile_x.index + (r % 7)``, or a row scaled by a dynamic
    size) keeps the order it was written in, and its code.
    """
    from .emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES

    env = CompileEnvironment.current()
    # Each index of a stride-1 dim with the widest element of the tensors it
    # addresses there.
    roots: dict[Node, int] = {}
    for node in graph.nodes:
        if node.op != "call_function" or node.target not in (
            memory_ops.load,
            memory_ops.store,
        ):
            continue
        subscript = node.args[1] if len(node.args) > 1 else None
        tensor = node_tensor(node.args[0])
        if not isinstance(subscript, (list, tuple)) or tensor is None:
            continue
        # ``None`` subscripts index no dimension of the tensor.
        dims = [item for item in subscript if item is not None]
        for dim, item in enumerate(dims[: tensor.ndim]):
            stride = tensor.stride(dim)
            if isinstance(item, Node) and isinstance(stride, int) and stride == 1:
                roots[item] = max(roots.get(item, 0), tensor.dtype.itemsize)
    replaced: dict[Node, Node] = {}
    bounds = _PrefixBounds(env, device_ir.noncanonical_task_origin_block_ids)
    for root, itemsize in roots.items():
        vec_width = max(1, _CUTE_VECTOR_MAX_BYTES // itemsize)
        chain = _flat_gather_chain(root, env, vec_width, bounds)
        if chain is not None and (top := _reassociate(graph, root, chain)) is not None:
            replaced[root] = top
    if replaced:
        graph.lint()
    return replaced


def row_is_multiple_of(
    node: object,
    multiple: int,
    env: CompileEnvironment,
    *,
    hints: bool = False,
    static: bool = False,
) -> bool:
    """Prove every value of integer expression ``node`` is a multiple of ``multiple``.

    Structural: a product with a factor the multiple divides (a static int, a
    specialized symbol, or a symbol the ``input_tensor_metadata`` fact pins
    to its hint: ``CompileEnvironment.specialized_multiple``), sums and
    differences of proven terms, broadcasting views of a proven term, static
    integers.  Unknown arithmetic (a loaded tensor, a tile index) fails
    closed; it may hold any value.  ``hints`` reads every symbol's size hint
    (for a seed heuristic that registers that fact when it emits seeds).
    ``static`` counts static ints and specialized symbols only: a pinned
    symbol is still a kernel argument in the generated code, which proofs
    on that code (literal factors only) cannot see into.
    """
    if multiple <= 1:
        return True
    memo: dict[Node, bool] = {}

    def factor_is_multiple(value: object) -> bool:
        if (constant := _static_int(value, env, hints=hints)) is not None:
            return constant % multiple == 0
        scalar = _scalar(value)
        if static or not isinstance(scalar, torch.SymInt):
            return False
        # ``specialized_multiple`` trusts a symbol's hint under the
        # ``input_tensor_metadata`` fact, which keys the bound kernel on the
        # input tensors' sizes and strides: only their symbols are pinned.
        # An ``int`` argument is keyed by type alone; its residue is pinned
        # only through the flat-gather factor specialization.
        if scalar._sympy_().free_symbols <= _input_metadata_symbols(env):
            return env.specialized_multiple(scalar, multiple)
        residue = int_factor_residue(env, scalar)
        return (
            residue is not None
            and _FACTOR_MODULUS % multiple == 0
            and residue % multiple == 0
        )

    def prove(value: object, depth: int) -> bool:
        if (constant := _static_int(value, env, hints=hints)) is not None:
            return constant % multiple == 0
        if not isinstance(value, Node) or value.op != "call_function":
            return False
        if value in memo:
            return memo[value]
        if depth > 64:
            return False
        memo[value] = False
        tensor = node_tensor(value)
        result = False
        if tensor is not None and tensor.dtype in _INTEGER_DTYPES:
            if _is_broadcast_view(value):
                result = prove(value.args[0], depth + 1)
            elif (
                value.target in _MUL_TARGETS
                and len(value.args) == 2
                and not value.kwargs
            ):
                left, right = value.args
                for scalar, other in ((left, right), (right, left)):
                    if _scalar(scalar) is None:
                        continue
                    other_value = node_tensor(other)
                    if not (
                        type(other) is int
                        or (
                            other_value is not None
                            and other_value.dtype in _INTEGER_DTYPES
                        )
                    ):
                        continue
                    result = factor_is_multiple(scalar) or prove(other, depth + 1)
                    break
                else:
                    result = prove(left, depth + 1) or prove(right, depth + 1)
            elif (
                value.target in (*_ADD_TARGETS, *_SUB_TARGETS)
                and len(value.args) == 2
                and value.kwargs.get("alpha", 1) == 1
                and set(value.kwargs) <= {"alpha"}
            ):
                result = prove(value.args[0], depth + 1) and prove(
                    value.args[1], depth + 1
                )
        memo[value] = result
        return result

    return prove(node, 0)


@dataclass(frozen=True)
class LaneGatherStore:
    """A flattened gather along one tile and a store along another
    (:func:`lane_gather_stores`)."""

    gather: Node
    # The gathered tensor's dimension that the lane subscript indexes.
    gather_dim: int
    split: FlatGatherLaneSplit
    store: Node
    # The block ids of the store's subscripts (None for one that is not a
    # tile).
    store_blocks: list[int | None]


def lane_gather_stores(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[LaneGatherStore]:
    """Each flattened gather of a graph whose lane tile is a tile of a store
    of that graph but not the tile on the stored tensor's last dimension,
    with dtypes that have packets: one site per lane subscript and store.

    Along the gather's lane tile the loads are contiguous
    (:func:`match_flat_gather_lane`) and the stores are not: they are
    contiguous along the tile of the last subscript, so no thread layout
    makes packets of both (an unfold, ``out[tile_n, tile_k] = x_flat[tile_n
    .index[:, None] + C * tile_k.index[None, :]]``).  The gathered tensor
    must have a dtype the V-loop sink loads in packets and the stored one a
    dtype ``cute_staged_store`` flushes in packets (bf16, fp16, fp32, int16,
    int32): for any other the knobs these sites open would change nothing.
    Only the kernel's structure and dtypes are read, never an extent: the
    knobs opened on it (``cute_staged_store``, ``cute_vloop_sink``,
    ``cute_lane_unroll``) keep the search space the same at every shape.
    """
    from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_CARRIER
    from .emitters.lane_packets import _CUTE_VECTOR_UNROLL_DTYPES

    found: list[LaneGatherStore] = []
    for graph_info in device_ir.graphs:
        stores: list[tuple[Node, list[int | None]]] = []
        gathers: list[tuple[Node, int, FlatGatherLaneSplit]] = []
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            subscript = node.args[1]
            tensor = node_tensor(node.args[0])
            if not isinstance(subscript, (list, tuple)) or tensor is None:
                continue
            if node.target is memory_ops.store:
                if tensor.dtype not in _CUTE_VECTOR_UNROLL_CARRIER:
                    continue
                stores.append(
                    (
                        node,
                        [
                            _block_id_of_size(env, _scalar(item))
                            for item in subscript
                            if item is not None
                        ],
                    )
                )
                continue
            if tensor.dtype not in _CUTE_VECTOR_UNROLL_DTYPES:
                continue
            for position, item in enumerate(subscript):
                split = match_flat_gather_lane(item, env)
                if split is not None:
                    # ``None`` subscripts index no dimension of the tensor.
                    dim = sum(
                        1 for before in subscript[:position] if before is not None
                    )
                    gathers.append((node, dim, split))
        found.extend(
            LaneGatherStore(gather, dim, split, node, blocks)
            for gather, dim, split in gathers
            for node, blocks in stores
            if split.lane_block_id in blocks[:-1]
            and blocks[-1] not in (None, split.lane_block_id)
        )
    return found


def _varies_along(
    index: object, block_ids: Collection[int], env: CompileEnvironment
) -> bool:
    """Whether the index tensor ``index`` has a dim of the size of one of the
    blocks' tiles, as every index that reads the block's ``tile.index`` has."""
    value = node_tensor(index)
    assert value is not None
    tiles = {env.block_sizes[block_id].var._sympy_() for block_id in block_ids}
    return any(
        isinstance(size, torch.SymInt)
        and not tiles.isdisjoint(size._sympy_().free_symbols)
        for size in value.shape
    )


def flat_gather_sink_vec_width(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    lane_block_ids: Collection[int],
    loop_block_ids: Collection[int],
    *,
    lane_invariant_loads: bool = False,
) -> int | None:
    """The packet width the V-loop sink can give every gather of the inner loops.

    The autotuner seeds that vectorize a nested row tile use this to decide
    whether such a seed may be the no-autotune default: a V-loop that is not
    sunk after all wraps the whole body and multiplies the serial work by V.
    Every ``hl.load`` / ``hl.store`` with an integer index tensor in a loop
    graph over ``loop_block_ids`` (the feature tiles and the jagged passes
    under them) must split as ``row + tile_index(lane)``
    (:func:`match_flat_gather_lane`) with the lane in ``lane_block_ids`` on
    the tensor's stride-1 dim.  V is one 16-byte packet of the widest such
    dtype; ``row`` must be a multiple of V and every tensor's base aligned
    for it.  None when any access fails or none exists.  With
    ``lane_invariant_loads`` a load whose index does not vary along the lane
    is none of them: ``mask[tile_r.index + n * tile_s.index]`` beside
    ``x[tile_c.index + ...]`` is one load beside the lane's packets, which the
    sink leaves where it is.
    """
    from ..device_ir import ForLoopGraphInfo
    from .emitters.lane_packets import _CUTE_VECTOR_MAX_BYTES

    # The alignment proof reads the bound inputs through the host function
    # and the compile environment; the autotuner heuristics may ask outside
    # their contexts.
    host_function = device_ir.host_function
    if host_function is None:
        return None
    accesses: list[tuple[torch.Tensor, int, Node]] = []
    for graph_info in device_ir.graphs:
        if not isinstance(graph_info, ForLoopGraphInfo) or not set(
            graph_info.block_ids
        ) <= set(loop_block_ids):
            continue
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            tensor = node_tensor(node.args[0])
            subscript = node.args[1]
            if tensor is None or not isinstance(subscript, (list, tuple)):
                continue
            positions = [
                pos
                for pos, item in enumerate(subscript)
                if isinstance(item, Node) and node_tensor(item) is not None
            ]
            if not positions:
                continue
            if len(positions) != 1:
                return None
            (position,) = positions
            tensor_dim = sum(1 for item in subscript[:position] if item is not None)
            if tensor_dim >= tensor.ndim:
                return None
            index = subscript[position]
            if (
                lane_invariant_loads
                and node.target is memory_ops.load
                and not _varies_along(index, lane_block_ids, env)
            ):
                continue
            stride = tensor.stride(tensor_dim)
            split = match_flat_gather_lane(index, env)
            if (
                split is None
                or split.lane_block_id not in lane_block_ids
                or not (isinstance(stride, int) and stride == 1)
                or tensor.dtype.itemsize > _CUTE_VECTOR_MAX_BYTES
            ):
                return None
            accesses.append((tensor, tensor_dim, split.row))
    if not accesses:
        return None
    vec_width = min(
        _CUTE_VECTOR_MAX_BYTES // tensor.dtype.itemsize for tensor, _, _ in accesses
    )
    if vec_width <= 1:
        return None
    environment = contextlib.nullcontext() if CompileEnvironment.has_current() else env
    with environment, host_function:
        for tensor, tensor_dim, row in accesses:
            if not row_is_multiple_of(row, vec_width, env, hints=True) or not (
                _packet_layout_aligned(env, tensor, tensor_dim, vec_width)
            ):
                return None
    return vec_width


def flat_gather_rows_hint(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    lane_block_ids: Collection[int],
    loop_block_ids: Collection[int],
    columns: int,
    rows: int,
) -> int | None:
    """The average number of gathered rows per root tile, from size hints.

    The gathered tensors' lane extent (``nnz * M`` elements for a flattened
    ``[nnz, M]`` input) divided by the feature extent and the number of root
    rows: a seed heuristic uses it to size the jagged thread count (a
    ``int`` row-width argument's hint is read for this estimate only).
    """
    from ..device_ir import ForLoopGraphInfo

    elements: int | None = None
    for graph_info in device_ir.graphs:
        if not isinstance(graph_info, ForLoopGraphInfo) or not set(
            graph_info.block_ids
        ) <= set(loop_block_ids):
            continue
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            tensor = node_tensor(node.args[0])
            subscript = node.args[1]
            if tensor is None or not isinstance(subscript, (list, tuple)):
                continue
            for position, item in enumerate(subscript):
                split = match_flat_gather_lane(item, env)
                if split is None or split.lane_block_id not in lane_block_ids:
                    continue
                tensor_dim = sum(
                    1 for entry in subscript[:position] if entry is not None
                )
                if tensor_dim >= tensor.ndim:
                    continue
                size = tensor.shape[tensor_dim]
                hint = (
                    size
                    if isinstance(size, int)
                    else int(shape_env_size_hint(env.shape_env, size._sympy_()))
                )
                elements = hint if elements is None else min(elements, hint)
    if elements is None or columns <= 0 or rows <= 0:
        return None
    return max(1, elements // (columns * rows))


def flat_gather_row_width_hint(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    lane_block_ids: Collection[int],
    loop_block_ids: Collection[int],
) -> int | None:
    """The hinted row width of the gathers: the static or hinted scalar
    multiplying their row term (``M`` in ``(start + k) * M + tile_m.index``),
    for a seed heuristic sizing a jagged feature tile; None when the row
    term is not such a product."""
    from ..device_ir import ForLoopGraphInfo

    widths: set[int] = set()
    for graph_info in device_ir.graphs:
        if not isinstance(graph_info, ForLoopGraphInfo) or not set(
            graph_info.block_ids
        ) <= set(loop_block_ids):
            continue
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            subscript = node.args[1]
            if not isinstance(subscript, (list, tuple)):
                continue
            for item in subscript:
                split = match_flat_gather_lane(item, env)
                if split is None or split.lane_block_id not in lane_block_ids:
                    continue
                row = split.row
                while isinstance(row, Node) and _is_broadcast_view(row):
                    row = row.args[0]
                if not (
                    isinstance(row, Node)
                    and row.op == "call_function"
                    and row.target in _MUL_TARGETS
                    and len(row.args) == 2
                ):
                    continue
                for operand in row.args:
                    scalar = _scalar(operand)
                    if scalar is None:
                        continue
                    if isinstance(scalar, int):
                        widths.add(scalar)
                    else:
                        widths.add(
                            int(shape_env_size_hint(env.shape_env, scalar._sympy_()))
                        )
    return min(widths) if widths else None


def _example_base_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, alignment: int
) -> bool:
    """Whether the example input that owns ``tensor`` puts its base on a
    multiple of ``alignment`` bytes, read live through the registered
    alignment specialization; False once the binding has snapshot its
    residues (the bound facts then decide) and for a tensor no specialized
    input owns."""
    from torch._subclasses import FakeTensor

    from ..compile_environment import _replay_tensor_input_source
    from .memory_ops import _vec_alignment_key

    key = _vec_alignment_key(env)
    if key in env.bound_runtime_input_specialization_results:
        return False
    specialization = env.runtime_input_specializations.get(key)
    owner = env.tensor_alignment_owner(tensor)
    if specialization is None or owner is None:
        return False
    source, offset_bytes = owner
    if source not in specialization.sources:
        return False
    value = _replay_tensor_input_source(source, env.runtime_arg_values_by_name)
    if not isinstance(value, torch.Tensor) or isinstance(value, FakeTensor):
        return False
    return (int(value.data_ptr()) + offset_bytes) % alignment == 0


def base_aligned_for_seed(
    env: CompileEnvironment, tensor: torch.Tensor, alignment: int
) -> bool:
    """``cute_tensor_base_is_aligned`` for a seed heuristic, which runs
    before the binding snapshots the inputs' pointer residues (see
    ``_packet_layout_aligned``): a kernel argument's base is read from the
    example input, under the conditions the bound proof will hold it to."""
    from .memory_ops import _CUTE_ALIGNMENT_MAX_BYTES
    from .memory_ops import cute_tensor_base_is_aligned

    return cute_tensor_base_is_aligned(env, tensor, alignment) or (
        _CUTE_ALIGNMENT_MAX_BYTES % alignment == 0
        and env.traced_strides_hold(tensor)
        and env.input_residues_hold_modulo(alignment)
        and _example_base_aligned(env, tensor, alignment)
    )


def _packet_layout_aligned(
    env: CompileEnvironment, tensor: torch.Tensor, lane_dim: int, vec_width: int
) -> bool:
    """``cute_reduction_vector_layout_aligned`` for a seed heuristic.

    Seeds are generated before the binding snapshots its runtime input
    specializations, so the bound alignment residues the codegen reads are
    not available yet.  Read the example input's residue live through the
    registered alignment specialization instead (the snapshot pins the same
    residue into the cache key, so the codegen will prove what is read here).
    """
    from .memory_ops import cute_reduction_vector_layout_aligned

    if cute_reduction_vector_layout_aligned(env, tensor, lane_dim, vec_width):
        return True
    if not _example_base_aligned(env, tensor, vec_width * tensor.dtype.itemsize):
        return False
    for dim in range(tensor.ndim):
        if dim == lane_dim:
            continue
        size = tensor.shape[dim]
        if isinstance(size, int) and size == 1:
            continue
        stride = tensor.stride(dim)
        if not (isinstance(stride, int) and stride % vec_width == 0):
            return False
    return True


# ``int`` arguments that scale a flat gather's row (``(start + k) * max_M``)
# are keyed by type alone, so their residue modulo the widest packet is pinned
# into the bound kernel's cache key by this runtime input specialization; the
# row proof reads it back (``int_factor_residue``).
FLAT_GATHER_FACTOR_SPECIALIZATION_KEY = "cute_flat_gather_int_factor_residue_v1"
_FACTOR_MODULUS = 16


def _symbol_int_argument_source(
    env: CompileEnvironment, symbol: sympy.Basic
) -> LocalSource | None:
    """The ``int`` argument a size symbol stands for, if it is one."""
    if not isinstance(symbol, sympy.Symbol):
        return None
    sources = env.shape_env.var_to_sources.get(symbol)
    if not sources:
        return None
    source = sources[0]
    if not isinstance(source, LocalSource):
        return None
    from ..host_function import HostFunction

    # An ``int`` argument is traced as a symbol (a tensor's size symbols
    # have tensor-property sources, not a local one).
    value = HostFunction.current().params.arguments.get(source.local_name)
    if not isinstance(value, (int, torch.SymInt)) or isinstance(value, bool):
        return None
    return source


def _factor_residues(values: Sequence[object]) -> Hashable:
    return tuple(
        int(value) % _FACTOR_MODULUS if type(value) is int else None for value in values
    )


def _factor_prepared_guard(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
) -> Callable[[Sequence[object]], bool]:
    """The prepared argument guard pins each argument's type; the value's
    residue is the one fact left to check."""
    from ..runtime_tensor_guards import _prepared_guard_source

    namespace: dict[str, object] = {}
    checks: list[str] = []
    for index, (extract, residue) in enumerate(
        zip(source_extractors, cast("tuple[object, ...]", expected), strict=True)
    ):
        if residue is None:
            continue
        source = _prepared_guard_source(namespace, f"extract_{index}", extract)
        checks.append(f"{source} % {_FACTOR_MODULUS} == {residue}")
    return eval_guard_source(
        f"lambda args: {' and '.join(checks) or 'True'}", namespace
    )


def flat_gather_int_factor_sources(
    env: CompileEnvironment, device_ir: DeviceIR
) -> tuple[LocalSource, ...]:
    """The ``int`` arguments multiplying a flat gather's row term."""

    sources: dict[str, LocalSource] = {}

    def visit(value: object, depth: int) -> None:
        if depth > 64 or not isinstance(value, Node) or value.op != "call_function":
            return
        if _is_broadcast_view(value):
            visit(value.args[0], depth + 1)
            return
        if value.target in (*_ADD_TARGETS, *_SUB_TARGETS, *_MUL_TARGETS):
            for operand in value.args[:2]:
                scalar = _scalar(operand)
                if isinstance(scalar, torch.SymInt):
                    expr = scalar._sympy_()
                    if len(expr.free_symbols) == 1:
                        (symbol,) = expr.free_symbols
                        source = _symbol_int_argument_source(env, symbol)
                        if source is not None:
                            sources.setdefault(source.local_name, source)
                elif scalar is None:
                    visit(operand, depth + 1)

    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                continue
            subscript = node.args[1]
            if not isinstance(subscript, (list, tuple)):
                continue
            for item in subscript:
                # On the lane terms the matcher read before a root grid
                # tile's ``tile.index[:, None]`` became a view: what a bound
                # kernel is keyed on does not follow the matcher, and an
                # ``int``-scaled row of such a gather keeps its scalar load
                # (``row_is_multiple_of`` finds no pinned residue).  A lane
                # term a conversion can wrap is refused here as everywhere:
                # its residue served only the address no caller builds now.
                split = match_flat_gather_lane(item, env, tile_index_loads=False)
                if split is not None:
                    visit(split.row, 0)
    return tuple(sources[name] for name in sorted(sources))


def register_flat_gather_factor_specializations(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Pin the packet residue of every ``int`` argument scaling a flat gather."""
    from ..compile_environment import RuntimeInputSpecialization

    sources = flat_gather_int_factor_sources(env, device_ir)
    if not sources:
        return
    env.register_runtime_input_specialization(
        FLAT_GATHER_FACTOR_SPECIALIZATION_KEY,
        RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=(
                "int_argument_residue_v1",
                _FACTOR_MODULUS,
                tuple(map(repr, sources)),
            ),
            classifier=_factor_residues,
            reusable_tensor_properties=frozenset(("int_value",)),
            prepared_guard_factory=_factor_prepared_guard,
        ),
    )


def int_factor_residue(env: CompileEnvironment, value: torch.SymInt) -> int | None:
    """``value % 16`` for an ``int`` argument whose residue the bound kernel
    pins (the snapshot after binding), or the live example's residue while
    the binding is still being built (seed generation)."""
    from ..compile_environment import _replay_tensor_input_source

    expr = value._sympy_()
    if len(expr.free_symbols) != 1:
        return None
    (symbol,) = expr.free_symbols
    if expr != symbol:
        return None
    specialization = env.runtime_input_specializations.get(
        FLAT_GATHER_FACTOR_SPECIALIZATION_KEY
    )
    source = _symbol_int_argument_source(env, symbol)
    if specialization is None or source is None or source not in specialization.sources:
        return None
    index = specialization.sources.index(source)
    results = env.bound_runtime_input_specialization_results.get(
        FLAT_GATHER_FACTOR_SPECIALIZATION_KEY
    )
    if results is not None:
        residue = cast("tuple[object, ...]", results)[index]
        return residue if isinstance(residue, int) else None
    live = _replay_tensor_input_source(source, env.runtime_arg_values_by_name)
    return int(live) % _FACTOR_MODULUS if type(live) is int else None
